//! Trajectory export — re-shape the messages table into Atropos-compatible
//! JSONL for offline fine-tuning. Read-only; runs as `muninn export-trajectories`
//! and never touches the running daemon's state. See
//! project_muninn_trajectory_export.md.

use std::path::PathBuf;

use anyhow::{Context, Result};
use chrono::{Duration, Utc};
use rusqlite::{Connection, OpenFlags};
use serde_json::{json, Value};
use tracing::info;

/// Parsed CLI arguments for the export subcommand.
#[derive(Debug)]
pub struct ExportArgs {
    pub db_path: String,
    pub out: PathBuf,
    /// ISO 8601 lower bound on `messages.created_at`. Default: 30 days ago.
    pub since: String,
    pub channel: Option<String>,
    pub topic: Option<i64>,
    /// Skip trajectories whose assistant turn fired fewer than this many tools.
    /// Common fine-tuning ask: pass 1 to keep only tool-using turns.
    pub min_tool_calls: usize,
    /// When true, include the static system prompt as the leading message of
    /// each trajectory. Off by default — bloats the file ~10KB per row.
    pub include_system: bool,
}

impl ExportArgs {
    /// Parse from `std::env::args()` after the `export-trajectories` subcommand
    /// keyword has been peeled off. Manual flag parsing keeps the Cargo.toml
    /// dep set tight (no clap pull-in for one subcommand).
    pub fn parse_from_argv(argv: &[String], default_db: &str, default_out_dir: &str) -> Result<Self> {
        let mut out: Option<PathBuf> = None;
        let mut since: Option<String> = None;
        let mut channel: Option<String> = None;
        let mut topic: Option<i64> = None;
        let mut min_tool_calls: usize = 0;
        let mut include_system = false;

        let mut i = 0;
        while i < argv.len() {
            let flag = &argv[i];
            match flag.as_str() {
                "--out" => {
                    i += 1;
                    out = Some(PathBuf::from(argv.get(i).context("--out needs a path")?));
                }
                "--since" => {
                    i += 1;
                    let date = argv.get(i).context("--since needs YYYY-MM-DD")?.clone();
                    // Normalize to ISO 8601 start-of-day UTC for the SQL comparison.
                    since = Some(format!("{date}T00:00:00.000Z"));
                }
                "--channel" => {
                    i += 1;
                    channel = Some(argv.get(i).context("--channel needs a room id")?.clone());
                }
                "--topic" => {
                    i += 1;
                    topic = Some(
                        argv.get(i)
                            .context("--topic needs an id")?
                            .parse()
                            .context("--topic id must be numeric")?,
                    );
                }
                "--min-tool-calls" => {
                    i += 1;
                    min_tool_calls = argv
                        .get(i)
                        .context("--min-tool-calls needs a number")?
                        .parse()
                        .context("--min-tool-calls must be numeric")?;
                }
                "--include-system" => include_system = true,
                "--help" | "-h" => {
                    print_help();
                    std::process::exit(0);
                }
                other => anyhow::bail!("unknown flag: {other}"),
            }
            i += 1;
        }

        let since = since.unwrap_or_else(|| {
            (Utc::now() - Duration::days(30))
                .format("%Y-%m-%dT00:00:00.000Z")
                .to_string()
        });

        let out = out.unwrap_or_else(|| {
            let stamp = Utc::now().format("%Y%m%d-%H%M%S");
            PathBuf::from(format!("{default_out_dir}/trajectories-{stamp}.jsonl"))
        });

        Ok(Self {
            db_path: default_db.to_string(),
            out,
            since,
            channel,
            topic,
            min_tool_calls,
            include_system,
        })
    }
}

fn print_help() {
    println!("muninn export-trajectories — re-shape the messages table into Atropos-compatible JSONL");
    println!();
    println!("USAGE:");
    println!("  muninn export-trajectories [FLAGS]");
    println!();
    println!("FLAGS:");
    println!("  --out <PATH>            output file (default: ~/.config/muninn/data/trajectories-<stamp>.jsonl)");
    println!("  --since <YYYY-MM-DD>    only export messages on or after this date (default: 30 days ago)");
    println!("  --channel <ROOM_ID>     restrict to one Matrix room (default: all)");
    println!("  --topic <ID>            restrict to one topic id (default: all)");
    println!("  --min-tool-calls <N>    skip trajectories whose assistant turn fired < N tools (default: 0)");
    println!("  --include-system        include the static system prompt in each trajectory (off: smaller files)");
    println!("  -h, --help              print this help");
    println!();
    println!("Output is JSONL — one trajectory per line. Each row carries");
    println!("messages[] (system?/user/assistant/tool/...) plus metadata for");
    println!("downstream filtering.");
}

/// Run the export. Read-only SQLite open via WAL means a live `coabai-muninn`
/// daemon can be running — they won't conflict.
pub async fn run_export(args: ExportArgs, system_prompt: Option<String>) -> Result<()> {
    let t = std::time::Instant::now();
    info!(
        "Export: db={} out={} since={} channel={:?} topic={:?} min_tool_calls={} include_system={}",
        args.db_path,
        args.out.display(),
        args.since,
        args.channel,
        args.topic,
        args.min_tool_calls,
        args.include_system,
    );

    // Read-only open avoids any write-lock contention with the running daemon.
    let conn = Connection::open_with_flags(
        &args.db_path,
        OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
    )
    .with_context(|| format!("Failed to open {} read-only", args.db_path))?;
    conn.execute_batch("PRAGMA query_only=1;")?;

    // Pre-load topic labels once to enrich metadata (cheap — usually < 100 rows).
    let topic_labels: std::collections::HashMap<i64, String> = {
        let mut stmt = conn.prepare("SELECT id, label FROM topics")?;
        stmt.query_map([], |row| Ok((row.get::<_, i64>(0)?, row.get::<_, String>(1)?)))?
            .collect::<rusqlite::Result<Vec<_>>>()?
            .into_iter()
            .collect()
    };

    // Pull all candidate messages in one chronological scan, scoped by filters.
    // We do trajectory grouping in Rust because SQL window functions over text
    // boundaries are awkward, and the per-channel ordering is straightforward.
    let mut where_parts: Vec<String> = vec![
        "created_at >= ?1".to_string(),
        "source = 'conversation'".to_string(),
    ];
    let mut params: Vec<Box<dyn rusqlite::ToSql>> = vec![Box::new(args.since.clone())];
    if let Some(ch) = &args.channel {
        where_parts.push(format!("channel_id = ?{}", params.len() + 1));
        params.push(Box::new(ch.clone()));
    }
    if let Some(tid) = args.topic {
        where_parts.push(format!("topic_id = ?{}", params.len() + 1));
        params.push(Box::new(tid));
    }
    let sql = format!(
        "SELECT id, channel_id, topic_id, sender, role, content, created_at, tool_calls, tool_call_id
         FROM messages
         WHERE {}
         ORDER BY channel_id, COALESCE(topic_id, 0), id ASC",
        where_parts.join(" AND ")
    );

    let mut stmt = conn.prepare(&sql)?;
    let param_refs: Vec<&dyn rusqlite::ToSql> = params.iter().map(|b| b.as_ref()).collect();
    let raw_rows: Vec<RawMessage> = stmt
        .query_map(rusqlite::params_from_iter(param_refs.iter()), |row| {
            Ok(RawMessage {
                id: row.get(0)?,
                channel_id: row.get(1)?,
                topic_id: row.get(2)?,
                _sender: row.get(3)?,
                role: row.get(4)?,
                content: row.get(5)?,
                created_at: row.get(6)?,
                tool_calls: row.get(7)?,
                tool_call_id: row.get(8)?,
            })
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;

    info!("Export: scanned {} messages from messages table", raw_rows.len());

    // Group into trajectories. A trajectory begins on each role='user' row and
    // continues through the next sequence of assistant/tool rows in the same
    // (channel, topic) bucket, ending at the next role='user' or bucket break.
    let mut trajectories: Vec<Trajectory> = Vec::new();
    let mut current: Option<Trajectory> = None;
    let mut last_bucket: Option<(String, Option<i64>)> = None;

    for r in &raw_rows {
        let bucket = (r.channel_id.clone(), r.topic_id);
        let bucket_break = last_bucket.as_ref().is_some_and(|b| b != &bucket);
        last_bucket = Some(bucket.clone());

        if r.role == "user" || bucket_break {
            if let Some(t) = current.take() {
                trajectories.push(t);
            }
            if r.role == "user" {
                current = Some(Trajectory::new_with_user(r));
                continue;
            }
            // bucket_break with non-user row → orphan; skip (no opener)
        }
        if let Some(traj) = current.as_mut() {
            traj.append(r);
        }
    }
    if let Some(t) = current.take() {
        trajectories.push(t);
    }

    info!("Export: assembled {} candidate trajectories", trajectories.len());

    // Filter + emit.
    use std::io::Write;
    if let Some(parent) = args.out.parent() {
        std::fs::create_dir_all(parent).ok();
    }
    let mut out_file = std::fs::File::create(&args.out)
        .with_context(|| format!("Failed to create {}", args.out.display()))?;

    let mut emitted = 0usize;
    let mut skipped_no_assistant = 0usize;
    let mut skipped_min_tools = 0usize;

    for traj in &trajectories {
        if !traj.has_assistant_reply() {
            skipped_no_assistant += 1;
            continue;
        }
        let tool_call_count = traj.count_tool_calls();
        if tool_call_count < args.min_tool_calls {
            skipped_min_tools += 1;
            continue;
        }
        let line = traj.to_export_json(
            &topic_labels,
            args.include_system.then(|| system_prompt.clone()).flatten(),
            tool_call_count,
        );
        writeln!(out_file, "{}", serde_json::to_string(&line)?)?;
        emitted += 1;
    }
    out_file.flush()?;

    info!(
        "Export complete: {} trajectories → {} ({:?}). Skipped {} no-assistant, {} below min-tool-calls.",
        emitted,
        args.out.display(),
        t.elapsed(),
        skipped_no_assistant,
        skipped_min_tools,
    );
    println!("Wrote {emitted} trajectories to {}", args.out.display());
    Ok(())
}

#[derive(Debug)]
struct RawMessage {
    id: i64,
    channel_id: String,
    topic_id: Option<i64>,
    _sender: String,
    role: String,
    content: String,
    created_at: String,
    tool_calls: Option<String>,    // JSON array string, when role='assistant' fired tools
    tool_call_id: Option<String>,  // attached to role='tool' rows
}

/// One assembled trajectory. Owns its messages and metadata; emits as a single
/// Atropos-compatible JSON object via to_export_json.
struct Trajectory {
    channel_id: String,
    topic_id: Option<i64>,
    opener_id: i64,
    opener_created_at: String,
    rows: Vec<RawMessage>,
}

impl Trajectory {
    fn new_with_user(user_row: &RawMessage) -> Self {
        Self {
            channel_id: user_row.channel_id.clone(),
            topic_id: user_row.topic_id,
            opener_id: user_row.id,
            opener_created_at: user_row.created_at.clone(),
            rows: vec![user_row.clone_for_traj()],
        }
    }

    fn append(&mut self, row: &RawMessage) {
        self.rows.push(row.clone_for_traj());
    }

    fn has_assistant_reply(&self) -> bool {
        // A "real" trajectory needs at least one assistant message with non-empty
        // text content (tool_calls-only assistant turns don't count alone).
        self.rows
            .iter()
            .any(|r| r.role == "assistant" && !r.content.trim().is_empty())
    }

    /// Sum of tool_call array lengths across assistant rows.
    fn count_tool_calls(&self) -> usize {
        self.rows
            .iter()
            .filter(|r| r.role == "assistant")
            .filter_map(|r| r.tool_calls.as_ref())
            .filter_map(|j| serde_json::from_str::<Vec<Value>>(j).ok())
            .map(|v| v.len())
            .sum()
    }

    /// Distinct tool names invoked across the trajectory (for metadata.tools_used).
    fn tools_used(&self) -> Vec<String> {
        let mut seen = std::collections::BTreeSet::new();
        for r in &self.rows {
            if r.role != "assistant" {
                continue;
            }
            let Some(j) = &r.tool_calls else { continue };
            let Ok(arr) = serde_json::from_str::<Vec<Value>>(j) else { continue };
            for tc in arr {
                if let Some(name) = tc.pointer("/function/name").and_then(|v| v.as_str()) {
                    seen.insert(name.to_string());
                }
            }
        }
        seen.into_iter().collect()
    }

    fn to_export_json(
        &self,
        topic_labels: &std::collections::HashMap<i64, String>,
        system_prompt: Option<String>,
        tool_call_count: usize,
    ) -> Value {
        let mut messages: Vec<Value> = Vec::with_capacity(self.rows.len() + 1);

        if let Some(sp) = system_prompt {
            messages.push(json!({ "role": "system", "content": sp }));
        }

        for r in &self.rows {
            match r.role.as_str() {
                "user" => messages.push(json!({
                    "role": "user",
                    "content": r.content,
                })),
                "assistant" => {
                    if let Some(tc_json) = &r.tool_calls {
                        // tool_calls turn — content is typically empty.
                        let tool_calls_val: Value =
                            serde_json::from_str(tc_json).unwrap_or(Value::Null);
                        messages.push(json!({
                            "role": "assistant",
                            "content": if r.content.is_empty() { Value::Null } else { Value::String(r.content.clone()) },
                            "tool_calls": tool_calls_val,
                        }));
                    } else {
                        messages.push(json!({
                            "role": "assistant",
                            "content": r.content,
                        }));
                    }
                }
                "tool" => messages.push(json!({
                    "role": "tool",
                    "tool_call_id": r.tool_call_id.clone().unwrap_or_default(),
                    "content": r.content,
                })),
                _ => {} // ignore unknown roles
            }
        }

        let topic_label = self
            .topic_id
            .and_then(|tid| topic_labels.get(&tid))
            .cloned();

        json!({
            "id": format!("{}:{}:{}", self.channel_id, self.topic_id.map(|t| t.to_string()).unwrap_or_default(), self.opener_id),
            "messages": messages,
            "metadata": {
                "channel_id": self.channel_id,
                "topic_id": self.topic_id,
                "topic_label": topic_label,
                "created_at": self.opener_created_at,
                "tools_used": self.tools_used(),
                "tool_call_count": tool_call_count,
                "message_count": self.rows.len(),
            }
        })
    }
}

impl RawMessage {
    fn clone_for_traj(&self) -> RawMessage {
        RawMessage {
            id: self.id,
            channel_id: self.channel_id.clone(),
            topic_id: self.topic_id,
            _sender: self._sender.clone(),
            role: self.role.clone(),
            content: self.content.clone(),
            created_at: self.created_at.clone(),
            tool_calls: self.tool_calls.clone(),
            tool_call_id: self.tool_call_id.clone(),
        }
    }
}
