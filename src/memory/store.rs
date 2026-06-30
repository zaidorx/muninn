use std::sync::Once;

use anyhow::{Context, Result};
use rusqlite::ffi::sqlite3_auto_extension;
use rusqlite::{Connection, OptionalExtension};
use sqlite_vec::sqlite3_vec_init;
use tokio::sync::Mutex;
use tracing::debug;
use zerocopy::IntoBytes;

use super::schema;

/// Register sqlite-vec extension once (safe to call multiple times).
static VEC_INIT: Once = Once::new();

fn ensure_vec_extension() {
    VEC_INIT.call_once(|| {
        unsafe {
            sqlite3_auto_extension(Some(std::mem::transmute(
                sqlite3_vec_init as *const (),
            )));
        }
    });
}

/// A message with its timestamp from the database.
#[derive(Debug, Clone)]
pub struct TimestampedMessage {
    pub id: i64,
    pub role: String,
    pub content: String,
    pub created_at: String,
    /// Message origin — 'conversation' (default), 'heartbeat', etc. Lets retrieval
    /// tag non-conversational messages so the LLM doesn't mistake them for its own replies.
    pub source: String,
    /// Set when the assistant emitted tool calls in this turn (JSON array of tool_call objects).
    pub tool_calls: Option<String>,
    /// Set on role=tool messages — which tool call this is the result for.
    pub tool_call_id: Option<String>,
}

/// A single extracted memory.
#[derive(Debug, Clone)]
pub struct MemoryRecord {
    pub id: i64,
    pub content: String,
    pub category: String,
    pub importance: f64,
    pub strength: f64,
    pub access_count: i64,
}

/// Stats for the !status command.
#[derive(Debug)]
pub struct MemoryStats {
    pub total_messages: i64,
    pub total_memories: i64,
    pub archived_memories: i64,
    pub active_channels: i64,
}

/// Per-channel maintenance state.
#[derive(Debug, Clone)]
pub struct MaintenanceState {
    pub channel_id: String,
    pub last_episode_message_id: i64,
    pub last_consolidation: Option<String>,
    pub last_decay: Option<String>,
    /// Watermark for the nightly reflective "dream" consolidation pass.
    pub last_dream: Option<String>,
}

/// A message with its ID and timestamp (for episodic summarization).
#[derive(Debug, Clone)]
pub struct MessageWithId {
    pub id: i64,
    pub sender: String,
    pub role: String,
    pub content: String,
    pub created_at: String,
}

/// A link between two memories.
#[derive(Debug, Clone)]
pub struct MemoryLink {
    pub id: i64,
    pub source_id: i64,
    pub target_id: i64,
    pub link_type: String,
    pub strength: f64,
}

/// Result of a decay run.
#[derive(Debug)]
pub struct DecayResult {
    pub updated: usize,
    pub archived: usize,
}

/// One detached background sub-agent run (v0.11.0). The row exists for the
/// duration of the task so `!bg-list` can show in-flight work; transitions to
/// status='done'|'error'|'cancelled' on completion.
#[derive(Debug, Clone)]
pub struct BackgroundTaskRecord {
    pub id: String,
    pub channel_id: String,
    pub topic_id: Option<i64>,
    pub sender: String,
    pub task_text: String,
    pub started_at: String,
    pub finished_at: Option<String>,
    pub status: String,
    pub error_msg: Option<String>,
}

/// A scheduled task (v0.9.0). One row = one cron-driven recurring sub-agent
/// invocation. The tick worker (src/scheduler.rs) polls `next_run_at` and fires
/// rows whose time has come.
#[derive(Debug, Clone)]
pub struct ScheduleRecord {
    pub id: i64,
    pub name: String,
    pub cron_expr: String,
    pub nl_description: String,
    pub task: String,
    pub channel_id: String,
    pub topic_id: Option<i64>,
    pub sender: String,
    pub next_run_at: String,
    pub last_run_at: Option<String>,
    pub last_status: Option<String>,
    pub fire_count: i64,
    pub status: String,
    pub created_at: String,
    /// v31: true = fire exactly once, then archive (one-time schedule). The
    /// stored `cron_expr` still resolves to the single target time so display +
    /// the claim path stay valid; the scheduler archives the row after it fires.
    pub run_once: bool,
}

/// A calendar appointment (v25). Local source of truth; best-effort mirrored to
/// SOGo CalDAV by the calendar tool. Reminders live in `calendar_reminders`.
#[derive(Debug, Clone)]
pub struct CalendarEventRecord {
    pub id: i64,
    pub uid: String,
    pub account: String,
    pub title: String,
    pub location: Option<String>,
    pub notes: Option<String>,
    pub start_utc: String,
    pub end_utc: Option<String>,
    pub all_day: bool,
    pub channel_id: String,
    pub topic_id: Option<i64>,
    pub created_by: String,
    pub caldav_synced: bool,
    /// "public" (all users see it in list) | "private" (creator only).
    pub visibility: String,
    pub status: String,
    /// iCal RRULE (e.g. "FREQ=WEEKLY;BYDAY=TU"). None/empty = one-off. `start_utc`
    /// is the series anchor (DTSTART / first occurrence).
    pub rrule: Option<String>,
    /// ';'-joined reminder lead strings ("1 day;1 hour") — lets the recurring
    /// roller recreate per-occurrence reminders without re-deriving config.
    pub reminder_leads: Option<String>,
}

/// A due reminder joined to its event — what the reminder worker delivers.
#[derive(Debug, Clone)]
pub struct DueReminder {
    pub reminder_id: i64,
    pub event_id: i64,
    pub label: String,
    pub title: String,
    pub location: Option<String>,
    pub notes: Option<String>,
    pub start_utc: String,
    pub all_day: bool,
    pub channel_id: String,
    pub topic_id: Option<i64>,
}

/// A skill — a reusable procedural pattern distilled from a successful sub-agent
/// trajectory. See project_muninn_skill_loop.md for the design rationale.
#[derive(Debug, Clone)]
pub struct SkillRecord {
    pub id: i64,
    pub name: String,
    pub when_to_use: String,
    /// JSON array string: `[{"tool": "...", "why_used": "..."}, ...]`
    pub steps: String,
    /// JSON array string of distinct tool names (for at-a-glance display).
    pub tools_used: String,
    pub success_count: i64,
    pub use_count: i64,
    pub last_used_at: Option<String>,
    pub created_at: String,
    pub scope: String,
}

/// A topic — one parallel conversation thread within a channel.
#[derive(Debug, Clone)]
pub struct TopicRecord {
    pub id: i64,
    pub channel_id: String,
    pub label: String,
    pub thread_root_event_id: Option<String>,
    pub created_at: String,
    pub last_activity_at: String,
    pub status: String,
    /// Voice persona this topic belongs to (TTS voice name, e.g. `narrator-es`,
    /// `kai-heart`). NULL = text transport / no persona. Topics with different
    /// personas are strictly isolated — `list_active_topics` filters on this
    /// so the classifier never proposes joining a cross-persona topic.
    pub persona: Option<String>,
}

/// A tracked heartbeat issue.
#[derive(Debug, Clone)]
pub struct HeartbeatIssue {
    pub id: i64,
    pub issue_key: String,
    pub message: String,
    pub first_seen: String,
    pub last_seen: String,
    pub acknowledged_at: Option<String>,
    pub remind_after: Option<String>,
    pub resolved_at: Option<String>,
}

/// One recorded sub-agent run outcome (the failure mirror of a skill), read by
/// the `crate::failures` analyzer behind `!failures`.
#[derive(Debug, Clone)]
pub struct RunOutcomeRow {
    pub created_at: String,
    pub channel_id: Option<String>,
    pub user_id: Option<String>,
    pub task: Option<String>,
    pub outcome: String,
    pub steps: i64,
    pub guard_nudges: i64,
    pub had_tool_failure: bool,
    pub hit_round_limit: bool,
    pub corrected: bool,
    pub tools: Vec<String>,
}

pub struct MemoryStore {
    conn: Mutex<Connection>,
}

impl MemoryStore {
    pub fn open(db_path: &str) -> Result<Self> {
        // Register sqlite-vec extension before opening any connection
        ensure_vec_extension();

        // Ensure parent directory exists
        if let Some(parent) = std::path::Path::new(db_path).parent() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("Failed to create directory for {db_path}"))?;
        }

        let conn = Connection::open(db_path)
            .with_context(|| format!("Failed to open memory database: {db_path}"))?;

        // WAL mode for concurrent reads
        conn.execute_batch("PRAGMA journal_mode=WAL; PRAGMA foreign_keys=ON;")?;

        schema::migrate(&conn)?;

        Ok(Self {
            conn: Mutex::new(conn),
        })
    }

    // ── Messages (raw log) ──────────────────────────────────────────

    pub async fn insert_message(
        &self,
        channel_id: &str,
        sender: &str,
        role: &str,
        content: &str,
        topic_id: Option<i64>,
    ) -> Result<i64> {
        self.insert_message_with_source(channel_id, sender, role, content, "conversation", topic_id).await
    }

    pub async fn insert_message_with_source(
        &self,
        channel_id: &str,
        sender: &str,
        role: &str,
        content: &str,
        source: &str,
        topic_id: Option<i64>,
    ) -> Result<i64> {
        let conn = self.conn.lock().await;
        conn.execute(
            "INSERT INTO messages (channel_id, sender, role, content, source, topic_id) VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            rusqlite::params![channel_id, sender, role, content, source, topic_id],
        )
        .context("Failed to insert message")?;
        Ok(conn.last_insert_rowid())
    }

    // ── Run outcomes (sub-agent run ledger, v30) ────────────────────

    /// Record one sub-agent run outcome. `tools_json` is a JSON array of tool names.
    #[allow(clippy::too_many_arguments)]
    pub async fn insert_run_outcome(
        &self,
        channel_id: &str,
        user_id: Option<&str>,
        task: &str,
        outcome: &str,
        steps: i64,
        guard_nudges: i64,
        had_tool_failure: bool,
        hit_round_limit: bool,
        tools_json: &str,
    ) -> Result<()> {
        let conn = self.conn.lock().await;
        conn.execute(
            "INSERT INTO run_outcomes
                (channel_id, user_id, task, outcome, steps, guard_nudges, had_tool_failure, hit_round_limit, tools)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
            rusqlite::params![
                channel_id, user_id, task, outcome, steps, guard_nudges,
                had_tool_failure as i64, hit_round_limit as i64, tools_json
            ],
        )
        .context("Failed to insert run outcome")?;
        Ok(())
    }

    /// The most recent run outcomes, newest first, capped at `limit`.
    pub async fn recent_run_outcomes(&self, limit: usize) -> Result<Vec<RunOutcomeRow>> {
        let conn = self.conn.lock().await;
        let mut stmt = conn.prepare(
            "SELECT created_at, channel_id, user_id, task, outcome, steps, guard_nudges,
                    had_tool_failure, hit_round_limit, corrected, tools
             FROM run_outcomes ORDER BY created_at DESC LIMIT ?1",
        )?;
        let rows = stmt
            .query_map(rusqlite::params![limit as i64], |row| {
                let tools_json: String = row.get(10)?;
                Ok(RunOutcomeRow {
                    created_at: row.get(0)?,
                    channel_id: row.get(1)?,
                    user_id: row.get(2)?,
                    task: row.get(3)?,
                    outcome: row.get(4)?,
                    steps: row.get(5)?,
                    guard_nudges: row.get(6)?,
                    had_tool_failure: row.get::<_, i64>(7)? != 0,
                    hit_round_limit: row.get::<_, i64>(8)? != 0,
                    corrected: row.get::<_, i64>(9)? != 0,
                    tools: serde_json::from_str(&tools_json).unwrap_or_default(),
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    /// Flag the most recent run in a channel as user-corrected — the strongest
    /// failure signal (the run looked done, but the user had to fix it).
    pub async fn mark_last_run_corrected(&self, channel_id: &str) -> Result<()> {
        let conn = self.conn.lock().await;
        conn.execute(
            "UPDATE run_outcomes SET corrected = 1
             WHERE id = (SELECT id FROM run_outcomes WHERE channel_id = ?1
                         ORDER BY created_at DESC LIMIT 1)",
            rusqlite::params![channel_id],
        )
        .context("Failed to mark run corrected")?;
        Ok(())
    }

    /// Insert an assistant turn that emitted tool_calls (content is typically empty; the "work"
    /// happens in the tool_calls JSON). Stored so subsequent turns can see what the LLM tried.
    pub async fn insert_assistant_tool_calls(
        &self,
        channel_id: &str,
        tool_calls_json: &str,
        topic_id: Option<i64>,
    ) -> Result<i64> {
        let conn = self.conn.lock().await;
        conn.execute(
            "INSERT INTO messages (channel_id, sender, role, content, source, tool_calls, topic_id)
             VALUES (?1, 'assistant', 'assistant', '', 'conversation', ?2, ?3)",
            rusqlite::params![channel_id, tool_calls_json, topic_id],
        )
        .context("Failed to insert assistant tool_calls message")?;
        Ok(conn.last_insert_rowid())
    }

    /// Insert a role=tool message with the result of a specific tool call.
    pub async fn insert_tool_result(
        &self,
        channel_id: &str,
        tool_call_id: &str,
        content: &str,
        topic_id: Option<i64>,
    ) -> Result<i64> {
        let conn = self.conn.lock().await;
        conn.execute(
            "INSERT INTO messages (channel_id, sender, role, content, source, tool_call_id, topic_id)
             VALUES (?1, 'tool', 'tool', ?2, 'conversation', ?3, ?4)",
            rusqlite::params![channel_id, content, tool_call_id, topic_id],
        )
        .context("Failed to insert tool result message")?;
        Ok(conn.last_insert_rowid())
    }

    /// Get the most recent heartbeat alert and any user responses after it.
    pub async fn get_heartbeat_context(
        &self,
        channel_id: &str,
    ) -> Result<Vec<TimestampedMessage>> {
        let conn = self.conn.lock().await;
        // Find the last heartbeat message
        let last_heartbeat_time: Option<String> = conn
            .query_row(
                "SELECT created_at FROM messages
                 WHERE channel_id = ?1 AND source = 'heartbeat'
                 ORDER BY created_at DESC LIMIT 1",
                rusqlite::params![channel_id],
                |row| row.get(0),
            )
            .ok();

        let Some(since) = last_heartbeat_time else {
            return Ok(Vec::new());
        };

        // Get that heartbeat message + any messages after it (user responses)
        let mut stmt = conn.prepare(
            "SELECT id, role, content, created_at, source FROM messages
             WHERE channel_id = ?1 AND created_at >= ?2
             ORDER BY created_at ASC
             LIMIT 10",
        )?;
        let rows: Vec<TimestampedMessage> = stmt
            .query_map(rusqlite::params![channel_id, since], |row| {
                Ok(TimestampedMessage {
                    id: row.get(0)?,
                    role: row.get(1)?,
                    content: row.get(2)?,
                    created_at: row.get(3)?,
                    source: row.get(4)?,
                    tool_calls: None,
                    tool_call_id: None,
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    /// Fetch memories that should always be in context (importance >= threshold).
    /// These are identity facts, key infrastructure, etc. that the LLM should never "forget".
    pub async fn get_pinned_memories(
        &self,
        user_id: Option<&str>,
        min_importance: f64,
    ) -> Result<Vec<MemoryRecord>> {
        let conn = self.conn.lock().await;
        let mut stmt = conn.prepare(
            "SELECT id, content, category, importance, strength, access_count
             FROM memories
             WHERE archived_at IS NULL
               AND importance >= ?1
               AND (
                   scope = 'global'
                   OR scope = 'room'
                   OR (scope = 'personal' AND user_id IS NOT NULL AND user_id = ?2)
               )
             ORDER BY importance DESC, strength DESC",
        )?;
        let rows = stmt
            .query_map(rusqlite::params![min_importance, user_id], |row| {
                Ok(MemoryRecord {
                    id: row.get(0)?,
                    content: row.get(1)?,
                    category: row.get(2)?,
                    importance: row.get(3)?,
                    strength: row.get(4)?,
                    access_count: row.get(5)?,
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    // --- Heartbeat issue tracking ---

    /// Upsert an active heartbeat issue. Updates last_seen, clears resolved_at.
    pub async fn upsert_heartbeat_issue(
        &self,
        channel_id: &str,
        issue_key: &str,
        message: &str,
    ) -> Result<()> {
        let conn = self.conn.lock().await;
        conn.execute(
            "INSERT INTO heartbeat_issues (channel_id, issue_key, message)
             VALUES (?1, ?2, ?3)
             ON CONFLICT(channel_id, issue_key) DO UPDATE SET
                last_seen = strftime('%Y-%m-%dT%H:%M:%fZ', 'now'),
                message = ?3,
                resolved_at = NULL",
            rusqlite::params![channel_id, issue_key, message],
        )?;
        Ok(())
    }

    /// Get an active (non-resolved) issue by key.
    pub async fn get_heartbeat_issue(
        &self,
        channel_id: &str,
        issue_key: &str,
    ) -> Result<Option<HeartbeatIssue>> {
        let conn = self.conn.lock().await;
        let result = conn.query_row(
            "SELECT id, issue_key, message, first_seen, last_seen, acknowledged_at, remind_after, resolved_at
             FROM heartbeat_issues
             WHERE channel_id = ?1 AND issue_key = ?2 AND resolved_at IS NULL",
            rusqlite::params![channel_id, issue_key],
            |row| {
                Ok(HeartbeatIssue {
                    id: row.get(0)?,
                    issue_key: row.get(1)?,
                    message: row.get(2)?,
                    first_seen: row.get(3)?,
                    last_seen: row.get(4)?,
                    acknowledged_at: row.get(5)?,
                    remind_after: row.get(6)?,
                    resolved_at: row.get(7)?,
                })
            },
        );
        match result {
            Ok(issue) => Ok(Some(issue)),
            Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
            Err(e) => Err(e.into()),
        }
    }

    /// Get all active (non-resolved) issues for a channel.
    pub async fn get_active_heartbeat_issues(
        &self,
        channel_id: &str,
    ) -> Result<Vec<HeartbeatIssue>> {
        let conn = self.conn.lock().await;
        let mut stmt = conn.prepare(
            "SELECT id, issue_key, message, first_seen, last_seen, acknowledged_at, remind_after, resolved_at
             FROM heartbeat_issues
             WHERE channel_id = ?1 AND resolved_at IS NULL",
        )?;
        let rows = stmt
            .query_map(rusqlite::params![channel_id], |row| {
                Ok(HeartbeatIssue {
                    id: row.get(0)?,
                    issue_key: row.get(1)?,
                    message: row.get(2)?,
                    first_seen: row.get(3)?,
                    last_seen: row.get(4)?,
                    acknowledged_at: row.get(5)?,
                    remind_after: row.get(6)?,
                    resolved_at: row.get(7)?,
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    /// Mark an issue as acknowledged with a remind-after timestamp.
    pub async fn acknowledge_heartbeat_issue(
        &self,
        channel_id: &str,
        issue_key: &str,
        remind_after: &str,
    ) -> Result<bool> {
        let conn = self.conn.lock().await;
        let updated = conn.execute(
            "UPDATE heartbeat_issues SET
                acknowledged_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now'),
                remind_after = ?3
             WHERE channel_id = ?1 AND issue_key = ?2 AND resolved_at IS NULL",
            rusqlite::params![channel_id, issue_key, remind_after],
        )?;
        Ok(updated > 0)
    }

    /// Resolve all active issues whose keys are NOT in the still-failing set.
    pub async fn resolve_heartbeat_issues(
        &self,
        channel_id: &str,
        still_failing_keys: &[String],
    ) -> Result<usize> {
        let conn = self.conn.lock().await;
        if still_failing_keys.is_empty() {
            // All issues resolved
            let count = conn.execute(
                "UPDATE heartbeat_issues SET resolved_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
                 WHERE channel_id = ?1 AND resolved_at IS NULL",
                rusqlite::params![channel_id],
            )?;
            return Ok(count);
        }
        // Resolve issues not in the still-failing set
        let placeholders: Vec<String> = still_failing_keys.iter().enumerate()
            .map(|(i, _)| format!("?{}", i + 2))
            .collect();
        let sql = format!(
            "UPDATE heartbeat_issues SET resolved_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
             WHERE channel_id = ?1 AND resolved_at IS NULL AND issue_key NOT IN ({})",
            placeholders.join(", ")
        );
        let mut params: Vec<Box<dyn rusqlite::types::ToSql>> = vec![Box::new(channel_id.to_string())];
        for key in still_failing_keys {
            params.push(Box::new(key.clone()));
        }
        let param_refs: Vec<&dyn rusqlite::types::ToSql> = params.iter().map(|p| p.as_ref()).collect();
        let count = conn.execute(&sql, param_refs.as_slice())?;
        Ok(count)
    }

    /// Get the most recent N messages from a channel.
    ///
    /// `topic_id` (when Some) restricts the result to that topic only — the
    /// foundation for parallel-thread isolation. Heartbeat messages and other
    /// non-conversation rows are intentionally excluded from topic scoping
    /// (they have topic_id = NULL) and are filtered out here when scoping is
    /// active. When None, falls back to channel-wide retrieval (legacy mode,
    /// also useful for maintenance-worker queries that want the full picture).
    pub async fn get_recent_messages(
        &self,
        channel_id: &str,
        topic_id: Option<i64>,
        limit: usize,
        after: Option<&str>,
    ) -> Result<Vec<TimestampedMessage>> {
        let conn = self.conn.lock().await;

        // Build the WHERE clause + params dynamically. Three knobs (channel,
        // optional topic, optional after-timestamp) make for 4 combinations —
        // a single dynamic SQL is simpler than 4 specialized queries.
        let mut where_clauses = vec!["channel_id = ?1".to_string()];
        let mut params: Vec<Box<dyn rusqlite::ToSql>> = vec![Box::new(channel_id.to_string())];
        if let Some(tid) = topic_id {
            where_clauses.push(format!("topic_id = ?{}", params.len() + 1));
            params.push(Box::new(tid));
        }
        if let Some(after_ts) = after {
            where_clauses.push(format!("created_at > ?{}", params.len() + 1));
            params.push(Box::new(after_ts.to_string()));
        }
        let limit_idx = params.len() + 1;
        params.push(Box::new(limit as i64));

        let sql = format!(
            "SELECT id, role, content, created_at, source, tool_calls, tool_call_id FROM messages
             WHERE {} ORDER BY created_at DESC LIMIT ?{}",
            where_clauses.join(" AND "),
            limit_idx
        );

        let mut stmt = conn.prepare(&sql)?;
        let param_refs: Vec<&dyn rusqlite::ToSql> = params.iter().map(|b| b.as_ref()).collect();
        let rows: Vec<TimestampedMessage> = stmt
            .query_map(rusqlite::params_from_iter(param_refs.iter()), |row| {
                Ok(TimestampedMessage {
                    id: row.get(0)?,
                    role: row.get(1)?,
                    content: row.get(2)?,
                    created_at: row.get(3)?,
                    source: row.get(4)?,
                    tool_calls: row.get(5)?,
                    tool_call_id: row.get(6)?,
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;

        // Reverse so oldest first (we queried DESC for LIMIT)
        let mut messages = rows;
        messages.reverse();
        Ok(messages)
    }

    // ── Topics (multi-thread conversations) ──────────────────────────

    /// Return the per-(channel, persona) "general" topic, creating it if it
    /// doesn't exist. Each persona gets its own general bucket so a the Orator
    /// fallback never lands in Kai's general topic (v21).
    pub async fn get_or_create_general_topic(
        &self,
        channel_id: &str,
        persona: Option<&str>,
    ) -> Result<TopicRecord> {
        let conn = self.conn.lock().await;
        // SQLite `=` doesn't match NULL — use IS for the persona predicate so
        // both Some("x") and None resolve correctly against the column.
        if let Some(rec) = read_topic_row(
            &conn,
            "SELECT id, channel_id, label, thread_root_event_id, created_at, last_activity_at, status, persona
             FROM topics
             WHERE channel_id = ?1 AND label = 'general' AND persona IS ?2
             LIMIT 1",
            rusqlite::params![channel_id, persona],
        )? {
            return Ok(rec);
        }
        conn.execute(
            "INSERT INTO topics (channel_id, label, status, persona) VALUES (?1, 'general', 'active', ?2)",
            rusqlite::params![channel_id, persona],
        )
        .context("Failed to create general topic")?;
        let id = conn.last_insert_rowid();
        read_topic_row(
            &conn,
            "SELECT id, channel_id, label, thread_root_event_id, created_at, last_activity_at, status, persona
             FROM topics WHERE id = ?1",
            rusqlite::params![id],
        )?
        .context("General topic missing after insert")
    }

    /// List active (non-dormant, non-archived) topics in a channel that
    /// belong to the given persona, most-recent first. v21: persona scoping
    /// is strict — the Orator never sees Kai's topics, NULL persona (text
    /// transports) is its own bucket. Cap defaults to 12 — the classifier
    /// doesn't need more than a handful of recent topics to choose from, and
    /// a long list bloats its prompt.
    pub async fn list_active_topics(
        &self,
        channel_id: &str,
        persona: Option<&str>,
        limit: usize,
    ) -> Result<Vec<TopicRecord>> {
        let conn = self.conn.lock().await;
        let mut stmt = conn.prepare(
            "SELECT id, channel_id, label, thread_root_event_id, created_at, last_activity_at, status, persona
             FROM topics
             WHERE channel_id = ?1 AND status = 'active' AND persona IS ?2
             ORDER BY last_activity_at DESC
             LIMIT ?3",
        )?;
        let rows = stmt
            .query_map(rusqlite::params![channel_id, persona, limit as i64], |row| {
                Ok(TopicRecord {
                    id: row.get(0)?,
                    channel_id: row.get(1)?,
                    label: row.get(2)?,
                    thread_root_event_id: row.get(3)?,
                    created_at: row.get(4)?,
                    last_activity_at: row.get(5)?,
                    status: row.get(6)?,
                    persona: row.get(7)?,
                })
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }

    /// Create a new topic under a channel. The thread root event id is set later,
    /// once the assistant's first reply lands and we know its event id.
    /// `persona` tags the topic with its owning voice persona (v21); NULL for
    /// text transports.
    pub async fn create_topic(
        &self,
        channel_id: &str,
        label: &str,
        persona: Option<&str>,
    ) -> Result<TopicRecord> {
        let conn = self.conn.lock().await;
        conn.execute(
            "INSERT INTO topics (channel_id, label, status, persona) VALUES (?1, ?2, 'active', ?3)",
            rusqlite::params![channel_id, label, persona],
        )
        .context("Failed to create topic")?;
        let id = conn.last_insert_rowid();
        read_topic_row(
            &conn,
            "SELECT id, channel_id, label, thread_root_event_id, created_at, last_activity_at, status, persona
             FROM topics WHERE id = ?1",
            rusqlite::params![id],
        )?
        .context("Topic missing after insert")
    }

    /// Set the Matrix thread-root event id for a topic. Called once, after the
    /// assistant's first reply in a new topic lands.
    pub async fn set_topic_thread_root(&self, topic_id: i64, event_id: &str) -> Result<()> {
        let conn = self.conn.lock().await;
        conn.execute(
            "UPDATE topics SET thread_root_event_id = ?1 WHERE id = ?2",
            rusqlite::params![event_id, topic_id],
        )
        .context("Failed to set topic thread root")?;
        Ok(())
    }

    /// Look up a topic by its Matrix thread-root event id (used to route in-thread replies
    /// without going through the classifier).
    pub async fn get_topic_by_thread_root(&self, event_id: &str) -> Result<Option<TopicRecord>> {
        let conn = self.conn.lock().await;
        read_topic_row(
            &conn,
            "SELECT id, channel_id, label, thread_root_event_id, created_at, last_activity_at, status, persona
             FROM topics WHERE thread_root_event_id = ?1 LIMIT 1",
            rusqlite::params![event_id],
        )
    }

    /// Bump a topic's last_activity_at to now and re-activate if it was dormant.
    pub async fn touch_topic(&self, topic_id: i64) -> Result<()> {
        let conn = self.conn.lock().await;
        conn.execute(
            "UPDATE topics
             SET last_activity_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now'),
                 status = CASE WHEN status = 'dormant' THEN 'active' ELSE status END
             WHERE id = ?1",
            rusqlite::params![topic_id],
        )
        .context("Failed to touch topic")?;
        Ok(())
    }

    /// List ALL topics in a channel (active + dormant + archived) for the
    /// `!topics` command. Most-recently-active first; capped at 50 since the
    /// command output should be scannable.
    pub async fn list_all_topics(&self, channel_id: &str) -> Result<Vec<TopicRecord>> {
        let conn = self.conn.lock().await;
        let mut stmt = conn.prepare(
            "SELECT id, channel_id, label, thread_root_event_id, created_at, last_activity_at, status, persona
             FROM topics
             WHERE channel_id = ?1
             ORDER BY last_activity_at DESC
             LIMIT 50",
        )?;
        let rows = stmt
            .query_map(rusqlite::params![channel_id], |row| {
                Ok(TopicRecord {
                    id: row.get(0)?,
                    channel_id: row.get(1)?,
                    label: row.get(2)?,
                    thread_root_event_id: row.get(3)?,
                    created_at: row.get(4)?,
                    last_activity_at: row.get(5)?,
                    status: row.get(6)?,
                    persona: row.get(7)?,
                })
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }

    /// Look up a single topic by id.
    pub async fn get_topic(&self, topic_id: i64) -> Result<Option<TopicRecord>> {
        let conn = self.conn.lock().await;
        read_topic_row(
            &conn,
            "SELECT id, channel_id, label, thread_root_event_id, created_at, last_activity_at, status, persona
             FROM topics WHERE id = ?1",
            rusqlite::params![topic_id],
        )
    }

    /// Count messages in a topic (used by !topics for per-topic stats).
    pub async fn count_messages_in_topic(&self, topic_id: i64) -> Result<i64> {
        let conn = self.conn.lock().await;
        conn.query_row(
            "SELECT COUNT(*) FROM messages WHERE topic_id = ?1",
            rusqlite::params![topic_id],
            |row| row.get(0),
        )
        .map_err(Into::into)
    }

    /// Manually archive a topic (`!archive`). Archived topics are excluded from
    /// the classifier's active list and from the !topics default view.
    pub async fn archive_topic(&self, topic_id: i64) -> Result<bool> {
        let conn = self.conn.lock().await;
        let n = conn.execute(
            "UPDATE topics SET status = 'archived' WHERE id = ?1",
            rusqlite::params![topic_id],
        )?;
        Ok(n > 0)
    }

    /// Rename a topic (`!retag`). Useful when the classifier picks an off label.
    pub async fn retag_topic(&self, topic_id: i64, new_label: &str) -> Result<bool> {
        let conn = self.conn.lock().await;
        let n = conn.execute(
            "UPDATE topics SET label = ?1 WHERE id = ?2",
            rusqlite::params![new_label, topic_id],
        )?;
        Ok(n > 0)
    }

    /// Mark active topics idle longer than `threshold_hours` as dormant. Returns the count.
    pub async fn mark_dormant_topics(&self, threshold_hours: i64) -> Result<usize> {
        let conn = self.conn.lock().await;
        let n = conn.execute(
            "UPDATE topics
             SET status = 'dormant'
             WHERE status = 'active'
               AND last_activity_at < datetime('now', ?1)",
            rusqlite::params![format!("-{} hours", threshold_hours)],
        )
        .context("Failed to mark dormant topics")?;
        Ok(n)
    }

    // ── Memories (extracted facts) ──────────────────────────────────

    pub async fn insert_memory(
        &self,
        channel_id: Option<&str>,
        user_id: Option<&str>,
        content: &str,
        category: &str,
        importance: f64,
        scope: &str,
    ) -> Result<i64> {
        let conn = self.conn.lock().await;
        conn.execute(
            "INSERT INTO memories (channel_id, user_id, content, category, importance, scope)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            rusqlite::params![channel_id, user_id, content, category, importance, scope],
        )
        .context("Failed to insert memory")?;
        Ok(conn.last_insert_rowid())
    }

    pub async fn update_memory(&self, id: i64, content: &str, importance: f64) -> Result<()> {
        let conn = self.conn.lock().await;
        conn.execute(
            "UPDATE memories SET content = ?1, importance = ?2,
             updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
             WHERE id = ?3",
            rusqlite::params![content, importance, id],
        )?;
        Ok(())
    }

    /// Soft-delete a single memory by setting archived_at.
    pub async fn archive_memory(&self, id: i64) -> Result<()> {
        let conn = self.conn.lock().await;
        conn.execute(
            "UPDATE memories SET archived_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now') WHERE id = ?1",
            rusqlite::params![id],
        )?;
        Ok(())
    }

    /// Search memories using FTS5, respecting scope:
    /// - personal: only if user_id matches
    /// - room: anyone in the same channel
    /// - global: always visible
    pub async fn search_memories_fts(
        &self,
        query: &str,
        user_id: Option<&str>,
        limit: usize,
    ) -> Result<Vec<MemoryRecord>> {
        let conn = self.conn.lock().await;

        // Build FTS5 query: quote each term for safety
        let fts_query = build_fts_query(query);
        if fts_query.is_empty() {
            return Ok(Vec::new());
        }

        debug!("FTS5 memory search: {fts_query} (user: {:?})", user_id);

        let mut stmt = conn.prepare(
            "SELECT m.id, m.content, m.category, m.importance, m.strength, m.access_count
             FROM memories m
             JOIN memories_fts f ON m.id = f.rowid
             WHERE memories_fts MATCH ?1 AND m.archived_at IS NULL
               AND (
                   m.scope = 'global'
                   OR m.scope = 'room'
                   OR (m.scope = 'personal' AND m.user_id IS NOT NULL AND m.user_id = ?2)
               )
             ORDER BY bm25(memories_fts) / (m.strength * (1.0 + m.importance)) ASC
             LIMIT ?3",
        )?;

        let records = stmt
            .query_map(rusqlite::params![fts_query, user_id, limit as i64], |row| {
                Ok(MemoryRecord {
                    id: row.get(0)?,
                    content: row.get(1)?,
                    category: row.get(2)?,
                    importance: row.get(3)?,
                    strength: row.get(4)?,
                    access_count: row.get(5)?,
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;

        Ok(records)
    }

    /// Get all memories ordered by importance (for feeding into extraction context).
    pub async fn get_all_memories(&self, limit: usize) -> Result<Vec<MemoryRecord>> {
        let conn = self.conn.lock().await;
        let mut stmt = conn.prepare(
            "SELECT id, content, category, importance, strength, access_count
             FROM memories
             WHERE archived_at IS NULL
             ORDER BY importance DESC, updated_at DESC
             LIMIT ?1",
        )?;

        let records = stmt
            .query_map(rusqlite::params![limit as i64], |row| {
                Ok(MemoryRecord {
                    id: row.get(0)?,
                    content: row.get(1)?,
                    category: row.get(2)?,
                    importance: row.get(3)?,
                    strength: row.get(4)?,
                    access_count: row.get(5)?,
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;

        Ok(records)
    }

    /// Bump access_count and last_accessed for retrieved memories.
    pub async fn touch_memories(&self, ids: &[i64]) -> Result<()> {
        if ids.is_empty() {
            return Ok(());
        }
        let conn = self.conn.lock().await;
        for id in ids {
            conn.execute(
                "UPDATE memories SET access_count = access_count + 1,
                 last_accessed = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
                 WHERE id = ?1",
                rusqlite::params![id],
            )?;
        }
        Ok(())
    }

    /// Delete memories matching an FTS5 query.
    pub async fn forget_memories(&self, query: &str) -> Result<usize> {
        let conn = self.conn.lock().await;
        let fts_query = build_fts_query(query);
        if fts_query.is_empty() {
            return Ok(0);
        }

        let deleted = conn.execute(
            "DELETE FROM memories WHERE id IN (
                SELECT rowid FROM memories_fts WHERE memories_fts MATCH ?1
            )",
            rusqlite::params![fts_query],
        )?;
        Ok(deleted)
    }

    /// Get memories for a specific channel (for !memories command).
    /// Shows all users' memories in the channel.
    pub async fn get_channel_memories(
        &self,
        channel_id: &str,
        limit: usize,
    ) -> Result<Vec<MemoryRecord>> {
        let conn = self.conn.lock().await;
        let mut stmt = conn.prepare(
            "SELECT id, content, category, importance, strength, access_count
             FROM memories
             WHERE (channel_id = ?1 OR channel_id IS NULL) AND archived_at IS NULL
             ORDER BY updated_at DESC
             LIMIT ?2",
        )?;

        let records = stmt
            .query_map(rusqlite::params![channel_id, limit as i64], |row| {
                Ok(MemoryRecord {
                    id: row.get(0)?,
                    content: row.get(1)?,
                    category: row.get(2)?,
                    importance: row.get(3)?,
                    strength: row.get(4)?,
                    access_count: row.get(5)?,
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;

        Ok(records)
    }

    /// Check if a user has ever sent a message.
    pub async fn is_new_user(&self, sender: &str) -> Result<bool> {
        let conn = self.conn.lock().await;
        let count: i64 = conn.query_row(
            "SELECT COUNT(*) FROM messages WHERE sender = ?1 AND role = 'user' LIMIT 1",
            rusqlite::params![sender],
            |row| row.get(0),
        )?;
        Ok(count == 0)
    }

    // ── Conversation Summaries ───────────────────────────────────────

    /// Get the cached conversation summary for a (channel, topic) pair.
    /// Returns (summary_text, last_message_id_covered). NULL topic_id is the
    /// per-channel "general" summary kept for backward compatibility.
    pub async fn get_conversation_summary(
        &self,
        channel_id: &str,
        topic_id: Option<i64>,
    ) -> Result<Option<(String, i64)>> {
        let conn = self.conn.lock().await;
        // SQLite's UNIQUE on (channel_id, topic_id) treats NULL as distinct, so
        // explicit IS-comparison is needed for the legacy NULL row.
        let result = match topic_id {
            Some(tid) => conn.query_row(
                "SELECT summary, last_message_id FROM conversation_summaries
                 WHERE channel_id = ?1 AND topic_id = ?2",
                rusqlite::params![channel_id, tid],
                |row| Ok((row.get::<_, String>(0)?, row.get::<_, i64>(1)?)),
            ),
            None => conn.query_row(
                "SELECT summary, last_message_id FROM conversation_summaries
                 WHERE channel_id = ?1 AND topic_id IS NULL",
                rusqlite::params![channel_id],
                |row| Ok((row.get::<_, String>(0)?, row.get::<_, i64>(1)?)),
            ),
        };
        match result {
            Ok(pair) => Ok(Some(pair)),
            Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
            Err(e) => Err(e.into()),
        }
    }

    /// Save or update the conversation summary for a (channel, topic) pair.
    pub async fn save_conversation_summary(
        &self,
        channel_id: &str,
        topic_id: Option<i64>,
        summary: &str,
        last_message_id: i64,
    ) -> Result<()> {
        let conn = self.conn.lock().await;
        // ON CONFLICT can't reference a NULL-tolerant UNIQUE in SQLite reliably,
        // so do a manual upsert: try update, then insert if zero rows changed.
        let updated = match topic_id {
            Some(tid) => conn.execute(
                "UPDATE conversation_summaries
                    SET summary = ?3, last_message_id = ?4,
                        created_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
                    WHERE channel_id = ?1 AND topic_id = ?2",
                rusqlite::params![channel_id, tid, summary, last_message_id],
            )?,
            None => conn.execute(
                "UPDATE conversation_summaries
                    SET summary = ?2, last_message_id = ?3,
                        created_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
                    WHERE channel_id = ?1 AND topic_id IS NULL",
                rusqlite::params![channel_id, summary, last_message_id],
            )?,
        };
        if updated == 0 {
            conn.execute(
                "INSERT INTO conversation_summaries (channel_id, topic_id, summary, last_message_id)
                 VALUES (?1, ?2, ?3, ?4)",
                rusqlite::params![channel_id, topic_id, summary, last_message_id],
            )?;
        }
        Ok(())
    }

    /// Delete conversation summaries for a channel (all topics) — used by !clear.
    /// Per-topic deletion is intentionally not exposed: !clear is a channel-wide
    /// reset action.
    pub async fn delete_conversation_summary(&self, channel_id: &str) -> Result<()> {
        let conn = self.conn.lock().await;
        conn.execute(
            "DELETE FROM conversation_summaries WHERE channel_id = ?1",
            rusqlite::params![channel_id],
        )?;
        Ok(())
    }

    /// Count messages in a (channel, topic). Topic None → channel-wide count.
    /// Used by retrieval to decide whether older messages exist beyond the
    /// recent-N window and a summary should be generated.
    pub async fn count_topic_messages(
        &self,
        channel_id: &str,
        topic_id: Option<i64>,
        after: Option<&str>,
    ) -> Result<i64> {
        let conn = self.conn.lock().await;
        let mut where_clauses = vec!["channel_id = ?1".to_string()];
        let mut params: Vec<Box<dyn rusqlite::ToSql>> = vec![Box::new(channel_id.to_string())];
        if let Some(tid) = topic_id {
            where_clauses.push(format!("topic_id = ?{}", params.len() + 1));
            params.push(Box::new(tid));
        }
        if let Some(after_ts) = after {
            where_clauses.push(format!("created_at > ?{}", params.len() + 1));
            params.push(Box::new(after_ts.to_string()));
        }
        let sql = format!(
            "SELECT COUNT(*) FROM messages WHERE {}",
            where_clauses.join(" AND ")
        );
        let param_refs: Vec<&dyn rusqlite::ToSql> = params.iter().map(|b| b.as_ref()).collect();
        conn.query_row(&sql, rusqlite::params_from_iter(param_refs.iter()), |row| row.get(0))
            .map_err(Into::into)
    }

    /// Channel-wide count, kept for callers (maintenance worker) that don't
    /// care about topic scoping. Thin wrapper over count_topic_messages.
    pub async fn count_channel_messages(
        &self,
        channel_id: &str,
        after: Option<&str>,
    ) -> Result<i64> {
        self.count_topic_messages(channel_id, None, after).await
    }

    /// Get messages older than a given ID, for summarization.
    /// Returns messages ordered oldest-first. `topic_id` (when Some) restricts
    /// to that topic so the summary stays coherent with the topic's history.
    pub async fn get_messages_before(
        &self,
        channel_id: &str,
        topic_id: Option<i64>,
        before_id: i64,
        after: Option<&str>,
        limit: usize,
    ) -> Result<Vec<TimestampedMessage>> {
        let conn = self.conn.lock().await;
        let mut where_clauses = vec!["channel_id = ?1".to_string(), "id < ?2".to_string()];
        let mut params: Vec<Box<dyn rusqlite::ToSql>> = vec![
            Box::new(channel_id.to_string()),
            Box::new(before_id),
        ];
        if let Some(tid) = topic_id {
            where_clauses.push(format!("topic_id = ?{}", params.len() + 1));
            params.push(Box::new(tid));
        }
        if let Some(after_ts) = after {
            where_clauses.push(format!("created_at > ?{}", params.len() + 1));
            params.push(Box::new(after_ts.to_string()));
        }
        let limit_idx = params.len() + 1;
        params.push(Box::new(limit as i64));
        let sql = format!(
            "SELECT id, role, content, created_at FROM messages WHERE {}
             ORDER BY id DESC LIMIT ?{}",
            where_clauses.join(" AND "),
            limit_idx
        );
        let mut stmt = conn.prepare(&sql)?;
        let param_refs: Vec<&dyn rusqlite::ToSql> = params.iter().map(|b| b.as_ref()).collect();
        let mut rows: Vec<TimestampedMessage> = stmt
            .query_map(rusqlite::params_from_iter(param_refs.iter()), |row| {
                Ok(TimestampedMessage {
                    id: row.get(0)?,
                    role: row.get(1)?,
                    content: row.get(2)?,
                    created_at: row.get(3)?,
                    source: "conversation".to_string(),
                    tool_calls: None,
                    tool_call_id: None,
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        rows.reverse();
        Ok(rows)
    }

    pub async fn stats(&self) -> Result<MemoryStats> {
        let conn = self.conn.lock().await;
        let total_messages: i64 =
            conn.query_row("SELECT COUNT(*) FROM messages", [], |row| row.get(0))?;
        let total_memories: i64 = conn.query_row(
            "SELECT COUNT(*) FROM memories WHERE archived_at IS NULL",
            [],
            |row| row.get(0),
        )?;
        let archived_memories: i64 = conn.query_row(
            "SELECT COUNT(*) FROM memories WHERE archived_at IS NOT NULL",
            [],
            |row| row.get(0),
        )?;
        let active_channels: i64 = conn.query_row(
            "SELECT COUNT(DISTINCT channel_id) FROM messages",
            [],
            |row| row.get(0),
        )?;
        Ok(MemoryStats {
            total_messages,
            total_memories,
            archived_memories,
            active_channels,
        })
    }

    // ── Maintenance (Phase 2) ───────────────────────────────────────

    /// Get all distinct channel IDs that have messages.
    pub async fn get_active_channels(&self) -> Result<Vec<String>> {
        let conn = self.conn.lock().await;
        let mut stmt = conn.prepare("SELECT DISTINCT channel_id FROM messages")?;
        let channels = stmt
            .query_map([], |row| row.get(0))?
            .collect::<std::result::Result<Vec<String>, _>>()?;
        Ok(channels)
    }

    /// Get messages after a given ID for a channel (for episodic summarization).
    pub async fn get_messages_since(
        &self,
        channel_id: &str,
        after_id: i64,
    ) -> Result<Vec<MessageWithId>> {
        let conn = self.conn.lock().await;
        let mut stmt = conn.prepare(
            "SELECT id, sender, role, content, created_at FROM messages
             WHERE channel_id = ?1 AND id > ?2
             ORDER BY id ASC",
        )?;
        let messages = stmt
            .query_map(rusqlite::params![channel_id, after_id], |row| {
                Ok(MessageWithId {
                    id: row.get(0)?,
                    sender: row.get(1)?,
                    role: row.get(2)?,
                    content: row.get(3)?,
                    created_at: row.get(4)?,
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(messages)
    }

    /// Get all messages for a channel (for loading conversations in TUI sidebar).
    pub async fn get_all_messages(&self, channel_id: &str) -> Result<Vec<MessageWithId>> {
        self.get_messages_since(channel_id, 0).await
    }

    /// Get up to `limit` of the most recent messages for a channel created at or
    /// after `since_iso` (UTC ISO-8601), returned oldest-first. Backs the nightly
    /// dream-consolidation pass, which reflects over the last day's raw exchanges.
    pub async fn get_messages_since_timestamp(
        &self,
        channel_id: &str,
        since_iso: &str,
        limit: usize,
    ) -> Result<Vec<MessageWithId>> {
        let conn = self.conn.lock().await;
        // Inner query takes the newest `limit` rows since the cutoff; outer
        // re-sorts ascending so the LLM reads them in chronological order.
        let mut stmt = conn.prepare(
            "SELECT id, sender, role, content, created_at FROM (
                 SELECT id, sender, role, content, created_at FROM messages
                 WHERE channel_id = ?1 AND created_at >= ?2
                 ORDER BY id DESC LIMIT ?3
             ) ORDER BY id ASC",
        )?;
        let messages = stmt
            .query_map(rusqlite::params![channel_id, since_iso, limit as i64], |row| {
                Ok(MessageWithId {
                    id: row.get(0)?,
                    sender: row.get(1)?,
                    role: row.get(2)?,
                    content: row.get(3)?,
                    created_at: row.get(4)?,
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(messages)
    }

    /// Delete all messages after a given ID in a channel (for rewind).
    pub async fn delete_messages_after(&self, channel_id: &str, after_id: i64) -> Result<usize> {
        let conn = self.conn.lock().await;
        let count = conn.execute(
            "DELETE FROM messages WHERE channel_id = ?1 AND id > ?2",
            rusqlite::params![channel_id, after_id],
        )?;
        Ok(count)
    }

    /// Copy messages up to a given ID into a new channel (for forking conversations).
    pub async fn copy_messages_to_channel(
        &self,
        from_channel: &str,
        to_channel: &str,
        up_to_id: i64,
    ) -> Result<usize> {
        let conn = self.conn.lock().await;
        let count = conn.execute(
            "INSERT INTO messages (channel_id, sender, role, content, created_at)
             SELECT ?2, sender, role, content, created_at
             FROM messages
             WHERE channel_id = ?1 AND id <= ?3
             ORDER BY id ASC",
            rusqlite::params![from_channel, to_channel, up_to_id],
        )?;
        Ok(count)
    }

    /// List distinct channel IDs matching a prefix (for discovering conversation forks).
    pub async fn get_channels_like(&self, prefix: &str) -> Result<Vec<String>> {
        let conn = self.conn.lock().await;
        let pattern = format!("{prefix}%");
        let mut stmt = conn.prepare(
            "SELECT DISTINCT channel_id FROM messages WHERE channel_id LIKE ?1 ORDER BY channel_id ASC",
        )?;
        let channels = stmt
            .query_map(rusqlite::params![pattern], |row| row.get(0))?
            .collect::<std::result::Result<Vec<String>, _>>()?;
        Ok(channels)
    }

    /// Get maintenance state for a channel, creating default if not exists.
    pub async fn get_maintenance_state(&self, channel_id: &str) -> Result<MaintenanceState> {
        let conn = self.conn.lock().await;
        let result = conn.query_row(
            "SELECT channel_id, last_episode_message_id, last_consolidation, last_decay, last_dream
             FROM maintenance_state WHERE channel_id = ?1",
            rusqlite::params![channel_id],
            |row| {
                Ok(MaintenanceState {
                    channel_id: row.get(0)?,
                    last_episode_message_id: row.get(1)?,
                    last_consolidation: row.get(2)?,
                    last_decay: row.get(3)?,
                    last_dream: row.get(4)?,
                })
            },
        );

        match result {
            Ok(state) => Ok(state),
            Err(rusqlite::Error::QueryReturnedNoRows) => Ok(MaintenanceState {
                channel_id: channel_id.to_string(),
                last_episode_message_id: 0,
                last_consolidation: None,
                last_decay: None,
                last_dream: None,
            }),
            Err(e) => Err(e.into()),
        }
    }

    /// Update maintenance state for a channel (upsert).
    pub async fn update_maintenance_state(&self, state: &MaintenanceState) -> Result<()> {
        let conn = self.conn.lock().await;
        conn.execute(
            "INSERT INTO maintenance_state (channel_id, last_episode_message_id, last_consolidation, last_decay, last_dream)
             VALUES (?1, ?2, ?3, ?4, ?5)
             ON CONFLICT(channel_id) DO UPDATE SET
                last_episode_message_id = excluded.last_episode_message_id,
                last_consolidation = excluded.last_consolidation,
                last_decay = excluded.last_decay,
                last_dream = excluded.last_dream",
            rusqlite::params![
                state.channel_id,
                state.last_episode_message_id,
                state.last_consolidation,
                state.last_decay,
                state.last_dream,
            ],
        )?;
        Ok(())
    }

    /// Read a value from the generic runtime key-value store (v29). Returns
    /// `None` when the key is absent. Used for small persisted agent state such
    /// as the active persona overlay (`active_persona`).
    pub async fn get_kv(&self, key: &str) -> Result<Option<String>> {
        let conn = self.conn.lock().await;
        let result = conn.query_row(
            "SELECT value FROM runtime_kv WHERE key = ?1",
            rusqlite::params![key],
            |row| row.get::<_, String>(0),
        );
        match result {
            Ok(value) => Ok(Some(value)),
            Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
            Err(e) => Err(e.into()),
        }
    }

    /// Upsert a value into the generic runtime key-value store (v29).
    pub async fn set_kv(&self, key: &str, value: &str) -> Result<()> {
        let conn = self.conn.lock().await;
        conn.execute(
            "INSERT INTO runtime_kv (key, value, updated_at)
             VALUES (?1, ?2, strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
             ON CONFLICT(key) DO UPDATE SET
                value = excluded.value,
                updated_at = excluded.updated_at",
            rusqlite::params![key, value],
        )?;
        Ok(())
    }

    /// Delete a key from the generic runtime key-value store (v29). No-op when
    /// the key is absent.
    pub async fn delete_kv(&self, key: &str) -> Result<()> {
        let conn = self.conn.lock().await;
        conn.execute("DELETE FROM runtime_kv WHERE key = ?1", rusqlite::params![key])?;
        Ok(())
    }

    /// Get active (non-archived) memories for a channel and user, for consolidation.
    pub async fn get_active_channel_memories(
        &self,
        channel_id: &str,
        user_id: Option<&str>,
    ) -> Result<Vec<MemoryRecord>> {
        let conn = self.conn.lock().await;
        let mut stmt = conn.prepare(
            "SELECT id, content, category, importance, strength, access_count
             FROM memories
             WHERE (channel_id = ?1 OR channel_id IS NULL)
               AND (user_id = ?2 OR user_id IS NULL)
               AND archived_at IS NULL
             ORDER BY importance DESC",
        )?;
        let records = stmt
            .query_map(rusqlite::params![channel_id, user_id], |row| {
                Ok(MemoryRecord {
                    id: row.get(0)?,
                    content: row.get(1)?,
                    category: row.get(2)?,
                    importance: row.get(3)?,
                    strength: row.get(4)?,
                    access_count: row.get(5)?,
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(records)
    }

    /// Merge multiple memories into one. Archives the originals, inserts merged result.
    pub async fn merge_memories(
        &self,
        channel_id: Option<&str>,
        user_id: Option<&str>,
        source_ids: &[i64],
        content: &str,
        category: &str,
        importance: f64,
    ) -> Result<i64> {
        let conn = self.conn.lock().await;
        let source_json = serde_json::to_string(source_ids)?;

        // Archive originals
        let placeholders: Vec<String> = source_ids.iter().map(|_| "?".to_string()).collect();
        let sql = format!(
            "UPDATE memories SET archived_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
             WHERE id IN ({})",
            placeholders.join(", ")
        );
        let params: Vec<Box<dyn rusqlite::types::ToSql>> = source_ids
            .iter()
            .map(|id| Box::new(*id) as Box<dyn rusqlite::types::ToSql>)
            .collect();
        conn.execute(&sql, rusqlite::params_from_iter(params.iter().map(|p| p.as_ref())))?;

        // Insert merged memory with provenance
        conn.execute(
            "INSERT INTO memories (channel_id, user_id, content, category, importance, source_ids)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            rusqlite::params![channel_id, user_id, content, category, importance, source_json],
        )?;
        Ok(conn.last_insert_rowid())
    }

    /// Batch-update memory strengths and archive those below threshold.
    pub async fn apply_decay_batch(
        &self,
        updates: &[(i64, f64)],
        archive_ids: &[i64],
    ) -> Result<DecayResult> {
        let conn = self.conn.lock().await;

        for (id, new_strength) in updates {
            conn.execute(
                "UPDATE memories SET strength = ?1 WHERE id = ?2",
                rusqlite::params![new_strength, id],
            )?;
        }

        for id in archive_ids {
            conn.execute(
                "UPDATE memories SET archived_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
                 WHERE id = ?1",
                rusqlite::params![id],
            )?;
        }

        Ok(DecayResult {
            updated: updates.len(),
            archived: archive_ids.len(),
        })
    }

    /// Get memories at risk of decay (low strength, not archived).
    pub async fn get_weak_memories(
        &self,
        channel_id: &str,
        threshold: f64,
        limit: usize,
    ) -> Result<Vec<MemoryRecord>> {
        let conn = self.conn.lock().await;
        let mut stmt = conn.prepare(
            "SELECT id, content, category, importance, strength, access_count
             FROM memories
             WHERE (channel_id = ?1 OR channel_id IS NULL)
               AND archived_at IS NULL AND strength < ?2
             ORDER BY strength ASC
             LIMIT ?3",
        )?;
        let records = stmt
            .query_map(rusqlite::params![channel_id, threshold, limit as i64], |row| {
                Ok(MemoryRecord {
                    id: row.get(0)?,
                    content: row.get(1)?,
                    category: row.get(2)?,
                    importance: row.get(3)?,
                    strength: row.get(4)?,
                    access_count: row.get(5)?,
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(records)
    }

    /// Get archived memories (for !graveyard command).
    pub async fn get_archived_memories(
        &self,
        channel_id: &str,
        limit: usize,
    ) -> Result<Vec<MemoryRecord>> {
        let conn = self.conn.lock().await;
        let mut stmt = conn.prepare(
            "SELECT id, content, category, importance, strength, access_count
             FROM memories
             WHERE (channel_id = ?1 OR channel_id IS NULL)
               AND archived_at IS NOT NULL
             ORDER BY archived_at DESC
             LIMIT ?2",
        )?;
        let records = stmt
            .query_map(rusqlite::params![channel_id, limit as i64], |row| {
                Ok(MemoryRecord {
                    id: row.get(0)?,
                    content: row.get(1)?,
                    category: row.get(2)?,
                    importance: row.get(3)?,
                    strength: row.get(4)?,
                    access_count: row.get(5)?,
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(records)
    }

    // ── Embeddings (Phase 3) ─────────────────────────────────────────

    /// Insert or replace an embedding for a memory.
    pub async fn upsert_embedding(&self, memory_id: i64, embedding: &[f32]) -> Result<()> {
        let conn = self.conn.lock().await;
        // Delete existing first (vec0 doesn't support ON CONFLICT)
        conn.execute(
            "DELETE FROM vec_memories WHERE memory_id = ?1",
            rusqlite::params![memory_id],
        )?;
        conn.execute(
            "INSERT INTO vec_memories (memory_id, embedding) VALUES (?1, ?2)",
            rusqlite::params![memory_id, embedding.as_bytes()],
        )?;
        Ok(())
    }

    /// Retrieve the embedding vector for a memory, if one exists.
    pub async fn get_embedding(&self, memory_id: i64) -> Result<Option<Vec<f32>>> {
        let conn = self.conn.lock().await;
        let mut stmt = conn.prepare(
            "SELECT embedding FROM vec_memories WHERE memory_id = ?1",
        )?;
        let result = stmt.query_row(rusqlite::params![memory_id], |row| {
            let bytes: Vec<u8> = row.get(0)?;
            Ok(bytes)
        });
        match result {
            Ok(bytes) => {
                // Reinterpret &[u8] as &[f32]
                let floats: Vec<f32> = bytes
                    .chunks_exact(4)
                    .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
                    .collect();
                Ok(Some(floats))
            }
            Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
            Err(e) => Err(e.into()),
        }
    }

    /// Delete an embedding (when archiving a memory).
    pub async fn delete_embedding(&self, memory_id: i64) -> Result<()> {
        let conn = self.conn.lock().await;
        conn.execute(
            "DELETE FROM vec_memories WHERE memory_id = ?1",
            rusqlite::params![memory_id],
        )?;
        Ok(())
    }

    /// KNN vector search — returns (memory_id, distance) pairs.
    pub async fn search_memories_vector(
        &self,
        query_embedding: &[f32],
        limit: usize,
    ) -> Result<Vec<(i64, f64)>> {
        let conn = self.conn.lock().await;
        let mut stmt = conn.prepare(
            "SELECT v.memory_id, v.distance
             FROM vec_memories v
             WHERE v.embedding MATCH ?1
               AND k = ?2",
        )?;
        let results = stmt
            .query_map(
                rusqlite::params![query_embedding.as_bytes(), limit as i64],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )?
            .collect::<std::result::Result<Vec<(i64, f64)>, _>>()?;
        Ok(results)
    }

    /// Hybrid search: FTS5 + vector, blended via Reciprocal Rank Fusion.
    pub async fn search_memories_hybrid(
        &self,
        fts_query: &str,
        user_id: Option<&str>,
        query_embedding: &[f32],
        limit: usize,
    ) -> Result<Vec<MemoryRecord>> {
        use std::collections::HashMap;

        const RRF_K: f64 = 60.0;
        let candidate_limit = limit * 3;

        // FTS5 results (already strength-weighted, user-scoped)
        let fts_results = self.search_memories_fts(fts_query, user_id, candidate_limit).await?;

        // Vector results
        let vec_results = self
            .search_memories_vector(query_embedding, candidate_limit)
            .await?;

        // RRF scoring: score = 1/(k+rank_fts) + 1/(k+rank_vec)
        let mut scores: HashMap<i64, f64> = HashMap::new();

        for (rank, record) in fts_results.iter().enumerate() {
            *scores.entry(record.id).or_default() += 1.0 / (RRF_K + rank as f64);
        }

        for (rank, (memory_id, _distance)) in vec_results.iter().enumerate() {
            *scores.entry(*memory_id).or_default() += 1.0 / (RRF_K + rank as f64);
        }

        // Sort by RRF score descending
        let mut ranked: Vec<(i64, f64)> = scores.into_iter().collect();
        ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        // Fetch full MemoryRecord for top results
        // First build a lookup from FTS results
        let fts_map: HashMap<i64, &MemoryRecord> =
            fts_results.iter().map(|r| (r.id, r)).collect();

        let mut results: Vec<MemoryRecord> = Vec::new();
        for (id, _score) in ranked.iter().take(limit) {
            if let Some(record) = fts_map.get(id) {
                results.push((*record).clone());
            } else {
                // Memory found by vector but not FTS — fetch it (with scope check)
                if let Ok(Some(record)) = self.get_memory_by_id_scoped(*id, user_id).await {
                    results.push(record);
                }
            }
        }

        Ok(results)
    }

    /// Fetch a single memory by ID.
    pub async fn get_memory_by_id(&self, id: i64) -> Result<Option<MemoryRecord>> {
        let conn = self.conn.lock().await;
        let result = conn.query_row(
            "SELECT id, content, category, importance, strength, access_count
             FROM memories WHERE id = ?1 AND archived_at IS NULL",
            rusqlite::params![id],
            |row| {
                Ok(MemoryRecord {
                    id: row.get(0)?,
                    content: row.get(1)?,
                    category: row.get(2)?,
                    importance: row.get(3)?,
                    strength: row.get(4)?,
                    access_count: row.get(5)?,
                })
            },
        );

        match result {
            Ok(record) => Ok(Some(record)),
            Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
            Err(e) => Err(e.into()),
        }
    }

    /// Fetch a single memory by ID, respecting user scope.
    pub async fn get_memory_by_id_scoped(&self, id: i64, user_id: Option<&str>) -> Result<Option<MemoryRecord>> {
        let conn = self.conn.lock().await;
        let result = conn.query_row(
            "SELECT id, content, category, importance, strength, access_count
             FROM memories WHERE id = ?1 AND archived_at IS NULL
               AND (
                   scope = 'global'
                   OR scope = 'room'
                   OR (scope = 'personal' AND user_id IS NOT NULL AND user_id = ?2)
               )",
            rusqlite::params![id, user_id],
            |row| {
                Ok(MemoryRecord {
                    id: row.get(0)?,
                    content: row.get(1)?,
                    category: row.get(2)?,
                    importance: row.get(3)?,
                    strength: row.get(4)?,
                    access_count: row.get(5)?,
                })
            },
        );

        match result {
            Ok(record) => Ok(Some(record)),
            Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
            Err(e) => Err(e.into()),
        }
    }

    /// Batch-fetch `created_at` for a set of memory IDs. Drives the relative
    /// age label rendered into each `## Relevant Memories` bullet so the LLM
    /// can prefer fresh facts over stale ones when two contradict (the Odin
    /// "is down" / "is up" case 2026-05-29 was the motivating bug).
    pub async fn get_memory_timestamps(
        &self,
        ids: &[i64],
    ) -> Result<std::collections::HashMap<i64, String>> {
        if ids.is_empty() {
            return Ok(std::collections::HashMap::new());
        }
        let conn = self.conn.lock().await;
        // Build "?1, ?2, …" placeholder list. ids.len() is small (≤ ~50 in
        // practice, bounded by the upstream memory injection cap), so well
        // within sqlite's parameter limit.
        let placeholders: String = (1..=ids.len())
            .map(|i| format!("?{i}"))
            .collect::<Vec<_>>()
            .join(",");
        let sql = format!(
            "SELECT id, created_at FROM memories WHERE id IN ({placeholders})"
        );
        let params: Vec<&dyn rusqlite::ToSql> =
            ids.iter().map(|i| i as &dyn rusqlite::ToSql).collect();
        let mut stmt = conn.prepare(&sql)?;
        let rows = stmt
            .query_map(rusqlite::params_from_iter(params.iter()), |row| {
                Ok((row.get::<_, i64>(0)?, row.get::<_, String>(1)?))
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows.into_iter().collect())
    }

    /// Get memory IDs that don't have embeddings yet (for backfill).
    pub async fn get_unembedded_memories(&self, limit: usize) -> Result<Vec<(i64, String)>> {
        let conn = self.conn.lock().await;
        let mut stmt = conn.prepare(
            "SELECT m.id, m.content
             FROM memories m
             LEFT JOIN vec_memories v ON m.id = v.memory_id
             WHERE v.memory_id IS NULL AND m.archived_at IS NULL
             LIMIT ?1",
        )?;
        let rows = stmt
            .query_map(rusqlite::params![limit as i64], |row| {
                Ok((row.get(0)?, row.get(1)?))
            })?
            .collect::<std::result::Result<Vec<(i64, String)>, _>>()?;
        Ok(rows)
    }

    /// Count embedded vs total active memories (for !status).
    pub async fn embedding_stats(&self) -> Result<(i64, i64)> {
        let conn = self.conn.lock().await;
        let total: i64 = conn.query_row(
            "SELECT COUNT(*) FROM memories WHERE archived_at IS NULL",
            [],
            |row| row.get(0),
        )?;
        let embedded: i64 = conn.query_row(
            "SELECT COUNT(*) FROM vec_memories v
             JOIN memories m ON v.memory_id = m.id
             WHERE m.archived_at IS NULL",
            [],
            |row| row.get(0),
        )?;
        Ok((embedded, total))
    }

    // ── Links (Phase 4) ──────────────────────────────────────────────

    /// Insert a single link, ignoring duplicates.
    pub async fn insert_link(
        &self,
        source_id: i64,
        target_id: i64,
        link_type: &str,
        strength: f64,
    ) -> Result<()> {
        let conn = self.conn.lock().await;
        conn.execute(
            "INSERT OR IGNORE INTO memory_links (source_id, target_id, link_type, strength)
             VALUES (?1, ?2, ?3, ?4)",
            rusqlite::params![source_id, target_id, link_type, strength],
        )?;
        Ok(())
    }

    /// Batch-insert links, ignoring duplicates.
    pub async fn insert_links_batch(
        &self,
        links: &[(i64, i64, &str, f64)],
    ) -> Result<usize> {
        if links.is_empty() {
            return Ok(0);
        }
        let conn = self.conn.lock().await;
        let mut count = 0;
        for (src, tgt, lt, str_) in links {
            count += conn.execute(
                "INSERT OR IGNORE INTO memory_links (source_id, target_id, link_type, strength)
                 VALUES (?1, ?2, ?3, ?4)",
                rusqlite::params![src, tgt, lt, str_],
            )?;
        }
        Ok(count)
    }

    /// Get memory IDs linked to the given set (1-hop, both directions).
    /// Excludes IDs already in the input set and archived memories.
    pub async fn get_linked_memory_ids(
        &self,
        memory_ids: &[i64],
        limit: usize,
    ) -> Result<Vec<i64>> {
        if memory_ids.is_empty() {
            return Ok(Vec::new());
        }
        let conn = self.conn.lock().await;
        let ph: String = memory_ids.iter().map(|_| "?").collect::<Vec<_>>().join(",");
        let sql = format!(
            "SELECT DISTINCT linked_id FROM (
                 SELECT target_id AS linked_id FROM memory_links WHERE source_id IN ({ph})
                 UNION
                 SELECT source_id AS linked_id FROM memory_links WHERE target_id IN ({ph})
             )
             WHERE linked_id NOT IN ({ph})
               AND linked_id IN (SELECT id FROM memories WHERE archived_at IS NULL)
             LIMIT ?"
        );
        let mut params: Vec<Box<dyn rusqlite::types::ToSql>> = Vec::new();
        for _ in 0..3 {
            for id in memory_ids {
                params.push(Box::new(*id));
            }
        }
        params.push(Box::new(limit as i64));

        let mut stmt = conn.prepare(&sql)?;
        let rows = stmt
            .query_map(
                rusqlite::params_from_iter(params.iter().map(|p| p.as_ref())),
                |row| row.get(0),
            )?
            .collect::<std::result::Result<Vec<i64>, _>>()?;
        Ok(rows)
    }

    /// Get all links touching a specific memory (for !links command).
    pub async fn get_links_for_memory(&self, memory_id: i64) -> Result<Vec<MemoryLink>> {
        let conn = self.conn.lock().await;
        let mut stmt = conn.prepare(
            "SELECT id, source_id, target_id, link_type, strength
             FROM memory_links
             WHERE source_id = ?1 OR target_id = ?1
             ORDER BY strength DESC",
        )?;
        let links = stmt
            .query_map(rusqlite::params![memory_id], |row| {
                Ok(MemoryLink {
                    id: row.get(0)?,
                    source_id: row.get(1)?,
                    target_id: row.get(2)?,
                    link_type: row.get(3)?,
                    strength: row.get(4)?,
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(links)
    }

    /// Remove links where either endpoint is archived.
    pub async fn cleanup_links_for_archived(&self) -> Result<usize> {
        let conn = self.conn.lock().await;
        let deleted = conn.execute(
            "DELETE FROM memory_links WHERE
             source_id IN (SELECT id FROM memories WHERE archived_at IS NOT NULL)
             OR target_id IN (SELECT id FROM memories WHERE archived_at IS NOT NULL)",
            [],
        )?;
        Ok(deleted)
    }

    /// Total link count for !status.
    pub async fn link_count(&self) -> Result<i64> {
        let conn = self.conn.lock().await;
        conn.query_row("SELECT COUNT(*) FROM memory_links", [], |row| row.get(0))
            .map_err(Into::into)
    }

    /// Get all active memory embeddings (for semantic link discovery).
    pub async fn get_all_active_embeddings(&self) -> Result<Vec<(i64, Vec<f32>)>> {
        let conn = self.conn.lock().await;
        let mut stmt = conn.prepare(
            "SELECT v.memory_id, v.embedding
             FROM vec_memories v
             JOIN memories m ON v.memory_id = m.id
             WHERE m.archived_at IS NULL",
        )?;
        let rows = stmt
            .query_map([], |row| {
                let id: i64 = row.get(0)?;
                let raw: Vec<u8> = row.get(1)?;
                let floats: Vec<f32> = raw
                    .chunks_exact(4)
                    .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
                    .collect();
                Ok((id, floats))
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    /// Get existing semantic link pairs (to avoid re-checking).
    pub async fn get_existing_semantic_pairs(
        &self,
    ) -> Result<std::collections::HashSet<(i64, i64)>> {
        let conn = self.conn.lock().await;
        let mut stmt = conn.prepare(
            "SELECT source_id, target_id FROM memory_links WHERE link_type = 'semantic'",
        )?;
        let pairs = stmt
            .query_map([], |row| {
                Ok((row.get::<_, i64>(0)?, row.get::<_, i64>(1)?))
            })?
            .collect::<std::result::Result<std::collections::HashSet<_>, _>>()?;
        Ok(pairs)
    }

    /// Get all active memories with their last_accessed/created_at for decay calculation.
    pub async fn get_memories_for_decay(
        &self,
        channel_id: &str,
    ) -> Result<Vec<(i64, f64, Option<String>, String)>> {
        let conn = self.conn.lock().await;
        let mut stmt = conn.prepare(
            "SELECT id, strength, last_accessed, created_at
             FROM memories
             WHERE (channel_id = ?1 OR channel_id IS NULL) AND archived_at IS NULL
               AND importance < 1.0",
        )?;
        let rows = stmt
            .query_map(rusqlite::params![channel_id], |row| {
                Ok((
                    row.get::<_, i64>(0)?,
                    row.get::<_, f64>(1)?,
                    row.get::<_, Option<String>>(2)?,
                    row.get::<_, String>(3)?,
                ))
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    // ── Skills (procedural memory, v0.8.0) ──────────────────────────

    /// Insert a brand-new skill (after the extraction worker has confirmed it
    /// isn't a Jaccard-duplicate of an existing one). Returns the new id.
    pub async fn insert_skill(
        &self,
        name: &str,
        when_to_use: &str,
        steps_json: &str,
        tools_used_json: &str,
        scope: &str,
        user_id: Option<&str>,
    ) -> Result<i64> {
        let conn = self.conn.lock().await;
        conn.execute(
            "INSERT INTO skills (name, when_to_use, steps, tools_used, scope, user_id)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            rusqlite::params![name, when_to_use, steps_json, tools_used_json, scope, user_id],
        )
        .context("Failed to insert skill")?;
        Ok(conn.last_insert_rowid())
    }

    /// List active skills that have no row in `vec_skills` — i.e. their
    /// embedding needs to be (re)generated. Drives the startup backfill in
    /// the skill_extraction worker after the v22→v23 migration wiped
    /// vec_skills to force re-embedding with the new tools_used-aware text.
    pub async fn list_skills_needing_embedding(&self) -> Result<Vec<SkillRecord>> {
        let conn = self.conn.lock().await;
        let mut stmt = conn.prepare(
            "SELECT s.id, s.name, s.when_to_use, s.steps, s.tools_used,
                    s.success_count, s.use_count, s.last_used_at, s.created_at, s.scope
             FROM skills s
             LEFT JOIN vec_skills v ON v.skill_id = s.id
             WHERE s.archived_at IS NULL AND v.skill_id IS NULL
             ORDER BY s.id",
        )?;
        let rows = stmt
            .query_map([], |row| {
                Ok(SkillRecord {
                    id: row.get(0)?,
                    name: row.get(1)?,
                    when_to_use: row.get(2)?,
                    steps: row.get(3)?,
                    tools_used: row.get(4)?,
                    success_count: row.get(5)?,
                    use_count: row.get(6)?,
                    last_used_at: row.get(7)?,
                    created_at: row.get(8)?,
                    scope: row.get(9)?,
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    /// List active (non-archived) skills, ranked by combined success+use counts.
    /// Used by `!skills` for the dashboard view.
    pub async fn list_active_skills(&self, limit: usize) -> Result<Vec<SkillRecord>> {
        let conn = self.conn.lock().await;
        let mut stmt = conn.prepare(
            "SELECT id, name, when_to_use, steps, tools_used, success_count,
                    use_count, last_used_at, created_at, scope
             FROM skills
             WHERE archived_at IS NULL
             ORDER BY (success_count + use_count) DESC, last_used_at DESC NULLS LAST
             LIMIT ?1",
        )?;
        let rows = stmt
            .query_map(rusqlite::params![limit as i64], |row| {
                Ok(SkillRecord {
                    id: row.get(0)?,
                    name: row.get(1)?,
                    when_to_use: row.get(2)?,
                    steps: row.get(3)?,
                    tools_used: row.get(4)?,
                    success_count: row.get(5)?,
                    use_count: row.get(6)?,
                    last_used_at: row.get(7)?,
                    created_at: row.get(8)?,
                    scope: row.get(9)?,
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    /// Look up a single skill by id.
    pub async fn get_skill(&self, id: i64) -> Result<Option<SkillRecord>> {
        let conn = self.conn.lock().await;
        let result = conn.query_row(
            "SELECT id, name, when_to_use, steps, tools_used, success_count,
                    use_count, last_used_at, created_at, scope
             FROM skills WHERE id = ?1 AND archived_at IS NULL",
            rusqlite::params![id],
            |row| {
                Ok(SkillRecord {
                    id: row.get(0)?,
                    name: row.get(1)?,
                    when_to_use: row.get(2)?,
                    steps: row.get(3)?,
                    tools_used: row.get(4)?,
                    success_count: row.get(5)?,
                    use_count: row.get(6)?,
                    last_used_at: row.get(7)?,
                    created_at: row.get(8)?,
                    scope: row.get(9)?,
                })
            },
        );
        match result {
            Ok(s) => Ok(Some(s)),
            Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
            Err(e) => Err(e.into()),
        }
    }

    /// Find an existing skill whose name overlaps the candidate (Jaccard ≥ 0.5).
    /// Used by the extraction worker to dedup before insert. Cheap — only scans
    /// active skills, which should stay in the low hundreds at most.
    pub async fn find_similar_skill_by_name(&self, name: &str) -> Result<Option<SkillRecord>> {
        let active = self.list_active_skills(500).await?;
        Ok(active.into_iter().find(|s| skill_name_jaccard(&s.name, name) >= 0.5))
    }

    /// Update an existing skill's tools_used JSON. Called when a dedup hit
    /// brings new tool names that weren't in the original signature; the
    /// caller re-embeds so KNN retrieval reflects the broader workflow shape.
    pub async fn update_skill_tools(&self, id: i64, tools_used_json: &str) -> Result<()> {
        let conn = self.conn.lock().await;
        conn.execute(
            "UPDATE skills
                SET tools_used = ?2,
                    updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
                WHERE id = ?1",
            rusqlite::params![id, tools_used_json],
        )?;
        Ok(())
    }

    /// Bump success_count when an extraction job dedups into an existing skill.
    pub async fn bump_skill_success(&self, id: i64) -> Result<()> {
        let conn = self.conn.lock().await;
        conn.execute(
            "UPDATE skills
                SET success_count = success_count + 1,
                    updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
                WHERE id = ?1",
            rusqlite::params![id],
        )?;
        Ok(())
    }

    /// Bump use_count + last_used_at when a skill is surfaced as a hint.
    pub async fn bump_skill_use(&self, id: i64) -> Result<()> {
        let conn = self.conn.lock().await;
        conn.execute(
            "UPDATE skills
                SET use_count = use_count + 1,
                    last_used_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
                WHERE id = ?1",
            rusqlite::params![id],
        )?;
        Ok(())
    }

    /// Soft-archive a skill via `!forget-skill`.
    pub async fn archive_skill(&self, id: i64) -> Result<bool> {
        let conn = self.conn.lock().await;
        let n = conn.execute(
            "UPDATE skills
                SET archived_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
                WHERE id = ?1 AND archived_at IS NULL",
            rusqlite::params![id],
        )?;
        Ok(n > 0)
    }

    /// Skills that have never been used and were created before the cutoff.
    /// Used by the curator to archive skills that have sat idle since creation.
    /// Returns `(id, name, created_at, last_used_at)`.
    pub async fn skills_unused_since(
        &self,
        created_before: &str,
    ) -> Result<Vec<(i64, String, String, Option<String>)>> {
        let conn = self.conn.lock().await;
        let mut stmt = conn.prepare(
            "SELECT id, name, created_at, last_used_at
             FROM skills
             WHERE archived_at IS NULL
               AND use_count = 0
               AND created_at < ?1",
        )?;
        let rows = stmt
            .query_map(rusqlite::params![created_before], |row| {
                Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?))
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    /// Skills that have been used at least `min_uses` times but whose
    /// success_count/use_count ratio is below `min_success_rate`. These are
    /// skills the agent keeps reaching for that don't actually work — curator
    /// archives them to stop polluting future surfacings.
    pub async fn skills_low_success(
        &self,
        min_uses: i64,
        min_success_rate: f64,
    ) -> Result<Vec<(i64, String, i64, i64)>> {
        let conn = self.conn.lock().await;
        let mut stmt = conn.prepare(
            "SELECT id, name, success_count, use_count
             FROM skills
             WHERE archived_at IS NULL
               AND use_count >= ?1
               AND (CAST(success_count AS REAL) / CAST(use_count AS REAL)) < ?2",
        )?;
        let rows = stmt
            .query_map(rusqlite::params![min_uses, min_success_rate], |row| {
                Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?))
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    /// Archive multiple skills in one transaction. Returns the number of rows
    /// flipped from active → archived (idempotent: rows already archived are not
    /// double-counted).
    pub async fn archive_skills_batch(&self, ids: &[i64]) -> Result<usize> {
        if ids.is_empty() {
            return Ok(0);
        }
        let mut conn = self.conn.lock().await;
        let tx = conn.transaction()?;
        let mut total = 0;
        {
            let mut stmt = tx.prepare(
                "UPDATE skills
                    SET archived_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
                    WHERE id = ?1 AND archived_at IS NULL",
            )?;
            for id in ids {
                total += stmt.execute(rusqlite::params![id])?;
            }
        }
        tx.commit()?;
        Ok(total)
    }

    // ── User profiles (v0.12 dialectic profile / Honcho-lite) ──────

    /// Upsert a generated dialectic profile for one user. Overwrites any prior
    /// version. `profile_text` is expected to be pre-trimmed to the configured
    /// max_chars cap by the caller.
    pub async fn upsert_user_profile(
        &self,
        user_id: &str,
        profile_text: &str,
        source_memory_count: usize,
    ) -> Result<()> {
        let conn = self.conn.lock().await;
        conn.execute(
            "INSERT INTO user_profiles (user_id, profile_text, source_memory_count, generated_at)
             VALUES (?1, ?2, ?3, strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
             ON CONFLICT(user_id) DO UPDATE SET
                profile_text = excluded.profile_text,
                source_memory_count = excluded.source_memory_count,
                generated_at = excluded.generated_at",
            rusqlite::params![user_id, profile_text, source_memory_count as i64],
        )
        .context("Failed to upsert user profile")?;
        Ok(())
    }

    /// Fetch a user's cached profile. Returns `(profile_text, generated_at, source_memory_count)`.
    pub async fn get_user_profile(
        &self,
        user_id: &str,
    ) -> Result<Option<(String, String, i64)>> {
        let conn = self.conn.lock().await;
        let row = conn
            .query_row(
                "SELECT profile_text, generated_at, source_memory_count
                 FROM user_profiles WHERE user_id = ?1",
                rusqlite::params![user_id],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
            )
            .ok();
        Ok(row)
    }

    /// All user_ids that own at least `min_count` personal-scoped non-archived
    /// memories. Used by the profile worker to decide whose profile is worth
    /// generating/refreshing.
    pub async fn users_with_personal_memories(
        &self,
        min_count: usize,
    ) -> Result<Vec<(String, i64)>> {
        let conn = self.conn.lock().await;
        let mut stmt = conn.prepare(
            "SELECT user_id, COUNT(*) AS n
             FROM memories
             WHERE archived_at IS NULL
               AND scope = 'personal'
               AND user_id IS NOT NULL
             GROUP BY user_id
             HAVING n >= ?1",
        )?;
        let rows = stmt
            .query_map(rusqlite::params![min_count as i64], |row| {
                Ok((row.get(0)?, row.get(1)?))
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    /// Top-importance personal memories for a user. The profile worker hands
    /// these to the LLM for distillation. Returned newest-first within
    /// importance tiers to favor recent learnings.
    pub async fn top_personal_memories(
        &self,
        user_id: &str,
        limit: usize,
    ) -> Result<Vec<String>> {
        let conn = self.conn.lock().await;
        let mut stmt = conn.prepare(
            "SELECT content
             FROM memories
             WHERE archived_at IS NULL
               AND scope = 'personal'
               AND user_id = ?1
             ORDER BY importance * strength DESC, updated_at DESC
             LIMIT ?2",
        )?;
        let rows = stmt
            .query_map(rusqlite::params![user_id, limit as i64], |row| row.get(0))?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    /// List recently archived skills for the `!archived-skills` inspector.
    pub async fn list_archived_skills(&self, limit: usize) -> Result<Vec<SkillRecord>> {
        let conn = self.conn.lock().await;
        let mut stmt = conn.prepare(
            "SELECT id, name, when_to_use, steps, tools_used,
                    success_count, use_count, last_used_at, created_at, scope
             FROM skills
             WHERE archived_at IS NOT NULL
             ORDER BY archived_at DESC
             LIMIT ?1",
        )?;
        let rows = stmt
            .query_map(rusqlite::params![limit as i64], |row| {
                Ok(SkillRecord {
                    id: row.get(0)?,
                    name: row.get(1)?,
                    when_to_use: row.get(2)?,
                    steps: row.get(3)?,
                    tools_used: row.get(4)?,
                    success_count: row.get(5)?,
                    use_count: row.get(6)?,
                    last_used_at: row.get(7)?,
                    created_at: row.get(8)?,
                    scope: row.get(9)?,
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    /// Upsert a skill embedding into vec_skills.
    pub async fn upsert_skill_embedding(&self, skill_id: i64, embedding: &[f32]) -> Result<()> {
        let conn = self.conn.lock().await;
        let bytes: &[u8] = embedding.as_bytes();
        // sqlite-vec doesn't support ON CONFLICT REPLACE on virtual tables —
        // delete then insert.
        conn.execute(
            "DELETE FROM vec_skills WHERE skill_id = ?1",
            rusqlite::params![skill_id],
        )?;
        conn.execute(
            "INSERT INTO vec_skills (skill_id, embedding) VALUES (?1, ?2)",
            rusqlite::params![skill_id, bytes],
        )
        .context("Failed to upsert skill embedding")?;
        Ok(())
    }

    /// KNN search active skills by embedding cosine similarity.
    /// Returns up to `limit` matches with cosine ≥ `min_cosine`.
    /// Scope: always includes `scope='global'`; includes `scope='personal'`
    /// rows when `user_id` is Some and matches the row's `user_id`.
    /// Used by the sub-agent prompt builder to surface relevant skills as hints.
    pub async fn search_skills_vector(
        &self,
        query_embedding: &[f32],
        user_id: Option<&str>,
        limit: usize,
        min_cosine: f64,
    ) -> Result<Vec<(SkillRecord, f64)>> {
        let conn = self.conn.lock().await;
        let bytes: &[u8] = query_embedding.as_bytes();
        // sqlite-vec returns DISTANCE = 1 - cosine for normalized vectors.
        // Pull a few extra rows to absorb the cosine threshold + scope filter.
        let pull = (limit * 3).max(8);
        let mut stmt = conn.prepare(
            "SELECT s.id, s.name, s.when_to_use, s.steps, s.tools_used,
                    s.success_count, s.use_count, s.last_used_at, s.created_at, s.scope,
                    v.distance
             FROM vec_skills v
             JOIN skills s ON s.id = v.skill_id
             WHERE v.embedding MATCH ?1 AND k = ?2
               AND s.archived_at IS NULL
               AND (s.scope = 'global'
                    OR (s.scope = 'personal' AND s.user_id IS NOT NULL AND s.user_id = ?3))
             ORDER BY v.distance ASC",
        )?;
        let rows = stmt
            .query_map(rusqlite::params![bytes, pull as i64, user_id], |row| {
                let rec = SkillRecord {
                    id: row.get(0)?,
                    name: row.get(1)?,
                    when_to_use: row.get(2)?,
                    steps: row.get(3)?,
                    tools_used: row.get(4)?,
                    success_count: row.get(5)?,
                    use_count: row.get(6)?,
                    last_used_at: row.get(7)?,
                    created_at: row.get(8)?,
                    scope: row.get(9)?,
                };
                let distance: f64 = row.get(10)?;
                Ok((rec, 1.0 - distance))
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows.into_iter().filter(|(_, c)| *c >= min_cosine).take(limit).collect())
    }

    // ── Background tasks (v0.11.0 per-task subagent isolation) ──────

    /// Insert a new background task row. Caller has already generated `id`
    /// (short random handle for !bg-cancel) and ensured uniqueness.
    pub async fn insert_background_task(
        &self,
        id: &str,
        channel_id: &str,
        topic_id: Option<i64>,
        sender: &str,
        task_text: &str,
    ) -> Result<()> {
        let conn = self.conn.lock().await;
        conn.execute(
            "INSERT INTO background_tasks (id, channel_id, topic_id, sender, task_text)
             VALUES (?1, ?2, ?3, ?4, ?5)",
            rusqlite::params![id, channel_id, topic_id, sender, task_text],
        )
        .context("Failed to insert background task")?;
        Ok(())
    }

    /// Mark a background task finished. `error_msg` is None on success, Some
    /// (truncated) error string otherwise. Idempotent — a cancellation that
    /// races with completion just overwrites with the latest status.
    pub async fn finish_background_task(
        &self,
        id: &str,
        status: &str,
        error_msg: Option<&str>,
    ) -> Result<()> {
        let conn = self.conn.lock().await;
        // Truncate error to keep row size sane on long error chains.
        let truncated_err: Option<String> = error_msg.map(|s| s.chars().take(300).collect());
        conn.execute(
            "UPDATE background_tasks
                SET status = ?1,
                    error_msg = ?2,
                    finished_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
              WHERE id = ?3",
            rusqlite::params![status, truncated_err, id],
        )?;
        Ok(())
    }

    /// List background tasks in a channel, running first then recently finished.
    /// Capped at 30 — the operational view, not a forensic log.
    pub async fn list_background_tasks_for_channel(
        &self,
        channel_id: &str,
    ) -> Result<Vec<BackgroundTaskRecord>> {
        let conn = self.conn.lock().await;
        let mut stmt = conn.prepare(
            "SELECT id, channel_id, topic_id, sender, task_text,
                    started_at, finished_at, status, error_msg
             FROM background_tasks
             WHERE channel_id = ?1
             ORDER BY (status = 'running') DESC, started_at DESC
             LIMIT 30",
        )?;
        let rows = stmt
            .query_map(rusqlite::params![channel_id], read_background_task_row_fn)?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }

    /// Look up a single background task by its short id. Returns None if not
    /// present (e.g. !bg-cancel against a stale id from a previous run).
    pub async fn get_background_task(&self, id: &str) -> Result<Option<BackgroundTaskRecord>> {
        let conn = self.conn.lock().await;
        let result = conn.query_row(
            "SELECT id, channel_id, topic_id, sender, task_text,
                    started_at, finished_at, status, error_msg
             FROM background_tasks WHERE id = ?1",
            rusqlite::params![id],
            read_background_task_row_fn,
        );
        match result {
            Ok(r) => Ok(Some(r)),
            Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
            Err(e) => Err(e.into()),
        }
    }

    // ── Schedules (v0.9.0 cron-driven tasks) ────────────────────────

    /// Insert a new schedule. The caller (the `schedule` tool) is responsible
    /// for having validated the cron expression and computed `next_run_at`.
    pub async fn insert_schedule(
        &self,
        name: &str,
        cron_expr: &str,
        nl_description: &str,
        task: &str,
        channel_id: &str,
        topic_id: Option<i64>,
        sender: &str,
        next_run_at: &str,
        run_once: bool,
    ) -> Result<i64> {
        let conn = self.conn.lock().await;
        conn.execute(
            "INSERT INTO schedules
                (name, cron_expr, nl_description, task, channel_id, topic_id, sender, next_run_at, run_once)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
            rusqlite::params![
                name, cron_expr, nl_description, task, channel_id, topic_id, sender, next_run_at,
                run_once,
            ],
        )
        .context("Failed to insert schedule")?;
        Ok(conn.last_insert_rowid())
    }

    /// Fetch all due schedules — `next_run_at <= now()` AND status='active'.
    /// Used by the tick worker each minute. Capped at 32 to bound the per-tick
    /// blast radius; remaining due rows will be picked up on the next tick.
    pub async fn get_due_schedules(&self, now_utc: &str) -> Result<Vec<ScheduleRecord>> {
        let conn = self.conn.lock().await;
        let mut stmt = conn.prepare(
            "SELECT id, name, cron_expr, nl_description, task, channel_id, topic_id,
                    sender, next_run_at, last_run_at, last_status, fire_count, status, created_at, run_once
             FROM schedules
             WHERE status = 'active' AND next_run_at <= ?1
             ORDER BY next_run_at ASC
             LIMIT 32",
        )?;
        let rows = stmt
            .query_map(rusqlite::params![now_utc], read_schedule_row_fn)?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }

    /// List active + paused schedules in a channel for `!schedules`. Capped
    /// at 50 — no realistic household needs more.
    pub async fn list_schedules_for_channel(&self, channel_id: &str) -> Result<Vec<ScheduleRecord>> {
        let conn = self.conn.lock().await;
        let mut stmt = conn.prepare(
            "SELECT id, name, cron_expr, nl_description, task, channel_id, topic_id,
                    sender, next_run_at, last_run_at, last_status, fire_count, status, created_at, run_once
             FROM schedules
             WHERE channel_id = ?1 AND status != 'archived'
             ORDER BY (status = 'paused') ASC, next_run_at ASC
             LIMIT 50",
        )?;
        let rows = stmt
            .query_map(rusqlite::params![channel_id], read_schedule_row_fn)?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }

    /// Look up one schedule by id. Returns None for archived rows.
    pub async fn get_schedule(&self, id: i64) -> Result<Option<ScheduleRecord>> {
        let conn = self.conn.lock().await;
        let result = conn.query_row(
            "SELECT id, name, cron_expr, nl_description, task, channel_id, topic_id,
                    sender, next_run_at, last_run_at, last_status, fire_count, status, created_at, run_once
             FROM schedules WHERE id = ?1 AND status != 'archived'",
            rusqlite::params![id],
            read_schedule_row_fn,
        );
        match result {
            Ok(s) => Ok(Some(s)),
            Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
            Err(e) => Err(e.into()),
        }
    }

    /// Update bookkeeping after a fire: bump counters, record outcome, advance
    /// next_run_at to the next cron time. The tick worker calls this even on
    /// failure so a broken schedule doesn't busy-loop on the same fire window.
    /// Claim a due schedule at fire START: advance `next_run_at` to the next
    /// cron occurrence immediately, BEFORE the (possibly multi-minute) task runs,
    /// so subsequent 60s scheduler ticks don't see it as still-due and re-fire it
    /// while the first run is in flight. `fire_count` is bumped here. The fire's
    /// outcome is recorded separately by `record_schedule_result` on completion.
    pub async fn claim_schedule(&self, id: i64, next_run_at_utc: &str) -> Result<()> {
        let conn = self.conn.lock().await;
        conn.execute(
            "UPDATE schedules
                SET next_run_at = ?1,
                    fire_count = fire_count + 1
              WHERE id = ?2",
            rusqlite::params![next_run_at_utc, id],
        )?;
        Ok(())
    }

    /// Record a fire's OUTCOME once the task finishes (`last_run_at` +
    /// `last_status`). `next_run_at` was already advanced by `claim_schedule`, so
    /// this does not touch scheduling — only bookkeeping.
    pub async fn record_schedule_result(
        &self,
        id: i64,
        fired_at_utc: &str,
        status_summary: &str,
    ) -> Result<()> {
        let conn = self.conn.lock().await;
        // Truncate status to keep the row size sane on long error chains.
        let truncated: String = status_summary.chars().take(200).collect();
        conn.execute(
            "UPDATE schedules
                SET last_run_at = ?1,
                    last_status = ?2
              WHERE id = ?3",
            rusqlite::params![fired_at_utc, truncated, id],
        )?;
        Ok(())
    }

    /// Pause/resume/archive transitions. Returns true if a row was changed.
    pub async fn set_schedule_status(&self, id: i64, new_status: &str) -> Result<bool> {
        let conn = self.conn.lock().await;
        let n = conn.execute(
            "UPDATE schedules SET status = ?1 WHERE id = ?2",
            rusqlite::params![new_status, id],
        )?;
        Ok(n > 0)
    }

    // ── Calendar (v25) ──────────────────────────────────────────────────

    /// Insert an appointment; returns the new event id.
    #[allow(clippy::too_many_arguments)]
    pub async fn insert_calendar_event(
        &self,
        uid: &str,
        account: &str,
        title: &str,
        location: Option<&str>,
        notes: Option<&str>,
        start_utc: &str,
        end_utc: Option<&str>,
        all_day: bool,
        channel_id: &str,
        topic_id: Option<i64>,
        created_by: &str,
        visibility: &str,
        rrule: Option<&str>,
        reminder_leads: Option<&str>,
    ) -> Result<i64> {
        let conn = self.conn.lock().await;
        conn.execute(
            "INSERT INTO calendar_events
                (uid, account, title, location, notes, start_utc, end_utc, all_day, channel_id, topic_id, created_by, visibility, rrule, reminder_leads)
             VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14)",
            rusqlite::params![uid, account, title, location, notes, start_utc, end_utc, all_day as i64, channel_id, topic_id, created_by, visibility, rrule, reminder_leads],
        ).context("insert calendar_event")?;
        Ok(conn.last_insert_rowid())
    }

    /// Add one reminder row for an event. `occurrence_utc` is which instance the
    /// reminder is for (= the event start for one-off events).
    pub async fn insert_calendar_reminder(&self, event_id: i64, remind_at_utc: &str, label: &str, occurrence_utc: &str) -> Result<()> {
        let conn = self.conn.lock().await;
        conn.execute(
            "INSERT INTO calendar_reminders (event_id, remind_at, label, occurrence_utc) VALUES (?1, ?2, ?3, ?4)",
            rusqlite::params![event_id, remind_at_utc, label, occurrence_utc],
        ).context("insert calendar_reminder")?;
        Ok(())
    }

    /// Flag an event as pushed to CalDAV.
    pub async fn mark_calendar_event_synced(&self, id: i64) -> Result<()> {
        let conn = self.conn.lock().await;
        conn.execute(
            "UPDATE calendar_events SET caldav_synced = 1, updated_at = strftime('%Y-%m-%dT%H:%M:%fZ','now') WHERE id = ?1",
            rusqlite::params![id],
        )?;
        Ok(())
    }

    /// Due, unfired reminders joined to their active event — for the reminder worker.
    /// Capped at 32 per tick (the rest come next tick).
    pub async fn get_due_calendar_reminders(&self, now_utc: &str) -> Result<Vec<DueReminder>> {
        let conn = self.conn.lock().await;
        let mut stmt = conn.prepare(
            "SELECT r.id, r.event_id, r.label, e.title, e.location, e.notes,
                    COALESCE(r.occurrence_utc, e.start_utc) AS occ, e.all_day, e.channel_id, e.topic_id
               FROM calendar_reminders r JOIN calendar_events e ON e.id = r.event_id
              WHERE r.fired = 0 AND r.remind_at <= ?1 AND e.status = 'active'
              ORDER BY r.remind_at ASC LIMIT 32",
        )?;
        let rows = stmt
            .query_map(rusqlite::params![now_utc], |row| {
                Ok(DueReminder {
                    reminder_id: row.get(0)?,
                    event_id: row.get(1)?,
                    label: row.get(2)?,
                    title: row.get(3)?,
                    location: row.get(4)?,
                    notes: row.get(5)?,
                    start_utc: row.get(6)?,
                    all_day: row.get::<_, i64>(7)? != 0,
                    channel_id: row.get(8)?,
                    topic_id: row.get(9)?,
                })
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }

    pub async fn mark_calendar_reminder_fired(&self, reminder_id: i64, fired_at_utc: &str) -> Result<()> {
        let conn = self.conn.lock().await;
        conn.execute(
            "UPDATE calendar_reminders SET fired = 1, fired_at = ?2 WHERE id = ?1",
            rusqlite::params![reminder_id, fired_at_utc],
        )?;
        Ok(())
    }

    /// Upcoming active events (start in the future) for `list`. Visibility-aware:
    /// returns every public event plus the `viewer`'s own private events.
    pub async fn list_upcoming_calendar_events(
        &self,
        now_utc: &str,
        viewer: &str,
        limit: i64,
    ) -> Result<Vec<CalendarEventRecord>> {
        let conn = self.conn.lock().await;
        // Include one-off events still in the future, PLUS any recurring event
        // (its anchor start may be in the past while the series continues — the
        // tool computes the next occurrence for display).
        let mut stmt = conn.prepare(
            "SELECT id, uid, account, title, location, notes, start_utc, end_utc, all_day, channel_id, topic_id, created_by, caldav_synced, status, visibility, rrule, reminder_leads
               FROM calendar_events
              WHERE status = 'active'
                AND (start_utc >= ?1 OR (rrule IS NOT NULL AND rrule != ''))
                AND (visibility = 'public' OR created_by = ?2)
              ORDER BY start_utc ASC LIMIT ?3",
        )?;
        let rows = stmt
            .query_map(rusqlite::params![now_utc, viewer, limit], read_calendar_event_row_fn)?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }

    /// All active recurring events (rrule set) — the reminder worker's roller
    /// materializes per-occurrence reminders for these.
    pub async fn list_active_recurring_events(&self) -> Result<Vec<CalendarEventRecord>> {
        let conn = self.conn.lock().await;
        let mut stmt = conn.prepare(
            "SELECT id, uid, account, title, location, notes, start_utc, end_utc, all_day, channel_id, topic_id, created_by, caldav_synced, status, visibility, rrule, reminder_leads
               FROM calendar_events
              WHERE status = 'active' AND rrule IS NOT NULL AND rrule != ''",
        )?;
        let rows = stmt
            .query_map([], read_calendar_event_row_fn)?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }

    /// Existing (occurrence_utc, label) reminder keys for an event — lets the
    /// roller skip occurrences it already created reminders for (incl. fired).
    pub async fn existing_reminder_keys(&self, event_id: i64) -> Result<Vec<(String, String)>> {
        let conn = self.conn.lock().await;
        let mut stmt = conn.prepare(
            "SELECT COALESCE(occurrence_utc, ''), label FROM calendar_reminders WHERE event_id = ?1",
        )?;
        let rows = stmt
            .query_map(rusqlite::params![event_id], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }

    /// Cancel an active event and mark its pending reminders fired (so they
    /// don't fire). Returns the cancelled event (for CalDAV delete), or None if
    /// it wasn't found / already cancelled.
    pub async fn cancel_calendar_event(&self, id: i64) -> Result<Option<CalendarEventRecord>> {
        let conn = self.conn.lock().await;
        let ev = {
            let mut stmt = conn.prepare(
                "SELECT id, uid, account, title, location, notes, start_utc, end_utc, all_day, channel_id, topic_id, created_by, caldav_synced, status, visibility, rrule, reminder_leads
                   FROM calendar_events WHERE id = ?1 AND status = 'active'",
            )?;
            let mut rows = stmt.query_map(rusqlite::params![id], read_calendar_event_row_fn)?;
            match rows.next() {
                Some(r) => Some(r?),
                None => None,
            }
        };
        if ev.is_none() {
            return Ok(None);
        }
        conn.execute(
            "UPDATE calendar_events SET status = 'cancelled', updated_at = strftime('%Y-%m-%dT%H:%M:%fZ','now') WHERE id = ?1",
            rusqlite::params![id],
        )?;
        conn.execute(
            "UPDATE calendar_reminders SET fired = 1 WHERE event_id = ?1 AND fired = 0",
            rusqlite::params![id],
        )?;
        Ok(ev)
    }

    // ── email→calendar extraction dedup (v28, Phase 2) ──

    /// Of `message_ids`, return the subset already processed by `extract_events`
    /// (rows in `email_calendar_extractions`) — so a re-scan can skip them.
    pub async fn seen_email_extractions(
        &self,
        message_ids: &[String],
    ) -> Result<std::collections::HashSet<String>> {
        if message_ids.is_empty() {
            return Ok(std::collections::HashSet::new());
        }
        let conn = self.conn.lock().await;
        let placeholders = std::iter::repeat("?")
            .take(message_ids.len())
            .collect::<Vec<_>>()
            .join(",");
        let sql = format!(
            "SELECT message_id FROM email_calendar_extractions WHERE message_id IN ({placeholders})"
        );
        let mut stmt = conn.prepare(&sql)?;
        let rows = stmt.query_map(rusqlite::params_from_iter(message_ids.iter()), |r| {
            r.get::<_, String>(0)
        })?;
        let mut seen = std::collections::HashSet::new();
        for r in rows {
            seen.insert(r?);
        }
        Ok(seen)
    }

    /// Record that an email was processed by `extract_events`. Idempotent
    /// (message_id is the PK — re-recording no-ops). `event_id` is the linked
    /// calendar event when known; confirm-first means it's usually None.
    pub async fn record_email_extraction(
        &self,
        message_id: &str,
        account: &str,
        event_id: Option<i64>,
    ) -> Result<()> {
        let conn = self.conn.lock().await;
        conn.execute(
            "INSERT OR IGNORE INTO email_calendar_extractions (message_id, account, event_id) VALUES (?1, ?2, ?3)",
            rusqlite::params![message_id, account, event_id],
        )?;
        Ok(())
    }

    /// Counts for `!status` ("Skills: 12 active").
    pub async fn skill_stats(&self) -> Result<(i64, i64)> {
        let conn = self.conn.lock().await;
        let active: i64 = conn.query_row(
            "SELECT COUNT(*) FROM skills WHERE archived_at IS NULL",
            [],
            |row| row.get(0),
        )?;
        let archived: i64 = conn.query_row(
            "SELECT COUNT(*) FROM skills WHERE archived_at IS NOT NULL",
            [],
            |row| row.get(0),
        )?;
        Ok((active, archived))
    }
}

/// Jaccard word overlap between two skill names. Used at write time to merge
/// near-duplicates ("check basement light state" ≈ "check basement lights").
/// Loose threshold (0.5) because skill names are short noun phrases — even a
/// 2-of-4 word match is meaningful.
fn skill_name_jaccard(a: &str, b: &str) -> f64 {
    let words = |s: &str| -> std::collections::HashSet<String> {
        s.to_lowercase()
            .split_whitespace()
            .map(|w| w.trim_matches(|c: char| !c.is_alphanumeric()).to_string())
            .filter(|w| w.len() >= 3)
            .collect()
    };
    let wa = words(a);
    let wb = words(b);
    if wa.is_empty() || wb.is_empty() {
        return 0.0;
    }
    let inter = wa.intersection(&wb).count() as f64;
    let union = wa.union(&wb).count() as f64;
    inter / union
}

/// Build an FTS5 query from natural text.
/// Splits into words, removes short/stop words, joins with OR for broad matching.
/// Row-mapping function for `SELECT ... FROM background_tasks` queries.
fn read_background_task_row_fn(row: &rusqlite::Row<'_>) -> rusqlite::Result<BackgroundTaskRecord> {
    Ok(BackgroundTaskRecord {
        id: row.get(0)?,
        channel_id: row.get(1)?,
        topic_id: row.get(2)?,
        sender: row.get(3)?,
        task_text: row.get(4)?,
        started_at: row.get(5)?,
        finished_at: row.get(6)?,
        status: row.get(7)?,
        error_msg: row.get(8)?,
    })
}

/// Row-mapping function for `SELECT ... FROM schedules` queries. Centralized
/// so the column ordering lives in one place — adding a column to the SELECT
/// elsewhere then forgetting to update the mapper would silently misindex.
/// Row-mapping for `SELECT ... FROM calendar_events` (column order must match
/// every SELECT that uses it — see the calendar store methods above).
fn read_calendar_event_row_fn(row: &rusqlite::Row<'_>) -> rusqlite::Result<CalendarEventRecord> {
    Ok(CalendarEventRecord {
        id: row.get(0)?,
        uid: row.get(1)?,
        account: row.get(2)?,
        title: row.get(3)?,
        location: row.get(4)?,
        notes: row.get(5)?,
        start_utc: row.get(6)?,
        end_utc: row.get(7)?,
        all_day: row.get::<_, i64>(8)? != 0,
        channel_id: row.get(9)?,
        topic_id: row.get(10)?,
        created_by: row.get(11)?,
        caldav_synced: row.get::<_, i64>(12)? != 0,
        status: row.get(13)?,
        visibility: row.get(14)?,
        rrule: row.get(15)?,
        reminder_leads: row.get(16)?,
    })
}

fn read_schedule_row_fn(row: &rusqlite::Row<'_>) -> rusqlite::Result<ScheduleRecord> {
    Ok(ScheduleRecord {
        id: row.get(0)?,
        name: row.get(1)?,
        cron_expr: row.get(2)?,
        nl_description: row.get(3)?,
        task: row.get(4)?,
        channel_id: row.get(5)?,
        topic_id: row.get(6)?,
        sender: row.get(7)?,
        next_run_at: row.get(8)?,
        last_run_at: row.get(9)?,
        last_status: row.get(10)?,
        fire_count: row.get(11)?,
        status: row.get(12)?,
        created_at: row.get(13)?,
        run_once: row.get(14)?,
    })
}

/// Helper for the topic store methods: run a single-row SELECT and map it to a TopicRecord.
/// Centralizes the column ordering so adding/removing fields touches one place.
fn read_topic_row(
    conn: &Connection,
    sql: &str,
    params: impl rusqlite::Params,
) -> Result<Option<TopicRecord>> {
    conn.query_row(sql, params, |row| {
        Ok(TopicRecord {
            id: row.get(0)?,
            channel_id: row.get(1)?,
            label: row.get(2)?,
            thread_root_event_id: row.get(3)?,
            created_at: row.get(4)?,
            last_activity_at: row.get(5)?,
            status: row.get(6)?,
            persona: row.get(7)?,
        })
    })
    .optional()
    .context("Failed to read topic row")
}

fn build_fts_query(input: &str) -> String {
    const STOP_WORDS: &[&str] = &[
        "a", "an", "the", "is", "are", "was", "were", "be", "been", "being", "have", "has",
        "had", "do", "does", "did", "will", "would", "could", "should", "may", "might", "shall",
        "can", "to", "of", "in", "for", "on", "with", "at", "by", "from", "as", "into", "about",
        "it", "its", "i", "me", "my", "we", "our", "you", "your", "he", "she", "they", "them",
        "this", "that", "these", "those", "what", "which", "who", "whom", "how", "when", "where",
        "why", "not", "no", "nor", "and", "or", "but", "if", "then", "so", "just", "than",
    ];

    input
        .split_whitespace()
        .map(|w| w.trim_matches(|c: char| !c.is_alphanumeric()))
        .filter(|w| w.len() >= 3 && !STOP_WORDS.contains(&w.to_lowercase().as_str()))
        .map(|w| format!("\"{w}\""))
        .collect::<Vec<_>>()
        .join(" OR ")
}
