//! Conversation replay — re-POST a captured request from a replay session file
//! back to the LLM, optionally swapping in a tweaked system prompt, and print
//! the model's output. Closes the "test the best outcome" loop: capture a real
//! conversation (data/logs/replay/*.jsonl), edit the system prompt, replay, and
//! compare. Runs as `muninn replay <FILE> [FLAGS]`; read-only on the daemon.
//!
//! Each line of a replay file is `{ ts, channel, request, response }` where
//! `request` is the exact body that was sent to `/v1/chat/completions` — so the
//! replay is just that object POSTed again (the `--system-file` swap only
//! rewrites the leading system message's content).

use std::path::PathBuf;

use anyhow::{bail, Context, Result};
use reqwest::Client;
use serde_json::Value;

#[derive(Debug)]
pub struct ReplayArgs {
    pub file: PathBuf,
    /// 1-based record index within the file. None → the last record.
    pub line: Option<usize>,
    /// Replace the leading system message's content with this file's text.
    pub system_file: Option<PathBuf>,
    /// Override the endpoint. Defaults to the config `[llm] api_url`.
    pub api_url: String,
    /// Just list the records (ts, channel, msg count, response preview) and exit.
    pub list: bool,
}

impl ReplayArgs {
    pub fn parse_from_argv(argv: &[String], default_api_url: &str) -> Result<Self> {
        let mut file: Option<PathBuf> = None;
        let mut line: Option<usize> = None;
        let mut system_file: Option<PathBuf> = None;
        let mut api_url = default_api_url.to_string();
        let mut list = false;

        let mut i = 0;
        while i < argv.len() {
            match argv[i].as_str() {
                "--line" => {
                    i += 1;
                    line = Some(
                        argv.get(i).context("--line needs a number")?
                            .parse().context("--line must be numeric (1-based)")?,
                    );
                }
                "--system-file" => {
                    i += 1;
                    system_file = Some(PathBuf::from(argv.get(i).context("--system-file needs a path")?));
                }
                "--api-url" => {
                    i += 1;
                    api_url = argv.get(i).context("--api-url needs a URL")?.clone();
                }
                "--list" => list = true,
                "--help" | "-h" => {
                    print_help();
                    std::process::exit(0);
                }
                other if other.starts_with("--") => bail!("unknown flag: {other}"),
                positional => file = Some(PathBuf::from(positional)),
            }
            i += 1;
        }

        let file = file.context("replay needs a session file path (a data/logs/replay/*.jsonl)")?;
        Ok(Self { file, line, system_file, api_url, list })
    }
}

fn print_help() {
    println!("muninn replay — re-POST a captured conversation request to the LLM");
    println!();
    println!("USAGE:");
    println!("  muninn replay <FILE> [FLAGS]");
    println!();
    println!("FLAGS:");
    println!("  --list                 list records in the file and exit");
    println!("  --line <N>             replay the Nth record (1-based; default: last)");
    println!("  --system-file <PATH>   swap the leading system message for this file's text");
    println!("  --api-url <URL>        override the LLM endpoint (default: config [llm] api_url)");
    println!("  -h, --help             print this help");
    println!();
    println!("FILE is a session file written by [llm] replay_capture (data/logs/replay/*.jsonl).");
}

/// Read all records from the JSONL file.
fn read_records(path: &PathBuf) -> Result<Vec<Value>> {
    let content = std::fs::read_to_string(path)
        .with_context(|| format!("Failed to read {}", path.display()))?;
    let records: Vec<Value> = content
        .lines()
        .filter(|l| !l.trim().is_empty())
        .filter_map(|l| serde_json::from_str(l).ok())
        .collect();
    if records.is_empty() {
        bail!("no records found in {}", path.display());
    }
    Ok(records)
}

pub async fn run_replay(args: ReplayArgs) -> Result<()> {
    let records = read_records(&args.file)?;

    if args.list {
        println!("{} record(s) in {}:", records.len(), args.file.display());
        for (idx, rec) in records.iter().enumerate() {
            let ts = rec["ts"].as_str().unwrap_or("?");
            let msgs = rec.pointer("/request/messages").and_then(|m| m.as_array()).map_or(0, |a| a.len());
            let resp = rec.pointer("/response/content").and_then(|c| c.as_str()).unwrap_or("");
            let tool = rec.pointer("/response/tool_calls").and_then(|t| t.as_array())
                .and_then(|a| a.first())
                .and_then(|tc| tc.pointer("/function/name").and_then(|n| n.as_str()));
            let preview = match tool {
                Some(name) => format!("[tool_call: {name}]"),
                None => {
                    let p: String = resp.chars().take(80).collect();
                    if resp.chars().count() > 80 { format!("{p}…") } else { p }
                }
            };
            println!("  [{}] {ts}  ({msgs} msgs)  → {preview}", idx + 1);
        }
        return Ok(());
    }

    // Select the record: 1-based --line, or the last one.
    let idx = match args.line {
        Some(n) if n >= 1 && n <= records.len() => n - 1,
        Some(n) => bail!("--line {n} out of range (1..={})", records.len()),
        None => records.len() - 1,
    };
    let record = &records[idx];

    let mut request = record.get("request").cloned()
        .context("record has no `request` field — not a replay-capture file?")?;

    // Optional system-prompt swap: rewrite the first system message's content.
    if let Some(sys_path) = &args.system_file {
        let new_system = std::fs::read_to_string(sys_path)
            .with_context(|| format!("Failed to read {}", sys_path.display()))?;
        let messages = request.get_mut("messages").and_then(|m| m.as_array_mut())
            .context("request has no messages array")?;
        match messages.iter_mut().find(|m| m["role"] == "system") {
            Some(sys_msg) => { sys_msg["content"] = Value::String(new_system); }
            None => messages.insert(0, serde_json::json!({"role": "system", "content": new_system})),
        }
        eprintln!("↻ swapped system prompt from {}", sys_path.display());
    }

    // Never stream — we want the whole thing back at once for inspection.
    if let Some(obj) = request.as_object_mut() {
        obj.insert("stream".to_string(), Value::Bool(false));
    }

    eprintln!(
        "→ replaying record [{}/{}] from {} against {}",
        idx + 1, records.len(), args.file.display(), args.api_url
    );

    let client = Client::new();
    let raw = client
        .post(format!("{}/v1/chat/completions", args.api_url.trim_end_matches('/')))
        .json(&request)
        .send()
        .await
        .context("Failed to reach LLM server")?
        .text()
        .await
        .context("Failed to read LLM response")?;

    let resp: Value = serde_json::from_str(&raw).context("Failed to parse LLM response")?;
    let msg = resp.pointer("/choices/0/message").cloned().unwrap_or(Value::Null);

    // Print the fresh reply, then the original for side-by-side comparison.
    let fresh = msg.pointer("/content").and_then(|c| c.as_str()).unwrap_or("");
    let fresh_tools = msg.pointer("/tool_calls").and_then(|t| t.as_array());

    println!("\n──── NEW RESPONSE ────");
    if let Some(tcs) = fresh_tools.filter(|a| !a.is_empty()) {
        for tc in tcs {
            let name = tc.pointer("/function/name").and_then(|n| n.as_str()).unwrap_or("?");
            let a = tc.pointer("/function/arguments").and_then(|x| x.as_str()).unwrap_or("");
            println!("  → tool_call: {name}({a})");
        }
    } else {
        println!("{fresh}");
    }

    let orig = record.pointer("/response/content").and_then(|c| c.as_str()).unwrap_or("");
    let orig_tool = record.pointer("/response/tool_calls").and_then(|t| t.as_array())
        .filter(|a| !a.is_empty());
    println!("\n──── ORIGINAL RESPONSE ────");
    if let Some(tcs) = orig_tool {
        for tc in tcs {
            let name = tc.pointer("/function/name").and_then(|n| n.as_str()).unwrap_or("?");
            println!("  → tool_call: {name}(…)");
        }
    } else {
        println!("{orig}");
    }
    println!();
    Ok(())
}
