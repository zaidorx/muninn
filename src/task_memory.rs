//! Per-task working memory — the fix for sub-agent statelessness.
//!
//! Each `agent()` sub-agent runs in a fresh, ephemeral context: it knows only
//! the `task` string it was handed, nothing about what previous sub-agent calls
//! in the same task already discovered. For a multi-step/batch task that means
//! every call re-bootstraps (re-reads config, re-fetches lists, re-derives the
//! same facts) — wasted rounds and, on a paid model, wasted tokens.
//!
//! This module is a small working-memory blob scoped to `(channel_id, topic_id)`
//! and persisted in `runtime_kv` (so it survives across sub-agent calls AND
//! across Muninn restarts — no schema change). It has three faces:
//!   1. **scratchpad tool** — the sub-agent reads/writes it explicitly
//!      (`tools/scratchpad.rs`).
//!   2. **auto-carry** — `render()` is auto-prepended to every sub-agent's task
//!      (`tools/agent.rs::run_agent`), so prior state shows up with no action
//!      from the model.
//!   3. **persistence** — `runtime_kv` backing via `MemoryStore::{get,set,delete}_kv`.
//!
//! A 3-hour TTL auto-expires stale state so an old task's notes don't bleed into
//! a later, unrelated task that happens to share the same topic.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Keep the last N progress-log lines.
const MAX_JOURNAL: usize = 40;
/// Cap distinct note keys to bound blob size.
const MAX_NOTES: usize = 60;
/// Per-value character cap.
const MAX_VAL_CHARS: usize = 2000;
/// Character budget for the auto-carry / `list` render.
pub const RENDER_CAP: usize = 4000;
/// Auto-expire working memory older than this (seconds) so stale state never
/// bleeds into a later unrelated task in the same topic.
const TTL_SECS: i64 = 3 * 60 * 60;

#[derive(Default, Serialize, Deserialize)]
pub struct TaskMemory {
    /// Stable facts the task discovered (e.g. `jellyfin_url` → `…:8097`).
    #[serde(default)]
    pub notes: BTreeMap<String, String>,
    /// Append-only progress log (most recent kept, capped).
    #[serde(default)]
    pub journal: Vec<String>,
    /// Unix seconds of the last write; 0 = never written (drives the TTL).
    #[serde(default)]
    pub updated_at: i64,
}

fn now_secs() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

fn kv_key(channel_id: &str, topic_id: Option<i64>) -> String {
    match topic_id {
        Some(t) => format!("taskmem:{channel_id}:{t}"),
        None => format!("taskmem:{channel_id}:_"),
    }
}

impl TaskMemory {
    fn is_stale(&self, now: i64) -> bool {
        self.updated_at != 0 && now - self.updated_at > TTL_SECS
    }

    /// Upsert a fact. Truncates the value; evicts an arbitrary existing key when
    /// at the cap so the blob stays bounded.
    pub fn set_note(&mut self, key: &str, val: &str) {
        let val: String = val.chars().take(MAX_VAL_CHARS).collect();
        if !self.notes.contains_key(key) && self.notes.len() >= MAX_NOTES {
            if let Some(first) = self.notes.keys().next().cloned() {
                self.notes.remove(&first);
            }
        }
        self.notes.insert(key.to_string(), val);
    }

    /// Append a progress-log line, keeping only the most recent `MAX_JOURNAL`.
    pub fn append_journal(&mut self, entry: &str) {
        let entry: String = entry.chars().take(MAX_VAL_CHARS).collect();
        self.journal.push(entry);
        let len = self.journal.len();
        if len > MAX_JOURNAL {
            self.journal.drain(0..len - MAX_JOURNAL);
        }
    }

    /// Render a compact markdown block, or `None` when empty. Capped at `cap`.
    pub fn render(&self, cap: usize) -> Option<String> {
        if self.notes.is_empty() && self.journal.is_empty() {
            return None;
        }
        let mut s = String::from(
            "## Working memory (carried from earlier steps in THIS task — reuse it, do not re-derive)\n",
        );
        if !self.notes.is_empty() {
            s.push_str("Known facts:\n");
            for (k, v) in &self.notes {
                s.push_str(&format!("- {k}: {v}\n"));
            }
        }
        if !self.journal.is_empty() {
            s.push_str("Progress so far:\n");
            for e in &self.journal {
                s.push_str(&format!("- {e}\n"));
            }
        }
        if s.chars().count() > cap {
            s = s.chars().take(cap).collect::<String>();
            s.push_str("\n…(truncated)");
        }
        Some(s)
    }
}

/// Load the working memory for a task scope. Returns an empty blob on miss,
/// parse error, or when the stored state is older than the TTL.
pub async fn load(
    mem: &crate::memory::Memory,
    channel_id: &str,
    topic_id: Option<i64>,
) -> TaskMemory {
    match mem.store.get_kv(&kv_key(channel_id, topic_id)).await {
        Ok(Some(s)) => {
            let tm: TaskMemory = serde_json::from_str(&s).unwrap_or_default();
            if tm.is_stale(now_secs()) {
                TaskMemory::default()
            } else {
                tm
            }
        }
        _ => TaskMemory::default(),
    }
}

async fn save(
    mem: &crate::memory::Memory,
    channel_id: &str,
    topic_id: Option<i64>,
    tm: &mut TaskMemory,
) -> anyhow::Result<()> {
    tm.updated_at = now_secs();
    let s = serde_json::to_string(tm)?;
    mem.store.set_kv(&kv_key(channel_id, topic_id), &s).await
}

pub async fn set_note(
    mem: &crate::memory::Memory,
    channel_id: &str,
    topic_id: Option<i64>,
    key: &str,
    val: &str,
) -> anyhow::Result<()> {
    let mut tm = load(mem, channel_id, topic_id).await;
    tm.set_note(key, val);
    save(mem, channel_id, topic_id, &mut tm).await
}

pub async fn append_journal(
    mem: &crate::memory::Memory,
    channel_id: &str,
    topic_id: Option<i64>,
    entry: &str,
) -> anyhow::Result<()> {
    let mut tm = load(mem, channel_id, topic_id).await;
    tm.append_journal(entry);
    save(mem, channel_id, topic_id, &mut tm).await
}

pub async fn clear(
    mem: &crate::memory::Memory,
    channel_id: &str,
    topic_id: Option<i64>,
) -> anyhow::Result<()> {
    mem.store.delete_kv(&kv_key(channel_id, topic_id)).await
}

/// The auto-carry block for a task scope, or `None` when there's nothing saved.
pub async fn render_for(
    mem: &crate::memory::Memory,
    channel_id: &str,
    topic_id: Option<i64>,
) -> Option<String> {
    load(mem, channel_id, topic_id).await.render(RENDER_CAP)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn set_note_upserts_truncates_and_caps() {
        let mut tm = TaskMemory::default();
        tm.set_note("port", "8097");
        tm.set_note("port", "8097-updated"); // upsert, not duplicate
        assert_eq!(tm.notes.len(), 1);
        assert_eq!(tm.notes.get("port").unwrap(), "8097-updated");
        // Value truncation
        tm.set_note("big", &"x".repeat(5000));
        assert_eq!(tm.notes.get("big").unwrap().chars().count(), MAX_VAL_CHARS);
        // Key cap: never exceeds MAX_NOTES
        for i in 0..(MAX_NOTES + 20) {
            tm.set_note(&format!("k{i}"), "v");
        }
        assert!(tm.notes.len() <= MAX_NOTES, "notes capped: {}", tm.notes.len());
    }

    #[test]
    fn journal_keeps_only_recent() {
        let mut tm = TaskMemory::default();
        for i in 0..(MAX_JOURNAL + 10) {
            tm.append_journal(&format!("step {i}"));
        }
        assert_eq!(tm.journal.len(), MAX_JOURNAL);
        // Oldest dropped, newest kept
        assert!(tm.journal.last().unwrap().ends_with(&format!("{}", MAX_JOURNAL + 9)));
        assert!(!tm.journal.iter().any(|e| e == "step 0"));
    }

    #[test]
    fn render_is_none_when_empty_and_block_when_not() {
        assert!(TaskMemory::default().render(RENDER_CAP).is_none());
        let mut tm = TaskMemory::default();
        tm.set_note("jellyfin_url", "http://localhost:8097");
        tm.append_journal("episodes 1-4 done");
        let out = tm.render(RENDER_CAP).unwrap();
        assert!(out.contains("Working memory"));
        assert!(out.contains("jellyfin_url: http://localhost:8097"));
        assert!(out.contains("episodes 1-4 done"));
    }

    #[test]
    fn stale_state_is_expired() {
        let mut tm = TaskMemory::default();
        tm.set_note("x", "y");
        tm.updated_at = 1000; // ancient
        assert!(tm.is_stale(1000 + TTL_SECS + 1));
        assert!(!tm.is_stale(1000 + 10));
        // Never-written (updated_at==0) is not considered stale.
        let fresh = TaskMemory::default();
        assert!(!fresh.is_stale(now_secs()));
    }
}
