//! Topic classifier — decides which topic a user message belongs to.
//!
//! Per project_muninn_topic_threads.md: every top-level (non-threaded) incoming
//! message gets routed through this classifier before context retrieval. The
//! classifier picks an existing topic from the channel's active list, or proposes
//! a new one with a short label.
//!
//! Greetings, "thanks", "ok", and other low-content messages map to the existing
//! topic that contains the most recent assistant message — defined here as the
//! first entry in `active_topics` (the caller passes them sorted by
//! last_activity_at DESC).

use std::sync::Arc;
use std::time::Duration;

use anyhow::Result;
use serde::Deserialize;
use tracing::{debug, warn};

use crate::llm::LlmClient;
use crate::memory::store::TopicRecord;

/// What the classifier decided for an incoming message.
#[derive(Debug, Clone, PartialEq)]
pub enum Classification {
    /// Use an existing topic by id.
    Existing(i64),
    /// Create a new topic with this label (≤ 4 words, lowercase).
    New { label: String },
}

/// Public entry point. Returns a Classification or `Existing(default_topic_id)` on
/// any error — the classifier is best-effort and must never block a reply.
pub async fn classify(
    llm: Arc<LlmClient>,
    user_text: &str,
    active_topics: &[TopicRecord],
    default_topic_id: i64,
) -> Classification {
    // Empty / trivial input → fall through to default. Keeps the classifier off
    // the critical path for messages that are obviously continuations.
    let trimmed = user_text.trim();
    if trimmed.is_empty() {
        return Classification::Existing(default_topic_id);
    }

    // First active topic = most-recently-touched = the natural default for
    // greetings / chitchat / continuations. The LLM can still pick a different
    // existing topic or a new one.
    let fallback = active_topics
        .first()
        .map(|t| t.id)
        .unwrap_or(default_topic_id);

    let active_list = active_topics
        .iter()
        .map(|t| format!("  - id={} label=\"{}\"", t.id, t.label))
        .collect::<Vec<_>>()
        .join("\n");

    let system_prompt = format!(
        "You are a topic-routing classifier. Given a user message and the list of \
         currently active conversation topics in this channel, output exactly one \
         JSON object — no prose, no markdown — picking either an existing topic by \
         id, OR proposing a new short label (2-4 words, lowercase) for a new topic.\n\
         \n\
         RULES:\n\
         - Greetings, thanks, acknowledgements, single-word replies, and continuations \
           of the previous topic ALWAYS map to the most-recent existing topic (the \
           first id in the list).\n\
         - Only propose a new topic when the message clearly introduces a distinct \
           subject the active topics don't cover.\n\
         - Labels are short noun phrases describing the SUBJECT, not the action. \
           Good: \"avalon copilot\", \"car warmup\", \"tax filing\". \
           Bad: \"asking question\", \"new task\", \"misc\".\n\
         \n\
         OUTPUT — exactly one of these two shapes:\n\
         {{\"topic_id\": <id>}}\n\
         {{\"new_topic\": true, \"label\": \"<label>\"}}\n\
         \n\
         Active topics (most-recent first):\n\
         {active_list}"
    );

    // Hard cap on classifier time — we'd rather route to default than block the user.
    let call = tokio::time::timeout(
        Duration::from_secs(5),
        llm.chat_with_system(&system_prompt, trimmed),
    )
    .await;

    let raw = match call {
        Ok(Ok(text)) => text,
        Ok(Err(e)) => {
            warn!("Topic classifier LLM error: {e:?} — defaulting to most-recent topic");
            return Classification::Existing(fallback);
        }
        Err(_) => {
            warn!("Topic classifier timeout (>5s) — defaulting to most-recent topic");
            return Classification::Existing(fallback);
        }
    };

    match parse(&raw, active_topics, fallback) {
        Ok(c) => {
            debug!("Topic classifier: {:?} for {:?}", c, &trimmed.chars().take(60).collect::<String>());
            c
        }
        Err(e) => {
            warn!("Topic classifier parse failed: {e} (raw: {raw:?}) — defaulting to most-recent");
            Classification::Existing(fallback)
        }
    }
}

#[derive(Deserialize)]
struct ClassifierOutput {
    #[serde(default)]
    topic_id: Option<i64>,
    #[serde(default)]
    new_topic: Option<bool>,
    #[serde(default)]
    label: Option<String>,
}

fn parse(raw: &str, active_topics: &[TopicRecord], fallback: i64) -> Result<Classification> {
    // Pull the first JSON object out of the response — Qwen sometimes wraps with
    // a brief prose acknowledgement even when told not to.
    let json_str = extract_json_object(raw)
        .ok_or_else(|| anyhow::anyhow!("no JSON object found"))?;
    let parsed: ClassifierOutput = serde_json::from_str(&json_str)?;

    if let Some(id) = parsed.topic_id {
        // Validate: id must be in the active list. If the LLM hallucinated an id,
        // fall back to the most-recent topic.
        if active_topics.iter().any(|t| t.id == id) {
            return Ok(Classification::Existing(id));
        }
        warn!("Classifier picked unknown topic_id={id}; falling back to {fallback}");
        return Ok(Classification::Existing(fallback));
    }

    if parsed.new_topic == Some(true) {
        let label = parsed
            .label
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| anyhow::anyhow!("new_topic without label"))?;
        return Ok(Classification::New {
            label: normalize_label(label),
        });
    }

    anyhow::bail!("classifier output had neither topic_id nor new_topic")
}

/// Normalize a proposed label: lowercase, collapse whitespace, cap at 32 chars.
/// Defensive — the classifier prompt asks for short lowercase labels but enforce.
fn normalize_label(s: &str) -> String {
    let cleaned: String = s
        .to_lowercase()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    if cleaned.len() <= 32 {
        cleaned
    } else {
        cleaned.chars().take(32).collect()
    }
}

/// Extract the first balanced `{...}` JSON object from a string. Necessary because
/// some model outputs include a prose preamble ("Sure, here's the classification:")
/// despite the system prompt forbidding it.
fn extract_json_object(s: &str) -> Option<String> {
    let bytes = s.as_bytes();
    let start = bytes.iter().position(|&b| b == b'{')?;
    let mut depth = 0i32;
    let mut in_str = false;
    let mut escape = false;
    for (i, &b) in bytes.iter().enumerate().skip(start) {
        if in_str {
            if escape {
                escape = false;
            } else if b == b'\\' {
                escape = true;
            } else if b == b'"' {
                in_str = false;
            }
            continue;
        }
        match b {
            b'"' => in_str = true,
            b'{' => depth += 1,
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    let slice = &s[start..=i];
                    return Some(slice.to_string());
                }
            }
            _ => {}
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn t(id: i64, label: &str) -> TopicRecord {
        TopicRecord {
            id,
            channel_id: "!c:m".into(),
            label: label.into(),
            thread_root_event_id: None,
            created_at: "".into(),
            last_activity_at: "".into(),
            status: "active".into(),
            persona: None,
        }
    }

    #[test]
    fn extract_json_with_prose_preamble() {
        let raw = "Sure, here you go: {\"topic_id\": 42}";
        assert_eq!(extract_json_object(raw).as_deref(), Some("{\"topic_id\": 42}"));
    }

    #[test]
    fn extract_json_with_nested_braces() {
        let raw = "{\"new_topic\": true, \"label\": \"a {b}\"}";
        assert_eq!(extract_json_object(raw).as_deref(), Some(raw));
    }

    #[test]
    fn parse_existing_id() {
        let topics = vec![t(1, "a"), t(2, "b")];
        let r = parse("{\"topic_id\": 2}", &topics, 1).unwrap();
        assert_eq!(r, Classification::Existing(2));
    }

    #[test]
    fn parse_unknown_id_falls_back() {
        let topics = vec![t(1, "a")];
        let r = parse("{\"topic_id\": 99}", &topics, 1).unwrap();
        assert_eq!(r, Classification::Existing(1));
    }

    #[test]
    fn parse_new_topic() {
        let r = parse("{\"new_topic\": true, \"label\": \"Car Warmup\"}", &[], 0).unwrap();
        assert_eq!(r, Classification::New { label: "car warmup".into() });
    }
}
