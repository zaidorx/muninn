//! Query-aware memory gate — Claude Code's "which memories to attach"
//! discriminator, applied to Muninn's retrieved memory candidates.
//!
//! Hybrid FTS5 + vector retrieval ranks by lexical/semantic overlap, which
//! pulls in memories that merely share keywords with the message but aren't
//! actually relevant to answering it (a profile fact about "performance" on any
//! question containing that word). This asks a small/fast LLM (classifier_llm =
//! odin-small in prod) to keep only the candidates clearly useful for THIS
//! message, before they're injected into the system prompt.
//!
//! **Default off.** Adds one classifier call per turn whenever memories are
//! retrieved. Ship retrieval as-is, observe, then flip
//! `[memory] memory_slicer_enabled = true` to opt in.
//!
//! Fail-open: any error, unparseable output, or model returning nothing keeps
//! ALL candidates, so a slow/down classifier can never silently strip memory.
//! A successful, parseable selection IS honored even when it drops everything —
//! that's the point of the gate.

use tracing::{debug, warn};

use crate::llm::LlmClient;

const SLICER_SYSTEM_PROMPT: &str = "You are a relevance gate for an assistant's \
memory. You receive a numbered list of remembered facts and the user's next \
message. Return a JSON array of the numbers of the facts that are clearly useful \
for answering THIS message — e.g. they supply a value/name/preference the answer \
needs, or continue the thread the message is about. Match on what the message is \
ABOUT, not on shared keywords. Be selective: omit a fact if you are unsure. \
Return [] if none are relevant. Output ONLY the JSON array of numbers, nothing else.";

/// Filter `candidates` down to those the classifier judges relevant to `query`.
/// Returns the kept subset, preserving original order. Fails open (returns all
/// candidates unchanged) on any error or unparseable response.
pub async fn slice(llm: &LlmClient, query: &str, candidates: &[String]) -> Vec<String> {
    if candidates.len() < 2 || query.trim().is_empty() {
        return candidates.to_vec();
    }

    let mut listed = String::new();
    for (i, c) in candidates.iter().enumerate() {
        listed.push_str(&format!("{}. {}\n", i + 1, c));
    }
    let user_prompt = format!(
        "Remembered facts:\n{listed}\nUser's next message:\n{query}\n\nReturn the JSON array of relevant fact numbers.",
    );

    let raw = match llm.chat_with_system(SLICER_SYSTEM_PROMPT, &user_prompt).await {
        Ok(r) => r,
        Err(e) => {
            warn!("Memory slicer LLM call failed ({e:?}) — keeping all candidates");
            return candidates.to_vec();
        }
    };

    match parse_indices(&raw, candidates.len()) {
        Some(indices) => {
            let kept: Vec<String> = indices.iter().map(|&i| candidates[i].clone()).collect();
            debug!("Memory slicer kept {}/{} candidates", kept.len(), candidates.len());
            kept
        }
        None => {
            warn!("Memory slicer returned unparseable selection — keeping all candidates");
            candidates.to_vec()
        }
    }
}

/// Parse a JSON array of 1-based fact numbers into deduped, in-range, sorted
/// 0-based indices. Returns None if the response isn't a parseable array (so
/// the caller can fail open). An empty array parses to `Some(vec![])`.
fn parse_indices(raw: &str, len: usize) -> Option<Vec<usize>> {
    let cleaned = raw
        .trim()
        .trim_start_matches("```json")
        .trim_start_matches("```")
        .trim_end_matches("```")
        .trim();
    let nums: Vec<i64> = serde_json::from_str(cleaned).ok()?;
    let mut idx: Vec<usize> = nums
        .into_iter()
        .filter_map(|n| {
            let z = n - 1;
            (z >= 0 && (z as usize) < len).then_some(z as usize)
        })
        .collect();
    idx.sort_unstable();
    idx.dedup();
    Some(idx)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_and_orders_indices() {
        assert_eq!(parse_indices("[3, 1, 1]", 5), Some(vec![0, 2]));
    }

    #[test]
    fn parses_fenced_array() {
        assert_eq!(parse_indices("```json\n[2]\n```", 3), Some(vec![1]));
    }

    #[test]
    fn empty_selection_is_honored() {
        assert_eq!(parse_indices("[]", 4), Some(vec![]));
    }

    #[test]
    fn out_of_range_dropped() {
        assert_eq!(parse_indices("[1, 9, 0, -2]", 3), Some(vec![0]));
    }

    #[test]
    fn unparseable_is_none() {
        assert!(parse_indices("the relevant ones are 1 and 2", 3).is_none());
    }
}
