//! Query-aware profile slicer — Honcho's "what about the user matters for
//! THIS message" innovation, layered on top of the static profile from
//! `user_profile.rs`.
//!
//! At each turn from a known user, instead of injecting the full 1500-char
//! cached profile, ask a small/fast LLM (classifier_llm = odin-small in prod)
//! to extract the 1–3 sentences most relevant to the incoming message. Falls
//! back to the full profile on any failure so a slow/down odin-small can't
//! turn into a UX regression.
//!
//! **Default off.** This adds an LLM call to the hot path of every turn from a
//! known user. The latency budget on odin-small (Qwen 3.5 4B) is sub-second
//! but real. Ship B1 (static profile), observe baseline, then flip
//! `[memory] profile_slicer_enabled = true` to opt in.

use anyhow::Result;
use tracing::debug;

use crate::llm::LlmClient;

const SLICER_SYSTEM_PROMPT: &str = "You receive a user profile and the user's \
next message. Return the 1–3 sentences from the profile that matter most for \
answering THIS message. Preserve the original wording. If nothing in the \
profile is relevant to the message, return an empty string. Output ONLY the \
extracted sentences (or empty) — no preamble, no commentary.";

/// Slice the cached profile down to what matters for `query`. Three outcomes:
/// - `Ok(Some(text))` — model picked a relevant slice (already char-capped)
/// - `Ok(None)` — model said nothing in the profile is relevant; caller may
///   choose to inject nothing (Honcho-aggressive) or fall back
/// - `Err(_)` — LLM call failed; caller should fall back to the full profile
pub async fn slice(
    llm: &LlmClient,
    profile: &str,
    query: &str,
    max_chars: usize,
) -> Result<Option<String>> {
    if profile.trim().is_empty() || query.trim().is_empty() {
        return Ok(None);
    }

    let user_prompt = format!(
        "Profile:\n{profile}\n\nUser's next message:\n{query}\n\nReturn the most-relevant sentences only.",
    );

    let started = std::time::Instant::now();
    let raw = llm
        .chat_with_system(SLICER_SYSTEM_PROMPT, &user_prompt)
        .await?;
    let elapsed = started.elapsed();

    let trimmed = raw.trim();
    if trimmed.is_empty() {
        debug!("Profile slicer returned empty (no relevant slice); elapsed {elapsed:?}");
        return Ok(None);
    }

    let capped = clamp_to_chars(trimmed, max_chars);
    debug!(
        "Profile slicer produced {} chars in {:?}",
        capped.chars().count(),
        elapsed,
    );
    Ok(Some(capped))
}

/// Hard char cap that respects UTF-8 boundaries. Duplicated from
/// `user_profile.rs` to keep each module self-contained — the helper is 6
/// lines and shared mutation isn't worth the dependency.
fn clamp_to_chars(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        return s.to_string();
    }
    let mut out: String = s.chars().take(max_chars.saturating_sub(1)).collect();
    out.push('…');
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clamp_passes_through_short() {
        assert_eq!(clamp_to_chars("hi", 100), "hi");
    }

    #[test]
    fn clamp_caps_long() {
        let s = "x".repeat(1000);
        let out = clamp_to_chars(&s, 50);
        assert_eq!(out.chars().count(), 50);
        assert!(out.ends_with('…'));
    }
}
