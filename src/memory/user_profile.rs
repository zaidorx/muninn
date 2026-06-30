//! Per-user dialectic profile — Honcho-lite, static phase (v0.12).
//!
//! For each user with ≥ `min_memories` personal-scoped memories, the
//! maintenance worker periodically distills their top-importance memories into
//! a single ≤`max_chars` "About <user>" block. The block is cached in
//! `user_profiles` and injected into the system prompt on every turn from that
//! sender — warm context without a retrieval round-trip, and (Hermes-style)
//! hard-capped so the agent has to distill rather than accumulate.
//!
//! **Query-aware slicing** (the actual Honcho innovation — picking the slice
//! that matters for the incoming message) is deferred to a v0.13 follow-up.
//! The hot path then needs an LLM call per turn; we want B1 in production
//! first to observe baseline latency before adding that.

use anyhow::Result;
use chrono::{Duration as ChronoDuration, NaiveDateTime, Utc};
use tracing::{debug, info, warn};

use crate::llm::LlmClient;

use super::store::MemoryStore;

/// Configuration for the profile worker.
#[derive(Clone, Debug)]
pub struct ProfileConfig {
    /// Master switch.
    pub enabled: bool,
    /// Don't generate a profile until the user has at least this many personal
    /// memories. Below this, the agent has too little signal to distill.
    pub min_memories: usize,
    /// Hard char cap on profile_text. The LLM is told to fit within this.
    pub max_chars: usize,
    /// Regenerate when the cached profile is older than this many hours.
    pub refresh_after_hours: i64,
    /// How many top-importance memories to feed the LLM per distillation.
    pub distill_top_n: usize,
}

impl Default for ProfileConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            min_memories: 10,
            max_chars: 1500,
            refresh_after_hours: 24,
            distill_top_n: 40,
        }
    }
}

const DISTILL_SYSTEM_PROMPT: &str = "You distill a user's profile from a list of \
remembered facts about them. Output ONE compact paragraph (no headers, no \
bullets, no preamble) that captures who they are, what they care about, how \
they like to be helped, recurring concerns, and any communication preferences. \
Write in third person as a briefing for an assistant. Be specific and \
useful — drop generic filler. Hard limit: fit within the character cap given.";

/// Generate the prompt fed to the distillation LLM call.
fn distill_user_prompt(display_name: &str, memories: &[String], max_chars: usize) -> String {
    let list = memories
        .iter()
        .map(|m| format!("- {m}"))
        .collect::<Vec<_>>()
        .join("\n");
    format!(
        "User: {display_name}\nMax {max_chars} characters.\n\nMemories about them:\n{list}\n\n\
        Write the distilled profile now.",
    )
}

/// Generate (or refresh) profiles for every user who qualifies. Skips users
/// whose cached profile is still fresh per `refresh_after_hours`. Returns the
/// number of profiles written.
pub async fn run_profile_pass(
    store: &MemoryStore,
    llm: &LlmClient,
    cfg: &ProfileConfig,
) -> Result<usize> {
    if !cfg.enabled {
        return Ok(0);
    }

    let candidates = store.users_with_personal_memories(cfg.min_memories).await?;
    debug!("Profile pass: {} candidate user(s)", candidates.len());

    let now = Utc::now().naive_utc();
    let refresh_window = ChronoDuration::hours(cfg.refresh_after_hours);
    let mut written = 0;

    for (user_id, mem_count) in &candidates {
        // Skip if a fresh profile already exists.
        if let Some((_, generated_at, _)) = store.get_user_profile(user_id).await? {
            if let Ok(ts) = NaiveDateTime::parse_from_str(&generated_at, "%Y-%m-%dT%H:%M:%S%.fZ") {
                if now - ts < refresh_window {
                    continue;
                }
            }
        }

        match regenerate_for(store, llm, cfg, user_id).await {
            Ok(()) => {
                written += 1;
                info!(
                    "Generated profile for user '{user_id}' ({mem_count} source memories)"
                );
            }
            Err(e) => warn!("Profile gen failed for {user_id}: {e:?}"),
        }
    }

    Ok(written)
}

/// Force a profile regeneration for one user (bypasses freshness check).
/// Used by `!regenerate-profile` and the maintenance call path.
pub async fn regenerate_for(
    store: &MemoryStore,
    llm: &LlmClient,
    cfg: &ProfileConfig,
    user_id: &str,
) -> Result<()> {
    let memories = store.top_personal_memories(user_id, cfg.distill_top_n).await?;
    if memories.is_empty() {
        return Ok(());
    }
    // user_id doubles as a fallback display name — the LLM only uses it as a
    // referent for "the user". The richer display_name lives in UserRegistry
    // but that's a separate connection and not worth threading here just for a
    // prompt token.
    let user_prompt = distill_user_prompt(user_id, &memories, cfg.max_chars);
    let raw = llm
        .chat_with_system(DISTILL_SYSTEM_PROMPT, &user_prompt)
        .await?;
    let trimmed = clamp_to_chars(raw.trim(), cfg.max_chars);
    store
        .upsert_user_profile(user_id, &trimmed, memories.len())
        .await?;
    Ok(())
}

/// Hard char cap that respects UTF-8 boundaries. Mirrors the discipline of
/// Hermes' fixed-byte limits — the LLM's "within {max_chars}" instruction is
/// advisory; this is the enforcement.
fn clamp_to_chars(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        return s.to_string();
    }
    let mut out: String = s.chars().take(max_chars.saturating_sub(1)).collect();
    out.push('…');
    out
}

/// Wrapper used by the maintenance worker — runs the pass and warn-logs (not
/// errors) on failure so a flaky Ollama embedding call can't take down the
/// whole maintenance cycle.
pub(crate) async fn run_or_warn(store: &MemoryStore, llm: &LlmClient, cfg: &ProfileConfig) {
    match run_profile_pass(store, llm, cfg).await {
        Ok(0) => {}
        Ok(n) => info!("Profile worker regenerated {n} user profile(s)"),
        Err(e) => warn!("Profile worker failed: {e:?}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clamp_passes_through_short_strings() {
        let s = "short profile";
        assert_eq!(clamp_to_chars(s, 100), s);
    }

    #[test]
    fn clamp_caps_long_strings_with_ellipsis() {
        let s = "a".repeat(2000);
        let out = clamp_to_chars(&s, 100);
        assert_eq!(out.chars().count(), 100);
        assert!(out.ends_with('…'));
    }

    #[test]
    fn clamp_respects_utf8_boundaries() {
        // 50 multi-byte chars (each 'é' is 2 bytes) — total 100 bytes, 50 chars.
        let s: String = std::iter::repeat('é').take(50).collect();
        let out = clamp_to_chars(&s, 20);
        // Must produce a valid UTF-8 string of <= 20 chars.
        assert!(out.chars().count() <= 20);
        assert!(out.is_char_boundary(out.len()));
    }
}
