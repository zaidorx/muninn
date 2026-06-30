//! Onboarding state machine for ephemeral (unknown-speaker) sessions.
//! M3b of project_wake_word_free_voice. Deterministic — no LLM in the
//! state transitions themselves, only in the optional name extraction.
//!
//! Runs as a PARALLEL track alongside the conversation. The conversation
//! is never blocked on identification; we just nudge the assistant's
//! system prompt when it's time to ask, and we watch the reply stream
//! for a name when we asked one.
//!
//! v0 scope:
//! - Track state per ephemeral session
//! - Triggers: Strategy C (identity-class question) + Strategy B
//!   (4-turn chit-chat safety net)
//! - Name extraction with regex (matches "I'm X" / "my name is X" /
//!   "this is X" / single-word reply when we just asked)
//! - On NameCaptured: detect impersonation by checking known
//!   `display_name`s in UserRegistry
//! - On approval requested: log only — Matrix DM cross-channel correlation
//!   + pyannote enrollment lands when M3c (auth_events) ships, since both
//!   need the same audit table to coordinate.

use once_cell::sync::Lazy;
use regex::Regex;

/// Trigger threshold for Strategy B: ask once after this many turns of
/// pure chit-chat without the conversation tripping an identity-class
/// question. Pairs of (user, assistant) count as 2 turns each.
const CHITCHAT_SAFETY_NET_TURNS: usize = 8;  // 4 user/assistant pairs

#[derive(Debug, Clone)]
#[allow(dead_code)]  // Variant fields read by M3c audit-table writers + future approval handler.
pub enum OnboardingState {
    /// Default. We haven't asked for a name yet.
    NotStarted,
    /// We just nudged the system prompt to ask. The next user utterance
    /// is the candidate name.
    AskedName,
    /// We extracted a name from the user's reply.
    NameCaptured(String),
    /// The captured name matches a known `display_name` in UserRegistry —
    /// possible impersonation. The DM-to-real-user flow lives in M3c.
    ClaimedKnownName(String),
    /// Logged a request that someone-who-lives-here approve enrollment.
    /// In v0 this is log-only; M3c wires the real Matrix DM + pyannote
    /// /enroll on approval.
    AwaitingApproval { name: String, claimed_known: bool },
}

impl Default for OnboardingState {
    fn default() -> Self { Self::NotStarted }
}

/// Identity-class question detector — when matched, the unknown-session
/// has tripped Strategy C and we should ask for a name. Matches questions
/// about household state, residents, or anything that needs identity to
/// answer ("who am I", "what's my schedule", "is the basement light on").
static IDENTITY_TRIGGER_RE: Lazy<Regex> = Lazy::new(|| {
    // Weather / time / public information are NOT triggers — they're the
    // chit-chat surface unknowns can use safely, and they're explicitly
    // ALWAYS_ON in the role filter (agent.rs). Trigger only on questions
    // that need household state, residents, or device control.
    Regex::new(
        r"(?i)\b(who am i|what'?s? my|my (name|schedule|calendar|house|home|wife|husband|kids|family)|the (basement|kitchen|living|bedroom|sunroom|garage|office|bar)|what'?s? the (temperature) (in|of)|how many|is the (basement|kitchen|living|bedroom|sunroom|garage|office|bar|light|door|lock|window)|are the (lights|doors|windows)|turn (on|off)|set the|^lock|^unlock|who('?s| is) home|how do i)",
    )
    .unwrap()
});

/// Decide whether the assistant should ask for a name on this turn.
/// Pre-call: caller passes the current state, the user's last utterance,
/// and the session's turn count (incl. the just-appended user turn).
pub fn should_ask_name(state: &OnboardingState, turn_count: usize, last_user_text: &str) -> bool {
    if !matches!(state, OnboardingState::NotStarted) {
        return false;
    }
    // Strategy C: identity-class question.
    if IDENTITY_TRIGGER_RE.is_match(last_user_text) {
        return true;
    }
    // Strategy B: safety-net after sustained chit-chat.
    turn_count >= CHITCHAT_SAFETY_NET_TURNS
}

/// Try to extract a name from the user's reply when we just asked. Returns
/// None when nothing name-shaped was found. The extraction is deliberately
/// conservative — false positives are worse than missing a name (we just
/// don't promote the session, vs claiming someone is "Yes" or "Hello").
pub fn extract_name(text: &str) -> Option<String> {
    let trimmed = text.trim();
    if trimmed.is_empty() { return None; }

    // Patterns: "I'm Steve", "I am Steve", "my name is Steve", "this is Steve",
    // "Steve here", "It's Steve". Capture the first capitalized word after.
    static NAMED_PATTERNS: Lazy<Vec<Regex>> = Lazy::new(|| vec![
        Regex::new(r"(?i)\b(?:i'?m|i am|name is|name's|this is|it'?s)\s+([A-Z][a-zA-Z'-]{1,30})\b").unwrap(),
        Regex::new(r"\b([A-Z][a-zA-Z'-]{1,30})\s+here\b").unwrap(),
    ]);

    for re in NAMED_PATTERNS.iter() {
        if let Some(caps) = re.captures(trimmed) {
            let name = caps.get(1)?.as_str().trim();
            if is_plausible_name(name) {
                return Some(name.to_string());
            }
        }
    }

    // Bare-word reply: when the whole utterance is one or two capitalized
    // words ("Steve" / "Steve Lopez"), take it as a name. Avoids matching
    // sentences like "yes please" or "I don't know".
    let bare_one_or_two: Lazy<Regex> = Lazy::new(|| {
        Regex::new(r"^([A-Z][a-zA-Z'-]{1,30})(?:\s+([A-Z][a-zA-Z'-]{1,30}))?\.?$").unwrap()
    });
    if let Some(caps) = bare_one_or_two.captures(trimmed) {
        let name = caps.get(1)?.as_str();
        if is_plausible_name(name) {
            return Some(name.to_string());
        }
    }
    None
}

/// Reject obvious not-names: greetings, fillers, and assertions that the
/// unknown speaker uttered a single capitalized word that isn't actually
/// a name. Keep the list short — the real defense is the requirement
/// that the LLM just asked.
fn is_plausible_name(s: &str) -> bool {
    const REJECT: &[&str] = &[
        "Yes", "No", "Hello", "Hi", "Hey", "Okay", "OK", "Sure", "Maybe",
        "Nothing", "Nope", "Yeah", "Sorry", "Please", "Thanks", "Thank",
        "What", "Why", "Who", "Where", "When", "How",
    ];
    !REJECT.iter().any(|r| r.eq_ignore_ascii_case(s))
}

/// System-prompt addendum for the current state. Empty string means no
/// nudge for this turn. Concatenated after the privacy-guard prompt by
/// the BotCore caller.
pub fn system_prompt_addendum(state: &OnboardingState) -> &'static str {
    match state {
        OnboardingState::NotStarted => "",
        OnboardingState::AskedName =>
            "\n\nIMPORTANT: also ask the speaker their name in this reply, naturally and \
             at the end. Phrasing examples: \"By the way — I don't think we've met. \
             What's your name?\", \"Before I forget, what should I call you?\". One short \
             sentence. Don't make a big deal of it.",
        OnboardingState::NameCaptured(name) => {
            // Static lifetime requirement — log only, no formatting.
            tracing::debug!("[onboarding] NameCaptured({name}) — addendum is empty for this turn");
            ""
        }
        OnboardingState::ClaimedKnownName(_) => {
            // Treat as unknown for the duration; never reveal the suspicion.
            // Keep the conversation polite, don't accept the claim, defer
            // confirmation to the out-of-band Matrix DM that lands in M3c.
            "\n\nIMPORTANT: the speaker just claimed a name that matches someone in this \
             household, but you can't verify them by voice. Acknowledge their reply \
             warmly but neutrally — do NOT call them by the claimed name, do NOT confirm \
             they are who they say. Continue helping with weather/time/general topics only."
        }
        OnboardingState::AwaitingApproval { .. } =>
            "\n\nIMPORTANT: enrollment is pending approval from a household member. \
             Continue the conversation normally; you may help with general questions \
             but do not reveal household details or take actions on devices.",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_trigger_fires() {
        assert!(should_ask_name(&OnboardingState::NotStarted, 1, "is the basement light on?"));
        assert!(should_ask_name(&OnboardingState::NotStarted, 1, "what's the temperature in the kitchen?"));
        assert!(should_ask_name(&OnboardingState::NotStarted, 1, "who is home?"));
    }

    #[test]
    fn chitchat_does_not_trigger_until_safety_net() {
        assert!(!should_ask_name(&OnboardingState::NotStarted, 2, "what's the weather?"));
        assert!(!should_ask_name(&OnboardingState::NotStarted, 6, "tell me a joke"));
        assert!(should_ask_name(&OnboardingState::NotStarted, 8, "and another one?"));
    }

    #[test]
    fn no_re_ask_in_other_states() {
        assert!(!should_ask_name(&OnboardingState::AskedName, 99, "is the kitchen light on?"));
        assert!(!should_ask_name(&OnboardingState::NameCaptured("Steve".into()), 99, "is the kitchen light on?"));
    }

    #[test]
    fn name_extraction_patterns() {
        assert_eq!(extract_name("I'm Steve").as_deref(), Some("Steve"));
        assert_eq!(extract_name("My name is Sarah Johnson").as_deref(), Some("Sarah"));
        assert_eq!(extract_name("Steve here").as_deref(), Some("Steve"));
        assert_eq!(extract_name("This is Jamie").as_deref(), Some("Jamie"));
        assert_eq!(extract_name("Steve").as_deref(), Some("Steve"));
        assert_eq!(extract_name("Steve Lopez").as_deref(), Some("Steve"));
    }

    #[test]
    fn name_extraction_rejects_non_names() {
        assert_eq!(extract_name("Hello"), None);
        assert_eq!(extract_name("Yes please"), None);
        assert_eq!(extract_name("I don't know"), None);
        assert_eq!(extract_name(""), None);
        assert_eq!(extract_name("what?"), None);
    }
}
