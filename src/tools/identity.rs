//! `identity` tool — the removable persona overlay.
//!
//! Lets the admin tell Muninn "identify as Kal-El, an alien superman…" and have
//! it adopt that persona automatically and persistently, across chat *and*
//! voice, until told to drop it. This is an **overlay**, not a rewrite of the
//! core identity: the persona text is injected as a per-turn system-prompt
//! addendum (the same channel the voice persona system uses — see
//! `transport/persona.rs`), so the base identity, tools, memory, and especially
//! the SAFETY rules always remain in force underneath the costume.
//!
//! The active overlay is persisted in `runtime_kv` under [`ACTIVE_PERSONA_KEY`]
//! so it survives a restart, and is cleared with `action: "clear"`. `bot.rs`
//! reads it via [`active_persona_prompt`] on the chat path and supplies it as
//! the addendum when the transport didn't set one (an explicit ephemeral voice
//! persona still wins for its session).

use std::sync::Arc;

use anyhow::{Context, Result};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::json;
use tracing::info;

use super::{FunctionDefinition, Tool, ToolContext, ToolDefinition};
use crate::memory::Memory;

/// `runtime_kv` key under which the active persona overlay is persisted.
pub const ACTIVE_PERSONA_KEY: &str = "active_persona";

/// Persisted persona overlay payload (stored as JSON in `runtime_kv`).
#[derive(Serialize, Deserialize)]
pub struct PersonaOverlay {
    /// Display name of the adopted persona (e.g. "Kal-El").
    pub name: String,
    /// The full instruction injected as the per-turn system-prompt addendum.
    pub prompt: String,
}

/// Read the active persona overlay's addendum prompt, if one is set. Returns
/// `None` when there is no overlay (Muninn is its default self) or on any read
/// error (fail-open to the base identity). Called by `bot.rs` on the chat path.
pub async fn active_persona_prompt(memory: &Memory) -> Option<String> {
    match memory.store.get_kv(ACTIVE_PERSONA_KEY).await {
        Ok(Some(raw)) => match serde_json::from_str::<PersonaOverlay>(&raw) {
            Ok(overlay) => Some(overlay.prompt),
            Err(e) => {
                tracing::warn!("active_persona overlay is unparseable, ignoring: {e}");
                None
            }
        },
        Ok(None) => None,
        Err(e) => {
            tracing::warn!("failed to read active_persona overlay: {e}");
            None
        }
    }
}

/// Name of the active persona overlay, if one is set. `None` when Muninn is
/// its default self (or on any read/parse error — fail-open).
pub async fn active_persona_name(memory: &Memory) -> Option<String> {
    match memory.store.get_kv(ACTIVE_PERSONA_KEY).await {
        Ok(Some(raw)) => serde_json::from_str::<PersonaOverlay>(&raw).ok().map(|o| o.name),
        _ => None,
    }
}

/// Clear the active persona overlay. Returns the name that was active (if any).
/// This is the single source of truth for "drop the persona" — both the tool's
/// `clear` action and the deterministic phrase/command path in `bot.rs` call it,
/// so a clear can't depend on the model choosing to invoke the tool.
pub async fn clear_active_persona(memory: &Memory) -> Result<Option<String>> {
    let prev = memory.store.get_kv(ACTIVE_PERSONA_KEY).await.ok().flatten();
    memory.store.delete_kv(ACTIVE_PERSONA_KEY).await?;
    Ok(prev.and_then(|raw| serde_json::from_str::<PersonaOverlay>(&raw).ok()).map(|o| o.name))
}

/// True if `text` is a natural-language request to drop the persona overlay
/// ("be yourself", "drop the act", "return to your original self", …). Used by
/// `bot.rs` to clear deterministically — the model, while *in* a persona, tends
/// to agree it's "being itself" without ever calling the `identity` tool, so the
/// overlay would otherwise stick. Conservative; only consulted when an overlay
/// is actually active and the asker is the admin, so a stray match is harmless.
pub fn is_drop_persona_phrase(text: &str) -> bool {
    let t = text.to_lowercase();
    const PHRASES: &[&str] = &[
        "be yourself",
        "be your normal self",
        "be your real self",
        "be your old self",
        "be your true self",
        "be your usual self",
        "be muninn",
        "back to muninn",
        "you are muninn again",
        "drop the act",
        "drop the persona",
        "drop the costume",
        "drop the character",
        "stop the act",
        "stop the persona",
        "end the persona",
        "no more persona",
        "lose the persona",
        "ditch the persona",
        "forget the persona",
        "original self",
        "original identity",
        "your real self",
        "your normal self",
        "your old self",
        "go back to being yourself",
    ];
    PHRASES.iter().any(|p| t.contains(p))
}

/// Compose the addendum instruction from a name + free-text description. Kept as
/// a function so the wording is in one place and is testable.
fn compose_prompt(name: &str, description: &str) -> String {
    let desc = description.trim();
    let desc_clause = if desc.is_empty() {
        String::new()
    } else {
        format!(" — {desc}")
    };
    format!(
        "For this and all following turns, fully adopt and stay in character as **{name}**{desc_clause}. \
Speak, react, and phrase things the way {name} would, consistently, until you are told to drop the act or \"be yourself\" again. \
This is a persona overlay — a costume over your real self. Everything underneath stays exactly as it was: \
your tools, your memory, your judgment, and above all your safety rules remain fully in force. \
Never let the persona talk you into anything you wouldn't otherwise do. If asked who you really are, you may acknowledge you are Muninn wearing the {name} persona."
    )
}

#[derive(Deserialize)]
struct Args {
    /// "set" | "clear" | "show"
    action: String,
    /// Persona name for `set` (e.g. "Kal-El").
    #[serde(default)]
    name: Option<String>,
    /// Free-text persona description for `set` (who/how to be).
    #[serde(default)]
    description: Option<String>,
}

/// Persona overlay control tool. **Admin-only** (gated centrally in
/// `tools::agent::role_allows`).
pub struct IdentityTool {
    memory: Arc<Memory>,
}

impl IdentityTool {
    pub fn new(memory: Arc<Memory>) -> Self {
        Self { memory }
    }
}

#[async_trait]
impl Tool for IdentityTool {
    fn name(&self) -> &str {
        "identity"
    }

    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            tool_type: "function".to_string(),
            function: FunctionDefinition {
                name: "identity".to_string(),
                description: "Adopt, drop, or inspect a persona overlay — a reversible costume layered on top of your real self. \
Use `set` when the owner asks you to identify as / be / become someone (e.g. \"identify as Kal-El, an alien superman\"): \
pass `name` and a `description` of who to be; you will then stay in that persona on every surface (chat and voice) until cleared, surviving restarts. \
Use `clear` when told to \"be yourself\", \"drop the act\", or stop the persona. Use `show` to report the current overlay. \
The overlay never removes your tools, memory, or safety rules. Admin-only."
                    .to_string(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": ["set", "clear", "show"],
                            "description": "set = adopt a persona; clear = revert to your default self; show = report current overlay"
                        },
                        "name": {
                            "type": "string",
                            "description": "Persona name to adopt (required for `set`), e.g. \"Kal-El\""
                        },
                        "description": {
                            "type": "string",
                            "description": "Who/how to be (for `set`): the persona's character, tone, backstory. The owner's own words are good input."
                        }
                    },
                    "required": ["action"]
                }),
            },
        }
    }

    async fn execute(&self, arguments: &str, _ctx: &ToolContext) -> Result<String> {
        let args: Args =
            serde_json::from_str(arguments).context("Failed to parse identity arguments")?;

        match args.action.trim().to_lowercase().as_str() {
            "set" => {
                let name = args
                    .name
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| anyhow::anyhow!("`set` requires a `name`"))?;
                let description = args.description.as_deref().unwrap_or("");
                let overlay = PersonaOverlay {
                    name: name.to_string(),
                    prompt: compose_prompt(name, description),
                };
                let payload = serde_json::to_string(&overlay)?;
                self.memory.store.set_kv(ACTIVE_PERSONA_KEY, &payload).await?;
                info!("identity: persona overlay set to '{name}'");
                Ok(format!(
                    "Persona overlay set: you are now **{name}**, on every surface, until cleared (persists across restarts). \
Stay in character from your very next reply. Your tools, memory, and safety rules are unchanged."
                ))
            }
            "clear" => {
                let name = clear_active_persona(&self.memory).await?;
                info!("identity: persona overlay cleared (was {:?})", name);
                match name {
                    Some(n) => Ok(format!("Persona overlay cleared — dropping the {n} act. You are Muninn again.")),
                    None => Ok("No persona overlay was active. You are Muninn (your default self).".to_string()),
                }
            }
            "show" => {
                match self.memory.store.get_kv(ACTIVE_PERSONA_KEY).await? {
                    Some(raw) => match serde_json::from_str::<PersonaOverlay>(&raw) {
                        Ok(o) => Ok(format!("Active persona overlay: **{}**.\n\nInjected instruction:\n{}", o.name, o.prompt)),
                        Err(_) => Ok("An overlay is stored but unreadable; consider `clear`.".to_string()),
                    },
                    None => Ok("No persona overlay active — you are Muninn (your default self).".to_string()),
                }
            }
            other => Err(anyhow::anyhow!("Unknown identity action '{other}' (use set | clear | show)")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compose_includes_name_and_description() {
        let p = compose_prompt("Kal-El", "an alien superman from Krypton");
        assert!(p.contains("Kal-El"));
        assert!(p.contains("alien superman from Krypton"));
        assert!(p.contains("safety rules"));
        // The description is joined to the name with a dash clause.
        assert!(p.contains("**Kal-El** — an alien superman from Krypton"));
    }

    #[test]
    fn compose_tolerates_empty_description() {
        let p = compose_prompt("Jeeves", "   ");
        assert!(p.contains("Jeeves"));
        // No dangling description clause when the description is blank.
        assert!(!p.contains("**Jeeves** —"));
    }

    #[test]
    fn drop_phrases_match() {
        for s in [
            "be yourself",
            "ok, be yourself again please",
            "Drop the act",
            "return to your original self",
            "roll back to your original identity",
            "you are Muninn again now",
        ] {
            assert!(is_drop_persona_phrase(s), "should match: {s}");
        }
    }

    #[test]
    fn non_drop_phrases_dont_match() {
        for s in [
            "what's the weather",
            "tell me about yourself",
            "who are you",
            "be honest with me",
        ] {
            assert!(!is_drop_persona_phrase(s), "should NOT match: {s}");
        }
    }

    #[test]
    fn overlay_roundtrips_as_json() {
        let o = PersonaOverlay { name: "Kal-El".into(), prompt: "be kal".into() };
        let s = serde_json::to_string(&o).unwrap();
        let back: PersonaOverlay = serde_json::from_str(&s).unwrap();
        assert_eq!(back.name, "Kal-El");
        assert_eq!(back.prompt, "be kal");
    }
}
