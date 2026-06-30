use std::sync::Arc;

use anyhow::{Context, Result};
use async_trait::async_trait;
use reqwest::Client;
use serde::Deserialize;
use serde_json::json;
use tracing::{debug, info};

use super::{FunctionDefinition, Tool, ToolContext, ToolDefinition};
use crate::tts::TtsRouter;

pub struct SpeakTool {
    client: Client,
    /// Standalone voice-server URL (`:7799`). Used only as a fallback when the
    /// native router isn't configured. `None` once fully cut over.
    server_url: Option<String>,
    /// Native TTS router (direct HA `tts.speak`). When set, it's used instead
    /// of POSTing to the standalone voice-server. See `handout_voice_server_decommission`.
    native: Option<Arc<TtsRouter>>,
}

#[derive(Deserialize)]
struct SpeakArgs {
    message: String,
    #[serde(default)]
    speaker: Option<String>,
    #[serde(default)]
    voice: Option<String>,
}

impl SpeakTool {
    pub fn new(server_url: Option<&str>, native: Option<Arc<TtsRouter>>) -> Self {
        Self {
            client: Client::builder()
                .timeout(std::time::Duration::from_secs(120))
                .build()
                .expect("Failed to build HTTP client"),
            server_url: server_url.map(|u| u.trim_end_matches('/').to_string()),
            native,
        }
    }
}

/// English-voice shortcuts that have a Spanish sibling. Only voices where
/// speaking Spanish through the English variant is clearly wrong belong here —
/// the remap silently overrides the LLM's choice, so keep it narrow.
fn spanish_sibling(voice: &str) -> Option<&'static str> {
    match voice.to_lowercase().as_str() {
        "santa" | "am_santa" => Some("santa-es"),
        _ => None,
    }
}

/// Conservative "is this Spanish?" check for the voice-remap backstop.
/// False negatives are fine (status quo: English voice); false positives would
/// hijack a deliberately-chosen English voice, so require strong signals.
fn looks_spanish(text: &str) -> bool {
    let lower = text.to_lowercase();
    // Spanish-only orthography is an immediate yes.
    if lower.contains('¿') || lower.contains('¡') || lower.contains('ñ') {
        return true;
    }
    if lower.chars().filter(|c| "áéíóúü".contains(*c)).count() >= 2 {
        return true;
    }
    // Otherwise need several distinct common Spanish function words.
    const STOPWORDS: &[&str] = &[
        " el ", " la ", " los ", " las ", " que ", " de ", " del ", " una ",
        " es ", " en ", " con ", " para ", " por ", " muy ", " todos ",
    ];
    let padded = format!(" {} ", lower);
    STOPWORDS.iter().filter(|w| padded.contains(*w)).count() >= 3
}

#[async_trait]
impl Tool for SpeakTool {
    fn name(&self) -> &str {
        "speak"
    }

    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            tool_type: "function".to_string(),
            function: FunctionDefinition {
                name: "speak".to_string(),
                description: "Speak a message aloud on a chosen speaker via the Kai voice server. \
Speaker aliases include: \
'pc'/'desk' (desk voice assistant), \
'living room', 'kitchen', 'bedroom', 'office'. \
You can also pass a raw 'media_player.*' entity id. (Configure your own aliases via [tools.tts] speakers / [tools.music_rooms].) \
Voices — ENGLISH: 'heart' (default Kai voice), 'michael' (radio host), 'santa', 'bella', 'sarah', 'nova', 'daniel', 'george', 'emma'. \
SPANISH: 'santa-es' (Santa speaking Spanish), 'alex', 'dora'. \
PERSONA / CHARACTER voices (use these to say something AS a character, e.g. \"say it in the narrator's voice\"): \
'narrator-en' (dramatic English narrator), 'narrator-es' (Spanish narrator), 'storyteller', 'announcer', 'butler'. \
The voice must match the message language: for Spanish text use a SPANISH voice (e.g. 'santa-es' or 'narrator-es', never 'santa').".to_string(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "message": {
                            "type": "string",
                            "description": "The text to speak aloud."
                        },
                        "speaker": {
                            "type": "string",
                            "description": "Speaker alias or media_player entity id. Defaults to 'pc' (the desk)."
                        },
                        "voice": {
                            "type": "string",
                            "description": "Voice name. Defaults to 'heart'. For a character/persona request ('say it in the narrator's voice') pass the persona voice, e.g. 'narrator-en', 'narrator-es', 'storyteller', 'announcer', 'butler'."
                        }
                    },
                    "required": ["message"]
                }),
            },
        }
    }

    async fn execute(&self, arguments: &str, _ctx: &ToolContext) -> Result<String> {
        let args: SpeakArgs =
            serde_json::from_str(arguments).context("Failed to parse speak arguments")?;

        let speaker = args.speaker.as_deref().unwrap_or("pc");
        let mut voice = args.voice.as_deref().unwrap_or("heart");

        // Backstop: the LLM keeps requesting the English-only 'santa' voice
        // with Spanish text (2026-06-06 deck announcement incident), which
        // Kokoro reads with an anglo accent. If the message looks Spanish and
        // the requested voice has a Spanish sibling, remap deterministically.
        if let Some(sibling) = spanish_sibling(voice) {
            if looks_spanish(&args.message) {
                info!("Speak: Spanish text with English voice '{voice}' — remapping to '{sibling}'");
                voice = sibling;
            }
        }

        debug!("Speak to {} ({}): {}", speaker, voice, args.message);

        // Native path: speak directly through HA tts.speak.
        if let Some(router) = &self.native {
            return Ok(match router.speak(&args.message, speaker, Some(voice)).await {
                Ok(msg) => msg,
                Err(e) => format!("TTS error: {e}"),
            });
        }

        // Fallback: POST to the standalone voice-server.
        let Some(server_url) = self.server_url.as_deref() else {
            return Ok("Speak is unavailable: no native TTS router and no voice-server URL configured.".to_string());
        };

        let resp = self.client
            .post(format!("{server_url}/speak"))
            .header("Content-Type", "application/json")
            .json(&json!({
                "message": args.message,
                "speaker": speaker,
                "voice": voice,
            }))
            .send()
            .await
            .context("Failed to reach voice server")?;

        let status = resp.status();
        let body: serde_json::Value = resp.json().await.unwrap_or_else(|_| json!({}));

        if !status.is_success() {
            let err = body.get("error").and_then(|v| v.as_str()).unwrap_or("unknown error");
            return Ok(format!("Voice server error (HTTP {status}): {err}"));
        }

        let entity = body.get("entity").and_then(|v| v.as_str()).unwrap_or("");
        Ok(format!("Spoke on {speaker} ({entity}) with voice {voice}."))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spanish_santa_remaps() {
        assert_eq!(spanish_sibling("santa"), Some("santa-es"));
        assert_eq!(spanish_sibling("Santa"), Some("santa-es"));
        assert_eq!(spanish_sibling("am_santa"), Some("santa-es"));
        assert_eq!(spanish_sibling("santa-es"), None);
        assert_eq!(spanish_sibling("heart"), None);
        assert_eq!(spanish_sibling("michael"), None);
    }

    #[test]
    fn detects_spanish() {
        assert!(looks_spanish("¡Jo jo jo! Feliz Navidad a todos en la terraza."));
        assert!(looks_spanish("¿Quién pidió regalos?"));
        assert!(looks_spanish("Atención señores de la casa"));
        assert!(looks_spanish(
            "Les habla Santa desde el polo norte para anunciar que la cena en la terraza es ahora"
        ));
    }

    #[test]
    fn does_not_hijack_english() {
        assert!(!looks_spanish("Ho ho ho! Merry Christmas everyone on the deck!"));
        assert!(!looks_spanish("Dinner is ready, come to the deck."));
        // A stray Spanish-ish word alone shouldn't trip it.
        assert!(!looks_spanish("We are having tacos el grande tonight."));
    }
}
