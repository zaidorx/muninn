//! Audio companion — when an incoming Matrix message was an `m.audio` voice
//! note, send a TTS audio reply alongside the text reply. Long replies
//! (>length_threshold) get summarized to ~1 sentence via a small local model
//! before being TTS'd, so the audio is digestible even when the text is long.
//!
//! Failures here are always logged-and-swallowed — the text reply has already
//! shipped, so a TTS hiccup must never surface as a user-visible error.

use anyhow::{Context, Result};
use regex::Regex;
use reqwest::Client;
use serde_json::json;
use std::sync::OnceLock;
use std::time::Duration;
use tracing::{debug, info, warn};

use crate::config::AudioCompanionConfig;

#[derive(Clone)]
pub struct AudioCompanion {
    client: Client,
    tts_url: String,
    tts_model: String,
    default_voice: String,
    length_threshold: usize,
    summary_url: Option<String>,
    summary_model: String,
    skip_if_code_ratio: f32,
}

/// Result of `prepare()`. `bytes` is the rendered audio; `mime` is its mime
/// type (always `audio/mpeg` from Kokoro). `spoken_text` is the actual text
/// that was sent to TTS (i.e. the summary when one was generated) — useful
/// for logging and for the future "what did Muninn say out loud" surface.
pub struct CompanionAudio {
    pub bytes: Vec<u8>,
    pub mime: &'static str,
    pub spoken_text: String,
    pub summarized: bool,
}

impl AudioCompanion {
    /// Construct from config. Returns None when the section is missing or
    /// `enabled = false` so callers can short-circuit cheaply.
    pub fn from_config(cfg: Option<&AudioCompanionConfig>) -> Option<Self> {
        let cfg = cfg?;
        if !cfg.enabled.unwrap_or(true) {
            return None;
        }
        let client = Client::builder()
            .timeout(Duration::from_secs(60))
            .build()
            .ok()?;
        Some(Self {
            client,
            tts_url: cfg.tts_url.trim_end_matches('/').to_string(),
            tts_model: cfg.tts_model.clone().unwrap_or_else(|| "kokoro".to_string()),
            default_voice: cfg.default_voice.clone().unwrap_or_else(|| "heart".to_string()),
            length_threshold: cfg.length_threshold.unwrap_or(240),
            summary_url: cfg.summary_url.as_ref().map(|s| s.trim_end_matches('/').to_string()),
            summary_model: cfg.summary_model.clone().unwrap_or_else(|| "odin-small".to_string()),
            skip_if_code_ratio: cfg.skip_if_code_ratio.unwrap_or(0.5),
        })
    }

    /// Decide-and-render. `voice` is the per-user override (e.g. resolved from
    /// the [[users]] table); falls back to `default_voice`.
    /// Returns Ok(None) when the reply isn't worth sending (mostly code, empty
    /// after sanitization, etc.); Ok(Some(audio)) otherwise.
    pub async fn prepare(&self, reply_text: &str, voice: Option<&str>) -> Result<Option<CompanionAudio>> {
        let cleaned = sanitize_for_speech(reply_text);
        if cleaned.trim().is_empty() {
            debug!("audio_companion: skip — empty after sanitization");
            return Ok(None);
        }
        if code_ratio(reply_text) > self.skip_if_code_ratio {
            debug!("audio_companion: skip — reply is mostly code");
            return Ok(None);
        }

        let (spoken_text, summarized) = if cleaned.chars().count() > self.length_threshold
            && self.summary_url.is_some()
        {
            match self.summarize(&cleaned).await {
                Ok(s) if !s.trim().is_empty() => (s, true),
                Ok(_) => {
                    warn!("audio_companion: summary empty, falling back to truncated full text");
                    (truncate_chars(&cleaned, self.length_threshold * 2), false)
                }
                Err(e) => {
                    warn!("audio_companion: summary failed ({e}); falling back to truncated full text");
                    (truncate_chars(&cleaned, self.length_threshold * 2), false)
                }
            }
        } else {
            (cleaned, false)
        };

        let voice = voice.unwrap_or(&self.default_voice);
        let bytes = self.tts(&spoken_text, voice).await
            .context("TTS request failed")?;

        Ok(Some(CompanionAudio {
            bytes,
            mime: "audio/mpeg",
            spoken_text,
            summarized,
        }))
    }

    /// One-sentence summarizer. OpenAI-compatible chat completions call.
    async fn summarize(&self, text: &str) -> Result<String> {
        let url = self.summary_url.as_ref().expect("summary_url must be Some");
        let body = json!({
            "model": self.summary_model,
            "messages": [
                {"role": "system", "content": "You shorten replies for a voice reply. \
Produce one or two sentences that capture the gist of the input. Speak naturally, \
no markdown, no preamble like 'Sure' or 'Here is'. Output only the shortened text."},
                {"role": "user", "content": text},
            ],
            "temperature": 0.3,
            "max_tokens": 120,
            "stream": false,
        });
        let resp: serde_json::Value = self.client
            .post(format!("{}/v1/chat/completions", url))
            .json(&body)
            .send().await?
            .error_for_status()?
            .json().await?;
        let out = resp.pointer("/choices/0/message/content")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_string();
        Ok(out)
    }

    /// Kokoro-FastAPI TTS call. OpenAI audio API surface: returns raw mp3 bytes.
    async fn tts(&self, text: &str, voice: &str) -> Result<Vec<u8>> {
        let mapped = map_voice_for_kokoro(voice);
        let body = json!({
            "model": self.tts_model,
            "voice": mapped,
            "input": text,
            "response_format": "mp3",
        });
        let resp = self.client
            .post(format!("{}/v1/audio/speech", self.tts_url))
            .json(&body)
            .send().await?
            .error_for_status()?;
        let bytes = resp.bytes().await?.to_vec();
        info!("audio_companion: TTS produced {} bytes for voice={voice}", bytes.len());
        Ok(bytes)
    }
}

// --- voice alias mapping --------------------------------------------------

/// Map the voice-server alias names that the rest of the system uses
/// (`heart`, `michael`, `bella` …) to Kokoro-FastAPI's OpenAI-API voice IDs
/// (`af_heart`, `am_michael`, …). Values that already look like Kokoro IDs
/// (start with two lowercase letters + `_`) are passed through unchanged so
/// users can also configure raw IDs directly.
fn map_voice_for_kokoro(voice: &str) -> String {
    if looks_like_kokoro_id(voice) {
        return voice.to_string();
    }
    let stripped = voice.strip_prefix("kai-").unwrap_or(voice);
    let normalized = stripped.to_ascii_lowercase();
    match normalized.as_str() {
        "heart" | "kai" => "af_heart".to_string(),
        "michael"       => "am_michael".to_string(),
        "bella"         => "af_bella".to_string(),
        "nicole"        => "af_nicole".to_string(),
        "sky"           => "af_sky".to_string(),
        "sarah"         => "af_sarah".to_string(),
        "nova"          => "af_nova".to_string(),
        "alloy"         => "af_alloy".to_string(),
        "santa"         => "am_santa".to_string(),
        "adam"          => "am_adam".to_string(),
        "echo"          => "am_echo".to_string(),
        "eric" | "ryan" => "am_eric".to_string(),
        _ => {
            warn!("audio_companion: unknown voice alias {voice:?}, falling back to af_heart");
            "af_heart".to_string()
        }
    }
}

fn looks_like_kokoro_id(v: &str) -> bool {
    let mut chars = v.chars();
    let a = chars.next();
    let b = chars.next();
    let c = chars.next();
    matches!(
        (a, b, c),
        (Some(x), Some(y), Some('_'))
            if x.is_ascii_lowercase() && y.is_ascii_lowercase()
    )
}

// --- sanitization ---------------------------------------------------------

/// Strip markdown elements that sound terrible when TTS'd: code blocks,
/// inline code, URLs (keep link text), headers, bullet markers, horizontal
/// rules, blockquote markers, and stray emoji. Preserves sentence structure.
pub fn sanitize_for_speech(text: &str) -> String {
    static FENCED: OnceLock<Regex> = OnceLock::new();
    static INLINE_CODE: OnceLock<Regex> = OnceLock::new();
    static MD_LINK: OnceLock<Regex> = OnceLock::new();
    static BARE_URL: OnceLock<Regex> = OnceLock::new();
    static EMOJI: OnceLock<Regex> = OnceLock::new();
    static HEADER: OnceLock<Regex> = OnceLock::new();
    static BULLET: OnceLock<Regex> = OnceLock::new();
    static BLOCKQUOTE: OnceLock<Regex> = OnceLock::new();
    static HRULE: OnceLock<Regex> = OnceLock::new();
    static MULTI_SPACE: OnceLock<Regex> = OnceLock::new();
    static MULTI_NL: OnceLock<Regex> = OnceLock::new();

    let fenced = FENCED.get_or_init(|| Regex::new(r"(?s)```[^\n]*\n.*?\n```|~~~[^\n]*\n.*?\n~~~").unwrap());
    let inline_code = INLINE_CODE.get_or_init(|| Regex::new(r"`([^`\n]+)`").unwrap());
    let md_link = MD_LINK.get_or_init(|| Regex::new(r"\[([^\]]+)\]\([^)]+\)").unwrap());
    let bare_url = BARE_URL.get_or_init(|| Regex::new(r"https?://\S+").unwrap());
    let emoji = EMOJI.get_or_init(|| Regex::new(r"[\u{1F300}-\u{1FAFF}\u{2600}-\u{27BF}\u{2B00}-\u{2BFF}]").unwrap());
    let header = HEADER.get_or_init(|| Regex::new(r"(?m)^#{1,6}\s+").unwrap());
    let bullet = BULLET.get_or_init(|| Regex::new(r"(?m)^\s*[-*+]\s+|^\s*\d+\.\s+").unwrap());
    let blockquote = BLOCKQUOTE.get_or_init(|| Regex::new(r"(?m)^\s*>\s?").unwrap());
    let hrule = HRULE.get_or_init(|| Regex::new(r"(?m)^\s*(?:---|\*\*\*|___)\s*$").unwrap());
    let multi_space = MULTI_SPACE.get_or_init(|| Regex::new(r"[ \t]+").unwrap());
    let multi_nl = MULTI_NL.get_or_init(|| Regex::new(r"\n{3,}").unwrap());

    let s = fenced.replace_all(text, " ");
    let s = inline_code.replace_all(&s, "$1");
    let s = md_link.replace_all(&s, "$1");
    let s = bare_url.replace_all(&s, " ");
    let s = emoji.replace_all(&s, " ");
    let s = header.replace_all(&s, "");
    let s = bullet.replace_all(&s, "");
    let s = blockquote.replace_all(&s, "");
    let s = hrule.replace_all(&s, "");
    let s = multi_space.replace_all(&s, " ");
    let s = multi_nl.replace_all(&s, "\n\n");
    s.trim().to_string()
}

/// Approx fraction of the raw text that lives inside fenced code blocks.
fn code_ratio(text: &str) -> f32 {
    static FENCED: OnceLock<Regex> = OnceLock::new();
    let fenced = FENCED.get_or_init(|| Regex::new(r"(?s)```[^\n]*\n.*?\n```|~~~[^\n]*\n.*?\n~~~").unwrap());
    let total = text.chars().count().max(1) as f32;
    let in_code: usize = fenced.find_iter(text).map(|m| m.as_str().chars().count()).sum();
    in_code as f32 / total
}

fn truncate_chars(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        return s.to_string();
    }
    let mut out: String = s.chars().take(max.saturating_sub(1)).collect();
    out.push('…');
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitize_strips_code_fences() {
        let input = "Try `cargo build`\n\n```\ncargo build --release\n```\n\nand it works.";
        let out = sanitize_for_speech(input);
        assert!(!out.contains("```"));
        assert!(!out.contains("cargo build --release"));
        assert!(out.contains("Try cargo build"));
        assert!(out.contains("and it works"));
    }

    #[test]
    fn sanitize_keeps_link_text() {
        let input = "See [the docs](https://example.com/docs) for details.";
        let out = sanitize_for_speech(input);
        assert!(out.contains("the docs"));
        assert!(!out.contains("https://"));
    }

    #[test]
    fn sanitize_strips_headers_and_bullets() {
        let input = "# Title\n\n- one\n- two\n* three\n\n1. four\n2. five";
        let out = sanitize_for_speech(input);
        assert!(!out.contains('#'));
        assert!(!out.starts_with('-'));
        assert!(out.contains("Title"));
        assert!(out.contains("one"));
    }

    #[test]
    fn code_ratio_detects_code_heavy() {
        let mostly_code = "```\nfn main() {\n    println!(\"hi\");\n}\n```\nok";
        assert!(code_ratio(mostly_code) > 0.5);

        let mostly_prose = "Here is a quick line and then `one inline` thing.";
        assert!(code_ratio(mostly_prose) < 0.5);
    }

    #[test]
    fn voice_aliases_map_to_kokoro_ids() {
        assert_eq!(map_voice_for_kokoro("heart"), "af_heart");
        assert_eq!(map_voice_for_kokoro("kai-heart"), "af_heart");
        assert_eq!(map_voice_for_kokoro("michael"), "am_michael");
        assert_eq!(map_voice_for_kokoro("af_bella"), "af_bella");
        assert_eq!(map_voice_for_kokoro("zm_yunjian"), "zm_yunjian");
        assert_eq!(map_voice_for_kokoro("totally-made-up"), "af_heart");
    }

    #[test]
    fn truncate_respects_chars_not_bytes() {
        let s = "héllo wörld";
        assert_eq!(truncate_chars(s, 100), s);
        let t = truncate_chars(s, 5);
        assert_eq!(t.chars().count(), 5);
    }
}
