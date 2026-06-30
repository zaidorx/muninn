//! Native TTS router — speaks directly through Home Assistant's `tts.speak`
//! service, replacing the standalone Python voice-server (`:7799`).
//!
//! This is a faithful port of `/opt/kai/voice-server.py::speak_ha` (+ speaker /
//! voice resolution, `strip_noise`, `fix_pronunciation`). It is deliberately a
//! **direct code path**: callers invoke [`TtsRouter::speak`] straight from the
//! `speak` tool and the voice-transport reply path — never through the LLM tool
//! loop — so audio keeps working even when the brain is busy or the model
//! backend is down. See memory `handout_voice_server_decommission`.
//!
//! Resolution precedence intentionally consults `[tools.music_rooms]` (the
//! verified room→player map, where `gym = media_player.pixel_6a`) before the
//! baked-in legacy speaker aliases, which is what fixes the long-standing
//! "gym TTS played in the server room" bug.

use std::collections::{HashMap, HashSet};

use anyhow::{Context, Result};
use once_cell::sync::Lazy;
use regex::Regex;
use reqwest::Client;
use serde_json::json;
use tracing::{debug, warn};

use crate::config::TtsConfig;

/// Default HA TTS engine entities (the two HACS `openai_tts` providers on .31).
const DEFAULT_KOKORO_ENTITY: &str = "tts.openai_tts_kororo";
const DEFAULT_OMNIVOICE_ENTITY: &str = "tts.openai_tts_kai_heart";

/// Where a resolved speaker should be addressed.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Target {
    /// HA `media_player.*` entity, spoken via `tts.speak`.
    Media(String),
    /// HA `notify.*` service (phone), spoken via the companion-app TTS channel.
    Phone(String),
}

pub struct TtsRouter {
    client: Client,
    ha_url: String,
    ha_token: String,
    kokoro_entity: String,
    omnivoice_entity: String,
    default_voice: Option<String>,
    /// short voice name → Kokoro voice id (e.g. "heart" → "af_heart").
    voice_shortcuts: HashMap<String, String>,
    /// resolved voice ids/names served by the OmniVoice entity (clones + design
    /// descriptors). Anything else routes to Kokoro.
    omnivoice_voices: HashSet<String>,
    /// explicit speaker aliases from `[tools.tts.speakers]` (normalized key).
    speakers: HashMap<String, String>,
    /// room words from `[tools.music_rooms]` (normalized key). Consulted before
    /// the legacy defaults so the verified gym→pixel_6a mapping wins.
    rooms: HashMap<String, String>,
    /// Speak to media_players as a Music Assistant announcement (duck + resume
    /// music) rather than a plain interrupting `tts.speak`. Default true.
    duck_music: bool,
    /// Resolved music/media_player entity → LVA ESPHome `media_player.*` entity
    /// to announce on for a real *duck* (vs the mute-the-stream behavior of
    /// announcing on the Sendspin/MA entity). Entities absent here aren't
    /// duck-capable and fall back to `tts.speak`. See `duck_target`.
    announce_targets: HashMap<String, String>,
}

/// Separator-insensitive key normalization (matches `music.rs::norm`).
fn norm(s: &str) -> String {
    s.chars()
        .filter(|c| c.is_alphanumeric())
        .flat_map(|c| c.to_lowercase())
        .collect()
}

impl TtsRouter {
    /// Build a router from `[tools.tts]` config (all fields optional) plus the
    /// shared `[tools.music_rooms]` table. `ha_url`/`ha_token` come from
    /// `[tools]`. Engine/voice maps fall back to the ported Python defaults.
    pub fn new(
        ha_url: &str,
        ha_token: &str,
        cfg: Option<&TtsConfig>,
        music_rooms: Option<&HashMap<String, String>>,
    ) -> Self {
        let mut voice_shortcuts = default_voice_shortcuts();
        let mut omnivoice_voices = default_omnivoice_voices();
        let mut speakers = default_speakers();
        let mut announce_targets = default_announce_targets();

        let mut kokoro_entity = DEFAULT_KOKORO_ENTITY.to_string();
        let mut omnivoice_entity = DEFAULT_OMNIVOICE_ENTITY.to_string();
        let mut default_voice = None;
        let mut duck_music = true;

        if let Some(c) = cfg {
            if let Some(e) = &c.kokoro_entity {
                kokoro_entity = e.clone();
            }
            if let Some(e) = &c.omnivoice_entity {
                omnivoice_entity = e.clone();
            }
            default_voice = c.default_voice.clone().filter(|s| !s.is_empty());
            if let Some(m) = &c.voice_shortcuts {
                for (k, v) in m {
                    voice_shortcuts.insert(k.to_lowercase(), v.clone());
                }
            }
            if let Some(list) = &c.omnivoice_voices {
                // Explicit list replaces the defaults (lets ops track the
                // OmniVoice container's actual voice set).
                omnivoice_voices = list.iter().cloned().collect();
            }
            if let Some(m) = &c.speakers {
                for (k, v) in m {
                    speakers.insert(norm(k), v.clone());
                }
            }
            if let Some(d) = c.duck_music {
                duck_music = d;
            }
            if let Some(m) = &c.announce_targets {
                for (k, v) in m {
                    announce_targets.insert(k.clone(), v.clone());
                }
            }
        }

        let rooms = music_rooms
            .map(|m| m.iter().map(|(k, v)| (norm(k), v.clone())).collect())
            .unwrap_or_default();

        Self {
            client: Client::builder()
                .timeout(std::time::Duration::from_secs(15))
                .build()
                .expect("Failed to build TTS HTTP client"),
            ha_url: ha_url.trim_end_matches('/').to_string(),
            ha_token: ha_token.to_string(),
            kokoro_entity,
            omnivoice_entity,
            default_voice,
            voice_shortcuts,
            omnivoice_voices,
            speakers,
            rooms,
            duck_music,
            announce_targets,
        }
    }

    /// Resolve a speaker alias / room word / raw entity to a [`Target`].
    /// Precedence: explicit `media_player.`/`notify.` → `[tools.tts.speakers]`
    /// → `[tools.music_rooms]` (verified) → legacy defaults.
    fn resolve_speaker(&self, speaker: &str) -> Option<Target> {
        let s = speaker.trim();
        let lower = s.to_lowercase();
        if lower.starts_with("media_player.") {
            return Some(Target::Media(s.to_string()));
        }
        if lower.starts_with("notify.") {
            return Some(Target::Phone(s.to_string()));
        }
        let key = norm(s);
        // Explicit overrides win; then the verified room map; then defaults.
        // (`self.speakers` already merges defaults with config overrides, but we
        // check `rooms` *between* them by splitting the lookup.)
        if let Some(entity) = self
            .rooms
            .get(&key)
            .or_else(|| self.speakers.get(&key))
        {
            return Some(classify_target(entity));
        }
        None
    }

    /// Resolve a voice name to `(engine_entity, voice_param)`. Mirrors
    /// `speak_ha`: shortcut-expand, then route OmniVoice voices to the OmniVoice
    /// entity and everything else to Kokoro.
    fn resolve_voice(&self, voice: Option<&str>) -> (String, Option<String>) {
        let raw = voice
            .map(str::to_string)
            .or_else(|| self.default_voice.clone());
        let Some(raw) = raw else {
            // No voice at all → Kokoro engine, no options.voice.
            return (self.kokoro_entity.clone(), None);
        };
        let v = self
            .voice_shortcuts
            .get(&raw.to_lowercase())
            .cloned()
            .unwrap_or(raw);
        let v_lc = v.to_lowercase();
        if self.omnivoice_voices.contains(&v_lc) {
            return (self.omnivoice_entity.clone(), Some(v_lc));
        }
        if looks_like_kokoro_id(&v_lc) {
            return (self.kokoro_entity.clone(), Some(v));
        }
        // Unrecognized voice name — typically an LLM free-guess like
        // "narrator_dramatic" (not an enrolled voice). Shipping an unknown name
        // to Kokoro makes HA's `openai_tts` return HTTP 500, killing the whole
        // announcement, so fall back to the configured default voice instead.
        warn!("[tts] unknown voice '{v}' — falling back to default voice");
        match &self.default_voice {
            Some(dv) => {
                let fv = self
                    .voice_shortcuts
                    .get(&dv.to_lowercase())
                    .cloned()
                    .unwrap_or_else(|| dv.clone());
                let engine = if self.omnivoice_voices.contains(&fv.to_lowercase()) {
                    self.omnivoice_entity.clone()
                } else {
                    self.kokoro_entity.clone()
                };
                (engine, Some(fv))
            }
            None => (self.kokoro_entity.clone(), None),
        }
    }

    /// Speak `message` on `speaker` with `voice`. Faithful to the Python
    /// behavior: strip noise → resolve → `tts.speak` (or `notify` for phones).
    /// Returns a short human-readable outcome string for the `speak` tool.
    pub async fn speak(
        &self,
        message: &str,
        speaker: &str,
        voice: Option<&str>,
    ) -> Result<String> {
        let clean = strip_noise(message);
        if clean.is_empty() {
            anyhow::bail!("nothing to speak after stripping noise");
        }
        let Some(target) = self.resolve_speaker(speaker) else {
            anyhow::bail!("unknown speaker '{speaker}' (no alias, room, or entity match)");
        };

        match target {
            Target::Media(entity) => {
                let (engine, v) = self.resolve_voice(voice);
                let spoken = fix_pronunciation(&clean, v.as_deref());
                // Duck path: announce on the LVA ESPHome media_player that
                // fronts this player. LVA ducks its own Sendspin music locally
                // (−14 dB), plays the TTS on top via mpv, then unducks — music
                // keeps playing, no forward jump, no chime. We must NOT announce
                // on the Music-Assistant/Sendspin entity: MA mutes the whole
                // (possibly grouped) stream while the queue clock runs, so the
                // song jumps forward by the speech length. Players with no
                // ESPHome front (Cast/Nest) aren't duck-capable → fall through to
                // the interrupt-style `tts.speak` rather than mute their music.
                if self.duck_music {
                    if let Some(target) = self.duck_target(&entity) {
                        let media_id = self.tts_media_source(&engine, &spoken, v.as_deref());
                        let body = json!({
                            "entity_id": target,
                            "media_content_id": media_id,
                            "media_content_type": "music",
                            "announce": true,
                        });
                        self.ha_service("media_player", "play_media", body).await?;
                        debug!("[tts] ducked announcement on {target} (resolved {entity}, engine={engine}, voice={v:?})");
                        return Ok(format!(
                            "Spoke on {target} (ducked, voice {}).",
                            v.as_deref().unwrap_or("(default)")
                        ));
                    }
                    debug!("[tts] {entity} has no ESPHome duck front; using tts.speak");
                }
                let mut body = json!({
                    "entity_id": engine,
                    "media_player_entity_id": entity,
                    "message": spoken,
                });
                if let Some(ref vv) = v {
                    body["options"] = json!({ "voice": vv });
                }
                self.ha_service("tts", "speak", body).await?;
                debug!("[tts] spoke on {entity} (engine={engine}, voice={v:?})");
                Ok(format!(
                    "Spoke on {entity} with voice {}.",
                    v.as_deref().unwrap_or("(default)")
                ))
            }
            Target::Phone(notify_service) => {
                let svc = notify_service.trim_start_matches("notify.");
                let body = json!({
                    "message": "TTS",
                    "data": {
                        "tts_text": clean,
                        "channel": "alarm_stream",
                        "importance": "high",
                    }
                });
                self.ha_service("notify", svc, body).await?;
                debug!("[tts] phone-spoke via {notify_service}");
                Ok(format!("Spoke on phone {notify_service}."))
            }
        }
    }

    /// The LVA ESPHome `media_player.*` to announce on so the music ducks
    /// (vs mutes). Translates a Sendspin/room music entity to its ESPHome front;
    /// ESPHome entities are self-mapped so voice replies (which resolve straight
    /// to them) match. Returns `None` for players with no ESPHome front — the
    /// caller then falls back to `tts.speak` rather than mute them.
    fn duck_target(&self, entity: &str) -> Option<String> {
        self.announce_targets.get(entity).cloned()
    }

    /// Build a TTS media-source URI for `media_player.play_media`. HA resolves
    /// it to a synthesized-audio URL at play time; the `voice` option rides
    /// along as a query param (the openai_tts engines accept it), falling back
    /// to the engine default if unsupported. message + voice are percent-encoded
    /// so Spanish accents and IPA `[word](/ipa/)` overrides survive.
    fn tts_media_source(&self, engine: &str, message: &str, voice: Option<&str>) -> String {
        let mut url = format!(
            "media-source://tts/{}?message={}",
            engine,
            urlencoding::encode(message)
        );
        if let Some(v) = voice {
            url.push_str(&format!("&voice={}", urlencoding::encode(v)));
        }
        url
    }

    /// POST a fire-and-return HA service call. Errors surface as `Err`.
    async fn ha_service(&self, domain: &str, service: &str, body: serde_json::Value) -> Result<()> {
        let url = format!("{}/api/services/{domain}/{service}", self.ha_url);
        let resp = self
            .client
            .post(&url)
            .header("Authorization", format!("Bearer {}", self.ha_token))
            .header("Content-Type", "application/json")
            .json(&body)
            .send()
            .await
            .with_context(|| format!("Failed to reach Home Assistant ({domain}.{service})"))?;
        let status = resp.status();
        if !status.is_success() {
            warn!("[tts] HA {domain}.{service} failed (HTTP {status})");
            anyhow::bail!("HA {domain}.{service} failed (HTTP {status})");
        }
        Ok(())
    }
}

/// True if `v` looks like a raw Kokoro voice id — a two-letter lang+gender
/// prefix, an underscore, then a name (`af_heart`, `am_michael`, `em_santa`).
/// Used to distinguish a real Kokoro voice from an LLM's free-guessed name
/// (e.g. `pastor_felipe`) so the latter isn't routed to Kokoro and 500s.
fn looks_like_kokoro_id(v: &str) -> bool {
    match v.split_once('_') {
        Some((prefix, name)) => {
            prefix.len() == 2 && prefix.chars().all(|c| c.is_ascii_lowercase()) && !name.is_empty()
        }
        None => false,
    }
}

/// A speaker map value is a `notify.*` service (phone) or a media_player target.
fn classify_target(entity: &str) -> Target {
    if entity.to_lowercase().starts_with("notify.") {
        Target::Phone(entity.to_string())
    } else {
        Target::Media(entity.to_string())
    }
}

// ─── Text normalization (ported from voice-server.py) ────────────────────────

static EMOJI_RE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(concat!(
        "[",
        "\u{1F000}-\u{1FFFF}",
        "\u{2600}-\u{27BF}",
        "\u{2300}-\u{23FF}",
        "\u{2B00}-\u{2BFF}",
        "\u{FE00}-\u{FE0F}",
        "\u{200D}",
        "]+"
    ))
    .expect("emoji regex")
});

static MD_INLINE_RE: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"(\*\*|\*|__|_|~~|`)").expect("md inline regex"));

static MULTISPACE_RE: Lazy<Regex> = Lazy::new(|| Regex::new(r"[ \t]{2,}").expect("multispace regex"));

/// Remove emojis and inline markdown so TTS doesn't read them aloud.
pub fn strip_noise(text: &str) -> String {
    if text.is_empty() {
        return String::new();
    }
    let t = EMOJI_RE.replace_all(text, "");
    let t = MD_INLINE_RE.replace_all(&t, "");
    MULTISPACE_RE.replace_all(&t, " ").trim().to_string()
}

/// Literal name → IPA-annotated replacements (Kokoro `[word](/ipa/)` syntax).
static IPA_SUBS: Lazy<Vec<(&'static str, &'static str)>> = Lazy::new(|| {
    // Add custom name/word pronunciations here in Kokoro's `[word](/ipa/)` form,
    // e.g. ("Siobhan", "[Siobhan](/ʃɪˈvɔːn/)"). Empty by default.
    vec![]
});

static DJ_RE: Lazy<Regex> = Lazy::new(|| Regex::new(r"\bDJ\b").expect("DJ regex"));

/// Apply pronunciation overrides. Voice-aware: Spanish Kokoro voices (`em_*` /
/// `ef_*`) ignore English IPA, so "DJ" is spelled phonetically in Spanish.
pub fn fix_pronunciation(text: &str, voice: Option<&str>) -> String {
    let mut out = text.to_string();
    for (name, ipa) in IPA_SUBS.iter() {
        out = out.replace(name, ipa);
    }
    let is_spanish = voice
        .map(|v| v.starts_with("em_") || v.starts_with("ef_"))
        .unwrap_or(false);
    let dj_sub = if is_spanish { "Diyei" } else { "[DJ](/ˈdiːdʒeɪ/)" };
    DJ_RE.replace_all(&out, dj_sub).to_string()
}

// ─── Ported default maps ─────────────────────────────────────────────────────

/// `VOICE_SHORTCUTS` — short name → Kokoro voice id.
fn default_voice_shortcuts() -> HashMap<String, String> {
    [
        ("michael", "am_michael"),
        ("santa", "am_santa"),
        ("santa-es", "em_santa"),
        ("alex", "em_alex"),
        ("dora", "ef_dora"),
        ("heart", "af_heart"),
        ("bella", "af_bella"),
        ("nova", "af_nova"),
        ("river", "af_river"),
        ("sarah", "af_sarah"),
        ("sky", "af_sky"),
        ("daniel", "bm_daniel"),
        ("george", "bm_george"),
        ("emma", "bf_emma"),
        ("lily", "bf_lily"),
    ]
    .iter()
    .map(|(k, v)| (k.to_string(), v.to_string()))
    .collect()
}

/// `OMNIVOICE_VOICES` — voices served by the OmniVoice HACS entity (clones +
/// design descriptors). Must track the OmniVoice container's voice list on .46.
fn default_omnivoice_voices() -> HashSet<String> {
    // Illustrative set of OmniVoice-routed voices. `kai-heart` is the assistant's
    // own voice; the rest are neutral persona examples. Add your own enrolled
    // voices via `[tools.tts] omnivoice_voices`.
    [
        "kai-heart",
        "narrator-en",
        "narrator-en-british",
        "narrator-es",
        "butler",
        "storyteller",
        "announcer",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect()
}

/// `SPEAKERS` + `PHONE_SPEAKERS` legacy alias map (normalized keys). These are
/// illustrative room/device aliases → HA `media_player.*` / `notify.*` entities;
/// `[tools.music_rooms]` and `[tools.tts] speakers` override them. Replace these
/// with your own entity ids (or configure the overrides and leave these as a
/// fallback example set).
fn default_speakers() -> HashMap<String, String> {
    [
        // ── HA media_player TTS targets ──
        ("living room", "media_player.living_room_speaker"),
        ("kitchen", "media_player.kitchen_display"),
        ("bedroom", "media_player.bedroom_speaker"),
        ("office", "media_player.office_speaker"),
        ("desk", "media_player.desk_speaker"),
        ("pc", "media_player.desk_speaker"),
        // ── notify.* phone targets (PHONE_SPEAKERS) ──
        ("phone", "notify.mobile_app_my_phone"),
        ("pixel", "notify.mobile_app_my_phone"),
    ]
    .iter()
    .map(|(k, v)| (norm(k), v.to_string()))
    .collect()
}

/// Baked-in LVA-fleet duck targets: resolved entity → ESPHome announce entity.
/// Keys are exact `media_player.*` entity ids (matched against the entity
/// `resolve_speaker` returns), NOT aliases — so no `norm()`. The LVA ESPHome
/// fronts are self-mapped (voice-alias replies resolve straight to them); the
/// Sendspin/MA music entities are translated to their ESPHome front (room-word
/// replies). An entity absent here isn't duck-capable (Cast/Nest/display) and
/// falls back to `tts.speak`. Overridable via `[tools.tts.announce_targets]`.
fn default_announce_targets() -> HashMap<String, String> {
    // Illustrative examples — map a music/cast entity to the ESPHome "announce"
    // front that can duck for it, and self-map the announce fronts. Replace with
    // your own entities via `[tools.tts.announce_targets]`.
    [
        // Music/cast entity → its ESPHome announce front.
        (
            "media_player.living_room",
            "media_player.living_room_satellite",
        ),
        // ESPHome announce fronts self-mapped (voice-alias replies land here).
        (
            "media_player.living_room_satellite",
            "media_player.living_room_satellite",
        ),
    ]
    .iter()
    .map(|(k, v)| (k.to_string(), v.to_string()))
    .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn router() -> TtsRouter {
        let mut rooms = HashMap::new();
        rooms.insert("gym".to_string(), "media_player.gym_satellite".to_string());
        rooms.insert(
            "living room".to_string(),
            "media_player.living_room_cast".to_string(),
        );
        TtsRouter::new("http://ha", "tok", None, Some(&rooms))
    }

    #[test]
    fn room_resolves_via_music_rooms() {
        // A room only in music_rooms resolves to its configured entity.
        assert_eq!(
            router().resolve_speaker("gym"),
            Some(Target::Media("media_player.gym_satellite".to_string()))
        );
    }

    #[test]
    fn music_rooms_wins_over_legacy_for_overlapping_keys() {
        // "living room" is in both music_rooms and the default speakers; the
        // music_rooms value must win.
        assert_eq!(
            router().resolve_speaker("living room"),
            Some(Target::Media("media_player.living_room_cast".to_string()))
        );
    }

    #[test]
    fn raw_entities_and_phones_pass_through() {
        let r = router();
        assert_eq!(
            r.resolve_speaker("media_player.foo"),
            Some(Target::Media("media_player.foo".to_string()))
        );
        assert_eq!(
            r.resolve_speaker("notify.bar"),
            Some(Target::Phone("notify.bar".to_string()))
        );
    }

    #[test]
    fn phone_alias_classifies_as_phone() {
        assert_eq!(
            router().resolve_speaker("phone"),
            Some(Target::Phone("notify.mobile_app_my_phone".to_string()))
        );
    }

    #[test]
    fn separator_insensitive_lookup() {
        let r = router();
        assert!(r.resolve_speaker("living-room").is_some());
        assert!(r.resolve_speaker("LIVING ROOM").is_some());
    }

    #[test]
    fn voice_shortcut_and_engine_dispatch() {
        let r = router();
        // "heart" → af_heart → Kokoro.
        let (engine, v) = r.resolve_voice(Some("heart"));
        assert_eq!(engine, DEFAULT_KOKORO_ENTITY);
        assert_eq!(v.as_deref(), Some("af_heart"));
        // "narrator-es" is an OmniVoice voice → OmniVoice entity.
        let (engine, v) = r.resolve_voice(Some("narrator-es"));
        assert_eq!(engine, DEFAULT_OMNIVOICE_ENTITY);
        assert_eq!(v.as_deref(), Some("narrator-es"));
    }

    #[test]
    fn persona_voice_routes_to_omnivoice() {
        // A persona voice in the OmniVoice set routes to the OmniVoice entity.
        let (engine, v) = router().resolve_voice(Some("butler"));
        assert_eq!(engine, DEFAULT_OMNIVOICE_ENTITY);
        assert_eq!(v.as_deref(), Some("butler"));
    }

    #[test]
    fn unknown_voice_falls_back_to_default_not_kokoro_500() {
        // An LLM free-guess like "narrator_dramatic" (not an enrolled voice) must
        // NOT ship to Kokoro verbatim — HA's openai_tts 500s on it. With a
        // configured default_voice it falls back to that instead of erroring.
        let mut rooms = HashMap::new();
        rooms.insert("bar".to_string(), "media_player.bar".to_string());
        let cfg = crate::config::TtsConfig {
            kokoro_entity: None,
            omnivoice_entity: None,
            default_voice: Some("heart".to_string()),
            omnivoice_voices: None,
            voice_shortcuts: None,
            speakers: None,
            duck_music: None,
            announce_targets: None,
        };
        let r = TtsRouter::new("http://ha", "tok", Some(&cfg), Some(&rooms));
        let (engine, v) = r.resolve_voice(Some("narrator_dramatic"));
        assert_eq!(engine, DEFAULT_KOKORO_ENTITY); // default "heart" → af_heart (Kokoro)
        assert_eq!(v.as_deref(), Some("af_heart"));
    }

    #[test]
    fn looks_like_kokoro_id_discriminates() {
        assert!(looks_like_kokoro_id("af_heart"));
        assert!(looks_like_kokoro_id("em_santa"));
        assert!(!looks_like_kokoro_id("narrator_dramatic")); // 8-char prefix, not a lang code
        assert!(!looks_like_kokoro_id("announcer"));
        assert!(!looks_like_kokoro_id("kai-heart"));
    }

    #[test]
    fn strip_noise_removes_emoji_and_markdown() {
        // emoji + its surrounding spaces collapse to one; markdown stripped.
        assert_eq!(strip_noise("**Hello** 🏃‍♀️ `world`"), "Hello world");
        assert_eq!(strip_noise(""), "");
    }

    #[test]
    fn fix_pronunciation_is_voice_aware() {
        assert_eq!(fix_pronunciation("the DJ", Some("af_heart")), "the [DJ](/ˈdiːdʒeɪ/)");
        assert_eq!(fix_pronunciation("the DJ", Some("em_santa")), "the Diyei");
        // IPA_SUBS is empty by default, so arbitrary names pass through unchanged.
        assert_eq!(fix_pronunciation("Sam runs", None), "Sam runs");
    }
}
