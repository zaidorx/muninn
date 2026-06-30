//! Voice transport — fourth surface alongside Matrix, TUI, Web. M2 of
//! project_wake_word_free_voice. Ambient speech events arrive from voice-hub
//! (.46) over HTTP after pyannote-id + ASR enrichment; this transport
//! resolves them through the identity + device registries and pushes
//! `IncomingMessage`s into BotCore.
//!
//! v0 semantics:
//! - HTTP POST `/api/voice/event` accepts a single enriched event.
//! - `pyannote_id` (when present) → `UserRegistry` → `sender = user.user_id`.
//!   Misses fall through to `sender = "unknown"`.
//! - `device_id` → `DeviceRegistry`. Unknown devices return 404 (a misconfig
//!   loud enough to fix; we never silently route into the void).
//! - `IncomingMessage::channel_id = device_id`. The role filter at
//!   `tools::agent::resolve_role` looks the sender up the same way it
//!   handles Matrix mxids — by_matrix_mxid first, then by_id — so a
//!   `user_id` lands cleanly in the existing chain.
//! - `send_message` optionally TTS-routes the reply via voice-server's
//!   `/speak` using the device's `media_player`. When `voice_server_url`
//!   is unset, replies are logged only and the LLM must call the `speak`
//!   tool explicitly.
//! - Pre-Muninn classifier gate (drop chit-chat, drop self-bleed) lives at
//!   the voice-hub side — see Phase M4. This transport is intentionally
//!   dumb: receive, resolve, forward.
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use anyhow::Result;
use async_trait::async_trait;
use axum::{
    extract::State,
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use serde::{Deserialize, Serialize};
use serde_json::json;
use tokio::sync::mpsc;
use tracing::{debug, info, warn};

use crate::config::VoiceConfig;
use crate::devices::DeviceRegistry;
use crate::identity::UserRegistry;
use crate::transport::persona::{PersonaRouter, PersonaVoiceConfig};
use crate::transport::{IncomingMessage, Transport};
use crate::tts::TtsRouter;

pub(crate) const TRANSPORT_ID: &str = "voice";
const DEFAULT_BIND: &str = "127.0.0.1:7793";
const DEFAULT_VOICE: &str = "heart";

/// Appended to a multilingual persona's system prompt on the voice surface: a
/// minimal language-matching nudge so the spoken reply lands in the user's
/// language (→ the matching-language TTS voice, picked downstream).
///
/// It deliberately does NOT ask for JSON. An earlier "output ONLY a JSON
/// object {lang,say}" contract suppressed tool use — told to emit only JSON,
/// the model answered directly instead of calling `calculate`, hallucinating
/// facts (e.g. days-to-Christmas). Voice-language routing instead detects the
/// reply text's language (`whatlang`) in `BotCore`, so the model stays free to
/// use tools exactly like every other turn. The JSON envelope is still parsed
/// if a model volunteers one, but is no longer requested.
pub(crate) const VOICE_LANG_NUDGE: &str =
    "You are speaking aloud — reply in the SAME language the user spoke to you.";

/// Map a transcript to the user's spoken language for a deterministic
/// reply-language pin. Allowlisted to the two languages our personas have
/// voices for so `whatlang` stays accurate on short, accented utterances.
/// Returns a human name ("Spanish"/"English"), or `None` when unsure (→ the
/// generic nudge / model's own judgment).
fn detect_user_lang_name(text: &str) -> Option<&'static str> {
    use whatlang::{Detector, Lang};
    let det = Detector::with_allowlist(vec![Lang::Spa, Lang::Eng]);
    match det.detect_lang(text)? {
        Lang::Spa => Some("Spanish"),
        Lang::Eng => Some("English"),
        _ => None,
    }
}

pub struct VoiceTransport {
    bind: String,
    shared_secret: Option<String>,
    min_confidence: f32,
    voice_server_url: Option<String>,
    tts_voice: String,
    user_registry: Arc<UserRegistry>,
    device_registry: Arc<DeviceRegistry>,
    http: reqwest::Client,
    persona: PersonaRouter,
    /// Native TTS router (direct HA `tts.speak`). When set, replies speak
    /// through it instead of POSTing to the standalone voice-server.
    native: Option<Arc<TtsRouter>>,
    /// Pending per-channel reply-language hints set by `set_reply_lang` and
    /// consumed (removed) by the next `send_message`. Lets a multilingual
    /// persona's reply route to the matching-language voice. Shared `Arc` so
    /// the registered instance BotCore replies through and any rebuilt handle
    /// see the same map.
    reply_lang: Arc<std::sync::Mutex<HashMap<String, String>>>,
}

#[derive(Deserialize, Debug)]
struct VoiceEvent {
    /// Stable per-surface id from `[[devices]]`. Required.
    device_id: String,
    /// Recognized speech text from voice-hub's ASR step. Required.
    transcript: String,
    /// BCP-47 language hint (e.g. "en", "es"). Logged; not yet used.
    #[serde(default)]
    lang: Option<String>,
    /// pyannote-id label. None → unknown speaker.
    #[serde(default)]
    pyannote_id: Option<String>,
    /// pyannote confidence (0.0–1.0). Below `min_confidence` → drop.
    #[serde(default)]
    confidence: Option<f32>,
    /// Ack-only: a bare persona invocation ("Hey Santa" with no request).
    /// Resolve + set the sticky persona session so the follow-up stays in
    /// persona, but generate NO reply (voice-hub already chimed). Prevents a
    /// double response when the user pauses after the wake.
    #[serde(default)]
    ack_only: bool,
}

#[derive(Serialize)]
struct EventAck {
    accepted: bool,
    user_id: String,
    device_id: String,
    room: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    reason: Option<String>,
}

#[derive(Serialize)]
struct ErrorBody {
    error: String,
}

#[derive(Clone)]
struct AppState {
    transport: Arc<VoiceTransport>,
    tx: mpsc::Sender<IncomingMessage>,
}

impl VoiceTransport {
    pub fn new(
        cfg: &VoiceConfig,
        persona_voices: Vec<PersonaVoiceConfig>,
        user_registry: Arc<UserRegistry>,
        device_registry: Arc<DeviceRegistry>,
        native: Option<Arc<TtsRouter>>,
    ) -> Self {
        let ttl_secs = cfg.persona_ttl_seconds.unwrap_or(60);
        Self {
            bind: cfg.bind.clone().unwrap_or_else(|| DEFAULT_BIND.to_string()),
            shared_secret: cfg.shared_secret.clone().filter(|s| !s.is_empty()),
            min_confidence: cfg.min_confidence.unwrap_or(0.0),
            voice_server_url: cfg.voice_server_url.clone()
                .map(|u| u.trim_end_matches('/').to_string()),
            tts_voice: cfg.tts_voice.clone()
                .unwrap_or_else(|| DEFAULT_VOICE.to_string()),
            user_registry,
            device_registry,
            http: reqwest::Client::builder()
                .timeout(Duration::from_secs(10))
                .build()
                .expect("reqwest client"),
            persona: PersonaRouter::new(persona_voices, ttl_secs),
            native,
            reply_lang: Arc::new(std::sync::Mutex::new(HashMap::new())),
        }
    }

    /// Resolve `pyannote_id` to a canonical `user_id`. Misses → "unknown".
    /// Two-step: registry hit wins; absent or unmatched falls through.
    async fn resolve_user(&self, pyannote_id: Option<&str>) -> String {
        let Some(pid) = pyannote_id else { return "unknown".to_string(); };
        match self.user_registry.by_pyannote_id(pid).await {
            Ok(Some(u)) => u.user_id,
            Ok(None) => {
                debug!("[voice] pyannote_id={pid} has no users-table row → unknown");
                "unknown".to_string()
            }
            Err(e) => {
                warn!("[voice] user_registry lookup failed for pyannote_id={pid}: {e}");
                "unknown".to_string()
            }
        }
    }
}

#[async_trait]
impl Transport for VoiceTransport {
    fn id(&self) -> &str {
        TRANSPORT_ID
    }

    async fn run(&self, tx: mpsc::Sender<IncomingMessage>) -> Result<()> {
        let state = AppState {
            transport: Arc::new(VoiceTransport {
                bind: self.bind.clone(),
                shared_secret: self.shared_secret.clone(),
                min_confidence: self.min_confidence,
                voice_server_url: self.voice_server_url.clone(),
                tts_voice: self.tts_voice.clone(),
                user_registry: self.user_registry.clone(),
                device_registry: self.device_registry.clone(),
                http: self.http.clone(),
                persona: self.persona.clone(),
                native: self.native.clone(),
                reply_lang: self.reply_lang.clone(),
            }),
            tx,
        };

        let app = Router::new()
            .route("/health", get(|| async { "ok" }))
            .route("/api/voice/event", post(handle_voice_event))
            .with_state(state);

        info!(
            "[voice] transport listening on http://{} (auth={}, min_confidence={}, tts_route={})",
            self.bind,
            if self.shared_secret.is_some() { "shared-secret" } else { "none" },
            self.min_confidence,
            if self.voice_server_url.is_some() { "on" } else { "off" },
        );
        let listener = tokio::net::TcpListener::bind(&self.bind).await?;
        axum::serve(listener, app).await?;
        Ok(())
    }

    /// Reply path. `channel_id` is the originating `device_id`. When a
    /// voice-server URL is configured, fire-and-forget POST to `/speak`
    /// using the device's `media_player`. Otherwise log only.
    async fn send_message(
        &self,
        channel_id: &str,
        text: &str,
        _thread_root: Option<&str>,
    ) -> Result<String> {
        if self.native.is_none() && self.voice_server_url.is_none() {
            debug!("[voice] reply for {channel_id} (TTS routing off): {text}");
            return Ok(channel_id.to_string());
        }
        let Some(device) = self.device_registry.by_id(channel_id) else {
            warn!("[voice] reply for unknown device {channel_id} — dropping TTS");
            return Ok(channel_id.to_string());
        };
        let Some(speaker) = device.media_player.as_deref() else {
            debug!(
                "[voice] device {channel_id} has no media_player — reply text only: {text}"
            );
            return Ok(channel_id.to_string());
        };
        // Reply-language hint (set by BotCore from the voice JSON envelope),
        // consumed once. Lets a multilingual persona route to the matching
        // voice based on the language the reply was actually written in.
        let reply_lang = self.reply_lang.lock().unwrap().remove(channel_id);

        // Persona override (sticky per-device) wins over the configured
        // default. None means no active persona session → fall back to
        // `tts_voice`. See transport/persona.rs for stickiness rules.
        let voice = match self.persona.sessions.current(channel_id).await {
            Some(p) => p.voice_for_lang(reply_lang.as_deref()),
            None => self.tts_voice.clone(),
        };

        // Native path: speak directly through HA tts.speak.
        if let Some(router) = &self.native {
            // Times TTS synthesis + dispatch to HA (the post-"Total end-to-end"
            // tail that no other ⏱ log covers). Includes network to HA, not
            // pure synthesis, but it's the user-felt cost after the reply text
            // is ready.
            let t_tts = std::time::Instant::now();
            match router.speak(text, speaker, Some(&voice)).await {
                Ok(_) => info!("⏱ TTS speak (native) to {speaker} for {channel_id}: {:?}", t_tts.elapsed()),
                Err(e) => warn!("[voice] native speak failed for {channel_id} after {:?}: {e:#}", t_tts.elapsed()),
            }
            return Ok(channel_id.to_string());
        }

        // Fallback: POST to the standalone voice-server.
        let server = self.voice_server_url.as_deref().expect("server url checked above");
        let t_tts = std::time::Instant::now();
        let resp = self.http
            .post(format!("{server}/speak"))
            .json(&json!({
                "message": text,
                "speaker": speaker,
                "voice": voice,
            }))
            .send()
            .await;
        match resp {
            Ok(r) if r.status().is_success() => {
                info!("⏱ TTS speak (voice-server) to {speaker} for {channel_id}: {:?}", t_tts.elapsed());
            }
            Ok(r) => {
                warn!("[voice] /speak returned {} for {channel_id}", r.status());
            }
            Err(e) => {
                warn!("[voice] /speak failed for {channel_id}: {e:#}");
            }
        }
        Ok(channel_id.to_string())
    }

    async fn set_reply_lang(&self, channel_id: &str, lang: Option<&str>) {
        let mut map = self.reply_lang.lock().unwrap();
        match lang {
            Some(l) => { map.insert(channel_id.to_string(), l.to_string()); }
            None => { map.remove(channel_id); }
        }
    }

    async fn edit_message(&self, _channel_id: &str, _event_id: &str, _new_text: &str) -> Result<()> {
        Ok(())
    }
    async fn set_typing(&self, _channel_id: &str, _typing: bool) -> Result<()> { Ok(()) }
    async fn react(&self, _channel_id: &str, _event_id: &str, _emoji: &str) -> Result<String> {
        Ok(String::new())
    }
    async fn remove_reaction(&self, _channel_id: &str, _reaction_event_id: &str) -> Result<()> {
        Ok(())
    }

    async fn send_notice(
        &self,
        channel_id: &str,
        text: &str,
        thread_root: Option<&str>,
    ) -> Result<String> {
        // Notices are non-spoken — log only, never TTS-route.
        debug!("[voice] notice for {channel_id}: {text}");
        let _ = thread_root;
        Ok(channel_id.to_string())
    }

    async fn redact(&self, _channel_id: &str, _event_id: &str) -> Result<()> { Ok(()) }

    async fn send_image(
        &self,
        _channel_id: &str,
        _filename: &str,
        _data: Vec<u8>,
        _mime_type: &str,
        _thread_root: Option<&str>,
    ) -> Result<String> {
        Ok(String::new())
    }
}

async fn handle_voice_event(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(event): Json<VoiceEvent>,
) -> Response {
    // Shared-secret check (when configured).
    if let Some(expected) = &state.transport.shared_secret {
        let provided = headers
            .get("x-muninn-voice-secret")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("");
        if provided != expected {
            warn!("[voice] event from device={} rejected: bad secret", event.device_id);
            return (
                StatusCode::UNAUTHORIZED,
                Json(ErrorBody { error: "bad shared secret".into() }),
            ).into_response();
        }
    }

    // Drop blank transcripts up front — voice-hub shouldn't forward them
    // but defensive against silence-padded ASR output.
    let body = event.transcript.trim().to_string();
    if body.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(ErrorBody { error: "empty transcript".into() }),
        ).into_response();
    }

    // Resolve device.
    let Some(device) = state.transport.device_registry.by_id(&event.device_id) else {
        warn!("[voice] unknown device_id={}", event.device_id);
        return (
            StatusCode::NOT_FOUND,
            Json(ErrorBody {
                error: format!("device_id '{}' not in registry — add a [[devices]] block", event.device_id),
            }),
        ).into_response();
    };
    let device_id = device.id.clone();
    let room = device.room.clone();

    // Confidence gate.
    let confidence = event.confidence.unwrap_or(0.0);
    if confidence < state.transport.min_confidence {
        debug!(
            "[voice] dropping {device_id} event (confidence {} < {})",
            confidence, state.transport.min_confidence
        );
        return (
            StatusCode::OK,
            Json(EventAck {
                accepted: false,
                user_id: "unknown".to_string(),
                device_id,
                room,
                reason: Some(format!("confidence {confidence} < min {}", state.transport.min_confidence)),
            }),
        ).into_response();
    }

    // Resolve speaker.
    let user_id = state.transport.resolve_user(event.pyannote_id.as_deref()).await;

    // Persona detection — matches leading-token patterns or extends an
    // existing per-device session. None when the catalog is empty / no
    // match / no active session.
    let persona = state.transport.persona.sessions
        .resolve(
            &device_id,
            &body,
            event.lang.as_deref(),
            &state.transport.persona.catalog,
        )
        .await;
    let system_prompt_addendum = persona.as_ref().and_then(|p| {
        let trimmed = p.system_prompt.trim();
        if trimmed.is_empty() {
            return None;
        }
        // Multilingual personas (a non-empty `voice_by_lang`) get a language
        // pin so the reply lands in the user's language; the reply path then
        // detects that language and routes to the matching-language voice.
        // Prefer a deterministic pin from THIS transcript's detected language
        // (kills the flip-flop where the model carried over the prior turn's
        // language); fall back to the generic nudge when detection is unsure.
        if p.is_multilingual() {
            let lang_line = match detect_user_lang_name(&body) {
                Some(l) => format!("The user just spoke to you in {l} — reply in {l}."),
                None => VOICE_LANG_NUDGE.to_string(),
            };
            Some(format!("{trimmed}\n\n{lang_line}"))
        } else {
            Some(trimmed.to_string())
        }
    });

    info!(
        "[voice] event device={} room={} user={} lang={:?} conf={:.2} persona={:?}: {}",
        device_id, room, user_id, event.lang, confidence,
        persona.as_ref().map(|p| p.voice.as_str()),
        body
    );

    // Ack-only: a bare persona invocation. `resolve()` above already set the
    // sticky persona session, so the follow-up within the TTL stays in
    // persona — we just don't generate a reply for the wake phrase itself
    // (voice-hub already chimed). Returning here avoids the double response.
    if event.ack_only {
        info!(
            "[voice] ack-only device={} persona={:?} — persona session set, no reply",
            device_id,
            persona.as_ref().map(|p| p.voice.as_str()),
        );
        return (
            StatusCode::OK,
            Json(EventAck {
                accepted: true,
                user_id,
                device_id,
                room,
                reason: Some("ack_only".to_string()),
            }),
        ).into_response();
    }

    let persona_id = persona.as_ref().map(|p| p.voice.clone());

    let msg = IncomingMessage {
        transport: TRANSPORT_ID.to_string(),
        channel_id: device_id.clone(),
        sender: user_id.clone(),
        body,
        event_id: None,
        image_data: None,
        audio_data: None,
        file_data: None,
        thread_root_event_id: None,
        system_prompt_addendum,
        persona: persona_id,
    };

    if let Err(e) = state.tx.send(msg).await {
        warn!("[voice] bot mpsc send failed for {device_id}: {e:#}");
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(ErrorBody { error: "bot unavailable".into() }),
        ).into_response();
    }

    (
        StatusCode::OK,
        Json(EventAck { accepted: true, user_id, device_id, room, reason: None }),
    ).into_response()
}
