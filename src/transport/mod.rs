pub mod matrix;
pub mod persona;
pub mod tui;
mod tui_markdown;
mod tui_resources;
pub mod voice;
pub mod web;

use anyhow::Result;
use async_trait::async_trait;
use tokio::sync::mpsc;

/// A generic file attachment carried with an incoming message (non-image/audio).
#[derive(Debug, Clone)]
pub struct FileAttachment {
    pub bytes: Vec<u8>,
    pub filename: String,
    pub mime_type: Option<String>,
    /// Category advertised by the transport (e.g. "file", "video"). Used as a hint
    /// alongside magic-byte sniffing.
    pub kind_hint: String,
}

/// An incoming message from any transport.
#[derive(Debug, Clone)]
pub struct IncomingMessage {
    /// Which transport sent this ("matrix", "telegram", etc.)
    pub transport: String,
    /// Channel/room/chat identifier (opaque to bot core)
    pub channel_id: String,
    /// Sender display name or user ID
    pub sender: String,
    /// Message body text
    pub body: String,
    /// Transport-specific event/message ID (for reactions)
    pub event_id: Option<String>,
    /// Optional image data (e.g. from m.image messages)
    pub image_data: Option<Vec<u8>>,
    /// Optional audio data (e.g. from m.audio / voice messages)
    pub audio_data: Option<Vec<u8>>,
    /// Optional generic file attachment (m.file, m.video, …). Images and audio
    /// take their dedicated fields above; everything else lands here.
    pub file_data: Option<FileAttachment>,
    /// Set when the incoming message belongs to a Matrix thread — carries the
    /// thread root event id so the bot can route the reply to the right topic
    /// without re-classifying.
    pub thread_root_event_id: Option<String>,
    /// Per-turn addendum to the system prompt. Set by transports that do
    /// in-message persona detection (currently only voice — see persona.rs).
    /// Bot core appends to the base system prompt when present.
    pub system_prompt_addendum: Option<String>,
    /// Active persona identifier for this turn (voice transport only). Drives
    /// strict persona-scoped topic routing: different personas on the same
    /// device never share a topic, so their conversation history can't bleed
    /// into each other's replayed context. NULL = text transport / no persona.
    /// Carries the persona's TTS voice name (the same string logged at the
    /// voice transport boundary).
    pub persona: Option<String>,
}

/// A pluggable message transport (Matrix, Telegram, etc.)
#[async_trait]
pub trait Transport: Send + Sync + 'static {
    /// Unique identifier for this transport.
    fn id(&self) -> &str;

    /// Start the transport event loop, sending incoming messages into `tx`.
    async fn run(&self, tx: mpsc::Sender<IncomingMessage>) -> Result<()>;

    /// Send a text reply to a specific channel. Returns the event ID.
    /// `thread_root` (when Some) attaches the reply to a Matrix thread.
    async fn send_message(
        &self,
        channel_id: &str,
        text: &str,
        thread_root: Option<&str>,
    ) -> Result<String>;

    /// Edit a previously sent text message. The edit naturally inherits the
    /// edited event's threading; no thread param needed.
    async fn edit_message(&self, channel_id: &str, event_id: &str, new_text: &str) -> Result<()>;

    /// Set typing indicator on/off for a channel.
    async fn set_typing(&self, channel_id: &str, typing: bool) -> Result<()>;

    /// React to a message. Returns the reaction event ID (for later removal).
    /// Reactions are anchored to their target event and don't carry their own
    /// threading.
    async fn react(&self, channel_id: &str, event_id: &str, emoji: &str) -> Result<String>;

    /// Remove a reaction by redacting its event ID.
    async fn remove_reaction(&self, channel_id: &str, reaction_event_id: &str) -> Result<()>;

    /// Send a notice (m.notice) to a channel. Rendered dimmer, no notification.
    /// `thread_root` (when Some) keeps progress notices inside the topic thread.
    async fn send_notice(
        &self,
        channel_id: &str,
        text: &str,
        thread_root: Option<&str>,
    ) -> Result<String>;

    /// Redact (delete) a message by event ID.
    async fn redact(&self, channel_id: &str, event_id: &str) -> Result<()>;

    /// Send an image to a channel. Returns the event ID.
    /// mime_type should be "image/jpeg" or "image/png".
    /// `thread_root` (when Some) keeps generated images inside the topic thread.
    async fn send_image(
        &self,
        channel_id: &str,
        filename: &str,
        data: Vec<u8>,
        mime_type: &str,
        thread_root: Option<&str>,
    ) -> Result<String>;

    /// Send an audio attachment to a channel. Default no-op for transports
    /// without an audio surface (TUI, web, voice). mime_type is e.g.
    /// "audio/mpeg" (mp3) or "audio/ogg". `thread_root` is honored on a
    /// best-effort basis — same matrix-sdk attachment limitation as
    /// `send_image`.
    async fn send_audio(
        &self,
        _channel_id: &str,
        _filename: &str,
        _data: Vec<u8>,
        _mime_type: &str,
        _thread_root: Option<&str>,
    ) -> Result<Option<String>> {
        Ok(None)
    }

    /// Whether this transport supports streaming responses.
    fn supports_streaming(&self) -> bool { false }

    /// Start a streaming response. Subsequent `stream_delta` calls append tokens.
    /// Default no-op for transports that don't support streaming.
    async fn stream_start(&self, _channel_id: &str) -> Result<()> { Ok(()) }

    /// Append a token delta to the current streaming response.
    async fn stream_delta(&self, _channel_id: &str, _delta: &str) -> Result<()> { Ok(()) }

    /// Finish the streaming response, finalizing the message.
    async fn stream_end(&self, _channel_id: &str) -> Result<()> { Ok(()) }

    /// Notify that a tool has started executing.
    async fn tool_start(&self, _channel_id: &str, _name: &str, _args: &str) -> Result<()> { Ok(()) }

    /// Notify that a tool has finished executing.
    async fn tool_end(&self, _channel_id: &str, _name: &str, _duration_ms: u64, _summary: &str) -> Result<()> { Ok(()) }

    /// Hint the language of the reply about to be sent for `channel_id`, so a
    /// transport with per-language persona voices (voice) can route TTS to the
    /// matching-language voice. Set by `BotCore` after it parses the voice
    /// JSON-language envelope; consumed on the next `send_message`. Default
    /// no-op — only the voice transport overrides.
    async fn set_reply_lang(&self, _channel_id: &str, _lang: Option<&str>) {}
}
