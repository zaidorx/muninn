use std::sync::Arc;
use tokio::sync::Mutex;

/// A pending image to be sent to a Matrix room after the bot reply.
pub struct PendingImage {
    pub data: Vec<u8>,
    pub filename: String,
    pub mime_type: &'static str,
}

impl PendingImage {
    pub fn jpeg(data: Vec<u8>, filename: String) -> Self {
        Self { data, filename, mime_type: "image/jpeg" }
    }

    pub fn png(data: Vec<u8>, filename: String) -> Self {
        Self { data, filename, mime_type: "image/png" }
    }
}

/// Shared queue for camera/imagine tool → bot image passing (synchronous).
pub type MediaQueue = Arc<Mutex<Vec<PendingImage>>>;

pub fn new_media_queue() -> MediaQueue {
    Arc::new(Mutex::new(Vec::new()))
}

/// A background image generation job to be picked up by bot.rs.
pub struct BackgroundImageJob {
    pub prompt_id: String,
    pub comfy_url: String,
    pub seed: u64,
    /// Event ID of the placeholder message edited when the image is ready.
    /// May be pre-populated by bot.rs to reuse the bot's reply event as the
    /// placeholder (caption-mode).
    pub placeholder_event_id: Option<String>,
    /// LLM commentary to show alongside the image. When set, the watcher
    /// edits the placeholder to this text on success instead of the default
    /// "✅ Image generated (Xs)" status, so the LLM's reply lands together
    /// with the image rather than seconds before it.
    pub caption: Option<String>,
}

/// Shared queue for async generation jobs (imagine tool → bot background task).
pub type JobQueue = Arc<Mutex<Vec<BackgroundImageJob>>>;

pub fn new_job_queue() -> JobQueue {
    Arc::new(Mutex::new(Vec::new()))
}
