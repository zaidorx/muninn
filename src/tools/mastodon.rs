//! `mastodon` tool — post statuses (optionally with a generated or supplied
//! image) to a Mastodon instance, and read the account's own recent posts.
//!
//! Built for the daily "On This Day in History" image posts (3×/day via the
//! scheduler), replacing a legacy cron job. Two actions:
//!
//! - `recent` — returns today's Eastern date plus the account's last N posts,
//!   so the scheduled task can pick an event for *today* that it hasn't already
//!   posted (self-contained dedup — no external tracker file, survives restarts).
//! - `post` — uploads an image (from `image_prompt` via the shared `imagine`
//!   generator, or from a local `image_path`) and posts a status with it.
//!
//! Image generation is synchronous (`ImagineTool::generate_blocking`) because a
//! scheduled fire has no chat to receive the async image — the bytes must come
//! back here to be uploaded as Mastodon media before the status is posted.

use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use async_trait::async_trait;
use chrono::Utc;
use serde::Deserialize;
use serde_json::{json, Value};
use tracing::{info, warn};

use super::{FunctionDefinition, Tool, ToolContext, ToolDefinition};
use crate::tools::imagine::ImagineTool;

/// How long to wait for Mastodon to finish processing uploaded media before
/// posting the status. Large PNGs from ComfyUI take a few seconds server-side.
const MEDIA_PROCESS_TIMEOUT: Duration = Duration::from_secs(90);

pub struct MastodonTool {
    client: reqwest::Client,
    base_url: String,
    access_token: String,
    /// Shared image generator (the same `imagine` instance the chat tool uses).
    /// `None` → image generation unavailable; only text or `image_path` posts.
    imagine: Option<Arc<ImagineTool>>,
}

#[derive(Deserialize)]
struct Args {
    #[serde(default = "default_action")]
    action: String,
    // ── action = "post" ──
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    image_prompt: Option<String>,
    #[serde(default)]
    image_model: Option<String>,
    #[serde(default)]
    image_path: Option<String>,
    #[serde(default)]
    width: Option<u32>,
    #[serde(default)]
    height: Option<u32>,
    #[serde(default)]
    steps: Option<u32>,
    #[serde(default)]
    visibility: Option<String>,
    // ── action = "recent" ──
    #[serde(default)]
    limit: Option<u32>,
}

fn default_action() -> String {
    "post".to_string()
}

impl MastodonTool {
    pub fn new(base_url: &str, access_token: &str, imagine: Option<Arc<ImagineTool>>) -> Self {
        Self {
            client: reqwest::Client::builder()
                .timeout(Duration::from_secs(60))
                .build()
                .expect("Failed to build HTTP client"),
            base_url: base_url.trim_end_matches('/').to_string(),
            access_token: access_token.to_string(),
            imagine,
        }
    }

    /// The authenticated account's id (needed for the statuses endpoint).
    async fn account_id(&self) -> Result<String> {
        let resp = self
            .client
            .get(format!("{}/api/v1/accounts/verify_credentials", self.base_url))
            .bearer_auth(&self.access_token)
            .send()
            .await
            .context("verify_credentials request failed")?;
        if !resp.status().is_success() {
            anyhow::bail!("verify_credentials returned HTTP {}", resp.status());
        }
        let v: Value = resp.json().await.context("verify_credentials parse failed")?;
        v.get("id")
            .and_then(|x| x.as_str())
            .map(String::from)
            .context("no id in verify_credentials response")
    }

    /// Today's Eastern date + the account's recent posts (for dedup + date
    /// awareness — scheduled sub-agent runs have no other date context).
    async fn recent(&self, limit: u32) -> Result<String> {
        let today = Utc::now()
            .with_timezone(&chrono_tz::America::Toronto)
            .format("%A, %B %-d, %Y")
            .to_string();

        let id = self.account_id().await?;
        let limit = limit.clamp(1, 40);
        let resp = self
            .client
            .get(format!("{}/api/v1/accounts/{}/statuses", self.base_url, id))
            .query(&[
                ("limit", limit.to_string()),
                ("exclude_reblogs", "true".to_string()),
            ])
            .bearer_auth(&self.access_token)
            .send()
            .await
            .context("statuses request failed")?;
        if !resp.status().is_success() {
            anyhow::bail!("statuses returned HTTP {}", resp.status());
        }
        let arr: Value = resp.json().await.context("statuses parse failed")?;
        let items = arr.as_array().cloned().unwrap_or_default();

        let mut out = format!("Today is {today} (America/Toronto).\n\n");
        if items.is_empty() {
            out.push_str("No recent posts on the account.");
            return Ok(out);
        }
        out.push_str("Most recent posts on the account (newest first):\n");
        for s in items {
            let created = s.get("created_at").and_then(|x| x.as_str()).unwrap_or("");
            let content_html = s.get("content").and_then(|x| x.as_str()).unwrap_or("");
            let text = strip_html(content_html);
            let first_line: String = text.lines().next().unwrap_or("").chars().take(180).collect();
            out.push_str(&format!("- [{created}] {first_line}\n"));
        }
        Ok(out)
    }

    /// Upload image bytes as Mastodon media; returns the media id once processed.
    async fn upload_media(&self, bytes: Vec<u8>, description: &str) -> Result<String> {
        let part = reqwest::multipart::Part::bytes(bytes)
            .file_name("image.png")
            .mime_str("image/png")
            .context("building media part")?;
        let form = reqwest::multipart::Form::new()
            .part("file", part)
            .text("description", description.to_string());

        let resp = self
            .client
            .post(format!("{}/api/v2/media", self.base_url))
            .bearer_auth(&self.access_token)
            .multipart(form)
            .send()
            .await
            .context("media upload request failed")?;

        let status = resp.status();
        if !status.is_success() {
            let body = resp.text().await.unwrap_or_default();
            anyhow::bail!("media upload HTTP {status}: {body}");
        }
        let v: Value = resp.json().await.context("media upload parse failed")?;
        let id = v
            .get("id")
            .and_then(|x| x.as_str())
            .context("no media id in upload response")?
            .to_string();

        // HTTP 202 (or a null `url`) → still processing async; poll until ready,
        // otherwise the status post can race ahead of a not-yet-attachable media.
        let needs_wait = status.as_u16() == 202 || v.get("url").map(|u| u.is_null()).unwrap_or(true);
        if needs_wait {
            self.wait_media_ready(&id).await?;
        }
        Ok(id)
    }

    /// Poll GET /api/v1/media/:id until `url` is non-null (processing done).
    async fn wait_media_ready(&self, id: &str) -> Result<()> {
        let start = Instant::now();
        loop {
            if start.elapsed() > MEDIA_PROCESS_TIMEOUT {
                anyhow::bail!(
                    "media {id} still processing after {}s",
                    MEDIA_PROCESS_TIMEOUT.as_secs()
                );
            }
            tokio::time::sleep(Duration::from_secs(2)).await;
            let resp = match self
                .client
                .get(format!("{}/api/v1/media/{}", self.base_url, id))
                .bearer_auth(&self.access_token)
                .send()
                .await
            {
                Ok(r) => r,
                Err(_) => continue,
            };
            // 200 = ready, 206 = still processing.
            if resp.status().as_u16() == 200 {
                if let Ok(v) = resp.json::<Value>().await {
                    if v.get("url").map(|u| !u.is_null()).unwrap_or(false) {
                        return Ok(());
                    }
                }
            }
        }
    }

    /// Post a status with optional media attachments. Returns the post URL.
    async fn post_status(&self, text: &str, media_ids: &[String], visibility: &str) -> Result<String> {
        let mut form: Vec<(String, String)> = vec![
            ("status".to_string(), text.to_string()),
            ("visibility".to_string(), visibility.to_string()),
        ];
        for mid in media_ids {
            form.push(("media_ids[]".to_string(), mid.clone()));
        }

        let resp = self
            .client
            .post(format!("{}/api/v1/statuses", self.base_url))
            .bearer_auth(&self.access_token)
            .form(&form)
            .send()
            .await
            .context("status post request failed")?;

        let status = resp.status();
        if !status.is_success() {
            let body = resp.text().await.unwrap_or_default();
            anyhow::bail!("status post HTTP {status}: {body}");
        }
        let v: Value = resp.json().await.context("status post parse failed")?;
        Ok(v.get("url")
            .and_then(|x| x.as_str())
            .unwrap_or("(posted — no url returned)")
            .to_string())
    }

    async fn do_post(&self, args: &Args) -> Result<String> {
        let text = args
            .text
            .clone()
            .filter(|t| !t.trim().is_empty())
            .context("`text` (the status body) is required for action=post")?;

        let mut media_ids = Vec::new();
        if let Some(path) = args.image_path.as_deref().filter(|p| !p.is_empty()) {
            let bytes = tokio::fs::read(path)
                .await
                .with_context(|| format!("reading image_path {path}"))?;
            media_ids.push(self.upload_media(bytes, "").await?);
        } else if let Some(prompt) = args.image_prompt.as_deref().filter(|p| !p.is_empty()) {
            let imagine = self
                .imagine
                .as_ref()
                .context("image generation unavailable (imagine/ComfyUI not configured)")?;
            let model = args.image_model.as_deref().unwrap_or("ideogram");
            let bytes = imagine
                .generate_blocking(
                    prompt,
                    model,
                    args.width.unwrap_or(1024),
                    args.height.unwrap_or(1024),
                    args.steps,
                )
                .await
                .context("image generation failed")?;
            let alt: String = prompt.chars().take(400).collect();
            media_ids.push(self.upload_media(bytes, &alt).await?);
        }

        let visibility = args.visibility.as_deref().unwrap_or("public");
        let url = self.post_status(&text, &media_ids, visibility).await?;
        info!("mastodon: posted status ({} media) → {url}", media_ids.len());
        let with_img = if media_ids.is_empty() {
            "without image"
        } else {
            "with image"
        };
        Ok(format!("Posted to Mastodon ({with_img}): {url}"))
    }
}

#[async_trait]
impl Tool for MastodonTool {
    fn name(&self) -> &str {
        "mastodon"
    }

    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            tool_type: "function".to_string(),
            function: FunctionDefinition {
                name: "mastodon".to_string(),
                description: "Post to Mastodon (the user's social account), optionally with an image you generate or supply. Two actions:\n\
                    • action=\"recent\": returns today's date (America/Toronto) plus the account's most recent posts. Call this FIRST when posting an 'on this day in history' image so you know today's date and don't repeat an event already posted recently.\n\
                    • action=\"post\": publishes a status. Provide `text` (the toot body). For an image, EITHER set `image_prompt` (a vivid, dense, multi-sentence description — the tool generates the image and attaches it) OR set `image_path` (an absolute local file path). `image_model` defaults to \"ideogram\" (best for any rendered text/typography/posters; slower ~3min); use \"flux2\" for fast general scenes. Generation is synchronous — the image is attached before the post goes out.".to_string(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": ["post", "recent"],
                            "description": "\"post\" to publish a status (default); \"recent\" to read today's date + the account's latest posts (for dedup)."
                        },
                        "text": {
                            "type": "string",
                            "description": "The status body (required for action=post). Include any hashtags inline."
                        },
                        "image_prompt": {
                            "type": "string",
                            "description": "Optional. A vivid, dense, multi-sentence description of the image to generate and attach. With the default ideogram model this MUST be detailed (scene + style + lighting + medium, and any text to render in quotes) — thin prompts return a blank placeholder."
                        },
                        "image_model": {
                            "type": "string",
                            "enum": ["ideogram", "flux2"],
                            "description": "Generation model for image_prompt. \"ideogram\" (default): legible text/typography, posters, ~3min, ≤1MP. \"flux2\": fast general scenes."
                        },
                        "image_path": {
                            "type": "string",
                            "description": "Optional. Absolute path to an existing local image to attach instead of generating one."
                        },
                        "width":  { "type": "integer", "description": "Image width for generation (default 1024)." },
                        "height": { "type": "integer", "description": "Image height for generation (default 1024)." },
                        "steps":  { "type": "integer", "description": "Generation steps (ideogram default 28, flux2 default 4)." },
                        "visibility": {
                            "type": "string",
                            "enum": ["public", "unlisted", "private", "direct"],
                            "description": "Status visibility (default public)."
                        },
                        "limit": { "type": "integer", "description": "For action=recent: how many recent posts to return (default 20, max 40)." }
                    },
                    "required": ["action"]
                }),
            },
        }
    }

    async fn execute(&self, arguments: &str, _ctx: &ToolContext) -> Result<String> {
        let args: Args =
            serde_json::from_str(arguments).context("Failed to parse mastodon arguments")?;

        match args.action.as_str() {
            "recent" | "recent_posts" => self.recent(args.limit.unwrap_or(20)).await,
            "post" => self.do_post(&args).await,
            other => {
                warn!("mastodon: unknown action {other:?}");
                Ok(format!(
                    "Unknown mastodon action {other:?}. Use \"post\" or \"recent\"."
                ))
            }
        }
    }
}

/// Minimal HTML→text for Mastodon status `content` (it's sanitized HTML with
/// `<p>`/`<br>` and entity-escaped text). Good enough to read post bodies back
/// for dedup — not a general HTML parser.
fn strip_html(html: &str) -> String {
    let mut s = html.replace("</p>", "\n").replace("<br>", "\n").replace("<br/>", "\n").replace("<br />", "\n");
    // Drop remaining tags.
    let mut out = String::with_capacity(s.len());
    let mut in_tag = false;
    for c in s.drain(..) {
        match c {
            '<' => in_tag = true,
            '>' => in_tag = false,
            _ if !in_tag => out.push(c),
            _ => {}
        }
    }
    out.replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&apos;", "'")
        .replace("&nbsp;", " ")
        .trim()
        .to_string()
}
