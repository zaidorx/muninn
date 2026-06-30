//! `show_camera` tool — show / hide a live camera feed on a TV or display.
//!
//! Bridges to the esphome-android media player's video overlay. Each display
//! exposes one HA Text entity — `text.<prefix>_camera_stream` — whose value is
//! the stream URL to render fullscreen; setting it empty dismisses the feed.
//! We can't use `media_player.play_media` for this: HA's ESPHome integration
//! runs every play_media URL through its ffmpeg_proxy and transcodes it to the
//! player's (audio) formats, stripping the video. `text.set_value` passes the
//! URL through verbatim, so the device gets the real HLS stream.
//!
//! Streams come from go2rtc (on Frigate): `http://<host>/api/stream.m3u8?src=<src>`.
//!
//! Resolution mirrors the `photos` tool:
//!   camera name  →  `[tools.cameras]` go2rtc src (falls back to the raw name)
//!   place        →  explicit arg → `ctx.room` (voice) → ask which room

use anyhow::Result;
use async_trait::async_trait;
use reqwest::Client;
use serde::Deserialize;
use serde_json::json;
use std::collections::HashMap;
use tracing::{info, warn};

use super::{FunctionDefinition, Tool, ToolContext, ToolDefinition};

/// Default go2rtc host:port (Frigate box). Overridable via `[tools] go2rtc_url`.
const DEFAULT_GO2RTC: &str = "localhost:1984";

/// Separator/punctuation-insensitive normalization (matches the music/photos tools).
fn norm(s: &str) -> String {
    s.chars()
        .filter(|c| c.is_alphanumeric())
        .flat_map(|c| c.to_lowercase())
        .collect()
}

#[derive(Debug, Deserialize)]
struct ShowCameraArgs {
    #[serde(default)]
    action: Option<String>,
    #[serde(default)]
    camera: Option<String>,
    #[serde(default)]
    place: Option<String>,
}

pub struct ShowCameraTool {
    client: Client,
    ha_url: String,
    ha_token: String,
    go2rtc: String,
    /// Normalized camera word → go2rtc stream src (e.g. "driveway" → "driveway",
    /// "garage" → "garage_ptz"), from `[tools.cameras]`.
    cameras: HashMap<String, String>,
    camera_names: Vec<String>,
    /// Normalized place word → HA object-id prefix of an esphome-android display
    /// (e.g. "livingroom" → "android_google_tv_streamer"), from
    /// `[tools.camera_displays]`.
    displays: HashMap<String, String>,
    display_names: Vec<String>,
}

impl ShowCameraTool {
    pub fn new(
        ha_url: &str,
        ha_token: &str,
        go2rtc_url: Option<&str>,
        cameras: Option<&HashMap<String, String>>,
        camera_displays: Option<&HashMap<String, String>>,
    ) -> Self {
        let mut cam = HashMap::new();
        let mut camera_names = Vec::new();
        if let Some(map) = cameras {
            for (name, src) in map {
                cam.insert(norm(name), src.clone());
                camera_names.push(name.clone());
            }
        }
        camera_names.sort();

        let mut displays = HashMap::new();
        let mut display_names = Vec::new();
        if let Some(map) = camera_displays {
            for (place, prefix) in map {
                displays.insert(norm(place), prefix.clone());
                display_names.push(place.clone());
            }
        }
        display_names.sort();

        Self {
            client: Client::new(),
            ha_url: ha_url.trim_end_matches('/').to_string(),
            ha_token: ha_token.to_string(),
            go2rtc: go2rtc_url.unwrap_or(DEFAULT_GO2RTC).trim_end_matches('/').to_string(),
            cameras: cam,
            camera_names,
            displays,
            display_names,
        }
    }

    /// Set the display's camera_stream text to `value` (URL = show, "" = hide).
    async fn set_text(&self, entity_id: &str, value: &str) -> Result<()> {
        let url = format!("{}/api/services/text/set_value", self.ha_url);
        let resp = self
            .client
            .post(&url)
            .header("Authorization", format!("Bearer {}", self.ha_token))
            .header("Content-Type", "application/json")
            .json(&json!({ "entity_id": entity_id, "value": value }))
            .send()
            .await?;
        if !resp.status().is_success() {
            let status = resp.status();
            warn!("[show_camera] text.set_value {entity_id} failed (HTTP {status})");
            anyhow::bail!("Home Assistant rejected the request (HTTP {status})");
        }
        Ok(())
    }

    /// Resolve a camera name to its go2rtc stream src (mapped, else raw name).
    fn resolve_src(&self, camera: &str) -> String {
        self.cameras
            .get(&norm(camera))
            .cloned()
            .unwrap_or_else(|| camera.trim().replace(' ', "_"))
    }

    fn camera_list(&self) -> String {
        if self.camera_names.is_empty() {
            "no cameras are configured".to_string()
        } else {
            self.camera_names.join(", ")
        }
    }

    fn display_list(&self) -> String {
        if self.display_names.is_empty() {
            "no displays are configured".to_string()
        } else {
            self.display_names.join(", ")
        }
    }
}

#[async_trait]
impl Tool for ShowCameraTool {
    fn name(&self) -> &str {
        "show_camera"
    }

    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            tool_type: "function".to_string(),
            function: FunctionDefinition {
                name: "show_camera".to_string(),
                description: "Show a live security CAMERA feed on a TV or display, or stop it. \
                    Use for requests like 'show the driveway camera on the living room', 'put the \
                    garage camera on the movies room TV', or 'stop the camera'. This streams live \
                    video to a screen — it is NOT the `camera` tool (that one just describes a \
                    snapshot). For voice the place is optional — it defaults to the room being \
                    spoken to; pass `place` to target a different room."
                    .to_string(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": ["show", "stop"],
                            "description": "show = display the feed (default), stop = dismiss it."
                        },
                        "camera": {
                            "type": "string",
                            "description": "Which camera, e.g. 'driveway' or 'garage'. Required for show."
                        },
                        "place": {
                            "type": "string",
                            "description": "Room/display to show it on, e.g. 'living room' or 'movies room'. Omit to use the room the command came from (voice)."
                        }
                    }
                }),
            },
        }
    }

    async fn execute(&self, arguments: &str, ctx: &ToolContext) -> Result<String> {
        let args: ShowCameraArgs = serde_json::from_str(arguments).unwrap_or(ShowCameraArgs {
            action: None,
            camera: None,
            place: None,
        });
        let stop = matches!(args.action.as_deref(), Some("stop"));

        // Resolve place: explicit arg → room the command came from → ask.
        let place_raw = args
            .place
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .or(ctx.room.as_deref());

        let Some(place_raw) = place_raw else {
            return Ok(format!(
                "Which display should I use? I can show cameras on: {}.",
                self.display_list()
            ));
        };

        let Some(prefix) = self.displays.get(&norm(place_raw)) else {
            return Ok(format!(
                "I don't have a camera display set up for \"{place_raw}\". I can use: {}.",
                self.display_list()
            ));
        };
        let entity = format!("text.{prefix}_camera_stream");

        if stop {
            self.set_text(&entity, "").await?;
            info!("[show_camera] stopped on '{place_raw}' (entity {entity})");
            return Ok(format!("Stopped the camera on the {place_raw}."));
        }

        // Show needs a camera.
        let Some(camera) = args.camera.as_deref().filter(|s| !s.trim().is_empty()) else {
            return Ok(format!(
                "Which camera should I show? I have: {}.",
                self.camera_list()
            ));
        };
        let src = self.resolve_src(camera);
        let url = format!("http://{}/api/stream.m3u8?src={src}", self.go2rtc);
        self.set_text(&entity, &url).await?;
        info!("[show_camera] '{camera}' (src={src}) on '{place_raw}' (entity {entity})");

        Ok(format!("Showing the {camera} camera on the {place_raw}. 📹"))
    }
}
