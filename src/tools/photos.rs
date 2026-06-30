//! `photos` tool — show / hide a photo slideshow on a wall display.
//!
//! Bridges to the esphome-android photo slideshow (Immich photos on the
//! tablets). Each display exposes one HA Switch entity —
//! `switch.<prefix>_show_photos` — that activates/dismisses the slideshow on
//! demand (independent of the idle "certain days" gate): ON shows, OFF hides.
//! This tool resolves a place to a display prefix and flips the switch via HA
//! `switch.turn_on` / `switch.turn_off`.
//!
//! Place resolution (mirrors the `music` tool's room defaulting):
//!   explicit `place` arg  →  else `ctx.room` (the room a VOICE command is
//!   addressed to)  →  else ask which room.
//! So spoken "show my photos" lands on the speaker's room; "...on the kitchen"
//! overrides; a TYPED command with no place asks where.
//!
//! v1 shows whatever album each display is configured with (preset album).

use anyhow::Result;
use async_trait::async_trait;
use reqwest::Client;
use serde::Deserialize;
use serde_json::json;
use std::collections::HashMap;
use tracing::{info, warn};

use super::{FunctionDefinition, Tool, ToolContext, ToolDefinition};

/// Separator/punctuation-insensitive normalization, matching the `music` tool
/// so "master bedroom", "Master-Bedroom", "masterbedroom" all collide.
fn norm(s: &str) -> String {
    s.chars()
        .filter(|c| c.is_alphanumeric())
        .flat_map(|c| c.to_lowercase())
        .collect()
}

#[derive(Debug, Deserialize)]
struct PhotosArgs {
    #[serde(default)]
    action: Option<String>,
    #[serde(default)]
    place: Option<String>,
}

pub struct PhotosTool {
    client: Client,
    ha_url: String,
    ha_token: String,
    /// Normalized place word → HA object prefix (e.g. "masterbedroom" →
    /// "master_bedroom_t90"), from `[tools.photo_displays]`.
    displays: HashMap<String, String>,
    /// Human-friendly display names, for the "which room?" prompt.
    display_names: Vec<String>,
}

impl PhotosTool {
    pub fn new(
        ha_url: &str,
        ha_token: &str,
        photo_displays: Option<&HashMap<String, String>>,
    ) -> Self {
        let mut displays = HashMap::new();
        let mut display_names = Vec::new();
        if let Some(map) = photo_displays {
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
            displays,
            display_names,
        }
    }

    /// Flip the display's show-photos switch on (show) or off (hide).
    async fn set_switch(&self, entity_id: &str, on: bool) -> Result<()> {
        let service = if on { "turn_on" } else { "turn_off" };
        let url = format!("{}/api/services/switch/{service}", self.ha_url);
        let resp = self
            .client
            .post(&url)
            .header("Authorization", format!("Bearer {}", self.ha_token))
            .header("Content-Type", "application/json")
            .json(&json!({ "entity_id": entity_id }))
            .send()
            .await?;
        if !resp.status().is_success() {
            let status = resp.status();
            warn!("[photos] switch.{service} {entity_id} failed (HTTP {status})");
            anyhow::bail!("Home Assistant rejected the request (HTTP {status})");
        }
        Ok(())
    }

    fn known_list(&self) -> String {
        if self.display_names.is_empty() {
            "no photo displays are configured yet".to_string()
        } else {
            self.display_names.join(", ")
        }
    }
}

#[async_trait]
impl Tool for PhotosTool {
    fn name(&self) -> &str {
        "photos"
    }

    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            tool_type: "function".to_string(),
            function: FunctionDefinition {
                name: "photos".to_string(),
                description: "Show or hide a photo slideshow (Immich family photos) on a wall \
                    display/tablet. This is the ONLY correct tool for photos/pictures/slideshows \
                    on a screen — do NOT use home_query or home_action for it. Use for requests \
                    like 'show my photos', 'show my photos on the kitchen', 'put photos/pictures \
                    on the bedroom tablet', or 'stop the photos'. For voice the place is optional \
                    — it defaults to the room being spoken to; only pass `place` to target a \
                    different room. Shows each display's preset album."
                    .to_string(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": ["start", "stop"],
                            "description": "start = show the slideshow (default), stop = hide it."
                        },
                        "place": {
                            "type": "string",
                            "description": "Room/display to target, e.g. 'kitchen' or 'master bedroom'. Omit to use the room the command came from (voice)."
                        }
                    }
                }),
            },
        }
    }

    async fn execute(&self, arguments: &str, ctx: &ToolContext) -> Result<String> {
        let args: PhotosArgs = serde_json::from_str(arguments).unwrap_or(PhotosArgs {
            action: None,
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
                "Which display should I show the photos on? I can use: {}.",
                self.known_list()
            ));
        };

        let Some(prefix) = self.displays.get(&norm(place_raw)) else {
            return Ok(format!(
                "I don't have a photo display set up for \"{place_raw}\". I can use: {}.",
                self.known_list()
            ));
        };

        // One switch per display; ON = show, OFF = hide.
        let entity = format!("switch.{prefix}_show_photos");
        self.set_switch(&entity, !stop).await?;
        info!(
            "[photos] {} on '{place_raw}' (entity {entity})",
            if stop { "hid" } else { "showed" }
        );

        Ok(if stop {
            format!("Stopped the photo slideshow on the {place_raw} display.")
        } else {
            format!("Showing your photos on the {place_raw} display. 📷")
        })
    }
}
