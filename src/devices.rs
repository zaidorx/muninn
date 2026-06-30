//! Device registry — stable per-surface ids that map to a room and a
//! `media_player` entity. M1b of the wake-word-free voice work; see
//! project_wake_word_free_voice.md for the larger architecture.
//!
//! In-memory only. Devices are infrastructure: a fixed-ish list edited by
//! the owner in muninn.toml, not mutated at runtime. If runtime discovery (BLE,
//! DHCP) ever needs persistence, this becomes a DB-backed registry like
//! `identity::UserRegistry`.
//!
//! The `room` field can be `"varies"` for mobile devices (phones) — voice
//! transport will need a per-utterance room hint in that case (geofence,
//! UWB, last-known location). See "What still needs to be decided" in the
//! project doc.
use std::collections::HashMap;

use serde::Deserialize;
use tracing::info;

/// One declared device in muninn.toml. Lives under `[[devices]]` blocks.
#[derive(Debug, Deserialize, Clone)]
pub struct DeviceConfig {
    /// Stable id used as `channel_id` on voice events. Slug-style: "basement-lva".
    pub id: String,
    /// Room slug. `"varies"` for mobile devices that move between rooms.
    pub room: String,
    /// Home Assistant `media_player` entity for TTS routing. Optional —
    /// audio-in-only devices may not have one.
    pub media_player: Option<String>,
    /// Device type: lva | esphome-android | android | tablet | other.
    /// Free-form for forward-compat.
    #[serde(rename = "type")]
    pub device_type: String,
    /// Capabilities advertised by the device. Free-form, but conventional
    /// values: audio_in, audio_out, wake_word, sensors, display, camera.
    #[serde(default)]
    pub capabilities: Vec<String>,
}

#[derive(Debug, Clone)]
#[allow(dead_code)]  // Fields consumed in Phase M2 (voice transport).
pub struct Device {
    pub id: String,
    pub room: String,
    pub media_player: Option<String>,
    pub device_type: String,
    pub capabilities: Vec<String>,
}

impl From<&DeviceConfig> for Device {
    fn from(cfg: &DeviceConfig) -> Self {
        Self {
            id:           cfg.id.clone(),
            room:         cfg.room.clone(),
            media_player: cfg.media_player.clone(),
            device_type:  cfg.device_type.clone(),
            capabilities: cfg.capabilities.clone(),
        }
    }
}

pub struct DeviceRegistry {
    by_id: HashMap<String, Device>,
}

#[allow(dead_code)]  // Lookups wired in Phase M2 (voice transport).
impl DeviceRegistry {
    pub fn from_config(configured: &[DeviceConfig]) -> Self {
        let mut by_id = HashMap::with_capacity(configured.len());
        for cfg in configured {
            if by_id.insert(cfg.id.clone(), Device::from(cfg)).is_some() {
                tracing::warn!(
                    "Device registry: duplicate id '{}' in config — keeping last",
                    cfg.id
                );
            }
        }
        info!("Device registry: loaded {} device(s) from config", by_id.len());
        Self { by_id }
    }

    pub fn by_id(&self, id: &str) -> Option<&Device> {
        self.by_id.get(id)
    }

    /// All devices in a given room. `"varies"` devices are NOT returned for
    /// a specific room — callers asking "what's in the basement" want fixed
    /// devices. Mobile devices match via `by_id` once the voice event tells
    /// us which one fired.
    pub fn in_room(&self, room: &str) -> Vec<&Device> {
        self.by_id.values().filter(|d| d.room == room).collect()
    }

    pub fn list(&self) -> Vec<&Device> {
        self.by_id.values().collect()
    }

    pub fn len(&self) -> usize {
        self.by_id.len()
    }

    pub fn is_empty(&self) -> bool {
        self.by_id.is_empty()
    }
}
