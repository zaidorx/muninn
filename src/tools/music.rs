//! Music control via Home Assistant + Music Assistant (MA).
//!
//! One tool, an `action` enum. Reuses the HA REST API (`ha_url`/`ha_token`)
//! the home/camera tools already use. Transport + volume go through the
//! generic `media_player.*` services; library search, "play some music",
//! radio-style queues, favorites-as-a-source, and follow-me transfer go
//! through `music_assistant.*`.
//!
//! Taste splits across two systems by design: **likes → MA favorites** (a
//! persistent store MA owns, and a play source via get_library favorite=true);
//! **dislikes → Muninn memory** (MA has no dislike concept) — we skip the
//! track now and record a personal-scoped preference so future "play some
//! music" can avoid it. See project_wake_word_free_voice.md and the
//! music-tool plan.
//!
//! Player targeting prefers the originating room (`ctx.room`, resolved from the
//! DeviceRegistry at the transport) so "play it in here" works on voice without
//! a named target.
use std::sync::Arc;

use anyhow::{Context, Result};
use async_trait::async_trait;
use serde::Deserialize;
use serde_json::{json, Value};
use std::time::Instant;
use tracing::{debug, info};

use super::{FunctionDefinition, Tool, ToolContext, ToolDefinition};
use crate::devices::DeviceRegistry;
use crate::memory::Memory;

/// Outcome of a raced, non-blocking `play_media` (see `play_media_nonblocking`).
enum PlayKick {
    /// Completed within the deadline — playback confirmed.
    Done,
    /// Completed within the deadline with an error — report it to the user.
    Failed(String),
    /// Still connecting past the deadline — left running in the background;
    /// answer the user optimistically.
    Backgrounded,
}

/// Normalize a player/room name for fuzzy matching: lowercase, alphanumeric
/// only — drops spaces, hyphens, and underscores so "pixel 3xl", "pixel-3xl",
/// and "pixel_3xl" all compare equal. Without this, the natural spoken form
/// ("pixel 3xl") never matches the entity's friendly name ("pixel-3xl").
fn norm(s: &str) -> String {
    s.chars()
        .filter(|c| c.is_alphanumeric())
        .flat_map(|c| c.to_lowercase())
        .collect()
}

#[derive(Deserialize)]
struct MusicArgs {
    action: String,
    #[serde(default)]
    query: Option<String>,
    #[serde(default)]
    player: Option<String>,
    #[serde(default)]
    volume: Option<f64>,
    #[serde(default)]
    direction: Option<String>,
    #[serde(default)]
    enqueue: Option<String>,
    /// For action=play: "favorites" (default surprise), "discover" (random
    /// library minus favorites), or "radio" (endless similar-tracks station).
    #[serde(default)]
    mode: Option<String>,
    /// For action=join: the player/room whose group to join (the leader).
    #[serde(default, rename = "with")]
    with_player: Option<String>,
}

pub struct MusicTool {
    client: reqwest::Client,
    ha_url: String,
    ha_token: String,
    config_entry_id: Option<String>,
    default_player: Option<String>,
    /// Normalized room word → media_player entity (from `[tools.music_rooms]`).
    rooms: std::collections::HashMap<String, String>,
    memory: Arc<Memory>,
    device_registry: Arc<DeviceRegistry>,
    /// Radio-host state, toggled by the `dj` action. `None` when `[tools.dj]` is
    /// disabled → the action reports that and does nothing.
    dj_state: Option<Arc<crate::dj::DjState>>,
}

impl MusicTool {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        ha_url: &str,
        ha_token: &str,
        config_entry_id: Option<&str>,
        default_player: Option<&str>,
        rooms: Option<&std::collections::HashMap<String, String>>,
        memory: Arc<Memory>,
        device_registry: Arc<DeviceRegistry>,
        dj_state: Option<Arc<crate::dj::DjState>>,
    ) -> Self {
        // Pre-normalize room keys once so lookups are separator-insensitive.
        let rooms = rooms
            .map(|m| {
                m.iter()
                    .map(|(k, v)| (norm(k), v.clone()))
                    .collect::<std::collections::HashMap<_, _>>()
            })
            .unwrap_or_default();
        Self {
            client: reqwest::Client::builder()
                .timeout(std::time::Duration::from_secs(15))
                .build()
                .expect("Failed to build HTTP client"),
            ha_url: ha_url.trim_end_matches('/').to_string(),
            ha_token: ha_token.to_string(),
            config_entry_id: config_entry_id.map(String::from),
            default_player: default_player.map(String::from),
            rooms,
            memory,
            device_registry,
            dj_state,
        }
    }

    /// POST a HA service call. `return_response` appends `?return_response` and
    /// returns the parsed body (which carries `service_response`); otherwise
    /// returns the changed-states array. Errors surface as `Err` so the caller
    /// can convert them to LLM-readable text.
    async fn service(
        &self,
        domain: &str,
        service: &str,
        body: Value,
        return_response: bool,
    ) -> Result<Value> {
        let mut url = format!("{}/api/services/{domain}/{service}", self.ha_url);
        if return_response {
            url.push_str("?return_response");
        }
        let resp = self
            .client
            .post(&url)
            .header("Authorization", format!("Bearer {}", self.ha_token))
            .header("Content-Type", "application/json")
            .json(&body)
            .send()
            .await
            .context("Failed to reach Home Assistant")?;
        let status = resp.status();
        let v: Value = resp.json().await.unwrap_or(Value::Null);
        if !status.is_success() {
            anyhow::bail!("HA {domain}.{service} failed (HTTP {status})");
        }
        Ok(v)
    }

    /// Fire `music_assistant.play_media` WITHOUT letting a slow target block the
    /// spoken reply. Measured 2026-06-01: the same call returns in ~0.2s to a
    /// normal MA player but ~7s to an idle ESPHome/cast device (`pixel_6a`),
    /// which is pure stream/connection cold-start — nothing the tool can batch
    /// away. So we spawn the POST and race it against a short deadline: if it
    /// finishes fast we surface the real result; if it's still connecting we
    /// leave it running and tell the caller it was backgrounded, so we answer
    /// the user now and the music fades in a moment later. Trade: a genuine
    /// playback failure on a slow device won't be reported in-turn.
    async fn play_media_nonblocking(&self, body: Value) -> PlayKick {
        let client = self.client.clone();
        let url = format!("{}/api/services/music_assistant/play_media", self.ha_url);
        let token = self.ha_token.clone();
        let handle = tokio::spawn(async move {
            let resp = client
                .post(&url)
                .header("Authorization", format!("Bearer {token}"))
                .header("Content-Type", "application/json")
                .json(&body)
                .send()
                .await
                .context("Failed to reach Home Assistant")?;
            let status = resp.status();
            if !status.is_success() {
                anyhow::bail!("HA music_assistant.play_media failed (HTTP {status})");
            }
            Ok::<(), anyhow::Error>(())
        });
        // Real MA players return in ~0.2s; the slow device path is ~7s. 600ms
        // is ~2.6x the fast-player latency (plenty of margin to surface the real
        // result) while bailing to the optimistic ack 0.9s sooner than the old
        // 1.5s cap on a cold device. Measured 2026-06-02: the race cap was the
        // dominant chunk of the music tool's exec time.
        match tokio::time::timeout(std::time::Duration::from_millis(600), handle).await {
            Ok(Ok(Ok(()))) => PlayKick::Done,
            Ok(Ok(Err(e))) => PlayKick::Failed(e.to_string()),
            // Task panicked — treat as kicked; the user still gets an ack.
            Ok(Err(_join)) => PlayKick::Done,
            // Deadline hit: the spawned POST keeps running in the background.
            Err(_elapsed) => PlayKick::Backgrounded,
        }
    }

    /// Best-effort fire-and-forget HA service call — spawn and don't await, for
    /// non-critical follow-ups (e.g. `shuffle_set`) that shouldn't add a
    /// round-trip to the user's turn.
    fn service_detached(&self, domain: &'static str, service: &'static str, body: Value) {
        let client = self.client.clone();
        let url = format!("{}/api/services/{domain}/{service}", self.ha_url);
        let token = self.ha_token.clone();
        tokio::spawn(async move {
            let _ = client
                .post(&url)
                .header("Authorization", format!("Bearer {token}"))
                .header("Content-Type", "application/json")
                .json(&body)
                .send()
                .await;
        });
    }

    /// Look up a normalized name against the configured room map. Matches when
    /// the name equals or contains a room key ("thebar" → key "bar"), so "the
    /// bar"/"on the bar"/"bar" all resolve. Longest key wins to avoid a short
    /// key matching inside a longer word.
    fn room_lookup(&self, normalized: &str) -> Option<String> {
        if normalized.is_empty() {
            return None;
        }
        if let Some(v) = self.rooms.get(normalized) {
            return Some(v.clone());
        }
        self.rooms
            .iter()
            .filter(|(k, _)| !k.is_empty() && normalized.contains(k.as_str()))
            .max_by_key(|(k, _)| k.len())
            .map(|(_, v)| v.clone())
    }

    /// Resolve a room/area word to a player via HA areas (source of truth the owner
    /// curates in HA). One `/api/template` call maps every MA entity → its area
    /// name; we match the word against area names (separator-insensitive,
    /// longest wins) and pick a player in that area — preferring a speaker over
    /// a TV/display. Returns None if no area matches. The config room map is
    /// checked before this, so curated per-room defaults win over the heuristic.
    async fn resolve_area(&self, normalized: &str, players: &[(String, String, String)]) -> Option<String> {
        if normalized.is_empty() {
            return None;
        }
        let tmpl = "{% for p in integration_entities('music_assistant') %}{% if p.startswith('media_player.') %}{{ p }}|{{ area_name(p) }}\n{% endif %}{% endfor %}";
        let resp = self
            .client
            .post(format!("{}/api/template", self.ha_url))
            .header("Authorization", format!("Bearer {}", self.ha_token))
            .header("Content-Type", "application/json")
            .json(&json!({ "template": tmpl }))
            .send()
            .await
            .ok()?;
        if !resp.status().is_success() {
            return None;
        }
        let text = resp.text().await.ok()?;
        // (entity, area) pairs, skipping entities with no area.
        let pairs: Vec<(&str, &str)> = text
            .lines()
            .filter_map(|l| {
                let (e, a) = l.split_once('|')?;
                let a = a.trim();
                if a.is_empty() || a == "None" {
                    return None;
                }
                Some((e.trim(), a))
            })
            .collect();
        // Best-matching area: equal, or one contains the other; longest wins.
        let best = pairs
            .iter()
            .map(|(_, a)| *a)
            .filter(|a| {
                let na = norm(a);
                !na.is_empty()
                    && (na == normalized || normalized.contains(&na) || na.contains(normalized))
            })
            .max_by_key(|a| norm(a).len())?;
        // Players in that area that are actually MA-playable right now.
        let in_area: Vec<&str> = pairs
            .iter()
            .filter(|(_, a)| *a == best)
            .map(|(e, _)| *e)
            .filter(|e| players.iter().any(|(pe, _, _)| pe == e))
            .collect();
        // Prefer a speaker over a TV/display.
        in_area
            .iter()
            .find(|e| {
                let le = e.to_lowercase();
                !le.contains("tv") && !le.contains("display") && !le.contains("television")
            })
            .or_else(|| in_area.first())
            .map(|s| s.to_string())
    }

    async fn states(&self) -> Result<Vec<Value>> {
        let resp = self
            .client
            .get(format!("{}/api/states", self.ha_url))
            .header("Authorization", format!("Bearer {}", self.ha_token))
            .send()
            .await
            .context("Failed to reach Home Assistant")?;
        Ok(resp.json::<Vec<Value>>().await.unwrap_or_default())
    }

    /// Live Music Assistant players: (entity_id, friendly_name, state). Only
    /// entities carrying the `mass_player_type` attribute — i.e. the MA-managed
    /// players, not raw cast/DLNA duplicates.
    async fn ma_players(&self) -> Result<Vec<(String, String, String)>> {
        let states = self.states().await?;
        Ok(states
            .iter()
            .filter_map(|s| {
                let eid = s.get("entity_id")?.as_str()?;
                if !eid.starts_with("media_player.") {
                    return None;
                }
                let attrs = s.get("attributes")?;
                attrs.get("mass_player_type")?; // MA players only
                let friendly = attrs
                    .get("friendly_name")
                    .and_then(|v| v.as_str())
                    .unwrap_or(eid);
                let state = s.get("state").and_then(|v| v.as_str()).unwrap_or("");
                Some((eid.to_string(), friendly.to_string(), state.to_string()))
            })
            .collect())
    }

    /// Resolve the target player. Order: explicit entity id → explicit
    /// name/room match → originating room (DeviceRegistry then friendly-name) →
    /// configured default → currently playing. `Err` carries a slug the caller
    /// turns into a friendly "which player?" reply.
    async fn resolve_player(&self, arg: Option<&str>, ctx: &ToolContext) -> Result<String> {
        let players = self.ma_players().await?;
        if players.is_empty() {
            anyhow::bail!("no_players");
        }

        // Explicit raw entity id.
        if let Some(p) = arg {
            if p.starts_with("media_player.") && players.iter().any(|(e, _, _)| e == p) {
                return Ok(p.to_string());
            }
        }

        // Explicit name → room map first, then separator-insensitive match
        // against friendly name OR entity id. "pixel 3xl" matches "pixel-3xl";
        // "the bar" matches the [tools.music_rooms] entry for bar.
        if let Some(p) = arg {
            let n = norm(p);
            if !n.is_empty() {
                // 1) curated per-room default, 2) HA area, 3) fuzzy name/entity.
                if let Some(entity) = self.room_lookup(&n) {
                    return Ok(entity);
                }
                if let Some(entity) = self.resolve_area(&n, &players).await {
                    return Ok(entity);
                }
                if let Some((e, _, _)) = players
                    .iter()
                    .find(|(e, f, _)| norm(f).contains(&n) || norm(e).contains(&n))
                {
                    return Ok(e.clone());
                }
            }
            // Named a player we can't find — don't silently fall back to some
            // other player; surface it so the caller can list options.
            anyhow::bail!("no_match");
        }

        // No explicit target: prefer the originating room.
        if let Some(room) = ctx.room.as_deref() {
            let rn = norm(room);
            // Configured room map wins, then HA area.
            if let Some(entity) = self.room_lookup(&rn) {
                return Ok(entity);
            }
            if let Some(entity) = self.resolve_area(&rn, &players).await {
                return Ok(entity);
            }
            // DeviceRegistry: a device in this room with a real entity.
            for d in self.device_registry.in_room(room) {
                if let Some(mp) = &d.media_player {
                    if mp.starts_with("media_player.")
                        && players.iter().any(|(e, _, _)| e == mp)
                    {
                        return Ok(mp.clone());
                    }
                }
            }
            // Else separator-insensitive match of the room slug against names.
            if !rn.is_empty() {
                if let Some((e, _, _)) = players
                    .iter()
                    .find(|(e, f, _)| norm(f).contains(&rn) || norm(e).contains(&rn))
                {
                    return Ok(e.clone());
                }
            }
        }

        // Configured default (entity only).
        if let Some(dp) = &self.default_player {
            if dp.starts_with("media_player.") && players.iter().any(|(e, _, _)| e == dp) {
                return Ok(dp.clone());
            }
        }

        // Fall back to whatever is currently playing.
        if let Some((e, _, _)) = players.iter().find(|(_, _, st)| st == "playing") {
            return Ok(e.clone());
        }

        anyhow::bail!("no_target")
    }

    /// The per-player "Favorite current song" button entity, matched by
    /// friendly name ("<player> Favorite current song"). String-munging the
    /// slug is unreliable for suffixed players, so we match the label.
    async fn favorite_button(&self, player_entity: &str) -> Result<Option<String>> {
        let states = self.states().await?;
        let player_friendly = states
            .iter()
            .find(|s| s.get("entity_id").and_then(|v| v.as_str()) == Some(player_entity))
            .and_then(|s| s.get("attributes")?.get("friendly_name")?.as_str())
            .map(|f| format!("{f} Favorite current song"));
        let Some(target) = player_friendly else {
            return Ok(None);
        };
        Ok(states.iter().find_map(|s| {
            let eid = s.get("entity_id")?.as_str()?;
            if !eid.starts_with("button.") {
                return None;
            }
            let fname = s.get("attributes")?.get("friendly_name")?.as_str()?;
            (fname == target).then(|| eid.to_string())
        }))
    }

    /// Full human-readable status for a player: play state, current track,
    /// volume %, and mute — all from state attributes. Answers both "what's
    /// playing?" and "what's its volume?" in one line so the agent doesn't fall
    /// back to home_query to inspect the player.
    async fn status_line(&self, player_entity: &str) -> Result<String> {
        let states = self.states().await?;
        let Some(s) = states
            .iter()
            .find(|s| s.get("entity_id").and_then(|v| v.as_str()) == Some(player_entity))
        else {
            return Ok(format!("{player_entity} is unavailable."));
        };
        let attrs = s.get("attributes");
        let name = attrs
            .and_then(|a| a.get("friendly_name"))
            .and_then(|v| v.as_str())
            .unwrap_or(player_entity);
        let state = s.get("state").and_then(|v| v.as_str()).unwrap_or("unknown");
        let vol = attrs
            .and_then(|a| a.get("volume_level"))
            .and_then(|v| v.as_f64());
        let muted = attrs
            .and_then(|a| a.get("is_volume_muted"))
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let title = attrs.and_then(|a| a.get("media_title")).and_then(|v| v.as_str());
        let artist = attrs
            .and_then(|a| a.get("media_artist"))
            .and_then(|v| v.as_str())
            .unwrap_or("");

        let track = match title {
            Some(t) if !artist.is_empty() => format!("\"{t}\" by {artist}"),
            Some(t) => format!("\"{t}\""),
            None => String::new(),
        };
        let body = match state {
            "playing" if !track.is_empty() => format!("playing {track}"),
            "paused" if !track.is_empty() => format!("paused on {track}"),
            "playing" | "paused" => state.to_string(),
            "off" => "off".to_string(),
            _ => "idle (nothing playing)".to_string(),
        };
        let vol_str = match (vol, muted) {
            (Some(v), true) => format!("volume {}% (muted)", (v * 100.0).round() as i64),
            (Some(v), false) => format!("volume {}%", (v * 100.0).round() as i64),
            (None, true) => "muted".to_string(),
            (None, false) => "volume unavailable".to_string(),
        };
        Ok(format!("{name}: {body}; {vol_str}."))
    }

    /// How many players are in this player's sync group (1 or 0 = ungrouped).
    async fn group_size(&self, entity: &str) -> usize {
        self.states()
            .await
            .ok()
            .and_then(|st| {
                st.iter()
                    .find(|s| s.get("entity_id").and_then(|v| v.as_str()) == Some(entity))
                    .and_then(|s| {
                        s.get("attributes")?
                            .get("group_members")?
                            .as_array()
                            .map(|a| a.len())
                    })
            })
            .unwrap_or(0)
    }

    /// If the player is in a sync group (>1 member), unjoin it AND wait until
    /// the group has actually released it before returning — so a following
    /// pause/stop hits a SOLO player. Without the wait, the unjoin hasn't
    /// propagated and the pause cascades, stopping the whole synced group.
    async fn detach_if_grouped(&self, entity: &str) {
        if self.group_size(entity).await <= 1 {
            return;
        }
        let _ = self
            .service("media_player", "unjoin", json!({"entity_id": entity}), false)
            .await;
        // Poll up to ~1.6s for the unjoin to take effect.
        for _ in 0..8 {
            tokio::time::sleep(std::time::Duration::from_millis(200)).await;
            if self.group_size(entity).await <= 1 {
                break;
            }
        }
    }

    /// Whether the player is currently paused — so a bare "play" resumes
    /// instead of starting a fresh queue.
    async fn is_paused(&self, player_entity: &str) -> bool {
        self.states()
            .await
            .ok()
            .and_then(|states| {
                states
                    .iter()
                    .find(|s| s.get("entity_id").and_then(|v| v.as_str()) == Some(player_entity))
                    .and_then(|s| s.get("state").and_then(|v| v.as_str()).map(|s| s.to_string()))
            })
            .map(|st| st == "paused")
            .unwrap_or(false)
    }

    async fn is_playing(&self, player_entity: &str) -> bool {
        self.states()
            .await
            .ok()
            .and_then(|states| {
                states
                    .iter()
                    .find(|s| s.get("entity_id").and_then(|v| v.as_str()) == Some(player_entity))
                    .and_then(|s| s.get("state").and_then(|v| v.as_str()).map(|s| s.to_string()))
            })
            .map(|st| st == "playing")
            .unwrap_or(false)
    }

    /// Current track on a player as (title, artist) read from state attributes.
    async fn now_playing(&self, player_entity: &str) -> Result<Option<(String, String)>> {
        let states = self.states().await?;
        Ok(states
            .iter()
            .find(|s| s.get("entity_id").and_then(|v| v.as_str()) == Some(player_entity))
            .and_then(|s| {
                let a = s.get("attributes")?;
                let title = a.get("media_title").and_then(|v| v.as_str())?;
                let artist = a
                    .get("media_artist")
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                Some((title.to_string(), artist.to_string()))
            }))
    }

    /// Pull track candidates from the library as (uri, "artist - title").
    async fn library_tracks(
        &self,
        favorite: bool,
        random: bool,
        limit: usize,
    ) -> Result<Vec<(String, String)>> {
        let Some(ce) = &self.config_entry_id else {
            anyhow::bail!("no_config_entry");
        };
        let mut data = json!({
            "config_entry_id": ce,
            "media_type": "track",
            "limit": limit,
        });
        if favorite {
            data["favorite"] = json!(true);
        }
        if random {
            data["order_by"] = json!("random");
        }
        let v = self
            .service("music_assistant", "get_library", data, true)
            .await?;
        let items = v
            .pointer("/service_response/items")
            .and_then(|x| x.as_array())
            .cloned()
            .unwrap_or_default();
        Ok(items
            .iter()
            .filter_map(|t| {
                let uri = t.get("uri")?.as_str()?.to_string();
                let name = t.get("name").and_then(|v| v.as_str()).unwrap_or("");
                let artist = t
                    .get("artists")
                    .and_then(|a| a.as_array())
                    .and_then(|a| a.first())
                    .and_then(|a| a.get("name"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                Some((uri, format!("{artist} - {name}")))
            })
            .collect())
    }

    /// Best-effort dislike filter: pull the user's personal music preferences
    /// and drop any candidate whose label appears in a "dislike" memory.
    async fn disliked_labels(&self, sender: &str) -> Vec<String> {
        let recs = self
            .memory
            .lookup("disliked song music does not like", Some(sender), 20)
            .await
            .unwrap_or_default();
        recs.into_iter()
            .map(|r| r.content.to_lowercase())
            .filter(|c| c.contains("dislike") || c.contains("not like") || c.contains("hate"))
            .collect()
    }

    /// Assemble a "play some music" queue: favorites first, random fill, minus
    /// learned dislikes. Returns the URIs to enqueue and a short human label.
    async fn surprise_queue(&self, sender: &str) -> Result<(Vec<String>, String)> {
        // Lean on favorites but ALWAYS blend in random library tracks for
        // variety. The old `if favorites < 25` gate meant that once you had a
        // real favorites list, every "play some music" cycled only those
        // favorites and never touched the wider library. order_by=random so
        // each call (and each room) gets a different opener and ordering.
        let (favorites, random) = tokio::join!(
            self.library_tracks(true, true, 50),
            self.library_tracks(false, true, 50),
        );
        let favorites = favorites.unwrap_or_default();
        let random = random.unwrap_or_default();
        // Blend favorites + random, de-duplicated by URI (a favorite can also
        // surface in the random draw). The player shuffles the queue downstream,
        // so the concatenation order doesn't matter.
        let mut seen = std::collections::HashSet::new();
        let mut pool: Vec<(String, String)> = Vec::with_capacity(favorites.len() + random.len());
        for item in favorites.iter().cloned().chain(random.iter().cloned()) {
            if seen.insert(item.0.clone()) {
                pool.push(item);
            }
        }
        if pool.is_empty() {
            anyhow::bail!("empty_library");
        }
        let dislikes = self.disliked_labels(sender).await;
        let kept: Vec<String> = pool
            .into_iter()
            .filter(|(_, label)| {
                let l = label.to_lowercase();
                !dislikes.iter().any(|d| {
                    // crude title containment either direction
                    let title = l.split(" - ").last().unwrap_or(&l);
                    !title.is_empty() && d.contains(title)
                })
            })
            .map(|(uri, _)| uri)
            .collect();
        if kept.is_empty() {
            anyhow::bail!("empty_after_filter");
        }
        let source = match (favorites.is_empty(), random.is_empty()) {
            (false, false) => "your favorites and the wider library",
            (true, false) => "your library",
            (false, true) => "your favorites",
            (true, true) => "your library",
        };
        Ok((kept, source.to_string()))
    }

    /// Discovery queue: random library tracks EXCLUDING favorites (and
    /// dislikes). The inverse of `surprise_queue` — for "surprise me" /
    /// "play something I don't usually play".
    async fn discovery_queue(&self, sender: &str) -> Result<(Vec<String>, String)> {
        // Build the favorites exclusion set (URIs). order_by doesn't matter
        // here — we just need the full set of URIs to subtract.
        let fav_uris: std::collections::HashSet<String> = self
            .library_tracks(true, false, 500)
            .await
            .unwrap_or_default()
            .into_iter()
            .map(|(uri, _)| uri)
            .collect();
        // Random pool from the whole library.
        let pool = self.library_tracks(false, true, 100).await?;
        if pool.is_empty() {
            anyhow::bail!("empty_library");
        }
        let dislikes = self.disliked_labels(sender).await;
        let kept: Vec<String> = pool
            .into_iter()
            .filter(|(uri, _)| !fav_uris.contains(uri))
            .filter(|(_, label)| {
                let l = label.to_lowercase();
                !dislikes.iter().any(|d| {
                    let title = l.split(" - ").last().unwrap_or(&l);
                    !title.is_empty() && d.contains(title)
                })
            })
            .map(|(uri, _)| uri)
            .collect();
        if kept.is_empty() {
            // Library may be all-favorites (or tiny) — fall back to plain random.
            let random: Vec<String> = self
                .library_tracks(false, true, 50)
                .await
                .unwrap_or_default()
                .into_iter()
                .map(|(uri, _)| uri)
                .collect();
            if random.is_empty() {
                anyhow::bail!("empty_after_filter");
            }
            return Ok((random, "your library".to_string()));
        }
        Ok((kept, "deep cuts (skipping your favorites)".to_string()))
    }

    /// Find the best-matching playlist for a genre / mood / era / activity term
    /// via MA search. This library is YouTube-Music-backed with no genre or
    /// year metadata on tracks, so genres live in curated playlists ("90s Hits
    /// Playlist", "Best of Classic Rock", …) — searching playlists is the
    /// reliable way in. Returns (uri, name) of the top hit, or None.
    async fn genre_playlist(&self, term: &str) -> Result<Option<(String, String)>> {
        let Some(ce) = &self.config_entry_id else {
            anyhow::bail!("no_config_entry");
        };
        let v = self
            .service(
                "music_assistant",
                "search",
                json!({
                    "config_entry_id": ce,
                    "name": term,
                    "media_type": ["playlist"],
                    "limit": 5,
                }),
                true,
            )
            .await?;
        let pls = v
            .pointer("/service_response/playlists")
            .and_then(|x| x.as_array())
            .cloned()
            .unwrap_or_default();
        Ok(pls.iter().find_map(|p| {
            let uri = p.get("uri")?.as_str()?.to_string();
            let name = p
                .get("name")
                .and_then(|v| v.as_str())
                .unwrap_or("playlist")
                .to_string();
            Some((uri, name))
        }))
    }
}

/// Strip filler from a genre/mood/era query to recover the search term.
/// "some jazz" -> "jazz"; "90s music" -> "90s"; "classic rock playlist" ->
/// "classic rock"; "something chill" -> "chill".
fn genre_term(original: &str) -> String {
    const DROP: &[&str] = &[
        "play", "some", "the", "a", "an", "music", "playlist", "please",
        "just", "me", "of", "songs", "song", "tunes", "stuff", "put", "on",
        "something", "anything", "genre", "kind", "type", "more", "up",
    ];
    original
        .split_whitespace()
        .filter(|w| {
            let lw = w
                .trim_matches(|c: char| !c.is_alphanumeric())
                .to_lowercase();
            !lw.is_empty() && !DROP.contains(&lw.as_str())
        })
        .collect::<Vec<_>>()
        .join(" ")
        .trim()
        .to_string()
}

/// True if the query names a decade ("90s", "2000s", "1990s") — a high-confidence
/// genre/era signal we can detect without an open-vocabulary genre list.
fn looks_like_decade(q: &str) -> bool {
    q.split_whitespace().any(|w| {
        let lw = w.trim_matches(|c: char| !c.is_alphanumeric()).to_lowercase();
        lw.len() >= 3
            && lw.ends_with('s')
            && lw[..lw.len() - 1].chars().all(|c| c.is_ascii_digit())
    })
}

/// Strip radio-trigger fluff from a query to recover the seed subject.
/// "more like Royals" -> "Royals"; "play music like this" -> "" (use current).
fn radio_seed(original: &str) -> String {
    const DROP: &[&str] = &[
        "play", "more", "like", "this", "music", "some", "similar", "to",
        "radio", "station", "a", "an", "the", "new", "please", "of", "just",
        "songs", "song", "based", "on", "something", "stuff", "tunes",
    ];
    original
        .split_whitespace()
        .filter(|w| {
            let lw = w
                .trim_matches(|c: char| !c.is_alphanumeric())
                .to_lowercase();
            !lw.is_empty() && !DROP.contains(&lw.as_str())
        })
        .collect::<Vec<_>>()
        .join(" ")
        .trim()
        .to_string()
}

#[async_trait]
impl Tool for MusicTool {
    fn name(&self) -> &str {
        "music"
    }

    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            tool_type: "function".to_string(),
            function: FunctionDefinition {
                name: "music".to_string(),
                description: "Play and control music/audio via Music Assistant. \
USE THIS — not home_action — for ANYTHING involving playing, queuing, pausing, skipping, \
favoriting, or changing the volume of music or audio. \
\n\nactions: \
'play' (with `query` = a song/artist/album/playlist name; OR omit query / query='something'/'random' \
for 'play some music' = favorites then random, minus disliked tracks. Set `mode`='discover' for \
\"surprise me / something I don't usually play\" = random library EXCLUDING favorites; set \
`mode`='radio' for \"play music like this / more like X / X radio\" = an endless station of \
similar tracks seeded from `query` (or the current song if no query); set `mode`='genre' for a \
GENRE, MOOD, ERA or ACTIVITY (\"play some jazz\", \"90s music\", \"something chill\", \"workout \
music\") with `query`=that term = plays a matching playlist), \
'pause', 'resume', 'stop', 'next', 'previous' (these act on ONE player — pausing a grouped \
speaker detaches it so the rest keep playing; to pause/stop EVERY playing speaker at once set \
`player` to 'all' or 'everything'), \
'volume' (set with `volume` 0.0–1.0, or nudge with `direction` up/down; `direction` mute/unmute also work), \
'shuffle' (on; `direction`='off' to disable), \
'favorite' (\"I like this\" / \"add to favorites\" → favorites the current song), \
'dislike' (\"I don't like this\" → skips it AND remembers to avoid it in future), \
'transfer' (move the current music to another player — \"move it to the kitchen\"), \
'join' (group two players for SYNCED playback — \"join the bar to the gym\" makes the bar play \
the gym's audio in sync; set `player`=the one joining, `with`=the group/leader, usually what's \
already playing), \
'unjoin' (remove `player` from its group — \"ungroup the bar\"), \
'status' (reports what's playing AND the current volume level + mute — use it for \
\"what's playing?\" and \"what's the volume?\"), \
'dj' (turn this player into a radio station — I become the on-air DJ and introduce each song as \
it plays. Use it for ANY of: \"be a/the radio host\", \"radio host mode\", \"DJ the music\", \
\"be the DJ\", \"host the music\", \"announce the songs\", and in Spanish \"ponte de locutor\", \
\"sé el locutor\", \"haz de animador de radio\", \"sé el animador\", \"modo locutor\", \"narra \
las canciones\", \"presenta la música\". Set `direction`='off' to stop (\"stop being the radio \
host\", \"deja de ser locutor\", \"quita el modo locutor\")). \
\n\n`player` is optional and accepts a ROOM/location word ('bar', 'kitchen', 'basement', \
'office', 'bedroom', 'gym', 'garage', 'movies'), a player name ('pixel 3xl', 'zeus desk'), or a \
raw media_player.* id. Prefer the room word when the user names a place. If omitted, the \
speaker's own room is used, else whatever is currently playing. `enqueue` (play|add|next) \
controls whether a play replaces the queue or adds to it — default replaces and plays now."
                    .to_string(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": ["play","pause","resume","stop","next","previous","volume","shuffle","favorite","dislike","transfer","join","unjoin","status"],
                            "description": "What to do."
                        },
                        "query": { "type": "string", "description": "For action=play: the song/artist/album/playlist to play, or the seed for mode=radio. Omit (or 'something'/'random') for 'play some music'." },
                        "mode": { "type": "string", "enum": ["favorites","discover","radio","genre"], "description": "For action=play: 'favorites' (default surprise = favorites+random), 'discover' (random library EXCLUDING favorites — \"surprise me / stuff I don't usually play\"), 'radio' (endless similar-tracks station seeded from query or the current song), or 'genre' (a genre/mood/era/activity in `query` — \"jazz\", \"90s\", \"chill\", \"workout\" — plays a matching playlist)." },
                        "player": { "type": "string", "description": "Target room or player name, or a media_player.* entity id. For join: the player that JOINS the group. For pause/stop, set to 'all' or 'everything' to act on every playing speaker. Defaults to the speaker's room." },
                        "with": { "type": "string", "description": "For action=join: the player/room whose group to join (the leader — usually what's already playing). E.g. \"join the bar to the gym\" -> player=bar, with=gym." },
                        "volume": { "type": "number", "description": "For action=volume: absolute level 0.0–1.0." },
                        "direction": { "type": "string", "description": "For action=volume: 'up'/'down'/'mute'/'unmute'. For action=shuffle: 'off' to disable." },
                        "enqueue": { "type": "string", "enum": ["play","add","next"], "description": "For action=play: replace the queue (default) or add/next." }
                    },
                    "required": ["action"]
                }),
            },
        }
    }

    async fn execute(&self, arguments: &str, ctx: &ToolContext) -> Result<String> {
        let args: MusicArgs =
            serde_json::from_str(arguments).context("Failed to parse music arguments")?;
        let action = args.action.to_lowercase();
        debug!("music action={action} query={:?} player={:?}", args.query, args.player);

        // "pause/stop everything" — act on ALL currently-playing players at
        // once, no single target. Triggered by player = all/everything/etc.
        if matches!(action.as_str(), "pause" | "stop") {
            let all_scope = args.player.as_deref().map_or(false, |p| {
                matches!(
                    norm(p).as_str(),
                    "all" | "everything" | "everywhere" | "everyone" | "allplayers"
                        | "allspeakers" | "everyspeaker" | "house" | "thehouse"
                        | "music" | "themusic"
                )
            });
            if all_scope {
                let playing: Vec<String> = self
                    .ma_players()
                    .await
                    .unwrap_or_default()
                    .into_iter()
                    .filter(|(_, _, st)| st == "playing")
                    .map(|(e, _, _)| e)
                    .collect();
                if playing.is_empty() {
                    return Ok("Nothing is playing.".into());
                }
                let svc = if action == "pause" { "media_pause" } else { "media_stop" };
                for e in &playing {
                    let _ = self.service("media_player", svc, json!({"entity_id": e}), false).await;
                }
                let verb = if action == "pause" { "Paused" } else { "Stopped" };
                return Ok(format!("{verb} everything ({} player(s)).", playing.len()));
            }
        }

        // Resolve the target player for every action (all act on a player).
        let t_resolve = Instant::now();
        let target = match self.resolve_player(args.player.as_deref(), ctx).await {
            Ok(t) => t,
            Err(e) => {
                // List players in the reply so the LLM can pick the right one
                // in ONE step instead of shelling out to discover entity ids.
                let names: Vec<String> = self
                    .ma_players()
                    .await
                    .unwrap_or_default()
                    .into_iter()
                    .map(|(_, f, _)| f)
                    .collect();
                let list = if names.is_empty() {
                    String::new()
                } else {
                    format!(" Available players: {}.", names.join(", "))
                };
                let room_hint = if self.rooms.is_empty() {
                    String::new()
                } else {
                    let mut rooms: Vec<&String> = self.rooms.keys().collect();
                    rooms.sort();
                    format!(
                        " Room words you can use: {}.",
                        rooms.iter().map(|s| s.as_str()).collect::<Vec<_>>().join(", ")
                    )
                };
                return Ok(match e.to_string().as_str() {
                    "no_players" => "No Music Assistant players are available right now.".into(),
                    "no_match" => format!(
                        "I couldn't find a player matching \"{}\".{room_hint}{list}",
                        args.player.as_deref().unwrap_or("")
                    ),
                    _ => format!("I'm not sure which player to use — name one.{room_hint}{list}"),
                });
            }
        };
        info!("⏱ music resolve_player: {:?} -> {target}", t_resolve.elapsed());

        match action.as_str() {
            // Radio-host mode: turn this player into a DJ'd station. A worker
            // then intros each new song (ducked, language-matched). `direction`
            // off/stop turns it back into plain playback.
            "dj" | "radio_host" | "radiohost" | "radio host" => {
                let Some(dj) = &self.dj_state else {
                    return Ok("Radio-host mode isn't enabled in my configuration.".into());
                };
                let off = matches!(
                    args.direction.as_deref().map(|d| d.to_lowercase()).as_deref(),
                    Some("off") | Some("stop") | Some("disable") | Some("end")
                );
                if off {
                    dj.disable(&target).await;
                    info!("Radio-host mode disabled for {target}");
                    return Ok(
                        "Radio-host mode off — back to just playing the music.".into()
                    );
                }
                dj.enable(&target).await;
                info!("Radio-host mode enabled for {target}");
                return Ok(
                    "Radio-host mode on — I'll introduce each song as it comes up. \
Say \"stop being the radio host\" to switch it off.".into()
                );
            }
            "play" => {
                let enqueue = args.enqueue.as_deref().unwrap_or("replace");
                let q_orig = args
                    .query
                    .as_deref()
                    .map(|s| s.trim().to_string())
                    .unwrap_or_default();
                let q = q_orig.to_lowercase();
                let bare_play = q.is_empty();
                let mode = args.mode.as_deref().map(|m| m.to_lowercase());

                // --- Radio-host ("DJ") requested via `mode` ---
                // The LLM commonly emits {"action":"play","mode":"dj"} for
                // "enable the dj" / "play music and be the dj" instead of the
                // canonical action:"dj" (which the deterministic bot.rs toggle and
                // "be the dj" phrasing hit). Honor it here: arm DJ state, and only
                // start a fresh surprise play if nothing's already going — so
                // "enable the dj" over current music doesn't restart the song.
                if matches!(
                    mode.as_deref(),
                    Some("dj")
                        | Some("radio_host")
                        | Some("radiohost")
                        | Some("radio host")
                        | Some("radio-host")
                ) {
                    let Some(dj) = &self.dj_state else {
                        return Ok("Radio-host mode isn't enabled in my configuration.".into());
                    };
                    dj.enable(&target).await;
                    info!("Radio-host mode enabled for {target} (via play mode=dj)");
                    if self.is_playing(&target).await {
                        return Ok("Radio-host mode on — I'll introduce the music that's already \
playing. Say \"stop being the radio host\" to switch it off."
                            .into());
                    }
                    // Nothing playing yet — fall through to a normal surprise play
                    // below, now with DJ mode armed.
                }

                // --- Radio mode: endless similar-tracks station from a seed ---
                // "radio"/"station" matched as whole words (so "Radiohead" /
                // "play Radio Ga Ga" don't trip it); phrases caught explicitly.
                let has_radio_word = q.split_whitespace().any(|w| {
                    let lw = w.trim_matches(|c: char| !c.is_alphanumeric());
                    lw == "radio" || lw == "station"
                });
                let want_radio = mode.as_deref() == Some("radio")
                    || has_radio_word
                    || q.contains("like this")
                    || q.contains("more like")
                    || q.contains("similar to")
                    || q.contains("sounds like");
                if want_radio {
                    let seed = {
                        let s = radio_seed(&q_orig);
                        if !s.is_empty() {
                            s
                        } else {
                            // No explicit subject — seed off what's playing.
                            match self.now_playing(&target).await? {
                                Some((title, artist)) if !title.is_empty() => {
                                    if artist.is_empty() {
                                        title
                                    } else {
                                        format!("{title} {artist}")
                                    }
                                }
                                _ => {
                                    return Ok(format!(
                                        "Nothing's playing on {target} to base a station on — name an artist or song, e.g. \"play Daft Punk radio\"."
                                    ));
                                }
                            }
                        }
                    };
                    if let PlayKick::Failed(e) = self
                        .play_media_nonblocking(json!({
                            "entity_id": target,
                            "media_id": seed,
                            "radio_mode": true,
                            "enqueue": "replace",
                        }))
                        .await
                    {
                        return Ok(format!("Couldn't start the station on {target}: {e}"));
                    }
                    return Ok(format!(
                        "Starting a radio station based on \"{seed}\" on {target}."
                    ));
                }

                // --- Genre / mood / era mode: play a matching playlist ---
                // Detection is mostly LLM-driven via mode='genre' (open-vocabulary
                // genres can't be rule-matched), with decade + "genre" as safe
                // auto-signals.
                let want_genre = mode.as_deref() == Some("genre")
                    || looks_like_decade(&q)
                    || q.contains("genre");
                if want_genre {
                    let term = genre_term(&q_orig);
                    if term.is_empty() {
                        return Ok("What genre or mood would you like — jazz, 90s, something chill?".into());
                    }
                    match self.genre_playlist(&term).await {
                        Ok(Some((uri, name))) => {
                            if let PlayKick::Failed(e) = self
                                .play_media_nonblocking(json!({
                                    "entity_id": target,
                                    "media_id": uri,
                                    "media_type": "playlist",
                                    "enqueue": "replace",
                                }))
                                .await
                            {
                                return Ok(format!("Couldn't start the {term} playlist on {target}: {e}"));
                            }
                            self.service_detached("media_player", "shuffle_set", json!({"entity_id": target, "shuffle": true}));
                            return Ok(format!("Playing \"{name}\" ({term}) on {target}."));
                        }
                        // No playlist matched — fall back to a radio station
                        // seeded on the term so the user still gets that vibe.
                        Ok(None) => {
                            if let PlayKick::Failed(e) = self
                                .play_media_nonblocking(json!({
                                    "entity_id": target,
                                    "media_id": term,
                                    "radio_mode": true,
                                    "enqueue": "replace",
                                }))
                                .await
                            {
                                return Ok(format!("I couldn't find a {term} playlist on {target}: {e}"));
                            }
                            return Ok(format!("No {term} playlist found — started a {term} radio station on {target} instead."));
                        }
                        Err(_) => {
                            return Ok("I can't search for a genre playlist without the Music Assistant config entry id (music_assistant_config_entry_id).".into());
                        }
                    }
                }

                // --- Discovery mode: random library MINUS favorites ---
                let want_discover = mode.as_deref() == Some("discover")
                    || q.contains("surprise me")
                    || q.contains("discover")
                    || q.contains("something new")
                    || q.contains("something different")
                    || q.contains("something else")
                    || q.contains("dont usually")
                    || q.contains("don't usually")
                    || q.contains("not usually")
                    || q.contains("havent heard")
                    || q.contains("haven't heard")
                    || q.contains("never heard")
                    || q.contains("explore")
                    || q.contains("deep cut")
                    || q.contains("not my favorite")
                    || q.contains("not favorite");
                if want_discover {
                    let (uris, source) = match self.discovery_queue(&ctx.sender).await {
                        Ok(v) => v,
                        Err(e) => {
                            return Ok(match e.to_string().as_str() {
                                "no_config_entry" => "I can't build a discovery queue without the Music Assistant config entry id (music_assistant_config_entry_id).".into(),
                                _ => "Couldn't find any non-favorite tracks to play.".into(),
                            });
                        }
                    };
                    if let PlayKick::Failed(e) = self
                        .play_media_nonblocking(json!({
                            "entity_id": target,
                            "media_id": uris,
                            "media_type": "track",
                            "enqueue": "replace",
                        }))
                        .await
                    {
                        return Ok(format!("Couldn't start playback on {target}: {e}"));
                    }
                    self.service_detached("media_player", "shuffle_set", json!({"entity_id": target, "shuffle": true}));
                    return Ok(format!("Playing {source} on {target}."));
                }

                // --- Surprise / favorites (default "play some music") ---
                // Drop filler words and see if all that's left is generic
                // ("music"/"songs"/…). A real request ("Royals", "music by
                // Maluma") keeps a non-generic word and falls through to a
                // specific play.
                const FILLER: &[&str] = &[
                    "some", "new", "more", "play", "the", "a", "an", "just",
                    "please", "of", "me", "up", "on", "for",
                ];
                const GENERIC: &[&str] = &[
                    "music", "songs", "song", "something", "anything", "random",
                    "whatever", "stuff", "tunes",
                ];
                let want_surprise = mode.as_deref() == Some("favorites")
                    || bare_play
                    || q
                        .split_whitespace()
                        .filter(|w| !FILLER.contains(w))
                        .all(|w| GENERIC.contains(&w));

                if want_surprise {
                    // is_paused (resume-vs-rebuild check) and surprise_queue are
                    // independent given the resolved target, so run them
                    // concurrently. If the player turns out paused we resume and
                    // discard the speculatively-built queue (a cheap ~0.2s fetch
                    // wasted only on the already-fast resume path).
                    let t_pre = Instant::now();
                    let (paused, queue) = tokio::join!(
                        self.is_paused(&target),
                        self.surprise_queue(&ctx.sender),
                    );
                    info!("⏱ music pre-play (is_paused+queue, parallel): {:?}", t_pre.elapsed());

                    // Any non-specific play on a PAUSED player means resume where
                    // it left off — only use the fresh queue when idle/stopped.
                    if paused {
                        self.service("media_player", "media_play", json!({"entity_id": target}), false).await?;
                        return Ok(format!("Resumed {target}."));
                    }

                    let (uris, source) = match queue {
                        Ok(v) => v,
                        Err(e) => {
                            return Ok(match e.to_string().as_str() {
                                "no_config_entry" => "I can't build a random queue without the Music Assistant config entry id (music_assistant_config_entry_id). I can still play a named song.".into(),
                                _ => "Couldn't find any tracks to play.".into(),
                            });
                        }
                    };
                    let t_play = Instant::now();
                    let kick = self
                        .play_media_nonblocking(json!({
                            "entity_id": target,
                            "media_id": uris,
                            "media_type": "track",
                            "enqueue": "replace",
                        }))
                        .await;
                    info!("⏱ music play race: {:?}", t_play.elapsed());
                    if let PlayKick::Failed(e) = kick {
                        return Ok(format!("Couldn't start playback on {target}: {e}"));
                    }
                    // Shuffle so the queue doesn't march down a fixed order —
                    // fire-and-forget so it never adds to the user's turn.
                    self.service_detached("media_player", "shuffle_set", json!({"entity_id": target, "shuffle": true}));
                    return Ok(format!("Playing music from {source} on {target}."));
                }

                let query = q_orig;
                if let PlayKick::Failed(e) = self
                    .play_media_nonblocking(json!({
                        "entity_id": target,
                        "media_id": query,
                        "enqueue": enqueue,
                    }))
                    .await
                {
                    return Ok(format!("Couldn't play \"{query}\" on {target}: {e}"));
                }
                let verb = match enqueue {
                    "add" => "Added to the queue",
                    "next" => "Queued up next",
                    _ => "Playing",
                };
                Ok(format!("{verb}: \"{query}\" on {target}."))
            }

            "pause" => {
                // Detach from any sync group first so only this speaker pauses
                // (pausing a grouped member otherwise stops the whole group).
                self.detach_if_grouped(&target).await;
                self.service("media_player", "media_pause", json!({"entity_id": target}), false).await?;
                Ok(format!("Paused {target}."))
            }
            "resume" => {
                self.service("media_player", "media_play", json!({"entity_id": target}), false).await?;
                Ok(format!("Resumed {target}."))
            }
            "stop" => {
                self.detach_if_grouped(&target).await;
                self.service("media_player", "media_stop", json!({"entity_id": target}), false).await?;
                Ok(format!("Stopped {target}."))
            }
            "next" => {
                self.service("media_player", "media_next_track", json!({"entity_id": target}), false).await?;
                Ok(format!("Skipped to the next track on {target}."))
            }
            "previous" => {
                self.service("media_player", "media_previous_track", json!({"entity_id": target}), false).await?;
                Ok(format!("Went back a track on {target}."))
            }

            "volume" => {
                match args.direction.as_deref().map(|d| d.to_lowercase()) {
                    Some(d) if d == "up" => {
                        self.service("media_player", "volume_up", json!({"entity_id": target}), false).await?;
                        Ok(format!("Turned {target} up."))
                    }
                    Some(d) if d == "down" => {
                        self.service("media_player", "volume_down", json!({"entity_id": target}), false).await?;
                        Ok(format!("Turned {target} down."))
                    }
                    Some(d) if d == "mute" => {
                        self.service("media_player", "volume_mute", json!({"entity_id": target, "is_volume_muted": true}), false).await?;
                        Ok(format!("Muted {target}."))
                    }
                    Some(d) if d == "unmute" => {
                        self.service("media_player", "volume_mute", json!({"entity_id": target, "is_volume_muted": false}), false).await?;
                        Ok(format!("Unmuted {target}."))
                    }
                    _ => {
                        let Some(level) = args.volume else {
                            return Ok("Tell me a level (0–1) or a direction (up/down).".into());
                        };
                        let level = level.clamp(0.0, 1.0);
                        self.service("media_player", "volume_set", json!({"entity_id": target, "volume_level": level}), false).await?;
                        Ok(format!("Set {target} to {}%.", (level * 100.0).round() as i64))
                    }
                }
            }

            "shuffle" => {
                let on = args.direction.as_deref().map(|d| d.to_lowercase()) != Some("off".into());
                self.service("media_player", "shuffle_set", json!({"entity_id": target, "shuffle": on}), false).await?;
                Ok(format!("Shuffle {} on {target}.", if on { "on" } else { "off" }))
            }

            "favorite" => {
                match self.favorite_button(&target).await? {
                    Some(btn) => {
                        self.service("button", "press", json!({"entity_id": btn}), false).await?;
                        let label = self
                            .now_playing(&target)
                            .await
                            .ok()
                            .flatten()
                            .map(|(t, a)| format!(" (\"{t}\"{})", if a.is_empty() { String::new() } else { format!(" by {a}") }))
                            .unwrap_or_default();
                        Ok(format!("Added the current song to your favorites{label}."))
                    }
                    None => Ok(format!("Couldn't find a favorite button for {target}.")),
                }
            }

            "dislike" => {
                // Capture the track BEFORE skipping, then skip, then remember.
                let track = self.now_playing(&target).await.ok().flatten();
                self.service("media_player", "media_next_track", json!({"entity_id": target}), false).await?;
                if let Some((title, artist)) = track {
                    let content = if artist.is_empty() {
                        format!("{} dislikes the song \"{title}\" — skip it in future.", ctx.sender)
                    } else {
                        format!("{} dislikes the song \"{title}\" by {artist} — skip it in future.", ctx.sender)
                    };
                    let _ = self
                        .memory
                        .store
                        .insert_memory(None, Some(&ctx.sender), &content, "preference", 0.6, "personal")
                        .await;
                    Ok(format!("Skipped \"{title}\" — I'll remember you don't like that one."))
                } else {
                    Ok("Skipped it. (Couldn't read the track title to remember it.)".into())
                }
            }

            "transfer" => {
                // Move the currently-playing queue onto `target`.
                let players = self.ma_players().await.unwrap_or_default();
                let source = players.iter().find(|(_, _, st)| st == "playing").map(|(e, _, _)| e.clone());
                let Some(source) = source else {
                    return Ok("Nothing is playing to move.".into());
                };
                if source == target {
                    return Ok("That's already where the music is playing.".into());
                }
                self.service(
                    "music_assistant",
                    "transfer_queue",
                    json!({"entity_id": target, "source_player": source, "auto_play": true}),
                    false,
                )
                .await?;
                Ok(format!("Moved the music to {target}."))
            }

            "join" => {
                // "join the bar to the gym": `target` (player) joins `with`'s
                // group, which becomes the leader. media_player.join takes the
                // leader as entity_id and the joiners as group_members.
                let Some(w) = args.with_player.as_deref() else {
                    return Ok("Tell me which group to join it to — e.g. \"join the bar to the gym\".".into());
                };
                let leader = match self.resolve_player(Some(w), ctx).await {
                    Ok(l) => l,
                    Err(_) => return Ok(format!("Couldn't find the player/room to join (\"{w}\").")),
                };
                if leader == target {
                    return Ok("Those are the same player.".into());
                }
                self.service(
                    "media_player",
                    "join",
                    json!({"entity_id": leader, "group_members": [target]}),
                    false,
                )
                .await?;
                Ok(format!("Joined {target} to {leader} — they'll play in sync."))
            }

            "unjoin" => {
                self.service("media_player", "unjoin", json!({"entity_id": target}), false).await?;
                Ok(format!("Removed {target} from its group."))
            }

            "status" => {
                let mut line = self.status_line(&target).await?;
                if let Some(dj) = &self.dj_state {
                    line.push_str(if dj.is_active(&target).await {
                        " · Radio-host (DJ): on"
                    } else {
                        " · Radio-host (DJ): off"
                    });
                }
                Ok(line)
            }

            other => Ok(format!("Unknown music action '{other}'.")),
        }
    }
}
