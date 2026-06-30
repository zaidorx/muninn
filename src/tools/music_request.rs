//! `music_request` tool — request albums & artists through Lidarr.
//!
//! The music counterpart to `media_request`. Where movies/TV go through
//! Jellyseerr (a request portal that fronts Radarr/Sonarr), music has no such
//! portal — Lidarr IS the engine, so this tool talks to Lidarr's REST API
//! directly: MusicBrainz lookup → add artist/album (monitored + search) →
//! download client → Jellyfin's music library. This tool is the conversational
//! skin: it searches, places requests, and gates them by role.
//!
//! Granularity (Oz, 2026-06-07): album is the default — "request Thriller"
//! grabs just that album (the artist is auto-created unmonitored so only that
//! album is watched). An explicit artist ask ("get all of Daft Punk") monitors
//! the whole discography.
//!
//! Approval model (identical to `media_request`): Oz is the sole approver.
//!   - `admin` (Oz)  → the request is placed immediately.
//!   - everyone else → HELD; the owner (`approval_channel`) is pinged with a
//!                     numbered ask, and only an admin `approve <id>` places it.
//!
//! State (pending approvals + availability watches) is in-memory for v1 — lost
//! on restart by design (a dropped pending just means re-asking; a dropped watch
//! only misses the "it's ready" ping, the files still land). A background poller
//! (`spawn_music_request_poller`) checks each watched item's Lidarr track-file
//! statistics and notifies the requester's room once it's complete.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{bail, Context, Result};
use async_trait::async_trait;
use reqwest::Client;
use serde::Deserialize;
use serde_json::{json, Value};
use tokio::sync::Mutex;
use tracing::{info, warn};

use super::{FunctionDefinition, Tool, ToolContext, ToolDefinition};
use crate::identity::UserRegistry;
use crate::transport::Transport;

/// Lidarr add-target defaults, resolved once from the API and cached. Lidarr
/// refuses an add without a root folder + quality + metadata profile; rather
/// than force Oz to hunt down numeric ids, we look them up by (optional) name
/// or fall back to the first of each.
#[derive(Clone)]
struct Profiles {
    root_folder: String,
    quality_profile_id: i64,
    metadata_profile_id: i64,
}

/// A request awaiting an admin's approval (non-owner-initiated).
#[derive(Clone)]
struct Pending {
    id: u64,
    requester_label: String,
    requester_channel: String,
    title: String,
    kind: String,    // "album" | "artist"
    payload: Value,  // the full Lidarr lookup object, replayed verbatim on add
}

/// An in-flight request we're watching so we can announce when it's complete.
#[derive(Clone)]
struct Watch {
    kind: String,       // "album" | "artist"
    lidarr_id: i64,     // album id or artist id, post-add
    title: String,
    requester_channel: String,
    requester_label: String,
}

/// Shared, in-memory state between the tool and the availability poller.
pub struct MusicReqState {
    pending: Mutex<Vec<Pending>>,
    watches: Mutex<Vec<Watch>>,
    next_id: AtomicU64,
}

impl MusicReqState {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            pending: Mutex::new(Vec::new()),
            watches: Mutex::new(Vec::new()),
            next_id: AtomicU64::new(1),
        })
    }
}

#[derive(Debug, Deserialize)]
struct MusicReqArgs {
    action: String,
    #[serde(default)]
    query: Option<String>,
    /// "album" | "artist" — disambiguate granularity. Album is the default.
    #[serde(default)]
    kind: Option<String>,
    /// Pending-approval id, for approve/deny.
    #[serde(default)]
    id: Option<u64>,
}

pub struct MusicRequestTool {
    client: Client,
    base: String,
    api_key: String,
    root_folder_cfg: Option<String>,
    quality_profile_cfg: Option<String>,
    metadata_profile_cfg: Option<String>,
    profiles: Mutex<Option<Profiles>>,
    reg: Arc<UserRegistry>,
    state: Arc<MusicReqState>,
    approval_transport: Option<Arc<dyn Transport>>,
    approval_channel: Option<String>,
}

impl MusicRequestTool {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        base_url: &str,
        api_key: &str,
        root_folder: Option<String>,
        quality_profile: Option<String>,
        metadata_profile: Option<String>,
        reg: Arc<UserRegistry>,
        state: Arc<MusicReqState>,
        approval_transport: Option<Arc<dyn Transport>>,
        approval_channel: Option<String>,
    ) -> Self {
        Self {
            client: Client::new(),
            base: base_url.trim_end_matches('/').to_string(),
            api_key: api_key.to_string(),
            root_folder_cfg: root_folder,
            quality_profile_cfg: quality_profile,
            metadata_profile_cfg: metadata_profile,
            profiles: Mutex::new(None),
            reg,
            state,
            approval_transport,
            approval_channel,
        }
    }

    async fn api_get(&self, path: &str, query: &[(&str, &str)]) -> Result<Value> {
        let resp = self
            .client
            .get(format!("{}{path}", self.base))
            .header("X-Api-Key", &self.api_key)
            .query(query)
            .send()
            .await
            .context("Lidarr unreachable")?;
        if !resp.status().is_success() {
            bail!("Lidarr GET {path} → HTTP {}", resp.status());
        }
        resp.json().await.context("bad Lidarr JSON")
    }

    async fn api_post(&self, path: &str, body: &Value) -> Result<Value> {
        let resp = self
            .client
            .post(format!("{}{path}", self.base))
            .header("X-Api-Key", &self.api_key)
            .json(body)
            .send()
            .await
            .context("Lidarr unreachable")?;
        let st = resp.status();
        if !st.is_success() {
            let txt = resp.text().await.unwrap_or_default();
            bail!(
                "Lidarr rejected the add (HTTP {st}): {}",
                txt.chars().take(200).collect::<String>()
            );
        }
        resp.json().await.context("bad Lidarr JSON")
    }

    /// Set the monitored flag on one or more existing albums (bulk endpoint).
    async fn monitor_albums(&self, ids: &[i64]) -> Result<()> {
        let body = json!({ "albumIds": ids, "monitored": true });
        let resp = self
            .client
            .put(format!("{}/api/v1/album/monitor", self.base))
            .header("X-Api-Key", &self.api_key)
            .json(&body)
            .send()
            .await
            .context("Lidarr unreachable")?;
        if !resp.status().is_success() {
            let st = resp.status();
            let t = resp.text().await.unwrap_or_default();
            bail!("Lidarr monitor failed (HTTP {st}): {}", t.chars().take(160).collect::<String>());
        }
        Ok(())
    }

    /// Fire a Lidarr command (e.g. AlbumSearch / ArtistSearch).
    async fn command(&self, body: Value) -> Result<()> {
        let resp = self
            .client
            .post(format!("{}/api/v1/command", self.base))
            .header("X-Api-Key", &self.api_key)
            .json(&body)
            .send()
            .await
            .context("Lidarr unreachable")?;
        if !resp.status().is_success() {
            let st = resp.status();
            let t = resp.text().await.unwrap_or_default();
            bail!("Lidarr command failed (HTTP {st}): {}", t.chars().take(160).collect::<String>());
        }
        Ok(())
    }

    /// Fresh `(complete, monitored)` for an existing album. `complete` = every
    /// track has a file; `monitored` = Lidarr is set to grab it.
    async fn album_state(&self, album_id: i64) -> (bool, bool) {
        match self.api_get(&format!("/api/v1/album/{album_id}"), &[]).await {
            Ok(v) => (
                Self::stats_complete(&v),
                v.get("monitored").and_then(|m| m.as_bool()).unwrap_or(false),
            ),
            Err(_) => (false, false),
        }
    }

    /// Resolve (and cache) the root folder + quality/metadata profile ids Lidarr
    /// needs on every add. Config names win; otherwise the first of each.
    async fn resolve_profiles(&self) -> Result<Profiles> {
        if let Some(p) = self.profiles.lock().await.clone() {
            return Ok(p);
        }
        let roots = self.api_get("/api/v1/rootfolder", &[]).await?;
        let root_folder = roots
            .as_array()
            .and_then(|a| {
                if let Some(want) = &self.root_folder_cfg {
                    a.iter().find(|r| r.get("path").and_then(|v| v.as_str()) == Some(want.as_str()))
                } else {
                    a.first()
                }
            })
            .and_then(|r| r.get("path").and_then(|v| v.as_str()))
            .map(str::to_string)
            .context("Lidarr has no root folder configured")?;

        let quality_profile_id = self
            .pick_profile("/api/v1/qualityprofile", self.quality_profile_cfg.as_deref())
            .await
            .context("Lidarr has no quality profile")?;
        let metadata_profile_id = self
            .pick_profile("/api/v1/metadataprofile", self.metadata_profile_cfg.as_deref())
            .await
            .context("Lidarr has no metadata profile")?;

        let p = Profiles { root_folder, quality_profile_id, metadata_profile_id };
        *self.profiles.lock().await = Some(p.clone());
        info!(
            "[music_request] resolved Lidarr targets: root='{}' quality={} metadata={}",
            p.root_folder, p.quality_profile_id, p.metadata_profile_id
        );
        Ok(p)
    }

    /// Pick a profile id by name (config), else the first one.
    async fn pick_profile(&self, path: &str, want: Option<&str>) -> Result<i64> {
        let list = self.api_get(path, &[]).await?;
        let arr = list.as_array().context("profile list not an array")?;
        let chosen = if let Some(name) = want {
            arr.iter()
                .find(|p| p.get("name").and_then(|v| v.as_str()) == Some(name))
                .or_else(|| arr.first())
        } else {
            arr.first()
        };
        chosen
            .and_then(|p| p.get("id").and_then(|v| v.as_i64()))
            .context("no profile id")
    }

    /// Lidarr lookup. `kind == "artist"` hits the artist endpoint; anything else
    /// (the default) hits the album endpoint. Returns the raw results array.
    async fn lookup(&self, query: &str, kind: &str) -> Result<Vec<Value>> {
        let path = if kind == "artist" {
            "/api/v1/artist/lookup"
        } else {
            "/api/v1/album/lookup"
        };
        let v = self.api_get(path, &[("term", query)]).await?;
        Ok(v.as_array().cloned().unwrap_or_default())
    }

    /// Pick the best lookup hit for a query at the given granularity.
    async fn best_hit(&self, query: &str, kind: &str) -> Result<Option<Value>> {
        Ok(self.lookup(query, kind).await?.into_iter().next())
    }

    fn album_title(h: &Value) -> String {
        h.get("title").and_then(|v| v.as_str()).unwrap_or("?").to_string()
    }

    fn album_artist(h: &Value) -> String {
        h.get("artist")
            .and_then(|a| a.get("artistName"))
            .and_then(|v| v.as_str())
            .unwrap_or("?")
            .to_string()
    }

    fn artist_name(h: &Value) -> String {
        h.get("artistName").and_then(|v| v.as_str()).unwrap_or("?").to_string()
    }

    fn year(h: &Value) -> String {
        h.get("releaseDate")
            .and_then(|v| v.as_str())
            .map(|d| d.chars().take(4).collect())
            .unwrap_or_default()
    }

    /// A friendly one-line label for an album/artist payload.
    fn label_for(kind: &str, payload: &Value) -> String {
        if kind == "artist" {
            format!("{} (full discography)", Self::artist_name(payload))
        } else {
            let y = Self::year(payload);
            let yr = if y.is_empty() { String::new() } else { format!(" ({y})") };
            format!("{} by {}{yr}", Self::album_title(payload), Self::album_artist(payload))
        }
    }

    fn stats_complete(v: &Value) -> bool {
        let s = match v.get("statistics") {
            Some(s) => s,
            None => return false,
        };
        let track_count = s.get("trackCount").and_then(|x| x.as_i64()).unwrap_or(0);
        let file_count = s.get("trackFileCount").and_then(|x| x.as_i64()).unwrap_or(0);
        track_count > 0 && file_count >= track_count
    }

    /// Resolve a sender (mxid or canonical user_id) to a friendly name.
    async fn label(&self, sender: &str) -> String {
        if let Ok(Some(u)) = self.reg.by_matrix_mxid(sender).await {
            return u.display_name;
        }
        if let Ok(Some(u)) = self.reg.by_id(sender).await {
            return u.display_name;
        }
        sender.to_string()
    }

    /// Add an album (creating its artist unmonitored if needed) and start a
    /// search. Returns the Lidarr album id for watching.
    async fn add_album(&self, payload: &Value) -> Result<i64> {
        let p = self.resolve_profiles().await?;
        let mut body = payload.clone();
        body["monitored"] = json!(true);
        body["addOptions"] = json!({ "searchForNewAlbum": true });
        // The embedded artist needs profiles. monitor:"none" so adding one album
        // doesn't drag in the whole discography.
        let artist = body
            .get_mut("artist")
            .and_then(|a| a.as_object_mut())
            .context("album lookup payload has no artist")?;
        artist.insert("qualityProfileId".into(), json!(p.quality_profile_id));
        artist.insert("metadataProfileId".into(), json!(p.metadata_profile_id));
        artist.insert("rootFolderPath".into(), json!(p.root_folder));
        artist.insert("monitored".into(), json!(false));
        artist.insert(
            "addOptions".into(),
            json!({ "monitor": "none", "searchForMissingAlbums": false }),
        );
        let created = self.api_post("/api/v1/album", &body).await?;
        Ok(created.get("id").and_then(|v| v.as_i64()).unwrap_or(0))
    }

    /// Add an artist with the whole discography monitored + searched. Returns
    /// the Lidarr artist id for watching.
    async fn add_artist(&self, payload: &Value) -> Result<i64> {
        let p = self.resolve_profiles().await?;
        let mut body = payload.clone();
        body["qualityProfileId"] = json!(p.quality_profile_id);
        body["metadataProfileId"] = json!(p.metadata_profile_id);
        body["rootFolderPath"] = json!(p.root_folder);
        body["monitored"] = json!(true);
        body["addOptions"] = json!({ "monitor": "all", "searchForMissingAlbums": true });
        let created = self.api_post("/api/v1/artist", &body).await?;
        Ok(created.get("id").and_then(|v| v.as_i64()).unwrap_or(0))
    }

    /// Register a completion watch, deduped by (kind, lidarr_id) so a
    /// re-request of an in-flight item doesn't stack duplicate pings.
    async fn ensure_watch(
        &self,
        kind: &str,
        lidarr_id: i64,
        title: &str,
        requester_channel: &str,
        requester_label: &str,
    ) {
        let mut watches = self.state.watches.lock().await;
        if watches.iter().any(|w| w.kind == kind && w.lidarr_id == lidarr_id) {
            return;
        }
        watches.push(Watch {
            kind: kind.to_string(),
            lidarr_id,
            title: title.to_string(),
            requester_channel: requester_channel.to_string(),
            requester_label: requester_label.to_string(),
        });
    }

    /// Place a request and register an availability watch. Shared by the direct
    /// (owner) path and the post-approval path.
    async fn fulfill(
        &self,
        kind: &str,
        payload: &Value,
        title: &str,
        requester_channel: &str,
        requester_label: &str,
    ) -> Result<String> {
        // Idempotency: the lookup payload carries `id != 0` when Lidarr already
        // knows the item. Re-POSTing a known artist/album makes Lidarr 400, so
        // short-circuit instead of trying to add it again (observed 2026-06-07:
        // a re-requested in-flight album threw "HTTP 400 Bad Request").
        let existing_id = payload.get("id").and_then(|v| v.as_i64()).unwrap_or(0);
        if existing_id > 0 {
            if kind == "album" {
                let (complete, monitored) = self.album_state(existing_id).await;
                if complete {
                    return Ok(format!("**{title}** is already in the library — nothing to grab. ✅"));
                }
                // Exists but no files. The common case (observed 2026-06-07 with
                // Bruno Mars "The Romantic"): the artist is in the library so the
                // album is present but UNMONITORED → never grabbed. Monitor it
                // and kick a search rather than re-POSTing (which Lidarr 400s).
                if !monitored {
                    self.monitor_albums(&[existing_id]).await?;
                }
                self.command(json!({ "name": "AlbumSearch", "albumIds": [existing_id] })).await?;
                self.ensure_watch(kind, existing_id, title, requester_channel, requester_label).await;
                let note = if monitored {
                    "was already monitored — re-kicked the search"
                } else {
                    "was in your library but untracked — now monitoring and searching"
                };
                return Ok(format!(
                    "**{title}** {note}; I'll let you know when it lands on Jellyfin. ⏳"
                ));
            }
            // Artist already in Lidarr. Monitor the whole discography + search it.
            let aid = existing_id.to_string();
            if let Ok(albums) = self.api_get("/api/v1/album", &[("artistId", aid.as_str())]).await {
                let ids: Vec<i64> = albums
                    .as_array()
                    .map(|a| a.iter().filter_map(|x| x.get("id").and_then(|v| v.as_i64())).collect())
                    .unwrap_or_default();
                if !ids.is_empty() {
                    self.monitor_albums(&ids).await.ok();
                }
            }
            self.command(json!({ "name": "ArtistSearch", "artistId": existing_id })).await?;
            self.ensure_watch(kind, existing_id, title, requester_channel, requester_label).await;
            return Ok(format!(
                "**{title}** is already in your library — now monitoring the discography and searching. ⏳"
            ));
        }

        let lidarr_id = if kind == "artist" {
            self.add_artist(payload).await?
        } else {
            self.add_album(payload).await?
        };

        self.ensure_watch(kind, lidarr_id, title, requester_channel, requester_label).await;
        info!("[music_request] requested {kind} '{title}' lidarr_id={lidarr_id} for {requester_label}");
        if kind == "artist" {
            Ok(format!(
                "Requested **{title}** — Lidarr is monitoring the discography and searching now; I'll let you know as it lands on Jellyfin. 🎵"
            ))
        } else {
            Ok(format!(
                "Requested the album **{title}** — it's searching now; I'll let you know when it lands on Jellyfin. 🎵"
            ))
        }
    }
}

#[async_trait]
impl Tool for MusicRequestTool {
    fn name(&self) -> &str {
        "music_request"
    }

    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            tool_type: "function".to_string(),
            function: FunctionDefinition {
                name: "music_request".to_string(),
                description: "Request an album or artist to be DOWNLOADED and added to the music \
                    library on Jellyfin (via Lidarr). Use for 'get/grab/download/add the album <X>', \
                    'can you get me <album/artist>', 'pídeme el disco/álbum de <X>'. This is for \
                    ACQUIRING music that isn't in the library yet — NOT for playing music that's \
                    already there (that's the `music` tool). Actions: \
                    'search' (find albums/artists in MusicBrainz + whether they're already in the \
                    library — use when the title is ambiguous; pass `kind` 'artist' to search artists), \
                    'request' (place the request; pass `query` and optionally `kind` 'album'/'artist'. \
                    Album is the default — 'request Thriller' grabs just that album; pass kind='artist' \
                    for a whole discography), \
                    'list' (show requests awaiting approval), \
                    'approve'/'deny' (OWNER only, takes the numeric `id` from an approval ask). \
                    EVERY request except the owner's own is held for the owner to approve before it \
                    is placed; the owner's requests go through immediately."
                    .to_string(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "action": { "type": "string", "enum": ["search", "request", "list", "approve", "deny"] },
                        "query": { "type": "string", "description": "Album or artist to search/request, e.g. 'Random Access Memories' or 'Daft Punk'." },
                        "kind": { "type": "string", "enum": ["album", "artist"], "description": "Granularity. Default 'album' (one album). 'artist' monitors the whole discography." },
                        "id": { "type": "integer", "description": "Pending-approval id, for approve/deny." }
                    },
                    "required": ["action"]
                }),
            },
        }
    }

    async fn execute(&self, arguments: &str, ctx: &ToolContext) -> Result<String> {
        let out = self.dispatch(arguments, ctx).await;
        match &out {
            Ok(s) => tracing::info!(
                "[music_request] ok ({} chars): {}",
                s.chars().count(),
                s.chars().take(90).collect::<String>()
            ),
            Err(e) => tracing::warn!("[music_request] FAILED: {e:#}"),
        }
        out
    }
}

impl MusicRequestTool {
    async fn dispatch(&self, arguments: &str, ctx: &ToolContext) -> Result<String> {
        let args: MusicReqArgs =
            serde_json::from_str(arguments).context("music_request: bad arguments")?;
        let role = crate::tools::agent::resolve_role(&self.reg, &ctx.sender).await;
        let action = args.action.to_lowercase();
        // Default granularity is album (Oz, 2026-06-07).
        let kind = match args.kind.as_deref() {
            Some("artist") => "artist",
            _ => "album",
        };
        tracing::info!(
            "[music_request] sender={} role={} action={} kind={} query={:?}",
            ctx.sender, role, action, kind, args.query
        );

        match action.as_str() {
            "search" => {
                let Some(q) = args.query.as_deref().filter(|s| !s.trim().is_empty()) else {
                    return Ok("What album or artist should I search for?".to_string());
                };
                let results = self.lookup(q, kind).await?;
                let mut lines = Vec::new();
                for h in results.iter().take(6) {
                    let in_lib = h.get("id").and_then(|v| v.as_i64()).unwrap_or(0) > 0;
                    let tag = if in_lib { "in library" } else { "not in library" };
                    if kind == "artist" {
                        lines.push(format!("- **{}** · {}", Self::artist_name(h), tag));
                    } else {
                        let y = Self::year(h);
                        let yr = if y.is_empty() { String::new() } else { format!(" ({y})") };
                        lines.push(format!(
                            "- **{}**{} by {} · {}",
                            Self::album_title(h),
                            yr,
                            Self::album_artist(h),
                            tag
                        ));
                    }
                }
                if lines.is_empty() {
                    Ok(format!("No {kind}s found for \"{q}\"."))
                } else {
                    Ok(format!("Found:\n{}", lines.join("\n")))
                }
            }

            "request" => {
                let Some(q) = args.query.as_deref().filter(|s| !s.trim().is_empty()) else {
                    return Ok("What should I request?".to_string());
                };
                let payload = match self.best_hit(q, kind).await? {
                    Some(h) => h,
                    None => return Ok(format!("Couldn't find \"{q}\" to request.")),
                };
                let title = Self::label_for(kind, &payload);

                let requester = self.label(&ctx.sender).await;
                // Owner is the sole approver: only `admin` (Oz) goes straight
                // through; everyone else is held. (Mirrors media_request.)
                if role == "admin" {
                    self.fulfill(kind, &payload, &title, &ctx.channel_id, &requester).await
                } else {
                    let Some(channel) = self.approval_channel.clone() else {
                        return Ok(format!(
                            "I'd need the owner's OK to grab **{title}**, and approvals aren't wired up yet — ask them directly."
                        ));
                    };
                    let id = self.state.next_id.fetch_add(1, Ordering::Relaxed);
                    self.state.pending.lock().await.push(Pending {
                        id,
                        requester_label: requester.clone(),
                        requester_channel: ctx.channel_id.clone(),
                        title: title.clone(),
                        kind: kind.to_string(),
                        payload,
                    });
                    if let Some(t) = &self.approval_transport {
                        let ask = format!(
                            "🎵 **{requester}** would like **{title}**.\nApprove with “approve music {id}” or decline with “deny music {id}”.",
                        );
                        if let Err(e) = t.send_message(&channel, &ask, None).await {
                            warn!("[music_request] approval ping failed: {e}");
                        }
                    }
                    Ok(format!(
                        "Asked the owner to approve **{title}** for you — I'll grab it as soon as they say yes. 👍"
                    ))
                }
            }

            "list" => {
                let pending = self.state.pending.lock().await;
                if pending.is_empty() {
                    return Ok("No music requests are waiting for approval.".to_string());
                }
                let lines: Vec<String> = pending
                    .iter()
                    .map(|p| format!("- #{} **{}** · {} · for {}", p.id, p.title, p.kind, p.requester_label))
                    .collect();
                Ok(format!("Awaiting approval:\n{}", lines.join("\n")))
            }

            "approve" | "deny" => {
                if role != "admin" {
                    return Ok("Only the owner can approve or deny music requests.".to_string());
                }
                let Some(id) = args.id else {
                    return Ok("Which request id? (see the pending list)".to_string());
                };
                let popped = {
                    let mut pending = self.state.pending.lock().await;
                    if let Some(pos) = pending.iter().position(|p| p.id == id) {
                        Some(pending.remove(pos))
                    } else {
                        None
                    }
                };
                let Some(p) = popped else {
                    return Ok(format!("No pending request #{id}."));
                };
                if action == "deny" {
                    if let Some(t) = &self.approval_transport {
                        let _ = t
                            .send_message(
                                &p.requester_channel,
                                &format!("Sorry — the owner passed on **{}** for now.", p.title),
                                None,
                            )
                            .await;
                    }
                    return Ok(format!("Denied #{id} (**{}**).", p.title));
                }
                let msg = self
                    .fulfill(&p.kind, &p.payload, &p.title, &p.requester_channel, &p.requester_label)
                    .await?;
                if let Some(t) = &self.approval_transport {
                    let _ = t
                        .send_message(
                            &p.requester_channel,
                            &format!("Good news — the owner approved **{}**! It's downloading now. 🎵", p.title),
                            None,
                        )
                        .await;
                }
                Ok(format!("Approved #{id}. {msg}"))
            }

            other => Ok(format!("Unknown music_request action '{other}'.")),
        }
    }
}

/// Availability poller: every `poll_secs`, check each watched item's Lidarr
/// track-file statistics and announce in the requester's room once it's
/// complete, then drop the watch. Spawned from `main.rs` only when
/// `[tools.lidarr]` is enabled.
pub fn spawn_music_request_poller(
    base_url: String,
    api_key: String,
    state: Arc<MusicReqState>,
    transports: HashMap<String, Arc<dyn Transport>>,
    announce_fallback: Option<String>,
    poll_secs: u64,
) -> tokio::task::JoinHandle<()> {
    let base = base_url.trim_end_matches('/').to_string();
    let client = Client::new();
    tokio::spawn(async move {
        let mut interval = tokio::time::interval(Duration::from_secs(poll_secs.max(30)));
        loop {
            interval.tick().await;
            let current: Vec<Watch> = { state.watches.lock().await.clone() };
            if current.is_empty() {
                continue;
            }
            let mut ready: Vec<Watch> = Vec::new();
            for w in &current {
                let path = if w.kind == "artist" {
                    format!("/api/v1/artist/{}", w.lidarr_id)
                } else {
                    format!("/api/v1/album/{}", w.lidarr_id)
                };
                let v = match client
                    .get(format!("{base}{path}"))
                    .header("X-Api-Key", &api_key)
                    .send()
                    .await
                {
                    Ok(r) if r.status().is_success() => r.json::<Value>().await.ok(),
                    _ => None,
                };
                if let Some(v) = v {
                    if MusicRequestTool::stats_complete(&v) {
                        ready.push(w.clone());
                    }
                }
            }
            if ready.is_empty() {
                continue;
            }
            {
                let mut watches = state.watches.lock().await;
                watches.retain(|w| !ready.iter().any(|r| r.kind == w.kind && r.lidarr_id == w.lidarr_id));
            }
            let transport = transports
                .get("matrix")
                .or_else(|| transports.values().next())
                .cloned();
            let Some(transport) = transport else { continue };
            for w in ready {
                let channel = if w.requester_channel.is_empty() {
                    announce_fallback.clone()
                } else {
                    Some(w.requester_channel.clone())
                };
                let Some(channel) = channel else { continue };
                let who = if w.requester_label.is_empty() {
                    String::new()
                } else {
                    format!("{}, ", w.requester_label)
                };
                let body = format!("✅ {who}**{}** is ready on Jellyfin now. Enjoy! 🎧", w.title);
                if let Err(e) = transport.send_message(&channel, &body, None).await {
                    warn!("[music_request] availability notice failed: {e}");
                }
            }
        }
    })
}
