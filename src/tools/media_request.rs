//! `media_request` tool — request movies & TV shows through Jellyseerr.
//!
//! Jellyseerr is the fulfillment brain (catalog search → Radarr/Sonarr →
//! qBittorrent/SABnzbd → Jellyfin). This tool is the conversational skin: it
//! searches the catalog, places requests, and gates them by role.
//!
//! Approval model (Oz, 2026-06-07: "all requests gated, I'm the sole approver"):
//!   - `admin` (Oz)       → the request is placed immediately.
//!   - everyone else      → the request is HELD; the owner (`approval_channel`)
//!                          is pinged with a numbered ask, and only an admin
//!                          `approve <id>` actually places it.
//!
//! State (pending approvals + availability watches) is in-memory for v1 — lost
//! on restart by design (a dropped pending just means the kid re-asks; a dropped
//! watch only means the "it's ready" ping is missed, the file still lands). A
//! background poller (`spawn_media_request_poller`) checks each watched item's
//! Jellyseerr status and notifies the requester's room when it goes Available.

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

/// Jellyseerr media status enum (mediaInfo.status).
const STATUS_PARTIALLY: i64 = 4;
const STATUS_AVAILABLE: i64 = 5;

/// RFC-3986 percent-encode a query value (spaces → `%20`, not `+`). Jellyseerr's
/// validator rejects `+`-encoded spaces, so we can't use reqwest's `.query()`.
fn pct(s: &str) -> String {
    let mut out = String::with_capacity(s.len() * 3);
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(b as char)
            }
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}

/// A request awaiting an admin's approval (child-initiated).
#[derive(Clone)]
struct Pending {
    id: u64,
    requester_label: String,
    requester_channel: String,
    title: String,
    year: String,
    tmdb_id: i64,
    media_type: String, // "movie" | "tv"
}

/// An in-flight request we're watching so we can announce when it's ready.
#[derive(Clone)]
struct Watch {
    tmdb_id: i64,
    media_type: String,
    title: String,
    requester_channel: String,
    requester_label: String,
}

/// Shared, in-memory state between the tool and the availability poller.
pub struct MediaState {
    pending: Mutex<Vec<Pending>>,
    watches: Mutex<Vec<Watch>>,
    next_id: AtomicU64,
}

impl MediaState {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            pending: Mutex::new(Vec::new()),
            watches: Mutex::new(Vec::new()),
            next_id: AtomicU64::new(1),
        })
    }
}

#[derive(Debug, Deserialize)]
struct MediaArgs {
    action: String,
    #[serde(default)]
    query: Option<String>,
    #[serde(default)]
    media_type: Option<String>,
    #[serde(default)]
    tmdb_id: Option<i64>,
    #[serde(default)]
    id: Option<u64>,
}

pub struct MediaRequestTool {
    client: Client,
    base: String,
    api_key: String,
    reg: Arc<UserRegistry>,
    state: Arc<MediaState>,
    approval_transport: Option<Arc<dyn Transport>>,
    approval_channel: Option<String>,
}

impl MediaRequestTool {
    pub fn new(
        base_url: &str,
        api_key: &str,
        reg: Arc<UserRegistry>,
        state: Arc<MediaState>,
        approval_transport: Option<Arc<dyn Transport>>,
        approval_channel: Option<String>,
    ) -> Self {
        Self {
            client: Client::new(),
            base: base_url.trim_end_matches('/').to_string(),
            api_key: api_key.to_string(),
            reg,
            state,
            approval_transport,
            approval_channel,
        }
    }

    async fn api_get(&self, path: &str, query: &[(&str, &str)]) -> Result<Value> {
        // Build the query string ourselves with RFC-3986 percent-encoding.
        // reqwest's `.query()` form-encodes spaces as `+`, which Jellyseerr's
        // strict OpenAPI validator REJECTS with HTTP 400 ("must be url encoded
        // … may not contain reserved characters") — so any multi-word title
        // (e.g. "Snakes on a Plane") failed at search. `%20` is required.
        let mut url = format!("{}{path}", self.base);
        if !query.is_empty() {
            let qs: Vec<String> = query
                .iter()
                .map(|(k, v)| format!("{}={}", pct(k), pct(v)))
                .collect();
            url.push('?');
            url.push_str(&qs.join("&"));
        }
        let resp = self
            .client
            .get(url)
            .header("X-Api-Key", &self.api_key)
            .send()
            .await
            .context("Jellyseerr unreachable")?;
        if !resp.status().is_success() {
            bail!("Jellyseerr GET {path} → HTTP {}", resp.status());
        }
        Ok(resp.json().await.context("bad Jellyseerr JSON")?)
    }

    /// Place a request. Returns Ok on 200/201.
    async fn place_request(&self, tmdb_id: i64, media_type: &str) -> Result<()> {
        let mut body = json!({ "mediaType": media_type, "mediaId": tmdb_id });
        if media_type == "tv" {
            // Request every season; Jellyseerr 2.x accepts the "all" sentinel.
            body["seasons"] = json!("all");
        }
        let resp = self
            .client
            .post(format!("{}/api/v1/request", self.base))
            .header("X-Api-Key", &self.api_key)
            .json(&body)
            .send()
            .await
            .context("Jellyseerr unreachable")?;
        let st = resp.status();
        if !st.is_success() {
            let txt = resp.text().await.unwrap_or_default();
            bail!("Jellyseerr rejected the request (HTTP {st}): {}", txt.chars().take(200).collect::<String>());
        }
        Ok(())
    }

    /// Full Jellyseerr `mediaInfo` object for a tmdb id (empty object if absent,
    /// e.g. nothing tracked yet). Carries `status` plus the `jellyfinMediaId` /
    /// `ratingKey` link we use to tell "really on Jellyfin" from "*arr says so".
    async fn media_info(&self, tmdb_id: i64, media_type: &str) -> Result<Value> {
        let v = self.api_get(&format!("/api/v1/{media_type}/{tmdb_id}"), &[]).await?;
        Ok(v.get("mediaInfo").cloned().unwrap_or_else(|| json!({})))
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

    fn hit_title(h: &Value) -> String {
        h.get("title")
            .or_else(|| h.get("name"))
            .and_then(|v| v.as_str())
            .unwrap_or("?")
            .to_string()
    }

    fn hit_year(h: &Value) -> String {
        h.get("releaseDate")
            .or_else(|| h.get("firstAirDate"))
            .and_then(|v| v.as_str())
            .map(|d| d.chars().take(4).collect())
            .unwrap_or_default()
    }

    /// Search the catalog. Returns the raw results array (movies/tv/people).
    async fn search(&self, query: &str) -> Result<Vec<Value>> {
        let v = self.api_get("/api/v1/search", &[("query", query), ("page", "1")]).await?;
        Ok(v.get("results").and_then(|r| r.as_array()).cloned().unwrap_or_default())
    }

    /// Pick the best movie/tv hit for a query, honoring an optional type filter.
    async fn best_hit(&self, query: &str, want_type: Option<&str>) -> Result<Option<Value>> {
        let results = self.search(query).await?;
        let pick = results.into_iter().find(|h| {
            let mt = h.get("mediaType").and_then(|v| v.as_str()).unwrap_or("");
            (mt == "movie" || mt == "tv") && want_type.map_or(true, |w| w == mt)
        });
        Ok(pick)
    }

    fn status_word(status: i64) -> &'static str {
        match status {
            STATUS_AVAILABLE => "already on Jellyfin ✅",
            STATUS_PARTIALLY => "partially available",
            3 => "downloading…",
            2 => "already requested (pending)",
            _ => "not in the library",
        }
    }

    /// Jellyseerr can report AVAILABLE (5) off the *arr side — the file was
    /// grabbed/imported — while Jellyfin hasn't actually ingested the item yet
    /// (its library scan failed or hasn't run). The tell is a null
    /// `jellyfinMediaId`/`ratingKey`: Jellyseerr has no real Jellyfin item linked.
    /// In that state the title is NOT playable, so we must not claim it's "on
    /// Jellyfin". (Hit by the 2026-06 batch where Jellyfin's scan was stalled.)
    fn truly_on_jellyfin(info: &Value) -> bool {
        let linked = |k: &str| info.get(k).is_some_and(|v| !v.is_null());
        linked("jellyfinMediaId") || linked("jellyfinMediaId4k") || linked("ratingKey")
    }

    /// Status word derived from the full `mediaInfo` object — same as
    /// [`status_word`] but downgrades the AVAILABLE claim when there's no real
    /// Jellyfin item linked (see [`truly_on_jellyfin`]).
    fn status_word_info(info: &Value) -> &'static str {
        let status = info.get("status").and_then(|s| s.as_i64()).unwrap_or(1);
        if status == STATUS_AVAILABLE && !Self::truly_on_jellyfin(info) {
            return "grabbed — not on Jellyfin yet (scan pending) ⏳";
        }
        Self::status_word(status)
    }

    /// Place a request and register an availability watch. Shared by the direct
    /// (admin/adult) path and the post-approval path.
    async fn fulfill(
        &self,
        tmdb_id: i64,
        media_type: &str,
        title: &str,
        year: &str,
        requester_channel: &str,
        requester_label: &str,
    ) -> Result<String> {
        // Don't double-request something already in the library or in flight.
        // (Accuracy depends on Jellyseerr's Jellyfin sync being current — the
        // full-library scan runs nightly + a recently-added scan frequently.)
        // For TV, `partial` (status 4) still falls through so missing seasons
        // can be requested; movies never sit at `partial`.
        let info = self.media_info(tmdb_id, media_type).await.unwrap_or_else(|_| json!({}));
        let status = info.get("status").and_then(|s| s.as_i64()).unwrap_or(1);
        match status {
            STATUS_AVAILABLE => {
                return Ok(if Self::truly_on_jellyfin(&info) {
                    format!("**{title}** ({year}) is already on Jellyfin — nothing to grab. ✅")
                } else {
                    // *arr has it but Jellyfin hasn't ingested it — re-requesting
                    // won't help; the fix is on the Jellyfin scan side.
                    format!("**{title}** ({year}) was already grabbed but isn't on Jellyfin yet — its library scan needs to pick it up. Not re-requesting. ⏳")
                });
            }
            3 => {
                return Ok(format!("**{title}** ({year}) is already downloading — I'll let you know when it lands. ⏳"));
            }
            2 => {
                return Ok(format!("**{title}** ({year}) is already requested and queued. ⏳"));
            }
            _ => {}
        }
        self.place_request(tmdb_id, media_type).await?;
        self.state.watches.lock().await.push(Watch {
            tmdb_id,
            media_type: media_type.to_string(),
            title: title.to_string(),
            requester_channel: requester_channel.to_string(),
            requester_label: requester_label.to_string(),
        });
        info!("[media_request] requested {media_type} '{title}' ({year}) tmdb={tmdb_id} for {requester_label}");
        let kind = if media_type == "tv" { "show" } else { "movie" };
        Ok(format!(
            "Requested the {kind} **{title}** ({year}) — it's downloading now; I'll let you know when it lands on Jellyfin. 🎬"
        ))
    }
}

#[async_trait]
impl Tool for MediaRequestTool {
    fn name(&self) -> &str {
        "media_request"
    }

    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            tool_type: "function".to_string(),
            function: FunctionDefinition {
                name: "media_request".to_string(),
                description: "Request a movie or TV show to be downloaded and added to Jellyfin \
                    (via Jellyseerr). Use for 'get/grab/download/add <title>', 'can we watch <title>', \
                    'pídeme la película/serie <title>'. Actions: \
                    'search' (find titles + whether they're already in the library — use this when the \
                    title is ambiguous), \
                    'request' (place the request; pass `query` and optionally `media_type` 'movie'/'tv', \
                    or a known `tmdb_id`+`media_type`), \
                    'list' (show requests awaiting approval), \
                    'approve'/'deny' (OWNER only, takes the numeric `id` from an approval ask). \
                    EVERY request except the owner's own is held for the owner to approve before it \
                    is placed; the owner's requests go through immediately."
                    .to_string(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "action": { "type": "string", "enum": ["search", "request", "list", "approve", "deny"] },
                        "query": { "type": "string", "description": "Title to search/request, e.g. 'Reacher' or 'Dune Part Two'." },
                        "media_type": { "type": "string", "enum": ["movie", "tv"], "description": "Disambiguate movie vs TV show when known." },
                        "tmdb_id": { "type": "integer", "description": "TMDB id from a prior search result (skips re-searching)." },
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
                "[media_request] ok ({} chars): {}",
                s.chars().count(),
                s.chars().take(90).collect::<String>()
            ),
            Err(e) => tracing::warn!("[media_request] FAILED: {e:#}"),
        }
        out
    }
}

impl MediaRequestTool {
    async fn dispatch(&self, arguments: &str, ctx: &ToolContext) -> Result<String> {
        let args: MediaArgs = serde_json::from_str(arguments)
            .context("media_request: bad arguments")?;
        let role = crate::tools::agent::resolve_role(&self.reg, &ctx.sender).await;
        let action = args.action.to_lowercase();
        tracing::info!(
            "[media_request] sender={} role={} action={} query={:?} media_type={:?}",
            ctx.sender, role, action, args.query, args.media_type
        );

        match action.as_str() {
            "search" => {
                let Some(q) = args.query.as_deref().filter(|s| !s.trim().is_empty()) else {
                    return Ok("What movie or show should I search for?".to_string());
                };
                let results = self.search(q).await?;
                let mut lines = Vec::new();
                for h in results.iter().take(6) {
                    let mt = h.get("mediaType").and_then(|v| v.as_str()).unwrap_or("");
                    if mt != "movie" && mt != "tv" {
                        continue;
                    }
                    let tmdb = h.get("id").and_then(|v| v.as_i64()).unwrap_or(0);
                    let word = match h.get("mediaInfo") {
                        Some(info) => Self::status_word_info(info),
                        None => Self::status_word(1),
                    };
                    lines.push(format!(
                        "- **{}** ({}) — {} · {} · tmdb {}",
                        Self::hit_title(h),
                        Self::hit_year(h),
                        if mt == "tv" { "TV" } else { "movie" },
                        word,
                        tmdb
                    ));
                }
                if lines.is_empty() {
                    Ok(format!("No movies or shows found for \"{q}\"."))
                } else {
                    Ok(format!("Found:\n{}", lines.join("\n")))
                }
            }

            "request" => {
                // Resolve the target: explicit tmdb_id+type, else best search hit.
                let (tmdb_id, media_type, title, year) = if let (Some(tid), Some(mt)) =
                    (args.tmdb_id, args.media_type.as_deref())
                {
                    let v = self.api_get(&format!("/api/v1/{mt}/{tid}"), &[]).await?;
                    (tid, mt.to_string(), Self::hit_title(&v), Self::hit_year(&v))
                } else {
                    let Some(q) = args.query.as_deref().filter(|s| !s.trim().is_empty()) else {
                        return Ok("What should I request?".to_string());
                    };
                    match self.best_hit(q, args.media_type.as_deref()).await? {
                        Some(h) => (
                            h.get("id").and_then(|v| v.as_i64()).unwrap_or(0),
                            h.get("mediaType").and_then(|v| v.as_str()).unwrap_or("movie").to_string(),
                            Self::hit_title(&h),
                            Self::hit_year(&h),
                        ),
                        None => return Ok(format!("Couldn't find \"{q}\" to request.")),
                    }
                };
                if tmdb_id == 0 {
                    return Ok("That title didn't resolve to a catalog id — try `search` first.".to_string());
                }

                let label = self.label(&ctx.sender).await;
                // Owner is the sole approver: only `admin` (Oz) requests go
                // straight through; EVERYONE else — adults included — is held
                // for the owner to approve. (Per Oz, 2026-06-07.)
                let trusted = role == "admin";
                if trusted {
                    self.fulfill(tmdb_id, &media_type, &title, &year, &ctx.channel_id, &label).await
                } else {
                    // Anyone who isn't the owner → queue for approval.
                    let Some(channel) = self.approval_channel.clone() else {
                        return Ok(format!(
                            "I'd need {}'s OK to grab **{title}**, and approvals aren't wired up yet — ask them directly.",
                            "the owner"
                        ));
                    };
                    let id = self.state.next_id.fetch_add(1, Ordering::Relaxed);
                    self.state.pending.lock().await.push(Pending {
                        id,
                        requester_label: label.clone(),
                        requester_channel: ctx.channel_id.clone(),
                        title: title.clone(),
                        year: year.clone(),
                        tmdb_id,
                        media_type: media_type.clone(),
                    });
                    if let Some(t) = &self.approval_transport {
                        let kind = if media_type == "tv" { "show" } else { "movie" };
                        let ask = format!(
                            "🎬 **{label}** would like the {kind} **{title}** ({year}).\nApprove with “approve media {id}” or decline with “deny media {id}”.",
                        );
                        if let Err(e) = t.send_message(&channel, &ask, None).await {
                            warn!("[media_request] approval ping failed: {e}");
                        }
                    }
                    Ok(format!(
                        "Asked the owner to approve **{title}** ({year}) for you — I'll grab it as soon as they say yes. 👍"
                    ))
                }
            }

            "list" => {
                let pending = self.state.pending.lock().await;
                if pending.is_empty() {
                    return Ok("No requests are waiting for approval.".to_string());
                }
                let lines: Vec<String> = pending
                    .iter()
                    .map(|p| {
                        let kind = if p.media_type == "tv" { "TV" } else { "movie" };
                        format!("- #{} **{}** ({}) · {} · for {}", p.id, p.title, p.year, kind, p.requester_label)
                    })
                    .collect();
                Ok(format!("Awaiting approval:\n{}", lines.join("\n")))
            }

            "approve" | "deny" => {
                if role != "admin" {
                    return Ok("Only the owner can approve or deny media requests.".to_string());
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
                    // Best-effort note back to the requester's room.
                    if let Some(t) = &self.approval_transport {
                        let _ = t
                            .send_message(&p.requester_channel, &format!("Sorry — the owner passed on **{}** for now.", p.title), None)
                            .await;
                    }
                    return Ok(format!("Denied #{id} (**{}**).", p.title));
                }
                // Approve → place it, watch it, tell the requester.
                let msg = self
                    .fulfill(p.tmdb_id, &p.media_type, &p.title, &p.year, &p.requester_channel, &p.requester_label)
                    .await?;
                if let Some(t) = &self.approval_transport {
                    let _ = t
                        .send_message(&p.requester_channel, &format!("Good news — the owner approved **{}**! It's downloading now. 🎬", p.title), None)
                        .await;
                }
                Ok(format!("Approved #{id}. {msg}"))
            }

            other => Ok(format!("Unknown media_request action '{other}'.")),
        }
    }
}

/// Availability poller: every `poll_secs`, check each watched item's Jellyseerr
/// status and announce in the requester's room once it's Available, then drop
/// the watch. Spawned from `main.rs` only when `[tools.jellyseerr]` is enabled.
pub fn spawn_media_request_poller(
    base_url: String,
    api_key: String,
    state: Arc<MediaState>,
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
                let url = format!("{base}/api/v1/{}/{}", w.media_type, w.tmdb_id);
                let status = match client.get(&url).header("X-Api-Key", &api_key).send().await {
                    Ok(r) if r.status().is_success() => r
                        .json::<Value>()
                        .await
                        .ok()
                        .and_then(|v| v.get("mediaInfo").and_then(|m| m.get("status")).and_then(|s| s.as_i64()))
                        .unwrap_or(1),
                    _ => continue,
                };
                if status == STATUS_AVAILABLE {
                    ready.push(w.clone());
                }
            }
            if ready.is_empty() {
                continue;
            }
            // Remove ready items from the shared watch list (match by tmdb+type).
            {
                let mut watches = state.watches.lock().await;
                watches.retain(|w| !ready.iter().any(|r| r.tmdb_id == w.tmdb_id && r.media_type == w.media_type));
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
                let kind = if w.media_type == "tv" { "show" } else { "movie" };
                let who = if w.requester_label.is_empty() {
                    String::new()
                } else {
                    format!("{}, ", w.requester_label)
                };
                let body = format!("✅ {who}the {kind} **{}** is ready on Jellyfin now. Enjoy! 🍿", w.title);
                if let Err(e) = transport.send_message(&channel, &body, None).await {
                    warn!("[media_request] availability notice failed: {e}");
                }
            }
        }
    })
}
