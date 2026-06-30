//! Web transport — third surface alongside Matrix and TUI.
//!
//! Same daemon, separate axum server. OIDC bearer auth against the local
//! Coabai OpenIddict server (validated via the userinfo endpoint, which works
//! regardless of whether access tokens are JWE-encrypted or opaque).
//!
//! v0: synchronous request/response. POST /chat → oneshot wait → JSON reply.
//! Streaming + tool breadcrumbs over SSE come in a follow-up.

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{anyhow, Result};
use async_trait::async_trait;
use axum::{
    extract::State,
    http::{HeaderMap, StatusCode},
    response::{Html, IntoResponse, Response},
    routing::{delete, get, post},
    Json, Router,
};
use serde::{Deserialize, Serialize};
use tokio::sync::{mpsc, oneshot, Mutex, RwLock};
use tower_http::cors::{Any, CorsLayer};
use tracing::{debug, info, warn};

use crate::config::WebConfig;
use crate::identity::UserRegistry;
use crate::transport::{IncomingMessage, Transport};

const TRANSPORT_ID: &str = "web";
const DEFAULT_BIND: &str = "127.0.0.1:7792";
const PENDING_TIMEOUT_SECS: u64 = 180;
const USERINFO_CACHE_SECS: u64 = 60;
const CHAT_HTML: &str = include_str!("../../web-ui/chat.html");

// Brand assets (raven-of-memory identity), embedded so the single-binary web
// surface needs no static-file directory. Generated via the `imagine` tool
// (Ideogram 4); sources live in web-ui/brand/.
const ASSET_FAVICON: &[u8] = include_bytes!("../../web-ui/brand/favicon.ico");
const ASSET_ICON_192: &[u8] = include_bytes!("../../web-ui/brand/icon-192.png");
const ASSET_ICON_512: &[u8] = include_bytes!("../../web-ui/brand/icon-512.png");
const ASSET_APPLE_TOUCH: &[u8] = include_bytes!("../../web-ui/brand/apple-touch-icon.png");
const ASSET_LOGO: &[u8] = include_bytes!("../../web-ui/brand/logo.png");
const ASSET_AVATAR: &[u8] = include_bytes!("../../web-ui/brand/avatar.png");

// PWA manifest so the chat installs with the Muninn icon on mobile home screens.
const SITE_WEBMANIFEST: &str = r##"{
  "name": "Muninn",
  "short_name": "Muninn",
  "start_url": "/",
  "display": "standalone",
  "background_color": "#0c0a09",
  "theme_color": "#0c0a09",
  "icons": [
    { "src": "/icon-192.png", "sizes": "192x192", "type": "image/png" },
    { "src": "/icon-512.png", "sizes": "512x512", "type": "image/png" }
  ]
}"##;

/// Serve an embedded asset with an explicit content type and a long cache TTL.
/// Assets are content-stable (regenerated only on a rebrand), so a year-long
/// immutable cache is safe and keeps the favicon/logo off the request path.
fn asset(content_type: &'static str, bytes: &'static [u8]) -> Response {
    (
        [
            (axum::http::header::CONTENT_TYPE, content_type),
            (
                axum::http::header::CACHE_CONTROL,
                "public, max-age=31536000, immutable",
            ),
        ],
        bytes,
    )
        .into_response()
}

// `offline_access` asks the auth server for a refresh token so the SPA can
// silently renew a short-lived access token (see /auth/refresh) instead of
// dropping the session on the first expiry.
const DEFAULT_SCOPE: &str = "openid profile email roles offline_access";

pub struct WebTransport {
    bind: String,
    issuer: Option<String>,
    client_id: Option<String>,
    scope: String,
    audience: Option<String>,
    allowed_subjects: Vec<String>,
    /// Per-channel FIFO of waiting HTTP requests. The channel_id is stable per
    /// user (`web:{user_id}`) so conversations thread, so multiple in-flight
    /// requests can share a key — we queue their reply senders and pop in
    /// arrival order. The SPA serializes requests (one in-flight at a time), so
    /// in practice the queue holds at most one.
    pending: Arc<Mutex<HashMap<String, VecDeque<oneshot::Sender<String>>>>>,
    userinfo_cache: Arc<RwLock<HashMap<String, (UserInfo, Instant)>>>,
    http: reqwest::Client,
    /// Lazily-discovered userinfo endpoint URL.
    userinfo_url: Arc<RwLock<Option<String>>>,
    /// Resolves the authenticated OIDC subject to a canonical `user_id` so web
    /// users get their real role/profile instead of landing as `unknown`.
    user_registry: Arc<UserRegistry>,
    /// Shared presence brain for the `/map/people` endpoint (the family map's
    /// live people layer). `None` disables the endpoint.
    presence: Option<Arc<crate::presence::PresenceEngine>>,
    /// Canonical `user_id`s allowed to see live people on the map (server-side
    /// hard gate; the `map_family` auth role is the front-end/auth-layer gate).
    /// Empty = nobody (endpoint returns 403).
    map_allowed: Arc<Vec<String>>,
    /// Custom-pins store for `/map/pins` (user-dropped places). Same allowlist
    /// (`map_allowed`) gates read + write. `None` disables the endpoints.
    pins: Option<Arc<crate::map_pins::PinStore>>,
}

#[derive(Clone, Debug, Deserialize)]
struct UserInfo {
    sub: String,
    #[serde(default)]
    name: Option<String>,
}

#[derive(Deserialize)]
struct ChatRequest {
    message: String,
}

/// PKCE code exchange, proxied server-side. The SPA can't POST to the auth
/// server's /connect/token directly (no CORS), so it sends the code here and
/// we exchange it server-to-server.
#[derive(Deserialize)]
struct TokenExchangeRequest {
    code: String,
    code_verifier: String,
    redirect_uri: String,
}

/// Refresh-token grant, proxied server-side for the same CORS reason as the
/// code exchange. The SPA sends its stored refresh token; we rotate it against
/// the auth server and pass the new token JSON back.
#[derive(Deserialize)]
struct TokenRefreshRequest {
    refresh_token: String,
}

#[derive(Serialize)]
struct ChatResponse {
    reply: String,
    channel_id: String,
}

#[derive(Serialize)]
struct ErrorBody {
    error: String,
}

#[derive(Clone)]
struct AppState {
    transport: Arc<WebTransport>,
    tx: mpsc::Sender<IncomingMessage>,
    /// chat.html with the OIDC placeholders already substituted from config.
    chat_html: Arc<str>,
}

impl WebTransport {
    pub fn new(cfg: &WebConfig, user_registry: Arc<UserRegistry>) -> Self {
        let bind = cfg.bind.clone().unwrap_or_else(|| DEFAULT_BIND.to_string());
        Self {
            bind,
            user_registry,
            issuer: cfg.oidc_issuer.clone(),
            client_id: cfg.oidc_client_id.clone(),
            scope: cfg
                .oidc_scope
                .clone()
                .unwrap_or_else(|| DEFAULT_SCOPE.to_string()),
            audience: cfg.oidc_audience.clone(),
            allowed_subjects: cfg.allowed_subjects.clone().unwrap_or_default(),
            pending: Arc::new(Mutex::new(HashMap::new())),
            userinfo_cache: Arc::new(RwLock::new(HashMap::new())),
            http: reqwest::Client::builder()
                .timeout(Duration::from_secs(10))
                // Don't follow redirects on userinfo — a 302 to /Authenticate
                // means auth fell through to the cookie scheme. We want to
                // see that as an error, not silently land on the home page.
                .redirect(reqwest::redirect::Policy::none())
                // No idle connection reuse. The auth server sits behind HAProxy,
                // whose idle timeout silently closes pooled keep-alive conns;
                // reqwest then reuses a dead one and the *next* request fails
                // with "error sending request". It auto-retries idempotent GETs
                // (userinfo/discovery) but NOT the POST to /connect/token — and
                // we must not retry that anyway, since an OAuth code is
                // single-use. So we just never pool: every auth-server call
                // opens a fresh connection. Volume is tiny (userinfo cached 60s,
                // token/refresh rare), so the per-call TLS handshake is free.
                .pool_max_idle_per_host(0)
                .build()
                .expect("reqwest client"),
            userinfo_url: Arc::new(RwLock::new(None)),
            presence: None,
            map_allowed: Arc::new(Vec::new()),
            pins: None,
        }
    }

    /// Enable the `/map/people` endpoint: wire the shared presence brain and the
    /// allowlist of canonical `user_id`s permitted to see live people.
    pub fn with_map_presence(
        mut self,
        engine: Arc<crate::presence::PresenceEngine>,
        allowed: Vec<String>,
    ) -> Self {
        self.presence = Some(engine);
        self.map_allowed = Arc::new(allowed);
        self
    }

    /// Enable the `/map/pins` endpoints (list/create/delete custom places).
    /// Gated by the same `map_allowed` allowlist as `/map/people`.
    pub fn with_map_pins(mut self, store: Arc<crate::map_pins::PinStore>) -> Self {
        self.pins = Some(store);
        self
    }

    /// Bearer → validated subject → canonical `user_id`, then the server-side
    /// `map_allowed` allowlist. Shared by every `/map/*` handler. Returns the
    /// canonical `user_id` on success, or a ready-to-return error `Response`.
    async fn authorize_map(&self, headers: &HeaderMap) -> Result<String, Response> {
        let auth = headers
            .get(axum::http::header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("");
        let token = auth.strip_prefix("Bearer ").unwrap_or("").trim();
        if token.is_empty() {
            return Err((
                StatusCode::UNAUTHORIZED,
                Json(ErrorBody { error: "missing bearer token".into() }),
            )
                .into_response());
        }
        let info = match self.validate_bearer(token).await {
            Ok(i) => i,
            Err(e) => {
                warn!("[web] /map bearer rejected: {e:#}");
                return Err((
                    StatusCode::UNAUTHORIZED,
                    Json(ErrorBody { error: format!("token rejected: {e}") }),
                )
                    .into_response());
            }
        };
        let user_id = match self.user_registry.by_oidc_subject(&info.sub).await {
            Ok(Some(u)) => u.user_id,
            _ => info.sub.clone(),
        };
        if !self.map_allowed.iter().any(|u| u == &user_id) {
            warn!("[web] /map denied for user '{user_id}' (sub {})", info.sub);
            return Err((
                StatusCode::FORBIDDEN,
                Json(ErrorBody { error: "not permitted to view the family map".into() }),
            )
                .into_response());
        }
        Ok(user_id)
    }

    /// Discover the userinfo endpoint from OIDC metadata. Cached after first hit.
    async fn resolve_userinfo_endpoint(&self) -> Result<String> {
        if let Some(url) = self.userinfo_url.read().await.clone() {
            return Ok(url);
        }
        let issuer = self
            .issuer
            .as_ref()
            .ok_or_else(|| anyhow!("[web] oidc_issuer not configured"))?
            .trim_end_matches('/')
            .to_string();
        let metadata_url = format!("{issuer}/.well-known/openid-configuration");
        let resp = self.http.get(&metadata_url).send().await?;
        let status = resp.status();
        if !status.is_success() {
            return Err(anyhow!(
                "OIDC discovery failed: {status} from {metadata_url}"
            ));
        }
        let json: serde_json::Value = resp.json().await?;
        let url = json
            .get("userinfo_endpoint")
            .and_then(|v| v.as_str())
            .ok_or_else(|| anyhow!("OIDC metadata missing userinfo_endpoint"))?
            .to_string();
        *self.userinfo_url.write().await = Some(url.clone());
        info!("[web] userinfo endpoint: {url}");
        Ok(url)
    }

    /// Discover the token endpoint from OIDC metadata. Not cached — only hit
    /// once per login (the SPA proxies its PKCE code exchange through us to
    /// dodge the auth server's lack of CORS on /connect/token).
    async fn discover_token_endpoint(&self) -> Result<String> {
        let issuer = self
            .issuer
            .as_ref()
            .ok_or_else(|| anyhow!("[web] oidc_issuer not configured"))?
            .trim_end_matches('/')
            .to_string();
        let metadata_url = format!("{issuer}/.well-known/openid-configuration");
        let resp = self.http.get(&metadata_url).send().await?;
        if !resp.status().is_success() {
            return Err(anyhow!(
                "OIDC discovery failed: {} from {metadata_url}",
                resp.status()
            ));
        }
        let json: serde_json::Value = resp.json().await?;
        Ok(json
            .get("token_endpoint")
            .and_then(|v| v.as_str())
            .ok_or_else(|| anyhow!("OIDC metadata missing token_endpoint"))?
            .to_string())
    }

    /// Validate a bearer token by calling the userinfo endpoint. Cached for
    /// USERINFO_CACHE_SECS to avoid hammering the auth server on every request.
    async fn validate_bearer(&self, token: &str) -> Result<UserInfo> {
        // Cache hit?
        {
            let cache = self.userinfo_cache.read().await;
            if let Some((info, when)) = cache.get(token) {
                if when.elapsed().as_secs() < USERINFO_CACHE_SECS {
                    return Ok(info.clone());
                }
            }
        }

        let url = self.resolve_userinfo_endpoint().await?;
        let resp = self
            .http
            .get(&url)
            .bearer_auth(token)
            .send()
            .await?;
        let status = resp.status();
        let content_type = resp
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("(none)")
            .to_string();
        let location = resp
            .headers()
            .get(reqwest::header::LOCATION)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_string();
        let body = resp.text().await.unwrap_or_default();
        if !status.is_success() {
            return Err(anyhow!(
                "userinfo rejected token: status={status}, location={location:?}, content-type={content_type}"
            ));
        }
        let info: UserInfo = serde_json::from_str(&body).map_err(|e| {
            let preview: String = body.chars().take(200).collect();
            anyhow!(
                "userinfo JSON parse failed: {e} (status={status}, content-type={content_type}, body[:200]={preview:?})"
            )
        })?;

        // Audience enforcement (best-effort — userinfo doesn't carry aud, so
        // this only kicks in if the token was a JWS access token. For now we
        // accept anything userinfo accepts.)
        let _ = &self.audience;

        if !self.allowed_subjects.is_empty()
            && !self.allowed_subjects.iter().any(|s| s == &info.sub)
        {
            return Err(anyhow!("subject {} not in allow-list", info.sub));
        }

        let mut cache = self.userinfo_cache.write().await;
        cache.insert(token.to_string(), (info.clone(), Instant::now()));
        Ok(info)
    }

    /// Stable channel id per identity (`web:{user_id}`), so a user's web
    /// conversation threads across turns (memory, topic, summary all key off
    /// channel_id). Was a per-message random id, which started a fresh
    /// conversation every message.
    fn channel_for(identity: &str) -> String {
        format!("{TRANSPORT_ID}:{identity}")
    }

    /// Substitute the OIDC placeholders in chat.html from config. When issuer
    /// or client_id are unconfigured the placeholders are left intact and the
    /// page falls back to its baked-in dev values (and logs a warning, since a
    /// LAN-exposed transport without an issuer is almost certainly a misconfig).
    fn render_chat_html(&self) -> String {
        let issuer = self.issuer.as_deref().unwrap_or("");
        let client_id = self.client_id.as_deref().unwrap_or("");
        if issuer.is_empty() || client_id.is_empty() {
            warn!(
                "[web] oidc_issuer / oidc_client_id not fully configured — chat.html \
                 will fall back to dev login values"
            );
            return CHAT_HTML.to_string();
        }
        CHAT_HTML
            .replace("__MUNINN_OIDC_ISSUER__", issuer)
            .replace("__MUNINN_OIDC_CLIENT_ID__", client_id)
            .replace("__MUNINN_OIDC_SCOPE__", &self.scope)
    }
}

#[async_trait]
impl Transport for WebTransport {
    fn id(&self) -> &str {
        TRANSPORT_ID
    }

    async fn run(&self, tx: mpsc::Sender<IncomingMessage>) -> Result<()> {
        // Fan out a clone for the axum closure. Self is Arc'd by the caller.
        let state = AppState {
            transport: Arc::new(WebTransport {
                bind: self.bind.clone(),
                issuer: self.issuer.clone(),
                client_id: self.client_id.clone(),
                scope: self.scope.clone(),
                audience: self.audience.clone(),
                allowed_subjects: self.allowed_subjects.clone(),
                pending: self.pending.clone(),
                userinfo_cache: self.userinfo_cache.clone(),
                http: self.http.clone(),
                userinfo_url: self.userinfo_url.clone(),
                user_registry: self.user_registry.clone(),
                presence: self.presence.clone(),
                map_allowed: self.map_allowed.clone(),
                pins: self.pins.clone(),
            }),
            tx,
            chat_html: Arc::from(self.render_chat_html()),
        };

        let cors = CorsLayer::new()
            .allow_origin(Any)
            .allow_headers(Any)
            .allow_methods(Any);

        let app = Router::new()
            .route("/", get(serve_chat_html))
            // OAuth callback URL — the JS handler runs in-page on load and
            // exchanges ?code=… for tokens. Serve the same SPA shell here.
            .route("/callback", get(serve_chat_html))
            .route("/health", get(|| async { "ok" }))
            // Brand assets (favicon / app icons / logo / avatar), embedded.
            .route("/favicon.ico", get(|| async { asset("image/x-icon", ASSET_FAVICON) }))
            .route("/icon-192.png", get(|| async { asset("image/png", ASSET_ICON_192) }))
            .route("/icon-512.png", get(|| async { asset("image/png", ASSET_ICON_512) }))
            .route("/apple-touch-icon.png", get(|| async { asset("image/png", ASSET_APPLE_TOUCH) }))
            .route("/logo.png", get(|| async { asset("image/png", ASSET_LOGO) }))
            .route("/avatar.png", get(|| async { asset("image/png", ASSET_AVATAR) }))
            .route("/site.webmanifest", get(|| async { asset("application/manifest+json", SITE_WEBMANIFEST.as_bytes()) }))
            // Server-side PKCE code exchange (dodges the auth server's missing
            // CORS on /connect/token).
            .route("/auth/token", post(handle_token_exchange))
            .route("/auth/refresh", post(handle_token_refresh))
            .route("/chat", post(handle_chat))
            // Family map live people layer — GeoJSON of who/what is where.
            // Bearer-gated + allowlisted to map-permitted users.
            .route("/map/people", get(handle_map_people))
            .route("/map/pins", get(handle_pins_list).post(handle_pins_create))
            .route("/map/pins/{id}", delete(handle_pins_delete))
            .with_state(state)
            .layer(cors);

        info!("[web] transport listening on http://{}", self.bind);
        let listener = tokio::net::TcpListener::bind(&self.bind).await?;
        axum::serve(listener, app).await?;
        Ok(())
    }

    async fn send_message(
        &self,
        channel_id: &str,
        text: &str,
        _thread_root: Option<&str>,
    ) -> Result<String> {
        let mut pending = self.pending.lock().await;
        // Pop the oldest waiting request for this channel (FIFO). The SPA keeps
        // one request in flight, so this is normally the only entry.
        let sender = pending
            .get_mut(channel_id)
            .and_then(|q| q.pop_front());
        if let Some(q) = pending.get(channel_id) {
            if q.is_empty() {
                pending.remove(channel_id);
            }
        }
        drop(pending);
        if let Some(sender) = sender {
            let _ = sender.send(text.to_string());
        } else {
            // Channel may have timed out and been dropped, or this is an
            // unsolicited push (e.g. heartbeat). v0 silently drops.
            debug!("[web] send_message: no pending receiver for {channel_id}");
        }
        Ok(channel_id.to_string())
    }

    async fn edit_message(&self, _channel_id: &str, _event_id: &str, _new_text: &str) -> Result<()> {
        Ok(())
    }

    async fn set_typing(&self, _channel_id: &str, _typing: bool) -> Result<()> {
        Ok(())
    }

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
        _thread_root: Option<&str>,
    ) -> Result<String> {
        // Notices (progress acks, etc.) must NOT consume the request's pending
        // reply sender — otherwise the progress line gets delivered as the
        // final answer and the real reply is dropped. In v0 there's no SSE side
        // channel, so we just log and swallow them. The final reply still
        // arrives via send_message.
        debug!("[web] notice (dropped, no SSE channel) for {channel_id}: {text}");
        Ok(channel_id.to_string())
    }

    async fn redact(&self, _channel_id: &str, _event_id: &str) -> Result<()> {
        Ok(())
    }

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

async fn serve_chat_html(State(state): State<AppState>) -> Html<String> {
    Html(state.chat_html.to_string())
}

/// Exchange a PKCE authorization code for tokens, server-to-server. Public
/// client, so no client secret — just client_id + code_verifier.
async fn handle_token_exchange(
    State(state): State<AppState>,
    Json(req): Json<TokenExchangeRequest>,
) -> Response {
    let client_id = match state.transport.client_id.as_deref() {
        Some(c) if !c.is_empty() => c.to_string(),
        _ => return token_config_error(),
    };
    let form = [
        ("grant_type", "authorization_code"),
        ("client_id", client_id.as_str()),
        ("code", req.code.as_str()),
        ("redirect_uri", req.redirect_uri.as_str()),
        ("code_verifier", req.code_verifier.as_str()),
    ];
    proxy_token_endpoint(&state, &form).await
}

/// Rotate a refresh token for a fresh access token, server-to-server. Same
/// public-client shape as the code exchange. OpenIddict rotates the refresh
/// token, so the SPA must persist the new `refresh_token` from the response.
async fn handle_token_refresh(
    State(state): State<AppState>,
    Json(req): Json<TokenRefreshRequest>,
) -> Response {
    let client_id = match state.transport.client_id.as_deref() {
        Some(c) if !c.is_empty() => c.to_string(),
        _ => return token_config_error(),
    };
    let form = [
        ("grant_type", "refresh_token"),
        ("client_id", client_id.as_str()),
        ("refresh_token", req.refresh_token.as_str()),
    ];
    proxy_token_endpoint(&state, &form).await
}

fn token_config_error() -> Response {
    (
        StatusCode::INTERNAL_SERVER_ERROR,
        Json(ErrorBody { error: "oidc_client_id not configured".into() }),
    )
        .into_response()
}

/// Verbose diagnostics for a failed reqwest call: the predicate flags reqwest
/// exposes (connect/timeout/body/request/redirect) plus the full `source()`
/// chain (hyper / TLS / io), which `{e}`/`{e:#}` alone don't surface.
fn describe_reqwest_err(e: &reqwest::Error) -> String {
    use std::error::Error as _;
    let mut flags = Vec::new();
    if e.is_connect() { flags.push("connect"); }
    if e.is_timeout() { flags.push("timeout"); }
    if e.is_request() { flags.push("request"); }
    if e.is_body() { flags.push("body"); }
    if e.is_decode() { flags.push("decode"); }
    if e.is_redirect() { flags.push("redirect"); }
    let mut s = format!("{e} [flags: {}]", if flags.is_empty() { "none".into() } else { flags.join(",") });
    let mut src = e.source();
    while let Some(c) = src {
        s.push_str(&format!("\n   caused by: {c}"));
        src = c.source();
    }
    s
}

/// Shared server-to-server POST to the OIDC token endpoint. Passes the auth
/// server's status + JSON body through unchanged so the SPA's existing error
/// handling (reads `error`/`error_description`) still works for both the code
/// exchange and refresh-token rotation.
async fn proxy_token_endpoint(state: &AppState, form: &[(&str, &str)]) -> Response {
    let t = &state.transport;
    let token_url = match t.discover_token_endpoint().await {
        Ok(u) => u,
        Err(e) => {
            warn!("[web] token endpoint discovery failed: {e:#}");
            return (
                StatusCode::BAD_GATEWAY,
                Json(ErrorBody { error: format!("discovery failed: {e}") }),
            )
                .into_response();
        }
    };
    let grant = form.iter().find(|(k, _)| *k == "grant_type").map(|(_, v)| *v).unwrap_or("?");
    // The auth server's token exchange is slow (a broken SaveChanges file-logger
    // stalls seconds on each token write; issuing a refresh token adds more
    // writes), so a code exchange can take ~15s+. Override the client's 10s
    // default for this one request — overshooting the timeout strands a
    // single-use code (the slow request still redeems it server-side, so the
    // retry fails "code already redeemed"). Belt to the auth-side logger fix.
    let resp = match t.http.post(&token_url).timeout(Duration::from_secs(40)).form(form).send().await {
        Ok(r) => r,
        Err(e) => {
            warn!("[web] token endpoint POST failed (grant={grant}, url={token_url}): {}", describe_reqwest_err(&e));
            return (
                StatusCode::BAD_GATEWAY,
                Json(ErrorBody { error: format!("token request failed: {e}") }),
            )
                .into_response();
        }
    };
    let status = StatusCode::from_u16(resp.status().as_u16())
        .unwrap_or(StatusCode::BAD_GATEWAY);
    let body = resp.text().await.unwrap_or_default();
    (
        status,
        [(axum::http::header::CONTENT_TYPE, "application/json")],
        body,
    )
        .into_response()
}

/// GET /map/people — GeoJSON of who & what is where, for the family map's live
/// people layer. Bearer-validated against the OIDC issuer, then hard-gated on
/// the `map_allowed` user_id allowlist (server-side enforcement; the auth
/// `map_family` role gates the front-end). Stale fixes are omitted by the
/// engine, so a marker means a genuinely-recent position.
async fn handle_map_people(State(state): State<AppState>, headers: HeaderMap) -> Response {
    let Some(engine) = state.transport.presence.clone() else {
        return (
            StatusCode::NOT_FOUND,
            Json(ErrorBody { error: "map presence disabled".into() }),
        )
            .into_response();
    };
    if let Err(resp) = state.transport.authorize_map(&headers).await {
        return resp;
    }

    match engine.snapshot().await {
        Ok(snap) => Json(engine.geojson(&snap)).into_response(),
        Err(e) => {
            warn!("[web] /map/people snapshot failed: {e:#}");
            (
                StatusCode::BAD_GATEWAY,
                Json(ErrorBody { error: format!("presence error: {e}") }),
            )
                .into_response()
        }
    }
}

/// GET /map/pins — GeoJSON of custom dropped places. Same allowlist gate as
/// `/map/people`.
async fn handle_pins_list(State(state): State<AppState>, headers: HeaderMap) -> Response {
    let Some(store) = state.transport.pins.clone() else {
        return (
            StatusCode::NOT_FOUND,
            Json(ErrorBody { error: "map pins disabled".into() }),
        )
            .into_response();
    };
    if let Err(resp) = state.transport.authorize_map(&headers).await {
        return resp;
    }
    match store.list().await {
        Ok(pins) => Json(crate::map_pins::PinStore::geojson(&pins)).into_response(),
        Err(e) => {
            warn!("[web] /map/pins list failed: {e:#}");
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(ErrorBody { error: format!("pins error: {e}") }),
            )
                .into_response()
        }
    }
}

/// POST /map/pins — drop a new pin. `created_by` is the authenticated user, not
/// the body. Validates the label and coordinate ranges.
async fn handle_pins_create(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(new): Json<crate::map_pins::NewPin>,
) -> Response {
    let Some(store) = state.transport.pins.clone() else {
        return (
            StatusCode::NOT_FOUND,
            Json(ErrorBody { error: "map pins disabled".into() }),
        )
            .into_response();
    };
    let user_id = match state.transport.authorize_map(&headers).await {
        Ok(u) => u,
        Err(resp) => return resp,
    };

    let label = new.label.trim();
    if label.is_empty() || label.chars().count() > 80 {
        return (
            StatusCode::BAD_REQUEST,
            Json(ErrorBody { error: "label must be 1–80 characters".into() }),
        )
            .into_response();
    }
    if !(-90.0..=90.0).contains(&new.lat) || !(-180.0..=180.0).contains(&new.lon) {
        return (
            StatusCode::BAD_REQUEST,
            Json(ErrorBody { error: "lat/lon out of range".into() }),
        )
            .into_response();
    }

    match store.create(&new, &user_id).await {
        Ok(pin) => {
            info!("[web] /map/pins created #{} '{}' by {user_id}", pin.id, pin.label);
            (StatusCode::CREATED, Json(pin)).into_response()
        }
        Err(e) => {
            warn!("[web] /map/pins create failed: {e:#}");
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(ErrorBody { error: format!("pins error: {e}") }),
            )
                .into_response()
        }
    }
}

/// DELETE /map/pins/{id} — remove a pin. Any allowlisted user may delete (the
/// family map is shared); 404 if it's already gone.
async fn handle_pins_delete(
    State(state): State<AppState>,
    headers: HeaderMap,
    axum::extract::Path(id): axum::extract::Path<i64>,
) -> Response {
    let Some(store) = state.transport.pins.clone() else {
        return (
            StatusCode::NOT_FOUND,
            Json(ErrorBody { error: "map pins disabled".into() }),
        )
            .into_response();
    };
    let user_id = match state.transport.authorize_map(&headers).await {
        Ok(u) => u,
        Err(resp) => return resp,
    };
    match store.delete(id).await {
        Ok(true) => {
            info!("[web] /map/pins deleted #{id} by {user_id}");
            StatusCode::NO_CONTENT.into_response()
        }
        Ok(false) => (
            StatusCode::NOT_FOUND,
            Json(ErrorBody { error: "no such pin".into() }),
        )
            .into_response(),
        Err(e) => {
            warn!("[web] /map/pins delete failed: {e:#}");
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(ErrorBody { error: format!("pins error: {e}") }),
            )
                .into_response()
        }
    }
}

async fn handle_chat(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<ChatRequest>,
) -> Response {
    // Extract bearer token.
    let auth = headers
        .get(axum::http::header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    let token = auth.strip_prefix("Bearer ").unwrap_or("").trim();
    if token.is_empty() {
        return (
            StatusCode::UNAUTHORIZED,
            Json(ErrorBody { error: "missing bearer token".into() }),
        )
            .into_response();
    }

    let info = match state.transport.validate_bearer(token).await {
        Ok(i) => i,
        Err(e) => {
            warn!("[web] bearer rejected: {e:#}");
            return (
                StatusCode::UNAUTHORIZED,
                Json(ErrorBody { error: format!("token rejected: {e}") }),
            )
                .into_response();
        }
    };

    let body = req.message.trim().to_string();
    if body.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(ErrorBody { error: "empty message".into() }),
        )
            .into_response();
    }

    // Resolve the OIDC subject to a canonical user. On a hit the web user gets
    // their real role + per-user profile (the role filter and memory both key
    // off the canonical user_id); on a miss they stay as name/sub and resolve
    // to role `unknown` through the existing chain.
    let (sender, identity) = match state.transport.user_registry.by_oidc_subject(&info.sub).await {
        Ok(Some(u)) => (u.user_id.clone(), u.user_id),
        Ok(None) => {
            let s = info.name.clone().unwrap_or_else(|| info.sub.clone());
            (s, info.sub.clone())
        }
        Err(e) => {
            warn!("[web] user_registry oidc lookup failed for {}: {e}", info.sub);
            let s = info.name.clone().unwrap_or_else(|| info.sub.clone());
            (s, info.sub.clone())
        }
    };
    let channel_id = WebTransport::channel_for(&identity);
    let (tx_reply, rx_reply) = oneshot::channel::<String>();
    {
        let mut pending = state.transport.pending.lock().await;
        pending.entry(channel_id.clone()).or_default().push_back(tx_reply);
    }

    let msg = IncomingMessage {
        transport: TRANSPORT_ID.to_string(),
        channel_id: channel_id.clone(),
        sender,
        body,
        event_id: None,
        image_data: None,
        audio_data: None,
        file_data: None,
        thread_root_event_id: None,
        system_prompt_addendum: None,
        persona: None,
    };

    if let Err(e) = state.tx.send(msg).await {
        // Drop just the sender we enqueued (pop_back), not the whole channel.
        let mut pending = state.transport.pending.lock().await;
        if let Some(q) = pending.get_mut(&channel_id) {
            q.pop_back();
            if q.is_empty() {
                pending.remove(&channel_id);
            }
        }
        warn!("[web] bot mpsc send failed: {e:#}");
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(ErrorBody { error: "bot unavailable".into() }),
        )
            .into_response();
    }

    let reply = match tokio::time::timeout(
        Duration::from_secs(PENDING_TIMEOUT_SECS),
        rx_reply,
    )
    .await
    {
        Ok(Ok(text)) => text,
        Ok(Err(_)) => {
            warn!("[web] reply oneshot dropped without value for {channel_id}");
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(ErrorBody { error: "bot dropped reply".into() }),
            )
                .into_response();
        }
        Err(_) => {
            // Pop our (oldest) sender so a later reply doesn't fire a dead one
            // and strand the next request.
            let mut pending = state.transport.pending.lock().await;
            if let Some(q) = pending.get_mut(&channel_id) {
                q.pop_front();
                if q.is_empty() {
                    pending.remove(&channel_id);
                }
            }
            return (
                StatusCode::GATEWAY_TIMEOUT,
                Json(ErrorBody { error: "bot reply timed out".into() }),
            )
                .into_response();
        }
    };

    Json(ChatResponse { reply, channel_id }).into_response()
}
