//! Alertmanager webhook receiver.
//!
//! Accepts Prometheus Alertmanager webhook POSTs and relays a formatted
//! summary to the Matrix ops room via the existing (E2EE-capable) transport.
//! This is the Matrix delivery path for the infra-monitoring stack
//! (project_infra_monitoring): Alertmanager → here → ops room. HA delivery is a
//! separate, direct Alertmanager→HA webhook.
//!
//! Reuses Muninn's running Matrix identity/device so alerts decrypt in the same
//! room as heartbeats — a separate process can't share the matrix-sdk store.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::{
    extract::State,
    http::{HeaderMap, StatusCode},
    routing::{get, post},
    Json, Router,
};
use serde_json::Value;
use tokio::task::JoinHandle;
use tracing::{error, info, warn};

use crate::config::RemediationConfig;
use crate::transport::Transport;

#[derive(Clone)]
struct AmState {
    transport: Arc<dyn Transport>,
    room_id: String,
    /// Bearer token required in the Authorization header. Empty = no auth
    /// (LAN-trust mode), matching the voice transport's shared-secret pattern.
    token: String,
    /// Auto-remediation actions matched by firing alertname.
    remediation: Arc<Vec<RemediationConfig>>,
    /// Last-run instant per remediation alertname, for cooldown enforcement.
    cooldowns: Arc<Mutex<HashMap<String, Instant>>>,
}

/// Spawn the Alertmanager webhook server. Binds `0.0.0.0:<port>` so the k8s
/// cluster can reach it over the LAN at this host's address.
pub fn spawn_alertmanager_server(
    port: u16,
    bearer_token: String,
    room_id: String,
    transport: Arc<dyn Transport>,
    remediation: Vec<RemediationConfig>,
) -> JoinHandle<()> {
    tokio::spawn(async move {
        if !remediation.is_empty() {
            info!(
                "Alertmanager auto-remediation enabled for: {}",
                remediation
                    .iter()
                    .map(|r| r.alertname.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            );
        }
        let state = AmState {
            transport,
            room_id,
            token: bearer_token,
            remediation: Arc::new(remediation),
            cooldowns: Arc::new(Mutex::new(HashMap::new())),
        };
        let app = Router::new()
            .route("/health", get(|| async { "ok" }))
            .route("/hooks/alertmanager", post(handle_webhook))
            .with_state(state);

        let addr = format!("0.0.0.0:{port}");
        info!("Alertmanager webhook listening on http://{addr}/hooks/alertmanager");

        let listener = match tokio::net::TcpListener::bind(&addr).await {
            Ok(l) => l,
            Err(e) => {
                error!("Failed to bind alertmanager server on {addr}: {e}");
                return;
            }
        };
        axum::serve(listener, app).await.ok();
    })
}

async fn handle_webhook(
    State(state): State<AmState>,
    headers: HeaderMap,
    Json(payload): Json<Value>,
) -> (StatusCode, &'static str) {
    if !state.token.is_empty() {
        let authorized = headers
            .get("authorization")
            .and_then(|v| v.to_str().ok())
            .map(|v| v.strip_prefix("Bearer ").unwrap_or(v) == state.token)
            .unwrap_or(false);
        if !authorized {
            warn!("Alertmanager webhook: unauthorized request rejected");
            return (StatusCode::UNAUTHORIZED, "unauthorized");
        }
    }

    let mut msg = format_alerts(&payload);
    if msg.is_empty() {
        return (StatusCode::OK, "ok");
    }

    // Run any auto-remediation actions whose alertname matches a firing alert,
    // and append their outcome to the Matrix message. Fail-safe: a remediation
    // error never changes the webhook's 200 — it's reported, not fatal.
    let notes = run_remediations(&payload, &state).await;
    if !notes.is_empty() {
        msg.push_str("\n\n");
        msg.push_str(&notes.join("\n"));
    }

    match state.transport.send_message(&state.room_id, &msg, None).await {
        Ok(_) => (StatusCode::OK, "ok"),
        Err(e) => {
            error!(
                "Alertmanager webhook: failed to post to {}: {e:?}",
                state.room_id
            );
            (StatusCode::INTERNAL_SERVER_ERROR, "send failed")
        }
    }
}

/// For each firing alert whose `alertname` matches a configured remediation,
/// run its command (once per webhook, rate-limited by `cooldown_secs`) and
/// return a Matrix note line per attempt. Read-only on the payload; never
/// panics out — all errors become reported notes.
async fn run_remediations(payload: &Value, state: &AmState) -> Vec<String> {
    let mut notes = Vec::new();
    if state.remediation.is_empty() {
        return notes;
    }
    let alerts = match payload.get("alerts").and_then(|a| a.as_array()) {
        Some(a) => a,
        None => return notes,
    };

    let mut handled: Vec<String> = Vec::new();
    for a in alerts {
        if a.get("status").and_then(|s| s.as_str()) != Some("firing") {
            continue;
        }
        let name = match a
            .get("labels")
            .and_then(|l| l.get("alertname"))
            .and_then(|v| v.as_str())
        {
            Some(n) => n,
            None => continue,
        };
        if handled.iter().any(|h| h == name) {
            continue; // one run per alertname per webhook
        }
        let rem = match state.remediation.iter().find(|r| r.alertname == name) {
            Some(r) => r,
            None => continue,
        };
        handled.push(name.to_string());

        // Cooldown: skip (and don't bump the timer) if we ran too recently.
        let cooldown = Duration::from_secs(rem.cooldown_secs.unwrap_or(300));
        {
            let mut cd = match state.cooldowns.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(), // poisoned: recover, this map is best-effort
            };
            if let Some(last) = cd.get(name) {
                if last.elapsed() < cooldown {
                    let left = cooldown.saturating_sub(last.elapsed());
                    info!("Remediation '{name}' within cooldown ({left:?} left) — skipping");
                    continue;
                }
            }
            cd.insert(name.to_string(), Instant::now());
        }

        let desc = rem
            .description
            .clone()
            .unwrap_or_else(|| format!("remediate {name}"));
        info!("Running auto-remediation '{name}': {desc}");
        notes.push(run_one_remediation(rem, &desc).await);
    }
    notes
}

/// Run a single remediation command (argv, no shell) with a 20s timeout and
/// return a one-line Matrix note describing the outcome.
async fn run_one_remediation(rem: &RemediationConfig, desc: &str) -> String {
    if rem.command.is_empty() {
        return format!("🔧 Auto-remediation `{}`: misconfigured (empty command)", rem.alertname);
    }
    let mut cmd = tokio::process::Command::new(&rem.command[0]);
    cmd.args(&rem.command[1..]);
    cmd.stdin(std::process::Stdio::null());

    match tokio::time::timeout(Duration::from_secs(20), cmd.output()).await {
        Ok(Ok(out)) if out.status.success() => {
            info!("Remediation '{}' succeeded", rem.alertname);
            format!("🔧 Auto-remediation: {desc} → ✅ done")
        }
        Ok(Ok(out)) => {
            let code = out
                .status
                .code()
                .map(|c| c.to_string())
                .unwrap_or_else(|| "signal".into());
            let stderr = String::from_utf8_lossy(&out.stderr);
            let snippet: String = stderr.trim().chars().take(160).collect();
            warn!("Remediation '{}' exited {code}: {}", rem.alertname, stderr.trim());
            format!("🔧 Auto-remediation: {desc} → ⚠️ exit {code} ({snippet})")
        }
        Ok(Err(e)) => {
            warn!("Remediation '{}' failed to spawn: {e}", rem.alertname);
            format!("🔧 Auto-remediation: {desc} → ❌ spawn error: {e}")
        }
        Err(_) => {
            warn!("Remediation '{}' timed out after 20s", rem.alertname);
            format!("🔧 Auto-remediation: {desc} → ⏱️ timed out (20s)")
        }
    }
}

/// Render an Alertmanager v4 webhook payload into a Matrix markdown message.
/// Returns an empty string when there are no alerts to report.
fn format_alerts(payload: &Value) -> String {
    let alerts = match payload.get("alerts").and_then(|a| a.as_array()) {
        Some(a) if !a.is_empty() => a,
        _ => return String::new(),
    };

    let firing = alerts
        .iter()
        .filter(|a| a.get("status").and_then(|s| s.as_str()) == Some("firing"))
        .count();
    let resolved = alerts.len() - firing;

    let mut header_parts = Vec::new();
    if firing > 0 {
        header_parts.push(format!("🔴 {firing} firing"));
    }
    if resolved > 0 {
        header_parts.push(format!("✅ {resolved} resolved"));
    }

    let mut lines = vec![format!("**Infra alert** — {}", header_parts.join(", "))];

    for a in alerts {
        let status = a.get("status").and_then(|s| s.as_str()).unwrap_or("firing");
        let labels = a.get("labels");
        let ann = a.get("annotations");

        let name = labels
            .and_then(|l| l.get("alertname"))
            .and_then(|v| v.as_str())
            .unwrap_or("alert");
        let severity = labels
            .and_then(|l| l.get("severity"))
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let instance = labels
            .and_then(|l| l.get("instance"))
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let summary = ann
            .and_then(|x| x.get("summary"))
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let description = ann
            .and_then(|x| x.get("description"))
            .and_then(|v| v.as_str())
            .unwrap_or("");
        // Identifying labels for "which object?" — systemd unit (`name`) / k8s pod.
        let unit = labels
            .and_then(|l| l.get("name"))
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let pod = labels
            .and_then(|l| l.get("pod"))
            .and_then(|v| v.as_str())
            .unwrap_or("");

        let emoji = if status == "resolved" {
            "✅"
        } else {
            match severity {
                "critical" => "🔴",
                "warning" => "🟠",
                "info" => "🔵",
                _ => "⚠️",
            }
        };

        let mut line = format!("\n{emoji} **{name}**");
        if !severity.is_empty() {
            line.push_str(&format!(" ({severity})"));
        }
        if status == "resolved" {
            line.push_str(" — RESOLVED");
        }
        // `description` carries the label-interpolated detail (e.g. WHICH systemd
        // unit / pod) — `summary` is only a short generic title. Prefer description.
        let detail = if !description.is_empty() { description } else { summary };
        if !detail.is_empty() {
            line.push_str(&format!("\n{detail}"));
        }
        // Identifier line: instance + the most specific object label, so even a
        // terse alert says which service/pod (only when not already in `detail`).
        let mut id_parts: Vec<String> = Vec::new();
        if !instance.is_empty() {
            id_parts.push(format!("`{instance}`"));
        }
        for (lbl, val) in [("service", unit), ("pod", pod)] {
            if !val.is_empty() && !detail.contains(val) {
                id_parts.push(format!("{lbl} `{val}`"));
            }
        }
        if !id_parts.is_empty() {
            line.push_str(&format!("\n{}", id_parts.join(" · ")));
        }
        lines.push(line);
    }

    lines.join("\n")
}
