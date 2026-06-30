//! `self_restart` tool — let Muninn restart its own systemd service cleanly.
//!
//! Needed because durable edits to the base-prompt workspace files (IDENTITY.md,
//! RULES.md, …) are only read at startup, so applying a self-edit requires a
//! bounce. Doing this safely is subtle: the service runs as `coabai-muninn`
//! with `KillMode=mixed`, so a naive in-turn `systemctl restart` would SIGTERM
//! our own MainPID *and* SIGKILL the restart command (it lives in our cgroup),
//! dropping the turn before the reply is sent.
//!
//! Instead we schedule a **detached transient timer** via `systemd-run --user
//! --on-active=<delay>`: it runs `systemctl --user restart coabai-muninn` from
//! systemd's own cgroup a few seconds later, so (a) it survives our death and
//! (b) the current turn's reply flushes first.
//!
//! A persisted loop-guard (runtime_kv `last_self_restart`) refuses a second
//! restart within [`MIN_INTERVAL_SECS`] unless `force` is set — a crash-loop
//! backstop that survives the restart itself. Admin-only (role_allows). Policy
//! on *when* to use it (confirm-first; offer after base-prompt edits) lives in
//! HARNESS.md, not here.

use std::sync::Arc;

use anyhow::{Context, Result};
use async_trait::async_trait;
use chrono::{DateTime, Utc};
use serde::Deserialize;
use serde_json::json;
use tracing::{info, warn};

use super::{FunctionDefinition, Tool, ToolContext, ToolDefinition};
use crate::memory::Memory;

/// systemd user unit name. Overridable via `MUNINN_SERVICE_NAME` for non-default
/// deployments / debugging.
const DEFAULT_SERVICE: &str = "coabai-muninn";
/// Seconds to defer the restart so the current turn's reply is delivered first.
const RESTART_DELAY_SECS: u32 = 5;
/// Minimum gap between self-restarts (loop-guard) unless `force`.
const MIN_INTERVAL_SECS: i64 = 120;
/// runtime_kv key holding the RFC3339 timestamp of the last self-restart.
const LAST_RESTART_KEY: &str = "last_self_restart";

#[derive(Deserialize)]
struct Args {
    /// Short human reason, logged + echoed (e.g. "apply IDENTITY.md change").
    #[serde(default)]
    reason: Option<String>,
    /// Bypass the loop-guard (use only when the owner explicitly insists).
    #[serde(default)]
    force: bool,
}

fn service_name() -> String {
    std::env::var("MUNINN_SERVICE_NAME").unwrap_or_else(|_| DEFAULT_SERVICE.to_string())
}

/// Admin-only. Schedules a detached restart of Muninn's own systemd service.
pub struct SelfRestartTool {
    memory: Arc<Memory>,
}

impl SelfRestartTool {
    pub fn new(memory: Arc<Memory>) -> Self {
        Self { memory }
    }
}

#[async_trait]
impl Tool for SelfRestartTool {
    fn name(&self) -> &str {
        "self_restart"
    }

    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            tool_type: "function".to_string(),
            function: FunctionDefinition {
                name: "self_restart".to_string(),
                description: "Restart your own service to reload your configuration — for example to apply a durable edit you made to a base-prompt file (IDENTITY.md, RULES.md) with `workspace_edit`, which only takes effect on restart. \
A restart interrupts the conversation: in-flight context and any active voice/ephemeral sessions are dropped, and you are back in ~10 seconds. \
Because of that, confirm with the owner before using it unless they just asked you to restart. The restart is deferred a few seconds so your reply is sent first. \
Optional `reason` (logged); `force` bypasses the anti-loop guard. Admin-only."
                    .to_string(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "reason": {
                            "type": "string",
                            "description": "Short reason for the restart, e.g. \"apply IDENTITY.md change\". Logged and echoed."
                        },
                        "force": {
                            "type": "boolean",
                            "description": "Bypass the anti-loop guard that blocks a second restart within ~2 minutes. Only when the owner insists."
                        }
                    }
                }),
            },
        }
    }

    async fn execute(&self, arguments: &str, _ctx: &ToolContext) -> Result<String> {
        let args: Args = serde_json::from_str(arguments)
            .context("Failed to parse self_restart arguments")?;

        // Loop-guard: refuse a rapid second restart unless forced. Persisted, so
        // it survives the restart and blocks a crash-loop where the restarted
        // instance immediately bounces again.
        if !args.force {
            if let Ok(Some(ts)) = self.memory.store.get_kv(LAST_RESTART_KEY).await {
                if let Ok(last) = DateTime::parse_from_rfc3339(&ts) {
                    let age = Utc::now().signed_duration_since(last.with_timezone(&Utc));
                    if age.num_seconds() >= 0 && age.num_seconds() < MIN_INTERVAL_SECS {
                        let secs = age.num_seconds();
                        return Ok(format!(
                            "Holding off — I restarted only {secs}s ago, and I won't bounce again within {MIN_INTERVAL_SECS}s to avoid a loop. \
If you really want it now, ask again with force."
                        ));
                    }
                }
            }
        }

        let svc = service_name();
        let reason = args.reason.as_deref().map(str::trim).filter(|s| !s.is_empty());
        info!("self_restart: scheduling restart of {svc} in {RESTART_DELAY_SECS}s (reason: {:?}, force: {})", reason, args.force);

        // Detached transient timer in systemd's own cgroup — survives our death,
        // fires after the reply flushes.
        let desc = match reason {
            Some(r) => format!("muninn self-restart: {r}"),
            None => "muninn self-restart".to_string(),
        };
        let output = tokio::process::Command::new("systemd-run")
            .args([
                "--user",
                &format!("--on-active={RESTART_DELAY_SECS}"),
                // systemd timers default to AccuracySec=1min, which would let
                // the restart fire up to a minute late. Pin it tight so it
                // actually fires at ~RESTART_DELAY_SECS.
                "--timer-property=AccuracySec=1s",
                "--description",
                &desc,
                "systemctl",
                "--user",
                "restart",
                &svc,
            ])
            .output()
            .await
            .context("failed to invoke systemd-run (is the user systemd manager available?)")?;

        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            warn!("self_restart: systemd-run failed: {stderr}");
            return Err(anyhow::anyhow!(
                "Could not schedule the restart: {}",
                stderr.trim()
            ));
        }

        // Record the attempt only once it's actually scheduled.
        let _ = self
            .memory
            .store
            .set_kv(LAST_RESTART_KEY, &Utc::now().to_rfc3339())
            .await;

        let why = reason.map(|r| format!(" to {r}")).unwrap_or_default();
        Ok(format!(
            "Restart scheduled{why} — I'll go down in about {RESTART_DELAY_SECS} seconds and be back in roughly 10. \
This conversation's short-term context will reset. Tell the user now, in your reply, that you're restarting."
        ))
    }
}
