//! `code_task` tool — delegate a coding task to the Huginn agent over NATS.
//!
//! Muninn is the conversational skin; Huginn is the coding hands. This tool
//! publishes a job onto the JetStream work-queue and returns immediately —
//! Huginn (running where Oz's repos live) pulls it, builds an agent for the
//! named workspace, works the task under its own safety judge, and publishes the
//! result back to a per-job reply subject. A spawned waiter listens on that
//! subject and posts the outcome back into the room when Huginn finishes. So
//! "hey Muninn, fix the login bug in dlejos" from the phone → a ping when done.
//!
//! Muninn never SSHes the build box or learns where Huginn runs; it only speaks
//! NATS. Admin-only (coding tasks mutate repos). The reply-waiter state is in
//! memory — a Muninn restart loses the pending ping (the job still completes on
//! Huginn's side), same trade-off as `media_request`.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use async_trait::async_trait;
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::json;
use tracing::{info, warn};

use super::{FunctionDefinition, Tool, ToolContext, ToolDefinition};
use crate::hermes_feed;
use crate::identity::UserRegistry;
use crate::transport::Transport;

/// How long the waiter listens for Huginn's result before giving up the ping.
const REPLY_TIMEOUT_SECS: u64 = 1800; // 30 min

/// Process-local sequence for unique-per-call reply subjects.
static SEQ: AtomicU64 = AtomicU64::new(0);

#[derive(Deserialize)]
struct Args {
    /// Workspace/repo name (resolved by the worker under its workspaces_root).
    workspace: String,
    /// The coding task, in natural language.
    task: String,
    /// Set true for a brand-new standalone artifact not tied to an existing repo
    /// (Huginn creates the workspace). False (default) = an existing repo, which
    /// Huginn refuses if the name is unknown — the guard that catches a typo'd
    /// repo name instead of silently building in an empty dir.
    #[serde(default)]
    create_workspace: bool,
}

/// The job envelope published to the work-queue (matches Huginn's `worker::Job`).
#[derive(Serialize)]
struct Job<'a> {
    id: &'a str,
    workspace: &'a str,
    task: &'a str,
    reply_subject: &'a str,
    /// Subject Huginn publishes progress events to (started/highlight/review/…).
    events_subject: &'a str,
    /// Subject Huginn listens on for mid-task steering messages.
    steer_subject: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    token: Option<&'a str>,
    /// Ask the worker to create the workspace if it doesn't exist yet (ad-hoc
    /// artifact path). Old workers ignore the unknown field; new ones default it
    /// false, so an existing-repo job is unaffected.
    create_workspace: bool,
}

/// Huginn's result envelope (matches Huginn's `worker::JobResult`).
#[derive(Deserialize)]
struct JobResult {
    #[serde(default)]
    ok: bool,
    /// Structured outcome: "done" | "partial" | "blocked" | "failed" (empty from
    /// an old worker → fall back to `ok`).
    #[serde(default)]
    outcome: String,
    #[serde(default)]
    summary: String,
    #[serde(default)]
    report: Option<Report>,
    #[serde(default)]
    error: Option<String>,
}

/// Huginn's structured job report (matches Huginn's `report::JobReport`).
#[derive(Deserialize, Default)]
#[serde(default)]
struct Report {
    outcome: String,
    summary: String,
    files_touched: Vec<String>,
    verification: String,
    needs_from_user: String,
}

/// A progress event Huginn publishes on the job's events subject.
#[derive(Deserialize)]
struct ProgressEvent {
    #[serde(default)]
    kind: String,
    #[serde(default)]
    text: String,
}

/// Render Huginn's result as the room message: outcome-first, with what was
/// verified (or honestly: what wasn't) and what's still needed.
fn render_result(workspace: &str, job_id: &str, r: &JobResult) -> String {
    let outcome = if r.outcome.is_empty() {
        if r.ok { "done" } else { "failed" }.to_string()
    } else {
        r.outcome.clone()
    };
    let (icon, verb) = match outcome.as_str() {
        "done" => ("✅", "finished"),
        "partial" => ("⚠️", "made partial progress on"),
        "blocked" => ("🚫", "is blocked on"),
        _ => ("❌", "failed"),
    };
    let mut text = format!("{icon} Huginn {verb} the task in `{workspace}` (job {job_id})");
    let summary = r
        .report
        .as_ref()
        .map(|rep| rep.summary.clone())
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| r.summary.clone());
    if !summary.trim().is_empty() {
        text.push_str(&format!(":\n\n{}", summary.trim()));
    }
    if let Some(rep) = &r.report {
        if !rep.files_touched.is_empty() {
            text.push_str(&format!("\n\n📄 {}", rep.files_touched.join(", ")));
        }
        if !rep.verification.trim().is_empty() {
            text.push_str(&format!("\n🔎 verified: {}", rep.verification.trim()));
        } else if outcome == "done" {
            text.push_str("\n🔎 (no verification was recorded)");
        }
        if !rep.needs_from_user.trim().is_empty() {
            text.push_str(&format!("\n🙋 needs from you: {}", rep.needs_from_user.trim()));
        }
    }
    if let Some(e) = &r.error {
        text.push_str(&format!("\n\nError: {e}"));
    }
    text
}

pub struct CodeTaskTool {
    nats_url: String,
    subject: String,
    token: Option<String>,
    reg: Arc<UserRegistry>,
    /// Transport used to post the result back to the originating room.
    transport: Option<Arc<dyn Transport>>,
}

impl CodeTaskTool {
    pub fn new(
        nats_url: impl Into<String>,
        subject: impl Into<String>,
        token: Option<String>,
        reg: Arc<UserRegistry>,
        transport: Option<Arc<dyn Transport>>,
    ) -> Self {
        Self {
            nats_url: nats_url.into(),
            subject: subject.into(),
            token,
            reg,
            transport,
        }
    }
}

#[async_trait]
impl Tool for CodeTaskTool {
    fn name(&self) -> &str {
        "code_task"
    }

    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            tool_type: "function".to_string(),
            function: FunctionDefinition {
                name: "code_task".to_string(),
                description: "Delegate a software-engineering task to Huginn, the coding agent that \
builds, runs, and tests code on a separate build server. Use it for BOTH: (a) changes inside one of \
Oz's existing repos/projects (e.g. dlejos, dlejos-carrier, arcad-dashboard, huginn-test) — feature, \
bugfix, refactor, tests; AND (b) any brand-new standalone artifact the user wants to keep or run — a \
script, a small app, an HTML/canvas demo, a visualization page. \
\
RULE: if the task produces a runnable file/app/feature, it goes to Huginn. Do NOT hand-write that \
code yourself with shell, code_run, or the file tools — those write to THIS machine where the user \
can't easily run or find it (e.g. a stranded file in an uploads folder). The ONLY thing that stays \
out of Huginn is a tiny throwaway snippet you paste inline purely to illustrate a point. \
\
For an existing repo: pass its name as `workspace` and leave `create_workspace` false — Huginn refuses \
an unknown name, which catches a typo instead of building in the void. So do NOT invent a repo name; \
if you're unsure a repo exists, ask. For a brand-new standalone artifact with no existing repo: pick a \
short kebab-case `workspace` slug describing it (e.g. 'car-animation-demo') and set `create_workspace` \
true — Huginn creates that workspace and keeps the artifact there. \
\
Those repos and the build server are NOT on this machine — never use shell, code_run, or the file \
tools to look for or edit them (you will not find them and will waste turns). \
\
Huginn works autonomously (own editor, build/test, code review) and may take several minutes; this \
returns right away with a hand-off confirmation, and the final result is posted back to this room \
when Huginn finishes. \
\
FOLLOWING UP ON A JOB: a job's result is delivered to THIS room automatically the moment Huginn \
finishes — there is nothing to poll, fetch, or look up. If the user asks whether a job is done or \
what it found, answer from THIS conversation (the result, if ready, is already here; if you don't \
see one yet, it is still running). NEVER use shell, find, code_run, or the file tools to hunt for \
job files, job status, results, or repos (they are not on this host — you will only loop and fail), \
and do NOT call code_task again just to 're-check' a job that already ran."
                    .to_string(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "workspace": {
                            "type": "string",
                            "description": "The repository/workspace name to work in, e.g. 'dlejos' or 'huginn'."
                        },
                        "task": {
                            "type": "string",
                            "description": "The coding task in plain language, with enough detail for an engineer to act on (what to change and where, the desired behavior, any constraints)."
                        },
                        "create_workspace": {
                            "type": "boolean",
                            "description": "True only for a brand-new standalone artifact with no existing repo (Huginn creates the workspace named by `workspace`). False (default) for an existing repo — Huginn refuses an unknown name, catching typos. Default false."
                        }
                    },
                    "required": ["workspace", "task"]
                }),
            },
        }
    }

    async fn execute(&self, arguments: &str, ctx: &ToolContext) -> Result<String> {
        // Defensive admin gate (also enforced at the registry visibility layer).
        let role = crate::tools::agent::resolve_role(&self.reg, &ctx.sender).await;
        if role != "admin" {
            return Ok(
                "Access denied: delegating coding tasks to Huginn is owner-only. Let Oz know if you'd like a change made.".to_string(),
            );
        }

        let args: Args = serde_json::from_str(arguments).context("parsing code_task arguments")?;
        if args.workspace.trim().is_empty() || args.task.trim().is_empty() {
            return Ok("I need both a workspace name (an existing repo, or a short slug for a new standalone artifact) and a task description to hand off to Huginn.".to_string());
        }

        let id = gen_id();
        let reply = format!("huginn.reply.{id}");
        let events = format!("huginn.events.{id}");
        let steer = format!("huginn.steer.{id}");

        // Connect and subscribe to the reply + events subjects BEFORE publishing,
        // so we can't miss a fast worker that replies before our subscriptions exist.
        let client = async_nats::connect(&self.nats_url)
            .await
            .with_context(|| format!("connecting to NATS at {}", self.nats_url))?;
        let sub = client
            .subscribe(reply.clone())
            .await
            .context("subscribing to Huginn reply subject")?;
        let events_sub = client
            .subscribe(events.clone())
            .await
            .context("subscribing to Huginn events subject")?;

        let job = Job {
            id: &id,
            workspace: &args.workspace,
            task: &args.task,
            reply_subject: &reply,
            events_subject: &events,
            steer_subject: &steer,
            token: self.token.as_deref(),
            create_workspace: args.create_workspace,
        };
        let body = serde_json::to_vec(&job).context("serializing job")?;
        client
            .publish(self.subject.clone(), body.into())
            .await
            .context("publishing job to work-queue")?;
        let _ = client.flush().await;
        info!(
            "code_task: delegated job {id} (workspace '{}', create={}) to Huginn",
            args.workspace, args.create_workspace
        );

        // Tell the Hermes console a child run started, so it opens an interactive
        // Huginn child tab keyed to this job. `child_thread` is the job id —
        // Huginn's own feed keys its events to the same id, so the tab fills with
        // Huginn's live progress. Best-effort: dropped if Hermes isn't listening.
        let child_task = format!("[{}] {}", args.workspace, args.task);
        let spawn = hermes_feed::spawn_child(
            &id,
            Some(ctx.channel_id.clone()),
            &id,
            "huginn/coder",
            &child_task,
        );
        hermes_feed::publish(&client, &hermes_feed::hermes_subject(), &spawn).await;
        let _ = client.flush().await;

        // Spawn the waiter: hold the connection + subscriptions open until Huginn
        // replies (or we time out). Progress events are relayed to the room live
        // (capped so a chatty job can't flood Matrix); the final reply is rendered
        // outcome-first from the structured report.
        let transport = self.transport.clone();
        let channel = ctx.channel_id.clone();
        let workspace = args.workspace.clone();
        let job_id = id.clone();
        tokio::spawn(async move {
            const MAX_PROGRESS_RELAYS: usize = 25;
            let mut sub = sub;
            let mut events_sub = events_sub;
            let mut relayed = 0usize;
            let deadline = tokio::time::Instant::now() + Duration::from_secs(REPLY_TIMEOUT_SECS);
            let post = |t: Option<Arc<dyn Transport>>, ch: String, text: String| async move {
                if let Some(t) = t {
                    if !ch.is_empty() {
                        // Matrix rejects events over ~64KB (M_TOO_LARGE); a long
                        // Huginn report (markdown expands further as HTML) can
                        // cross that and be dropped whole. Cap it so the result
                        // is delivered (truncated) rather than lost.
                        let text = cap_for_matrix(&text);
                        if let Err(e) = t.send_message(&ch, &text, None).await {
                            // {e:#} prints the full anyhow chain (the real
                            // matrix-sdk cause), not just the outer wrapper.
                            warn!("code_task: failed to post to {ch}: {e:#}");
                        }
                    }
                }
            };
            let text = loop {
                tokio::select! {
                    received = sub.next() => break match received {
                        Some(msg) => match serde_json::from_slice::<JobResult>(&msg.payload) {
                            Ok(r) => render_result(&workspace, &job_id, &r),
                            Err(e) => format!(
                                "Huginn replied about `{workspace}` (job {job_id}) but I couldn't read the result: {e}"
                            ),
                        },
                        None => format!(
                            "Huginn's reply channel for `{workspace}` (job {job_id}) closed with no result."
                        ),
                    },
                    ev = events_sub.next() => {
                        let Some(msg) = ev else { continue };
                        let Ok(ev) = serde_json::from_slice::<ProgressEvent>(&msg.payload) else { continue };
                        // "done"/"result" arrive via the reply too; "started" is
                        // redundant with the hand-off message we already posted.
                        let relay = matches!(ev.kind.as_str(), "highlight" | "notice" | "review" | "resumed")
                            && !ev.text.trim().is_empty();
                        if relay && relayed < MAX_PROGRESS_RELAYS {
                            relayed += 1;
                            let line = format!("🛠 huginn `{workspace}`: {}", ev.text.trim());
                            post(transport.clone(), channel.clone(), line).await;
                        }
                    }
                    _ = tokio::time::sleep_until(deadline) => break format!(
                        "⏳ Huginn is still working on `{workspace}` (job {job_id}) after {} minutes — I've stopped waiting; ask me to check on it later.",
                        REPLY_TIMEOUT_SECS / 60
                    ),
                }
            };
            post(transport, channel, text).await;
            // Keep the connection alive for the subscriptions' lifetime.
            drop(client);
        });

        Ok(format!(
            "Handed off to Huginn (job {id}) on workspace `{}`. It's working autonomously now — progress and the final result will be posted here. If Oz wants to adjust the work mid-flight, call code_task_steer with job_id \"{id}\".",
            args.workspace
        ))
    }
}

/// Cap a message to a Matrix-safe size. Matrix rejects events whose JSON
/// exceeds ~64KB (M_TOO_LARGE); a verbose Huginn report — or its HTML-expanded
/// markdown — can cross that and get dropped entirely instead of delivered.
/// Truncate on a char boundary well under the limit and flag it.
fn cap_for_matrix(text: &str) -> String {
    const MAX: usize = 16_000; // plain-text budget; leaves headroom for HTML body
    if text.len() <= MAX {
        return text.to_string();
    }
    let mut end = MAX;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    format!(
        "{}\n\n…(truncated — full result is in Huginn's worker log)",
        &text[..end]
    )
}

/// A short, unique-enough job id: wall-clock nanos + a process-local counter.
fn gen_id() -> String {
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    format!("{nanos:x}{n:x}")
}

/// `code_task_steer` — redirect a Huginn job already in flight. Publishes a
/// steering message onto the job's steer subject; Huginn folds it into the
/// agent's conversation at its next model step (same mechanism as typing into
/// the TUI mid-turn). Admin-only, like code_task itself.
pub struct CodeTaskSteerTool {
    nats_url: String,
    token: Option<String>,
    reg: Arc<UserRegistry>,
}

impl CodeTaskSteerTool {
    pub fn new(nats_url: impl Into<String>, token: Option<String>, reg: Arc<UserRegistry>) -> Self {
        Self { nats_url: nats_url.into(), token, reg }
    }
}

#[derive(Deserialize)]
struct SteerArgs {
    job_id: String,
    message: String,
}

#[async_trait]
impl Tool for CodeTaskSteerTool {
    fn name(&self) -> &str {
        "code_task_steer"
    }

    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            tool_type: "function".to_string(),
            function: FunctionDefinition {
                name: "code_task_steer".to_string(),
                description: "Send a mid-flight course correction to a Huginn coding job that is \
currently running (started earlier with code_task — use the job id from its hand-off message). \
The message is folded into the working agent's context at its next step: narrowing scope, adding a \
constraint, pointing at the right file, or telling it to wrap up. This does NOT start new work and \
cannot reach a job that already finished."
                    .to_string(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "job_id": {
                            "type": "string",
                            "description": "The Huginn job id (from the code_task hand-off message)."
                        },
                        "message": {
                            "type": "string",
                            "description": "The steering instruction, in plain language."
                        }
                    },
                    "required": ["job_id", "message"]
                }),
            },
        }
    }

    async fn execute(&self, arguments: &str, ctx: &ToolContext) -> Result<String> {
        let role = crate::tools::agent::resolve_role(&self.reg, &ctx.sender).await;
        if role != "admin" {
            return Ok("Access denied: steering Huginn jobs is owner-only.".to_string());
        }
        let args: SteerArgs = serde_json::from_str(arguments).context("parsing code_task_steer arguments")?;
        let job_id: String = args.job_id.chars().filter(|c| c.is_ascii_alphanumeric()).collect();
        if job_id.is_empty() || args.message.trim().is_empty() {
            return Ok("I need the Huginn job id and a steering message.".to_string());
        }
        let client = async_nats::connect(&self.nats_url)
            .await
            .with_context(|| format!("connecting to NATS at {}", self.nats_url))?;
        let body = serde_json::to_vec(&json!({
            "token": self.token,
            "message": args.message,
        }))
        .context("serializing steer message")?;
        client
            .publish(format!("huginn.steer.{job_id}"), body.into())
            .await
            .context("publishing steer message")?;
        let _ = client.flush().await;
        info!("code_task_steer: steered job {job_id}");
        Ok(format!(
            "Steering sent to Huginn job {job_id} — it will fold the instruction in at its next step."
        ))
    }
}
