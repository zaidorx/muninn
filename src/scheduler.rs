//! Schedule tick worker — fires due cron schedules and delivers results to
//! their originating room+thread. Mirrors the heartbeat worker pattern but
//! reads from the v15 `schedules` table instead of HEARTBEAT.md.

use std::collections::HashMap;
use std::str::FromStr;
use std::sync::Arc;
use std::time::Duration;

use chrono::{DateTime, Utc};
use cron::Schedule as CronSchedule;
use serde_json::json;
use tokio::task::JoinHandle;
use tracing::{debug, error, info, warn};

use crate::memory::Memory;
use crate::tools::{ToolContext, ToolRegistry};
use crate::transport::Transport;

/// Tick interval. 60s = the natural cron resolution; finer wastes wakeups,
/// coarser misses minute-aligned fires.
const TICK_SECS: u64 = 60;

/// Spawn the schedule tick worker.
///
/// `tools` must contain the `agent` tool (the worker dispatches every fire
/// through it). `transports` is the same registry the bot core holds —
/// schedule rows store their `channel_id` and the worker picks the matching
/// transport at delivery time.
pub fn spawn_scheduler_worker(
    memory: Arc<Memory>,
    tools: Arc<ToolRegistry>,
    transports: HashMap<String, Arc<dyn Transport>>,
) -> JoinHandle<()> {
    tokio::spawn(async move {
        info!("Schedule worker started (tick: {TICK_SECS}s)");
        let mut interval = tokio::time::interval(Duration::from_secs(TICK_SECS));
        loop {
            interval.tick().await;

            let now = Utc::now();
            let due = match memory.store.get_due_schedules(&now.to_rfc3339()).await {
                Ok(rows) => rows,
                Err(e) => {
                    error!("Schedule worker: get_due_schedules failed: {e:?}");
                    continue;
                }
            };

            if due.is_empty() {
                continue;
            }
            info!("Schedule worker: {} due schedule(s)", due.len());

            for row in due {
                let memory = memory.clone();
                let tools = tools.clone();
                let transports = transports.clone();
                // Each fire runs in its own task so a slow sub-agent run doesn't
                // delay the rest of the queue past the next tick.
                tokio::spawn(async move {
                    fire_schedule(&memory, &tools, &transports, row).await;
                });
            }
        }
    })
}

/// Run one scheduled task end-to-end: dispatch → deliver result → update row.
async fn fire_schedule(
    memory: &Memory,
    tools: &ToolRegistry,
    transports: &HashMap<String, Arc<dyn Transport>>,
    row: crate::memory::store::ScheduleRecord,
) {
    info!(
        "Firing schedule #{} \"{}\" (cron: {}, fire_count was {})",
        row.id, row.name, row.cron_expr, row.fire_count
    );

    let fired_at = Utc::now();

    // Claim the fire FIRST. Compute the next cron occurrence and advance
    // next_run_at BEFORE running the task, so a long-running task (e.g. minutes
    // of image generation for a Mastodon post) is not re-fired by subsequent
    // 60s ticks while the first run is still in flight. Without this, a 3-minute
    // task fires ~3 extra times. The outcome (last_run_at/last_status) is
    // recorded after the task finishes via record_schedule_result.
    let next_run = match CronSchedule::from_str(&row.cron_expr) {
        Ok(sched) => sched
            .upcoming(Utc)
            .next()
            .unwrap_or_else(|| fired_at + chrono::Duration::hours(1)),
        Err(e) => {
            warn!(
                "Schedule #{}: cron_expr {:?} no longer parses ({e}); advancing by 1h to avoid busy loop",
                row.id, row.cron_expr
            );
            fired_at + chrono::Duration::hours(1)
        }
    };
    if let Err(e) = memory
        .store
        .claim_schedule(row.id, &next_run.to_rfc3339())
        .await
    {
        error!("Failed to claim schedule #{} (may re-fire): {e:?}", row.id);
    }

    let task_args = json!({ "task": row.task.clone() }).to_string();

    // ToolContext for the sub-agent. topic_id from the schedule row routes the
    // delivery into the same Matrix thread the user was in when they created
    // it. on_progress is None because there's no human waiting for breadcrumbs
    // — the scheduler only delivers the final reply.
    let ctx = ToolContext {
        sender: row.sender.clone(),
        channel_id: row.channel_id.clone(),
        topic_id: row.topic_id,
        room: None,
        on_progress: None,
        prefer_quality: false,
    };

    let result = tools.execute("agent", &task_args, &ctx).await;

    let (status, text_to_post) = match result {
        Ok(text) => ("ok".to_string(), text),
        Err(e) => {
            warn!("Schedule #{} fire failed: {e:?}", row.id);
            // Truncated error so it fits in the row's last_status column.
            (format!("error: {}", brief_err(&e)), format!("Scheduled task #{} \"{}\" failed: {}", row.id, row.name, e))
        }
    };

    // Resolve the thread root (if the schedule was tagged with a topic).
    let thread_root = if let Some(tid) = row.topic_id {
        match memory.store.get_topic(tid).await {
            Ok(Some(t)) => t.thread_root_event_id,
            _ => None,
        }
    } else {
        None
    };

    // Deliver via the registered transport for the schedule's channel. We
    // don't know which transport handles that channel without looking it up,
    // but in practice today there's only "matrix" — pick the first.
    if let Some((_id, transport)) = transports.iter().next() {
        let header = format!("⏰ **{}**\n\n", row.name);
        let body = format!("{header}{text_to_post}");
        if let Err(e) = transport
            .send_notice(&row.channel_id, &body, thread_root.as_deref())
            .await
        {
            warn!("Failed to deliver schedule #{} result: {e:?}", row.id);
        }
    } else {
        warn!("Schedule #{} fired but no transport registered — result dropped", row.id);
    }

    // next_run_at was already advanced at the top (claim_schedule). Here we only
    // record the outcome of this fire.
    if let Err(e) = memory
        .store
        .record_schedule_result(row.id, &fired_at.to_rfc3339(), &status)
        .await
    {
        error!("Failed to update schedule #{} bookkeeping: {e:?}", row.id);
    }

    // One-time schedules retire after their single fire. We archive AFTER the
    // task ran (not at claim time) so a crash mid-run leaves the row active and
    // it retries on the next tick rather than silently vanishing. claim_schedule
    // already advanced next_run_at to a future cron occurrence, so there's no
    // re-fire window between the run finishing and this archive.
    if row.run_once {
        if let Err(e) = memory.store.set_schedule_status(row.id, "archived").await {
            error!("Failed to archive one-time schedule #{}: {e:?}", row.id);
        }
    }

    debug!(
        "Schedule #{} done: status={}, next={}",
        row.id,
        status,
        next_run.with_timezone(&chrono_tz::America::Toronto).format("%a %b %-d %-I:%M %p")
    );
    let _ = DateTime::<Utc>::from(fired_at); // silence unused chrono prelude warning
}

/// First-line error text, capped — long error chains balloon last_status.
fn brief_err(e: &anyhow::Error) -> String {
    let s = format!("{e}");
    s.lines()
        .next()
        .unwrap_or("(empty)")
        .chars()
        .take(150)
        .collect()
}
