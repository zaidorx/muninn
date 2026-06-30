use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::Result;
use chrono::Timelike;
use tokio::task::JoinHandle;
use tracing::{debug, error, info, warn};

use crate::config::HeartbeatConfig;
use crate::llm::LlmClient;
use crate::memory::Memory;
use crate::tools::{ToolContext, ToolRegistry};
use crate::transport::Transport;

/// A parsed heartbeat task from HEARTBEAT.md.
#[derive(Debug, Clone)]
struct HeartbeatTask {
    description: String,
    schedule: Schedule,
}

/// How often a task should run.
#[derive(Debug, Clone)]
enum Schedule {
    /// Run every N minutes.
    Every(u64),
    /// Run once daily at a specific hour (local time).
    DailyAt(u32),
}

/// State tracking for when each schedule bucket last ran.
struct ScheduleState {
    last_run: HashMap<String, Instant>,
}

impl ScheduleState {
    fn new() -> Self {
        Self {
            last_run: HashMap::new(),
        }
    }

    fn should_run(&self, key: &str, interval: Duration) -> bool {
        match self.last_run.get(key) {
            Some(last) => last.elapsed() >= interval,
            None => true,
        }
    }

    fn mark_run(&mut self, key: &str) {
        self.last_run.insert(key.to_string(), Instant::now());
    }
}

/// Parse HEARTBEAT.md into structured tasks.
fn parse_heartbeat(content: &str) -> Vec<HeartbeatTask> {
    let mut tasks = Vec::new();
    let mut current_schedule: Option<Schedule> = None;

    for line in content.lines() {
        let trimmed = line.trim();

        // Parse section headers: "## Every 30 minutes", "## Daily at 7:00"
        if trimmed.starts_with("## ") {
            let header = trimmed.trim_start_matches("## ").to_lowercase();
            current_schedule = parse_schedule_header(&header);
            if current_schedule.is_none() {
                debug!("Skipping unrecognized heartbeat section: {}", trimmed);
            }
            continue;
        }

        // Parse task items: "- Check something: `command`"
        if trimmed.starts_with("- ") {
            if let Some(ref schedule) = current_schedule {
                let description = trimmed.trim_start_matches("- ").to_string();
                if !description.is_empty() {
                    tasks.push(HeartbeatTask {
                        description,
                        schedule: schedule.clone(),
                    });
                }
            }
        }
    }

    tasks
}

/// Parse a schedule header like "every 30 minutes" or "daily at 7:00".
fn parse_schedule_header(header: &str) -> Option<Schedule> {
    // "every N minutes", "every N hours", "every hour", "every minute"
    if header.starts_with("every ") {
        let parts: Vec<&str> = header.split_whitespace().collect();

        // "every hour" / "every minute" (no number)
        if parts.len() == 2 {
            let unit = parts[1].trim_end_matches('s');
            return match unit {
                "minute" => Some(Schedule::Every(1)),
                "hour" => Some(Schedule::Every(60)),
                _ => None,
            };
        }

        // "every 30 minutes" / "every 2 hours"
        if parts.len() >= 3 {
            if let Ok(n) = parts[1].parse::<u64>() {
                let unit = parts[2].trim_end_matches('s');
                return match unit {
                    "minute" => Some(Schedule::Every(n)),
                    "hour" => Some(Schedule::Every(n * 60)),
                    _ => None,
                };
            }
        }
    }

    // "daily at HH:MM" or "daily at H"
    if header.starts_with("daily at ") {
        let time_str = header.trim_start_matches("daily at ").trim();
        let hour: u32 = if time_str.contains(':') {
            time_str.split(':').next()?.parse().ok()?
        } else {
            time_str.parse().ok()?
        };
        return Some(Schedule::DailyAt(hour));
    }

    None
}

/// Schedule key for dedup/tracking.
fn schedule_key(schedule: &Schedule) -> String {
    match schedule {
        Schedule::Every(mins) => format!("every_{mins}m"),
        Schedule::DailyAt(hour) => format!("daily_{hour}h"),
    }
}

/// Collapse an LLM-freeformed issue key into a STABLE canonical key.
///
/// The eval LLM invents a fresh key every cycle for the same problem
/// ("odin:down", "odin:timeout", "odin:llm_error", "odin:parse_error", …).
/// Because dedup / acknowledge / suppress are all keyed on `issue_key`, that
/// churn means every cycle looks brand-new: acknowledgments never stick and the
/// alert re-fires forever. Canonicalizing to one key per logical service is the
/// fix for the nag loop. Order matters — Frigate/camera first (named cameras
/// keep their identity), then HA, then Odin (so "homeassistant:llm_error" is
/// not mis-bucketed as Odin via the word "llm").
fn canonical_issue_key(raw_key: &str, message: &str) -> String {
    let raw_lower = raw_key.to_lowercase();
    let hay = format!("{raw_lower} {}", message.to_lowercase());

    if hay.contains("frigate") || hay.contains("camera") {
        // Extract a specific camera name from the key suffix, dropping generic
        // noise tokens so every separator/wording variant of one camera
        // collapses together (gym-pixel-6a == gym_pixel_6a == camera_gym...).
        let suffix = raw_lower.split(':').nth(1).unwrap_or("");
        let cam: String = suffix
            .split(|c: char| c == '_' || c == '-' || c == ' ')
            .filter(|t| !matches!(*t, "camera" | "cam" | "down" | "offline"
                | "stream" | "streams" | "frigate" | "nvr" | ""))
            .collect::<Vec<_>>()
            .join("");
        return if cam.is_empty() {
            "frigate:service".to_string()
        } else {
            format!("frigate:{cam}")
        };
    }
    if hay.contains("home assistant") || hay.contains("homeassistant")
        || hay.contains("home_assistant") || raw_lower.starts_with("ha:")
        || raw_lower.starts_with("home")
    {
        return "homeassistant".to_string();
    }
    if hay.contains("odin") || hay.contains("llm") || raw_lower.starts_with("llm") {
        return "odin".to_string();
    }
    // Fallback: normalize punctuation so at least trivial key churn dedups.
    raw_lower
        .split(|c: char| c == '_' || c == '-' || c == ' ')
        .filter(|t| !t.is_empty())
        .collect::<Vec<_>>()
        .join("-")
}

/// Build the LLM prompt for evaluating heartbeat check results. When
/// `address_as` is set, the user is addressed by that name; otherwise messages
/// stay name-neutral. (Replaces the old hardcoded "Alex" placeholder.)
fn heartbeat_eval_prompt(address_as: Option<&str>) -> String {
    let (addr_rule, example) = match address_as {
        Some(name) => (
            format!("- Address the user as \"{name}\".\n"),
            format!("\"Hey {name}, the kitchen_tablet camera is down.\""),
        ),
        None => (
            String::new(),
            "\"The kitchen_tablet camera is down.\"".to_string(),
        ),
    };
    format!(
        r#"You just ran health checks. Review the results and identify problems.

Respond with ONLY a JSON array. Each element is one issue found:
[{{"key": "short_id", "message": "casual alert text"}}]

RULES:
- "key" is a STABLE lowercase identifier for the affected service — reuse the
  EXACT same key every time for the same problem. Use "homeassistant" for Home
  Assistant, "odin" for the Odin LLM, "frigate:<camera>" for a specific camera
  (or "frigate:service" for Frigate itself). Do NOT vary it (no ":down",
  ":timeout", ":offline" suffixes) — the key must match across cycles.
- "message" is a casual heads-up like telling a friend (1-2 sentences max)
- If everything is healthy, return: []
- Only report problems, not passing checks
{addr_rule}- Good messages: {example} / "The server isn't responding, might need a restart."

Check results:
"#
    )
}

/// Prompt for parsing user acknowledgment of heartbeat alerts.
const ACK_PARSE_PROMPT: &str = r#"The user responded to a heartbeat alert. Determine if they are acknowledging it.

If they acknowledge (e.g., "I know", "will fix later", "yeah", "don't worry about it"), respond with:
{"acknowledged": true, "hours": N}
Where N is how many hours to suppress (default 24, or parse from "don't remind me for 4 hours", "forever" = 8760).

If NOT acknowledging (asking a question, requesting action), respond:
{"acknowledged": false}

User response:"#;

#[derive(serde::Deserialize)]
struct EvalIssue {
    key: String,
    message: String,
}

#[derive(serde::Deserialize)]
struct AckResponse {
    acknowledged: bool,
    #[serde(default = "default_ack_hours")]
    hours: f64,
}

fn default_ack_hours() -> f64 {
    24.0
}

/// Spawn the heartbeat background worker.
pub fn spawn_heartbeat_worker(
    config: HeartbeatConfig,
    workspace_path: String,
    llm: Arc<LlmClient>,
    tools: Arc<ToolRegistry>,
    transport: Arc<dyn Transport>,
    memory: Arc<Memory>,
) -> JoinHandle<()> {
    let interval = Duration::from_secs(config.interval_secs.unwrap_or(900));
    let room_id = config.room_id.clone();
    let address_as = config.address_as.clone();

    tokio::spawn(async move {
        info!(
            "Heartbeat worker started (interval: {}s, room: {})",
            interval.as_secs(),
            room_id,
        );

        let mut state = ScheduleState::new();
        // Track the last hour we ran daily tasks to avoid repeats.
        let mut last_daily_hour: Option<u32> = None;

        loop {
            tokio::time::sleep(interval).await;

            // Reload HEARTBEAT.md each cycle (hot-reload)
            let heartbeat_path = std::path::Path::new(&workspace_path).join("HEARTBEAT.md");
            let content = match std::fs::read_to_string(&heartbeat_path) {
                Ok(c) => c,
                Err(e) => {
                    debug!("No HEARTBEAT.md found ({}), skipping cycle", e);
                    continue;
                }
            };

            let tasks = parse_heartbeat(&content);
            if tasks.is_empty() {
                debug!("No heartbeat tasks defined, skipping cycle");
                continue;
            }

            // Determine current local hour for daily checks
            let now_local = chrono::Utc::now()
                .with_timezone(&chrono_tz::America::Toronto);
            let current_hour = now_local.hour();

            // Collect tasks that are due this cycle
            let mut due_tasks: Vec<&HeartbeatTask> = Vec::new();

            for task in &tasks {
                let key = schedule_key(&task.schedule);
                match &task.schedule {
                    Schedule::Every(mins) => {
                        if state.should_run(&key, Duration::from_secs(mins * 60)) {
                            due_tasks.push(task);
                        }
                    }
                    Schedule::DailyAt(hour) => {
                        if current_hour == *hour && last_daily_hour != Some(*hour) {
                            due_tasks.push(task);
                        }
                    }
                }
            }

            if due_tasks.is_empty() {
                debug!("Heartbeat: no tasks due this cycle");
                continue;
            }

            info!("Heartbeat: {} task(s) due", due_tasks.len());

            // Execute each task via the sub-agent tool
            let tool_ctx = ToolContext {
                sender: crate::tools::agent::HEARTBEAT_SENDER.to_string(),
                channel_id: room_id.clone(),
                topic_id: None,
                room: None,
                on_progress: None,
                prefer_quality: false,
            };
            let mut results: Vec<String> = Vec::new();

            for task in &due_tasks {
                let t_start = Instant::now();
                let task_prompt = format!(
                    "Run this health check and report the result concisely. \
                     If it includes a command in backticks, execute it via the shell tool. \
                     Otherwise, use the appropriate tool. Task: {}",
                    task.description
                );

                match tools.execute("agent", &serde_json::json!({"task": task_prompt}).to_string(), &tool_ctx).await {
                    Ok(result) => {
                        info!("Heartbeat task done ({:?}): {}", t_start.elapsed(), &task.description[..task.description.len().min(60)]);
                        results.push(format!("**{}**\n{}", task.description, result));
                    }
                    Err(e) => {
                        warn!("Heartbeat task failed: {} — {}", task.description, e);
                        results.push(format!("**{}**\n🔴 Check failed: {}", task.description, e));
                    }
                }
            }

            // Mark schedules as run
            for task in &due_tasks {
                let key = schedule_key(&task.schedule);
                state.mark_run(&key);
            }
            // Track daily hour
            if due_tasks.iter().any(|t| matches!(t.schedule, Schedule::DailyAt(_))) {
                last_daily_hour = Some(current_hour);
            }

            // Step 1: Ask LLM to identify issues from check results
            let combined = results.join("\n\n---\n\n");
            let eval_prompt = format!("{}{combined}", heartbeat_eval_prompt(address_as.as_deref()));

            let detected_issues: Vec<EvalIssue> = match llm.chat_with_system(
                "You are a concise monitoring assistant. Respond with only JSON.",
                &eval_prompt,
            ).await {
                Ok(response) => {
                    let cleaned = response.trim()
                        .trim_start_matches("```json")
                        .trim_start_matches("```")
                        .trim_end_matches("```")
                        .trim();
                    serde_json::from_str(cleaned).unwrap_or_else(|_| {
                        // Fallback: check for ALL_CLEAR or empty
                        if cleaned.to_uppercase().contains("ALL_CLEAR") || cleaned == "[]" {
                            Vec::new()
                        } else {
                            warn!("Failed to parse heartbeat eval as JSON: {cleaned}");
                            Vec::new()
                        }
                    })
                }
                Err(e) => {
                    error!("Heartbeat LLM evaluation failed: {e}");
                    Vec::new()
                }
            };

            // Canonicalize + dedup: the eval LLM invents a fresh key per cycle
            // for the same problem, which defeats dedup/ack/suppress. Collapse
            // to one stable key per service, keeping the first message seen.
            let mut seen_keys: std::collections::HashSet<String> = std::collections::HashSet::new();
            let mut canon_issues: Vec<(String, String)> = Vec::new();
            for i in &detected_issues {
                let key = canonical_issue_key(&i.key, &i.message);
                if seen_keys.insert(key.clone()) {
                    canon_issues.push((key, i.message.clone()));
                }
            }

            // Step 2: Resolve issues that are no longer failing
            let still_failing: Vec<String> = canon_issues.iter().map(|(k, _)| k.clone()).collect();
            if let Err(e) = memory.store.resolve_heartbeat_issues(&room_id, &still_failing).await {
                warn!("Failed to resolve heartbeat issues: {e}");
            }

            if canon_issues.is_empty() {
                info!("Heartbeat: all clear, staying silent");
                continue;
            }

            // Step 3: Check user acknowledgment of previous alerts
            let heartbeat_context = memory.store.get_heartbeat_context(&room_id).await.unwrap_or_default();
            // If there are user messages after the last heartbeat alert, check for acknowledgment
            let user_responses: Vec<&str> = heartbeat_context.iter()
                .filter(|m| m.role == "user")
                .map(|m| m.content.as_str())
                .collect();

            if !user_responses.is_empty() {
                let user_text = user_responses.join("\n");
                let ack_prompt = format!("{ACK_PARSE_PROMPT} {user_text}");
                if let Ok(ack_response) = llm.chat_with_system("Respond with only JSON.", &ack_prompt).await {
                    let cleaned = ack_response.trim()
                        .trim_start_matches("```json")
                        .trim_start_matches("```")
                        .trim_end_matches("```")
                        .trim();
                    if let Ok(ack) = serde_json::from_str::<AckResponse>(cleaned) {
                        if ack.acknowledged {
                            let remind_ts = chrono::Utc::now()
                                + chrono::Duration::seconds((ack.hours * 3600.0) as i64);
                            let remind_str = remind_ts.format("%Y-%m-%dT%H:%M:%S%.3fZ").to_string();
                            // Acknowledge all active issues
                            let active = memory.store.get_active_heartbeat_issues(&room_id).await.unwrap_or_default();
                            for issue in &active {
                                if let Err(e) = memory.store.acknowledge_heartbeat_issue(
                                    &room_id, &issue.issue_key, &remind_str,
                                ).await {
                                    warn!("Failed to acknowledge issue {}: {e}", issue.issue_key);
                                }
                            }
                            if !active.is_empty() {
                                info!("Heartbeat: {} issues acknowledged, remind after {:.0}h", active.len(), ack.hours);
                            }
                        }
                    }
                }
            }

            // Step 4: For each detected issue, decide whether to alert, suppress, or remind
            let now = chrono::Utc::now();
            let mut messages_to_send: Vec<String> = Vec::new();

            for (key, message) in &canon_issues {
                // Upsert the issue (update last_seen, clear resolved_at if it was resolved)
                if let Err(e) = memory.store.upsert_heartbeat_issue(&room_id, key, message).await {
                    warn!("Failed to upsert heartbeat issue {key}: {e}");
                    continue;
                }

                let tracked = memory.store.get_heartbeat_issue(&room_id, key).await.unwrap_or(None);

                match tracked {
                    Some(ref t) if t.acknowledged_at.is_some() => {
                        // Issue was acknowledged — check if past remind window
                        if let Some(ref remind_str) = t.remind_after {
                            if let Ok(remind_time) = chrono::NaiveDateTime::parse_from_str(remind_str, "%Y-%m-%dT%H:%M:%S%.fZ") {
                                let remind_utc = chrono::DateTime::<chrono::Utc>::from_naive_utc_and_offset(remind_time, chrono::Utc);
                                if now >= remind_utc {
                                    // Past remind window — send a gentle reminder
                                    let first_seen = &t.first_seen;
                                    let duration = humanize_duration(first_seen, &now.to_rfc3339());
                                    let greeting = address_as
                                        .as_deref()
                                        .map(|n| format!("Hey {n}, "))
                                        .unwrap_or_default();
                                    let reminder = format!(
                                        "{greeting}I know you said you'd fix this, but it's been {} — {}",
                                        duration, message.to_lowercase()
                                    );
                                    messages_to_send.push(reminder);
                                    // Re-arm the reminder with an ESCALATING backoff (1d → 3d →
                                    // 7d) so a long-standing acknowledged issue isn't a daily
                                    // guilt-trip.
                                    let backoff = next_remind_hours(&t.first_seen, &now);
                                    let new_remind = (now + chrono::Duration::hours(backoff))
                                        .format("%Y-%m-%dT%H:%M:%S%.3fZ").to_string();
                                    let _ = memory.store.acknowledge_heartbeat_issue(
                                        &room_id, key, &new_remind,
                                    ).await;
                                } else {
                                    info!("Heartbeat: suppressing acknowledged issue '{key}'");
                                }
                            }
                        }
                    }
                    Some(ref t) => {
                        // New or unacknowledged issue. Debounce: a brand-new issue
                        // (first sighting this cycle ⇒ first_seen == last_seen) is held
                        // one cycle. A single transient blip that clears next cycle
                        // therefore never alerts; only an issue that persists into a
                        // second cycle does. Pairs with the double-probe in HEARTBEAT.md.
                        if t.first_seen == t.last_seen {
                            info!("Heartbeat: holding new issue '{key}' for confirmation next cycle");
                        } else {
                            messages_to_send.push(message.clone());
                        }
                    }
                    None => {
                        // Defensive: we just upserted, so a miss is unexpected — alert.
                        messages_to_send.push(message.clone());
                    }
                }
            }

            // Step 5: Send collected messages
            if !messages_to_send.is_empty() {
                let combined_msg = messages_to_send.join("\n\n");
                info!("Heartbeat: sending {} alert(s) ({} chars)", messages_to_send.len(), combined_msg.len());
                // Log to memory
                // topic_id None: heartbeat alerts intentionally stay at room root and
                // outside the topic system — they're a separate event source with their
                // own resolution lifecycle.
                if let Err(e) = memory.store.insert_message_with_source(
                    &room_id, "assistant", "assistant", &combined_msg, "heartbeat", None,
                ).await {
                    warn!("Failed to log heartbeat to memory: {e}");
                }
                // Send to room (no thread)
                if let Err(e) = transport.send_message(&room_id, &combined_msg, None).await {
                    error!("Failed to send heartbeat report: {e}");
                }
            } else {
                info!("Heartbeat: all issues acknowledged/suppressed, staying silent");
            }
        }
    })
}

/// Escalating reminder cadence: the longer an acknowledged issue has been
/// known, the less often we re-nag (1 day → 3 days → 7 days cap). Replaces the
/// old fixed +24h that re-fired daily forever ("it's been 33 days …").
fn next_remind_hours(first_seen: &str, now: &chrono::DateTime<chrono::Utc>) -> i64 {
    let parsed = chrono::NaiveDateTime::parse_from_str(first_seen, "%Y-%m-%dT%H:%M:%S%.fZ")
        .or_else(|_| chrono::DateTime::parse_from_rfc3339(first_seen).map(|dt| dt.naive_utc()));
    let Ok(fs) = parsed else { return 24 };
    let days = now.naive_utc().signed_duration_since(fs).num_days();
    if days < 2 { 24 } else if days < 7 { 72 } else { 168 }
}

/// Human-readable duration between two ISO timestamps.
fn humanize_duration(from: &str, to: &str) -> String {
    let parse = |s: &str| chrono::NaiveDateTime::parse_from_str(s, "%Y-%m-%dT%H:%M:%S%.fZ")
        .or_else(|_| chrono::NaiveDateTime::parse_from_str(s, "%Y-%m-%dT%H:%M:%S%Z"))
        .or_else(|_| chrono::DateTime::parse_from_rfc3339(s).map(|dt| dt.naive_utc()));

    let (Ok(a), Ok(b)) = (parse(from), parse(to)) else {
        return "a while".to_string();
    };

    let diff = b.signed_duration_since(a);
    let hours = diff.num_hours();
    if hours < 1 {
        format!("{} minutes", diff.num_minutes().max(1))
    } else if hours < 24 {
        format!("{} hours", hours)
    } else {
        let days = hours / 24;
        if days == 1 { "about a day".to_string() } else { format!("{} days", days) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_heartbeat() {
        let content = r#"# Heartbeat

## Every 30 minutes
- Check Odin LLM: `curl http://localhost:30123/v1/models`
- Check HA: `curl http://localhost:8123/api/`

## Every hour
- Check memory stats

## Daily at 7
- Weather summary
- Overnight events
"#;

        let tasks = parse_heartbeat(content);
        assert_eq!(tasks.len(), 5);
        assert!(matches!(tasks[0].schedule, Schedule::Every(30)));
        assert!(matches!(tasks[1].schedule, Schedule::Every(30)));
        assert!(matches!(tasks[2].schedule, Schedule::Every(60)));
        assert!(matches!(tasks[3].schedule, Schedule::DailyAt(7)));
        assert!(matches!(tasks[4].schedule, Schedule::DailyAt(7)));
    }

    #[test]
    fn test_parse_schedule_header() {
        assert!(matches!(parse_schedule_header("every 15 minutes"), Some(Schedule::Every(15))));
        assert!(matches!(parse_schedule_header("every 2 hours"), Some(Schedule::Every(120))));
        assert!(matches!(parse_schedule_header("daily at 7:00"), Some(Schedule::DailyAt(7))));
        assert!(matches!(parse_schedule_header("daily at 22"), Some(Schedule::DailyAt(22))));
        assert!(parse_schedule_header("something else").is_none());
    }

    #[test]
    fn test_canonical_issue_key_collapses_service_variants() {
        let k = |key: &str, msg: &str| canonical_issue_key(key, msg);

        // Odin: every freeformed variant collapses to one key.
        for key in ["odin:down", "odin:timeout", "odin:offline", "odin:llm_down",
                    "odin:llm-down", "odin:llm_error", "odin:parse_error",
                    "odin:unreachable", "odin:connection_refused"] {
            assert_eq!(k(key, "the Odin LLM seems to be offline"), "odin", "{key}");
        }
        assert_eq!(k("llm:down", "LLM endpoint not responding"), "odin");

        // Home Assistant variants — including the LLM-error one that must NOT
        // be mis-bucketed as Odin via the word "llm".
        for key in ["homeassistant:down", "ha:unreachable", "ha:parse_error",
                    "home_assistant:check_error", "homeassistant:check_failed",
                    "homeassistant:llm_error"] {
            assert_eq!(k(key, "Home Assistant isn't responding"), "homeassistant", "{key}");
        }

        // Cameras: every separator/wording variant of one camera collapses.
        for key in ["frigate:gym-pixel-6a", "frigate:gym_pixel_6a",
                    "camera:gym-pixel-6a", "camera:gym_pixel_6a",
                    "frigate:camera_gym-pixel-6a", "frigate:camera_gym-pixel-6a_down"] {
            assert_eq!(k(key, "the gym-pixel-6a camera is down"), "frigate:gympixel6a", "{key}");
        }
        assert_eq!(k("camera:kitchen_tablet", "kitchen tablet cam down"), "frigate:kitchentablet");

        // Frigate itself (no specific camera) buckets to one service key.
        for key in ["frigate:offline", "frigate:down", "frigate:camera_down"] {
            assert_eq!(k(key, "Frigate NVR is having issues"), "frigate:service", "{key}");
        }
    }

    #[test]
    fn test_next_remind_hours_escalates() {
        let now = chrono::DateTime::parse_from_rfc3339("2026-06-05T12:00:00Z")
            .unwrap().with_timezone(&chrono::Utc);
        // < 2 days → 1 day; < 7 days → 3 days; else → 7 days (cap).
        assert_eq!(next_remind_hours("2026-06-05T00:00:00.000Z", &now), 24);
        assert_eq!(next_remind_hours("2026-06-02T00:00:00.000Z", &now), 72);
        assert_eq!(next_remind_hours("2026-05-01T00:00:00.000Z", &now), 168);
        // Unparseable → safe default.
        assert_eq!(next_remind_hours("garbage", &now), 24);
    }
}
