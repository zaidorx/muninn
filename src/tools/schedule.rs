//! `schedule` tool — create cron-driven recurring OR one-time sub-agent tasks.
//!
//! Recurring (default): args take a natural-language schedule ("every weekday at
//! 4pm"), an LLM converts it to a 6-field cron expression, the cron crate
//! validates + computes `next_run_at`, and the row is persisted.
//!
//! One-time (`once: true`): `when` is an absolute moment ("tomorrow at 6pm",
//! "tonight", "June 25 at 3pm"); the LLM resolves it against the current Eastern
//! wall clock to a single future instant. A cron pinned to that minute is stored
//! so display + the claim path stay valid, and the row is flagged `run_once` so
//! the tick worker archives it after its single fire.
//!
//! Either way the tick worker (src/scheduler.rs) handles firing.
//!
//! Security note: the safety judge is NOT consulted at fire time — schedules
//! created here run autonomously every cron tick. The user is implicitly
//! authorizing the task description by creating the schedule, the same way
//! a Linux user authorizes a crontab entry.

use std::str::FromStr;
use std::sync::Arc;

use anyhow::{anyhow, Context, Result};
use async_trait::async_trait;
use chrono::{DateTime, Datelike, NaiveDateTime, TimeZone, Timelike, Utc};
use chrono_tz::America::Toronto;
use cron::Schedule as CronSchedule;
use serde::Deserialize;
use serde_json::json;
use tracing::{debug, info, warn};

use super::{FunctionDefinition, Tool, ToolContext, ToolDefinition};
use crate::llm::LlmClient;
use crate::memory::Memory;

const NL_TO_CRON_PROMPT: &str = r#"You convert natural-language schedules into 6-field cron expressions for the Rust `cron` crate.

The 6 fields, in order: second minute hour day-of-month month day-of-week (1-7, 1=Sun).

OUTPUT EXACTLY one line: the cron expression. No prose, no quotes, no code fences.

Always pin seconds to "0" — schedules fire at minute boundaries, never sub-second.

Examples:
- "every Monday at 8am"     → 0 0 8 ? * 2
- "every weekday at 4pm"    → 0 0 16 ? * 2-6
- "every day at 7:30am"     → 0 30 7 * * ?
- "every hour"              → 0 0 * * * ?
- "every 15 minutes"        → 0 0/15 * * * ?
- "first of every month"    → 0 0 0 1 * ?
- "every Sunday 9pm"        → 0 0 21 ? * 1
- "weekdays 9am to 5pm"     → 0 0 9-17 ? * 2-6

Rules:
- For weekly patterns set day-of-month to ? (and use day-of-week).
- For daily/monthly patterns set day-of-week to ? (and use day-of-month).
- Never set BOTH day-of-month and day-of-week to specific values.
- 24-hour clock for hours.

Convert the user's natural-language schedule to a cron expression. Output ONLY the expression on one line."#;

pub struct ScheduleTool {
    llm: Arc<LlmClient>,
    memory: Arc<Memory>,
}

#[derive(Deserialize)]
struct Args {
    name: String,
    when: String,
    task: String,
    /// One-time schedule: fire once at the given time, then archive. When true,
    /// `when` is interpreted as an absolute moment ("tomorrow at 6pm", "June 25
    /// at 3pm") rather than a recurring pattern.
    #[serde(default)]
    once: bool,
}

impl ScheduleTool {
    pub fn new(llm: Arc<LlmClient>, memory: Arc<Memory>) -> Self {
        Self { llm, memory }
    }

    /// Convert a natural-language schedule to a 6-field cron expression via LLM.
    /// Validates the result by parsing through the `cron` crate; returns the
    /// string only if it parses.
    async fn nl_to_cron(&self, nl: &str) -> Result<(String, CronSchedule)> {
        let raw = self
            .llm
            .chat_with_system(NL_TO_CRON_PROMPT, nl)
            .await
            .context("LLM call for NL→cron failed")?;
        let cleaned = raw
            .trim()
            .trim_start_matches("```")
            .trim_end_matches("```")
            .trim()
            .lines()
            .find(|l| !l.trim().is_empty())
            .unwrap_or("")
            .trim()
            .to_string();
        debug!("NL→cron: {nl:?} → {cleaned:?}");
        let parsed = CronSchedule::from_str(&cleaned).with_context(|| {
            format!("Cron parse failed for {cleaned:?} (LLM output for {nl:?})")
        })?;
        Ok((cleaned, parsed))
    }

    /// Resolve a natural-language ABSOLUTE moment ("tomorrow at 6pm", "June 25 at
    /// 3pm") into a single future fire time. Returns a `(cron_expr, next_run)`
    /// pair where `next_run` is the exact target instant and `cron_expr` is a
    /// 6-field expression pinned to that minute (so the stored row, the
    /// `!schedules` display, and the scheduler's claim-path cron re-parse all
    /// stay valid even though a one-time schedule is archived after it fires).
    ///
    /// The LLM grounds relative phrasing against the current Eastern wall clock,
    /// the same approach the calendar tool uses for appointment times.
    async fn nl_to_oneshot(&self, nl: &str) -> Result<(String, DateTime<Utc>)> {
        let now_local = Utc::now().with_timezone(&Toronto);
        let prompt = format!(
            r#"You convert a natural-language ABSOLUTE date/time into a strict JSON object.
Current local date-time (America/Toronto, Eastern): {now} ({wd}).
Resolve relative expressions ("today", "tonight", "tomorrow", "in 2 hours", "next Friday") against that.

OUTPUT EXACTLY one JSON object, no prose, no code fences:
{{"start":"YYYY-MM-DDTHH:MM"}}

- start is LOCAL Eastern wall-clock time (24-hour) of the single fire.
- start MUST be in the FUTURE relative to the current date-time above.
- If a bare time already passed today, use the next day. "tonight" with no clock = 20:00.
- If only a date is given with no clock time, use 09:00.

Examples (assuming now is 2026-06-03T09:00 Wed):
- "tomorrow at 6pm"     -> {{"start":"2026-06-04T18:00"}}
- "in 2 hours"          -> {{"start":"2026-06-03T11:00"}}
- "tonight"             -> {{"start":"2026-06-03T20:00"}}
- "June 25 at 3pm"      -> {{"start":"2026-06-25T15:00"}}
- "next Monday morning" -> {{"start":"2026-06-08T09:00"}}

Convert this. Output ONLY the JSON object."#,
            now = now_local.format("%Y-%m-%dT%H:%M"),
            wd = now_local.format("%A"),
        );
        let raw = self
            .llm
            .chat_with_system(&prompt, nl)
            .await
            .context("LLM call for NL→one-shot datetime failed")?;
        // Extract the first {...} block, tolerating fences/prose.
        let json_str = {
            let start = raw
                .find('{')
                .ok_or_else(|| anyhow!("no JSON in LLM output: {raw:?}"))?;
            let end = raw
                .rfind('}')
                .ok_or_else(|| anyhow!("no JSON in LLM output: {raw:?}"))?;
            &raw[start..=end]
        };
        #[derive(Deserialize)]
        struct Parsed {
            start: String,
        }
        let p: Parsed = serde_json::from_str(json_str)
            .with_context(|| format!("could not parse datetime JSON {json_str:?} (from {nl:?})"))?;
        let naive =
            NaiveDateTime::parse_from_str(&format!("{}:00", p.start), "%Y-%m-%dT%H:%M:%S")
                .with_context(|| format!("bad start datetime {:?}", p.start))?;
        let local = Toronto
            .from_local_datetime(&naive)
            .single()
            .or_else(|| Toronto.from_local_datetime(&naive).earliest())
            .ok_or_else(|| anyhow!("ambiguous/invalid local time {:?}", p.start))?;
        let next_run = local.with_timezone(&Utc);

        if next_run <= Utc::now() {
            return Err(anyhow!(
                "resolved time {} is in the past — refusing to schedule",
                next_run.to_rfc3339()
            ));
        }

        // Pin a cron to the exact target minute (UTC fields, matching the
        // scheduler's `upcoming(Utc)`). day-of-week is "?" since day-of-month is
        // set. This recurs yearly if it ever re-evaluated, but a one-time row is
        // archived after its first fire, so the recurrence never materializes.
        let utc = next_run;
        let cron_expr = format!(
            "0 {} {} {} {} ?",
            utc.minute(),
            utc.hour(),
            utc.day(),
            utc.month()
        );
        Ok((cron_expr, next_run))
    }
}

#[async_trait]
impl Tool for ScheduleTool {
    fn name(&self) -> &str {
        "schedule"
    }

    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            tool_type: "function".to_string(),
            function: FunctionDefinition {
                name: "schedule".to_string(),
                description: "Create a scheduled task that runs autonomously through the same sub-agent that handles interactive requests, so any tool combination is available at fire time. Two modes: RECURRING (default) for a repeating timer ('every Monday morning', 'each weekday at 4pm', 'every hour'), and ONE-TIME (set once=true) for a single future fire ('tomorrow at 6pm', 'tonight', 'June 25 at 3pm', 'in 2 hours') that retires itself after firing.".to_string(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "name": {
                            "type": "string",
                            "description": "Short label (3-6 words) for !schedules listings, e.g. 'morning camera health check' or 'remind furnace filter tonight'."
                        },
                        "when": {
                            "type": "string",
                            "description": "Natural-language time. For recurring: 'every Monday at 8am', 'each weekday at 4pm', 'every 15 minutes'. For one-time (once=true): an absolute moment like 'tomorrow at 6pm', 'tonight', 'June 25 at 3pm', 'in 2 hours'. The system converts this internally."
                        },
                        "task": {
                            "type": "string",
                            "description": "What to do at fire time, written as a self-contained task for the sub-agent. Include any context (rooms, sensor names, thresholds) that the sub-agent will need — at fire time there is no conversation context, only this string."
                        },
                        "once": {
                            "type": "boolean",
                            "description": "Set true for a ONE-TIME task that fires once at `when` and then archives itself. Leave false/omit for a recurring schedule. Use true whenever the user means a single future moment ('remind me tonight', 'check it tomorrow at 9') rather than a repeating pattern."
                        }
                    },
                    "required": ["name", "when", "task"]
                }),
            },
        }
    }

    async fn execute(&self, arguments: &str, ctx: &ToolContext) -> Result<String> {
        let args: Args =
            serde_json::from_str(arguments).context("Failed to parse schedule arguments")?;

        // One-time vs recurring resolve the `when` differently: a one-shot pins a
        // single absolute instant, a recurring builds a repeating cron.
        let (cron_expr, next_run) = if args.once {
            match self.nl_to_oneshot(&args.when).await {
                Ok((cron, next_run)) => (cron, next_run),
                Err(e) => {
                    warn!("NL→one-shot failed for {:?}: {e}", args.when);
                    return Ok(format!(
                        "I couldn't translate \"{}\" into a single fire time. Try wording it like \
                         \"tomorrow at 6pm\", \"tonight\", or \"June 25 at 3pm\". (Detail: {e})",
                        args.when
                    ));
                }
            }
        } else {
            let (cron_expr, schedule) = match self.nl_to_cron(&args.when).await {
                Ok(pair) => pair,
                Err(e) => {
                    warn!("NL→cron failed for {:?}: {e}", args.when);
                    return Ok(format!(
                        "I couldn't translate \"{}\" into a cron schedule. Try wording it like \
                         \"every Monday at 8am\" or \"every weekday at 4pm\". (Detail: {e})",
                        args.when
                    ));
                }
            };
            match schedule.upcoming(Utc).next() {
                Some(t) => (cron_expr, t),
                None => {
                    return Ok(format!(
                        "Cron expression {cron_expr:?} parsed but has no upcoming fire time \
                         — refusing to create."
                    ));
                }
            }
        };

        if ctx.channel_id.is_empty() {
            return Ok("Schedule creation needs a channel context — refusing to create a homeless schedule.".to_string());
        }

        let id = self
            .memory
            .store
            .insert_schedule(
                &args.name,
                &cron_expr,
                &args.when,
                &args.task,
                &ctx.channel_id,
                ctx.topic_id,
                &ctx.sender,
                &next_run.to_rfc3339(),
                args.once,
            )
            .await
            .context("Failed to persist schedule")?;

        info!(
            "Created schedule #{}: name={:?} cron={:?} once={} next={}",
            id, args.name, cron_expr, args.once, next_run
        );

        // Render the next-fire time in Eastern time so the user sees their local clock.
        let local = next_run.with_timezone(&chrono_tz::America::Toronto);
        if args.once {
            Ok(format!(
                "Scheduled one-time task #{} \"{}\".\n\
                 When: {} (once)\n\
                 Fires: {} ADT, then retires.\n\
                 Use `!schedules` to list or `!delete-schedule {}` to cancel before it fires.",
                id,
                args.name,
                args.when,
                local.format("%a %b %-d %Y at %-I:%M %p"),
                id,
            ))
        } else {
            Ok(format!(
                "Scheduled #{} \"{}\".\n\
                 When: {} (cron: `{}`)\n\
                 Next run: {} ADT\n\
                 Use `!schedules` to list, `!pause-schedule {}` to pause, or `!delete-schedule {}` to remove.",
                id,
                args.name,
                args.when,
                cron_expr,
                local.format("%a %b %-d %Y at %-I:%M %p"),
                id,
                id,
            ))
        }
    }
}
