//! Calendar tool + reminder worker.
//!
//! Primary use case (Oz): "remember I have an appointment on <when>" → Muninn
//! stores it and **reminds him in time**. The reminder is the point, and a
//! CalDAV server-side VALARM can't make Muninn message you — so reminders fire
//! through a dedicated tick worker (mirrors `scheduler.rs`) that posts to the
//! Matrix thread the appointment was created in.
//!
//! Design:
//! - **Local SQLite is the source of truth** (`calendar_events` +
//!   `calendar_reminders`, schema v25). Reliable, queryable, owns the reminders.
//! - **Best-effort CalDAV push** to SOGo (`mail.example.com`) so appointments
//!   also show up in real calendar clients (phone/Element). A push failure only
//!   warns — the local event + reminders still work.
//! - Natural-language datetime ("next Tuesday at 3pm") is resolved against
//!   Eastern time via the utility LLM, same pattern as the `schedule` tool's
//!   NL→cron.
//! - Recurring events (v27): NL → iCal RRULE (rrule crate, anchored in
//!   America/Toronto so wall-clock survives DST). Can't pre-create an infinite
//!   series, so the reminder worker rolls a 60-day horizon each tick,
//!   materializing per-occurrence reminders deduped by (occurrence, label).
//! - Multi-account via `[[tools.calendar.accounts]]`; default = muninn@example.com.
//!
//! Account hosts come from trusted config (not the LLM — the `account` arg only
//! selects a configured calendar), so there is no SSRF surface here. Admin-only.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration as StdDuration;

use anyhow::{anyhow, Context, Result};
use async_trait::async_trait;
use chrono::{DateTime, Duration as ChronoDuration, NaiveDateTime, TimeZone, Utc};
use chrono_tz::America::Toronto;
use once_cell::sync::Lazy;
use regex::Regex;
use serde::Deserialize;
use serde_json::json;
use tokio::task::JoinHandle;
use tracing::{debug, error, info, warn};

use super::{FunctionDefinition, Tool, ToolContext, ToolDefinition};
use crate::config::CalendarAccountConfig;
use crate::llm::LlmClient;
use crate::memory::Memory;
use crate::transport::Transport;

/// Default appointment length when none is given.
const DEFAULT_DURATION_MIN: i64 = 60;
/// Reminder worker tick (60s = minute resolution, like the scheduler).
const TICK_SECS: u64 = 60;
/// How far ahead the recurring roller materializes per-occurrence reminders.
/// Must exceed the longest reminder lead (default max "1 week") with buffer.
const REMINDER_HORIZON_DAYS: i64 = 60;

/// `<N> <unit>` lead time, e.g. "1 day", "30 minutes", "2 hours".
static LEAD_RE: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"(?i)(\d+)\s*(minute|min|hour|hr|day|week)s?").unwrap());

#[derive(Clone)]
struct Account {
    id: String,
    name: String,
    is_default: bool,
    caldav_url: String,
    user: String,
    password: String,
}

impl Account {
    fn from_config(c: &CalendarAccountConfig) -> Self {
        Account {
            id: c.id.clone(),
            name: c.name.clone().unwrap_or_else(|| c.id.clone()),
            is_default: c.default.unwrap_or(false),
            caldav_url: c.caldav_url.trim_end_matches('/').to_string(),
            user: c.user.clone(),
            password: c.password.clone(),
        }
    }
}

#[derive(Deserialize)]
struct CalArgs {
    action: String,
    #[serde(default)]
    account: Option<String>,
    // add
    #[serde(default)]
    title: Option<String>,
    #[serde(default)]
    when: Option<String>,
    #[serde(default)]
    location: Option<String>,
    #[serde(default)]
    notes: Option<String>,
    #[serde(default)]
    duration_minutes: Option<i64>,
    /// Override default reminder leads, e.g. ["1 week", "1 day"]. Omit for the
    /// configured defaults (1 day + 1 hour).
    #[serde(default)]
    reminders: Option<Vec<String>>,
    /// "public" (default — everyone sees it in list) or "private" (only the
    /// person who added it).
    #[serde(default)]
    visibility: Option<String>,
    // remove
    #[serde(default)]
    event_id: Option<i64>,
    // list
    #[serde(default)]
    limit: Option<i64>,
}

pub struct CalendarTool {
    llm: Arc<LlmClient>,
    memory: Arc<Memory>,
    http: reqwest::Client,
    accounts: Vec<Account>,
    default_reminders: Vec<String>,
}

impl CalendarTool {
    pub fn new(
        llm: Arc<LlmClient>,
        memory: Arc<Memory>,
        configs: &[CalendarAccountConfig],
        default_reminders: Option<&[String]>,
    ) -> Option<Self> {
        let accounts: Vec<Account> = configs
            .iter()
            .filter(|c| c.enabled.unwrap_or(true))
            .map(Account::from_config)
            .collect();
        if accounts.is_empty() {
            return None;
        }
        let default_reminders = default_reminders
            .map(|d| d.to_vec())
            .filter(|d| !d.is_empty())
            .unwrap_or_else(|| vec!["1 day".to_string(), "1 hour".to_string()]);
        Some(Self {
            llm,
            memory,
            http: reqwest::Client::builder()
                .timeout(StdDuration::from_secs(20))
                .build()
                .expect("Failed to build calendar HTTP client"),
            accounts,
            default_reminders,
        })
    }

    fn resolve_account(&self, selector: Option<&str>) -> Result<Account> {
        if let Some(sel) = selector.map(str::trim).filter(|s| !s.is_empty()) {
            let lc = sel.to_lowercase();
            return self
                .accounts
                .iter()
                .find(|a| a.id.to_lowercase() == lc || a.name.to_lowercase() == lc)
                .cloned()
                .ok_or_else(|| {
                    let avail: Vec<&str> = self.accounts.iter().map(|a| a.id.as_str()).collect();
                    anyhow!("No calendar '{sel}'. Configured: {}.", avail.join(", "))
                });
        }
        Ok(self
            .accounts
            .iter()
            .find(|a| a.is_default)
            .or_else(|| self.accounts.first())
            .cloned()
            .expect("CalendarTool always has >=1 account"))
    }

    /// Resolve a natural-language date/time to (start_utc, all_day, rrule) via the
    /// LLM, interpreting relative phrasing against the current Eastern wall clock.
    /// `rrule` is Some(iCal RRULE) for recurring phrases ("every Tuesday"), else None.
    async fn nl_to_event(&self, when: &str) -> Result<(DateTime<Utc>, bool, Option<String>)> {
        let now_local = Utc::now().with_timezone(&Toronto);
        let prompt = format!(
            r#"You convert a natural-language date/time (possibly recurring) into a strict JSON object.
Current local date-time (America/Toronto, Eastern): {now} ({wd}).
Resolve relative expressions ("today", "tomorrow", "next Tuesday", "in 3 days") against that.

OUTPUT EXACTLY one JSON object, no prose, no code fences:
{{"start":"YYYY-MM-DDTHH:MM","all_day":false,"rrule":null}}

- start is LOCAL Eastern wall-clock time (24-hour) of the FIRST occurrence.
- If only a date is given (no clock time), set all_day=true and use T00:00.
- start must be in the FUTURE: if a bare time already passed today, use the next sensible day.
- rrule: for a RECURRING event, an iCal RRULE string WITHOUT the "RRULE:" prefix; otherwise null.
  start must be the first matching occurrence (e.g. for "every Tuesday" start must fall on a Tuesday).

Examples (assuming now is 2026-06-03T09:00 Wed):
- "tomorrow at 3pm"        -> {{"start":"2026-06-04T15:00","all_day":false,"rrule":null}}
- "the 20th"               -> {{"start":"2026-06-20T00:00","all_day":true,"rrule":null}}
- "every Tuesday at 3pm"   -> {{"start":"2026-06-09T15:00","all_day":false,"rrule":"FREQ=WEEKLY;BYDAY=TU"}}
- "every weekday at 9am"   -> {{"start":"2026-06-04T09:00","all_day":false,"rrule":"FREQ=WEEKLY;BYDAY=MO,TU,WE,TH,FR"}}
- "monthly on the 1st"     -> {{"start":"2026-07-01T00:00","all_day":true,"rrule":"FREQ=MONTHLY;BYMONTHDAY=1"}}
- "every morning at 7"     -> {{"start":"2026-06-04T07:00","all_day":false,"rrule":"FREQ=DAILY"}}

Convert this. Output ONLY the JSON object."#,
            now = now_local.format("%Y-%m-%dT%H:%M"),
            wd = now_local.format("%A"),
        );
        let raw = self
            .llm
            .chat_with_system(&prompt, when)
            .await
            .context("LLM call for NL→event failed")?;
        // Extract the first {...} block, tolerating fences/prose.
        let json_str = {
            let start = raw.find('{').ok_or_else(|| anyhow!("no JSON in LLM output: {raw:?}"))?;
            let end = raw.rfind('}').ok_or_else(|| anyhow!("no JSON in LLM output: {raw:?}"))?;
            &raw[start..=end]
        };
        #[derive(Deserialize)]
        struct Parsed {
            start: String,
            #[serde(default)]
            all_day: bool,
            #[serde(default)]
            rrule: Option<String>,
        }
        let p: Parsed = serde_json::from_str(json_str)
            .with_context(|| format!("could not parse event JSON {json_str:?} (from {when:?})"))?;
        let naive = NaiveDateTime::parse_from_str(&format!("{}:00", p.start), "%Y-%m-%dT%H:%M:%S")
            .with_context(|| format!("bad start datetime {:?}", p.start))?;
        let local = Toronto
            .from_local_datetime(&naive)
            .single()
            .or_else(|| Toronto.from_local_datetime(&naive).earliest())
            .ok_or_else(|| anyhow!("ambiguous/invalid local time {:?}", p.start))?;
        let start_utc = local.with_timezone(&Utc);

        // Validate the rrule by expanding it; drop (→ one-off) if it won't parse.
        let rrule = p
            .rrule
            .map(|r| r.trim().trim_start_matches("RRULE:").trim().to_string())
            .filter(|r| !r.is_empty());
        let rrule = match rrule {
            Some(r) => {
                let probe = expand_occurrences(&r, start_utc, start_utc - ChronoDuration::seconds(1), start_utc + ChronoDuration::days(366), 1);
                match probe {
                    Ok(occs) if !occs.is_empty() => Some(r),
                    _ => {
                        warn!("calendar: dropping unusable rrule {r:?} for {when:?}");
                        None
                    }
                }
            }
            None => None,
        };
        Ok((start_utc, p.all_day, rrule))
    }

    async fn caldav_put(&self, acct: &Account, uid: &str, ics: &str) -> Result<()> {
        let url = format!("{}/{}.ics", acct.caldav_url, uid);
        let resp = self
            .http
            .put(&url)
            .basic_auth(&acct.user, Some(&acct.password))
            .header("Content-Type", "text/calendar; charset=utf-8")
            .body(ics.to_string())
            .send()
            .await
            .context("CalDAV PUT request failed")?;
        if !resp.status().is_success() {
            return Err(anyhow!("CalDAV PUT returned HTTP {}", resp.status()));
        }
        Ok(())
    }

    async fn caldav_delete(&self, acct: &Account, uid: &str) -> Result<()> {
        let url = format!("{}/{}.ics", acct.caldav_url, uid);
        let resp = self
            .http
            .delete(&url)
            .basic_auth(&acct.user, Some(&acct.password))
            .send()
            .await
            .context("CalDAV DELETE request failed")?;
        // 404 = already gone; treat as success.
        if !resp.status().is_success() && resp.status().as_u16() != 404 {
            return Err(anyhow!("CalDAV DELETE returned HTTP {}", resp.status()));
        }
        Ok(())
    }

    async fn add_event(&self, args: &CalArgs, ctx: &ToolContext) -> Result<String> {
        let title = args
            .title
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| anyhow!("`title` is required to add an appointment"))?;
        let when = args
            .when
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| anyhow!("`when` (the date/time) is required to add an appointment"))?;
        if ctx.channel_id.is_empty() {
            return Err(anyhow!(
                "Adding an appointment needs a conversation context to route reminders to."
            ));
        }
        let acct = self.resolve_account(args.account.as_deref())?;
        let (start_utc, all_day, rrule) = self.nl_to_event(when).await?;

        let now = Utc::now();
        // One-off: the start must be in the future. Recurring: the anchor may be
        // near-now; the series provides future occurrences regardless.
        if rrule.is_none() && start_utc <= now {
            return Ok(format!(
                "That resolves to {} ADT, which is in the past — give me a future date/time.",
                start_utc.with_timezone(&Toronto).format("%a %b %-d %Y at %-I:%M %p")
            ));
        }

        let end_utc: Option<DateTime<Utc>> = if all_day {
            None
        } else {
            let dur = args.duration_minutes.unwrap_or(DEFAULT_DURATION_MIN).clamp(1, 24 * 60);
            Some(start_utc + ChronoDuration::minutes(dur))
        };

        let uid = format!("muninn-{:032x}@example.com", rand::random::<u128>());
        let visibility = match args.visibility.as_deref().map(|s| s.trim().to_lowercase()).as_deref() {
            Some("private") | Some("personal") | Some("secret") => "private",
            _ => "public",
        };

        // Resolved reminder leads — stored on the event so the recurring roller
        // can recreate per-occurrence reminders without re-deriving config.
        let lead_strings: Vec<String> = args
            .reminders
            .clone()
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| self.default_reminders.clone());
        let leads: Vec<(ChronoDuration, String)> =
            lead_strings.iter().filter_map(|s| parse_lead(s)).collect();
        let reminder_leads_field = lead_strings.join(";");

        // 1) local source of truth
        let event_id = self
            .memory
            .store
            .insert_calendar_event(
                &uid,
                &acct.id,
                title,
                args.location.as_deref(),
                args.notes.as_deref(),
                &start_utc.to_rfc3339(),
                end_utc.map(|e| e.to_rfc3339()).as_deref(),
                all_day,
                &ctx.channel_id,
                ctx.topic_id,
                &ctx.sender,
                visibility,
                rrule.as_deref(),
                Some(&reminder_leads_field),
            )
            .await
            .context("Failed to store appointment")?;

        // 2) reminders
        let mut set_labels: Vec<String> = Vec::new();
        if let Some(rr) = rrule.as_deref() {
            // Recurring: materialize the horizon now; the worker tops it up later.
            let created = materialize_recurring(&self.memory, event_id, rr, start_utc, &leads, now).await;
            debug!("calendar: materialized {created} reminder(s) for recurring #{event_id}");
            set_labels = leads.iter().map(|(_, l)| l.clone()).collect();
        } else {
            // One-off: create each future reminder against the single start time.
            for (dur, label) in &leads {
                let remind_at = start_utc - *dur;
                if remind_at <= now {
                    continue;
                }
                if self
                    .memory
                    .store
                    .insert_calendar_reminder(event_id, &remind_at.to_rfc3339(), label, &start_utc.to_rfc3339())
                    .await
                    .is_ok()
                {
                    set_labels.push(label.clone());
                }
            }
        }

        // 3) best-effort CalDAV push (never fails the add)
        let ics = build_ics(&uid, title, start_utc, end_utc, all_day, args.location.as_deref(), args.notes.as_deref(), rrule.as_deref());
        let synced = match self.caldav_put(&acct, &uid, &ics).await {
            Ok(()) => {
                let _ = self.memory.store.mark_calendar_event_synced(event_id).await;
                true
            }
            Err(e) => {
                warn!("calendar: CalDAV push failed for event #{event_id}: {e}");
                false
            }
        };

        // Confirmation shows the next occurrence for recurring events.
        let display_start = match rrule.as_deref() {
            Some(rr) => next_occurrence(rr, start_utc, now).unwrap_or(start_utc),
            None => start_utc,
        };
        let local = display_start.with_timezone(&Toronto);
        let when_str = if all_day {
            local.format("%a %b %-d %Y (all day)").to_string()
        } else {
            local.format("%a %b %-d %Y at %-I:%M %p ADT").to_string()
        };
        let repeat_str = rrule
            .as_deref()
            .map(|r| format!(", repeats {}", humanize_rrule(r)))
            .unwrap_or_default();
        let reminders_str = if set_labels.is_empty() {
            "no advance reminder (sooner than the lead — say e.g. \"remind me 15 minutes before\")".to_string()
        } else {
            format!(
                "reminders {}{}",
                set_labels.join(" + "),
                if rrule.is_some() { " before each occurrence" } else { "" }
            )
        };
        Ok(format!(
            "Added **{title}** — {when_str}{repeat_str} (event #{event_id}{}{}). I'll send {reminders_str}.",
            if visibility == "private" { ", private" } else { "" },
            if synced { ", on the calendar" } else { ", local only — calendar sync failed" }
        ))
    }

    async fn list_events(&self, args: &CalArgs, ctx: &ToolContext) -> Result<String> {
        let limit = args.limit.unwrap_or(10).clamp(1, 50);
        let now = Utc::now();
        // Visibility-aware: everyone's public events + this caller's own private ones.
        let events = self
            .memory
            .store
            .list_upcoming_calendar_events(&now.to_rfc3339(), &ctx.sender, limit)
            .await
            .context("Failed to list appointments")?;
        if events.is_empty() {
            return Ok("No upcoming appointments.".to_string());
        }
        // Resolve each event's next relevant instant (recurring → next occurrence),
        // drop recurring series with no future occurrence, and sort by that time.
        let mut rows: Vec<(DateTime<Utc>, &crate::memory::store::CalendarEventRecord)> = Vec::new();
        for e in &events {
            let anchor = DateTime::parse_from_rfc3339(&e.start_utc)
                .map(|d| d.with_timezone(&Utc))
                .unwrap_or(now);
            let when_utc = match e.rrule.as_deref().filter(|s| !s.is_empty()) {
                Some(rr) => match next_occurrence(rr, anchor, now) {
                    Some(o) => o,
                    None => continue, // series has ended
                },
                None => anchor,
            };
            rows.push((when_utc, e));
        }
        if rows.is_empty() {
            return Ok("No upcoming appointments.".to_string());
        }
        rows.sort_by_key(|(t, _)| *t);
        let mut out = format!("{} upcoming appointment(s):\n", rows.len());
        for (when_utc, e) in &rows {
            let s = when_utc.with_timezone(&Toronto);
            let when = if e.all_day {
                s.format("%a %b %-d (all day)").to_string()
            } else {
                s.format("%a %b %-d at %-I:%M %p").to_string()
            };
            let loc = e.location.as_deref().filter(|x| !x.is_empty()).map(|l| format!(" @ {l}")).unwrap_or_default();
            let lock = if e.visibility == "private" { " 🔒" } else { "" };
            let repeat = e.rrule.as_deref().filter(|x| !x.is_empty())
                .map(|r| format!(" ↻ {}", humanize_rrule(r)))
                .unwrap_or_default();
            out.push_str(&format!(
                "- [#{}] {} — {}{}{}{} (added by {})\n",
                e.id, when, e.title, loc, repeat, lock, pretty_user(&e.created_by)
            ));
        }
        Ok(out)
    }

    async fn remove_event(&self, args: &CalArgs) -> Result<String> {
        let id = args
            .event_id
            .ok_or_else(|| anyhow!("`event_id` is required to remove an appointment (see `list`)"))?;
        match self.memory.store.cancel_calendar_event(id).await? {
            None => Ok(format!("No active appointment #{id}.")),
            Some(ev) => {
                // best-effort CalDAV delete
                if let Ok(acct) = self.resolve_account(Some(&ev.account)) {
                    if let Err(e) = self.caldav_delete(&acct, &ev.uid).await {
                        warn!("calendar: CalDAV delete failed for #{id}: {e}");
                    }
                }
                Ok(format!("Cancelled **{}** (#{id}) and its reminders.", ev.title))
            }
        }
    }
}

/// Friendly form of a `created_by` value: the localpart of a Matrix mxid
/// (`@alice:server` → `alice`), else the value as-is (voice user_id like "alex").
fn pretty_user(s: &str) -> String {
    s.strip_prefix('@')
        .and_then(|rest| rest.split(':').next())
        .unwrap_or(s)
        .to_string()
}

/// Parse a "<N> <unit>" lead into a Duration + normalized "<N> <unit> before" label.
fn parse_lead(s: &str) -> Option<(ChronoDuration, String)> {
    let caps = LEAD_RE.captures(s.trim())?;
    let n: i64 = caps.get(1)?.as_str().parse().ok()?;
    if n <= 0 {
        return None;
    }
    let unit = caps.get(2)?.as_str().to_lowercase();
    let (dur, word) = match unit.as_str() {
        "minute" | "min" => (ChronoDuration::minutes(n), "minute"),
        "hour" | "hr" => (ChronoDuration::hours(n), "hour"),
        "day" => (ChronoDuration::days(n), "day"),
        "week" => (ChronoDuration::weeks(n), "week"),
        _ => return None,
    };
    let plural = if n == 1 { "" } else { "s" };
    Some((dur, format!("{n} {word}{plural} before")))
}

/// Split a stored ';'-joined `reminder_leads` field into (Duration, label) pairs.
fn parse_leads_field(field: Option<&str>) -> Vec<(ChronoDuration, String)> {
    field
        .map(|f| f.split(';').filter_map(parse_lead).collect())
        .unwrap_or_default()
}

/// Expand an RRULE into concrete occurrences (UTC) within `[after, before]`.
/// Anchored at `anchor_utc` and evaluated in America/Toronto so wall-clock times
/// (e.g. 3pm) stay fixed across DST.
fn expand_occurrences(
    rrule_str: &str,
    anchor_utc: DateTime<Utc>,
    after: DateTime<Utc>,
    before: DateTime<Utc>,
    limit: u16,
) -> Result<Vec<DateTime<Utc>>> {
    let anchor_local = anchor_utc.with_timezone(&Toronto);
    let rule = rrule_str.trim().trim_start_matches("RRULE:");
    let spec = format!(
        "DTSTART;TZID=America/Toronto:{}\nRRULE:{}",
        anchor_local.format("%Y%m%dT%H%M%S"),
        rule
    );
    let set: rrule::RRuleSet = spec
        .parse()
        .map_err(|e| anyhow!("invalid recurrence rule {rrule_str:?}: {e}"))?;
    let res = set
        .after(after.with_timezone(&rrule::Tz::UTC))
        .before(before.with_timezone(&rrule::Tz::UTC))
        .all(limit);
    Ok(res.dates.into_iter().map(|d| d.with_timezone(&Utc)).collect())
}

/// The first occurrence strictly after `now`, if any (for list display).
fn next_occurrence(rrule_str: &str, anchor_utc: DateTime<Utc>, now: DateTime<Utc>) -> Option<DateTime<Utc>> {
    let before = now + ChronoDuration::days(366 * 5);
    expand_occurrences(rrule_str, anchor_utc, now, before, 1)
        .ok()
        .and_then(|v| v.into_iter().next())
}

/// Short human summary of an RRULE for `list` ("weekly on Tue", "daily", …).
fn humanize_rrule(rrule_str: &str) -> String {
    let up = rrule_str.to_uppercase();
    let field = |key: &str| -> Option<String> {
        up.split(';')
            .find_map(|p| p.strip_prefix(&format!("{key}=")).map(|v| v.to_string()))
    };
    let interval: i64 = field("INTERVAL").and_then(|v| v.parse().ok()).unwrap_or(1);
    let freq = field("FREQ").unwrap_or_default();
    let every = |unit: &str| if interval > 1 { format!("every {interval} {unit}s") } else { unit.to_string() };
    match freq.as_str() {
        "DAILY" => if interval > 1 { format!("every {interval} days") } else { "daily".into() },
        "WEEKLY" => {
            let days = field("BYDAY").map(|b| {
                if b == "MO,TU,WE,TH,FR" { "weekdays".to_string() }
                else {
                    let names: Vec<&str> = b.split(',').map(|d| match d {
                        "MO" => "Mon", "TU" => "Tue", "WE" => "Wed", "TH" => "Thu",
                        "FR" => "Fri", "SA" => "Sat", "SU" => "Sun", _ => d,
                    }).collect();
                    names.join(", ")
                }
            });
            match days {
                Some(d) if d == "weekdays" => "every weekday".into(),
                Some(d) => format!("{} on {d}", every("week")),
                None => every("week"),
            }
        }
        "MONTHLY" => {
            match field("BYMONTHDAY") {
                Some(n) => format!("{} on the {n}", every("month")),
                None => every("month"),
            }
        }
        "YEARLY" => every("year"),
        _ => rrule_str.to_string(),
    }
}

/// Materialize per-occurrence reminders for a recurring event within the
/// horizon, skipping (occurrence, label) pairs that already have rows. Returns
/// how many it created. Errors are logged, not propagated (best-effort roller).
async fn materialize_recurring(
    memory: &Memory,
    event_id: i64,
    rrule_str: &str,
    anchor_utc: DateTime<Utc>,
    leads: &[(ChronoDuration, String)],
    now: DateTime<Utc>,
) -> usize {
    let before = now + ChronoDuration::days(REMINDER_HORIZON_DAYS);
    let occs = match expand_occurrences(rrule_str, anchor_utc, now, before, 400) {
        Ok(o) => o,
        Err(e) => {
            warn!("calendar: rrule expand failed for event #{event_id}: {e}");
            return 0;
        }
    };
    let existing: std::collections::HashSet<(String, String)> = match memory
        .store
        .existing_reminder_keys(event_id)
        .await
    {
        Ok(v) => v.into_iter().collect(),
        Err(e) => {
            warn!("calendar: existing_reminder_keys failed for #{event_id}: {e}");
            return 0;
        }
    };
    let mut created = 0;
    for occ in occs {
        let occ_key = occ.to_rfc3339();
        for (dur, label) in leads {
            let remind_at = occ - *dur;
            if remind_at <= now {
                continue;
            }
            if existing.contains(&(occ_key.clone(), label.clone())) {
                continue;
            }
            if memory
                .store
                .insert_calendar_reminder(event_id, &remind_at.to_rfc3339(), label, &occ_key)
                .await
                .is_ok()
            {
                created += 1;
            }
        }
    }
    created
}

/// Escape a text value for an iCalendar property (RFC 5545 §3.3.11).
fn ics_escape(s: &str) -> String {
    s.replace('\\', "\\\\")
        .replace(';', "\\;")
        .replace(',', "\\,")
        .replace('\n', "\\n")
}

fn build_ics(
    uid: &str,
    title: &str,
    start_utc: DateTime<Utc>,
    end_utc: Option<DateTime<Utc>>,
    all_day: bool,
    location: Option<&str>,
    notes: Option<&str>,
    rrule: Option<&str>,
) -> String {
    let dtstamp = Utc::now().format("%Y%m%dT%H%M%SZ").to_string();
    let mut lines = vec![
        "BEGIN:VCALENDAR".to_string(),
        "VERSION:2.0".to_string(),
        "PRODID:-//Muninn//calendar//EN".to_string(),
        "BEGIN:VEVENT".to_string(),
        format!("UID:{uid}"),
        format!("DTSTAMP:{dtstamp}"),
    ];
    if all_day {
        lines.push(format!(
            "DTSTART;VALUE=DATE:{}",
            start_utc.with_timezone(&Toronto).format("%Y%m%d")
        ));
    } else {
        lines.push(format!("DTSTART:{}", start_utc.format("%Y%m%dT%H%M%SZ")));
        if let Some(end) = end_utc {
            lines.push(format!("DTEND:{}", end.format("%Y%m%dT%H%M%SZ")));
        }
    }
    if let Some(r) = rrule.map(|s| s.trim().trim_start_matches("RRULE:")).filter(|s| !s.is_empty()) {
        lines.push(format!("RRULE:{r}"));
    }
    lines.push(format!("SUMMARY:{}", ics_escape(title)));
    if let Some(loc) = location.filter(|s| !s.is_empty()) {
        lines.push(format!("LOCATION:{}", ics_escape(loc)));
    }
    if let Some(n) = notes.filter(|s| !s.is_empty()) {
        lines.push(format!("DESCRIPTION:{}", ics_escape(n)));
    }
    lines.push("END:VEVENT".to_string());
    lines.push("END:VCALENDAR".to_string());
    lines.join("\r\n") + "\r\n"
}

#[async_trait]
impl Tool for CalendarTool {
    fn name(&self) -> &str {
        "calendar"
    }

    fn definition(&self) -> ToolDefinition {
        let ids: Vec<&str> = self.accounts.iter().map(|a| a.id.as_str()).collect();
        ToolDefinition {
            tool_type: "function".to_string(),
            function: FunctionDefinition {
                name: "calendar".to_string(),
                description: format!(
                    "Manage appointments on the calendar and get reminded in time. \
USE THIS whenever the user wants to remember/schedule an appointment, event, or anything happening at a specific date/time (\"remember I have a dentist appointment Tuesday at 3\", \"add a meeting tomorrow 10am\", \"what's on my calendar?\", \"cancel my Friday appointment\"). \
actions: \
'add' (`title` + `when` required; `when` is natural language like \"next Tuesday at 3pm\" or \"June 20\"; optional `location`, `notes`, `duration_minutes` (default 60), and `reminders` to override the default lead times), \
'list' (upcoming appointments with their #id, who added each, and a lock on private ones), \
'remove' (cancel by `event_id` from list). \
This is ONE shared calendar for the whole household; each event records who added it. Set `visibility`='private' for a personal appointment (only the person who added it sees it in `list`); default 'public' (everyone sees it). \
Recurring events are supported: just phrase `when` as a repeat (\"every Tuesday at 3pm\", \"every weekday at 9am\", \"monthly on the 1st\", \"every morning at 7\") and Muninn repeats it and reminds before each occurrence; `remove` cancels the whole series. \
By default Muninn reminds the user 1 day before AND 1 hour before; the user can override per-appointment (\"remind me a week before\" → reminders=[\"1 week\"]). Reminders are delivered here in this conversation. \
Calendars: {}.",
                    ids.join(", ")
                ),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "action": { "type": "string", "enum": ["add","list","remove"], "description": "What to do." },
                        "title": { "type": "string", "description": "For add: what the appointment is (e.g. 'Dentist', 'Meeting with César')." },
                        "when": { "type": "string", "description": "For add: natural-language date/time, e.g. 'next Tuesday at 3pm', 'tomorrow 10am', 'June 20'. May be RECURRING — 'every Tuesday at 3pm', 'every weekday at 9am', 'monthly on the 1st', 'every morning at 7'. Resolved against Eastern time." },
                        "location": { "type": "string", "description": "For add: optional location." },
                        "notes": { "type": "string", "description": "For add: optional notes/details." },
                        "duration_minutes": { "type": "integer", "description": "For add: length in minutes (default 60). Ignored for all-day." },
                        "reminders": { "type": "array", "items": {"type": "string"}, "description": "For add: override reminder lead times, e.g. ['1 week','1 day']. Each is '<N> <minute|hour|day|week>'. Omit for the default (1 day + 1 hour)." },
                        "visibility": { "type": "string", "enum": ["public","private"], "description": "For add: 'public' (default — everyone sees it in list) or 'private' (only the person who added it). Use 'private' when the user says it's private/personal." },
                        "event_id": { "type": "integer", "description": "For remove: the appointment #id from list." },
                        "account": { "type": "string", "description": format!("Which calendar (id/name). Omit for default. Configured: {}.", ids.join(", ")) },
                        "limit": { "type": "integer", "description": "For list: max appointments (default 10)." }
                    },
                    "required": ["action"]
                }),
            },
        }
    }

    async fn execute(&self, arguments: &str, ctx: &ToolContext) -> Result<String> {
        let args: CalArgs =
            serde_json::from_str(arguments).context("Failed to parse calendar arguments")?;
        let action = args.action.trim().to_lowercase();
        debug!("calendar action={action} title={:?} when={:?}", args.title, args.when);
        match action.as_str() {
            "add" => self.add_event(&args, ctx).await,
            "list" => self.list_events(&args, ctx).await,
            "remove" | "cancel" | "delete" => self.remove_event(&args).await,
            other => Err(anyhow!("unknown calendar action '{other}'")),
        }
    }
}

// ── Reminder tick worker ────────────────────────────────────────────────────

/// Spawn the calendar reminder worker. Polls `calendar_reminders` each minute
/// and posts due reminders to their event's originating room+thread via the
/// matching transport — same delivery path as `scheduler.rs`.
pub fn spawn_calendar_reminder_worker(
    memory: Arc<Memory>,
    transports: HashMap<String, Arc<dyn Transport>>,
) -> JoinHandle<()> {
    tokio::spawn(async move {
        info!("Calendar reminder worker started (tick: {TICK_SECS}s)");
        let mut interval = tokio::time::interval(StdDuration::from_secs(TICK_SECS));
        loop {
            interval.tick().await;
            let now = Utc::now();

            // Roll recurring series forward: top up per-occurrence reminders
            // within the horizon (can't pre-create an infinite series at add time).
            match memory.store.list_active_recurring_events().await {
                Ok(events) => {
                    for ev in &events {
                        let Some(rr) = ev.rrule.as_deref().filter(|s| !s.is_empty()) else { continue };
                        let anchor = DateTime::parse_from_rfc3339(&ev.start_utc)
                            .map(|d| d.with_timezone(&Utc))
                            .unwrap_or(now);
                        let leads = parse_leads_field(ev.reminder_leads.as_deref());
                        if leads.is_empty() {
                            continue;
                        }
                        let n = materialize_recurring(&memory, ev.id, rr, anchor, &leads, now).await;
                        if n > 0 {
                            debug!("calendar roller: +{n} reminder(s) for recurring #{}", ev.id);
                        }
                    }
                }
                Err(e) => warn!("calendar roller: list_active_recurring_events failed: {e:?}"),
            }

            let due = match memory.store.get_due_calendar_reminders(&now.to_rfc3339()).await {
                Ok(rows) => rows,
                Err(e) => {
                    error!("Calendar worker: get_due_calendar_reminders failed: {e:?}");
                    continue;
                }
            };
            if due.is_empty() {
                continue;
            }
            info!("Calendar worker: {} due reminder(s)", due.len());

            for r in due {
                // Resolve thread root for thread-routed delivery.
                let thread_root = if let Some(tid) = r.topic_id {
                    match memory.store.get_topic(tid).await {
                        Ok(Some(t)) => t.thread_root_event_id,
                        _ => None,
                    }
                } else {
                    None
                };

                let start = DateTime::parse_from_rfc3339(&r.start_utc)
                    .map(|d| d.with_timezone(&Toronto))
                    .ok();
                let when = match (start, r.all_day) {
                    (Some(s), true) => s.format("%a %b %-d (all day)").to_string(),
                    (Some(s), false) => s.format("%a %b %-d at %-I:%M %p ADT").to_string(),
                    (None, _) => r.start_utc.clone(),
                };
                let mut body = format!("⏰ **Reminder** — {} is {} ({}).", r.title, when, r.label);
                if let Some(loc) = r.location.as_deref().filter(|s| !s.is_empty()) {
                    body.push_str(&format!("\n📍 {loc}"));
                }
                if let Some(n) = r.notes.as_deref().filter(|s| !s.is_empty()) {
                    body.push_str(&format!("\n{n}"));
                }

                if let Some((_id, transport)) = transports.iter().next() {
                    if let Err(e) = transport
                        .send_notice(&r.channel_id, &body, thread_root.as_deref())
                        .await
                    {
                        warn!("Calendar reminder #{} delivery failed: {e:?}", r.reminder_id);
                        // Leave it unfired so the next tick retries.
                        continue;
                    }
                } else {
                    warn!("Calendar reminder #{} — no transport registered", r.reminder_id);
                    continue;
                }

                if let Err(e) = memory
                    .store
                    .mark_calendar_reminder_fired(r.reminder_id, &now.to_rfc3339())
                    .await
                {
                    error!("Failed to mark reminder #{} fired: {e:?}", r.reminder_id);
                }
            }
        }
    })
}
