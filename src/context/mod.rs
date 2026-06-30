//! User Context Provider — the sensor-fusion spine that answers
//! "what's true about this person, right now?" as a typed, best-effort
//! snapshot. Held service (peer of `UserRegistry`/`DeviceRegistry`), consumed
//! by tools, workers, and the `!context` debug command. See
//! docs/DESIGN-context-provider.md for the full design.
//!
//! v0 dimensions: Time (pure compute), Surface (caller hint), Location
//! (HA `device_tracker` home/away + GPS), Presence (who's home). Each source
//! fails open — a missing dimension is `None`, never an error. Location and
//! presence are TTL-cached; time/surface are computed fresh (cheap).
use std::collections::HashMap;
use std::time::{Duration, Instant};

use chrono::{Datelike, Timelike, Utc};
use chrono_tz::America::Toronto;
use reqwest::Client;
use serde::Serialize;
use serde_json::Value;
use tokio::sync::Mutex;
use tracing::debug;

use crate::identity::UserConfig;

/// TTL for the HA-backed dimensions. Location moves slowly; presence a touch
/// faster. Both are short enough that "now" stays honest, long enough that a
/// burst of turns doesn't hammer HA.
const LOCATION_TTL: Duration = Duration::from_secs(45);
const PRESENCE_TTL: Duration = Duration::from_secs(30);

/// A context dimension a consumer can request. Consumers ask for only what they
/// need so nobody pays to compute the whole world per turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
pub enum Dim {
    Time,
    Surface,
    Location,
    Presence,
}

/// Caller-supplied facts about the surface a request arrived on. Cheap and
/// known by the caller already (channel/device), so it's passed in rather than
/// re-derived.
#[derive(Debug, Clone, Default)]
pub struct SurfaceHint {
    /// "voice_room" | "remote_text" | "web" | "command".
    pub kind: String,
    /// Physical room slug when known (voice devices); None for remote text.
    pub room: Option<String>,
    pub has_speaker: bool,
    pub has_screen: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct TimeCtx {
    /// Human local stamp, e.g. "2026-06-08 13:45 ADT".
    pub local: String,
    /// early-morning | morning | midday | afternoon | evening | night | late-night
    pub part_of_day: String,
    /// breakfast | lunch | dinner, when inside a meal window.
    pub meal_window: Option<String>,
    /// weekday | weekend
    pub day_type: String,
    pub weekday: String,
    /// 22:00–07:00 local.
    pub quiet_hours: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct SurfaceCtx {
    pub kind: String,
    pub room: Option<String>,
    pub has_speaker: bool,
    pub has_screen: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct LocationCtx {
    /// HA `device_tracker` state: "home", "not_home", or a zone name ("Work").
    pub zone: Option<String>,
    pub is_home: Option<bool>,
    pub gps: Option<(f64, f64)>,
    pub source_entity: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct PresenceCtx {
    /// Display names of users confidently home.
    pub who_home: Vec<String>,
    pub home_count: usize,
    /// Display names whose trackers couldn't be resolved (unknown/unavailable).
    /// We can't assert they're away, so they hold back an "alone" verdict.
    pub uncertain: Vec<String>,
    /// `Some(true)` only when the requester is home AND every other tracked user
    /// is *confidently* away (none uncertain). `Some(false)` when someone else is
    /// home. `None` when it can't be determined (requester location unknown, or
    /// another member's tracker is unknown) — so we never deadpan "you're alone"
    /// off a flaky GPS reading.
    pub alone: Option<bool>,
}

/// The unified snapshot. Every field is `Option<_>` — a degraded source simply
/// leaves its slot empty.
#[derive(Debug, Clone, Default, Serialize)]
pub struct ContextBundle {
    pub user_id: String,
    pub as_of: String,
    pub time: Option<TimeCtx>,
    pub surface: Option<SurfaceCtx>,
    pub location: Option<LocationCtx>,
    pub presence: Option<PresenceCtx>,
    /// Derived semantic facts, e.g. "out, around lunch", "home, in the basement".
    pub semantic: Vec<String>,
}

/// Per-user config slice the provider needs (built from `[[users]]`).
#[derive(Debug, Clone)]
struct UserCtx {
    user_id: String,
    display_name: String,
    /// All trackers for this person (singular `device_tracker` + the
    /// `device_trackers` list, deduped). Home if ANY reads home.
    trackers: Vec<String>,
    #[allow(dead_code)] // consumed in v1 (Bermuda room-level presence)
    ble_id: Option<String>,
}

/// A user's resolved home/away verdict, fusing all their trackers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Pres {
    Home,
    Away,
    Unknown,
}

pub struct ContextProvider {
    client: Client,
    ha_url: Option<String>,
    ha_token: Option<String>,
    users: Vec<UserCtx>,
    loc_cache: Mutex<HashMap<String, (Instant, Option<LocationCtx>)>>,
    pres_cache: Mutex<HashMap<String, (Instant, Option<PresenceCtx>)>>,
}

impl ContextProvider {
    pub fn new(ha_url: Option<&str>, ha_token: Option<&str>, users: &[UserConfig]) -> Self {
        let users = users
            .iter()
            .map(|u| {
                let mut trackers: Vec<String> = Vec::new();
                for t in u.device_tracker.iter().chain(u.device_trackers.iter().flatten()) {
                    let t = t.trim().to_string();
                    if !t.is_empty() && !trackers.contains(&t) {
                        trackers.push(t);
                    }
                }
                UserCtx {
                    user_id: u.user_id.clone(),
                    display_name: u.display_name.clone(),
                    trackers,
                    ble_id: u.ble_id.clone(),
                }
            })
            .collect();
        Self {
            client: Client::builder()
                .timeout(Duration::from_secs(6))
                .build()
                .expect("Failed to build context HTTP client"),
            ha_url: ha_url.map(|s| s.trim_end_matches('/').to_string()),
            ha_token: ha_token.map(|s| s.to_string()),
            users,
            loc_cache: Mutex::new(HashMap::new()),
            pres_cache: Mutex::new(HashMap::new()),
        }
    }

    /// Build a best-effort context snapshot for `user_id`, computing only the
    /// requested dimensions. Never errors — degraded sources leave `None`.
    pub async fn snapshot(&self, user_id: &str, dims: &[Dim], surface: &SurfaceHint) -> ContextBundle {
        let now_local = Utc::now().with_timezone(&Toronto);
        let mut b = ContextBundle {
            user_id: user_id.to_string(),
            as_of: now_local.format("%Y-%m-%d %H:%M %Z").to_string(),
            ..Default::default()
        };

        if dims.contains(&Dim::Time) {
            b.time = Some(Self::time_ctx());
        }
        if dims.contains(&Dim::Surface) {
            b.surface = Some(SurfaceCtx {
                kind: surface.kind.clone(),
                room: surface.room.clone(),
                has_speaker: surface.has_speaker,
                has_screen: surface.has_screen,
            });
        }
        if dims.contains(&Dim::Location) {
            b.location = self.location(user_id).await;
        }
        if dims.contains(&Dim::Presence) {
            b.presence = self.presence(user_id).await;
        }

        b.semantic = derive(&b);
        b
    }

    // ─── Time (pure compute) ─────────────────────────────────────────────

    fn time_ctx() -> TimeCtx {
        let dt = Utc::now().with_timezone(&Toronto);
        let h = dt.hour();
        let part_of_day = match h {
            0..=4 => "late-night",
            5..=7 => "early-morning",
            8..=10 => "morning",
            11..=13 => "midday",
            14..=16 => "afternoon",
            17..=20 => "evening",
            _ => "night",
        }
        .to_string();
        let meal_window = Self::meal_window(h, dt.minute()).map(|s| s.to_string());
        let weekend = matches!(dt.weekday(), chrono::Weekday::Sat | chrono::Weekday::Sun);
        TimeCtx {
            local: dt.format("%Y-%m-%d %H:%M %Z").to_string(),
            part_of_day,
            meal_window,
            day_type: if weekend { "weekend" } else { "weekday" }.to_string(),
            weekday: dt.format("%A").to_string(),
            quiet_hours: h >= 22 || h < 7,
        }
    }

    /// Default meal windows (local). Per-user/learned windows land in v2.
    fn meal_window(hour: u32, minute: u32) -> Option<&'static str> {
        let t = hour * 60 + minute;
        const BREAKFAST: (u32, u32) = (6 * 60, 9 * 60);
        const LUNCH: (u32, u32) = (11 * 60 + 30, 13 * 60 + 30);
        const DINNER: (u32, u32) = (17 * 60 + 30, 20 * 60);
        if (BREAKFAST.0..BREAKFAST.1).contains(&t) {
            Some("breakfast")
        } else if (LUNCH.0..LUNCH.1).contains(&t) {
            Some("lunch")
        } else if (DINNER.0..DINNER.1).contains(&t) {
            Some("dinner")
        } else {
            None
        }
    }

    // ─── Location (HA device_tracker) ────────────────────────────────────

    async fn location(&self, user_id: &str) -> Option<LocationCtx> {
        if let Some((at, v)) = self.loc_cache.lock().await.get(user_id) {
            if at.elapsed() < LOCATION_TTL {
                return v.clone();
            }
        }
        let trackers = self.trackers_for(user_id);
        let loc = self.fetch_location(&trackers).await;
        self.loc_cache
            .lock()
            .await
            .insert(user_id.to_string(), (Instant::now(), loc.clone()));
        loc
    }

    /// Fuse all of a user's trackers into one location: home wins immediately;
    /// otherwise prefer a definite away reading over an unknown one. `is_home`
    /// is `None` when every tracker reads unknown/unavailable (so derivation
    /// never claims "away" off a dropped GPS fix).
    async fn fetch_location(&self, trackers: &[String]) -> Option<LocationCtx> {
        if trackers.is_empty() {
            return None;
        }
        let mut fallback: Option<LocationCtx> = None;
        for t in trackers {
            let Some(state) = self.ha_state(t).await else { continue };
            let zone = state.get("state").and_then(|s| s.as_str()).unwrap_or("").to_string();
            let attrs = state.get("attributes");
            let gps = match (
                attrs.and_then(|a| a.get("latitude")).and_then(|v| v.as_f64()),
                attrs.and_then(|a| a.get("longitude")).and_then(|v| v.as_f64()),
            ) {
                (Some(lat), Some(lon)) => Some((lat, lon)),
                _ => None,
            };
            match classify(&zone) {
                Pres::Home => {
                    return Some(LocationCtx {
                        zone: Some(zone),
                        is_home: Some(true),
                        gps,
                        source_entity: t.clone(),
                    })
                }
                Pres::Away => {
                    if fallback.as_ref().map(|f| f.is_home != Some(false)).unwrap_or(true) {
                        fallback = Some(LocationCtx {
                            zone: Some(zone),
                            is_home: Some(false),
                            gps,
                            source_entity: t.clone(),
                        });
                    }
                }
                Pres::Unknown => {
                    if fallback.is_none() {
                        fallback = Some(LocationCtx {
                            zone: Some(zone),
                            is_home: None,
                            gps,
                            source_entity: t.clone(),
                        });
                    }
                }
            }
        }
        fallback
    }

    // ─── Presence (who's home) ───────────────────────────────────────────

    async fn presence(&self, user_id: &str) -> Option<PresenceCtx> {
        if let Some((at, v)) = self.pres_cache.lock().await.get(user_id) {
            if at.elapsed() < PRESENCE_TTL {
                return v.clone();
            }
        }
        let pres = self.fetch_presence(user_id).await;
        self.pres_cache
            .lock()
            .await
            .insert(user_id.to_string(), (Instant::now(), pres.clone()));
        pres
    }

    async fn fetch_presence(&self, user_id: &str) -> Option<PresenceCtx> {
        // Need HA + at least one tracked user to say anything.
        self.ha_url.as_ref()?;
        let tracked: Vec<&UserCtx> = self
            .users
            .iter()
            .filter(|u| !u.trackers.is_empty())
            .collect();
        if tracked.is_empty() {
            return None;
        }
        let mut who_home = Vec::new();
        let mut uncertain = Vec::new();
        let mut requester = Pres::Unknown;
        // Sequential is fine for a handful of household members; v1 parallelizes.
        for u in &tracked {
            let p = self.user_presence(u).await;
            match p {
                Pres::Home => who_home.push(u.display_name.clone()),
                Pres::Unknown => uncertain.push(u.display_name.clone()),
                Pres::Away => {}
            }
            if u.user_id == user_id {
                requester = p;
            }
        }
        let home_count = who_home.len();
        // The requester (when home) is counted in who_home, so "others home" is
        // home_count - 1. Only call "alone" when no one else is home AND no one
        // else's tracker is uncertain (unknown ≠ away).
        let alone = match requester {
            Pres::Home => {
                if home_count > 1 {
                    Some(false)
                } else if !uncertain.is_empty() {
                    None
                } else {
                    Some(true)
                }
            }
            _ => None,
        };
        Some(PresenceCtx {
            who_home,
            home_count,
            uncertain,
            alone,
        })
    }

    /// Fuse a user's trackers into a single home/away/unknown verdict: home if
    /// ANY tracker reads home; away if none home but at least one is a definite
    /// away/zone; unknown if every tracker is unknown/unavailable/unreachable.
    async fn user_presence(&self, u: &UserCtx) -> Pres {
        let mut seen_away = false;
        for t in &u.trackers {
            if let Some(s) = self.ha_state(t).await {
                let z = s.get("state").and_then(|x| x.as_str()).unwrap_or("");
                match classify(z) {
                    Pres::Home => return Pres::Home,
                    Pres::Away => seen_away = true,
                    Pres::Unknown => {}
                }
            }
        }
        if seen_away {
            Pres::Away
        } else {
            Pres::Unknown
        }
    }

    // ─── HA helper ───────────────────────────────────────────────────────

    /// GET one HA entity state as JSON. Fail-open: any error/missing config → None.
    async fn ha_state(&self, entity: &str) -> Option<Value> {
        let (url, token) = match (&self.ha_url, &self.ha_token) {
            (Some(u), Some(t)) => (u, t),
            _ => return None,
        };
        match self
            .client
            .get(format!("{url}/api/states/{entity}"))
            .header("Authorization", format!("Bearer {token}"))
            .send()
            .await
        {
            Ok(resp) => match resp.json::<Value>().await {
                Ok(v) => Some(v),
                Err(e) => {
                    debug!("[context] parse {entity} failed: {e}");
                    None
                }
            },
            Err(e) => {
                debug!("[context] fetch {entity} failed: {e}");
                None
            }
        }
    }

    fn trackers_for(&self, user_id: &str) -> Vec<String> {
        self.users
            .iter()
            .find(|u| u.user_id == user_id || u.display_name.eq_ignore_ascii_case(user_id))
            .map(|u| u.trackers.clone())
            .unwrap_or_default()
    }

    /// Human-readable dump for the `!context` debug command.
    pub fn summary(bundle: &ContextBundle) -> String {
        let mut out = format!("🧭 Context for `{}` (as of {})\n", bundle.user_id, bundle.as_of);
        if let Some(t) = &bundle.time {
            out.push_str(&format!(
                "• Time: {} · {} · {}{}{}\n",
                t.local,
                t.part_of_day,
                t.day_type,
                t.meal_window.as_deref().map(|m| format!(" · {m} time")).unwrap_or_default(),
                if t.quiet_hours { " · quiet-hours" } else { "" },
            ));
        }
        if let Some(s) = &bundle.surface {
            out.push_str(&format!(
                "• Surface: {}{}\n",
                s.kind,
                s.room.as_deref().map(|r| format!(" (room: {r})")).unwrap_or_default(),
            ));
        }
        match &bundle.location {
            Some(l) => out.push_str(&format!(
                "• Location: {}{}\n",
                l.zone.as_deref().unwrap_or("unknown"),
                l.gps.map(|(la, lo)| format!(" ({la:.4},{lo:.4})")).unwrap_or_default(),
            )),
            None => out.push_str("• Location: (no tracker configured / unavailable)\n"),
        }
        match &bundle.presence {
            Some(p) => out.push_str(&format!(
                "• Presence: {} home [{}]{}{}\n",
                p.home_count,
                p.who_home.join(", "),
                if p.uncertain.is_empty() {
                    String::new()
                } else {
                    format!(" · uncertain: {}", p.uncertain.join(", "))
                },
                match p.alone {
                    Some(true) => " · you're alone",
                    Some(false) => " · not alone",
                    None => " · alone? unsure",
                },
            )),
            None => out.push_str("• Presence: (unavailable)\n"),
        }
        if !bundle.semantic.is_empty() {
            out.push_str(&format!("• Read: {}\n", bundle.semantic.join(" · ")));
        }
        out
    }
}

/// Classify a single HA tracker/person state string into home/away/unknown.
/// "home" → Home; "" / "unknown" / "unavailable" → Unknown; anything else
/// (`not_home` or a named zone like "Work") → Away.
fn classify(zone: &str) -> Pres {
    let z = zone.trim().to_lowercase();
    if z == "home" {
        Pres::Home
    } else if z.is_empty() || z == "unknown" || z == "unavailable" {
        Pres::Unknown
    } else {
        Pres::Away
    }
}

// ─── Derivation (rules-first; raw → semantic) ────────────────────────────

/// Turn the raw dimensions into a few semantic facts a router/LLM can act on.
/// Deterministic rules only — the LLM-fusion fallback lands in v2.
fn derive(b: &ContextBundle) -> Vec<String> {
    let mut out = Vec::new();
    let meal = b.time.as_ref().and_then(|t| t.meal_window.clone());
    let is_home = b.location.as_ref().and_then(|l| l.is_home);

    match is_home {
        Some(false) => {
            if let Some(m) = &meal {
                out.push(format!("out, around {m}"));
            } else {
                out.push("away from home".to_string());
            }
        }
        Some(true) => {
            match b.surface.as_ref().and_then(|s| s.room.clone()) {
                Some(room) => out.push(format!("home, in the {room}")),
                None => out.push("home".to_string()),
            }
            if b.presence.as_ref().and_then(|p| p.alone) == Some(true) {
                out.push("alone".to_string());
            }
        }
        None => {}
    }

    if b.time.as_ref().map(|t| t.quiet_hours) == Some(true) {
        out.push("quiet hours".to_string());
    }
    out
}
