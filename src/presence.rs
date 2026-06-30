//! Presence engine — the single "who and what is where" brain, shared by the
//! `presence` LLM tool (voice) and the map's `/map/people` HTTP endpoint. Reads
//! Home Assistant `person`/`device_tracker` state once and derives per-person /
//! per-car location, co-location clusters, and nearest-car — always carrying the
//! AGE of each position fix.
//!
//! ★ Freshness is mandatory: a 3-day-old GPS fix is not "where they are now".
//! Fixes older than `stale_secs` are treated as "location unknown", never
//! clustered, never reported as a current place (a stale fix once placed a user
//! at a venue they'd left weeks earlier). A named-zone STATE (e.g.
//! "Work") is NOT subject to staleness — HA holds zone membership until
//! the device next reports.
use anyhow::{Context, Result};
use chrono::{DateTime, Utc};
use reqwest::Client;
use serde_json::{json, Value};

use crate::identity::UserConfig;

/// Default: a GPS fix older than this is "location unknown", not a place.
pub const DEFAULT_STALE_SECS: i64 = 1800; // 30 min
/// Default: two fresh fixes within this many metres = same place.
pub const DEFAULT_COLOCATE_M: f64 = 150.0;

/// Slimmed, owned view of one tracked person (from `[[users]]`).
#[derive(Clone)]
pub struct PersonCfg {
    pub name: String,
    pub trackers: Vec<String>,
}

/// What we know about one positioned entity (person or car).
pub struct Located {
    pub name: String,
    pub is_car: bool,
    /// Resolved place: a named zone ("home", "Work"), or None when away.
    pub zone: Option<String>,
    /// Best (freshest) GPS fix, if any: (lat, lon, age_secs, accuracy_m).
    pub gps: Option<(f64, f64, i64, Option<f64>)>,
}

impl Located {
    pub fn at_home(&self) -> bool {
        self.zone.as_deref() == Some("home")
    }
    pub fn age(&self) -> Option<i64> {
        self.gps.map(|g| g.2)
    }
    pub fn fresh_gps(&self, stale: i64) -> Option<(f64, f64)> {
        self.gps.and_then(|(la, lo, age, _)| (age <= stale).then_some((la, lo)))
    }
    fn zone_key(&self) -> Option<String> {
        match self.zone.as_deref() {
            Some(z) if z != "not_home" => Some(z.to_string()),
            _ => None,
        }
    }
}

/// A full point-in-time presence reading.
pub struct Snapshot {
    pub located: Vec<Located>,
    pub home: Option<(f64, f64)>,
    /// (place label, member labels) — only includes places with ≥1 member.
    pub clusters: Vec<(String, Vec<String>)>,
    /// Zone state-label → center (lat, lon). Lets the map place a marker at a
    /// known place (home/work) when a stationary phone's own GPS has gone stale
    /// — zone membership is reliable even when the device stops reporting coords.
    pub zone_coords: std::collections::HashMap<String, (f64, f64)>,
}

pub struct PresenceEngine {
    client: Client,
    ha_url: String,
    ha_token: String,
    people: Vec<PersonCfg>,
    stale_secs: i64,
    colocate_m: f64,
}

impl PresenceEngine {
    pub fn from_config(
        ha_url: &str,
        ha_token: &str,
        users: &[UserConfig],
        stale_secs: Option<i64>,
        colocate_m: Option<f64>,
    ) -> Self {
        let people = users
            .iter()
            .filter_map(|u| {
                let mut trackers: Vec<String> = Vec::new();
                if let Some(t) = &u.device_tracker {
                    trackers.push(t.clone());
                }
                for t in u.device_trackers.iter().flatten() {
                    if !trackers.contains(t) {
                        trackers.push(t.clone());
                    }
                }
                (!trackers.is_empty()).then(|| PersonCfg { name: u.display_name.clone(), trackers })
            })
            .collect();
        Self {
            client: Client::builder()
                .timeout(std::time::Duration::from_secs(10))
                .build()
                .expect("Failed to build HTTP client"),
            ha_url: ha_url.trim_end_matches('/').to_string(),
            ha_token: ha_token.to_string(),
            people,
            stale_secs: stale_secs.unwrap_or(DEFAULT_STALE_SECS),
            colocate_m: colocate_m.unwrap_or(DEFAULT_COLOCATE_M),
        }
    }

    pub fn stale_secs(&self) -> i64 {
        self.stale_secs
    }

    async fn fetch_states(&self) -> Result<Vec<Value>> {
        let resp = self
            .client
            .get(format!("{}/api/states", self.ha_url))
            .header("Authorization", format!("Bearer {}", self.ha_token))
            .send()
            .await
            .context("Failed to reach Home Assistant")?;
        if !resp.status().is_success() {
            anyhow::bail!("Home Assistant error (HTTP {})", resp.status());
        }
        resp.json().await.context("Failed to parse HA states")
    }

    /// One HA fetch → people fused, cars auto-detected, clusters computed.
    pub async fn snapshot(&self) -> Result<Snapshot> {
        let states = self.fetch_states().await?;
        let now = Utc::now();

        let mut by_id: std::collections::HashMap<&str, &Value> = std::collections::HashMap::new();
        for s in &states {
            if let Some(id) = s.get("entity_id").and_then(|v| v.as_str()) {
                by_id.insert(id, s);
            }
        }

        let home = by_id.get("zone.home").and_then(|z| {
            let a = z.get("attributes")?;
            Some((a.get("latitude")?.as_f64()?, a.get("longitude")?.as_f64()?))
        });

        // Zone centers, keyed by the label a device_tracker reports while inside
        // (its friendly_name, e.g. "Alice Work"). Trackers in zone.home report
        // the literal state "home", so map that explicitly too.
        let mut zone_coords: std::collections::HashMap<String, (f64, f64)> =
            std::collections::HashMap::new();
        for s in &states {
            let Some(id) = s.get("entity_id").and_then(|v| v.as_str()) else { continue };
            if !id.starts_with("zone.") { continue }
            let Some(a) = s.get("attributes") else { continue };
            let (Some(lat), Some(lon)) = (
                a.get("latitude").and_then(|v| v.as_f64()),
                a.get("longitude").and_then(|v| v.as_f64()),
            ) else { continue };
            if let Some(fname) = a.get("friendly_name").and_then(|v| v.as_str()) {
                zone_coords.insert(fname.to_string(), (lat, lon));
            }
        }
        if let Some(h) = home {
            zone_coords.insert("home".to_string(), h);
        }

        let mut located: Vec<Located> = Vec::new();

        // People — fuse trackers: home wins; else first named zone; else
        // not_home; freshest GPS-bearing tracker for coordinates.
        for p in &self.people {
            let mut zone: Option<String> = None;
            let mut best_gps: Option<(f64, f64, i64, Option<f64>)> = None;
            for t in &p.trackers {
                let Some(obj) = by_id.get(t.as_str()) else { continue };
                let state = obj.get("state").and_then(|v| v.as_str()).unwrap_or("");
                if let Some(z) = classify(state) {
                    match (zone.as_deref(), z.as_str()) {
                        (Some("home"), _) => {}
                        (_, "home") => zone = Some(z),
                        (None, _) => zone = Some(z),
                        (Some("not_home"), other) if other != "not_home" => zone = Some(z),
                        _ => {}
                    }
                }
                if let Some(g) = read_gps(obj, now) {
                    if best_gps.is_none_or(|b| g.2 < b.2) {
                        best_gps = Some(g);
                    }
                }
            }
            located.push(Located { name: p.name.clone(), is_car: false, zone, gps: best_gps });
        }

        // Cars — auto-detect Tesla location trackers `device_tracker.*_location_2`.
        for s in &states {
            let Some(id) = s.get("entity_id").and_then(|v| v.as_str()) else { continue };
            if let Some(stem) = id
                .strip_prefix("device_tracker.")
                .and_then(|r| r.strip_suffix("_location_2"))
            {
                let state = s.get("state").and_then(|v| v.as_str()).unwrap_or("");
                located.push(Located {
                    name: stem.to_uppercase(),
                    is_car: true,
                    zone: classify(state),
                    gps: read_gps(s, now),
                });
            }
        }

        let clusters = self.cluster(&located);
        Ok(Snapshot { located, home, clusters, zone_coords })
    }

    /// Group by named zone; away entities with a FRESH fix cluster by GPS.
    fn cluster(&self, located: &[Located]) -> Vec<(String, Vec<String>)> {
        let mut clusters: Vec<(String, Vec<String>)> = Vec::new();
        let mut gps_clusters: Vec<((f64, f64), usize)> = Vec::new();
        for e in located {
            let label = if e.is_car { format!("{} (car)", e.name) } else { e.name.clone() };
            if let Some(zk) = e.zone_key() {
                match clusters.iter_mut().find(|c| c.0 == zk) {
                    Some(c) => c.1.push(label),
                    None => clusters.push((zk, vec![label])),
                }
            } else if let Some(pos) = e.fresh_gps(self.stale_secs) {
                let found = gps_clusters
                    .iter()
                    .find(|(c, _)| haversine(*c, pos) <= self.colocate_m)
                    .map(|(_, i)| *i);
                match found {
                    Some(i) => clusters[i].1.push(label),
                    None => {
                        clusters.push(("an unnamed spot".to_string(), vec![label]));
                        gps_clusters.push((pos, clusters.len() - 1));
                    }
                }
            }
        }
        clusters
    }

    /// Human-readable summary for the LLM `presence` tool. `subject` filters to
    /// one person/car name (case-insensitive substring) when set.
    pub fn render_text(&self, snap: &Snapshot, subject: Option<&str>) -> String {
        let focus = subject.map(|s| s.to_lowercase());
        let matches = |name: &str| focus.as_ref().is_none_or(|f| name.to_lowercase().contains(f));
        let mut out = String::new();

        out.push_str("PEOPLE\n");
        for e in snap.located.iter().filter(|e| !e.is_car && matches(&e.name)) {
            out.push_str(&self.render_entity(e));
        }
        out.push_str("\nCARS\n");
        for e in snap.located.iter().filter(|e| e.is_car && matches(&e.name)) {
            out.push_str(&self.render_entity(e));
        }

        let together: Vec<&(String, Vec<String>)> =
            snap.clusters.iter().filter(|c| c.1.len() >= 2).collect();
        if !together.is_empty() {
            out.push_str("\nTOGETHER\n");
            for (place, members) in together {
                out.push_str(&format!("  • {} — at {}\n", members.join(", "), place));
            }
        }

        let home_cars: Vec<&Located> =
            snap.located.iter().filter(|e| e.is_car && e.at_home()).collect();
        out.push_str("\nCARS AT HOME: ");
        if home_cars.is_empty() {
            out.push_str("none");
            if let Some(h) = snap.home {
                let mut nearest: Option<(String, f64)> = None;
                for c in snap.located.iter().filter(|e| e.is_car) {
                    if let Some(pos) = c.fresh_gps(self.stale_secs) {
                        let d = haversine(h, pos);
                        if nearest.as_ref().is_none_or(|(_, best)| d < *best) {
                            nearest = Some((c.name.clone(), d));
                        }
                    }
                }
                if let Some((name, d)) = nearest {
                    out.push_str(&format!(" (nearest: {} at {:.1} km)", name, d / 1000.0));
                }
            }
        } else {
            out.push_str(
                &home_cars.iter().map(|c| c.name.as_str()).collect::<Vec<_>>().join(", "),
            );
        }
        out.push('\n');
        out
    }

    fn render_entity(&self, e: &Located) -> String {
        let age_note = e.age().map(|a| format!(" (fix {})", human_age(a))).unwrap_or_default();
        let place = match e.zone.as_deref() {
            Some("home") => "home".to_string(),
            Some("not_home") | None => match (e.fresh_gps(self.stale_secs), e.gps) {
                (Some((la, lo)), _) => format!("away (near {la:.4}, {lo:.4})"),
                (None, Some(_)) => "away — location unknown (last fix stale)".to_string(),
                (None, None) => "location unknown (no GPS)".to_string(),
            },
            Some(zone) => zone.to_string(),
        };
        format!("  • {} — {}{}\n", e.name, place, age_note)
    }

    /// GeoJSON FeatureCollection for the map's people layer. A marker is placed
    /// from a FRESH GPS fix when available (precise); otherwise, if the entity is
    /// in a known zone (home/work), it falls back to that zone's center so a
    /// stationary phone that stopped reporting coords still shows at the right
    /// place (`approx: true`). Only when there's neither — away with no fresh
    /// fix — is the entity omitted. Each marker carries name, kind, place, and
    /// fix age so the UI can show "Oz · home · 4m ago".
    pub fn geojson(&self, snap: &Snapshot) -> Value {
        let mut features = Vec::new();
        for e in &snap.located {
            let named_zone = e.zone.as_deref().filter(|z| *z != "not_home");
            // Precise fresh fix wins; else pin to the zone center if we know it.
            let (lat, lon, approx) = match e.fresh_gps(self.stale_secs) {
                Some((la, lo)) => (la, lo, false),
                None => match named_zone.and_then(|z| snap.zone_coords.get(z)) {
                    Some(&(la, lo)) => (la, lo, true),
                    None => continue,
                },
            };
            let place = named_zone.map(|z| z.to_string()).unwrap_or_else(|| "away".to_string());
            features.push(json!({
                "type": "Feature",
                "geometry": { "type": "Point", "coordinates": [lon, lat] },
                "properties": {
                    "name": e.name,
                    "kind": if e.is_car { "car" } else { "person" },
                    "place": place,
                    "approx": approx,
                    "age_secs": e.age(),
                    "age": e.age().map(human_age),
                }
            }));
        }
        json!({ "type": "FeatureCollection", "features": features })
    }
}

fn haversine(a: (f64, f64), b: (f64, f64)) -> f64 {
    let r = 6_371_000.0_f64;
    let p = std::f64::consts::PI / 180.0;
    let dlat = (b.0 - a.0) * p;
    let dlon = (b.1 - a.1) * p;
    let x = (dlat / 2.0).sin().powi(2)
        + (a.0 * p).cos() * (b.0 * p).cos() * (dlon / 2.0).sin().powi(2);
    2.0 * r * x.sqrt().asin()
}

/// "home"/"<Zone Name>"/"not_home" → Some; "unknown"/"unavailable"/"" → None.
fn classify(state: &str) -> Option<String> {
    match state {
        "" | "unknown" | "unavailable" => None,
        other => Some(other.to_string()),
    }
}

/// (lat, lon, age_secs, accuracy) from a state object; last_updated = fix age.
fn read_gps(obj: &Value, now: DateTime<Utc>) -> Option<(f64, f64, i64, Option<f64>)> {
    let attrs = obj.get("attributes")?;
    let lat = attrs.get("latitude").and_then(|v| v.as_f64())?;
    let lon = attrs.get("longitude").and_then(|v| v.as_f64())?;
    let acc = attrs.get("gps_accuracy").and_then(|v| v.as_f64());
    let ts = obj
        .get("last_updated")
        .or_else(|| obj.get("last_changed"))
        .and_then(|v| v.as_str())
        .and_then(|s| DateTime::parse_from_rfc3339(s).ok())
        .map(|d| d.with_timezone(&Utc))
        .unwrap_or(now);
    let age = (now - ts).num_seconds().max(0);
    Some((lat, lon, age, acc))
}

fn human_age(secs: i64) -> String {
    if secs < 90 {
        format!("{secs}s ago")
    } else if secs < 5400 {
        format!("{}m ago", secs / 60)
    } else if secs < 172_800 {
        format!("{:.1}h ago", secs as f64 / 3600.0)
    } else {
        format!("{:.1} days ago", secs as f64 / 86_400.0)
    }
}
