//! Self-hosted OpenStreetMap tools — `geocode` + `route`.
//!
//! Both wrap a self-hosted maps stack (Photon geocoding + Valhalla
//! routing, behind a reverse-proxy origin at `maps_url`, default `http://localhost:8090`).
//! **Geocoding (Photon) is WORLDWIDE**; **routing (Valhalla) covers North &
//! Central America and Europe**. Route snapshots render over the planet-wide
//! Protomaps tiles via tileserver-gl `/render`. The tool descriptions state the
//! routing coverage so the LLM doesn't promise journeys elsewhere. See
//! `reference_osm_selfhosted_46`.

use std::time::Duration;

use anyhow::{Context, Result};
use async_trait::async_trait;
use reqwest::Client;
use serde::Deserialize;
use serde_json::{json, Value};
use tracing::{debug, warn};

use super::{FunctionDefinition, Tool, ToolContext, ToolDefinition};
use crate::media::{MediaQueue, PendingImage};

const DEFAULT_BASE: &str = "http://localhost:8090";

/// Static-map render size + look (tileserver-gl `/render` endpoint).
const MAP_W: u32 = 800;
const MAP_H: u32 = 500;
/// Cap path vertices so the static-map GET URL stays well-bounded; a decimated
/// line is visually identical at snapshot resolution.
const MAX_PATH_POINTS: usize = 150;

fn http() -> Client {
    Client::builder()
        .timeout(Duration::from_secs(15))
        .build()
        .expect("Failed to build HTTP client")
}

/// Coverage note for routing failures (Valhalla import scope).
/// Combined NA + Central America + Europe tileset (phase-2 shipped 2026-06-20).
const ROUTE_COVERAGE: &str = "routing covers North & Central America and Europe";

/// Build a human-readable label from a Photon GeoJSON feature's `properties`.
/// Photon has no single `display_name`, so assemble one from the address parts.
fn photon_label(props: &Value) -> String {
    let g = |k: &str| props.get(k).and_then(|v| v.as_str()).map(str::to_string);
    let mut parts: Vec<String> = Vec::new();
    if let Some(name) = g("name") {
        parts.push(name);
    } else if let Some(street) = g("street") {
        match g("housenumber") {
            Some(hn) => parts.push(format!("{hn} {street}")),
            None => parts.push(street),
        }
    }
    for k in ["city", "district", "county", "state", "country"] {
        if let Some(v) = g(k) {
            if !parts.iter().any(|p| p == &v) {
                parts.push(v);
            }
        }
    }
    if parts.is_empty() { "(unnamed place)".to_string() } else { parts.join(", ") }
}

/// Parse the Nth feature of a Photon GeoJSON response into (lat, lon, label).
fn photon_feature(resp: &Value, idx: usize) -> Option<(f64, f64, String)> {
    let f = resp.get("features")?.as_array()?.get(idx)?;
    let coords = f.pointer("/geometry/coordinates")?.as_array()?;
    let lon = coords.first()?.as_f64()?;
    let lat = coords.get(1)?.as_f64()?;
    let label = f.get("properties").map(photon_label).unwrap_or_default();
    Some((lat, lon, label))
}

/// Parse "lat,lon" into coords, else `None` (caller geocodes it instead).
fn parse_latlon(s: &str) -> Option<(f64, f64)> {
    let (a, b) = s.split_once(',')?;
    let lat: f64 = a.trim().parse().ok()?;
    let lon: f64 = b.trim().parse().ok()?;
    if (-90.0..=90.0).contains(&lat) && (-180.0..=180.0).contains(&lon) {
        Some((lat, lon))
    } else {
        None
    }
}

/// Decode a Google/Valhalla encoded polyline into `(lat, lon)` points.
/// `precision` is the decimal precision (Valhalla = 6, Google = 5). Tolerant of
/// a truncated tail — stops cleanly rather than panicking on a partial varint.
fn decode_polyline(encoded: &str, precision: u32) -> Vec<(f64, f64)> {
    let factor = 10f64.powi(precision as i32);
    let bytes = encoded.as_bytes();
    let mut idx = 0usize;
    let (mut lat, mut lon) = (0i64, 0i64);
    let mut out = Vec::new();

    // Read one zig-zag varint starting at `*i`; returns None if the buffer ends mid-value.
    let read = |i: &mut usize| -> Option<i64> {
        let mut shift = 0u32;
        let mut result = 0i64;
        loop {
            if *i >= bytes.len() {
                return None;
            }
            let b = bytes[*i] as i64 - 63;
            *i += 1;
            result |= (b & 0x1f) << shift;
            shift += 5;
            if b < 0x20 {
                break;
            }
        }
        Some(if result & 1 != 0 { !(result >> 1) } else { result >> 1 })
    };

    while idx < bytes.len() {
        let dlat = match read(&mut idx) {
            Some(v) => v,
            None => break,
        };
        let dlon = match read(&mut idx) {
            Some(v) => v,
            None => break,
        };
        lat += dlat;
        lon += dlon;
        out.push((lat as f64 / factor, lon as f64 / factor));
    }
    out
}

/// Pull the full route geometry out of a Valhalla `/route` response: every
/// leg's `shape` (encoded polyline, precision 6) decoded and concatenated.
fn extract_route_coords(resp: &Value) -> Vec<(f64, f64)> {
    let mut coords = Vec::new();
    if let Some(legs) = resp.pointer("/trip/legs").and_then(|v| v.as_array()) {
        for leg in legs {
            if let Some(shape) = leg.get("shape").and_then(|v| v.as_str()) {
                coords.extend(decode_polyline(shape, 6));
            }
        }
    }
    coords
}

/// Stride-decimate to at most `max` points, always keeping the first and last.
fn decimate(coords: &[(f64, f64)], max: usize) -> Vec<(f64, f64)> {
    if coords.len() <= max || coords.len() < 2 {
        return coords.to_vec();
    }
    let stride = coords.len().div_ceil(max);
    let mut out: Vec<(f64, f64)> = coords.iter().step_by(stride).copied().collect();
    if out.last() != coords.last() {
        out.push(*coords.last().unwrap());
    }
    out
}

/// Forward-geocode a query to the top hit via Photon: (lat, lon, label).
async fn geocode_one(client: &Client, base: &str, q: &str) -> Result<Option<(f64, f64, String)>> {
    let resp: Value = client
        .get(format!("{base}/photon/api"))
        .query(&[("q", q), ("limit", "1"), ("lang", "en")])
        .send()
        .await
        .context("Failed to reach geocoder")?
        .json()
        .await
        .context("Failed to parse geocoder response")?;
    Ok(photon_feature(&resp, 0))
}

// ─────────────────────────── geocode tool ───────────────────────────

pub struct GeocodeTool {
    client: Client,
    base: String,
}

impl GeocodeTool {
    pub fn new(base: &str) -> Self {
        Self { client: http(), base: base.trim_end_matches('/').to_string() }
    }
}

#[derive(Deserialize)]
struct GeocodeArgs {
    #[serde(default)]
    query: Option<String>,
    #[serde(default)]
    lat: Option<f64>,
    #[serde(default)]
    lon: Option<f64>,
}

#[async_trait]
impl Tool for GeocodeTool {
    fn name(&self) -> &str {
        "geocode"
    }

    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            tool_type: "function".to_string(),
            function: FunctionDefinition {
                name: "geocode".to_string(),
                description: "Look up the coordinates of a place or address (forward), or the \
                    address at given coordinates (reverse), via the self-hosted OpenStreetMap \
                    geocoder (Photon). Coverage is WORLDWIDE."
                    .to_string(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Place name or address to locate (forward geocoding), e.g. 'Toronto City Hall'."},
                        "lat": {"type": "number", "description": "Latitude for reverse geocoding (address at a point). Provide together with lon."},
                        "lon": {"type": "number", "description": "Longitude for reverse geocoding. Provide together with lat."}
                    }
                }),
            },
        }
    }

    async fn execute(&self, arguments: &str, _ctx: &ToolContext) -> Result<String> {
        let args: GeocodeArgs = serde_json::from_str(arguments).context("Invalid geocode args")?;

        // Reverse geocoding when coords are supplied.
        if let (Some(lat), Some(lon)) = (args.lat, args.lon) {
            let resp: Value = self
                .client
                .get(format!("{}/photon/reverse", self.base))
                .query(&[
                    ("lat", lat.to_string()),
                    ("lon", lon.to_string()),
                    ("lang", "en".to_string()),
                ])
                .send()
                .await
                .context("Failed to reach geocoder")?
                .json()
                .await
                .context("Failed to parse reverse-geocode response")?;
            return Ok(match photon_feature(&resp, 0) {
                Some((_, _, label)) => format!("{lat:.5}, {lon:.5} → {label}"),
                None => format!("No address found at {lat:.5}, {lon:.5}."),
            });
        }

        // Forward geocoding.
        let query = args
            .query
            .as_deref()
            .filter(|q| !q.trim().is_empty())
            .context("geocode needs either `query` (place/address) or `lat`+`lon` (reverse)")?;

        let resp: Value = self
            .client
            .get(format!("{}/photon/api", self.base))
            .query(&[("q", query), ("limit", "5"), ("lang", "en")])
            .send()
            .await
            .context("Failed to reach geocoder")?
            .json()
            .await
            .context("Failed to parse geocoder response")?;

        let hits: Vec<(f64, f64, String)> = resp
            .get("features")
            .and_then(|v| v.as_array())
            .map(|fs| (0..fs.len()).filter_map(|i| photon_feature(&resp, i)).collect())
            .unwrap_or_default();

        if hits.is_empty() {
            return Ok(format!("No match for '{query}'."));
        }
        let mut out = format!("Geocoding '{query}':\n");
        for (i, (lat, lon, label)) in hits.iter().enumerate() {
            out.push_str(&format!("{}. {} ({:.5}, {:.5})\n", i + 1, label, lat, lon));
        }
        Ok(out.trim_end().to_string())
    }
}

// ──────────────────────────── route tool ────────────────────────────

pub struct RouteTool {
    client: Client,
    base: String,
    media_queue: MediaQueue,
}

impl RouteTool {
    pub fn new(base: &str, media_queue: MediaQueue) -> Self {
        Self { client: http(), base: base.trim_end_matches('/').to_string(), media_queue }
    }

    /// Render a static map of the route (route line over the Protomaps basemap)
    /// via the tileserver-gl `/render` endpoint, returning PNG bytes. The route
    /// geometry is decimated and emitted as a `path` coordinate list (lon,lat) —
    /// the auto-fit + padding frames it. Best-effort: any failure is the caller's
    /// to swallow so the textual answer still lands.
    async fn render_route_image(&self, coords: &[(f64, f64)]) -> Result<Vec<u8>> {
        if coords.len() < 2 {
            anyhow::bail!("route has no drawable geometry");
        }
        let pts = decimate(coords, MAX_PATH_POINTS);
        // Path styling (URL-encoded): blue stroke + white halo for contrast on the light basemap.
        let mut path = String::from("stroke:%232b6cff%7Cborder:%23ffffff%7Cborderwidth:2%7Cwidth:5");
        for &(lat, lon) in &pts {
            path.push_str(&format!("%7C{lon:.5},{lat:.5}"));
        }
        let url = format!(
            "{}/render/styles/protomaps/static/auto/{}x{}.png?path={}&padding=0.15",
            self.base, MAP_W, MAP_H, path
        );

        let resp = self.client.get(&url).send().await.context("Failed to reach map renderer")?;
        if !resp.status().is_success() {
            anyhow::bail!("map renderer returned HTTP {}", resp.status());
        }
        let bytes = resp.bytes().await.context("Failed to read rendered map")?;
        Ok(bytes.to_vec())
    }

    /// Resolve a "place name" OR "lat,lon" into coordinates + a label.
    async fn resolve(&self, who: &str, s: &str) -> Result<(f64, f64, String)> {
        if let Some((lat, lon)) = parse_latlon(s) {
            return Ok((lat, lon, format!("{lat:.4},{lon:.4}")));
        }
        match geocode_one(&self.client, &self.base, s).await? {
            Some((lat, lon, name)) => Ok((lat, lon, name)),
            None => anyhow::bail!("Could not find {who} '{s}'."),
        }
    }
}

#[derive(Deserialize)]
struct RouteArgs {
    from: String,
    to: String,
    #[serde(default)]
    mode: Option<String>,
}

#[async_trait]
impl Tool for RouteTool {
    fn name(&self) -> &str {
        "route"
    }

    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            tool_type: "function".to_string(),
            function: FunctionDefinition {
                name: "route".to_string(),
                description: "Compute travel distance and time between two places by car, bike, or \
                    foot, using the self-hosted router (Valhalla), and post a map of the route. \
                    Accepts place names/addresses (geocoded worldwide) or 'lat,lon' coordinates. \
                    ROUTING coverage is North & Central America and Europe — do not use it for \
                    journeys outside those regions."
                    .to_string(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "from": {"type": "string", "description": "Start: a place/address name, or 'lat,lon'."},
                        "to": {"type": "string", "description": "Destination: a place/address name, or 'lat,lon'."},
                        "mode": {"type": "string", "enum": ["auto", "bicycle", "pedestrian"], "description": "Travel mode; default 'auto' (driving)."}
                    },
                    "required": ["from", "to"]
                }),
            },
        }
    }

    async fn execute(&self, arguments: &str, _ctx: &ToolContext) -> Result<String> {
        let args: RouteArgs = serde_json::from_str(arguments).context("Invalid route args")?;
        let costing = match args.mode.as_deref() {
            Some("bicycle") => "bicycle",
            Some("pedestrian") | Some("walk") | Some("foot") => "pedestrian",
            _ => "auto",
        };

        let (flat, flon, fname) = self.resolve("start", &args.from).await?;
        let (tlat, tlon, tname) = self.resolve("destination", &args.to).await?;

        let body = json!({
            "costing": costing,
            "directions_options": {"units": "kilometers"},
            "locations": [{"lat": flat, "lon": flon}, {"lat": tlat, "lon": tlon}]
        });
        let resp: Value = self
            .client
            .post(format!("{}/valhalla/route", self.base))
            .json(&body)
            .send()
            .await
            .context("Failed to reach router")?
            .json()
            .await
            .context("Failed to parse routing response")?;

        let summary = resp.get("trip").and_then(|t| t.get("summary"));
        let (km, secs) = match summary {
            Some(s) => (
                s.get("length").and_then(|v| v.as_f64()).unwrap_or(0.0),
                s.get("time").and_then(|v| v.as_f64()).unwrap_or(0.0),
            ),
            None => {
                debug!("valhalla route returned no trip: {resp}");
                return Ok(format!(
                    "No route found between '{}' and '{}' ({ROUTE_COVERAGE}).",
                    args.from, args.to
                ));
            }
        };

        // Best-effort: render a static map of the route + queue it for the chat.
        // bot.rs drains the media queue after the reply (image-capable transports
        // only). Never fail the route over a render hiccup — the text still lands.
        let coords = extract_route_coords(&resp);
        match self.render_route_image(&coords).await {
            Ok(png) => {
                debug!("route map rendered: {} bytes ({} pts)", png.len(), coords.len());
                self.media_queue.lock().await.push(PendingImage::png(png, "route.png".to_string()));
            }
            Err(e) => warn!("route map render skipped (text-only): {e:#}"),
        }

        let mode_word = match costing {
            "bicycle" => "by bike",
            "pedestrian" => "on foot",
            _ => "by car",
        };
        let mins = (secs / 60.0).round() as i64;
        let dur = if mins >= 60 {
            format!("{}h {}m", mins / 60, mins % 60)
        } else {
            format!("{mins} min")
        };
        Ok(format!(
            "{fname} → {tname}: {km:.1} km, {dur} {mode_word}."
        ))
    }
}
