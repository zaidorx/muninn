//! Custom map pins — user-dropped places/labels for the shared map.
//! The map's people layer is live presence; this is the
//! slow-moving counterpart: named spots ("the school", "the cabin") that
//! someone drops once and everyone sees.
//!
//! Storage is Muninn's own SQLite (`data/muninn.db`), mirroring the
//! `UserRegistry` / `AuthEventStore` pattern — its own connection, WAL so it
//! coexists with the memory store, a tiny table written rarely. The map reads
//! pins through Muninn's `/map/pins` endpoint (same as `/map/people`), so no
//! other process needs direct DB access; if one ever does, the table migrates
//! to the shared `home` Postgres untouched.
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::json;
use tokio::sync::Mutex;

/// A stored pin, as served to the map.
#[derive(Debug, Clone, Serialize)]
pub struct Pin {
    pub id: i64,
    pub label: String,
    pub lat: f64,
    pub lon: f64,
    /// Hex marker colour (e.g. `#f59e0b`). Empty falls back to a default
    /// client-side.
    pub color: String,
    /// Optional emoji/glyph shown on the marker.
    pub icon: String,
    pub notes: String,
    pub created_by: String,
    pub created_at: String,
}

/// A pin to create. `created_by` is filled from the authenticated user, never
/// the request body.
#[derive(Debug, Clone, Deserialize)]
pub struct NewPin {
    pub label: String,
    pub lat: f64,
    pub lon: f64,
    #[serde(default)]
    pub color: Option<String>,
    #[serde(default)]
    pub icon: Option<String>,
    #[serde(default)]
    pub notes: Option<String>,
}

/// Pin store on `data/muninn.db`, own connection (WAL coexists with the memory
/// store and the identity registry).
pub struct PinStore {
    conn: Mutex<rusqlite::Connection>,
}

impl PinStore {
    pub fn open(db_path: &str) -> Result<Self> {
        let conn = rusqlite::Connection::open(db_path)
            .with_context(|| format!("Failed to open map-pins database: {db_path}"))?;
        conn.execute_batch(
            "PRAGMA journal_mode=WAL; PRAGMA foreign_keys=ON; \
             CREATE TABLE IF NOT EXISTS map_pins ( \
                id         INTEGER PRIMARY KEY AUTOINCREMENT, \
                label      TEXT NOT NULL, \
                lat        REAL NOT NULL, \
                lon        REAL NOT NULL, \
                color      TEXT NOT NULL DEFAULT '', \
                icon       TEXT NOT NULL DEFAULT '', \
                notes      TEXT NOT NULL DEFAULT '', \
                created_by TEXT NOT NULL, \
                created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ','now')) \
             );",
        )
        .context("Failed to create map_pins table")?;
        Ok(Self { conn: Mutex::new(conn) })
    }

    /// All pins, newest first.
    pub async fn list(&self) -> Result<Vec<Pin>> {
        let conn = self.conn.lock().await;
        let mut stmt = conn.prepare(
            "SELECT id, label, lat, lon, color, icon, notes, created_by, created_at \
             FROM map_pins ORDER BY id DESC",
        )?;
        let rows = stmt
            .query_map([], Self::row_to_pin)?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }

    /// Insert a pin and return it (with its assigned id).
    pub async fn create(&self, new: &NewPin, created_by: &str) -> Result<Pin> {
        let label = new.label.trim();
        let color = new.color.as_deref().unwrap_or("").trim();
        let icon = new.icon.as_deref().unwrap_or("").trim();
        let notes = new.notes.as_deref().unwrap_or("").trim();
        let conn = self.conn.lock().await;
        conn.execute(
            "INSERT INTO map_pins (label, lat, lon, color, icon, notes, created_by) \
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            rusqlite::params![label, new.lat, new.lon, color, icon, notes, created_by],
        )
        .context("Failed to insert map pin")?;
        let id = conn.last_insert_rowid();
        let pin = conn.query_row(
            "SELECT id, label, lat, lon, color, icon, notes, created_by, created_at \
             FROM map_pins WHERE id = ?1",
            [id],
            Self::row_to_pin,
        )?;
        Ok(pin)
    }

    /// Delete a pin by id. Returns true if a row was removed.
    pub async fn delete(&self, id: i64) -> Result<bool> {
        let conn = self.conn.lock().await;
        let n = conn.execute("DELETE FROM map_pins WHERE id = ?1", [id])?;
        Ok(n > 0)
    }

    /// GeoJSON FeatureCollection for the map's pins layer.
    pub fn geojson(pins: &[Pin]) -> serde_json::Value {
        let features: Vec<serde_json::Value> = pins
            .iter()
            .map(|p| {
                json!({
                    "type": "Feature",
                    "geometry": { "type": "Point", "coordinates": [p.lon, p.lat] },
                    "properties": {
                        "id": p.id,
                        "label": p.label,
                        "color": p.color,
                        "icon": p.icon,
                        "notes": p.notes,
                        "created_by": p.created_by,
                        "created_at": p.created_at,
                    }
                })
            })
            .collect();
        json!({ "type": "FeatureCollection", "features": features })
    }

    fn row_to_pin(row: &rusqlite::Row) -> rusqlite::Result<Pin> {
        Ok(Pin {
            id: row.get(0)?,
            label: row.get(1)?,
            lat: row.get(2)?,
            lon: row.get(3)?,
            color: row.get(4)?,
            icon: row.get(5)?,
            notes: row.get(6)?,
            created_by: row.get(7)?,
            created_at: row.get(8)?,
        })
    }
}
