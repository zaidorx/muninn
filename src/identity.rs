//! Identity registry — canonical `user_id` bridging Matrix mxid, pyannote-id
//! speaker label, and (future) ESPHome-Android device owner. M1a of the
//! wake-word-free voice work; see project_wake_word_free_voice.md for the
//! larger architecture.
//!
//! The `users` table is created by `memory::schema::migrate` (v19). The
//! registry opens its own SQLite connection on the same `data/muninn.db` —
//! WAL mode means concurrent reads coexist with the memory store, and writes
//! to `users` are tiny and rare (config seed at boot, runtime onboarding).
//!
//! `unknown` is NOT a row in this table — it is the absence of one. Callers
//! decide what to do with `Option<User>::None`.
use std::collections::HashMap;

use anyhow::{Context, Result};
use rusqlite::{Connection, OptionalExtension};
use serde::Deserialize;
use tokio::sync::Mutex;
use tracing::info;

/// One declared user in muninn.toml. Lives under `[[users]]` blocks.
#[derive(Debug, Deserialize, Clone)]
pub struct UserConfig {
    pub user_id: String,
    pub display_name: String,
    pub matrix_mxid: Option<String>,
    pub pyannote_id: Option<String>,
    pub tts_voice: Option<String>,
    /// admin | adult | child | guest | self. Validated at seed time; unknown
    /// roles are stored verbatim (forward-compat) but won't match any
    /// permission gate later.
    #[serde(default = "default_role")]
    pub role: String,
    /// Room slugs the user is allowed to actuate (empty = no restriction).
    /// Used by `home_action` for child role gating; ignored otherwise.
    pub allowed_rooms: Option<Vec<String>>,
    /// OIDC `sub` (subject) claim values that map to this user on the web
    /// surface. The auth server's subject for a person rarely equals their
    /// canonical `user_id`, so this links e.g. "user@example.com" → `oz`.
    /// In-memory only (declarative, from config) — never persisted.
    pub oidc_subjects: Option<Vec<String>>,
    /// HA `device_tracker.*` (or `person.*`) entity for this user's phone (e.g.
    /// "person.oz" / "device_tracker.oz_pixel"). Read by the Context Provider for
    /// home/away + presence. Declarative/in-memory only — no DB column. See
    /// docs/DESIGN-context-provider.md.
    pub device_tracker: Option<String>,
    /// Additional trackers for the same person — the Context Provider treats the
    /// user as **home if ANY** of these (plus `device_tracker`) reads home, which
    /// fuses a flaky single GPS `person.*` with more reliable wifi/router
    /// trackers. Merged with `device_tracker`; order preserved, deduped.
    pub device_trackers: Option<Vec<String>>,
    /// Bermuda BLE id / tag for room-level presence (Context Provider v1).
    /// Declarative/in-memory only.
    pub ble_id: Option<String>,
}

fn default_role() -> String {
    "adult".to_string()
}

/// One row in the `users` table.
#[derive(Debug, Clone)]
#[allow(dead_code)]  // Resolvers wired in Phase M2 (voice transport).
pub struct User {
    pub user_id: String,
    pub display_name: String,
    pub matrix_mxid: Option<String>,
    pub pyannote_id: Option<String>,
    pub tts_voice: Option<String>,
    pub role: String,
    pub allowed_rooms: Option<Vec<String>>,
    /// `config` (declared in muninn.toml) or `runtime` (added via onboarding).
    pub source: String,
}

pub struct UserRegistry {
    conn: Mutex<Connection>,
    /// Lowercased OIDC subject → canonical `user_id`. Built from config at
    /// `open()`; the `users` table has no column for this (it's declarative,
    /// not runtime state), so it lives in memory.
    oidc_index: HashMap<String, String>,
}

#[allow(dead_code)]  // Lookups wired in Phase M2 (voice transport) and M3 (onboarding).
impl UserRegistry {
    /// Open the registry on the same database the memory store uses, then
    /// upsert every configured user. Configured rows always win on the
    /// declarative fields and are marked `source='config'`. Runtime-added
    /// rows (e.g. enrolled guests) are preserved untouched unless their
    /// `user_id` collides with a configured one.
    pub fn open(db_path: &str, configured: &[UserConfig]) -> Result<Self> {
        let conn = Connection::open(db_path)
            .with_context(|| format!("Failed to open identity database: {db_path}"))?;
        conn.execute_batch("PRAGMA journal_mode=WAL; PRAGMA foreign_keys=ON;")?;

        let mut oidc_index = HashMap::new();
        for u in configured {
            for sub in u.oidc_subjects.iter().flatten() {
                let key = sub.trim().to_lowercase();
                if key.is_empty() {
                    continue;
                }
                if let Some(prev) = oidc_index.insert(key, u.user_id.clone()) {
                    if prev != u.user_id {
                        info!(
                            "Identity registry: oidc_subject '{}' reassigned from '{prev}' to '{}'",
                            sub.trim(), u.user_id
                        );
                    }
                }
            }
        }

        let registry = Self { conn: Mutex::new(conn), oidc_index };
        registry.seed_blocking(configured)?;
        Ok(registry)
    }

    /// Resolve an OIDC `sub` claim to a canonical user via the config-built
    /// index, then load the full row. Case-insensitive. Miss → `None`.
    pub async fn by_oidc_subject(&self, sub: &str) -> Result<Option<User>> {
        match self.oidc_index.get(&sub.trim().to_lowercase()) {
            Some(user_id) => self.by_id(user_id).await,
            None => Ok(None),
        }
    }

    fn seed_blocking(&self, configured: &[UserConfig]) -> Result<()> {
        if configured.is_empty() {
            info!("Identity registry: no [[users]] entries in config — registry empty");
            return Ok(());
        }
        let conn = self.conn.try_lock()
            .expect("seed runs single-threaded during open()");
        for u in configured {
            let allowed_rooms_json = u.allowed_rooms.as_ref()
                .map(|v| serde_json::to_string(v).unwrap_or_else(|_| "[]".to_string()));
            conn.execute(
                r#"
                INSERT INTO users (user_id, display_name, matrix_mxid, pyannote_id,
                                   tts_voice, role, allowed_rooms, source, updated_at)
                VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, 'config',
                        strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
                ON CONFLICT(user_id) DO UPDATE SET
                    display_name  = excluded.display_name,
                    matrix_mxid   = excluded.matrix_mxid,
                    pyannote_id   = excluded.pyannote_id,
                    tts_voice     = excluded.tts_voice,
                    role          = excluded.role,
                    allowed_rooms = excluded.allowed_rooms,
                    source        = 'config',
                    updated_at    = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
                "#,
                rusqlite::params![
                    u.user_id,
                    u.display_name,
                    u.matrix_mxid,
                    u.pyannote_id,
                    u.tts_voice,
                    u.role,
                    allowed_rooms_json,
                ],
            )
            .with_context(|| format!("Failed to upsert user '{}'", u.user_id))?;
        }
        info!("Identity registry: seeded {} configured user(s)", configured.len());
        Ok(())
    }

    pub async fn by_id(&self, user_id: &str) -> Result<Option<User>> {
        let conn = self.conn.lock().await;
        Self::query_one(&conn, "user_id", user_id)
    }

    pub async fn by_matrix_mxid(&self, mxid: &str) -> Result<Option<User>> {
        let conn = self.conn.lock().await;
        Self::query_one(&conn, "matrix_mxid", mxid)
    }

    pub async fn by_pyannote_id(&self, pyannote_id: &str) -> Result<Option<User>> {
        let conn = self.conn.lock().await;
        Self::query_one(&conn, "pyannote_id", pyannote_id)
    }

    /// Case-insensitive lookup by display name. Used by the onboarding state
    /// machine to detect impersonation ("I'm Sam" claimed by an unknown
    /// voice when Sam is already in the registry).
    pub async fn by_display_name_ci(&self, display_name: &str) -> Result<Option<User>> {
        let conn = self.conn.lock().await;
        let user = conn.query_row(
            "SELECT user_id, display_name, matrix_mxid, pyannote_id, tts_voice, \
             role, allowed_rooms, source FROM users WHERE LOWER(display_name) = LOWER(?1)",
            [display_name],
            Self::row_to_user,
        ).optional()?;
        Ok(user)
    }

    pub async fn list(&self) -> Result<Vec<User>> {
        let conn = self.conn.lock().await;
        let mut stmt = conn.prepare(
            "SELECT user_id, display_name, matrix_mxid, pyannote_id, tts_voice, \
             role, allowed_rooms, source FROM users ORDER BY user_id"
        )?;
        let rows = stmt.query_map([], Self::row_to_user)?;
        let mut out = Vec::new();
        for r in rows { out.push(r?); }
        Ok(out)
    }

    /// Insert a runtime-added user (e.g. enrolled guest). Marks `source='runtime'`.
    /// Errors on `user_id` collision — callers that need overwrite semantics
    /// should delete first.
    pub async fn insert_runtime(&self, user: &User) -> Result<()> {
        let conn = self.conn.lock().await;
        let allowed_rooms_json = user.allowed_rooms.as_ref()
            .map(|v| serde_json::to_string(v).unwrap_or_else(|_| "[]".to_string()));
        conn.execute(
            "INSERT INTO users (user_id, display_name, matrix_mxid, pyannote_id, \
             tts_voice, role, allowed_rooms, source, updated_at) \
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, 'runtime', \
             strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))",
            rusqlite::params![
                user.user_id,
                user.display_name,
                user.matrix_mxid,
                user.pyannote_id,
                user.tts_voice,
                user.role,
                allowed_rooms_json,
            ],
        )?;
        Ok(())
    }

    fn query_one(conn: &Connection, column: &str, value: &str) -> Result<Option<User>> {
        // `column` is restricted to the lookup-key set we expose via the public
        // `by_*` methods; never user-controlled, safe to splice into SQL.
        let sql = format!(
            "SELECT user_id, display_name, matrix_mxid, pyannote_id, tts_voice, \
             role, allowed_rooms, source FROM users WHERE {column} = ?1"
        );
        let user = conn.query_row(&sql, [value], Self::row_to_user).optional()?;
        Ok(user)
    }

    fn row_to_user(row: &rusqlite::Row<'_>) -> rusqlite::Result<User> {
        let allowed_rooms_json: Option<String> = row.get(6)?;
        let allowed_rooms = allowed_rooms_json.and_then(|s| serde_json::from_str(&s).ok());
        Ok(User {
            user_id:       row.get(0)?,
            display_name:  row.get(1)?,
            matrix_mxid:   row.get(2)?,
            pyannote_id:   row.get(3)?,
            tts_voice:     row.get(4)?,
            role:          row.get(5)?,
            allowed_rooms,
            source:        row.get(7)?,
        })
    }
}

// ── Auth events audit log (M3c) ───────────────────────────────────────

/// One event for the auth_events audit table — every unknown encounter
/// and every onboarding state transition is one row. Append-only.
#[derive(Debug, Clone)]
pub struct AuthEvent {
    pub device_id: String,
    pub event_type: AuthEventType,
    pub pyannote_id: Option<String>,
    pub pyannote_confidence: Option<f64>,
    pub claimed_name: Option<String>,
    pub matched_user_id: Option<String>,
    pub transcript_preview: Option<String>,
}

#[derive(Debug, Clone, Copy)]
#[allow(dead_code)]  // EnrollmentApproved / EnrollmentDenied land when the cross-channel approval flow ships.
pub enum AuthEventType {
    UnknownEncounter,
    NameAsked,
    NameCaptured,
    ClaimedKnown,
    EnrollmentRequested,
    EnrollmentApproved,
    EnrollmentDenied,
}

impl AuthEventType {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::UnknownEncounter    => "unknown_encounter",
            Self::NameAsked           => "name_asked",
            Self::NameCaptured        => "name_captured",
            Self::ClaimedKnown        => "claimed_known",
            Self::EnrollmentRequested => "enrollment_requested",
            Self::EnrollmentApproved  => "enrollment_approved",
            Self::EnrollmentDenied    => "enrollment_denied",
        }
    }
}

/// Audit-log writer. Holds its own connection on `data/muninn.db` so it
/// can run in parallel with `MemoryStore` and `UserRegistry` (WAL coexists).
pub struct AuthEventStore {
    conn: tokio::sync::Mutex<rusqlite::Connection>,
}

impl AuthEventStore {
    pub fn open(db_path: &str) -> Result<Self> {
        let conn = rusqlite::Connection::open(db_path)
            .with_context(|| format!("Failed to open auth-events database: {db_path}"))?;
        conn.execute_batch("PRAGMA journal_mode=WAL; PRAGMA foreign_keys=ON;")?;
        Ok(Self { conn: tokio::sync::Mutex::new(conn) })
    }

    /// Insert one event. Bounds `transcript_preview` at 200 chars (UTF-8
    /// aware) before storing — full transcripts never land here.
    pub async fn record(&self, event: AuthEvent) -> Result<()> {
        let preview = event.transcript_preview.as_deref().map(|s| {
            const CAP: usize = 200;
            if s.chars().count() <= CAP { return s.to_string(); }
            let end = s.char_indices().take(CAP).last()
                .map(|(i, c)| i + c.len_utf8()).unwrap_or(0);
            format!("{}…", &s[..end])
        });
        let conn = self.conn.lock().await;
        conn.execute(
            "INSERT INTO auth_events (device_id, event_type, pyannote_id, \
             pyannote_confidence, claimed_name, matched_user_id, transcript_preview) \
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            rusqlite::params![
                event.device_id,
                event.event_type.as_str(),
                event.pyannote_id,
                event.pyannote_confidence,
                event.claimed_name,
                event.matched_user_id,
                preview,
            ],
        ).context("Failed to insert auth_event")?;
        Ok(())
    }

    /// Count of events in the last N seconds for a device. Useful for
    /// "stranger in basement" queries; left here as the foundation —
    /// !commands and dashboards layer on top later.
    #[allow(dead_code)]
    pub async fn count_recent(&self, device_id: &str, secs: i64) -> Result<i64> {
        let conn = self.conn.lock().await;
        let cutoff = chrono::Utc::now() - chrono::Duration::seconds(secs);
        let cutoff_str = cutoff.format("%Y-%m-%dT%H:%M:%S%.3fZ").to_string();
        let n: i64 = conn.query_row(
            "SELECT COUNT(*) FROM auth_events WHERE device_id = ?1 AND ts >= ?2",
            rusqlite::params![device_id, cutoff_str],
            |row| row.get(0),
        )?;
        Ok(n)
    }
}
