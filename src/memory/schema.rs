use anyhow::{Context, Result};
use rusqlite::Connection;
use tracing::info;

const CURRENT_VERSION: i64 = 31;

/// Fresh schema: creates everything at CURRENT_VERSION.
const SCHEMA_FRESH: &str = r#"
-- Raw message log: append-only, never modified
CREATE TABLE messages (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    channel_id  TEXT NOT NULL,
    sender      TEXT NOT NULL,
    role        TEXT NOT NULL,
    content     TEXT NOT NULL,
    created_at  TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE INDEX idx_messages_channel_time ON messages(channel_id, created_at);

-- FTS5 over messages
CREATE VIRTUAL TABLE messages_fts USING fts5(
    content,
    content=messages,
    content_rowid=id
);

CREATE TRIGGER messages_ai AFTER INSERT ON messages BEGIN
    INSERT INTO messages_fts(rowid, content) VALUES (new.id, new.content);
END;

CREATE TRIGGER messages_ad AFTER DELETE ON messages BEGIN
    INSERT INTO messages_fts(messages_fts, rowid, content) VALUES ('delete', old.id, old.content);
END;

-- Extracted memories: mutable facts and knowledge
CREATE TABLE memories (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    channel_id    TEXT,
    content       TEXT NOT NULL,
    category      TEXT NOT NULL DEFAULT 'general',
    importance    REAL NOT NULL DEFAULT 0.5,
    strength      REAL NOT NULL DEFAULT 1.0,
    access_count  INTEGER NOT NULL DEFAULT 0,
    last_accessed TEXT,
    created_at    TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    updated_at    TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    -- v2: consolidation & decay
    source_ids    TEXT,
    archived_at   TEXT,
    -- v4: per-user isolation
    user_id       TEXT,
    -- v5: memory scope
    scope         TEXT NOT NULL DEFAULT 'personal'
);

-- FTS5 over memories
CREATE VIRTUAL TABLE memories_fts USING fts5(
    content,
    content=memories,
    content_rowid=id
);

CREATE TRIGGER memories_ai AFTER INSERT ON memories BEGIN
    INSERT INTO memories_fts(rowid, content) VALUES (new.id, new.content);
END;

CREATE TRIGGER memories_ad AFTER DELETE ON memories BEGIN
    INSERT INTO memories_fts(memories_fts, rowid, content) VALUES ('delete', old.id, old.content);
END;

CREATE TRIGGER memories_au AFTER UPDATE OF content ON memories BEGIN
    INSERT INTO memories_fts(memories_fts, rowid, content) VALUES ('delete', old.id, old.content);
    INSERT INTO memories_fts(rowid, content) VALUES (new.id, new.content);
END;

-- v2: maintenance state
CREATE TABLE maintenance_state (
    channel_id                TEXT PRIMARY KEY,
    last_episode_message_id   INTEGER NOT NULL DEFAULT 0,
    last_consolidation        TEXT,
    last_decay                TEXT
);

CREATE INDEX idx_memories_active ON memories(strength) WHERE archived_at IS NULL;
CREATE INDEX idx_memories_user ON memories(user_id, channel_id) WHERE archived_at IS NULL;

-- v3: semantic embeddings
CREATE VIRTUAL TABLE vec_memories USING vec0(
    memory_id INTEGER PRIMARY KEY,
    embedding float[768]
);

-- Schema versioning
CREATE TABLE schema_version (
    version INTEGER NOT NULL
);

INSERT INTO schema_version VALUES (5);
"#;


/// Check if a column exists in a table.
fn has_column(conn: &Connection, table: &str, column: &str) -> bool {
    let sql = format!("SELECT COUNT(*) FROM pragma_table_info('{table}') WHERE name = '{column}'");
    conn.query_row(&sql, [], |row| row.get::<_, i64>(0))
        .map(|n| n > 0)
        .unwrap_or(false)
}

/// Check if a table exists.
fn has_table(conn: &Connection, table: &str) -> bool {
    conn.query_row(
        "SELECT COUNT(*) FROM sqlite_master WHERE type IN ('table','view') AND name = ?1",
        [table],
        |row| row.get::<_, i64>(0),
    )
    .map(|n| n > 0)
    .unwrap_or(false)
}

const MIGRATION_V5_TO_V6: &str = r#"
-- Memory relationship graph
CREATE TABLE memory_links (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    source_id  INTEGER NOT NULL REFERENCES memories(id),
    target_id  INTEGER NOT NULL REFERENCES memories(id),
    link_type  TEXT NOT NULL,
    strength   REAL NOT NULL DEFAULT 1.0,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    UNIQUE(source_id, target_id, link_type)
);

CREATE INDEX idx_links_source ON memory_links(source_id);
CREATE INDEX idx_links_target ON memory_links(target_id);

UPDATE schema_version SET version = 6;
"#;

const MIGRATION_V6_TO_V7: &str = r#"
-- Rolling conversation summaries: cached LLM summary of messages
-- that have aged out of the recent context window.
CREATE TABLE conversation_summaries (
    channel_id       TEXT PRIMARY KEY,
    summary          TEXT NOT NULL,
    last_message_id  INTEGER NOT NULL,
    created_at       TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

UPDATE schema_version SET version = 7;
"#;

const MIGRATION_V7_TO_V8: &str = r#"
-- Message source label: identifies origin (conversation, heartbeat, etc.)
-- Default 'conversation' for normal chat messages.
ALTER TABLE messages ADD COLUMN source TEXT NOT NULL DEFAULT 'conversation';

CREATE INDEX idx_messages_source ON messages(channel_id, source, created_at);

UPDATE schema_version SET version = 8;
"#;

const MIGRATION_V8_TO_V9: &str = r#"
-- Heartbeat issue tracking: suppression, reminders, auto-reset
CREATE TABLE heartbeat_issues (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    channel_id      TEXT NOT NULL,
    issue_key       TEXT NOT NULL,
    message         TEXT NOT NULL,
    first_seen      TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    last_seen       TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    acknowledged_at TEXT,
    remind_after    TEXT,
    resolved_at     TEXT,
    UNIQUE(channel_id, issue_key)
);

UPDATE schema_version SET version = 9;
"#;

const MIGRATION_V9_TO_V10: &str = r#"
-- Persist tool-call turns so context carries across user turns.
-- tool_calls: JSON array attached to role=assistant messages that emitted tool calls (content typically empty).
-- tool_call_id: attached to role=tool messages (the result of a specific tool call).
ALTER TABLE messages ADD COLUMN tool_calls TEXT;
ALTER TABLE messages ADD COLUMN tool_call_id TEXT;

UPDATE schema_version SET version = 10;
"#;

const MIGRATION_V10_TO_V11: &str = r#"
-- Topic-aware multi-thread conversations: each Matrix room can host many parallel
-- topics, each rendered as its own thread. See project_muninn_topic_threads.md.
CREATE TABLE topics (
    id                    INTEGER PRIMARY KEY AUTOINCREMENT,
    channel_id            TEXT NOT NULL,
    label                 TEXT NOT NULL,
    thread_root_event_id  TEXT,
    created_at            TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    last_activity_at      TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    status                TEXT NOT NULL DEFAULT 'active'  -- active|dormant|archived
);

CREATE INDEX idx_topics_channel_status ON topics(channel_id, status);
CREATE INDEX idx_topics_thread_root ON topics(thread_root_event_id) WHERE thread_root_event_id IS NOT NULL;

UPDATE schema_version SET version = 11;
"#;

const MIGRATION_V11_TO_V12: &str = r#"
-- Attach every existing message to a per-channel "general" topic so retrieval
-- queries can be unconditionally scoped by topic_id from now on.
ALTER TABLE messages ADD COLUMN topic_id INTEGER REFERENCES topics(id);

INSERT INTO topics (channel_id, label, status)
    SELECT DISTINCT channel_id, 'general', 'active' FROM messages
    WHERE channel_id NOT IN (SELECT channel_id FROM topics WHERE label = 'general');

UPDATE messages SET topic_id = (
    SELECT t.id FROM topics t
    WHERE t.channel_id = messages.channel_id AND t.label = 'general'
)
WHERE topic_id IS NULL;

CREATE INDEX idx_messages_topic ON messages(topic_id);

UPDATE schema_version SET version = 12;
"#;

const MIGRATION_V24_TO_V25: &str = r#"
-- 2026-06-03: calendar tool. `calendar_events` is the local source of truth for
-- appointments (best-effort mirrored to SOGo CalDAV via the tool); each event
-- has N `calendar_reminders` rows. The calendar reminder worker
-- (src/calendar.rs) polls calendar_reminders for due, unfired rows and posts a
-- reminder to the event's originating room+thread — same delivery path as the
-- schedule tick worker. See project_muninn_email_tool / calendar design notes.
CREATE TABLE IF NOT EXISTS calendar_events (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    uid            TEXT NOT NULL,                 -- CalDAV UID == <uid>.ics filename
    account        TEXT NOT NULL,                 -- calendar account id
    title          TEXT NOT NULL,
    location       TEXT,
    notes          TEXT,
    start_utc      TEXT NOT NULL,                 -- RFC3339 UTC
    end_utc        TEXT,                          -- RFC3339 UTC (nullable)
    all_day        INTEGER NOT NULL DEFAULT 0,
    channel_id     TEXT NOT NULL,                 -- room reminders deliver to
    topic_id       INTEGER REFERENCES topics(id), -- optional thread routing
    created_by     TEXT NOT NULL,
    caldav_synced  INTEGER NOT NULL DEFAULT 0,    -- 1 once pushed to SOGo
    visibility     TEXT NOT NULL DEFAULT 'public',-- public (all users see in list) | private (creator only)
    status         TEXT NOT NULL DEFAULT 'active',-- active | cancelled
    created_at     TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    updated_at     TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE TABLE IF NOT EXISTS calendar_reminders (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id    INTEGER NOT NULL REFERENCES calendar_events(id),
    remind_at   TEXT NOT NULL,                    -- RFC3339 UTC, used by tick worker
    label       TEXT NOT NULL,                    -- "1 day before" / "1 hour before"
    fired       INTEGER NOT NULL DEFAULT 0,
    fired_at    TEXT
);

CREATE INDEX IF NOT EXISTS idx_calendar_reminders_due ON calendar_reminders(remind_at) WHERE fired = 0;
CREATE INDEX IF NOT EXISTS idx_calendar_events_uid ON calendar_events(uid);
CREATE INDEX IF NOT EXISTS idx_calendar_events_active ON calendar_events(start_utc) WHERE status = 'active';

UPDATE schema_version SET version = 25;
"#;

/// v28 — dedup ledger for email→calendar extraction (Phase 2). One row per email
/// the `extract_events` action has already processed, keyed by Message-ID, so a
/// re-scan skips it (no re-proposing, no wasted LLM pass). `event_id` is the
/// linked calendar event when known (confirm-first means it's usually NULL — the
/// row records "we extracted from this mail", not "this mail became an event").
const EMAIL_EXTRACTIONS_DDL: &str = r#"
CREATE TABLE IF NOT EXISTS email_calendar_extractions (
    message_id  TEXT PRIMARY KEY,     -- email Message-ID header (or synth hash when absent)
    account     TEXT NOT NULL,        -- mailbox account id the mail came from
    event_id    INTEGER,              -- linked calendar event, if one was added (NULL otherwise)
    created_at  TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);
"#;

// v29: generic runtime key-value store for small persisted agent state that
// must survive restart but isn't a "memory" (e.g. the active persona overlay
// set via the `identity` tool, keyed `active_persona`).
const RUNTIME_KV_DDL: &str = r#"
CREATE TABLE IF NOT EXISTS runtime_kv (
    key        TEXT PRIMARY KEY,
    value      TEXT NOT NULL,
    updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);
"#;

// v30: per-sub-agent-run outcome ledger — the FAILURE mirror of the skill loop.
// The skill loop captures what WORKED; this records how each run actually went
// (ok / ok-with-failures / round-limit / empty / error) plus the signals the
// run already tracks (steps, guard nudges, tool failure, round-limit), so a
// "what keeps going wrong" analysis (`!failures`) can learn from the failures.
// Metadata-light: `task` is a truncated preview, and unknown-speaker runs are
// never recorded (the memory DB never sees an unknown's content).
const RUN_OUTCOMES_DDL: &str = r#"
CREATE TABLE IF NOT EXISTS run_outcomes (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at       TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    channel_id       TEXT,
    user_id          TEXT,
    task             TEXT,
    outcome          TEXT NOT NULL,
    steps            INTEGER NOT NULL DEFAULT 0,
    guard_nudges     INTEGER NOT NULL DEFAULT 0,
    had_tool_failure INTEGER NOT NULL DEFAULT 0,
    hit_round_limit  INTEGER NOT NULL DEFAULT 0,
    corrected        INTEGER NOT NULL DEFAULT 0,   -- the user corrected this run afterward
    tools            TEXT NOT NULL DEFAULT '[]'
);
CREATE INDEX IF NOT EXISTS idx_run_outcomes_time ON run_outcomes(created_at);
"#;

const MIGRATION_V22_TO_V23: &str = r#"
-- 2026-05-29: skill embedding text changed from "{name}\n{when_to_use}" to
-- "{name}\n{when_to_use}\ntools: {tools_used}" so vector retrieval can match
-- on workflow shape, not just domain. Existing vec_skills rows used the old
-- text — wipe them; the skill_extraction worker repopulates from `skills` on
-- next startup via backfill_skill_embeddings().
DELETE FROM vec_skills;

UPDATE schema_version SET version = 23;
"#;

const MIGRATION_V21_TO_V22: &str = r#"
-- Per-user dialectic profile (Honcho-lite, v0.12). One distilled "About <user>"
-- block per known user_id, regenerated periodically by the maintenance worker
-- from their top-importance personal memories. Injected into the system prompt
-- on every turn from that sender — gives the LLM warm context without a
-- retrieval round-trip and without ballooning every prompt with raw memories.
--
-- profile_text is hard-capped at config.profile_max_chars by the worker;
-- source_memory_count records how many memories were distilled (so we can
-- decide whether a regeneration is worth doing).
CREATE TABLE user_profiles (
    user_id              TEXT PRIMARY KEY,
    profile_text         TEXT NOT NULL,
    source_memory_count  INTEGER NOT NULL DEFAULT 0,
    generated_at         TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

UPDATE schema_version SET version = 22;
"#;

const MIGRATION_V20_TO_V21: &str = r#"
-- Persona-scoped topics. A topic is now (channel_id, persona) — different
-- voice personas (e.g. narrator-es, kai-heart) on the same device never
-- share a topic, so their conversation history doesn't bleed into each
-- other's replayed context. NULL persona = text transport (Matrix/web/tui)
-- and is its own bucket.
ALTER TABLE topics ADD COLUMN persona TEXT;

-- Persona-scoped active-topic lookup. Partial index — covers the only
-- query that needs it (resolve_topic).
CREATE INDEX idx_topics_channel_persona_active
    ON topics(channel_id, persona, last_activity_at DESC)
    WHERE status = 'active';

UPDATE schema_version SET version = 21;
"#;

const MIGRATION_V19_TO_V20: &str = r#"
-- Audit log for unknown-speaker encounters and onboarding state transitions
-- (M3c, project_wake_word_free_voice). Append-only — every event is one row.
-- Lets the owner answer "was there a stranger in the basement at 3am?" without
-- preserving conversation content (transcript_preview is bounded ~200 chars).
--
-- event_type vocabulary:
--   unknown_encounter      — voice transport saw an unknown-speaker turn
--   name_asked             — onboarding nudged the assistant to ask
--   name_captured          — extract_name found a name in the reply
--   claimed_known          — captured name matches an existing display_name
--   enrollment_requested   — would DM the owner for approval (M3c stub today)
--   enrollment_approved    — owner said yes; pyannote /enroll succeeded
--   enrollment_denied      — owner said no, or 5-min approval timeout
CREATE TABLE auth_events (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    ts                  TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    device_id           TEXT NOT NULL,
    event_type          TEXT NOT NULL,
    pyannote_id         TEXT,
    pyannote_confidence REAL,
    claimed_name        TEXT,
    matched_user_id     TEXT,             -- for claimed_known: real user whose name was claimed
    transcript_preview  TEXT              -- bounded ~200 chars; never the full transcript
);

CREATE INDEX idx_auth_events_device_ts ON auth_events(device_id, ts);
CREATE INDEX idx_auth_events_type ON auth_events(event_type);

UPDATE schema_version SET version = 20;
"#;

const MIGRATION_V18_TO_V19: &str = r#"
-- Identity registry (M1a, project_wake_word_free_voice). Canonical user_id
-- bridges every surface (Matrix mxid, pyannote-id speaker label, future
-- ESPHome-Android device owner) to one row. Seeded from `[[users]]` in
-- muninn.toml at bootstrap; runtime onboarding (guest enrollment) inserts
-- rows with source='runtime'. `unknown` is the absence of a row, not a
-- placeholder here.
CREATE TABLE users (
    user_id        TEXT PRIMARY KEY,
    display_name   TEXT NOT NULL,
    matrix_mxid    TEXT,
    pyannote_id    TEXT,
    tts_voice      TEXT,
    role           TEXT NOT NULL DEFAULT 'adult',  -- admin | adult | child | guest | self
    allowed_rooms  TEXT,                            -- JSON array; NULL = no room restriction
    source         TEXT NOT NULL DEFAULT 'config',  -- config | runtime
    created_at     TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    updated_at     TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE UNIQUE INDEX idx_users_matrix ON users(matrix_mxid) WHERE matrix_mxid IS NOT NULL;
CREATE UNIQUE INDEX idx_users_pyannote ON users(pyannote_id) WHERE pyannote_id IS NOT NULL;

UPDATE schema_version SET version = 19;
"#;

const MIGRATION_V17_TO_V18: &str = r#"
-- Threads are user-initiated only. Classifier-driven topics no longer thread
-- (see resolve_topic in bot.rs); previously persisted thread anchors on
-- auto-spawned topics keep pulling new messages into hidden Element threads.
-- Null them all so future messages on those topics post at the room root.
-- Topics opened later by `!topic`, `!new-topic`, or `!bg` will set their own
-- thread_root_event_id when their first reply lands.
UPDATE topics SET thread_root_event_id = NULL;

UPDATE schema_version SET version = 18;
"#;

const MIGRATION_V16_TO_V17: &str = r#"
-- Topic "general" posts replies at room root, never in a thread. The previous
-- behavior threaded every general reply under whichever event happened to be
-- the first general reply ever — creating a permanent hidden thread for all
-- main-room chat. Clear the stale anchor; resolve_topic now refuses to thread
-- general at all.
UPDATE topics SET thread_root_event_id = NULL WHERE label = 'general';

UPDATE schema_version SET version = 17;
"#;

const MIGRATION_V15_TO_V16: &str = r#"
-- Per-task subagent isolation (v0.11.0). Each row tracks one detached
-- background sub-agent run so the user can list and cancel in-flight work
-- via !bg-list / !bg-cancel.
--
-- This is observability state, not durable execution: if Muninn restarts,
-- in-flight tasks die and their rows stay 'running' until manually cleaned.
-- See project_muninn_subagent_isolation.md.
CREATE TABLE background_tasks (
    id          TEXT PRIMARY KEY,                 -- 8-char random handle for !bg-cancel
    channel_id  TEXT NOT NULL,
    topic_id    INTEGER REFERENCES topics(id),
    sender      TEXT NOT NULL,
    task_text   TEXT NOT NULL,                    -- user message that triggered the bg run
    started_at  TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    finished_at TEXT,
    status      TEXT NOT NULL DEFAULT 'running',  -- running | done | error | cancelled
    error_msg   TEXT
);

CREATE INDEX idx_background_tasks_active ON background_tasks(status, started_at);

UPDATE schema_version SET version = 16;
"#;

const MIGRATION_V14_TO_V15: &str = r#"
-- Scheduled tasks (v0.9.0 schedule tool). Each row is a recurring sub-agent
-- task with a cron expression. The tick worker (src/scheduler.rs) polls for
-- rows whose next_run_at is in the past, fires the task, and recomputes.
--
-- See project_muninn_schedule_tool.md for the full design.
CREATE TABLE schedules (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    name            TEXT NOT NULL,
    cron_expr       TEXT NOT NULL,                  -- 6-field cron (sec min hr dom mon dow); seconds always "0"
    nl_description  TEXT NOT NULL,                  -- original "every Monday 8am" — for !schedules display
    task            TEXT NOT NULL,                  -- the sub-agent task text
    channel_id      TEXT NOT NULL,                  -- room to deliver result to
    topic_id        INTEGER REFERENCES topics(id),  -- optional: thread-route delivery
    sender          TEXT NOT NULL,                  -- creator (passed through to sub-agent ctx)
    next_run_at     TEXT NOT NULL,                  -- ISO 8601 UTC, used by tick worker WHERE clause
    last_run_at     TEXT,
    last_status     TEXT,                           -- "ok" or truncated error
    fire_count      INTEGER NOT NULL DEFAULT 0,
    status          TEXT NOT NULL DEFAULT 'active', -- active | paused | archived
    created_at      TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE INDEX idx_schedules_due ON schedules(next_run_at) WHERE status = 'active';

UPDATE schema_version SET version = 15;
"#;

const MIGRATION_V13_TO_V14: &str = r#"
-- Procedural memory: skills distilled from successful sub-agent trajectories.
-- See project_muninn_skill_loop.md for the design rationale.
--
-- A skill is a reusable pattern: name + when_to_use + ordered steps + tools_used.
-- success_count is bumped on each new instance dedup-merged into this skill;
-- use_count is bumped each time the skill is surfaced as a hint to the sub-agent.
-- Both counts together rank skills for the !skills listing.
CREATE TABLE skills (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    name            TEXT NOT NULL,
    when_to_use     TEXT NOT NULL,
    steps           TEXT NOT NULL,    -- JSON array: [{tool, why_used}, ...]
    tools_used      TEXT NOT NULL,    -- JSON array of distinct tool names
    success_count   INTEGER NOT NULL DEFAULT 1,
    use_count       INTEGER NOT NULL DEFAULT 0,
    last_used_at    TEXT,
    created_at      TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    updated_at      TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    archived_at     TEXT,
    user_id         TEXT,
    scope           TEXT NOT NULL DEFAULT 'global'  -- mostly global; personal skills exist for per-user routines
);

CREATE INDEX idx_skills_active ON skills(success_count) WHERE archived_at IS NULL;
CREATE INDEX idx_skills_recency ON skills(last_used_at) WHERE archived_at IS NULL;

-- 768-dim embedding (nomic-embed-text), one per skill, for semantic retrieval.
CREATE VIRTUAL TABLE vec_skills USING vec0(
    skill_id INTEGER PRIMARY KEY,
    embedding float[768]
);

UPDATE schema_version SET version = 14;
"#;

const MIGRATION_V12_TO_V13: &str = r#"
-- Re-key conversation_summaries by (channel_id, topic_id) so each topic gets
-- its own rolling summary instead of bleeding short-term context across topics.
-- The pre-topics summary (one per channel) is migrated to the per-channel
-- "general" topic so existing summaries don't get orphaned.
--
-- SQLite can't add a NOT NULL column with a foreign key + drop the old PK in a
-- single ALTER, so we rebuild the table.
CREATE TABLE conversation_summaries_new (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    channel_id       TEXT NOT NULL,
    topic_id         INTEGER REFERENCES topics(id),
    summary          TEXT NOT NULL,
    last_message_id  INTEGER NOT NULL,
    created_at       TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    UNIQUE(channel_id, topic_id)
);

INSERT INTO conversation_summaries_new (channel_id, topic_id, summary, last_message_id, created_at)
SELECT
    cs.channel_id,
    (SELECT t.id FROM topics t WHERE t.channel_id = cs.channel_id AND t.label = 'general' LIMIT 1) AS topic_id,
    cs.summary,
    cs.last_message_id,
    cs.created_at
FROM conversation_summaries cs;

DROP TABLE conversation_summaries;
ALTER TABLE conversation_summaries_new RENAME TO conversation_summaries;

UPDATE schema_version SET version = 13;
"#;

pub fn migrate(conn: &Connection) -> Result<()> {
    if !has_table(conn, "schema_version") {
        info!("Initializing memory database (schema v{CURRENT_VERSION})");
        conn.execute_batch(SCHEMA_FRESH)
            .context("Failed to create memory schema")?;
        return Ok(());
    }

    let version: i64 = conn
        .query_row("SELECT version FROM schema_version", [], |row| row.get(0))
        .context("Failed to read schema version")?;

    if version >= CURRENT_VERSION {
        return Ok(());
    }

    info!("Migrating memory database from v{version} to v{CURRENT_VERSION}");

    // v2: consolidation, decay, episodes
    if !has_column(conn, "memories", "source_ids") {
        conn.execute_batch("ALTER TABLE memories ADD COLUMN source_ids TEXT;")?;
    }
    if !has_column(conn, "memories", "archived_at") {
        conn.execute_batch("ALTER TABLE memories ADD COLUMN archived_at TEXT;")?;
    }
    if !has_table(conn, "maintenance_state") {
        conn.execute_batch(
            "CREATE TABLE maintenance_state (
                channel_id                TEXT PRIMARY KEY,
                last_episode_message_id   INTEGER NOT NULL DEFAULT 0,
                last_consolidation        TEXT,
                last_decay                TEXT
            );"
        )?;
    }
    conn.execute_batch(
        "CREATE INDEX IF NOT EXISTS idx_memories_active ON memories(strength) WHERE archived_at IS NULL;"
    )?;

    // v3: semantic embeddings
    if !has_table(conn, "vec_memories") {
        conn.execute_batch(
            "CREATE VIRTUAL TABLE vec_memories USING vec0(
                memory_id INTEGER PRIMARY KEY,
                embedding float[768]
            );"
        )?;
    }

    // v4: per-user isolation
    if !has_column(conn, "memories", "user_id") {
        conn.execute_batch("ALTER TABLE memories ADD COLUMN user_id TEXT;")?;
    }
    conn.execute_batch(
        "CREATE INDEX IF NOT EXISTS idx_memories_user ON memories(user_id, channel_id) WHERE archived_at IS NULL;"
    )?;

    // v5: memory scope
    if !has_column(conn, "memories", "scope") {
        conn.execute_batch("ALTER TABLE memories ADD COLUMN scope TEXT NOT NULL DEFAULT 'personal';")?;
    }

    // v6: memory linking graph
    if !has_table(conn, "memory_links") {
        conn.execute_batch(MIGRATION_V5_TO_V6)
            .context("Failed to create memory_links table")?;
    }

    if version < 7 {
        info!("Migrating memory database to v7 (conversation summaries)");
        conn.execute_batch(MIGRATION_V6_TO_V7)
            .context("Failed to migrate schema to v7")?;
    }

    if version < 8 {
        info!("Migrating memory database to v8 (message source labels)");
        conn.execute_batch(MIGRATION_V7_TO_V8)
            .context("Failed to migrate schema to v8")?;
    }

    if version < 9 {
        info!("Migrating memory database to v9 (heartbeat issue tracking)");
        conn.execute_batch(MIGRATION_V8_TO_V9)
            .context("Failed to migrate schema to v9")?;
    }

    if version < 10 {
        info!("Migrating memory database to v10 (persistent tool_calls/tool_call_id on messages)");
        conn.execute_batch(MIGRATION_V9_TO_V10)
            .context("Failed to migrate schema to v10")?;
    }

    if version < 11 {
        info!("Migrating memory database to v11 (topics table for multi-thread conversations)");
        conn.execute_batch(MIGRATION_V10_TO_V11)
            .context("Failed to migrate schema to v11")?;
    }

    if version < 12 {
        info!("Migrating memory database to v12 (messages.topic_id + general-topic backfill)");
        conn.execute_batch(MIGRATION_V11_TO_V12)
            .context("Failed to migrate schema to v12")?;
    }

    if version < 13 {
        info!("Migrating memory database to v13 (conversation_summaries re-keyed by topic)");
        conn.execute_batch(MIGRATION_V12_TO_V13)
            .context("Failed to migrate schema to v13")?;
    }

    if version < 14 {
        info!("Migrating memory database to v14 (skills + vec_skills for procedural memory)");
        conn.execute_batch(MIGRATION_V13_TO_V14)
            .context("Failed to migrate schema to v14")?;
    }

    if version < 15 {
        info!("Migrating memory database to v15 (schedules table for cron-driven sub-agent tasks)");
        conn.execute_batch(MIGRATION_V14_TO_V15)
            .context("Failed to migrate schema to v15")?;
    }

    if version < 16 {
        info!("Migrating memory database to v16 (background_tasks for per-task subagent isolation)");
        conn.execute_batch(MIGRATION_V15_TO_V16)
            .context("Failed to migrate schema to v16")?;
    }

    if version < 17 {
        info!("Migrating memory database to v17 (clear stale thread_root on general topic)");
        conn.execute_batch(MIGRATION_V16_TO_V17)
            .context("Failed to migrate schema to v17")?;
    }

    if version < 18 {
        info!("Migrating memory database to v18 (clear all stale thread roots — threads are user-initiated only)");
        conn.execute_batch(MIGRATION_V17_TO_V18)
            .context("Failed to migrate schema to v18")?;
    }

    if version < 19 {
        info!("Migrating memory database to v19 (users table — identity registry)");
        conn.execute_batch(MIGRATION_V18_TO_V19)
            .context("Failed to migrate schema to v19")?;
    }

    if version < 20 {
        info!("Migrating memory database to v20 (auth_events audit table)");
        conn.execute_batch(MIGRATION_V19_TO_V20)
            .context("Failed to migrate schema to v20")?;
    }

    if version < 21 {
        info!("Migrating memory database to v21 (persona column on topics — strict persona-scoped conversations)");
        conn.execute_batch(MIGRATION_V20_TO_V21)
            .context("Failed to migrate schema to v21")?;
    }

    if version < 22 {
        info!("Migrating memory database to v22 (user_profiles — per-user dialectic profile cache)");
        conn.execute_batch(MIGRATION_V21_TO_V22)
            .context("Failed to migrate schema to v22")?;
    }

    if version < 23 {
        info!("Migrating memory database to v23 (wipe vec_skills for tools_used-aware re-embedding)");
        conn.execute_batch(MIGRATION_V22_TO_V23)
            .context("Failed to migrate schema to v23")?;
    }

    if version < 24 {
        info!("Migrating memory database to v24 (last_dream watermark on maintenance_state)");
        if !has_column(conn, "maintenance_state", "last_dream") {
            conn.execute_batch("ALTER TABLE maintenance_state ADD COLUMN last_dream TEXT;")?;
        }
        conn.execute_batch("UPDATE schema_version SET version = 24;")?;
    }

    if version < 25 {
        info!("Migrating memory database to v25 (calendar_events + calendar_reminders)");
        conn.execute_batch(MIGRATION_V24_TO_V25)
            .context("Failed to migrate schema to v25")?;
    }

    if version < 26 {
        info!("Migrating memory database to v26 (calendar event visibility)");
        if !has_column(conn, "calendar_events", "visibility") {
            conn.execute_batch(
                "ALTER TABLE calendar_events ADD COLUMN visibility TEXT NOT NULL DEFAULT 'public';",
            )?;
        }
        conn.execute_batch("UPDATE schema_version SET version = 26;")?;
    }

    if version < 27 {
        info!("Migrating memory database to v27 (recurring calendar events)");
        // rrule: iCal RRULE string (NULL/'' = one-off). reminder_leads: ';'-joined
        // lead strings the recurring roller uses to recreate per-occurrence
        // reminders. occurrence_utc: which instance a reminder belongs to.
        if !has_column(conn, "calendar_events", "rrule") {
            conn.execute_batch("ALTER TABLE calendar_events ADD COLUMN rrule TEXT;")?;
        }
        if !has_column(conn, "calendar_events", "reminder_leads") {
            conn.execute_batch("ALTER TABLE calendar_events ADD COLUMN reminder_leads TEXT;")?;
        }
        if !has_column(conn, "calendar_reminders", "occurrence_utc") {
            conn.execute_batch("ALTER TABLE calendar_reminders ADD COLUMN occurrence_utc TEXT;")?;
        }
        conn.execute_batch("UPDATE schema_version SET version = 27;")?;
    }

    if version < 28 {
        info!("Migrating memory database to v28 (email→calendar extraction dedup ledger)");
        conn.execute_batch(EMAIL_EXTRACTIONS_DDL)
            .context("Failed to create email_calendar_extractions")?;
        conn.execute_batch("UPDATE schema_version SET version = 28;")?;
    }

    if version < 29 {
        info!("Migrating memory database to v29 (runtime_kv — persisted agent state, e.g. active persona)");
        conn.execute_batch(RUNTIME_KV_DDL)
            .context("Failed to create runtime_kv")?;
        conn.execute_batch("UPDATE schema_version SET version = 29;")?;
    }

    if version < 30 {
        info!("Migrating memory database to v30 (run_outcomes — sub-agent run ledger for failure analysis)");
        conn.execute_batch(RUN_OUTCOMES_DDL)
            .context("Failed to create run_outcomes")?;
        conn.execute_batch("UPDATE schema_version SET version = 30;")?;
    }

    if version < 31 {
        info!("Migrating memory database to v31 (one-time schedules: schedules.run_once)");
        if !has_column(conn, "schedules", "run_once") {
            conn.execute_batch(
                "ALTER TABLE schedules ADD COLUMN run_once INTEGER NOT NULL DEFAULT 0;",
            )
            .context("Failed to add schedules.run_once")?;
        }
        conn.execute_batch("UPDATE schema_version SET version = 31;")?;
    }

    info!("Migration complete (now v{CURRENT_VERSION})");
    Ok(())
}
