# Muninn — Project Instructions

## Overview

Rust Matrix AI agent with pluggable transport architecture, persistent memory, and sub-agent tool system. See README.md for setup/build basics.

## Architecture

```
Transport(s) --[IncomingMessage]--> mpsc channel --> BotCore
BotCore --[Memory]--> log_and_build_context() --> LLM (sees only "agent" tool)
                                                       |
                                              [if tool call] --> Sub-Agent
                                                       |         (ephemeral context, all tools)
                                                       |         ├── weather (HA + Env Canada)
                                                       |         ├── home_query/home_action (HA conversation API)
                                                       |         ├── music (Music Assistant via HA)
                                                       |         ├── calculate (Python sandbox)
                                                       |         ├── web_search (SearXNG)
                                                       |         ├── camera / imagine / speak / transcribe
                                                       |         ├── memory_lookup / schedule / progress
                                                       |         ├── file_read/write/list, project, code_run
                                                       |         └── shell (2-gate safety) + MCP tools (admin)
                                                       |
                                              log_response() --> Transport
                                                       |
                                             [async] extraction worker --> memories DB
                                             [async] maintenance worker (30min timer)
                                                       ├── episodic summaries
                                                       ├── fact consolidation
                                                       ├── Ebbinghaus decay
                                                       ├── semantic link discovery
                                                       └── link cleanup
```

### Sub-Agent Design

The main LLM sees only **one tool** (`agent`), keeping context lean (~150 tokens for tool defs vs ~500+ for all tools). When the LLM calls `agent({"task": "..."})`, a sub-agent runs in an ephemeral context with all available tools. This:

- Saves ~70% on tool definition tokens per request
- Scales to many tools without bloating the main context
- Isolates tool execution from the conversation

The sub-agent's tool surface is **filtered per request** by the caller's role (M1d). `resolve_role(ctx.sender)` consults `UserRegistry` (Matrix mxid first, then canonical user_id) and `role_allows(role, tool_name)` decides what's visible. The filter applies to both the system prompt's tool list AND `execute_tool()` — denied tools never appear in the LLM's options and are double-checked at invocation. See "Role-based tool filter" below.

**Key files:**
- **tools/agent.rs** — Sub-agent tool: builds one-shot LLM call with all inner tools, up to `MAX_TOTAL_ROUNDS` (25). Owns `role_allows()`, the deterministic research / self_restart routes, and the L2 completion-verification checkpoint.
- **tools/mod.rs** — `Tool` trait + `ToolRegistry`

### Source Modules

- **bot.rs** — Core logic: command dispatch, LLM routing, tool loop, timing instrumentation, emoji reactions. Transport-agnostic.
- **llm.rs** — OpenAI-compatible HTTP client. `chat_with_tools()` for conversation, `send_request_raw()` for sub-agent, `chat_with_system()` for extraction. Context logging to `data/logs/`. Per-request sampling params (temperature, top_p, top_k).
- **config.rs** — TOML config with optional transport, memory, tools, and docs sections.
- **identity.rs** — Identity registry (`UserRegistry`) + audit log (`AuthEventStore`). Canonical `user_id` ↔ Matrix mxid ↔ pyannote-id label, seeded from `[[users]]` in muninn.toml. See "Identity registry" + "Auth events audit log" below.
- **devices.rs** — Device registry (`DeviceRegistry`). Stable `device_id` → room → `media_player`, seeded from `[[devices]]` in muninn.toml. In-memory only. See "Device registry" below.
- **sessions.rs** — `EphemeralSessionStore`. RAM-only conversation state for unknown speakers, TTL-purged. See "Ephemeral sessions" below.
- **onboarding.rs** — Deterministic onboarding state machine for ephemeral sessions. See "Onboarding state machine" below.
- **mcp.rs** — MCP client: **stdio** JSON-RPC + **HTTP / streamable-http (FastMCP)** transports (`[[tools.mcp_servers]]`, `kind = "stdio" | "http"`). In production for `muninn-fetch` (page fetch/screenshot/extract, replacing native `web_fetch`); MCP tools are admin-gated.
- **memory/** — Persistent memory system (see below).
- **transport/mod.rs** — `Transport` trait + `IncomingMessage` struct.
- **transport/matrix.rs** — Matrix implementation: E2EE, session persistence, sync loop.
- **transport/voice.rs** — Voice receiver (M2). Axum HTTP server accepting `POST /api/voice/event` from voice-hub; resolves `pyannote_id → user_id` and `device_id → room` via the registries. See "Voice transport" below.

### Tools

23 inner tools + the `agent` router (the only tool the main LLM sees). Registered in `main.rs` (`inner_tools.register(...)`). `web_fetch` was removed — page fetch/screenshot/extract now come from the `muninn-fetch` HTTP MCP server.

| Tool | File | Backend |
|------|------|---------|
| weather | tools/weather.rs | HA REST API + Environment Canada (Open-Meteo fallback) |
| home_query | tools/home.rs | HA `/api/conversation/process` (read) |
| home_action | tools/home.rs | HA `/api/conversation/process` (write) |
| music | tools/music.rs | Music Assistant via HA — play modes (favorites/discover/radio/genre), transport, volume, shuffle, favorite/dislike, transfer, synced join/unjoin. See [docs/MUSIC.md](docs/MUSIC.md) |
| photos | tools/photos.rs | Show/hide an Immich photo slideshow on an esphome-android wall display. Resolves place → `[tools.photo_displays]` prefix → HA `switch.<prefix>_show_photos` (ON=show via `switch.turn_on`, OFF=hide via `switch.turn_off`). Place defaults to voice `ctx.room`; asks if a typed command omits it. Flattened onto the main LLM (else it mis-routed to home_query). admin/adult/child. |
| email | tools/email.rs | IMAP read/search/flags (`imap` + `mail-parser`) + SMTP send (`lettre`) over `[[tools.email.accounts]]` mailboxes; example.com/Mailcow default gateway. Blocking → `spawn_blocking`. Admin-only. See "Email tool" below |
| calendar | tools/calendar.rs | Appointments + timed reminders. Local SQLite truth (v25) + best-effort SOGo CalDAV push; NL datetime via LLM; reminder worker (60s tick) posts to the originating thread. Admin-only. See "Calendar tool" below |
| contacts | tools/contacts.rs | CardDAV name→email/phone lookup + add over SOGo (`addressbook-query` REPORT + hand-rolled vCard parse). Resolves "email César" to an address. Admin-only. See "Contacts tool" below |
| youtube | tools/youtube.rs | Summarize a YouTube video: `yt-dlp` pulls auto-captions (VTT) → cleaned transcript → LLM summary (TL;DR + key points). Host-validated URL, argv (no shell). Needs `yt-dlp` on the host. admin/adult |
| research | tools/research.rs | Deep research: own plan→SearXNG search→fetch (SSRF-guarded)→synthesize loop → cited markdown brief. Bounded (sub-q/result/content caps); slow → background via `!bg`. Direct-return. admin/adult |
| camera | tools/camera.rs | Frigate snapshot + Odin vision describe + sensors |
| calculate | tools/calculate.rs | Python subprocess via stdin |
| web_search | tools/web_search.rs | SearXNG (Tor-proxied) |
| shell | tools/shell.rs | Bash with 2-gate safety |
| code_run | tools/code_run.rs | Python execution in sandbox |
| file_read / file_write / file_list | tools/file_*.rs | Sandboxed FS access |
| project | tools/project.rs | Project file enumeration in sandbox |
| imagine | tools/imagine.rs | ComfyUI, async with placeholder swap. **Three models** via `model` arg: `krea` (DEFAULT — Krea 2 Turbo, INT8 ConvRot, fast ~20-30s, best all-rounder incl. legible text), `flux2` (Flux 2 Klein 9B, used for ALL image edits/img2img), `ideogram` (Ideogram 4, demanding text/typography only — needs a dense hand-authored caption or it returns a blank "safety filter" card; `wrap_ideogram_prompt` gives the JSON shape, txt2img only, ≤1MP, ~3min). **As of 2026-06-23 all three run on ONE merged ComfyUI at `:8188`** (GPU0) — `comfy_url` and `comfy_url_ideogram` both point there; the old `:8189` `comfyui-ideogram.service` is retired. LLM auto-routes (default krea; flux2 for edits). Edits always Flux. Output node id `"78"` is shared by all workflows (bot.rs polls it). |
| speak | tools/speak.rs | Native HA `tts.speak` via `tts::TtsRouter` (`[tools.tts]`); falls back to the standalone voice-server if unconfigured |
| transcribe | tools/transcribe.rs | STT via HA REST (`stt_url`) |
| memory_lookup | tools/memory_lookup.rs | Direct human-readable memory search |
| progress | tools/progress.rs | Mid-task progress notices (m.notice) |
| scratchpad | tools/scratchpad.rs | Per-task working memory (set/append/get/list/clear) — fixes sub-agent statelessness. Backed by `task_memory` (runtime_kv), scoped to (channel_id, topic_id), 3h TTL. Auto-carried into every sub-agent run via `run_agent`. See `src/task_memory.rs` |
| schedule | tools/schedule.rs | Cron schedule create/list/delete |
| agent | tools/agent.rs | Router → ephemeral sub-agent with the above (main LLM's only tool) |

(`tools/sandbox.rs` is a helper for sandbox-path management, not an LLM-facing tool.)

### Adding a New Tool

1. Create `src/tools/yourtool.rs` implementing the `Tool` trait
2. Add `pub mod yourtool;` to `tools/mod.rs`
3. Register in `main.rs` as an inner tool (goes into the sub-agent, NOT the main registry)
4. The sub-agent prompt auto-lists all registered tools

## Identity Registry

`identity::UserRegistry` holds the canonical `user_id` that bridges every surface a person speaks through (Matrix mxid, pyannote-id speaker label, future ESPHome-Android device owner) into one row. Backs M1a of the wake-word-free voice work — see `project_wake_word_free_voice` memory for the larger architecture.

### Storage

The `users` table lives in `data/muninn.db` alongside memory state (schema v19). `UserRegistry::open` keeps a separate `Connection` from `MemoryStore` — WAL mode lets them coexist, and writes to `users` are tiny and rare (config seed at boot, runtime onboarding). Columns: `user_id` (PK), `display_name`, `matrix_mxid`, `pyannote_id`, `tts_voice`, `role`, `allowed_rooms` (JSON), `source` (`config` | `runtime`), timestamps. Unique partial indexes on `matrix_mxid` and `pyannote_id` enforce one mapping per surface.

### Roles

`admin` | `adult` | `child` | `guest` | `self`. Stored verbatim — unrecognized roles round-trip but won't match permission gates wired in Phase M1d.

### User config seed

Each `[[users]]` block in `muninn.toml` upserts one row at every boot, marked `source='config'`. Configured fields always win on conflict. Runtime-added rows (e.g. enrolled guests) are inserted with `source='runtime'` via `insert_runtime()` and are preserved across restarts. `unknown` is the absence of a row, never a placeholder.

```toml
[[users]]
user_id      = "alex"
display_name = "Alex"
matrix_mxid  = "@you:example.com"
pyannote_id  = "alex"
tts_voice    = "kai-heart"
role         = "admin"
```

### User resolvers

`by_id`, `by_matrix_mxid`, `by_pyannote_id`, `list`. All async, all return `Option<User>` (or `Vec<User>` for `list`). Currently held by `BotCore` for downstream phases — no callers in BotCore itself yet. Phase M2 wires `by_pyannote_id` at the voice transport; M3 uses `insert_runtime` from the onboarding state machine; M1d uses `role` to filter the sub-agent's `ToolRegistry` at spawn.

## Device Registry

`devices::DeviceRegistry` holds the stable per-surface ids voice events arrive under, mapping each to a room and an HA `media_player`. M1b of the wake-word-free voice work.

In-memory only — devices are infrastructure, edited by the owner in muninn.toml, not mutated at runtime. If runtime discovery (BLE, DHCP) ever needs persistence, this becomes a DB-backed registry like `UserRegistry`.

### Device config seed

```toml
[[devices]]
id           = "zeus-lva"
room         = "basement"
media_player = "zeus"             # voice-server alias OR raw media_player.* entity
type         = "lva"
capabilities = ["audio_in", "audio_out", "wake_word"]
```

`media_player` accepts either a voice-server alias (the speak tool already understands `pc`, `zeus`, `kitchen`, `pixel 6a`, `basement`, …) OR a raw `media_player.*` entity id — the speak tool resolves both. `room = "varies"` for mobile devices that move between rooms; voice transport will need a per-utterance room hint in that case.

### Device resolvers

`by_id`, `in_room`, `list`, `len`, `is_empty`. Synchronous — `DeviceRegistry` is `&self` over an immutable `HashMap` after construction. Currently held by `BotCore`, no callers yet. Phase M2 voice transport will set `IncomingMessage::channel_id = device_id`, then look up the device for room context and TTS routing.

## Role-Based Tool Filter

M1d. The sub-agent's tool surface is filtered per request by the caller's role. `tools::agent::AgentTool::resolve_role(sender)` looks the sender up in `UserRegistry` (Matrix mxid first, then canonical user_id) and falls back to `"unknown"` on miss. `role_allows(role, tool_name)` is a pure function over the matrix below.

The filter is applied in two places:

1. **Tool list visibility** — `all_tool_defs(ha_access, role)` excludes denied tools from the system prompt and the OpenAI `tools` array. The LLM never sees tools it can't use.
2. **Execute-time gate** — `execute_tool()` rechecks `role_allows()` and returns `"Access denied: role 'X' may not invoke Y."` if the LLM somehow names a denied tool anyway. Defense in depth.

### Permissions matrix

| tool | admin | adult | child | guest | unknown |
|---|---|---|---|---|---|
| weather, calculate, transcribe, progress, agent | ✓ | ✓ | ✓ | ✓ | ✓ |
| home_query | ✓ | ✓ | ✓ | ✗ | ✗ |
| home_action | ✓ | ✓ | ✓ (room-limited at tool layer) | ✗ | ✗ |
| speak | ✓ | ✓ | ✓ (own voice — tool layer) | ✓ (generic only — tool layer) | ✗ |
| memory_lookup | ✓ | ✓ | ✓ (own scope — tool layer) | ✗ | ✗ |
| music | ✓ | ✓ | ✓ (playback low-risk) | ✗ | ✗ |
| web_search, schedule, imagine, camera, youtube, research | ✓ | ✓ | ✗ | ✗ | ✗ |
| shell, code_run | ✓ | ✗ | ✗ | ✗ | ✗ |
| email | ✓ | ✗ | ✗ | ✗ | ✗ |
| calendar | ✓ | ✗ | ✗ | ✗ | ✗ |
| contacts | ✓ | ✗ | ✗ | ✗ | ✗ |
| MCP tools | ✓ | ✗ | ✗ | ✗ | ✗ |

`self` (Kai's own self-bleed identity) gets every tool denied as a defensive backstop — those events should be filtered upstream at the voice gate.

`ha_allowed_users` (the older, sender-explicit allowlist for HA tools) is AND-ed with the role gate: a user must pass both. Set to `[]` to delegate fully to the role matrix.

### Finer-grained gating (room-limited, own-voice-only, own-scope)

The matrix is binary at the AgentTool layer. Cells marked "room-limited", "own voice", or "own scope" are allowed at the tool surface but tightened inside the tool itself once Phase M2 (voice transport) wires `ToolContext` with the resolved user. Until then, those rows are effectively just an allow.

## Voice Transport

M2. Receives ambient speech events from voice-hub (.46) over HTTP, resolves them through the identity + device registries, and pushes `IncomingMessage`s into BotCore the same way Matrix and Web do. `transport/voice.rs`.

Lives behind a `[voice]` config block — omit to leave the transport disabled. Skipped in `--tui` mode.

### Endpoint

`POST /api/voice/event` accepting:

```json
{
  "device_id":   "zeus-lva",
  "transcript":  "kai turn off the basement light",
  "lang":        "en",
  "pyannote_id": "alex",
  "confidence":  0.85
}
```

`device_id` and `transcript` are required; the rest are optional. `pyannote_id` absent or unmatched → `sender = "unknown"`. `device_id` not in `[[devices]]` → 404 (loud misconfig, never silent route-into-the-void). `confidence < min_confidence` → 200 with `accepted: false` and a reason (so voice-hub doesn't retry).

`GET /health` returns `"ok"` for liveness probes.

### Auth

Optional shared secret. When `[voice] shared_secret` is set, requests must include matching `X-Muninn-Voice-Secret` header. Empty/absent = LAN-trust mode.

### Resolution chain

| input | resolved via | falls back to |
|---|---|---|
| `pyannote_id` | `UserRegistry::by_pyannote_id` | `sender = "unknown"` |
| `device_id` | `DeviceRegistry::by_id` | HTTP 404 (rejects event) |

`sender` lands as the canonical `user_id` (or `"unknown"`). The role filter at `tools::agent::resolve_role` already checks `by_id` after `by_matrix_mxid`, so voice senders flow through the existing chain unchanged.

### Reply path

`Transport::send_message(channel_id, text)` — `channel_id` is the originating `device_id`. Speaks via `tts::TtsRouter` (native HA `tts.speak`) when `[tools.tts]` is configured, else fire-and-forget POST to the standalone voice-server `/speak`; either way `speaker = device.media_player`, `voice = tts_voice` (default `heart`). With neither configured, log-only and the LLM must call the `speak` tool explicitly. Notices are never TTS-routed.

Devices without a `media_player` get text-only replies (logged). Unknown `channel_id` at reply time logs a warning and drops — defensive against device removal mid-conversation.

### Operational notes

- The voice-hub side that POSTs these events isn't built yet — that's Phase M5/M4. Smoke-test in isolation with curl once a deploy is live.
- All events log at `info` with device, room, user_id, lang, confidence, and transcript. Metadata-light by design — filtering will live at the M4 pre-Muninn gate.

## Ephemeral Sessions

M3a. RAM-only conversation state for unknown speakers (`sender == "unknown"`). `sessions::EphemeralSessionStore` keyed by `device_id`, TTL 5 min idle, bounded turn buffer (16 turns = 8 user/assistant pairs). Background purge worker ticks every TTL/2.

`BotCore::handle_unknown_message` is the dedicated path — it short-circuits BEFORE topic resolution, BEFORE `memory.log_and_build_context`, BEFORE `memory.log_response`. The memory DB never sees an unknown's content. Privacy-guard system prompt (`EPHEMERAL_SYSTEM_PROMPT` in `bot.rs`) replaces the workspace persona for the duration of the turn. Single-shot LLM call with the main `agent` tool def — the M1d role gate at `tools::agent::role_allows("unknown", …)` filters the inner tool surface to weather + calculate + transcribe + progress + agent.

Lost on Muninn restart by design — unknowns shouldn't accumulate persistent state.

## Onboarding State Machine

M3b. Deterministic; no LLM in transitions (only in the optional name extraction). Runs as a parallel track on the ephemeral session — the conversation is never blocked on identification.

`onboarding::OnboardingState` lives on each `EphemeralSession`. States: `NotStarted` → `AskedName` → `NameCaptured(name)` → either `ClaimedKnownName(name)` (impersonation suspected) or `AwaitingApproval { name, claimed_known }`.

### Triggers

`onboarding::should_ask_name(state, turn_count, last_user_text)`:

- **Strategy C** (eager) — `IDENTITY_TRIGGER_RE` matches household-state, residents, devices, or device control. Weather / time / public info do NOT trigger (they're the safe chit-chat surface).
- **Strategy B** (safety-net) — 8-turn (4-pair) chit-chat counter. Asks once politely if nothing else has tripped.

### Name extraction

`onboarding::extract_name(text)`. Regex patterns: `I'm X`, `I am X`, `my name is X`, `this is X`, `X here`, plus bare-word reply (`Steve`, `Steve Lopez`). Conservative — false positives are worse than missing a name. `is_plausible_name` rejects `Yes` / `Hello` / `Sorry` / etc.

### Impersonation defense

When the captured name matches an existing `display_name` in `UserRegistry` (case-insensitive via `by_display_name_ci`), the session moves to `ClaimedKnownName(name)`. The system-prompt addendum tells the LLM to acknowledge the reply warmly but neutrally — never call them by the claimed name, never confirm. The DM-to-real-user approval path is the only legitimate elevation; the cross-channel correlation lives behind the audit table and ships when wired.

### What's stubbed

`AwaitingApproval` is logged today; the Matrix DM to the owner, the 5-minute approval timeout, and the pyannote `/enroll` integration land when the cross-channel approval flow is wired (it depends on the `auth_events` table from M3c, which now exists).

## Auth Events Audit Log

M3c. `identity::AuthEventStore` writes append-only rows to the `auth_events` table (schema v20). One row per:

- `unknown_encounter` — every unknown-speaker turn
- `name_asked` — onboarding nudged the assistant to ask
- `name_captured` — `extract_name` found something
- `claimed_known` — captured name matches a known display_name
- `enrollment_requested` — would DM the owner (stubbed)
- `enrollment_approved` / `enrollment_denied` — reserved for the cross-channel approval flow

Columns: `id`, `ts`, `device_id`, `event_type`, `pyannote_id`, `pyannote_confidence`, `claimed_name`, `matched_user_id`, `transcript_preview` (capped at 200 chars — full transcripts never land here).

Lets the owner answer "was there a stranger in the basement at 3am?" without preserving conversation content. Writer failures are warn-logged and swallowed — we never deny service because the audit log is unhappy.

## Memory System

SQLite-backed persistent memory with async extraction. Design: small context + good memory.

### Modules

- **memory/mod.rs** — `Memory` struct (public API): `log_and_build_context()`, `log_response()`, `clear()`, `stats()`, `forget()`, `consolidate_now()`, `get_weak_memories()`, `get_archived_memories()`, `embed_backfill()`, `embedding_stats()`.
- **memory/store.rs** — `MemoryStore`: raw SQLite operations, FTS5 queries, maintenance queries, vector search (sqlite-vec), `archive_memory()`.
- **memory/retrieval.rs** — `build_context()`: fetches recent messages + FTS5 memory search → `ContextBundle`. Timestamps converted from UTC to local time (America/Toronto) with year.
- **memory/extraction.rs** — Background tokio task: LLM extracts facts from exchanges, dedup via FTS5, upsert, embed via Ollama. Supports `corrects` field for auto-archiving contradicted memories.
- **memory/maintenance.rs** — Background maintenance worker (30min timer): episodic summaries, fact consolidation, Ebbinghaus decay, embedding backfill, link cleanup, skill curator, per-user profile generation. Also owns the opt-in reflective **"dream"** pass (`DreamConfig`, default off — nightly re-read for higher-order memories; watermarked by `maintenance_state.last_dream`, schema v24).
- **memory/skill_curator.rs** — archives skills that are unused-since-creation, low-success after enough uses, or long-idle (v0.12).
- **memory/user_profile.rs** — distils each user's top personal memories into a hard-capped "About `<user>`" block (`user_profiles`, schema v22, Honcho-lite); injected into the system prompt for that sender.
- **memory/profile_slicer.rs** — opt-in (`profile_slicer_enabled`) query-aware slice of the cached profile via `classifier_llm` each turn.
- **memory/memory_slicer.rs** — opt-in (`memory_slicer_enabled`) query-aware gate over the retrieved memory candidates via `classifier_llm`, applied in `bot.rs` after `build_context`. Keeps only candidates clearly relevant to *this* message before injection; **fails open** (keeps all on any error). See "Retrieval philosophy" below.
- **memory/schema.rs** — SQL DDL, versioned migrations (currently **v28**).
- **embedding.rs** — Ollama HTTP client for nomic-embed-text (768-dim vectors).

### Retrieval philosophy — embeddings recall, LLM judges relevance

Vector/FTS retrieval (the hybrid RRF in `retrieval.rs`) ranks by lexical/semantic **overlap**, which is *recall*, not *relevance*: cosine similarity has no notion of what a question is **about**, so it surfaces memories that merely share vocabulary with the query (the classic "a profile fact about *performance* on any question containing that word"). In a small personal corpus this is worse — most facts sit at middling similarity to most queries, so thresholds are arbitrary and stale-but-adjacent memories ride along.

So embeddings are treated as a cheap **candidate generator**, never the final relevance verdict. The precision step is an LLM discriminator: `profile_slicer` (for the cached profile) and `memory_slicer` (for retrieved memories) ask `classifier_llm` "is this actually useful for THIS message?" before injection. This is Claude Code's "which memories to attach" pattern — CC keeps no vector DB in its hot path at all; Muninn keeps embeddings for recall and bolts the LLM gate on top. Both slicers are default-off and fail-open, so retrieval degrades to plain RRF if the classifier is slow or down.

### Message Flow

1. Message arrives from transport
2. **[SYNC]** `memory.log_and_build_context()` — INSERT user msg, hybrid search (FTS5 + vector RRF) + 1-hop graph augmentation → `ContextBundle` (includes conversation summary if available)
3. `llm.chat_with_tools()` — system prompt + injected memories + conversation summary + recent messages + agent tool def
4. If tool call → `execute_tool_loop()` → sub-agent → inner tools → result back to LLM
5. **[SYNC]** `memory.log_response()` — INSERT assistant msg, enqueue extraction job
6. Send reply to transport
7. **[ASYNC]** Extraction worker processes job (LLM call, dedup, upsert memories, correction detection)

### Database

`data/muninn.db` (SQLite + FTS5 + sqlite-vec, schema v28):
- **messages** — append-only raw log (never modified)
- **memories** — extracted facts (mutable, with importance/strength/access_count/source_ids/archived_at/user_id/scope)
- **vec_memories** — sqlite-vec virtual table: 768-dim embeddings linked by memory_id
- **memory_links** — relationship graph: source_id, target_id, link_type (co_extracted/consolidated/semantic), strength
- **conversation_summaries** — cached LLM summaries of messages that aged out of the recent context window
- **maintenance_state** — per-channel progress tracking for maintenance worker (incl. `last_dream` watermark, v24)
- **skills / vec_skills** — distilled procedural memory + their embeddings (re-embedded tools_used-aware at v23)
- **topics** — LLM-classified conversation topics; persona-scoped since v21 (`persona` column)
- **users** — identity registry (v19): canonical `user_id` ↔ mxid ↔ pyannote_id ↔ role
- **auth_events** — append-only unknown-speaker / onboarding audit log (v20)
- **user_profiles** — per-user dialectic "About `<user>`" blocks (v22)
- **schedules** — cron tasks (room + thread + cron + status)
- **messages_fts / memories_fts** — FTS5 virtual tables, kept in sync via triggers

### Memory Correction

When a user corrects a fact ("X is not Y, X is Z"), the extraction prompt outputs a `corrects` field with a substring to match. The worker finds and archives memories containing that substring before inserting the corrected fact.

### Memory Lifecycle

- **Strength-weighted retrieval**: FTS5 ranking factors `strength * (1 + importance)` into BM25 scoring.
- **Episodic summaries**: Every 30min, groups of 6+ unsummarized messages in 60-min windows → LLM summary.
- **Fact consolidation**: Jaccard-similar memories → LLM merge. Originals archived with `source_ids` provenance.
- **Ebbinghaus decay**: Daily `strength * 2^(-days/14)`. Below 0.1 → archived. Access resets clock.
- **Semantic linking**: All-pairs cosine similarity > 0.85 creates links.

### Conversation Summaries

Rolling summaries maintain continuity when messages age out of the recent N-message window:

- **Detection:** On each `build_context()`, if total channel messages > recent_limit, older messages exist.
- **Generation:** Background tokio task fetches up to 50 older messages, calls LLM to summarize (2-5 sentences).
- **Caching:** `conversation_summaries` table stores one summary per channel, keyed by `last_message_id`.
- **Staleness:** If the cached summary doesn't cover up to the context window boundary, a refresh is triggered asynchronously. The stale summary is still used for the current request.
- **Incremental:** When updating, the existing summary is provided as context so the LLM extends rather than regenerates.
- **Injection:** Summary appears as a user/assistant pair before recent messages: `[Earlier in this conversation] ...`
- **Clearing:** `!clear` deletes the summary along with resetting the context window.

## Context Optimization

The system is designed to minimize LLM context size:

- **Static system prompt** — user context (name, location) baked in to avoid memory retrieval misses. Does not change within a day → preserves llama.cpp KV cache.
- **Single tool definition** — main LLM sees only `agent` (~150 tokens vs ~500+ for all tools).
- **Timestamps on user messages** — year included for date awareness without polluting system prompt.
- **Memories injected only when relevant** — FTS5/vector search, not always included.
- **Context logging** — `data/logs/YYYY-MM-DD_<room>.log` dumps every LLM request (async writes, 1K line cap). Internal extraction/maintenance calls excluded. Tool args/results redacted unless `[llm] log_tool_results = true`.
- **Replay capture** — `[llm] replay_capture` (default on) writes each conversation exchange to `data/logs/replay/<room>-<stamp>.jsonl`: one file per session (sealed on `!clear`), last 5 sessions per channel. Records carry the exact built request (system prompt, messages, tool defs, sampling) + raw response — replay with `muninn replay <file> [--line N] [--system-file F]` to A/B-test prompt changes against the real LLM. See `src/replay.rs`.
- **Timing instrumentation** — `⏱` prefix in journalctl: memory context, LLM calls, tool exec, sub-agent rounds, end-to-end.

## LLM Configuration

### Sampling Parameters (per-request via config)

```toml
[llm]
temperature = 0.6    # Qwen: 0.6 for tool calling. Gemma: 1.0
top_p = 0.95
top_k = 20           # Qwen: 20. Gemma: 64
```

### Model-Specific Notes

**Qwen3.6 27B (current):**
- `--reasoning off` required — thinking breaks tool calls (llama.cpp #20837)
- `--jinja` required for tool template parsing
- temp 0.6, top_p 0.95, top_k 20 for tool calling

**Gemma 4 31B (backup on Odin):**
- Thinking ON recommended by Google for tool accuracy
- Use `--reasoning-budget 128` to cap thinking (unbounded = 700+ token debates)
- `--jinja` required
- temp 1.0, top_p 0.95, top_k 64
- Leaked `<|tool_call>` tokens stripped by regex in bot.rs

### Tool Loop Behavior

- **Main LLM tool loop** (`bot.rs`): up to `MAX_TOOL_ROUNDS` (8) rounds. On the
  last round, or after a loop trip we don't recover from, tool defs are stripped to
  force a text reply.
- **Course-correct instead of kill** (`MAX_LOOP_NUDGES` = 2): when the loop detector
  (or the cross-round duplicate guard) trips but rounds + nudge budget remain, the
  loop does NOT terminate — it injects a "change tack" message, keeps the tools, and
  lets the model spend the remaining rounds recovering. Only a repeated trip (or the
  round cap) forces the terminal text reply.
- **Empty/garbage reply retry** (`MAX_REPLY_RETRIES` = 4): an empty / JSON-blob /
  residue final reply is re-asked tool-free up to 4× before falling back to the canned
  "garbled" line — which is now effectively a last resort.
- **L2 completion verification** (`agent.rs`, `MAX_VERIFY_REVISES` = 2): before the
  sub-agent declares a *state-changing* task done, a fast-tier checker confirms the
  outcome actually happened; on a gap it re-asks with the missing piece (auto-revise),
  bounded and fail-open. The generalized analogue of Huginn's G1 repro gate. The gate
  fires only when a tool **mutated** state — `file_write`/`workspace_edit`/`code_run`/
  `code_task` always, and `shell` only when its command actually writes/installs/
  restarts/deletes (`shell_command_mutates`); a pure read (`journalctl`/`cat`/`nmap`/
  `ls`) skips L2, so "show me X" tasks no longer loop against the same-tool guard. See
  `docs/references/loop-engineering.md`.
- **Sub-agent tool loop**: `MAX_TOTAL_ROUNDS` (25) hard cap, `MAX_FAILED_ROUNDS` (3)
  failure cap, plus same-tool / identity-class loop-guard nudges.
- **Deterministic tool routing** (`agent.rs`): a clear deep-research ask routes
  straight to `research`; a "restart yourself / the Muninn service" ask routes straight
  to `self_restart` (safe detached bounce + loop-guard) — the reliable backstop to soft
  prompt rules Qwen ignores. Both fall through to the normal loop on miss/error.
- Leaked Gemma tool call syntax stripped from replies via regex.

## Home Assistant Integration

Two tools connect to HA at `ha_url` with `ha_token` (long-lived access token):

- **weather** — `GET /api/states/weather.home_forecast` + `POST /api/services/weather/get_forecasts?return_response`. Environment Canada data.
- **home_query** — `POST /api/conversation/process`. Read-only side of the legacy `home` tool: state questions ("is the basement light on?"). Soft regex guard rejects obvious action verbs at entry.
- **home_action** — `POST /api/conversation/process`. Write side: state-changing commands ("turn off the basement lights"). Same backend; the split exists so M1d's role-based ToolRegistry filter can gate writes without losing reads.

HA conversation API handles entity resolution — Muninn doesn't need to know entity IDs. Both tools are gated by `ha_allowed_users` in `tools::agent` (HA_RESTRICTED_TOOLS).

## Music Tool

`music` (`tools/music.rs`) gives full Music Assistant control through the same HA REST API.
One tool, an `action` enum (`play`/`pause`/`resume`/`stop`/`next`/`previous`/`volume`/`shuffle`/
`favorite`/`dislike`/`transfer`/`join`/`unjoin`/`status`). **Full reference: [docs/MUSIC.md](docs/MUSIC.md).**

Key points for working on it:

- **Play modes** (`mode` param, or inferred from phrasing): `favorites` (default surprise =
  favorites+random), `discover` (random library **minus** favorites), `radio`
  (`play_media radio_mode=true` similar-tracks station), `genre` (playlist search). Anything else
  is a specific `play_media media_id=<query>`.
- **Genre = playlist search**, because the YT-Music-backed library has no genre/year track
  metadata. `search media_type=[playlist]` → top hit; fallback to a radio station on no match.
- **Room targeting**: `[tools.music_rooms]` config map → HA area (`/api/template` +
  `area_name`) → device registry (voice `ctx.room`) → fuzzy name. `norm()` is separator-insensitive.
- **Gotchas baked in**: grouped-pause cascade (fixed via `detach_if_grouped` poll), resume-vs-restart
  on paused players, whole-word "radio"/"station" matching, and slow-device backgrounding
  (`play_media_nonblocking` races a 1.5 s deadline so the turn never hangs on a cold cast device).
- **Taste split**: likes → MA favorite button; dislikes → personal-scoped Muninn memory (MA has no
  dislike concept), filtered out of future favorites/discover queues.
- **Config**: `music_assistant_config_entry_id` (enables search/library/genre) +
  `music_default_player` + `[tools.music_rooms]`. Role-gated for admin/adult/child; **not** in
  `HA_RESTRICTED_TOOLS`.

## Email Tool

`email` (`tools/email.rs`) gives IMAP read/search/flags + SMTP send over one or
more mailboxes. One tool, an `action` enum:
`accounts`/`list`/`read`/`search`/`send`/`reply`/`mark_read`/`mark_unread`/
`archive`/`delete`/`folders`/`extract_events`.

- **Stack**: `imap` 2.4 (Session over `native_tls::TlsStream`) for read/search/
  flags/move; `mail-parser` 0.11 to decode MIME headers + bodies; `lettre` 0.11
  (`SmtpTransport`) to send. Both `imap` and `lettre` are **blocking**, so every
  action runs inside `tokio::task::spawn_blocking`; connections are opened
  per-action and closed (no pool — an assistant touches mail rarely).
- **Multi-account**: each `[[tools.email.accounts]]` block is one mailbox. A call
  may name `account` (by id or name); otherwise the `default = true` account
  wins, else the first enabled one. `accounts` action lists them.
- **Config** (`[tools.email]`): master `enabled` toggle gates registration
  (absent/false → tool not registered, like `shell`). Per-account `enabled`
  (default true). Defaults suit Mailcow/coabai: IMAP 993 `ssl`, SMTP 587
  `starttls`; `smtp_host` defaults to `imap_host`, `from_address` to `user`.
  Credentials live in `muninn.toml.local`. Default mailbox: `muninn@example.com`.
- **Sending**: builds correct threading headers on `reply` (In-Reply-To +
  References, optional reply-all reconstructed from To/Cc minus self), appends a
  Sent copy over IMAP **best-effort** (delivery already succeeded, so an append
  failure only warns). `read` uses `BODY.PEEK[]` (non-destructive — pair with
  `mark_read`).
- **Security**: account hosts come from trusted config, not the LLM (the
  `account` arg only *selects* a configured row), so there's no SSRF surface
  here. **Admin-only** at `tools::agent::role_allows` (`adult` denied alongside
  `shell`/`code_run`); not in `HA_RESTRICTED_TOOLS`.
- **`extract_events` (appointment mining, CONFIRM-FIRST)**: scans mail for
  appointments and returns proposals — it **never writes the calendar itself**.
  One `uid` (in `folder`), or no `uid` → the recent INBOX (`unread_only` to scan
  just unread; `limit` default 10, max 50). Two stages because IMAP is blocking
  and the LLM call is async: `fetch_for_extraction` pulls bodies in
  `spawn_blocking` (cap `EXTRACT_BODY_LIMIT` 6k/email), then a per-email
  `chat_with_system` pass (date-grounded to Eastern, treats the mail as
  UNTRUSTED) yields `[{title, when, all_day, location, notes, confidence}]` via
  `parse_proposals` (tolerates fences/prose/`[]`). A per-email LLM failure is
  logged and skipped. The agent presents the numbered list and, only after the
  user approves, calls the `calendar` tool `add` per pick. **Dedup (v28, Phase
  2):** each scanned message is recorded in `email_calendar_extractions` (keyed
  by Message-ID, synth-hash fallback) once its LLM pass succeeds, so a re-scan
  skips already-processed mail — no re-proposing, no wasted LLM pass — even the
  no-event newsletters. `rescan`=true re-checks everything; an LLM/parse failure
  isn't recorded so it retries next scan. Both Phases of the email→calendar work
  are shipped. Prompt adapted from the Odysseus `need_cal` poller.
- Behavioral reference: PewDiePie's Odysseus (`github.com/pewdiepie-archdaemon/odysseus`, MIT) —
  threading, Sent append, multi-account resolution, `email_pollers.py` need_cal.

## Calendar Tool

`calendar` (`tools/calendar.rs`) handles appointments and **timed reminders** —
the use case is "remember I have an appointment on `<date/time>`" → store it →
remind in time. A CalDAV server-side VALARM can't make Muninn message you, so reminders
fire through a dedicated worker.

- **Actions**: `add` (`title` + NL `when`; optional `location`/`notes`/
  `duration_minutes`/`reminders`), `list`, `remove` (by event #id).
- **Storage**: local SQLite is the **source of truth** (`calendar_events` +
  `calendar_reminders`, schema v25). Best-effort **CalDAV push** to SOGo
  (`caldav_url`, default `…/Calendar/personal/`) so events show in phone/Element
  — a push failure only warns; the local event + reminders still work. `read`
  via `BODY.PEEK` n/a here; CalDAV is plain reqwest PUT/DELETE of a hand-built
  VEVENT (no CalDAV crate).
- **NL datetime**: `nl_to_datetime` asks the LLM (same `chat_with_system` path as
  `schedule`'s NL→cron) for `{"start":"YYYY-MM-DDTHH:MM","all_day":bool}` in
  local wall-clock, then converts via `chrono_tz::America::Toronto` → UTC.
- **Reminders**: default leads **1 day + 1 hour before** (`[tools.calendar]
  default_reminders`, per-event overridable via the `reminders` arg). Leads that
  resolve to the past are skipped. The **reminder worker**
  (`spawn_calendar_reminder_worker`, 60s tick) polls due unfired reminders,
  posts to the event's originating room+thread via `transport.send_notice`
  (same path as `scheduler.rs`), and marks fired only on successful delivery
  (so a transient failure retries next tick).
- **Shared calendar, per-event ownership** (v26): one calendar serves all users.
  Every event stores `created_by` (the sender) and `visibility` (`public` |
  `private`). `list` is visibility-aware — `list_upcoming_calendar_events(now,
  viewer, limit)` returns public events plus the viewer's own private ones; the
  UI shows "added by <user>" and 🔒 on private. `add` takes a `visibility` arg
  (default public). Private reminders are naturally private since they deliver
  to the conversation where the event was created.
- **Recurring events** (v27): the LLM emits an iCal RRULE alongside the start;
  `expand_occurrences` evaluates it via the `rrule` crate anchored in
  `America/Toronto` (wall-clock survives DST). Can't pre-create an infinite
  series, so reminders are **rolled**: each worker tick `materialize_recurring`
  tops up per-occurrence reminders within a 60-day horizon, deduped by
  `(occurrence_utc, label)` against `calendar_reminders`. `start_utc` is the
  immutable series anchor; `list` computes the *next* occurrence for display
  (recurring events appear even when the anchor is in the past). `remove`
  cancels the whole series. `reminder_leads` is stored on the event so the
  roller recreates reminders without re-deriving config.
- **Config** `[tools.calendar]`: `enabled` master toggle gates BOTH the tool and
  the worker; multi-account via `[[tools.calendar.accounts]]` (CalDAV
  `caldav_url`/`user`/`password`). Default calendar: muninn@example.com SOGo.
- **Security**: account hosts come from trusted config, not the LLM (no SSRF
  surface). **Admin-only** at `role_allows` (adult denied with shell/code_run/
  email). For any LAN CalDAV later, heed the private-IP SSRF gate
  (memory `reference_caldav_ssrf_private_ip_gate`).

## Contacts Tool

`contacts` (`tools/contacts.rs`) is CardDAV name→email/phone lookup over the SOGo
Personal Address Book, so "email César" / "what's María's number?" resolve an
address instead of you typing one.

- **Actions**: `search` (`query` matches name/email/org — the resolution path),
  `list` (all), `add` (`name` + at least one of `email`/`phone`).
- **CardDAV, hand-rolled**: one `addressbook-query` REPORT pulls every card's
  vCard inline (`reqwest`, `basic_auth`, custom `REPORT` method); then a tiny
  vCard parser keys off `BEGIN:VCARD…END:VCARD` (after XML-unescaping the whole
  body — robust to namespace-prefix variation), unfolds folded lines, and reads
  FN/EMAIL/TEL/ORG (structured `N` as the name fallback, `mailto:` stripped). No
  CardDAV/vCard crate — same hand-built approach as the calendar's CalDAV. `add`
  PUTs a vCard 3.0 to `{collection}/{uid}.vcf` (uid = `muninn-{rand u128:x}`).
- **Resolution flow**: the agent calls `contacts` `search` to get the address,
  then `email` `send` — no code coupling between the tools (rule #4 + the agent
  tool description tell the LLM contacts is a first-class tool, not curl).
- **Config** `[tools.contacts]`: `enabled` + `carddav_url` + `user` + `password`
  (single collection; reuses the coabai mailbox creds). Filtering is
  client-side (a personal address book is small → one round-trip beats
  server-side filters).
- **Security**: the CardDAV host comes from trusted config, not the LLM (no SSRF
  surface). **Admin-only** at `role_allows` (adult denied with email/calendar).
  For a LAN CardDAV server, heed the private-IP SSRF gate
  (`reference_caldav_ssrf_private_ip_gate`).

## YouTube Tool

`youtube` (`tools/youtube.rs`) summarizes a video from its transcript.

- **Pipeline**: shells out to `yt-dlp` (configurable `binary`, invoked by **argv**
  — the URL is never a shell string) with `--write-auto-subs --sub-langs
  en,en-orig,en-US,en-GB --sub-format vtt` into a per-call temp dir, plus
  `--print` for title/uploader/duration/views. `vtt_to_text` strips the WEBVTT
  header, cue ids/timings, and inline tags, and collapses the rolling-duplicate
  lines auto-captions emit; the transcript (clamped 24k chars) is summarized via
  `chat_with_system` (TL;DR + key points + notable moments).
- **Guards**: the URL is host-validated to YouTube (`validate_youtube_url`) so
  yt-dlp can't become an open fetch-anything vector; 90s subprocess budget;
  graceful errors for not-found / no-captions / timeout.
- **Caption langs**: a BOUNDED list, NOT a wildcard — `en.*` matched every
  "English from X" auto-caption track and YouTube 429'd, so it's pinned to
  `en,en-orig,en-US,en-GB`.
- **Dependency**: needs `yt-dlp` on the host (installed at `/usr/local/bin/yt-dlp`
  on .29). **admin/adult** at `role_allows` (auto-allowed — not in the adult deny
  list).
- **Config** `[tools.youtube]`: `enabled`, `binary`, `default_lang`.

## Research Tool

`research` (`tools/research.rs`) is a deep-research tool that runs its **own**
bounded loop (not the generic sub-agent) and returns a cited markdown brief.

- **Loop**: (0) **grounded planning** (`ground_planner`, default on) — one
  preliminary SearXNG search on the raw question feeds its top snippets into the
  decompose prompt so sub-questions target what's actually findable (the
  preliminary hits are reused as candidate sources, no wasted search); (1) an
  LLM decomposes the question into sub-questions (`max_subquestions`); (2) each
  is searched on **SearXNG** (reuses `[tools] searxng_url`); (3) the top
  `results_per_search` unique URLs are fetched concurrently
  (`futures_util::join_all`), reduced to text (`html_to_text` drops
  script/style/head, strips tags, collapses whitespace) up to
  `MAX_RAW_PAGE_CHARS` (80k); (4) **context compression** (`compress`, default
  on) — each page is chunked (1000/100), every chunk embedded via the `[memory]`
  Ollama embedder, and only the chunks most similar (cosine ≥
  `similarity_threshold`, default 0.35) to the surfacing query are kept within
  `max_page_chars`, so synthesis sees the *relevant* slice of a page, not its
  first N chars; (5) **iterative deepening** (`deepen_rounds`, default 1) — the
  LLM reflects on the gathered sources, names what's still unanswered/thin, and
  runs that many targeted follow-up search rounds (fails closed: any LLM/parse
  error or an empty array stops deepening); (6) a synthesis LLM pass writes a
  cited report. A deterministic `## Sources` list is appended so `[n]` citations
  always resolve. The synthesis prompt asks for an **in-depth, multi-section
  report** (not a terse brief), and the call runs at `synthesis_max_tokens`
  (default 6000) so a long report isn't clipped by the per-turn `[llm]
  max_tokens`.
- **Compression mechanics** (ports GPT-Researcher's `EmbeddingsFilter`): chunk
  embeds run bounded-concurrent (`EMBED_CONCURRENCY` 6) per page; pages are
  compressed sequentially so Ollama isn't swamped by pages × chunks. **Fails
  open** — no `[memory] ollama_url`, a small page (≤ 1.5× budget), an embed
  error, or nothing clearing the floor all fall back to head-truncation (the
  source is never dropped). On a fetch miss the search snippet is used.
- **Bounds**: `MAX_TOTAL_SOURCES` (10, or `MAX_TOTAL_SOURCES_DEEP` 14 when
  deepening is on) and `MAX_SYNTH_CHARS` (40k notes) cap wall-clock + synthesis
  input regardless of how the planner/deepening expand the topic. Round 0 stops
  at the base 10 so a follow-up round has headroom. Per-page budget
  `max_page_chars` defaults 6k. 8s per-page fetch budget; `MAX_CHUNKS_PER_PAGE`
  (60) caps embeds per page.
- **SSRF guard**: `is_fetchable_url` allows only public http(s) — loopback,
  private (10/172.16-31/192.168), link-local, `.local`/`.internal`, and
  userinfo-smuggled private hosts are rejected, so a poisoned search result
  can't pivot the fetcher into the LAN.
- **Slow → background**: it's many fetches + 2 LLM passes; meant to run under
  `!bg` (the message-level background dispatch). In `DIRECT_RETURN_TOOLS` so the
  finished brief isn't re-summarized by the sub-agent.
- **Config** `[tools.research]`: `enabled`, `max_subquestions`,
  `results_per_search`, `max_page_chars`, `fetch_pages`, `compress`,
  `similarity_threshold`, `ground_planner`, `deepen_rounds`,
  `synthesis_max_tokens`. Compression reuses the `[memory]` Ollama embedder.
  **admin/adult.**
- **Deterministic routing** (`tools/agent.rs`): the soft RESEARCH-vs-SEARCH rule
  #4 isn't enough — Qwen on Odin ignores it and hand-rolls dozens of
  `web_search` + `fetch_markdown` calls, bypassing this tool entirely. So
  `run_agent` has a backstop: if the delegated task matches `RESEARCH_INTENT_RE`
  (research / investigate / deep-dive / in-depth / comprehensive report) AND
  `research` is registered + permitted for the caller, the sub-agent invokes
  `research` **directly** with the task as the `question` and returns its output
  (research is a `DIRECT_RETURN_TOOLS` member). On a research error it falls
  through to the normal agent loop. Quick lookups (no research verb) still flow
  through `web_search`.

## Native TTS Router

`tts::TtsRouter` (`src/tts.rs`) speaks directly through Home Assistant's `tts.speak`
service, replacing the standalone Python voice-server (`:7799`). It is a **direct
code path** — the `speak` tool and the voice-transport reply path call it without
going through the LLM tool loop — so audio works even when the brain is busy or the
model backend is down. Faithful port of `voice-server.py::speak_ha`:

- **Speaker resolution** — `media_player.`/`notify.` passthrough → `[tools.tts.speakers]`
  overrides → `[tools.music_rooms]` (the verified room map, so `gym = media_player.pixel_6a`)
  → baked-in legacy aliases. The music-rooms precedence is what fixed the long-standing
  "gym TTS played in the server room" bug; there is now **one** room→player map.
- **Voice → engine dispatch** — `voice_shortcuts` expand short names to Kokoro ids;
  voices in `omnivoice_voices` route to the OmniVoice entity, everything else to Kokoro.
- **Phone targets** — `notify.*` speakers go via the companion-app TTS notify channel.
- **Text** — `strip_noise` (emoji + inline markdown) + `fix_pronunciation` (IPA overrides,
  voice-aware for `em_*`/`ef_*` Spanish voices).

Config: `[tools.tts]` (`TtsConfig`) — `kokoro_entity`, `omnivoice_entity`, `default_voice`,
plus optional `omnivoice_voices` / `voice_shortcuts` / `speakers` overrides (engine/voice maps
default in code). Absent `[tools.tts]` → router disabled → both call sites fall back to the
voice-server. See memory `handout_voice_server_decommission`.

## Session Persistence

- **Session file:** `data/session.json` — stores `device_id` + `access_token`
- **Crypto store:** `data/matrix-store/` — SQLite with room keys, device info
- On startup: tries `restore_session()` from saved tokens. If it fails, clears store and does fresh login.

## E2EE Cross-Signing

Two-step UIA dance in `setup_e2ee()`:
1. Call `bootstrap_cross_signing(None)` — fails with UIA challenge, returns session token
2. Call again with `AuthData::Password` containing the session token + user password

## Adding a New Transport

1. Create `src/transport/yourname.rs` implementing the `Transport` trait
2. Add `pub mod yourname;` to `transport/mod.rs`
3. Add config section to `config.rs`
4. Wire it up in `main.rs`

## Commands

All in `bot.rs::handle_command()`. Pure string dispatch.

| Command | Action |
|---------|--------|
| `!ping` | Health check |
| `!help` | List commands |
| `!clear` | Reset conversation context (preserves raw log + memories; also seals the replay session) |
| `!status` | Uptime, memory stats, link count, embedding coverage, token counts |
| `!memories` | Show stored memories with IDs, strength % |
| `!forget <query>` | Delete memories matching FTS5 query |
| `!consolidate` | Manually trigger episodic summaries + fact merging |
| `!decay` | Show memories at risk of fading (strength < 30%) |
| `!graveyard` | Show recently archived memories |
| `!links <id>` | Show memory graph connections for a memory |
| `!embed` | Backfill embeddings for unembedded memories |
| `!topics` / `!topic <id>` / `!archive <id>` / `!retag <id> <label>` | Topic list / detail / archive / rename |
| `!skills` / `!skill <id>` / `!forget-skill <id>` | Skill list / detail / archive |
| `!curate-skills` / `!archived-skills` | Run skill curator now / show recently archived skills |
| `!failures` | Failure-learning review: outcome/round-limit/tool-failure/corrected analysis of recent sub-agent runs (the mirror of `!skills`; `run_outcomes` ledger, v30) |
| `!review-failures` | Distil recurring failures into "constraint" memories that surface back via retrieval — closes the failure-learning loop (opt-in auto via `failure_review_enabled`, ~once/24h) |
| `!profile [user]` / `!regenerate-profile [user]` | Show / force-regenerate per-user dialectic profile |
| `!schedules` / `!schedule <id>` | List scheduled tasks / show one |
| `!pause-schedule <id>` / `!resume-schedule <id>` / `!delete-schedule <id>` | Pause / resume / archive a schedule |
| `!bg-list` / `!bg-cancel <id>` | List / cancel backgrounded tasks (prefix a message with `!bg <text>` to force-background) |

## Config Precedence

1. `MUNINN_CONFIG` env var → path to config file
2. Falls back to `muninn.toml` in working directory
3. `muninn.toml.local` is gitignored — used for real credentials
4. Systemd service sets `MUNINN_CONFIG=muninn.toml.local`

## Deploy

```bash
./deploy.sh   # builds release + restarts systemd service
```

Or manually: `cargo build --release && systemctl --user restart coabai-muninn`

## Safety

- `data/` is gitignored — contains credentials, crypto material, and memory database
- `muninn.toml.local` is gitignored — contains Matrix password and HA token
- Never commit these files
