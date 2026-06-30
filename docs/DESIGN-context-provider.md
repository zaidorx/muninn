# DESIGN — User Context Provider

Status: **v0 SHIPPED** (deployed .29 2026-06-08) · for iteration · Owner: Oz + Kai

> **v0 live:** `src/context/mod.rs` — `ContextProvider` held by `BotCore`; `Dim`
> {Time, Surface, Location, Presence}; HA-backed location/presence (TTL-cached),
> rules-first derivation; `!context [user_id]` owner-only debug command; per-user
> `device_tracker` on `[[users]]` (e.g. alice/bob → `person.*`). Decisions
> §7 all implemented as written. Next: v1 (Room via Bermuda, Schedule, Weather,
> NowPlaying), then the `suggest` router (§9).

## 1. Why

Vague, situation-dependent intents — *"surprise me," "I'm bored," "what should I
do," "recommend something"* — can't be answered from the words alone. They mean
*"you know more about my situation than I just said; use it."* Today Muninn has
no unified answer to **"what's true about this person, right now?"** — the
signals exist (HA location, Bermuda room presence, calendar, weather, the
surface a message arrived on, memory prefs) but are scattered.

The **Context Provider** is the sensor-fusion spine that unifies them. Build it
once; many features become thin consumers:

- **suggest / surprise** router (the first consumer — see §9)
- proactive nudges ("you're free tonight and it's date night…")
- the DJ (pick vibe by who's in the room)
- geofenced reminders ("remind me when I get home")
- the morning brief
- any future tool that should behave differently at home vs away, alone vs with
  family, morning vs midnight.

> The reusable win is **not** the surprise feature — it's the Provider.

## 2. What it is

A **held service** (peer of `UserRegistry` / `DeviceRegistry`), owned by
`BotCore`, consumed by tools + workers (and optionally surfaced to the main LLM
as a compact line). It answers, per user, on demand:

```rust
// src/context/mod.rs
let bundle = ctx_provider
    .snapshot(user_id, &[Dim::Location, Dim::Time, Dim::Presence], surface)
    .await;
// bundle: ContextBundle — every field Option<_>, best-effort, never errors hard.
```

Consumers **declare the dimensions they need**, so nobody pays to compute the
whole world per turn.

## 3. Architecture — three separate layers

1. **Collection** — each signal behind a `ContextSource` trait: `async fetch()`
   + its own TTL + fail-open fallback. Pluggable like tools. **No LLM here —
   deterministic.**
2. **Caching** — in-memory store keyed by `(user_id, dim)` with timestamps;
   cold dims fetched in parallel. RAM-only, lost on restart by design (this is
   "now," not history).
3. **Derivation** — raw → semantic facts. *Rules first; LLM only for genuinely
   ambiguous fusion.* This is where the value concentrates; keep it isolated and
   debuggable.

```
consumer --snapshot(dims)--> [cache] --miss--> [sources (parallel, TTL)] 
                                  |
                                  v
                            [derivation] --> ContextBundle (raw + semantic)
```

## 4. The contract (code against this first)

```rust
pub enum Dim { Time, Surface, Location, Room, Presence, Schedule, Weather, NowPlaying, Prefs }

pub struct ContextBundle {
    pub user_id: String,
    pub as_of: DateTime<Tz>,            // Eastern
    pub time: Option<TimeCtx>,          // part_of_day, meal_window, day_type, quiet_hours
    pub surface: Option<SurfaceCtx>,    // kind (voice_room/remote_text/web), room?, has_screen, has_speaker
    pub location: Option<LocationCtx>,  // zone (home/away/work/gym...), gps?, named_place?
    pub room: Option<String>,           // when home: which room (Bermuda/voice/HA presence)
    pub presence: Option<PresenceCtx>,  // who_home: Vec<user_id>, who_in_room: Vec<user_id>
    pub schedule: Option<ScheduleCtx>,  // busy_now, next_event, evening_free
    pub weather: Option<WeatherCtx>,    // at the user's current location
    pub now_playing: Option<NowPlaying>,
    pub prefs: Option<PrefsCtx>,        // slow-moving, from memory/user_profiles
    pub semantic: Vec<String>,          // derived: "out, around lunch", "watching TV", "driving"
}
```

```rust
#[async_trait]
pub trait ContextSource {
    fn dim(&self) -> Dim;
    fn ttl(&self) -> Duration;
    async fn fetch(&self, user_id: &str) -> Option<DimValue>; // None = degrade, never panic
}
```

## 5. Dimensions, sources, freshness

| Dim | Raw source | TTL | New work |
|---|---|---|---|
| Time | clock + routine config | — | trivial |
| Surface | `channel_id` + device registry | — | reuse |
| Location | HA `device_tracker.*` + zones | 30–60 s | thin (mapping) |
| Room | **Bermuda** (room-level BLE) + voice device + HA presence | 10–30 s | reuse Bermuda |
| Presence | HA presence + pyannote | 30 s | partial |
| Schedule | `calendar` tool | 5 min | reuse |
| Weather | `weather` tool (at location) | 10 min | reuse |
| NowPlaying | MA + HA | 10 s | reuse |
| Prefs | memory / `user_profiles` | slow | reuse |

## 6. The genuinely new pieces

- **`user_id → sources` mapping** — extend `[[users]]` with `device_tracker` and
  `ble_id` (Bermuda) so the identity spine knows whose phone/tag is whose.
- The **provider module** (collection + cache + derivation + `snapshot`).
- A **meal/routine model** — a few config windows per user; later, learned.
- **Observability** — `!context [user]` debug dump + optional snapshot logging,
  so "why did it suggest that?" is always answerable.

## 7. Decisions (provisional — Kai's recommended defaults, override freely)

1. **Delivery: snapshot-on-demand + per-dim TTL cache.** *Chosen.* Matches
   Muninn's request-driven, fail-open ethos. Add an event-fed live cache later
   *only* when a proactive worker needs to poll context cheaply.
2. **Mapping home: extend the `[[users]]` registry** (not a separate `[context]`
   block). *Chosen.* Location/presence are identity facets; keep one spine.
3. **Derivation: rules-first, LLM-as-fallback.** *Chosen.* Deterministic,
   debuggable, fast; reserve the LLM for genuinely ambiguous fusion only.

## 8. Build order

- **v0 (cheap, big unlock):** Time + Surface + Location(home/away) +
  Presence(who's home). Enough to make "surprise me" act-at-home /
  propose-when-away.
- **v1:** Room (Bermuda) + Schedule + Weather-at-location + NowPlaying.
- **v2:** the derivation/semantic layer + accept/dismiss feedback into memory.

## 9. First consumer — the `suggest` / surprise router (separate design)

Resolves vague intents against the bundle, then **acts vs. proposes** by
commitment + reversibility:

- low-commitment, in-the-moment, reversible (music in the room you're in) → act.
- costs money/time or moves you (restaurant, purchase, leaving home) → propose
  with a one-tap follow-up; never auto-execute. (This is also what makes
  "surprise me" while away safe — it can't blast a speaker at home.)

Context → surprise sketch:

| Where | When/who | Surprise |
|---|---|---|
| home, in a room (voice) | evening | discover music *in that room* — act |
| home | free evening | movie via `media_request`, or Immich `photos` memories |
| home | morning | day-brief: weather + agenda + a headline |
| away | meal window | nearby restaurant — propose (needs a **Places** source) |
| away | commuting | podcast/playlist to phone |
| any | kids present | family-safe variant |

The one external dependency for the away/meal branch is a **Places source**
(Google Places / OSM Overpass / `web_search`+`fetch`) — TBD, out of scope for
the Provider itself.

## 10. Privacy / safety

Per-user scoped; one person's location/presence must not leak to another via the
LLM (the role/identity system already gates this). Respect quiet-hours and
who's-home before any proactive surface.

## 11. Open questions

- Compact context line injected into the main LLM prompt for *some* turns, or
  context only via explicit tool/service calls? (Cost vs. ambient awareness.)
- Meal windows: per-user fixed config, or learned from routine over time?
- Bermuda room confidence: how stale/uncertain before we fall back to the voice
  device's room?
