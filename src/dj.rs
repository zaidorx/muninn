//! Radio-host ("DJ") mode.
//!
//! While enabled for a player, a background worker watches for song changes and,
//! a few seconds into each new track, speaks a short on-air intro **over** the
//! music — ducked, via the `TtsRouter` announce path (so the music dips under
//! the voice and recovers, no mute/jump). The announcer **persona** is chosen by
//! the song's detected language; the patter **vibe** rotates each song so it
//! never sounds the same twice. Personas + vibes live in an editable markdown
//! file (`[tools.dj] md_file`) so they can be retuned without a rebuild; if the
//! file is missing/unparseable, baked-in defaults are used.
//!
//! v1 scope: intro only (no outro/back-announce), every song, polling-based
//! track detection. State is in-memory and per-player.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use serde_json::Value;
use tokio::sync::Mutex;
use tokio::task::JoinHandle;
use tracing::{debug, info, warn};

use crate::config::DjConfig;
use crate::llm::LlmClient;
use crate::tts::TtsRouter;

const DEFAULT_POLL_SECS: u64 = 3;
const DEFAULT_ANNOUNCE_AFTER_SECS: f64 = 5.0;
const DEFAULT_MD_FILE: &str = "dj.md";
/// Auto-expire a forgotten DJ session after this much continuous non-playback.
const DEFAULT_IDLE_TIMEOUT_SECS: u64 = 1800;
/// Bound the grounding search so a slow Tor-proxied SearXNG can't hold the intro
/// hostage; on timeout we fall back to a fact-free intro. It runs concurrently
/// with the announce pre-roll, so this is the worst-case extra wait, not typical.
const SEARCH_TIMEOUT_SECS: u64 = 6;

/// One active DJ session, keyed by the player's `media_player` entity id.
#[derive(Default, Clone)]
struct DjSession {
    /// Last track we acted on (`media_content_id`) — dedupe one intro per song.
    last_track: Option<String>,
    /// Round-robin cursor into the vibes list.
    vibe_idx: usize,
    /// Consecutive polls observing the player NOT playing. Drives idle auto-expiry
    /// so a session the user forgot to stop doesn't poll HA forever. Reset to 0 on
    /// any playing poll.
    idle_polls: u64,
}

/// Shared radio-host state. Cloned into both the `music` tool (to toggle on/off)
/// and the DJ worker (to act on active sessions). The SET of enabled players is
/// persisted to `path` (a small JSON list) so DJ mode survives restarts; the
/// per-session runtime fields (`last_track`, `vibe_idx`, `idle_polls`) are NOT
/// persisted — a restored session starts fresh, so the song playing at startup
/// gets a clean intro.
pub struct DjState {
    sessions: Mutex<HashMap<String, DjSession>>,
    /// Where to persist the active-player set. `None` → in-memory only (tests).
    path: Option<PathBuf>,
}

impl DjState {
    /// In-memory only — no persistence (tests / TUI).
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            sessions: Mutex::new(HashMap::new()),
            path: None,
        })
    }

    /// Restore any persisted active players from `path` and persist future
    /// enable/disable there, so DJ mode survives a restart/redeploy.
    pub fn load(path: PathBuf) -> Arc<Self> {
        let mut sessions = HashMap::new();
        if let Ok(text) = std::fs::read_to_string(&path) {
            match serde_json::from_str::<Vec<String>>(&text) {
                Ok(players) => {
                    for p in players {
                        sessions.insert(p, DjSession::default());
                    }
                }
                Err(e) => warn!("[dj] ignoring unparseable state file {}: {e}", path.display()),
            }
        }
        if !sessions.is_empty() {
            info!(
                "[dj] restored {} active radio-host session(s) from {}",
                sessions.len(),
                path.display()
            );
        }
        Arc::new(Self {
            sessions: Mutex::new(sessions),
            path: Some(path),
        })
    }

    /// Write the current active-player set to disk (best-effort; a failure only
    /// warns). Caller holds the sessions lock and passes the guard's map.
    fn persist(&self, sessions: &HashMap<String, DjSession>) {
        let Some(path) = &self.path else { return };
        let players: Vec<&String> = sessions.keys().collect();
        match serde_json::to_string(&players) {
            Ok(json) => {
                if let Err(e) = std::fs::write(path, json) {
                    warn!("[dj] failed to persist state to {}: {e}", path.display());
                }
            }
            Err(e) => warn!("[dj] failed to serialize state: {e}"),
        }
    }

    /// Turn radio-host mode on for a player (idempotent).
    pub async fn enable(&self, player: &str) {
        let mut map = self.sessions.lock().await;
        map.entry(player.to_string()).or_default();
        self.persist(&map);
    }

    /// Turn it off. Returns true if it had been on.
    pub async fn disable(&self, player: &str) -> bool {
        let mut map = self.sessions.lock().await;
        let existed = map.remove(player).is_some();
        if existed {
            self.persist(&map);
        }
        existed
    }

    async fn active_players(&self) -> Vec<String> {
        self.sessions.lock().await.keys().cloned().collect()
    }

    /// Whether radio-host mode is currently on for a player (for status queries).
    pub async fn is_active(&self, player: &str) -> bool {
        self.sessions.lock().await.contains_key(player)
    }
}

// ─── Personas + vibes (markdown-driven, with baked-in fallback) ──────────────

#[derive(Clone)]
struct Persona {
    voice: String,
    character: String,
}

#[derive(Clone)]
struct Vibe {
    name: String,
    directive: String,
}

#[derive(Clone)]
struct DjScript {
    /// ISO-639-1 lang code → announcer persona. Must contain a "default".
    personas: HashMap<String, Persona>,
    vibes: Vec<Vibe>,
}

impl DjScript {
    fn persona_for(&self, lang: &str) -> &Persona {
        self.personas
            .get(lang)
            .or_else(|| self.personas.get("default"))
            .expect("DjScript always has a default persona")
    }
}

fn default_script() -> DjScript {
    let mut personas = HashMap::new();
    personas.insert(
        "es".to_string(),
        Persona {
            voice: "ef_dora".to_string(),
            character: "a warm, theatrical Cuban radio locutor — passionate and a little dramatic, who clearly loves the music".to_string(),
        },
    );
    personas.insert(
        "en".to_string(),
        Persona {
            voice: "heart".to_string(),
            character: "a smooth, easy late-night FM DJ who seems to know every record ever pressed".to_string(),
        },
    );
    personas.insert(
        "default".to_string(),
        Persona {
            voice: "heart".to_string(),
            character: "a friendly, knowledgeable radio host".to_string(),
        },
    );
    let vibes = vec![
        ("hype", "Kick it off with energy — get the listener excited for this track."),
        ("trivia", "Drop one genuine, interesting fact about the artist or the song."),
        ("nostalgic", "A poetic, wistful framing — evoke the era or the mood."),
        ("terse", "A quick station-ID style credit: just title and artist, smooth and clean."),
        ("story", "Share a one-line backstory or anecdote about the song or artist."),
    ]
    .into_iter()
    .map(|(n, d)| Vibe {
        name: n.to_string(),
        directive: d.to_string(),
    })
    .collect();
    DjScript { personas, vibes }
}

/// Parse the DJ markdown. Forgiving line-based parser; falls back to
/// `default_script()` on read error or if it yields no personas/vibes. The
/// baked-in defaults always backfill a "default" persona so `persona_for` is
/// total.
///
/// Expected shape:
/// ```text
/// ## Personas
/// ### es
/// voice: ef_dora
/// character: a warm Cuban locutor ...
/// ### en
/// voice: heart
/// character: a smooth FM DJ ...
///
/// ## Vibes
/// - hype: get the listener excited
/// - trivia: one fun fact
/// ```
fn load_script(path: &str) -> DjScript {
    let text = match std::fs::read_to_string(path) {
        Ok(t) => t,
        Err(_) => return default_script(),
    };
    let mut personas: HashMap<String, Persona> = HashMap::new();
    let mut vibes: Vec<Vibe> = Vec::new();
    let mut section = ""; // "personas" | "vibes"
    let mut cur_lang: Option<String> = None;
    let mut cur_voice: Option<String> = None;
    let mut cur_char: Option<String> = None;

    let flush_persona =
        |personas: &mut HashMap<String, Persona>,
         lang: &mut Option<String>,
         voice: &mut Option<String>,
         character: &mut Option<String>| {
            if let (Some(l), Some(c)) = (lang.clone(), character.clone()) {
                personas.insert(
                    l,
                    Persona {
                        voice: voice.clone().unwrap_or_else(|| "heart".to_string()),
                        character: c,
                    },
                );
            }
            *lang = None;
            *voice = None;
            *character = None;
        };

    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        let lower = line.to_lowercase();
        if let Some(h) = line.strip_prefix("## ") {
            flush_persona(&mut personas, &mut cur_lang, &mut cur_voice, &mut cur_char);
            let h = h.trim().to_lowercase();
            section = if h.starts_with("persona") {
                "personas"
            } else if h.starts_with("vibe") {
                "vibes"
            } else {
                ""
            };
            continue;
        }
        if section == "personas" {
            if let Some(lang) = line.strip_prefix("### ") {
                flush_persona(&mut personas, &mut cur_lang, &mut cur_voice, &mut cur_char);
                cur_lang = Some(lang.trim().to_lowercase());
            } else if lower.starts_with("voice:") {
                // splitn on the first ':' preserves the value's original case
                // and is byte-boundary safe (lowercasing can change byte length,
                // so a slice off the lowercased suffix could panic on UTF-8).
                cur_voice = line
                    .splitn(2, ':')
                    .nth(1)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string);
            } else if lower.starts_with("character:") {
                cur_char = line
                    .splitn(2, ':')
                    .nth(1)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string);
            }
        } else if section == "vibes" {
            // "- name: directive"  (or "* name: directive")
            let item = line
                .strip_prefix("- ")
                .or_else(|| line.strip_prefix("* "))
                .unwrap_or(line);
            if let Some((name, directive)) = item.split_once(':') {
                let name = name.trim();
                let directive = directive.trim();
                if !name.is_empty() && !directive.is_empty() {
                    vibes.push(Vibe {
                        name: name.to_string(),
                        directive: directive.to_string(),
                    });
                }
            }
        }
    }
    flush_persona(&mut personas, &mut cur_lang, &mut cur_voice, &mut cur_char);

    if personas.is_empty() || vibes.is_empty() {
        return default_script();
    }
    personas
        .entry("default".to_string())
        .or_insert_with(|| default_script().personas.remove("default").unwrap());
    DjScript { personas, vibes }
}

// ─── Player polling ──────────────────────────────────────────────────────────

struct PlayerSnapshot {
    state: String,
    track: Option<String>,
    title: String,
    artist: String,
    album: String,
    position: f64,
}

async fn get_player(
    client: &reqwest::Client,
    ha_url: &str,
    ha_token: &str,
    entity: &str,
) -> Option<PlayerSnapshot> {
    let v: Value = client
        .get(format!("{ha_url}/api/states/{entity}"))
        .header("Authorization", format!("Bearer {ha_token}"))
        .send()
        .await
        .ok()?
        .json()
        .await
        .ok()?;
    let a = v.get("attributes")?;
    let s = |k: &str| {
        a.get(k)
            .and_then(|x| x.as_str())
            .unwrap_or("")
            .to_string()
    };
    Some(PlayerSnapshot {
        state: v.get("state").and_then(|x| x.as_str()).unwrap_or("").to_string(),
        track: a
            .get("media_content_id")
            .and_then(|x| x.as_str())
            .map(|s| s.to_string()),
        title: s("media_title"),
        artist: s("media_artist"),
        album: s("media_album_name"),
        position: a.get("media_position").and_then(|x| x.as_f64()).unwrap_or(0.0),
    })
}

// ─── Language detection + patter ─────────────────────────────────────────────

fn lang_name(code: &str) -> &str {
    match code {
        "es" => "Spanish",
        "en" => "English",
        "fr" => "French",
        "pt" => "Portuguese",
        "it" => "Italian",
        "de" => "German",
        _ => "the song's language",
    }
}

/// Infer the language a song is sung in from artist+title (cached per artist).
async fn detect_language(
    llm: &LlmClient,
    cache: &Mutex<HashMap<String, String>>,
    artist: &str,
    title: &str,
    album: &str,
) -> String {
    let key = artist.trim().to_lowercase();
    if !key.is_empty() {
        if let Some(hit) = cache.lock().await.get(&key) {
            return hit.clone();
        }
    }
    let system = "You identify the language a song's lyrics are sung in, from its artist, title and album. \
Reply with ONLY a two-letter lowercase ISO 639-1 code (es, en, fr, pt, it, de, ...). \
No other text, no punctuation. If the track is instrumental or you are genuinely unsure, reply en.";
    let user = format!("Artist: {artist}\nTitle: {title}\nAlbum: {album}");
    let code = match llm.chat_with_system(system, &user).await {
        Ok(r) => {
            let c: String = r.trim().chars().take_while(|c| c.is_ascii_alphabetic()).collect();
            let c = c.to_lowercase();
            if c.len() == 2 {
                c
            } else {
                "en".to_string()
            }
        }
        Err(e) => {
            warn!("[dj] language detection failed: {e}");
            "en".to_string()
        }
    };
    if !key.is_empty() {
        cache.lock().await.insert(key, code.clone());
    }
    code
}

/// Factual grounding about the song/artist, so the DJ's patter can cite real
/// details instead of hallucinating from the model's training data. Tries
/// Wikipedia first (fast, reliable, no Tor, purpose-fit for music facts) and
/// falls back to SearXNG when configured (currently flaky — most engines are
/// blocked/slow — but it widens coverage once the instance is healthy). Returns
/// `None` when nothing usable comes back (empty metadata, network/parse error,
/// no match) so the caller degrades to a fact-free intro.
async fn fetch_song_context(
    client: &reqwest::Client,
    searxng_url: Option<&str>,
    artist: &str,
    title: &str,
) -> Option<String> {
    if artist.trim().is_empty() && title.trim().is_empty() {
        return None;
    }
    if let Some(ctx) = wikipedia_context(client, artist, title).await {
        return Some(ctx);
    }
    if let Some(url) = searxng_url {
        if let Some(ctx) = searxng_context(client, url, artist, title).await {
            return Some(ctx);
        }
    }
    None
}

/// Wikipedia grounding: search for the song (title + artist), then the artist
/// alone, returning the lead-section extract of the first match. One bounded
/// MediaWiki call per query; plain-text intro only.
async fn wikipedia_context(client: &reqwest::Client, artist: &str, title: &str) -> Option<String> {
    let song_q = format!("{} {}", title.trim(), artist.trim());
    for query in [song_q.trim(), artist.trim()] {
        if query.is_empty() {
            continue;
        }
        if let Some(extract) = wikipedia_extract(client, query).await {
            return Some(extract);
        }
    }
    None
}

async fn wikipedia_extract(client: &reqwest::Client, query: &str) -> Option<String> {
    #[derive(serde::Deserialize)]
    struct Resp {
        query: Option<QueryBlock>,
    }
    #[derive(serde::Deserialize)]
    struct QueryBlock {
        pages: HashMap<String, Page>,
    }
    #[derive(serde::Deserialize)]
    struct Page {
        extract: Option<String>,
    }
    // generator=search finds the best page; prop=extracts returns its lead
    // section as plain text. Wikipedia rejects empty/default User-Agents.
    let resp = client
        .get("https://en.wikipedia.org/w/api.php")
        .query(&[
            ("action", "query"),
            ("format", "json"),
            ("prop", "extracts"),
            ("exintro", "1"),
            ("explaintext", "1"),
            ("redirects", "1"),
            ("generator", "search"),
            ("gsrsearch", query),
            ("gsrlimit", "1"),
        ])
        .header("User-Agent", "coabai-muninn-dj/1.0 (radio-host grounding)")
        .send()
        .await
        .ok()?;
    let parsed: Resp = resp.json().await.ok()?;
    let extract = parsed.query?.pages.into_values().next()?.extract?;
    let extract = extract.trim();
    if extract.is_empty() {
        return None;
    }
    Some(extract.chars().take(600).collect())
}

/// SearXNG fallback — top result snippets. Reuses the same `[tools] searxng_url`
/// (Tor-proxied) as `web_search`/`research`.
async fn searxng_context(
    client: &reqwest::Client,
    searxng_url: &str,
    artist: &str,
    title: &str,
) -> Option<String> {
    #[derive(serde::Deserialize)]
    struct Resp {
        results: Vec<Hit>,
    }
    #[derive(serde::Deserialize)]
    struct Hit {
        content: Option<String>,
    }
    let query = format!("{artist} {title} song");
    let resp = client
        .get(format!("{}/search", searxng_url.trim_end_matches('/')))
        .query(&[("q", query.as_str()), ("format", "json"), ("language", "en")])
        .send()
        .await
        .ok()?;
    let parsed: Resp = resp.json().await.ok()?;
    let mut ctx = String::new();
    for hit in parsed.results.iter().take(4) {
        let Some(c) = hit
            .content
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            continue;
        };
        let snippet: String = c.chars().take(220).collect();
        ctx.push_str("- ");
        ctx.push_str(&snippet);
        ctx.push('\n');
    }
    let ctx = ctx.trim().to_string();
    (!ctx.is_empty()).then_some(ctx)
}

async fn generate_patter(
    llm: &LlmClient,
    persona: &Persona,
    vibe: &Vibe,
    lang: &str,
    title: &str,
    artist: &str,
    album: &str,
    context: Option<&str>,
) -> Option<String> {
    let album_part = if album.is_empty() || album == title {
        String::new()
    } else {
        format!(", from the album \"{album}\"")
    };
    // Grounding block — the anti-hallucination contract. With web context, the
    // model may state ONLY what's in front of it; without it, it must make no
    // factual claims at all. Either way it can't invent dates/anecdotes from
    // training data, which was the whole point of the search.
    let grounding = match context {
        Some(c) => format!(
            " VERIFIED FACTS (from a live web search) — these are the ONLY facts you may state; do \
not invent or embellish beyond them:\n{c}\nIf you use a detail, weave in just ONE and choose what a \
listener would actually find interesting — the song's story, meaning, origin, or a standout moment \
— NOT dry industry mechanics (how a chart is tallied, sales-tracking methodology, label or \
distribution details). If nothing here fits the style, simply frame the mood, the title, and the \
artist — never force a fact in."
        ),
        None => " You have NO verified facts about this track, so make NO biographical, historical, \
or chart claims — keep the line to the mood, the title, and the artist's name only."
            .to_string(),
    };
    let system = format!(
        "You are {character}, live on the air. A new song just started and you give its on-air \
intro. Speak IN {lang_name} — warm and natural, like you're talking to listeners, not reading off \
a label. Style for THIS intro: {directive} \
Write ONE flowing spoken line, ~25 words max: a single coherent thought that sounds good said out \
loud over the song's intro — no disconnected clauses or tacked-on poetic phrases, and end it \
cleanly. Plain text only: no markdown, no emojis, no quotation marks around the line, no stage \
directions, no \"[DJ]:\" prefixes. Now playing: \"{title}\" by {artist}{album_part}.{grounding}",
        character = persona.character,
        directive = vibe.directive,
        lang_name = lang_name(lang),
        title = title,
        artist = artist,
        album_part = album_part,
        grounding = grounding,
    );
    match llm.chat_with_system(&system, "Give the intro line now.").await {
        Ok(r) => {
            let line = r.trim().trim_matches('"').trim().to_string();
            if line.is_empty() {
                None
            } else {
                Some(line)
            }
        }
        Err(e) => {
            warn!("[dj] patter generation failed: {e}");
            None
        }
    }
}

// ─── Worker ──────────────────────────────────────────────────────────────────

/// Spawn the radio-host background worker. Polls each active player; on a new
/// song, schedules a ducked on-air intro a few seconds into the track.
pub fn spawn_dj_worker(
    state: Arc<DjState>,
    llm: Arc<LlmClient>,
    tts: Arc<TtsRouter>,
    ha_url: String,
    ha_token: String,
    searxng_url: Option<String>,
    config: DjConfig,
) -> JoinHandle<()> {
    let poll = Duration::from_secs(config.poll_secs.unwrap_or(DEFAULT_POLL_SECS).max(1));
    let announce_after = config.announce_after_secs.unwrap_or(DEFAULT_ANNOUNCE_AFTER_SECS);
    let md_file = config.md_file.unwrap_or_else(|| DEFAULT_MD_FILE.to_string());
    // 0 disables auto-expiry; otherwise convert the timeout to a poll count (≥1).
    let idle_timeout = config.idle_timeout_secs.unwrap_or(DEFAULT_IDLE_TIMEOUT_SECS);
    let idle_expire_polls = if idle_timeout == 0 {
        0
    } else {
        (idle_timeout / poll.as_secs()).max(1)
    };
    // Web-grounding: on by default. The primary source is Wikipedia (always
    // available), so grounding no longer depends on SearXNG — the searxng_url is
    // just an optional fallback source.
    let grounding_enabled = config.web_grounding.unwrap_or(true);
    let searxng_url = searxng_url.map(|u| u.trim_end_matches('/').to_string());
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(10))
        .build()
        .expect("dj http client");
    let lang_cache: Arc<Mutex<HashMap<String, String>>> = Arc::new(Mutex::new(HashMap::new()));

    info!(
        "🎙️  DJ worker started (poll {}s, announce {}s into song, idle-expire {}, grounding {}, script: {})",
        poll.as_secs(),
        announce_after,
        if idle_timeout == 0 { "off".to_string() } else { format!("{idle_timeout}s") },
        if grounding_enabled {
            if searxng_url.is_some() { "wikipedia+searxng" } else { "wikipedia" }
        } else {
            "off"
        },
        md_file
    );

    tokio::spawn(async move {
        let mut tick = tokio::time::interval(poll);
        loop {
            tick.tick().await;
            let players = state.active_players().await;
            for player in players {
                let snap = match get_player(&client, &ha_url, &ha_token, &player).await {
                    Some(s) => s,
                    None => continue,
                };
                if snap.state != "playing" {
                    // Count consecutive non-playing polls and expire a forgotten
                    // session once it crosses the idle threshold. Only confirmed
                    // non-playing states count — an HTTP error (`None` above)
                    // `continue`s without touching the counter, so a flaky HA
                    // doesn't expire an active DJ.
                    if idle_expire_polls > 0 {
                        let mut map = state.sessions.lock().await;
                        if let Some(sess) = map.get_mut(&player) {
                            sess.idle_polls = sess.idle_polls.saturating_add(1);
                            if sess.idle_polls >= idle_expire_polls {
                                map.remove(&player);
                                state.persist(&map);
                                info!("[dj] {player}: auto-expired after {idle_timeout}s idle (no playback)");
                            }
                        }
                    }
                    continue;
                }
                let Some(track) = snap.track.clone() else { continue };

                // New-song check + vibe advance, all under one short lock.
                let vibe_idx = {
                    let mut map = state.sessions.lock().await;
                    let Some(sess) = map.get_mut(&player) else { continue };
                    sess.idle_polls = 0; // playing — re-arm the idle-expiry timer
                    if sess.last_track.as_deref() == Some(track.as_str()) {
                        continue; // already intro'd this song
                    }
                    sess.last_track = Some(track.clone());
                    let idx = sess.vibe_idx;
                    sess.vibe_idx = sess.vibe_idx.wrapping_add(1);
                    idx
                };

                // Detached: wait until ~announce_after into the song, re-check it
                // wasn't skipped, then detect language → pick persona+vibe →
                // generate patter → speak (ducked). Detaching keeps the poll loop
                // responsive across players and across the LLM/TTS latency.
                let (client, ha_url, ha_token, md_file) =
                    (client.clone(), ha_url.clone(), ha_token.clone(), md_file.clone());
                let (llm, tts, lang_cache, player_c) =
                    (llm.clone(), tts.clone(), lang_cache.clone(), player.clone());
                let searxng_url = searxng_url.clone();
                tokio::spawn(async move {
                    let delay = (announce_after - snap.position).max(0.0);
                    // Run the grounding search concurrently with the pre-roll
                    // sleep so its latency is hidden under the announce delay.
                    // Bounded by SEARCH_TIMEOUT_SECS; on timeout/None we fall
                    // back to a fact-free intro.
                    let search_fut = async {
                        if !grounding_enabled {
                            return None;
                        }
                        tokio::time::timeout(
                            Duration::from_secs(SEARCH_TIMEOUT_SECS),
                            fetch_song_context(
                                &client,
                                searxng_url.as_deref(),
                                &snap.artist,
                                &snap.title,
                            ),
                        )
                        .await
                        .ok()
                        .flatten()
                    };
                    let sleep_fut = async {
                        if delay > 0.0 {
                            tokio::time::sleep(Duration::from_secs_f64(delay)).await;
                        }
                    };
                    let (context, ()) = tokio::join!(search_fut, sleep_fut);

                    // Re-check: still the same song, still playing? (Skip handling.)
                    match get_player(&client, &ha_url, &ha_token, &player_c).await {
                        Some(s) if s.state == "playing" && s.track.as_deref() == Some(track.as_str()) => {}
                        _ => {
                            debug!("[dj] {player_c}: track changed/stopped before intro; skipping");
                            return;
                        }
                    }
                    let script = load_script(&md_file);
                    let lang = detect_language(&llm, &lang_cache, &snap.artist, &snap.title, &snap.album).await;
                    let persona = script.persona_for(&lang).clone();
                    // `load_script` guarantees non-empty vibes, but guard the
                    // modulo locally so a future refactor can't reintroduce a
                    // divide-by-zero / out-of-bounds panic here.
                    let Some(vibe) = script
                        .vibes
                        .get(vibe_idx % script.vibes.len().max(1))
                        .cloned()
                    else {
                        debug!("[dj] {player_c}: no vibes configured; skipping intro");
                        return;
                    };
                    let Some(line) = generate_patter(
                        &llm, &persona, &vibe, &lang, &snap.title, &snap.artist, &snap.album,
                        context.as_deref(),
                    )
                    .await
                    else {
                        return;
                    };
                    info!(
                        "🎙️  [dj] {player_c} [{lang}/{vibe}/{grounded}]: {line}",
                        vibe = vibe.name,
                        grounded = if context.is_some() { "grounded" } else { "ungrounded" },
                    );
                    if let Err(e) = tts.speak(&line, &player_c, Some(&persona.voice)).await {
                        warn!("[dj] announce failed on {player_c}: {e}");
                    }
                });
            }
        }
    })
}
