use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use once_cell::sync::Lazy;
use regex::Regex;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use tracing::{debug, error, info, warn};

/// Strip timestamp prefixes like "(Sat, Apr 5, 2026 at 9:14 PM) " from LLM output
/// in case the model mimics the user message format.
static TIMESTAMP_RE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r"^\([A-Z][a-z]{2}, [A-Z][a-z]{2} \d{1,2},? \d{0,4} ?at \d{1,2}:\d{2} [AP]M\) ").unwrap()
});

/// Strip leaked tool call tokens that bleed through as text.
/// Matches Gemma format: <|tool_call>...</tool_call|>
/// Matches Qwen format: <tool_call>\n<function=...>...</tool_call>
static TOOL_CALL_LEAK_RE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r"(?s)<\|?tool_call\|?>.*?</?tool_call\|?>").unwrap()
});

/// Strip a trailing engagement-fishing question. The system prompt forbids
/// these but the model still slips them in on creative outputs (image-gen
/// especially: "Want to try another camera or style?"). Conservative — only
/// strips when the fishing template *starts a sentence*, so a substantive
/// sentence that merely contains "want to"/"would you like" mid-clause (e.g.
/// "Since you want to start maintenance, would you like me to look for X?")
/// survives intact.
///
/// Group 1 captures the sentence boundary preceding the pleaser (a `.?!` +
/// space, or newline(s)); the replacement re-emits it so the prior sentence is
/// preserved. The `regex` crate has no lookbehind, hence the captured-boundary
/// trick. A reply that is *entirely* a pleaser has no preceding boundary and is
/// left untouched (better a fishing question than an empty reply).
static TRAILING_PLEASER_RE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(
        r"(?i)([.?!]\s+|\n+)\s*(?:want\s+(?:me\s+)?(?:to|another)[^.?!\n]*\?|should\s+i[^.?!\n]*\?|would\s+you\s+like[^.?!\n]*\?|anything\s+else[^.?!\n]*\??|let\s+me\s+know\s+if[^.?!\n]*[.?!]?|is\s+there\s+anything\s+else[^.?!\n]*\?|need\s+anything\s+else[^.?!\n]*\??|try\s+another[^.?!\n]*\?)\s*$",
    )
    .unwrap()
});

use crate::llm::{ChatResult, LlmClient};
use crate::media::{JobQueue, MediaQueue};
use crate::memory::Memory;
use crate::topic_classifier::{self, Classification};
use crate::tools::transcribe::TranscribeTool;
use crate::tools::{ToolContext, ToolRegistry};
use crate::transport::{IncomingMessage, Transport};

/// Substrings (case-insensitive) that, when present in the user's raw body,
/// suggest the turn will involve multi-step tool work and benefits from
/// running in the background. Tuned conservatively — false positives just
/// fork a quick task into a tokio handle (cheap), false negatives leave the
/// user waiting (today's behavior). Triggers fire BEFORE the heavy work
/// starts, so we can't see how many tool calls the LLM will make.
static BG_TRIGGER_RE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(
        r"(?i)\b(research|investigate|analy[sz]e|audit|compile|go through|set up|configure|deploy|migrate|debug|trace|backfill|scan(\s+the|\s+all|\s+for)|sweep|review|inspect everything|figure out\b)",
    )
    .unwrap()
});

/// Radio-host ("DJ") intent. Qwen reliably *chats back in persona* ("¡claro,
/// soy tu locutor!") instead of calling the `music` tool's `dj` action, so —
/// like the persona-drop and research backstops — we detect the intent in code
/// and toggle it deterministically. OFF is checked before ON (a stop phrase
/// also contains the noun).
static RADIO_HOST_OFF_RE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(
        r"(?i)(stop|turn off|quit|end|no more|disable|deja de|quita|ya no|apaga|para de|termina)\b.{0,30}\b(radio[ -]?host|locutor|animador|\bdj\b|modo locutor|modo dj)",
    )
    .unwrap()
});
static RADIO_HOST_ON_RE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(
        r"(?i)\b(radio[ -]?host|dj the music|host the music|announce the songs|be (the|a) dj|modo locutor|modo dj|s[eé] (el |la )?(locutor|animador|dj)|haz de (locutor|animador|dj)|ponte de (locutor|animador)|locutor de radio|animador de radio|narra las canciones|presenta la m[uú]sica)\b",
    )
    .unwrap()
});

/// Model-routing — explicit user request to escalate this turn to the QUALITY
/// tier (Qwen3.6-27B). Natural-language phrases only; the `!deep`/`!q` *prefix*
/// markers are stripped+detected by `strip_quality_marker` before this runs.
static ROUTE_QUALITY_EXPLICIT_RE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(
        r"(?i)\b(think (hard|carefully|deeply)|reason (it )?(out|carefully|step)|deep think|use the (big|large|quality|smart) model|piensa(lo)? (bien|mucho|despacio|con calma)|usa el (modelo )?grande|modelo grande)\b",
    )
    .unwrap()
});

/// Model-routing — the turn is in a code/research/analysis domain where the
/// quality tier's depth beats the fast tier's latency. Deliberately specific so
/// routine voice/chat (weather, lights, music, greetings) stays on FAST. Mirrors
/// the spirit of BG_TRIGGER_RE but tuned for "needs a strong reasoner".
static ROUTE_QUALITY_DOMAIN_RE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(
        r"(?i)(\b(cod(e|ing)|program(ming)?|a function|refactor|debug|stack ?trace|exception|algorithm|regex|compile|implement|rust|python|typescript|javascript|golang|\bsql\b|research|investigate|deep[ -]?dive|analy[sz]e|architecture|optimi[sz]e|prove|derive|root[ -]?cause)\b|\bdesign\b.{0,20}\b(system|schema|api|database)\b)",
    )
    .unwrap()
});

/// Model-routing — the turn asks for a destructive / bulk / irreversible data
/// op (delete/purge/wipe mail, empty a folder, mass-archive, "nuke them"). These
/// run through admin tools whose multi-step confirm-first flows the FAST tier
/// fumbles, so escalate the WHOLE turn to QUALITY up front — that also puts the
/// main loop's reply on Qwen, dodging the small model's empty-reply→fallback.
/// The tool-class pin in `agent.rs` is the in-loop safety net for phrasings this
/// misses; this is the cheaper text-level catch that escalates round 1 too.
static ROUTE_QUALITY_DESTRUCTIVE_RE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(
        r"(?i)\b(delete|deleting|erase|wipe|nuke|purge|unsubscribe|get rid of|clean out|clear out|empty (the )?(inbox|folder|trash|mailbox)|mark (all|them|everything)|(mass|bulk)[- ]?(delete|archive)|archive (all|them|everything))\b",
    )
    .unwrap()
});

/// Strip a leading explicit quality marker (`!deep` / `!q`) so the model never
/// sees it. Returns the cleaned text and whether a marker was present.
fn strip_quality_marker(text: &str) -> (String, bool) {
    let t = text.trim_start();
    for m in ["!deep", "!q"] {
        if let Some(rest) = t.strip_prefix(m) {
            if rest.is_empty() || rest.starts_with(char::is_whitespace) {
                return (rest.trim_start().to_string(), true);
            }
        }
    }
    (text.to_string(), false)
}

/// Decide whether a turn escalates to the QUALITY tier. `true` → Qwen, `false`
/// → Gemma. Signals: explicit natural-language marker OR a code/research/analysis
/// domain. (The `!deep`/`!q` prefix is handled separately by the caller via
/// `strip_quality_marker`.) Heavy tools pin quality internally regardless.
fn route_prefer_quality(text: &str) -> bool {
    ROUTE_QUALITY_EXPLICIT_RE.is_match(text)
        || ROUTE_QUALITY_DOMAIN_RE.is_match(text)
        || ROUTE_QUALITY_DESTRUCTIVE_RE.is_match(text)
}

/// Parse the voice JSON-language envelope `{"lang":"es","say":"..."}` a
/// multilingual persona emits on the voice surface (see
/// `transport::voice::VOICE_LANG_JSON_CONTRACT`). Lenient: tolerates ```json
/// fences and stray prose by scanning from the first `{` to the last `}`.
/// Returns `(say, lang)` only when a non-empty `say`/`text` string is present;
/// otherwise `None`, so the caller leaves the reply untouched (fail-open to
/// plain text — an ordinary reply that ignored the contract still speaks).
fn parse_voice_lang_envelope(raw: &str) -> Option<(String, Option<String>)> {
    let start = raw.find('{')?;
    let end = raw.rfind('}')?;
    if end <= start {
        return None;
    }
    let v: serde_json::Value = serde_json::from_str(&raw[start..=end]).ok()?;
    let obj = v.as_object()?;
    let say = obj
        .get("say")
        .or_else(|| obj.get("text"))
        .and_then(|s| s.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())?;
    let lang = obj
        .get("lang")
        .or_else(|| obj.get("language"))
        .and_then(|l| l.as_str())
        .map(|l| l.split('-').next().unwrap_or(l).to_lowercase())
        .filter(|l| !l.is_empty());
    Some((say.to_string(), lang))
}

/// Detect the language of a spoken persona reply so a multilingual voice can
/// route to the matching voice when the model skips the JSON envelope (it
/// follows the contract only sometimes; the reply text itself is the reliable
/// signal). Constrained to the two languages our personas have voices for —
/// an allowlist makes whatlang accurate even on short, emoji-laden Santa
/// lines. Returns the 2-letter code, or `None` for anything else (→ the
/// persona's base voice).
fn detect_reply_lang(text: &str) -> Option<String> {
    use whatlang::{Detector, Lang};
    let det = Detector::with_allowlist(vec![Lang::Spa, Lang::Eng]);
    match det.detect_lang(text)? {
        Lang::Spa => Some("es".to_string()),
        Lang::Eng => Some("en".to_string()),
        _ => None,
    }
}

/// Returns `Some(true)` to turn radio-host mode on, `Some(false)` to turn it
/// off, or `None` if the message isn't a radio-host command.
fn radio_host_intent(body: &str) -> Option<bool> {
    if RADIO_HOST_OFF_RE.is_match(body) {
        Some(false)
    } else if RADIO_HOST_ON_RE.is_match(body) {
        Some(true)
    } else {
        None
    }
}

/// Resolved topic + thread routing for a single incoming message. Built once at
/// the top of `handle_message`, threaded through every reply / notice / image
/// helper. `thread_root` is None until the first assistant reply in a brand-new
/// topic lands and we can capture its event id.
#[derive(Debug, Clone)]
struct TopicContext {
    topic_id: i64,
    thread_root: Option<String>,
    /// True for new topics whose thread root hasn't been persisted yet — the bot
    /// must capture the event id of its first reply and call
    /// `store.set_topic_thread_root()` so subsequent turns route correctly.
    needs_root_persist: bool,
}

/// Max tool-call rounds in the MAIN loop (between conversation LLM and the
/// `agent` tool). The sub-agent itself has its own larger budget
/// (MAX_TOTAL_ROUNDS in tools/agent.rs) so multi-step research happens INSIDE
/// the sub-agent — the main loop just dispatches. A high value here causes a
/// meta-loop where the main LLM keeps re-spawning the sub-agent each time it
/// returns a "blocked" / partial result, dragging out simple turns.
/// Observed regression at 20: a "are basement lights on?" turn re-spawned the
/// sub-agent 5+ times before timing out the user.
///
/// Bumped 5→8 (2026-06-20) to give genuinely multi-step tasks (e.g. scan →
/// build a structured file → verify) room to finish. Safe because the
/// course-correction nudge (MAX_LOOP_NUDGES) now spends the extra rounds
/// recovering from a wrong tack rather than spinning — and this stays a HARD
/// ceiling, so a wedged model still terminates.
const MAX_TOOL_ROUNDS: usize = 8;

/// How many times within a single turn a loop-detector / duplicate-call trip is
/// answered with a course-correction NUDGE (model told to change tack, tools
/// kept available, more rounds granted) instead of immediately force-ending the
/// turn into a text reply. Once this budget is spent, the next trip terminates
/// as before. Bounded so a model that keeps looping despite the nudges still
/// stops cleanly.
const MAX_LOOP_NUDGES: usize = 2;

/// How many times to re-ask (tool-free) when the model returns an empty/garbage
/// final reply, before falling back to the canned "garbled" line. The goal is
/// persistence — keep trying until a clean text answer comes back rather than
/// giving up after one try and inviting the user to redo work. Bounded so a
/// genuinely wedged backend can't spin a single turn forever.
const MAX_REPLY_RETRIES: usize = 4;

/// System prompt injected for ephemeral (unknown-speaker) sessions. Privacy
/// guard per project_wake_word_free_voice "Tool set / System prompt nudge"
/// — the goal is to keep the conversation polite + neutral while never
/// leaking household state. The role gate at agent.rs already removes the
/// dangerous tools from the surface; this is the LLM-facing reinforcement.
const EPHEMERAL_SYSTEM_PROMPT: &str = "You're speaking with someone whose voice you don't recognize. \
ALWAYS respond — never ignore them. Be warm, brief, and polite. \
You CAN help with weather, time, math, and general public questions. \
You must NOT reveal household residents, devices, schedules, locations, contacts, or any personal information, \
and you can't control the home or anything personal for an unrecognized voice. \
When they ask for something you can't do, say so kindly so they know they were HEARD, not ignored — just refused — \
and let them know someone who lives here can enroll their voice. \
Never invent information about residents or what's happening in the house.";

/// Truncate a string to `cap` chars (UTF-8 aware) for logging. Returns
/// the original when shorter; appends `…` otherwise.
fn truncate_for_log(s: &str, cap: usize) -> String {
    if s.chars().count() <= cap {
        return s.to_string();
    }
    let end = s.char_indices().take(cap).last()
        .map(|(i, c)| i + c.len_utf8()).unwrap_or(0);
    format!("{}…", &s[..end])
}

/// Drop guard that cancels the typing loop when it goes out of scope.
struct TypingGuard(CancellationToken);

impl Drop for TypingGuard {
    fn drop(&mut self) {
        self.0.cancel();
    }
}

/// Extract the first http(s) URL from search results text.
/// 8-character lowercase hex id for a background-task handle. Cheap collision
/// risk at this length is fine — the table holds tens of rows at any moment.
/// A short, human-memorable handle for a background task, derived from the task
/// text — e.g. "audit-jellyfin-7f", "subtitle-coverage-3a" — so `!bg-list` reads
/// like a to-do list and `!bg-cancel <name>` is typeable. Takes up to two
/// salient words (stopwords dropped) plus a 2-hex disambiguator so identical
/// phrasings don't collide. Stored verbatim as the task id (TEXT column), so the
/// rest of the bg machinery is unchanged. Falls back to "task-XX" when the text
/// yields no usable words.
fn gen_bg_name(task: &str) -> String {
    const STOP: &[&str] = &[
        "the", "a", "an", "to", "of", "for", "and", "or", "in", "on", "at", "is",
        "are", "be", "with", "please", "can", "you", "your", "i", "we", "my", "me",
        "this", "that", "it", "do", "does", "need", "want", "get", "got", "let",
        "lets", "kai", "muninn", "also", "then", "from", "by", "into", "out", "up",
        "run", "check", "make", "new", "all", "some", "find", "use", "using", "go",
    ];
    let words: Vec<String> = task
        .to_lowercase()
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|w| w.len() >= 3 && !STOP.contains(w))
        .take(2)
        .map(|w| w.chars().take(14).collect())
        .collect();
    // 2-hex disambiguator (nanos + process counter — collisions vanishingly rare).
    use std::time::{SystemTime, UNIX_EPOCH};
    static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.subsec_nanos() as u64)
        .unwrap_or(0);
    let mixed = nanos.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(n);
    let suffix = format!("{:02x}", (mixed & 0xFF) as u8);
    if words.is_empty() {
        format!("task-{suffix}")
    } else {
        format!("{}-{suffix}", words.join("-"))
    }
}

/// Forward-looking duration ("12m", "3h", "2d", "due now"). Used by !schedules
/// to show "next fire in X" for a row whose next_run_at is in the future.
/// Negative durations (already past) collapse to "due now" — the tick worker
/// will pick them up on its next pass.
fn humanize_until(d: chrono::Duration) -> String {
    let secs = d.num_seconds();
    if secs <= 0 {
        return "due now".to_string();
    }
    if secs < 60 {
        format!("{}s", secs)
    } else if secs < 3600 {
        format!("{}m", secs / 60)
    } else if secs < 86400 {
        format!("{}h", secs / 3600)
    } else {
        format!("{}d", secs / 86400)
    }
}

/// Human-readable duration from a chrono::Duration ("3h ago", "2d ago", "just now").
/// Used by !topics output to show topic recency at a glance.
fn humanize_age(d: chrono::Duration) -> String {
    let secs = d.num_seconds();
    if secs < 60 {
        "just now".to_string()
    } else if secs < 3600 {
        format!("{}m ago", secs / 60)
    } else if secs < 86400 {
        format!("{}h ago", secs / 3600)
    } else if secs < 86400 * 30 {
        format!("{}d ago", secs / 86400)
    } else {
        format!("{}mo ago", secs / (86400 * 30))
    }
}

/// Map tool names to status emoji reactions.
fn tool_emoji(name: &str) -> &'static str {
    match name {
        "agent" => "\u{1F916}",       // 🤖
        "web_search" => "\u{1F50D}",  // 🔍
        "fetch_markdown" => "\u{1F310}",     // 🌐
        "fetch_html" => "\u{1F310}",         // 🌐
        "fetch_full" => "\u{1F310}",         // 🌐
        "extract_structured" => "\u{1F9F1}", // 🧱
        "screenshot" => "\u{1F4F8}",         // 📸
        "probe_url" => "\u{1F4E1}",          // 📡
        "shell" => "\u{1F4BB}",       // 💻
        "calculate" => "\u{1F9EE}",   // 🧮
        "camera" => "\u{1F4F7}",      // 📷
        "imagine" => "\u{1F3A8}",     // 🎨
        _ => "\u{2699}\u{FE0F}",      // ⚙️
    }
}

/// Heuristic: did a tool result represent a failure? Used when synthesizing a
/// terminal confirmation after the loop detector cuts a runaway tool loop, so we
/// only claim success if at least one tool actually succeeded.
fn is_tool_failure(result: &str) -> bool {
    let t = result.trim_start();
    t.starts_with("Tool error")
        || t.starts_with("Access denied")
        || t.starts_with("BLOCKED") // safety-gate refusal (shell gates / judge)
        || t.starts_with("Error:")
        || t.starts_with("error:")
        || t.starts_with("\u{274C}") // ❌
}

/// Build a graceful, tool-aware confirmation for a terminal round where the
/// model returned an empty reply but tools already ran. Beats the generic
/// "that came out garbled — mind asking again?" fallback, which wrongly invites
/// the user to re-trigger work that already happened.
fn terminal_tool_reply(any_ok: bool, tool_names: &[&str]) -> String {
    if !any_ok {
        return "I wasn't able to finish that cleanly — mind trying again?".to_string();
    }
    // Specific, friendly confirmations for the common single-tool cases.
    let unique: std::collections::BTreeSet<&str> = tool_names.iter().copied().collect();
    if unique.len() == 1 {
        if let Some(name) = unique.iter().next() {
            let phrase = match *name {
                "music" => "Done — music's going.",
                "home_action" => "Done — that's set.",
                "speak" => "Done.",
                "imagine" => "Done — image's on the way.",
                "schedule" | "calendar" => "Done — that's on the calendar.",
                "email" => "Done — handled the email.",
                _ => "Done — that's taken care of.",
            };
            return phrase.to_string();
        }
    }
    "Done — that's taken care of.".to_string()
}

/// Stable key for a tool call (name + canonicalized args) used to dedupe
/// identical calls re-issued across rounds within one turn. Args are
/// canonicalized (object keys sorted recursively) so trivial reorderings or
/// whitespace don't defeat the match; non-JSON args fall back to the trimmed
/// raw string.
fn tool_call_key(name: &str, args: &str) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    name.hash(&mut h);
    match serde_json::from_str::<serde_json::Value>(args) {
        Ok(v) => canonical_json(&v).hash(&mut h),
        Err(_) => args.trim().hash(&mut h),
    }
    h.finish()
}

/// Canonical string form of a JSON value with object keys sorted recursively.
fn canonical_json(v: &serde_json::Value) -> String {
    use serde_json::Value;
    match v {
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            let inner: Vec<String> = keys
                .iter()
                .map(|k| format!("{}:{}", k, canonical_json(&map[*k])))
                .collect();
            format!("{{{}}}", inner.join(","))
        }
        Value::Array(arr) => {
            let inner: Vec<String> = arr.iter().map(canonical_json).collect();
            format!("[{}]", inner.join(","))
        }
        other => other.to_string(),
    }
}

/// Human-friendly progress descriptions for tool calls.
/// Fun status verbs — picks one at random for each tool execution.
const STATUS_VERBS: &[&str] = &[
    "Brewing", "Cooking", "Conjuring", "Crunching", "Finagling",
    "Hatching", "Hustling", "Noodling", "Percolating", "Puttering",
    "Wrangling", "Spinning up", "Crafting", "Forging", "Mustering",
];

/// Pick a random status verb as the seed for a generated status message.
fn pick_status_verb() -> &'static str {
    STATUS_VERBS[std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .subsec_nanos() as usize
        % STATUS_VERBS.len()]
}

/// Generate a short, playful work-in-progress quip seeded with a verb.
/// Privacy: the prompt tells the LLM nothing about the task — it only sees the
/// seed word — so there is nothing sensitive to leak. Falls back to "{verb}..."
/// on error or timeout to keep the chat snappy.
async fn generate_status_quip(llm: &LlmClient, verb: &str) -> String {
    let system = "You write one short, playful work-in-progress status line for a chat bot. \
Output rules: 3 to 7 words total, include the seed word, end with an ellipsis (...), \
no quotes, no emojis, no names, no IP addresses, no commands, no explanation. \
Reply with ONLY the phrase.";
    let user = format!("Seed word: {verb}");
    let fut = llm.chat_with_system(system, &user);
    match tokio::time::timeout(Duration::from_millis(1500), fut).await {
        Ok(Ok(text)) => {
            let cleaned = text.trim().trim_matches('"').trim().to_string();
            if cleaned.is_empty() || cleaned.len() > 80 {
                format!("{verb}...")
            } else {
                cleaned
            }
        }
        _ => format!("{verb}..."),
    }
}

/// Decide whether a tool call should get a chat status message.
/// Only the main-LLM-visible `agent` tool gets one — inner tools are invisible.
pub fn should_post_status(name: &str) -> bool {
    name == "agent"
}

/// BotCore is shallow-Clone (every field is an Arc/Copy/Clone) so the
/// background-task path can spawn a tokio task that owns its own copy of the
/// state without lifetime gymnastics. The `Arc`s mean the underlying memory,
/// LLM client, tools, and transports are shared — only the wrapping struct is
/// duplicated.
/// A message routed to an in-flight turn for mid-task steering. Either a hard
/// stop or a natural-language interjection the agent reads on its next round.
#[derive(Debug)]
enum SteerMsg {
    Stop,
    Inject(String),
}

/// Per-channel mailbox of pending steers for the currently-running turn.
type SteerBox = std::sync::Arc<std::sync::Mutex<std::collections::VecDeque<SteerMsg>>>;
/// channel_id → the active turn's mailbox (absent when nothing is running). A
/// sync mutex (only short, non-await map ops) so the RAII guard can deregister
/// in `Drop`.
type SteerRegistry = std::sync::Arc<std::sync::Mutex<std::collections::HashMap<String, SteerBox>>>;

/// RAII registration of an in-flight turn. Created at the top of
/// `execute_tool_loop`; deregisters on drop (covers every early return / `?` /
/// panic) so a finished turn never keeps receiving steers.
struct SteerGuard {
    registry: SteerRegistry,
    channel_id: String,
    mailbox: SteerBox,
}

impl SteerGuard {
    /// Take all steers queued since the last drain.
    fn drain(&self) -> Vec<SteerMsg> {
        self.mailbox
            .lock()
            .map(|mut q| q.drain(..).collect())
            .unwrap_or_default()
    }
}

impl Drop for SteerGuard {
    fn drop(&mut self) {
        if let Ok(mut map) = self.registry.lock() {
            // Only remove our OWN registration — a newer overlapping turn on the
            // same channel may have replaced it.
            if map
                .get(&self.channel_id)
                .is_some_and(|b| std::sync::Arc::ptr_eq(b, &self.mailbox))
            {
                map.remove(&self.channel_id);
            }
        }
    }
}

#[derive(Clone)]
pub struct BotCore {
    llm: Arc<LlmClient>,
    /// Secondary LLM client for short, latency-sensitive prompts (topic
    /// classifier today; could pick up other small classifications later).
    /// Points at the same endpoint as `llm` unless `[llm] classifier_url`
    /// is set in muninn.toml — production wires it at odin-small (Qwen 3.5
    /// 4B on :30124) so the 5s classifier timeout stops firing.
    classifier_llm: Arc<LlmClient>,
    /// FAST-tier client for the main conversational turn + sub-agent dispatch
    /// (Gemma 4 26B-A4B MoE on :30124 — fast, multimodal, perfect tool-calling).
    /// The default tier for voice + routine work. `llm` (above) is the QUALITY
    /// tier (Qwen3.6-27B), used only when a turn escalates (code/research or an
    /// explicit `!deep`). Equals `llm` when `[llm] fast_url` is unset (no routing).
    fast_llm: Arc<LlmClient>,
    memory: Arc<Memory>,
    tools: Arc<ToolRegistry>,
    media_queue: MediaQueue,
    job_queue: JobQueue,
    start_time: Instant,
    transports: HashMap<String, Arc<dyn Transport>>,
    uploads_dir: std::path::PathBuf,
    transcribe: Option<Arc<TranscribeTool>>,
    /// Cap on concurrent backgrounded sub-agent runs. Semaphore is fair, so a
    /// burst of bg requests queues rather than overruns the LLM/tool surface.
    /// Default 3 — the LLM is the bottleneck on Odin and 3-way parallel is a
    /// reasonable cap. Read from [bot] background_concurrency in muninn.toml.
    bg_semaphore: Arc<tokio::sync::Semaphore>,
    /// Identity registry (M1a). Wired in for Phase M2/M3 — user_id resolution
    /// from pyannote-id at the voice transport, and role-based ToolRegistry
    /// filtering at sub-agent spawn. No callers in BotCore yet.
    #[allow(dead_code)]
    user_registry: Arc<crate::identity::UserRegistry>,
    /// Device registry (M1b). Wired in for Phase M2 — channel_id → room →
    /// media_player resolution at the voice transport. No callers in
    /// BotCore yet.
    #[allow(dead_code)]
    device_registry: Arc<crate::devices::DeviceRegistry>,
    /// Context Provider — sensor-fusion spine ("what's true about this person,
    /// right now?"). Backs the `!context` command and (soon) the suggest router.
    /// See docs/DESIGN-context-provider.md.
    context_provider: Arc<crate::context::ContextProvider>,
    /// Ephemeral session store (M3a). RAM-only conversation state for
    /// `sender == "unknown"` voice events. Bypasses memory DB completely
    /// — unknowns must never accumulate persistent state.
    ephemeral_sessions: Arc<crate::sessions::EphemeralSessionStore>,
    /// Auth-events audit log (M3c). One row per unknown encounter + every
    /// onboarding state transition. Failures are warn-logged, never fatal.
    auth_events: Arc<crate::identity::AuthEventStore>,
    /// Audio companion (optional). When set AND an incoming Matrix message
    /// carried `audio_data`, the text reply is followed by a TTS audio
    /// attachment so voice-in → voice-out. Long replies get a one-sentence
    /// summary first. Constructed once at startup; spawned per-reply.
    audio_companion: Option<Arc<crate::audio_companion::AudioCompanion>>,
    /// Matrix mxids / user_ids allowed to use HA-restricted tools (mirrors the
    /// allowlist handed to `AgentTool`). Used by `execute_gated` /
    /// `visible_tool_defs` to gate the hot tools flattened onto the main loop
    /// (lever A). Empty = everyone allowed.
    ha_allowed_users: Vec<String>,
    /// In-flight turns by channel, for mid-task steering (`!stop` + natural-
    /// language interjections routed in by `handle_message`). See `register_steer`.
    steer_registry: SteerRegistry,
}

impl BotCore {
    pub fn new(
        llm: Arc<LlmClient>,
        classifier_llm: Arc<LlmClient>,
        fast_llm: Arc<LlmClient>,
        memory: Arc<Memory>,
        tools: Arc<ToolRegistry>,
        media_queue: MediaQueue,
        job_queue: JobQueue,
        transports: HashMap<String, Arc<dyn Transport>>,
        data_dir: &str,
        transcribe: Option<Arc<TranscribeTool>>,
        user_registry: Arc<crate::identity::UserRegistry>,
        device_registry: Arc<crate::devices::DeviceRegistry>,
        context_provider: Arc<crate::context::ContextProvider>,
        ephemeral_sessions: Arc<crate::sessions::EphemeralSessionStore>,
        auth_events: Arc<crate::identity::AuthEventStore>,
        audio_companion: Option<Arc<crate::audio_companion::AudioCompanion>>,
        ha_allowed_users: Vec<String>,
    ) -> Self {
        let uploads_dir = std::path::PathBuf::from(data_dir).join("uploads");
        if let Err(e) = std::fs::create_dir_all(&uploads_dir) {
            warn!("Failed to create uploads dir {}: {e}", uploads_dir.display());
        }
        Self {
            llm,
            classifier_llm,
            fast_llm,
            memory,
            tools,
            media_queue,
            job_queue,
            start_time: Instant::now(),
            transports,
            uploads_dir,
            transcribe,
            bg_semaphore: Arc::new(tokio::sync::Semaphore::new(3)),
            user_registry,
            device_registry,
            context_provider,
            ephemeral_sessions,
            auth_events,
            audio_companion,
            ha_allowed_users,
            steer_registry: Default::default(),
        }
    }

    /// Register the current turn so messages arriving mid-task can be routed to
    /// it (steering). Returns a guard that deregisters on drop. A second
    /// overlapping turn on the same channel replaces the registration; only the
    /// latest receives steers (the one the user is most likely addressing).
    fn register_steer(&self, channel_id: &str) -> SteerGuard {
        let mailbox: SteerBox = Default::default();
        if let Ok(mut map) = self.steer_registry.lock() {
            map.insert(channel_id.to_string(), mailbox.clone());
        }
        SteerGuard {
            registry: self.steer_registry.clone(),
            channel_id: channel_id.to_string(),
            mailbox,
        }
    }

    /// True if a steerable turn is currently running on this channel.
    fn steer_active(&self, channel_id: &str) -> bool {
        self.steer_registry
            .lock()
            .map(|m| m.contains_key(channel_id))
            .unwrap_or(false)
    }

    /// Queue a steer for the in-flight turn on this channel. Returns false if no
    /// turn is registered (it finished between the check and here).
    fn push_steer(&self, channel_id: &str, msg: SteerMsg) -> bool {
        if let Ok(map) = self.steer_registry.lock() {
            if let Some(b) = map.get(channel_id) {
                if let Ok(mut q) = b.lock() {
                    q.push_back(msg);
                    return true;
                }
            }
        }
        false
    }

    /// Fast steer-vs-new-request classifier for a message that arrived while a
    /// turn is running. Uses the cheap local classifier tier. Fails OPEN to
    /// "not a steer" (→ the message becomes its own normal turn, today's
    /// behavior) so a slow/down classifier never hijacks an unrelated request.
    async fn classify_is_steer(&self, text: &str) -> bool {
        let system = "You are a fast router. The assistant is CURRENTLY in the middle of running a \
multi-step task for the user. The user just sent a new message. Decide whether it is meant to \
STEER the current task — stop it, redirect it, narrow it, correct it, or comment on what it is \
doing — or whether it is a NEW request unrelated to the running task. Reply with EXACTLY one \
word: STEER or NEW.";
        let user = format!("New message: {text}");
        match tokio::time::timeout(
            Duration::from_secs(4),
            self.classifier_llm.chat_with_system(system, &user),
        )
        .await
        {
            Ok(Ok(resp)) => resp.trim().to_uppercase().starts_with("STEER"),
            _ => false,
        }
    }

    /// Per-tool access gate for tools the main LLM calls DIRECTLY (lever A:
    /// flattened hot tools). Mirrors `AgentTool::execute_tool`'s gate exactly so
    /// flattening a tool to the main loop never widens its access. `agent` and
    /// the always-on utilities pass for everyone; `music`/`home_*` are gated by
    /// role (and HA tools also by `ha_allowed_users`). Defense in depth — the
    /// tool defs were already role-filtered before the LLM saw them.
    async fn execute_gated(
        &self,
        name: &str,
        arguments: &str,
        ctx: &ToolContext,
    ) -> anyhow::Result<String> {
        let role = crate::tools::agent::resolve_role(&self.user_registry, &ctx.sender).await;
        if crate::tools::agent::HA_RESTRICTED_TOOLS.contains(&name)
            && !crate::tools::agent::has_ha_access(&self.ha_allowed_users, &ctx.sender)
        {
            return Ok(crate::tools::agent::access_refusal(&role, name));
        }
        if !crate::tools::agent::role_allows(&role, name) {
            return Ok(crate::tools::agent::access_refusal(&role, name));
        }
        self.tools.execute(name, arguments, ctx).await
    }

    /// The tool definitions the main LLM should see for `sender`. All hot tools
    /// are shown regardless of role — enforcement lives in `execute_gated`,
    /// which returns a polite, identity-aware refusal rather than hiding the
    /// capability and leaving the request silently unanswered (Oz 2026-06-07).
    /// `sender` retained for signature parity with the role-filtered past.
    async fn visible_tool_defs(&self, sender: &str) -> Vec<crate::tools::ToolDefinition> {
        let _ = sender;
        self.tools.definitions()
    }

    /// Sniff image type from magic bytes. Returns the file extension.
    fn sniff_image_ext(bytes: &[u8]) -> &'static str {
        if bytes.len() >= 4 && &bytes[..4] == b"\x89PNG" {
            "png"
        } else if bytes.len() >= 3 && &bytes[..3] == b"\xFF\xD8\xFF" {
            "jpg"
        } else if bytes.len() >= 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
            "webp"
        } else if bytes.len() >= 6 && (&bytes[..6] == b"GIF87a" || &bytes[..6] == b"GIF89a") {
            "gif"
        } else {
            "bin"
        }
    }

    /// Sniff audio container from magic bytes. Returns the file extension.
    fn sniff_audio_ext(bytes: &[u8]) -> &'static str {
        if bytes.len() >= 4 && &bytes[..4] == b"OggS" {
            "ogg"
        } else if bytes.len() >= 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WAVE" {
            "wav"
        } else if bytes.len() >= 4 && &bytes[..4] == b"\x1aE\xdf\xa3" {
            "webm" // EBML header, used by webm/matroska audio
        } else if bytes.len() >= 12 && &bytes[4..8] == b"ftyp" {
            "m4a" // ISO BMFF, m4a/mp4 audio
        } else if bytes.len() >= 3 && (&bytes[..3] == b"ID3" || (bytes[0] == 0xFF && (bytes[1] & 0xE0) == 0xE0)) {
            "mp3"
        } else if bytes.len() >= 4 && &bytes[..4] == b"fLaC" {
            "flac"
        } else {
            "bin"
        }
    }

    /// Save uploaded image bytes to uploads/<sanitized_channel>.<ext>, overwriting
    /// the previous upload for that channel. Returns the absolute path.
    fn save_upload(&self, channel_id: &str, bytes: &[u8]) -> Option<std::path::PathBuf> {
        let safe_channel: String = channel_id
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
            .collect();
        let ext = Self::sniff_image_ext(bytes);
        let path = self.uploads_dir.join(format!("{safe_channel}.{ext}"));
        match std::fs::write(&path, bytes) {
            Ok(()) => Some(path),
            Err(e) => {
                warn!("Failed to save upload to {}: {e}", path.display());
                None
            }
        }
    }

    /// Save uploaded audio bytes to uploads/<sanitized_channel>-audio.<ext>, overwriting
    /// the previous audio upload for that channel. Returns the absolute path.
    fn save_audio_upload(&self, channel_id: &str, bytes: &[u8]) -> Option<std::path::PathBuf> {
        let safe_channel: String = channel_id
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
            .collect();
        let ext = Self::sniff_audio_ext(bytes);
        let path = self.uploads_dir.join(format!("{safe_channel}-audio.{ext}"));
        match std::fs::write(&path, bytes) {
            Ok(()) => Some(path),
            Err(e) => {
                warn!("Failed to save audio upload to {}: {e}", path.display());
                None
            }
        }
    }

    /// Save a generic uploaded file (non-image/audio) under the original filename,
    /// sanitized. Returns the absolute path.
    fn save_file_upload(
        &self,
        channel_id: &str,
        filename: &str,
        bytes: &[u8],
    ) -> Option<std::path::PathBuf> {
        let safe_channel: String = channel_id
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
            .collect();
        let safe_name: String = filename
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '.' || c == '-' || c == '_' {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        let stem = if safe_name.is_empty() { "upload".to_string() } else { safe_name };
        let path = self.uploads_dir.join(format!("{safe_channel}-{stem}"));
        match std::fs::write(&path, bytes) {
            Ok(()) => Some(path),
            Err(e) => {
                warn!("Failed to save file upload to {}: {e}", path.display());
                None
            }
        }
    }

    /// Classify a generic file based on mime hint, filename extension, and magic
    /// bytes. Returns a short, human-friendly label (e.g. "PDF document",
    /// "MP4 video", "ZIP archive", "text file").
    fn classify_file(mime: Option<&str>, filename: &str, bytes: &[u8]) -> &'static str {
        // Magic bytes take priority — mime/extension can lie.
        if bytes.len() >= 4 && &bytes[..4] == b"%PDF" {
            return "PDF document";
        }
        if bytes.len() >= 4 && &bytes[..4] == b"PK\x03\x04" {
            // ZIP container. Could be .zip, .docx, .xlsx, .pptx, .odt, .epub, …
            let lower = filename.to_lowercase();
            if lower.ends_with(".docx") { return "Word document (.docx)"; }
            if lower.ends_with(".xlsx") { return "Excel spreadsheet (.xlsx)"; }
            if lower.ends_with(".pptx") { return "PowerPoint deck (.pptx)"; }
            if lower.ends_with(".odt") { return "OpenDocument text (.odt)"; }
            if lower.ends_with(".ods") { return "OpenDocument spreadsheet (.ods)"; }
            if lower.ends_with(".epub") { return "EPUB e-book"; }
            if lower.ends_with(".apk") { return "Android APK"; }
            if lower.ends_with(".jar") { return "Java JAR"; }
            return "ZIP archive";
        }
        if bytes.len() >= 6 && &bytes[..6] == b"7z\xBC\xAF\x27\x1C" { return "7z archive"; }
        if bytes.len() >= 4 && &bytes[..4] == b"Rar!" { return "RAR archive"; }
        if bytes.len() >= 2 && &bytes[..2] == b"\x1F\x8B" { return "gzip archive"; }
        if bytes.len() >= 12 && &bytes[4..8] == b"ftyp" {
            let brand = &bytes[8..12];
            if brand.starts_with(b"qt") { return "QuickTime video"; }
            if brand.starts_with(b"isom") || brand.starts_with(b"mp42") || brand.starts_with(b"mp41") {
                return "MP4 video";
            }
            if brand.starts_with(b"M4V") { return "M4V video"; }
            if brand.starts_with(b"heic") || brand.starts_with(b"heix") { return "HEIC image"; }
            return "MP4-family media";
        }
        if bytes.len() >= 4 && &bytes[..4] == b"\x1AE\xDF\xA3" { return "Matroska/WebM video"; }
        if bytes.len() >= 5 && &bytes[..5] == b"%!PS-" { return "PostScript document"; }
        if bytes.len() >= 4 && &bytes[..4] == b"{\\rtf" { return "RTF document"; }

        // Fall back to mime hints.
        if let Some(m) = mime {
            let m = m.to_lowercase();
            if m == "application/pdf" { return "PDF document"; }
            if m.starts_with("video/") { return "video file"; }
            if m.starts_with("audio/") { return "audio file"; }
            if m.starts_with("text/") { return "text file"; }
            if m == "application/json" { return "JSON file"; }
            if m == "application/xml" || m == "text/xml" { return "XML file"; }
            if m == "application/zip" { return "ZIP archive"; }
            if m == "application/msword" { return "Word document (.doc)"; }
            if m == "application/vnd.ms-excel" { return "Excel spreadsheet (.xls)"; }
            if m == "application/vnd.ms-powerpoint" { return "PowerPoint deck (.ppt)"; }
        }

        // Last resort: guess from extension.
        let lower = filename.to_lowercase();
        if lower.ends_with(".txt") || lower.ends_with(".md") || lower.ends_with(".log") {
            return "text file";
        }
        if lower.ends_with(".csv") { return "CSV file"; }
        if lower.ends_with(".json") { return "JSON file"; }
        if lower.ends_with(".xml") { return "XML file"; }
        if lower.ends_with(".yaml") || lower.ends_with(".yml") { return "YAML file"; }
        if lower.ends_with(".py") || lower.ends_with(".rs") || lower.ends_with(".js")
            || lower.ends_with(".ts") || lower.ends_with(".go") || lower.ends_with(".c")
            || lower.ends_with(".cpp") || lower.ends_with(".h") || lower.ends_with(".sh") {
            return "source code file";
        }

        "file"
    }

    /// Format a byte count as a short human-readable string.
    fn format_bytes(n: usize) -> String {
        const KB: usize = 1024;
        const MB: usize = KB * 1024;
        const GB: usize = MB * 1024;
        if n >= GB {
            format!("{:.1} GB", n as f64 / GB as f64)
        } else if n >= MB {
            format!("{:.1} MB", n as f64 / MB as f64)
        } else if n >= KB {
            format!("{:.1} KB", n as f64 / KB as f64)
        } else {
            format!("{n} bytes")
        }
    }

    /// Main loop: read incoming messages and process them.
    pub async fn run(self: Arc<Self>, mut rx: mpsc::Receiver<IncomingMessage>) {
        info!("Bot core running — waiting for messages");
        while let Some(msg) = rx.recv().await {
            let bot = self.clone();
            tokio::spawn(async move {
                let channel_id = msg.channel_id.clone();
                crate::llm::LOG_CHANNEL
                    .scope(channel_id, bot.handle_message(msg))
                    .await;
            });
        }
        info!("All transports closed — bot core shutting down");
    }

    /// Decide which topic a fresh incoming message belongs to and look up its
    /// thread root if one already exists. Returns a TopicContext that drives all
    /// subsequent reply routing for this turn.
    ///
    /// Order:
    /// 1. If the inbound carries an `m.thread` relation, look up the matching
    ///    topic by its thread root event id. Hit → use it. Miss falls through to
    ///    classify (rare: thread root from before topics shipped, or a re-thread).
    /// 2. If the body is empty (attachment-only with no caption), bypass the
    ///    classifier and route to the most-recently-active topic — there's not
    ///    enough text to classify on, and chat-time intent is "continue what we
    ///    were doing."
    /// 3. Otherwise, run the classifier. New topics are created here; their
    ///    thread root is set later when the first reply lands.
    async fn resolve_topic(&self, msg: &IncomingMessage, body_for_classify: &str) -> TopicContext {
        let channel_id = &msg.channel_id;
        // v21: strict persona scoping. Voice-detected persona partitions the
        // topic space — the Orator and Kai on the same device live in different
        // topics. Text transports (Matrix/web/tui) carry no persona → NULL
        // bucket. Threads (matched above by event id) keep whatever persona
        // they were opened with regardless of the inbound's current persona.
        let persona = msg.persona.as_deref();

        // Direct hit on existing thread root.
        if let Some(root_eid) = msg.thread_root_event_id.as_deref() {
            match self.memory.store.get_topic_by_thread_root(root_eid).await {
                Ok(Some(topic)) => {
                    let _ = self.memory.store.touch_topic(topic.id).await;
                    return TopicContext {
                        topic_id: topic.id,
                        thread_root: topic.thread_root_event_id,
                        needs_root_persist: false,
                    };
                }
                Ok(None) => {
                    // Orphan thread — fall through to default routing.
                    info!("Inbound carries unknown thread root {root_eid}; routing via default");
                }
                Err(e) => warn!("Topic-by-root lookup failed: {e:?}"),
            }
        }

        // Active topics for this channel + persona. Capped: classifier doesn't
        // need more than a handful, and a long list bloats its prompt.
        let active = self
            .memory
            .store
            .list_active_topics(channel_id, persona, 8)
            .await
            .unwrap_or_default();

        // Default ("general") — created on demand if missing, per persona.
        // Used as the safe fallback whenever classification is skipped or fails.
        let general = match self.memory.store.get_or_create_general_topic(channel_id, persona).await {
            Ok(t) => t,
            Err(e) => {
                error!("Failed to get/create general topic: {e:?} — routing without topic");
                // Hard-fail mode: still return something so the message can be answered.
                return TopicContext {
                    topic_id: 0,
                    thread_root: None,
                    needs_root_persist: false,
                };
            }
        };

        // Empty body: attachment-only with no caption → don't classify. Stay in the
        // most-recently-active topic so a follow-up image / voice clip lands where
        // the conversation was. Threads are user-initiated only (see below).
        let trimmed = body_for_classify.trim();
        let general_id = general.id;
        if trimmed.is_empty() {
            let chosen = active.first().cloned().unwrap_or(general);
            let _ = self.memory.store.touch_topic(chosen.id).await;
            return TopicContext {
                topic_id: chosen.id,
                thread_root: None,
                needs_root_persist: false,
            };
        }

        // Run the classifier. Note: the classifier's output drives storage
        // scoping (memory retrieval, summaries, message tagging) but NOT
        // threading. Threads are user-initiated only — opened by `!topic`,
        // `!new-topic`, `!bg`, or by the user explicitly threading their
        // inbound. A classifier-driven Existing(id) or New{label} posts at
        // the room root just like `general`. The 2026-05-04 trace where the
        // classifier auto-spawned topic_id=5 ("basement camera art") and
        // hid the reply behind a thread is the bug this prevents.
        let classification = topic_classifier::classify(
            self.classifier_llm.clone(),
            trimmed,
            &active,
            general_id,
        )
        .await;

        match classification {
            Classification::Existing(id) => {
                let topic = active.iter().find(|t| t.id == id).cloned().unwrap_or(general);
                let _ = self.memory.store.touch_topic(topic.id).await;
                TopicContext {
                    topic_id: topic.id,
                    thread_root: None,
                    needs_root_persist: false,
                }
            }
            Classification::New { label } => {
                match self.memory.store.create_topic(channel_id, &label, persona).await {
                    Ok(t) => {
                        info!("Created new topic id={} label={:?}", t.id, t.label);
                        TopicContext {
                            topic_id: t.id,
                            thread_root: None,
                            needs_root_persist: false,
                        }
                    }
                    Err(e) => {
                        warn!("Failed to create new topic ({label}): {e:?} — falling back to general");
                        TopicContext {
                            topic_id: general_id,
                            thread_root: None,
                            needs_root_persist: false,
                        }
                    }
                }
            }
        }
    }

    async fn handle_message(&self, mut msg: IncomingMessage) {
        let body = msg.body.trim();

        // Attachments with no caption are fine, but pure-empty text messages are not
        if body.is_empty()
            && msg.image_data.is_none()
            && msg.audio_data.is_none()
            && msg.file_data.is_none()
        {
            return;
        }

        // Mid-task steering: if a turn is already running on this channel, a new
        // message is either a steer for it or a brand-new request. `!stop` /
        // `!cancel` hard-stop the running turn; otherwise a fast classifier
        // decides steer-vs-new. Non-steers fall through to a normal (concurrent)
        // turn, exactly as before.
        if !body.is_empty() {
            let lc = body.to_ascii_lowercase();
            let is_stop = lc == "!stop" || lc == "!cancel";
            let active = self.steer_active(&msg.channel_id);
            if is_stop {
                if active && self.push_steer(&msg.channel_id, SteerMsg::Stop) {
                    self.react(&msg, "\u{1F6D1}").await; // 🛑
                } else {
                    self.reply(&msg, "Nothing's running right now.", None).await;
                }
                return;
            }
            // Never treat a command (`!bg-cancel`, `!status`, …) as a natural-
            // language steer — commands always go through normal dispatch.
            if active && !body.starts_with('!') && self.classify_is_steer(body).await {
                if self.push_steer(&msg.channel_id, SteerMsg::Inject(body.to_string())) {
                    info!(
                        "[{}] steering in-flight turn on {} from {}",
                        msg.transport, msg.channel_id, msg.sender
                    );
                    self.react(&msg, "\u{1F440}").await; // 👀
                    return;
                }
                // Turn ended between the check and the push → fall through to a normal turn.
            }
        }

        let t_total = Instant::now();

        // If the message has an image, describe it with the vision LLM
        let effective_body = if let Some(ref image_bytes) = msg.image_data {
            info!("[{}] Image from {} in {} ({} bytes, caption: {:?})",
                msg.transport, msg.sender, msg.channel_id, image_bytes.len(),
                if body.is_empty() { None } else { Some(body) });

            // React with 👁 while processing vision
            let eye_reaction = self.react(&msg, "\u{1F441}\u{FE0F}").await;

            let question = if body.is_empty() || body.ends_with(".jpg") || body.ends_with(".png") || body.ends_with(".jpeg") || body.ends_with(".webp") {
                "Describe this image in detail. What do you see?".to_string()
            } else {
                body.to_string()
            };

            let t_vision = Instant::now();
            let description = match self.llm.describe_image(image_bytes, &question).await {
                Ok(desc) => desc,
                Err(e) => {
                    error!("Vision LLM error: {e:?}");
                    if let Some(rid) = eye_reaction {
                        self.unreact(&msg, &rid).await;
                    }
                    // Vision failure happens before topic resolution; the apology
                    // lands at the channel root, which is acceptable for an error path.
                    self.reply(&msg, "Sorry, I couldn't process that image.", None).await;
                    return;
                }
            };
            info!("⏱ Vision describe: {:?}", t_vision.elapsed());

            // Remove eye reaction
            if let Some(rid) = eye_reaction {
                self.unreact(&msg, &rid).await;
            }

            // Persist the bytes so tools (imagine, shell) can retrieve them by path.
            let upload_path = self.save_upload(&msg.channel_id, image_bytes);
            let path_hint = match &upload_path {
                Some(p) => format!(" (local file: {})", p.display()),
                None => String::new(),
            };

            // Build effective body: image description + user's question if any.
            // With no caption, nudge the model to open with a short conversational
            // "I see X, what would you like to do with it?" hook.
            if body.is_empty() || body.ends_with(".jpg") || body.ends_with(".png") || body.ends_with(".jpeg") || body.ends_with(".webp") {
                format!(
                    "[User sent an image{path_hint}]\n\
                     Image description: {description}\n\
                     [Open your reply with a short, natural acknowledgment of what you see \
                     — one sentence, e.g. \"I see an image of …\" — then ask what they'd \
                     like to do with it (describe it in more detail, generate a variation \
                     via imagine, or something else). Don't dump the full description unless asked.]"
                )
            } else {
                format!("[User sent an image with message: \"{body}\"{path_hint}]\nImage description: {description}")
            }
        } else if let Some(ref audio_bytes) = msg.audio_data {
            info!("[{}] Audio from {} in {} ({} bytes, caption: {:?})",
                msg.transport, msg.sender, msg.channel_id, audio_bytes.len(),
                if body.is_empty() { None } else { Some(body) });

            // React with 🎧 while transcribing
            let headphones_reaction = self.react(&msg, "\u{1F3A7}").await;

            let upload_path = self.save_audio_upload(&msg.channel_id, audio_bytes);
            let path_hint = match &upload_path {
                Some(p) => format!(" (local file: {})", p.display()),
                None => String::new(),
            };
            let size = Self::format_bytes(audio_bytes.len());

            // Auto-transcribe the audio so the LLM can respond to what was said.
            let transcript = match (self.transcribe.as_ref(), upload_path.as_ref()) {
                (Some(tt), Some(p)) => {
                    let t_stt = Instant::now();
                    let result = tt.transcribe_path(&p.to_string_lossy(), None).await;
                    info!("⏱ Audio transcribe: {:?}", t_stt.elapsed());
                    match result {
                        Ok(t) if !t.is_empty() => Some(t),
                        Ok(_) => {
                            warn!("Transcription returned empty text");
                            None
                        }
                        Err(e) => {
                            error!("Transcription error: {e:?}");
                            None
                        }
                    }
                }
                (None, _) => {
                    warn!("Audio received but transcribe tool is not configured");
                    None
                }
                (_, None) => {
                    warn!("Audio received but upload path is unavailable — skipping transcription");
                    None
                }
            };

            // Remove the headphones reaction
            if let Some(rid) = headphones_reaction {
                self.unreact(&msg, &rid).await;
            }

            match (transcript, body.is_empty()) {
                (Some(t), true) => format!(
                    "[User sent an audio message ({size}){path_hint}]\n\
                     Transcript: \"{t}\""
                ),
                (Some(t), false) => format!(
                    "[User sent an audio message ({size}) with caption: \"{body}\"{path_hint}]\n\
                     Transcript: \"{t}\""
                ),
                (None, true) => format!(
                    "[User uploaded an audio file ({size}){path_hint}. \
                     Transcription failed or returned nothing. \
                     Let them know and ask what they'd like you to do with it.]"
                ),
                (None, false) => format!(
                    "[User uploaded an audio file ({size}) with caption: \"{body}\"{path_hint}. \
                     Transcription failed or returned nothing. \
                     Treat the caption as their instruction if it's actionable; \
                     otherwise ask what they'd like you to do with it.]"
                ),
            }
        } else if let Some(ref attachment) = msg.file_data {
            info!(
                "[{}] File from {} in {}: {} ({} bytes, mime={:?}, hint={})",
                msg.transport,
                msg.sender,
                msg.channel_id,
                attachment.filename,
                attachment.bytes.len(),
                attachment.mime_type,
                attachment.kind_hint,
            );

            let upload_path = self.save_file_upload(
                &msg.channel_id,
                &attachment.filename,
                &attachment.bytes,
            );
            let path_hint = match &upload_path {
                Some(p) => format!(" (local file: {})", p.display()),
                None => String::new(),
            };
            let label = Self::classify_file(
                attachment.mime_type.as_deref(),
                &attachment.filename,
                &attachment.bytes,
            );
            let size = Self::format_bytes(attachment.bytes.len());
            let mime_str = attachment
                .mime_type
                .clone()
                .unwrap_or_else(|| "unknown".to_string());

            if body.is_empty() {
                format!(
                    "[User uploaded a {label} \"{name}\" ({size}, mime: {mime_str}){path_hint}. \
                     Make a best effort to understand this file before replying: \
                     delegate to the `agent` tool and ask it to run a quick, safe shell \
                     probe to peek at the contents — e.g. `file {path_shell}`, \
                     `head -c 4096 {path_shell}`, `pdftotext -l 1 -layout {path_shell} -`, \
                     `unzip -l {path_shell}`, `ffprobe -v error -show_format -show_streams {path_shell}`, \
                     `exiftool {path_shell}` — whichever fits the type. Keep the probe short. \
                     If you get something useful, open your reply with a short, natural \
                     acknowledgment like \"I see a {label} about …, what would you like to do with it?\" \
                     (describe it, summarize, extract text, convert, etc.). If the probe fails \
                     or yields nothing useful, just acknowledge the file type and ask what \
                     they'd like you to do with it. Don't dump raw output unless asked.]",
                    name = attachment.filename,
                    path_shell = upload_path
                        .as_ref()
                        .map(|p| format!("\"{}\"", p.display()))
                        .unwrap_or_else(|| "<no path>".to_string()),
                )
            } else {
                format!(
                    "[User uploaded a {label} \"{name}\" ({size}, mime: {mime_str}) \
                     with message: \"{body}\"{path_hint}. \
                     Treat the message as their instruction. If you need to inspect the \
                     file to answer, delegate to the `agent` tool (shell access is available).]",
                    name = attachment.filename,
                )
            }
        } else {
            info!("[{}] Message from {} in {}: {}", msg.transport, msg.sender, msg.channel_id, body);
            body.to_string()
        };

        // Command dispatch — bypasses topic resolution to keep `!ping`-class
        // commands cheap. Command replies always land at the channel root.
        if effective_body.starts_with('!') {
            if let Some(reply) = self.handle_command(&effective_body, &msg.channel_id, &msg.sender).await {
                // Log command replies — they bypass the LLM, so they're otherwise
                // absent from context/replay logs (made "check the !context output"
                // impossible). Truncated; data/logs is local + gitignored.
                let cmd_name = effective_body.split_whitespace().next().unwrap_or("");
                let preview: String = reply.chars().take(600).collect();
                info!("Command {cmd_name} → reply ({} chars): {preview}", reply.len());
                self.reply(&msg, &reply, None).await;
                return;
            }
        }

        // Deterministic persona-overlay drop. The `identity` tool's `clear` is
        // unreliable while the model is *wearing* a persona — it tends to agree
        // "I'm myself again" in-character without ever calling the tool, so the
        // overlay sticks (this is what kept Kal-El alive across many "be
        // yourself" requests). Catch the natural drop phrases here and clear the
        // overlay directly — only when one is actually active and only for an
        // admin (the persona is owner-controlled).
        if let Some(name) = crate::tools::identity::active_persona_name(&self.memory).await {
            if crate::tools::identity::is_drop_persona_phrase(&effective_body) {
                let role = crate::tools::agent::resolve_role(&self.user_registry, &msg.sender).await;
                if crate::tools::agent::role_allows(&role, "identity") {
                    match crate::tools::identity::clear_active_persona(&self.memory).await {
                        Ok(_) => info!("Persona overlay '{name}' cleared deterministically by {}", msg.sender),
                        Err(e) => warn!("Deterministic persona clear failed: {e}"),
                    }
                    self.reply(&msg, &format!("Dropping the {name} act — I'm Muninn again."), None).await;
                    return;
                }
            }
        }

        // Deterministic radio-host toggle. Same rationale as the persona drop:
        // Qwen answers "¡claro, soy tu locutor!" in-character instead of calling
        // the `music` `dj` action, so the mode never actually flips. Catch the
        // intent here and drive the music tool directly (it resolves the target
        // player from the speaker's room and toggles DjState). Role-gated like
        // any music command; the tool itself reports if DJ mode is disabled.
        if let Some(turn_on) = radio_host_intent(&effective_body) {
            let role = crate::tools::agent::resolve_role(&self.user_registry, &msg.sender).await;
            if crate::tools::agent::role_allows(&role, "music") {
                let args = if turn_on {
                    serde_json::json!({ "action": "dj" })
                } else {
                    serde_json::json!({ "action": "dj", "direction": "off" })
                };
                let ctx = ToolContext {
                    sender: msg.sender.clone(),
                    channel_id: msg.channel_id.clone(),
                    topic_id: None,
                    room: self.device_registry.by_id(&msg.channel_id).map(|d| d.room.clone()),
                    on_progress: None,
                    prefer_quality: false,
                };
                match self.tools.execute("music", &args.to_string(), &ctx).await {
                    Ok(reply) => {
                        info!("Radio-host intent → music dj ({}) by {}", if turn_on { "on" } else { "off" }, msg.sender);
                        self.reply(&msg, &reply, None).await;
                        return;
                    }
                    // Fall through to the LLM only if the tool genuinely errored.
                    Err(e) => warn!("Deterministic radio-host toggle failed: {e}"),
                }
            }
        }

        // Unknown-speaker branch (M3a). Voice transport sets sender="unknown"
        // when pyannote_id is absent or unmatched. Unknowns get an ephemeral
        // RAM-only session — never touches the memory DB, never gets a topic,
        // never logs to messages. Tool surface restriction comes for free
        // from the M1d role gate (role_allows("unknown", …)).
        if msg.sender == "unknown" {
            self.handle_unknown_message(&msg, effective_body, t_total).await;
            return;
        }

        // Persona overlay (set via the `identity` tool, persisted in runtime_kv).
        // Apply it on the authenticated path when the transport didn't already
        // supply an addendum — an explicit ephemeral voice persona ("hey Butler")
        // sets its own and wins for its session. This is what makes "identify as
        // Kal-El" stick across chat + voice until cleared. Reuses the existing
        // per-turn addendum channel (see llm.rs `persona_priming_pair`).
        if msg.system_prompt_addendum.is_none() {
            if let Some(persona) = crate::tools::identity::active_persona_prompt(&self.memory).await {
                msg.system_prompt_addendum = Some(persona);
            }
        }

        // Resolve which topic this message belongs to. Done up front so every
        // downstream send/log gets the right routing. Uses the user's raw caption
        // for classification (the synthetic "[User sent an image...]" effective
        // body would over-bias the classifier toward "image / file" topic labels).
        let t_topic = Instant::now();
        let mut topic_ctx = self.resolve_topic(&msg, body).await;
        info!("⏱ Topic resolve: {:?} (topic_id={}, thread_root={:?}, needs_persist={})",
            t_topic.elapsed(), topic_ctx.topic_id, topic_ctx.thread_root, topic_ctx.needs_root_persist);

        // Background dispatch: if the user prefixed `!bg ` or the body trips the
        // long-task heuristic, fork the rest of the pipeline into a tokio task
        // so subsequent messages aren't queued behind a 60-90s sub-agent run.
        // The originating handle_message returns immediately after sending an
        // ack notice. See project_muninn_subagent_isolation.md.
        let (effective_body, bg_handle) = self.maybe_dispatch_background(
            &msg, effective_body, &mut topic_ctx,
        ).await;
        if let Some(handle) = bg_handle {
            info!("Backgrounded as task #{} — handle_message returning early", handle);
            return;
        }

        // Foreground path — same pipeline as the bg path runs in its own task,
        // just with bg_id=None so the cancellation gate is a no-op.
        let _ = self
            .process_message_post_topic(&msg, effective_body, body.to_string(), topic_ctx, t_total, None)
            .await;
    }

    /// Handle a message from an unrecognized speaker (sender="unknown",
    /// always voice today). M3a: ephemeral session, RAM-only context,
    /// privacy-guard system prompt, single-shot LLM call (no multi-round
    /// tool loop). M3b layers the onboarding state machine on top — runs as
    /// a parallel track that nudges the system prompt when it's time to ask
    /// for a name, and watches the user's reply when one was asked.
    /// Tool surface is already restricted by the M1d role gate in
    /// `agent.rs::role_allows("unknown", …)` — chit-chat + weather only,
    /// no household state, no memory, no actions.
    async fn handle_unknown_message(
        &self,
        msg: &IncomingMessage,
        effective_body: String,
        t_total: Instant,
    ) {
        info!(
            "[ephemeral] unknown speaker on device={} ({} bytes): {}",
            msg.channel_id,
            effective_body.len(),
            truncate_for_log(&effective_body, 120),
        );

        // Audit: every unknown turn lands one row. Failures are warn-logged
        // and swallowed — we never deny service because the audit log is
        // unhappy. (M3c, project_wake_word_free_voice.)
        if let Err(e) = self.auth_events.record(crate::identity::AuthEvent {
            device_id: msg.channel_id.clone(),
            event_type: crate::identity::AuthEventType::UnknownEncounter,
            pyannote_id: None,
            pyannote_confidence: None,
            claimed_name: None,
            matched_user_id: None,
            transcript_preview: Some(effective_body.clone()),
        }).await {
            warn!("[audit] failed to record unknown_encounter for {}: {e:?}", msg.channel_id);
        }

        // ── Append turn + run onboarding state machine ────────────────
        // Hold the session lock through state evaluation so the snapshot
        // we use to build the LLM request is consistent with what we
        // record for the next turn.
        let session_arc = self.ephemeral_sessions
            .get_or_create(&msg.channel_id)
            .await;

        // Pull what we need to feed the LLM and free the lock before any
        // network I/O — extraction, registry lookup, LLM, /speak all do
        // awaits, and we want the next inbound on this device to go
        // straight to a fresh lock acquire if it lands during our turn.
        let (turns, system_prompt, captured_name) = {
            let mut session = session_arc.lock().await;

            session.last_activity = std::time::Instant::now();
            session.turns.push_back(crate::sessions::Turn {
                role: "user".to_string(),
                content: effective_body.clone(),
            });
            // Bound at 16 (8 pairs) — same ceiling as EphemeralSessionStore::new.
            while session.turns.len() > 16 {
                session.turns.pop_front();
            }

            // If the LAST state was AskedName, the current user turn is
            // the candidate name. Try extraction here so the state
            // transition lands BEFORE we build the system prompt.
            let mut captured: Option<String> = None;
            let mut asked_this_turn = false;
            if matches!(
                session.onboarding,
                crate::onboarding::OnboardingState::AskedName
            ) {
                if let Some(name) = crate::onboarding::extract_name(&effective_body) {
                    info!(
                        "[onboarding] device={} captured name='{}'",
                        msg.channel_id, name
                    );
                    session.onboarding = crate::onboarding::OnboardingState::NameCaptured(name.clone());
                    captured = Some(name);
                } else {
                    debug!(
                        "[onboarding] device={} AskedName but no name extracted from reply",
                        msg.channel_id,
                    );
                }
            }

            // Otherwise — should we ask this turn?
            if matches!(
                session.onboarding,
                crate::onboarding::OnboardingState::NotStarted
            ) && crate::onboarding::should_ask_name(
                &session.onboarding,
                session.turns.len(),
                &effective_body,
            ) {
                info!(
                    "[onboarding] device={} trigger fired → AskedName (turn_count={})",
                    msg.channel_id,
                    session.turns.len(),
                );
                session.onboarding = crate::onboarding::OnboardingState::AskedName;
                asked_this_turn = true;
            }

            // Audit the two atomic transitions while still under the lock —
            // we want them ordered correctly relative to the user turn we
            // just appended. record() acquires its own DB mutex, never the
            // session mutex, so no deadlock.
            if asked_this_turn {
                if let Err(e) = self.auth_events.record(crate::identity::AuthEvent {
                    device_id: msg.channel_id.clone(),
                    event_type: crate::identity::AuthEventType::NameAsked,
                    pyannote_id: None,
                    pyannote_confidence: None,
                    claimed_name: None,
                    matched_user_id: None,
                    transcript_preview: Some(effective_body.clone()),
                }).await {
                    warn!("[audit] name_asked record failed for {}: {e:?}", msg.channel_id);
                }
            }
            if let Some(ref name) = captured {
                if let Err(e) = self.auth_events.record(crate::identity::AuthEvent {
                    device_id: msg.channel_id.clone(),
                    event_type: crate::identity::AuthEventType::NameCaptured,
                    pyannote_id: None,
                    pyannote_confidence: None,
                    claimed_name: Some(name.clone()),
                    matched_user_id: None,
                    transcript_preview: Some(effective_body.clone()),
                }).await {
                    warn!("[audit] name_captured record failed for {}: {e:?}", msg.channel_id);
                }
            }

            let onb_addendum = crate::onboarding::system_prompt_addendum(&session.onboarding);
            // Persona addendum is NOT mixed into the system prompt — it goes
            // through the user-role priming pair in `llm::persona_priming_pair`
            // (see comment on `LlmClient::build_system_prompt`).
            let system_prompt = if onb_addendum.is_empty() {
                EPHEMERAL_SYSTEM_PROMPT.to_string()
            } else {
                format!("{EPHEMERAL_SYSTEM_PROMPT}{onb_addendum}")
            };
            let turns: Vec<crate::sessions::Turn> = session.turns.iter().cloned().collect();
            (turns, system_prompt, captured)
        };

        // ── Side-effects of NameCaptured (impersonation check + approval) ──
        // Run AFTER releasing the session lock so the registry lookup and
        // (future) Matrix DM don't block the next inbound on this device.
        // The state has already been mutated to NameCaptured(name); here we
        // promote it further to ClaimedKnownName or AwaitingApproval based
        // on whether the name matches a known display_name.
        if let Some(name) = captured_name.as_deref() {
            let (claimed_known, matched_user_id) = match self.user_registry.by_display_name_ci(name).await {
                Ok(Some(u)) => {
                    warn!(
                        "[onboarding] device={} name='{}' matches existing user_id={} \
                         — IMPERSONATION suspected; Matrix DM approval lands when wired",
                        msg.channel_id, name, u.user_id,
                    );
                    (true, Some(u.user_id))
                }
                Ok(None) => {
                    info!(
                        "[onboarding] device={} name='{}' is new — would DM the owner for \
                         enrollment approval (cross-channel approval flow stubbed)",
                        msg.channel_id, name,
                    );
                    (false, None)
                }
                Err(e) => {
                    warn!("[onboarding] registry lookup for '{name}' failed: {e:?} — \
                          treating as new");
                    (false, None)
                }
            };

            // Audit the resolved transition. ClaimedKnown is the
            // higher-stakes one; the new-person path lands as
            // EnrollmentRequested with matched_user_id=None.
            let event_type = if claimed_known {
                crate::identity::AuthEventType::ClaimedKnown
            } else {
                crate::identity::AuthEventType::EnrollmentRequested
            };
            if let Err(e) = self.auth_events.record(crate::identity::AuthEvent {
                device_id: msg.channel_id.clone(),
                event_type,
                pyannote_id: None,
                pyannote_confidence: None,
                claimed_name: Some(name.to_string()),
                matched_user_id: matched_user_id.clone(),
                transcript_preview: None,
            }).await {
                warn!("[audit] {} record failed for {}: {e:?}", event_type.as_str(), msg.channel_id);
            }

            // Re-acquire to update state. Brief lock — no awaits inside.
            let mut session = session_arc.lock().await;
            session.onboarding = if claimed_known {
                crate::onboarding::OnboardingState::ClaimedKnownName(name.to_string())
            } else {
                crate::onboarding::OnboardingState::AwaitingApproval {
                    name: name.to_string(),
                    claimed_known: false,
                }
            };
        }
        // Build the request: privacy-guard system prompt + the session's
        // turn buffer. No memories, no conversation summary, no per-channel
        // recent-message lookup — all of those would leak persistent state.
        let mut messages: Vec<serde_json::Value> = Vec::with_capacity(turns.len() + 3);
        messages.push(serde_json::json!({
            "role": "system",
            "content": system_prompt,
        }));
        messages.extend(crate::llm::LlmClient::persona_priming_pair(
            msg.system_prompt_addendum.as_deref(),
        ));
        for t in &turns {
            messages.push(serde_json::json!({
                "role": t.role,
                "content": t.content,
            }));
        }

        // Role-filtered for the unknown sender: only `agent` + the always-on
        // utilities (weather/calculate/transcribe/progress) survive — music and
        // home_* stay invisible, same lockdown as before flattening.
        let tool_defs = self.visible_tool_defs(&msg.sender).await;
        let tools_param = if tool_defs.is_empty() { None } else { Some(tool_defs.clone()) };

        let t_llm = Instant::now();
        let result = self.llm.send_request_raw(messages, tools_param, Some(false)).await;
        info!("⏱ [ephemeral] LLM call: {:?}", t_llm.elapsed());

        let reply_text = match result {
            Ok(crate::llm::ChatResult::Reply(text)) => text,
            Ok(crate::llm::ChatResult::ToolCalls { calls, .. }) => {
                // Single tool round for unknowns. The agent tool's role
                // filter handles the actual restriction; whatever it returns
                // is what we reply with. No second LLM call to "wrap up" —
                // brevity is part of the unknown contract.
                let tool_ctx = ToolContext {
                    sender: msg.sender.clone(),
                    channel_id: msg.channel_id.clone(),
                    topic_id: None,
                    room: self.device_registry.by_id(&msg.channel_id).map(|d| d.room.clone()),
                    on_progress: None,
                    prefer_quality: false,
                };
                let mut combined = String::new();
                for call in calls {
                    let tool_name = call.function.name.clone();
                    let args = call.function.arguments.clone();
                    let t_tool = Instant::now();
                    match self.execute_gated(&tool_name, &args, &tool_ctx).await {
                        Ok(out) => {
                            info!(
                                "⏱ [ephemeral] tool {}: {:?}",
                                tool_name, t_tool.elapsed()
                            );
                            if !combined.is_empty() { combined.push('\n'); }
                            combined.push_str(&out);
                        }
                        Err(e) => {
                            warn!("[ephemeral] tool {} failed: {e:?}", tool_name);
                        }
                    }
                }
                if combined.is_empty() {
                    "Sorry, I can't help with that.".to_string()
                } else {
                    combined
                }
            }
            Err(e) => {
                error!("[ephemeral] LLM error: {e:?}");
                self.reply(msg, "Sorry, something went wrong.", None).await;
                return;
            }
        };

        // Append the assistant turn to the session BEFORE sending so the
        // session reflects what we said even if the transport fails.
        self.ephemeral_sessions
            .append_turn(&msg.channel_id, "assistant", &reply_text)
            .await;

        self.reply(msg, &reply_text, None).await;

        info!(
            "⏱ [ephemeral] turn complete: {:?} (sessions live: {})",
            t_total.elapsed(),
            self.ephemeral_sessions.len().await,
        );
    }

    /// Decide whether this turn should run in the background, and if so,
    /// fork the rest of the pipeline into a tokio task and return Some(id).
    /// Returns the (possibly-modified effective_body, Option<bg_handle>).
    ///
    /// On bg dispatch:
    /// - Strips an explicit `!bg ` prefix from the body so the heuristic's
    ///   trigger doesn't reach the LLM as a literal directive.
    /// - Sends a "👍 working on it" m.notice synchronously and uses ITS event
    ///   id as the topic's thread root if the topic was brand-new (otherwise
    ///   the bg task's eventual reply would float at the room root).
    /// - Persists a row in background_tasks so `!bg-list` and `!bg-cancel`
    ///   can see the work.
    /// - tokio::spawn the heavy lifting.
    async fn maybe_dispatch_background(
        &self,
        msg: &IncomingMessage,
        effective_body: String,
        topic_ctx: &mut TopicContext,
    ) -> (String, Option<String>) {
        // Detection: explicit `!bg ` prefix wins; otherwise heuristic must hit.
        let raw_body = msg.body.trim();
        let explicit = raw_body.starts_with("!bg ") || raw_body == "!bg";
        let heuristic = BG_TRIGGER_RE.is_match(raw_body);

        if !explicit && !heuristic {
            return (effective_body, None);
        }

        // Strip the `!bg ` directive from the user-visible body so the LLM doesn't
        // see "!bg" as a token. effective_body may have been wrapped (image/audio
        // attachment templates), so rebuild from raw body when explicit.
        let cleaned_effective = if explicit {
            // For attachment-bearing messages we don't try to thread "!bg" through
            // the synthetic template — caption-only stripping is good enough.
            let stripped = raw_body
                .strip_prefix("!bg ")
                .unwrap_or(raw_body)
                .trim()
                .to_string();
            if stripped.is_empty() {
                effective_body
            } else if msg.image_data.is_none()
                && msg.audio_data.is_none()
                && msg.file_data.is_none()
            {
                stripped
            } else {
                effective_body
            }
        } else {
            effective_body
        };

        // Name from the human request (strip the `!bg ` directive first), so the
        // handle reflects the task rather than an opaque hash.
        let name_source = raw_body.strip_prefix("!bg ").unwrap_or(raw_body);
        let bg_id = gen_bg_name(name_source);
        info!(
            "Backgrounding turn (id={}, explicit={}, heuristic={}, body_len={})",
            bg_id,
            explicit,
            heuristic,
            cleaned_effective.len()
        );

        // Send the ack notice. Use the resulting event id as the topic root if
        // we don't have one yet — this is the user's anchor for the eventual
        // reply (and what `!bg-cancel` shows in `!bg-list`).
        let ack = format!(
            "👍 Working on it in the background as `{bg_id}`. I'll post the result here when done.\nSay `!stop`, or `!bg-cancel {bg_id}`, to actually halt it (stops the work, not just the result)."
        );
        let ack_eid = if let Some(transport) = self.transports.get(&msg.transport) {
            transport
                .send_notice(&msg.channel_id, &ack, topic_ctx.thread_root.as_deref())
                .await
                .ok()
        } else {
            None
        };

        // If this is a brand-new topic, anchor it on the ack notice. Without this,
        // every progress notice + the eventual reply from the bg task would land
        // at the room root because thread_root_event_id is still None.
        if topic_ctx.needs_root_persist {
            if let Some(eid) = ack_eid.clone() {
                if let Err(e) = self.memory.store.set_topic_thread_root(topic_ctx.topic_id, &eid).await {
                    warn!("bg dispatch: failed to persist topic thread root: {e:?}");
                } else {
                    topic_ctx.thread_root = Some(eid);
                    topic_ctx.needs_root_persist = false;
                }
            }
        }

        // Persist a tracking row. Best-effort — if this fails the task still runs.
        if let Err(e) = self
            .memory
            .store
            .insert_background_task(
                &bg_id,
                &msg.channel_id,
                Some(topic_ctx.topic_id),
                &msg.sender,
                raw_body,
            )
            .await
        {
            warn!("bg dispatch: failed to persist background_tasks row: {e:?}");
        }

        // Spawn the actual work. Cloning self is shallow (every field is Arc/Copy),
        // so the spawned task owns its own snapshot of the bot state.
        let bot = self.clone();
        let msg_clone = msg.clone();
        let body_for_topic = msg.body.trim().to_string();
        let effective_for_run = cleaned_effective.clone();
        let topic_ctx_for_run = topic_ctx.clone();
        let bg_id_for_run = bg_id.clone();
        tokio::spawn(async move {
            // Cap concurrent bg runs. fair-Semaphore queueing is fine: the
            // ack notice already promised a result, just maybe a delayed one.
            let _permit = match bot.bg_semaphore.acquire().await {
                Ok(p) => p,
                Err(_) => {
                    warn!("bg dispatch: semaphore closed");
                    return;
                }
            };

            // Re-check cancellation BEFORE running. The user might have hit
            // `!bg-cancel` between the dispatch and the permit acquire (e.g.
            // when the bg pool is saturated).
            if let Ok(Some(row)) = bot.memory.store.get_background_task(&bg_id_for_run).await {
                if row.status == "cancelled" {
                    info!("bg #{}: cancelled before start; skipping", bg_id_for_run);
                    let _ = bot.memory.store.finish_background_task(&bg_id_for_run, "cancelled", None).await;
                    return;
                }
            }

            let t_total = Instant::now();
            let result = bot
                .process_message_post_topic(
                    &msg_clone,
                    effective_for_run,
                    body_for_topic,
                    topic_ctx_for_run,
                    t_total,
                    Some(&bg_id_for_run),
                )
                .await;

            let (status, err): (&str, Option<String>) = match result {
                Ok(()) => ("done", None),
                Err(e) => {
                    warn!("bg #{} failed: {e:?}", bg_id_for_run);
                    ("error", Some(format!("{e}")))
                }
            };
            if let Err(e) = bot
                .memory
                .store
                .finish_background_task(&bg_id_for_run, status, err.as_deref())
                .await
            {
                warn!("bg #{}: failed to mark finished ({}): {e:?}", bg_id_for_run, status);
            }
        });

        (cleaned_effective, Some(bg_id))
    }

    /// The post-topic-resolution pipeline: log + build context, call LLM, run
    /// the tool loop, log the response, and post the reply. Extracted from
    /// `handle_message` so the bg path can call into the exact same pipeline
    /// without duplicating the code. `bg_id` is Some only for backgrounded
    /// runs — used to short-circuit the final post if the user cancelled
    /// while the work was in flight.
    async fn process_message_post_topic(
        &self,
        msg: &IncomingMessage,
        effective_body: String,
        _body: String,
        topic_ctx: TopicContext,
        t_total: Instant,
        bg_id: Option<&str>,
    ) -> anyhow::Result<()> {
        let is_new_user = self.memory.is_new_user(&msg.sender).await;
        if is_new_user {
            info!("New user detected: {} — will bootstrap", msg.sender);
        }

        // --- Model routing (FAST Gemma :30124 vs QUALITY Qwen :30123) ---
        // Strip an explicit `!deep`/`!q` marker so the model never sees it, then
        // escalate to QUALITY on an explicit phrase OR a code/research/analysis
        // domain; otherwise stay FAST. Heavy tools pin quality internally. Inert
        // when [llm] fast_url is unset (fast_llm == llm).
        let (effective_body, explicit_q) = strip_quality_marker(&effective_body);
        // NOTE: persona voice turns were briefly pinned to QUALITY (Qwen) to fix
        // Santa hallucinating facts under roleplay — but that was a misdiagnosis.
        // The real cause was CONTEXT POISONING: a channel full of prior no-tool
        // "199 days" answers made BOTH tiers few-shot-copy the wrong number
        // instead of calling `calculate`, and Qwen only added 14-28s of latency.
        // Reverted — persona turns stay FAST; a clean context lets Gemma call
        // tools normally (proven on the Matrix path).
        let prefer_quality = explicit_q || route_prefer_quality(&effective_body);
        if prefer_quality {
            let reason = if explicit_q {
                "explicit"
            } else if ROUTE_QUALITY_DESTRUCTIVE_RE.is_match(&effective_body) {
                "destructive"
            } else {
                "domain"
            };
            info!("🧠 Routing turn → QUALITY tier (Qwen) [{reason}]");
        }

        // 1. [SYNC READ] Log user message + build context
        let t_mem = Instant::now();
        let mut context = match self.memory.log_and_build_context(
            &msg.channel_id,
            &msg.sender,
            &effective_body,
            Some(topic_ctx.topic_id),
        ).await {
            Ok(ctx) => ctx,
            Err(e) => {
                error!("Memory error: {e:?}");
                self.reply(msg, "Sorry, I had a memory issue processing that.", topic_ctx.thread_root.as_deref()).await;
                return Err(anyhow::anyhow!("memory error: {e}"));
            }
        };
        info!("⏱ Memory context: {:?}", t_mem.elapsed());

        // Optional query-aware memory gate (CC's "which to attach" discriminator).
        // Filters retrieved candidates to those relevant to THIS message before
        // injection. Off by default; fails open (keeps all) on any classifier error.
        if self.memory.memory_slicer_enabled() && context.memories.len() > 1 {
            let t_slice = Instant::now();
            let before = context.memories.len();
            context.memories = crate::memory::memory_slicer::slice(
                &self.classifier_llm,
                &effective_body,
                &context.memories,
            )
            .await;
            info!(
                "⏱ Memory slice: {}/{} kept in {:?}",
                context.memories.len(),
                before,
                t_slice.elapsed()
            );
        }

        let memories = if is_new_user {
            let mut mems = context.memories.clone();
            mems.insert(0, format!(
                "[BOOTSTRAP] This is the very first interaction with user '{}'. \
                 Introduce yourself warmly. Ask what they'd like to call you \
                 (your default name is Muninn but they can pick any name). \
                 Ask their name and preferred language. Keep it brief and friendly — \
                 don't overwhelm them. Their preferences will be remembered automatically.",
                msg.sender,
            ));
            mems
        } else {
            context.memories.clone()
        };

        let _typing = self.start_typing_loop(msg);

        // Resolve sender → canonical user_id → cached dialectic profile (v0.12
        // Honcho-lite). Mxid resolution mirrors the voice-routing chain above
        // (Matrix mxid first, then bare user_id). Missing profile → no block
        // injected — system prompt falls back to its pre-v0.12 shape.
        //
        // When [memory] profile_slicer_enabled = true, ask classifier_llm
        // (odin-small in prod) to pick the slice of the profile most relevant
        // to *this* incoming message — Honcho's query-aware injection. Slicer
        // failure falls back to the full profile; slicer "nothing relevant"
        // verdict skips injection entirely.
        let about_user: Option<String> = {
            let canonical = match self.user_registry.by_matrix_mxid(&msg.sender).await {
                Ok(Some(u)) => Some(u.user_id),
                _ => match self.user_registry.by_id(&msg.sender).await {
                    Ok(Some(u)) => Some(u.user_id),
                    _ => None,
                },
            };
            let full = match canonical {
                Some(uid) => self.memory.get_user_profile(&uid).await,
                None => None,
            };
            match full {
                Some(profile) => {
                    let policy = self.memory.slicer_policy();
                    if policy.enabled {
                        let t_slice = Instant::now();
                        match crate::memory::profile_slicer::slice(
                            &self.classifier_llm,
                            &profile,
                            &effective_body,
                            policy.max_chars,
                        )
                        .await
                        {
                            Ok(Some(sliced)) => {
                                info!("⏱ Profile slice ({} chars): {:?}", sliced.chars().count(), t_slice.elapsed());
                                Some(sliced)
                            }
                            Ok(None) => {
                                debug!("Profile slicer: no relevant slice — omitting profile this turn");
                                None
                            }
                            Err(e) => {
                                warn!("Profile slicer failed ({e:?}) — using full profile");
                                Some(profile)
                            }
                        }
                    } else {
                        Some(profile)
                    }
                }
                None => None,
            }
        };

        // Role-filtered: the main LLM now sees the flattened hot tools directly
        // (lever A), so they must be gated here exactly as the sub-agent gates
        // them — a guest/unknown never sees music/home_*.
        let tool_defs = self.visible_tool_defs(&msg.sender).await;
        let transport = self.transports.get(&msg.transport).cloned();
        let can_stream = transport.as_ref().is_some_and(|t| t.supports_streaming());

        let tool_ctx = {
            let channel_id = msg.channel_id.clone();
            let progress_thread_root = topic_ctx.thread_root.clone();
            let progress_transport = transport.clone();
            let on_progress: Option<crate::tools::ProgressCallback> = progress_transport.map(|t| {
                Arc::new(tokio::sync::Mutex::new(move |text: String| -> std::pin::Pin<Box<dyn std::future::Future<Output = ()> + Send>> {
                    let t = t.clone();
                    let ch = channel_id.clone();
                    let root = progress_thread_root.clone();
                    Box::pin(async move {
                        if let Err(e) = t.send_notice(&ch, &text, root.as_deref()).await {
                            tracing::warn!("Failed to send progress notice: {e:?}");
                        }
                    })
                })) as crate::tools::ProgressCallback
            });
            ToolContext {
                sender: msg.sender.clone(),
                channel_id: msg.channel_id.clone(),
                topic_id: Some(topic_ctx.topic_id),
                room: self.device_registry.by_id(&msg.channel_id).map(|d| d.room.clone()),
                on_progress,
                prefer_quality,
            }
        };
        // Pick the tier client for this turn. The sub-agent follows via
        // `tool_ctx.prefer_quality` (read inside AgentTool + execute_tool_loop).
        let main_llm = if prefer_quality { &self.llm } else { &self.fast_llm };
        let t_llm = Instant::now();
        let result = main_llm
            .chat_with_tools(
                &context.recent_messages,
                &memories,
                context.conversation_summary.as_deref(),
                &tool_defs,
                msg.system_prompt_addendum.as_deref(),
                about_user.as_deref(),
            )
            .await;
        let llm_elapsed = t_llm.elapsed();

        let mut streamed_reply = false;
        let reply = match result {
            Ok(ChatResult::Reply(text)) => {
                info!("⏱ LLM direct reply: {:?}", llm_elapsed);
                // Simulate streaming: push the complete reply as deltas for TUI display
                if can_stream {
                    if let Some(t) = transport.as_ref() {
                        let _ = t.stream_start(&msg.channel_id).await;
                        let _ = t.stream_delta(&msg.channel_id, &text).await;
                        let _ = t.stream_end(&msg.channel_id).await;
                        streamed_reply = true;
                    }
                }
                text
            }
            Ok(ChatResult::ToolCalls { calls: tool_calls, .. }) => {
                info!("⏱ LLM tool decision: {:?}", llm_elapsed);
                match self.execute_tool_loop(
                    msg,
                    &context.recent_messages,
                    &context.memories,
                    context.conversation_summary.as_deref(),
                    &tool_defs,
                    tool_calls,
                    &tool_ctx,
                    &topic_ctx,
                    about_user.as_deref(),
                ).await {
                    Ok(text) => text,
                    Err(e) => {
                        error!("Tool execution error: {e:?}");
                        "Sorry, I had trouble using a tool to answer that.".to_string()
                    }
                }
            }
            Err(e) => {
                error!("LLM error: {e:?}");
                self.reply(msg, "Sorry, I couldn't process that right now.", topic_ctx.thread_root.as_deref()).await;
                return Err(anyhow::anyhow!("llm error: {e}"));
            }
        };

        drop(_typing);

        let reply = TIMESTAMP_RE.replace(&reply, "").to_string();
        let reply = TOOL_CALL_LEAK_RE.replace_all(&reply, "").trim().to_string();
        let reply = TRAILING_PLEASER_RE.replace(&reply, "${1}").trim_end().to_string();

        // Voice persona turns route TTS to the reply's language (santa-es vs
        // santa). Primary signal is detecting the language of the actual reply
        // text (whatlang) — reliable and tool-friendly. We no longer ASK the
        // model for a JSON {"lang","say"} envelope (that suppressed tool use),
        // but if a model volunteers one we still honor it: unwrap it HERE,
        // before the JSON-blob guard below would discard it and before memory
        // logs the raw envelope. Empty for single-voice personas: the language
        // is set but `voice_for_lang` ignores it. Fail-open throughout.
        let reply = if msg.transport == crate::transport::voice::TRANSPORT_ID
            && msg.persona.is_some()
        {
            let (say, lang, via) = match parse_voice_lang_envelope(&reply) {
                // Envelope with an explicit language → trust it (override).
                Some((say, Some(l))) => (say, Some(l), "envelope"),
                // Envelope but no lang field → detect from the spoken text.
                Some((say, None)) => {
                    let l = detect_reply_lang(&say);
                    (say, l, "envelope+detect")
                }
                // No envelope (the common case) → detect from the plain reply.
                None => {
                    let l = detect_reply_lang(&reply);
                    (reply, l, "detect")
                }
            };
            if let Some(t) = self.transports.get(&msg.transport) {
                t.set_reply_lang(&msg.channel_id, lang.as_deref()).await;
            }
            info!(
                "[voice] persona reply lang={:?} (via {}) → voice routing ({} chars spoken)",
                lang, via, say.len()
            );
            say
        } else {
            reply
        };

        // Garbage guard: catch genuine model misfires only. Deliberately NARROW —
        // the previous heuristic (first token contains `:`/`_`/`=` or starts with
        // `"`) discarded many legitimate replies: quoted song titles ("7 Días" by
        // …), markdown labels (**CPU:** …), entity names (basement_pixel), IPs and
        // URLs. Those are normal prose openers, so they're gone. We now flag only:
        //   1. Empty after trim.
        //   2. The whole reply is a JSON object/array carrying a "key": — i.e. the
        //      model dumped tool-call arguments as prose instead of calling a tool.
        //   3. Opens with closing/joining punctuation — residue left when the
        //      `<tool_call>` XML strip cut mid-sentence.
        // Classify a candidate reply against the narrow garbage guard above.
        // Reused for the original reply and every tool-free retry below.
        let classify = |candidate: &str| -> (bool, bool, bool) {
            let trimmed = candidate.trim();
            let is_empty = trimmed.is_empty();
            let is_json_blob = matches!(trimmed.chars().next(), Some('{') | Some('['))
                && matches!(trimmed.chars().last(), Some('}') | Some(']'))
                && trimmed.contains("\":");
            let starts_with_residue = matches!(
                trimmed.chars().next(),
                Some(',') | Some(';') | Some(')') | Some(']') | Some('}')
            );
            (is_empty, is_json_blob, starts_with_residue)
        };
        let (is_empty, is_json_blob, starts_with_residue) = classify(&reply);
        let reply = if is_empty || is_json_blob || starts_with_residue {
            // Keep re-asking (tool-free) until the model returns a clean text
            // reply, instead of giving up after one try and showing the canned
            // "garbled" line that wrongly invites the user to redo work. Most
            // garbage here is the model whiffing the final text after a busy
            // tool turn — a tool-free re-ask forces prose and usually recovers
            // within an attempt or two. Bounded by MAX_REPLY_RETRIES so a
            // genuinely wedged backend can't spin the turn forever; the canned
            // line stays as the true last resort once every attempt is spent.
            let mut cand_head: String = reply.chars().take(60).collect();
            let mut cand_len = reply.len();
            let mut recovered: Option<String> = None;
            for attempt in 1..=MAX_REPLY_RETRIES {
                warn!(
                    "Empty/garbage reply (len={}, json_blob={}, residue={}, head={:?}); \
                     tool-free retry {}/{}",
                    cand_len, is_json_blob, starts_with_residue, cand_head,
                    attempt, MAX_REPLY_RETRIES
                );
                let retry = main_llm
                    .chat_with_tools(
                        &context.recent_messages,
                        &memories,
                        context.conversation_summary.as_deref(),
                        &[],
                        msg.system_prompt_addendum.as_deref(),
                        about_user.as_deref(),
                    )
                    .await;
                let retry_text = match retry {
                    Ok(ChatResult::Reply(t)) => {
                        let t = TIMESTAMP_RE.replace(&t, "").to_string();
                        TOOL_CALL_LEAK_RE.replace_all(&t, "").trim().to_string()
                    }
                    _ => String::new(),
                };
                let (e, j, r) = classify(&retry_text);
                if !(e || j || r) {
                    info!(
                        "Tool-free retry {} recovered a usable reply ({} chars)",
                        attempt, retry_text.len()
                    );
                    recovered = Some(retry_text);
                    break;
                }
                cand_head = retry_text.chars().take(60).collect();
                cand_len = retry_text.len();
                // Gentle backoff so we don't hammer a momentarily-busy backend
                // between attempts.
                tokio::time::sleep(Duration::from_millis(400)).await;
            }
            recovered.unwrap_or_else(|| {
                warn!(
                    "All {} tool-free retries still empty/unusable; substituting fallback",
                    MAX_REPLY_RETRIES
                );
                // Honest fallback: an empty reply after retries almost always means
                // a step returned no usable output (a tool that failed / found
                // nothing), not that the text "garbled." Say that, and keep the
                // retry on us — don't invite the user to redo their request.
                "I couldn't pull together a complete answer for that — it looks like a step \
                 didn't return usable output. I can retry or take a different approach if you'd like."
                    .to_string()
            })
        } else {
            reply
        };

        if let Err(e) = self.memory.log_response(
            &msg.channel_id,
            &msg.sender,
            &effective_body,
            &reply,
            Some(topic_ctx.topic_id),
        ).await {
            warn!("Failed to log response to memory: {e:?}");
        }

        // Cancellation gate for backgrounded runs. If the user hit
        // `!bg-cancel <id>` while the work was in flight, swallow the post
        // here — the row will be marked 'cancelled' by the caller. The
        // work itself is already paid for; just don't add the reply on top.
        if let Some(id) = bg_id {
            if let Ok(Some(row)) = self.memory.store.get_background_task(id).await {
                if row.status == "cancelled" {
                    info!("bg #{}: cancelled mid-flight; skipping result post", id);
                    info!("⏱ Total end-to-end (cancelled): {:?}", t_total.elapsed());
                    return Ok(());
                }
            }
        }

        self.send_pending_images(msg, topic_ctx.thread_root.as_deref()).await;

        // If the LLM's reply produced one or more pending image jobs, defer the
        // commentary so it arrives WITH the image instead of 30-90s before it.
        // We send a short status as the thread anchor and attach the full reply
        // as the job's caption — the watcher edits this status into the caption
        // when the image lands.
        let pending_image_count = self.job_queue.lock().await.len();
        let reply_eid = if pending_image_count > 0 {
            let status = if pending_image_count == 1 {
                "\u{1F3A8} Working on the image — usually 30-90s..."
            } else {
                "\u{1F3A8} Working on the images — usually 30-90s each..."
            };
            let eid = self.reply_with_eid(msg, status, topic_ctx.thread_root.as_deref()).await;
            {
                let mut queue = self.job_queue.lock().await;
                for (i, job) in queue.iter_mut().enumerate() {
                    if job.caption.is_none() {
                        job.caption = Some(reply.clone());
                    }
                    if i == 0 && job.placeholder_event_id.is_none() {
                        job.placeholder_event_id = eid.clone();
                    }
                }
            }
            eid
        } else if streamed_reply {
            // Already pushed via stream_delta on a streaming-capable transport.
            None
        } else {
            self.reply_with_eid(msg, &reply, topic_ctx.thread_root.as_deref()).await
        };
        if topic_ctx.needs_root_persist {
            if let Some(eid) = reply_eid {
                if let Err(e) = self.memory.store.set_topic_thread_root(topic_ctx.topic_id, &eid).await {
                    warn!("Failed to persist topic thread root: {e:?}");
                } else {
                    info!("Topic {} thread root set to {}", topic_ctx.topic_id, eid);
                }
            }
        }
        info!("⏱ Total end-to-end: {:?}", t_total.elapsed());

        self.spawn_image_jobs(msg, topic_ctx.thread_root.as_deref()).await;
        self.maybe_spawn_audio_companion(msg, &reply, topic_ctx.thread_root.as_deref()).await;
        Ok(())
    }

    /// If the incoming message carried audio AND audio_companion is configured,
    /// fire-and-forget a TTS reply to follow the text. Failure is logged-only —
    /// the text reply has already shipped, so a TTS hiccup must not surface as
    /// a user-visible error.
    async fn maybe_spawn_audio_companion(
        &self,
        msg: &IncomingMessage,
        reply: &str,
        thread_root: Option<&str>,
    ) {
        let Some(ref companion) = self.audio_companion else { return };
        if msg.audio_data.is_none() { return; }
        if reply.trim().is_empty() { return; }
        let Some(transport) = self.transports.get(&msg.transport).cloned() else { return };

        // Resolve per-user voice from the registry (matrix_mxid first, then
        // user_id). Missing → None → companion uses its `default_voice`.
        let voice = match self.user_registry.by_matrix_mxid(&msg.sender).await {
            Ok(Some(u)) => u.tts_voice,
            _ => match self.user_registry.by_id(&msg.sender).await {
                Ok(Some(u)) => u.tts_voice,
                _ => None,
            },
        };

        let companion = companion.clone();
        let reply = reply.to_string();
        let channel_id = msg.channel_id.clone();
        let thread_root = thread_root.map(|s| s.to_string());

        tokio::spawn(async move {
            let t = Instant::now();
            let audio = match companion.prepare(&reply, voice.as_deref()).await {
                Ok(Some(a)) => a,
                Ok(None) => {
                    debug!("audio_companion: prepare returned None — skipping");
                    return;
                }
                Err(e) => {
                    warn!("audio_companion: prepare failed: {e:?}");
                    return;
                }
            };
            let summary_tag = if audio.summarized { "summary" } else { "full" };
            info!(
                "⏱ audio_companion ready ({summary_tag}, {} bytes) in {:?}",
                audio.bytes.len(), t.elapsed()
            );
            let filename = format!("reply-{}.mp3", chrono::Utc::now().timestamp());
            match transport.send_audio(
                &channel_id, &filename, audio.bytes, audio.mime, thread_root.as_deref()
            ).await {
                Ok(Some(eid)) => info!("audio_companion: sent as event {eid}"),
                Ok(None) => debug!("audio_companion: transport has no audio surface"),
                Err(e) => warn!("audio_companion: send failed: {e:?}"),
            }
        });
    }

    /// Execute tools and feed results back to the LLM, up to MAX_TOOL_ROUNDS.
    /// `topic_ctx` carries the resolved topic so tool-result persistence and any
    /// reply (e.g. status quips) route to the right thread.
    async fn execute_tool_loop(
        &self,
        msg: &IncomingMessage,
        recent_messages: &[crate::llm::Message],
        memories: &[String],
        conversation_summary: Option<&str>,
        tool_defs: &[crate::tools::ToolDefinition],
        initial_tool_calls: Vec<crate::llm::ToolCall>,
        tool_ctx: &ToolContext,
        topic_ctx: &TopicContext,
        about_user: Option<&str>,
    ) -> anyhow::Result<String> {
        // Same tier as the initial turn (set by handle path on tool_ctx). Used
        // for the continuation calls + replay session so the whole turn stays on
        // one client instance.
        let turn_llm = if tool_ctx.prefer_quality { &self.llm } else { &self.fast_llm };
        let mut tool_calls = initial_tool_calls;
        let mut loop_detector = crate::loop_detector::LoopDetector::new();
        // Set when the detector trips. We finish out the current round (so the
        // tool-result row is persisted properly) then break before the LLM
        // continuation request, returning a clean "stopped" reply.
        let mut loop_break: Option<&'static str> = None;
        // How many course-correction nudges this turn has spent (see
        // MAX_LOOP_NUDGES). A trip within budget nudges-and-continues; once
        // exhausted, a trip terminates the turn as before.
        let mut nudges_used: usize = 0;
        // Successful tool calls already run this turn: key(tool, args) -> (round, result).
        // Lets us short-circuit an identical call re-issued in a LATER round (the
        // classic small-model loop: call → see result → call the same thing again),
        // skipping the side-effecting re-execution. Same-round repeats (batched
        // parallel calls, e.g. "skip 2 tracks") are NOT deduped — only repeats
        // across rounds, which carry no new intent.
        let mut seen_calls: std::collections::HashMap<u64, (usize, String)> =
            std::collections::HashMap::new();

        // Mid-task steering: register this turn so messages arriving while it runs
        // can be routed in (see handle_message). The guard deregisters on drop.
        // `steer_injections` accumulates interjections so a redirect persists
        // across rounds (messages is rebuilt fresh each round).
        let steer_guard = self.register_steer(&msg.channel_id);
        let mut steer_injections: Vec<serde_json::Value> = Vec::new();

        for round in 0..MAX_TOOL_ROUNDS {
            debug!("Tool round {}: {} call(s)", round + 1, tool_calls.len());

            // Repeat-search redirect removed when native web_fetch was retired.
            // The sub-agent now picks `fetch_markdown` from muninn-fetch directly
            // and the loop_detector catches genuinely runaway repeats.

            // Execute each tool call with emoji reactions
            let mut results: Vec<(String, String)> = Vec::new();

            for tc in &tool_calls {
                let arg_preview: String = tc.function.arguments.chars().take(100).collect();

                // Cross-round dedup: if this exact call already ran successfully in
                // an EARLIER round, the model is looping. Return the cached result
                // without re-executing (don't replay music / re-enable DJ), and end
                // the loop so we force a clean final reply instead of thrashing.
                let call_key = tool_call_key(&tc.function.name, &tc.function.arguments);
                if let Some((seen_round, cached)) = seen_calls.get(&call_key) {
                    if *seen_round < round {
                        warn!(
                            "Duplicate tool call across rounds: {}({}) first ran in round {} — \
                             returning cached result, ending tool loop",
                            tc.function.name, arg_preview, seen_round + 1
                        );
                        if loop_break.is_none() {
                            loop_break = Some("duplicate-call");
                        }
                        results.push((tc.id.clone(), cached.clone()));
                        continue;
                    }
                }

                info!("Executing tool: {}({})", tc.function.name, arg_preview);

                // React with tool-specific emoji
                let reaction_id = self.react(msg, tool_emoji(&tc.function.name)).await;

                // Send a short conversational status message (stays in chat).
                // A tiny LLM call generates the phrase from a random seed verb; the
                // task arguments are intentionally NOT passed to the generator, so
                // nothing sensitive from the main LLM's task can leak into the quip.
                if should_post_status(&tc.function.name) {
                    let verb = pick_status_verb();
                    let status = generate_status_quip(turn_llm, verb).await;
                    self.reply(msg, &status, topic_ctx.thread_root.as_deref()).await;
                }

                // Notify transport of tool start (no-op on transports without UI)
                if let Some(transport) = self.transports.get(&msg.transport) {
                    let _ = transport.tool_start(&msg.channel_id, &tc.function.name, &tc.function.arguments).await;
                }

                let t_tool = Instant::now();
                let raw_result = match self.execute_gated(&tc.function.name, &tc.function.arguments, tool_ctx).await {
                    Ok(output) => output,
                    Err(e) => format!("Tool error: {e}"),
                };
                let result = crate::scrub::scrub(&raw_result).into_owned();
                let tool_elapsed = t_tool.elapsed();
                info!("⏱ Tool {} exec: {:?} ({} chars)", tc.function.name, tool_elapsed, result.len());

                // Cache successful results for cross-round dedup. Keep the FIRST
                // round it ran in (or_insert), so a same-round batched repeat still
                // executes but a later-round repeat is short-circuited above.
                if !is_tool_failure(&result) {
                    seen_calls.entry(call_key).or_insert((round, result.clone()));
                }

                // Notify transport of tool completion (no-op on transports without UI)
                if let Some(transport) = self.transports.get(&msg.transport) {
                    let summary: String = result.chars().take(80).collect();
                    let _ = transport.tool_end(
                        &msg.channel_id,
                        &tc.function.name,
                        tool_elapsed.as_millis() as u64,
                        &summary,
                    ).await;
                }

                // Remove the reaction when tool is done (notices stay as activity trail)
                if let Some(rid) = reaction_id {
                    self.unreact(msg, &rid).await;
                }

                // Loop detection: terminate cleanly if a runaway pattern fires.
                // First match wins; later calls in this round still execute so
                // their results are persisted, but we'll break after the round.
                if loop_break.is_none() {
                    let verdict = loop_detector.observe(&tc.function.name, &tc.function.arguments, &result);
                    if verdict.is_block() {
                        warn!(
                            "Loop detector tripped ({}): tool={} round={}",
                            verdict.label(),
                            tc.function.name,
                            round + 1
                        );
                        loop_break = Some(verdict.label());
                    }
                }

                results.push((tc.id.clone(), result));
            }

            // Persist this round's assistant-with-tool_calls and each tool result so that
            // subsequent turns see the full tool trajectory (fixes "continue" losing state).
            let tool_calls_json = serde_json::to_string(
                &tool_calls
                    .iter()
                    .map(|tc| {
                        serde_json::json!({
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments,
                            }
                        })
                    })
                    .collect::<Vec<_>>(),
            )
            .unwrap_or_else(|_| "[]".to_string());
            if let Err(e) = self
                .memory
                .log_assistant_tool_calls(&msg.channel_id, &tool_calls_json, Some(topic_ctx.topic_id))
                .await
            {
                warn!("Failed to persist assistant tool_calls turn: {e}");
            }
            for (call_id, result) in &results {
                if let Err(e) = self.memory.log_tool_result(&msg.channel_id, call_id, result, Some(topic_ctx.topic_id)).await {
                    warn!("Failed to persist tool result (id={call_id}): {e}");
                }
            }

            // Build messages with tool results and send back to LLM.
            // Persona/system_prompt addendum persists across rounds — pass
            // the same value the initial chat_with_tools used.
            let mut messages = turn_llm.build_tool_result_messages(
                recent_messages,
                memories,
                conversation_summary,
                &tool_calls,
                &results,
                msg.system_prompt_addendum.as_deref(),
                about_user,
            );

            // Mid-task steering. Re-apply earlier interjections (messages is
            // rebuilt each round, so a redirect must be re-added to stick), then
            // drain any that arrived during THIS round's tool execution. A !stop
            // forces the terminal, tools-stripped wrap-up below.
            messages.extend(steer_injections.iter().cloned());
            for steer in steer_guard.drain() {
                let note = match steer {
                    SteerMsg::Stop => {
                        info!("Steer: STOP received mid-task (round {})", round + 1);
                        loop_break = Some("user-stop");
                        serde_json::json!({
                            "role": "user",
                            "content": "[The user asked you to STOP here. Do not start any new work or tool \
                                        calls. Briefly summarize what you've done so far and any useful \
                                        partial result, then stop.]"
                        })
                    }
                    SteerMsg::Inject(text) => {
                        info!("Steer: injecting mid-task message (round {})", round + 1);
                        serde_json::json!({
                            "role": "user",
                            "content": format!(
                                "[The user sent this WHILE you are working — read it and adapt your plan if \
                                 it changes things (it may ask you to stop, narrow, or change direction). If \
                                 it does not affect the task, acknowledge briefly and keep going.]: {text}"
                            )
                        })
                    }
                };
                messages.push(note.clone());
                steer_injections.push(note);
            }

            // Course-correct instead of kill. When the loop detector (or the
            // cross-round duplicate guard) trips but we still have nudge budget
            // AND rounds left, don't strip the tools — inject a corrective
            // message telling the model to change tack, keep the tools, and let
            // it spend the remaining rounds actually recovering. This turns the
            // old "announce a different approach, then get force-ended" dead end
            // into a real second chance. Clearing loop_break here keeps the round
            // non-terminal; the budget + hard round cap keep it bounded.
            if let Some(why) = loop_break {
                // A user `!stop` must terminate — never get "recovered" by a nudge.
                if why != "user-stop" && nudges_used < MAX_LOOP_NUDGES && round + 1 < MAX_TOOL_ROUNDS {
                    nudges_used += 1;
                    warn!(
                        "Loop trip ({why}) round {} — course-correction nudge {}/{} (keeping tools, not terminating)",
                        round + 1, nudges_used, MAX_LOOP_NUDGES
                    );
                    messages.push(serde_json::json!({
                        "role": "user",
                        "content": format!(
                            "⚠️ You're repeating the same step without making progress \
                             (detected: {why}). Do NOT repeat that action. Switch to a \
                             DIFFERENT method to finish the task — e.g. if writing a file \
                             keeps failing, create it with a shell heredoc \
                             (`cat > path << 'EOF' … EOF`) instead of a large tool \
                             argument. You have a few rounds left; use them to complete \
                             the task, then give your final answer."
                        ),
                    }));
                    loop_break = None;
                }
            }

            // On the last round OR after a loop-detector trip we did NOT recover
            // from, strip tool definitions to force a text reply. The detector
            // already saw the pattern and marking the round as terminal pushes
            // the LLM toward a graceful "I have what I have" response.
            let effective_defs = if round + 1 >= MAX_TOOL_ROUNDS || loop_break.is_some() {
                &[][..]
            } else {
                tool_defs
            };

            let t_llm_cont = Instant::now();
            let cont_result = turn_llm.continue_with_tool_results(messages, effective_defs).await;
            match cont_result? {
                ChatResult::Reply(text) => {
                    info!("⏱ LLM continuation (round {}): {:?}", round + 1, t_llm_cont.elapsed());
                    // Terminal round (loop-detector trip or last round): tools were
                    // stripped to force a text reply. If the model still returns an
                    // empty/blank reply, the work was already DONE by the tools this
                    // round — don't let it fall through to the generic "that came out
                    // garbled — mind asking again?" guard, which wrongly invites the
                    // user to re-trigger everything. Synthesize a tool-aware
                    // confirmation from what actually ran.
                    let terminal = loop_break.is_some() || round + 1 >= MAX_TOOL_ROUNDS;
                    if terminal && text.trim().is_empty() {
                        let any_ok = results
                            .iter()
                            .any(|(_, r)| !is_tool_failure(r));
                        let tool_names: Vec<&str> =
                            tool_calls.iter().map(|tc| tc.function.name.as_str()).collect();
                        let fallback = terminal_tool_reply(any_ok, &tool_names);
                        warn!(
                            "Empty reply on terminal round (loop_break={:?}, round={}); \
                             substituting tool-aware fallback (tools={:?}, any_ok={}): {:?}",
                            loop_break, round + 1, tool_names, any_ok, fallback
                        );
                        return Ok(fallback);
                    }
                    return Ok(text);
                }
                ChatResult::ToolCalls { calls: next_calls, .. } => {
                    info!("⏱ LLM continuation (round {}, more tools): {:?}", round + 1, t_llm_cont.elapsed());
                    tool_calls = next_calls;
                    // Continue loop
                }
            }
        }

        // Should not reach here since last round forces a text reply
        Ok("I wasn't able to fully answer that — here's what I found so far.".to_string())
    }

    async fn handle_command(&self, body: &str, channel_id: &str, sender: &str) -> Option<String> {
        let parts: Vec<&str> = body.splitn(2, char::is_whitespace).collect();
        let cmd = parts[0];
        let args = parts.get(1).map(|s| s.trim()).unwrap_or("");

        match cmd {
            "!ping" => Some("pong".to_string()),
            // Context Provider debug dump — "what's true about this person now?"
            // Owner-only: it surfaces location + household presence.
            //   !context           → snapshot for you
            //   !context <user_id> → snapshot for another configured user
            "!context" => {
                let role = crate::tools::agent::resolve_role(&self.user_registry, sender).await;
                if role != "admin" {
                    return Some("Context is owner-only.".to_string());
                }
                let user_id = if !args.is_empty() {
                    args.split_whitespace().next().unwrap_or(sender).to_string()
                } else {
                    match self.user_registry.by_matrix_mxid(sender).await {
                        Ok(Some(u)) => u.user_id,
                        _ => match self.user_registry.by_id(sender).await {
                            Ok(Some(u)) => u.user_id,
                            _ => sender.to_string(),
                        },
                    }
                };
                let dev = self.device_registry.by_id(channel_id);
                let surface = crate::context::SurfaceHint {
                    kind: if dev.is_some() { "voice_room" } else { "remote_text" }.to_string(),
                    room: dev.map(|d| d.room.clone()),
                    has_speaker: dev.map(|d| d.media_player.is_some()).unwrap_or(false),
                    has_screen: false,
                };
                use crate::context::Dim;
                let bundle = self
                    .context_provider
                    .snapshot(
                        &user_id,
                        &[Dim::Time, Dim::Surface, Dim::Location, Dim::Presence],
                        &surface,
                    )
                    .await;
                Some(crate::context::ContextProvider::summary(&bundle))
            }
            // Deterministic persona control — a reliable escape hatch that never
            // depends on the model choosing to call the `identity` tool.
            //   !persona            → show the active overlay
            //   !persona clear      → drop it   (alias: !beyourself)
            "!persona" | "!beyourself" => {
                let role = crate::tools::agent::resolve_role(&self.user_registry, sender).await;
                if !crate::tools::agent::role_allows(&role, "identity") {
                    return Some("Only the owner can change my persona.".to_string());
                }
                let sub = if cmd == "!beyourself" {
                    "clear"
                } else {
                    args.split_whitespace().next().unwrap_or("show")
                };
                match sub {
                    "clear" | "off" | "drop" | "stop" => {
                        match crate::tools::identity::clear_active_persona(&self.memory).await {
                            Ok(Some(name)) => Some(format!(
                                "Persona overlay cleared — dropping the {name} act. I'm Muninn again."
                            )),
                            Ok(None) => Some("No persona overlay was active — I'm already myself.".to_string()),
                            Err(e) => Some(format!("Couldn't clear the persona: {e}")),
                        }
                    }
                    _ => match crate::tools::identity::active_persona_name(&self.memory).await {
                        Some(name) => Some(format!(
                            "Active persona overlay: **{name}**. Say \"be yourself\" or `!persona clear` to drop it."
                        )),
                        None => Some("No persona overlay active — I'm Muninn (my default self).".to_string()),
                    },
                }
            }
            "!clear" => {
                self.memory.clear(channel_id).await;
                // Seal the replay session so the next turn opens a fresh file —
                // this is the boundary that defines "one conversation" for the
                // last-5 retained replay sessions.
                self.llm.rotate_replay_session(channel_id);
                // Both tiers capture replay independently — seal both so a routed
                // FAST turn doesn't keep appending to a "cleared" session.
                self.fast_llm.rotate_replay_session(channel_id);
                Some("Conversation context cleared. Memories are preserved.".to_string())
            }
            "!status" => {
                let uptime = self.start_time.elapsed();
                let hours = uptime.as_secs() / 3600;
                let minutes = (uptime.as_secs() % 3600) / 60;
                let transports: Vec<&str> = self.transports.keys().map(|s| s.as_str()).collect();

                let mem_stats = self.memory.stats().await.ok();
                let (msgs, mems, archived) = mem_stats
                    .map(|s| (s.total_messages, s.total_memories, s.archived_memories))
                    .unwrap_or((0, 0, 0));

                let tool_count = self.tools.definitions().len();

                let embed_status = match self.memory.embedding_stats().await {
                    Ok((embedded, total)) => format!("{embedded}/{total}"),
                    Err(_) => "N/A".to_string(),
                };

                let sys_tokens = self.memory.system_prompt_tokens();
                let ctx_tokens = self.memory.last_context_tokens();
                let token_line = if ctx_tokens > 0 {
                    format!("Tokens: ~{ctx_tokens} last context ({sys_tokens} system prompt)")
                } else {
                    format!("Tokens: {sys_tokens} system prompt (no context yet)")
                };

                let link_count = self.memory.link_count().await.unwrap_or(0);

                Some(format!(
                    "Muninn v0.6.0\n\
                     Uptime: {hours}h {minutes}m\n\
                     Transports: {}\n\
                     Messages logged: {msgs}\n\
                     Memories: {mems} active, {archived} archived\n\
                     Links: {link_count}\n\
                     Embeddings: {embed_status}\n\
                     {token_line}\n\
                     Tools: {tool_count}\n\
                     LLM: Odin (Gemma 4 31B)",
                    transports.join(", ")
                ))
            }
            "!memories" => {
                match self.memory.get_channel_memories(channel_id).await {
                    Ok(memories) if memories.is_empty() => {
                        Some("No memories stored yet.".to_string())
                    }
                    Ok(memories) => {
                        let mut out = format!("Memories ({}):\n", memories.len());
                        for m in &memories {
                            let strength_pct = (m.strength * 100.0).round() as i64;
                            out.push_str(&format!(
                                "- #{} [{}] {} (imp: {:.1}, str: {}%)\n",
                                m.id, m.category, m.content, m.importance, strength_pct
                            ));
                        }
                        Some(out)
                    }
                    Err(e) => Some(format!("Error reading memories: {e}")),
                }
            }
            "!failures" => {
                // Failure-learning review (v30): what keeps going wrong across
                // recent sub-agent runs. The mirror of !skills (what works).
                match self.memory.recent_run_outcomes(200).await {
                    Ok(rows) => Some(crate::failures::analyze(&rows).render()),
                    Err(e) => Some(format!("Error reading run outcomes: {e}")),
                }
            }
            "!review-failures" => {
                // Distil recent failures into constraint memories that surface
                // back via retrieval — closing the failure-learning loop.
                match self.memory.review_failures().await {
                    Ok(c) if c.is_empty() => {
                        Some("No recurring failure pattern found (need ≥5 unhealthy runs).".to_string())
                    }
                    Ok(c) => {
                        let mut out = format!("Learned {} constraint(s) from recent failures:\n", c.len());
                        for s in &c {
                            out.push_str(&format!("- {s}\n"));
                        }
                        Some(out)
                    }
                    Err(e) => Some(format!("Error reviewing failures: {e}")),
                }
            }
            "!forget" => {
                if args.is_empty() {
                    return Some("Usage: !forget <query>".to_string());
                }
                match self.memory.forget(args).await {
                    Ok(0) => Some("No matching memories found.".to_string()),
                    Ok(n) => Some(format!("Forgot {n} memory(ies).")),
                    Err(e) => Some(format!("Error: {e}")),
                }
            }
            "!consolidate" => {
                match self.memory.consolidate_now(channel_id).await {
                    Ok(result) => Some(result),
                    Err(e) => Some(format!("Consolidation error: {e}")),
                }
            }
            "!dream" => {
                match self.memory.dream_now(channel_id).await {
                    Ok(result) => Some(result),
                    Err(e) => Some(format!("Dream error: {e}")),
                }
            }
            "!decay" => {
                match self.memory.get_weak_memories(channel_id).await {
                    Ok(memories) if memories.is_empty() => {
                        Some("No memories at risk of decay.".to_string())
                    }
                    Ok(memories) => {
                        let mut out = format!("Memories at risk ({}):\n", memories.len());
                        for m in &memories {
                            let strength_pct = (m.strength * 100.0).round() as i64;
                            out.push_str(&format!(
                                "- {} (str: {}%, imp: {:.1})\n",
                                m.content, strength_pct, m.importance
                            ));
                        }
                        Some(out)
                    }
                    Err(e) => Some(format!("Error: {e}")),
                }
            }
            "!embed" => {
                match self.memory.embed_backfill().await {
                    Ok(result) => Some(result),
                    Err(e) => Some(format!("Embedding error: {e}")),
                }
            }
            "!links" => {
                if args.is_empty() {
                    return Some("Usage: !links <memory_id>\nUse !memories to see IDs.".to_string());
                }
                let id: i64 = match args.parse() {
                    Ok(id) => id,
                    Err(_) => return Some("Invalid memory ID. Use a number from !memories.".to_string()),
                };
                match self.memory.get_links(id).await {
                    Ok(links) if links.is_empty() => {
                        Some(format!("Memory #{id} has no links."))
                    }
                    Ok(links) => {
                        let mut out = format!("Links for #{id} ({}):\n", links.len());
                        for link in &links {
                            let other_id = if link.source_id == id {
                                link.target_id
                            } else {
                                link.source_id
                            };
                            let other_content = match self.memory.get_memory(other_id).await {
                                Ok(Some(m)) => {
                                    let s = &m.content;
                                    if s.len() > 60 {
                                        let end = s.char_indices().take_while(|&(i, _)| i <= 60).last().map(|(i, c)| i + c.len_utf8()).unwrap_or(s.len());
                                        format!("{}...", &s[..end])
                                    } else { s.clone() }
                                }
                                _ => "(archived)".to_string(),
                            };
                            out.push_str(&format!(
                                "- [{}] #{} {} (str: {:.2})\n",
                                link.link_type, other_id, other_content, link.strength
                            ));
                        }
                        Some(out)
                    }
                    Err(e) => Some(format!("Error: {e}")),
                }
            }
            "!graveyard" => {
                match self.memory.get_archived_memories(channel_id).await {
                    Ok(memories) if memories.is_empty() => {
                        Some("No archived memories.".to_string())
                    }
                    Ok(memories) => {
                        let mut out = format!("Archived ({}):\n", memories.len());
                        for m in &memories {
                            out.push_str(&format!("- [{}] {}\n", m.category, m.content));
                        }
                        Some(out)
                    }
                    Err(e) => Some(format!("Error: {e}")),
                }
            }
            "!topics" => Some(self.cmd_topics(channel_id).await),
            "!topic" => Some(self.cmd_topic(args).await),
            "!archive" => Some(self.cmd_archive_topic(args).await),
            "!retag" => Some(self.cmd_retag_topic(args).await),
            "!skills" => Some(self.cmd_skills().await),
            "!skill" => Some(self.cmd_skill(args).await),
            "!forget-skill" => Some(self.cmd_forget_skill(args).await),
            "!curate-skills" => Some(self.cmd_curate_skills().await),
            "!archived-skills" => Some(self.cmd_archived_skills().await),
            "!profile" => Some(self.cmd_profile(args, sender).await),
            "!regenerate-profile" => Some(self.cmd_regenerate_profile(args, sender).await),
            "!schedules" => Some(self.cmd_schedules(channel_id).await),
            "!schedule" => Some(self.cmd_schedule(args).await),
            "!pause-schedule" => Some(self.cmd_set_schedule_status(args, "paused").await),
            "!resume-schedule" => Some(self.cmd_set_schedule_status(args, "active").await),
            "!delete-schedule" => Some(self.cmd_set_schedule_status(args, "archived").await),
            "!bg-list" => Some(self.cmd_bg_list(channel_id).await),
            "!bg-cancel" => Some(self.cmd_bg_cancel(args).await),
            // `!bg` is a force-background *prefix*, not a command. With a message
            // after it, return None so the caller falls through to
            // `maybe_dispatch_background`, which strips the prefix and runs the
            // rest in the background. (`!bg-list`/`!bg-cancel` are distinct cmd
            // tokens above, so this never shadows them.) Bare `!bg` with no
            // message is a usage error — answer it here rather than letting a
            // lone "!bg" reach the LLM as the turn body.
            "!bg" if !args.is_empty() => None,
            "!bg" => Some(
                "Usage: prefix a message with `!bg <request>` to run it in the background.\n\
                 See `!bg-list` / `!bg-cancel`."
                    .to_string(),
            ),
            "!help" => Some(
                "**Muninn commands**\n\
                 \n\
                 **Basics**\n\
                 • `!ping` — health check\n\
                 • `!status` — uptime and memory stats\n\
                 • `!clear` — reset conversation context\n\
                 • `!help` — this message\n\
                 \n\
                 **Running tasks**\n\
                 • `!stop` — stop the task running in this chat (or just say \"stop\" / \"focus on X instead\" mid-task and I'll adapt)\n\
                 • `!bg <message>` — force a request to run in the background\n\
                 • `!bg-list` — list background tasks in this room\n\
                 • `!bg-cancel <name>` — halt a background task (stops the work, not just the result)\n\
                 \n\
                 **Memory**\n\
                 • `!memories` — show stored memories for this room\n\
                 • `!forget <query>` — delete memories matching query\n\
                 • `!links <id>` — show memory graph connections\n\
                 • `!consolidate` — run memory consolidation now\n\
                 • `!dream` — reflect over recent messages into long-term memory\n\
                 • `!decay` — show memories at risk of fading\n\
                 • `!graveyard` — show archived memories\n\
                 • `!embed` — backfill embeddings for unembedded memories\n\
                 \n\
                 **Topics**\n\
                 • `!topics` — list topics in this room (active first)\n\
                 • `!topic <id>` — topic details + recent activity\n\
                 • `!archive <id>` — archive a topic (excludes from classifier)\n\
                 • `!retag <id> <label>` — rename a topic\n\
                 \n\
                 **Skills**\n\
                 • `!skills` — list distilled skills (procedural memory)\n\
                 • `!skill <id>` — one skill's full details\n\
                 • `!forget-skill <id>` — archive a skill (won't surface again)\n\
                 • `!curate-skills` — run the skill curator now\n\
                 • `!archived-skills` — recently archived skills\n\
                 \n\
                 **Profiles & context**\n\
                 • `!profile [user]` — cached dialectic profile (defaults to you)\n\
                 • `!regenerate-profile [user]` — rebuild a profile from current memories\n\
                 • `!context [user]` — context snapshot (time/surface/location/presence; owner-only)\n\
                 • `!persona [clear]` — show or drop the persona overlay (alias: `!beyourself`)\n\
                 \n\
                 **Schedules**\n\
                 • `!schedules` — list scheduled tasks in this room\n\
                 • `!schedule <id>` — one schedule's details\n\
                 • `!pause-schedule <id>` / `!resume-schedule <id>` — pause / resume\n\
                 • `!delete-schedule <id>` — archive a schedule"
                    .to_string(),
            ),
            _ if body.starts_with('!') => {
                Some(format!("Unknown command: {cmd}\nType !help for available commands."))
            }
            _ => None,
        }
    }

    /// `!topics` — list topics in this channel, most-recently-active first.
    /// Shows id, status icon, label, message count, and last-activity age.
    async fn cmd_topics(&self, channel_id: &str) -> String {
        let topics = match self.memory.store.list_all_topics(channel_id).await {
            Ok(t) => t,
            Err(e) => return format!("Error reading topics: {e}"),
        };
        if topics.is_empty() {
            return "No topics in this room yet.".to_string();
        }
        let now = chrono::Utc::now();
        let mut out = format!("Topics ({}):\n", topics.len());
        for t in &topics {
            let count = self.memory.store.count_messages_in_topic(t.id).await.unwrap_or(0);
            let icon = match t.status.as_str() {
                "active" => "●",
                "dormant" => "○",
                "archived" => "✕",
                _ => "?",
            };
            let age = chrono::DateTime::parse_from_rfc3339(&t.last_activity_at)
                .ok()
                .map(|dt| now.signed_duration_since(dt.with_timezone(&chrono::Utc)))
                .map(|d| humanize_age(d))
                .unwrap_or_else(|| "?".to_string());
            out.push_str(&format!(
                "{icon} #{} {} — {count} msg, last {age}\n",
                t.id, t.label
            ));
        }
        out.push_str("\n● active   ○ dormant   ✕ archived");
        out
    }

    /// `!topic <id>` — show one topic's details + recent activity in it.
    async fn cmd_topic(&self, args: &str) -> String {
        let id: i64 = match args.parse() {
            Ok(n) => n,
            Err(_) => return "Usage: !topic <id> (numeric)".to_string(),
        };
        let topic = match self.memory.store.get_topic(id).await {
            Ok(Some(t)) => t,
            Ok(None) => return format!("No topic with id {id}."),
            Err(e) => return format!("Error: {e}"),
        };
        let count = self.memory.store.count_messages_in_topic(id).await.unwrap_or(0);
        let recent = self
            .memory
            .store
            .get_recent_messages(&topic.channel_id, Some(id), 5, None)
            .await
            .unwrap_or_default();
        let mut out = format!(
            "Topic #{} \"{}\" [{}]\n\
             Channel: {}\n\
             Created: {}   Last activity: {}\n\
             Messages: {}\n\
             Thread root: {}\n",
            topic.id,
            topic.label,
            topic.status,
            topic.channel_id,
            topic.created_at,
            topic.last_activity_at,
            count,
            topic.thread_root_event_id.as_deref().unwrap_or("(not set yet)"),
        );
        if !recent.is_empty() {
            out.push_str("\nRecent (oldest → newest):\n");
            for m in &recent {
                let role = if m.role == "user" { "U" } else { "A" };
                let preview: String = m.content.chars().take(80).collect();
                let dots = if m.content.chars().count() > 80 { "…" } else { "" };
                out.push_str(&format!("  [{role}] {preview}{dots}\n"));
            }
        }
        out
    }

    /// `!archive <id>` — manually archive a topic.
    async fn cmd_archive_topic(&self, args: &str) -> String {
        let id: i64 = match args.parse() {
            Ok(n) => n,
            Err(_) => return "Usage: !archive <id> (numeric)".to_string(),
        };
        match self.memory.store.archive_topic(id).await {
            Ok(true) => format!("Topic #{id} archived."),
            Ok(false) => format!("No topic with id {id}."),
            Err(e) => format!("Error: {e}"),
        }
    }

    /// `!retag <id> <new label>` — rename a topic. Useful when the classifier
    /// picked an off label for the first message in a new conversation thread.
    async fn cmd_retag_topic(&self, args: &str) -> String {
        let mut parts = args.splitn(2, char::is_whitespace);
        let id_str = parts.next().unwrap_or("");
        let new_label = parts.next().unwrap_or("").trim();
        if new_label.is_empty() {
            return "Usage: !retag <id> <new label>".to_string();
        }
        let id: i64 = match id_str.parse() {
            Ok(n) => n,
            Err(_) => return "Usage: !retag <id> <new label> (id is numeric)".to_string(),
        };
        // Sanity cap on label length to avoid pathologically long entries.
        let cleaned: String = new_label.chars().take(64).collect();
        match self.memory.store.retag_topic(id, &cleaned).await {
            Ok(true) => format!("Topic #{id} renamed to \"{cleaned}\"."),
            Ok(false) => format!("No topic with id {id}."),
            Err(e) => format!("Error: {e}"),
        }
    }

    /// `!skills` — list distilled procedural skills, ranked by combined
    /// success+use counts. Capped at 30.
    async fn cmd_skills(&self) -> String {
        let skills = match self.memory.store.list_active_skills(30).await {
            Ok(s) => s,
            Err(e) => return format!("Error reading skills: {e}"),
        };
        if skills.is_empty() {
            return "No skills distilled yet — they accumulate as Muninn completes multi-step tasks cleanly.".to_string();
        }
        let mut out = format!("Skills ({}):\n", skills.len());
        for s in &skills {
            // Compact tools display: parse JSON array, fall back to raw on error.
            let tools = serde_json::from_str::<Vec<String>>(&s.tools_used)
                .map(|v| v.join(","))
                .unwrap_or_else(|_| s.tools_used.clone());
            out.push_str(&format!(
                "- #{} {} (succ: {}, used: {}, tools: {tools})\n",
                s.id, s.name, s.success_count, s.use_count
            ));
        }
        out
    }

    /// `!skill <id>` — full details for one skill.
    async fn cmd_skill(&self, args: &str) -> String {
        let id: i64 = match args.parse() {
            Ok(n) => n,
            Err(_) => return "Usage: !skill <id> (numeric)".to_string(),
        };
        let skill = match self.memory.store.get_skill(id).await {
            Ok(Some(s)) => s,
            Ok(None) => return format!("No skill with id {id}."),
            Err(e) => return format!("Error: {e}"),
        };
        let tools = serde_json::from_str::<Vec<String>>(&skill.tools_used)
            .map(|v| v.join(", "))
            .unwrap_or_else(|_| skill.tools_used.clone());
        let steps = serde_json::from_str::<Vec<serde_json::Value>>(&skill.steps)
            .map(|v| {
                v.iter()
                    .enumerate()
                    .map(|(i, step)| {
                        let t = step.get("tool").and_then(|x| x.as_str()).unwrap_or("?");
                        let w = step.get("why_used").and_then(|x| x.as_str()).unwrap_or("");
                        format!("  {}. {t} — {w}", i + 1)
                    })
                    .collect::<Vec<_>>()
                    .join("\n")
            })
            .unwrap_or_else(|_| format!("(raw: {})", skill.steps));
        format!(
            "Skill #{} \"{}\"\n\
             When to use: {}\n\
             Tools: {tools}\n\
             Steps:\n{steps}\n\
             Counts: success={}, used as hint={}\n\
             Created: {}   Last surfaced: {}",
            skill.id,
            skill.name,
            skill.when_to_use,
            skill.success_count,
            skill.use_count,
            skill.created_at,
            skill.last_used_at.as_deref().unwrap_or("never"),
        )
    }

    /// `!bg-list` — show backgrounded tasks in this channel: running first,
    /// then recently finished. One line per task: status icon, id, age, label.
    async fn cmd_bg_list(&self, channel_id: &str) -> String {
        let rows = match self.memory.store.list_background_tasks_for_channel(channel_id).await {
            Ok(r) => r,
            Err(e) => return format!("Error reading background tasks: {e}"),
        };
        if rows.is_empty() {
            return "No backgrounded tasks. Prefix any message with `!bg ` to force one.".to_string();
        }
        let now = chrono::Utc::now();
        let mut out = format!("Background tasks ({}):\n", rows.len());
        for r in &rows {
            let icon = match r.status.as_str() {
                "running" => "⏳",
                "done" => "✅",
                "error" => "✗",
                "cancelled" => "⊘",
                _ => "?",
            };
            // Use finished_at when present, else the task is still running.
            let when_str = match r.finished_at.as_deref() {
                Some(t) => chrono::DateTime::parse_from_rfc3339(t)
                    .ok()
                    .map(|dt| now.signed_duration_since(dt.with_timezone(&chrono::Utc)))
                    .map(humanize_age)
                    .unwrap_or_else(|| "?".to_string()),
                None => chrono::DateTime::parse_from_rfc3339(&r.started_at)
                    .ok()
                    .map(|dt| now.signed_duration_since(dt.with_timezone(&chrono::Utc)))
                    .map(|d| format!("running for {}", humanize_age(d)))
                    .unwrap_or_else(|| "?".to_string()),
            };
            // Compress the task text for the listing — full text is in get_background_task.
            let preview: String = r.task_text.chars().take(60).collect();
            let dots = if r.task_text.chars().count() > 60 { "…" } else { "" };
            out.push_str(&format!("{icon} {} ({}) — {preview}{dots}\n", r.id, when_str));
        }
        out
    }

    /// `!bg-cancel <id>` — best-effort cancel. Marks the task 'cancelled'; the
    /// in-flight tokio task observes this in process_message_post_topic before
    /// posting its result and skips the post. The work itself is not aborted —
    /// running it to completion was already paid for in CPU time, and aborting
    /// mid-tool-call would leave the LLM with a stale trajectory.
    async fn cmd_bg_cancel(&self, args: &str) -> String {
        // Tolerate a copy-pasted `#` prefix (the ack/list show the bare name).
        let id = args.trim().trim_start_matches('#').trim();
        if id.is_empty() {
            return "Usage: !bg-cancel <id>  (id from !bg-list)".to_string();
        }
        let row = match self.memory.store.get_background_task(id).await {
            Ok(Some(r)) => r,
            Ok(None) => return format!("No background task with id `{id}`."),
            Err(e) => return format!("Error: {e}"),
        };
        match row.status.as_str() {
            "done" | "error" | "cancelled" => {
                return format!("Task `{id}` already finished ({}).", row.status);
            }
            _ => {}
        }
        // Real cooperative stop: signal the in-flight turn on that channel to halt
        // at its next round boundary — this stops the work (and the spend), not
        // just the result post. Marking the row cancelled also suppresses the
        // post as a belt-and-braces backstop.
        let halting = self.push_steer(&row.channel_id, SteerMsg::Stop);
        match self.memory.store.finish_background_task(id, "cancelled", None).await {
            Ok(()) => {
                if halting {
                    format!("Task `{id}` — stopping it now (halts at the next step); I won't post a result.")
                } else {
                    format!(
                        "Task `{id}` cancelled — I won't post its result. \
                         (It was already past the point I can halt, so any in-flight step finishes.)"
                    )
                }
            }
            Err(e) => format!("Error cancelling: {e}"),
        }
    }

    /// `!schedules` — list active + paused schedules in this room.
    async fn cmd_schedules(&self, channel_id: &str) -> String {
        let rows = match self.memory.store.list_schedules_for_channel(channel_id).await {
            Ok(r) => r,
            Err(e) => return format!("Error reading schedules: {e}"),
        };
        if rows.is_empty() {
            return "No schedules in this room. Ask me to set one up: \"every Monday 8am, summarize last week's heartbeat alerts\".".to_string();
        }
        let now = chrono::Utc::now();
        let mut out = format!("Schedules ({}):\n", rows.len());
        for r in &rows {
            let icon = if r.status == "paused" {
                "⏸"
            } else if r.run_once {
                "1️⃣"
            } else {
                "⏰"
            };
            let next = chrono::DateTime::parse_from_rfc3339(&r.next_run_at)
                .ok()
                .map(|dt| dt.with_timezone(&chrono_tz::America::Toronto).format("%a %b %-d %-I:%M %p").to_string())
                .unwrap_or_else(|| "?".to_string());
            let when_in = chrono::DateTime::parse_from_rfc3339(&r.next_run_at)
                .ok()
                .map(|dt| dt.with_timezone(&chrono::Utc).signed_duration_since(now))
                .map(humanize_until)
                .unwrap_or_else(|| "?".to_string());
            let kind = if r.run_once { " [one-time]" } else { "" };
            out.push_str(&format!(
                "{icon} #{} {}{kind} — {} (next: {} ADT, in {when_in}, fires: {})\n",
                r.id, r.name, r.nl_description, next, r.fire_count
            ));
        }
        out
    }

    /// `!schedule <id>` — full details for one schedule.
    async fn cmd_schedule(&self, args: &str) -> String {
        let id: i64 = match args.parse() {
            Ok(n) => n,
            Err(_) => return "Usage: !schedule <id> (numeric)".to_string(),
        };
        let r = match self.memory.store.get_schedule(id).await {
            Ok(Some(r)) => r,
            Ok(None) => return format!("No schedule with id {id}."),
            Err(e) => return format!("Error: {e}"),
        };
        let next = chrono::DateTime::parse_from_rfc3339(&r.next_run_at)
            .ok()
            .map(|dt| dt.with_timezone(&chrono_tz::America::Toronto).format("%a %b %-d %Y at %-I:%M %p").to_string())
            .unwrap_or_else(|| r.next_run_at.clone());
        let cadence = if r.run_once {
            "one-time".to_string()
        } else {
            format!("cron: `{}`", r.cron_expr)
        };
        format!(
            "Schedule #{} \"{}\" [{}]\n\
             When: {} ({})\n\
             Task: {}\n\
             Next run: {} ADT\n\
             Last run: {}   Last status: {}\n\
             Fires so far: {}   Created: {}",
            r.id, r.name, r.status,
            r.nl_description, cadence,
            r.task,
            next,
            r.last_run_at.as_deref().unwrap_or("never"),
            r.last_status.as_deref().unwrap_or("—"),
            r.fire_count, r.created_at,
        )
    }

    /// `!pause-schedule` / `!resume-schedule` / `!delete-schedule` shared body.
    async fn cmd_set_schedule_status(&self, args: &str, new_status: &str) -> String {
        let id: i64 = match args.parse() {
            Ok(n) => n,
            Err(_) => return format!("Usage: !pause-schedule|!resume-schedule|!delete-schedule <id> (numeric)"),
        };
        match self.memory.store.set_schedule_status(id, new_status).await {
            Ok(true) => match new_status {
                "paused" => format!("Schedule #{id} paused — won't fire until you resume it."),
                "active" => format!("Schedule #{id} resumed."),
                "archived" => format!("Schedule #{id} deleted."),
                _ => format!("Schedule #{id} status set to {new_status}."),
            },
            Ok(false) => format!("No schedule with id {id}."),
            Err(e) => format!("Error: {e}"),
        }
    }

    /// `!forget-skill <id>` — archive a skill so it won't surface as a hint.
    async fn cmd_forget_skill(&self, args: &str) -> String {
        let id: i64 = match args.parse() {
            Ok(n) => n,
            Err(_) => return "Usage: !forget-skill <id> (numeric)".to_string(),
        };
        match self.memory.store.archive_skill(id).await {
            Ok(true) => format!("Skill #{id} archived."),
            Ok(false) => format!("No active skill with id {id}."),
            Err(e) => format!("Error: {e}"),
        }
    }

    /// `!curate-skills` — fire one curator pass immediately. Same logic the
    /// maintenance worker runs every 30 min, surfaced for manual inspection.
    async fn cmd_curate_skills(&self) -> String {
        match self.memory.curate_skills_now().await {
            Ok(r) if r.total() == 0 => "Curator pass complete: nothing to archive.".to_string(),
            Ok(r) => format!(
                "Curator pass complete: {} archived ({} unused, {} low-success, {} idle).",
                r.total(),
                r.archived_unused,
                r.archived_low_success,
                r.archived_idle
            ),
            Err(e) => format!("Curator failed: {e}"),
        }
    }

    /// Resolve a sender (either an explicit user_id from args or the message
    /// sender's mxid) to a canonical user_id via UserRegistry. Returns the
    /// resolved id and an error message if nothing matched.
    async fn resolve_profile_target(&self, arg: &str, sender: &str) -> Result<String, String> {
        let target = if arg.is_empty() { sender } else { arg };
        // Try mxid first, then bare user_id, mirroring the voice/profile chain.
        if let Ok(Some(u)) = self.user_registry.by_matrix_mxid(target).await {
            return Ok(u.user_id);
        }
        if let Ok(Some(u)) = self.user_registry.by_id(target).await {
            return Ok(u.user_id);
        }
        Err(format!("No known user matches '{target}'."))
    }

    /// `!profile [user_id]` — show the cached dialectic profile.
    async fn cmd_profile(&self, args: &str, sender: &str) -> String {
        let arg = args.trim();
        let target = match self.resolve_profile_target(arg, sender).await {
            Ok(t) => t,
            Err(e) => return e,
        };
        match self.memory.inspect_user_profile(&target).await {
            Ok(Some((text, generated_at, count))) => format!(
                "Profile for {target} (generated {generated_at}, distilled from {count} memories):\n\n{text}",
            ),
            Ok(None) => format!(
                "No cached profile for {target}. (Run !regenerate-profile {target} once they have enough memories.)",
            ),
            Err(e) => format!("Error reading profile: {e}"),
        }
    }

    /// `!regenerate-profile [user_id]` — force a fresh distillation.
    async fn cmd_regenerate_profile(&self, args: &str, sender: &str) -> String {
        let arg = args.trim();
        let target = match self.resolve_profile_target(arg, sender).await {
            Ok(t) => t,
            Err(e) => return e,
        };
        match self.memory.regenerate_user_profile(&target).await {
            Ok(()) => format!("Regenerated profile for {target}. Use !profile {target} to inspect."),
            Err(e) => format!("Profile regeneration failed: {e}"),
        }
    }

    /// `!archived-skills` — show the 20 most recently archived skills with the
    /// `archived_at` date (read from `last_used_at` proxy in the listing).
    async fn cmd_archived_skills(&self) -> String {
        let skills = match self.memory.list_archived_skills(20).await {
            Ok(s) => s,
            Err(e) => return format!("Error reading archived skills: {e}"),
        };
        if skills.is_empty() {
            return "No archived skills.".to_string();
        }
        let mut out = String::from("Recently archived skills:\n");
        for s in &skills {
            out.push_str(&format!(
                "#{} {} — uses {}/{}, last_used {}\n",
                s.id,
                s.name,
                s.success_count,
                s.use_count,
                s.last_used_at.as_deref().unwrap_or("never"),
            ));
        }
        out
    }

    /// React to the user's message with an emoji. Returns the reaction event ID.
    async fn react(&self, msg: &IncomingMessage, emoji: &str) -> Option<String> {
        let event_id = msg.event_id.as_deref()?;
        let transport = self.transports.get(&msg.transport)?;
        match transport.react(&msg.channel_id, event_id, emoji).await {
            Ok(id) => Some(id),
            Err(e) => {
                warn!("Failed to react: {e:?}");
                None
            }
        }
    }

    /// Send a notice (m.notice) to the room. Returns the event ID for later redaction.
    /// `thread_root` (when Some) keeps the notice inside the topic thread.
    #[allow(dead_code)]
    async fn send_notice(&self, msg: &IncomingMessage, text: &str, thread_root: Option<&str>) -> Option<String> {
        let transport = self.transports.get(&msg.transport)?;
        match transport.send_notice(&msg.channel_id, text, thread_root).await {
            Ok(id) => Some(id),
            Err(e) => {
                warn!("Failed to send notice: {e:?}");
                None
            }
        }
    }

    /// Send a progress notice (m.notice) for a tool call. Returns the event ID for later redaction.

    /// Redact a previously sent message.
    async fn redact_message(&self, msg: &IncomingMessage, event_id: &str) {
        if let Some(transport) = self.transports.get(&msg.transport) {
            if let Err(e) = transport.redact(&msg.channel_id, event_id).await {
                warn!("Failed to redact progress notice: {e:?}");
            }
        }
    }

    /// Remove a reaction by its event ID.
    async fn unreact(&self, msg: &IncomingMessage, reaction_event_id: &str) {
        if let Some(transport) = self.transports.get(&msg.transport) {
            if let Err(e) = transport.remove_reaction(&msg.channel_id, reaction_event_id).await {
                warn!("Failed to remove reaction: {e:?}");
            }
        }
    }

    /// Send a reply, fire-and-forget. Use `reply_with_eid` when the caller needs
    /// the event id (e.g. to persist as a topic thread root).
    async fn reply(&self, msg: &IncomingMessage, text: &str, thread_root: Option<&str>) {
        let _ = self.reply_with_eid(msg, text, thread_root).await;
    }

    /// Send a reply and return its event id, so the caller can use it as a
    /// thread anchor or for later editing. Returns None on transport failure.
    async fn reply_with_eid(
        &self,
        msg: &IncomingMessage,
        text: &str,
        thread_root: Option<&str>,
    ) -> Option<String> {
        let transport = self.transports.get(&msg.transport)?;
        match transport.send_message(&msg.channel_id, text, thread_root).await {
            Ok(eid) => Some(eid),
            Err(e) => {
                error!("Failed to send reply via {}: {e:?}", msg.transport);
                None
            }
        }
    }

    /// Drain the media queue and send any pending images to the room.
    /// `thread_root` is honored on a best-effort basis — see the matrix-sdk
    /// limitation noted on `Transport::send_image`.
    async fn send_pending_images(&self, msg: &IncomingMessage, thread_root: Option<&str>) {
        let images: Vec<crate::media::PendingImage> = {
            let mut queue = self.media_queue.lock().await;
            queue.drain(..).collect()
        };

        if images.is_empty() {
            return;
        }

        if let Some(transport) = self.transports.get(&msg.transport) {
            for image in images {
                info!("Sending image to room: {} ({} bytes, {})", image.filename, image.data.len(), image.mime_type);
                if let Err(e) = transport
                    .send_image(&msg.channel_id, &image.filename, image.data, image.mime_type, thread_root)
                    .await
                {
                    warn!("Failed to send image: {e:?}");
                }
            }
        }
    }

    /// Drain background image generation jobs and spawn watchers.
    /// Sends a placeholder text message, then edits it when the image is ready.
    /// `thread_root` is captured per-job so the placeholder + final image follow-up
    /// land in the same topic thread as the original turn.
    async fn spawn_image_jobs(&self, msg: &IncomingMessage, thread_root: Option<&str>) {
        let mut jobs: Vec<crate::media::BackgroundImageJob> = {
            let mut queue = self.job_queue.lock().await;
            queue.drain(..).collect()
        };

        if jobs.is_empty() {
            return;
        }

        for job in &mut jobs {
            // Skip if bot.rs already wired a placeholder (caption-mode reuses
            // the bot's status reply as the placeholder so there isn't a third
            // message in the thread).
            if job.placeholder_event_id.is_some() {
                continue;
            }
            let transport = match self.transports.get(&msg.transport) {
                Some(t) => t.clone(),
                None => continue,
            };

            // Send placeholder text and capture its event ID for later editing
            match transport
                .send_message(&msg.channel_id, "\u{1F3A8} Generating image, please wait...", thread_root)
                .await
            {
                Ok(event_id) => {
                    info!("Placeholder message sent: {}", event_id);
                    job.placeholder_event_id = Some(event_id);
                }
                Err(e) => {
                    warn!("Failed to send placeholder message: {e:?}");
                }
            }
        }

        let owned_thread_root: Option<String> = thread_root.map(|s| s.to_string());

        for job in jobs {
            let transport = match self.transports.get(&msg.transport) {
                Some(t) => t.clone(),
                None => continue,
            };
            let channel_id = msg.channel_id.clone();
            let job_thread_root = owned_thread_root.clone();

            tokio::spawn(async move {
                let client = reqwest::Client::builder()
                    .timeout(std::time::Duration::from_secs(30))
                    .build()
                    .unwrap();

                let start = Instant::now();
                let timeout = std::time::Duration::from_secs(300);
                let poll_interval = std::time::Duration::from_secs(2);

                info!("Background image job started: {}", job.prompt_id);

                // Poll ComfyUI history until complete
                loop {
                    if start.elapsed() > timeout {
                        warn!("Background image job timed out: {}", job.prompt_id);
                        if let Some(ref pid) = job.placeholder_event_id {
                            let _ = transport.edit_message(&channel_id, pid, "\u{274C} Image generation timed out").await;
                        }
                        return;
                    }

                    tokio::time::sleep(poll_interval).await;

                    let resp = match client
                        .get(format!("{}/history/{}", job.comfy_url, job.prompt_id))
                        .send()
                        .await
                    {
                        Ok(r) if r.status().is_success() => r,
                        _ => continue,
                    };

                    let history: std::collections::HashMap<String, serde_json::Value> =
                        match resp.json().await {
                            Ok(h) => h,
                            Err(_) => continue,
                        };

                    let Some(entry) = history.get(&job.prompt_id) else {
                        continue;
                    };

                    // Check for error
                    if let Some(status) = entry.pointer("/status/status_str") {
                        if status.as_str() == Some("error") {
                            warn!("Background image job failed: {}", job.prompt_id);
                            if let Some(ref pid) = job.placeholder_event_id {
                                let _ = transport.edit_message(&channel_id, pid, "\u{274C} Image generation failed").await;
                            }
                            return;
                        }
                    }

                    // Check for output
                    let Some(images) = entry
                        .pointer("/outputs/78/images")
                        .and_then(|v| v.as_array())
                    else {
                        continue;
                    };

                    let Some(first) = images.first() else {
                        continue;
                    };

                    let filename = first.get("filename").and_then(|v| v.as_str()).unwrap_or("");
                    let subfolder = first.get("subfolder").and_then(|v| v.as_str()).unwrap_or("");
                    let folder_type = first.get("type").and_then(|v| v.as_str()).unwrap_or("output");

                    // Fetch the image
                    let url = format!(
                        "{}/view?filename={}&subfolder={}&type={}",
                        job.comfy_url,
                        urlencoding::encode(filename),
                        urlencoding::encode(subfolder),
                        urlencoding::encode(folder_type),
                    );

                    let image_data = match client.get(&url).send().await {
                        Ok(r) if r.status().is_success() => match r.bytes().await {
                            Ok(b) => b.to_vec(),
                            Err(e) => {
                                warn!("Failed to read image bytes: {e}");
                                return;
                            }
                        },
                        _ => {
                            warn!("Failed to fetch generated image from ComfyUI");
                            return;
                        }
                    };

                    info!(
                        "⏱ Background image complete: {:?} ({} bytes)",
                        start.elapsed(),
                        image_data.len()
                    );

                    // Send real image to room
                    let img_filename = format!("muninn_{}.png", job.seed);
                    info!("Uploading generated image to Matrix: {} ({} bytes)", img_filename, image_data.len());
                    match transport
                        .send_image(&channel_id, &img_filename, image_data, "image/png", job_thread_root.as_deref())
                        .await
                    {
                        Ok(event_id) => info!("Image sent: {}", event_id),
                        Err(e) => warn!("Failed to send background image: {e:?}"),
                    }

                    // Edit the placeholder. In caption-mode we surface the
                    // LLM's held commentary here — the user sees the caption
                    // appear at the same beat as the image upload. Otherwise
                    // fall back to the legacy "✅ generated" status.
                    if let Some(ref placeholder_id) = job.placeholder_event_id {
                        let elapsed = start.elapsed().as_secs();
                        let done_msg = match job.caption.as_deref() {
                            Some(text) if !text.trim().is_empty() => text.to_string(),
                            _ => format!("\u{2705} Image generated ({elapsed}s)"),
                        };
                        info!("Editing placeholder {} ({}s, {} chars)", placeholder_id, elapsed, done_msg.len());
                        if let Err(e) = transport.edit_message(&channel_id, placeholder_id, &done_msg).await {
                            warn!("Failed to edit placeholder: {e:?}");
                        }
                    }

                    return;
                }
            });
        }
    }

    /// Start a background loop that pulses the typing indicator every 10s.
    /// Returns a TypingGuard — typing stops automatically when it's dropped.
    fn start_typing_loop(&self, msg: &IncomingMessage) -> TypingGuard {
        let token = CancellationToken::new();
        let cancel = token.clone();
        let transport = self.transports.get(&msg.transport).cloned();
        let channel_id = msg.channel_id.clone();

        tokio::spawn(async move {
            let Some(transport) = transport else { return };

            // Send initial typing notification immediately
            let _ = transport.set_typing(&channel_id, true).await;

            let mut interval = tokio::time::interval(Duration::from_secs(10));
            interval.tick().await; // consume the immediate first tick

            loop {
                tokio::select! {
                    _ = cancel.cancelled() => {
                        let _ = transport.set_typing(&channel_id, false).await;
                        return;
                    }
                    _ = interval.tick() => {
                        let _ = transport.set_typing(&channel_id, true).await;
                    }
                }
            }
        });

        TypingGuard(token)
    }
}

#[cfg(test)]
mod terminal_reply_tests {
    use super::{is_tool_failure, terminal_tool_reply};

    #[test]
    fn detects_failures() {
        assert!(is_tool_failure("Tool error: timed out"));
        assert!(is_tool_failure("Access denied: role 'guest' may not invoke music."));
        assert!(is_tool_failure("\u{274C} could not reach player"));
        assert!(!is_tool_failure("Radio-host mode enabled for media_player.zeus_desk"));
        assert!(!is_tool_failure("Playing 25 tracks"));
    }

    #[test]
    fn music_loop_gets_friendly_confirmation_not_apology() {
        // The exact Oz case: music play+dj ping-ponged, loop tripped, model
        // returned empty. We must confirm success, not invite a re-trigger.
        let reply = terminal_tool_reply(true, &["music", "music", "music", "music"]);
        assert_eq!(reply, "Done — music's going.");
        assert!(!reply.contains("garbled"));
        assert!(!reply.contains("again"));
    }

    #[test]
    fn mixed_tools_generic_done() {
        assert_eq!(
            terminal_tool_reply(true, &["music", "home_action"]),
            "Done — that's taken care of."
        );
    }

    #[test]
    fn all_failed_admits_it() {
        assert_eq!(
            terminal_tool_reply(false, &["music"]),
            "I wasn't able to finish that cleanly — mind trying again?"
        );
    }
}

#[cfg(test)]
mod tool_dedup_tests {
    use super::tool_call_key;

    #[test]
    fn same_call_same_key() {
        let a = tool_call_key("music", r#"{"action":"play","mode":"discover","player":"zeus"}"#);
        let b = tool_call_key("music", r#"{"action":"play","mode":"discover","player":"zeus"}"#);
        assert_eq!(a, b);
    }

    #[test]
    fn key_ignores_arg_order_and_whitespace() {
        let a = tool_call_key("music", r#"{"action":"play","player":"zeus"}"#);
        let b = tool_call_key("music", r#"{ "player": "zeus",  "action":"play" }"#);
        assert_eq!(a, b, "key order / whitespace must not change the dedup key");
    }

    #[test]
    fn different_args_different_key() {
        let play = tool_call_key("music", r#"{"action":"play"}"#);
        let dj = tool_call_key("music", r#"{"action":"dj"}"#);
        assert_ne!(play, dj, "play and dj are distinct calls — must both run");
    }

    #[test]
    fn different_tool_same_args_different_key() {
        let a = tool_call_key("music", r#"{"x":1}"#);
        let b = tool_call_key("home_action", r#"{"x":1}"#);
        assert_ne!(a, b);
    }

    #[test]
    fn non_json_args_fall_back_to_string() {
        assert_eq!(tool_call_key("t", "next "), tool_call_key("t", " next"));
        assert_ne!(tool_call_key("t", "next"), tool_call_key("t", "prev"));
    }
}

#[cfg(test)]
mod voice_envelope_tests {
    use super::{detect_reply_lang, parse_voice_lang_envelope};

    #[test]
    fn detects_real_santa_replies() {
        // Actual replies from the 2026-06-06 zeus-lva test where Gemma skipped
        // the envelope — these must still route to the right voice.
        let es = "¡Ho ho ho! ¡Faltan exactamente 199 días, mi querido amigo! 🎅✨ ¡Los elfos ya están organizando los estantes!";
        let en = "Ho ho ho! Yes, my dear friend? What can old Santa do for you this morning?";
        assert_eq!(detect_reply_lang(es).as_deref(), Some("es"));
        assert_eq!(detect_reply_lang(en).as_deref(), Some("en"));
    }

    #[test]
    fn detects_short_lines() {
        assert_eq!(detect_reply_lang("¡Jo jo jo! Feliz Navidad a todos.").as_deref(), Some("es"));
        assert_eq!(detect_reply_lang("Merry Christmas to all of you!").as_deref(), Some("en"));
    }

    #[test]
    fn parses_clean_envelope() {
        let (say, lang) = parse_voice_lang_envelope(r#"{"lang":"es","say":"¡Jo jo jo! Feliz Navidad."}"#).unwrap();
        assert_eq!(say, "¡Jo jo jo! Feliz Navidad.");
        assert_eq!(lang.as_deref(), Some("es"));
    }

    #[test]
    fn tolerates_fences_and_prose() {
        let raw = "Sure!\n```json\n{\"say\": \"Ho ho ho!\", \"lang\": \"en\"}\n```";
        let (say, lang) = parse_voice_lang_envelope(raw).unwrap();
        assert_eq!(say, "Ho ho ho!");
        assert_eq!(lang.as_deref(), Some("en"));
    }

    #[test]
    fn strips_bcp47_region() {
        let (_, lang) = parse_voice_lang_envelope(r#"{"lang":"es-MX","say":"Hola"}"#).unwrap();
        assert_eq!(lang.as_deref(), Some("es"));
    }

    #[test]
    fn say_without_lang_ok() {
        let (say, lang) = parse_voice_lang_envelope(r#"{"say":"Just text"}"#).unwrap();
        assert_eq!(say, "Just text");
        assert_eq!(lang, None);
    }

    #[test]
    fn plain_text_is_none() {
        // A reply that ignored the contract must fail-open (None → spoken as-is).
        assert!(parse_voice_lang_envelope("Ho ho ho, merry Christmas!").is_none());
    }

    #[test]
    fn tool_args_blob_without_say_is_none() {
        // A stray tool-args dump has no `say` → None, so it still hits the
        // existing JSON-blob garbage guard rather than being spoken.
        assert!(parse_voice_lang_envelope(r#"{"location":"Toronto","unit":"c"}"#).is_none());
    }

    #[test]
    fn empty_say_is_none() {
        assert!(parse_voice_lang_envelope(r#"{"lang":"en","say":"  "}"#).is_none());
    }
}

#[cfg(test)]
mod pleaser_tests {
    use super::TRAILING_PLEASER_RE;

    fn strip(s: &str) -> String {
        TRAILING_PLEASER_RE.replace(s, "${1}").trim_end().to_string()
    }

    /// Regression: a substantive sentence that merely *contains* a fishing
    /// phrase mid-clause must survive. This is the bug that truncated web
    /// replies at "…Since you" — the old `\s*$`-only anchor let `[^.?!\n]*`
    /// eat from the first "want to" to the closing "?".
    #[test]
    fn preserves_midclause_fishing_words() {
        let s = "I can only tell you that your archive goes back at least to 2009 or earlier.\n\nSince you want to start maintenance, would you like me to look for old newsletters or large attachments?";
        assert_eq!(strip(s), s);
    }

    /// Genuine trailing pleasers (their own sentence) are still stripped, with
    /// the preceding sentence + its terminator preserved.
    #[test]
    fn strips_genuine_trailing_pleaser() {
        assert_eq!(strip("Here's your image. Want to try another style?"), "Here's your image.");
        assert_eq!(strip("Done! Should I also restart the service?"), "Done!");
        assert_eq!(strip("I cleared 12 newsletters. Would you like me to do notifications too?"), "I cleared 12 newsletters.");
        assert_eq!(strip("All set. Anything else?"), "All set.");
    }

    /// A reply that is *entirely* a pleaser has no preceding boundary → left
    /// intact (better a fishing question than an empty reply → garbled fallback).
    #[test]
    fn keeps_whole_reply_pleaser() {
        let s = "Would you like me to look for old attachments?";
        assert_eq!(strip(s), s);
    }
}

#[cfg(test)]
mod bg_name_tests {
    use super::gen_bg_name;

    #[test]
    fn derives_readable_slug_from_task() {
        // Two salient words + a 2-hex suffix; stopwords ("the","for","to",…) dropped.
        let n = gen_bg_name("Please audit the Jellyfin episodes for missing subtitles");
        let parts: Vec<&str> = n.rsplitn(2, '-').collect(); // [suffix, head]
        assert_eq!(parts[0].len(), 2, "2-hex suffix: {n}");
        assert!(parts[0].chars().all(|c| c.is_ascii_hexdigit()), "hex suffix: {n}");
        assert_eq!(parts[1], "audit-jellyfin", "salient words, stopwords dropped: {n}");
    }

    #[test]
    fn falls_back_when_no_usable_words() {
        let n = gen_bg_name("to a the of");
        assert!(n.starts_with("task-"), "fallback: {n}");
    }

    #[test]
    fn unique_suffix_across_identical_phrasings() {
        // Same words → different handles (suffix disambiguates), so !bg-cancel is unambiguous.
        let a = gen_bg_name("audit jellyfin subtitles");
        let b = gen_bg_name("audit jellyfin subtitles");
        assert_ne!(a, b, "identical phrasings must not collide: {a} == {b}");
    }
}

#[cfg(test)]
mod routing_tests {
    use super::{route_prefer_quality, strip_quality_marker};

    /// Routine voice/chat must stay on the FAST tier — escalating these would
    /// put Gemma's speed win behind Qwen's latency for no reason.
    #[test]
    fn routine_stays_fast() {
        for t in [
            "turn on the basement light",
            "what's the weather like right now?",
            "play some music in the kitchen",
            "hola, ¿cómo estás?",
            "set a timer for ten minutes",
            "is the garage door open?",
            "thanks, that's perfect",
            "qué hora es",
        ] {
            assert!(!route_prefer_quality(t), "should be FAST: {t:?}");
        }
    }

    /// Code / research / analysis domains escalate to QUALITY (Qwen).
    #[test]
    fn heavy_domain_escalates() {
        for t in [
            "write me a rust function to parse this json",
            "research the best mini PCs under $500",
            "debug why my deploy keeps failing",
            "analyze this stack trace",
            "refactor the auth module",
            "help me design the database schema",
            "investigate the root cause of the outage",
            "optimize this SQL query",
        ] {
            assert!(route_prefer_quality(t), "should be QUALITY: {t:?}");
        }
    }

    /// Destructive / bulk data ops escalate to QUALITY so the confirm-first
    /// admin-tool flow runs on the model that completes it.
    #[test]
    fn destructive_ops_escalate() {
        for t in [
            "delete all those emails",
            "nuke them",
            "purge the Xataka newsletters",
            "empty the trash folder",
            "unsubscribe me from all of these",
            "bulk-archive everything from 2008",
            "get rid of these old messages",
            "mark all of them as read and delete",
        ] {
            assert!(route_prefer_quality(t), "should be QUALITY: {t:?}");
        }
    }

    /// Explicit natural-language markers escalate.
    #[test]
    fn explicit_phrase_escalates() {
        for t in [
            "think hard about whether we should migrate",
            "reason carefully here",
            "use the big model for this",
            "piensa bien la respuesta",
            "usa el modelo grande",
        ] {
            assert!(route_prefer_quality(t), "should be QUALITY: {t:?}");
        }
    }

    /// `!deep` / `!q` prefix is stripped and reported; bare text is untouched.
    #[test]
    fn marker_strip() {
        let (cleaned, hit) = strip_quality_marker("!deep why is the sky blue?");
        assert!(hit);
        assert_eq!(cleaned, "why is the sky blue?");

        let (cleaned, hit) = strip_quality_marker("  !q quick one");
        assert!(hit);
        assert_eq!(cleaned, "quick one");

        // Not a standalone marker — must NOT strip mid-word.
        let (cleaned, hit) = strip_quality_marker("!deeplearning is cool");
        assert!(!hit);
        assert_eq!(cleaned, "!deeplearning is cool");

        let (cleaned, hit) = strip_quality_marker("turn on the light");
        assert!(!hit);
        assert_eq!(cleaned, "turn on the light");
    }
}
