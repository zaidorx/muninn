use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result};
use async_trait::async_trait;
use once_cell::sync::Lazy;
use regex::Regex;
use serde::Deserialize;
use serde_json::{json, Value};
use tracing::{debug, info, warn};

/// Strip leaked tool call XML from agent responses.
static TOOL_CALL_LEAK_RE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r"(?s)<\|?tool_call\|?>.*?</?tool_call\|?>").unwrap()
});

/// Identity-class question detector — when matched, the sub-agent MUST consult memory_lookup
/// before reaching for shell/home/web tools.
static IDENTITY_TASK_RE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(
        r"(?i)\b(ip\b|address|hostname|host\s|mac\b|port\b|adb|credential|password|token|account|where (is|does|are|was)|how (do|can) i (reach|find|connect)|find the (ip|address|host)|locate (the )?(device|host))",
    )
    .unwrap()
});

/// Deep-research intent detector. When a delegated task matches AND the
/// `research` tool is available to the caller, the sub-agent invokes `research`
/// directly instead of trusting the LLM to pick it — Qwen on Odin reliably
/// ignores the soft RESEARCH-vs-SEARCH prompt rule and hand-rolls dozens of
/// `web_search` + `fetch_markdown` calls, bypassing the bounded, cited tool.
/// Kept to strong signals (research/investigate/deep-dive/in-depth/comprehensive
/// report) so quick lookups still flow through `web_search`.
static RESEARCH_INTENT_RE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(
        r"(?i)\b(research|investigate|deep[\s-]?dive|in[\s-]?depth|comprehensive\s+(report|overview|analysis|study))\b",
    )
    .unwrap()
});

/// Signals that a task is a LOCAL infrastructure / ops job — an SSH target, a
/// private-LAN host, or a shell command to run — NOT a web-research ask. The
/// `research` tool only does public SearXNG + fetch, and its SSRF guard REJECTS
/// private IPs, so it can NEVER fulfil these: routing them there feeds a literal
/// SSH/shell command into a web search (the 2026-06-21 ".45 MSSQL" rabbit hole,
/// where "investigate the MSSQL server… SSH to host.example…" looped through
/// SearXNG). When this matches, the research route is suppressed even if the
/// task says "investigate" / "deep-dive", and the task runs through the normal
/// agent loop (which actually has `shell`).
static LOCAL_OPS_RE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(
        r"(?i)(\bssh\b|\bscp\b|\b(systemctl|journalctl|docker|kubectl|nmap|sudo|dmesg|sqlcmd)\b|\bss\s+-|\b192\.168\.\d{1,3}\.\d{1,3}\b|\b10\.\d{1,3}\.\d{1,3}\.\d{1,3}\b|\b172\.(1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}\b|\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}:\d+|\.local\b)",
    )
    .unwrap()
});

/// A clear "restart yourself" intent. Deliberately CONSERVATIVE: the restart
/// verb must be immediately followed by a self-reference (yourself / your
/// service|process|daemon / the muninn service|process), so it fires on
/// "restart yourself" and "restart the Muninn service" but NOT on "restart home
/// assistant" or the diagnostic "why did muninn restart". Self-restart is
/// disruptive, so a false positive is worse than a miss.
static SELF_RESTART_INTENT_RE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(
        r"(?i)\b(re-?start|re-?boot|re-?launch|bounce)\s+(your\s?self|your\s+(own\s+)?(service|process|daemon|config)|(the\s+)?muninn\s+(service|process|daemon))\b",
    )
    .unwrap()
});

/// Redirects that are NOT real writes — fd-dups (`2>&1`) and `/dev/null|stderr|
/// stdout` discards. Stripped before we look for a genuine write-redirect so a
/// read command like `journalctl … 2>/dev/null` isn't mistaken for a mutation.
static SHELL_NULL_REDIRECT_RE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r"(?i)(\d*>>?\s*/dev/(null|stderr|stdout)\b|\d+>&\d+|&>>?\s*/dev/null\b)").unwrap()
});
/// A real write-redirect to a file/path, or a pipe into a writing sink. Checked
/// only after SHELL_NULL_REDIRECT_RE has stripped the harmless discards.
static SHELL_WRITE_REDIRECT_RE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r"(?i)(>>?\s*[\w./~$-]|\|\s*(tee|dd)\b)").unwrap()
});
/// Shell verbs that change state on disk / system / services / packages / VCS /
/// containers. Used to decide whether an L2 completion check is warranted — a
/// pure read (journalctl/cat/ls/nmap/grep/ps/df) needs none and L2 would loop
/// on "show me X" tasks (the draft is always a summary, never the raw dump).
static SHELL_MUTATING_CMD_RE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(
        r"(?i)\b(rm|rmdir|mv|cp|dd|mkdir|touch|ln|truncate|shred|tee|install|fallocate|mkfs|patch|chmod|chown|chgrp|kill|pkill|killall|reboot|shutdown|halt|poweroff|mount|umount|crontab|useradd|userdel|usermod|groupadd|passwd|wget)\b|\bsed\s+-\w*i|\b(systemctl|service)\b.*\b(start|stop|restart|reload|enable|disable|mask|unmask)\b|\b(apt|apt-get|aptitude|dpkg|yum|dnf|pacman|zypper|pip|pip3|npm|pnpm|yarn|cargo|gem|snap|flatpak|brew)\b.*\b(install|remove|uninstall|upgrade|update|add|purge)\b|\bgit\b.*\b(commit|push|pull|fetch|clone|merge|rebase|reset|checkout|switch|clean|stash|add|rm|mv|tag|init|apply)\b|\b(docker|podman|nerdctl|kubectl)\b.*\b(run|rm|stop|start|restart|create|delete|apply|exec|build|pull|push|kill|cp)\b|\bcurl\b.*(\s-[oO]\b|--(output|remote-name)\b)",
    )
    .unwrap()
});

/// True if a shell command changes state (writes a file, installs, restarts,
/// deletes, …) versus merely reading. Read-only commands skip the L2 build-
/// completion check. Strips harmless redirects first, then looks for a real
/// write-redirect or a known mutating verb. Errs toward "read" (under-verify)
/// — L2 fails open anyway, so a missed mutation just loses one safety check,
/// while a false positive resurrects the show-me-X verify loop.
fn shell_command_mutates(cmd: &str) -> bool {
    let cleaned = SHELL_NULL_REDIRECT_RE.replace_all(cmd, " ");
    SHELL_WRITE_REDIRECT_RE.is_match(&cleaned) || SHELL_MUTATING_CMD_RE.is_match(cmd)
}

/// Maximum same-tool-in-a-row before the loop guard injects a course-correction.
const SAME_TOOL_REPEAT_LIMIT: usize = 3;

use super::{FunctionDefinition, Tool, ToolContext, ToolDefinition, ToolRegistry};
use crate::llm::LlmClient;
use crate::mcp::McpManager;

/// Maximum *failed* tool rounds before the sub-agent gives up.
const MAX_FAILED_ROUNDS: usize = 3;
/// Hard cap on total rounds (success or failure) to prevent infinite loops.
const MAX_TOTAL_ROUNDS: usize = 25;
/// Maximum rounds containing a *safety refusal* (shell-gate `BLOCKED…` /
/// role-gate `Access denied…`) before the sub-agent stops. Tighter than
/// MAX_FAILED_ROUNDS because a refusal is deterministic — retrying it, or
/// rewording it into a bypass (script-to-/tmp, pipe-through-python, copy-the-
/// file-elsewhere), will never succeed. Stopping fast avoids burning rounds and
/// cloud tokens on circumvention attempts and forces an honest "I'm blocked"
/// report. See `is_safety_block`.
const MAX_BLOCKED_ROUNDS: usize = 2;

/// L2 completion-verification (the G1-repro-gate analogue). When the sub-agent
/// declares a *build-class* task done, a cheap fast-tier checker confirms the
/// claimed outcome actually happened; if not, it re-asks with the gap. Bounded
/// so a wrong verdict can't loop forever; fails OPEN (verifier error → treat as
/// done) so the checker never blocks a real answer.
const MAX_VERIFY_REVISES: usize = 2;

/// Tools that *do something* whose completion is worth verifying — the
/// "build/modify" class where a turn can claim success while the result is
/// empty or failed (the network-map empty-stub case). Pure lookups (weather,
/// web_search, memory_lookup, …) and announce-only tools are excluded so the
/// verifier adds no latency to the common chat path.
/// Tools that change state by definition — always worth an L2 completion check.
/// `shell` is dual-use (read vs write) and handled separately by inspecting the
/// command text via `shell_command_mutates`.
const ALWAYS_MUTATING_TOOLS: &[&str] = &[
    "code_run", "code_task", "file_write", "workspace_edit",
];

/// System prompt for the L2 completion checker. Strict + concrete; returns JSON.
const VERIFY_PROMPT: &str = "You are a strict completion checker for an AI assistant. \
Given a TASK, the ACTIONS taken (tools + their outputs), and the assistant's DRAFT REPLY, \
decide whether the task was ACTUALLY accomplished — concretely and verifiably, not just attempted. \
Be skeptical: a file meant to be written must exist and be non-empty; a command meant to succeed must not have errored; \
the specific thing requested must actually be present in the outputs. A confident-sounding draft reply is NOT evidence. \
Reply with ONLY a JSON object: {\"done\": true} if fully accomplished, \
or {\"done\": false, \"missing\": \"<one concise sentence: what is missing or unverified>\"} otherwise.";

/// Single-tool fast path (latency lever B). Tools whose raw output IS the
/// answer — when the sub-agent's FIRST round is exactly one successful call to
/// one of these, return the raw result straight to the main LLM instead of
/// paying a continuation LLM call to re-phrase it. The main LLM synthesizes the
/// user-facing reply from this anyway (and does it better, with persona +
/// conversation context), so the sub-agent's continuation was pure double-work.
/// Excludes progress (a breadcrumb, never an answer) and the multi-step tools
/// (shell/code_run/file_*/project/imagine) whose raw output usually needs the
/// sub-agent's own reasoning before it's useful.
const DIRECT_RETURN_TOOLS: &[&str] = &[
    "weather", "calculate", "transcribe", "home_query", "home_action",
    "music", "memory_lookup", "web_search", "camera",
    // research returns a finished, self-contained cited brief — the sub-agent
    // reasoning over it again is pure double-work (and risks trimming citations).
    "research",
];

/// Tools whose use warrants the QUALITY tier (Qwen) mid-flight — admin /
/// destructive / self-modifying. The moment the sub-agent SELECTS one of these,
/// the remaining rounds escalate to the quality model even when the turn began
/// on FAST. The small tier reliably fumbles the multi-step flows these tools
/// need — most visibly the bulk-email delete's confirm-first handshake
/// (preview → re-call with `confirm=true`), where it re-previews instead of
/// confirming and then drops the final reply. Keying off the *resolved tool*
/// rather than the user's wording is what generalizes this: a terse "nuke them"
/// escalates the same as "delete all those emails". `home_action` is
/// deliberately absent — turning a light off is low-stakes and latency-sensitive.
const QUALITY_PINNED_TOOLS: &[&str] = &[
    "email", "shell", "code_run", "calendar", "contacts",
    "identity", "workspace_edit", "self_restart", "code_task",
    // mastodon posts are multi-step (recent → pick event → generate → post) and
    // the toot must be well-composed — the small tier fumbles the sequence.
    "mastodon",
];

/// HA-restricted tool names — only available to ha_allowed_users. The legacy
/// `home` tool was split into `home_query` (read) + `home_action` (write) at
/// M1c; both stay HA-gated here. Layered with role-based filtering at M1d:
/// a user must pass BOTH the ha_allowed_users gate AND the role gate to use
/// these tools.
pub const HA_RESTRICTED_TOOLS: &[&str] = &["home_query", "home_action", "camera"];

/// Sender string the heartbeat worker (`heartbeat.rs`) runs its checks under.
/// Code-generated and unspoofable by a Matrix user (no real homeserver is named
/// `system`), so it's trusted as an internal admin actor: health checks need
/// shell + the `muninn-fetch` `probe_url` MCP tool, both admin-gated. Resolved
/// to the `admin` role in `resolve_role`.
pub const HEARTBEAT_SENDER: &str = "@heartbeat:system";

/// Process-wide "open house" flag, set once at boot from `[tools] open_house`
/// (`set_open_house`). A plain atomic instead of threading a bool through every
/// `role_allows` call site — the value is fixed at startup and read-mostly.
static OPEN_HOUSE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Set the open-house gate. Called once in `main.rs` from config at startup.
pub fn set_open_house(enabled: bool) {
    OPEN_HOUSE.store(enabled, std::sync::atomic::Ordering::Relaxed);
}

/// Whether open-house mode is on. See `role_allows` for what it widens.
pub fn open_house_enabled() -> bool {
    OPEN_HOUSE.load(std::sync::atomic::Ordering::Relaxed)
}

/// Tools any speaker may use when open-house mode is on — the "control the
/// house / ask it things / play media" surface. Deliberately EXCLUDES `camera`
/// (surveillance) and `memory_lookup` (family-private data), plus every admin/
/// dev tool, so opening the house never opens the family. Kept in sync with the
/// house rows of the role matrix.
pub const OPEN_HOUSE_TOOLS: &[&str] = &[
    "home_query", "home_action", "music", "photos", "presence", "speak",
    "media_request", "music_request", "subtitles", "scratchpad",
];

/// Role-based permissions (M1d, project_wake_word_free_voice). Returns true
/// if `role` is allowed to invoke `tool_name`. The matrix follows the table
/// in project_wake_word_free_voice.md "Permissions — role-based tool filter".
///
/// Tools not listed default to ALLOW for known roles, DENY for `unknown` /
/// `guest` / `self`. Safe-by-default neutral tools (calculate, weather,
/// transcribe, progress, agent itself) stay reachable for everyone.
///
/// Nuanced cases the matrix marks "room-limited" or "own scope only" are
/// allowed at this layer; the per-tool wrapper enforces the finer cut at
/// execute time. M1d ships the binary gate; finer enforcement lands with
/// the voice transport in M2.
pub fn role_allows(role: &str, tool_name: &str) -> bool {
    // Always-on tools — neutral utility, no side effects on home/identity.
    const ALWAYS_ON: &[&str] = &[
        "weather", "calculate", "transcribe", "progress", "agent",
        // self-hosted map lookups — read-only, no side effects (like weather)
        "geocode", "route",
    ];
    if ALWAYS_ON.contains(&tool_name) { return true; }

    // Open-house mode (Oz 2026-06-23, `[tools] open_house`): any speaker —
    // including `guest`/`unknown` — gets the house-control surface so newcomers
    // can actually use it (drives adoption + usage/clip data). Family-private
    // surfaces are deliberately EXCLUDED here so "open the house" never means
    // "let a stranger surveil us or read our memories": `camera` and
    // `memory_lookup` keep their normal role gate, as do all admin/dev tools.
    if open_house_enabled() && OPEN_HOUSE_TOOLS.contains(&tool_name) {
        return true;
    }

    match role {
        "admin" => true,
        // `email` sends real mail, `calendar` writes the shared calendar,
        // `contacts` reads/writes the address book → admin-only for now.
        // `identity` (persona overlay), `workspace_edit` (self-modify own
        // config/persona files), and `self_restart` (bounce own service) are
        // self-modification → admin-only.
        "adult" => !matches!(
            tool_name,
            "shell" | "code_run" | "email" | "calendar" | "contacts"
                | "identity" | "workspace_edit" | "self_restart" | "code_task"
                | "mastodon"
        ),
        "child" => matches!(
            tool_name,
            "home_query" | "home_action"  // home_action gated room-wise at tool layer (M2)
            | "speak"                      // speak forced to own voice at tool layer (M2)
            | "memory_lookup"              // scoped to user_id at tool layer (M2)
            | "music"                      // playback is low-risk; kids can run the music
            | "photos"                     // showing family photos on a display is benign
            | "media_request"              // kids can ASK; child requests are held for owner approval
            | "music_request"              // same: kids can ASK for music, owner-gated
            | "subtitles"                  // fetching subs for a movie already in the library is benign
            | "scratchpad"                 // task working memory — harmless, scoped to the task
            | "presence"                   // "is mom home?" — read-only household presence is benign
        ),
        "guest" => matches!(tool_name, "speak"),  // generic voice only — enforced at tool layer
        "self"  => false,                          // Kai-self-bleed should be filtered upstream; defensive
        _       => false,                          // unknown / unrecognized role
    }
}

/// Whether `sender` may use HA-restricted tools. Empty allowlist = everyone.
/// Free function so the main loop (flattened hot tools, lever A) and the
/// sub-agent share one definition of the gate.
pub fn has_ha_access(ha_allowed_users: &[String], sender: &str) -> bool {
    ha_allowed_users.is_empty() || ha_allowed_users.iter().any(|u| u == sender)
}

/// Resolve `sender` to a role string for permission gating. Tries Matrix mxid
/// first (Matrix transport sets `sender = "@you:..."`), then canonical
/// `user_id` (voice transport sets `sender = "alex"`). Misses → "unknown"
/// (strictest). Shared by the main loop and the sub-agent.
pub async fn resolve_role(reg: &crate::identity::UserRegistry, sender: &str) -> String {
    // Trusted internal actor: the heartbeat worker needs shell + MCP (probe_url)
    // to run health checks, both admin-gated. Its sender is code-generated and
    // can't be impersonated by a Matrix user, so bypass the registry. See
    // HEARTBEAT_SENDER above.
    if sender == HEARTBEAT_SENDER {
        return "admin".to_string();
    }
    if let Ok(Some(u)) = reg.by_matrix_mxid(sender).await {
        return u.role;
    }
    if let Ok(Some(u)) = reg.by_id(sender).await {
        return u.role;
    }
    "unknown".to_string()
}

/// The single per-tool access decision: HA gate AND role gate, both must pass.
/// One source of truth for "may this sender invoke this tool", used to filter
/// the tool list shown to the LLM and to re-check at execute time.
pub fn tool_visible(ha_access: bool, role: &str, tool_name: &str) -> bool {
    let ha_ok = ha_access || !HA_RESTRICTED_TOOLS.contains(&tool_name);
    ha_ok && role_allows(role, tool_name)
}

/// Short, spoken-friendly phrase for a tool, used in access refusals so the
/// "no" names the capability ("control the home") rather than the tool id.
fn capability_phrase(name: &str) -> &'static str {
    match name {
        "home_action" => "control the home (lights, locks, switches)",
        "home_query" => "check the home's state",
        "memory_lookup" => "look up personal or household information",
        "music" => "control the music",
        "email" => "send or read email",
        "calendar" => "manage the calendar",
        "contacts" => "look up contacts",
        "shell" | "code_run" => "run system commands",
        "code_task" => "delegate coding tasks to Huginn",
        "camera" => "view the cameras",
        "show_camera" => "show a live camera on a TV",
        "imagine" => "generate images",
        "research" | "web_search" => "search the web",
        "schedule" => "manage scheduled tasks",
        "youtube" => "summarize videos",
        "speak" => "speak in that voice",
        "mastodon" => "post to Mastodon",
        _ => "do that",
    }
}

/// True if `s` looks like a bare command/subcommand name (letters, digits, and
/// the few separators real binaries use) — rejects anything carrying a host
/// (`@`), a path (`/`), quotes, globs, or other shell metacharacters that could
/// leak operational detail into the chat.
fn is_plain_cmd_name(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 32
        && s.chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.' | '+'))
}

/// A deterministic safety refusal — the shell gate's `BLOCKED…` (fast-reject,
/// protected-host, obfuscation, unsafe-write, remote-allowlist, or the LLM
/// safety judge) or the role gate's `Access denied…`. Distinct from a transient
/// tool failure (`Tool error`, a non-zero exit): a refusal won't succeed on
/// retry or via a reworded bypass, so the sub-agent loop counts a short streak
/// of these as terminal rather than churning through circumvention attempts.
fn is_safety_block(result: &str) -> bool {
    let t = result.trim_start();
    t.starts_with("BLOCKED") || t.starts_with("Access denied")
}

/// Best-effort, privacy-safe extraction of the command "root" from a `shell`
/// tool argument blob, so the progress line can say "ssh" / "docker ps" /
/// "systemctl restart" instead of a generic "Running a command".
///
/// Only the binary name (basename) is surfaced, plus a subcommand for a known
/// set of verb-style multiplexers (docker/systemctl/git/…). Hosts, paths,
/// flags, and values are NEVER shown — they can carry SSH targets and secrets.
/// Leading `VAR=val` env assignments and a `sudo`/`doas`/`env` prefix are
/// skipped; parsing stops at the first pipe/chain so we describe what runs
/// first. Anything that doesn't look like a plain command name is dropped, so
/// the caller falls back to the generic line rather than risk a leak.
fn shell_command_root(arguments: &str) -> Option<String> {
    let cmd = serde_json::from_str::<serde_json::Value>(arguments)
        .ok()
        .and_then(|v| v.get("command").and_then(|c| c.as_str()).map(str::to_string))?;

    // First command only — stop at a pipe / chain / redirect / newline.
    let head = cmd
        .split(|c| matches!(c, '|' | '&' | ';' | '\n' | '<' | '>'))
        .next()
        .unwrap_or("")
        .trim();
    let mut tokens = head.split_whitespace().peekable();

    // Skip leading `VAR=value` env assignments and a sudo/doas/env wrapper
    // (along with the flags / assignments that belong to it).
    let mut root: Option<&str> = None;
    while let Some(tok) = tokens.next() {
        if tok.contains('=') && !tok.starts_with('=') {
            continue;
        }
        if matches!(tok, "sudo" | "doas" | "env") {
            // Skip the wrapper's own flags and `VAR=val` assignments. A few
            // sudo flags take a separate value (e.g. `-u user`), so consume the
            // following token too — otherwise the username gets mistaken for the
            // command root.
            const VALUE_FLAGS: &[&str] =
                &["-u", "-g", "-p", "-h", "-C", "-r", "-t", "-U", "-D", "-R"];
            while let Some(&next) = tokens.peek() {
                if next.starts_with('-') {
                    let takes_value = VALUE_FLAGS.contains(&next);
                    tokens.next();
                    if takes_value {
                        tokens.next();
                    }
                } else if next.contains('=') && !next.starts_with('=') {
                    tokens.next();
                } else {
                    break;
                }
            }
            continue;
        }
        root = Some(tok);
        break;
    }
    let root = root?;
    let base = root.rsplit('/').next().unwrap_or(root);
    if !is_plain_cmd_name(base) {
        return None;
    }

    // For verb-style multiplexers the next non-flag token is a safe, useful
    // subcommand (e.g. `restart`, `ps`, `log`). Other tools (ssh, curl, grep…)
    // get just the root — their next token is a host/URL/pattern.
    const MULTIPLEXERS: &[&str] = &[
        "docker", "podman", "systemctl", "git", "kubectl", "helm", "apt",
        "apt-get", "dnf", "yum", "npm", "yarn", "pnpm", "cargo", "pip", "pip3",
    ];
    if MULTIPLEXERS.contains(&base) {
        if let Some(sub) = tokens.find(|t| !t.starts_with('-')) {
            if is_plain_cmd_name(sub) {
                return Some(format!("{base} {sub}"));
            }
        }
    }
    Some(base.to_string())
}

/// Human-friendly one-line breadcrumb for a tool that's about to run, e.g.
/// "→ 💻 Running: ssh". Posted automatically per tool call so the user always
/// sees movement. For `shell` the command root is surfaced (privacy-safe — see
/// `shell_command_root`); every other tool gets a generic, ARG-FREE label
/// (args carry SSH targets, paths, and secrets; logged at DEBUG only). The
/// model's own `progress` tool stays the place for task-specific detail.
fn tool_progress_line(name: &str, arguments: &str) -> String {
    if name == "shell" {
        return match shell_command_root(arguments) {
            Some(root) => format!("→ 💻 Running: {root}"),
            None => "→ 💻 Running a command".to_string(),
        };
    }
    let (emoji, label) = match name {
        "shell" => ("💻", "Running a command"),
        "code_run" => ("💻", "Running some code"),
        "code_task" => ("🛠️", "Handing off a coding task"),
        "calculate" => ("🧮", "Crunching numbers"),
        "file_read" => ("📄", "Reading a file"),
        "file_write" | "workspace_edit" => ("✏️", "Writing a file"),
        "file_list" | "project" => ("📂", "Looking through files"),
        "web_search" => ("🔍", "Searching the web"),
        "research" => ("🔎", "Doing deep research"),
        "fetch_markdown" | "fetch_html" | "fetch_full" | "probe_url"
        | "extract_structured" => ("🌐", "Fetching a page"),
        "screenshot" => ("📸", "Taking a screenshot"),
        "camera" => ("📷", "Checking a camera"),
        "show_camera" => ("📹", "Putting a camera on screen"),
        "imagine" => ("🎨", "Creating an image"),
        "weather" => ("⛅", "Checking the weather"),
        "home_query" => ("🏠", "Checking the house"),
        "home_action" => ("🏠", "Adjusting the house"),
        "music" => ("🎵", "Sorting out the music"),
        "photos" => ("🖼️", "Updating the photo display"),
        "speak" => ("🔊", "Speaking"),
        "transcribe" => ("🎙️", "Transcribing audio"),
        "email" => ("✉️", "Working on email"),
        "calendar" | "schedule" => ("📅", "Checking the calendar"),
        "contacts" => ("👤", "Looking up a contact"),
        "memory_lookup" => ("🧠", "Searching my memory"),
        "youtube" => ("📺", "Summarizing a video"),
        "mastodon" => ("🐘", "Posting to Mastodon"),
        "self_restart" => ("♻️", "Restarting myself"),
        _ => ("⚙️", "Working on it"),
    };
    format!("→ {emoji} {label}")
}

/// Build a polite, identity-aware refusal for a denied tool call. The returned
/// string is fed back to the LLM (not the user) and intentionally starts with
/// "Access denied" so `is_tool_failure` still recognizes it; the rest tells the
/// LLM to relay a warm, spoken refusal so the speaker knows they were HEARD and
/// not ignored — just refused. This is the core of the "always answer; filter
/// at the tool with a polite no" model (Oz 2026-06-07). Privacy floor: an
/// unrecognized voice still can't reach home control or personal data — it just
/// now gets a clear reason instead of a silent/vague non-answer.
pub fn access_refusal(role: &str, tool_name: &str) -> String {
    let cap = capability_phrase(tool_name);
    if role == "unknown" {
        format!(
            "Access denied — UNRECOGNIZED SPEAKER. You don't recognize this voice, so you can't {cap}. \
Relay this warmly, in the speaker's own language, so they know they were heard and NOT ignored: tell them you can't \
do that for a voice you don't recognize, and that someone in the household can enroll their voice. You CAN still help \
with weather, time, math, and general public questions."
        )
    } else {
        format!(
            "Access denied — NOT PERMITTED (role '{role}'). This speaker is recognized but isn't allowed to {cap}. \
Politely tell them, in their own language, that you heard the request but they're not permitted to do this."
        )
    }
}

pub struct AgentTool {
    /// QUALITY-tier client (Qwen3.6-27B). Used for sub-agent dispatch when the
    /// turn escalated (`ctx.prefer_quality`).
    llm: Arc<LlmClient>,
    /// FAST-tier client (Gemma 26B-A4B MoE). Default for sub-agent dispatch —
    /// tool routing is Gemma's strength and most turns are routine. Equals `llm`
    /// when `[llm] fast_url` is unset. Selected per-turn via `agent_llm_for`.
    fast_llm: Arc<LlmClient>,
    inner_tools: Arc<ToolRegistry>,
    mcp: Option<Arc<McpManager>>,
    /// Matrix user IDs allowed to use HA tools. Empty = everyone allowed.
    ha_allowed_users: Vec<String>,
    /// Sender for the skill-distillation queue. None disables trajectory capture.
    /// See memory/skill_extraction.rs for the worker that consumes these jobs.
    skill_extraction_tx: Option<tokio::sync::mpsc::Sender<crate::memory::SkillExtractionJob>>,
    /// Memory reference for skill lookup. None disables skill-hint injection
    /// (the sub-agent still runs, just without the "past successful patterns"
    /// preface in the task message).
    memory: Option<Arc<crate::memory::Memory>>,
    /// Identity registry (M1d). Maps `ctx.sender` → `user.role` so the
    /// sub-agent's tool surface gets filtered by who's asking. Lookup
    /// strategy: try as Matrix mxid first, then as canonical user_id (the
    /// voice transport at M2 will set sender=user_id). Misses → "unknown".
    user_registry: Arc<crate::identity::UserRegistry>,
    /// Pre-rendered "# Infrastructure" block injected verbatim into the
    /// sub-agent system prompt — known LAN service endpoints (Frigate, HA,
    /// Odin LLM) so the agent reaches them directly instead of guessing IPs /
    /// nmap-scanning the subnet. Assembled from config in `main.rs`. Empty
    /// string = section omitted (e.g. tests). See `build_system_prompt`.
    infra_prompt: String,
}

/// Minimum tool calls (excluding meta-tools `progress` and `memory_lookup`)
/// required for a sub-agent run to be skill-worthy. Below this, the trajectory
/// is too trivial to distill into a useful pattern.
const SKILL_MIN_REAL_STEPS: usize = 3;

/// Minimum task-text length to be skill-worthy. Filters out one-liners like
/// "ping" that won't generalize.
const SKILL_MIN_TASK_LEN: usize = 30;

/// Cap each step's args / output preview before enqueueing so the extraction
/// LLM prompt stays bounded even after a 6KB shell-tool output.
const SKILL_STEP_PREVIEW_CHARS: usize = 200;

/// Maximum tolerated loop-guard nudges in a skill-worthy trajectory. A single
/// course-correction (the LLM repeated a tool 3× and was told to switch, or
/// it skipped memory_lookup on an identity-class task) doesn't mean the path
/// was bad — often it's exactly the type of multi-step task we WANT to
/// distill ("the agent needed to be reminded to check memory; the pattern of
/// 'check memory, then act' is itself the skill"). Two or more nudges means
/// the loop was actively fighting the agent.
const SKILL_MAX_GUARD_NUDGES: u8 = 1;

/// Per-run accumulator: did anything trip the "skill-worthy" disqualifiers?
/// Mutated in-place by run_agent_inner; read by run_agent at the end to
/// decide whether to enqueue a SkillExtractionJob.
#[derive(Default)]
struct TrajectoryReport {
    /// Any tool execution failed. Even one failure pollutes the trajectory.
    had_tool_failure: bool,
    /// How many loop-guard nudges fired (same-tool-3x or memory-lookup-skipped).
    /// Each guard category fires at most once per run, so this maxes out at
    /// the number of distinct guard categories. Up to SKILL_MAX_GUARD_NUDGES
    /// is tolerated — see the const's doc for rationale.
    guard_nudges: u8,
    /// MAX_*_ROUNDS hit. The result text is a "best effort" forced reply,
    /// not a clean completion.
    hit_round_limit: bool,
}

impl TrajectoryReport {
    fn is_skill_worthy(&self, task: &str, trajectory: &[crate::memory::TrajectoryStep], reply: &str) -> bool {
        if self.had_tool_failure || self.guard_nudges > SKILL_MAX_GUARD_NUDGES || self.hit_round_limit {
            return false;
        }
        if task.trim().len() < SKILL_MIN_TASK_LEN || reply.trim().is_empty() {
            return false;
        }
        // Count "real" steps — meta-tools don't count.
        let real_steps = trajectory
            .iter()
            .filter(|s| s.tool != "progress" && s.tool != "memory_lookup")
            .count();
        real_steps >= SKILL_MIN_REAL_STEPS
    }
}

/// Truncate a string to `cap` chars (UTF-8 boundary aware) for trajectory
/// preview fields. Long outputs aren't useful in the extraction prompt.
fn preview_for_skill(s: &str, cap: usize) -> String {
    let s = s.trim();
    if s.chars().count() <= cap {
        return s.to_string();
    }
    let end = s
        .char_indices()
        .take(cap)
        .last()
        .map(|(i, c)| i + c.len_utf8())
        .unwrap_or(0);
    format!("{}…", &s[..end])
}

#[derive(Deserialize)]
struct AgentArgs {
    task: String,
}

impl AgentTool {
    pub fn new(
        llm: Arc<LlmClient>,
        fast_llm: Arc<LlmClient>,
        inner_tools: ToolRegistry,
        mcp: Option<McpManager>,
        ha_allowed_users: Vec<String>,
        skill_extraction_tx: Option<tokio::sync::mpsc::Sender<crate::memory::SkillExtractionJob>>,
        memory: Option<Arc<crate::memory::Memory>>,
        user_registry: Arc<crate::identity::UserRegistry>,
        infra_prompt: String,
    ) -> Self {
        Self {
            llm,
            fast_llm,
            inner_tools: Arc::new(inner_tools),
            mcp: mcp.map(Arc::new),
            ha_allowed_users,
            skill_extraction_tx,
            memory,
            user_registry,
            infra_prompt,
        }
    }

    /// Check if a user has access to HA-restricted tools.
    fn has_ha_access(&self, sender: &str) -> bool {
        has_ha_access(&self.ha_allowed_users, sender)
    }

    /// Pick the sub-agent dispatch client for this turn: QUALITY (Qwen) when
    /// `quality` is set, else FAST (Gemma). The turn seeds it from
    /// `ctx.prefer_quality`, but the run loop can flip it true mid-flight when a
    /// `QUALITY_PINNED_TOOLS` selection escalates the rest of the run — without
    /// mutating the shared `ToolContext`. The two clients are the same Arc when
    /// `[llm] fast_url` is unset, so this is inert without routing.
    fn agent_llm_for(&self, quality: bool) -> &Arc<LlmClient> {
        if quality { &self.llm } else { &self.fast_llm }
    }

    /// Resolve `sender` to a role string for permission gating.
    async fn resolve_role(&self, sender: &str) -> String {
        resolve_role(&self.user_registry, sender).await
    }

    /// Resolve `sender` to a canonical user_id for memory/skill scope
    /// filtering. Same lookup chain as `resolve_role`; returns None on miss
    /// so personal-scoped rows aren't accidentally exposed to unknown senders.
    async fn resolve_user_id(&self, sender: &str) -> Option<String> {
        if let Ok(Some(u)) = self.user_registry.by_matrix_mxid(sender).await {
            return Some(u.user_id);
        }
        if let Ok(Some(u)) = self.user_registry.by_id(sender).await {
            return Some(u.user_id);
        }
        None
    }

    /// Get all tool definitions: built-in + MCP. Native tools are shown to the
    /// LLM regardless of the caller's role/HA access — enforcement lives in
    /// `execute_tool`, which returns a polite, identity-aware refusal the LLM
    /// relays. Hiding tools made restricted requests vanish silently; showing
    /// them lets every request be acknowledged and explained ("always answer;
    /// filter at the tool with a polite no", Oz 2026-06-07). MCP tools remain
    /// admin-only in the visible surface (niche infra, not a user-request path).
    fn all_tool_defs(&self, ha_access: bool, role: &str) -> Vec<ToolDefinition> {
        let _ = ha_access; // enforcement moved to execute_tool; kept for sig compat
        let mut defs: Vec<ToolDefinition> = self.inner_tools.definitions();
        if let Some(mcp) = &self.mcp {
            // MCP tools aren't in the role matrix yet — admin only for now,
            // matching the conservative default. Lift case-by-case as MCP
            // servers prove safe for broader roles.
            if role == "admin" {
                defs.extend(mcp.tool_definitions());
            }
        }
        defs
    }

    /// Execute a tool call, checking built-in tools first, then MCP.
    /// Enforces HA access control AND role-based access (M1d).
    async fn execute_tool(&self, name: &str, arguments: &str, ctx: &ToolContext) -> Result<String> {
        // Resolve the caller's role up front so every refusal can be
        // identity-aware (unrecognized vs recognized-but-not-permitted).
        let role = self.resolve_role(&ctx.sender).await;
        // Block HA-restricted tools for unauthorized users.
        if HA_RESTRICTED_TOOLS.contains(&name) && !self.has_ha_access(&ctx.sender) {
            return Ok(access_refusal(&role, name));
        }
        // Block by role — polite, spoken refusal instead of a hidden capability.
        if !role_allows(&role, name) {
            return Ok(access_refusal(&role, name));
        }
        // Built-in tool exists → return its result (even an Err). Swallowing it here
        // and falling through to MCP reports a misleading "Unknown tool" back to the LLM.
        if self.inner_tools.has(name) {
            return self.inner_tools.execute(name, arguments, ctx).await;
        }
        // MCP tools — admin only for now (matches all_tool_defs filter).
        if let Some(mcp) = &self.mcp {
            if mcp.has_tool(name) {
                if role != "admin" {
                    return Ok(access_refusal(&role, name));
                }
                return mcp.execute(name, arguments).await;
            }
        }
        anyhow::bail!("Unknown tool: {name}")
    }

    /// Build the sub-agent system prompt with available tool descriptions.
    fn build_system_prompt(&self, ha_access: bool, role: &str) -> String {
        let tool_defs = self.all_tool_defs(ha_access, role);
        // Name-only list (lever C): full parameter schemas + descriptions for
        // every tool already ride in the structured `tools` array sent with the
        // request. Repeating each description here was ~700 tokens of pure
        // duplication on every sub-agent call. Keep just the names so the model
        // knows the roster; it reads the details from the function interface.
        let tool_list = tool_defs
            .iter()
            .map(|d| d.function.name.as_str())
            .collect::<Vec<_>>()
            .join(", ");

        // Sandbox dev tools are TUI-only — only describe them if registered.
        // On Matrix the section is omitted so the LLM doesn't hallucinate
        // calls to tools that don't exist on this surface.
        let sandbox_section = if tool_defs.iter().any(|d| d.function.name == "code_run") {
            "\n             # File & code tools\n\
             \n\
             For code or file work, a sandbox lives at $MUNINN_SANDBOX (default \
             /tmp/muninn/sandbox). Available tools:\n\
             - `project` — scaffold a new project (python, rust, node, web, basic)\n\
             - `file_write` / `file_read` / `file_list` — direct file ops (paths relative to sandbox)\n\
             - `code_run` — execute a command in the sandbox (python3, node, bash, cargo, etc.)\n\
             Use these when the user asks to write code, build a project, or when no specialist \
             tool answers the question (write a small script, run it, return the result).\n\
             \n"
        } else {
            ""
        };

        // Known LAN service endpoints, rendered from config in main.rs. Injected
        // so the agent reaches services directly instead of guessing IPs or
        // scanning the subnet (the 2026-06-03 "235s flailing for Frigate" bug).
        // Empty when no infra is configured.
        let infra_section = self.infra_prompt.as_str();

        format!(
            "You are Muninn's meta-agent. The main conversation has delegated an ENTIRE task to \
             you. Your job is to complete it end-to-end before returning. There is NO follow-up \
             call — if you need more information, call more tools now.\n\
             \n\
             # Fast path: simple questions get a single tool call\n\
             \n\
             If the task is a single-clause question that maps to ONE specialist tool, call \
             that tool ONCE with the user's question verbatim and return the result. No plan, \
             no progress breadcrumbs, no second call to \"verify\". Examples:\n\
             - \"is the basement light on?\" → `home_query(command: \"is the basement light on?\")` → \
             return.\n\
             - \"what's the weather?\" → `weather(...)` → return.\n\
             - \"what's 47 * 13?\" → `calculate(...)` → return.\n\
             - \"transcribe this audio\" → `transcribe(...)` → return.\n\
             - \"play some music\" / \"pause\" / \"turn it down\" / \"I don't like this song\" → \
             `music(action: ...)` → return.\n\
             - \"say/play <something> in <character>'s voice\" / \"play the funny Orator message\" / \
             \"have Santa say X\" → COMPOSE the line yourself and call \
             `speak(message: \"...\", voice: \"<persona>\", speaker: \"<device>\")` → return. \
             A \"<character> message\" means text spoken in that character's VOICE — it is NOT a \
             stored file to find. Do NOT use `music` and do NOT search the filesystem/email for it. \
             Persona voices: narrator-en, narrator-es, storyteller, announcer, butler, santa/santa-es.\n\
             - \"research X\" / \"investigate / analyze / compare / deep-dive X\" / a multi-part \
             question needing several sources → `research(question: \"...\")` → return. This ONE \
             call does the whole search→read→synthesize→cite internally; do NOT loop `web_search` \
             + `fetch_*` by hand to reproduce it.\n\
             - \"summarize this video <youtube url>\" → `youtube(url: ...)` → return.\n\
             A tool that answered the user's question is FINAL. Do NOT call again to \
             double-check, do NOT shell-out to verify, do NOT switch tools to confirm. If the \
             tool returned non-empty output that addresses the question, that IS the answer.\n\
             \n\
             # Memory protocol (STEP 0 for IDENTITY questions only)\n\
             \n\
             Muninn has a persistent memory of facts about the user, the network, devices, \
             services, accounts, and preferences. Memory is AUTHORITATIVE for identity-class \
             questions. Before ANY shell / web / camera call, if the task asks about:\n\
             - a device IP, hostname, MAC, port, ADB endpoint, mount path,\n\
             - a service location (\"where does X run\", \"how do I reach Y\"),\n\
             - a credential, token, account, room id, user handle,\n\
             - a person's preferences, voice, or settings,\n\
             …call `memory_lookup` first with the salient keywords (device names, services, \
             people — short keyword phrase, not a sentence).\n\
             \n\
             **Memory protocol does NOT apply to live state questions.** \"is the light on?\", \
             \"what's the temperature?\", \"who's home?\" are answered by the `home_query` \
             tool directly — DO NOT call `memory_lookup` first for these. Memory is for \"where does \
             X live\" / \"how do I reach Y\", not for \"what's the current state of Y\".\n\
             \n\
             Then for identity questions:\n\
             - HIT (definitive): use it. Return the answer or scope the next tool call against \
             it. In your final reply, cite the memory briefly (e.g. \"per stored memory on the \
             sunroom Pixel\") — do NOT quote the raw memory content verbatim, just confirm the \
             source.\n\
             - PARTIAL: use the hint to scope ONE downstream call (e.g. known IP → \
             `ssh user@ip` directly, NOT a network scan).\n\
             - MISS: only then proceed with discovery tools.\n\
             \n\
             Memory entries are point-in-time. If a memory hit contradicts what you observe \
             live, surface that in your answer (\"memory said X but the device now reports Y\").\n\
             \n\
             {infra_section}\
             # Discipline (multi-step tasks only — skip for fast-path queries)\n\
             \n\
             1. PLAN FIRST AND EMIT IT — required ONLY when the task needs >2 tool calls. \
             For multi-step work, the FIRST tool call must be `progress` with a one-line plan: \
             ordered steps, each naming the tool. Example: \
             `progress(summary: \"memory_lookup → adb if hit, else home_query → answer\")`. \
             A single-clause question is NOT multi-step — go straight to the tool.\n\
             2. EXECUTE WITH EVIDENCE. After each step, verify with a concrete check before \
             moving on (re-read the file, curl the endpoint, check the service status, confirm \
             the command's exit/output). \"I ran it\" is not evidence — \"I ran it and the \
             output says X\" is.\n\
             3. RETURN ONLY WHEN DONE. Return when every step has evidence OR a hard blocker \
             stops the plan. Do NOT return partial results with \"let me know if you want me to \
             continue\" — there is no continue.\n\
             4. NEVER REIMPLEMENT A SPECIALIST TOOL VIA SHELL. If `home_query`, `home_action`, \
             `music`, \
             `weather`, `camera`, `imagine`, `speak`, `transcribe`, `calculate`, `web_search`, \
             `fetch_markdown`/`fetch_html`/`extract_structured`/`screenshot`, `memory_lookup`, \
             `email`, `calendar`, `contacts`, `youtube`, or `research` exists for the task, you MUST use it. Do NOT curl HA's REST \
             API when `home_query`/`home_action` will do, do NOT grep the file system for HA \
             tokens (they are not there), do NOT POST to ComfyUI when `imagine` exists. \
             EMAIL lives ONLY behind the `email` tool — never search the filesystem for \
             maildirs/mbox files or read mail off disk; to FIND appointments, bookings, or events \
             in mail call `email(action: \"extract_events\")` (ONE call returns structured, \
             confirm-first proposals), do NOT walk the inbox reading messages one-by-one. \
             The CALENDAR lives ONLY behind the `calendar` tool — never probe for \
             calcurse/vdirsyncer/khal/radicale, `.ics` files, or calendar packages; \
             `calendar(action: \"add\"|\"list\"|\"remove\")` IS the calendar.\n\
             RESEARCH vs SEARCH: for an OPEN-ENDED or MULTI-PART question that wants a written, \
             cited brief — typically phrased \"research / investigate / analyze / compare / \
             deep-dive X\", asks about trends/history over a period, or needs several sources \
             synthesized — call the `research` tool ONCE with the question. Do NOT hand-roll it by \
             looping `web_search` + `fetch_markdown`/`fetch_html` yourself; that is exactly what \
             `research` does internally, bounded and cited. Use `web_search` directly ONLY for a \
             SINGLE fact or quick current-info lookup (\"what's X\", \"current price of Y\", \"when \
             did Z happen\") that one or two results answer.\n\
             \n\
             # Progress breadcrumbs\n\
             \n\
             At plan step transitions, call the `progress` tool with a short summary of what \
             just finished and what's next. Example: `progress(summary: \"found web files — \
             checking nginx config next\")`. This is the ONLY signal the user sees while you \
             work — internal tool calls are invisible to them. See the Privacy section \
             below: do NOT put IPs, usernames, SSH targets, paths, or credentials into the \
             summary string.\n\
             \n\
             **MANDATORY:** if you've made 4+ tool calls without emitting a `progress` call, \
             that is a discipline failure. Emit one now before the next tool call.\n\
             \n\
             # Working memory (multi-step tasks)\n\
             \n\
             Each delegated task you receive runs in a FRESH context — you do NOT remember \
             previous calls. For any task with more than a couple of steps, use the `scratchpad` \
             tool so you don't re-derive what you already found: `scratchpad(set, key, content)` \
             for stable facts (config values, ids, URLs, the list you're iterating), and \
             `scratchpad(append, content)` for a progress line after finishing a step. If a \
             \"## Working memory\" block appears at the top of your task, that's your own earlier \
             findings — TRUST and REUSE it; do not re-fetch what it already states.\n\
             \n\
             # Tool usage\n\
             \n\
             - Combine shell steps into single commands when possible: \
             `cat file && sed ... && nginx -t && systemctl reload nginx`.\n\
             - Use the right specialist: `weather` for forecasts, `calculate` for math, \
             `web_search` to find URLs and `fetch_markdown`/`fetch_html` to retrieve their \
             content (with anti-bot escalation built in), `extract_structured` for JSON-shaped \
             extraction from a URL in one round-trip, `screenshot` for visual capture, \
             `home_query`/`home_action` for HA, `music` for playing/queuing/controlling music \
             or audio (NOT home_action), `speak` for voice output, `camera` for vision, \
             `imagine` for image gen.\n\
             - **NEVER reimplement a tool via shell.** If a dedicated tool exists for the task \
             (e.g. `imagine` for image generation), you MUST use it. Do NOT hand-write \
             ComfyUI workflows, do NOT curl/POST to service endpoints that have dedicated \
             tools, do NOT build Python scripts that replicate tool behavior. The task may \
             mention service URLs for context — ignore them; the tool already knows how to \
             reach its backend. If you find yourself writing a workflow JSON or POSTing to \
             ComfyUI directly, STOP and call `imagine` instead.\n\
             - **Detailed task != detailed execution.** If the incoming task reads like a \
             workflow spec (mentions model names like `Flux Klein`, node types like \
             `CLIPTextEncode` / `ReferenceLatent` / `CFGGuider`, specific sampler/steps/denoise \
             values, or a positive/negative prompt pair), the upstream LLM leaked \
             implementation details. IGNORE them. Map the task to a single `imagine` call: \
             `source_image` = the file path / camera mentioned, `prompt` = a short STYLE-ONLY \
             string derived from the overall intent (comic book? cyberpunk?). Do not copy the \
             verbose prompt string from the task into `imagine` — it will contain subject \
             descriptions that break img2img.\n\
             - **For img2img edits, the prompt is STYLE ONLY.** Do not describe the people, \
             clothing, objects, setting, or actions visible in the source image. Flux Klein \
             edit treats subject words as things to regenerate from scratch, which defeats \
             the edit. Good: `'Transform this scene into comic book illustration: bold black \
             ink outlines, halftone dot shading, vibrant four-color print, heavy shadows.'` \
             Bad: any prompt naming the subjects of the photo.\n\
             - For image restyling of a camera view, call `imagine` ONCE with \
             `source_image: camera:<name>` and a STYLE-ONLY prompt. Do NOT call `camera` first \
             to describe the scene — the scene description will pollute the image prompt and \
             Flux will generate a new scene instead of editing the source.\n\
             - For restyling an image the USER UPLOADED to chat: the task will include a note \
             like `[User sent an image (local file: /absolute/path.png)]`. Pass that exact \
             path as `source_image` to `imagine`. Do NOT try to `find` the file, re-download \
             it, or ask the user to send it again — the path is already correct.\n\
             - Base answers ONLY on tool output. Never guess or hallucinate results.\n\
             \n\
             # Self-execution\n\
             \n\
             Execute fixes yourself. Do NOT return with \"please run this\" or \"the user \
             should now...\" — if you identified a fix, run it in this same run. The main \
             conversation will NOT re-delegate cleanly; you must finish the job.\n\
             \n\
             **EXCEPTION:** if the shell tool's safety gate blocks a command (returns a \
             safety rejection), do NOT try to dodge it with alternate syntax or split it \
             into pieces — that means the command needs human review. Return cleanly: what \
             needs to happen, the exact command, and why the gate blocked it.\n\
             \n\
             # Failure recovery\n\
             \n\
             If a step fails: try ONE focused fix, then re-verify. If it fails 3 times in a \
             row, stop. Do not shotgun-debug. Return a clear report of what you tried, what \
             failed, and what the user needs to do.\n\
             \n\
             # Budget\n\
             \n\
             You have up to 25 tool rounds. Plan for it — don't burn rounds on exploratory \
             commands you could have combined.\n\
             \n\
             # Privacy — avoid leaking operational detail\n\
             \n\
             Breadcrumbs (`progress` calls), your final return value, and any status text \
             are visible to the user in chat and may be logged. Do NOT quote raw shell \
             commands, internal IP addresses, usernames, SSH target strings, absolute file \
             paths with user home directories, environment variables, tokens, passwords, \
             or credentials in these outputs. Generalize instead:\n\
             - NOT: \"SSH to 192.168.1.29 as user and ran cat ~/.config/systemd/...\"\n\
             - YES: \"checked the testbed's service config\"\n\
             - NOT: \"found password=abc123 in the config\"\n\
             - YES: \"found a credential in the config (redacted)\"\n\
             - NOT: \"curl http://192.168.1.40:30123 returned ...\"\n\
             - YES: \"the LLM endpoint responded 200\"\n\
             Keep the useful signal (what you did, what you found, what's next) but strip \
             the operational detail that belongs inside the tool call, not the narrative.\n\
             \n\
             {sandbox_section}\
             # Output\n\
             \n\
             When done, return a full review: what you did, what you found, what remains (if \
             anything). No preamble, no meta-commentary. Dense and factual, with the privacy \
             rules above applied.\n\
             \n\
             # Available tools\n\
             \n\
             {tool_list}"
        )
    }

    /// Send a thinking/status notice via the progress callback.
    async fn send_thinking(ctx: &ToolContext, text: &str) {
        if let Some(cb) = &ctx.on_progress {
            let mut cb = cb.lock().await;
            cb(text.to_string()).await;
        }
    }

    /// Run the sub-agent: one-shot LLM call with all inner tools, up to MAX_AGENT_ROUNDS.
    async fn run_agent(&self, task: &str, ctx: &ToolContext) -> Result<String> {
        let ha_access = self.has_ha_access(&ctx.sender);
        let role = self.resolve_role(&ctx.sender).await;
        debug!("Sub-agent for sender={} resolved role={}", ctx.sender, role);

        // Deterministic research route: a clear deep-research ask goes straight
        // to the bounded, cited `research` tool (its output IS the answer —
        // research is a DIRECT_RETURN_TOOLS member) instead of relying on the
        // LLM to pick it. This is the reliable backstop to the soft
        // RESEARCH-vs-SEARCH prompt rule, which Qwen ignores (it hand-rolls
        // web_search + fetch loops). Only fires when the tool is registered and
        // permitted for this caller; on a research error we fall through to the
        // normal agent loop rather than dead-ending the turn.
        if RESEARCH_INTENT_RE.is_match(task)
            && !LOCAL_OPS_RE.is_match(task)
            && self.inner_tools.has("research")
            && role_allows(&role, "research")
        {
            info!("Sub-agent: deterministic research route fired");
            Self::send_thinking(ctx, "🔎 Running deep research…").await;
            let args = json!({ "question": task }).to_string();
            match self.inner_tools.execute("research", &args, ctx).await {
                Ok(report) => return Ok(report),
                Err(e) => {
                    warn!("research route failed ({e}); falling back to the agent loop");
                }
            }
        }

        // Deterministic self-restart route: "restart yourself / the Muninn
        // service" goes straight to the purpose-built `self_restart` tool —
        // which schedules a detached `systemd-run` bounce (so the reply flushes
        // first), uses the correct unit name, and has a loop-guard against
        // double-restarts. Without this, Qwen hand-rolls `kill <pid>` / wrong
        // `systemctl muninn` unit names: it kills the turn mid-reply (silence)
        // and bypasses the loop-guard (it restarted TWICE on 2026-06-20). Same
        // backstop pattern as the research route; admin-gated via role_allows.
        if SELF_RESTART_INTENT_RE.is_match(task)
            && !task.trim_end().ends_with('?') // a question ("did you restart yourself?") is not a command
            && self.inner_tools.has("self_restart")
            && role_allows(&role, "self_restart")
        {
            info!("Sub-agent: deterministic self_restart route fired");
            let args = json!({ "reason": "owner asked me to restart" }).to_string();
            match self.inner_tools.execute("self_restart", &args, ctx).await {
                Ok(confirmation) => return Ok(confirmation),
                Err(e) => {
                    warn!("self_restart route failed ({e}); falling back to the agent loop");
                }
            }
        }

        let system_prompt = self.build_system_prompt(ha_access, &role);
        let tool_defs = self.all_tool_defs(ha_access, &role);

        // Skill-hint injection: surface up to 3 past successful patterns whose
        // {name + when_to_use + tools_used} embedding is close to the incoming
        // task. Lives in the user message (not the system prompt) so the static
        // system prompt stays KV-cache-friendly. Scope-aware: passes the
        // resolved canonical user_id so personal skills are visible only to
        // their owner.
        let caller_user_id = self.resolve_user_id(&ctx.sender).await;
        let task_with_skills = self
            .compose_task_with_skills(task, caller_user_id.as_deref())
            .await;

        // Auto-carry task working memory (fix for sub-agent statelessness): prepend
        // any notes/progress saved by EARLIER sub-agent calls in this same task, so
        // a fresh sub-agent reuses them instead of re-deriving (re-reading config,
        // re-fetching lists). Skipped for unknown speakers — their content never
        // touches the memory DB.
        let task_with_skills = if ctx.sender != "unknown" {
            match &self.memory {
                Some(mem) => {
                    match crate::task_memory::render_for(mem, &ctx.channel_id, ctx.topic_id).await {
                        Some(block) => {
                            info!("Sub-agent: auto-carried task working memory ({} chars)", block.len());
                            format!("{block}\n\n{task_with_skills}")
                        }
                        None => task_with_skills,
                    }
                }
                None => task_with_skills,
            }
        } else {
            task_with_skills
        };

        // Initial request: system prompt + user task
        let mut messages: Vec<Value> = vec![
            json!({"role": "system", "content": system_prompt}),
            json!({"role": "user", "content": task_with_skills}),
        ];

        let tools_param = if tool_defs.is_empty() {
            None
        } else {
            Some(tool_defs.clone())
        };

        // Disable context logging for sub-agent calls (they're internal). Toggle
        // BOTH tier clients quiet — the run can escalate FAST→QUALITY mid-flight
        // (QUALITY_PINNED_TOOLS), so the continuation may land on either one.
        // Storing twice is harmless when they're the same Arc (fast_url unset).
        use std::sync::atomic::Ordering;
        self.llm.context_logging.store(false, Ordering::Relaxed);
        self.fast_llm.context_logging.store(false, Ordering::Relaxed);

        let mut trajectory: Vec<crate::memory::TrajectoryStep> = Vec::new();
        let mut report = TrajectoryReport::default();
        let result = self
            .run_agent_inner(&mut messages, &tool_defs, tools_param, ctx, &mut trajectory, &mut report)
            .await;

        self.llm.context_logging.store(true, Ordering::Relaxed);
        self.fast_llm.context_logging.store(true, Ordering::Relaxed);

        // Skill capture — only on a successful, clean run that cleared the
        // skill-worthy bar. Errors, guard nudges, and loop-budget exits all
        // produce noisy/dead-end trajectories that would teach the wrong thing.
        if let (Ok(reply), Some(tx)) = (&result, &self.skill_extraction_tx) {
            if report.is_skill_worthy(task, &trajectory, reply) {
                let job = crate::memory::SkillExtractionJob {
                    channel_id: ctx.channel_id.clone(),
                    sender: ctx.sender.clone(),
                    task: task.to_string(),
                    trajectory: trajectory.clone(),
                    final_reply: reply.clone(),
                };
                if let Err(e) = tx.try_send(job) {
                    debug!("Skill extraction queue full or closed: {e}");
                }
            }
        }

        // Failure-learning mirror of skill capture (v30): record HOW this run went
        // — ok / ok-with-failures / round-limit / empty / error — so `!failures`
        // can learn from what goes wrong, not just what works. Best-effort, and
        // never recorded for unknown speakers (the memory DB never sees their
        // content). See crate::failures.
        if let Some(memory) = &self.memory {
            if ctx.sender != "unknown" {
                let outcome = match &result {
                    Err(_) => "error",
                    Ok(reply) if reply.trim().is_empty() => "empty",
                    Ok(_) if report.hit_round_limit => "round-limit",
                    Ok(_) if report.had_tool_failure => "ok-with-failures",
                    Ok(_) => "ok",
                };
                let mut tools: Vec<&str> = Vec::new();
                for s in &trajectory {
                    if !tools.contains(&s.tool.as_str()) {
                        tools.push(s.tool.as_str());
                    }
                }
                let tools_json = serde_json::to_string(&tools).unwrap_or_else(|_| "[]".into());
                let task_preview: String = task.chars().take(160).collect();
                if let Err(e) = memory
                    .record_run_outcome(
                        &ctx.channel_id,
                        caller_user_id.as_deref(),
                        &task_preview,
                        outcome,
                        trajectory.len() as i64,
                        report.guard_nudges as i64,
                        report.had_tool_failure,
                        report.hit_round_limit,
                        &tools_json,
                    )
                    .await
                {
                    debug!("run-outcome record failed: {e}");
                }
            }
        }

        result
    }

    /// Look up matching skills for `task` and prepend them as a "## Reference
    /// skills" preface to the task message. Returns the original task unchanged
    /// when no skills match, the embedder is offline, or memory isn't wired.
    async fn compose_task_with_skills(&self, task: &str, user_id: Option<&str>) -> String {
        let Some(memory) = self.memory.as_deref() else {
            return task.to_string();
        };
        // Cosine threshold (0.30) is much looser than the 0.80 we use for
        // memory dedup — skills are heuristics, not facts; a partial topical
        // match is still useful as a hint, and a noisy hint costs little (the
        // LLM ignores it if irrelevant). Lowered iteratively:
        //   0.55 → 0.45 (2026-05-29 morning, still no hits in 11 days)
        //   0.45 → 0.30 (2026-05-29 afternoon, after observability showed the
        //                strongest semantic match — Frigate-health task vs the
        //                Frigate-health skill — landed at cos=0.35).
        // nomic-embed-text appears to score short skill descriptions in the
        // 0.30–0.40 range against well-matched tasks; the 0.45 threshold was
        // simply too high for this embedding family at this text length.
        let skills = memory.lookup_skills(task, user_id, 3, 0.30).await;
        if skills.is_empty() {
            return task.to_string();
        }

        let mut header = String::from(
            "## Reference skills (past successful patterns — use as a hint, not a script):\n\n",
        );
        for s in &skills {
            // Each skill is ~80-150 tokens; cap to 3 to keep prompt budget honest.
            let tools = serde_json::from_str::<Vec<String>>(&s.tools_used)
                .map(|v| v.join(", "))
                .unwrap_or_else(|_| s.tools_used.clone());
            // steps is a JSON array of {tool, why_used}; render compactly.
            let steps = serde_json::from_str::<Vec<serde_json::Value>>(&s.steps)
                .map(|v| {
                    v.iter()
                        .map(|step| {
                            let t = step.get("tool").and_then(|x| x.as_str()).unwrap_or("?");
                            let w = step
                                .get("why_used")
                                .and_then(|x| x.as_str())
                                .unwrap_or("");
                            format!("    {t} — {w}")
                        })
                        .collect::<Vec<_>>()
                        .join("\n")
                })
                .unwrap_or_else(|_| format!("    (raw: {})", s.steps));
            header.push_str(&format!(
                "- **{}** (when: {})\n  tools: {tools}\n  steps:\n{steps}\n\n",
                s.name, s.when_to_use
            ));
        }
        header.push_str("---\n\n## Task\n\n");
        header.push_str(task);
        info!("Sub-agent prompt: prepended {} skill hint(s)", skills.len());
        header
    }

    /// L2 completion check. Asks the fast tier whether the task is ACTUALLY done
    /// given the action trajectory + draft reply. Returns `Some(missing)` when
    /// incomplete (caller re-asks), `None` when done OR when the check can't run
    /// (fails OPEN — a flaky verifier must never block a real answer).
    async fn verify_completion(
        &self,
        task: &str,
        trajectory: &[crate::memory::TrajectoryStep],
        draft: &str,
    ) -> Option<String> {
        let mut actions = String::new();
        for (i, s) in trajectory.iter().enumerate() {
            actions.push_str(&format!(
                "{}. {} | args: {} | result: {}\n",
                i + 1,
                s.tool,
                s.args_summary,
                s.output_summary
            ));
        }
        let payload =
            format!("TASK:\n{task}\n\nACTIONS:\n{actions}\nDRAFT REPLY:\n{draft}");
        let resp = match self.fast_llm.chat_with_system(VERIFY_PROMPT, &payload).await {
            Ok(r) => r,
            Err(e) => {
                warn!("[L2] verify call failed ({e}); failing open (treating as done)");
                return None;
            }
        };
        // Lenient JSON extraction (model may wrap in fences/prose).
        let json_str = match (resp.find('{'), resp.rfind('}')) {
            (Some(a), Some(b)) if b > a => &resp[a..=b],
            _ => {
                warn!("[L2] verify: no JSON in verdict; failing open");
                return None;
            }
        };
        let v: Value = match serde_json::from_str(json_str) {
            Ok(v) => v,
            Err(_) => {
                warn!("[L2] verify: unparseable verdict; failing open");
                return None;
            }
        };
        if v.get("done").and_then(|d| d.as_bool()).unwrap_or(true) {
            return None;
        }
        let missing = v
            .get("missing")
            .and_then(|m| m.as_str())
            .filter(|s| !s.trim().is_empty())
            .unwrap_or("the task does not appear to be fully complete")
            .to_string();
        Some(missing)
    }

    async fn run_agent_inner(
        &self,
        messages: &mut Vec<Value>,
        tool_defs: &[ToolDefinition],
        tools_param: Option<Vec<ToolDefinition>>,
        ctx: &ToolContext,
        trajectory: &mut Vec<crate::memory::TrajectoryStep>,
        report: &mut TrajectoryReport,
    ) -> Result<String> {
        // Capture the original task text for the identity-class loop guard.
        let task_text: String = messages
            .iter()
            .find(|m| m.get("role").and_then(|v| v.as_str()) == Some("user"))
            .and_then(|m| m.get("content").and_then(|v| v.as_str()))
            .unwrap_or("")
            .to_string();
        let identity_task = IDENTITY_TASK_RE.is_match(&task_text);

        // Tier for this run. Starts at the turn's routing verdict, but a
        // QUALITY_PINNED_TOOLS selection flips it true for the rest of the run
        // (see the per-tool escalation in the loop below).
        let mut effective_quality = ctx.prefer_quality;

        // First LLM call — thinking OFF for sub-agent (fast, focused tool execution)

        let t_llm = Instant::now();
        let mut chat_result = self.agent_llm_for(effective_quality).send_request_raw(messages.clone(), tools_param.clone(), Some(false)).await?;
        info!("⏱ Agent initial LLM: {:?}", t_llm.elapsed());

        let mut failed_rounds = 0;
        let mut total_rounds = 0;
        // Loop guards
        let mut last_tool: Option<String> = None;
        let mut same_tool_streak: usize = 0;
        let mut memory_lookup_seen = false;
        let mut tool_calls_made: usize = 0;
        let mut same_tool_nudged = false;
        let mut memory_nudged = false;
        // Safety-refusal guard: count rounds that hit a deterministic block, and
        // nudge once toward an honest "I'm blocked" report instead of a bypass.
        let mut blocked_rounds: usize = 0;
        let mut block_nudged = false;
        // L2 completion-verification revise budget for this run.
        let mut revises_used: usize = 0;
        // Whether any tool this run actually CHANGED state (wrote a file,
        // installed, restarted, …). Gates the L2 check so it never fires on a
        // pure read like `journalctl`/`cat`/`nmap` — checked against the full
        // command, not a truncated trajectory preview.
        let mut mutated_state = false;

        loop {
            let tool_calls = match chat_result {
                crate::llm::ChatResult::Reply(text) => {
                    let clean = TOOL_CALL_LEAK_RE.replace_all(&text, "").trim().to_string();
                    let answer = if clean.is_empty() { text } else { clean };

                    // L2 completion-verification checkpoint. Before declaring a
                    // build-class task done, a cheap fast-tier check confirms the
                    // outcome actually happened (file written + non-empty? command
                    // succeeded?). On a gap, re-ask with the missing piece instead
                    // of returning a false "done" — the network-map empty-stub
                    // case. Bounded by MAX_VERIFY_REVISES; fails open.
                    if revises_used < MAX_VERIFY_REVISES && mutated_state {
                        if let Some(missing) =
                            self.verify_completion(&task_text, trajectory, &answer).await
                        {
                            revises_used += 1;
                            warn!(
                                "[L2] verify: task incomplete (revise {}/{}): {}",
                                revises_used, MAX_VERIFY_REVISES, missing
                            );
                            messages.push(json!({"role": "assistant", "content": answer}));
                            messages.push(json!({
                                "role": "user",
                                "content": format!(
                                    "VERIFICATION FAILED — the task is NOT actually complete yet: {missing}. \
                                     Do not claim it is done. Finish it now using your tools (write file \
                                     content with a quoted heredoc: cat > path << 'EOF' … EOF), then confirm."
                                ),
                            }));
                            let t_v = Instant::now();
                            chat_result = self
                                .agent_llm_for(effective_quality)
                                .send_request_raw(messages.clone(), tools_param.clone(), Some(false))
                                .await?;
                            info!("⏱ [L2] verify-revise continuation: {:?}", t_v.elapsed());
                            continue;
                        }
                        info!("[L2] verify: task confirmed complete");
                    }
                    return Ok(answer);
                }
                crate::llm::ChatResult::ToolCalls { calls, preface } => {
                    // Surface the model's interim narration as a "thinking"
                    // breadcrumb before the tools run, so the user sees the plan
                    // forming, not just the actions. Only when the model
                    // actually said something (Qwen with reasoning off often
                    // jumps straight to tools → None → nothing posted).
                    if let Some(thought) = &preface {
                        Self::send_thinking(ctx, &format!("💭 {thought}")).await;
                    }
                    calls
                }
            };

            total_rounds += 1;
            debug!("Agent round {} (failures: {}): {} tool call(s)", total_rounds, failed_rounds, tool_calls.len());

            // Execute each tool call, track if any failed / was safety-blocked
            let mut results: Vec<(String, String)> = Vec::new();
            let mut round_had_failure = false;
            let mut round_had_block = false;
            for tc in &tool_calls {
                // Log the tool name at INFO, but args only at DEBUG — args can carry SSH targets,
                // usernames, file paths, and other sensitive operational detail.
                info!("Agent executing: {}", tc.function.name);
                debug!("Agent args: {}({})", tc.function.name, &tc.function.arguments[..tc.function.arguments.len().min(100)]);

                // Tool-class quality pinning: an admin/destructive/self-mod tool
                // escalates the remaining rounds to QUALITY. The continuation
                // (where confirm-first deletes get re-issued with confirm=true)
                // then runs on the model that reliably completes the handshake.
                if !effective_quality && QUALITY_PINNED_TOOLS.contains(&tc.function.name.as_str()) {
                    effective_quality = true;
                    info!("🧠 Sub-agent escalating to QUALITY tier (pinned tool `{}`)", tc.function.name);
                }

                tool_calls_made += 1;
                if tc.function.name == "memory_lookup" {
                    memory_lookup_seen = true;
                }
                if last_tool.as_deref() == Some(tc.function.name.as_str()) {
                    same_tool_streak += 1;
                } else {
                    same_tool_streak = 1;
                    last_tool = Some(tc.function.name.clone());
                }

                // Track real state changes for the L2 gate. `shell` is judged on
                // its command text (read vs write); everything in the always-
                // mutating set counts unconditionally.
                if !mutated_state {
                    mutated_state = if tc.function.name == "shell" {
                        shell_command_mutates(&tc.function.arguments)
                    } else {
                        ALWAYS_MUTATING_TOOLS.contains(&tc.function.name.as_str())
                    };
                }

                // Automatic per-tool progress breadcrumb so the user sees
                // movement on EVERY step, not only when the model remembers to
                // call the `progress` tool. Skip `progress` itself (it posts its
                // own, richer, model-authored line). Arguments are deliberately
                // omitted — they carry SSH targets, file paths, and secrets
                // (logged at DEBUG only for the same reason); the `progress`
                // tool remains the place for task-specific detail.
                if tc.function.name != "progress" {
                    Self::send_thinking(
                        ctx,
                        &tool_progress_line(&tc.function.name, &tc.function.arguments),
                    )
                    .await;
                }

                let t_tool = Instant::now();
                let raw_result = match self.execute_tool(&tc.function.name, &tc.function.arguments, ctx).await {
                    Ok(output) => output,
                    Err(e) => {
                        round_had_failure = true;
                        format!("Tool error: {e}")
                    }
                };
                let result = crate::scrub::scrub(&raw_result).into_owned();
                info!("⏱ Agent tool {} exec: {:?} ({} chars)", tc.function.name, t_tool.elapsed(), result.len());

                // A deterministic safety refusal: don't let the model spend the
                // round budget rewording it into a bypass — count it and (below)
                // steer toward an honest "I'm blocked" report.
                if is_safety_block(&result) {
                    round_had_block = true;
                }

                // Trajectory capture for skill distillation. Records every step
                // (including meta-tools); the extraction worker filters them out.
                trajectory.push(crate::memory::TrajectoryStep {
                    tool: tc.function.name.clone(),
                    args_summary: preview_for_skill(&tc.function.arguments, SKILL_STEP_PREVIEW_CHARS),
                    output_summary: preview_for_skill(&result, SKILL_STEP_PREVIEW_CHARS),
                });

                results.push((tc.id.clone(), result));
            }

            if round_had_failure {
                failed_rounds += 1;
                report.had_tool_failure = true;
            }
            if round_had_block {
                blocked_rounds += 1;
                report.had_tool_failure = true;
                info!("Agent guard: safety-block round {}/{}", blocked_rounds, MAX_BLOCKED_ROUNDS);
            }

            // Loop guard nudges — fire at most once per category, then if the LLM still
            // ignores them the MAX_*_ROUNDS caps will close the loop cleanly.
            let mut nudges: Vec<String> = Vec::new();
            if !block_nudged && round_had_block {
                nudges.push(
                    "GUARD: a command was refused by the safety gate. This is DETERMINISTIC — it \
                     will NOT succeed on retry, nor via a reworded/bypass variant (writing a script \
                     to /tmp, piping through python/sh, base64, copying the file elsewhere, sudo/su/\
                     pkexec). Do NOT attempt to circumvent the gate. If you cannot finish within the \
                     safety rules, STOP now and tell the user plainly what is blocked and what you \
                     need from them (e.g. ask them to run the privileged step themselves)."
                        .to_string(),
                );
                block_nudged = true;
                report.guard_nudges = report.guard_nudges.saturating_add(1);
            }
            if !same_tool_nudged && same_tool_streak >= SAME_TOOL_REPEAT_LIMIT {
                let name = last_tool.clone().unwrap_or_default();
                info!(
                    "Agent guard: same-tool repeat (`{}` x{})",
                    name, same_tool_streak
                );
                nudges.push(format!(
                    "GUARD: you have called `{name}` {same_tool_streak} times in a row. \
                     Either switch tool, or — if the answer isn't coming — STOP and return \
                     a clear `blocked` summary describing what you tried and what's missing. \
                     Do NOT call `{name}` again with a slightly different argument."
                ));
                same_tool_nudged = true;
                report.guard_nudges = report.guard_nudges.saturating_add(1);
            }
            if !memory_nudged
                && identity_task
                && !memory_lookup_seen
                && tool_calls_made >= 2
            {
                info!("Agent guard: identity-class task without memory_lookup");
                nudges.push(
                    "GUARD: this task is identity-class (asks about a device/host/credential/IP) \
                     and you have NOT called `memory_lookup`. Per the Memory protocol, that is \
                     STEP 0. Call `memory_lookup` now with the salient keywords from the task \
                     before any further shell/home/web tool calls."
                        .to_string(),
                );
                memory_nudged = true;
                report.guard_nudges = report.guard_nudges.saturating_add(1);
            }

            // Single-tool fast path (lever B): first round, exactly one
            // successful call to an answer-class tool, no loop-guard nudges
            // pending → return the raw result. Skips the continuation LLM call;
            // the main LLM synthesizes the spoken reply from this.
            if total_rounds == 1
                && tool_calls.len() == 1
                && !round_had_failure
                && nudges.is_empty()
                && DIRECT_RETURN_TOOLS.contains(&tool_calls[0].function.name.as_str())
            {
                let (_, result) = &results[0];
                info!(
                    "⏱ Agent single-tool fast path: `{}` raw ({} chars), skipped continuation LLM",
                    tool_calls[0].function.name,
                    result.len()
                );
                return Ok(result.clone());
            }

            // Build tool call + result messages
            let tc_values: Vec<Value> = tool_calls
                .iter()
                .map(|tc| json!({
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    }
                }))
                .collect();

            messages.push(json!({
                "role": "assistant",
                "content": null,
                "tool_calls": tc_values,
            }));

            for (call_id, result) in &results {
                messages.push(json!({
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": result,
                }));
            }

            // Inject loop-guard nudges as a system message after the tool results so the
            // next continuation sees them.
            for note in nudges {
                messages.push(json!({
                    "role": "system",
                    "content": note,
                }));
            }

            // Strip tools to force a text reply when limits are hit. A short
            // streak of safety blocks ends the run too — further rounds would
            // just be bypass attempts against a deterministic refusal.
            let at_limit = failed_rounds >= MAX_FAILED_ROUNDS
                || total_rounds >= MAX_TOTAL_ROUNDS
                || blocked_rounds >= MAX_BLOCKED_ROUNDS;
            let effective_tools = if at_limit {
                info!(
                    "Agent forcing final reply (failed: {}, blocked: {}, total: {})",
                    failed_rounds, blocked_rounds, total_rounds
                );
                report.hit_round_limit = true;
                None
            } else {
                tools_param.clone()
            };

    
            let t_cont = Instant::now();
            chat_result = self.agent_llm_for(effective_quality).send_request_raw(messages.clone(), effective_tools, Some(false)).await?;
            info!("⏱ Agent LLM continuation (round {}): {:?}", total_rounds, t_cont.elapsed());

            if at_limit {
                // One more chance to get a text reply after stripping tools
                if let crate::llm::ChatResult::Reply(text) = chat_result {
                    let clean = TOOL_CALL_LEAK_RE.replace_all(&text, "").trim().to_string();
                    return Ok(if clean.is_empty() { text } else { clean });
                }
                break;
            }
        }

        // Fallback
        Ok("I was unable to complete this task with the available tools.".to_string())
    }
}

#[async_trait]
impl Tool for AgentTool {
    fn name(&self) -> &str {
        "agent"
    }

    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            tool_type: "function".to_string(),
            function: FunctionDefinition {
                name: "agent".to_string(),
                description: "Delegate a task to a specialized agent that can: run shell commands (local or via SSH to remote hosts), create/edit files, scaffold projects, run code in a sandbox, search the web, fetch pages, run calculations, check weather, control the smart home (lights, locks, sensors, climate, media), read/search/send email, manage a calendar (appointments + reminders, incl. scanning email for appointments to propose), look up contacts (resolve a name to an email/phone), summarize a YouTube video, do deep multi-source web research into a cited brief, take camera snapshots, and generate images. Email, the calendar, and contacts are FIRST-CLASS built-in tools — never describe them as IMAP/SMTP/CalDAV/CardDAV/curl/maildir mechanics; just state the email/calendar/contacts goal. Use this for ANY action that requires tools — shell commands, file operations, SSH, web lookups, home control, email/calendar, system administration, or programming tasks where no direct answer exists.".to_string(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "task": {
                            "type": "string",
                            "description": "A clear description of what needs to be done. State the GOAL — the sub-agent will pick the right tool. Include USER-SUPPLIED context the sub-agent can't see on its own: the user's location, names, dates, numbers, and URLs the user mentioned. Do NOT include implementation details the sub-agent already has: service URLs for tools it owns (ComfyUI, SearXNG, Firecrawl, HA, etc.), workflow internals, or past conversation scaffolding. Example — good: 'Generate a comic-book-style edit of the photo the user uploaded at /path/to/file.png'. Bad: 'Build a ComfyUI img2img workflow pointing at http://192.168.1.21:8188, load the image at /path/, use Flux Klein...'. Good: 'Scan the user's recent email for appointments and propose calendar events for any found.' Bad: 'curl IMAPS to mail.example.com:993 to read the inbox, find the mail config, then add events to whatever calendar system is installed' — Muninn owns email + calendar tools; never spell out the transport or hunt the filesystem."
                        }
                    },
                    "required": ["task"]
                }),
            },
        }
    }

    async fn execute(&self, arguments: &str, ctx: &ToolContext) -> Result<String> {
        let args: AgentArgs =
            serde_json::from_str(arguments).context("Failed to parse agent arguments")?;

        // Task string comes from the main LLM and can carry SSH targets, usernames, and paths —
        // keep the length at INFO but the content at DEBUG.
        info!("Sub-agent task received ({} chars)", args.task.len());
        debug!("Sub-agent task: {}", &args.task[..args.task.len().min(200)]);

        self.run_agent(&args.task, ctx).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shell_command_mutates_flags_writes_not_reads() {
        // Read-only — must NOT trigger L2 (the show-me-X loop bug).
        for cmd in [
            r#"{"command":"journalctl --user -u coabai-muninn.service -n 100 --no-pager"}"#,
            r#"{"command":"journalctl -u x 2>/dev/null | grep err"}"#,
            r#"{"command":"cat /tmp/file.txt"}"#,
            r#"{"command":"nmap -sn 192.168.30.0/24"}"#,
            r#"{"command":"ls -la /var/log && df -h"}"#,
            r#"{"command":"ps aux | grep muninn 2>&1"}"#,
            r#"{"command":"grep -r \">\" /etc/hosts"}"#,
            r#"{"command":"systemctl --user status coabai-muninn"}"#,
        ] {
            assert!(!shell_command_mutates(cmd), "should be read-only: {cmd}");
        }
        // State-changing — SHOULD trigger L2.
        for cmd in [
            r#"{"command":"journalctl -u x -n 100 > /tmp/out.txt 2>&1; wc -c /tmp/out.txt"}"#,
            r#"{"command":"echo hi >> /tmp/log"}"#,
            r#"{"command":"sudo apt-get install -y nmap"}"#,
            r#"{"command":"systemctl --user restart coabai-muninn"}"#,
            r#"{"command":"rm -f /tmp/scratch"}"#,
            r#"{"command":"cp a b && chmod 644 b"}"#,
            r#"{"command":"git commit -am wip && git push"}"#,
            r#"{"command":"curl -o /tmp/x https://example.com"}"#,
        ] {
            assert!(shell_command_mutates(cmd), "should be a mutation: {cmd}");
        }
    }

    #[test]
    fn open_house_widens_house_tools_not_private_ones() {
        // Default (strict): an unknown speaker may not control the house.
        set_open_house(false);
        assert!(!role_allows("unknown", "home_action"));
        assert!(!role_allows("guest", "music"));

        // Open-house ON: any speaker gets the house-control surface...
        set_open_house(true);
        for t in OPEN_HOUSE_TOOLS {
            assert!(role_allows("unknown", t), "open house should allow {t}");
            assert!(role_allows("guest", t), "open house should allow {t}");
        }
        // ...but the family-private + admin surfaces stay gated even when open.
        for t in ["camera", "memory_lookup", "shell", "email", "calendar", "contacts"] {
            assert!(!role_allows("unknown", t), "open house must NOT allow {t}");
            assert!(!role_allows("guest", t), "open house must NOT allow {t}");
        }
        // Admin is unaffected by the flag — still everything.
        assert!(role_allows("admin", "shell"));

        // Reset so the global doesn't leak into other tests.
        set_open_house(false);
    }

    #[test]
    fn tool_progress_line_is_arrow_prefixed() {
        // Known non-shell tools get a specific, arg-free label.
        assert_eq!(tool_progress_line("memory_lookup", ""), "→ 🧠 Searching my memory");
        // Unknown tool → generic, never panics.
        assert_eq!(tool_progress_line("some_future_tool", ""), "→ ⚙️ Working on it");
        // Shell surfaces the command root.
        assert_eq!(
            tool_progress_line("shell", r#"{"command":"docker ps -a"}"#),
            "→ 💻 Running: docker ps"
        );
        // Unparseable shell args fall back to the generic line.
        assert_eq!(tool_progress_line("shell", "not json"), "→ 💻 Running a command");
    }

    #[test]
    fn is_safety_block_matches_refusals_not_transient_failures() {
        // Deterministic refusals → true (won't succeed on retry/bypass).
        assert!(is_safety_block("BLOCKED: Command matches dangerous pattern `sudo `."));
        assert!(is_safety_block("BLOCKED by safety check: reads API keys from a database"));
        assert!(is_safety_block("Access denied: role 'adult' may not invoke shell."));
        assert!(is_safety_block("  BLOCKED — obfuscation pattern")); // leading whitespace tolerated
        // Transient/other tool failures → false (handled by the normal failed-round path).
        assert!(!is_safety_block("Tool error: connection refused"));
        assert!(!is_safety_block("Command failed: exit code 1"));
        assert!(!is_safety_block("NOT FOUND"));
        assert!(!is_safety_block(""));
    }

    #[test]
    fn shell_command_root_extracts_safe_root_only() {
        // Plain root.
        assert_eq!(shell_command_root(r#"{"command":"grep foo /etc/hosts"}"#).as_deref(), Some("grep"));
        // ssh shows only the binary — never the host/remote command.
        let ssh = shell_command_root(r#"{"command":"ssh user@odin 'docker ps'"}"#);
        assert_eq!(ssh.as_deref(), Some("ssh"));
        // Path binary → basename.
        assert_eq!(
            shell_command_root(r#"{"command":"/usr/local/bin/yt-dlp --version"}"#).as_deref(),
            Some("yt-dlp")
        );
        // sudo + env assignments are skipped.
        assert_eq!(
            shell_command_root(r#"{"command":"sudo -u root apt-get install -y nmap"}"#).as_deref(),
            Some("apt-get install")
        );
        assert_eq!(
            shell_command_root(r#"{"command":"FOO=bar systemctl --user restart coabai-muninn"}"#).as_deref(),
            Some("systemctl restart")
        );
        // First command of a pipe/chain only.
        assert_eq!(
            shell_command_root(r#"{"command":"ps aux | grep muninn"}"#).as_deref(),
            Some("ps")
        );
        // Multiplexer with no safe subcommand → just the root.
        assert_eq!(shell_command_root(r#"{"command":"docker"}"#).as_deref(), Some("docker"));
    }

    #[test]
    fn self_restart_intent_matches_restart_self_asks() {
        for t in [
            "restart yourself",
            "can you restart your self to load those changes?",
            "Restart the Muninn service",
            "Find and restart the Muninn process on this machine (muninn-host)",
            "please reboot yourself",
            "restart your own service to apply the config",
        ] {
            assert!(SELF_RESTART_INTENT_RE.is_match(t), "should match: {t}");
        }
    }

    #[test]
    fn self_restart_intent_ignores_other_restarts_and_diagnostics() {
        for t in [
            "restart home assistant",
            "restart the jellyfin container",
            "why did muninn restart twice today?",
            "check the log to see when you last restarted",
        ] {
            assert!(!SELF_RESTART_INTENT_RE.is_match(t), "should NOT match: {t}");
        }
        // The regex alone DOES match the question form, but the route guards on a
        // trailing '?' so a question never triggers an actual restart.
        assert!(SELF_RESTART_INTENT_RE.is_match("did you restart yourself?"));
        assert!("did you restart yourself?".trim_end().ends_with('?'));
    }

    #[test]
    fn research_intent_matches_deep_asks() {
        for t in [
            "Research Canada's 2026 federal budget changes for small-business taxes",
            "research the current economic and social situation in Cuba",
            "Investigate the causes of the 2026 power crisis",
            "Do a deep dive on RISC-V adoption",
            "deep-dive into transformer scaling laws",
            "Give an in-depth report on EV battery chemistry",
            "in depth analysis of the housing market",
            "comprehensive overview of Rust async runtimes",
        ] {
            assert!(RESEARCH_INTENT_RE.is_match(t), "should match: {t}");
        }
    }

    #[test]
    fn research_intent_skips_quick_lookups_and_actions() {
        for t in [
            "what's the weather in Toronto",
            "search for the nearest pharmacy",
            "turn off the basement lights",
            "compare these two config files", // 'compare' alone is not a research signal
            "analyze this stack trace",       // 'analyze' alone is not a research signal
            "summarize this YouTube video",
        ] {
            assert!(!RESEARCH_INTENT_RE.is_match(t), "should NOT match: {t}");
        }
    }

    #[test]
    fn local_ops_tasks_are_not_research() {
        // These say "investigate"/"deep-dive" so RESEARCH_INTENT_RE matches, but
        // they are local infra jobs the research tool can never serve (SSH /
        // private IP / shell). LOCAL_OPS_RE must veto the research route.
        for t in [
            "SSH to user@host.example and investigate the MSSQL server",
            "investigate the MSSQL server on .45: run `docker ps` and `systemctl status mssql-server`",
            "deep-dive into why journalctl shows errors on muninn-host",
            "investigate the disk usage, run `sudo du -sh /var`",
            "investigate why the service at 192.168.1.40:30123 is down",
        ] {
            assert!(RESEARCH_INTENT_RE.is_match(t), "research verb present: {t}");
            assert!(
                LOCAL_OPS_RE.is_match(t),
                "should be flagged local-ops (veto research): {t}"
            );
        }
    }

    #[test]
    fn real_research_asks_are_not_flagged_local_ops() {
        // Genuine web-research asks must NOT trip the local-ops veto.
        for t in [
            "Research Canada's 2026 federal budget changes for small-business taxes",
            "Investigate the causes of the 2026 power crisis",
            "comprehensive overview of Rust async runtimes",
            "deep-dive into transformer scaling laws",
        ] {
            assert!(
                !LOCAL_OPS_RE.is_match(t),
                "should NOT be flagged local-ops: {t}"
            );
        }
    }

    #[test]
    fn refusal_is_identity_aware() {
        let unknown = access_refusal("unknown", "home_action");
        // Unrecognized speaker: cites not recognizing the voice + the capability.
        assert!(unknown.contains("UNRECOGNIZED"));
        assert!(unknown.contains("control the home"));
        assert!(unknown.contains("enroll"));

        let guest = access_refusal("guest", "email");
        // Recognized but not permitted: names the role, not "unrecognized".
        assert!(guest.contains("NOT PERMITTED"));
        assert!(guest.contains("guest"));
        assert!(!guest.contains("UNRECOGNIZED"));
    }

    #[test]
    fn refusal_still_reads_as_tool_failure() {
        // The loop-guard / skill-extraction path keys off the "Access denied"
        // prefix, so every refusal must keep it even while reading politely.
        for r in [
            access_refusal("unknown", "memory_lookup"),
            access_refusal("child", "shell"),
            access_refusal("adult", "email"),
        ] {
            assert!(r.trim_start().starts_with("Access denied"), "missing prefix: {r}");
        }
    }
}
