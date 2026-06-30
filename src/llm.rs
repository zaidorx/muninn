use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

use anyhow::{Context, Result};
use futures_util::StreamExt;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::time::Duration;
use tracing::{debug, info, warn};

use crate::config::LlmConfig;
use crate::tools::ToolDefinition;

tokio::task_local! {
    /// Current channel/room ID for per-room context logging.
    pub static LOG_CHANNEL: String;
}

/// One interchangeable main-model endpoint in the round-robin pool: the same
/// model served on a given host. `model`/`key` may differ per host (e.g. Odin
/// serves "odin", .78 serves "qwen-ar").
#[derive(Clone)]
struct Endpoint {
    url: String,
    model: String,
    key: Option<String>,
}

pub struct LlmClient {
    client: Client,
    /// Main-model endpoints, round-robined per call so load spreads across hosts
    /// (e.g. Qwen on Odin .40 AND .78). A single-host config is a 1-element pool
    /// (= original behavior). `api_url`/`model`/`api_key` below mirror the head
    /// endpoint for logging + request-body defaults.
    endpoints: Vec<Endpoint>,
    /// Round-robin cursor, advanced once per call.
    rr: std::sync::atomic::AtomicUsize,
    api_url: String,
    /// Optional bearer token sent as `Authorization` on requests to `api_url`.
    /// None for unauthenticated local servers.
    api_key: Option<String>,
    model: String,
    /// Fallback brains on SEPARATE host(s) (e.g. local Qwen on .78 + Odin .40
    /// when the primary is DeepSeek cloud). On a transport failure or 5xx from
    /// EVERY primary, the main non-streaming path retries here — round-robined
    /// across the pool so a sustained primary outage spreads over both boxes.
    /// Empty → no failover (back-compat).
    fallback: Vec<Endpoint>,
    system_prompt: String,
    max_tokens: u32,
    temperature: Option<f64>,
    top_p: Option<f64>,
    top_k: Option<u32>,
    presence_penalty: Option<f64>,
    /// Reasoning budget for conversation calls — llama.cpp (None = no thinking).
    reasoning_budget: Option<i32>,
    /// Enable thinking for conversation calls — vLLM/Qwen (None = server default).
    enable_thinking: Option<bool>,
    pub context_logging: AtomicBool,
    log_dir: String,
    /// When false (default), tool-call args and tool-result content are redacted in data/logs/.
    log_tool_results: bool,
    /// When true, every conversation LLM exchange is captured as a replayable
    /// JSONL record under `{log_dir}/replay/`. See `replay_session_path`.
    replay_capture: bool,
    /// `{log_dir}/replay` — one JSONL file per conversation session.
    replay_dir: String,
    /// channel_id → current session file path. A session spans the LLM
    /// exchanges between `!clear` commands; `rotate_replay_session` drops the
    /// entry so the next turn opens a fresh file. Lock is held only for the
    /// brief path bookkeeping — never across an await.
    replay_sessions: Mutex<HashMap<String, String>>,
}

// ── Request types ───────────────────────────────────────────────

#[derive(Serialize, Clone)]
struct ChatRequest {
    model: String,
    messages: Vec<Value>,
    max_tokens: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    tools: Option<Vec<ToolDefinition>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_p: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_k: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    presence_penalty: Option<f64>,
    /// Per-request reasoning budget (llama.cpp extension).
    #[serde(skip_serializing_if = "Option::is_none")]
    thinking_budget_tokens: Option<i32>,
    /// Per-request thinking control (vLLM/Qwen extension).
    #[serde(skip_serializing_if = "Option::is_none")]
    chat_template_kwargs: Option<Value>,
    /// Enable multiple tool calls per turn (disabled by default in llama.cpp).
    #[serde(skip_serializing_if = "Option::is_none")]
    parallel_tool_calls: Option<bool>,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    stream: bool,
}

// ── Streaming response types ───────────────────────────────────

#[derive(Deserialize, Debug)]
struct StreamChunk {
    choices: Vec<StreamChoice>,
}

#[derive(Deserialize, Debug)]
struct StreamChoice {
    delta: StreamDelta,
    finish_reason: Option<String>,
}

#[derive(Deserialize, Debug)]
struct StreamDelta {
    #[serde(default)]
    content: Option<String>,
    #[serde(default)]
    tool_calls: Option<Vec<StreamToolCall>>,
}

#[derive(Deserialize, Debug)]
struct StreamToolCall {
    #[serde(default)]
    index: usize,
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    function: Option<StreamToolCallFunction>,
}

#[derive(Deserialize, Debug)]
struct StreamToolCallFunction {
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    arguments: Option<String>,
}

/// A conversation message (user/assistant/system/tool).
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Message {
    pub role: String,
    pub content: String,
    #[serde(skip_serializing)]
    pub reasoning_content: Option<String>,
    /// For role=assistant messages that carry tool calls.
    /// Stored as a JSON string (array of tool_call objects) so we can round-trip through SQLite.
    #[serde(skip)]
    pub tool_calls: Option<String>,
    /// For role=tool messages: the id of the tool call this result is for.
    #[serde(skip)]
    pub tool_call_id: Option<String>,
}

impl Message {
    /// Serialize this message to OpenAI-compat JSON for a chat request.
    /// Emits the appropriate shape based on role and presence of tool_calls/tool_call_id.
    pub fn to_request_json(&self) -> Value {
        if self.role == "tool" {
            serde_json::json!({
                "role": "tool",
                "content": self.content,
                "tool_call_id": self.tool_call_id.as_deref().unwrap_or(""),
            })
        } else if self.role == "assistant" && self.tool_calls.is_some() {
            let calls: Value = self.tool_calls.as_deref()
                .and_then(|s| serde_json::from_str(s).ok())
                .unwrap_or_else(|| serde_json::json!([]));
            serde_json::json!({
                "role": "assistant",
                "content": Value::Null,
                "tool_calls": calls,
            })
        } else {
            serde_json::json!({
                "role": self.role,
                "content": self.content,
            })
        }
    }
}

// ── Response types ──────────────────────────────────────────────

#[derive(Deserialize, Debug)]
struct ChatResponse {
    choices: Vec<Choice>,
    /// Token accounting, when the server reports it (OpenAI-compatible
    /// `usage`). Drives the DeepSeek-vs-local cost comparison; DeepSeek also
    /// returns the cache hit/miss split, which is billed at different rates.
    #[serde(default)]
    usage: Option<Usage>,
}

#[derive(Deserialize, Debug, Default, Clone)]
struct Usage {
    #[serde(default)]
    prompt_tokens: u64,
    #[serde(default)]
    completion_tokens: u64,
    #[serde(default)]
    total_tokens: u64,
    /// DeepSeek-specific: prompt tokens served from cache (billed ~10× cheaper).
    #[serde(default)]
    prompt_cache_hit_tokens: Option<u64>,
    #[serde(default)]
    prompt_cache_miss_tokens: Option<u64>,
}

#[derive(Deserialize, Debug)]
struct Choice {
    message: ResponseMessage,
    finish_reason: Option<String>,
}

#[derive(Deserialize, Debug, Clone)]
struct ResponseMessage {
    #[serde(default)]
    content: Option<String>,
    #[serde(default)]
    reasoning_content: Option<String>,
    #[serde(default)]
    tool_calls: Option<Vec<ToolCall>>,
}

#[derive(Deserialize, Debug, Clone)]
pub struct ToolCall {
    pub id: String,
    pub function: ToolCallFunction,
}

#[derive(Deserialize, Debug, Clone)]
pub struct ToolCallFunction {
    pub name: String,
    pub arguments: String,
}

/// The result of a chat completion — either a text reply or tool calls.
pub enum ChatResult {
    Reply(String),
    ToolCalls {
        calls: Vec<ToolCall>,
        /// Interim assistant narration that preceded the tool calls ("let me
        /// check X next") — surfaced as a "thinking" breadcrumb by the
        /// sub-agent. Prefers visible content, falls back to the reasoning
        /// trace, collapsed to one capped line. `None` when the turn jumped
        /// straight to tools with nothing to say.
        preface: Option<String>,
    },
}

/// Build a short "thinking" breadcrumb from an assistant turn that also made
/// tool calls. Prefers the visible narration (`content`); falls back to the
/// model's reasoning trace. Collapses whitespace and caps length so a rambling
/// thought becomes a one-line breadcrumb. Returns `None` when there's nothing
/// useful to show.
fn thinking_preface(content: Option<&str>, reasoning: Option<&str>) -> Option<String> {
    let raw = content
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or_else(|| reasoning.map(str::trim).filter(|s| !s.is_empty()))?;
    let collapsed = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.is_empty() {
        return None;
    }
    const MAX: usize = 160;
    let capped = if collapsed.chars().count() > MAX {
        collapsed.chars().take(MAX - 1).collect::<String>() + "…"
    } else {
        collapsed
    };
    Some(capped)
}

impl LlmClient {
    pub fn new(config: &LlmConfig, system_prompt: String, data_dir: &str) -> Self {
        let api_key = config.api_key.clone().filter(|k| !k.trim().is_empty());
        let model = config.model.clone().unwrap_or_else(|| "default".to_string());
        // Build the round-robin pool: api_url first, then every api_peers entry
        // (inheriting model/key unless it overrides). Blank peer urls are dropped.
        let mut endpoints = vec![Endpoint {
            url: config.api_url.clone(),
            model: model.clone(),
            key: api_key.clone(),
        }];
        for p in &config.api_peers {
            if p.url.trim().is_empty() {
                continue;
            }
            endpoints.push(Endpoint {
                url: p.url.clone(),
                model: p.model.clone().filter(|m| !m.trim().is_empty()).unwrap_or_else(|| model.clone()),
                key: p
                    .api_key
                    .clone()
                    .filter(|k| !k.trim().is_empty())
                    .or_else(|| api_key.clone()),
            });
        }
        // Fallback pool: fallback_url first, then fallback_peers (each a separate
        // host). Built the same way as the primary pool; round-robined on failover.
        let mut fallback = Vec::new();
        if let Some(url) = config.fallback_url.clone().filter(|u| !u.trim().is_empty()) {
            fallback.push(Endpoint {
                url,
                model: config
                    .fallback_model
                    .clone()
                    .filter(|m| !m.trim().is_empty())
                    .unwrap_or_else(|| model.clone()),
                key: config.fallback_api_key.clone().filter(|k| !k.trim().is_empty()),
            });
        }
        for p in &config.fallback_peers {
            if p.url.trim().is_empty() {
                continue;
            }
            fallback.push(Endpoint {
                url: p.url.clone(),
                model: p
                    .model
                    .clone()
                    .filter(|m| !m.trim().is_empty())
                    .unwrap_or_else(|| model.clone()),
                key: p.api_key.clone().filter(|k| !k.trim().is_empty()),
            });
        }
        Self {
            // A 5 s connect-timeout makes failover snappy: a dead primary (host
            // down / no route) fails the TCP connect fast instead of hanging for
            // the OS default, while leaving the (unset) read timeout generous so
            // long generations are never cut off.
            client: Client::builder()
                .connect_timeout(Duration::from_secs(5))
                .build()
                .unwrap_or_else(|_| Client::new()),
            endpoints,
            rr: std::sync::atomic::AtomicUsize::new(0),
            api_url: config.api_url.clone(),
            api_key,
            model,
            fallback,
            system_prompt,
            max_tokens: config.max_tokens.unwrap_or(2048),
            temperature: config.temperature,
            top_p: config.top_p,
            top_k: config.top_k,
            presence_penalty: config.presence_penalty,
            reasoning_budget: config.reasoning_budget,
            enable_thinking: config.enable_thinking,
            context_logging: AtomicBool::new(true),
            log_dir: format!("{data_dir}/logs"),
            log_tool_results: config.log_tool_results.unwrap_or(false),
            replay_capture: config.replay_capture.unwrap_or(true),
            replay_dir: format!("{data_dir}/logs/replay"),
            replay_sessions: Mutex::new(HashMap::new()),
        }
    }

    /// Pick the next main-model endpoint round-robin (advances the cursor once).
    /// Single-element pool always returns the head — no contention.
    fn pick(&self) -> &Endpoint {
        let i = self.rr.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % self.endpoints.len();
        &self.endpoints[i]
    }

    /// The primary endpoints to try for one call, rotated to this call's
    /// round-robin start — so a dead one falls through to the next host before
    /// the (separate) configured fallback. Always non-empty.
    fn primary_order(&self) -> Vec<&Endpoint> {
        let n = self.endpoints.len();
        let start = self.rr.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % n;
        (0..n).map(|k| &self.endpoints[(start + k) % n]).collect()
    }

    /// POST to a specific endpoint's chat-completions URL, attaching
    /// `Authorization: Bearer` when that endpoint has a key (hosted APIs like
    /// DeepSeek/OpenAI) and nothing for unauthenticated local servers.
    fn chat_request_to(&self, ep: &Endpoint) -> reqwest::RequestBuilder {
        let req = self.client.post(format!("{}/v1/chat/completions", ep.url));
        match &ep.key {
            Some(key) => req.bearer_auth(key),
            None => req,
        }
    }

    /// POST a chat request to one endpoint and return the raw body. A 5xx is an
    /// error (so failover treats an overloaded/broken server like a dead one);
    /// 4xx bodies pass through (a bad request shouldn't trigger pointless failover).
    async fn try_send(
        &self,
        url: &str,
        key: Option<&str>,
        request: &ChatRequest,
    ) -> Result<String> {
        let mut req = self.client.post(format!("{url}/v1/chat/completions"));
        if let Some(k) = key {
            req = req.bearer_auth(k);
        }
        let resp = req
            .json(request)
            .send()
            .await
            .context("Failed to reach LLM server")?;
        let status = resp.status();
        let text = resp
            .text()
            .await
            .context("Failed to read LLM response body")?;
        if status.is_server_error() {
            anyhow::bail!("LLM server returned {status}");
        }
        Ok(text)
    }

    /// Send a chat request, returning the raw response body. On a transport
    /// failure or 5xx from the PRIMARY endpoint, transparently retry once on the
    /// configured fallback (swapping in `fallback_model`) — so a crashed primary
    /// (e.g. Odin going down) doesn't take Muninn's whole brain offline. The
    /// failover is LOUD (WARN) so a silently-degraded primary is still visible.
    async fn send_chat_text(&self, request: &ChatRequest) -> Result<String> {
        // Round-robin across the primary pool: a dead/overloaded host falls
        // through to the next peer (each gets the request with ITS model name),
        // and only after every primary fails do we hit the separate fallback.
        let order = self.primary_order();
        let mut primary_err: Option<anyhow::Error> = None;
        for ep in &order {
            let mut req = request.clone();
            req.model = ep.model.clone();
            match self.try_send(&ep.url, ep.key.as_deref(), &req).await {
                Ok(text) => return Ok(text),
                Err(e) => {
                    if order.len() > 1 {
                        warn!("LLM endpoint ({}) failed: {e:#} — trying next host", ep.url);
                    }
                    primary_err = Some(e);
                }
            }
        }
        let primary_err = primary_err.expect("primary_order is never empty");

        if self.fallback.is_empty() {
            return Err(primary_err);
        }
        // Round-robin the fallback pool too, so a sustained primary outage spreads
        // across both local boxes instead of hammering one.
        let n = self.fallback.len();
        let start = self.rr.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % n;
        let mut fb_err: Option<anyhow::Error> = None;
        for k in 0..n {
            let ep = &self.fallback[(start + k) % n];
            let mut fb_req = request.clone();
            fb_req.model = ep.model.clone();
            warn!(
                "all {} primary LLM endpoint(s) failed: {primary_err:#} — failing over to {} (model={})",
                order.len(),
                ep.url,
                ep.model
            );
            match self.try_send(&ep.url, ep.key.as_deref(), &fb_req).await {
                Ok(text) => return Ok(text),
                Err(e) => fb_err = Some(e),
            }
        }
        let fb_err = fb_err.expect("fallback pool checked non-empty");
        Err(fb_err).with_context(|| {
            format!("all fallback LLM endpoint(s) also failed; primary error: {primary_err:#}")
        })
    }

    /// Last-N conversation sessions to retain per channel under `replay_dir`.
    /// A session = the run of exchanges between `!clear` commands; the owner wants the
    /// last 5 so there's a full picture to replay and tune against.
    const REPLAY_KEEP_SESSIONS: usize = 5;

    /// Short, filesystem-safe suffix derived from a channel/room id — mirrors the
    /// scheme used for per-room `.log` files (strip leading `!`, first 12 chars).
    fn channel_short(channel: &str) -> String {
        let clean: String = channel
            .trim_start_matches('!')
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
            .collect();
        if clean.len() > 12 { clean[..12].to_string() } else { clean }
    }

    /// Resolve (and lazily open) the replay session file for `channel`. Returns
    /// `None` when capture is disabled. On first use for a channel — or the first
    /// turn after a `!clear` or a restart — a new timestamped file is created and
    /// the channel's older session files are pruned to the last N.
    fn replay_session_path(&self, channel: &str) -> Option<String> {
        if !self.replay_capture {
            return None;
        }
        let mut sessions = self.replay_sessions.lock().ok()?;
        if let Some(path) = sessions.get(channel) {
            return Some(path.clone());
        }
        let short = Self::channel_short(channel);
        let stamp = chrono::Local::now().format("%Y%m%d-%H%M%S");
        std::fs::create_dir_all(&self.replay_dir).ok()?;
        let path = format!("{}/{short}-{stamp}.jsonl", self.replay_dir);
        Self::prune_replay_sessions(&self.replay_dir, &short, Self::REPLAY_KEEP_SESSIONS - 1);
        sessions.insert(channel.to_string(), path.clone());
        Some(path)
    }

    /// Seal the current replay session for `channel` (called on `!clear`). The
    /// next exchange opens a fresh file; pruning happens on that open.
    pub fn rotate_replay_session(&self, channel: &str) {
        if let Ok(mut sessions) = self.replay_sessions.lock() {
            sessions.remove(channel);
        }
    }

    /// Keep at most `keep` existing `<short>-*.jsonl` files for a channel,
    /// deleting the oldest by filename (timestamps sort lexicographically).
    fn prune_replay_sessions(dir: &str, short: &str, keep: usize) {
        let prefix = format!("{short}-");
        let mut files: Vec<std::path::PathBuf> = match std::fs::read_dir(dir) {
            Ok(rd) => rd
                .flatten()
                .map(|e| e.path())
                .filter(|p| {
                    p.file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|n| n.starts_with(&prefix) && n.ends_with(".jsonl"))
                })
                .collect(),
            Err(_) => return,
        };
        if files.len() <= keep {
            return;
        }
        files.sort();
        let remove_count = files.len() - keep;
        for p in files.into_iter().take(remove_count) {
            let _ = std::fs::remove_file(p);
        }
    }

    /// Append one replayable record (exact request + response) to the current
    /// session file. Fire-and-forget on a blocking thread, like the .log writer.
    fn log_replay_async(&self, request: &Value, response: Value) {
        if !self.replay_capture {
            return;
        }
        let channel = LOG_CHANNEL.try_with(|c| c.clone()).unwrap_or_default();
        let Some(path) = self.replay_session_path(&channel) else { return };

        let record = serde_json::json!({
            "ts": chrono::Local::now().to_rfc3339(),
            "channel": channel,
            "request": request,
            "response": response,
        });

        tokio::task::spawn_blocking(move || {
            use std::io::Write as IoWrite;
            if let Ok(line) = serde_json::to_string(&record) {
                // Scrub credentials before they hit disk. The record embeds the
                // exact request (message content + tool-call args), so a token
                // that rode inside a shell arg would otherwise be captured
                // verbatim — the bare-JWT rule in `scrub` closes that gap.
                // Redactions land inside JSON string values, so the line stays
                // valid JSON (and still replayable).
                let line = crate::scrub::scrub(&line);
                if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&path) {
                    let _ = writeln!(f, "{line}");
                }
            }
        });
    }

    /// Approximate token count for a string (chars / 4 heuristic).
    pub fn estimate_tokens(text: &str) -> usize {
        (text.len() + 3) / 4
    }

    /// Get the base system prompt token count (without memories).
    pub fn system_prompt_tokens(&self) -> usize {
        Self::estimate_tokens(&self.system_prompt)
    }

    /// Build the system prompt with current date/time, tool guidance, optional
    /// "About <user>" block, and optional memories. Per-turn addenda (persona
    /// override etc.) are injected as a user/assistant priming pair by the
    /// caller — see [`persona_priming_pair`] — to keep instructional text out
    /// of the system role where Qwen tends to regurgitate it back as the reply.
    ///
    /// `about_user` is the cached dialectic profile for the current sender
    /// (v0.12 Honcho-lite). Already char-capped by the profile worker; injected
    /// verbatim before "Relevant Memories" so the model sees who it's talking
    /// to before it sees what's been pulled by hybrid search.
    fn build_system_prompt(
        &self,
        memories: &[String],
        _addendum: Option<&str>,
        about_user: Option<&str>,
    ) -> String {
        let mut system = self.system_prompt.clone();

        // Inject current date/time so the LLM knows "today"
        let now = chrono::Local::now();
        system.push_str(&format!(
            "\n\nCurrent date and time: {}",
            now.format("%A, %B %-d, %Y at %-I:%M %p")
        ));

        // NOTE: tool-usage / delegation guidance lives entirely in the workspace
        // files (RULES.md "## Tool Usage" + "## Delegating to the agent",
        // TOOLS.md "## Delegation Discipline") so it stays editable without a
        // recompile and isn't duplicated. A hardcoded "## Tool Usage" block used
        // to be appended here — it collided with RULES.md's identically-titled
        // section and triplicated the same instruction. Removed 2026-05-30.

        // Per-user dialectic profile (Honcho-lite). Placed before "Relevant
        // Memories" — search hits are episodic, this is who they are.
        if let Some(profile) = about_user.map(str::trim).filter(|s| !s.is_empty()) {
            system.push_str("\n\n## About the user you're talking to\n");
            system.push_str(profile);
        }

        if !memories.is_empty() {
            system.push_str("\n\n## Relevant Memories\n");
            for mem in memories {
                system.push_str(&format!("- {mem}\n"));
            }
        }

        system
    }

    /// Build the `[user, assistant]` priming pair that delivers a per-turn
    /// persona/override instruction to the model as conversational context
    /// rather than as a system rule.
    ///
    /// Empty/whitespace addendum returns `vec![]` — caller appends as-is.
    /// The explicit "do not echo these instructions" line is the fix for
    /// the regurgitation we saw in TTS (workspace/RULES.md fragments being
    /// read aloud verbatim after persona activation).
    pub(crate) fn persona_priming_pair(addendum: Option<&str>) -> Vec<Value> {
        let trimmed = addendum.map(str::trim).unwrap_or("");
        if trimmed.is_empty() {
            return Vec::new();
        }
        vec![
            serde_json::json!({
                "role": "user",
                "content": format!(
                    "[Persona / style override for this turn only]\n{trimmed}\n\n\
                     This changes only HOW you speak — your voice and personality. Everything \
                     else stays exactly the same: use your tools to get facts, dates, numbers, \
                     and home/device state right (never guess or make them up), and follow all \
                     your normal rules. Do not repeat, quote, or paraphrase these instructions \
                     in your reply — just answer my next message the way you normally would, \
                     in that voice.",
                ),
            }),
            serde_json::json!({
                "role": "assistant",
                "content": "Understood — I'll answer the way I normally would and use my tools as usual, just in that voice.",
            }),
        ]
    }

    /// Start a tool-capable conversation. Returns ChatResult which may be
    /// a final reply or tool calls that need execution.
    ///
    /// `system_prompt_addendum` is an optional per-turn addition to the
    /// system prompt (e.g. a persona override sourced from the transport).
    /// Empty / None means no addendum.
    pub async fn chat_with_tools(
        &self,
        recent_messages: &[Message],
        memories: &[String],
        conversation_summary: Option<&str>,
        tools: &[ToolDefinition],
        system_prompt_addendum: Option<&str>,
        about_user: Option<&str>,
    ) -> Result<ChatResult> {
        let system = self.build_system_prompt(memories, system_prompt_addendum, about_user);

        let mut messages: Vec<Value> = Vec::with_capacity(recent_messages.len() + 2);
        messages.push(serde_json::json!({
            "role": "system",
            "content": system,
        }));

        // Inject conversation summary before recent messages
        if let Some(summary) = conversation_summary {
            messages.push(serde_json::json!({
                "role": "user",
                "content": format!("[Earlier in this conversation]\n{summary}"),
            }));
            messages.push(serde_json::json!({
                "role": "assistant",
                "content": "Understood, I have context from our earlier conversation.",
            }));
        }

        // Persona / per-turn override goes here, AFTER summary but BEFORE the
        // live exchange, so the model treats it as fresh framing for the next
        // user turn rather than as a system rule.
        messages.extend(Self::persona_priming_pair(system_prompt_addendum));

        for msg in recent_messages {
            messages.push(msg.to_request_json());
        }

        let tools_param = if tools.is_empty() { None } else { Some(tools.to_vec()) };

        // Log main conversation context size
        let ctx_chars: usize = messages.iter()
            .filter_map(|m| m.get("content").and_then(|c| c.as_str()))
            .map(|s| s.len())
            .sum();
        let tools_chars: usize = tools.iter()
            .map(|t| t.function.description.len() + t.function.name.len() + t.function.parameters.to_string().len())
            .sum();
        info!(
            "📊 Main context: {} msgs, ~{} tokens ({}ch messages + {}ch tools + {}ch system), summary: {}, memories: {}",
            messages.len(),
            Self::estimate_tokens(&"x".repeat(ctx_chars + tools_chars)),
            ctx_chars,
            tools_chars,
            system.len(),
            conversation_summary.is_some(),
            memories.len(),
        );

        self.send_request_raw(messages, tools_param, None).await // None = use config default
    }

    /// Continue after tool execution: send tool results back and get next response.
    pub async fn continue_with_tool_results(
        &self,
        messages: Vec<Value>,
        tools: &[ToolDefinition],
    ) -> Result<ChatResult> {
        let tools_param = if tools.is_empty() { None } else { Some(tools.to_vec()) };
        self.send_request_raw(messages, tools_param, None).await // None = use config default
    }

    /// Build the full message history including the assistant's tool calls and tool results.
    /// `system_prompt_addendum` is appended to the system prompt for the
    /// follow-up turn — pass the same value used in the initial
    /// `chat_with_tools` call so persona/override context persists.
    pub fn build_tool_result_messages(
        &self,
        recent_messages: &[Message],
        memories: &[String],
        conversation_summary: Option<&str>,
        tool_calls: &[ToolCall],
        tool_results: &[(String, String)], // (tool_call_id, result)
        system_prompt_addendum: Option<&str>,
        about_user: Option<&str>,
    ) -> Vec<Value> {
        let system = self.build_system_prompt(memories, system_prompt_addendum, about_user);

        let mut messages: Vec<Value> = Vec::new();
        messages.push(serde_json::json!({
            "role": "system",
            "content": system,
        }));

        // Inject conversation summary before recent messages
        if let Some(summary) = conversation_summary {
            messages.push(serde_json::json!({
                "role": "user",
                "content": format!("[Earlier in this conversation]\n{summary}"),
            }));
            messages.push(serde_json::json!({
                "role": "assistant",
                "content": "Understood, I have context from our earlier conversation.",
            }));
        }

        // Persona priming — must match the placement in `chat_with_tools`
        // so the follow-up turn sees the same message layout.
        messages.extend(Self::persona_priming_pair(system_prompt_addendum));

        for msg in recent_messages {
            messages.push(msg.to_request_json());
        }

        // Assistant message with tool_calls (content must be null/empty)
        let tc_values: Vec<Value> = tool_calls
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
            .collect();

        messages.push(serde_json::json!({
            "role": "assistant",
            "content": null,
            "tool_calls": tc_values,
        }));

        // Tool result messages
        for (call_id, result) in tool_results {
            messages.push(serde_json::json!({
                "role": "tool",
                "tool_call_id": call_id,
                "content": result,
            }));
        }

        messages
    }

    /// Describe an image using the vision LLM. Returns a text description.
    /// Uses the same LLM endpoint with multimodal content format.
    pub async fn describe_image(&self, image_bytes: &[u8], question: &str) -> Result<String> {
        use base64::Engine;
        let b64 = base64::engine::general_purpose::STANDARD.encode(image_bytes);
        let data_uri = format!("data:image/jpeg;base64,{}", b64);

        let messages = vec![serde_json::json!({
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": data_uri}},
                {"type": "text", "text": question}
            ]
        })];

        // Bypass context logging for vision calls
        self.context_logging.store(false, std::sync::atomic::Ordering::Relaxed);

        let ep = self.pick();
        let request = ChatRequest {
            model: ep.model.clone(),
            messages: messages.clone(),
            max_tokens: 512,
            tools: None,
            temperature: Some(0.3),
            top_p: self.top_p,
            top_k: self.top_k,
            presence_penalty: None,
            thinking_budget_tokens: if self.reasoning_budget.is_some() { Some(0) } else { None },
            chat_template_kwargs: if self.enable_thinking.is_some() {
                Some(serde_json::json!({"enable_thinking": false}))
            } else { None },
            parallel_tool_calls: None,
            stream: false,
        };

        let raw_response = self
            .chat_request_to(ep)
            .json(&request)
            .send()
            .await
            .context("Failed to reach vision LLM")?
            .text()
            .await
            .context("Failed to read vision LLM response body")?;

        self.context_logging.store(true, std::sync::atomic::Ordering::Relaxed);

        let response: ChatResponse =
            serde_json::from_str(&raw_response).context("Failed to parse vision LLM response")?;

        let description = response
            .choices
            .first()
            .and_then(|c| c.message.content.clone())
            .unwrap_or_else(|| "Unable to describe this image.".to_string());

        info!("Vision description: {} chars", description.len());
        Ok(description)
    }

    /// Chat with a custom system prompt (used by extraction worker). Not context-logged.
    pub async fn chat_with_system(
        &self,
        system_prompt: &str,
        user_message: &str,
    ) -> Result<String> {
        // Temporarily disable context logging for internal calls
        self.context_logging.store(false, Ordering::Relaxed);
        let messages = vec![
            serde_json::json!({ "role": "system", "content": system_prompt }),
            serde_json::json!({ "role": "user", "content": user_message }),
        ];
        // Internal calls: no thinking
        let result = match self.send_request_raw(messages, None, Some(false)).await {
            Ok(ChatResult::Reply(text)) => Ok(text),
            Ok(ChatResult::ToolCalls { .. }) => anyhow::bail!("Unexpected tool call in extraction"),
            Err(e) => Err(e),
        };
        self.context_logging.store(true, Ordering::Relaxed);
        result
    }

    /// Like `chat_with_system`, but with an explicit completion cap so long-form
    /// callers (e.g. the research synthesis) aren't clipped by the per-turn
    /// `max_tokens` default.
    pub async fn chat_with_system_long(
        &self,
        system_prompt: &str,
        user_message: &str,
        max_tokens: u32,
    ) -> Result<String> {
        self.context_logging.store(false, Ordering::Relaxed);
        let messages = vec![
            serde_json::json!({ "role": "system", "content": system_prompt }),
            serde_json::json!({ "role": "user", "content": user_message }),
        ];
        let result = match self
            .send_request_raw_max(messages, None, Some(false), Some(max_tokens))
            .await
        {
            Ok(ChatResult::Reply(text)) => Ok(text),
            Ok(ChatResult::ToolCalls { .. }) => anyhow::bail!("Unexpected tool call in synthesis"),
            Err(e) => Err(e),
        };
        self.context_logging.store(true, Ordering::Relaxed);
        result
    }

    /// Build a readable log entry and spawn a blocking task to write it to data/logs/.
    fn log_context_async(&self, messages: &[Value], tools: &Option<Vec<ToolDefinition>>, reply: &str, thinking: Option<&str>) {
        use std::fmt::Write;

        let mut out = String::with_capacity(4096);
        let now = chrono::Local::now();
        let _ = writeln!(out, "═══ {} ═══\n", now.format("%Y-%m-%d %H:%M:%S"));

        let mut total_chars: usize = 0;

        for msg in messages {
            let role = msg["role"].as_str().unwrap_or("?");
            match role {
                "system" => {
                    let content = msg["content"].as_str().unwrap_or("");
                    total_chars += content.len();
                    let _ = writeln!(out, "── SYSTEM ({} chars, ~{} tokens) ──", content.len(), content.len() / 4);
                    let _ = writeln!(out, "{}\n", content);
                }
                "user" => {
                    let content = msg["content"].as_str().unwrap_or("");
                    total_chars += content.len();
                    let _ = writeln!(out, "── USER ──");
                    let _ = writeln!(out, "{}\n", content);
                }
                "assistant" => {
                    if let Some(tcs) = msg["tool_calls"].as_array() {
                        let _ = writeln!(out, "── ASSISTANT (tool calls) ──");
                        for tc in tcs {
                            let name = tc["function"]["name"].as_str().unwrap_or("?");
                            let args = tc["function"]["arguments"].as_str().unwrap_or("");
                            total_chars += args.len();
                            if self.log_tool_results {
                                let _ = writeln!(out, "  → {}({})", name, args);
                            } else {
                                let _ = writeln!(out, "  → {}(<{} chars redacted>)", name, args.len());
                            }
                        }
                        let _ = writeln!(out);
                    } else {
                        let content = msg["content"].as_str().unwrap_or("");
                        total_chars += content.len();
                        let _ = writeln!(out, "── ASSISTANT ──");
                        let _ = writeln!(out, "{}\n", content);
                    }
                }
                "tool" => {
                    let id = msg["tool_call_id"].as_str().unwrap_or("?");
                    let content = msg["content"].as_str().unwrap_or("");
                    total_chars += content.len();
                    let _ = writeln!(out, "── TOOL RESULT [{}] ({} chars) ──", id, content.len());
                    if self.log_tool_results {
                        let _ = writeln!(out, "{}\n", content);
                    } else {
                        let _ = writeln!(out, "<redacted — set [llm] log_tool_results = true to include>\n");
                    }
                }
                _ => {
                    let content = msg["content"].as_str().unwrap_or("");
                    total_chars += content.len();
                    let _ = writeln!(out, "── {} ──", role.to_uppercase());
                    let _ = writeln!(out, "{}\n", content);
                }
            }
        }

        let tools_chars = tools.as_ref().map_or(0, |t| {
            serde_json::to_string(t).map_or(0, |s| s.len())
        });
        total_chars += tools_chars;

        if let Some(thinking) = thinking {
            let _ = writeln!(out, "── THINKING ({} chars, ~{} tokens) ──", thinking.len(), thinking.len() / 4);
            let _ = writeln!(out, "{}\n", thinking);
        }

        let _ = writeln!(out, "── REPLY ──");
        let _ = writeln!(out, "{}\n", reply);
        total_chars += reply.len();

        let _ = writeln!(out, "── TOTALS ──");
        let _ = writeln!(out, "Context: {} chars (~{} tokens)", total_chars, total_chars / 4);
        if tools_chars > 0 {
            let _ = writeln!(out, "Tool defs: {} chars (~{} tokens)", tools_chars, tools_chars / 4);
        }
        if let Some(thinking) = thinking {
            let _ = writeln!(out, "Thinking: {} chars (~{} tokens)", thinking.len(), thinking.len() / 4);
        }
        let _ = writeln!(out, "Messages: {}", messages.len());
        let _ = writeln!(out);

        let date = now.format("%Y-%m-%d").to_string();
        // Use channel ID for per-room log files, falling back to shared log
        let channel_suffix = LOG_CHANNEL
            .try_with(|ch| {
                // Use last 12 chars of room ID as a short, unique suffix
                let clean = ch.trim_start_matches('!');
                let short = if clean.len() > 12 { &clean[..12] } else { clean };
                format!("_{short}")
            })
            .unwrap_or_default();
        let filename = format!("{date}{channel_suffix}");
        let log_dir_owned = self.log_dir.clone();
        // Scrub credentials before the entry hits disk. Tool args/results are
        // already gated by `log_tool_results`, but raw SYSTEM/USER/ASSISTANT
        // message bodies are dumped verbatim — a token pasted into the
        // conversation would otherwise be logged here too.
        let out = crate::scrub::scrub(&out).into_owned();
        tokio::task::spawn_blocking(move || {
            use std::io::Write as IoWrite;
            let log_dir = std::path::Path::new(&log_dir_owned);
            if std::fs::create_dir_all(log_dir).is_err() {
                return;
            }
            let path = log_dir.join(format!("{filename}.log"));

            // Append new entry
            if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&path) {
                let _ = f.write_all(out.as_bytes());
            }

            // Trim to 1000 lines max (keep tail)
            if let Ok(content) = std::fs::read_to_string(&path) {
                let lines: Vec<&str> = content.lines().collect();
                if lines.len() > 1000 {
                    let trimmed = lines[lines.len() - 1000..].join("\n");
                    let _ = std::fs::write(&path, format!("{trimmed}\n"));
                }
            }
        });
    }

    /// Send a raw request to the LLM. Used by the sub-agent tool.
    /// `thinking_budget` overrides the per-request reasoning budget.
    /// Use `None` to inherit from config, `Some(0)` to disable thinking.
    /// Send a raw request to the LLM.
    /// `thinking`: `None` = use config default, `Some(true)` = force thinking, `Some(false)` = no thinking.
    /// Automatically sends the right param for llama.cpp (thinking_budget_tokens) or vLLM (chat_template_kwargs).
    pub async fn send_request_raw(
        &self,
        messages: Vec<Value>,
        tools: Option<Vec<ToolDefinition>>,
        thinking: Option<bool>,
    ) -> Result<ChatResult> {
        self.send_request_raw_max(messages, tools, thinking, None).await
    }

    /// Like `send_request_raw`, but `max_tokens_override` raises (or lowers) the
    /// completion cap for this one call — used by long-form callers (e.g. the
    /// research synthesis) that need more output than the per-turn default.
    pub async fn send_request_raw_max(
        &self,
        messages: Vec<Value>,
        tools: Option<Vec<ToolDefinition>>,
        thinking: Option<bool>,
        max_tokens_override: Option<u32>,
    ) -> Result<ChatResult> {
        // Resolve thinking: explicit override > config > off
        let think_enabled = thinking
            .or(self.enable_thinking)
            .unwrap_or(false);

        // llama.cpp: thinking_budget_tokens (0 = off, N = budget)
        let thinking_budget_tokens = if self.reasoning_budget.is_some() {
            Some(if think_enabled { self.reasoning_budget.unwrap() } else { 0 })
        } else {
            None
        };

        // vLLM/Qwen: chat_template_kwargs.enable_thinking
        let chat_template_kwargs = if self.enable_thinking.is_some() {
            Some(serde_json::json!({"enable_thinking": think_enabled}))
        } else {
            None
        };

        let parallel_tool_calls = tools.as_ref().map(|_| true);

        let request = ChatRequest {
            model: self.model.clone(),
            messages: messages.clone(),
            max_tokens: max_tokens_override.unwrap_or(self.max_tokens),
            tools: tools.clone(),
            temperature: self.temperature,
            top_p: self.top_p,
            top_k: self.top_k,
            presence_penalty: self.presence_penalty,
            thinking_budget_tokens,
            chat_template_kwargs,
            parallel_tool_calls,
            stream: false,
        };

        debug!("Sending request to LLM: {}", self.api_url);

        let raw_response = self.send_chat_text(&request).await?;

        debug!(
            "LLM raw response: {}",
            &raw_response[..raw_response.len().min(500)]
        );

        let response: ChatResponse =
            serde_json::from_str(&raw_response).context("Failed to parse LLM response")?;

        // Token accounting for the model-cost comparison (DeepSeek cloud vs local
        // Odin power). Logged for every main-model call — including internal
        // extraction/dream calls, which cost real money on a paid API — so the
        // journal carries a complete token tally. `model` tags which brain served.
        if let Some(u) = &response.usage {
            let cache = match (u.prompt_cache_hit_tokens, u.prompt_cache_miss_tokens) {
                (Some(h), Some(m)) => format!(" (cache hit={h} miss={m})"),
                _ => String::new(),
            };
            info!(
                "💰 [{}] tokens: prompt={} completion={} total={}{}",
                self.model, u.prompt_tokens, u.completion_tokens, u.total_tokens, cache
            );
        }

        // Replayable capture: the exact request body + the raw assistant message
        // (reply / tool_calls / reasoning as returned). Gated by the same
        // context_logging flag as the .log writer, so internal extraction/vision
        // calls are excluded. One record per exchange → the session file holds
        // the full picture of a conversation's main turns and sub-agent rounds.
        if self.replay_capture && self.context_logging.load(Ordering::Relaxed) {
            let req_val = serde_json::to_value(&request).unwrap_or(Value::Null);
            let resp_msg = serde_json::from_str::<Value>(&raw_response)
                .ok()
                .and_then(|v| v.pointer("/choices/0/message").cloned())
                .unwrap_or(Value::Null);
            self.log_replay_async(&req_val, resp_msg);
        }

        let choice = response
            .choices
            .first()
            .context("Empty response from LLM")?;

        // Log reasoning/thinking if present
        if let Some(reasoning) = &choice.message.reasoning_content {
            if !reasoning.is_empty() {
                let thinking_tokens = Self::estimate_tokens(reasoning);
                info!("⏱ Thinking: {} chars (~{} tokens)", reasoning.len(), thinking_tokens);
                debug!("Thinking content: {}", &reasoning[..reasoning.len().min(500)]);
            }
        }

        // Check if the model wants to call tools
        if let Some(tool_calls) = &choice.message.tool_calls {
            if !tool_calls.is_empty() {
                debug!("LLM requested {} tool call(s)", tool_calls.len());
                if self.context_logging.load(Ordering::Relaxed) {
                    let tc_summary = format!("[tool_calls: {}]",
                        tool_calls.iter().map(|tc| tc.function.name.as_str()).collect::<Vec<_>>().join(", "));
                    self.log_context_async(&messages, &tools, &tc_summary,
                        choice.message.reasoning_content.as_deref());
                }
                let preface = thinking_preface(
                    choice.message.content.as_deref(),
                    choice.message.reasoning_content.as_deref(),
                );
                return Ok(ChatResult::ToolCalls { calls: tool_calls.clone(), preface });
            }
        }

        let reply = choice
            .message
            .content
            .clone()
            .unwrap_or_default();

        if self.context_logging.load(Ordering::Relaxed) {
            self.log_context_async(&messages, &tools, &reply,
                choice.message.reasoning_content.as_deref());
        }

        debug!("LLM reply: {}", reply);
        Ok(ChatResult::Reply(reply))
    }

    /// Streaming variant of chat_with_tools. Sends token deltas through the callback.
    /// Returns the final ChatResult (complete reply text or tool calls).
    pub async fn chat_with_tools_stream<F>(
        &self,
        recent_messages: &[Message],
        memories: &[String],
        tools: &[ToolDefinition],
        system_prompt_addendum: Option<&str>,
        about_user: Option<&str>,
        mut on_delta: F,
    ) -> Result<ChatResult>
    where
        F: FnMut(&str) + Send,
    {
        let system = self.build_system_prompt(memories, system_prompt_addendum, about_user);

        let mut messages: Vec<Value> = Vec::with_capacity(recent_messages.len() + 3);
        messages.push(serde_json::json!({
            "role": "system",
            "content": system,
        }));
        messages.extend(Self::persona_priming_pair(system_prompt_addendum));
        for msg in recent_messages {
            messages.push(serde_json::json!({
                "role": msg.role,
                "content": msg.content,
            }));
        }

        let tools_param = if tools.is_empty() { None } else { Some(tools.to_vec()) };
        self.send_request_stream(messages, tools_param, &mut on_delta).await
    }

    async fn send_request_stream<F>(
        &self,
        messages: Vec<Value>,
        tools: Option<Vec<ToolDefinition>>,
        on_delta: &mut F,
    ) -> Result<ChatResult>
    where
        F: FnMut(&str) + Send,
    {
        let ep = self.pick();
        let request = ChatRequest {
            model: ep.model.clone(),
            messages,
            max_tokens: self.max_tokens,
            tools,
            temperature: self.temperature,
            top_p: self.top_p,
            top_k: self.top_k,
            presence_penalty: self.presence_penalty,
            thinking_budget_tokens: None,
            chat_template_kwargs: None,
            parallel_tool_calls: None,
            stream: true,
        };

        debug!("Sending streaming request to LLM: {}", ep.url);

        let response = self
            .chat_request_to(ep)
            .json(&request)
            .send()
            .await
            .context("Failed to reach LLM server")?;

        let mut stream = response.bytes_stream();
        let mut full_content = String::new();
        let mut buf = String::new();

        // Accumulated tool calls (indexed by position)
        let mut tool_calls_acc: Vec<(String, String, String)> = Vec::new(); // (id, name, args)

        while let Some(chunk) = stream.next().await {
            let chunk = chunk.context("Stream read error")?;
            buf.push_str(&String::from_utf8_lossy(&chunk));

            // Process complete SSE lines
            while let Some(line_end) = buf.find('\n') {
                let line = buf[..line_end].trim().to_string();
                buf = buf[line_end + 1..].to_string();

                if line.is_empty() || line.starts_with(':') {
                    continue;
                }

                let data = if let Some(d) = line.strip_prefix("data: ") {
                    d.trim()
                } else {
                    continue;
                };

                if data == "[DONE]" {
                    break;
                }

                let chunk: StreamChunk = match serde_json::from_str(data) {
                    Ok(c) => c,
                    Err(_) => continue,
                };

                for choice in &chunk.choices {
                    // Content delta
                    if let Some(content) = &choice.delta.content {
                        if !content.is_empty() {
                            full_content.push_str(content);
                            on_delta(content);
                        }
                    }

                    // Tool call deltas (accumulated across chunks)
                    if let Some(tcs) = &choice.delta.tool_calls {
                        for tc in tcs {
                            let idx = tc.index;
                            // Extend accumulator if needed
                            while tool_calls_acc.len() <= idx {
                                tool_calls_acc.push((String::new(), String::new(), String::new()));
                            }
                            if let Some(id) = &tc.id {
                                tool_calls_acc[idx].0.push_str(id);
                            }
                            if let Some(f) = &tc.function {
                                if let Some(name) = &f.name {
                                    tool_calls_acc[idx].1.push_str(name);
                                }
                                if let Some(args) = &f.arguments {
                                    tool_calls_acc[idx].2.push_str(args);
                                }
                            }
                        }
                    }
                }
            }
        }

        // If we got tool calls, return them
        if !tool_calls_acc.is_empty() {
            let tool_calls = tool_calls_acc
                .into_iter()
                .map(|(id, name, arguments)| ToolCall {
                    id,
                    function: ToolCallFunction { name, arguments },
                })
                .collect();
            debug!("Stream produced tool calls");
            let preface = thinking_preface(Some(&full_content), None);
            return Ok(ChatResult::ToolCalls { calls: tool_calls, preface });
        }

        debug!("Stream complete: {} chars", full_content.len());
        Ok(ChatResult::Reply(full_content))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thinking_preface_prefers_content_then_reasoning() {
        // Visible narration wins over the reasoning trace.
        assert_eq!(
            thinking_preface(Some("Let me check the inventory"), Some("internal mumbling")),
            Some("Let me check the inventory".to_string())
        );
        // Falls back to reasoning when content is empty/absent.
        assert_eq!(
            thinking_preface(Some("   "), Some("thinking about the network map")),
            Some("thinking about the network map".to_string())
        );
        assert_eq!(
            thinking_preface(None, Some("reasoning only")),
            Some("reasoning only".to_string())
        );
        // Nothing useful → None (the common Qwen-reasoning-off case).
        assert_eq!(thinking_preface(None, None), None);
        assert_eq!(thinking_preface(Some(""), Some("")), None);
    }

    #[test]
    fn thinking_preface_collapses_whitespace_and_caps_length() {
        assert_eq!(
            thinking_preface(Some("line one\n\n  line   two"), None),
            Some("line one line two".to_string())
        );
        let long = "word ".repeat(100);
        let out = thinking_preface(Some(&long), None).unwrap();
        assert!(out.chars().count() <= 160, "should be capped: {}", out.chars().count());
        assert!(out.ends_with('…'), "long input should be ellipsized");
    }

    fn client_with(api_url: &str, model: &str, peers: Vec<crate::config::LlmEndpoint>) -> LlmClient {
        let cfg = crate::config::LlmConfig {
            api_url: api_url.into(),
            model: Some(model.into()),
            api_peers: peers,
            ..crate::config::LlmConfig::default()
        };
        LlmClient::new(&cfg, String::new(), "/tmp/muninn-test")
    }

    #[test]
    fn pool_expands_peers_and_inherits_model() {
        let client = client_with(
            "http://40:30123",
            "odin",
            vec![
                crate::config::LlmEndpoint {
                    url: "http://78:8004".into(),
                    model: Some("qwen-ar".into()),
                    api_key: None,
                },
                // Blank url dropped; model-less peer inherits "odin".
                crate::config::LlmEndpoint { url: "  ".into(), model: None, api_key: None },
                crate::config::LlmEndpoint { url: "http://99:9".into(), model: None, api_key: None },
            ],
        );
        assert_eq!(client.endpoints.len(), 3, "head + 2 real peers (blank dropped)");
        assert_eq!(client.endpoints[0].url, "http://40:30123");
        assert_eq!(client.endpoints[0].model, "odin");
        assert_eq!(client.endpoints[1].model, "qwen-ar");
        assert_eq!(client.endpoints[2].model, "odin", "model-less peer inherits head model");
    }

    #[test]
    fn pick_round_robins_across_the_pool() {
        let client = client_with(
            "http://a",
            "m",
            vec![crate::config::LlmEndpoint { url: "http://b".into(), model: None, api_key: None }],
        );
        // Two endpoints → consecutive picks alternate.
        let first = client.pick().url.clone();
        let second = client.pick().url.clone();
        assert_ne!(first, second, "round-robin must alternate across 2 endpoints");
        assert_eq!(client.pick().url, first, "and wrap back around");
    }

    #[test]
    fn single_endpoint_pool_is_back_compat() {
        let client = client_with("http://only", "m", vec![]);
        assert_eq!(client.endpoints.len(), 1);
        assert_eq!(client.pick().url, "http://only");
        assert_eq!(client.pick().url, "http://only");
    }

    #[test]
    fn fallback_pool_expands_url_plus_peers() {
        // The shipped Muninn wiring: DeepSeek primary, fallback round-robined
        // across .78 + Odin .40.
        let cfg = crate::config::LlmConfig {
            api_url: "https://api.deepseek.com".into(),
            model: Some("deepseek-chat".into()),
            fallback_url: Some("http://78:8004/v1".into()),
            fallback_model: Some("qwen-ar".into()),
            fallback_peers: vec![crate::config::LlmEndpoint {
                url: "http://40:30123/v1".into(),
                model: Some("odin".into()),
                api_key: None,
            }],
            ..crate::config::LlmConfig::default()
        };
        let client = LlmClient::new(&cfg, String::new(), "/tmp/muninn-test");
        // Primary stays a single endpoint (DeepSeek); fallback is a 2-host pool.
        assert_eq!(client.endpoints.len(), 1);
        assert_eq!(client.endpoints[0].url, "https://api.deepseek.com");
        assert_eq!(client.fallback.len(), 2, "fallback_url + 1 peer");
        assert_eq!(client.fallback[0].model, "qwen-ar");
        assert_eq!(client.fallback[1].model, "odin");
    }

    #[test]
    fn no_fallback_configured_is_empty_pool() {
        let client = client_with("http://only", "m", vec![]);
        assert!(client.fallback.is_empty(), "no fallback_url → no failover");
    }
}
