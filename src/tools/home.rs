//! Home Assistant integration — split into `home_query` (read) and
//! `home_action` (write) so M1d's role-based ToolRegistry filter can gate
//! one without the other. Both wrap the same `/api/conversation/process`
//! endpoint; the split is a contract for the LLM and a permission seam,
//! not HA-side enforcement (HA will execute whatever it can parse). See
//! project_wake_word_free_voice.md → "Why split home into home_query +
//! home_action".
use std::sync::Arc;

use anyhow::{Context, Result};
use async_trait::async_trait;
use reqwest::Client;
use serde::Deserialize;
use serde_json::json;
use tracing::debug;
use whatlang::{detect, Lang};

use crate::llm::LlmClient;
use super::{FunctionDefinition, Tool, ToolContext, ToolDefinition};

#[derive(Deserialize)]
struct HomeArgs {
    command: String,
}

const TRANSLATE_PROMPT: &str =
    "You translate smart-home commands to English for Home Assistant. \
Output ONLY the command as a short English imperative — no quotes, no notes, no \
explanation. If it is already English, echo it unchanged. \
Example: 'apaga las luces del sótano' -> 'turn off the basement lights'.";

/// HA's conversation agent and entity/area names are English-only, so a
/// non-English command (e.g. Spanish via the Zoila persona) must be translated
/// to an English imperative first: sending Spanish with `language:"en"` fails to
/// parse, and even `language:"es"` misses English area names like "Basement".
/// English commands skip the LLM entirely → zero added latency on the common path.
async fn to_english(translator: &LlmClient, command: &str) -> String {
    let is_english = match detect(command) {
        Some(info) => info.lang() == Lang::Eng,
        None => true, // undetectable (too short / symbols) → assume English, skip
    };
    if is_english {
        return command.to_string();
    }
    match translator.chat_with_system(TRANSLATE_PROMPT, command).await {
        Ok(t) if !t.trim().is_empty() => {
            let out = t.trim().trim_matches('"').to_string();
            debug!("home translate: {command:?} -> {out:?}");
            out
        }
        _ => command.to_string(), // fail-open: let HA try the original
    }
}

/// Shared HTTP call. Returns the user-visible speech ("the basement light is
/// on") or a short error string ("Could not process: …"). Never panics on
/// HTTP failure — bad responses are surfaced as text the LLM can react to.
async fn ha_conversation_process(
    client: &Client,
    ha_url: &str,
    ha_token: &str,
    text: &str,
) -> Result<String> {
    let resp = client
        .post(format!("{ha_url}/api/conversation/process"))
        .header("Authorization", format!("Bearer {ha_token}"))
        .header("Content-Type", "application/json")
        .json(&json!({ "text": text, "language": "en" }))
        .send()
        .await
        .context("Failed to reach Home Assistant")?;

    let status = resp.status();
    if !status.is_success() {
        return Ok(format!("Home Assistant error (HTTP {status})"));
    }

    let body: serde_json::Value = resp.json().await
        .context("Failed to parse Home Assistant response")?;

    let response_type = body
        .pointer("/response/response_type")
        .and_then(|v| v.as_str())
        .unwrap_or("unknown");

    let speech = body
        .pointer("/response/speech/plain/speech")
        .and_then(|v| v.as_str())
        .unwrap_or("");

    let result = match response_type {
        "error" => format!("Could not process: {speech}"),
        _ => speech.to_string(),
    };

    debug!("Home result ({response_type}): {result}");
    Ok(result)
}

/// Soft guard: catch obvious action verbs at the start of a `home_query`
/// command. Not exhaustive — the LLM is the primary enforcer; this just
/// nudges it back when prompted to "turn off X" through the wrong tool.
fn looks_like_action(cmd: &str) -> bool {
    const ACTION_PREFIXES: &[&str] = &[
        "turn on", "turn off", "switch on", "switch off",
        "set ", "lock", "unlock", "open ", "close ",
        "start ", "stop ", "play ", "pause ",
        "dim ", "brighten ", "activate ", "deactivate ",
        "enable ", "disable ", "trigger ",
    ];
    let trimmed = cmd.trim_start().to_lowercase();
    ACTION_PREFIXES.iter().any(|p| trimmed.starts_with(p))
}

// ── home_query ─────────────────────────────────────────────────────────

pub struct HomeQueryTool {
    client: Client,
    ha_url: String,
    ha_token: String,
    translator: Arc<LlmClient>,
}

impl HomeQueryTool {
    pub fn new(ha_url: &str, ha_token: &str, translator: Arc<LlmClient>) -> Self {
        Self {
            client: Client::builder()
                .timeout(std::time::Duration::from_secs(10))
                .build()
                .expect("Failed to build HTTP client"),
            ha_url: ha_url.trim_end_matches('/').to_string(),
            ha_token: ha_token.to_string(),
            translator,
        }
    }
}

#[async_trait]
impl Tool for HomeQueryTool {
    fn name(&self) -> &str { "home_query" }

    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            tool_type: "function".to_string(),
            function: FunctionDefinition {
                name: "home_query".to_string(),
                description: "Read the state of the smart home via Home Assistant. \
Use ONLY for questions: 'is the basement light on?', 'what's the temperature in the living room?', \
'who is home?', 'is the garage door open?', 'are any windows open?'. \
\n\nNEVER use action verbs (turn on/off, set, lock, open, close, dim, start, stop). \
For state-changing operations use the home_action tool. \
\n\nUse this ONCE per question — HA returns the answer in plain English. Do NOT call again to 'double-check' \
by issuing an action.".to_string(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "command": {
                            "type": "string",
                            "description": "A natural-language QUESTION in question form: 'is the basement light on?'. Pass the user's original phrasing through verbatim when possible."
                        }
                    },
                    "required": ["command"]
                }),
            },
        }
    }

    async fn execute(&self, arguments: &str, _ctx: &ToolContext) -> Result<String> {
        let args: HomeArgs = serde_json::from_str(arguments)
            .context("Failed to parse home_query arguments")?;
        let command = to_english(&self.translator, &args.command).await;
        if looks_like_action(&command) {
            return Ok(format!(
                "home_query is read-only. '{command}' looks like an action — use home_action instead."
            ));
        }
        debug!("home_query: {command}");
        ha_conversation_process(&self.client, &self.ha_url, &self.ha_token, &command).await
    }
}

// ── home_action ────────────────────────────────────────────────────────

pub struct HomeActionTool {
    client: Client,
    ha_url: String,
    ha_token: String,
    translator: Arc<LlmClient>,
}

impl HomeActionTool {
    pub fn new(ha_url: &str, ha_token: &str, translator: Arc<LlmClient>) -> Self {
        Self {
            client: Client::builder()
                .timeout(std::time::Duration::from_secs(10))
                .build()
                .expect("Failed to build HTTP client"),
            ha_url: ha_url.trim_end_matches('/').to_string(),
            ha_token: ha_token.to_string(),
            translator,
        }
    }
}

#[async_trait]
impl Tool for HomeActionTool {
    fn name(&self) -> &str { "home_action" }

    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            tool_type: "function".to_string(),
            function: FunctionDefinition {
                name: "home_action".to_string(),
                description: "Control the smart home via Home Assistant. \
Use for state-changing operations: 'turn on the kitchen lights', 'lock the front door', \
'set thermostat to 21', 'turn off the basement lights', 'open the garage door'. \
\n\nNEVER use this to verify state — for yes/no state questions use home_query ('is X on?'). \
HA will execute the imperative; phrasing it as a question to home_action is wrong. \
\n\nUse this ONCE per command — HA confirms in plain English. Do NOT re-issue to 'make sure'.".to_string(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "command": {
                            "type": "string",
                            "description": "A natural-language COMMAND in action form: 'turn off the basement lights'. Pass the user's original phrasing through verbatim when possible."
                        }
                    },
                    "required": ["command"]
                }),
            },
        }
    }

    async fn execute(&self, arguments: &str, _ctx: &ToolContext) -> Result<String> {
        let args: HomeArgs = serde_json::from_str(arguments)
            .context("Failed to parse home_action arguments")?;
        let command = to_english(&self.translator, &args.command).await;
        debug!("home_action: {command}");
        ha_conversation_process(&self.client, &self.ha_url, &self.ha_token, &command).await
    }
}
