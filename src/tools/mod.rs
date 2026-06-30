pub mod agent;
pub mod calculate;
pub mod calendar;
pub mod camera;
pub mod camera_display;
pub mod code_run;
pub mod code_task;
pub mod contacts;
pub mod email;
pub mod file_list;
pub mod file_read;
pub mod file_write;
pub mod home;
pub mod identity;
pub mod imagine;
pub mod maps;
pub mod mastodon;
pub mod media_request;
pub mod memory_lookup;
pub mod music;
pub mod music_request;
pub mod photos;
pub mod presence;
pub mod progress;
pub mod project;
pub mod research;
pub mod sandbox;
pub mod schedule;
pub mod scratchpad;
pub mod self_restart;
pub mod shell;
pub mod speak;
pub mod subtitles;
pub mod transcribe;
pub mod weather;
pub mod web_search;
pub mod workspace_edit;
pub mod youtube;

use std::sync::Arc;

use anyhow::Result;
use async_trait::async_trait;
use serde::Serialize;
use serde_json::Value;
use tokio::sync::Mutex;

/// Callback for sending progress notices to the user during tool execution.
pub type ProgressCallback = Arc<Mutex<dyn FnMut(String) -> std::pin::Pin<Box<dyn std::future::Future<Output = ()> + Send>> + Send>>;

/// Per-request context passed to tools (e.g. who is calling).
#[derive(Clone, Default)]
pub struct ToolContext {
    /// Matrix user ID of the sender (e.g. "@you:example.com")
    pub sender: String,
    /// Channel/room id the request is happening in. Empty when unset.
    /// Required by the skill-extraction enqueue path so distilled skills can
    /// be tagged with their originating room.
    pub channel_id: String,
    /// Topic id this request belongs to (v0.7.0 topic-threads). None for
    /// command-path / heartbeat / unscoped runs. Used by the `schedule` tool
    /// so cron deliveries land in the same thread as the conversation that
    /// created them.
    pub topic_id: Option<i64>,
    /// Room slug of the surface this request originated from, resolved from the
    /// `DeviceRegistry` by `channel_id` (voice events set channel_id =
    /// device_id). `None` for Matrix chat (no device) and command/heartbeat
    /// runs. Lets room-aware tools (e.g. `music`) default playback to the
    /// speaker's room without an explicit target.
    pub room: Option<String>,
    /// Optional callback for sending progress notices (m.notice) to the room.
    pub on_progress: Option<ProgressCallback>,
    /// Model-routing decision for THIS turn. `true` → the turn escalated to the
    /// QUALITY tier (Qwen3.6-27B): the sub-agent and any LLM-dispatch should use
    /// the quality client. `false` (default) → FAST tier (Gemma 26B-A4B MoE).
    /// Set by `BotCore` from the routing signal; read by `AgentTool` to pick its
    /// client. Inert when no `fast_url` is configured (both clients are the same).
    pub prefer_quality: bool,
}

impl std::fmt::Debug for ToolContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ToolContext")
            .field("sender", &self.sender)
            .field("channel_id", &self.channel_id)
            .field("topic_id", &self.topic_id)
            .field("room", &self.room)
            .field("on_progress", &self.on_progress.as_ref().map(|_| "..."))
            .field("prefer_quality", &self.prefer_quality)
            .finish()
    }
}

/// A tool that Muninn can call during conversation.
#[async_trait]
pub trait Tool: Send + Sync {
    /// Tool name (must match the function name sent to the LLM).
    fn name(&self) -> &str;

    /// OpenAI-compatible tool definition for the LLM request.
    fn definition(&self) -> ToolDefinition;

    /// Execute the tool with the given arguments (JSON string from LLM).
    async fn execute(&self, arguments: &str, ctx: &ToolContext) -> Result<String>;
}

/// OpenAI-compatible tool definition.
#[derive(Debug, Clone, Serialize)]
pub struct ToolDefinition {
    #[serde(rename = "type")]
    pub tool_type: String,
    pub function: FunctionDefinition,
}

#[derive(Debug, Clone, Serialize)]
pub struct FunctionDefinition {
    pub name: String,
    pub description: String,
    pub parameters: Value,
}

/// Registry of available tools.
pub struct ToolRegistry {
    // `Arc` (not `Box`) so a tool instance can live in two registries at once —
    // the sub-agent's full `inner_tools` AND the main registry, where the hot
    // tools (weather/music/home/...) are flattened so the main LLM calls them
    // directly without the agent-hop (latency lever A). See `get()`.
    tools: Vec<Arc<dyn Tool>>,
}

impl ToolRegistry {
    pub fn new() -> Self {
        Self { tools: Vec::new() }
    }

    pub fn register(&mut self, tool: Arc<dyn Tool>) {
        tracing::info!("Registered tool: {}", tool.name());
        self.tools.push(tool);
    }

    /// Clone out a registered tool by name (shares the same `Arc` instance).
    /// Used to flatten hot tools into the main registry while leaving the full
    /// set in the sub-agent's `inner_tools`.
    pub fn get(&self, name: &str) -> Option<Arc<dyn Tool>> {
        self.tools.iter().find(|t| t.name() == name).cloned()
    }

    /// Get tool definitions for the LLM request.
    pub fn definitions(&self) -> Vec<ToolDefinition> {
        self.tools.iter().map(|t| t.definition()).collect()
    }

    /// Find and execute a tool by name.
    pub async fn execute(&self, name: &str, arguments: &str, ctx: &ToolContext) -> Result<String> {
        for tool in &self.tools {
            if tool.name() == name {
                return tool.execute(arguments, ctx).await;
            }
        }
        anyhow::bail!("Unknown tool: {name}")
    }

    pub fn is_empty(&self) -> bool {
        self.tools.is_empty()
    }

    /// Whether a tool with the given name is registered.
    pub fn has(&self, name: &str) -> bool {
        self.tools.iter().any(|t| t.name() == name)
    }
}
