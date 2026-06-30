use anyhow::{Context, Result};
use async_trait::async_trait;
use serde::Deserialize;
use serde_json::json;
use std::sync::Arc;

use super::{FunctionDefinition, Tool, ToolContext, ToolDefinition};
use crate::memory::Memory;
use crate::task_memory;

/// Shared per-task working memory the sub-agent can read/write across its
/// otherwise-stateless `agent()` calls. Backed by `task_memory` (runtime_kv),
/// scoped to the current `(channel_id, topic_id)`. The same store is
/// auto-injected into every sub-agent run, so anything saved here surfaces next
/// round without re-reading. See `src/task_memory.rs`.
pub struct ScratchpadTool {
    memory: Arc<Memory>,
}

impl ScratchpadTool {
    pub fn new(memory: Arc<Memory>) -> Self {
        Self { memory }
    }
}

#[derive(Deserialize)]
struct ScratchpadArgs {
    action: String,
    #[serde(default)]
    key: Option<String>,
    #[serde(default)]
    content: Option<String>,
}

#[async_trait]
impl Tool for ScratchpadTool {
    fn name(&self) -> &str {
        "scratchpad"
    }

    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            tool_type: "function".to_string(),
            function: FunctionDefinition {
                name: "scratchpad".to_string(),
                description: "Working memory for a MULTI-STEP task that PERSISTS across your sub-agent \
calls (each call otherwise starts blank and re-derives everything). Use it whenever a task has more \
than a couple of steps so you never re-discover what you already found. Actions: `set` — save a fact \
(key + content, e.g. key=\"jellyfin_url\" content=\"http://localhost:8097\"); `append` — add a \
progress-log line (content, e.g. \"episodes 1-4 done, 5-12 remaining\"); `get` — read one key; \
`list` — show everything saved; `clear` — wipe it once the task is fully done. Whatever you `set` / \
`append` is automatically shown to the next sub-agent run, so you don't have to re-read it.".to_string(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": ["set", "append", "get", "list", "clear"],
                            "description": "What to do."
                        },
                        "key": {
                            "type": "string",
                            "description": "Short slug key — required for `set` and `get`."
                        },
                        "content": {
                            "type": "string",
                            "description": "Value for `set`, or the log line for `append`."
                        }
                    },
                    "required": ["action"]
                }),
            },
        }
    }

    async fn execute(&self, arguments: &str, ctx: &ToolContext) -> Result<String> {
        let args: ScratchpadArgs =
            serde_json::from_str(arguments).context("Failed to parse scratchpad arguments")?;
        let ch = &ctx.channel_id;
        let topic = ctx.topic_id;

        match args.action.as_str() {
            "set" => {
                let key = args.key.unwrap_or_default();
                let key = key.trim();
                if key.is_empty() {
                    return Ok("scratchpad `set` needs a `key`.".to_string());
                }
                let content = args.content.unwrap_or_default();
                task_memory::set_note(&self.memory, ch, topic, key, &content).await?;
                Ok(format!("Saved `{key}` to the task scratchpad."))
            }
            "append" => {
                let content = args.content.unwrap_or_default();
                if content.trim().is_empty() {
                    return Ok("scratchpad `append` needs `content`.".to_string());
                }
                task_memory::append_journal(&self.memory, ch, topic, content.trim()).await?;
                Ok("Logged to the task scratchpad.".to_string())
            }
            "get" => {
                let key = args.key.unwrap_or_default();
                let key = key.trim();
                if key.is_empty() {
                    return Ok("scratchpad `get` needs a `key`.".to_string());
                }
                let tm = task_memory::load(&self.memory, ch, topic).await;
                Ok(tm
                    .notes
                    .get(key)
                    .cloned()
                    .unwrap_or_else(|| format!("(no scratchpad note `{key}`)")))
            }
            "list" => {
                let tm = task_memory::load(&self.memory, ch, topic).await;
                Ok(tm
                    .render(task_memory::RENDER_CAP)
                    .unwrap_or_else(|| "(scratchpad empty)".to_string()))
            }
            "clear" => {
                task_memory::clear(&self.memory, ch, topic).await?;
                Ok("Task scratchpad cleared.".to_string())
            }
            other => Ok(format!(
                "Unknown scratchpad action `{other}`. Use set / append / get / list / clear."
            )),
        }
    }
}
