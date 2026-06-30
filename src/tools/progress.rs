use anyhow::{Context, Result};
use async_trait::async_trait;
use serde::Deserialize;
use serde_json::json;

use super::{FunctionDefinition, Tool, ToolContext, ToolDefinition};

/// Meta-agent breadcrumb tool. Emits a short `m.notice` in Matrix between
/// plan steps so the user sees progress without the full plan being dumped
/// into the conversation.
pub struct ProgressTool;

#[derive(Deserialize)]
struct ProgressArgs {
    summary: String,
}

#[async_trait]
impl Tool for ProgressTool {
    fn name(&self) -> &str {
        "progress"
    }

    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            tool_type: "function".to_string(),
            function: FunctionDefinition {
                name: "progress".to_string(),
                description: "Post a short progress breadcrumb in the chat between plan steps. Use it after finishing one step and before starting the next. Keep it under ~15 words. Example: `progress(summary: \"found web files — checking nginx config next\")`. Do NOT call it for every tool call, only at plan-step transitions.".to_string(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "summary": {
                            "type": "string",
                            "description": "Short breadcrumb: what just finished, what's next. Under ~15 words."
                        }
                    },
                    "required": ["summary"]
                }),
            },
        }
    }

    async fn execute(&self, arguments: &str, ctx: &ToolContext) -> Result<String> {
        let args: ProgressArgs =
            serde_json::from_str(arguments).context("Failed to parse progress arguments")?;

        // Trim to something sensible regardless of what the model sends.
        let summary = args.summary.trim();
        let trimmed: String = if summary.chars().count() > 200 {
            summary.chars().take(197).collect::<String>() + "..."
        } else {
            summary.to_string()
        };

        if let Some(cb) = &ctx.on_progress {
            let mut cb = cb.lock().await;
            cb(format!("→ {}", trimmed)).await;
        }
        Ok("ok".to_string())
    }
}
