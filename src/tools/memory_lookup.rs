use std::sync::Arc;

use anyhow::{Context, Result};
use async_trait::async_trait;
use serde::Deserialize;
use serde_json::json;

use super::{FunctionDefinition, Tool, ToolContext, ToolDefinition};
use crate::memory::Memory;

const DEFAULT_LIMIT: usize = 5;
const MAX_LIMIT: usize = 12;

pub struct MemoryLookupTool {
    memory: Arc<Memory>,
}

impl MemoryLookupTool {
    pub fn new(memory: Arc<Memory>) -> Self {
        Self { memory }
    }
}

#[derive(Deserialize)]
struct Args {
    query: String,
    #[serde(default)]
    k: Option<usize>,
}

#[async_trait]
impl Tool for MemoryLookupTool {
    fn name(&self) -> &str {
        "memory_lookup"
    }

    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            tool_type: "function".to_string(),
            function: FunctionDefinition {
                name: "memory_lookup".to_string(),
                description: "STEP 0 for identity-class questions. Search Muninn's persistent memory (extracted facts, device inventory, user preferences) using hybrid FTS5+vector retrieval. Use BEFORE shell/home/web tools whenever the task asks about a known device IP/hostname/MAC/port/credential, a person's preferences, an account/room id, a service location, or any 'where is X / how do I reach Y / what's the address of Z' question. Returns a JSON array of memories with id, content, importance, and strength. Cite the matching memory in your final reply.".to_string(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Salient keywords from the task. Include device names, hostnames, services, people, rooms, and any specific terms. Example: 'sunroom Pixel adb' or 'voice server LXC port' — NOT a full sentence."
                        },
                        "k": {
                            "type": "integer",
                            "description": "Optional. Number of memories to return (default 5, max 12).",
                            "minimum": 1,
                            "maximum": 12
                        }
                    },
                    "required": ["query"]
                }),
            },
        }
    }

    async fn execute(&self, arguments: &str, ctx: &ToolContext) -> Result<String> {
        let args: Args = serde_json::from_str(arguments)
            .context("Failed to parse memory_lookup arguments")?;

        let limit = args
            .k
            .unwrap_or(DEFAULT_LIMIT)
            .clamp(1, MAX_LIMIT);

        let user_id = if ctx.sender.is_empty() {
            None
        } else {
            Some(ctx.sender.as_str())
        };

        let records = self.memory.lookup(&args.query, user_id, limit).await?;

        if records.is_empty() {
            return Ok(format!(
                "{{\"hits\":[],\"note\":\"no memories matched query: {}\"}}",
                args.query.replace('"', "\\\"")
            ));
        }

        let hits: Vec<_> = records
            .iter()
            .map(|r| {
                json!({
                    "id": r.id,
                    "content": r.content,
                    "category": r.category,
                    "importance": (r.importance * 1000.0).round() / 1000.0,
                    "strength": (r.strength * 1000.0).round() / 1000.0,
                })
            })
            .collect();

        Ok(json!({ "hits": hits }).to_string())
    }
}
