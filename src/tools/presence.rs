//! Presence — the "who and what is where" LLM tool. A thin wrapper over the
//! shared `crate::presence::PresenceEngine` (the same brain the map's
//! `/map/people` endpoint uses). The engine reads Home Assistant once and
//! derives per-person/per-car location with fix-age freshness, co-location, and
//! nearest-car; this tool renders it as text for the assistant.
use anyhow::Result;
use async_trait::async_trait;
use serde::Deserialize;
use std::sync::Arc;

use crate::identity::UserConfig;
use crate::presence::PresenceEngine;

use super::{FunctionDefinition, Tool, ToolContext, ToolDefinition};

#[derive(Deserialize, Default)]
struct PresenceArgs {
    /// Optional person/car name to focus on (e.g. "Alice", "CAR1").
    #[serde(default)]
    subject: Option<String>,
}

pub struct PresenceTool {
    engine: Arc<PresenceEngine>,
}

impl PresenceTool {
    pub fn new(
        ha_url: &str,
        ha_token: &str,
        users: &[UserConfig],
        stale_secs: Option<i64>,
        colocate_m: Option<f64>,
    ) -> Self {
        Self {
            engine: Arc::new(PresenceEngine::from_config(
                ha_url, ha_token, users, stale_secs, colocate_m,
            )),
        }
    }
}

#[async_trait]
impl Tool for PresenceTool {
    fn name(&self) -> &str {
        "presence"
    }

    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            tool_type: "function".to_string(),
            function: FunctionDefinition {
                name: "presence".to_string(),
                description: "Who and what is where right now, from Home Assistant GPS. \
Returns each person's place (home / a named zone like 'Work' / away) WITH the age of \
their last position fix, each car's location, who is grouped together (co-location), and which \
car is home. Use for: 'is anyone home?', 'where is Alice?', 'are Alice and Bob together?', \
'which car is closest / at home?'. Locations older than the freshness window are reported as \
'location unknown', never as a current place."
                    .to_string(),
                parameters: serde_json::json!({
                    "type": "object",
                    "properties": {
                        "subject": {
                            "type": "string",
                            "description": "Optional person or car name to focus on (e.g. 'Alice', 'CAR1'). Omit for the full snapshot."
                        }
                    }
                }),
            },
        }
    }

    async fn execute(&self, arguments: &str, _ctx: &ToolContext) -> Result<String> {
        let args: PresenceArgs = serde_json::from_str(arguments).unwrap_or_default();
        let snap = self.engine.snapshot().await?;
        Ok(self.engine.render_text(&snap, args.subject.as_deref()))
    }
}
