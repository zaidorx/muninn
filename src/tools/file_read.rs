use std::path::PathBuf;

use anyhow::Result;
use async_trait::async_trait;
use serde::Deserialize;
use serde_json::json;

use super::sandbox;
use super::{FunctionDefinition, Tool, ToolDefinition};

const MAX_READ_LEN: usize = 8000;

#[derive(Deserialize)]
struct Args {
    path: String,
}

pub struct FileReadTool {
    sandbox_root: PathBuf,
}

impl FileReadTool {
    pub fn new(sandbox_root: PathBuf) -> Self {
        Self { sandbox_root }
    }
}

#[async_trait]
impl Tool for FileReadTool {
    fn name(&self) -> &str {
        "file_read"
    }

    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            tool_type: "function".to_string(),
            function: FunctionDefinition {
                name: "file_read".to_string(),
                description: "Read the contents of a file in the sandbox.".to_string(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "File path relative to sandbox (e.g. 'my-project/src/main.py')"
                        }
                    },
                    "required": ["path"]
                }),
            },
        }
    }

    async fn execute(&self, arguments: &str, _ctx: &super::ToolContext) -> Result<String> {
        let args: Args = serde_json::from_str(arguments)?;
        let resolved = sandbox::resolve_path(&self.sandbox_root, &args.path)?;

        if !resolved.is_file() {
            return Ok(format!("Error: '{}' is not a file or does not exist", args.path));
        }

        let content = std::fs::read_to_string(&resolved)?;
        if content.len() > MAX_READ_LEN {
            Ok(format!(
                "{}\n\n[... truncated at {} chars, total {} chars]",
                &content[..MAX_READ_LEN],
                MAX_READ_LEN,
                content.len()
            ))
        } else {
            Ok(content)
        }
    }
}
