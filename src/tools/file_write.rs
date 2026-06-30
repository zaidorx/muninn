use std::path::PathBuf;

use anyhow::Result;
use async_trait::async_trait;
use serde::Deserialize;
use serde_json::json;

use super::sandbox;
use super::{FunctionDefinition, Tool, ToolDefinition};

#[derive(Deserialize)]
struct Args {
    path: String,
    content: String,
}

pub struct FileWriteTool {
    sandbox_root: PathBuf,
}

impl FileWriteTool {
    pub fn new(sandbox_root: PathBuf) -> Self {
        Self { sandbox_root }
    }
}

#[async_trait]
impl Tool for FileWriteTool {
    fn name(&self) -> &str {
        "file_write"
    }

    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            tool_type: "function".to_string(),
            function: FunctionDefinition {
                name: "file_write".to_string(),
                description: "Write or overwrite a file in the sandbox. Path is relative to the sandbox root. Parent directories are created automatically.".to_string(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "File path relative to sandbox (e.g. 'my-project/src/main.py')"
                        },
                        "content": {
                            "type": "string",
                            "description": "The full file content to write"
                        }
                    },
                    "required": ["path", "content"]
                }),
            },
        }
    }

    async fn execute(&self, arguments: &str, _ctx: &super::ToolContext) -> Result<String> {
        let args: Args = serde_json::from_str(arguments)?;
        let resolved = sandbox::resolve_path(&self.sandbox_root, &args.path)?;

        if let Some(parent) = resolved.parent() {
            std::fs::create_dir_all(parent)?;
        }

        std::fs::write(&resolved, &args.content)?;
        let size = args.content.len();
        Ok(format!("Written {} bytes to {}", size, args.path))
    }
}
