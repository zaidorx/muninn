use std::path::PathBuf;
use std::time::Duration;

use anyhow::Result;
use async_trait::async_trait;
use serde::Deserialize;
use serde_json::json;

use super::sandbox;
use super::{FunctionDefinition, Tool, ToolDefinition};

const TIMEOUT_SECS: u64 = 30;
const MAX_OUTPUT_LEN: usize = 8000;

#[derive(Deserialize)]
struct Args {
    command: String,
    #[serde(default)]
    working_dir: String,
}

pub struct CodeRunTool {
    sandbox_root: PathBuf,
}

impl CodeRunTool {
    pub fn new(sandbox_root: PathBuf) -> Self {
        Self { sandbox_root }
    }
}

#[async_trait]
impl Tool for CodeRunTool {
    fn name(&self) -> &str {
        "code_run"
    }

    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            tool_type: "function".to_string(),
            function: FunctionDefinition {
                name: "code_run".to_string(),
                description: "Execute a command inside the sandbox. Use for running scripts, installing dependencies, compiling, testing. The working directory is relative to the sandbox root.".to_string(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "command": {
                            "type": "string",
                            "description": "Shell command to run (e.g. 'python3 src/main.py', 'npm install', 'cargo build')"
                        },
                        "working_dir": {
                            "type": "string",
                            "description": "Working directory relative to sandbox (e.g. 'my-project'). Empty for sandbox root."
                        }
                    },
                    "required": ["command"]
                }),
            },
        }
    }

    async fn execute(&self, arguments: &str, _ctx: &super::ToolContext) -> Result<String> {
        let args: Args = serde_json::from_str(arguments)?;

        let cwd = if args.working_dir.is_empty() {
            self.sandbox_root.clone()
        } else {
            sandbox::resolve_path(&self.sandbox_root, &args.working_dir)?
        };

        if !cwd.is_dir() {
            return Ok(format!("Error: working directory '{}' does not exist", args.working_dir));
        }

        let result = tokio::time::timeout(
            Duration::from_secs(TIMEOUT_SECS),
            tokio::process::Command::new("bash")
                .arg("-c")
                .arg(&args.command)
                .current_dir(&cwd)
                .output(),
        )
        .await;

        match result {
            Ok(Ok(output)) => {
                let stdout = String::from_utf8_lossy(&output.stdout);
                let stderr = String::from_utf8_lossy(&output.stderr);
                let code = output.status.code().unwrap_or(-1);

                let mut out = String::new();
                if !stdout.is_empty() {
                    out.push_str(&stdout);
                }
                if !stderr.is_empty() {
                    if !out.is_empty() {
                        out.push('\n');
                    }
                    out.push_str("[stderr]\n");
                    out.push_str(&stderr);
                }
                if out.is_empty() {
                    out = "(no output)".to_string();
                }

                // Truncate if needed
                if out.len() > MAX_OUTPUT_LEN {
                    out.truncate(MAX_OUTPUT_LEN);
                    out.push_str("\n[... truncated]");
                }

                if code != 0 {
                    out.push_str(&format!("\n[exit code: {code}]"));
                }

                Ok(out)
            }
            Ok(Err(e)) => Ok(format!("Error running command: {e}")),
            Err(_) => Ok(format!("Command timed out after {TIMEOUT_SECS}s")),
        }
    }
}
