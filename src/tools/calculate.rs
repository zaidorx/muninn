use std::process::Stdio;

use anyhow::{Context, Result};
use async_trait::async_trait;
use serde::Deserialize;
use serde_json::json;
use tokio::io::AsyncWriteExt;
use tracing::debug;

use super::{FunctionDefinition, Tool, ToolContext, ToolDefinition};

pub struct CalculateTool {
    timeout_secs: u64,
}

#[derive(Deserialize)]
struct CalcArgs {
    expression: String,
}

impl CalculateTool {
    pub fn new(timeout_secs: Option<u64>) -> Self {
        Self {
            timeout_secs: timeout_secs.unwrap_or(10),
        }
    }
}

#[async_trait]
impl Tool for CalculateTool {
    fn name(&self) -> &str {
        "calculate"
    }

    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            tool_type: "function".to_string(),
            function: FunctionDefinition {
                name: "calculate".to_string(),
                description: "Evaluate a mathematical expression or run a short Python snippet for calculations. Use this for arithmetic, unit conversions, statistics, date math, or any computation. The expression runs in a Python environment with math, decimal, fractions, statistics, and datetime available.".to_string(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "expression": {
                            "type": "string",
                            "description": "A Python expression or short script to evaluate. For simple math: '2**10 + 3.14'. For multi-step: use semicolons or newlines. The last expression's value is printed automatically, or use print() for multiple outputs."
                        }
                    },
                    "required": ["expression"]
                }),
            },
        }
    }

    async fn execute(&self, arguments: &str, _ctx: &ToolContext) -> Result<String> {
        let args: CalcArgs =
            serde_json::from_str(arguments).context("Failed to parse calculate arguments")?;

        debug!("Calculate: {}", args.expression);

        // Safe Python wrapper that reads the expression from stdin.
        // This avoids quoting issues when the LLM sends f-strings or nested quotes.
        let python_script = r#"
import sys, math, decimal, fractions, statistics, datetime, itertools, functools, operator
from math import *
from decimal import Decimal
from fractions import Fraction
from datetime import date, datetime, timedelta

_code = sys.stdin.read()
try:
    _result = eval(compile(_code, '<calc>', 'eval'))
    if _result is not None:
        print(_result)
except SyntaxError:
    exec(compile(_code, '<calc>', 'exec'))
"#;

        let mut child = tokio::process::Command::new("python3")
            .arg("-c")
            .arg(python_script)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .env_clear()
            .env("PATH", "/usr/bin:/bin")
            .kill_on_drop(true)
            .spawn()
            .context("Failed to spawn Python")?;

        // Write expression to stdin
        if let Some(mut stdin) = child.stdin.take() {
            stdin.write_all(args.expression.as_bytes()).await.ok();
            // stdin is dropped here, closing the pipe
        }

        let output = child.wait_with_output();

        let result = tokio::time::timeout(
            std::time::Duration::from_secs(self.timeout_secs),
            output,
        )
        .await
        .map_err(|_| anyhow::anyhow!("Calculation timed out after {}s", self.timeout_secs))?
        .context("Failed to run Python")?;

        let stdout = String::from_utf8_lossy(&result.stdout).trim().to_string();
        let stderr = String::from_utf8_lossy(&result.stderr).trim().to_string();

        if !result.status.success() {
            if !stderr.is_empty() {
                // Extract just the last line of the traceback (the actual error)
                let error_line = stderr.lines().last().unwrap_or(&stderr);
                return Ok(format!("Error: {error_line}"));
            }
            return Ok("Calculation failed with no output.".to_string());
        }

        if stdout.is_empty() {
            Ok("(no output)".to_string())
        } else if stdout.len() > 4000 {
            let truncated: String = stdout.chars().take(4000).collect();
            Ok(format!("{truncated}...\n[truncated]"))
        } else {
            Ok(stdout)
        }
    }
}
