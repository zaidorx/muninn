use std::fmt::Write;
use std::path::PathBuf;

use anyhow::Result;
use async_trait::async_trait;
use serde::Deserialize;
use serde_json::json;

use super::sandbox;
use super::{FunctionDefinition, Tool, ToolDefinition};

const MAX_DEPTH: usize = 4;

#[derive(Deserialize)]
struct Args {
    #[serde(default)]
    path: String,
}

pub struct FileListTool {
    sandbox_root: PathBuf,
}

impl FileListTool {
    pub fn new(sandbox_root: PathBuf) -> Self {
        Self { sandbox_root }
    }
}

#[async_trait]
impl Tool for FileListTool {
    fn name(&self) -> &str {
        "file_list"
    }

    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            tool_type: "function".to_string(),
            function: FunctionDefinition {
                name: "file_list".to_string(),
                description: "List files and directories in the sandbox. Returns a tree view. Use empty path or '.' to list the sandbox root.".to_string(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "Directory path relative to sandbox (e.g. 'my-project/src'). Empty or '.' for sandbox root."
                        }
                    }
                }),
            },
        }
    }

    async fn execute(&self, arguments: &str, _ctx: &super::ToolContext) -> Result<String> {
        let args: Args = serde_json::from_str(arguments)?;
        let path = if args.path.is_empty() || args.path == "." {
            self.sandbox_root.clone()
        } else {
            sandbox::resolve_path(&self.sandbox_root, &args.path)?
        };

        if !path.is_dir() {
            return Ok(format!("Error: '{}' is not a directory", args.path));
        }

        let mut out = String::new();
        build_tree(&path, "", 0, &mut out)?;

        if out.is_empty() {
            Ok("(empty directory)".to_string())
        } else {
            Ok(out)
        }
    }
}

fn build_tree(dir: &std::path::Path, prefix: &str, depth: usize, out: &mut String) -> Result<()> {
    if depth > MAX_DEPTH {
        let _ = writeln!(out, "{prefix}  ...");
        return Ok(());
    }

    let mut entries: Vec<_> = std::fs::read_dir(dir)?
        .filter_map(|e| e.ok())
        .collect();
    entries.sort_by_key(|e| e.file_name());

    let total = entries.len();
    for (i, entry) in entries.iter().enumerate() {
        let is_last = i + 1 == total;
        let connector = if is_last { "└── " } else { "├── " };
        let child_prefix = if is_last {
            format!("{prefix}    ")
        } else {
            format!("{prefix}│   ")
        };

        let name = entry.file_name();
        let name = name.to_string_lossy();
        let meta = entry.metadata()?;

        if meta.is_dir() {
            let _ = writeln!(out, "{prefix}{connector}{name}/");
            build_tree(&entry.path(), &child_prefix, depth + 1, out)?;
        } else {
            let size = meta.len();
            let size_str = if size >= 1_048_576 {
                format!("{:.1}M", size as f64 / 1_048_576.0)
            } else if size >= 1024 {
                format!("{:.1}K", size as f64 / 1024.0)
            } else {
                format!("{size}B")
            };
            let _ = writeln!(out, "{prefix}{connector}{name} ({size_str})");
        }
    }

    Ok(())
}
