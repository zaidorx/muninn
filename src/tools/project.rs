use std::path::PathBuf;

use anyhow::Result;
use async_trait::async_trait;
use serde::Deserialize;
use serde_json::json;

use super::sandbox;
use super::{FunctionDefinition, Tool, ToolDefinition};

#[derive(Deserialize)]
struct Args {
    name: String,
    #[serde(default = "default_language")]
    language: String,
}

fn default_language() -> String {
    "basic".to_string()
}

pub struct ProjectTool {
    sandbox_root: PathBuf,
}

impl ProjectTool {
    pub fn new(sandbox_root: PathBuf) -> Self {
        Self { sandbox_root }
    }
}

#[async_trait]
impl Tool for ProjectTool {
    fn name(&self) -> &str {
        "project"
    }

    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            tool_type: "function".to_string(),
            function: FunctionDefinition {
                name: "project".to_string(),
                description: "Create a new project scaffold in the sandbox with standard directory structure and boilerplate files. Supported languages: basic, python, rust, node, web.".to_string(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "name": {
                            "type": "string",
                            "description": "Project name (becomes the directory name)"
                        },
                        "language": {
                            "type": "string",
                            "description": "Project type: 'basic' (empty dirs), 'python' (pyproject.toml, src/, tests/), 'rust' (Cargo.toml, src/), 'node' (package.json, src/), 'web' (HTML/CSS/JS)",
                            "enum": ["basic", "python", "rust", "node", "web"]
                        }
                    },
                    "required": ["name"]
                }),
            },
        }
    }

    async fn execute(&self, arguments: &str, _ctx: &super::ToolContext) -> Result<String> {
        let args: Args = serde_json::from_str(arguments)?;
        let project_dir = sandbox::resolve_path(&self.sandbox_root, &args.name)?;

        if project_dir.exists() {
            return Ok(format!("Project '{}' already exists", args.name));
        }

        std::fs::create_dir_all(&project_dir)?;

        match args.language.as_str() {
            "python" => scaffold_python(&project_dir, &args.name)?,
            "rust" => scaffold_rust(&project_dir, &args.name)?,
            "node" => scaffold_node(&project_dir, &args.name)?,
            "web" => scaffold_web(&project_dir, &args.name)?,
            _ => scaffold_basic(&project_dir)?,
        }

        Ok(format!(
            "Created '{}' project '{}'.\nUse file_write to add code, file_list to see structure, code_run to execute.",
            args.language, args.name
        ))
    }
}

fn scaffold_basic(dir: &std::path::Path) -> Result<()> {
    std::fs::create_dir_all(dir.join("src"))?;
    std::fs::write(dir.join("README.md"), "# Project\n")?;
    Ok(())
}

fn scaffold_python(dir: &std::path::Path, name: &str) -> Result<()> {
    std::fs::create_dir_all(dir.join("src"))?;
    std::fs::create_dir_all(dir.join("tests"))?;

    std::fs::write(
        dir.join("pyproject.toml"),
        format!(
            r#"[project]
name = "{name}"
version = "0.1.0"
requires-python = ">=3.10"

[build-system]
requires = ["setuptools"]
build-backend = "setuptools.backends._legacy:_Backend"
"#
        ),
    )?;

    std::fs::write(dir.join("src/__init__.py"), "")?;
    std::fs::write(
        dir.join("src/main.py"),
        "def main():\n    print(\"Hello from {name}!\")\n\nif __name__ == \"__main__\":\n    main()\n",
    )?;
    std::fs::write(dir.join("tests/__init__.py"), "")?;
    std::fs::write(dir.join("README.md"), format!("# {name}\n"))?;

    Ok(())
}

fn scaffold_rust(dir: &std::path::Path, name: &str) -> Result<()> {
    std::fs::create_dir_all(dir.join("src"))?;

    std::fs::write(
        dir.join("Cargo.toml"),
        format!(
            r#"[package]
name = "{name}"
version = "0.1.0"
edition = "2021"
"#
        ),
    )?;

    std::fs::write(
        dir.join("src/main.rs"),
        "fn main() {\n    println!(\"Hello from {name}!\");\n}\n",
    )?;
    std::fs::write(dir.join("README.md"), format!("# {name}\n"))?;

    Ok(())
}

fn scaffold_node(dir: &std::path::Path, name: &str) -> Result<()> {
    std::fs::create_dir_all(dir.join("src"))?;

    std::fs::write(
        dir.join("package.json"),
        format!(
            r#"{{
  "name": "{name}",
  "version": "0.1.0",
  "main": "src/index.js",
  "scripts": {{
    "start": "node src/index.js"
  }}
}}
"#
        ),
    )?;

    std::fs::write(
        dir.join("src/index.js"),
        "console.log(\"Hello from {name}!\");\n",
    )?;
    std::fs::write(dir.join("README.md"), format!("# {name}\n"))?;

    Ok(())
}

fn scaffold_web(dir: &std::path::Path, name: &str) -> Result<()> {
    std::fs::write(
        dir.join("index.html"),
        format!(
            r#"<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{name}</title>
    <link rel="stylesheet" href="style.css">
</head>
<body>
    <h1>{name}</h1>
    <script src="script.js"></script>
</body>
</html>
"#
        ),
    )?;

    std::fs::write(
        dir.join("style.css"),
        "body {\n    font-family: sans-serif;\n    max-width: 800px;\n    margin: 0 auto;\n    padding: 2rem;\n}\n",
    )?;

    std::fs::write(
        dir.join("script.js"),
        "console.log(\"Hello from {name}!\");\n",
    )?;
    std::fs::write(dir.join("README.md"), format!("# {name}\n"))?;

    Ok(())
}
