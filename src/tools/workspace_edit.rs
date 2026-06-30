//! `workspace_edit` tool — operational self-healing + durable edits to Muninn's
//! own workspace files.
//!
//! Muninn's persona/operational files live in the workspace dir (IDENTITY.md,
//! RULES.md, HEARTBEAT.md, TOOLS.md, …). The sandboxed `file_write` tool can't
//! reach them by design, so before this tool existed Muninn could *know* a fact
//! in its config was stale (e.g. an LLM server's IP) but had no way to fix it.
//! This tool closes that loop, with guard rails:
//!
//! - **Admin-only** (gated centrally in `tools::agent::role_allows`).
//! - Confined to the workspace dir — no path traversal, top-level `.md` files
//!   only.
//! - **SAFETY.md is hard-protected**: write/replace are refused outright, so the
//!   agent can never be talked (or prompt-injected) into weakening its own
//!   guard rails. Only the owner edits SAFETY.md, by hand.
//! - Every write makes a timestamped `<file>.bak-<ISO8601>Z` backup first.
//! - The change is announced via the progress callback (fix-and-notify).
//!
//! Note on when edits take effect: `HEARTBEAT.md` is hot-reloaded every heartbeat
//! tick, so operational fixes apply on the next cycle with no restart. The
//! files composed into the base system prompt (IDENTITY/SOUL/RULES/HARNESS/
//! USER/TOOLS.md) are read once at startup, so durable edits to them only take
//! effect after a restart — for live identity changes use the `identity` tool's
//! persona overlay instead.

use std::path::PathBuf;

use anyhow::{bail, Context, Result};
use async_trait::async_trait;
use chrono::Utc;
use serde::Deserialize;
use serde_json::json;
use tracing::info;

use super::{FunctionDefinition, Tool, ToolContext, ToolDefinition};

/// Files this tool will never write to. The agent's safety rules live here and
/// are loaded verbatim into the system prompt; letting the model rewrite them
/// would defeat the whole safety model. Compared case-insensitively.
const PROTECTED_FILES: &[&str] = &["SAFETY.md"];

/// Cap on returned file content so a `read` can't blow up the tool result.
const READ_CAP: usize = 20_000;

#[derive(Deserialize)]
struct Args {
    /// "read" | "replace" | "write"
    action: String,
    /// Workspace file name, e.g. "HEARTBEAT.md". No path separators.
    file: String,
    /// For `replace`: the exact substring to find.
    #[serde(default)]
    old: Option<String>,
    /// For `replace`: the replacement substring.
    #[serde(default)]
    new: Option<String>,
    /// For `write`: the full new file content.
    #[serde(default)]
    content: Option<String>,
}

pub struct WorkspaceEditTool {
    workspace_root: PathBuf,
}

impl WorkspaceEditTool {
    pub fn new(workspace_root: PathBuf) -> Self {
        Self { workspace_root }
    }

    /// Validate the requested file name and resolve it inside the workspace.
    /// Rejects path traversal, subdirectories, and non-`.md` files.
    fn resolve(&self, file: &str) -> Result<PathBuf> {
        let name = file.trim();
        if name.is_empty() {
            bail!("`file` is required");
        }
        if name.contains('/') || name.contains('\\') || name.contains("..") {
            bail!("`file` must be a bare workspace file name (no paths), e.g. \"HEARTBEAT.md\"");
        }
        if !name.to_lowercase().ends_with(".md") {
            bail!("`file` must be a workspace markdown (.md) file");
        }
        Ok(self.workspace_root.join(name))
    }

    fn is_protected(file: &str) -> bool {
        let name = file.trim().to_lowercase();
        PROTECTED_FILES.iter().any(|p| p.to_lowercase() == name)
    }

    /// Back up an existing file to `<file>.bak-<ISO8601>Z`. No-op if the target
    /// doesn't exist yet (a fresh write). Returns the backup file name, if made.
    fn backup(path: &std::path::Path) -> Result<Option<String>> {
        if !path.exists() {
            return Ok(None);
        }
        let stamp = Utc::now().format("%Y%m%dT%H%M%SZ");
        let bak_name = format!(
            "{}.bak-{stamp}",
            path.file_name().and_then(|s| s.to_str()).unwrap_or("file")
        );
        let bak_path = path.with_file_name(&bak_name);
        std::fs::copy(path, &bak_path)
            .with_context(|| format!("failed to back up {}", path.display()))?;
        Ok(Some(bak_name))
    }

    async fn notify(ctx: &ToolContext, msg: &str) {
        if let Some(cb) = &ctx.on_progress {
            let mut cb = cb.lock().await;
            cb(format!("🔧 {msg}")).await;
        }
    }
}

#[async_trait]
impl Tool for WorkspaceEditTool {
    fn name(&self) -> &str {
        "workspace_edit"
    }

    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            tool_type: "function".to_string(),
            function: FunctionDefinition {
                name: "workspace_edit".to_string(),
                description: "Read or edit your OWN workspace files — your operational config and persona files (HEARTBEAT.md, IDENTITY.md, RULES.md, TOOLS.md, HARNESS.md, USER.md, SOUL.md). \
Use this to self-heal stale operational facts you are confident about (e.g. a server IP that has changed) and to maintain your own checklists. \
Actions: `read` (inspect a file), `replace` (surgically swap an exact substring — preferred for small fixes; pass `old` and `new`), `write` (overwrite the whole file with `content`). \
Every write is backed up first and announced. SAFETY.md cannot be edited. \
HEARTBEAT.md changes take effect on the next heartbeat; edits to system-prompt files (IDENTITY/RULES/etc.) take effect after a restart — for a live persona change use the `identity` tool instead. Admin-only."
                    .to_string(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": ["read", "replace", "write"],
                            "description": "read = return file contents; replace = swap an exact substring; write = overwrite whole file"
                        },
                        "file": {
                            "type": "string",
                            "description": "Workspace file name, e.g. \"HEARTBEAT.md\". Bare name, no paths."
                        },
                        "old": { "type": "string", "description": "For `replace`: exact substring to find (all occurrences are replaced)." },
                        "new": { "type": "string", "description": "For `replace`: replacement substring." },
                        "content": { "type": "string", "description": "For `write`: the full new file content." }
                    },
                    "required": ["action", "file"]
                }),
            },
        }
    }

    async fn execute(&self, arguments: &str, ctx: &ToolContext) -> Result<String> {
        let args: Args =
            serde_json::from_str(arguments).context("Failed to parse workspace_edit arguments")?;
        let path = self.resolve(&args.file)?;
        let file_name = args.file.trim();

        match args.action.trim().to_lowercase().as_str() {
            "read" => {
                let content = std::fs::read_to_string(&path)
                    .with_context(|| format!("failed to read {file_name}"))?;
                if content.len() > READ_CAP {
                    let head: String = content.chars().take(READ_CAP).collect();
                    Ok(format!("{head}\n\n…(truncated at {READ_CAP} chars)"))
                } else {
                    Ok(content)
                }
            }
            "replace" => {
                if Self::is_protected(file_name) {
                    bail!("{file_name} is protected and cannot be edited by this tool — only the owner may change it by hand.");
                }
                let old = args.old.as_deref().filter(|s| !s.is_empty())
                    .ok_or_else(|| anyhow::anyhow!("`replace` requires a non-empty `old`"))?;
                let new = args.new.as_deref().unwrap_or("");
                let before = std::fs::read_to_string(&path)
                    .with_context(|| format!("failed to read {file_name}"))?;
                let count = before.matches(old).count();
                if count == 0 {
                    bail!("`old` substring not found in {file_name} — nothing changed. Re-read the file to get the exact text.");
                }
                let after = before.replace(old, new);
                let bak = Self::backup(&path)?;
                std::fs::write(&path, &after)
                    .with_context(|| format!("failed to write {file_name}"))?;
                let bak_note = bak.as_deref().map(|b| format!(" (backup: {b})")).unwrap_or_default();
                info!("workspace_edit: replaced {count} occurrence(s) in {file_name}{bak_note}");
                Self::notify(ctx, &format!("Updated {file_name}: replaced {count} occurrence(s){bak_note}")).await;
                Ok(format!(
                    "Replaced {count} occurrence(s) in {file_name}{bak_note}. \
{}",
                    effect_note(file_name)
                ))
            }
            "write" => {
                if Self::is_protected(file_name) {
                    bail!("{file_name} is protected and cannot be edited by this tool — only the owner may change it by hand.");
                }
                let content = args.content
                    .ok_or_else(|| anyhow::anyhow!("`write` requires `content`"))?;
                let bak = Self::backup(&path)?;
                std::fs::write(&path, content.as_bytes())
                    .with_context(|| format!("failed to write {file_name}"))?;
                let bak_note = bak.as_deref().map(|b| format!(" (backup: {b})")).unwrap_or_default();
                info!("workspace_edit: wrote {} bytes to {file_name}{bak_note}", content.len());
                Self::notify(ctx, &format!("Overwrote {file_name} ({} bytes){bak_note}", content.len())).await;
                Ok(format!(
                    "Wrote {} bytes to {file_name}{bak_note}. {}",
                    content.len(),
                    effect_note(file_name)
                ))
            }
            other => Err(anyhow::anyhow!("Unknown workspace_edit action '{other}' (use read | replace | write)")),
        }
    }
}

/// Tell the agent (and through it the user) when the edit actually takes effect.
fn effect_note(file: &str) -> String {
    if file.eq_ignore_ascii_case("HEARTBEAT.md") {
        "It will take effect on the next heartbeat cycle.".to_string()
    } else {
        "Note: this file is part of the base system prompt, so the change only takes effect after a restart. \
Offer the owner a restart now (the `self_restart` tool) to apply it.".to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tool() -> WorkspaceEditTool {
        WorkspaceEditTool::new(PathBuf::from("/tmp/muninn-ws-test"))
    }

    #[test]
    fn rejects_path_traversal() {
        assert!(tool().resolve("../secrets.md").is_err());
        assert!(tool().resolve("sub/dir.md").is_err());
        assert!(tool().resolve("notes.txt").is_err());
        assert!(tool().resolve("HEARTBEAT.md").is_ok());
    }

    #[test]
    fn safety_is_protected_case_insensitive() {
        assert!(WorkspaceEditTool::is_protected("SAFETY.md"));
        assert!(WorkspaceEditTool::is_protected("safety.md"));
        assert!(!WorkspaceEditTool::is_protected("IDENTITY.md"));
    }

    #[test]
    fn effect_note_distinguishes_heartbeat() {
        assert!(effect_note("HEARTBEAT.md").contains("heartbeat"));
        assert!(effect_note("IDENTITY.md").contains("restart"));
    }
}
