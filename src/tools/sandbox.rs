use std::path::{Path, PathBuf};

use anyhow::{bail, Result};

const DEFAULT_SANDBOX: &str = "/tmp/muninn/sandbox";

/// Resolve a user-provided path within the sandbox, preventing escapes.
/// Returns the absolute path guaranteed to be inside `sandbox_root`.
pub fn resolve_path(sandbox_root: &Path, user_path: &str) -> Result<PathBuf> {
    let joined = sandbox_root.join(user_path);

    // Create parent dirs so canonicalize works on new paths
    if let Some(parent) = joined.parent() {
        std::fs::create_dir_all(parent).ok();
    }

    // For new files that don't exist yet, canonicalize the parent and append the filename
    let resolved = if joined.exists() {
        joined.canonicalize()?
    } else {
        let parent = joined
            .parent()
            .map(|p| p.canonicalize())
            .transpose()?
            .unwrap_or_else(|| sandbox_root.to_path_buf());
        let filename = joined
            .file_name()
            .unwrap_or_default();
        parent.join(filename)
    };

    let canon_root = if sandbox_root.exists() {
        sandbox_root.canonicalize()?
    } else {
        std::fs::create_dir_all(sandbox_root)?;
        sandbox_root.canonicalize()?
    };

    if !resolved.starts_with(&canon_root) {
        bail!(
            "Path escapes sandbox: '{}' resolves outside '{}'",
            user_path,
            canon_root.display()
        );
    }

    Ok(resolved)
}

/// Get the sandbox root path from config or use the default.
pub fn root(configured: Option<&str>) -> PathBuf {
    let path = PathBuf::from(configured.unwrap_or(DEFAULT_SANDBOX));
    std::fs::create_dir_all(&path).ok();
    path
}
