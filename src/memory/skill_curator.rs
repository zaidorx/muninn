//! Skill curator — periodic janitor for the procedural-memory `skills` table.
//!
//! Hermes-inspired: their curator moves skills through active → stale → archive.
//! Muninn collapses to two states (`archived_at IS NULL` vs not) and uses time
//! plus success-rate signals to decide when to flip. Three reasons to archive:
//!
//! 1. **Unused since creation** — `created_at` older than `archive_unused_after_days`
//!    AND `use_count = 0`. The skill never proved itself; it's just noise in vector
//!    search.
//! 2. **Low success rate** — used at least `min_uses_for_quality_check` times but
//!    `success_count / use_count < min_success_rate`. The agent keeps reaching
//!    for it and it keeps not working; stop surfacing.
//! 3. **Idle for too long** — `last_used_at` older than `archive_idle_after_days`.
//!    Even if it once worked, the household has clearly moved on.
//!
//! Runs from the maintenance worker cycle (default every 30 min). All decisions
//! are logged at info level so the owner can see what got pruned.

use anyhow::Result;
use chrono::{Duration as ChronoDuration, Utc};
use tracing::{info, warn};

use super::store::MemoryStore;

/// Configuration for the skill curator. Held alongside `MaintenanceConfig`.
#[derive(Clone, Debug)]
pub struct CuratorConfig {
    /// Master switch. Curator only runs when true.
    pub enabled: bool,
    /// Skills created longer ago than this and never used (`use_count = 0`)
    /// get archived. Default: 30 days.
    pub archive_unused_after_days: i64,
    /// Skills whose `last_used_at` is older than this get archived even if they
    /// have a use history. Default: 90 days.
    pub archive_idle_after_days: i64,
    /// Minimum uses before the success-rate check kicks in. Default: 5.
    pub min_uses_for_quality_check: i64,
    /// Skills with success_count/use_count < this (after min_uses) get archived.
    /// Default: 0.3 (i.e. fewer than 3 successes in 10 uses).
    pub min_success_rate: f64,
}

impl Default for CuratorConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            archive_unused_after_days: 30,
            archive_idle_after_days: 90,
            min_uses_for_quality_check: 5,
            min_success_rate: 0.3,
        }
    }
}

/// One curator pass. Returns counts per archive reason for logging/tests.
#[derive(Debug, Default, Clone)]
pub struct CurationReport {
    pub archived_unused: usize,
    pub archived_low_success: usize,
    pub archived_idle: usize,
}

impl CurationReport {
    pub fn total(&self) -> usize {
        self.archived_unused + self.archived_low_success + self.archived_idle
    }
}

/// Run one curation pass. Idempotent — safe to call repeatedly.
pub async fn run_curation(store: &MemoryStore, cfg: &CuratorConfig) -> Result<CurationReport> {
    if !cfg.enabled {
        return Ok(CurationReport::default());
    }

    let now = Utc::now();
    let mut report = CurationReport::default();

    // 1. Unused-since-creation
    let unused_cutoff = (now - ChronoDuration::days(cfg.archive_unused_after_days))
        .format("%Y-%m-%dT%H:%M:%fZ")
        .to_string();
    let unused = store.skills_unused_since(&unused_cutoff).await?;
    if !unused.is_empty() {
        let ids: Vec<i64> = unused.iter().map(|(id, _, _, _)| *id).collect();
        report.archived_unused = store.archive_skills_batch(&ids).await?;
        for (id, name, created_at, _) in &unused {
            info!(
                "Curator archived unused skill #{id} '{name}' (created {created_at}, never used)"
            );
        }
    }

    // 2. Low success rate (uses >= min_uses but ratio below threshold)
    let low = store
        .skills_low_success(cfg.min_uses_for_quality_check, cfg.min_success_rate)
        .await?;
    if !low.is_empty() {
        let ids: Vec<i64> = low.iter().map(|(id, _, _, _)| *id).collect();
        report.archived_low_success = store.archive_skills_batch(&ids).await?;
        for (id, name, success, uses) in &low {
            let rate = (*success as f64) / (*uses as f64).max(1.0);
            info!(
                "Curator archived low-success skill #{id} '{name}' \
                 ({success}/{uses} = {:.0}%)",
                rate * 100.0
            );
        }
    }

    // 3. Idle-since-last-use (only matters for skills that *have* been used —
    // unused-since-creation already caught the rest).
    let idle_cutoff = (now - ChronoDuration::days(cfg.archive_idle_after_days))
        .format("%Y-%m-%dT%H:%M:%fZ")
        .to_string();
    // We piggyback on skills_unused_since with a different predicate by hand-
    // querying. (Kept inline rather than adding another store helper —
    // last_used_at is nullable so the predicate is a one-liner.)
    let idle = store.list_active_skills(500).await?;
    let to_archive: Vec<i64> = idle
        .iter()
        .filter(|s| match &s.last_used_at {
            Some(ts) => ts.as_str() < idle_cutoff.as_str(),
            None => false, // unused-since-creation handles these
        })
        .map(|s| s.id)
        .collect();
    if !to_archive.is_empty() {
        report.archived_idle = store.archive_skills_batch(&to_archive).await?;
        info!(
            "Curator archived {} idle skill(s) (last_used_at < {})",
            report.archived_idle, idle_cutoff
        );
    }

    if report.total() > 0 {
        info!(
            "Skill curator pass: {} unused + {} low-success + {} idle = {} archived",
            report.archived_unused,
            report.archived_low_success,
            report.archived_idle,
            report.total()
        );
    }

    Ok(report)
}

/// Run curation and warn (not error) on failure. Maintenance worker entrypoint.
pub(crate) async fn curate_or_warn(store: &MemoryStore, cfg: &CuratorConfig) {
    if let Err(e) = run_curation(store, cfg).await {
        warn!("Skill curation failed: {e:?}");
    }
}
