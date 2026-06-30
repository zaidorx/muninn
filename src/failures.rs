//! Failure analysis — the "what keeps going wrong" review (`!failures`).
//!
//! The skill loop (`memory/skill_extraction.rs`) captures what WORKED; this is
//! its mirror. Muninn records a `RunOutcomeRow` per sub-agent run (see
//! `memory/store.rs` + the v30 `run_outcomes` table), and this module reads them
//! to surface failure patterns — outcome distribution, round-limit / tool-failure
//! rates, the tools most present in unhealthy runs, and plain-language
//! observations — so Muninn (and Oz) can learn from failures, not just successes.
//! Pure over the rows, so it unit-tests without a database.

use crate::memory::store::RunOutcomeRow;
use std::collections::BTreeMap;

/// A clean, fully-successful run.
fn is_clean(outcome: &str) -> bool {
    outcome == "ok"
}

#[derive(Debug, Default)]
pub struct FailureAnalysis {
    pub total: usize,
    pub outcomes: BTreeMap<String, usize>,
    pub clean_rate: f64,
    /// Runs that hit the per-run round cap (a likely loop / over-exploration).
    pub round_limit: usize,
    /// Runs that returned an empty reply.
    pub empty: usize,
    /// Runs that errored out.
    pub error: usize,
    /// Runs where at least one tool call failed (even if it still completed).
    pub tool_failure_runs: usize,
    /// Runs where the loop guard had to nudge the model back on course.
    pub guard_nudge_runs: usize,
    /// Runs the user corrected afterward (looked done, but weren't).
    pub corrected: usize,
    pub avg_steps_clean: f64,
    pub avg_steps_unhealthy: f64,
    /// Tools most present in runs that did NOT finish clean.
    pub tools_in_unhealthy: Vec<(String, usize)>,
    pub observations: Vec<String>,
}

pub fn analyze(rows: &[RunOutcomeRow]) -> FailureAnalysis {
    let mut a = FailureAnalysis {
        total: rows.len(),
        ..Default::default()
    };
    if rows.is_empty() {
        a.observations.push("No runs recorded yet — nothing to analyze.".into());
        return a;
    }

    let mut clean_steps = (0i64, 0usize);
    let mut unhealthy_steps = (0i64, 0usize);
    let mut tool_tally: BTreeMap<String, usize> = BTreeMap::new();
    let mut clean = 0usize;

    for r in rows {
        *a.outcomes.entry(r.outcome.clone()).or_default() += 1;
        match r.outcome.as_str() {
            "round-limit" => a.round_limit += 1,
            "empty" => a.empty += 1,
            "error" => a.error += 1,
            _ => {}
        }
        if r.had_tool_failure {
            a.tool_failure_runs += 1;
        }
        if r.guard_nudges > 0 {
            a.guard_nudge_runs += 1;
        }
        if r.corrected {
            a.corrected += 1;
        }
        // A run is only healthy if it finished clean AND the user didn't correct
        // it afterward — a corrected "ok" run is a quiet failure.
        if is_clean(&r.outcome) && !r.corrected {
            clean += 1;
            clean_steps.0 += r.steps;
            clean_steps.1 += 1;
        } else {
            unhealthy_steps.0 += r.steps;
            unhealthy_steps.1 += 1;
            for t in &r.tools {
                *tool_tally.entry(t.clone()).or_default() += 1;
            }
        }
    }

    a.clean_rate = clean as f64 / a.total as f64;
    a.avg_steps_clean = avg(clean_steps);
    a.avg_steps_unhealthy = avg(unhealthy_steps);
    a.tools_in_unhealthy = top_n(tool_tally, 5);

    // Observations — the seeds a self-review pass (or Oz) would act on.
    let pct = |n: usize| n * 100 / a.total;
    if a.round_limit > 0 && pct(a.round_limit) >= 15 {
        a.observations.push(format!(
            "{}/{} runs hit the round cap — the agent is over-exploring or looping; tighten the task or raise the cap deliberately.",
            a.round_limit, a.total
        ));
    }
    if a.tool_failure_runs > 0 && pct(a.tool_failure_runs) >= 25 {
        a.observations.push(format!(
            "{}% of runs had a tool failure — a tool's arguments or guidance may need tightening.",
            pct(a.tool_failure_runs)
        ));
    }
    if a.error + a.empty > 0 {
        a.observations.push(format!(
            "{} run(s) errored and {} returned nothing — check those tasks for a dead-ended tool or model.",
            a.error, a.empty
        ));
    }
    if a.corrected > 0 {
        a.observations.push(format!(
            "{} run(s) were corrected by the user afterward — they looked done but weren't; review those tasks.",
            a.corrected
        ));
    }
    if let Some((tool, count)) = a.tools_in_unhealthy.first() {
        if *count >= 3 && *count * 2 >= unhealthy_steps.1 {
            a.observations.push(format!(
                "`{tool}` shows up in {count} of the unhealthy runs — it's the most common companion to things going wrong.",
            ));
        }
    }
    if a.observations.is_empty() {
        a.observations.push("No strong failure pattern stands out.".into());
    }
    a
}

fn avg((sum, count): (i64, usize)) -> f64 {
    if count == 0 {
        0.0
    } else {
        sum as f64 / count as f64
    }
}

fn top_n(map: BTreeMap<String, usize>, n: usize) -> Vec<(String, usize)> {
    let mut v: Vec<(String, usize)> = map.into_iter().collect();
    v.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    v.truncate(n);
    v
}

impl FailureAnalysis {
    /// A concise report for the `!failures` command (Matrix message).
    pub fn render(&self) -> String {
        if self.total == 0 {
            return "No sub-agent runs recorded yet.".into();
        }
        let mut s = format!("**Run analysis — {} run(s)**\n\nOutcomes:\n", self.total);
        for (k, v) in &self.outcomes {
            s.push_str(&format!("  • {k}: {v} ({}%)\n", v * 100 / self.total));
        }
        s.push_str(&format!("\nClean-success rate: {:.0}%\n", self.clean_rate * 100.0));
        s.push_str(&format!(
            "Tool-failure runs: {} · guard nudges: {} · round-limit: {} · user-corrected: {}\n",
            self.tool_failure_runs, self.guard_nudge_runs, self.round_limit, self.corrected
        ));
        s.push_str(&format!(
            "Avg steps — clean: {:.0}, unhealthy: {:.0}\n",
            self.avg_steps_clean, self.avg_steps_unhealthy
        ));
        if !self.tools_in_unhealthy.is_empty() {
            s.push_str("\nTools most present in unhealthy runs:\n");
            for (t, c) in &self.tools_in_unhealthy {
                s.push_str(&format!("  • {t}: {c}\n"));
            }
        }
        s.push_str("\nObservations:\n");
        for o in &self.observations {
            s.push_str(&format!("  • {o}\n"));
        }
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(outcome: &str, steps: i64, tool_fail: bool, nudges: i64, tools: &[&str]) -> RunOutcomeRow {
        RunOutcomeRow {
            created_at: "2026-06-19T00:00:00Z".into(),
            channel_id: Some("c".into()),
            user_id: Some("alex".into()),
            task: Some("t".into()),
            outcome: outcome.into(),
            steps,
            guard_nudges: nudges,
            had_tool_failure: tool_fail,
            hit_round_limit: outcome == "round-limit",
            corrected: false,
            tools: tools.iter().map(|t| t.to_string()).collect(),
        }
    }

    #[test]
    fn corrected_ok_run_is_not_clean_and_is_flagged() {
        let mut r = row("ok", 5, false, 0, &["home_action"]);
        r.corrected = true;
        let a = analyze(&[r, row("ok", 4, false, 0, &["weather"])]);
        assert_eq!(a.corrected, 1);
        // The corrected "ok" run is excluded from clean → 1/2 clean.
        assert!((a.clean_rate - 0.5).abs() < 1e-9);
        assert!(a.observations.iter().any(|o| o.contains("corrected by the user")));
    }

    #[test]
    fn empty_is_graceful() {
        let a = analyze(&[]);
        assert_eq!(a.total, 0);
        assert!(a.render().contains("No sub-agent runs recorded"));
    }

    #[test]
    fn computes_rates_and_flags_patterns() {
        let rows = vec![
            row("ok", 4, false, 0, &["home_query"]),
            row("ok", 6, false, 0, &["weather"]),
            row("round-limit", 25, true, 2, &["shell"]),
            row("error", 10, true, 0, &["shell", "web_search"]),
        ];
        let a = analyze(&rows);
        assert_eq!(a.total, 4);
        assert_eq!(*a.outcomes.get("ok").unwrap(), 2);
        assert!((a.clean_rate - 0.5).abs() < 1e-9);
        assert_eq!(a.round_limit, 1);
        assert_eq!(a.error, 1);
        assert_eq!(a.tool_failure_runs, 2);
        // shell appears in both unhealthy runs → top.
        assert_eq!(a.tools_in_unhealthy[0].0, "shell");
        assert_eq!(a.tools_in_unhealthy[0].1, 2);
        let obs = a.observations.join("\n");
        assert!(obs.contains("round cap"));
        assert!(obs.contains("errored"));
    }

    #[test]
    fn all_clean_says_no_pattern() {
        let rows = vec![row("ok", 3, false, 0, &["weather"]), row("ok", 4, false, 0, &["home_query"])];
        let a = analyze(&rows);
        assert_eq!(a.clean_rate, 1.0);
        assert!(a.observations.iter().any(|o| o.contains("No strong failure pattern")));
    }
}
