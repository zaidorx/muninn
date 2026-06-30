//! Tool-call loop detector for the main bot.
//!
//! Operates on a sliding window of (tool_name, args_hash, result_hash) traces
//! and detects three runaway patterns. Fires a verdict the caller uses to
//! short-circuit the tool loop and force a final text reply.
//!
//! Inspired by zeroclaw's loop_detector.rs. Muninn's main bot only exposes the
//! `agent` tool to the LLM, so the most useful pattern here is `NoProgress`:
//! when the sub-agent keeps returning structurally identical answers (e.g. the
//! same "blocked: same-tool repeat" message), each new `agent` call is wasted.

use std::collections::VecDeque;
use std::hash::{Hash, Hasher};

const WINDOW_SIZE: usize = 10;
const EXACT_REPEAT_THRESHOLD: usize = 3;
const NO_PROGRESS_THRESHOLD: usize = 3;
const PING_PONG_LOOKBACK: usize = 4;

#[derive(Debug, Clone, PartialEq, Eq)]
struct CallTrace {
    tool: String,
    args_hash: u64,
    result_hash: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoopVerdict {
    Ok,
    ExactRepeat,
    PingPong,
    NoProgress,
}

impl LoopVerdict {
    pub fn is_block(self) -> bool {
        !matches!(self, LoopVerdict::Ok)
    }

    pub fn label(self) -> &'static str {
        match self {
            LoopVerdict::Ok => "ok",
            LoopVerdict::ExactRepeat => "exact-repeat",
            LoopVerdict::PingPong => "ping-pong",
            LoopVerdict::NoProgress => "no-progress",
        }
    }
}

pub struct LoopDetector {
    window: VecDeque<CallTrace>,
}

impl LoopDetector {
    pub fn new() -> Self {
        Self {
            window: VecDeque::with_capacity(WINDOW_SIZE),
        }
    }

    /// Observe a tool call + its result. Returns the verdict computed AFTER
    /// adding this trace to the window. Caller short-circuits when non-Ok.
    pub fn observe(&mut self, tool: &str, args: &str, result: &str) -> LoopVerdict {
        let trace = CallTrace {
            tool: tool.to_string(),
            args_hash: hash_str(args),
            result_hash: hash_str(result),
        };
        if self.window.len() >= WINDOW_SIZE {
            self.window.pop_front();
        }
        self.window.push_back(trace);

        if self.exact_repeat() {
            return LoopVerdict::ExactRepeat;
        }
        if self.ping_pong() {
            return LoopVerdict::PingPong;
        }
        if self.no_progress() {
            return LoopVerdict::NoProgress;
        }
        LoopVerdict::Ok
    }

    fn exact_repeat(&self) -> bool {
        let last = match self.window.back() {
            Some(t) => t,
            None => return false,
        };
        self.window
            .iter()
            .filter(|t| t.tool == last.tool && t.args_hash == last.args_hash)
            .count()
            >= EXACT_REPEAT_THRESHOLD
    }

    fn ping_pong(&self) -> bool {
        if self.window.len() < PING_PONG_LOOKBACK {
            return false;
        }
        let n = self.window.len();
        let last: Vec<&CallTrace> = self.window.range(n - PING_PONG_LOOKBACK..).collect();
        let k = |t: &&CallTrace| (t.tool.clone(), t.args_hash);
        if k(&last[0]) == k(&last[1]) {
            return false;
        }
        k(&last[0]) == k(&last[2]) && k(&last[1]) == k(&last[3])
    }

    fn no_progress(&self) -> bool {
        let last = match self.window.back() {
            Some(t) => t,
            None => return false,
        };
        self.window
            .iter()
            .filter(|t| t.tool == last.tool && t.result_hash == last.result_hash)
            .count()
            >= NO_PROGRESS_THRESHOLD
    }
}

fn hash_str(s: &str) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    s.hash(&mut h);
    h.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ok_when_varied() {
        let mut d = LoopDetector::new();
        assert_eq!(d.observe("a", "x", "r1"), LoopVerdict::Ok);
        assert_eq!(d.observe("b", "y", "r2"), LoopVerdict::Ok);
        assert_eq!(d.observe("c", "z", "r3"), LoopVerdict::Ok);
    }

    #[test]
    fn exact_repeat_fires_on_third() {
        let mut d = LoopDetector::new();
        assert_eq!(d.observe("home", "is on?", "yes"), LoopVerdict::Ok);
        assert_eq!(d.observe("home", "is on?", "yes"), LoopVerdict::Ok);
        assert_eq!(d.observe("home", "is on?", "yes"), LoopVerdict::ExactRepeat);
    }

    #[test]
    fn no_progress_fires_when_results_identical() {
        // Different args, same result: the meta-loop case where main bot keeps
        // calling `agent` with paraphrased tasks but each returns the same
        // "blocked: same-tool repeat" string.
        let mut d = LoopDetector::new();
        assert_eq!(d.observe("agent", "v1", "blocked"), LoopVerdict::Ok);
        assert_eq!(d.observe("agent", "v2", "blocked"), LoopVerdict::Ok);
        assert_eq!(d.observe("agent", "v3", "blocked"), LoopVerdict::NoProgress);
    }

    #[test]
    fn ping_pong_fires_on_alternating_pair() {
        let mut d = LoopDetector::new();
        assert_eq!(d.observe("a", "1", "ra1"), LoopVerdict::Ok);
        assert_eq!(d.observe("b", "1", "rb1"), LoopVerdict::Ok);
        assert_eq!(d.observe("a", "1", "ra2"), LoopVerdict::Ok);
        assert_eq!(d.observe("b", "1", "rb2"), LoopVerdict::PingPong);
    }

    #[test]
    fn window_evicts_old_entries() {
        let mut d = LoopDetector::new();
        // Fill window with 10 unique entries
        for i in 0..10 {
            d.observe("t", &format!("a{i}"), &format!("r{i}"));
        }
        assert_eq!(d.window.len(), WINDOW_SIZE);
        // Adding a new one keeps len at WINDOW_SIZE
        d.observe("t", "a99", "r99");
        assert_eq!(d.window.len(), WINDOW_SIZE);
    }
}
