//! Ephemeral session store — RAM-only conversation state for unknown
//! speakers. M3a of project_wake_word_free_voice.
//!
//! Design rules from the project doc:
//! - **Key = device_id** (v0). Stranger walking basement → sunroom gets a
//!   fresh session in sunroom. Voiceprint hash deferred — same-device-within-
//!   TTL = same session, regardless of embedding similarity.
//! - **TTL = 5 min idle**. Bumped on each utterance.
//! - **RAM-only**. NEVER touches data/muninn.db. Lost on Muninn restart
//!   (acceptable — unknowns shouldn't accumulate persistent state).
//! - **Bounded turn buffer** so a chatty unknown doesn't drift into the
//!   model's context window unbounded.
//!
//! Audit logging (the `unknown_encounters` / `auth_events` table) lives in
//! M3c; this module is purely conversational state. The role gate at
//! `tools::agent::role_allows("unknown", …)` already restricts the tool
//! surface for unknown senders — no extra wiring needed here.
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::time::{Duration, Instant};

use tokio::sync::Mutex;
use tokio::task::JoinHandle;
use tracing::{debug, info};

use crate::onboarding::OnboardingState;

/// One conversation turn inside an ephemeral session.
#[derive(Debug, Clone)]
pub struct Turn {
    /// "user" or "assistant".
    pub role: String,
    pub content: String,
}

#[derive(Debug)]
#[allow(dead_code)]  // device_id duplicates the HashMap key for downstream readers; recent_turns kept for tests + future !commands.
pub struct EphemeralSession {
    pub device_id: String,
    pub last_activity: Instant,
    /// Bounded ring buffer; oldest pairs drop when `max_turns` is exceeded.
    pub turns: VecDeque<Turn>,
    /// Onboarding track (M3b). Runs in parallel with the conversation —
    /// the conversation isn't blocked on identification.
    pub onboarding: OnboardingState,
}

impl EphemeralSession {
    fn new(device_id: String) -> Self {
        Self {
            device_id,
            last_activity: Instant::now(),
            turns: VecDeque::new(),
            onboarding: OnboardingState::default(),
        }
    }

    fn touch(&mut self) {
        self.last_activity = Instant::now();
    }
}

pub struct EphemeralSessionStore {
    sessions: Mutex<HashMap<String, Arc<Mutex<EphemeralSession>>>>,
    ttl: Duration,
    max_turns: usize,
}

#[allow(dead_code)]  // recent_turns + len exercised by tests + future debug commands; not all paths use them.
impl EphemeralSessionStore {
    /// `ttl` = idle timeout before purge. `max_turns` = bounded ring buffer
    /// (counts individual turns, not pairs — so 16 = 8 user/assistant pairs).
    pub fn new(ttl: Duration, max_turns: usize) -> Arc<Self> {
        Arc::new(Self {
            sessions: Mutex::new(HashMap::new()),
            ttl,
            max_turns,
        })
    }

    /// Get-or-create the session for a device. Touches `last_activity` so
    /// callers don't need to remember to bump it after a lookup.
    pub async fn get_or_create(&self, device_id: &str) -> Arc<Mutex<EphemeralSession>> {
        let mut map = self.sessions.lock().await;
        let entry = map.entry(device_id.to_string())
            .or_insert_with(|| Arc::new(Mutex::new(EphemeralSession::new(device_id.to_string()))));
        let arc = entry.clone();
        drop(map);
        arc.lock().await.touch();
        arc
    }

    /// Append a turn to the session. Oldest turn drops if over `max_turns`.
    pub async fn append_turn(&self, device_id: &str, role: &str, content: &str) {
        let session_arc = self.get_or_create(device_id).await;
        let mut session = session_arc.lock().await;
        session.touch();
        session.turns.push_back(Turn {
            role: role.to_string(),
            content: content.to_string(),
        });
        while session.turns.len() > self.max_turns {
            session.turns.pop_front();
        }
    }

    /// Snapshot the session's recent turns (clone — caller mutates freely).
    /// Returns empty when no session exists for this device.
    pub async fn recent_turns(&self, device_id: &str) -> Vec<Turn> {
        let map = self.sessions.lock().await;
        let Some(arc) = map.get(device_id).cloned() else {
            return Vec::new();
        };
        drop(map);
        let session = arc.lock().await;
        session.turns.iter().cloned().collect()
    }

    /// Drop sessions whose `last_activity` is older than the TTL. Returns
    /// the number purged. Called by the background purge worker.
    pub async fn purge_expired(&self) -> usize {
        let mut map = self.sessions.lock().await;
        let now = Instant::now();
        let ttl = self.ttl;
        let before = map.len();
        // Two-step to avoid holding the outer lock while we snapshot each
        // session's last_activity (cheap — Instant copy under the inner lock).
        let mut to_remove: Vec<String> = Vec::new();
        for (k, v) in map.iter() {
            if let Ok(s) = v.try_lock() {
                if now.duration_since(s.last_activity) > ttl {
                    to_remove.push(k.clone());
                }
            }
            // If try_lock fails, the session is mid-use — skip this round,
            // we'll catch it on the next tick.
        }
        for k in &to_remove {
            map.remove(k);
        }
        let purged = before - map.len();
        if purged > 0 {
            debug!("[ephemeral] purged {purged} idle session(s)");
        }
        purged
    }

    pub async fn len(&self) -> usize {
        self.sessions.lock().await.len()
    }
}

/// Spawn the background purge worker. Polls every `tick` (typically TTL/2
/// to bound the worst-case lag between TTL and actual purge).
pub fn spawn_purge_worker(
    store: Arc<EphemeralSessionStore>,
    tick: Duration,
) -> JoinHandle<()> {
    info!("[ephemeral] purge worker tick={tick:?}, ttl={:?}", store.ttl);
    tokio::spawn(async move {
        let mut interval = tokio::time::interval(tick);
        // First tick fires immediately on tokio::time::interval — skip it.
        interval.tick().await;
        loop {
            interval.tick().await;
            let _ = store.purge_expired().await;
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn ttl_purge() {
        let store = EphemeralSessionStore::new(Duration::from_millis(50), 8);
        store.append_turn("device-a", "user", "hi").await;
        assert_eq!(store.len().await, 1);
        tokio::time::sleep(Duration::from_millis(80)).await;
        let purged = store.purge_expired().await;
        assert_eq!(purged, 1);
        assert_eq!(store.len().await, 0);
    }

    #[tokio::test]
    async fn turn_buffer_bounded() {
        let store = EphemeralSessionStore::new(Duration::from_secs(60), 4);
        for i in 0..10 {
            store.append_turn("device-a", "user", &format!("msg {i}")).await;
        }
        let turns = store.recent_turns("device-a").await;
        assert_eq!(turns.len(), 4);
        // Oldest dropped — first remaining should be msg 6.
        assert_eq!(turns[0].content, "msg 6");
        assert_eq!(turns[3].content, "msg 9");
    }

    #[tokio::test]
    async fn touch_resets_idle() {
        let store = EphemeralSessionStore::new(Duration::from_millis(80), 8);
        store.append_turn("device-a", "user", "first").await;
        tokio::time::sleep(Duration::from_millis(50)).await;
        store.append_turn("device-a", "assistant", "reply").await;
        tokio::time::sleep(Duration::from_millis(50)).await;
        // Total elapsed > TTL but we touched in the middle.
        let purged = store.purge_expired().await;
        assert_eq!(purged, 0);
        assert_eq!(store.len().await, 1);
    }
}
