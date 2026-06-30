//! Publishes Muninn's `coabai-agent-protocol` [`Envelope`]s on a stable NATS
//! subject for the **Hermes** fleet console.
//!
//! Purely **additive** and best-effort: a subject with no subscriber simply
//! drops the message, so this never disrupts Muninn when Hermes isn't running.
//!
//! The keystone today is [`spawn_child`]: when Muninn delegates a coding job to
//! Huginn (`code_task`), it announces a child run so Hermes opens an interactive
//! Huginn child tab bound to that job. Huginn then streams its own rich events
//! (on `hermes.huginn.events`) keyed to the same `thread_id` (the job id).

use coabai_agent_protocol::{Envelope, Event, Origin};

/// Default subject Hermes subscribes to for Muninn's event feed.
pub const DEFAULT_HERMES_SUBJECT: &str = "hermes.muninn.events";

/// Origin label for Muninn's agent runs — matches Hermes's "muninn" routing key.
const MUNINN_AGENT: &str = "muninn/agent";

/// The Hermes feed subject, overridable via `MUNINN_HERMES_SUBJECT`.
pub fn hermes_subject() -> String {
    std::env::var("MUNINN_HERMES_SUBJECT").unwrap_or_else(|_| DEFAULT_HERMES_SUBJECT.to_string())
}

/// Build a Muninn envelope: `run_id` is the spawning run, `thread_id` the
/// conversation it belongs to (the Matrix/voice channel), `origin` muninn/agent.
pub fn envelope(run_id: &str, thread_id: Option<String>, event: Event) -> Envelope {
    Envelope {
        v: 1,
        run_id: run_id.to_string(),
        thread_id,
        origin: Origin {
            agent: MUNINN_AGENT.to_string(),
            on_behalf_of: None,
            role: None,
        },
        event,
    }
}

/// Publish an envelope on `subject`, best-effort (errors ignored — the feed is
/// observational and must never disrupt the run).
pub async fn publish(client: &async_nats::Client, subject: &str, env: &Envelope) {
    if let Ok(bytes) = serde_json::to_vec(env) {
        let _ = client.publish(subject.to_string(), bytes.into()).await;
    }
}

/// Announce that Muninn handed a job to a child agent, so Hermes opens a child
/// tab. The envelope's `thread_id` is the spawning conversation (`parent_thread`);
/// `child_thread` is the new tab's thread — the job id — which Huginn's own feed
/// also keys to, so the child tab fills with Huginn's live events.
pub fn spawn_child(
    run_id: &str,
    parent_thread: Option<String>,
    child_thread: &str,
    agent: &str,
    task: &str,
) -> Envelope {
    envelope(
        run_id,
        parent_thread,
        Event::SpawnChild {
            child_thread: child_thread.to_string(),
            agent: agent.to_string(),
            task: task.to_string(),
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spawn_child_keys_parent_and_child() {
        let env = spawn_child(
            "job-7",
            Some("!room:coabai".into()),
            "job-7",
            "huginn/coder",
            "build the thing",
        );
        assert_eq!(env.run_id, "job-7");
        assert_eq!(env.thread_id.as_deref(), Some("!room:coabai"));
        assert_eq!(env.origin.agent, "muninn/agent");
        match env.event {
            Event::SpawnChild {
                child_thread,
                agent,
                task,
            } => {
                assert_eq!(child_thread, "job-7");
                assert_eq!(agent, "huginn/coder");
                assert_eq!(task, "build the thing");
            }
            _ => panic!("expected SpawnChild"),
        }
    }

    #[test]
    fn subject_default() {
        assert_eq!(DEFAULT_HERMES_SUBJECT, "hermes.muninn.events");
    }
}
