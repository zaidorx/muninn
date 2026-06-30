use std::sync::Arc;
use std::time::Duration;

use anyhow::Result;
use chrono::{NaiveDateTime, Utc};
use tokio::task::JoinHandle;
use tracing::{debug, error, info, warn};

use crate::embedding::EmbeddingClient;
use crate::llm::LlmClient;

use super::extraction::{self, is_similar};
use super::skill_curator::{self, CuratorConfig};
use super::store::{MaintenanceState, MemoryStore, MessageWithId};
use super::user_profile::{self, ProfileConfig};

/// Find the largest byte index <= `max_bytes` that is a valid UTF-8 char boundary.
fn truncate_at_char_boundary(s: &str, max_bytes: usize) -> usize {
    if max_bytes >= s.len() {
        return s.len();
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    end
}

/// Configuration for the maintenance worker.
#[derive(Clone)]
pub struct MaintenanceConfig {
    pub consolidation_interval: Duration,
    pub decay_half_life_days: f64,
    pub decay_threshold: f64,
    pub episode_window_minutes: i64,
    pub skill_curator: CuratorConfig,
    pub user_profile: ProfileConfig,
    pub dream: DreamConfig,
    /// Opt-in: distil recurring failures into "constraint" memories (~once/24h).
    pub failure_review: bool,
}

/// Configuration for the nightly reflective "dream" consolidation pass.
#[derive(Clone)]
pub struct DreamConfig {
    /// Off by default — opt in once the cheaper heuristic passes are observed.
    pub enabled: bool,
    /// Minimum hours between dream passes per channel. Default 24 (once a night).
    pub interval_hours: i64,
    /// Cap on raw messages fed to one dream pass (most recent within the window).
    pub max_messages: usize,
}

impl Default for DreamConfig {
    fn default() -> Self {
        Self { enabled: false, interval_hours: 24, max_messages: 120 }
    }
}

/// Minimum messages in the window before a dream pass is worth running.
const MIN_MESSAGES_FOR_DREAM: usize = 6;
/// Cap each message fed to the dream prompt, to bound prompt size.
const DREAM_MSG_PREVIEW_CHARS: usize = 400;

const DREAM_PROMPT: &str = r#"You are performing a "dream" — a reflective nightly pass over a day of conversation, consolidating it into durable long-term memory. You are given today's date, the facts already remembered, and the raw exchanges since the last pass.

Your job is to surface what should be remembered that ISN'T already, and to fix what is now wrong. This is different from per-message extraction: look for facts that only become clear across the whole day's conversation, not single turns.

Do:
1. Extract durable facts about the user or the world that emerged across these exchanges and are NOT already in the remembered facts. Each fact under 20 words, attributed by name ("Alex prefers X", not "the user prefers X").
2. Convert every relative date to an absolute one using today's date — "yesterday", "last week", "in two days" must become a real date. Never store a relative date.
3. If something in the day contradicts a remembered fact, output the corrected fact and set "corrects" to a substring of the now-wrong remembered fact so it gets archived.
4. Be conservative. Only durable, reusable facts — identities, preferences, decisions, relationships, infrastructure, commitments. Skip anything trivial, transient, or already remembered.

Do NOT:
- Re-state facts already in the remembered list.
- Extract conversation recaps, what the assistant did, greetings, or pleasantries.
- Extract derived values (ages, durations) — store the source fact (a date, a number).

Importance: 1.0=identity, 0.8=strong prefs/locations/jobs, 0.6=project details, 0.4=minor, 0.2=trivial
Scope: "personal" (about the user), "room" (shared channel knowledge), "global" (infrastructure/technical facts useful everywhere)

Return ONLY a JSON array:
[{"content": "atomic fact under 20 words", "category": "fact|preference|event|general", "importance": 0.0-1.0, "scope": "personal|room|global", "corrects": "substring of wrong memory or null"}]

Return [] if nothing new is worth remembering."#;

/// Minimum messages since last episode to trigger summarization.
const MIN_MESSAGES_FOR_EPISODE: usize = 6;

const EPISODE_PROMPT: &str = r#"Summarize this conversation segment into 1-2 concise sentences capturing what was discussed, decided, or learned. Focus on outcomes, decisions, and facts revealed — not the conversation itself. Return only the summary text, nothing else."#;

const MERGE_PROMPT: &str = r#"These memory entries overlap or describe the same topic. Merge them into a single concise memory that preserves all unique details. Do not lose any information. Return only the merged text, nothing else."#;

/// Spawn the background maintenance worker.
/// Runs episodic summaries, fact consolidation, Ebbinghaus decay, and embedding backfill.
pub fn spawn_maintenance_worker(
    store: Arc<MemoryStore>,
    llm: Arc<LlmClient>,
    embedder: Option<Arc<EmbeddingClient>>,
    config: MaintenanceConfig,
) -> JoinHandle<()> {
    tokio::spawn(async move {
        info!(
            "Maintenance worker started (interval: {}s, decay half-life: {}d)",
            config.consolidation_interval.as_secs(),
            config.decay_half_life_days,
        );

        loop {
            tokio::time::sleep(config.consolidation_interval).await;

            if let Err(e) = run_maintenance_cycle(&store, &llm, embedder.as_deref(), &config).await
            {
                error!("Maintenance cycle failed: {e:?}");
            }
        }
    })
}

/// Run one full maintenance cycle across all active channels.
async fn run_maintenance_cycle(
    store: &MemoryStore,
    llm: &LlmClient,
    embedder: Option<&EmbeddingClient>,
    config: &MaintenanceConfig,
) -> Result<()> {
    let channels = store.get_active_channels().await?;
    debug!("Maintenance cycle: {} active channel(s)", channels.len());

    for channel_id in &channels {
        if let Err(e) = maintain_channel(store, llm, embedder, config, channel_id).await {
            warn!("Maintenance failed for channel {channel_id}: {e:?}");
        }
    }

    // Backfill embeddings for any memories that don't have them yet
    if let Some(embedder) = embedder {
        if let Err(e) = backfill_embeddings(store, embedder).await {
            warn!("Embedding backfill failed: {e:?}");
        }
    }

    // Discover semantic links between embedded memories
    if embedder.is_some() {
        if let Err(e) = run_semantic_linking(store, 0.85).await {
            warn!("Semantic linking failed: {e:?}");
        }
    }

    // Clean up links referencing archived memories
    if let Err(e) = store.cleanup_links_for_archived().await {
        warn!("Link cleanup failed: {e:?}");
    }

    // Skill curator — archive unused / low-success / idle skills.
    skill_curator::curate_or_warn(store, &config.skill_curator).await;

    // Per-user dialectic profile — distill top personal memories into a
    // hard-capped "About <user>" block injected into the system prompt.
    user_profile::run_or_warn(store, llm, &config.user_profile).await;

    // Mark idle topics dormant. 24h of no activity = the topic is "cold" enough
    // that a future top-level message should classify into a new topic rather
    // than wake this one. Dormant topics still searchable via !topics show.
    match store.mark_dormant_topics(24).await {
        Ok(0) => {}
        Ok(n) => info!("Marked {n} idle topic(s) dormant"),
        Err(e) => warn!("Dormant-topic sweep failed: {e:?}"),
    }

    // Failure review — distil recurring failures into constraint memories that
    // surface back (opt-in via config, throttled to ~once per 24h). Global,
    // cross-channel, so it runs once per cycle, not per channel.
    if let Err(e) = run_failure_review(store, llm, embedder, config).await {
        warn!("Failure review failed: {e:?}");
    }

    Ok(())
}

/// Run maintenance for a single channel.
async fn maintain_channel(
    store: &MemoryStore,
    llm: &LlmClient,
    embedder: Option<&EmbeddingClient>,
    config: &MaintenanceConfig,
    channel_id: &str,
) -> Result<()> {
    let mut state = store.get_maintenance_state(channel_id).await?;

    // 1. Episodic summaries
    run_episodes(store, llm, embedder, config, channel_id, &mut state).await?;

    // 2. Fact consolidation
    run_consolidation(store, llm, embedder, channel_id, &mut state).await?;

    // 3. Decay (once per 24h)
    run_decay(store, config, channel_id, &mut state).await?;

    // 4. Reflective "dream" consolidation (once per interval_hours, opt-in)
    run_dream(store, llm, embedder, config, channel_id, &mut state).await?;

    // Persist state
    store.update_maintenance_state(&state).await?;

    Ok(())
}

// ── Episodic Summaries ─────────────────────────────────────────────

async fn run_episodes(
    store: &MemoryStore,
    llm: &LlmClient,
    embedder: Option<&EmbeddingClient>,
    config: &MaintenanceConfig,
    channel_id: &str,
    state: &mut MaintenanceState,
) -> Result<()> {
    let messages = store
        .get_messages_since(channel_id, state.last_episode_message_id)
        .await?;

    if messages.len() < MIN_MESSAGES_FOR_EPISODE {
        return Ok(());
    }

    let windows = group_by_time_window(&messages, config.episode_window_minutes);
    debug!(
        "Episodic: {} new messages in {} window(s) for {channel_id}",
        messages.len(),
        windows.len(),
    );

    for window in &windows {
        if window.len() < 4 {
            continue; // Too few messages for a meaningful episode
        }

        let formatted = format_messages_for_episode(window);
        match llm.chat_with_system(EPISODE_PROMPT, &formatted).await {
            Ok(summary) => {
                let summary = summary.trim().to_string();
                if !summary.is_empty() {
                    let id = store
                        .insert_memory(Some(channel_id), None, &summary, "episode", 0.6, "room")
                        .await?;
                    info!("Episode created for {channel_id}: {}", &summary[..summary.len().min(80)]);
                    // Embed the episode
                    if let Some(embedder) = embedder {
                        if let Ok(vec) = embedder.embed(&summary).await {
                            let _ = store.upsert_embedding(id, &vec).await;
                        }
                    }
                }
            }
            Err(e) => {
                warn!("Episode summarization failed: {e:?}");
            }
        }
    }

    // Update watermark to last message ID
    if let Some(last) = messages.last() {
        state.last_episode_message_id = last.id;
    }

    Ok(())
}

/// Group messages into time windows based on timestamp gaps.
fn group_by_time_window(messages: &[MessageWithId], window_minutes: i64) -> Vec<Vec<&MessageWithId>> {
    if messages.is_empty() {
        return Vec::new();
    }

    let mut windows: Vec<Vec<&MessageWithId>> = Vec::new();
    let mut current_window: Vec<&MessageWithId> = vec![&messages[0]];

    for msg in &messages[1..] {
        let prev = current_window.last().unwrap();
        let gap = timestamp_gap_minutes(&prev.created_at, &msg.created_at);

        if gap > window_minutes {
            windows.push(std::mem::take(&mut current_window));
        }
        current_window.push(msg);
    }

    if !current_window.is_empty() {
        windows.push(current_window);
    }

    windows
}

fn timestamp_gap_minutes(a: &str, b: &str) -> i64 {
    let parse = |s: &str| -> Option<NaiveDateTime> {
        NaiveDateTime::parse_from_str(s, "%Y-%m-%dT%H:%M:%S%.fZ").ok()
    };

    match (parse(a), parse(b)) {
        (Some(ta), Some(tb)) => (tb - ta).num_minutes().abs(),
        _ => 0,
    }
}

fn format_messages_for_episode(messages: &[&MessageWithId]) -> String {
    let mut out = String::new();
    for msg in messages {
        let role = if msg.role == "user" { "User" } else { "Assistant" };
        // Cap each message to avoid huge prompts
        let content = if msg.content.len() > 500 {
            let end = truncate_at_char_boundary(&msg.content, 500);
            format!("{}...", &msg.content[..end])
        } else {
            msg.content.clone()
        };
        out.push_str(&format!("{role}: {content}\n"));
    }
    out
}

// ── Fact Consolidation ─────────────────────────────────────────────

async fn run_consolidation(
    store: &MemoryStore,
    llm: &LlmClient,
    embedder: Option<&EmbeddingClient>,
    channel_id: &str,
    state: &mut MaintenanceState,
) -> Result<()> {
    // Consolidate per-user: get all memories (including user_id=NULL for episodes)
    let memories = store.get_active_channel_memories(channel_id, None).await?;

    if memories.len() < 2 {
        return Ok(());
    }

    let clusters = find_merge_clusters(&memories);
    if clusters.is_empty() {
        return Ok(());
    }

    debug!(
        "Consolidation: {} cluster(s) to merge for {channel_id}",
        clusters.len()
    );

    for cluster in &clusters {
        let formatted = cluster
            .iter()
            .map(|idx| format!("- {}", memories[*idx].content))
            .collect::<Vec<_>>()
            .join("\n");

        match llm.chat_with_system(MERGE_PROMPT, &formatted).await {
            Ok(merged) => {
                let merged = merged.trim().to_string();
                if merged.is_empty() {
                    continue;
                }

                let source_ids: Vec<i64> = cluster.iter().map(|idx| memories[*idx].id).collect();
                let max_importance = cluster
                    .iter()
                    .map(|idx| memories[*idx].importance)
                    .fold(0.0_f64, f64::max);
                let best_idx = cluster
                    .iter()
                    .max_by(|a, b| {
                        memories[**a]
                            .importance
                            .partial_cmp(&memories[**b].importance)
                            .unwrap_or(std::cmp::Ordering::Equal)
                    })
                    .unwrap();
                let category = &memories[*best_idx].category;

                let merged_id = store
                    .merge_memories(
                        Some(channel_id),
                        None, // user_id not tracked at merge level — content has the name
                        &source_ids,
                        &merged,
                        category,
                        max_importance,
                    )
                    .await?;
                info!(
                    "Merged {} memories into: {}",
                    cluster.len(),
                    &merged[..merged.len().min(80)]
                );
                // Link merged memory to its sources
                for &src_id in &source_ids {
                    if let Err(e) = store.insert_link(merged_id, src_id, "consolidated", 1.0).await {
                        warn!("Failed to create consolidation link: {e}");
                    }
                }
                if let Some(embedder) = embedder {
                    if let Ok(vec) = embedder.embed(&merged).await {
                        let _ = store.upsert_embedding(merged_id, &vec).await;
                    }
                }
            }
            Err(e) => {
                warn!("Merge failed for cluster: {e:?}");
            }
        }
    }

    state.last_consolidation = Some(Utc::now().format("%Y-%m-%dT%H:%M:%S%.3fZ").to_string());
    Ok(())
}

/// Find clusters of similar memories using Jaccard similarity.
/// Returns groups of indices into the memories vec (each group has >= 2 members).
fn find_merge_clusters(memories: &[super::store::MemoryRecord]) -> Vec<Vec<usize>> {
    let n = memories.len();
    let mut merged: Vec<bool> = vec![false; n];
    let mut clusters: Vec<Vec<usize>> = Vec::new();

    for i in 0..n {
        if merged[i] {
            continue;
        }
        let mut cluster = vec![i];
        for j in (i + 1)..n {
            if merged[j] {
                continue;
            }
            if is_similar(&memories[i].content, &memories[j].content) {
                cluster.push(j);
                merged[j] = true;
            }
        }
        if cluster.len() >= 2 {
            merged[i] = true;
            clusters.push(cluster);
        }
    }

    clusters
}

// ── Ebbinghaus Decay ───────────────────────────────────────────────

async fn run_decay(
    store: &MemoryStore,
    config: &MaintenanceConfig,
    channel_id: &str,
    state: &mut MaintenanceState,
) -> Result<()> {
    // Only run decay once per 24 hours
    if let Some(last_decay) = &state.last_decay {
        if let Ok(last) = NaiveDateTime::parse_from_str(last_decay, "%Y-%m-%dT%H:%M:%S%.fZ") {
            let hours_since = (Utc::now().naive_utc() - last).num_hours();
            if hours_since < 24 {
                return Ok(());
            }
        }
    }

    let memories = store.get_memories_for_decay(channel_id).await?;
    if memories.is_empty() {
        return Ok(());
    }

    let now = Utc::now().naive_utc();
    let mut updates: Vec<(i64, f64)> = Vec::new();
    let mut archive_ids: Vec<i64> = Vec::new();

    for (id, strength, last_accessed, created_at) in &memories {
        let reference_time = last_accessed.as_deref().unwrap_or(created_at.as_str());
        let days_since = match NaiveDateTime::parse_from_str(reference_time, "%Y-%m-%dT%H:%M:%S%.fZ") {
            Ok(t) => (now - t).num_seconds() as f64 / 86400.0,
            Err(_) => continue,
        };

        // Ebbinghaus: strength * 2^(-days / half_life)
        let new_strength = strength * 2.0_f64.powf(-days_since / config.decay_half_life_days);

        if new_strength < config.decay_threshold {
            archive_ids.push(*id);
        } else if (new_strength - strength).abs() > 0.001 {
            updates.push((*id, new_strength));
        }
    }

    if !updates.is_empty() || !archive_ids.is_empty() {
        let result = store.apply_decay_batch(&updates, &archive_ids).await?;
        info!(
            "Decay for {channel_id}: {} updated, {} archived",
            result.updated, result.archived
        );
    }

    state.last_decay = Some(now.format("%Y-%m-%dT%H:%M:%S%.3fZ").to_string());
    Ok(())
}

// ── Reflective "Dream" Consolidation ───────────────────────────────

/// Reflective nightly pass: read the day's raw exchanges + existing memories,
/// and let the LLM surface durable cross-conversation facts the per-exchange
/// extractor missed, absolutize relative dates, and archive contradicted
/// memories. Gated to once per `interval_hours` per channel via `last_dream`.
async fn run_dream(
    store: &MemoryStore,
    llm: &LlmClient,
    embedder: Option<&EmbeddingClient>,
    config: &MaintenanceConfig,
    channel_id: &str,
    state: &mut MaintenanceState,
) -> Result<()> {
    if !config.dream.enabled {
        return Ok(());
    }

    let now = Utc::now();

    // Interval gate — only dream once per interval_hours.
    let dreamed_recently = state
        .last_dream
        .as_deref()
        .and_then(|last| NaiveDateTime::parse_from_str(last, "%Y-%m-%dT%H:%M:%S%.fZ").ok())
        .is_some_and(|t| (now.naive_utc() - t).num_hours() < config.dream.interval_hours);
    if dreamed_recently {
        return Ok(());
    }

    // Window start: since the last dream, or interval_hours ago on first run.
    let since = window_start(state, config.dream.interval_hours, now);

    // Always stamp the watermark so an empty/short day doesn't re-check every cycle.
    state.last_dream = Some(now.format("%Y-%m-%dT%H:%M:%S%.3fZ").to_string());

    let outcome = perform_dream(store, llm, embedder, channel_id, &since, config.dream.max_messages, now).await?;
    if outcome.facts > 0 {
        info!(
            "Dream consolidated {} fact(s) for {channel_id} from {} messages",
            outcome.facts, outcome.messages
        );
    }

    Ok(())
}

/// Window start: since the last dream, or `interval_hours` ago on first run.
fn window_start(state: &MaintenanceState, interval_hours: i64, now: chrono::DateTime<Utc>) -> String {
    state.last_dream.clone().unwrap_or_else(|| {
        (now - chrono::Duration::hours(interval_hours))
            .format("%Y-%m-%dT%H:%M:%S%.3fZ")
            .to_string()
    })
}

/// Result of one dream pass.
struct DreamOutcome {
    messages: usize,
    facts: usize,
}

/// The core reflective pass, with no enable/interval gating — shared by the
/// scheduled `run_dream` and the manual `dream_channel` (!dream). Reads the
/// raw messages in `[since, now]`, the existing memories, and asks the LLM to
/// surface durable cross-conversation facts (absolutizing dates, archiving
/// contradictions). Returns how much it considered and consolidated.
async fn perform_dream(
    store: &MemoryStore,
    llm: &LlmClient,
    embedder: Option<&EmbeddingClient>,
    channel_id: &str,
    since: &str,
    max_messages: usize,
    now: chrono::DateTime<Utc>,
) -> Result<DreamOutcome> {
    let messages = store
        .get_messages_since_timestamp(channel_id, since, max_messages)
        .await?;

    if messages.len() < MIN_MESSAGES_FOR_DREAM {
        return Ok(DreamOutcome { messages: messages.len(), facts: 0 });
    }

    // Primary user of this window: the most frequent non-assistant sender.
    // Personal-scoped facts are attributed to them.
    let Some(primary_sender) = primary_sender(&messages) else {
        return Ok(DreamOutcome { messages: messages.len(), facts: 0 });
    };

    // Existing knowledge the dream should build on, not duplicate (this user's
    // personal memories plus room/global). Episodes excluded — they're recaps.
    let existing: Vec<String> = store
        .get_active_channel_memories(channel_id, Some(&primary_sender))
        .await?
        .into_iter()
        .filter(|m| m.category != "episode")
        .map(|m| m.content)
        .collect();

    let today = now.format("%A, %B %-d, %Y").to_string();
    let existing_section = if existing.is_empty() {
        "Already remembered: (nothing yet)".to_string()
    } else {
        let mut s = String::from("Already remembered:\n");
        for m in &existing {
            s.push_str(&format!("- {m}\n"));
        }
        s
    };
    let transcript = format_messages_for_dream(&messages);

    let user_input = format!(
        "Today is {today}.\n\n{existing_section}\n---\nRaw exchanges since the last pass:\n{transcript}"
    );

    debug!(
        "Dream: reflecting over {} messages for {channel_id} (primary user: {primary_sender})",
        messages.len()
    );

    let response = match llm.chat_with_system(DREAM_PROMPT, &user_input).await {
        Ok(r) => r,
        Err(e) => {
            warn!("Dream LLM call failed for {channel_id}: {e:?}");
            return Ok(DreamOutcome { messages: messages.len(), facts: 0 });
        }
    };

    let facts = extraction::parse_extraction_response(&response);
    if facts.is_empty() {
        debug!("Dream: nothing new to consolidate for {channel_id}");
        return Ok(DreamOutcome { messages: messages.len(), facts: 0 });
    }

    let ids = extraction::persist_facts(
        store,
        embedder,
        channel_id,
        &primary_sender,
        &facts,
        "dream_consolidated",
    )
    .await?;

    Ok(DreamOutcome { messages: messages.len(), facts: ids.len() })
}

// ── Failure review (the failure mirror of the skill loop) ──────────

const FAILURE_REVIEW_PROMPT: &str = r#"You review an AI assistant's recent FAILED or corrected task-runs to find recurring problems, and distil each into a short reusable CONSTRAINT the assistant should follow to avoid repeating it.

You are given runs that went badly: the task, how it ended (round-limit = it looped/over-explored; error; empty; corrected = the user had to fix it afterward; tool-failure = a tool errored), and which tools it used.

Find at most 3 RECURRING patterns (something that went wrong more than once, or a clear systemic trap). For each, write one constraint as a short imperative the assistant can act on next time — name the tool/situation and the better approach.

Rules:
- Only patterns that recur or are clearly systemic. A one-off is not a pattern — skip it.
- Each constraint under 20 words, concrete and actionable. NEVER restate one task's specifics; generalise.
- Good: "Don't use shell for LAN network diagnostics; use home_query — shell times out."
- If there is no clear recurring pattern, return [].

Return ONLY a JSON array (no prose, no fences):
[{"content": "<constraint, imperative, under 20 words>", "category": "constraint", "importance": 0.7, "scope": "global"}]"#;

/// Minimum unhealthy runs before a review is worth running.
const MIN_RUNS_FOR_REVIEW: usize = 5;
/// runtime_kv key for the global failure-review throttle watermark.
const FAILURE_REVIEW_KV: &str = "failure_review_last";
/// Provenance channel for constraint memories (global scope is what matters).
const FAILURE_REVIEW_CHANNEL: &str = "__failure_review__";

/// Global failure-review pass for the maintenance cycle: gated by config and
/// throttled to once per 24h via runtime_kv. Delegates to [`review_failures_now`].
async fn run_failure_review(
    store: &MemoryStore,
    llm: &LlmClient,
    embedder: Option<&EmbeddingClient>,
    config: &MaintenanceConfig,
) -> Result<()> {
    if !config.failure_review {
        return Ok(());
    }
    if let Ok(Some(last)) = store.get_kv(FAILURE_REVIEW_KV).await {
        if let Ok(t) = chrono::DateTime::parse_from_rfc3339(&last) {
            if (Utc::now() - t.with_timezone(&Utc)).num_hours() < 24 {
                return Ok(());
            }
        }
    }
    let learned = review_failures_now(store, llm, embedder).await?;
    if !learned.is_empty() {
        info!("Failure review learned {} constraint(s)", learned.len());
    }
    store.set_kv(FAILURE_REVIEW_KV, &Utc::now().to_rfc3339()).await.ok();
    Ok(())
}

/// Read recent unhealthy/corrected runs, distil recurring anti-patterns into
/// "constraint" memories (which then surface via normal retrieval — closing the
/// failure-learning loop), and return the constraints learned. Backs the manual
/// `!review-failures` command; ignores the config gate and the throttle.
pub async fn review_failures_now(
    store: &MemoryStore,
    llm: &LlmClient,
    embedder: Option<&EmbeddingClient>,
) -> Result<Vec<String>> {
    let rows = store.recent_run_outcomes(200).await?;
    let unhealthy: Vec<_> = rows
        .iter()
        .filter(|r| r.outcome != "ok" || r.corrected || r.had_tool_failure)
        .collect();
    if unhealthy.len() < MIN_RUNS_FOR_REVIEW {
        debug!("Failure review: only {} unhealthy run(s) — skipping", unhealthy.len());
        return Ok(Vec::new());
    }
    let mut listing = String::new();
    for r in unhealthy.iter().take(40) {
        let mut flags = vec![r.outcome.clone()];
        if r.corrected {
            flags.push("corrected".into());
        }
        if r.had_tool_failure {
            flags.push("tool-failure".into());
        }
        listing.push_str(&format!(
            "- [{}] tools={} :: {}\n",
            flags.join(","),
            r.tools.join("+"),
            r.task.as_deref().unwrap_or("").chars().take(120).collect::<String>(),
        ));
    }

    let response = match llm.chat_with_system(FAILURE_REVIEW_PROMPT, &listing).await {
        Ok(r) => r,
        Err(e) => {
            warn!("Failure-review LLM call failed: {e:?}");
            return Ok(Vec::new());
        }
    };
    let facts = extraction::parse_extraction_response(&response);
    if facts.is_empty() {
        return Ok(Vec::new());
    }
    let learned: Vec<String> = facts.iter().map(|f| f.content.clone()).collect();
    // Persist as memories (dedup + embed handled by persist_facts) so they surface
    // through the same retrieval path as any other fact.
    extraction::persist_facts(store, embedder, FAILURE_REVIEW_CHANNEL, "muninn", &facts, "failure_review")
        .await?;
    Ok(learned)
}

/// Manually run a dream pass for a channel, bypassing the enable flag and the
/// interval gate (backs the `!dream` command). Stamps the `last_dream`
/// watermark and returns a human-readable report.
pub async fn dream_channel(
    store: &MemoryStore,
    llm: &LlmClient,
    embedder: Option<&EmbeddingClient>,
    config: &MaintenanceConfig,
    channel_id: &str,
) -> Result<String> {
    let now = Utc::now();
    let since = window_start(
        &store.get_maintenance_state(channel_id).await?,
        config.dream.interval_hours,
        now,
    );

    let outcome = perform_dream(store, llm, embedder, channel_id, &since, config.dream.max_messages, now).await?;

    // Stamp the watermark so the next pass picks up where this one left off.
    let mut state = store.get_maintenance_state(channel_id).await?;
    state.last_dream = Some(now.format("%Y-%m-%dT%H:%M:%S%.3fZ").to_string());
    store.update_maintenance_state(&state).await?;

    Ok(if outcome.messages < MIN_MESSAGES_FOR_DREAM {
        format!(
            "Dreamed: only {} message(s) since the last pass — too few to reflect on (need {}).",
            outcome.messages, MIN_MESSAGES_FOR_DREAM
        )
    } else if outcome.facts == 0 {
        format!(
            "Dreamed over {} message(s): nothing new worth consolidating.",
            outcome.messages
        )
    } else {
        format!(
            "Dreamed over {} message(s): consolidated {} new/updated memory(ies).",
            outcome.messages, outcome.facts
        )
    })
}

/// Most frequent non-assistant sender in a message window, if any.
fn primary_sender(messages: &[MessageWithId]) -> Option<String> {
    use std::collections::HashMap;
    let mut counts: HashMap<&str, usize> = HashMap::new();
    for m in messages {
        if m.role != "assistant" && m.sender != "assistant" {
            *counts.entry(m.sender.as_str()).or_insert(0) += 1;
        }
    }
    counts
        .into_iter()
        .max_by_key(|(_, c)| *c)
        .map(|(s, _)| s.to_string())
}

fn format_messages_for_dream(messages: &[MessageWithId]) -> String {
    let mut out = String::new();
    for msg in messages {
        let role = if msg.role == "user" { "User" } else { "Assistant" };
        let content = if msg.content.len() > DREAM_MSG_PREVIEW_CHARS {
            let end = truncate_at_char_boundary(&msg.content, DREAM_MSG_PREVIEW_CHARS);
            format!("{}...", &msg.content[..end])
        } else {
            msg.content.clone()
        };
        out.push_str(&format!("{role}: {content}\n"));
    }
    out
}

/// Run a single consolidation pass for a channel (used by !consolidate command).
pub async fn consolidate_channel(
    store: &MemoryStore,
    llm: &LlmClient,
    embedder: Option<&EmbeddingClient>,
    config: &MaintenanceConfig,
    channel_id: &str,
) -> Result<String> {
    let mut state = store.get_maintenance_state(channel_id).await?;
    let mut actions: Vec<String> = Vec::new();

    // Episodes
    let messages = store
        .get_messages_since(channel_id, state.last_episode_message_id)
        .await?;
    if messages.len() >= MIN_MESSAGES_FOR_EPISODE {
        run_episodes(store, llm, embedder, config, channel_id, &mut state).await?;
        actions.push(format!("Processed {} messages into episodes", messages.len()));
    }

    // Consolidation
    let memories = store.get_active_channel_memories(channel_id, None).await?;
    let clusters = find_merge_clusters(&memories);
    if !clusters.is_empty() {
        run_consolidation(store, llm, embedder, channel_id, &mut state).await?;
        actions.push(format!("Merged {} cluster(s)", clusters.len()));
    }

    store.update_maintenance_state(&state).await?;

    if actions.is_empty() {
        Ok("Nothing to consolidate.".to_string())
    } else {
        Ok(actions.join("\n"))
    }
}

// ── Semantic Linking ──────────────────────────────────────────────

/// Find and link semantically similar memories via cosine similarity.
async fn run_semantic_linking(store: &MemoryStore, threshold: f64) -> Result<()> {
    let embeddings = store.get_all_active_embeddings().await?;
    if embeddings.len() < 2 {
        return Ok(());
    }

    let existing = store.get_existing_semantic_pairs().await?;
    let mut new_links: Vec<(i64, i64, &str, f64)> = Vec::new();

    for i in 0..embeddings.len() {
        for j in (i + 1)..embeddings.len() {
            let (id_a, ref vec_a) = embeddings[i];
            let (id_b, ref vec_b) = embeddings[j];

            // Skip if already linked (check both directions)
            if existing.contains(&(id_a, id_b)) || existing.contains(&(id_b, id_a)) {
                continue;
            }

            let sim = cosine_similarity(vec_a, vec_b);
            if sim > threshold as f32 {
                new_links.push((id_a, id_b, "semantic", sim as f64));
            }
        }
    }

    if !new_links.is_empty() {
        let count = store.insert_links_batch(&new_links).await?;
        info!("Created {count} semantic links (threshold: {threshold})");
    }

    Ok(())
}

fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
    let norm_a: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let norm_b: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm_a == 0.0 || norm_b == 0.0 {
        return 0.0;
    }
    dot / (norm_a * norm_b)
}

/// Backfill embeddings for memories that don't have them yet.
async fn backfill_embeddings(store: &MemoryStore, embedder: &EmbeddingClient) -> Result<()> {
    let unembedded = store.get_unembedded_memories(20).await?;
    if unembedded.is_empty() {
        return Ok(());
    }

    debug!("Backfilling {} embeddings", unembedded.len());
    let mut count = 0;
    for (id, content) in &unembedded {
        match embedder.embed(content).await {
            Ok(vec) => {
                store.upsert_embedding(*id, &vec).await?;
                count += 1;
            }
            Err(e) => {
                warn!("Backfill embed failed for memory {id}: {e}");
                break; // Ollama might be down, stop trying
            }
        }
    }
    if count > 0 {
        info!("Backfilled {count} embeddings");
    }
    Ok(())
}
