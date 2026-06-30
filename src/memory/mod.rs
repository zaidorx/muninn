mod extraction;
pub(crate) mod maintenance;
pub mod memory_slicer;
pub mod profile_slicer;
mod retrieval;
mod schema;
pub mod skill_curator;
pub mod skill_extraction;
pub mod store;
pub mod user_profile;

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use anyhow::Result;
use tokio::sync::{mpsc, Mutex};
use tokio::task::JoinHandle;
use tracing::info;

use crate::config::MemoryConfig;
use crate::embedding::EmbeddingClient;
use crate::llm::LlmClient;

/// Policy snapshot for the per-turn profile slicer. Held by `Memory` and
/// queried by `bot.rs` on every turn from a known user — cheap struct copy
/// keeps the slicer config from leaking through three layers of method
/// signatures.
#[derive(Clone, Copy, Debug)]
pub struct ProfileSlicerPolicy {
    pub enabled: bool,
    pub max_chars: usize,
}

use extraction::ExtractionJob;
use maintenance::{DreamConfig, MaintenanceConfig};
pub use retrieval::ContextBundle;
pub use skill_extraction::{SkillExtractionJob, TrajectoryStep};
use store::MemoryStore;

pub struct Memory {
    pub(crate) store: Arc<MemoryStore>,
    /// Read-only peer store for cross-DB memory lookup (e.g. Matrix ↔ TUI).
    peer_store: Option<Arc<MemoryStore>>,
    llm: Arc<LlmClient>,
    embedder: Option<Arc<EmbeddingClient>>,
    extraction_tx: Option<mpsc::Sender<ExtractionJob>>,
    /// Sender for skill-distillation jobs. None = skill loop disabled (config flag).
    /// Cloned by callers via `skill_extraction_sender()` for use in tools/agent.rs.
    skill_extraction_tx: Option<mpsc::Sender<SkillExtractionJob>>,
    #[allow(dead_code)]
    maintenance_handle: Option<JoinHandle<()>>,
    recent_limit: usize,
    memory_limit: usize,
    maintenance_config: MaintenanceConfig,
    slicer_policy: ProfileSlicerPolicy,
    /// Whether the query-aware memory gate runs before injection (default off).
    memory_slicer_enabled: bool,
    /// Approximate token count of the last context sent to the LLM.
    last_context_tokens: AtomicUsize,
    /// Per-channel clear markers: messages before this timestamp are excluded from context.
    clear_markers: Mutex<HashMap<String, String>>,
}

impl Memory {
    /// Open the memory database, run migrations, and optionally spawn background workers.
    pub fn open(config: &MemoryConfig, llm: Arc<LlmClient>) -> Result<Self> {
        let db_path = config
            .db_path
            .as_deref()
            .unwrap_or("./data/muninn.db");

        let store = Arc::new(MemoryStore::open(db_path)?);
        info!("Memory database opened: {db_path}");

        // Open peer database for cross-DB memory lookup (read-only)
        let peer_store = if let Some(peer_path) = &config.peer_db_path {
            if std::path::Path::new(peer_path).exists() {
                match MemoryStore::open(peer_path) {
                    Ok(ps) => {
                        info!("Peer memory database opened: {peer_path}");
                        Some(Arc::new(ps))
                    }
                    Err(e) => {
                        tracing::warn!("Failed to open peer database {peer_path}: {e}");
                        None
                    }
                }
            } else {
                info!("Peer database not found (will be available once created): {peer_path}");
                None
            }
        } else {
            None
        };

        // Initialize embedding client if configured
        let embedder = if let Some(ollama_url) = &config.ollama_url {
            let model = config
                .ollama_model
                .as_deref()
                .unwrap_or("nomic-embed-text")
                .to_string();
            info!("Embedding client: {ollama_url} ({model})");
            Some(Arc::new(EmbeddingClient::new(ollama_url.clone(), model)))
        } else {
            info!("Embeddings disabled (no ollama_url configured)");
            None
        };

        let extraction_tx = if config.extraction_enabled.unwrap_or(true) {
            Some(extraction::spawn_worker(
                store.clone(),
                llm.clone(),
                embedder.clone(),
            ))
        } else {
            info!("Memory extraction disabled by config");
            None
        };

        // Skill extraction worker (procedural memory). Same default-on as the
        // factual extractor; flip via [memory] skill_extraction_enabled = false
        // if it ever needs to be quieted.
        let skill_extraction_tx = if config.skill_extraction_enabled.unwrap_or(true) {
            Some(skill_extraction::spawn_worker(
                store.clone(),
                llm.clone(),
                embedder.clone(),
            ))
        } else {
            info!("Skill extraction disabled by config");
            None
        };

        let curator_config = skill_curator::CuratorConfig {
            enabled: config.skill_curator_enabled.unwrap_or(true),
            archive_unused_after_days: config.skill_archive_unused_after_days.unwrap_or(30),
            archive_idle_after_days: config.skill_archive_idle_after_days.unwrap_or(90),
            min_uses_for_quality_check: config.skill_min_uses_for_quality_check.unwrap_or(5),
            min_success_rate: config.skill_min_success_rate.unwrap_or(0.3),
        };

        let profile_config = user_profile::ProfileConfig {
            enabled: config.profile_enabled.unwrap_or(true),
            min_memories: config.profile_min_memories.unwrap_or(10),
            max_chars: config.profile_max_chars.unwrap_or(1500),
            refresh_after_hours: config.profile_refresh_after_hours.unwrap_or(24),
            ..Default::default()
        };

        let maint_config = MaintenanceConfig {
            consolidation_interval: Duration::from_secs(
                config.consolidation_interval_secs.unwrap_or(1800),
            ),
            decay_half_life_days: config.decay_half_life_days.unwrap_or(14.0),
            decay_threshold: config.decay_threshold.unwrap_or(0.1),
            episode_window_minutes: config.episode_window_minutes.unwrap_or(60),
            skill_curator: curator_config,
            user_profile: profile_config,
            dream: DreamConfig {
                enabled: config.dream_enabled.unwrap_or(false),
                interval_hours: config.dream_interval_hours.unwrap_or(24),
                max_messages: config.dream_max_messages.unwrap_or(120),
            },
            failure_review: config.failure_review_enabled.unwrap_or(false),
        };

        let maintenance_handle = if config.consolidation_enabled.unwrap_or(true) {
            Some(maintenance::spawn_maintenance_worker(
                store.clone(),
                llm.clone(),
                embedder.clone(),
                maint_config.clone(),
            ))
        } else {
            info!("Memory consolidation disabled by config");
            None
        };

        Ok(Self {
            store,
            peer_store,
            llm,
            embedder,
            extraction_tx,
            skill_extraction_tx,
            maintenance_handle,
            recent_limit: config.recent_messages.unwrap_or(10),
            memory_limit: config.max_memories.unwrap_or(5),
            maintenance_config: maint_config,
            slicer_policy: ProfileSlicerPolicy {
                enabled: config.profile_slicer_enabled.unwrap_or(false),
                max_chars: config.profile_slice_max_chars.unwrap_or(400),
            },
            memory_slicer_enabled: config.memory_slicer_enabled.unwrap_or(false),
            last_context_tokens: AtomicUsize::new(0),
            clear_markers: Mutex::new(HashMap::new()),
        })
    }

    /// Snapshot of the per-turn slicer policy. Read by `bot.rs` once per turn.
    pub fn slicer_policy(&self) -> ProfileSlicerPolicy {
        self.slicer_policy
    }

    /// Whether the query-aware memory gate is enabled (read by `bot.rs`).
    pub fn memory_slicer_enabled(&self) -> bool {
        self.memory_slicer_enabled
    }

    /// Log the incoming user message and build context for the LLM.
    /// This is the synchronous read path — fast SQLite queries only.
    /// If older messages need summarizing, a background task is spawned.
    pub async fn log_and_build_context(
        &self,
        channel_id: &str,
        sender: &str,
        body: &str,
        topic_id: Option<i64>,
    ) -> Result<ContextBundle> {
        // Log the user message
        self.store
            .insert_message(channel_id, sender, "user", body, topic_id)
            .await?;

        // Get clear marker for this channel (if any)
        let clear_after = self.clear_markers.lock().await.get(channel_id).cloned();

        // Build context: recent messages + relevant memories scoped to this user.
        // Channel-scoped: recent_messages and conversation_summary are the last N
        // messages in this channel regardless of topic, so a topic switch never
        // drops short-term context. topic_id still tags the inserted message and
        // organizes long-term memory. Memory search is also channel-wide —
        // facts about the world are not topic-bound.
        let context = retrieval::build_context(
            &self.store,
            self.peer_store.as_deref(),
            self.embedder.as_deref(),
            channel_id,
            sender,
            body,
            self.recent_limit,
            self.memory_limit,
            clear_after.as_deref(),
        )
        .await?;

        // If a summary needs generating/refreshing, do it in the background.
        // Channel-scoped (topic_id = None) to match the channel-wide recent
        // window above — the summary covers what aged out of that window, and
        // lands in the channel's NULL-topic summary row.
        if let Some(before_id) = context.summary_needed_before {
            let store = self.store.clone();
            let llm = self.llm.clone();
            let channel = channel_id.to_string();
            let clear = clear_after.clone();
            tokio::spawn(async move {
                if let Err(e) = generate_conversation_summary(
                    &store, &llm, &channel, None, before_id, clear.as_deref(),
                ).await {
                    tracing::warn!("Conversation summary generation failed: {e}");
                }
            });
        }

        // Track context size for !status
        let mut tokens = self.llm.system_prompt_tokens();
        if let Some(ref summary) = context.conversation_summary {
            tokens += LlmClient::estimate_tokens(summary) + 10;
        }
        for mem in &context.memories {
            tokens += LlmClient::estimate_tokens(mem) + 2; // "- " prefix
        }
        for msg in &context.recent_messages {
            tokens += LlmClient::estimate_tokens(&msg.content) + 5; // role overhead
        }
        self.last_context_tokens.store(tokens, Ordering::Relaxed);

        Ok(context)
    }

    /// Persist an assistant turn that emitted tool calls. Stored so that if the conversation
    /// is resumed later ("continue", follow-up question), the LLM sees what it tried.
    pub async fn log_assistant_tool_calls(
        &self,
        channel_id: &str,
        tool_calls_json: &str,
        topic_id: Option<i64>,
    ) -> Result<()> {
        self.store
            .insert_assistant_tool_calls(channel_id, tool_calls_json, topic_id)
            .await?;
        Ok(())
    }

    /// Persist the result of a single tool call (role=tool).
    pub async fn log_tool_result(
        &self,
        channel_id: &str,
        tool_call_id: &str,
        content: &str,
        topic_id: Option<i64>,
    ) -> Result<()> {
        self.store
            .insert_tool_result(channel_id, tool_call_id, content, topic_id)
            .await?;
        Ok(())
    }

    /// Log the assistant response and enqueue extraction (async, non-blocking).
    pub async fn log_response(
        &self,
        channel_id: &str,
        sender: &str,
        user_message: &str,
        reply: &str,
        topic_id: Option<i64>,
    ) -> Result<()> {
        // Log the assistant message
        self.store
            .insert_message(channel_id, "assistant", "assistant", reply, topic_id)
            .await?;

        // Enqueue extraction job (fire-and-forget)
        if let Some(tx) = &self.extraction_tx {
            let _ = tx
                .try_send(ExtractionJob {
                    channel_id: channel_id.to_string(),
                    sender: sender.to_string(),
                    user_message: user_message.to_string(),
                    assistant_reply: reply.to_string(),
                })
                .ok(); // Don't fail if the queue is full — just skip
        }

        Ok(())
    }

    /// Clear conversational context for a channel.
    /// The raw message log is preserved — only the in-context window resets.
    /// Sets a timestamp marker; retrieval will exclude messages before it.
    /// Also clears any cached conversation summary.
    pub async fn clear(&self, channel_id: &str) {
        let now = chrono::Utc::now().format("%Y-%m-%dT%H:%M:%S%.fZ").to_string();
        self.clear_markers.lock().await.insert(channel_id.to_string(), now);
        let _ = self.store.delete_conversation_summary(channel_id).await;
    }

    /// Check if a user has never interacted before.
    pub async fn is_new_user(&self, sender: &str) -> bool {
        self.store.is_new_user(sender).await.unwrap_or(false)
    }

    /// Get stats for the !status command.
    pub async fn stats(&self) -> Result<store::MemoryStats> {
        self.store.stats().await
    }

    /// Record one sub-agent run outcome (failure-learning ledger, v30).
    #[allow(clippy::too_many_arguments)]
    pub async fn record_run_outcome(
        &self,
        channel_id: &str,
        user_id: Option<&str>,
        task: &str,
        outcome: &str,
        steps: i64,
        guard_nudges: i64,
        had_tool_failure: bool,
        hit_round_limit: bool,
        tools_json: &str,
    ) -> Result<()> {
        self.store
            .insert_run_outcome(
                channel_id,
                user_id,
                task,
                outcome,
                steps,
                guard_nudges,
                had_tool_failure,
                hit_round_limit,
                tools_json,
            )
            .await
    }

    /// Recent run outcomes for the `!failures` analysis (newest first).
    pub async fn recent_run_outcomes(&self, limit: usize) -> Result<Vec<store::RunOutcomeRow>> {
        self.store.recent_run_outcomes(limit).await
    }

    /// Flag the most recent run in a channel as user-corrected.
    pub async fn mark_run_corrected(&self, channel_id: &str) -> Result<()> {
        self.store.mark_last_run_corrected(channel_id).await
    }

    /// Run the failure-review pass now (backs `!review-failures`): distil recent
    /// failures into constraint memories and return what was learned.
    pub async fn review_failures(&self) -> Result<Vec<String>> {
        maintenance::review_failures_now(&self.store, &self.llm, self.embedder.as_deref()).await
    }

    /// Get recent memories for a channel (for !memories command).
    pub async fn get_channel_memories(
        &self,
        channel_id: &str,
    ) -> Result<Vec<store::MemoryRecord>> {
        self.store.get_channel_memories(channel_id, 10).await
    }

    /// Delete memories matching a query (for !forget command).
    pub async fn forget(&self, query: &str) -> Result<usize> {
        self.store.forget_memories(query).await
    }

    /// Number of channels with stored messages.
    pub async fn channel_count(&self) -> Result<i64> {
        let stats = self.store.stats().await?;
        Ok(stats.active_channels)
    }

    /// Manually trigger consolidation for a channel (!consolidate command).
    pub async fn consolidate_now(&self, channel_id: &str) -> Result<String> {
        maintenance::consolidate_channel(
            &self.store,
            &self.llm,
            self.embedder.as_deref(),
            &self.maintenance_config,
            channel_id,
        )
        .await
    }

    /// Manually trigger a reflective dream pass for a channel (!dream command).
    /// Bypasses the enable flag and interval gate; reflects over messages since
    /// the last pass and returns a human-readable report.
    pub async fn dream_now(&self, channel_id: &str) -> Result<String> {
        maintenance::dream_channel(
            &self.store,
            &self.llm,
            self.embedder.as_deref(),
            &self.maintenance_config,
            channel_id,
        )
        .await
    }

    /// Get memories at risk of decay (!decay command).
    pub async fn get_weak_memories(
        &self,
        channel_id: &str,
    ) -> Result<Vec<store::MemoryRecord>> {
        self.store.get_weak_memories(channel_id, 0.3, 10).await
    }

    /// Get archived memories (!graveyard command).
    pub async fn get_archived_memories(
        &self,
        channel_id: &str,
    ) -> Result<Vec<store::MemoryRecord>> {
        self.store.get_archived_memories(channel_id, 10).await
    }

    /// Get embedding stats (embedded/total) for !status.
    pub async fn embedding_stats(&self) -> Result<(i64, i64)> {
        self.store.embedding_stats().await
    }

    /// Sender for the skill-extraction queue. Returned cloned so callers
    /// (tools/agent.rs) can enqueue trajectory jobs without holding a Memory ref.
    /// None when skill extraction is disabled by config.
    pub fn skill_extraction_sender(&self) -> Option<mpsc::Sender<SkillExtractionJob>> {
        self.skill_extraction_tx.clone()
    }

    /// Run one immediate curator pass and return the report. Backs `!curate-skills`.
    pub async fn curate_skills_now(&self) -> Result<skill_curator::CurationReport> {
        skill_curator::run_curation(&self.store, &self.maintenance_config.skill_curator).await
    }

    /// List recently archived skills for the `!archived-skills` inspector.
    pub async fn list_archived_skills(&self, limit: usize) -> Result<Vec<store::SkillRecord>> {
        self.store.list_archived_skills(limit).await
    }

    /// Fetch the cached dialectic profile for a user, if any. Returned text is
    /// already char-capped per `[memory] profile_max_chars`. Injected into the
    /// system prompt by callers (see `bot.rs::handle_message`).
    pub async fn get_user_profile(&self, user_id: &str) -> Option<String> {
        match self.store.get_user_profile(user_id).await {
            Ok(Some((text, _, _))) => Some(text),
            Ok(None) => None,
            Err(e) => {
                tracing::warn!("Profile lookup failed for {user_id}: {e}");
                None
            }
        }
    }

    /// Force-regenerate one user's profile right now. Backs `!regenerate-profile`.
    pub async fn regenerate_user_profile(&self, user_id: &str) -> Result<()> {
        user_profile::regenerate_for(
            &self.store,
            &self.llm,
            &self.maintenance_config.user_profile,
            user_id,
        )
        .await
    }

    /// Inspect a user's cached profile (text, generated_at, source_memory_count).
    pub async fn inspect_user_profile(
        &self,
        user_id: &str,
    ) -> Result<Option<(String, String, i64)>> {
        self.store.get_user_profile(user_id).await
    }

    /// Skill lookup for the sub-agent prompt builder.
    ///
    /// Embeds the incoming task, KNN-searches `vec_skills`, logs the top match
    /// regardless of threshold (for tuning visibility), then filters to those
    /// above `min_cosine` (looser than memory dedup — skills are heuristics,
    /// not facts). Bumps `use_count` on each surfaced skill so the !skills
    /// dashboard reflects which patterns are actually pulling weight. Scope:
    /// returns global skills always, plus personal skills owned by `user_id`
    /// when provided. Returns an empty Vec on any failure (no embedder, embed
    /// error, no matches above threshold).
    pub async fn lookup_skills(
        &self,
        task: &str,
        user_id: Option<&str>,
        limit: usize,
        min_cosine: f64,
    ) -> Vec<store::SkillRecord> {
        let Some(embedder) = self.embedder.as_deref() else {
            return Vec::new();
        };
        let embedding = match embedder.embed(task).await {
            Ok(e) => e,
            Err(e) => {
                tracing::warn!("Skill lookup embed failed: {e}");
                return Vec::new();
            }
        };
        // Pull unfiltered so we can log the top similarity even when it's
        // below threshold. Without this the empty-result path was silent,
        // hiding whether retrieval was firing at all (use_count=0 forever).
        let all = match self.store.search_skills_vector(&embedding, user_id, limit, 0.0).await {
            Ok(h) => h,
            Err(e) => {
                tracing::warn!("Skill vector search failed: {e}");
                return Vec::new();
            }
        };
        let task_snippet: String = task.chars().take(80).collect();
        let task_snippet = task_snippet.replace('\n', " ");
        match all.first() {
            Some((rec, cos)) => {
                tracing::info!(
                    "Skill lookup: top match #{} '{}' cos={:.2} (threshold {:.2}) — task='{}'",
                    rec.id, rec.name, cos, min_cosine, task_snippet
                );
            }
            None => {
                tracing::info!(
                    "Skill lookup: 0 candidates in vec_skills — task='{}'",
                    task_snippet
                );
            }
        }
        let hits: Vec<_> = all.into_iter().filter(|(_, c)| *c >= min_cosine).collect();
        for (rec, _cos) in &hits {
            let _ = self.store.bump_skill_use(rec.id).await;
        }
        hits.into_iter().map(|(rec, _)| rec).collect()
    }

    /// Memory lookup for the sub-agent's `memory_lookup` tool.
    ///
    /// Hybrid (FTS5 + vector RRF) when an embedder is configured, FTS5-only otherwise.
    /// Scope-aware: returns global + room memories plus personal memories for `user_id`.
    /// Touches access_count on hits so the maintenance worker keeps recall-relevant
    /// memories warm.
    pub async fn lookup(
        &self,
        query: &str,
        user_id: Option<&str>,
        limit: usize,
    ) -> Result<Vec<store::MemoryRecord>> {
        let records = if let Some(embedder) = self.embedder.as_deref() {
            match embedder.embed(query).await {
                Ok(emb) => self
                    .store
                    .search_memories_hybrid(query, user_id, &emb, limit)
                    .await
                    .unwrap_or_default(),
                Err(_) => self.store.search_memories_fts(query, user_id, limit).await?,
            }
        } else {
            self.store.search_memories_fts(query, user_id, limit).await?
        };
        if !records.is_empty() {
            let ids: Vec<i64> = records.iter().map(|r| r.id).collect();
            let _ = self.store.touch_memories(&ids).await;
        }
        Ok(records)
    }

    /// Base system prompt token count (without memories or messages).
    pub fn system_prompt_tokens(&self) -> usize {
        self.llm.system_prompt_tokens()
    }

    /// Approximate token count of the last context sent to the LLM.
    pub fn last_context_tokens(&self) -> usize {
        self.last_context_tokens.load(Ordering::Relaxed)
    }

    /// Get links for a specific memory (!links command).
    pub async fn get_links(&self, memory_id: i64) -> Result<Vec<store::MemoryLink>> {
        self.store.get_links_for_memory(memory_id).await
    }

    /// Get total link count (for !status).
    pub async fn link_count(&self) -> Result<i64> {
        self.store.link_count().await
    }

    /// Get a single memory by ID (for !links display).
    pub async fn get_memory(&self, memory_id: i64) -> Result<Option<store::MemoryRecord>> {
        self.store.get_memory_by_id(memory_id).await
    }

    /// Manually embed all unembedded memories (!embed command).
    pub async fn embed_backfill(&self) -> Result<String> {
        let embedder = match &self.embedder {
            Some(e) => e,
            None => return Ok("Embeddings not configured.".to_string()),
        };

        let unembedded = self.store.get_unembedded_memories(100).await?;
        if unembedded.is_empty() {
            return Ok("All memories already have embeddings.".to_string());
        }

        let total = unembedded.len();
        let mut embedded = 0;
        for (id, content) in &unembedded {
            match embedder.embed(content).await {
                Ok(vec) => {
                    self.store.upsert_embedding(*id, &vec).await?;
                    embedded += 1;
                }
                Err(e) => {
                    tracing::warn!("Failed to embed memory {id}: {e}");
                }
            }
        }

        Ok(format!("Embedded {embedded}/{total} memories."))
    }

    // --- Conversation management (TUI sidebar) ---

    pub async fn get_all_messages(&self, channel_id: &str) -> Result<Vec<store::MessageWithId>> {
        self.store.get_all_messages(channel_id).await
    }

    pub async fn delete_messages_after(&self, channel_id: &str, after_id: i64) -> Result<usize> {
        self.store.delete_messages_after(channel_id, after_id).await
    }

    pub async fn copy_messages_to_channel(
        &self,
        from: &str,
        to: &str,
        up_to_id: i64,
    ) -> Result<usize> {
        self.store.copy_messages_to_channel(from, to, up_to_id).await
    }

    pub async fn get_channels_like(&self, prefix: &str) -> Result<Vec<String>> {
        self.store.get_channels_like(prefix).await
    }
}

// ── Conversation Summary Generation ────────────────────────────────

const SUMMARY_PROMPT: &str = r#"You are a conversation summarizer. Given the conversation history below, write a concise summary that captures:
- Key topics discussed
- Important decisions or conclusions reached
- Unresolved questions or ongoing threads
- Any commitments or action items

Be concise (2-5 sentences). Focus on information that would help someone continue the conversation naturally. Write in third person ("The user asked about...", "They discussed...").
Do NOT include greetings, pleasantries, or meta-commentary about the summary itself."#;

/// Generate a conversation summary from messages before the recent window.
/// Fetches up to 50 older messages, calls LLM to summarize, caches result.
/// `topic_id` (when Some) restricts both the messages fetched and the cache key
/// to that topic — parallel topics get independent rolling summaries.
async fn generate_conversation_summary(
    store: &store::MemoryStore,
    llm: &LlmClient,
    channel_id: &str,
    topic_id: Option<i64>,
    before_id: i64,
    clear_after: Option<&str>,
) -> Result<()> {
    let t = std::time::Instant::now();

    // Fetch up to 50 messages before the context window, scoped to topic if set
    let older_messages = store
        .get_messages_before(channel_id, topic_id, before_id, clear_after, 50)
        .await?;

    if older_messages.len() < 4 {
        // Not enough messages to summarize meaningfully
        return Ok(());
    }

    // Build conversation text for the LLM
    let mut conversation = String::new();
    for msg in &older_messages {
        let role = if msg.role == "user" { "User" } else { "Assistant" };
        // Truncate very long messages to keep the summary prompt reasonable
        let content = if msg.content.len() > 500 {
            let end = msg.content.char_indices()
                .take_while(|&(i, _)| i <= 500)
                .last()
                .map(|(i, c)| i + c.len_utf8())
                .unwrap_or(msg.content.len());
            format!("{}...", &msg.content[..end])
        } else {
            msg.content.clone()
        };
        conversation.push_str(&format!("{role}: {content}\n"));
    }

    let last_id = older_messages.last().map(|m| m.id).unwrap_or(before_id - 1);

    // Check if we have an existing summary for this topic to extend
    let existing = store.get_conversation_summary(channel_id, topic_id).await?;
    let user_message = if let Some((prev_summary, _)) = existing {
        format!(
            "Previous summary:\n{prev_summary}\n\n\
             New messages to incorporate:\n{conversation}\n\n\
             Write an updated summary that incorporates both the previous context and the new messages."
        )
    } else {
        format!("Conversation to summarize:\n{conversation}")
    };

    let summary = llm.chat_with_system(SUMMARY_PROMPT, &user_message).await?;

    // Cache it under (channel, topic)
    store
        .save_conversation_summary(channel_id, topic_id, &summary, last_id)
        .await?;

    info!(
        "⏱ Conversation summary generated: {:?} ({} chars, covering msgs up to #{})",
        t.elapsed(),
        summary.len(),
        last_id
    );

    Ok(())
}
