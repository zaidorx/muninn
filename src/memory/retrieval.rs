use anyhow::Result;
use chrono::{NaiveDateTime, TimeZone};
use chrono_tz::America::Toronto;
use tracing::{debug, warn};

use crate::embedding::EmbeddingClient;
use crate::llm::Message;

use super::extraction::is_similar;
use super::store::{MemoryRecord, MemoryStore, TimestampedMessage};

/// Everything the LLM needs for one response.
#[derive(Debug)]
pub struct ContextBundle {
    /// Recent conversation messages (oldest first), with timestamps in content.
    pub recent_messages: Vec<Message>,
    /// Relevant extracted memories to inject.
    pub memories: Vec<String>,
    /// Summary of older messages that aged out of the recent window.
    pub conversation_summary: Option<String>,
    /// If set, a summary needs to be generated covering messages before this ID.
    /// Used to trigger async summary generation.
    pub summary_needed_before: Option<i64>,
}

/// Build a ContextBundle for the current message.
///
/// 1. Fetch last N messages from this channel
/// 2. Check for older messages → load cached conversation summary
/// 3. Hybrid search (FTS5 + vector) or FTS5-only if embeddings unavailable
/// 4. Touch retrieved memories (bump access_count)
pub async fn build_context(
    store: &MemoryStore,
    peer_store: Option<&MemoryStore>,
    embedder: Option<&EmbeddingClient>,
    channel_id: &str,
    sender: &str,
    user_message: &str,
    recent_limit: usize,
    memory_limit: usize,
    clear_after: Option<&str>,
) -> Result<ContextBundle> {
    // 1. Recent conversation history (with timestamps), filtered by clear marker.
    //    CHANNEL-scoped, NOT topic-scoped: the short-term replay buffer is the
    //    last N messages in this channel regardless of topic, so a topic switch
    //    mid-conversation never drops what was just said (the original design
    //    decision — a flat last-N window per transport). topic_id still tags
    //    messages at insert time and organizes long-term memory; it no longer
    //    gates the conversational window. Channel-wide retrieval naturally
    //    includes any room-root heartbeat alerts that fall in the window, so the
    //    old topic-compensating alert merge is no longer needed.
    let raw_messages = store
        .get_recent_messages(channel_id, None, recent_limit, clear_after)
        .await?;
    let recent_messages = format_timestamped_messages(&raw_messages);

    // 2. Check if there are older messages beyond the recent window (channel-wide,
    //    matching the recent window above so the summary covers what aged out).
    let (conversation_summary, summary_needed_before) = if let Some(first_msg) = raw_messages.first() {
        let total = store
            .count_topic_messages(channel_id, None, clear_after)
            .await
            .unwrap_or(0);
        if total > recent_limit as i64 {
            let first_id = first_msg.id;
            match store.get_conversation_summary(channel_id, None).await {
                Ok(Some((summary, last_id))) if last_id >= first_id - 1 => {
                    // Summary is up to date
                    debug!("Using cached conversation summary ({} chars)", summary.len());
                    (Some(summary), None)
                }
                Ok(Some((summary, _last_id))) => {
                    // Summary exists but is stale — use it, but request refresh
                    debug!("Stale conversation summary, using cached + requesting refresh");
                    (Some(summary), Some(first_id))
                }
                _ => {
                    // No summary yet — request generation
                    debug!("{} messages beyond context window, requesting summary generation",
                        total - recent_limit as i64);
                    (None, Some(first_id))
                }
            }
        } else {
            (None, None)
        }
    } else {
        (None, None)
    };

    // 2. Search memories scoped to this user — hybrid if embeddings available
    let user_id = Some(sender);
    let embedding = if let Some(embedder) = embedder {
        embedder.embed(user_message).await.ok()
    } else {
        None
    };

    let memory_records = if let Some(ref emb) = embedding {
        debug!("Hybrid search: FTS5 + vector ({}-dim)", emb.len());
        store
            .search_memories_hybrid(user_message, user_id, emb, memory_limit)
            .await?
    } else {
        store.search_memories_fts(user_message, user_id, memory_limit).await?
    };

    // Always inject high-importance memories (identity, key infrastructure)
    // These appear in context regardless of search relevance
    let pinned = store.get_pinned_memories(Some(sender), 0.8).await.unwrap_or_default();
    let search_ids: std::collections::HashSet<i64> = memory_records.iter().map(|r| r.id).collect();

    // Also search peer database (read-only) for shared knowledge
    let peer_records = if let Some(peer) = peer_store {
        let peer_limit = memory_limit.min(3); // cap peer memories to avoid flooding
        let result = if let Some(ref emb) = embedding {
            peer.search_memories_hybrid(user_message, user_id, emb, peer_limit).await
        } else {
            peer.search_memories_fts(user_message, user_id, peer_limit).await
        };
        match result {
            Ok(records) => {
                if !records.is_empty() {
                    debug!("Peer DB: found {} shared memories", records.len());
                }
                records
            }
            Err(e) => {
                warn!("Peer memory search failed: {e}");
                Vec::new()
            }
        }
    } else {
        Vec::new()
    };

    let mut all_records = memory_records;
    for p in pinned {
        if !search_ids.contains(&p.id) {
            all_records.push(p);
        }
    }
    for p in peer_records {
        if !search_ids.contains(&p.id) {
            all_records.push(p);
        }
    }

    // Graph augmentation: follow 1-hop links from retrieved memories
    if !all_records.is_empty() {
        let primary_ids: Vec<i64> = all_records.iter().map(|r| r.id).collect();
        match store.get_linked_memory_ids(&primary_ids, 3).await {
            Ok(linked_ids) => {
                for lid in linked_ids {
                    if let Ok(Some(record)) = store.get_memory_by_id(lid).await {
                        all_records.push(record);
                    }
                }
                if all_records.len() > primary_ids.len() {
                    debug!(
                        "Graph augmentation: {} primary + {} linked memories",
                        primary_ids.len(),
                        all_records.len() - primary_ids.len()
                    );
                }
            }
            Err(e) => {
                warn!("Graph augmentation failed: {e}");
            }
        }
    }

    // Filter out episode memories — they're conversation recaps, not facts
    all_records.retain(|r| r.category != "episode");

    // Deduplicate retrieved memories: if two are very similar, keep the stronger one
    all_records = dedup_retrieved(all_records);

    // Touch all retrieved memories so access_count/last_accessed stay current
    let timestamps = if !all_records.is_empty() {
        let ids: Vec<i64> = all_records.iter().map(|r| r.id).collect();
        store.touch_memories(&ids).await?;
        debug!("Retrieved {} memories for context", all_records.len());
        // Fetch created_at for the dedup'd set so format_memories can stamp
        // each bullet with a relative-age label. One batch query, ~50 ids max.
        store.get_memory_timestamps(&ids).await.unwrap_or_default()
    } else {
        std::collections::HashMap::new()
    };

    let memories = format_memories(&all_records, &timestamps);

    Ok(ContextBundle {
        recent_messages,
        memories,
        conversation_summary,
        summary_needed_before,
    })
}

/// Format timestamped messages into LLM Messages.
/// Only user messages get timestamps — assistant messages stay clean
/// so the model doesn't mimic the timestamp prefix in its replies.
fn format_timestamped_messages(messages: &[TimestampedMessage]) -> Vec<Message> {
    messages
        .iter()
        .map(|m| {
            let content = if m.role == "user" {
                let prefix = format_timestamp(&m.created_at);
                format!("({prefix}) {}", m.content)
            } else if m.source == "heartbeat" {
                // Tag non-conversational messages so the LLM doesn't mistake them
                // for its own prior replies. The system prompt explains the tag.
                format!("[automated health alert] {}", m.content)
            } else {
                m.content.clone()
            };
            Message {
                role: m.role.clone(),
                content,
                reasoning_content: None,
                tool_calls: m.tool_calls.clone(),
                tool_call_id: m.tool_call_id.clone(),
            }
        })
        .collect()
}

/// Parse UTC ISO timestamp and format as "Sat, Apr 5, 2026 at 9:14 PM" in Eastern time.
fn format_timestamp(iso: &str) -> String {
    NaiveDateTime::parse_from_str(iso, "%Y-%m-%dT%H:%M:%S%.fZ")
        .map(|utc_naive| {
            let utc_dt = chrono::Utc.from_utc_datetime(&utc_naive);
            let local_dt = utc_dt.with_timezone(&Toronto);
            local_dt.format("%a, %b %-d, %Y at %-I:%M %p").to_string()
        })
        .unwrap_or_else(|_| iso.to_string())
}

fn format_memories(
    records: &[MemoryRecord],
    timestamps: &std::collections::HashMap<i64, String>,
) -> Vec<String> {
    let now = chrono::Utc::now();
    records
        .iter()
        .map(|r| match timestamps.get(&r.id) {
            Some(iso) => {
                let age = relative_age(iso, now);
                format!("[{age}] {}", r.content)
            }
            None => r.content.clone(),
        })
        .collect()
}

/// Render a memory's `created_at` as a coarse relative-age tag like
/// `5m ago` / `3h ago` / `2d ago` / `4w ago` / `7mo ago` / `2y ago`.
/// Coarse on purpose — the LLM needs a recency *signal*, not precision.
/// Unparseable input falls back to "?" so the bullet still renders.
fn relative_age(iso: &str, now: chrono::DateTime<chrono::Utc>) -> String {
    let parsed = NaiveDateTime::parse_from_str(iso, "%Y-%m-%dT%H:%M:%S%.fZ")
        .map(|nd| chrono::Utc.from_utc_datetime(&nd));
    let dt = match parsed {
        Ok(t) => t,
        Err(_) => return "?".to_string(),
    };
    let secs = (now - dt).num_seconds().max(0);
    if secs < 60 {
        "just now".to_string()
    } else if secs < 3600 {
        format!("{}m ago", secs / 60)
    } else if secs < 86_400 {
        format!("{}h ago", secs / 3600)
    } else if secs < 7 * 86_400 {
        format!("{}d ago", secs / 86_400)
    } else if secs < 30 * 86_400 {
        format!("{}w ago", secs / (7 * 86_400))
    } else if secs < 365 * 86_400 {
        format!("{}mo ago", secs / (30 * 86_400))
    } else {
        format!("{}y ago", secs / (365 * 86_400))
    }
}

/// Remove near-duplicate memories from the retrieved set.
/// When two memories have Jaccard similarity > 0.5, keep the one with higher importance * strength.
fn dedup_retrieved(records: Vec<MemoryRecord>) -> Vec<MemoryRecord> {
    if records.len() < 2 {
        return records;
    }

    let mut drop_indices = std::collections::HashSet::new();

    for i in 0..records.len() {
        if drop_indices.contains(&i) {
            continue;
        }
        for j in (i + 1)..records.len() {
            if drop_indices.contains(&j) {
                continue;
            }
            if is_similar(&records[i].content, &records[j].content) {
                // Keep the one with higher importance * strength
                let score_i = records[i].importance * records[i].strength;
                let score_j = records[j].importance * records[j].strength;
                if score_i >= score_j {
                    drop_indices.insert(j);
                } else {
                    drop_indices.insert(i);
                    break; // i is dropped, no need to compare further
                }
            }
        }
    }

    if !drop_indices.is_empty() {
        debug!("Deduped {} redundant memories from retrieval", drop_indices.len());
    }

    records
        .into_iter()
        .enumerate()
        .filter(|(idx, _)| !drop_indices.contains(idx))
        .map(|(_, r)| r)
        .collect()
}
