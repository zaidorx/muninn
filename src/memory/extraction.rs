use std::sync::Arc;

use anyhow::Result;
use once_cell::sync::Lazy;
use regex::Regex;
use serde::Deserialize;
use tokio::sync::mpsc;
use tracing::{debug, error, info, warn};

use crate::embedding::EmbeddingClient;
use crate::llm::LlmClient;

use super::store::MemoryStore;

/// A completed exchange to extract memories from.
pub struct ExtractionJob {
    pub channel_id: String,
    pub sender: String,
    pub user_message: String,
    pub assistant_reply: String,
}

const EXTRACTION_PROMPT: &str = r#"You are a memory extraction system. Extract atomic facts from a conversation exchange.

RULES:
1. Each fact MUST be under 20 words. If longer, split into separate facts.
2. Attribute facts to the user by name: "Alex prefers X" NOT "The user prefers X".
3. Extract ONLY new info not already in existing memories (listed below).
4. Extract facts about the USER or the WORLD — never about what happened in the conversation.
5. Do NOT extract what the assistant did, failed to do, or how the conversation went.
6. Do NOT extract greetings, pleasantries, or assistant capabilities.
7. Do NOT extract derived info (ages, durations) — only source facts (dates, values).
8. Consolidate related facts into one entry when possible.
9. Do NOT extract NETWORK or HOST-INVENTORY facts: IP addresses, ports, VLANs, hostnames, host hardware specs (RAM/disk/CPU/containers), service-to-port mappings, port-scan results, or online/offline/uptime status. A dedicated network-map file owns these — duplicating them as memories just creates stale noise (a scanned "host is offline" or "open ports" snapshot is wrong by tomorrow). The EXPLICIT REMEMBER rule below still wins ONLY if the user directly says to remember a specific network fact.

EXPLICIT REMEMBER — HIGHEST PRIORITY:
When the user says "remember", "don't forget", "keep in mind", or "note that" — they are giving you a DIRECT instruction to store a fact. ALWAYS extract it with importance >= 0.8. Examples:
- User: "remember, it is your VM" → {"content": "The VM at .20.10 belongs to the assistant", "importance": 0.8, "scope": "global"}
- User: "don't forget I prefer dark mode" → {"content": "Alex prefers dark mode", "importance": 0.8, "scope": "personal"}
- User: "keep in mind that Odin needs all 4 GPUs" → {"content": "Odin requires all 4 GPUs for the 122B model", "importance": 0.8, "scope": "global"}

CORRECTIONS — CRITICAL:
When the user says you're wrong, corrects a detail, or uses phrases like "wrong", "not that", "actually", "no, it's", "you have the wrong" — you MUST:
- Extract the corrected fact
- Include the "corrects" field with a substring from the WRONG existing memory so it gets archived
- If the wrong memory is in the existing memories list, use words from it

GOOD examples (atomic facts):
- "Alex prefers FastAPI over Flask"
- "Sam, Alex's partner, was born March 3, 1985"
- "Alex's standing desk is in the basement"
- "Alex manages the Crystalline portal project"

BAD examples (NEVER extract these):
- "Despite repeated requests, the assistant was unable to retrieve a weather forecast" (narrative)
- "Network connectivity was restored but Nginx proxy issues persisted" (session recap)
- "The user and assistant discussed VLAN routing and resolved the issue" (conversation topic)
- "The assistant confirmed it can provide weather data and retrieved forecasts" (what assistant did)
- "Port 2380 on host.example is etcd peer/server" (port-scan result — network map owns this, rule 9)
- "odin is offline, no response on port 22" (transient host status, wrong tomorrow — rule 9)
- "Coabai-05 has 15 Gi RAM and runs 22 Docker containers" (host inventory — rule 9)

Importance: 1.0=identity, 0.8=strong prefs/locations/jobs, 0.6=project details, 0.4=minor mentions, 0.2=trivial/temporary

Scope:
- "personal": About this user — preferences, relationships, opinions
- "room": Shared channel knowledge — team decisions, group plans
- "global": Technical facts useful everywhere — configs, tools, conventions (NOT network topology / host inventory — see rule 9)

Return ONLY a JSON array:
[{"content": "atomic fact under 20 words", "category": "fact|preference|event|general", "importance": 0.0-1.0, "scope": "personal|room|global", "corrects": "substring of wrong memory or null"}]

Return [] if nothing new."#;

#[derive(Deserialize, Debug)]
pub(crate) struct ExtractedFact {
    pub(crate) content: String,
    pub(crate) category: String,
    pub(crate) importance: f64,
    #[serde(default = "default_scope")]
    pub(crate) scope: String,
    /// If this fact corrects an existing memory, a substring to find and archive it.
    #[serde(default)]
    pub(crate) corrects: Option<String>,
}

fn default_scope() -> String {
    "personal".to_string()
}

/// Spawn the background extraction worker. Returns the sender to enqueue jobs.
pub fn spawn_worker(
    store: Arc<MemoryStore>,
    llm: Arc<LlmClient>,
    embedder: Option<Arc<EmbeddingClient>>,
) -> mpsc::Sender<ExtractionJob> {
    let (tx, mut rx) = mpsc::channel::<ExtractionJob>(64);

    tokio::spawn(async move {
        info!("Memory extraction worker started");
        while let Some(job) = rx.recv().await {
            if let Err(e) = process_job(&store, &llm, embedder.as_deref(), &job).await {
                error!("Memory extraction failed: {e:?}");
            }
        }
        info!("Memory extraction worker stopped");
    });

    tx
}

async fn process_job(
    store: &MemoryStore,
    llm: &LlmClient,
    embedder: Option<&EmbeddingClient>,
    job: &ExtractionJob,
) -> Result<()> {
    // Extract a display name from the Matrix user ID (@name:server -> name)
    let display_name = job
        .sender
        .strip_prefix('@')
        .and_then(|s| s.split(':').next())
        .unwrap_or(&job.sender);

    // Fetch only memories relevant to this exchange, scoped to this user
    let related = store
        .search_memories_fts(&job.user_message, Some(&job.sender), 10)
        .await?;
    let existing_section = if related.is_empty() {
        String::from("No related memories stored yet.")
    } else {
        let mut s = String::from("Related existing memories:\n");
        for m in &related {
            s.push_str(&format!("- {}\n", m.content));
        }
        s
    };

    let user_input = format!(
        "User's name: {display_name}\nUser's ID: {}\n\n{existing_section}\n---\nNew exchange:\n{display_name}: {}\nAssistant: {}",
        job.sender, job.user_message, job.assistant_reply
    );

    debug!("Extracting memories from exchange in {}", job.channel_id);

    let response = llm
        .chat_with_system(EXTRACTION_PROMPT, &user_input)
        .await?;

    let facts = parse_extraction_response(&response);

    if facts.is_empty() {
        debug!("No memories extracted from exchange");
        return Ok(());
    }

    info!("Extracted {} memories from exchange", facts.len());

    persist_facts(store, embedder, &job.channel_id, &job.sender, &facts, "co_extracted").await?;

    Ok(())
}

/// Persist a batch of extracted/consolidated facts into the memory store.
///
/// Shared by the per-exchange extraction worker and the nightly dream
/// consolidation pass. For each fact: archive any memory it explicitly
/// `corrects`, dedup against existing memories (Jaccard then vector cosine,
/// updating the match instead of duplicating), otherwise insert it; then embed
/// the new/updated row. Co-occurring memories from one batch are linked with
/// `link_type` so the retrieval graph can fan out from any of them.
///
/// `user_scope` is the user_id that personal-scoped facts are attributed to and
/// the scope used when searching for correction/dedup candidates.
pub(crate) async fn persist_facts(
    store: &MemoryStore,
    embedder: Option<&EmbeddingClient>,
    channel_id: &str,
    user_scope: &str,
    facts: &[ExtractedFact],
    link_type: &str,
) -> Result<Vec<i64>> {
    let mut batch_ids: Vec<i64> = Vec::new();

    for fact in facts {
        // Handle corrections: archive memories that this fact explicitly corrects
        if let Some(corrects) = &fact.corrects {
            if !corrects.is_empty() {
                // A user correction in a live exchange (not maintenance
                // consolidation) is the strongest failure signal — flag the run
                // that preceded it so `!failures` and the review pass see it.
                if link_type == "co_extracted" {
                    if let Err(e) = store.mark_last_run_corrected(channel_id).await {
                        debug!("mark_last_run_corrected failed: {e}");
                    }
                }
                let to_archive = store
                    .search_memories_fts(corrects, Some(user_scope), 10)
                    .await?;
                for mem in &to_archive {
                    if mem.content.to_lowercase().contains(&corrects.to_lowercase()) {
                        info!("Archiving corrected memory #{}: {}", mem.id, &mem.content[..mem.content.len().min(80)]);
                        store.archive_memory(mem.id).await?;
                    }
                }
            }
        }

        // Search for similar existing memories
        let candidates = store
            .search_memories_fts(&fact.content, Some(user_scope), 5)
            .await?;

        // Try to find a match to update rather than duplicate
        let mut updated = false;
        let mut memory_id: Option<i64> = None;
        for existing_mem in &candidates {
            if is_similar(&existing_mem.content, &fact.content) {
                debug!(
                    "Updating existing memory {} (similar to new extraction)",
                    existing_mem.id
                );
                // Keep the newer content (likely more complete); take max importance
                let importance = fact.importance.max(existing_mem.importance);
                store
                    .update_memory(existing_mem.id, &fact.content, importance)
                    .await?;
                memory_id = Some(existing_mem.id);
                updated = true;
                break;
            }
        }

        // Second-pass dedup: vector similarity catches semantic duplicates that Jaccard misses
        if !updated {
            if let Some(embedder) = embedder {
                if let Ok(new_vec) = embedder.embed(&fact.content).await {
                    for existing_mem in &candidates {
                        if let Ok(Some(existing_vec)) = store.get_embedding(existing_mem.id).await {
                            let cosine = cosine_similarity(&new_vec, &existing_vec);
                            if cosine > 0.80 {
                                debug!(
                                    "Updating memory {} (cosine {:.2} semantic duplicate)",
                                    existing_mem.id, cosine
                                );
                                let importance = fact.importance.max(existing_mem.importance);
                                store
                                    .update_memory(existing_mem.id, &fact.content, importance)
                                    .await?;
                                memory_id = Some(existing_mem.id);
                                updated = true;
                                break;
                            }
                        }
                    }
                }
            }
        }

        if !updated {
            // Personal memories belong to the user; room/global memories have no user_id
            let mem_user_id = if fact.scope == "personal" {
                Some(user_scope)
            } else {
                None
            };
            let id = store
                .insert_memory(
                    Some(channel_id),
                    mem_user_id,
                    &fact.content,
                    &fact.category,
                    fact.importance,
                    &fact.scope,
                )
                .await?;
            memory_id = Some(id);
            debug!("Stored new memory: {}", fact.content);
        }

        // Generate embedding for the new/updated memory
        if let (Some(id), Some(embedder)) = (memory_id, embedder) {
            match embedder.embed(&fact.content).await {
                Ok(vec) => {
                    if let Err(e) = store.upsert_embedding(id, &vec).await {
                        warn!("Failed to store embedding for memory {id}: {e}");
                    }
                }
                Err(e) => {
                    warn!("Failed to embed memory {id}: {e}");
                }
            }
        }

        if let Some(id) = memory_id {
            batch_ids.push(id);
        }
    }

    // Link co-occurring memories from this batch to each other
    if batch_ids.len() >= 2 {
        let mut links: Vec<(i64, i64, &str, f64)> = Vec::new();
        for i in 0..batch_ids.len() {
            for j in (i + 1)..batch_ids.len() {
                links.push((batch_ids[i], batch_ids[j], link_type, 1.0));
            }
        }
        if let Err(e) = store.insert_links_batch(&links).await {
            warn!("Failed to create {link_type} links: {e}");
        } else {
            debug!("Created {} {link_type} links", links.len());
        }
    }

    Ok(batch_ids)
}

pub(crate) fn parse_extraction_response(response: &str) -> Vec<ExtractedFact> {
    let cleaned = response
        .trim()
        .trim_start_matches("```json")
        .trim_start_matches("```")
        .trim_end_matches("```")
        .trim();

    match serde_json::from_str::<Vec<ExtractedFact>>(cleaned) {
        Ok(facts) => facts
            .into_iter()
            .filter(|f| !f.content.is_empty() && f.importance > 0.0)
            .filter(|f| {
                // Deterministic backstop for prompt rules 4–6: even a strong
                // model occasionally emits transient playback state or
                // conversation/assistant-action recap. Drop it here so it never
                // reaches the store, regardless of which model did extraction.
                if is_ephemeral_or_narrative(&f.content) {
                    debug!("Dropping ephemeral/narrative fact: {}", f.content);
                    return false;
                }
                // Backstop for rule 9 (network/host inventory lives in the
                // network-map file, not memory). Two layers:
                //   1. Scan/status/inventory FORMS ("port N on …", "is offline",
                //      "up N days", "open ports", "N Gi RAM", "Docker containers")
                //      are never durable — dropped unconditionally.
                //   2. Bare IP/VLAN topology ("Odin is at odin") is
                //      dropped only when auto-extracted (importance < 0.8), so a
                //      deliberate "remember <a network fact>" (importance >= 0.8,
                //      per the EXPLICIT REMEMBER rule) still survives.
                if is_transient_infra(&f.content) {
                    debug!("Dropping transient infra/scan fact: {}", f.content);
                    return false;
                }
                if f.importance < 0.8 && mentions_ip_or_vlan(&f.content) {
                    debug!("Dropping auto-extracted network topology fact: {}", f.content);
                    return false;
                }
                true
            })
            .collect(),
        Err(e) => {
            warn!("Failed to parse extraction response: {e}");
            debug!("Raw response: {response}");
            Vec::new()
        }
    }
}

/// True if a fact is transient device/playback state, conversation narrative,
/// or assistant-action recap — the classes the extraction prompt forbids
/// (rules 4–6: facts about the user/world only; never what happened in the
/// conversation or what the assistant did). A weak extractor model still emits
/// these ("Cake is playing on Zeus", "the assistant failed to…"), so this is a
/// model-independent reject filter applied to every extracted fact.
///
/// Tuned to be conservative: it keeps durable corrections that merely *mention*
/// the assistant (e.g. "The assistant's host is named Muninn, not Zeus") and
/// taste facts that mention skipping ("…dislikes 'X' — skip it in future"),
/// while dropping the now-playing/volume/"the assistant did X" noise.
pub(crate) fn is_ephemeral_or_narrative(content: &str) -> bool {
    let c = content.to_lowercase();

    // Transient now-playing / device state — never a durable fact.
    const EPHEMERAL: &[&str] = &[
        "is playing",
        "is now playing",
        "now playing",
        "currently playing",
        "was playing",
        "% volume",
        "mode is active",
        "is active on",
        "stopped the music",
        "stopped playing",
        "paused the",
    ];
    // Conversation topic + assistant-action recap (rules 4 & 5). Match
    // assistant-DID phrasings rather than a bare "the assistant" so legitimate
    // corrections about the assistant survive.
    const NARRATIVE: &[&str] = &[
        "the assistant successfully",
        "the assistant failed",
        "the assistant confirmed",
        "the assistant requested",
        "the assistant attempted",
        "the assistant was unable",
        "the assistant could not",
        "the assistant downloaded",
        "the assistant stopped",
        "the user and assistant",
        "user and assistant",
        " discussed ",
        "the user requested",
        "the user clarified",
        "the user managed",
        "the user asked",
        "after correcting",
        "successfully requested",
        "successfully stopped",
        "successfully executed",
        "failed to",
        "attempted to",
        "did not play",
        "repeatedly skipped",
        "skipped the current",
    ];

    EPHEMERAL.iter().any(|p| c.contains(p)) || NARRATIVE.iter().any(|p| c.contains(p))
}

/// True if a fact is a transient network/host scan, status, or inventory
/// snapshot — the rule-9 class that belongs in the network-map file, never in
/// memory. These are immortal noise otherwise (they're "true" so consolidation
/// won't merge them, never contradicted so the dream won't archive them, and
/// re-surfaced often enough that decay never reaches them).
///
/// FORM-based and unconditional (fires regardless of importance), because a
/// scanned "host is offline" / "open ports" / "N Gi RAM" snapshot is wrong by
/// tomorrow even if the model rated it important. Deliberately does NOT match
/// durable service facts a user states ("Zeus runs the gateway on port 8080"):
/// the scan signature is *port-first* ("port N on H is …"), not service-first.
pub(crate) fn is_transient_infra(content: &str) -> bool {
    static SCAN_RE: Lazy<Regex> = Lazy::new(|| {
        Regex::new(
            // port-scan port→service mapping ("port 2380 on …"), uptime ("up 22
            // days"), and Frigate-style "N open ports".
            r"(?i)\bport\s+\d+\s+on\b|\bup\s+\d+\s+days?\b|\b\d+\s+open\s+ports?\b",
        )
        .expect("valid scan regex")
    });

    let c = content.to_lowercase();
    const INFRA: &[&str] = &[
        "is offline",
        "is online",
        "is unreachable",
        "no response on",
        "not responding",
        "open ports",
        "open port ",
        " gi ram",
        " gi swap",
        " gi disk",
        " gi nvme",
        "nvme disk",
        "-core cpu",
        "docker container",
        "zfs pool",
        "unmounted as spares",
    ];
    INFRA.iter().any(|p| c.contains(p)) || SCAN_RE.is_match(content)
}

/// True if a fact contains an IPv4 address or a "VLAN N" reference — bare
/// network topology. Used only with an importance gate (auto-extracted facts),
/// so an explicit "remember the VM at 10.0.0.5 is yours" (importance >= 0.8)
/// still survives.
pub(crate) fn mentions_ip_or_vlan(content: &str) -> bool {
    static IP_VLAN_RE: Lazy<Regex> = Lazy::new(|| {
        // Matches a full IPv4 and a partial/redacted dotted-quad ("192.168.30.x"),
        // plus the bare "vlan" keyword (a fact naming a VLAN is topology). The IP
        // form needs ≥3 dotted octets then any token, so plain dates/decimals
        // ("May 30, 1972", "3.5") don't trip it.
        Regex::new(r"(?i)\b\d{1,3}(?:\.\d{1,3}){2}\.\w+\b|\bvlan\b").expect("valid ip/vlan regex")
    });
    IP_VLAN_RE.is_match(content)
}

/// Word-overlap similarity check (Jaccard).
/// Threshold lowered to 0.35 to catch more duplicates like
/// "Sam's birthday is March 3" vs "Sam was born on March 3, 1985".
pub(crate) fn is_similar(a: &str, b: &str) -> bool {
    let normalize = |s: &str| -> std::collections::HashSet<String> {
        s.to_lowercase()
            .split_whitespace()
            .map(|w| w.trim_matches(|c: char| !c.is_alphanumeric()).to_string())
            .filter(|w| w.len() >= 3)
            .collect()
    };

    let words_a = normalize(a);
    let words_b = normalize(b);

    if words_a.is_empty() || words_b.is_empty() {
        return false;
    }

    let intersection = words_a.intersection(&words_b).count();
    let union = words_a.union(&words_b).count();

    let similarity = intersection as f64 / union as f64;
    similarity > 0.35
}

/// Cosine similarity between two embedding vectors.
fn cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
    let dot: f64 = a.iter().zip(b.iter()).map(|(x, y)| *x as f64 * *y as f64).sum();
    let norm_a: f64 = a.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
    let norm_b: f64 = b.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
    if norm_a == 0.0 || norm_b == 0.0 {
        return 0.0;
    }
    dot / (norm_a * norm_b)
}

#[cfg(test)]
mod tests {
    use super::{
        is_ephemeral_or_narrative, is_transient_infra, mentions_ip_or_vlan,
        parse_extraction_response,
    };

    #[test]
    fn drops_transient_playback_state() {
        for s in [
            "\"Cake\" by Idina Menzel is playing on Zeus.",
            "\"Mi historia entre tus dedos\" by Mario Bautista is playing on Zeus.",
            "Zeus is playing at 80% volume.",
            "DJ mode is active on Zeus.",
        ] {
            assert!(is_ephemeral_or_narrative(s), "should drop: {s}");
        }
    }

    #[test]
    fn drops_conversation_and_assistant_recap() {
        for s in [
            "The user repeatedly skipped the current song on the media_player.zeus_desk device.",
            "The assistant successfully requested and downloaded Snakes on a Plane.",
            "The assistant failed to successfully execute the request to play random music.",
            "The music on the Zeus device was successfully stopped.",
            "The user requested to stop the bar and music, and the assistant confirmed it stopped the music.",
            "The user and assistant discussed the musical legacy of Omara Portuondo.",
            "alice attempted to play music but it did not play.",
            "The user managed their music library by skipping a track and favoriting a song.",
        ] {
            assert!(is_ephemeral_or_narrative(s), "should drop: {s}");
        }
    }

    #[test]
    fn keeps_durable_facts() {
        // Taste, preferences, infra, and corrections that mention the assistant
        // or skipping must survive.
        for s in [
            "@alice:matrix.example.com dislikes the song \"Pensamiento\" by Omara Portuondo — skip it in future.",
            "Alex dislikes the song 'Mamacita' by Lil Yachty",
            "Alex wants Zeus and bar speakers grouped together",
            "The assistant's host is named Muninn, not Zeus.",
            "Zeus is Alex's Ubuntu workstation with triple monitors",
            "Zeus runs the gateway on port 8080 and the assistant service",
            "Available speakers include pc, zeus, pixel 6a, kitchen, deck, office, bar.",
        ] {
            assert!(!is_ephemeral_or_narrative(s), "should keep: {s}");
        }
    }

    #[test]
    fn drops_transient_infra_scans() {
        // Real samples from the network-mapping sessions that polluted memory.
        for s in [
            "Port 2380 on host.example is etcd peer/server",
            "Port 9100 on host.example is Prometheus Node Exporter",
            "odin is offline — no response on any of the expected ports (5080, 9090, 22)",
            "media-host has 31 open ports including Frigate, Valhalla, and Samba.",
            "Coabai-05 runs Ubuntu 24.04 LTS, up 22 days",
            "Coabai-05 has 15 Gi RAM and 2 Gi swap.",
            "Coabai-05 has a 234 Gi NVMe disk.",
            "Coabai-05 runs 22 Docker containers including Nextcloud AIO",
            "Coabai-05 has ZFS pool tank (10.9 TB, 8.4 TB free) with 9 datasets",
            "Coabai-05 has 6x1.8 TB HDDs unmounted as spares",
        ] {
            assert!(is_transient_infra(s), "should drop as transient infra: {s}");
        }
    }

    #[test]
    fn keeps_durable_service_facts_in_infra_filter() {
        // The infra filter must NOT swallow durable, user-stated facts. Note the
        // scan signature is port-FIRST ("port N on …"); a service-first
        // "runs … on port N" is durable and survives.
        for s in [
            "Zeus runs the gateway on port 8080 and the assistant service",
            "Available speakers include pc, zeus, pixel 6a, kitchen, deck, office, bar.",
            "Alex prefers FastAPI over Flask",
            "Alex was born on May 30, 1972",
        ] {
            assert!(!is_transient_infra(s), "should keep: {s}");
        }
    }

    #[test]
    fn detects_ip_and_vlan() {
        for s in [
            "Odin is at 192.168.1.40",
            "Alex's network includes a VLAN at 192.168.30.x",
            "VLAN 99 is the Main LAN",
        ] {
            assert!(mentions_ip_or_vlan(s), "should detect topology: {s}");
        }
        for s in ["Alex prefers FastAPI over Flask", "Zeus runs the gateway on port 8080"] {
            assert!(!mentions_ip_or_vlan(s), "should not flag: {s}");
        }
    }

    #[test]
    fn parse_filter_gates_topology_by_importance() {
        // Auto-extracted bare topology (importance < 0.8) is dropped; a
        // deliberate "remember <network fact>" (importance >= 0.8) survives.
        let json = r#"[
            {"content":"Odin is at 192.168.1.40","category":"fact","importance":0.6,"scope":"global"},
            {"content":"The testbed VM at 10.0.0.5 belongs to the assistant","category":"fact","importance":0.8,"scope":"global"},
            {"content":"Alex prefers FastAPI over Flask","category":"preference","importance":0.6,"scope":"personal"}
        ]"#;
        let kept: Vec<String> = parse_extraction_response(json)
            .into_iter()
            .map(|f| f.content)
            .collect();
        assert_eq!(kept.len(), 2, "got: {kept:?}");
        assert!(kept.iter().any(|c| c.contains("testbed VM")), "explicit-remember IP kept");
        assert!(kept.iter().any(|c| c.contains("FastAPI")), "non-network fact kept");
        assert!(!kept.iter().any(|c| c.contains("Odin is at")), "auto topology dropped");
    }
}
