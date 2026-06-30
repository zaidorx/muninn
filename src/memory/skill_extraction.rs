//! Skill extraction worker — distills successful sub-agent trajectories into
//! reusable skills (procedural memory). Mirror of `memory/extraction.rs` but
//! operating on tool-call traces instead of user/assistant text.
//!
//! Flow:
//! 1. tools/agent.rs enqueues a SkillExtractionJob after a successful run that
//!    cleared the bar for "skill-worthy" (≥3 tool calls, no guard nudges, no
//!    MAX_*_ROUNDS hits, sub-agent returned a real text reply).
//! 2. This worker calls the LLM with EXTRACTION_PROMPT to distill a skill, or
//!    null if the trajectory is too trivial / too domain-specific.
//! 3. Dedup: Jaccard match on skill name → bump success_count on existing
//!    instead of inserting a duplicate.
//! 4. Embed via nomic-embed-text and upsert into vec_skills for KNN retrieval.

use std::sync::Arc;

use anyhow::Result;
use serde::Deserialize;
use serde_json::{json, Value};
use tokio::sync::mpsc;
use tracing::{debug, error, info, warn};

use crate::embedding::EmbeddingClient;
use crate::llm::LlmClient;

use super::store::MemoryStore;

/// One step in a sub-agent trajectory. args/output are pre-truncated by the
/// caller (~200 chars each) so the prompt stays compact even for big shell
/// outputs.
#[derive(Debug, Clone)]
pub struct TrajectoryStep {
    pub tool: String,
    pub args_summary: String,
    pub output_summary: String,
}

/// A completed sub-agent task to distill into a skill.
#[derive(Debug)]
pub struct SkillExtractionJob {
    pub channel_id: String,
    pub sender: String,
    pub task: String,
    pub trajectory: Vec<TrajectoryStep>,
    pub final_reply: String,
}

const EXTRACTION_PROMPT: &str = r#"You are a procedural-memory distillation system. Given a sub-agent trajectory (a task, the sequence of tool calls used, and the final reply), extract a REUSABLE SKILL or return null.

A reusable skill is a pattern that would help a future sub-agent solve a similar task more efficiently. It must:
- Generalize beyond this specific task (the same pattern would work for siblings of this task).
- Be non-trivial (more than calling a single tool with the obvious arguments).
- Be on-protocol (no security-bypass hacks, no shell-reimplementations of dedicated tools).

If the trajectory is too trivial, too domain-specific, or contains errors / dead-ends, return EXACTLY the JSON value `null`.

Otherwise return EXACTLY this shape:
{
  "name": "<short imperative phrase, 2-6 words, e.g. 'check basement light state'>",
  "when_to_use": "<one sentence describing when this skill applies>",
  "steps": [
    {"tool": "<tool name>", "why_used": "<brief, one-line justification>"},
    ...
  ],
  "tools_used": ["<distinct tool names in order of first use>"]
}

RULES:
- name: imperative, lowercase, no trailing punctuation. Describe what the skill DOES, not what it produces.
- when_to_use: a trigger description for the next sub-agent ("when the user asks about the state of any HA-controlled light"). Generalize from the specific task.
- steps: ordered, deduplicated to one entry per (tool, distinct purpose). Skip retries of the same call.
- why_used: explain the role of each step in the plan, not the literal arguments.
- Do NOT include the literal task text, exact arguments, or specific outputs — those are the trajectory, not the skill.
- Do NOT include `progress` or `memory_lookup` tool calls in steps — they're meta-tools used in nearly every trajectory.

Return ONLY the JSON object or the literal value `null`. No prose, no markdown."#;

#[derive(Deserialize, Debug)]
struct ExtractedSkill {
    name: String,
    when_to_use: String,
    steps: Vec<Value>,
    tools_used: Vec<String>,
}

/// Spawn the background skill-extraction worker. Returns the sender end of the
/// job queue. Pass `None` to disable (tools/agent.rs will then never enqueue).
pub fn spawn_worker(
    store: Arc<MemoryStore>,
    llm: Arc<LlmClient>,
    embedder: Option<Arc<EmbeddingClient>>,
) -> mpsc::Sender<SkillExtractionJob> {
    let (tx, mut rx) = mpsc::channel::<SkillExtractionJob>(64);
    tokio::spawn(async move {
        info!("Skill extraction worker started");
        // Backfill: re-embed any active skill that has no row in vec_skills.
        // After the v22→v23 migration wipes vec_skills, this is what re-populates
        // it with the new tools_used-aware embedding text. Subsequent startups
        // find vec_skills fully populated and this is a no-op (single SELECT).
        if let Some(embedder) = embedder.as_deref() {
            if let Err(e) = backfill_skill_embeddings(&store, embedder).await {
                warn!("Skill embedding backfill failed: {e:?}");
            }
        }
        while let Some(job) = rx.recv().await {
            if let Err(e) = process_job(&store, &llm, embedder.as_deref(), &job).await {
                error!("Skill extraction failed: {e:?}");
            }
        }
        info!("Skill extraction worker stopped");
    });
    tx
}

/// Re-embed any active skill missing a row in `vec_skills`. Idempotent —
/// after the first run all skills have embeddings and this is one SELECT.
/// Triggered by the v22→v23 migration which wipes vec_skills so the
/// `{name + when_to_use + tools_used}` text takes effect for the existing bank.
async fn backfill_skill_embeddings(
    store: &MemoryStore,
    embedder: &EmbeddingClient,
) -> Result<()> {
    let pending = store.list_skills_needing_embedding().await?;
    if pending.is_empty() {
        return Ok(());
    }
    info!("Skill embedding backfill: {} skill(s) need embedding", pending.len());
    for skill in &pending {
        // Same text shape as the new-skill path in process_job (see comment there).
        let tools_used: Vec<String> = serde_json::from_str(&skill.tools_used)
            .unwrap_or_default();
        let tools_line = tools_used.join(", ");
        let embed_text = format!(
            "{}\n{}\ntools: {}",
            skill.name, skill.when_to_use, tools_line
        );
        match embedder.embed(&embed_text).await {
            Ok(vec) => {
                if let Err(e) = store.upsert_skill_embedding(skill.id, &vec).await {
                    warn!("Failed to store embedding for skill {} during backfill: {e}", skill.id);
                } else {
                    debug!("Backfilled embedding for skill #{} \"{}\"", skill.id, skill.name);
                }
            }
            Err(e) => warn!("Failed to embed skill {} during backfill: {e}", skill.id),
        }
    }
    info!("Skill embedding backfill complete");
    Ok(())
}

async fn process_job(
    store: &MemoryStore,
    llm: &LlmClient,
    embedder: Option<&EmbeddingClient>,
    job: &SkillExtractionJob,
) -> Result<()> {
    // Build a compact human-readable trajectory for the prompt. The args/outputs
    // are already pre-truncated by the caller (see tools/agent.rs), so this is
    // purely formatting.
    //
    // Steps whose output starts with "BLOCKED" (safety classifier or perimeter
    // rejection from shell.rs) are filtered out — they're paths the agent
    // tried, got refused, and pivoted away from. Showing them to the
    // extraction LLM made it judge the trajectory "contains errors / dead-ends"
    // per its prompt and return null even when the surrounding work was clean
    // and reusable (2026-05-29 HA-health task: 6 successful tool calls + 1
    // BLOCKED token-inline curl produced no skill until this filter landed).
    // The successful path that survived is what should be distilled.
    let mut trajectory_md = String::new();
    let mut filtered_blocked = 0usize;
    for (i, step) in job.trajectory.iter().enumerate() {
        // Skip meta-tools the prompt explicitly tells us to drop.
        if step.tool == "progress" || step.tool == "memory_lookup" {
            continue;
        }
        // Skip steps the safety layer rejected. The agent recovered; the
        // extractor doesn't need to see the dead end.
        if step.output_summary.starts_with("BLOCKED") {
            filtered_blocked += 1;
            continue;
        }
        trajectory_md.push_str(&format!(
            "{}. {}\n   args: {}\n   output: {}\n",
            i + 1, step.tool, step.args_summary, step.output_summary
        ));
    }

    if trajectory_md.is_empty() {
        debug!("Skill extraction skipped: trajectory was all meta-tools or BLOCKED");
        return Ok(());
    }
    if filtered_blocked > 0 {
        debug!("Skill extraction: filtered {filtered_blocked} BLOCKED step(s) from trajectory");
    }

    let user_input = format!(
        "TASK:\n{}\n\nTRAJECTORY:\n{}\nFINAL REPLY:\n{}",
        job.task, trajectory_md, job.final_reply
    );

    debug!("Distilling skill from trajectory in {}", job.channel_id);

    let response = llm
        .chat_with_system(EXTRACTION_PROMPT, &user_input)
        .await?;

    let skill = match parse_extraction_response(&response) {
        Some(s) => s,
        None => {
            debug!("Skill extraction returned null (trajectory not skill-worthy)");
            return Ok(());
        }
    };

    // Dedup against existing active skills. Match → bump success_count instead
    // of inserting a near-duplicate (e.g. "check basement light state" arriving
    // when "check basement lights" already exists). Plus: if the new
    // trajectory used tools the existing skill's signature didn't capture
    // (e.g. skill #4 was originally "calculate"-only; later trajectories used
    // shell+curl), set-union them into the existing skill's tools_used and
    // re-embed so retrieval reflects the broader workflow shape over time.
    if let Some(existing) = store.find_similar_skill_by_name(&skill.name).await? {
        info!(
            "Skill dedup: trajectory matched existing skill #{} \"{}\" — bumping success_count",
            existing.id, existing.name
        );
        store.bump_skill_success(existing.id).await?;

        let existing_tools: Vec<String> = serde_json::from_str(&existing.tools_used)
            .unwrap_or_default();
        let mut merged: Vec<String> = existing_tools.clone();
        let mut added: Vec<String> = Vec::new();
        for t in &skill.tools_used {
            if !merged.iter().any(|x| x == t) {
                merged.push(t.clone());
                added.push(t.clone());
            }
        }
        if !added.is_empty() {
            let tools_json = serde_json::to_string(&merged)
                .unwrap_or_else(|_| "[]".to_string());
            if let Err(e) = store.update_skill_tools(existing.id, &tools_json).await {
                warn!("Failed to merge tools_used into skill {}: {e}", existing.id);
            } else {
                info!(
                    "Skill dedup: merged {} new tool(s) into skill #{} — added: [{}], now: [{}]",
                    added.len(), existing.id, added.join(", "), merged.join(", ")
                );
                // Re-embed with the new tools_line so the vector signature
                // reflects the broader workflow shape. Without this the
                // tools_used column drifts forward but the embedding stays
                // pinned to the original signature, defeating the merge.
                if let Some(embedder) = embedder {
                    let tools_line = merged.join(", ");
                    let embed_text = format!(
                        "{}\n{}\ntools: {}",
                        existing.name, existing.when_to_use, tools_line
                    );
                    match embedder.embed(&embed_text).await {
                        Ok(vec) => {
                            if let Err(e) = store.upsert_skill_embedding(existing.id, &vec).await {
                                warn!("Failed to re-embed skill {} after merge: {e}", existing.id);
                            }
                        }
                        Err(e) => warn!("Failed to embed skill {} after merge: {e}", existing.id),
                    }
                }
            }
        }
        return Ok(());
    }

    // Insert as a new skill.
    let steps_json = serde_json::to_string(&skill.steps).unwrap_or_else(|_| "[]".to_string());
    let tools_used_json =
        serde_json::to_string(&skill.tools_used).unwrap_or_else(|_| "[]".to_string());
    // Skills inherit user scope only when the trajectory is clearly user-specific;
    // for now we default to global. Personal-scoping can come later if needed.
    let scope = "global";
    let user_id = if scope == "personal" {
        Some(job.sender.as_str())
    } else {
        None
    };
    let id = store
        .insert_skill(
            &skill.name,
            &skill.when_to_use,
            &steps_json,
            &tools_used_json,
            scope,
            user_id,
        )
        .await?;
    info!("Stored new skill #{}: {} ({})", id, skill.name, skill.when_to_use);

    // Embed {name + when_to_use + tools_used} so KNN matches future tasks
    // against the action, the trigger description, AND the workflow shape.
    // Including tools_used was a 2026-05-29 change: previously the embedding
    // captured only the domain (e.g. "Frigate health"), which meant a task
    // worded around its mechanics ("run sqlite UPDATE on memories" / "ssh + scp
    // to a remote host") never matched any skill even when the underlying
    // tool sequence was a clear sibling. With the tools_used line, a task
    // mentioning sqlite/shell/ssh has a shot at matching skills that used the
    // same tools.
    if let Some(embedder) = embedder {
        let tools_line = skill.tools_used.join(", ");
        let embed_text = format!(
            "{}\n{}\ntools: {}",
            skill.name, skill.when_to_use, tools_line
        );
        match embedder.embed(&embed_text).await {
            Ok(vec) => {
                if let Err(e) = store.upsert_skill_embedding(id, &vec).await {
                    warn!("Failed to store embedding for skill {id}: {e}");
                }
            }
            Err(e) => warn!("Failed to embed skill {id}: {e}"),
        }
    }

    Ok(())
}

/// Parse the extraction LLM's response. Returns None for the literal value
/// `null` (skill-worthy negative), an empty result, or any parse failure —
/// all are "no skill captured" outcomes.
fn parse_extraction_response(response: &str) -> Option<ExtractedSkill> {
    let cleaned = response
        .trim()
        .trim_start_matches("```json")
        .trim_start_matches("```")
        .trim_end_matches("```")
        .trim();

    if cleaned.is_empty() || cleaned == "null" {
        return None;
    }

    // Pull the first balanced JSON object out — the model occasionally adds a
    // prose preamble despite the prompt.
    let json_str = match extract_json_object(cleaned) {
        Some(s) => s,
        None => return None,
    };

    match serde_json::from_str::<ExtractedSkill>(&json_str) {
        Ok(s) if !s.name.is_empty() && !s.when_to_use.is_empty() => Some(s),
        Ok(_) => None,
        Err(e) => {
            warn!("Failed to parse skill extraction: {e}");
            debug!("Raw response: {response}");
            None
        }
    }
}

/// Extract the first balanced `{...}` JSON object from a string. Lifted from
/// topic_classifier.rs in spirit; kept local to avoid coupling the modules.
fn extract_json_object(s: &str) -> Option<String> {
    let bytes = s.as_bytes();
    let start = bytes.iter().position(|&b| b == b'{')?;
    let mut depth = 0i32;
    let mut in_str = false;
    let mut escape = false;
    for (i, &b) in bytes.iter().enumerate().skip(start) {
        if in_str {
            if escape {
                escape = false;
            } else if b == b'\\' {
                escape = true;
            } else if b == b'"' {
                in_str = false;
            }
            continue;
        }
        match b {
            b'"' => in_str = true,
            b'{' => depth += 1,
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(s[start..=i].to_string());
                }
            }
            _ => {}
        }
    }
    None
}

// Stub `json!` use to silence unused-import warning in case extension drifts;
// keeps the file self-contained for future polish.
#[allow(dead_code)]
fn _unused_json_marker() -> Value {
    json!(null)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_returns_none_on_literal_null() {
        assert!(parse_extraction_response("null").is_none());
        assert!(parse_extraction_response("  null  ").is_none());
        assert!(parse_extraction_response("```json\nnull\n```").is_none());
    }

    #[test]
    fn parse_extracts_well_formed_skill() {
        let raw = r#"{
            "name": "check basement light state",
            "when_to_use": "when the user asks about HA-controlled lights",
            "steps": [{"tool": "home", "why_used": "ask HA conversation API"}],
            "tools_used": ["home"]
        }"#;
        let s = parse_extraction_response(raw).unwrap();
        assert_eq!(s.name, "check basement light state");
        assert_eq!(s.tools_used, vec!["home".to_string()]);
        assert_eq!(s.steps.len(), 1);
    }

    #[test]
    fn parse_handles_prose_preamble() {
        let raw = r#"Sure, here you go:
        {
            "name": "fetch git status",
            "when_to_use": "when asked about repo state",
            "steps": [{"tool": "shell", "why_used": "run git status"}],
            "tools_used": ["shell"]
        }"#;
        let s = parse_extraction_response(raw).unwrap();
        assert_eq!(s.name, "fetch git status");
    }

    #[test]
    fn parse_returns_none_on_missing_fields() {
        let raw = r#"{"name": ""}"#;
        assert!(parse_extraction_response(raw).is_none());
    }
}
