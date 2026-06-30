//! Deep research tool — a bounded plan→search→fetch→synthesize loop that returns
//! a cited markdown brief.
//!
//! Unlike the generic sub-agent, this runs its OWN small loop: an LLM decomposes
//! the question into sub-questions, each is searched on SearXNG, the top results
//! are fetched and reduced to text, and a final LLM pass synthesizes a cited
//! report. It is deliberately bounded (sub-question / result / content caps) and
//! slow, so it's meant to be run in the background — prefix the request with
//! `!bg` (or let the heuristic background it); the report is delivered to the
//! thread when done.
//!
//! Fetching is guarded: only public http(s) URLs (private/loopback hosts are
//! rejected — defense-in-depth against an SSRF via a poisoned search result).
//! Admin/adult.

use std::sync::Arc;
use std::time::Duration as StdDuration;

use anyhow::{anyhow, Context, Result};
use async_trait::async_trait;
use futures_util::stream::{self, StreamExt};
use serde::Deserialize;
use serde_json::json;
use tracing::{debug, warn};

use super::{FunctionDefinition, Tool, ToolContext, ToolDefinition};
use crate::config::ResearchConfig;
use crate::embedding::EmbeddingClient;
use crate::llm::LlmClient;

const DEFAULT_MAX_SUBQ: usize = 3;
const DEFAULT_RESULTS_PER_SEARCH: usize = 4;
const DEFAULT_MAX_PAGE_CHARS: usize = 6_000;
/// Default completion cap for the synthesis pass — well above the per-turn
/// `[llm] max_tokens` so an in-depth report isn't clipped mid-section.
const DEFAULT_SYNTHESIS_MAX_TOKENS: u32 = 6_000;
/// Hard cap on total fetched pages across all sub-questions (bounds wall-clock
/// and the synthesis input regardless of how the LLM decomposes the question).
const MAX_TOTAL_SOURCES: usize = 10;
/// Raised ceiling when iterative deepening is on — round 0 still stops at
/// `MAX_TOTAL_SOURCES`, leaving the follow-up rounds headroom to add sources.
const MAX_TOTAL_SOURCES_DEEP: usize = 14;
/// Cap on the combined notes handed to the synthesis pass.
const MAX_SYNTH_CHARS: usize = 40_000;
/// FLOOR on usable source text before we'll synthesize at all. Below this, the
/// fetches were blocked / JS-walled / empty and we'd only have thin search
/// snippets — synthesizing from that produces confident hallucination (the
/// 2026-06-05 stale-NVDA-price incident). Fail closed + honest instead.
const MIN_USABLE_NOTES_CHARS: usize = 600;
/// Per-page fetch budget.
const FETCH_TIMEOUT: StdDuration = StdDuration::from_secs(8);

// --- Embeddings-based context compression (#1) ---
/// Hard ceiling on raw page text kept before compression — guards against
/// embedding a multi-megabyte page. Compression then trims this to the per-page
/// budget (`max_page_chars`) by relevance instead of by position.
const MAX_RAW_PAGE_CHARS: usize = 80_000;
/// Chunk geometry for the relevance filter (mirrors GPT-Researcher's 1000/100).
const CHUNK_SIZE: usize = 1_000;
const CHUNK_OVERLAP: usize = 100;
/// Don't embed more than this many chunks from a single page.
const MAX_CHUNKS_PER_PAGE: usize = 60;
/// Bound on concurrent embed calls to Ollama (across a page's chunks).
const EMBED_CONCURRENCY: usize = 6;
/// Default cosine-similarity floor a chunk must clear to be kept.
const DEFAULT_SIMILARITY: f32 = 0.35;

const DECOMPOSE_PROMPT: &str = r#"You are planning web research. Break the user's question into focused sub-questions that together cover it.
Return ONLY a JSON array of strings (the sub-questions), no prose, no code fences.
If the question is already simple/atomic, return it as a single-element array. Keep each sub-question searchable (a few keywords to a short sentence).
If PRELIMINARY SEARCH RESULTS are provided, use them to make the sub-questions concrete and well-targeted (right names, angles, and time frames) rather than generic."#;

const REFLECT_PROMPT: &str = r#"You are reviewing research-in-progress. Given the QUESTION and the SOURCES gathered so far, identify the most important aspects that are still UNANSWERED, thin, or missing.
Return ONLY a JSON array of focused follow-up search queries (a few keywords to a short sentence each) that would fill those gaps — no prose, no code fences.
If the question is already well-covered by the sources, return an empty array []."#;

fn synth_prompt(question: &str) -> String {
    format!(
        r#"You are writing an in-depth, well-structured research report that thoroughly answers this QUESTION:

{question}

Use ONLY the SOURCES the user provides next. Each source is marked [n] with its URL.
Write clear, substantive GitHub-flavored markdown:
- Open with an **Executive Summary** — one solid paragraph capturing the overall picture.
- Then develop the body as several themed sections with `##`/`###` headers, one per major aspect of the question. Within each, go deep: explain mechanisms and causes, give concrete specifics (figures, dates, names, examples) from the sources, and bring in multiple angles rather than a single line.
- Where the sources differ or the picture is uncertain, surface the disagreement and nuance explicitly instead of flattening it.
- Close with a short **Takeaways** / **Outlook** section.
- CITE sources inline as [n] wherever you draw on them.
Aim for a genuinely comprehensive, detailed report — be thorough, cover the topic in full, and use the depth the sources allow. Do not pad with filler, but do not be terse. Do not invent facts not in the sources; if the sources are thin on some aspect, say so. For TIME-SENSITIVE figures (stock prices, scores, rankings, "current" values), the sources may be cached or dated — attribute each such figure to its source [n] and note its date rather than asserting it as the present truth, and NEVER supply a number that is not explicitly in the sources (your training data is stale). Do NOT append your own sources list — it is added automatically."#
    )
}

#[derive(Deserialize)]
struct ResearchArgs {
    question: String,
}

struct Source {
    idx: usize,
    title: String,
    url: String,
    text: String,
}

pub struct ResearchTool {
    llm: Arc<LlmClient>,
    http: reqwest::Client,
    searxng_url: String,
    max_subq: usize,
    results_per_search: usize,
    max_page_chars: usize,
    fetch_pages: bool,
    /// Embeddings client (from `[memory] ollama_url`) — enables relevance-based
    /// context compression. `None` → fall back to head-truncation.
    embedder: Option<Arc<EmbeddingClient>>,
    /// Keep only chunks whose cosine similarity to the query clears this floor.
    similarity_threshold: f32,
    /// Master switch for the embeddings compression step (#1).
    compress: bool,
    /// Ground the planner with one preliminary search before decomposing (#2).
    ground_planner: bool,
    /// Iterative-deepening follow-up rounds (#3): 0 = single pass (off).
    deepen_rounds: usize,
    /// Completion cap for the synthesis pass (overrides `[llm] max_tokens`).
    synthesis_max_tokens: u32,
}

impl ResearchTool {
    pub fn new(
        llm: Arc<LlmClient>,
        searxng_url: Option<&str>,
        cfg: &ResearchConfig,
        embedder: Option<Arc<EmbeddingClient>>,
    ) -> Option<Self> {
        if !cfg.enabled.unwrap_or(false) {
            return None;
        }
        let searxng_url = match searxng_url.map(str::trim).filter(|s| !s.is_empty()) {
            Some(u) => u.trim_end_matches('/').to_string(),
            None => {
                warn!("[tools.research] enabled but [tools] searxng_url is unset — research tool not registered");
                return None;
            }
        };
        let compress = cfg.compress.unwrap_or(true);
        if compress && embedder.is_none() {
            warn!("[tools.research] compress=true but no [memory] ollama_url — falling back to head-truncation");
        }
        Some(Self {
            llm,
            http: reqwest::Client::builder()
                .timeout(FETCH_TIMEOUT)
                .user_agent("Mozilla/5.0 (compatible; MuninnResearch/1.0)")
                .build()
                .expect("Failed to build research HTTP client"),
            searxng_url,
            max_subq: cfg.max_subquestions.unwrap_or(DEFAULT_MAX_SUBQ).clamp(1, 6),
            results_per_search: cfg
                .results_per_search
                .unwrap_or(DEFAULT_RESULTS_PER_SEARCH)
                .clamp(1, 10),
            max_page_chars: cfg.max_page_chars.unwrap_or(DEFAULT_MAX_PAGE_CHARS).clamp(500, 20_000),
            fetch_pages: cfg.fetch_pages.unwrap_or(true),
            embedder,
            similarity_threshold: cfg
                .similarity_threshold
                .unwrap_or(DEFAULT_SIMILARITY)
                .clamp(0.0, 1.0),
            compress,
            ground_planner: cfg.ground_planner.unwrap_or(true),
            deepen_rounds: cfg.deepen_rounds.unwrap_or(1).min(2),
            synthesis_max_tokens: cfg
                .synthesis_max_tokens
                .unwrap_or(DEFAULT_SYNTHESIS_MAX_TOKENS)
                .clamp(1_024, 16_000),
        })
    }

    /// Decompose the question into searchable sub-questions, optionally grounded
    /// by a preliminary search so the planner targets what's actually findable.
    async fn decompose(&self, question: &str, prelim: &[SearchHit]) -> Vec<String> {
        let user = if prelim.is_empty() {
            question.to_string()
        } else {
            let grounding = prelim
                .iter()
                .take(6)
                .map(|h| {
                    let snip: String = h.snippet.chars().take(200).collect();
                    format!("- {} — {}", h.title.trim(), snip.trim())
                })
                .collect::<Vec<_>>()
                .join("\n");
            format!("QUESTION:\n{question}\n\nPRELIMINARY SEARCH RESULTS (context for what's findable):\n{grounding}")
        };
        let raw = match self.llm.chat_with_system(DECOMPOSE_PROMPT, &user).await {
            Ok(r) => r,
            Err(e) => {
                warn!("research: decompose failed ({e}); using the question as-is");
                return vec![question.to_string()];
            }
        };
        let subs = parse_subquestions(&raw);
        if subs.is_empty() {
            vec![question.to_string()]
        } else {
            subs.into_iter().take(self.max_subq).collect()
        }
    }

    async fn searxng(&self, query: &str) -> Vec<SearchHit> {
        let resp = self
            .http
            .get(format!("{}/search", self.searxng_url))
            .query(&[("q", query), ("format", "json"), ("language", "en")])
            .send()
            .await;
        let hits = match resp {
            Ok(r) => r.json::<SearxResponse>().await.ok(),
            Err(e) => {
                warn!("research: SearXNG query failed for {query:?}: {e}");
                None
            }
        };
        hits.map(|h| {
            h.results
                .into_iter()
                .take(self.results_per_search)
                .map(|r| SearchHit {
                    title: r.title,
                    url: r.url,
                    snippet: r.content.unwrap_or_default(),
                    query: query.to_string(),
                })
                .collect()
        })
        .unwrap_or_default()
    }

    /// Fetch and reduce a page to plain text, bounded only by the raw ceiling —
    /// relevance trimming to the per-page budget happens later in `compress`.
    async fn fetch_raw(&self, url: &str) -> Option<String> {
        if !is_fetchable_url(url) {
            debug!("research: skipping non-public URL {url}");
            return None;
        }
        let resp = self.http.get(url).send().await.ok()?;
        if !resp.status().is_success() {
            return None;
        }
        // Only parse HTML/text; skip PDFs/binaries (no extractor here).
        let ct = resp
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_lowercase();
        if !ct.is_empty() && !ct.contains("html") && !ct.contains("text") {
            return None;
        }
        let body = resp.text().await.ok()?;
        let text = html_to_text(&body);
        if text.trim().is_empty() {
            None
        } else {
            Some(text.chars().take(MAX_RAW_PAGE_CHARS).collect())
        }
    }

    /// Relevance-based context compression (#1): split the page into chunks,
    /// embed each, and keep the chunks most similar to `query` within `budget`
    /// chars — so synthesis sees the *relevant* part of a page, not its first N
    /// chars. Falls back to head-truncation when embeddings are unavailable, the
    /// page is already small, or nothing clears the similarity floor (fail-open).
    async fn compress(&self, query: &str, text: &str, budget: usize) -> String {
        let trimmed = text.trim();
        let truncate = || trimmed.chars().take(budget).collect::<String>();

        // Compression disabled / no embedder, or the page already fits with
        // little to gain → just truncate (mirrors GPT-R's COMPRESSION_THRESHOLD).
        let embedder = match &self.embedder {
            Some(e) if self.compress && trimmed.chars().count() > budget + budget / 2 => e.clone(),
            _ => return truncate(),
        };

        let chunks = chunk_text(trimmed, CHUNK_SIZE, CHUNK_OVERLAP, MAX_CHUNKS_PER_PAGE);
        if chunks.len() <= 1 {
            return truncate();
        }

        let qvec = match embedder.embed(query).await {
            Ok(v) => Arc::new(v),
            Err(e) => {
                warn!("research: query embed failed ({e}); truncating instead");
                return truncate();
            }
        };

        // Embed chunks with bounded concurrency, scoring each against the query.
        let mut scored: Vec<(usize, f32)> = stream::iter(chunks.iter().cloned().enumerate())
            .map(|(i, c)| {
                let embedder = embedder.clone();
                let qvec = qvec.clone();
                async move {
                    let v = embedder.embed(&c).await.ok()?;
                    Some((i, cosine(&qvec, &v)))
                }
            })
            .buffer_unordered(EMBED_CONCURRENCY)
            .filter_map(|x| async move { x })
            .collect()
            .await;

        scored.retain(|(_, s)| *s >= self.similarity_threshold);
        if scored.is_empty() {
            // Nothing cleared the bar — keep the page rather than drop it.
            return truncate();
        }
        // Greedily take the highest-scoring chunks up to budget, then restore
        // reading order so the kept text stays coherent.
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        let mut selected: Vec<usize> = Vec::new();
        let mut used = 0usize;
        for (i, _) in scored {
            let len = chunks[i].chars().count();
            if used + len > budget && !selected.is_empty() {
                continue;
            }
            selected.push(i);
            used += len;
            if used >= budget {
                break;
            }
        }
        selected.sort_unstable();
        let out: String = selected
            .iter()
            .map(|&i| chunks[i].as_str())
            .collect::<Vec<_>>()
            .join("\n");
        out.chars().take(budget).collect()
    }

    /// Search a batch of queries, then fetch + relevance-compress the fresh
    /// (unseen) pages, appending them to `sources`. Honors `cap` (the running
    /// source ceiling) and the URL-dedup set. `prepend` lets a round seed the
    /// pool with hits it already has (the grounded preliminary search).
    async fn gather(
        &self,
        prepend: Vec<SearchHit>,
        queries: &[String],
        seen: &mut std::collections::HashSet<String>,
        sources: &mut Vec<Source>,
        cap: usize,
    ) {
        // Collect unique hits up to the remaining capacity. Each hit carries the
        // query that surfaced it, so compression can rank against the right one.
        let searched = stream::iter(queries)
            .then(|q| self.searxng(q))
            .collect::<Vec<_>>()
            .await
            .into_iter()
            .flatten();
        let mut fresh: Vec<SearchHit> = Vec::new();
        for h in prepend.into_iter().chain(searched) {
            if sources.len() + fresh.len() >= cap {
                break;
            }
            if h.url.trim().is_empty() || !seen.insert(h.url.clone()) {
                continue;
            }
            fresh.push(h);
        }
        if fresh.is_empty() {
            return;
        }

        // Fetch concurrently to raw text; snippet fallback on a fetch miss.
        let raw: Vec<(&SearchHit, Option<String>)> = if self.fetch_pages {
            let futs = fresh.iter().map(|h| async move { (h, self.fetch_raw(&h.url).await) });
            futures_util::future::join_all(futs).await
        } else {
            fresh.iter().map(|h| (h, None)).collect()
        };

        // Compress each page to the per-page budget by RELEVANCE (#1). Pages are
        // processed sequentially; chunk-embeds inside `compress` are
        // bounded-concurrent, so Ollama isn't swamped by pages × chunks at once.
        for (h, raw_text) in raw {
            let idx = sources.len() + 1;
            let text = match raw_text {
                Some(t) => self.compress(&h.query, &t, self.max_page_chars).await,
                None => h.snippet.clone(),
            };
            sources.push(Source {
                idx,
                title: h.title.clone(),
                url: h.url.clone(),
                text,
            });
        }
    }

    /// Reflection pass for iterative deepening (#3): given what's been gathered,
    /// ask the LLM which important aspects are still unanswered and return
    /// targeted follow-up search queries (empty = well-covered). Fails closed
    /// (no follow-ups) on any LLM/parse error so deepening just stops.
    async fn reflect(&self, question: &str, sources: &[Source]) -> Vec<String> {
        let digest = sources
            .iter()
            .map(|s| {
                let preview: String = s.text.chars().take(300).collect();
                format!("[{}] {} — {}\n{}", s.idx, s.title.trim(), s.url, preview.trim())
            })
            .collect::<Vec<_>>()
            .join("\n\n");
        let user = format!("QUESTION:\n{question}\n\nSOURCES GATHERED SO FAR:\n{digest}");
        let raw = match self.llm.chat_with_system(REFLECT_PROMPT, &user).await {
            Ok(r) => r,
            Err(e) => {
                warn!("research: reflection failed ({e}); stopping deepening");
                return Vec::new();
            }
        };
        parse_subquestions(&raw).into_iter().take(self.max_subq).collect()
    }

    async fn run(&self, question: &str) -> Result<String> {
        // (#2) Ground the planner with one preliminary search so sub-questions
        // reflect what's actually findable, not just the model's priors. The
        // preliminary hits are reused as candidate sources (no wasted search).
        let prelim = if self.ground_planner {
            self.searxng(question).await
        } else {
            Vec::new()
        };
        let subs = self.decompose(question, &prelim).await;
        debug!("research: {} sub-question(s) for {question:?}", subs.len());

        // Round 0: preliminary hits + per-sub-question searches, capped at the
        // base ceiling so a deepening round has room to add targeted sources.
        let final_cap = if self.deepen_rounds > 0 {
            MAX_TOTAL_SOURCES_DEEP
        } else {
            MAX_TOTAL_SOURCES
        };
        let mut seen_urls = std::collections::HashSet::new();
        let mut sources: Vec<Source> = Vec::new();
        self.gather(prelim, &subs, &mut seen_urls, &mut sources, MAX_TOTAL_SOURCES)
            .await;

        if sources.is_empty() {
            return Err(anyhow!(
                "No web results found for that question (searched {} angle(s)).",
                subs.len()
            ));
        }

        // (#3) Iterative deepening: reflect on coverage gaps, then run targeted
        // follow-up rounds until coverage is sufficient or the source cap is hit.
        for round in 0..self.deepen_rounds {
            if sources.len() >= final_cap {
                break;
            }
            let followups = self.reflect(question, &sources).await;
            if followups.is_empty() {
                debug!("research: deepening round {} — coverage sufficient", round + 1);
                break;
            }
            debug!(
                "research: deepening round {} with {} follow-up(s)",
                round + 1,
                followups.len()
            );
            self.gather(Vec::new(), &followups, &mut seen_urls, &mut sources, final_cap)
                .await;
        }

        // Build the notes block, bounded to MAX_SYNTH_CHARS overall.
        let mut notes = String::new();
        for s in &sources {
            if s.text.trim().is_empty() {
                continue;
            }
            let entry = format!("[{}] {} — {}\n{}\n\n", s.idx, s.title, s.url, s.text.trim());
            if notes.len() + entry.len() > MAX_SYNTH_CHARS {
                break;
            }
            notes.push_str(&entry);
        }
        if notes.trim().is_empty() {
            return Err(anyhow!("Found results but couldn't extract usable text from any source."));
        }

        // Fail-closed on thin sources. If we couldn't gather enough real page
        // text, synthesizing would mean inventing from memory (or echoing a
        // possibly-stale search snippet). Return an honest answer instead — this
        // is a DIRECT_RETURN tool, so the user sees this verbatim, no fallback
        // loop. Note: this Ok(...) deliberately does NOT trip the agent's
        // research-error fallback (which would re-hallucinate via web_search).
        let usable_chars = notes.trim().chars().count();
        if usable_chars < MIN_USABLE_NOTES_CHARS {
            warn!(
                "research: only {usable_chars} usable chars across {} source(s) — failing closed (thin sources)",
                sources.len()
            );
            let mut msg = format!(
                "I couldn't retrieve enough live source material to answer that reliably — the pages I found \
                 ({} source(s)) blocked fetching or returned no substantive text, and I won't guess from memory.",
                sources.len()
            );
            // Real-time numeric asks (prices, scores) belong to a live data tool,
            // not web-scrape research — point the way.
            let q = question.to_lowercase();
            if q.contains("price") || q.contains("stock") || q.contains("trading")
                || q.contains("ticker") || q.contains("shares")
            {
                msg.push_str(
                    " For a live stock price, use the `get_quote` tool with the ticker symbol (e.g. get_quote NVDA) — \
                     it returns the real-time IBKR price directly.",
                );
            }
            return Ok(msg);
        }

        let report = self
            .llm
            .chat_with_system_long(&synth_prompt(question), &notes, self.synthesis_max_tokens)
            .await
            .context("research synthesis LLM call failed")?;

        // Append a deterministic Sources list (so citations resolve even if the
        // model omits it), only for sources that made it into the notes.
        let mut out = report.trim().to_string();
        out.push_str("\n\n## Sources\n");
        for s in &sources {
            out.push_str(&format!("[{}] {}\n", s.idx, s.url));
        }
        Ok(out)
    }
}

#[derive(Deserialize)]
struct SearxResponse {
    results: Vec<SearxResult>,
}
#[derive(Deserialize)]
struct SearxResult {
    title: String,
    url: String,
    content: Option<String>,
}
struct SearchHit {
    title: String,
    url: String,
    snippet: String,
    /// The search query that surfaced this hit — used as the relevance target
    /// when compressing the page's text.
    query: String,
}

/// Split text into overlapping char-windows for the relevance filter. Returns
/// the whole text as a single chunk when it's shorter than one window.
fn chunk_text(text: &str, size: usize, overlap: usize, max_chunks: usize) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    if chars.len() <= size {
        return vec![text.to_string()];
    }
    let step = size.saturating_sub(overlap).max(1);
    let mut chunks = Vec::new();
    let mut start = 0;
    while start < chars.len() {
        let end = (start + size).min(chars.len());
        chunks.push(chars[start..end].iter().collect());
        if end == chars.len() || chunks.len() >= max_chunks {
            break;
        }
        start += step;
    }
    chunks
}

/// Cosine similarity of two equal-length vectors; 0.0 on mismatch/degenerate.
fn cosine(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let (mut dot, mut na, mut nb) = (0.0f32, 0.0f32, 0.0f32);
    for i in 0..a.len() {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    if na == 0.0 || nb == 0.0 {
        return 0.0;
    }
    dot / (na.sqrt() * nb.sqrt())
}

/// Parse the decomposition LLM output (a JSON array of strings), tolerating
/// fences/prose. Falls back to empty (caller substitutes the original question).
fn parse_subquestions(raw: &str) -> Vec<String> {
    let (Some(s), Some(e)) = (raw.find('['), raw.rfind(']')) else {
        return Vec::new();
    };
    if e < s {
        return Vec::new();
    }
    serde_json::from_str::<Vec<String>>(&raw[s..=e])
        .unwrap_or_default()
        .into_iter()
        .map(|x| x.trim().to_string())
        .filter(|x| !x.is_empty())
        .collect()
}

/// Allow only public http(s) URLs — reject loopback/private/link-local hosts so
/// a poisoned search result can't turn the fetcher into an SSRF into the LAN.
fn is_fetchable_url(url: &str) -> bool {
    let u = url.trim();
    let rest = match u.strip_prefix("https://").or_else(|| u.strip_prefix("http://")) {
        Some(r) => r,
        None => return false,
    };
    let host = rest
        .split(['/', '?', '#'])
        .next()
        .unwrap_or("")
        .rsplit('@')
        .next()
        .unwrap_or("")
        .split(':')
        .next()
        .unwrap_or("")
        .to_lowercase();
    if host.is_empty() || host == "localhost" || host.ends_with(".local") || host.ends_with(".internal") {
        return false;
    }
    // Reject private / loopback / link-local IP literals.
    if let Ok(ip) = host.parse::<std::net::IpAddr>() {
        return match ip {
            std::net::IpAddr::V4(v4) => {
                !(v4.is_private() || v4.is_loopback() || v4.is_link_local() || v4.is_unspecified())
            }
            std::net::IpAddr::V6(v6) => !(v6.is_loopback() || v6.is_unspecified()),
        };
    }
    true
}

/// Crude but effective HTML→text: drop <script>/<style>/<head> blocks, strip
/// tags, decode the common entities, and collapse whitespace.
fn html_to_text(html: &str) -> String {
    let mut s = html.to_string();
    for (open, close) in [("<script", "</script>"), ("<style", "</style>"), ("<head", "</head>"), ("<!--", "-->")] {
        loop {
            let lower = s.to_lowercase();
            let Some(start) = lower.find(open) else { break };
            match lower[start..].find(close) {
                Some(rel) => {
                    s.replace_range(start..start + rel + close.len(), " ");
                }
                None => {
                    s.truncate(start);
                    break;
                }
            }
        }
    }
    // Strip tags.
    let mut out = String::with_capacity(s.len());
    let mut in_tag = false;
    for c in s.chars() {
        match c {
            '<' => in_tag = true,
            '>' => in_tag = false,
            _ if !in_tag => out.push(c),
            _ => {}
        }
    }
    let out = out
        .replace("&nbsp;", " ")
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'");
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[async_trait]
impl Tool for ResearchTool {
    fn name(&self) -> &str {
        "research"
    }

    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            tool_type: "function".to_string(),
            function: FunctionDefinition {
                name: "research".to_string(),
                description: "Deep research in ONE call: it plans the question into sub-topics, searches \
the web, reads the top pages, and synthesizes a CITED markdown brief with a Sources list. \
This IS how you research — for any open-ended, multi-part, or 'research/investigate/analyze/compare/deep-dive' \
question, call this with the `question` and return its result; do NOT hand-roll it by looping \
`web_search` + `fetch_*` (that's exactly what this does internally, bounded and cited). \
Use plain `web_search` only for a single quick fact. (Runs in the background when the turn is backgrounded.)"
                    .to_string(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "question": { "type": "string", "description": "The research question or topic." }
                    },
                    "required": ["question"]
                }),
            },
        }
    }

    async fn execute(&self, arguments: &str, _ctx: &ToolContext) -> Result<String> {
        let args: ResearchArgs =
            serde_json::from_str(arguments).context("Failed to parse research arguments")?;
        let q = args.question.trim();
        if q.is_empty() {
            return Err(anyhow!("`question` is required"));
        }
        self.run(q).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_subquestions_with_fences() {
        let raw = "Sure:\n```json\n[\"what is X\", \"history of X\", \"  \"]\n```";
        assert_eq!(parse_subquestions(raw), vec!["what is X", "history of X"]);
        assert!(parse_subquestions("no array here").is_empty());
    }

    #[test]
    fn ssrf_guard_blocks_private_and_allows_public() {
        assert!(is_fetchable_url("https://en.wikipedia.org/wiki/Rust"));
        assert!(is_fetchable_url("http://example.com/page?x=1"));
        assert!(!is_fetchable_url("http://localhost/x"));
        assert!(!is_fetchable_url("http://192.168.1.31/api"));
        assert!(!is_fetchable_url("http://10.0.0.5/"));
        assert!(!is_fetchable_url("http://127.0.0.1:8123/"));
        assert!(!is_fetchable_url("http://router.local/"));
        assert!(!is_fetchable_url("ftp://example.com/x"));
        assert!(!is_fetchable_url("http://user@127.0.0.1/")); // userinfo can't smuggle a private host
    }

    #[test]
    fn chunk_text_windows_with_overlap() {
        // Short text → single chunk.
        assert_eq!(chunk_text("hello", 1000, 100, 60), vec!["hello"]);
        // 250 chars, size 100, overlap 20 → step 80 → windows 0..100, 80..180,
        // 160..250 (reaches the end) = 3 chunks.
        let text: String = std::iter::repeat('a').take(250).collect();
        let chunks = chunk_text(&text, 100, 20, 60);
        assert_eq!(chunks.len(), 3);
        assert_eq!(chunks[0].chars().count(), 100);
        assert_eq!(chunks[2].chars().count(), 90); // tail 160..250
        // max_chunks caps the count.
        assert_eq!(chunk_text(&text, 100, 20, 2).len(), 2);
    }

    #[test]
    fn cosine_basics() {
        assert!((cosine(&[1.0, 0.0], &[1.0, 0.0]) - 1.0).abs() < 1e-6);
        assert!(cosine(&[1.0, 0.0], &[0.0, 1.0]).abs() < 1e-6);
        assert_eq!(cosine(&[1.0, 2.0], &[1.0]), 0.0); // dim mismatch
        assert_eq!(cosine(&[0.0, 0.0], &[1.0, 1.0]), 0.0); // zero vector
    }

    #[test]
    fn html_to_text_drops_scripts_and_tags() {
        let html = "<html><head><title>t</title></head><body><script>var x=1<2;</script><p>Hello &amp; welcome</p><style>.a{}</style></body></html>";
        let txt = html_to_text(html);
        assert_eq!(txt, "Hello & welcome");
    }
}
