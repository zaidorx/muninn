//! `subtitles` tool — fetch (and time-sync) subtitles for a movie or TV show via Bazarr.
//!
//! The conversational skin over Bazarr (the subtitle workhorse in the *arr
//! stack: it searches providers → downloads → auto-syncs to the video). Bazarr
//! already runs scheduled searches; this tool is the on-demand "get subs for
//! <movie> now" path Oz asked for: resolve the title in Bazarr's movie list,
//! run a live provider search, download the best match for each wanted
//! language, and report what landed / what's still missing.
//!
//! Bazarr's own subsync (`use_subsync = true`) re-times every downloaded sub,
//! so we don't sync here. The hard case Bazarr CAN'T fix — a sub from a
//! genuinely different cut (non-linear drift, e.g. PAL/different edit) — is the
//! future Huginn+alass escalation; not wired in v1 (TODO).
//!
//! Proven API recipe (see reference_bazarr_subtitle_automation):
//!   1. GET  /api/movies?length=-1                  → resolve title → radarrId
//!   2. GET  /api/providers/movies?radarrid=ID       → live provider candidates
//!   3. POST /api/providers/movies (form)            → download a chosen one
//!   4. GET  /api/movies?radarrid[]=ID               → confirm subs present
//!
//! All calls carry header `X-API-KEY`.

use anyhow::{bail, Context, Result};
use async_trait::async_trait;
use reqwest::Client;
use serde::Deserialize;
use serde_json::{json, Value};
use std::sync::Arc;
use std::time::Duration;
use tracing::{info, warn};

use super::{FunctionDefinition, ProgressCallback, Tool, ToolContext, ToolDefinition};
use crate::transport::Transport;

#[derive(Debug, Deserialize)]
struct SubsArgs {
    #[serde(default)]
    action: Option<String>,
    #[serde(default)]
    query: Option<String>,
    /// Optional language filter: "en"/"english", "es"/"spanish". Absent → fetch
    /// whatever languages Bazarr currently wants (missing) for the movie.
    #[serde(default)]
    language: Option<String>,
    /// TV: season number. With `episode` → one episode; alone → that whole season.
    #[serde(default)]
    season: Option<i64>,
    /// TV: episode number (needs `season`). Absent for a movie or a whole-series ask.
    #[serde(default)]
    episode: Option<i64>,
}

pub struct SubtitlesTool {
    client: Client,
    base: String,
    api_key: String,
    /// Optional Jellyfin (base_url, api_key) — when set, a library scan is
    /// triggered after a successful download so Jellyfin picks up the new sub.
    jellyfin: Option<(String, String)>,
    /// Optional Matrix transport — when set, a whole-season/series fetch that
    /// exceeds the inline episode cap is run in the BACKGROUND (the tool returns
    /// "working on it" immediately and posts the result to the room when done),
    /// instead of being truncated to the first N episodes. Mirrors `code_task`.
    transport: Option<Arc<dyn Transport>>,
}

impl SubtitlesTool {
    pub fn new(
        base_url: &str,
        api_key: &str,
        jellyfin: Option<(String, String)>,
        transport: Option<Arc<dyn Transport>>,
    ) -> Self {
        Self {
            // Provider searches can take 30–45s; give the client headroom.
            client: Client::builder()
                .timeout(Duration::from_secs(120))
                .build()
                .unwrap_or_default(),
            base: base_url.trim_end_matches('/').to_string(),
            api_key: api_key.to_string(),
            jellyfin: jellyfin.map(|(u, k)| (u.trim_end_matches('/').to_string(), k)),
            transport,
        }
    }

    /// A cheap copy of just the Bazarr/Jellyfin backend for use inside a spawned
    /// background task. `reqwest::Client` clones share the connection pool, so
    /// this is near-free; the transport handle is dropped (the background task
    /// already owns its own copy).
    fn backend_clone(&self) -> Self {
        Self {
            client: self.client.clone(),
            base: self.base.clone(),
            api_key: self.api_key.clone(),
            jellyfin: self.jellyfin.clone(),
            transport: None,
        }
    }

    /// Trigger a Jellyfin library scan so a freshly-downloaded external sub is
    /// discovered. Jellyfin's per-item refresh does NOT re-detect external subs
    /// and its real-time monitor misses cross-host NFS writes — only a library
    /// scan works. It's incremental (skips unchanged items), so this is cheap
    /// and surfaces the new sub in ~10–15s. Best-effort: a failure only warns.
    async fn jellyfin_refresh(&self) {
        let Some((url, key)) = &self.jellyfin else { return };
        match self
            .client
            .post(format!("{url}/Library/Refresh"))
            .header("X-Emby-Token", key)
            .send()
            .await
        {
            Ok(r) if r.status().is_success() => info!("[subtitles] triggered Jellyfin library scan"),
            Ok(r) => warn!("[subtitles] Jellyfin scan → HTTP {}", r.status()),
            Err(e) => warn!("[subtitles] Jellyfin scan failed: {e}"),
        }
    }

    async fn get(&self, path: &str) -> Result<Value> {
        let resp = self
            .client
            .get(format!("{}{path}", self.base))
            .header("X-API-KEY", &self.api_key)
            .send()
            .await
            .context("Bazarr unreachable")?;
        if !resp.status().is_success() {
            bail!("Bazarr GET {path} → HTTP {}", resp.status());
        }
        resp.json().await.context("bad Bazarr JSON")
    }

    /// Resolve a free-text title to a Bazarr movie row. Exact (case-insensitive)
    /// title wins; otherwise the first substring match. An optional 4-digit year
    /// in the query disambiguates remakes.
    async fn find_movie(&self, query: &str) -> Result<Option<Value>> {
        let v = self.get("/api/movies?length=-1").await?;
        let movies = v.get("data").and_then(|d| d.as_array()).cloned().unwrap_or_default();
        let q = query.trim().to_lowercase();
        // Pull a year token out of the query if present.
        let year: Option<String> = q
            .split(|c: char| !c.is_ascii_digit())
            .find(|t| t.len() == 4 && t.chars().all(|c| c.is_ascii_digit()))
            .map(str::to_string);
        let qn = q.replace(year.as_deref().unwrap_or(""), "").trim().to_string();
        let title_of = |m: &Value| m.get("title").and_then(|t| t.as_str()).unwrap_or("").to_lowercase();
        let year_of = |m: &Value| m.get("year").map(|y| y.to_string().trim_matches('"').to_string()).unwrap_or_default();
        let year_ok = |m: &Value| year.as_ref().is_none_or(|yr| &year_of(m) == yr);

        // 1) exact title (+ year if given)
        if let Some(m) = movies.iter().find(|m| title_of(m) == qn && year_ok(m)) {
            return Ok(Some(m.clone()));
        }
        // 2) substring (+ year if given)
        if let Some(m) = movies.iter().find(|m| !qn.is_empty() && title_of(m).contains(&qn) && year_ok(m)) {
            return Ok(Some(m.clone()));
        }
        Ok(None)
    }

    async fn provider_search(&self, radarr_id: i64) -> Result<Vec<Value>> {
        let v = self.get(&format!("/api/providers/movies?radarrid={radarr_id}")).await?;
        Ok(v.get("data").and_then(|d| d.as_array()).cloned().unwrap_or_else(|| {
            v.as_array().cloned().unwrap_or_default()
        }))
    }

    /// Download one provider result. Returns Ok on HTTP 2xx (204 = queued).
    async fn download(&self, radarr_id: i64, cand: &Value, code2: &str) -> Result<()> {
        let b = |k: &str| cand.get(k).and_then(|v| v.as_bool()).unwrap_or(false).to_string();
        let form = [
            ("radarrid", radarr_id.to_string()),
            ("provider", cand.get("provider").and_then(|v| v.as_str()).unwrap_or_default().to_string()),
            ("subtitle", cand.get("subtitle").and_then(|v| v.as_str()).unwrap_or_default().to_string()),
            ("hi", b("hearing_impaired")),
            ("forced", b("forced")),
            ("original_format", b("original_format")),
            ("language", code2.to_string()),
        ];
        let resp = self
            .client
            .post(format!("{}/api/providers/movies", self.base))
            .header("X-API-KEY", &self.api_key)
            .form(&form)
            .send()
            .await
            .context("Bazarr unreachable")?;
        if !resp.status().is_success() {
            let st = resp.status();
            let txt = resp.text().await.unwrap_or_default();
            bail!("download HTTP {st}: {}", txt.chars().take(160).collect::<String>());
        }
        Ok(())
    }

    /// Language code2s still missing for a movie — used to confirm a download
    /// actually landed (Bazarr discards below-threshold / failed-sync subs even
    /// after a 204).
    async fn missing_code2(&self, radarr_id: i64) -> Result<Vec<String>> {
        let v = self.get(&format!("/api/movies?radarrid[]={radarr_id}")).await?;
        let m = v
            .get("data")
            .and_then(|d| d.as_array())
            .and_then(|a| a.first())
            .cloned()
            .unwrap_or_else(|| json!({}));
        Ok(Self::missing_langs(&m).into_iter().map(|(c, _)| c).collect())
    }

    fn code2_of(c: &Value) -> Option<String> {
        c.get("language")
            .and_then(|l| l.get("code2").and_then(|v| v.as_str()).map(str::to_string).or_else(|| l.as_str().map(str::to_string)))
    }

    /// Best candidate for a language: prefer a normal (non-HI, non-forced) sub,
    /// then highest score.
    fn best_for<'a>(cands: &'a [Value], code2: &str) -> Option<&'a Value> {
        let score = |c: &Value| c.get("score").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let plain = |c: &Value| {
            !c.get("hearing_impaired").and_then(|v| v.as_bool()).unwrap_or(false)
                && !c.get("forced").and_then(|v| v.as_bool()).unwrap_or(false)
        };
        cands
            .iter()
            .filter(|c| Self::code2_of(c).as_deref() == Some(code2))
            .max_by(|a, b| {
                // plain beats HI/forced; then higher score wins
                plain(a).cmp(&plain(b)).then(score(a).partial_cmp(&score(b)).unwrap_or(std::cmp::Ordering::Equal))
            })
    }

    /// Normalize a user language word to a Bazarr code2 + display name.
    fn norm_lang(s: &str) -> Option<(&'static str, &'static str)> {
        match s.trim().to_lowercase().as_str() {
            "en" | "eng" | "english" | "inglés" | "ingles" => Some(("en", "English")),
            "es" | "spa" | "spanish" | "español" | "espanol" | "castellano" => Some(("es", "Spanish")),
            _ => None,
        }
    }

    fn missing_langs(movie: &Value) -> Vec<(String, String)> {
        movie
            .get("missing_subtitles")
            .and_then(|m| m.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|l| {
                        let c = l.get("code2").and_then(|v| v.as_str())?;
                        let n = l.get("name").and_then(|v| v.as_str()).unwrap_or(c);
                        Some((c.to_string(), n.to_string()))
                    })
                    .collect()
            })
            .unwrap_or_default()
    }
}

#[async_trait]
impl Tool for SubtitlesTool {
    fn name(&self) -> &str {
        "subtitles"
    }

    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            tool_type: "function".to_string(),
            function: FunctionDefinition {
                name: "subtitles".to_string(),
                description: "Fetch subtitles for a MOVIE or TV SHOW that's already in the library (via \
                    Bazarr) and time-sync them. Use for 'get/find/download subtitles for <title>', 'this \
                    movie/episode has no subtitles', 'consigue/bájame los subtítulos de <título>'. Downloads \
                    the best available match per language and reports what landed. For TV, pass `season` (and \
                    `episode` for a single episode); season alone = that whole season; neither = all of the \
                    show's episodes currently missing subs (a large season/series runs in the background and \
                    reports back in the chat when done — no need to repeat the request). Action 'get' (default) downloads; \
                    'search' previews what's available. Optionally pass `language` ('english'/'spanish'); omit \
                    to fetch whatever's currently missing. This is for EXISTING library media — to ADD a new \
                    movie/show use media_request instead."
                    .to_string(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "action": { "type": "string", "enum": ["get", "search"], "description": "'get' (default) downloads the best match; 'search' previews available subtitles." },
                        "query": { "type": "string", "description": "Movie or show title, e.g. 'Nightcrawler', 'Dune 2014', 'The Bear'." },
                        "language": { "type": "string", "description": "Optional: 'english' or 'spanish'. Omit to fetch all currently-missing languages." },
                        "season": { "type": "integer", "description": "TV only: season number. With 'episode' targets one episode; alone targets the whole season." },
                        "episode": { "type": "integer", "description": "TV only: episode number (requires 'season')." }
                    },
                    "required": ["query"]
                }),
            },
        }
    }

    async fn execute(&self, arguments: &str, ctx: &ToolContext) -> Result<String> {
        let out = self.dispatch(arguments, ctx).await;
        match &out {
            Ok(s) => info!("[subtitles] ok: {}", s.chars().take(120).collect::<String>()),
            Err(e) => warn!("[subtitles] FAILED: {e:#}"),
        }
        out
    }
}

impl SubtitlesTool {
    async fn dispatch(&self, arguments: &str, ctx: &ToolContext) -> Result<String> {
        let args: SubsArgs = serde_json::from_str(arguments).context("subtitles: bad arguments")?;
        let Some(query) = args.query.as_deref().filter(|s| !s.trim().is_empty()) else {
            return Ok("Which movie's subtitles do you want?".to_string());
        };
        let action = args.action.as_deref().unwrap_or("get").to_lowercase();

        // Optional progress ping — provider search is slow.
        if let Some(cb) = &ctx.on_progress {
            let mut cb = cb.lock().await;
            cb(format!("Searching subtitles for “{query}”…")).await;
        }

        // Explicit season/episode hint → TV. Otherwise try movie first, then series.
        let lang = args.language.clone();
        if args.season.is_some() || args.episode.is_some() {
            return self.handle_series(query, lang.as_deref(), args.season, args.episode, &action, ctx).await;
        }
        if let Some(movie) = self.find_movie(query).await? {
            return self.handle_movie(&movie, lang.as_deref(), &action).await;
        }
        if self.find_series(query).await?.is_some() {
            return self.handle_series(query, lang.as_deref(), None, None, &action, ctx).await;
        }
        Ok(format!("I couldn't find \"{query}\" as a movie or show in the library. (It has to already be on Jellyfin — to add new media, ask me to request it.)"))
    }

    /// Movie path: fetch the best sub per wanted language, confirm what actually
    /// landed, and trigger a Jellyfin scan.
    async fn handle_movie(&self, movie: &Value, lang: Option<&str>, action: &str) -> Result<String> {
        let radarr_id = movie.get("radarrId").and_then(|v| v.as_i64()).context("movie has no radarrId")?;
        let title = movie.get("title").and_then(|v| v.as_str()).unwrap_or("the movie").to_string();
        let year = movie.get("year").map(|y| y.to_string().trim_matches('"').to_string()).unwrap_or_default();
        let label = if year.is_empty() { title.clone() } else { format!("{title} ({year})") };

        // Decide target languages.
        let targets: Vec<(String, String)> = if let Some(l) = lang {
            match Self::norm_lang(l) {
                Some((c, n)) => vec![(c.to_string(), n.to_string())],
                None => return Ok(format!("I can fetch English or Spanish subtitles — which one for **{label}**?")),
            }
        } else {
            let miss = Self::missing_langs(movie);
            if miss.is_empty() {
                return Ok(format!("**{label}** already has all its wanted subtitles. ✅"));
            }
            miss
        };

        let cands = self.provider_search(radarr_id).await?;
        if cands.is_empty() {
            return Ok(format!("No subtitles are available from the providers for **{label}** right now."));
        }

        // 'search' → preview, no download.
        if action == "search" {
            let mut lines = Vec::new();
            for (code2, name) in &targets {
                match Self::best_for(&cands, code2) {
                    Some(c) => {
                        let sc = c.get("score").and_then(|v| v.as_f64()).unwrap_or(0.0);
                        let prov = c.get("provider").and_then(|v| v.as_str()).unwrap_or("?");
                        lines.push(format!("- {name}: best is {prov} (score {sc:.0})"));
                    }
                    None => lines.push(format!("- {name}: none found")),
                }
            }
            return Ok(format!("Available subtitles for **{label}**:\n{}", lines.join("\n")));
        }

        // 'get' → download best per target language, THEN confirm what actually
        // landed. A 204 from the download POST only means Bazarr accepted the
        // request — it still discards a sub below `minimum_score_movie` (or one
        // that fails sync), so we must re-check the movie's missing list and
        // report on reality, not on the POST status. (Hit by a CAM-rip movie
        // whose only English sub scored 79 < the 80 bar.)
        let mut none = Vec::new(); // languages with no candidate at all
        let mut attempted: Vec<(String, String)> = Vec::new(); // (code2, name) we tried
        for (code2, name) in &targets {
            match Self::best_for(&cands, code2) {
                Some(c) => {
                    let sc = c.get("score").and_then(|v| v.as_f64()).unwrap_or(0.0);
                    match self.download(radarr_id, c, code2).await {
                        Ok(()) => info!("[subtitles] requested {name} for '{title}' (score {sc:.0})"),
                        Err(e) => warn!("[subtitles] {name} download POST failed for '{title}': {e:#}"),
                    }
                    attempted.push((code2.clone(), name.clone()));
                }
                None => none.push(name.clone()),
            }
        }

        // Let Bazarr score/keep/place the sub, then confirm against actual state.
        let mut got = Vec::new();
        let mut not_kept = Vec::new();
        if !attempted.is_empty() {
            tokio::time::sleep(Duration::from_secs(4)).await;
            let still_missing = self.missing_code2(radarr_id).await.unwrap_or_default();
            for (code2, name) in &attempted {
                if still_missing.iter().any(|m| m == code2) {
                    not_kept.push(name.clone());
                } else {
                    got.push(name.clone());
                }
            }
        }

        // If anything landed, nudge Jellyfin to scan so it appears (~10–15s).
        if !got.is_empty() {
            self.jellyfin_refresh().await;
        }

        let mut parts = Vec::new();
        if !got.is_empty() {
            let tail = if self.jellyfin.is_some() {
                " — it'll show in Jellyfin in a few seconds 🎬"
            } else {
                " (auto-syncing now) 🎬"
            };
            parts.push(format!("Downloaded {} subtitles for **{label}**{tail}", got.join(" + ")));
        }
        if !not_kept.is_empty() {
            // a sub existed but Bazarr rejected it — almost always a below-threshold
            // (poor-match, e.g. CAM-rip) sub or a failed sync.
            parts.push(format!("found a {} subtitle but it didn't meet the quality bar, so I didn't keep it", not_kept.join("/")));
        }
        if !none.is_empty() {
            parts.push(format!("no {} subtitle was available at all", none.join("/")));
        }
        if got.is_empty() {
            // nothing landed — lead with an apology rather than a 🎬 claim.
            return Ok(format!("Sorry — couldn't get subtitles for **{label}**: {}.", parts.join("; ")));
        }
        Ok(format!("{}.", parts.join("; ")))
    }

    // ---------- TV (Sonarr side) ----------

    /// Resolve a free-text show title to a Bazarr series row (exact title, then
    /// substring). Year token in the query disambiguates.
    async fn find_series(&self, query: &str) -> Result<Option<Value>> {
        let v = self.get("/api/series?length=-1").await?;
        let series = v.get("data").and_then(|d| d.as_array()).cloned().unwrap_or_default();
        let q = query.trim().to_lowercase();
        let year: Option<String> = q
            .split(|c: char| !c.is_ascii_digit())
            .find(|t| t.len() == 4 && t.chars().all(|c| c.is_ascii_digit()))
            .map(str::to_string);
        let qn = q.replace(year.as_deref().unwrap_or(""), "").trim().to_string();
        let title_of = |m: &Value| m.get("title").and_then(|t| t.as_str()).unwrap_or("").to_lowercase();
        if let Some(s) = series.iter().find(|m| title_of(m) == qn) {
            return Ok(Some(s.clone()));
        }
        if let Some(s) = series.iter().find(|m| !qn.is_empty() && title_of(m).contains(&qn)) {
            return Ok(Some(s.clone()));
        }
        Ok(None)
    }

    async fn series_episodes(&self, series_id: i64) -> Result<Vec<Value>> {
        let v = self.get(&format!("/api/episodes?seriesid[]={series_id}")).await?;
        Ok(v.get("data").and_then(|d| d.as_array()).cloned().unwrap_or_default())
    }

    async fn provider_search_episode(&self, episode_id: i64) -> Result<Vec<Value>> {
        let v = self.get(&format!("/api/providers/episodes?episodeid={episode_id}")).await?;
        Ok(v.get("data").and_then(|d| d.as_array()).cloned().unwrap_or_default())
    }

    async fn download_episode(&self, episode_id: i64, cand: &Value, code2: &str) -> Result<()> {
        let b = |k: &str| cand.get(k).and_then(|v| v.as_bool()).unwrap_or(false).to_string();
        let form = [
            ("episodeid", episode_id.to_string()),
            ("provider", cand.get("provider").and_then(|v| v.as_str()).unwrap_or_default().to_string()),
            ("subtitle", cand.get("subtitle").and_then(|v| v.as_str()).unwrap_or_default().to_string()),
            ("hi", b("hearing_impaired")),
            ("forced", b("forced")),
            ("original_format", b("original_format")),
            ("language", code2.to_string()),
        ];
        let resp = self
            .client
            .post(format!("{}/api/providers/episodes", self.base))
            .header("X-API-KEY", &self.api_key)
            .form(&form)
            .send()
            .await
            .context("Bazarr unreachable")?;
        if !resp.status().is_success() {
            bail!("episode download HTTP {}", resp.status());
        }
        Ok(())
    }

    /// Languages still wanted for one episode, honoring an optional filter.
    fn episode_wants(e: &Value, lang_filter: &Option<(String, String)>) -> Vec<(String, String)> {
        let miss = Self::missing_langs(e);
        match lang_filter {
            Some((c, n)) => {
                if miss.iter().any(|(mc, _)| mc == c) {
                    vec![(c.clone(), n.clone())]
                } else {
                    vec![]
                }
            }
            None => miss,
        }
    }

    fn fmt_se(e: &Value) -> String {
        format!(
            "S{:02}E{:02}",
            e.get("season").and_then(|v| v.as_i64()).unwrap_or(0),
            e.get("episode").and_then(|v| v.as_i64()).unwrap_or(0)
        )
    }

    /// Fetch the best sub per wanted language for each target episode, then fire
    /// a single Jellyfin scan if anything landed. Returns the count of episodes
    /// where at least one sub was downloaded. Shared by the inline path and the
    /// background whole-series worker. `on_progress` (inline only) emits
    /// per-episode breadcrumbs; the background worker passes None (no waiter).
    async fn process_episodes(
        &self,
        targets: &[Value],
        lang_filter: &Option<(String, String)>,
        stitle: &str,
        on_progress: Option<&ProgressCallback>,
    ) -> usize {
        let total = targets.len();
        let mut done_eps = 0usize;
        for (i, e) in targets.iter().enumerate() {
            let want = Self::episode_wants(e, lang_filter);
            if want.is_empty() {
                continue;
            }
            let eid = e.get("sonarrEpisodeId").and_then(|v| v.as_i64()).unwrap_or(0);
            if let Some(cb) = on_progress {
                let mut cb = cb.lock().await;
                cb(format!("[{}/{}] {} {}…", i + 1, total, stitle, Self::fmt_se(e))).await;
            }
            let cands = match self.provider_search_episode(eid).await {
                Ok(c) => c,
                Err(err) => {
                    warn!("[subtitles] episode search failed ({}): {err:#}", Self::fmt_se(e));
                    continue;
                }
            };
            let mut any = false;
            for (code2, _name) in &want {
                if let Some(c) = Self::best_for(&cands, code2) {
                    match self.download_episode(eid, c, code2).await {
                        Ok(()) => any = true,
                        Err(err) => warn!("[subtitles] episode download failed ({}): {err:#}", Self::fmt_se(e)),
                    }
                }
            }
            if any {
                done_eps += 1;
            }
        }
        if done_eps > 0 {
            self.jellyfin_refresh().await;
        }
        done_eps
    }

    /// TV path: resolve the series, pick target episodes (one S/E, a whole season,
    /// or all episodes currently missing subs), fetch the best sub per wanted
    /// language for each, then one Jellyfin scan. Small jobs run inline; a job
    /// bigger than the inline cap is handed to a background worker (when a Matrix
    /// transport + room are available) instead of being truncated.
    async fn handle_series(
        &self,
        query: &str,
        lang: Option<&str>,
        season: Option<i64>,
        episode: Option<i64>,
        action: &str,
        ctx: &ToolContext,
    ) -> Result<String> {
        const MAX_EPISODES: usize = 8;
        let Some(series) = self.find_series(query).await? else {
            return Ok(format!("I couldn't find the show \"{query}\" in the library."));
        };
        let sid = series.get("sonarrSeriesId").and_then(|v| v.as_i64()).context("series has no sonarrSeriesId")?;
        let stitle = series.get("title").and_then(|v| v.as_str()).unwrap_or("the show").to_string();

        // Validate an explicit language up front.
        let lang_filter: Option<(String, String)> = match lang {
            Some(l) => match Self::norm_lang(l) {
                Some((c, n)) => Some((c.to_string(), n.to_string())),
                None => return Ok(format!("I can fetch English or Spanish subtitles — which one for **{stitle}**?")),
            },
            None => None,
        };

        let eps = self.series_episodes(sid).await?;
        let specific = season.is_some() && episode.is_some();
        let mut targets: Vec<Value> = eps
            .into_iter()
            .filter(|e| {
                let s = e.get("season").and_then(|v| v.as_i64());
                let ep = e.get("episode").and_then(|v| v.as_i64());
                match (season, episode) {
                    (Some(se), Some(en)) => s == Some(se) && ep == Some(en),
                    (Some(se), None) => s == Some(se),
                    _ => true,
                }
            })
            .collect();

        if targets.is_empty() {
            return Ok(format!("I couldn't find that episode of **{stitle}**."));
        }
        if !specific {
            targets.retain(|e| !Self::episode_wants(e, &lang_filter).is_empty());
        }
        if targets.is_empty() || (specific && Self::episode_wants(&targets[0], &lang_filter).is_empty()) {
            return Ok(format!("**{stitle}** already has all its wanted subtitles. ✅"));
        }

        // 'search' → preview the first target episode only (keeps it cheap).
        if action == "search" {
            let e = &targets[0];
            let eid = e.get("sonarrEpisodeId").and_then(|v| v.as_i64()).unwrap_or(0);
            let cands = self.provider_search_episode(eid).await?;
            let langs = if let Some(lf) = &lang_filter { vec![lf.clone()] } else { Self::missing_langs(e) };
            let mut lines = Vec::new();
            for (c, n) in &langs {
                match Self::best_for(&cands, c) {
                    Some(cd) => lines.push(format!(
                        "- {n}: best {} (score {:.0})",
                        cd.get("provider").and_then(|v| v.as_str()).unwrap_or("?"),
                        cd.get("score").and_then(|v| v.as_f64()).unwrap_or(0.0)
                    )),
                    None => lines.push(format!("- {n}: none found")),
                }
            }
            return Ok(format!("Available subtitles for **{stitle}** {}:\n{}", Self::fmt_se(e), lines.join("\n")));
        }

        // 'get' → fetch subs for the target episodes.
        let total = targets.len();

        // A big job (> the inline cap) is slow (~30–45s/episode), so when we have
        // a Matrix room to report back to we run it in the BACKGROUND instead of
        // truncating: return "working on it" now and post the result when done.
        // `channel_id` starting with '!' identifies a real Matrix room — excludes
        // voice (device_id) and scheduler/command contexts, which fall through to
        // the bounded inline path below.
        if total > MAX_EPISODES && self.transport.is_some() && ctx.channel_id.starts_with('!') {
            let bg = self.backend_clone();
            let transport = self.transport.clone().expect("transport checked above");
            let channel = ctx.channel_id.clone();
            let targets_owned: Vec<Value> = targets.clone();
            let lf = lang_filter.clone();
            let title = stitle.clone();
            tokio::spawn(async move {
                let n = targets_owned.len();
                let done = bg.process_episodes(&targets_owned, &lf, &title, None).await;
                let msg = if done > 0 {
                    format!(
                        "✅ Subtitles for **{title}**: fetched subs for {done} of {n} missing episode(s) — they'll show in Jellyfin shortly. 🎬"
                    )
                } else {
                    format!(
                        "⚠️ Finished **{title}**: no usable subtitles were available for any of the {n} missing episodes (providers came up empty — common for episode Spanish)."
                    )
                };
                if let Err(e) = transport.send_message(&channel, &msg, None).await {
                    warn!("[subtitles] failed to post background series result to {channel}: {e:#}");
                }
            });
            return Ok(format!(
                "Working on subtitles for **{stitle}** in the background — {total} episodes are missing subs (~30–45s each, so give it a while). I'll post here when it's done. 🎬"
            ));
        }

        // Inline path: bounded so an interactive reply isn't held too long.
        let capped = total.min(MAX_EPISODES);
        let done_eps = self
            .process_episodes(&targets[..capped], &lang_filter, &stitle, ctx.on_progress.as_ref())
            .await;

        let tail = if self.jellyfin.is_some() {
            " — they'll show in Jellyfin shortly 🎬"
        } else {
            " (auto-syncing now) 🎬"
        };

        let mut msg = if specific {
            if done_eps > 0 {
                format!("Downloaded subtitles for **{stitle}** {}{tail}", Self::fmt_se(&targets[0]))
            } else {
                format!("Sorry — couldn't find a usable subtitle for **{stitle}** {}.", Self::fmt_se(&targets[0]))
            }
        } else if done_eps > 0 {
            format!("Downloaded subtitles for {done_eps} episode(s) of **{stitle}**{tail}")
        } else {
            format!("Sorry — couldn't find usable subtitles for the missing episodes of **{stitle}**.")
        };
        if total > capped {
            msg.push_str(&format!(" (Handled the first {capped} of {total} missing episodes — ask again to continue.)"));
        }
        Ok(msg)
    }
}
