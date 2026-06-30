//! YouTube tool — fetch a video's transcript via `yt-dlp` and summarize it.
//!
//! No good Rust YouTube-transcript library exists, so we shell out to the
//! standalone `yt-dlp` binary (configurable path) to pull auto-generated
//! captions as VTT, strip the VTT to plain text, and run an LLM summary pass
//! (same `chat_with_system` path as the calendar/email tools). yt-dlp is invoked
//! with argv (never a shell string) and the URL is host-validated to YouTube, so
//! there's no command-injection or open-SSRF surface.
//!
//! Dependency: `yt-dlp` on the host (see `[tools.youtube] binary`). Admin/adult.

use std::time::Duration as StdDuration;

use anyhow::{anyhow, Context, Result};
use async_trait::async_trait;
use serde::Deserialize;
use serde_json::json;
use tracing::{debug, warn};

use super::{FunctionDefinition, Tool, ToolContext, ToolDefinition};
use crate::config::YoutubeConfig;
use crate::llm::LlmClient;
use std::sync::Arc;

/// Hard cap on transcript chars fed to the LLM (a long video's captions can be
/// huge; the summary doesn't need every word).
const TRANSCRIPT_CHAR_LIMIT: usize = 24_000;
/// Wall-clock budget for the yt-dlp subprocess.
const YTDLP_TIMEOUT: StdDuration = StdDuration::from_secs(90);

const SUMMARY_PROMPT: &str = r#"You summarize a YouTube video from its (auto-generated, possibly noisy) transcript.
Output, in this order, concise and skimmable — no preamble:
- **TL;DR** — 1-2 sentences.
- **Key points** — 3-7 bullets of the actual substance.
- **Notable moments** — quotes or specifics worth surfacing, if any (else omit).
Do not invent content that isn't supported by the transcript. If the transcript is too sparse to summarize, say so plainly."#;

#[derive(Deserialize)]
struct YoutubeArgs {
    url: String,
    #[serde(default)]
    lang: Option<String>,
}

pub struct YoutubeTool {
    llm: Arc<LlmClient>,
    binary: String,
    default_lang: String,
}

impl YoutubeTool {
    pub fn new(llm: Arc<LlmClient>, cfg: &YoutubeConfig) -> Option<Self> {
        if !cfg.enabled.unwrap_or(false) {
            return None;
        }
        Some(Self {
            llm,
            binary: cfg
                .binary
                .clone()
                .filter(|b| !b.trim().is_empty())
                .unwrap_or_else(|| "yt-dlp".to_string()),
            default_lang: cfg
                .default_lang
                .clone()
                .filter(|l| !l.trim().is_empty())
                .unwrap_or_else(|| "en".to_string()),
        })
    }

    async fn run(&self, url: &str, lang: &str) -> Result<String> {
        validate_youtube_url(url)?;

        // Per-call temp dir for the VTT output; cleaned up at the end.
        let dir = std::env::temp_dir().join(format!("muninn-yt-{:016x}", rand::random::<u64>()));
        tokio::fs::create_dir_all(&dir)
            .await
            .context("create yt-dlp temp dir")?;
        let out_tmpl = dir.join("cap").to_string_lossy().to_string();

        // One invocation: print metadata to stdout AND write captions to the temp
        // dir. argv form — the URL is never interpreted by a shell.
        // A bounded lang list, NOT a wildcard: `en.*` matched every "English from
        // <X>" auto-caption track (en-de-DE, en-ja, en-es-419, …), so yt-dlp tried
        // to download all 7+ and YouTube 429'd — sometimes writing nothing. The
        // plain code + `-orig` cover virtually every English-captioned video.
        let lang_filter = format!("{lang},{lang}-orig,{lang}-US,{lang}-GB");
        let result = tokio::time::timeout(
            YTDLP_TIMEOUT,
            tokio::process::Command::new(&self.binary)
                .args([
                    "--skip-download",
                    "--write-auto-subs",
                    "--write-subs",
                    "--sub-langs",
                    &lang_filter,
                    "--sub-format",
                    "vtt",
                    "--no-playlist",
                    "--no-warnings",
                    "--print",
                    "%(title)s\t%(uploader)s\t%(duration_string)s\t%(view_count)s",
                    "-o",
                    &out_tmpl,
                    url,
                ])
                .output(),
        )
        .await;

        let output = match result {
            Ok(Ok(o)) => o,
            Ok(Err(e)) => {
                let _ = tokio::fs::remove_dir_all(&dir).await;
                if e.kind() == std::io::ErrorKind::NotFound {
                    return Err(anyhow!(
                        "yt-dlp not found (looked for '{}'). Install it on the host or set [tools.youtube] binary.",
                        self.binary
                    ));
                }
                return Err(anyhow!("failed to run yt-dlp: {e}"));
            }
            Err(_) => {
                let _ = tokio::fs::remove_dir_all(&dir).await;
                return Err(anyhow!("yt-dlp timed out after {}s", YTDLP_TIMEOUT.as_secs()));
            }
        };

        let meta_line = String::from_utf8_lossy(&output.stdout).trim().to_string();
        if !output.status.success() && meta_line.is_empty() {
            let err = String::from_utf8_lossy(&output.stderr);
            let _ = tokio::fs::remove_dir_all(&dir).await;
            let snippet: String = err.lines().last().unwrap_or("").chars().take(200).collect();
            return Err(anyhow!(
                "yt-dlp could not process the video{}",
                if snippet.is_empty() { String::new() } else { format!(": {snippet}") }
            ));
        }

        // Read whatever .vtt landed (first match).
        let vtt = read_first_vtt(&dir).await;
        let _ = tokio::fs::remove_dir_all(&dir).await;

        let (title, uploader, duration, views) = parse_meta(&meta_line);
        let transcript = match vtt {
            Some(v) => vtt_to_text(&v),
            None => {
                return Ok(format!(
                    "📺 {title}{} — no transcript/captions available for this video (yt-dlp found no {lang} subtitles), so I can't summarize it.",
                    uploader.map(|u| format!(" — {u}")).unwrap_or_default()
                ));
            }
        };
        if transcript.trim().is_empty() {
            return Ok(format!("📺 {title} — the captions were empty after cleanup; nothing to summarize."));
        }

        let clipped: String = transcript.chars().take(TRANSCRIPT_CHAR_LIMIT).collect();
        let header = format!(
            "Title: {title}\nChannel: {}\nDuration: {}\nViews: {}\n\nTranscript:\n{clipped}",
            uploader.clone().unwrap_or_else(|| "(unknown)".into()),
            duration.clone().unwrap_or_else(|| "(unknown)".into()),
            views.clone().unwrap_or_else(|| "(unknown)".into()),
        );

        let summary = self
            .llm
            .chat_with_system(SUMMARY_PROMPT, &header)
            .await
            .context("LLM summary of YouTube transcript failed")?;

        let mut out = format!("📺 **{title}**");
        if let Some(u) = uploader {
            out.push_str(&format!(" — {u}"));
        }
        if let Some(d) = duration {
            out.push_str(&format!(" ({d})"));
        }
        out.push_str("\n\n");
        out.push_str(summary.trim());
        Ok(out)
    }
}

/// Accept only http(s) YouTube URLs (youtube.com / youtu.be and subdomains).
/// Keeps the tool to its name and avoids yt-dlp becoming an open fetch-anything
/// SSRF vector from an LLM-supplied URL.
fn validate_youtube_url(url: &str) -> Result<()> {
    let u = url.trim();
    let rest = u
        .strip_prefix("https://")
        .or_else(|| u.strip_prefix("http://"))
        .ok_or_else(|| anyhow!("URL must start with http(s)://"))?;
    let host = rest.split(['/', '?', '#']).next().unwrap_or("").to_lowercase();
    let host = host.strip_prefix("www.").unwrap_or(&host);
    let ok = host == "youtube.com"
        || host == "youtu.be"
        || host == "m.youtube.com"
        || host == "music.youtube.com"
        || host.ends_with(".youtube.com");
    if ok {
        Ok(())
    } else {
        Err(anyhow!("only YouTube URLs are supported (got host '{host}')"))
    }
}

fn parse_meta(line: &str) -> (String, Option<String>, Option<String>, Option<String>) {
    let mut it = line.split('\t');
    let title = it.next().filter(|s| !s.is_empty() && *s != "NA").unwrap_or("(untitled)").to_string();
    let clean = |s: Option<&str>| s.filter(|x| !x.is_empty() && *x != "NA").map(|x| x.to_string());
    (title, clean(it.next()), clean(it.next()), clean(it.next()))
}

async fn read_first_vtt(dir: &std::path::Path) -> Option<String> {
    let mut rd = tokio::fs::read_dir(dir).await.ok()?;
    while let Ok(Some(entry)) = rd.next_entry().await {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) == Some("vtt") {
            if let Ok(s) = tokio::fs::read_to_string(&path).await {
                return Some(s);
            }
        }
    }
    None
}

/// Strip WebVTT to readable plain text: drop the header, cue timing/ids, and
/// inline tags, then collapse the rolling-duplicate lines auto-captions emit.
fn vtt_to_text(vtt: &str) -> String {
    let mut lines: Vec<String> = Vec::new();
    for raw in vtt.lines() {
        let line = raw.trim();
        if line.is_empty()
            || line == "WEBVTT"
            || line.starts_with("Kind:")
            || line.starts_with("Language:")
            || line.starts_with("NOTE")
            || line.contains("-->")
        {
            continue;
        }
        // A standalone cue number/id.
        if line.chars().all(|c| c.is_ascii_digit()) {
            continue;
        }
        let cleaned = strip_vtt_tags(line);
        let cleaned = cleaned.trim();
        if cleaned.is_empty() {
            continue;
        }
        // Collapse consecutive duplicates (auto-captions repeat each line as it
        // "rolls"); also skip a line wholly contained in the previous one.
        match lines.last() {
            Some(prev) if prev == cleaned => {}
            Some(prev) if prev.ends_with(cleaned) => {}
            _ => lines.push(cleaned.to_string()),
        }
    }
    lines.join(" ")
}

/// Remove VTT inline markup: timestamp tags `<00:00:01.000>` and `<c>`/`</c>`
/// styling, plus decode the handful of escaped entities VTT uses.
fn strip_vtt_tags(s: &str) -> String {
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
    out.replace("&nbsp;", " ")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&amp;", "&")
}

#[async_trait]
impl Tool for YoutubeTool {
    fn name(&self) -> &str {
        "youtube"
    }

    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            tool_type: "function".to_string(),
            function: FunctionDefinition {
                name: "youtube".to_string(),
                description: "Summarize a YouTube video from its transcript. Give the video `url`; \
returns a TL;DR + key points + notable moments. Use this for any 'what's this video about / \
summarize this YouTube link' request — do NOT try to fetch or scrape YouTube yourself."
                    .to_string(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "url": { "type": "string", "description": "The YouTube video URL (youtube.com or youtu.be)." },
                        "lang": { "type": "string", "description": "Caption language to prefer (default en)." }
                    },
                    "required": ["url"]
                }),
            },
        }
    }

    async fn execute(&self, arguments: &str, _ctx: &ToolContext) -> Result<String> {
        let args: YoutubeArgs =
            serde_json::from_str(arguments).context("Failed to parse youtube arguments")?;
        let lang = args.lang.unwrap_or_else(|| self.default_lang.clone());
        debug!("youtube url={} lang={lang}", args.url);
        self.run(args.url.trim(), &lang).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_youtube_hosts() {
        assert!(validate_youtube_url("https://www.youtube.com/watch?v=abc").is_ok());
        assert!(validate_youtube_url("https://youtu.be/abc").is_ok());
        assert!(validate_youtube_url("http://m.youtube.com/watch?v=abc").is_ok());
        assert!(validate_youtube_url("https://example.com/watch?v=abc").is_err());
        assert!(validate_youtube_url("https://youtube.com.evil.com/x").is_err());
        assert!(validate_youtube_url("ftp://youtube.com/x").is_err());
    }

    #[test]
    fn vtt_cleans_and_dedups() {
        let vtt = "WEBVTT\nKind: captions\nLanguage: en\n\n1\n00:00:00.000 --> 00:00:02.000\n<c>Hello</c> there\n\n2\n00:00:02.000 --> 00:00:04.000\nHello there\n\n3\n00:00:04.000 --> 00:00:06.000\n<00:00:04.500>world it is\n";
        let txt = vtt_to_text(vtt);
        assert_eq!(txt, "Hello there world it is");
    }

    #[test]
    fn parse_meta_tab_separated_with_na() {
        let (t, u, d, v) = parse_meta("My Vid\tCool Channel\t10:32\tNA");
        assert_eq!(t, "My Vid");
        assert_eq!(u.as_deref(), Some("Cool Channel"));
        assert_eq!(d.as_deref(), Some("10:32"));
        assert_eq!(v, None);
    }

    #[test]
    fn strip_tags_and_entities() {
        assert_eq!(strip_vtt_tags("<c.colorE5E5E5>hi</c>&amp;bye"), "hi&bye");
    }
}
