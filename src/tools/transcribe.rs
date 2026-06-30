use std::process::Stdio;
use std::time::Duration;

use anyhow::{Context, Result};
use async_trait::async_trait;
use serde::Deserialize;
use serde_json::{json, Value};
use tokio::process::Command;
use tracing::{debug, info};

use super::{FunctionDefinition, Tool, ToolContext, ToolDefinition};

pub struct TranscribeTool {
    client: reqwest::Client,
    stt_url: String,
    bearer_token: Option<String>,
    language: String,
    /// When Some, use the OpenAI-compatible `/v1/audio/transcriptions` multipart
    /// API (direct to a speaches/whisper engine) with this model id. When None,
    /// use the Home Assistant STT REST API. See `config::stt_model`.
    model: Option<String>,
}

#[derive(Deserialize)]
struct TranscribeArgs {
    path: String,
    #[serde(default)]
    language: Option<String>,
}

impl TranscribeTool {
    pub fn new(
        stt_url: &str,
        bearer_token: Option<&str>,
        default_language: &str,
        model: Option<&str>,
    ) -> Self {
        Self {
            client: reqwest::Client::builder()
                .timeout(Duration::from_secs(120))
                .build()
                .expect("Failed to build HTTP client"),
            stt_url: stt_url.trim_end_matches('/').to_string(),
            bearer_token: bearer_token.map(|s| s.to_string()),
            language: default_language.to_string(),
            model: model.map(|s| s.to_string()),
        }
    }

    /// Decode the input audio with ffmpeg and emit 16kHz mono PCM WAV bytes.
    async fn to_pcm_wav(path: &str) -> Result<Vec<u8>> {
        let output = Command::new("ffmpeg")
            .args([
                "-loglevel", "error",
                "-i", path,
                "-f", "wav",
                "-acodec", "pcm_s16le",
                "-ac", "1",
                "-ar", "16000",
                "pipe:1",
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .output()
            .await
            .context("Failed to spawn ffmpeg")?;

        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            anyhow::bail!("ffmpeg failed ({}): {}", output.status, stderr.trim());
        }
        Ok(output.stdout)
    }

    /// Transcribe a file on disk to text. Shared by the tool interface and the
    /// bot's upfront audio-message handler.
    pub async fn transcribe_path(&self, path: &str, language: Option<&str>) -> Result<String> {
        let lang = language.unwrap_or(&self.language);
        debug!("Transcribe: {} (lang={})", path, lang);
        let wav = Self::to_pcm_wav(path).await?;
        let byte_count = wav.len();

        // Two backends: OpenAI-compatible (speaches, direct to the engine) when a
        // model is configured, else the Home Assistant STT REST API. Both return
        // a JSON body with a top-level "text" field, so response handling is shared.
        let resp = if let Some(model) = &self.model {
            let part = reqwest::multipart::Part::bytes(wav)
                .file_name("audio.wav")
                .mime_str("audio/wav")
                .context("Failed to build multipart audio part")?;
            let form = reqwest::multipart::Form::new()
                .part("file", part)
                .text("model", model.clone())
                .text("language", lang.to_string())
                .text("response_format", "json");
            let mut req = self.client.post(&self.stt_url).multipart(form);
            if let Some(token) = self.bearer_token.as_deref().filter(|t| !t.is_empty()) {
                req = req.header("Authorization", format!("Bearer {token}"));
            }
            req.send().await.context("Failed to reach STT endpoint")?
        } else {
            let speech_content = format!(
                "format=wav; codec=pcm; sample_rate=16000; bit_rate=16; channel=1; language={lang}"
            );
            let mut req = self
                .client
                .post(&self.stt_url)
                .header("X-Speech-Content", speech_content)
                .header("Content-Type", "audio/wav")
                .body(wav);
            if let Some(token) = self.bearer_token.as_deref().filter(|t| !t.is_empty()) {
                req = req.header("Authorization", format!("Bearer {token}"));
            }
            req.send().await.context("Failed to reach STT endpoint")?
        };
        let status = resp.status();
        let body_text = resp.text().await.unwrap_or_default();
        if !status.is_success() {
            anyhow::bail!("STT endpoint returned HTTP {status}: {body_text}");
        }

        let body: Value = serde_json::from_str(&body_text)
            .with_context(|| format!("Failed to parse STT response: {body_text}"))?;
        let text = body
            .get("text")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_string();

        info!("Transcribed {} chars from {} ({} audio bytes)", text.len(), path, byte_count);
        Ok(text)
    }
}

#[async_trait]
impl Tool for TranscribeTool {
    fn name(&self) -> &str {
        "transcribe"
    }

    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            tool_type: "function".to_string(),
            function: FunctionDefinition {
                name: "transcribe".to_string(),
                description: "Transcribe an audio file to text. Takes an absolute local file path and returns the transcribed text.".to_string(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "Absolute path to the audio file on disk."
                        },
                        "language": {
                            "type": "string",
                            "description": "Optional BCP-47 language code (e.g. 'en', 'es'). Defaults to English if not specified."
                        }
                    },
                    "required": ["path"]
                }),
            },
        }
    }

    async fn execute(&self, arguments: &str, _ctx: &ToolContext) -> Result<String> {
        let args: TranscribeArgs =
            serde_json::from_str(arguments).context("Failed to parse transcribe arguments")?;
        self.transcribe_path(&args.path, args.language.as_deref()).await
    }
}

