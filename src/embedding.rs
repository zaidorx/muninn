use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use tracing::{debug, warn};

/// Ollama embedding client for generating semantic vectors.
pub struct EmbeddingClient {
    url: String,
    model: String,
    client: reqwest::Client,
}

#[derive(Serialize)]
struct EmbedRequest<'a> {
    model: &'a str,
    input: &'a str,
}

#[derive(Deserialize)]
struct EmbedResponse {
    embeddings: Vec<Vec<f32>>,
}

impl EmbeddingClient {
    pub fn new(url: String, model: String) -> Self {
        let client = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(10))
            .build()
            .unwrap_or_default();

        Self { url, model, client }
    }

    /// Generate a 768-dim embedding for the given text.
    pub async fn embed(&self, text: &str) -> Result<Vec<f32>> {
        let url = format!("{}/api/embed", self.url);

        let request = EmbedRequest {
            model: &self.model,
            input: text,
        };

        debug!("Embedding {} chars via Ollama", text.len());

        let response = self
            .client
            .post(&url)
            .json(&request)
            .send()
            .await
            .context("Failed to reach Ollama")?;

        if !response.status().is_success() {
            let status = response.status();
            let body = response.text().await.unwrap_or_default();
            anyhow::bail!("Ollama error {status}: {body}");
        }

        let body: EmbedResponse = response
            .json()
            .await
            .context("Failed to parse Ollama response")?;

        body.embeddings
            .into_iter()
            .next()
            .context("Empty embeddings array from Ollama")
    }

    /// Check if Ollama is reachable.
    pub async fn health_check(&self) -> bool {
        let url = format!("{}/api/tags", self.url);
        match self.client.get(&url).send().await {
            Ok(resp) => resp.status().is_success(),
            Err(e) => {
                warn!("Ollama health check failed: {e}");
                false
            }
        }
    }
}
