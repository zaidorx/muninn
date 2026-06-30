use anyhow::{Context, Result};
use async_trait::async_trait;
use reqwest::Client;
use serde::Deserialize;
use serde_json::json;
use tracing::debug;

use super::{FunctionDefinition, Tool, ToolContext, ToolDefinition};

pub struct WebSearchTool {
    client: Client,
    searxng_url: String,
    max_results: usize,
}

#[derive(Deserialize)]
struct SearchArgs {
    query: String,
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

impl WebSearchTool {
    pub fn new(searxng_url: &str, max_results: usize) -> Self {
        Self {
            client: Client::new(),
            searxng_url: searxng_url.trim_end_matches('/').to_string(),
            max_results,
        }
    }
}

#[async_trait]
impl Tool for WebSearchTool {
    fn name(&self) -> &str {
        "web_search"
    }

    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            tool_type: "function".to_string(),
            function: FunctionDefinition {
                name: "web_search".to_string(),
                description: "Search the web for a SINGLE fact or quick current-info lookup (recent events, news, a price, when something happened) that one or two results answer. For an OPEN-ENDED or MULTI-PART question that needs several sources synthesized into a written, cited brief (a 'research / investigate / analyze / compare' request), use the `research` tool instead — don't loop web_search + fetch yourself.".to_string(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "The search query"
                        }
                    },
                    "required": ["query"]
                }),
            },
        }
    }

    async fn execute(&self, arguments: &str, _ctx: &ToolContext) -> Result<String> {
        let args: SearchArgs =
            serde_json::from_str(arguments).context("Failed to parse search arguments")?;

        debug!("Web search: {}", args.query);

        let response = self
            .client
            .get(format!("{}/search", self.searxng_url))
            .query(&[
                ("q", args.query.as_str()),
                ("format", "json"),
                ("language", "en"),
            ])
            .send()
            .await
            .context("Failed to reach SearXNG")?
            .json::<SearxResponse>()
            .await
            .context("Failed to parse SearXNG response")?;

        let results: Vec<&SearxResult> = response.results.iter().take(self.max_results).collect();

        if results.is_empty() {
            return Ok("No results found.".to_string());
        }

        // Format results concisely for the LLM
        let mut output = String::new();
        for (i, r) in results.iter().enumerate() {
            output.push_str(&format!("{}. {}\n", i + 1, r.title));
            output.push_str(&format!("   {}\n", r.url));
            if let Some(content) = &r.content {
                let snippet = content.chars().take(200).collect::<String>();
                output.push_str(&format!("   {snippet}\n"));
            }
            output.push('\n');
        }

        debug!("Search returned {} results", results.len());
        Ok(output)
    }
}
