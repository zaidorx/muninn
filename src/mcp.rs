//! MCP (Model Context Protocol) client.
//!
//! Supports two transports:
//!   * **stdio** — spawn an MCP server as a child process, newline-delimited
//!     JSON-RPC 2.0 over stdin/stdout.
//!   * **http**  — POST JSON-RPC 2.0 to an HTTP endpoint (e.g. docs-mcp on
//!     Muninn at :7780/rpc). Stateless per-request; no session tracking.
//!
//! Both transports use the same `tools/list` discovery on startup and the
//! same `tools/call` routing at runtime.

use std::collections::HashMap;
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use anyhow::{Context, Result, anyhow};
use reqwest::header::{HeaderMap, HeaderName, HeaderValue};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, Command};
use tokio::sync::Mutex;
use tracing::{debug, error, info, warn};

use crate::config::{McpServerConfig, McpServerKind};
use crate::tools::{FunctionDefinition, ToolDefinition};

// ── JSON-RPC types ─────────────────────────────────────────────

#[derive(Serialize)]
struct JsonRpcRequest {
    jsonrpc: &'static str,
    id: u64,
    method: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    params: Option<Value>,
}

#[derive(Deserialize, Debug)]
struct JsonRpcResponse {
    #[allow(dead_code)]
    jsonrpc: String,
    #[allow(dead_code)]
    id: Option<u64>,
    result: Option<Value>,
    error: Option<JsonRpcError>,
}

#[derive(Deserialize, Debug)]
struct JsonRpcError {
    #[allow(dead_code)]
    code: i64,
    message: String,
}

// ── MCP tool/content types ─────────────────────────────────────

#[derive(Deserialize, Debug, Clone)]
pub struct McpTool {
    pub name: String,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default, rename = "inputSchema")]
    pub input_schema: Option<Value>,
}

#[derive(Deserialize, Debug)]
struct McpToolResult {
    content: Vec<McpContent>,
    #[serde(default)]
    #[allow(dead_code)]
    is_error: bool,
}

#[derive(Deserialize, Debug)]
struct McpContent {
    #[serde(rename = "type")]
    content_type: String,
    #[serde(default)]
    text: Option<String>,
}

// ── Transport ─────────────────────────────────────────────────

enum Transport {
    Stdio {
        stdin: Mutex<tokio::process::ChildStdin>,
        stdout: Mutex<BufReader<tokio::process::ChildStdout>>,
        #[allow(dead_code)]
        child: Child,
    },
    Http {
        client: reqwest::Client,
        url: String,
        /// Static headers (Content-Type, Accept, plus any user-configured
        /// like `X-Docs-Client`). The required dual Accept is injected by
        /// `build_http` so callers don't have to know about streamable-http.
        headers: HeaderMap,
        /// MCP streamable-http session id. Captured from the response's
        /// `Mcp-Session-Id` header on the first call (typically `initialize`)
        /// and resent on every subsequent request. Servers that don't issue
        /// session ids (e.g. plain JSON-RPC like docs-mcp) leave this `None`
        /// and the header is simply not sent.
        session_id: Mutex<Option<String>>,
    },
}

// ── Single MCP server connection ───────────────────────────────

struct McpConnection {
    transport: Transport,
    next_id: AtomicU64,
}

impl McpConnection {
    /// Send a JSON-RPC request and wait for the response.
    async fn call(&self, method: &str, params: Option<Value>) -> Result<Value> {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let request = JsonRpcRequest {
            jsonrpc: "2.0",
            id,
            method: method.to_string(),
            params,
        };

        match &self.transport {
            Transport::Stdio { stdin, stdout, .. } => {
                let mut line = serde_json::to_string(&request)?;
                line.push('\n');

                {
                    let mut s = stdin.lock().await;
                    s.write_all(line.as_bytes()).await?;
                    s.flush().await?;
                }

                let mut out = stdout.lock().await;
                let mut buf = String::new();
                loop {
                    buf.clear();
                    let n = tokio::time::timeout(
                        std::time::Duration::from_secs(30),
                        out.read_line(&mut buf),
                    )
                    .await
                    .map_err(|_| anyhow!("MCP server response timeout"))?
                    .context("Failed to read from MCP server")?;

                    if n == 0 {
                        anyhow::bail!("MCP server closed stdout");
                    }

                    let trimmed = buf.trim();
                    if trimmed.is_empty() {
                        continue;
                    }

                    if let Ok(resp) = serde_json::from_str::<JsonRpcResponse>(trimmed) {
                        if resp.id == Some(id) {
                            if let Some(err) = resp.error {
                                anyhow::bail!("MCP error: {}", err.message);
                            }
                            return Ok(resp.result.unwrap_or(Value::Null));
                        }
                        debug!("Skipping MCP response with id {:?}", resp.id);
                        continue;
                    }

                    debug!("Skipping non-JSON MCP line: {}", &trimmed[..trimmed.len().min(100)]);
                }
            }
            Transport::Http { client, url, headers, session_id } => {
                let mut req = client.post(url).headers(headers.clone()).json(&request);
                let sid_opt = session_id.lock().await.clone();
                if let Some(sid) = &sid_opt {
                    req = req.header("Mcp-Session-Id", sid.as_str());
                }
                let resp = req
                    .send()
                    .await
                    .with_context(|| format!("POST {url}"))?
                    .error_for_status()?;

                // Streamable-http establishes the session on the initialize
                // response — capture and stash for subsequent calls.
                if sid_opt.is_none() {
                    if let Some(new_sid) = resp
                        .headers()
                        .get("mcp-session-id")
                        .and_then(|v| v.to_str().ok())
                    {
                        *session_id.lock().await = Some(new_sid.to_string());
                        debug!("MCP HTTP captured session id (len={})", new_sid.len());
                    }
                }

                let ct = resp
                    .headers()
                    .get("content-type")
                    .and_then(|v| v.to_str().ok())
                    .unwrap_or("")
                    .to_string();
                let body = resp.text().await.context("decoding MCP HTTP body")?;

                let parsed: JsonRpcResponse = if ct.contains("text/event-stream") {
                    let data_line = body
                        .lines()
                        .find_map(|l| l.strip_prefix("data: "))
                        .ok_or_else(|| anyhow!("SSE response had no data: line: {body:?}"))?;
                    serde_json::from_str(data_line).context("parsing SSE data as JSON-RPC")?
                } else {
                    serde_json::from_str(&body).context("parsing MCP JSON response")?
                };

                if let Some(err) = parsed.error {
                    anyhow::bail!("MCP error: {}", err.message);
                }
                Ok(parsed.result.unwrap_or(Value::Null))
            }
        }
    }

    /// Send a JSON-RPC notification (no id, no response). Used for
    /// `notifications/initialized` after the handshake.
    async fn notify(&self, method: &str, params: Option<Value>) -> Result<()> {
        let payload = json!({
            "jsonrpc": "2.0",
            "method": method,
            "params": params,
        });
        match &self.transport {
            Transport::Stdio { stdin, .. } => {
                let mut line = serde_json::to_string(&payload)?;
                line.push('\n');
                let mut s = stdin.lock().await;
                s.write_all(line.as_bytes()).await?;
                s.flush().await?;
                Ok(())
            }
            Transport::Http { client, url, headers, session_id } => {
                let mut req = client.post(url).headers(headers.clone()).json(&payload);
                let sid_opt = session_id.lock().await.clone();
                if let Some(sid) = &sid_opt {
                    req = req.header("Mcp-Session-Id", sid.as_str());
                }
                let _ = req
                    .send()
                    .await
                    .with_context(|| format!("POST notify {url}"))?;
                Ok(())
            }
        }
    }
}

// ── MCP server wrapper ─────────────────────────────────────────

pub struct McpServer {
    pub name: String,
    conn: Mutex<McpConnection>,
    pub tools: Vec<McpTool>,
}

impl McpServer {
    /// Start an MCP server from config. Dispatches stdio vs http by
    /// `cfg.kind`. Performs the MCP `initialize` handshake and discovers the
    /// server's tool list before returning.
    pub async fn start(cfg: &McpServerConfig) -> Result<Self> {
        let conn = match cfg.kind {
            McpServerKind::Stdio => spawn_stdio(cfg).await?,
            McpServerKind::Http => build_http(cfg)?,
        };

        let mut server = Self {
            name: cfg.name.clone(),
            conn: Mutex::new(conn),
            tools: Vec::new(),
        };

        server.initialize().await?;
        server.discover_tools().await?;
        Ok(server)
    }

    /// Send the MCP initialize handshake + `notifications/initialized`.
    async fn initialize(&self) -> Result<()> {
        let conn = self.conn.lock().await;
        let result = conn.call("initialize", Some(json!({
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": {
                "name": "muninn",
                "version": env!("CARGO_PKG_VERSION"),
            }
        }))).await?;

        debug!("MCP '{}' initialized: {:?}", self.name, result);
        conn.notify("notifications/initialized", None).await?;
        Ok(())
    }

    /// Discover available tools from the MCP server.
    async fn discover_tools(&mut self) -> Result<()> {
        let conn = self.conn.lock().await;
        let result = conn.call("tools/list", Some(json!({}))).await?;

        let tools: Vec<McpTool> = serde_json::from_value(
            result.get("tools").cloned().unwrap_or(Value::Array(vec![]))
        ).unwrap_or_default();

        info!("MCP '{}' has {} tool(s): {}", self.name,
            tools.len(),
            tools.iter().map(|t| t.name.as_str()).collect::<Vec<_>>().join(", "));

        drop(conn);
        self.tools = tools;
        Ok(())
    }

    /// Call a tool on this MCP server.
    pub async fn call_tool(&self, tool_name: &str, arguments: Value) -> Result<String> {
        let conn = self.conn.lock().await;
        let result = conn.call("tools/call", Some(json!({
            "name": tool_name,
            "arguments": arguments
        }))).await?;

        let tool_result: McpToolResult = serde_json::from_value(result)
            .context("Failed to parse MCP tool result")?;

        // Concatenate all text content
        let mut output = String::new();
        for content in &tool_result.content {
            if content.content_type == "text" {
                if let Some(text) = &content.text {
                    if !output.is_empty() {
                        output.push('\n');
                    }
                    output.push_str(text);
                }
            }
        }

        if output.is_empty() {
            Ok("(no text output)".to_string())
        } else if output.len() > 4000 {
            let truncated: String = output.chars().take(4000).collect();
            Ok(format!("{truncated}\n\n[Truncated — 4000 of {} chars]", output.len()))
        } else {
            Ok(output)
        }
    }
}

// ── Transport constructors ─────────────────────────────────────

async fn spawn_stdio(cfg: &McpServerConfig) -> Result<McpConnection> {
    if cfg.command.is_empty() {
        anyhow::bail!("stdio MCP server '{}' missing 'command'", cfg.name);
    }
    info!(
        "Starting stdio MCP server '{}': {} {}",
        cfg.name,
        cfg.command,
        cfg.args.join(" ")
    );

    let mut cmd = Command::new(&cfg.command);
    cmd.args(&cfg.args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    for (k, v) in &cfg.env {
        cmd.env(k, v);
    }

    let mut child = cmd
        .spawn()
        .with_context(|| format!("Failed to spawn MCP server '{}': {}", cfg.name, cfg.command))?;

    let stdin = child.stdin.take().context("No stdin on MCP child")?;
    let stdout = child.stdout.take().context("No stdout on MCP child")?;

    // Drain stderr into trace logs so a chatty server doesn't block on its pipe.
    if let Some(stderr) = child.stderr.take() {
        let server_name = cfg.name.clone();
        tokio::spawn(async move {
            let mut reader = BufReader::new(stderr);
            let mut line = String::new();
            loop {
                line.clear();
                match reader.read_line(&mut line).await {
                    Ok(0) => break,
                    Ok(_) => debug!("MCP '{}' stderr: {}", server_name, line.trim()),
                    Err(_) => break,
                }
            }
        });
    }

    Ok(McpConnection {
        transport: Transport::Stdio {
            stdin: Mutex::new(stdin),
            stdout: Mutex::new(BufReader::new(stdout)),
            child,
        },
        next_id: AtomicU64::new(1),
    })
}

fn build_http(cfg: &McpServerConfig) -> Result<McpConnection> {
    if cfg.url.is_empty() {
        anyhow::bail!("http MCP server '{}' missing 'url'", cfg.name);
    }
    info!("Wiring HTTP MCP server '{}': {}", cfg.name, cfg.url);

    let mut headers = HeaderMap::new();
    // Inject the dual Accept required by MCP streamable-http servers
    // (FastMCP returns 406 otherwise). Plain JSON-RPC servers ignore it
    // and still return application/json — backwards compatible.
    headers.insert(
        HeaderName::from_static("accept"),
        HeaderValue::from_static("application/json, text/event-stream"),
    );
    for (k, v) in &cfg.headers {
        let hname = HeaderName::from_bytes(k.as_bytes())
            .with_context(|| format!("bad MCP header name '{k}' for server '{}'", cfg.name))?;
        let hval = HeaderValue::from_str(v)
            .with_context(|| format!("bad MCP header value for '{k}' on server '{}'", cfg.name))?;
        headers.insert(hname, hval);
    }

    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(60))
        .build()
        .context("building reqwest client for MCP HTTP")?;

    Ok(McpConnection {
        transport: Transport::Http {
            client,
            url: cfg.url.clone(),
            headers,
            session_id: Mutex::new(None),
        },
        next_id: AtomicU64::new(1),
    })
}

// ── MCP Manager ────────────────────────────────────────────────

/// Manages multiple MCP server connections and provides a unified tool interface.
pub struct McpManager {
    servers: Vec<Arc<McpServer>>,
    /// Maps tool_name → server index
    tool_map: HashMap<String, usize>,
}

impl McpManager {
    pub fn new() -> Self {
        Self {
            servers: Vec::new(),
            tool_map: HashMap::new(),
        }
    }

    /// Start and register an MCP server.
    pub async fn add_server(&mut self, cfg: &McpServerConfig) -> Result<()> {
        match McpServer::start(cfg).await {
            Ok(server) => {
                let idx = self.servers.len();
                for tool in &server.tools {
                    // Prefix tool names with server name to avoid collisions
                    let qualified = format!("{}_{}", cfg.name, tool.name);
                    self.tool_map.insert(qualified, idx);
                    // Also register unqualified for convenience
                    self.tool_map.insert(tool.name.clone(), idx);
                }
                self.servers.push(Arc::new(server));
                Ok(())
            }
            Err(e) => {
                error!("Failed to start MCP server '{}': {}", cfg.name, e);
                Err(e)
            }
        }
    }

    /// Get all tool definitions from all MCP servers, formatted for OpenAI-compatible API.
    pub fn tool_definitions(&self) -> Vec<ToolDefinition> {
        let mut defs = Vec::new();
        for server in &self.servers {
            for tool in &server.tools {
                defs.push(ToolDefinition {
                    tool_type: "function".to_string(),
                    function: FunctionDefinition {
                        name: tool.name.clone(),
                        description: tool.description.clone().unwrap_or_default(),
                        parameters: tool.input_schema.clone().unwrap_or(json!({
                            "type": "object",
                            "properties": {}
                        })),
                    },
                });
            }
        }
        defs
    }

    /// Execute a tool call, routing to the correct MCP server.
    pub async fn execute(&self, tool_name: &str, arguments: &str) -> Result<String> {
        let idx = self.tool_map.get(tool_name)
            .with_context(|| format!("Unknown MCP tool: {tool_name}"))?;

        let server = &self.servers[*idx];
        let args: Value = serde_json::from_str(arguments)
            .unwrap_or(Value::Object(serde_json::Map::new()));

        server.call_tool(tool_name, args).await
    }

    /// Check if a tool name is an MCP tool.
    pub fn has_tool(&self, name: &str) -> bool {
        self.tool_map.contains_key(name)
    }

    /// Number of MCP servers connected.
    pub fn server_count(&self) -> usize {
        self.servers.len()
    }

    /// Total number of MCP tools available.
    pub fn tool_count(&self) -> usize {
        self.servers.iter().map(|s| s.tools.len()).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{McpServerConfig, McpServerKind};

    /// Live HTTP smoke-test against docs-mcp on Muninn .29:7780. Validates:
    ///   * Transport::Http handshake (`initialize` + `notifications/initialized`)
    ///   * `tools/list` discovery exposes our three tools
    ///   * `tools/call` round-trips and returns text content
    ///   * Server-side per-client filter hides `kai-hq` for client=muninn
    ///
    /// `#[ignore]`d so it doesn't run in normal `cargo test`. Invoke with
    /// `cargo test --test-threads 1 -- --ignored docs_mcp_http_smoke`.
    #[tokio::test]
    #[ignore]
    async fn docs_mcp_http_smoke() {
        let mut headers = HashMap::new();
        headers.insert("X-Docs-Client".to_string(), "muninn".to_string());
        let cfg = McpServerConfig {
            name: "docs".to_string(),
            kind: McpServerKind::Http,
            command: String::new(),
            args: Vec::new(),
            env: HashMap::new(),
            url: "http://localhost:7780/rpc".to_string(),
            headers,
        };

        let server = McpServer::start(&cfg).await.expect("MCP HTTP start");
        let names: Vec<&str> = server.tools.iter().map(|t| t.name.as_str()).collect();
        assert!(names.contains(&"search_docs"), "search_docs missing: {names:?}");
        assert!(names.contains(&"list_corpora"), "list_corpora missing: {names:?}");
        assert!(names.contains(&"read_more"),   "read_more missing: {names:?}");

        let listing = server
            .call_tool("list_corpora", json!({}))
            .await
            .expect("list_corpora call");
        assert!(listing.contains("esphome"), "esphome should be visible");
        assert!(
            !listing.contains("kai-hq"),
            "kai-hq must be filtered for client=muninn but got:\n{listing}"
        );

        let hits = server
            .call_tool(
                "search_docs",
                json!({"query": "wake word event protocol", "top_k": 2}),
            )
            .await
            .expect("search_docs call");
        assert!(!hits.is_empty(), "search returned empty");
        assert!(
            hits.to_lowercase().contains("wyoming")
                || hits.to_lowercase().contains("wake"),
            "expected wyoming/wake-word context, got:\n{hits}"
        );
    }

    /// Live streamable-http smoke against muninn-fetch on .29:7798. Validates:
    ///   * The dual `Accept: application/json, text/event-stream` header
    ///   * SSE response parsing (`event: message\ndata: {json}`)
    ///   * `Mcp-Session-Id` capture from `initialize` response and resend on
    ///     subsequent calls (FastMCP rejects with -32600 otherwise)
    ///   * `probe_url` returns reachable=true for a known-good URL
    ///
    /// `#[ignore]`d; run with `cargo test -- --ignored muninn_fetch_streamable_smoke`.
    #[tokio::test]
    #[ignore]
    async fn muninn_fetch_streamable_smoke() {
        let cfg = McpServerConfig {
            name: "fetch".to_string(),
            kind: McpServerKind::Http,
            command: String::new(),
            args: Vec::new(),
            env: HashMap::new(),
            url: "http://localhost:7798/mcp".to_string(),
            headers: HashMap::new(),
        };

        let server = McpServer::start(&cfg).await.expect("MCP streamable-http start");
        let names: Vec<&str> = server.tools.iter().map(|t| t.name.as_str()).collect();
        for expected in [
            "fetch_markdown",
            "fetch_html",
            "fetch_full",
            "probe_url",
            "screenshot",
            "extract_structured",
        ] {
            assert!(names.contains(&expected), "{expected} missing from {names:?}");
        }

        let probe = server
            .call_tool(
                "probe_url",
                json!({"url": "https://en.wikipedia.org/wiki/Havana", "timeout": 10}),
            )
            .await
            .expect("probe_url call");
        // Match either compact or pretty JSON.
        let probe_compact: String = probe.chars().filter(|c| !c.is_whitespace()).collect();
        assert!(
            probe_compact.contains("\"reachable\":true"),
            "expected reachable=true, got:\n{probe}"
        );
    }
}
