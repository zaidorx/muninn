use std::path::{Path, PathBuf};
use std::sync::Arc;

use axum::response::Html;
use axum::routing::get;
use axum::Router;
use tokio::task::JoinHandle;
use tracing::{info, warn};

use crate::memory::Memory;

/// Base directory for HTML templates (relative to working directory).
const DOCS_DIR: &str = "docs";

/// Spawn the embedded docs server on the given port.
pub fn spawn_docs_server(port: u16, memory: Arc<Memory>) -> JoinHandle<()> {
    tokio::spawn(async move {
        let app = Router::new()
            .route("/", get(|| serve_page("index.html", "Overview")))
            .route("/architecture", get(|| serve_page("architecture.html", "Architecture")))
            .route("/audio", get(|| serve_page("audio-pipeline.html", "Audio Pipeline")))
            .route("/satellite", get(|| serve_page("satellite.html", "Satellite")))
            .route("/memory", get(|| serve_page("memory.html", "Memory System")))
            .route("/retrieval", get(|| serve_page("retrieval.html", "Retrieval")))
            .route("/tools", get(|| serve_page("tools.html", "Tools")))
            .route("/commands", get(|| serve_page("commands.html", "Commands")))
            .route("/safety", get(|| serve_page("security.html", "Safety")))
            .route("/config", get(|| serve_page("config.html", "Config")))
            .route("/status", get(move || page_status(memory.clone())));

        let addr = format!("0.0.0.0:{port}");
        info!("Docs server listening on http://{addr}");

        let listener = tokio::net::TcpListener::bind(&addr)
            .await
            .expect("Failed to bind docs server");

        axum::serve(listener, app).await.ok();
    })
}

/// Serve a page by loading its HTML template from disk and wrapping in the layout.
async fn serve_page(filename: &str, nav_active: &str) -> Html<String> {
    let docs_dir = docs_path();
    let content_path = docs_dir.join(filename);
    let layout_path = docs_dir.join("layout.html");

    let content = match std::fs::read_to_string(&content_path) {
        Ok(c) => c,
        Err(e) => {
            warn!("Failed to read {}: {e}", content_path.display());
            format!("<h1>Error</h1><p>Could not load <code>{filename}</code>: {e}</p>")
        }
    };

    let title = nav_active;
    render_layout(&layout_path, title, nav_active, &content)
}

/// Navigation entries: (label, href)
const NAV_ITEMS: &[(&str, &str)] = &[
    ("Overview", "/"),
    ("Architecture", "/architecture"),
    ("Audio Pipeline", "/audio"),
    ("Satellite", "/satellite"),
    ("Memory System", "/memory"),
    ("Retrieval", "/retrieval"),
    ("Tools", "/tools"),
    ("Commands", "/commands"),
    ("Safety", "/safety"),
    ("Config", "/config"),
    ("Live Status", "/status"),
];

/// Load the layout template and replace placeholders.
fn render_layout(layout_path: &Path, title: &str, nav_active: &str, content: &str) -> Html<String> {
    let nav_html: String = NAV_ITEMS
        .iter()
        .map(|(label, href)| {
            let active = if *label == nav_active { " class=\"active\"" } else { "" };
            format!("<a href=\"{href}\"{active}>{label}</a>")
        })
        .collect::<Vec<_>>()
        .join("\n            ");

    let layout = match std::fs::read_to_string(layout_path) {
        Ok(l) => l,
        Err(e) => {
            warn!("Failed to read layout.html: {e}");
            // Minimal fallback layout
            return Html(format!(
                "<html><body><h1>{title}</h1>{content}</body></html>"
            ));
        }
    };

    let html = layout
        .replace("{{TITLE}}", title)
        .replace("{{NAV}}", &nav_html)
        .replace("{{CONTENT}}", content);

    Html(html)
}

/// Resolve the docs directory path.
fn docs_path() -> PathBuf {
    PathBuf::from(DOCS_DIR)
}

/// Live status page — dynamic, not a template file.
async fn page_status(memory: Arc<Memory>) -> Html<String> {
    let stats = memory.stats().await.ok();
    let embed_stats = memory.embedding_stats().await.ok();

    let (msgs, mems, archived) = stats
        .map(|s| (s.total_messages, s.total_memories, s.archived_memories))
        .unwrap_or((0, 0, 0));

    let (embedded, total) = embed_stats.unwrap_or((0, 0));

    let embed_pct = if total > 0 {
        (embedded as f64 / total as f64 * 100.0).round() as i64
    } else {
        0
    };

    let content = format!(
        r#"
        <h1>Live Status</h1>
        <p class="subtitle">Real-time stats from the running Muninn instance</p>

        <div class="grid">
            <div class="card">
                <div class="stat">{msgs}</div>
                <div class="stat-label">Messages Logged</div>
            </div>
            <div class="card">
                <div class="stat">{mems}</div>
                <div class="stat-label">Active Memories</div>
            </div>
            <div class="card">
                <div class="stat">{archived}</div>
                <div class="stat-label">Archived Memories</div>
            </div>
            <div class="card">
                <div class="stat">{embedded}/{total}</div>
                <div class="stat-label">Embeddings ({embed_pct}%)</div>
            </div>
        </div>

        <h2>Schema</h2>
        <div class="card">
            <p>Database: <code>data/muninn.db</code><br>
            Schema version: <strong>v3</strong><br>
            Engine: SQLite + FTS5 + sqlite-vec</p>
        </div>

        <h2>Background Workers</h2>
        <table>
            <tr><th>Worker</th><th>Interval</th><th>Status</th></tr>
            <tr><td>Extraction</td><td>On every message</td><td>Running (64-slot queue)</td></tr>
            <tr><td>Maintenance</td><td>Every 30 min</td><td>Running (episodes + consolidation + decay + backfill)</td></tr>
        </table>
        "#
    );

    let layout_path = docs_path().join("layout.html");
    render_layout(&layout_path, "Live Status", "Live Status", &content)
}
