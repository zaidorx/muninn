use anyhow::{Context, Result};
use async_trait::async_trait;
use base64::Engine;
use reqwest::Client;
use serde::Deserialize;
use serde_json::json;
use tracing::{debug, info, warn};

use super::{FunctionDefinition, Tool, ToolContext, ToolDefinition};
use crate::media::MediaQueue;

pub struct CameraTool {
    client: Client,
    ha_url: String,
    ha_token: String,
    llm_api_url: String,
    llm_model: String,
    media_queue: MediaQueue,
}

#[derive(Deserialize)]
struct CameraArgs {
    camera: String,
    #[serde(default)]
    question: Option<String>,
}

#[derive(Deserialize)]
struct VisionResponse {
    choices: Vec<VisionChoice>,
}

#[derive(Deserialize)]
struct VisionChoice {
    message: VisionMessage,
}

#[derive(Deserialize)]
struct VisionMessage {
    content: Option<String>,
}

/// Frigate sensor context fetched from HA alongside the snapshot.
struct CameraContext {
    motion: Option<String>,
    person_occupancy: Option<String>,
    person_count: Option<String>,
    last_face: Option<String>,
}

impl CameraTool {
    pub fn new(
        ha_url: &str,
        ha_token: &str,
        llm_api_url: &str,
        llm_model: &str,
        media_queue: MediaQueue,
    ) -> Self {
        Self {
            client: Client::builder()
                .timeout(std::time::Duration::from_secs(30))
                .build()
                .expect("Failed to build HTTP client"),
            ha_url: ha_url.trim_end_matches('/').to_string(),
            ha_token: ha_token.to_string(),
            llm_api_url: llm_api_url.trim_end_matches('/').to_string(),
            llm_model: llm_model.to_string(),
            media_queue,
        }
    }

    /// Fetch a JPEG snapshot from HA camera proxy.
    async fn fetch_snapshot(&self, entity_id: &str) -> Result<Vec<u8>> {
        let url = format!("{}/api/camera_proxy/{}", self.ha_url, entity_id);
        debug!("Fetching camera snapshot: {}", url);

        let resp = self
            .client
            .get(&url)
            .header("Authorization", format!("Bearer {}", self.ha_token))
            .send()
            .await
            .context("Failed to reach Home Assistant camera proxy")?;

        let status = resp.status();
        if !status.is_success() {
            anyhow::bail!("HA camera proxy returned HTTP {status}");
        }

        let bytes = resp.bytes().await.context("Failed to read snapshot bytes")?;
        info!("Camera snapshot: {} bytes", bytes.len());
        Ok(bytes.to_vec())
    }

    /// Fetch a single HA entity state. Returns the state string.
    async fn get_entity_state(&self, entity_id: &str) -> Option<String> {
        let url = format!("{}/api/states/{}", self.ha_url, entity_id);
        let resp = self
            .client
            .get(&url)
            .header("Authorization", format!("Bearer {}", self.ha_token))
            .send()
            .await
            .ok()?;

        if !resp.status().is_success() {
            return None;
        }

        let body: serde_json::Value = resp.json().await.ok()?;
        body.get("state").and_then(|s| s.as_str()).map(|s| s.to_string())
    }

    /// Fetch Frigate-related sensors for a camera.
    async fn fetch_camera_context(&self, camera_name: &str) -> CameraContext {
        let motion = self
            .get_entity_state(&format!("binary_sensor.{camera_name}_motion"))
            .await;
        let person_occupancy = self
            .get_entity_state(&format!("binary_sensor.{camera_name}_person_occupancy"))
            .await;
        let person_count = self
            .get_entity_state(&format!("sensor.{camera_name}_person_count"))
            .await;
        let last_face = self
            .get_entity_state(&format!("sensor.{camera_name}_last_recognized_face"))
            .await;

        CameraContext {
            motion,
            person_occupancy,
            person_count,
            last_face,
        }
    }

    /// Build a context string from Frigate sensor data.
    fn format_sensor_context(ctx: &CameraContext) -> String {
        let mut parts = Vec::new();

        if let Some(ref motion) = ctx.motion {
            parts.push(format!("motion: {motion}"));
        }
        if let Some(ref occ) = ctx.person_occupancy {
            parts.push(format!("person detected: {occ}"));
        }
        if let Some(ref count) = ctx.person_count {
            if count != "0" {
                parts.push(format!("person count: {count}"));
            }
        }
        if let Some(ref face) = ctx.last_face {
            if face != "None" && face != "unknown" && !face.is_empty() {
                parts.push(format!("last recognized face: {face}"));
            }
        }

        if parts.is_empty() {
            String::new()
        } else {
            format!("Sensor data: {}", parts.join(", "))
        }
    }

    /// Send snapshot to the vision LLM and get a description.
    async fn describe_image(&self, jpeg_bytes: &[u8], question: &str) -> Result<String> {
        let b64 = base64::engine::general_purpose::STANDARD.encode(jpeg_bytes);
        let data_uri = format!("data:image/jpeg;base64,{}", b64);

        let payload = json!({
            "model": self.llm_model,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_uri}},
                    {"type": "text", "text": question}
                ]
            }],
            "max_tokens": 512,
            "temperature": 0.3
        });

        debug!("Sending vision request to LLM ({} base64 chars)", b64.len());

        let resp = self
            .client
            .post(format!("{}/v1/chat/completions", self.llm_api_url))
            .header("Content-Type", "application/json")
            .json(&payload)
            .send()
            .await
            .context("Failed to reach vision LLM")?;

        let status = resp.status();
        if !status.is_success() {
            let body = resp.text().await.unwrap_or_default();
            anyhow::bail!("Vision LLM returned HTTP {status}: {body}");
        }

        let vision_resp: VisionResponse = resp
            .json()
            .await
            .context("Failed to parse vision LLM response")?;

        let description = vision_resp
            .choices
            .first()
            .and_then(|c| c.message.content.clone())
            .unwrap_or_else(|| "No description returned.".to_string());

        Ok(description)
    }
}

#[async_trait]
impl Tool for CameraTool {
    fn name(&self) -> &str {
        "camera"
    }

    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            tool_type: "function".to_string(),
            function: FunctionDefinition {
                name: "camera".to_string(),
                description: "Get a snapshot from a home security camera and describe what's visible. Also returns motion/person detection data from Frigate NVR. The snapshot image will be sent to the chat. Available cameras: front_door, basement_pixel, driveway_camera, garage_ptz, garage_pano, sunroom_pixel_7, kitchen_tablet, gym_camera, octoprint_camera.".to_string(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "camera": {
                            "type": "string",
                            "description": "Camera name (e.g. 'basement_pixel', 'front_door', 'driveway_camera')"
                        },
                        "question": {
                            "type": "string",
                            "description": "Optional specific question about the image (default: general description of what's visible)"
                        }
                    },
                    "required": ["camera"]
                }),
            },
        }
    }

    async fn execute(&self, arguments: &str, _ctx: &ToolContext) -> Result<String> {
        let args: CameraArgs =
            serde_json::from_str(arguments).context("Failed to parse camera arguments")?;

        let camera_name = args.camera.trim().to_lowercase();
        // Normalize: accept both "basement_pixel" and "camera.basement_pixel"
        let (entity_id, plain_name) = if camera_name.starts_with("camera.") {
            (camera_name.clone(), camera_name.strip_prefix("camera.").unwrap().to_string())
        } else {
            (format!("camera.{}", camera_name), camera_name.clone())
        };

        info!("Camera snapshot request: {}", entity_id);

        // Fetch snapshot and Frigate sensors in parallel
        let (jpeg_result, sensor_ctx) = tokio::join!(
            self.fetch_snapshot(&entity_id),
            self.fetch_camera_context(&plain_name)
        );

        let jpeg = jpeg_result?;

        // Queue image for Matrix upload
        {
            let filename = format!("{}.jpg", plain_name);
            let mut queue = self.media_queue.lock().await;
            queue.push(crate::media::PendingImage::jpeg(jpeg.clone(), filename));
            debug!("Queued snapshot for Matrix upload");
        }

        // Build vision prompt with sensor context
        let sensor_info = Self::format_sensor_context(&sensor_ctx);
        let question = if let Some(user_q) = args.question {
            if sensor_info.is_empty() {
                user_q
            } else {
                format!("{sensor_info}\n\n{user_q}")
            }
        } else {
            let base = "Describe what you see in this security camera image. Be specific about people, activities, and anything notable. Be concise.";
            if sensor_info.is_empty() {
                base.to_string()
            } else {
                format!("{sensor_info}\n\n{base}")
            }
        };

        let description = self.describe_image(&jpeg, &question).await?;

        // Build response with sensor data
        let mut response = description;
        if !sensor_info.is_empty() {
            response = format!("{response}\n\n{sensor_info}");
        }

        info!("Camera description: {} chars", response.len());
        Ok(response)
    }
}
