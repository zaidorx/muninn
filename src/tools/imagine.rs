use std::collections::HashMap;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use async_trait::async_trait;
use base64::Engine;
use serde::Deserialize;
use serde_json::{json, Value};
use tracing::{debug, info};

use super::{FunctionDefinition, Tool, ToolContext, ToolDefinition};
use crate::media::{JobQueue, MediaQueue};

/// ComfyUI polling interval and timeout.
const POLL_INTERVAL: Duration = Duration::from_secs(1);
const GENERATION_TIMEOUT: Duration = Duration::from_secs(300);

pub struct ImagineTool {
    client: reqwest::Client,
    comfy_url: String,
    /// Optional second ComfyUI serving Ideogram 4 (text/typography strength).
    comfy_url_ideogram: Option<String>,
    ha_url: Option<String>,
    ha_token: Option<String>,
    media_queue: MediaQueue,
    job_queue: JobQueue,
}

#[derive(Deserialize)]
struct ImagineArgs {
    prompt: String,
    #[serde(default)]
    source_image: Option<String>,
    #[serde(default)]
    width: Option<u32>,
    #[serde(default)]
    height: Option<u32>,
    #[serde(default)]
    steps: Option<u32>,
    /// "krea" (default), "flux2", or "ideogram". Selects the generation model.
    #[serde(default)]
    model: Option<String>,
}

impl ImagineTool {
    pub fn new(
        comfy_url: &str,
        comfy_url_ideogram: Option<&str>,
        ha_url: Option<&str>,
        ha_token: Option<&str>,
        media_queue: MediaQueue,
        job_queue: JobQueue,
    ) -> Self {
        Self {
            client: reqwest::Client::builder()
                .timeout(Duration::from_secs(30))
                .build()
                .expect("Failed to build HTTP client"),
            comfy_url: comfy_url.trim_end_matches('/').to_string(),
            comfy_url_ideogram: comfy_url_ideogram.map(|s| s.trim_end_matches('/').to_string()),
            ha_url: ha_url.map(|s| s.trim_end_matches('/').to_string()),
            ha_token: ha_token.map(|s| s.to_string()),
            media_queue,
            job_queue,
        }
    }

    // ── Workflow builders ──────────────────────────────────────────

    /// Text-to-image workflow (Flux 2 Klein 9B).
    fn build_txt2img_workflow(&self, prompt: &str, width: u32, height: u32, steps: u32, seed: u64) -> Value {
        json!({
            "78": {
                "inputs": { "filename_prefix": "Muninn", "images": ["77:65", 0] },
                "class_type": "SaveImage"
            },
            "77:61": {
                "inputs": { "sampler_name": "euler" },
                "class_type": "KSamplerSelect"
            },
            "77:64": {
                "inputs": {
                    "noise": ["77:73", 0], "guider": ["77:63", 0],
                    "sampler": ["77:61", 0], "sigmas": ["77:62", 0],
                    "latent_image": ["77:66", 0]
                },
                "class_type": "SamplerCustomAdvanced"
            },
            "77:65": {
                "inputs": { "samples": ["77:64", 0], "vae": ["77:72", 0] },
                "class_type": "VAEDecode"
            },
            "77:66": {
                "inputs": { "width": ["77:68", 0], "height": ["77:69", 0], "batch_size": 1 },
                "class_type": "EmptyFlux2LatentImage"
            },
            "77:68": { "inputs": { "value": width }, "class_type": "PrimitiveInt" },
            "77:69": { "inputs": { "value": height }, "class_type": "PrimitiveInt" },
            "77:73": { "inputs": { "noise_seed": seed }, "class_type": "RandomNoise" },
            "77:70": {
                "inputs": { "unet_name": "flux-2-klein-9b-Q8_0.gguf" },
                "class_type": "UnetLoaderGGUF"
            },
            "77:71": {
                "inputs": { "clip_name": "qwen_3_8b_fp8mixed.safetensors", "type": "flux2", "device": "default" },
                "class_type": "CLIPLoader"
            },
            "77:72": {
                "inputs": { "vae_name": "flux2-vae.safetensors" },
                "class_type": "VAELoader"
            },
            "77:63": {
                "inputs": { "cfg": 1, "model": ["77:70", 0], "positive": ["77:74", 0], "negative": ["77:76", 0] },
                "class_type": "CFGGuider"
            },
            "77:76": {
                "inputs": { "conditioning": ["77:74", 0] },
                "class_type": "ConditioningZeroOut"
            },
            "77:74": {
                "inputs": { "text": prompt, "clip": ["77:71", 0] },
                "class_type": "CLIPTextEncode"
            },
            "77:62": {
                "inputs": { "steps": steps, "width": ["77:68", 0], "height": ["77:69", 0] },
                "class_type": "Flux2Scheduler"
            }
        })
    }

    /// Krea 2 Turbo text-to-image (INT8 ConvRot on the single .21 ComfyUI).
    /// Distilled 8-step model: er_sde/simple, cfg 1. Loaded via the INT8-Fast
    /// custom node (`OTUNetLoaderW8A8`, model_type `krea2`, ConvRot on); text
    /// encoder is Qwen3-VL 4B with CLIP type `krea2`; VAE is qwen_image_vae.
    /// SaveImage MUST be node id "78" — bot.rs polls `/outputs/78/images`.
    fn build_krea_workflow(&self, prompt: &str, width: u32, height: u32, steps: u32, seed: u64) -> Value {
        json!({
            "13": {
                "inputs": { "clip_name": "qwen3vl_4b_fp8_scaled.safetensors", "type": "krea2", "device": "default" },
                "class_type": "CLIPLoader"
            },
            "1": {
                "inputs": {
                    "unet_name": "Krea2_Turbo_convrot_int8mixed.safetensors",
                    "weight_dtype": "default", "model_type": "krea2",
                    "on_the_fly_quantization": false, "enable_convrot": true, "lora_mode": "None"
                },
                "class_type": "OTUNetLoaderW8A8"
            },
            "4": { "inputs": { "vae_name": "qwen_image_vae.safetensors" }, "class_type": "VAELoader" },
            "10": {
                "inputs": { "width": width, "height": height, "batch_size": 1 },
                "class_type": "EmptyLatentImage"
            },
            "6": { "inputs": { "text": prompt, "clip": ["13", 0] }, "class_type": "CLIPTextEncode" },
            // Per-layer conditioning rebalance (ComfyUI-ConditioningKrea2Rebalance):
            // counters Krea's trained quality dilution by boosting taps 8/9/11.
            // Author defaults (multiplier 4.0 + the 12-weight string) — validated to
            // add saturation/detail on scenes AND sharpen text. Positive only.
            "7": {
                "inputs": {
                    "conditioning": ["6", 0], "multiplier": 4.0,
                    "per_layer_weights": "1.0,1.0,1.0,1.0,1.0,1.0,1.0,2.5,5.0,1.1,4.0,1.0"
                },
                "class_type": "ConditioningKrea2Rebalance"
            },
            "8": { "inputs": { "conditioning": ["6", 0] }, "class_type": "ConditioningZeroOut" },
            "2": {
                "inputs": {
                    "seed": seed, "steps": steps, "cfg": 1.0,
                    "sampler_name": "er_sde", "scheduler": "simple", "denoise": 1.0,
                    "model": ["1", 0], "positive": ["7", 0], "negative": ["8", 0], "latent_image": ["10", 0]
                },
                "class_type": "KSampler"
            },
            "3": { "inputs": { "samples": ["2", 0], "vae": ["4", 0] }, "class_type": "VAEDecode" },
            "78": {
                "inputs": { "filename_prefix": "Muninn-krea", "images": ["3", 0] },
                "class_type": "SaveImage"
            }
        })
    }

    /// Image-to-image workflow matching the official Comfy.org Klein 9B edit template.
    /// Uses standard CLIPTextEncode + dual ReferenceLatent (positive & negative)
    /// with VAE-encoded source. Sampler gets empty latent, not the encoded source.
    fn build_img2img_workflow(
        &self,
        prompt: &str,
        image_b64: &str,
        width: u32,
        height: u32,
        steps: u32,
        seed: u64,
    ) -> Value {
        json!({
            // Save output
            "78": {
                "inputs": { "filename_prefix": "Muninn-i2i", "images": ["65", 0] },
                "class_type": "SaveImage"
            },
            // Sampler — empty latent, NOT the VAE-encoded source
            "61": {
                "inputs": { "sampler_name": "euler" },
                "class_type": "KSamplerSelect"
            },
            "64": {
                "inputs": {
                    "noise": ["73", 0], "guider": ["63", 0],
                    "sampler": ["61", 0], "sigmas": ["62", 0],
                    "latent_image": ["66", 0]
                },
                "class_type": "SamplerCustomAdvanced"
            },
            // Empty latent for the sampler (resolution from source, ~1MP)
            "66": {
                "inputs": { "width": width, "height": height, "batch_size": 1 },
                "class_type": "EmptyFlux2LatentImage"
            },
            // VAE decode output
            "65": {
                "inputs": { "samples": ["64", 0], "vae": ["72", 0] },
                "class_type": "VAEDecode"
            },
            // Load source image from base64
            "88": {
                "inputs": {
                    "base64_data": image_b64,
                    "image_output": "Hide",
                    "save_prefix": "input"
                },
                "class_type": "easy loadImageBase64"
            },
            // VAE-encode source image → latent (for ReferenceLatent conditioning)
            "92": {
                "inputs": { "pixels": ["88", 0], "vae": ["72", 0] },
                "class_type": "VAEEncode"
            },
            // Standard CLIP text encode (NOT TextEncodeQwenImageEdit)
            "74": {
                "inputs": { "text": prompt, "clip": ["71", 0] },
                "class_type": "CLIPTextEncode"
            },
            // Positive: CLIPTextEncode → ReferenceLatent (with VAE-encoded source)
            "91": {
                "inputs": { "conditioning": ["74", 0], "latent": ["92", 0] },
                "class_type": "ReferenceLatent"
            },
            // Negative: ConditioningZeroOut → ReferenceLatent (with VAE-encoded source)
            "82": {
                "inputs": { "conditioning": ["74", 0] },
                "class_type": "ConditioningZeroOut"
            },
            "93": {
                "inputs": { "conditioning": ["82", 0], "latent": ["92", 0] },
                "class_type": "ReferenceLatent"
            },
            // Guider — both positive and negative get ReferenceLatent treatment
            "63": {
                "inputs": { "cfg": 1, "model": ["70", 0], "positive": ["91", 0], "negative": ["93", 0] },
                "class_type": "CFGGuider"
            },
            // Flux2Scheduler
            "62": {
                "inputs": { "steps": steps, "width": width, "height": height },
                "class_type": "Flux2Scheduler"
            },
            // Noise
            "73": { "inputs": { "noise_seed": seed }, "class_type": "RandomNoise" },
            // Model — fp8 safetensors for edit workflow
            "70": {
                "inputs": { "unet_name": "flux-2-klein-9b-fp8.safetensors", "weight_dtype": "default" },
                "class_type": "UNETLoader"
            },
            // CLIP
            "71": {
                "inputs": { "clip_name": "qwen_3_8b_fp8mixed.safetensors", "type": "flux2", "device": "default" },
                "class_type": "CLIPLoader"
            },
            // VAE
            "72": {
                "inputs": { "vae_name": "flux2-vae.safetensors" },
                "class_type": "VAELoader"
            }
        })
    }

    /// Text-to-image workflow for Ideogram 4 (open weights, text/typography
    /// strength). Dual-transformer CFG: conditional + a separate unconditional
    /// transformer combined via DualModelGuider, with ModelSamplingAuraFlow
    /// (shift 5), CFGOverride, and a BasicScheduler. Text encoder is Qwen3-VL-8B,
    /// VAE is the Flux 2 VAE. SaveImage MUST stay node "78" — bot.rs polls that id.
    fn build_ideogram_workflow(&self, prompt_json: &str, width: u32, height: u32, steps: u32, seed: u64) -> Value {
        json!({
            // Conditional + unconditional transformers (fp8)
            "10": {
                "inputs": { "unet_name": "ideogram4_fp8_scaled.safetensors", "weight_dtype": "default" },
                "class_type": "UNETLoader"
            },
            "11": {
                "inputs": { "unet_name": "ideogram4_unconditional_fp8_scaled.safetensors", "weight_dtype": "default" },
                "class_type": "UNETLoader"
            },
            "12": {
                "inputs": { "model": ["10", 0], "shift": 5.0 },
                "class_type": "ModelSamplingAuraFlow"
            },
            "13": {
                "inputs": { "model": ["11", 0], "shift": 5.0 },
                "class_type": "ModelSamplingAuraFlow"
            },
            "14": {
                "inputs": { "model": ["12", 0], "cfg": 3.0, "start_percent": 0.7, "end_percent": 1.0 },
                "class_type": "CFGOverride"
            },
            // Text encoder (Qwen3-VL) + structured-JSON caption
            "20": {
                "inputs": { "clip_name": "qwen3vl_8b_fp8_scaled.safetensors", "type": "ideogram4" },
                "class_type": "CLIPLoader"
            },
            "21": {
                "inputs": { "text": prompt_json, "clip": ["20", 0] },
                "class_type": "CLIPTextEncode"
            },
            // Negative = zeroed-out conditioning (NOT unconnected — unconnected
            // routes the uncond pass through the model's "blocked-card" path).
            "22": {
                "inputs": { "conditioning": ["21", 0] },
                "class_type": "ConditioningZeroOut"
            },
            "30": {
                "inputs": {
                    "model": ["14", 0], "model_negative": ["13", 0],
                    "positive": ["21", 0], "negative": ["22", 0], "cfg": 5.0
                },
                "class_type": "DualModelGuider"
            },
            "31": {
                "inputs": { "model": ["14", 0], "scheduler": "simple", "steps": steps, "denoise": 1.0 },
                "class_type": "BasicScheduler"
            },
            "32": { "inputs": { "sampler_name": "euler" }, "class_type": "KSamplerSelect" },
            "33": { "inputs": { "noise_seed": seed }, "class_type": "RandomNoise" },
            "34": {
                "inputs": { "width": width, "height": height, "batch_size": 1 },
                "class_type": "EmptyFlux2LatentImage"
            },
            "40": {
                "inputs": {
                    "noise": ["33", 0], "guider": ["30", 0],
                    "sampler": ["32", 0], "sigmas": ["31", 0],
                    "latent_image": ["34", 0]
                },
                "class_type": "SamplerCustomAdvanced"
            },
            "50": { "inputs": { "vae_name": "flux2-vae.safetensors" }, "class_type": "VAELoader" },
            "51": {
                "inputs": { "samples": ["40", 0], "vae": ["50", 0] },
                "class_type": "VAEDecode"
            },
            "78": {
                "inputs": { "filename_prefix": "Muninn-ideo", "images": ["51", 0] },
                "class_type": "SaveImage"
            }
        })
    }

    /// Wrap a plain prompt into Ideogram 4's structured-JSON caption form.
    /// Ideogram rejects thin prompts (returns a gray "blocked" placeholder),
    /// so the model expects a dense `high_level_description`. The tool relies on
    /// the LLM supplying a rich, multi-sentence prompt; this wrap just gives the
    /// model the JSON shape it parses. If a prompt already looks like a JSON
    /// object, pass it through unchanged (lets the LLM hand-author the full
    /// structure with style_description fields when it wants finer control).
    fn wrap_ideogram_prompt(prompt: &str) -> String {
        let trimmed = prompt.trim_start();
        // Already a hand-authored structured caption → pass through untouched.
        if trimmed.starts_with('{') {
            if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
                if v.get("high_level_description").is_some() {
                    return trimmed.to_string();
                }
            }
        }
        // Ideogram 4 returns a blank "Image blocked by safety filter" card for THIN
        // captions — validated: a one-line description gray-cards even with a full
        // style_description, while a rich multi-sentence high_level_description renders
        // beautifully. So pad short prompts with neutral descriptive sentences to clear
        // the density floor, and always attach a populated, correct-schema
        // style_description. (Hand-authored multi-sentence prompts pass through richer.)
        // Density signal is SENTENCE count, not word count: a 30-word single
        // comma-spliced sentence still gray-cards, a multi-sentence paragraph renders.
        let sentences = prompt.matches(['.', '!', '?']).count();
        let hld = if sentences < 3 {
            format!(
                "{prompt}. The scene is captured with a clear focal subject and a clean, \
balanced composition. Lighting is soft and natural with gentle shadows and a real sense \
of depth. Every element is rendered in crisp, high-resolution photographic detail with \
rich, harmonious, true-to-scene colors and fine texture."
            )
        } else {
            prompt.to_string()
        };
        // Field names match Ideogram 4's canonical schema (style_description.photo,
        // color_palette as a hex array). This is only the THIN-PROMPT fallback — the
        // best results come from the LLM hand-authoring the full caption (incl.
        // compositional_deconstruction with bbox'd text elements), which the
        // pass-through above sends through untouched. See the tool description.
        json!({
            "high_level_description": hld,
            "style_description": {
                "aesthetics": "polished, professional, highly detailed, sharp focus",
                "lighting": "well-balanced lighting with natural depth and gentle shadows",
                "photo": "sharp focus, high resolution, shallow depth of field, fine natural grain",
                "medium": "realistic color photograph",
                "color_palette": ["#2B2B2B", "#F5F2E8", "#C9A24B", "#6B4A2B", "#8A8A8A"]
            }
        })
        .to_string()
    }

    // ── Source image fetching ──────────────────────────────────────

    /// Fetch source image bytes from camera, local file, or URL.
    async fn fetch_source_image(&self, source: &str) -> Result<Vec<u8>> {
        if let Some(camera_name) = source.strip_prefix("camera:") {
            self.fetch_camera_snapshot(camera_name.trim()).await
        } else if let Some(path) = source.strip_prefix("file:") {
            self.read_local_file(path.trim()).await
        } else if source.starts_with('/') {
            self.read_local_file(source).await
        } else {
            self.fetch_url_image(source).await
        }
    }

    /// Read image bytes from a local absolute path.
    async fn read_local_file(&self, path: &str) -> Result<Vec<u8>> {
        let bytes = tokio::fs::read(path)
            .await
            .with_context(|| format!("Failed to read local image at {path}"))?;
        info!("Source image from local file {}: {} bytes", path, bytes.len());
        Ok(bytes)
    }

    /// Fetch JPEG snapshot from HA camera proxy.
    async fn fetch_camera_snapshot(&self, camera_name: &str) -> Result<Vec<u8>> {
        let ha_url = self.ha_url.as_deref().context("HA URL not configured for camera access")?;
        let ha_token = self.ha_token.as_deref().context("HA token not configured for camera access")?;

        let entity = if camera_name.starts_with("camera.") {
            camera_name.to_string()
        } else {
            format!("camera.{camera_name}")
        };

        let resp = self
            .client
            .get(format!("{ha_url}/api/camera_proxy/{entity}"))
            .header("Authorization", format!("Bearer {ha_token}"))
            .send()
            .await
            .context("Failed to reach HA camera proxy")?;

        if !resp.status().is_success() {
            anyhow::bail!("HA camera proxy returned HTTP {}", resp.status());
        }

        let bytes = resp.bytes().await?;
        info!("Source image from camera {}: {} bytes", entity, bytes.len());
        Ok(bytes.to_vec())
    }

    /// Fetch image from a URL.
    async fn fetch_url_image(&self, url: &str) -> Result<Vec<u8>> {
        let resp = self
            .client
            .get(url)
            .send()
            .await
            .context("Failed to fetch source image URL")?;

        if !resp.status().is_success() {
            anyhow::bail!("Source image URL returned HTTP {}", resp.status());
        }

        let bytes = resp.bytes().await?;
        info!("Source image from URL: {} bytes", bytes.len());
        Ok(bytes.to_vec())
    }

    // ── Resolution helpers ─────────────────────────────────────────

    /// Calculate target dimensions that approximate 1 megapixel while preserving aspect ratio.
    /// Rounds to nearest multiple of 8 (required by latent space).
    fn calc_target_resolution(src_width: u32, src_height: u32) -> (u32, u32) {
        let target_pixels: f64 = 1_048_576.0; // 1MP
        let aspect = src_width as f64 / src_height as f64;
        let h = (target_pixels / aspect).sqrt();
        let w = h * aspect;
        // Round to nearest 8
        let w = ((w / 8.0).round() * 8.0) as u32;
        let h = ((h / 8.0).round() * 8.0) as u32;
        (w.max(64), h.max(64))
    }

    /// Clamp Ideogram dimensions so the image fits GPU1 alongside the
    /// co-resident whisper-asr service: each side 512–1536, total ≤ ~1.05 MP
    /// (scaled down preserving aspect), rounded to a multiple of 16.
    fn clamp_ideogram_resolution(w: u32, h: u32) -> (u32, u32) {
        const MAX_PX: f64 = 1_100_000.0;
        let mut w = w.clamp(512, 1536) as f64;
        let mut h = h.clamp(512, 1536) as f64;
        if w * h > MAX_PX {
            let scale = (MAX_PX / (w * h)).sqrt();
            w *= scale;
            h *= scale;
        }
        let round16 = |v: f64| (((v / 16.0).round() * 16.0) as u32).clamp(512, 1536);
        (round16(w), round16(h))
    }

    /// Get image dimensions from image bytes (JPEG, PNG, or WebP).
    fn image_dimensions(data: &[u8]) -> Option<(u32, u32)> {
        Self::png_dimensions(data)
            .or_else(|| Self::webp_dimensions(data))
            .or_else(|| Self::jpeg_dimensions(data))
    }

    /// PNG: width/height are at offsets 16..20 and 20..24 after the signature + IHDR header.
    fn png_dimensions(data: &[u8]) -> Option<(u32, u32)> {
        if data.len() < 24 || &data[..8] != b"\x89PNG\r\n\x1a\n" { return None; }
        let w = u32::from_be_bytes(data[16..20].try_into().ok()?);
        let h = u32::from_be_bytes(data[20..24].try_into().ok()?);
        Some((w, h))
    }

    /// WebP VP8/VP8L/VP8X: parses the chunk that follows the RIFF header.
    fn webp_dimensions(data: &[u8]) -> Option<(u32, u32)> {
        if data.len() < 30 || &data[..4] != b"RIFF" || &data[8..12] != b"WEBP" { return None; }
        match &data[12..16] {
            b"VP8 " => {
                // Lossy: width/height at offset 26/28 (14 bits each, little-endian)
                let w = u16::from_le_bytes(data[26..28].try_into().ok()?) & 0x3FFF;
                let h = u16::from_le_bytes(data[28..30].try_into().ok()?) & 0x3FFF;
                Some((w as u32, h as u32))
            }
            b"VP8L" => {
                // Lossless: packed 14-bit width/height at offset 21
                let b0 = data[21] as u32;
                let b1 = data[22] as u32;
                let b2 = data[23] as u32;
                let b3 = data[24] as u32;
                let w = ((b1 & 0x3F) << 8 | b0) + 1;
                let h = ((b3 & 0x0F) << 10 | b2 << 2 | (b1 >> 6)) + 1;
                Some((w, h))
            }
            b"VP8X" => {
                // Extended: 24-bit width-1/height-1 little-endian at offset 24/27
                if data.len() < 30 { return None; }
                let w = (data[24] as u32 | (data[25] as u32) << 8 | (data[26] as u32) << 16) + 1;
                let h = (data[27] as u32 | (data[28] as u32) << 8 | (data[29] as u32) << 16) + 1;
                Some((w, h))
            }
            _ => None,
        }
    }

    /// Get image dimensions from JPEG bytes by parsing the SOF marker.
    fn jpeg_dimensions(data: &[u8]) -> Option<(u32, u32)> {
        let mut i = 0;
        while i + 1 < data.len() {
            if data[i] != 0xFF { i += 1; continue; }
            let marker = data[i + 1];
            i += 2;
            // SOF0-SOF3 markers contain dimensions
            if (0xC0..=0xC3).contains(&marker) && i + 7 < data.len() {
                let len = u16::from_be_bytes([data[i], data[i + 1]]) as usize;
                if i + len <= data.len() {
                    let height = u16::from_be_bytes([data[i + 3], data[i + 4]]) as u32;
                    let width = u16::from_be_bytes([data[i + 5], data[i + 6]]) as u32;
                    return Some((width, height));
                }
            }
            if i + 1 < data.len() && marker != 0xD8 && marker != 0xD9 && marker != 0x00 {
                let len = u16::from_be_bytes([data[i], data[i + 1]]) as usize;
                i += len;
            }
        }
        None
    }

    // ── ComfyUI interaction ───────────────────────────────────────

    /// Queue a workflow to the given ComfyUI base URL and return the prompt_id.
    async fn queue_prompt(&self, base_url: &str, workflow: &Value) -> Result<String> {
        let payload = json!({ "prompt": workflow });

        let resp = self
            .client
            .post(format!("{}/prompt", base_url))
            .json(&payload)
            .send()
            .await
            .context("Failed to reach ComfyUI")?;

        let status = resp.status();
        if !status.is_success() {
            let body = resp.text().await.unwrap_or_default();
            anyhow::bail!("ComfyUI returned HTTP {status}: {body}");
        }

        let body: Value = resp.json().await.context("Failed to parse ComfyUI response")?;
        body.get("prompt_id")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .context("No prompt_id in ComfyUI response")
    }

    /// Poll history until the prompt completes or times out. `base_url` is the
    /// ComfyUI instance the workflow was queued to (Flux :8188 or Ideogram :8189)
    /// — polling MUST hit the same instance, not always `self.comfy_url`.
    async fn wait_for_completion(&self, base_url: &str, prompt_id: &str) -> Result<Value> {
        let start = Instant::now();

        loop {
            if start.elapsed() > GENERATION_TIMEOUT {
                anyhow::bail!("Image generation timed out after {}s", GENERATION_TIMEOUT.as_secs());
            }

            tokio::time::sleep(POLL_INTERVAL).await;

            let resp = self
                .client
                .get(format!("{}/history/{}", base_url, prompt_id))
                .send()
                .await;

            let resp = match resp {
                Ok(r) if r.status().is_success() => r,
                _ => continue,
            };

            let history: HashMap<String, Value> = match resp.json().await {
                Ok(h) => h,
                Err(_) => continue,
            };

            if let Some(entry) = history.get(prompt_id) {
                if let Some(status) = entry.pointer("/status/status_str") {
                    if status.as_str() == Some("error") {
                        anyhow::bail!("ComfyUI execution error");
                    }
                }
                if let Some(outputs) = entry.get("outputs") {
                    if outputs.get("78").is_some() {
                        return Ok(entry.clone());
                    }
                }
            }
        }
    }

    /// Fetch the generated image bytes from ComfyUI (`base_url` = the instance
    /// the workflow ran on).
    async fn fetch_output_image(&self, base_url: &str, filename: &str, subfolder: &str, folder_type: &str) -> Result<Vec<u8>> {
        let url = format!(
            "{}/view?filename={}&subfolder={}&type={}",
            base_url,
            urlencoding::encode(filename),
            urlencoding::encode(subfolder),
            urlencoding::encode(folder_type),
        );

        let resp = self
            .client
            .get(&url)
            .send()
            .await
            .context("Failed to fetch generated image")?;

        if !resp.status().is_success() {
            anyhow::bail!("ComfyUI image fetch returned HTTP {}", resp.status());
        }

        let bytes = resp.bytes().await.context("Failed to read image bytes")?;
        Ok(bytes.to_vec())
    }

    /// Extract output image from history and fetch bytes (`base_url` = the
    /// instance the workflow ran on).
    async fn extract_and_fetch_output(&self, base_url: &str, history: &Value) -> Result<Vec<u8>> {
        let images = history
            .pointer("/outputs/78/images")
            .and_then(|v| v.as_array())
            .context("No output images in generation result")?;

        let first = images.first().context("Empty output images array")?;
        let filename = first.get("filename").and_then(|v| v.as_str()).unwrap_or("");
        let subfolder = first.get("subfolder").and_then(|v| v.as_str()).unwrap_or("");
        let folder_type = first.get("type").and_then(|v| v.as_str()).unwrap_or("output");

        self.fetch_output_image(base_url, filename, subfolder, folder_type).await
    }

    /// Synchronous text-to-image generation for non-chat callers (e.g. the
    /// `mastodon` tool's scheduled history posts). Unlike `execute`, which queues
    /// the job and lets `bot.rs` deliver the finished image to the chat
    /// asynchronously, this blocks until the image renders and returns the PNG
    /// bytes. `model` is `"krea"` (default), `"ideogram"`, or `"flux2"`.
    /// Edits / image-to-image are not supported here — txt2img only.
    pub async fn generate_blocking(
        &self,
        prompt: &str,
        model: &str,
        width: u32,
        height: u32,
        steps: Option<u32>,
    ) -> Result<Vec<u8>> {
        let seed: u64 = rand::random();
        let use_ideogram = model.eq_ignore_ascii_case("ideogram");
        let use_flux = model.eq_ignore_ascii_case("flux2");

        let (workflow, base_url, mode, steps) = if use_ideogram {
            let url = self
                .comfy_url_ideogram
                .clone()
                .context("Ideogram model requested but comfy_url_ideogram is not configured")?;
            let (w, h) = Self::clamp_ideogram_resolution(width, height);
            let steps = steps.unwrap_or(28).clamp(12, 48);
            let prompt_json = Self::wrap_ideogram_prompt(prompt);
            (
                self.build_ideogram_workflow(&prompt_json, w, h, steps, seed),
                url,
                format!("ideogram {w}x{h}"),
                steps,
            )
        } else if use_flux {
            let w = width.clamp(512, 1536);
            let h = height.clamp(512, 1536);
            let steps = steps.unwrap_or(4).clamp(1, 50);
            (
                self.build_txt2img_workflow(prompt, w, h, steps, seed),
                self.comfy_url.clone(),
                format!("txt2img {w}x{h}"),
                steps,
            )
        } else {
            // Krea 2 Turbo (default) — same ComfyUI as Flux (:8188).
            let w = width.clamp(512, 1536);
            let h = height.clamp(512, 1536);
            let steps = steps.unwrap_or(8).clamp(4, 20);
            (
                self.build_krea_workflow(prompt, w, h, steps, seed),
                self.comfy_url.clone(),
                format!("krea {w}x{h}"),
                steps,
            )
        };

        let preview: String = prompt.chars().take(80).collect();
        info!("imagine(blocking): {mode}, {steps} steps, seed {seed}, prompt: {preview}");

        let prompt_id = self.queue_prompt(&base_url, &workflow).await?;
        info!("ComfyUI queued (blocking): {prompt_id} ({mode}) @ {base_url}");
        let history = self.wait_for_completion(&base_url, &prompt_id).await?;
        self.extract_and_fetch_output(&base_url, &history).await
    }
}

#[async_trait]
impl Tool for ImagineTool {
    fn name(&self) -> &str {
        "imagine"
    }

    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            tool_type: "function".to_string(),
            function: FunctionDefinition {
                name: "imagine".to_string(),
                description: "Generate an image. THREE MODELS (see the `model` parameter): Krea 2 Turbo (default — fast, best all-rounder, good at scenes AND text), Flux 2 Klein (used for all image edits), and Ideogram 4 (demanding text/typography with a dense caption). Two modes:\n1. Text-to-image: just provide a prompt describing the scene.\n2. Image-to-image (style transfer): set source_image to 'camera:<name>' and prompt to STYLE ATTRIBUTES ONLY. The tool handles the camera snapshot internally — do NOT call the camera tool first, and do NOT describe what's in the scene (the image already shows it). When the user wants to transform/restyle a camera view, ALWAYS use source_image in a single call. (Edits always use Flux, regardless of `model`.)".to_string(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "prompt": {
                            "type": "string",
                            "description": "For text-to-image: full description of the scene. For image-to-image (when source_image is set): STYLE ATTRIBUTES ONLY — lighting, color palette, brush/line style, shading, mood, art medium. CRITICAL: do NOT describe the subjects, objects, people, clothing, settings, backgrounds, or actions that are in the source image. Flux Klein's edit mode treats those words as things to INSERT or REPLACE, so describing 'a man in a blue shirt holding a daughter in a pink shirt' will cause Flux to regenerate those figures from scratch instead of restyling the actual pixels. Keep the prompt under ~40 words, exclusively about *how* it should look, not *what* is in it. Start with 'Transform this scene into...'.\nGOOD (edit): 'Transform this scene into cyberpunk digital painting: neon magenta/cyan rim lighting, rain-slick reflections, chromatic aberration, bold inked outlines, cel-shaded colors, gritty mood.'\nGOOD (edit): 'Transform this into a vintage comic book page: heavy black ink outlines, halftone dot shading, saturated four-color print, dramatic cel-shading.'\nBAD (edit): 'A man with glasses in a blue shirt and his daughter with curly hair in a pink t-shirt, rendered in comic book style with bold outlines' — names subjects, will be regenerated.\nBAD (edit): 'cyberpunk room with holographic dartboard, neon monitors, rain-streaked windows, glowing cables' — names objects, will overwrite the source."
                        },
                        "source_image": {
                            "type": "string",
                            "description": "Optional source image for image editing. Three forms accepted: 'camera:<name>' for a camera snapshot (e.g. 'camera:basement_pixel'), an absolute local file path (e.g. '/home/user/.config/muninn/data/uploads/...' — used when the user uploaded an image to the chat; the path appears in the '[User sent an image (local file: ...)]' note), or a URL. The prompt then describes how to edit/transform the image."
                        },
                        "width": {
                            "type": "integer",
                            "description": "Image width in pixels for text-to-image (default: 1024, range: 512-1536)"
                        },
                        "height": {
                            "type": "integer",
                            "description": "Image height in pixels for text-to-image (default: 1024, range: 512-1536)"
                        },
                        "model": {
                            "type": "string",
                            "enum": ["krea", "flux2", "ideogram"],
                            "description": "Which model to generate with. 'krea' (DEFAULT): Krea 2 Turbo — fast (~20-30s) and the best all-rounder, great atmosphere AND legible text, the right pick for almost everything. 'flux2': Flux 2 Klein — use for IMAGE EDITS (source_image), which only it supports; also fine for general scenes. 'ideogram': use ONLY for demanding text/typography work (posters, logos, labeled diagrams) where you'll author a rich caption — slow (~3 min), capped to ~1MP. For 'ideogram' you MUST pass `prompt` as Ideogram 4's native STRUCTURED-JSON caption (a JSON object string, used verbatim) or it returns a blank 'safety filter' card. SCHEMA: {\"high_level_description\":\"<one rich multi-sentence paragraph of the whole scene>\",\"style_description\":{\"aesthetics\":\"...\",\"lighting\":\"...\",\"photo\":\"...\",\"medium\":\"...\",\"color_palette\":[\"#hex\",\"#hex\",...]},\"compositional_deconstruction\":{\"background\":\"...\",\"elements\":[{\"type\":\"obj\",\"bbox\":[x,y,w,h],\"desc\":\"... spelling 'EXACT TEXT' in quotes ...\",\"color_palette\":[\"#hex\"]}]}}. bbox is [x,y,w,h] on a 0-1024 canvas (a SOFT hint, not exact placement). Give EACH line of rendered text its own element and put the exact words in single quotes inside that element's `desc` — this is what produces clean typographic hierarchy. Omitting compositional_deconstruction still works but looks plainer; a thin one-liner is auto-padded but renders worst. ROUTING: default to 'krea'; pick 'flux2' for edits; reach for 'ideogram' only when Krea's text isn't precise enough and you'll write the full JSON. Edits always use Flux regardless of this value."
                        },
                        "steps": {
                            "type": "integer",
                            "description": "Number of generation steps. Krea text-to-image: default 8, range 4-20. Flux text-to-image: default 4, range 1-50. Ideogram: default 28, range 12-48. Image-to-image: default 6, clamped 2-8 — higher step counts do NOT improve edits; they push the output further from the source toward the prompt, making it look generated rather than edited."
                        }
                    },
                    "required": ["prompt"]
                }),
            },
        }
    }

    async fn execute(&self, arguments: &str, _ctx: &ToolContext) -> Result<String> {
        let args: ImagineArgs =
            serde_json::from_str(arguments).context("Failed to parse imagine arguments")?;

        let seed: u64 = rand::random();

        // Resolve model. source_image forces Flux — only Flux Klein has an edit
        // mode here (neither Krea nor Ideogram do), and editing is its strength.
        let mut model = args.model.as_deref().unwrap_or("krea").to_ascii_lowercase();
        if args.source_image.is_some() && model != "flux2" {
            info!("imagine: source_image set → forcing flux2 ({model} edit unsupported)");
            model = "flux2".to_string();
        }
        let use_ideogram = model == "ideogram";
        let use_krea = model == "krea";

        // Step defaults per model/mode. Edit mode stays low (4-8); Ideogram wants
        // more (~28); Krea Turbo is 8; Flux txt2img is fast (4).
        let steps = if args.source_image.is_some() {
            args.steps.unwrap_or(6).clamp(2, 8)
        } else if use_ideogram {
            args.steps.unwrap_or(28).clamp(12, 48)
        } else if use_krea {
            args.steps.unwrap_or(8).clamp(4, 20)
        } else {
            args.steps.unwrap_or(4).clamp(1, 50)
        };

        // (workflow, human-mode-label, target ComfyUI url, rough ETA seconds)
        let (workflow, mode, job_url, eta) = if use_ideogram {
            // Ideogram 4 text-to-image on the second ComfyUI instance.
            let url = self
                .comfy_url_ideogram
                .clone()
                .context("Ideogram model requested but comfy_url_ideogram is not configured")?;
            let (width, height) = Self::clamp_ideogram_resolution(
                args.width.unwrap_or(1024),
                args.height.unwrap_or(1024),
            );
            let prompt_json = Self::wrap_ideogram_prompt(&args.prompt);

            info!(
                "ideogram: {}x{}, {} steps, seed {}, prompt: {}",
                width, height, steps, seed,
                &args.prompt[..args.prompt.len().min(80)]
            );

            let wf = self.build_ideogram_workflow(&prompt_json, width, height, steps, seed);
            (wf, format!("ideogram {width}x{height}"), url, 180u64)
        } else if use_krea {
            // Krea 2 Turbo text-to-image — same ComfyUI as Flux (:8188).
            let width = args.width.unwrap_or(1024).clamp(512, 1536);
            let height = args.height.unwrap_or(1024).clamp(512, 1536);

            info!(
                "krea: {}x{}, {} steps, seed {}, prompt: {}",
                width, height, steps, seed,
                &args.prompt[..args.prompt.len().min(80)]
            );

            let wf = self.build_krea_workflow(&args.prompt, width, height, steps, seed);
            (wf, format!("krea {width}x{height}"), self.comfy_url.clone(), 30u64)
        } else if let Some(ref source) = args.source_image {
            // Image-to-image using Flux Klein's native edit architecture
            let source_bytes = self.fetch_source_image(source).await?;
            let image_b64 = base64::engine::general_purpose::STANDARD.encode(&source_bytes);

            // Calculate ~1MP resolution preserving aspect ratio
            let (src_w, src_h) = Self::image_dimensions(&source_bytes).unwrap_or((1024, 1024));
            let (target_w, target_h) = Self::calc_target_resolution(src_w, src_h);

            info!(
                "img2img: {}x{} → {}x{}, {} steps, seed {}, source: {}, prompt: {}",
                src_w, src_h, target_w, target_h, steps, seed, source,
                &args.prompt[..args.prompt.len().min(80)]
            );

            let wf = self.build_img2img_workflow(&args.prompt, &image_b64, target_w, target_h, steps, seed);
            (wf, format!("img2img {target_w}x{target_h}"), self.comfy_url.clone(), 90u64)
        } else {
            // Flux 2 Klein text-to-image
            let width = args.width.unwrap_or(1024).clamp(512, 1536);
            let height = args.height.unwrap_or(1024).clamp(512, 1536);

            info!(
                "txt2img: {}x{}, {} steps, seed {}, prompt: {}",
                width, height, steps, seed,
                &args.prompt[..args.prompt.len().min(80)]
            );

            let wf = self.build_txt2img_workflow(&args.prompt, width, height, steps, seed);
            (wf, format!("txt2img {width}x{height}"), self.comfy_url.clone(), 90u64)
        };

        // Queue to the chosen ComfyUI (fast — just an HTTP POST)
        let prompt_id = self.queue_prompt(&job_url, &workflow).await?;
        info!("ComfyUI queued: {} ({}) @ {}", prompt_id, mode, job_url);

        // Push background job — bot.rs will poll job.comfy_url and send the image when ready
        {
            let mut jobs = self.job_queue.lock().await;
            jobs.push(crate::media::BackgroundImageJob {
                prompt_id: prompt_id.clone(),
                comfy_url: job_url.clone(),
                seed,
                placeholder_event_id: None, // bot.rs sets this after sending placeholder
                caption: None,              // bot.rs attaches the LLM reply if any
            });
        }

        Ok(format!(
            "Image generation queued ({mode}, {steps} steps, seed {seed}). The image is being generated and will appear in the chat when ready — this usually takes about {eta}s."
        ))
    }
}
