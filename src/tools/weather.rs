use anyhow::{Context, Result};
use async_trait::async_trait;
use reqwest::Client;
use serde::Deserialize;
use serde_json::{json, Value};
use tracing::{debug, info};

use super::{FunctionDefinition, Tool, ToolContext, ToolDefinition};

/// Weather entity ID in Home Assistant (Environment Canada integration).
const WEATHER_ENTITY: &str = "weather.home_forecast";

/// Open-Meteo API base URLs (free, no API key required).
const OPEN_METEO_GEOCODING: &str = "https://geocoding-api.open-meteo.com/v1/search";
const OPEN_METEO_FORECAST: &str = "https://api.open-meteo.com/v1/forecast";

/// Location names that map to the local HA weather entity.
const LOCAL_NAMES: &[&str] = &[
    "toronto", "local", "home", "here",
];

pub struct WeatherTool {
    client: Client,
    /// HA URL — None means HA is not configured, always use Open-Meteo.
    ha_url: Option<String>,
    ha_token: Option<String>,
}

#[derive(Deserialize)]
struct WeatherArgs {
    #[serde(default)]
    days: Option<u8>,
    #[serde(default)]
    location: Option<String>,
}

// --- HA types ---

#[derive(Deserialize)]
struct HaState {
    state: String,
    attributes: HaWeatherAttributes,
}

#[derive(Deserialize)]
struct HaWeatherAttributes {
    temperature: Option<f64>,
    humidity: Option<u32>,
    pressure: Option<f64>,
    wind_speed: Option<f64>,
    wind_bearing: Option<f64>,
    visibility: Option<f64>,
    #[serde(default)]
    friendly_name: Option<String>,
}

#[derive(Deserialize)]
struct HaForecastEntry {
    datetime: String,
    temperature: Option<f64>,
    templow: Option<f64>,
    condition: Option<String>,
    precipitation_probability: Option<u32>,
}

// --- Open-Meteo types ---

#[derive(Deserialize)]
struct GeoResult {
    results: Option<Vec<GeoLocation>>,
}

#[derive(Deserialize)]
struct GeoLocation {
    name: String,
    country: Option<String>,
    admin1: Option<String>,
    latitude: f64,
    longitude: f64,
}

#[derive(Deserialize)]
struct OpenMeteoResponse {
    current: Option<OpenMeteoCurrent>,
    daily: Option<OpenMeteoDaily>,
}

#[derive(Deserialize)]
struct OpenMeteoCurrent {
    temperature_2m: Option<f64>,
    relative_humidity_2m: Option<u32>,
    wind_speed_10m: Option<f64>,
    weather_code: Option<u32>,
}

#[derive(Deserialize)]
struct OpenMeteoDaily {
    time: Option<Vec<String>>,
    temperature_2m_max: Option<Vec<f64>>,
    temperature_2m_min: Option<Vec<f64>>,
    weather_code: Option<Vec<u32>>,
    precipitation_probability_max: Option<Vec<u32>>,
}

impl WeatherTool {
    pub fn new(ha_url: Option<&str>, ha_token: Option<&str>) -> Self {
        Self {
            client: Client::builder()
                .timeout(std::time::Duration::from_secs(10))
                .build()
                .expect("Failed to build HTTP client"),
            ha_url: ha_url.map(|s| s.trim_end_matches('/').to_string()),
            ha_token: ha_token.map(|s| s.to_string()),
        }
    }

    /// Check if a location name refers to the local area.
    fn is_local(location: &str) -> bool {
        let lower = location.to_lowercase();
        LOCAL_NAMES.iter().any(|&name| lower.contains(name))
    }

    /// Whether HA backend is available.
    fn ha_available(&self) -> bool {
        self.ha_url.is_some() && self.ha_token.is_some()
    }

    // ─── HA Backend ───────────────────────────────────────────────

    async fn ha_get_current(&self) -> Result<HaState> {
        let ha_url = self.ha_url.as_ref().context("HA URL not configured")?;
        let ha_token = self.ha_token.as_ref().context("HA token not configured")?;
        self.client
            .get(format!("{ha_url}/api/states/{WEATHER_ENTITY}"))
            .header("Authorization", format!("Bearer {ha_token}"))
            .send()
            .await
            .context("Failed to reach Home Assistant")?
            .json()
            .await
            .context("Failed to parse HA weather state")
    }

    async fn ha_get_forecast(&self, days: u8) -> Result<Vec<HaForecastEntry>> {
        let ha_url = self.ha_url.as_ref().context("HA URL not configured")?;
        let ha_token = self.ha_token.as_ref().context("HA token not configured")?;
        let resp: Value = self.client
            .post(format!("{ha_url}/api/services/weather/get_forecasts?return_response"))
            .header("Authorization", format!("Bearer {ha_token}"))
            .header("Content-Type", "application/json")
            .json(&json!({
                "entity_id": WEATHER_ENTITY,
                "type": "daily"
            }))
            .send()
            .await
            .context("Failed to reach Home Assistant")?
            .json()
            .await
            .context("Failed to parse HA forecast response")?;

        let forecasts: Vec<HaForecastEntry> = resp
            .get("service_response")
            .and_then(|sr| sr.get(WEATHER_ENTITY))
            .and_then(|w| w.get("forecast"))
            .and_then(|f| serde_json::from_value(f.clone()).ok())
            .unwrap_or_default();

        Ok(forecasts.into_iter().take(days as usize).collect())
    }

    async fn fetch_ha_weather(&self, days: u8) -> Result<String> {
        let current = self.ha_get_current().await?;
        let forecasts = self.ha_get_forecast(days).await?;

        let name = current.attributes.friendly_name.as_deref().unwrap_or("Toronto");
        let mut output = format!("Weather for {} (Environment Canada):\n", name);

        let attrs = &current.attributes;
        output.push_str(&format!(
            "\nNow: {}°C, {}, wind {}km/h, humidity {}%, visibility {}km\n",
            attrs.temperature.map_or("?".to_string(), |t| format!("{t}")),
            Self::format_ha_condition(&current.state),
            attrs.wind_speed.map_or("?".to_string(), |w| format!("{w}")),
            attrs.humidity.map_or("?".to_string(), |h| format!("{h}")),
            attrs.visibility.map_or("?".to_string(), |v| format!("{v}")),
        ));

        if !forecasts.is_empty() {
            output.push_str("\nForecast:\n");
            for f in &forecasts {
                let date = f.datetime.split('T').next().unwrap_or(&f.datetime);
                let condition = f.condition.as_deref().map(Self::format_ha_condition).unwrap_or("?");
                let precip = f.precipitation_probability.map_or(String::new(), |p| format!(", {}% precip", p));
                output.push_str(&format!(
                    "- {}: {}°C / {}°C, {}{}\n",
                    date,
                    f.temperature.map_or("?".to_string(), |t| format!("{t}")),
                    f.templow.map_or("?".to_string(), |t| format!("{t}")),
                    condition,
                    precip,
                ));
            }
        }

        Ok(output)
    }

    fn format_ha_condition(condition: &str) -> &str {
        match condition {
            "sunny" => "Sunny",
            "clear-night" => "Clear",
            "partlycloudy" => "Partly cloudy",
            "cloudy" => "Cloudy",
            "rainy" => "Rainy",
            "pouring" => "Heavy rain",
            "snowy" => "Snowy",
            "snowy-rainy" => "Snow/rain mix",
            "fog" => "Foggy",
            "hail" => "Hail",
            "lightning" | "lightning-rainy" => "Thunderstorm",
            "windy" | "windy-variant" => "Windy",
            "exceptional" => "Exceptional",
            _ => condition,
        }
    }

    // ─── Open-Meteo Backend ───────────────────────────────────────

    /// Geocode a location name to coordinates.
    async fn geocode(&self, location: &str) -> Result<GeoLocation> {
        let resp: GeoResult = self.client
            .get(OPEN_METEO_GEOCODING)
            .query(&[("name", location), ("count", "1"), ("language", "en")])
            .send()
            .await
            .context("Failed to reach Open-Meteo geocoding API")?
            .json()
            .await
            .context("Failed to parse geocoding response")?;

        resp.results
            .and_then(|r| r.into_iter().next())
            .context(format!("Location not found: {location}"))
    }

    async fn fetch_open_meteo(&self, location: &str, days: u8) -> Result<String> {
        let geo = self.geocode(location).await?;

        debug!("Geocoded '{}' → {}, {} ({}, {})", location, geo.name,
            geo.country.as_deref().unwrap_or("?"), geo.latitude, geo.longitude);

        let resp: OpenMeteoResponse = self.client
            .get(OPEN_METEO_FORECAST)
            .query(&[
                ("latitude", geo.latitude.to_string()),
                ("longitude", geo.longitude.to_string()),
                ("current", "temperature_2m,relative_humidity_2m,wind_speed_10m,weather_code".to_string()),
                ("daily", "temperature_2m_max,temperature_2m_min,weather_code,precipitation_probability_max".to_string()),
                ("forecast_days", days.to_string()),
                ("timezone", "auto".to_string()),
            ])
            .send()
            .await
            .context("Failed to reach Open-Meteo forecast API")?
            .json()
            .await
            .context("Failed to parse Open-Meteo response")?;

        let region = geo.admin1.as_deref().unwrap_or("");
        let country = geo.country.as_deref().unwrap_or("");
        let location_label = if region.is_empty() {
            format!("{}, {}", geo.name, country)
        } else {
            format!("{}, {}, {}", geo.name, region, country)
        };

        let mut output = format!("Weather for {} (Open-Meteo):\n", location_label);

        // Current conditions
        if let Some(current) = &resp.current {
            output.push_str(&format!(
                "\nNow: {}°C, {}, wind {}km/h, humidity {}%\n",
                current.temperature_2m.map_or("?".to_string(), |t| format!("{t}")),
                current.weather_code.map_or("?".to_string(), |c| Self::wmo_condition(c).to_string()),
                current.wind_speed_10m.map_or("?".to_string(), |w| format!("{w}")),
                current.relative_humidity_2m.map_or("?".to_string(), |h| format!("{h}")),
            ));
        }

        // Forecast
        if let Some(daily) = &resp.daily {
            if let Some(times) = &daily.time {
                output.push_str("\nForecast:\n");
                for (i, date) in times.iter().enumerate() {
                    let high = daily.temperature_2m_max.as_ref().and_then(|v| v.get(i)).copied();
                    let low = daily.temperature_2m_min.as_ref().and_then(|v| v.get(i)).copied();
                    let code = daily.weather_code.as_ref().and_then(|v| v.get(i)).copied();
                    let precip = daily.precipitation_probability_max.as_ref().and_then(|v| v.get(i)).copied();

                    let precip_str = precip.map_or(String::new(), |p| format!(", {}% precip", p));
                    output.push_str(&format!(
                        "- {}: {}°C / {}°C, {}{}\n",
                        date,
                        high.map_or("?".to_string(), |t| format!("{t}")),
                        low.map_or("?".to_string(), |t| format!("{t}")),
                        code.map_or("?".to_string(), |c| Self::wmo_condition(c).to_string()),
                        precip_str,
                    ));
                }
            }
        }

        Ok(output)
    }

    /// Convert WMO weather code to human-readable condition.
    fn wmo_condition(code: u32) -> &'static str {
        match code {
            0 => "Clear",
            1 => "Mainly clear",
            2 => "Partly cloudy",
            3 => "Overcast",
            45 | 48 => "Foggy",
            51 | 53 | 55 => "Drizzle",
            56 | 57 => "Freezing drizzle",
            61 | 63 | 65 => "Rainy",
            66 | 67 => "Freezing rain",
            71 | 73 | 75 => "Snowy",
            77 => "Snow grains",
            80 | 81 | 82 => "Rain showers",
            85 | 86 => "Snow showers",
            95 => "Thunderstorm",
            96 | 99 => "Thunderstorm with hail",
            _ => "Unknown",
        }
    }
}

#[async_trait]
impl Tool for WeatherTool {
    fn name(&self) -> &str {
        "weather"
    }

    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            tool_type: "function".to_string(),
            function: FunctionDefinition {
                name: "weather".to_string(),
                description: "Get current weather and forecast for any location. For the home area, uses Environment Canada data. For other locations, uses Open-Meteo global weather data.".to_string(),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "location": {
                            "type": "string",
                            "description": "City or location name (e.g. 'Toronto', 'Paris', 'Tokyo'). Defaults to Toronto if omitted."
                        },
                        "days": {
                            "type": "integer",
                            "description": "Number of forecast days (1-7, default 3)"
                        }
                    }
                }),
            },
        }
    }

    async fn execute(&self, arguments: &str, _ctx: &ToolContext) -> Result<String> {
        let args: WeatherArgs = serde_json::from_str(arguments).unwrap_or(WeatherArgs { days: None, location: None });
        let days = args.days.unwrap_or(3).min(7).max(1);
        let location = args.location.as_deref().unwrap_or("").trim();

        // Decide backend: HA for local, Open-Meteo for everything else
        let use_ha = self.ha_available() && (location.is_empty() || Self::is_local(location));

        if use_ha {
            debug!("Weather lookup via HA ({} days)", days);
            match self.fetch_ha_weather(days).await {
                Ok(result) => {
                    info!("Weather (HA): {} chars", result.len());
                    Ok(result)
                }
                Err(e) => {
                    // Fall back to Open-Meteo if HA fails
                    info!("HA weather failed ({}), falling back to Open-Meteo", e);
                    let result = self.fetch_open_meteo("Toronto", days).await?;
                    info!("Weather (Open-Meteo fallback): {} chars", result.len());
                    Ok(result)
                }
            }
        } else {
            let query = if location.is_empty() { "Toronto" } else { location };
            debug!("Weather lookup via Open-Meteo for '{}' ({} days)", query, days);
            let result = self.fetch_open_meteo(query, days).await?;
            info!("Weather (Open-Meteo): {} chars", result.len());
            Ok(result)
        }
    }
}
