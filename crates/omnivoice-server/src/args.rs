use std::{path::PathBuf, time::Duration};

use clap::Parser;
use omnivoice_infer::{
    model_source::resolve_tts_model_root_from_path, DTypeSpec, DeviceSpec, RuntimeOptions,
};
use shine_rs::SUPPORTED_BITRATES;

use crate::error::ServerError;

#[derive(Debug, Clone, Parser)]
#[command(name = "omnivoice-server", author = "FerrisMind")]
pub struct ServerArgs {
    #[arg(long = "model", alias = "model-dir")]
    pub model_dir: Option<PathBuf>,

    #[arg(long, default_value = "127.0.0.1")]
    pub host: String,

    #[arg(long, default_value_t = 8000)]
    pub port: u16,

    #[arg(long)]
    pub wyoming_port: Option<u16>,

    #[arg(long, requires = "wyoming_port")]
    pub wyoming_host: Option<String>,

    /// TOML file with the voice presets of both endpoints.
    #[arg(long)]
    pub voices_config: Option<PathBuf>,

    #[arg(long, default_value = "auto")]
    pub device: String,

    #[arg(long, default_value = "auto")]
    pub dtype: String,

    #[arg(long, default_value = "omnivoice-tts")]
    pub served_model_id: String,

    #[arg(long, env = "OMNIVOICE_API_KEY")]
    pub api_key: Option<String>,

    #[arg(long, default_value_t = 50)]
    pub max_body_mb: usize,

    #[arg(long, default_value_t = 1)]
    pub max_concurrent_requests: usize,

    #[arg(long, default_value_t = 128)]
    pub mp3_bitrate_kbps: u32,

    #[arg(long, default_value = "")]
    pub base_path: String,

    #[arg(long, default_value_t = 300)]
    pub request_timeout_secs: u64,
}

impl ServerArgs {
    pub fn runtime_options(&self) -> Result<RuntimeOptions, ServerError> {
        let device = DeviceSpec::parse(&self.device).map_err(ServerError::from)?;
        let dtype = DTypeSpec::parse(&self.dtype).map_err(ServerError::from)?;
        let model_root = resolve_tts_model_root_from_path(self.model_dir.as_deref())
            .map_err(ServerError::from)?;

        Ok(RuntimeOptions::new(model_root)
            .with_device(device)
            .with_dtype(dtype))
    }

    pub fn validate(&self) -> Result<(), ServerError> {
        if self.served_model_id.trim().is_empty() {
            return Err(ServerError::validation("served model id cannot be empty"));
        }
        if self.max_body_mb == 0 {
            return Err(ServerError::validation(
                "max_body_mb must be greater than zero",
            ));
        }
        if self.max_concurrent_requests == 0 {
            return Err(ServerError::validation(
                "max_concurrent_requests must be greater than zero",
            ));
        }
        if !SUPPORTED_BITRATES.contains(&self.mp3_bitrate_kbps) {
            return Err(ServerError::validation(format!(
                "unsupported mp3 bitrate {}; supported values: {:?}",
                self.mp3_bitrate_kbps, SUPPORTED_BITRATES
            )));
        }
        if self.request_timeout_secs == 0 {
            return Err(ServerError::validation(
                "request_timeout_secs must be greater than zero",
            ));
        }
        if self
            .api_key
            .as_deref()
            .is_none_or(|value| value.trim().is_empty())
        {
            return Err(ServerError::validation(
                "api key must be provided via --api-key or OMNIVOICE_API_KEY",
            ));
        }
        Ok(())
    }

    pub fn normalized_base_path(&self) -> String {
        normalize_base_path(&self.base_path)
    }

    pub fn request_timeout(&self) -> Duration {
        Duration::from_secs(self.request_timeout_secs)
    }

    pub fn resolved_wyoming_host(&self) -> &str {
        self.wyoming_host.as_deref().unwrap_or(&self.host)
    }
}

fn normalize_base_path(value: &str) -> String {
    let trimmed = value.trim();
    if trimmed.is_empty() || trimmed == "/" {
        return String::new();
    }

    let with_leading = if trimmed.starts_with('/') {
        trimmed.to_string()
    } else {
        format!("/{trimmed}")
    };
    with_leading.trim_end_matches('/').to_string()
}

#[cfg(test)]
mod tests {
    use clap::Parser;
    use std::path::PathBuf;

    use super::ServerArgs;

    #[test]
    fn model_dir_is_optional() {
        let args =
            ServerArgs::try_parse_from(["omnivoice-server", "--api-key", "test-key"]).unwrap();

        assert!(args.model_dir.is_none());
    }

    #[test]
    fn model_alias_is_accepted() {
        let args = ServerArgs::try_parse_from([
            "omnivoice-server",
            "--api-key",
            "test-key",
            "--model",
            "k2-fsa/OmniVoice",
        ])
        .unwrap();

        assert_eq!(args.model_dir, Some(PathBuf::from("k2-fsa/OmniVoice")));
    }

    #[test]
    fn wyoming_options_are_opt_in_and_share_http_host_by_default() {
        let disabled =
            ServerArgs::try_parse_from(["omnivoice-server", "--api-key", "test-key"]).unwrap();
        assert_eq!(disabled.wyoming_port, None);

        let enabled = ServerArgs::try_parse_from([
            "omnivoice-server",
            "--api-key",
            "test-key",
            "--host",
            "0.0.0.0",
            "--wyoming-port",
            "10200",
            "--voices-config",
            "voices.toml",
        ])
        .unwrap();
        assert_eq!(enabled.wyoming_port, Some(10200));
        assert_eq!(enabled.resolved_wyoming_host(), "0.0.0.0");
        assert_eq!(enabled.voices_config, Some(PathBuf::from("voices.toml")));
    }

    #[test]
    fn wyoming_specific_options_require_the_port() {
        assert!(ServerArgs::try_parse_from([
            "omnivoice-server",
            "--api-key",
            "test-key",
            "--wyoming-host",
            "0.0.0.0",
        ])
        .is_err());
    }

    #[test]
    fn voices_can_be_configured_without_wyoming() {
        let args = ServerArgs::try_parse_from([
            "omnivoice-server",
            "--api-key",
            "test-key",
            "--voices-config",
            "voices.toml",
        ])
        .unwrap();

        assert_eq!(args.voices_config, Some(PathBuf::from("voices.toml")));
        assert_eq!(args.wyoming_port, None);
    }

    #[test]
    fn base_path_is_normalized() {
        let args = ServerArgs::try_parse_from([
            "omnivoice-server",
            "--api-key",
            "test-key",
            "--base-path",
            "edge/",
        ])
        .unwrap();

        assert_eq!(args.normalized_base_path(), "/edge");
    }
}
