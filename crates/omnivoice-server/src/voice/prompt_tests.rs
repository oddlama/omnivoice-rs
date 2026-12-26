use std::{error::Error, sync::Arc};

use axum::{body::Body, http::Request};
use clap::Parser;
use omnivoice_infer::contracts::{
    GenerationRequest, ReferenceAudioInput, VoiceClonePrompt, WaveformInput,
};
use serde_json::{json, Value};

use super::VoiceCatalog;
use crate::{audio::parse_http_speech_request, AppState, ServerArgs, ServerConfig};

fn prepared_voice(transcript: Option<&str>) -> Result<AppState, Box<dyn Error>> {
    let mut catalog = VoiceCatalog::built_in();
    let preset = catalog
        .voices
        .get_mut("default")
        .ok_or("missing built-in voice")?;
    preset.reference_audio = Some(ReferenceAudioInput::Waveform(WaveformInput::mono(
        vec![0.1; 2400],
        24_000,
    )));
    preset.reference_text = transcript.map(str::to_owned);
    preset
        .prepared_prompt
        .set(VoiceClonePrompt::new_empty(
            transcript.unwrap_or("Transcribed at startup."),
        ))
        .map_err(|_| "prompt already prepared")?;
    let args = ServerArgs::try_parse_from(["omnivoice-server", "--api-key", "test"])?;
    Ok(AppState::starting(ServerConfig::from_args(&args)?).with_voices(Arc::new(catalog)))
}

async fn parse(state: &AppState, mut body: Value) -> Result<GenerationRequest, Box<dyn Error>> {
    body["model"] = json!("default");
    body["input"] = json!("Hello");
    body["voice"] = json!("default");
    let request = Request::post("/v1/audio/speech")
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))?;
    Ok(parse_http_speech_request(request, state)
        .await?
        .generation_request)
}

#[tokio::test]
async fn clone_overrides_bypass_but_do_not_replace_the_cache() -> Result<(), Box<dyn Error>> {
    let state = prepared_voice(Some("Original."))?;
    let corrected = parse(&state, json!({"ref_text": "Corrected."})).await?;
    assert!(corrected.voice_clone_prompts[0].is_none());
    assert!(corrected.ref_audios[0].is_some());
    assert_eq!(corrected.ref_texts[0].as_deref(), Some("Corrected."));

    let unprocessed = parse(&state, json!({"preprocess_prompt": false})).await?;
    assert!(unprocessed.voice_clone_prompts[0].is_none());
    assert!(unprocessed.ref_audios[0].is_some());
    assert_eq!(unprocessed.ref_texts[0].as_deref(), Some("Original."));
    assert!(!unprocessed.generation_config.preprocess_prompt);

    let unchanged = parse(&state, json!({"ref_text": "Original.", "speed": 1.5})).await?;
    assert_eq!(
        unchanged.voice_clone_prompts[0]
            .as_ref()
            .map(|p| p.ref_text.as_str()),
        Some("Original.")
    );
    assert!(unchanged.ref_audios[0].is_none());
    Ok(())
}

#[tokio::test]
async fn changing_asr_language_invalidates_an_automatic_transcript() -> Result<(), Box<dyn Error>> {
    let state = prepared_voice(None)?;
    let request = parse(&state, json!({"asr_language": "hi"})).await?;
    assert_eq!(request.asr_language.as_deref(), Some("hi"));
    assert!(request.voice_clone_prompts[0].is_none());
    assert!(request.ref_audios[0].is_some());
    let cached = parse(&state, json!({"asr_language": " "})).await?;
    assert!(cached.voice_clone_prompts[0].is_some());
    Ok(())
}

#[tokio::test]
async fn asr_hints_keep_the_cache_for_explicit_transcripts() -> Result<(), Box<dyn Error>> {
    let state = prepared_voice(Some("Original."))?;
    let request = parse(&state, json!({"asr_language": "hi", "asr_model": "other"})).await?;
    assert!(request.voice_clone_prompts[0].is_some());
    assert!(request.ref_audios[0].is_none());
    Ok(())
}

#[tokio::test]
async fn changing_asr_model_invalidates_an_automatic_transcript() -> Result<(), Box<dyn Error>> {
    let state = prepared_voice(None)?;
    let request = parse(&state, json!({"asr_model": "another-model"})).await?;
    assert_eq!(request.asr_model.as_deref(), Some("another-model"));
    assert!(request.voice_clone_prompts[0].is_none());
    assert!(request.ref_audios[0].is_some());
    assert!(request.ref_texts[0].is_none());
    Ok(())
}
