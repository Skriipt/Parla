// Commandes Tauri exposees au frontend pour la capture audio.
//
// Reference VoiceInk : VoiceInk/Recorder.swift + VoiceInk/VoiceInkEngine.swift
// - VoiceInk nomme le WAV uuid.uuidString dans ~/Library/.../Recordings/
// - Nous utilisons AppLocalData/Recordings/{uuid}.wav

use std::path::PathBuf;
use std::sync::Arc;

use parking_lot::Mutex;
use serde::Serialize;
use tauri::{AppHandle, Emitter, Manager, State};
use tracing::{info, warn};
use uuid::Uuid;

use crate::audio::feedback::{self, Cue};
use crate::audio::{
    list_input_devices, recorder::ChunkCallback, AudioDeviceInfo, AudioMeter, AudioRecorder,
    RecorderConfig, RecorderHandle,
};
use crate::paste::{self, PasteTarget};
use crate::transcription::{cloud::streaming::StreamingHandle, engine, pipeline};

/// The panel can also make a WAV without starting a dictation session.
pub enum CaptureMode {
    Manual,
    Dictation(Option<StreamingHandle>),
}

impl CaptureMode {
    fn should_transcribe(&self, requested: Option<bool>) -> bool {
        requested.unwrap_or(matches!(self, Self::Dictation(_)))
    }
}

struct ActiveRecording {
    recorder: RecorderHandle,
    mode: CaptureMode,
    session: RecordingSession,
}

/// Keep exclusive ownership of the overlay and Power Mode until delivery
/// and cleanup finish. Never block the UI waiting for another recording.
pub struct RecordingSession {
    _guard: tokio::sync::OwnedMutexGuard<()>,
    pub target: PasteTarget,
}

/// Publish the recorder and its optional stream together. A stop or cancel
/// takes both, even if it comes from a different UI than the start.
#[derive(Default)]
pub struct RecorderState {
    active: Mutex<Option<ActiveRecording>>,
    session: Arc<tokio::sync::Mutex<()>>,
}

impl RecorderState {
    pub fn reserve(&self, target: PasteTarget) -> Option<RecordingSession> {
        Some(RecordingSession {
            _guard: self.session.clone().try_lock_owned().ok()?,
            target,
        })
    }

    pub fn is_recording(&self) -> bool {
        self.active.lock().is_some()
    }
}

#[derive(Debug, Serialize, Clone)]
pub struct RecordingStarted {
    pub recording_id: String,
    pub wav_path: String,
}

#[derive(Debug, Serialize, Clone)]
pub struct RecordingStopped {
    pub wav_path: String,
}

#[tauri::command]
pub fn list_audio_devices() -> Vec<AudioDeviceInfo> {
    list_input_devices()
}

#[tauri::command]
pub fn start_recording(
    app: AppHandle,
    state: State<'_, RecorderState>,
    device_name: Option<String>,
) -> Result<RecordingStarted, String> {
    let session = state
        .reserve(paste::remember_foreground())
        .ok_or("PARLA_ERR:recordingInProgress")?;
    start_recording_core(&app, &state, device_name, CaptureMode::Manual, session)
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub fn stop_recording(
    app: AppHandle,
    state: State<'_, RecorderState>,
    #[allow(non_snake_case)] runPipeline: Option<bool>,
) -> Result<RecordingStopped, String> {
    stop_recording_core(&app, &state, runPipeline).map_err(|e| e.to_string())
}

#[tauri::command]
pub fn cancel_recording(app: AppHandle, state: State<'_, RecorderState>) -> Result<(), String> {
    cancel_recording_core(&app, &state).map_err(|e| e.to_string())
}

#[tauri::command]
pub fn get_audio_meter(state: State<'_, RecorderState>) -> AudioMeter {
    state
        .active
        .lock()
        .as_ref()
        .map(|active| active.recorder.current_meter())
        .unwrap_or_default()
}

#[tauri::command]
pub fn is_recording(state: State<'_, RecorderState>) -> bool {
    state.is_recording()
}

/// Bouton d'enregistrement de la bulle (VoiceInk RecorderRecordButton) :
/// meme cycle complet que le raccourci et le menu tray.
#[tauri::command]
pub fn toggle_recording_from_ui(app: AppHandle) {
    crate::transcription::engine::toggle_from_ui(&app);
}

// ============================================================================
// Helpers reutilisables (hotkey manager, etc.)
// ============================================================================

pub fn start_recording_core(
    app: &AppHandle,
    state: &RecorderState,
    device_name: Option<String>,
    mode: CaptureMode,
    session: RecordingSession,
) -> anyhow::Result<RecordingStarted> {
    // Start cue, played before the microphone capture begins so it never
    // leaks into the recording (VoiceInk SoundManager.playStartSound). On the
    // hotkey path the system mute is deferred ~250ms (audio/mute.rs) so the
    // speakers are still audible here. Fire-and-forget, no-op if disabled.
    feedback::play(app, Cue::Start);

    let dir = recordings_dir(app)?;
    let id = Uuid::new_v4().to_string();
    let wav_path = dir.join(format!("{id}.wav"));

    // Sans peripherique explicite (hotkey, tray), on utilise le micro
    // choisi dans les reglages / le menu tray, sinon le defaut systeme.
    // Reference VoiceInk AudioDeviceManager (systemDefault / custom).
    let device_name = device_name.or_else(|| crate::audio::device::selected_input_device(app));
    let config = RecorderConfig {
        device_name,
        output_path: wav_path.clone(),
    };

    let on_chunk: Option<ChunkCallback> = match &mode {
        CaptureMode::Dictation(Some(stream)) => {
            let tx = stream.audio_sender();
            Some(Arc::new(move |chunk| {
                let _ = tx.send(chunk);
            }))
        }
        _ => None,
    };
    let recorder = AudioRecorder::start(config, on_chunk)?;
    if matches!(mode, CaptureMode::Dictation(_)) {
        engine::arm_recording(app);
    }
    *state.active.lock() = Some(ActiveRecording {
        recorder,
        mode,
        session,
    });

    info!(recording_id = %id, path = %wav_path.display(), "Enregistrement demarre");

    let started = RecordingStarted {
        recording_id: id,
        wav_path: wav_path.to_string_lossy().into_owned(),
    };
    let _ = app.emit("recording:started", started.clone());
    Ok(started)
}

pub fn stop_recording_core(
    app: &AppHandle,
    state: &RecorderState,
    run_pipeline: Option<bool>,
) -> anyhow::Result<RecordingStopped> {
    let (path, mode, session) = finish_capture(app, state)?
        .ok_or_else(|| anyhow::anyhow!("aucun enregistrement en cours"))?;
    info!(path = %path.display(), "Enregistrement termine");
    // The stop cue is NOT played here. Like VoiceInk (playStopSound at the
    // paste site), it fires at the end of the pipeline once the text is
    // inserted at the cursor - see transcription/pipeline.rs finalize_text.
    // That also avoids the system-mute resumption-delay clipping the cue.
    let stopped = RecordingStopped {
        wav_path: path.to_string_lossy().into_owned(),
    };
    let _ = app.emit("recording:stopped", stopped.clone());
    if mode.should_transcribe(run_pipeline) {
        let stream = match mode {
            CaptureMode::Manual => None,
            CaptureMode::Dictation(stream) => stream,
        };
        pipeline::run_after_recording(app.clone(), path, stream, session);
    } else if matches!(mode, CaptureMode::Dictation(_)) {
        engine::dismiss(app);
    }
    Ok(stopped)
}

fn finish_capture(
    app: &AppHandle,
    state: &RecorderState,
) -> anyhow::Result<Option<(PathBuf, CaptureMode, RecordingSession)>> {
    let Some(active) = state.active.lock().take() else {
        return Ok(None);
    };
    let dictation = matches!(active.mode, CaptureMode::Dictation(_));
    if dictation {
        engine::disarm_recording(app);
    }
    let path = active.recorder.stop().inspect_err(|_| {
        let _ = app.emit("recording:cancelled", ());
        if dictation {
            engine::dismiss(app);
        }
    })?;
    Ok(Some((path, active.mode, active.session)))
}

pub fn cancel_recording_core(app: &AppHandle, state: &RecorderState) -> anyhow::Result<()> {
    let Some((path, mode, _session)) = finish_capture(app, state)? else {
        return Ok(());
    };
    if matches!(mode, CaptureMode::Dictation(_)) {
        engine::dismiss(app);
    }
    if let Err(e) = std::fs::remove_file(&path) {
        warn!(
            "Impossible de supprimer l'enregistrement annule {}: {e}",
            path.display()
        );
    }
    info!(path = %path.display(), "Enregistrement annule");
    // Cancel / ESC cue (VoiceInk SoundManager.playEscSound). Only when there
    // was an active recording to cancel (early return above otherwise).
    feedback::play(app, Cue::Cancel);
    let _ = app.emit("recording:cancelled", ());
    Ok(())
}

pub fn recordings_dir(app: &AppHandle) -> anyhow::Result<PathBuf> {
    let base = app
        .path()
        .app_local_data_dir()
        .map_err(|e| anyhow::anyhow!("app_local_data_dir: {e}"))?;
    let dir = base.join("Recordings");
    std::fs::create_dir_all(&dir)?;
    Ok(dir)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn panel_stop_defaults_to_the_original_capture_mode() {
        assert!(!CaptureMode::Manual.should_transcribe(None));
        assert!(CaptureMode::Dictation(None).should_transcribe(None));
        assert!(!CaptureMode::Dictation(None).should_transcribe(Some(false)));
        assert!(CaptureMode::Manual.should_transcribe(Some(true)));
    }

    #[test]
    fn session_stays_reserved_during_processing_and_releases_on_drop() {
        let state = RecorderState::default();
        let session = state.reserve(PasteTarget::default()).unwrap();
        let processing = pipeline::Delivery::Paste(session);
        assert!(!state.is_recording());
        assert!(state.reserve(PasteTarget::default()).is_none());
        drop(processing);
        assert!(state.reserve(PasteTarget::default()).is_some());
    }
}
