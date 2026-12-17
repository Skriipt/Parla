// Orchestrateur de cycle enregistrement <-> transcription <-> paste.
//
// Reference VoiceInk : VoiceInk/Transcription/Core/VoiceInkEngine.swift.
// Cette fonction porte la logique metier d'un cycle complet declenche par
// un HotkeyAction (Start/Stop/Cancel/EnterHandsFree). Anciennement dans
// lib.rs::handle_action, extraite ici pour alignement architectural avec
// VoiceInk et pour faciliter les tests d'integration sans le runtime Tauri
// complet.
//
// Responsabilites :
// - Emettre les events "hotkey:action" et "power_mode:active".
// - Preparer le contexte au start : remember_foreground (paste cible),
//   ensure_open de la mini-recorder (UI), begin_session PowerMode,
//   capture ecran + OCR (background).
// - Choisir le chemin streaming cloud vs recording local selon la source.
// - Au stop : lancer le pipeline commun au streaming et au WAV local.
// - Au cancel : purger la session streaming, stop audio, end_session
//   PowerMode, fermer la mini-recorder.

use std::sync::Arc;

use tauri::{AppHandle, Emitter, Manager};
use tracing::warn;

use crate::audio::mute as system_mute;
use crate::commands::hotkey::HotkeyManagerState;
use crate::commands::recording::{
    cancel_recording_core, start_recording_core, stop_recording_core, CaptureMode, RecorderState,
};
use crate::history::last_transcription;
use crate::hotkeys::keyboard_hook::{self, UtilityAction};
use crate::hotkeys::manager::{HotkeyAction, HotkeyManager};
use crate::mini_recorder;
use crate::paste;
use crate::power_mode;
use crate::screen_context;
use crate::transcription::pipeline;

/// Dispatch une action hotkey sur le cycle enregistrement complet.
/// A appeler depuis la boucle dispatch_loop du hotkey manager.
pub fn handle_hotkey_action(app: &AppHandle, manager: &Arc<HotkeyManager>, action: HotkeyAction) {
    let state = app.state::<RecorderState>();
    match action {
        HotkeyAction::StartRecording => {
            start(app, manager, &state);
        }
        HotkeyAction::StopRecording => stop(app, &state),
        HotkeyAction::CancelRecording => {
            let _ = app.emit("hotkey:action", "cancel");
            if let Err(e) = cancel_recording_core(app, &state) {
                warn!("cancel_recording via hotkey: {e}");
            }
        }
        HotkeyAction::EnterHandsFree => {
            let _ = app.emit("hotkey:action", "hands-free");
        }
        HotkeyAction::SelectPowerMode(index) => select_power_mode(app, index),
        HotkeyAction::EscapeHint => escape_hint(app),
        HotkeyAction::Utility(action) => run_utility(app, action),
    }
}

/// Bascule enregistrement depuis une UI (menu tray "Toggle Recorder") :
/// meme cycle complet que le raccourci (mini-recorder, Power Mode, capture
/// ecran, mute), puis la machine a etats est informee qu'une session
/// hands-free a demarre pour que la prochaine pression du raccourci
/// l'arrete. Reference VoiceInk MenuBarView "Toggle Recorder" ->
/// RecorderUIManager.handleToggleRecorderPanelNotification.
pub fn toggle_from_ui(app: &AppHandle) {
    let Some(mgr) = app.try_state::<HotkeyManagerState>() else {
        warn!("toggle_from_ui: hotkey manager absent");
        return;
    };
    let manager = mgr.0.clone();
    let state = app.state::<RecorderState>();
    let recording = state.0.lock().is_some();
    if recording {
        stop(app, &state);
    } else if start(app, &manager, &state) {
        manager.mark_started_externally();
    }
}

/// Premier Echap pendant un enregistrement : affiche une seule fois
/// l'astuce "Appuyez encore sur Echap pour annuler" dans la mini-recorder.
/// Reference VoiceInk RecorderPanelShortcutManager
/// .showEscapeConfirmationHintIfNeeded (cle
/// hasShownEscapeCancelConfirmationHint).
fn escape_hint(app: &AppHandle) {
    use tauri_plugin_store::StoreExt;
    let Ok(store) = app.store("parla.settings.json") else {
        return;
    };
    let shown = store
        .get(ESCAPE_HINT_KEY)
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    if shown {
        return;
    }
    store.set(ESCAPE_HINT_KEY, serde_json::Value::Bool(true));
    let _ = store.save();
    let _ = app.emit("recorder:escape-hint", ());
}

/// Cle store de l'astuce Echap (reinitialisee par le bouton "reset" du
/// raccourci d'annulation dans les reglages).
pub const ESCAPE_HINT_KEY: &str = "escape_cancel_hint_shown";

/// Raccourcis utilitaires globaux (VoiceInk RecordingShortcutManager
/// .handleGlobalShortcut).
fn run_utility(app: &AppHandle, action: UtilityAction) {
    let result = match action {
        UtilityAction::CopyLastTranscription => last_transcription::copy_last(app),
        UtilityAction::PasteLastTranscription => last_transcription::paste_last(app, false),
        UtilityAction::PasteLastEnhancement => last_transcription::paste_last(app, true),
        UtilityAction::RetryLastTranscription => last_transcription::retry_last(app),
        UtilityAction::OpenHistory => {
            last_transcription::open_history(app);
            Ok(())
        }
    };
    if let Err(e) = result {
        warn!(?action, error = %e, "utility shortcut failed");
        let _ = app.emit("tray:notice", format!("{action:?} failed: {e}"));
    }
}

/// Applique manuellement le Nieme profil Power Mode active (raccourci
/// Alt+chiffre pendant l'enregistrement) et notifie l'UI.
fn select_power_mode(app: &AppHandle, index: usize) {
    if let Some(session) = power_mode::session::select_by_index(app, index) {
        let _ = app.emit("power_mode:active", &session);
    }
}

/// Demarre un cycle d'enregistrement. Retourne `true` si la capture (ou la
/// session streaming) a effectivement demarre.
fn start(
    app: &AppHandle,
    manager: &Arc<HotkeyManager>,
    state: &tauri::State<RecorderState>,
) -> bool {
    if state.0.lock().is_some() {
        manager.mark_stopped();
        return false;
    }
    let _ = app.emit("hotkey:action", "start");
    // Sauvegarde le HWND de l'app actuellement focus AVANT d'ouvrir
    // la mini-recorder (qui peut voler le focus). On le restaure
    // juste avant Ctrl+V au moment du paste.
    paste::remember_foreground();
    // Ouvre la fenetre mini-recorder EN PREMIER pour que le webview
    // ait le temps de charger pendant l'init du recorder audio. Sans
    // ca, la pill n'apparait qu'au stop (le HTML/JS prend ~500ms a
    // initialiser).
    mini_recorder::ensure_open(app);
    // Power Mode : detection fenetre + URL, snapshot baseline et
    // application de la config matchante. VoiceInk fait ca juste
    // apres recorder.startRecording (VoiceInkEngine.swift:152).
    // On le fait avant, pour que les settings soient en place au
    // moment ou le pipeline choisit la source de transcription.
    if let Some(session) = power_mode::session::begin_session(app) {
        let _ = app.emit("power_mode:active", &session);
    }
    // Prepare the channels synchronously so a queued key release cannot
    // overtake startup. The WebSocket handshake runs in the provider task.
    let stream = pipeline::active_streaming_target(app)
        .map(|(provider, model)| {
            pipeline::start_streaming_session(
                app.clone(),
                provider,
                model,
                pipeline::get_language(app),
            )
        })
        .transpose();
    let started = stream
        .and_then(|stream| start_recording_core(app, state, None, CaptureMode::Dictation(stream)));
    if let Err(e) = started {
        warn!("start_recording via hotkey: {e}");
        manager.mark_stopped();
        dismiss(app);
        let _ = app.emit("tray:notice", e.to_string());
        return false;
    }
    screen_context::service::trigger_capture(app);
    crate::tray::refresh(app);
    true
}

/// Only arm after the recorder is ready. A missing microphone or provider
/// key must never schedule a deferred mute.
pub fn arm_recording(app: &AppHandle) {
    system_mute::engage(app);
    keyboard_hook::set_power_shortcut_count(power_mode::session::enabled_configs(app).len());
    keyboard_hook::set_recording_active(true);
}

pub fn disarm_recording(app: &AppHandle) {
    system_mute::release(app);
    keyboard_hook::set_power_shortcut_count(0);
    keyboard_hook::set_recording_active(false);
    app.state::<HotkeyManagerState>().0.mark_stopped();
}

pub fn dismiss(app: &AppHandle) {
    mini_recorder::close(app);
    power_mode::session::end_session(app);
    let _ = app.emit("power_mode:active", serde_json::Value::Null);
    crate::tray::refresh(app);
}

fn stop(app: &AppHandle, state: &RecorderState) {
    let _ = app.emit("hotkey:action", "stop");
    if let Err(e) = stop_recording_core(app, state, true) {
        warn!("stop_recording via hotkey: {e}");
    }
}
