// Purge time-based des transcriptions (audio uniquement OU ligne complete).
//
// Reference VoiceInk :
// - Services/AudioCleanupManager.swift : supprime le WAV N jours apres.
// - Services/TranscriptionAutoCleanupService.swift : supprime la ligne + WAV
//   N minutes apres (retentionMinutes=0 = ephemere sur completion).
// VoiceInk active au plus un des deux modes : si transcription cleanup est
// on, audio cleanup ne tourne pas.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{anyhow, Result};
use chrono::{DateTime, Utc};
use tauri::{AppHandle, Emitter, Manager};
use tauri_plugin_store::StoreExt;
use tracing::{info, warn};

use crate::db::{transcription as repo, transcription::CleanupMode, Database};

const STORE_FILE: &str = "parla.settings.json";
const KEY_TRANSC_CLEAN: &str = "history_transcription_cleanup_enabled";
const KEY_TRANSC_MINUTES: &str = "history_transcription_retention_minutes";
const KEY_AUDIO_CLEAN: &str = "history_audio_cleanup_enabled";
const KEY_AUDIO_DAYS: &str = "history_audio_retention_days";

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct RetentionSettings {
    pub transcription_cleanup: bool,
    pub transcription_retention_minutes: i64,
    pub audio_cleanup: bool,
    pub audio_retention_days: i64,
}

impl Default for RetentionSettings {
    fn default() -> Self {
        // Aligne avec VoiceInk AppDefaults : tout desactive par defaut,
        // transcription retention = 24h (1440 min), audio retention = 7 jours.
        Self {
            transcription_cleanup: false,
            transcription_retention_minutes: 1440,
            audio_cleanup: false,
            audio_retention_days: 7,
        }
    }
}

pub fn load(app: &AppHandle) -> RetentionSettings {
    let Some(store) = app.store(STORE_FILE).ok() else {
        return RetentionSettings::default();
    };
    RetentionSettings {
        transcription_cleanup: store
            .get(KEY_TRANSC_CLEAN)
            .and_then(|v| v.as_bool())
            .unwrap_or(false),
        transcription_retention_minutes: store
            .get(KEY_TRANSC_MINUTES)
            .and_then(|v| v.as_i64())
            .unwrap_or(1440),
        audio_cleanup: store
            .get(KEY_AUDIO_CLEAN)
            .and_then(|v| v.as_bool())
            .unwrap_or(false),
        audio_retention_days: store
            .get(KEY_AUDIO_DAYS)
            .and_then(|v| v.as_i64())
            .unwrap_or(7),
    }
}

pub fn save(app: &AppHandle, s: &RetentionSettings) -> Result<()> {
    // Validate before writing any setting. Zero is an explicit immediate purge.
    cleanup_plan(s)?;
    let store = app.store(STORE_FILE).map_err(|e| anyhow!("store: {e}"))?;
    store.set(
        KEY_TRANSC_CLEAN,
        serde_json::Value::Bool(s.transcription_cleanup),
    );
    store.set(KEY_TRANSC_MINUTES, s.transcription_retention_minutes);
    store.set(KEY_AUDIO_CLEAN, serde_json::Value::Bool(s.audio_cleanup));
    store.set(KEY_AUDIO_DAYS, s.audio_retention_days);
    store.save().map_err(|e| anyhow!("store save: {e}"))
}

fn recordings_dir(app: &AppHandle) -> Option<PathBuf> {
    let base = app.path().app_local_data_dir().ok()?;
    Some(base.join("Recordings"))
}

// Only Parla's own {uuid}.wav names may be removed, even if a history
// row contains an unexpected path or the directory holds other files.
fn is_recording_name(name: &str) -> bool {
    name.strip_suffix(".wav")
        .is_some_and(|stem| stem.len() == 36 && uuid::Uuid::try_parse(stem).is_ok())
}

pub fn remove_wav(app: &AppHandle, name: &str) {
    if is_recording_name(name) {
        if let Some(dir) = recordings_dir(app) {
            remove_file(&dir.join(name));
        }
    }
}

fn remove_file(path: &Path) {
    if let Err(e) = std::fs::remove_file(path) {
        if e.kind() != std::io::ErrorKind::NotFound {
            warn!("cleanup remove WAV: {e}");
        }
    }
}

fn cleanup_plan(s: &RetentionSettings) -> Result<Option<(CleanupMode, DateTime<Utc>)>> {
    let (mode, age) = if s.transcription_cleanup {
        (
            CleanupMode::Transcriptions,
            chrono::Duration::try_minutes(s.transcription_retention_minutes),
        )
    } else if s.audio_cleanup {
        (
            CleanupMode::AudioOnly,
            chrono::Duration::try_days(s.audio_retention_days),
        )
    } else {
        return Ok(None);
    };
    let cutoff = age
        .filter(|age| *age >= chrono::Duration::zero())
        .and_then(|age| Utc::now().checked_sub_signed(age))
        .ok_or_else(|| anyhow!("Invalid retention period"))?;
    Ok(Some((mode, cutoff)))
}

pub fn run_once(app: &AppHandle) {
    run_cleanup(app, &load(app));
}

/// A pending WAV was protected during the last sweep. Honor zero retention
/// when the job finishes instead of waiting for the next daily pass.
pub fn after_transcription(app: &AppHandle) {
    let settings = load(app);
    let immediate = if settings.transcription_cleanup {
        settings.transcription_retention_minutes == 0
    } else {
        settings.audio_cleanup && settings.audio_retention_days == 0
    };
    if immediate {
        run_cleanup(app, &settings);
    }
}

fn run_cleanup(app: &AppHandle, settings: &RetentionSettings) {
    let Some(db) = app.try_state::<Database>() else {
        return;
    };
    let (mode, cutoff) = match cleanup_plan(settings) {
        Ok(Some(plan)) => plan,
        Ok(None) => return,
        Err(e) => {
            warn!("cleanup skipped: {e}");
            return;
        }
    };
    let result = repo::prune(&db.0.lock(), cutoff, mode);
    match result {
        Ok((changed, wavs)) => {
            for name in wavs {
                remove_wav(app, &name);
            }
            if changed > 0 {
                info!(changed, "history cleanup");
                let _ = app.emit("history:cleaned", serde_json::Value::Null);
            }
        }
        Err(e) => warn!("history cleanup skipped: {e}"),
    }
}

fn sweep_orphans(dir: &Path, conn: &rusqlite::Connection) -> Result<()> {
    // Never interpret a failed or partial query as an empty history.
    let referenced: HashSet<_> = repo::all_audio_file_names(conn)?
        .into_iter()
        .map(|name| name.to_ascii_lowercase())
        .collect();
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let name = entry.file_name().to_string_lossy().to_ascii_lowercase();
        if is_recording_name(&name) && !referenced.contains(&name) && entry.file_type()?.is_file() {
            remove_file(&entry.path());
        }
    }
    Ok(())
}

pub fn spawn_daily_timer(app: AppHandle) {
    // Only sweep during setup, before hotkeys are installed. While running,
    // a WAV may already exist but not have a history row until recording stops.
    if load(&app).transcription_cleanup {
        if let (Some(dir), Some(db)) = (recordings_dir(&app), app.try_state::<Database>()) {
            if dir.is_dir() {
                if let Err(e) = sweep_orphans(&dir, &db.0.lock()) {
                    warn!("orphan cleanup skipped: {e}");
                }
            }
        }
    }
    tauri::async_runtime::spawn(async move {
        loop {
            run_once(&app);
            tokio::time::sleep(Duration::from_secs(24 * 3600)).await;
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn only_explicit_zero_requests_immediate_cleanup() {
        let mut settings = RetentionSettings::default();
        assert!(cleanup_plan(&settings).unwrap().is_none());
        settings.transcription_cleanup = true;
        for minutes in [-1, i64::MAX] {
            settings.transcription_retention_minutes = minutes;
            assert!(cleanup_plan(&settings).is_err());
        }
        settings.transcription_retention_minutes = 0;
        let before = Utc::now();
        let (_, cutoff) = cleanup_plan(&settings).unwrap().unwrap();
        assert!(cutoff >= before && cutoff <= Utc::now());
    }

    #[test]
    fn startup_sweep_requires_complete_history_and_a_parla_filename() {
        let dir = std::env::temp_dir().join(uuid::Uuid::new_v4().to_string());
        fs::create_dir(&dir).unwrap();
        let kept = "01234567-89ab-cdef-0123-456789abcdef.wav";
        let orphan = "22222222-2222-4222-8222-222222222222.wav";
        for name in [kept, orphan, "notes.txt", "other.wav"] {
            fs::write(dir.join(name), []).unwrap();
        }
        assert!(!is_recording_name(&format!("../{kept}")));
        let conn = rusqlite::Connection::open_in_memory().unwrap();
        assert!(sweep_orphans(&dir, &conn).is_err());
        assert!(dir.join(orphan).exists());
        crate::db::schema::init(&conn).unwrap();
        repo::insert_pending(&conn, Some(&kept.to_ascii_uppercase()), None).unwrap();
        sweep_orphans(&dir, &conn).unwrap();
        assert!(!dir.join(orphan).exists());
        for name in [kept, "notes.txt", "other.wav"] {
            fs::remove_file(dir.join(name)).unwrap();
        }
        fs::remove_dir(dir).unwrap();
    }
}
