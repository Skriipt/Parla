// Module db - SQLite (rusqlite bundled).
//
// Reference VoiceInk : utilise SwiftData pour Transcription, WordReplacement, etc.
// Ici on utilise SQLite pour la portabilite. Schema identique sur le fond.

pub mod schema;
pub mod transcription;
pub mod word_replacement;

use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Context, Result};
use parking_lot::Mutex;
use rusqlite::Connection;
use tauri::{AppHandle, Manager};

pub struct Database(pub Arc<Mutex<Connection>>);

impl Database {
    pub fn open(app: &AppHandle) -> Result<Self> {
        let path = db_path(app)?;
        let conn = Connection::open(&path).with_context(|| format!("ouverture DB {}", path.display()))?;
        schema::init(&conn)?;
        // Before the recorder starts, pending entries can only be from an
        // interrupted run. Make them eligible for normal retention again.
        if let Err(e) = transcription::recover_interrupted(&conn) {
            tracing::warn!("history recovery failed: {e}");
        }
        Ok(Self(Arc::new(Mutex::new(conn))))
    }
}

fn db_path(app: &AppHandle) -> Result<PathBuf> {
    let base = app
        .path()
        .app_local_data_dir()
        .map_err(|e| anyhow::anyhow!("app_local_data_dir: {e}"))?;
    std::fs::create_dir_all(&base).ok();
    Ok(base.join("parla.db"))
}
