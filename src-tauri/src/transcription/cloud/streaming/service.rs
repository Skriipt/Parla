// Service orchestrant une session streaming : spawn la task provider,
// retourne un handle utilisable par le recorder et le pipeline.

use anyhow::{anyhow, Result};
use std::sync::Arc;
use tauri::{AppHandle, Emitter};
use tokio::sync::{mpsc, oneshot};
use tracing::warn;

use super::registry::StreamingRegistry;
use super::session::{StreamingChannels, StreamingConfig, StreamingEvent, StreamingHandle};

pub fn start_streaming(
    app: AppHandle,
    registry: Arc<StreamingRegistry>,
    provider_id: String,
    api_key: String,
    config: StreamingConfig,
) -> Result<StreamingHandle> {
    let provider = registry
        .find(&provider_id)
        .ok_or_else(|| anyhow!("provider streaming inconnu: {provider_id}"))?;

    let on_event = Box::new(move |e: StreamingEvent| {
        let _ = app.emit("streaming:event", e);
    });
    Ok(spawn_session(async move |channels| {
        provider.run(api_key, config, channels, on_event).await
    }))
}

fn spawn_session<F>(run: impl FnOnce(StreamingChannels) -> F) -> StreamingHandle
where
    F: std::future::Future<Output = Result<String>> + Send + 'static,
{
    let (audio_tx, audio_rx) = mpsc::unbounded_channel::<Vec<i16>>();
    let (finalize_tx, finalize_rx) = oneshot::channel::<()>();
    let (mut done_tx, done_rx) = oneshot::channel::<Result<String>>();

    let session = run(StreamingChannels {
        audio_rx,
        finalize_rx,
    });

    // Called from the hotkey dispatch thread as well as Tauri's UI.
    // Only the provider needs a runtime, not the creation of the handle.
    tauri::async_runtime::spawn(async move {
        // A cancelled recording or a failed microphone start drops the
        // handle. Stop even if the provider is still in its handshake.
        let result = tokio::select! {
            biased;
            _ = done_tx.closed() => return,
            result = session => result,
        };
        if let Err(ref e) = result {
            warn!("Streaming session a echoue: {e}");
        }
        let _ = done_tx.send(result);
    });

    StreamingHandle::new(audio_tx, finalize_tx, done_rx)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[tokio::test]
    async fn cancellation_drops_a_pending_handshake_and_the_next_session_can_finalize() {
        let (ready, started) = oneshot::channel();
        let pending = spawn_session(|channels| async move {
            ready.send(()).unwrap();
            std::future::pending::<()>().await;
            drop(channels);
            unreachable!()
        });
        let sender = pending.audio_sender();
        started.await.unwrap();
        drop(pending);
        tokio::time::timeout(Duration::from_secs(2), sender.closed())
            .await
            .unwrap();

        let next = spawn_session(|mut channels| async move {
            assert_eq!(channels.audio_rx.recv().await, Some(vec![1, 2]));
            channels.finalize_rx.await?;
            Ok("test".to_string())
        });
        next.audio_sender().send(vec![1, 2]).unwrap();
        assert_eq!(next.finalize().await.unwrap(), "test");
    }
}
