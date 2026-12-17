// State Tauri pour le streaming cloud.

use std::sync::Arc;

use crate::transcription::cloud::streaming::StreamingRegistry;

pub struct StreamingRegistryState(pub Arc<StreamingRegistry>);

impl Default for StreamingRegistryState {
    fn default() -> Self {
        Self(Arc::new(StreamingRegistry::default()))
    }
}
