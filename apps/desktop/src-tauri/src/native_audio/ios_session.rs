use objc2::MainThreadMarker;
use objc2_avf_audio::{
    AVAudioSession, AVAudioSessionCategoryOptions, AVAudioSessionCategoryPlayback,
    AVAudioSessionModeDefault,
};
use objc2_ui_kit::{UIApplication, UIApplicationState};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::mpsc;
use tauri::AppHandle;

pub(super) async fn application_is_active(app: &AppHandle) -> Result<bool, String> {
    let (sender, receiver) = mpsc::channel();
    app.run_on_main_thread(move || {
        let active = MainThreadMarker::new()
            .map(|marker| {
                UIApplication::sharedApplication(marker).applicationState()
                    == UIApplicationState::Active
            })
            .unwrap_or(false);
        let _ = sender.send(active);
    })
    .map_err(|_| "Native audio app state is unavailable.".to_string())?;
    tauri::async_runtime::spawn_blocking(move || receiver.recv())
        .await
        .map_err(|_| "Native audio app state is unavailable.".to_string())?
        .map_err(|_| "Native audio app state is unavailable.".to_string())
}

/// Guards currently holding the process-wide iOS audio session open. `Drop` only
/// deactivates the last one: the session is shared by the whole process, so
/// releasing it when a single playback stream ends also unloads every other
/// consumer, including webview playback that never created a guard of its own.
static ACTIVE_SESSION_COUNT: AtomicU32 = AtomicU32::new(0);

fn configure_and_activate() -> Result<(), String> {
    let session = unsafe { AVAudioSession::sharedInstance() };
    let category = unsafe { AVAudioSessionCategoryPlayback }
        .ok_or_else(|| "Native playback audio session is unavailable.".to_string())?;
    let mode = unsafe { AVAudioSessionModeDefault }
        .ok_or_else(|| "Native playback audio session is unavailable.".to_string())?;
    unsafe {
        session.setCategory_mode_options_error(
            category,
            mode,
            AVAudioSessionCategoryOptions::empty(),
        )
    }
    .map_err(|_| "Native playback audio session could not be configured.".to_string())?;
    unsafe { session.setActive_error(true) }
        .map_err(|_| "Native playback audio session could not be activated.".to_string())
}

pub(crate) struct PlaybackAudioSession;

impl PlaybackAudioSession {
    pub(crate) fn activate() -> Result<Self, String> {
        configure_and_activate()?;
        ACTIVE_SESSION_COUNT.fetch_add(1, Ordering::SeqCst);
        Ok(Self)
    }
}

impl Drop for PlaybackAudioSession {
    fn drop(&mut self) {
        if ACTIVE_SESSION_COUNT.fetch_sub(1, Ordering::SeqCst) > 1 {
            return;
        }
        let session = unsafe { AVAudioSession::sharedInstance() };
        let _ = unsafe { session.setActive_error(false) };
    }
}

/// Held for the entire app run so the playback category outlives any individual
/// playback session. Web Audio playback in the webview never creates a
/// `PlaybackAudioSession`, so without this it inherits the default ambient
/// category: audio routes to the earpiece and is silenced by the ring/silent
/// switch instead of behaving like played media.
pub(crate) struct PersistentPlaybackAudioSession {
    activation: Result<PlaybackAudioSession, String>,
}

impl PersistentPlaybackAudioSession {
    pub(crate) fn activate() -> Self {
        Self {
            activation: PlaybackAudioSession::activate(),
        }
    }

    pub(crate) fn error(&self) -> Option<&str> {
        match &self.activation {
            Ok(_) => None,
            Err(error) => Some(error.as_str()),
        }
    }
}

/// Re-assert the playback category without taking another guard. iOS tears the
/// session down when the app is suspended; the webview play path calls this so a
/// resumed app can play again without a relaunch. Count is untouched because the
/// persistent guard already keeps the session open.
pub(crate) fn rearm_playback_audio_session() -> Result<(), String> {
    configure_and_activate()
}

