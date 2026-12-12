#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]
mod desktop;
mod draft_store;
mod support;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Mutex};
use std::time::Duration;
use tauri::{webview::PageLoadEvent, Manager};

#[derive(Default)]
struct UnsavedTakeWarning(Option<String>);

fn validate_unsaved_take_warning(label: &str, message: Option<&str>) -> Result<(), String> {
    if label != "main" || message.is_some_and(|text| validate_draft_confirmation("main", text).is_err()) {
        return Err("Unsaved take warning is unavailable".into());
    }
    Ok(())
}

#[tauri::command]
fn set_unsaved_take(
    window: tauri::WebviewWindow,
    state: tauri::State<'_, Mutex<UnsavedTakeWarning>>,
    message: Option<String>,
) -> Result<(), String> {
    validate_unsaved_take_warning(window.label(), message.as_deref())?;
    state.lock().map_err(|_| "Unsaved take warning is unavailable".to_string())?.0 = message;
    Ok(())
}

fn confirm_unsaved_take(message: &str) -> bool {
    matches!(
        rfd::MessageDialog::new()
            .set_title("Vostavo")
            .set_description(message)
            .set_buttons(rfd::MessageButtons::OkCancel)
            .show(),
        rfd::MessageDialogResult::Ok
    )
}

fn validate_draft_confirmation(label: &str, message: &str) -> Result<(), String> {
    if label != "main"
        || message.is_empty()
        || message.len() > 16_384
        || message.chars().any(|character| {
            character == '\0' || (character.is_control() && character != '\n' && character != '\t')
        })
    {
        return Err("Draft confirmation is unavailable".into());
    }
    Ok(())
}

#[tauri::command]
async fn confirm_draft_action(
    window: tauri::WebviewWindow,
    message: String,
) -> Result<bool, String> {
    validate_draft_confirmation(window.label(), &message)?;
    Ok(matches!(
        rfd::AsyncMessageDialog::new()
            .set_title("Vostavo")
            .set_description(message)
            .set_buttons(rfd::MessageButtons::OkCancel)
            .set_parent(&window)
            .show()
            .await,
        rfd::MessageDialogResult::Ok
    ))
}

fn log_startup_issue(message: &str) {
    use std::io::Write;
    let logs = desktop::data_root().join("logs");
    let _ = std::fs::create_dir_all(&logs);
    if let Ok(mut log) = std::fs::OpenOptions::new().create(true).append(true).open(logs.join("desktop-startup.log")) {
        let _ = writeln!(log, "{message}");
    }
}

fn page_loaded(receiver: &mpsc::Receiver<()>, timeout: Duration) -> bool {
    receiver.recv_timeout(timeout).is_ok()
}

#[derive(Default)]
struct MainWindowRevealable(AtomicBool);

impl MainWindowRevealable {
    fn mark(&self) { self.0.store(true, Ordering::Release); }
    fn is_ready(&self) -> bool { self.0.load(Ordering::Acquire) }
}

const DRAFT_BRIDGE_JS: &str = r#"({
    list: () => window.__TAURI_INTERNALS__.invoke("draft_list"),
    recoveryIds: () => window.__TAURI_INTERNALS__.invoke("draft_recovery_ids"),
    saveSetup: (setup, draftId, expectedRevision) => window.__TAURI_INTERNALS__.invoke("draft_save_setup", { setup, draftId, expectedRevision }),
    replaceSetup: (setup, draftId, expectedRevision) => window.__TAURI_INTERNALS__.invoke("draft_replace_setup", { setup, draftId, expectedRevision }),
    detachRetry: (draftId, expectedRevision, parentId) => window.__TAURI_INTERNALS__.invoke("draft_detach_retry", { draftId, expectedRevision, parentId }),
    importLegacyBrief: (setup, createdAt) => window.__TAURI_INTERNALS__.invoke("draft_import_legacy_brief", { setup, createdAt }),
    beginTake: (draftId, expectedRevision, take) => window.__TAURI_INTERNALS__.invoke("draft_begin_take", { draftId, expectedRevision, take }),
    writeTakeChunk: (transferId, bytes) => {
      if (!Array.isArray(bytes) || bytes.length === 0 || bytes.length > 262144) return Promise.reject(new Error("Take chunk exceeds limit"));
      return window.__TAURI_INTERNALS__.invoke("draft_write_take_chunk", Uint8Array.from(bytes), { headers: { "X-Vostavo-Transfer-Id": transferId } });
    },
    abortTake: (transferId) => window.__TAURI_INTERNALS__.invoke("draft_abort_take", { transferId }),
    abortTakeForDraft: (draftId) => window.__TAURI_INTERNALS__.invoke("draft_abort_take_for_draft", { draftId }),
    finishTake: (transferId) => window.__TAURI_INTERNALS__.invoke("draft_finish_take", { transferId }),
    loadTakeChunk: (draftId, mediaId, index) => window.__TAURI_INTERNALS__.invoke("draft_load_take_chunk", { draftId, mediaId, index }),
    markSubmission: (draftId, expectedRevision, status, submission) => window.__TAURI_INTERNALS__.invoke("draft_mark_submission", { draftId, expectedRevision, status, submission }),
    discard: (draftId) => window.__TAURI_INTERNALS__.invoke("draft_discard", { draftId }),
    expire: () => window.__TAURI_INTERNALS__.invoke("draft_expire")
})"#;

fn bridge(runtime: &desktop::Runtime) -> String {
    format!("window.__VOSTAVO_DESKTOP__ = Object.freeze(Object.assign({{}}, {}, {{ confirmDraft: (message) => window.__TAURI_INTERNALS__.invoke(\"confirm_draft_action\", {{ message }}), setUnsavedTake: (message) => window.__TAURI_INTERNALS__.invoke(\"set_unsaved_take\", {{ message }}), saveLearnerBackup: (backupId) => window.__TAURI_INTERNALS__.invoke(\"save_learner_backup\", {{ backupId }}), draftSupportEmail: (bundleId, recipient) => window.__TAURI_INTERNALS__.invoke(\"draft_support_email\", {{ bundleId, recipient }}), saveSupportBundle: (bundleId) => window.__TAURI_INTERNALS__.invoke(\"save_support_bundle\", {{ bundleId }}), draftStore: Object.freeze({}) }}));", serde_json::json!({
        "apiBaseUrl": runtime.api_base_url, "sessionToken": runtime.session_token,
        "mediaToken": runtime.media_token,
        "deploymentMode": "local", "launchMode": runtime.launch_mode,
        "packagingSafe": true, "authMode": "guest"
    }), DRAFT_BRIDGE_JS)
}

fn main() {
    #[cfg(feature = "internal-dmg-acceptance")]
    if let Some(phase) = std::env::args().find_map(|arg| arg.strip_prefix("--internal-draft-delivery=").map(str::to_owned)) {
        match draft_store::internal_delivery_check(&phase) {
            Ok(result) => { println!("{result}"); return; }
            Err(error) => { eprintln!("{error}"); std::process::exit(1); }
        }
    }
    let previous_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |information| {
        log_startup_issue(&format!("Desktop startup failure: {information}"));
        previous_hook(information);
    }));
    let mut context = tauri::generate_context!();
    // macOS reads the Dock/application icon from Contents/Resources/Vostavo.icns.
    // The source PNG is 16-bit, which Tauri's window-icon decoder misinterprets
    // as twice as many RGBA pixels. Do not install that Windows-style icon.
    #[cfg(target_os = "macos")]
    context.set_default_window_icon(None);
    let builder = tauri::Builder::default();
    // Reject a second process before it creates a loading window. The backend
    // flock remains a separate guard against concurrent access to user data.
    #[cfg(target_os = "macos")]
    let builder = builder.plugin(tauri_plugin_single_instance::init(|app, _args, _cwd| {
        // A loaded main window may be hidden by Cmd-H. The startup path marks it
        // revealable only after page load or the existing bounded timeout.
        let ready_main = app.state::<MainWindowRevealable>().is_ready()
            .then(|| app.get_webview_window("main")).flatten();
        if let Some(window) = ready_main.or_else(|| app.get_webview_window("loading")) {
            let _ = window.unminimize();
            let _ = window.show();
            let _ = window.set_focus();
        }
    }));
    let app = builder
        .invoke_handler(tauri::generate_handler![confirm_draft_action, set_unsaved_take, support::save_support_bundle, support::save_learner_backup, support::draft_support_email,
            draft_store::draft_list, draft_store::draft_recovery_ids, draft_store::draft_save_setup, draft_store::draft_replace_setup, draft_store::draft_detach_retry, draft_store::draft_import_legacy_brief, draft_store::draft_begin_take,
            draft_store::draft_write_take_chunk, draft_store::draft_abort_take, draft_store::draft_abort_take_for_draft, draft_store::draft_finish_take, draft_store::draft_load_take_chunk,
            draft_store::draft_mark_submission, draft_store::draft_discard, draft_store::draft_expire])
        .manage(Mutex::new(None::<desktop::BackendOwner>))
        .manage(Mutex::new(UnsavedTakeWarning::default()))
        .manage(MainWindowRevealable::default())
        .manage(draft_store::unopened_store())
        .setup(|app| {
            let (loading_loaded, loading_signal) = mpsc::channel();
            tauri::WebviewWindowBuilder::new(app, "loading", tauri::WebviewUrl::App("loading.html".into()))
                .title("Vostavo").inner_size(560.0, 300.0).resizable(false).visible(false)
                .on_page_load(move |window, payload| {
                    if payload.event() == PageLoadEvent::Finished && window.show().is_ok() {
                        let _ = loading_loaded.send(());
                    }
                }).build()?;
            let loading_handle = app.handle().clone();
            std::thread::spawn(move || {
                if !page_loaded(&loading_signal, Duration::from_secs(3)) {
                    log_startup_issue("Loading page did not finish in 3 seconds; revealing the loading window");
                    if let Some(window) = loading_handle.get_webview_window("loading") { let _ = window.show(); }
                }
            });
            let handle = app.handle().clone();
            let config = app.config().app.windows.iter().find(|window| window.label == "main").cloned().ok_or("Main window configuration is missing")?;
            std::thread::spawn(move || {
                match desktop::BackendOwner::launch() {
                    Ok((owner, runtime)) => {
                        *handle.state::<Mutex<Option<desktop::BackendOwner>>>().lock().unwrap() = Some(owner);
                        draft_store::initialize_store(&handle.state::<draft_store::DraftState>());
                        if let Err(error) = support::cleanup_draft_attachments(&desktop::data_root()) {
                            eprintln!("Support attachment cleanup: {error}");
                        }
                        let (main_loaded, main_signal) = mpsc::channel();
                        let result = tauri::WebviewWindowBuilder::from_config(&handle, &config)
                            .and_then(|builder| builder.on_navigation(|url| {
                                matches!((url.scheme(), url.host_str()), ("tauri", Some("localhost")) | ("http", Some("tauri.localhost")) | ("https", Some("tauri.localhost")))
                                    || cfg!(debug_assertions) && url.host_str() == Some("127.0.0.1") && url.port() == Some(4173)
                            }).visible(false).on_page_load(move |window, payload| {
                                if payload.event() == PageLoadEvent::Finished {
                                    window.app_handle().state::<MainWindowRevealable>().mark();
                                    if window.show().is_ok() {
                                        let _ = main_loaded.send(());
                                        if let Some(loading) = window.app_handle().get_webview_window("loading") { let _ = loading.close(); }
                                    }
                                }
                            }).initialization_script(&bridge(&runtime)).build());
                        match result {
                            Ok(_) => {
                                let fallback_handle = handle.clone();
                                std::thread::spawn(move || {
                                    if !page_loaded(&main_signal, Duration::from_secs(8)) {
                                        log_startup_issue("Main page did not finish in 8 seconds; revealing the main window");
                                        if let Some(main) = fallback_handle.get_webview_window("main") {
                                            fallback_handle.state::<MainWindowRevealable>().mark();
                                            if main.show().is_ok() {
                                                if let Some(loading) = fallback_handle.get_webview_window("loading") { let _ = loading.close(); }
                                            } else {
                                                log_startup_issue("Main window could not be revealed after the page-load timeout");
                                            }
                                        }
                                    }
                                });
                            }
                            Err(error) => startup_failure(&handle, &error.to_string()),
                        }
                    }
                    Err(error) => startup_failure(&handle, &error),
                }
            });
            Ok(())
        })
        .build(context)
        .expect("Could not create the Vostavo application");
    app.run(|handle, event| match event {
        tauri::RunEvent::WindowEvent { label, event: tauri::WindowEvent::CloseRequested { api, .. }, .. } if label == "main" => {
            let warning = handle.state::<Mutex<UnsavedTakeWarning>>().lock().ok().and_then(|state| state.0.clone());
            if let Some(message) = warning {
                if confirm_unsaved_take(&message) {
                    if let Ok(mut state) = handle.state::<Mutex<UnsavedTakeWarning>>().lock() { state.0 = None; }
                } else { api.prevent_close(); }
            }
        }
        tauri::RunEvent::ExitRequested { code: None, api, .. } => {
            let warning = handle.state::<Mutex<UnsavedTakeWarning>>().lock().ok().and_then(|state| state.0.clone());
            if let Some(message) = warning {
                if confirm_unsaved_take(&message) {
                    if let Ok(mut state) = handle.state::<Mutex<UnsavedTakeWarning>>().lock() { state.0 = None; }
                } else { api.prevent_exit(); }
            }
        }
        tauri::RunEvent::Exit => { handle.state::<Mutex<Option<desktop::BackendOwner>>>().lock().unwrap().take(); }
        _ => {}
    });
}

fn startup_failure(handle: &tauri::AppHandle, error: &str) {
    let message = format!("{error}\n\nStartup log: {}", desktop::data_root().join("logs/desktop-startup.log").display());
    rfd::MessageDialog::new().set_title("Vostavo").set_description(&message).set_level(rfd::MessageLevel::Error).show();
    handle.exit(1);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn draft_confirmation_is_bounded_and_main_window_only() {
        assert!(validate_draft_confirmation("main", "Replace saved take?").is_ok());
        assert!(validate_draft_confirmation("loading", "Replace saved take?").is_err());
        assert!(validate_draft_confirmation("main", "").is_err());
        assert!(validate_draft_confirmation("main", &"a".repeat(16_385)).is_err());
        assert!(validate_draft_confirmation("main", "Unexpected\0byte").is_err());
        assert!(validate_draft_confirmation("main", "Two\nlines").is_ok());
    }

    #[test]
    fn unsaved_take_close_warning_is_main_window_only_and_bounded() {
        assert!(validate_unsaved_take_warning("main", Some("Close and lose this take?")).is_ok());
        assert!(validate_unsaved_take_warning("main", None).is_ok());
        assert!(validate_unsaved_take_warning("loading", Some("Close?")).is_err());
        assert!(validate_unsaved_take_warning("main", Some("")).is_err());
        assert!(validate_unsaved_take_warning("main", Some("bad\0message")).is_err());
    }

    #[test]
    fn page_load_signal_prevents_the_fallback() {
        let (sender, receiver) = mpsc::channel();
        sender.send(()).unwrap();
        assert!(page_loaded(&receiver, Duration::ZERO));
    }

    #[test]
    fn missing_or_disconnected_signal_uses_the_bounded_fallback() {
        let (sender, receiver) = mpsc::channel();
        assert!(!page_loaded(&receiver, Duration::ZERO));
        drop(sender);
        assert!(!page_loaded(&receiver, Duration::ZERO));
    }

    #[test]
    fn hidden_main_is_revealable_only_after_page_load_or_timeout() {
        let state = MainWindowRevealable::default();
        assert!(!state.is_ready());
        state.mark();
        assert!(state.is_ready());
    }
}
