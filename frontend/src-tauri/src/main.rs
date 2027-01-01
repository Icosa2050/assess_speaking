#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]
mod desktop;
mod draft_store;
#[cfg(target_os = "macos")]
mod native_quit;
#[cfg(target_os = "macos")]
mod native_occlusion;
mod input_volume;
mod support;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Mutex};
use std::time::Duration;
use tauri::{webview::PageLoadEvent, Manager};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum QuitIntent { Window, Exit, Native }

#[derive(Clone, Copy, Debug)]
struct PendingQuit { id: u64, intent: QuitIntent }

#[derive(Default)]
struct QuitGuard {
    warning: Option<String>,
    pending: Option<PendingQuit>,
    next_id: u64,
}

impl QuitGuard {
    fn answer(&mut self, id: u64, accepted: bool) -> Result<QuitIntent, String> {
        let pending = self.pending.ok_or("Quit confirmation is unavailable")?;
        if pending.id != id { return Err("Quit confirmation is unavailable".into()); }
        self.pending = None;
        if accepted { self.warning = None; }
        Ok(pending.intent)
    }
}

fn validate_unsaved_take_warning(label: &str, message: Option<&str>) -> Result<(), String> {
    if label != "main" || message.is_some_and(|text| validate_draft_confirmation("main", text).is_err()) {
        return Err("Unsaved take warning is unavailable".into());
    }
    Ok(())
}

#[tauri::command]
fn set_unsaved_take(
    window: tauri::WebviewWindow,
    state: tauri::State<'_, Mutex<QuitGuard>>,
    message: Option<String>,
) -> Result<(), String> {
    validate_unsaved_take_warning(window.label(), message.as_deref())?;
    state.lock().map_err(|_| "Unsaved take warning is unavailable".to_string())?.warning = message;
    Ok(())
}

#[derive(PartialEq, Eq, Debug)]
enum QuitDecision { NoWarning, Sent, Pending, Unavailable }

fn request_quit_confirmation(handle: &tauri::AppHandle, intent: QuitIntent) -> QuitDecision {
    let guard = handle.state::<Mutex<QuitGuard>>();
    let (id, message) = {
        let Ok(mut state) = guard.lock() else { return QuitDecision::Unavailable; };
        let Some(message) = state.warning.clone() else { return QuitDecision::NoWarning; };
        if state.pending.is_some() { return QuitDecision::Pending; }
        state.next_id = state.next_id.wrapping_add(1);
        let id = state.next_id;
        state.pending = Some(PendingQuit { id, intent });
        (id, message)
    };
    let Some(window) = handle.get_webview_window("main") else {
        if let Ok(mut state) = guard.lock() { state.pending = None; }
        return QuitDecision::Unavailable;
    };
    let script = format!("window.__VOSTAVO_DESKTOP_QUIT_REQUEST__?.({id}, {});",
        serde_json::to_string(&message).unwrap_or_default());
    if window.eval(&script).is_err() {
        if let Ok(mut state) = guard.lock() { state.pending = None; }
        return QuitDecision::Unavailable;
    }
    let _ = window.show();
    let _ = window.set_focus();
    QuitDecision::Sent
}

#[tauri::command]
fn respond_to_quit(handle: tauri::AppHandle, id: u64, accepted: bool) -> Result<(), String> {
    let guard = handle.state::<Mutex<QuitGuard>>();
    let intent = {
        let mut state = guard.lock().map_err(|_| "Quit confirmation is unavailable")?;
        state.answer(id, accepted)?
    };
    #[cfg(target_os = "macos")]
    if intent == QuitIntent::Native {
        handle.run_on_main_thread(move || native_quit::reply(accepted))
            .map_err(|_| "Quit confirmation is unavailable")?;
        return Ok(());
    }
    if accepted { handle.exit(0); }
    Ok(())
}

fn local_provider_app(provider: &str) -> Option<&'static str> {
    match provider {
        "ollama" => Some("Ollama.app"),
        "lmstudio" => Some("LM Studio.app"),
        _ => None,
    }
}

fn find_local_provider_app(
    provider: &str,
    user_apps: Option<&std::path::Path>,
    system_apps: &std::path::Path,
    is_dir: impl Fn(&std::path::Path) -> bool,
) -> Option<std::path::PathBuf> {
    let app_name = local_provider_app(provider)?;
    user_apps.map(|root| root.join(app_name)).filter(|path| is_dir(path))
        .or_else(|| Some(system_apps.join(app_name)).filter(|path| is_dir(path)))
}

fn installed_local_provider_path(provider: &str) -> Option<std::path::PathBuf> {
    let user_apps = std::env::var_os("HOME")
        .map(|home| std::path::PathBuf::from(home).join("Applications"));
    find_local_provider_app(
        provider, user_apps.as_deref(), std::path::Path::new("/Applications"),
        std::path::Path::is_dir,
    )
}

fn local_provider_download_url(provider: &str) -> Option<&'static str> {
    match provider {
        "ollama" => Some("https://ollama.com/download"),
        "lmstudio" => Some("https://lmstudio.ai/download"),
        _ => None,
    }
}

fn local_provider_installed(provider: &str) -> bool {
    #[cfg(target_os = "macos")]
    {
        installed_local_provider_path(provider).is_some()
    }
    #[cfg(not(target_os = "macos"))]
    { let _ = provider; false }
}

#[tauri::command]
fn local_provider_app_available(provider: String) -> bool {
    local_provider_installed(&provider)
}

#[tauri::command]
fn launch_local_provider_app(provider: String) -> Result<(), String> {
    if local_provider_app(&provider).is_none() {
        return Err("Unsupported local provider".into());
    }
    let Some(app_path) = installed_local_provider_path(&provider) else {
        return Err("Provider app is not installed".into());
    };
    #[cfg(target_os = "macos")]
    {
        let mut command = std::process::Command::new("/usr/bin/open");
        command.arg("-a").arg(app_path);
        let status = command.status().map_err(|_| "Provider app could not be opened".to_string())?;
        if status.success() { Ok(()) } else { Err("Provider app could not be opened".into()) }
    }
    #[cfg(not(target_os = "macos"))]
    { let _ = app_path; Err("Provider app is only available on macOS".into()) }
}

#[tauri::command]
fn open_local_provider_download(provider: String) -> Result<(), String> {
    let url = local_provider_download_url(&provider).ok_or("Unsupported local provider")?;
    #[cfg(target_os = "macos")]
    {
        let status = std::process::Command::new("/usr/bin/open").arg(url).status()
            .map_err(|_| "Download page could not be opened".to_string())?;
        if status.success() { Ok(()) } else { Err("Download page could not be opened".into()) }
    }
    #[cfg(not(target_os = "macos"))]
    { let _ = url; Err("Download page is only available on macOS".into()) }
}

#[tauri::command]
fn open_chatgpt() -> Result<(), String> {
    #[cfg(target_os = "macos")]
    {
        let status = std::process::Command::new("/usr/bin/open").arg("https://chatgpt.com/").status()
            .map_err(|_| "ChatGPT could not be opened. Open https://chatgpt.com/ in your browser.".to_string())?;
        if status.success() { Ok(()) } else { Err("ChatGPT could not be opened. Open https://chatgpt.com/ in your browser.".into()) }
    }
    #[cfg(not(target_os = "macos"))]
    { Err("Open https://chatgpt.com/ in your browser.".into()) }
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
    format!("window.__VOSTAVO_DESKTOP__ = Object.freeze(Object.assign({{}}, {}, {{ confirmDraft: (message) => window.__TAURI_INTERNALS__.invoke(\"confirm_draft_action\", {{ message }}), setUnsavedTake: (message) => window.__TAURI_INTERNALS__.invoke(\"set_unsaved_take\", {{ message }}), respondToQuit: (id, accepted) => window.__TAURI_INTERNALS__.invoke(\"respond_to_quit\", {{ id, accepted }}), localProviderAppAvailable: (provider) => window.__TAURI_INTERNALS__.invoke(\"local_provider_app_available\", {{ provider }}), launchLocalProviderApp: (provider) => window.__TAURI_INTERNALS__.invoke(\"launch_local_provider_app\", {{ provider }}), openLocalProviderDownload: (provider) => window.__TAURI_INTERNALS__.invoke(\"open_local_provider_download\", {{ provider }}), openChatgpt: () => window.__TAURI_INTERNALS__.invoke(\"open_chatgpt\"), saveLearnerBackup: (backupId) => window.__TAURI_INTERNALS__.invoke(\"save_learner_backup\", {{ backupId }}), draftSupportEmail: (bundleId, recipient) => window.__TAURI_INTERNALS__.invoke(\"draft_support_email\", {{ bundleId, recipient }}), saveTakeCopy: (bytes, extension) => window.__TAURI_INTERNALS__.invoke(\"save_take_copy\", bytes, {{ headers: {{ \"x-audio-format\": extension, \"x-audio-size\": String(bytes.byteLength) }} }}), saveSupportBundle: (bundleId) => window.__TAURI_INTERNALS__.invoke(\"save_support_bundle\", {{ bundleId }}), microphoneInputVolume: (deviceLabel) => window.__TAURI_INTERNALS__.invoke(\"microphone_input_volume\", {{ deviceLabel }}), setMicrophoneInputVolume: (deviceLabel, volume) => window.__TAURI_INTERNALS__.invoke(\"set_microphone_input_volume\", {{ deviceLabel, volume }}), openSoundInputSettings: () => window.__TAURI_INTERNALS__.invoke(\"open_sound_input_settings\"), openMicrophonePrivacy: () => window.__TAURI_INTERNALS__.invoke(\"open_microphone_privacy\"), draftStore: Object.freeze({}) }}));", serde_json::json!({
        "apiBaseUrl": runtime.api_base_url, "sessionToken": runtime.session_token,
        "mediaToken": runtime.media_token,
        "deploymentMode": "local", "launchMode": runtime.launch_mode,
        "packagingSafe": true, "authMode": "guest",
        "draftStorageMode": if cfg!(feature = "device-only-drafts") { "device-only" } else { "development-fallback" }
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
        .invoke_handler(tauri::generate_handler![confirm_draft_action, set_unsaved_take, respond_to_quit, local_provider_app_available, launch_local_provider_app, open_local_provider_download, open_chatgpt, support::save_take_copy, support::save_support_bundle, support::save_learner_backup, support::draft_support_email, input_volume::microphone_input_volume, input_volume::set_microphone_input_volume, input_volume::open_sound_input_settings, input_volume::open_microphone_privacy,
            draft_store::draft_list, draft_store::draft_recovery_ids, draft_store::draft_save_setup, draft_store::draft_replace_setup, draft_store::draft_detach_retry, draft_store::draft_import_legacy_brief, draft_store::draft_begin_take,
            draft_store::draft_write_take_chunk, draft_store::draft_abort_take, draft_store::draft_abort_take_for_draft, draft_store::draft_finish_take, draft_store::draft_load_take_chunk,
            draft_store::draft_mark_submission, draft_store::draft_discard, draft_store::draft_expire])
        .manage(Mutex::new(None::<desktop::BackendOwner>))
        .manage(Mutex::new(QuitGuard::default()))
        .manage(MainWindowRevealable::default())
        .manage(draft_store::unopened_store())
        .setup(|app| {
            #[cfg(target_os = "macos")]
            native_quit::install(app.handle().clone())?;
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
                                        // Never touch the webview (with_webview/eval) directly in
                                        // this callback: it runs on the main thread and deadlocked
                                        // RC3 at launch. publish() defers that work off this stack.
                                        #[cfg(target_os = "macos")]
                                        native_occlusion::publish(window.clone());
                                        let _ = main_loaded.send(());
                                        if let Some(loading) = window.app_handle().get_webview_window("loading") { let _ = loading.close(); }
                                    }
                                }
                            }).initialization_script(&bridge(&runtime)).build());
                        match result {
                            Ok(window) => {
                                #[cfg(target_os = "macos")]
                                if let Err(error) = native_occlusion::install(window) {
                                    log_startup_issue(&format!("Window occlusion observer: {error}"));
                                }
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
            if request_quit_confirmation(handle, QuitIntent::Window) != QuitDecision::NoWarning { api.prevent_close(); }
        }
        #[cfg(target_os = "macos")]
        tauri::RunEvent::WindowEvent { label, event: tauri::WindowEvent::Focused(true), .. } if label == "main" => {
            if let Some(window) = handle.get_webview_window("main") { native_occlusion::publish(window); }
        }
        tauri::RunEvent::ExitRequested { api, .. } => {
            if request_quit_confirmation(handle, QuitIntent::Exit) != QuitDecision::NoWarning { api.prevent_exit(); }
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

    /// Regression guard for the RC3 launch hang. Page-load handlers run on the main thread
    /// inside WebKit's navigation callback; direct with_webview/eval there self-deadlocks.
    #[test]
    fn page_load_handlers_do_not_touch_the_webview_directly() {
        let source = include_str!("main.rs");
        let handlers: Vec<&str> = source
            .split(".on_page_load(")
            .skip(1)
            .map(|rest| rest.split(".build(").next().unwrap_or(rest))
            .collect();
        assert!(handlers.len() >= 2, "expected the loading and main page-load handlers");
        for handler in handlers {
            assert!(!handler.contains("with_webview("), "with_webview in on_page_load");
            assert!(!handler.contains(".eval("), "eval in on_page_load");
        }
    }

    /// Each microphone-level bridge function invokes a command that is registered.
    #[test]
    fn microphone_level_bridge_invokes_registered_commands() {
        let source = include_str!("main.rs");
        let handlers = source.split("generate_handler![").nth(1).and_then(|rest| rest.split(']').next()).unwrap_or("");
        for (function, command) in [
            ("microphoneInputVolume", "microphone_input_volume"),
            ("setMicrophoneInputVolume", "set_microphone_input_volume"),
            ("openSoundInputSettings", "open_sound_input_settings"),
            ("openMicrophonePrivacy", "open_microphone_privacy"),
        ] {
            assert!(source.contains(&format!("{function}: (")), "bridge lacks {function}");
            assert!(source.contains(&format!("invoke(\\\"{command}\\\"")), "bridge does not invoke {command}");
            assert!(handlers.contains(&format!("input_volume::{command},")), "{command} is not registered");
        }
    }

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
    fn quit_guard_cancels_or_accepts_each_exit_path_once() {
        for intent in [QuitIntent::Window, QuitIntent::Exit, QuitIntent::Native] {
            let mut guard = QuitGuard { warning: Some("Lose selected take?".into()),
                pending: Some(PendingQuit { id: 7, intent }), ..Default::default() };
            assert!(guard.answer(6, true).is_err());
            assert!(guard.warning.is_some());
            assert_eq!(guard.answer(7, false).unwrap(), intent);
            assert!(guard.warning.is_some());
            guard.pending = Some(PendingQuit { id: 8, intent });
            assert_eq!(guard.answer(8, true).unwrap(), intent);
            assert!(guard.warning.is_none());
            assert!(guard.answer(8, true).is_err());
        }
    }

    #[test]
    fn local_provider_launcher_has_a_fixed_allow_list() {
        assert_eq!(local_provider_app("ollama"), Some("Ollama.app"));
        assert_eq!(local_provider_app("lmstudio"), Some("LM Studio.app"));
        for value in ["", "openrouter", "../../Other.app", "Ollama.app", "ollama; touch /tmp/x"] {
            assert_eq!(local_provider_app(value), None);
            assert_eq!(local_provider_download_url(value), None);
        }
        assert_eq!(local_provider_download_url("ollama"), Some("https://ollama.com/download"));
        assert_eq!(local_provider_download_url("lmstudio"), Some("https://lmstudio.ai/download"));
    }

    #[test]
    fn local_provider_launcher_uses_the_installed_user_app_path() {
        use std::path::Path;
        let user = Path::new("/fake-home/Applications");
        let system = Path::new("/Applications");
        let user_ollama = user.join("Ollama.app");
        let system_ollama = system.join("Ollama.app");
        assert_eq!(find_local_provider_app("ollama", Some(user), system, |path| path == user_ollama), Some(user_ollama.clone()));
        assert_eq!(find_local_provider_app("ollama", Some(user), system, |path| path == user_ollama || path == system_ollama), Some(user_ollama));
        assert_eq!(find_local_provider_app("ollama", Some(user), system, |path| path == system_ollama), Some(system_ollama));
        assert_eq!(find_local_provider_app("ollama", Some(user), system, |_| false), None);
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
