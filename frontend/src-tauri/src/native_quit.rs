//! Intercept AppKit termination before Tauri's default menu or Dock can exit.
//! `ExitRequested` is not emitted for those native paths on macOS.
use std::ffi::{c_char, c_void};
use std::io;
use std::sync::OnceLock;

use tauri::AppHandle;

use crate::{request_quit_confirmation, QuitDecision, QuitIntent};

static APP: OnceLock<AppHandle> = OnceLock::new();

#[link(name = "objc")]
extern "C" {
    fn objc_getClass(name: *const c_char) -> *mut c_void;
    fn sel_registerName(name: *const c_char) -> *mut c_void;
    fn objc_msgSend();
    fn object_getClass(object: *mut c_void) -> *mut c_void;
    fn class_addMethod(class: *mut c_void, selector: *mut c_void, implementation: *const c_void, types: *const c_char) -> i8;
}

unsafe fn application() -> *mut c_void {
    let class = objc_getClass(c"NSApplication".as_ptr());
    let selector = sel_registerName(c"sharedApplication".as_ptr());
    let send: extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void = std::mem::transmute(objc_msgSend as *const ());
    send(class, selector)
}

extern "C" fn should_terminate(_: *mut c_void, _: *mut c_void, _: *mut c_void) -> isize {
    let Some(app) = APP.get() else { return 0; }; // NSTerminateCancel: fail closed.
    match request_quit_confirmation(app, QuitIntent::Native) {
        QuitDecision::NoWarning => 1, // NSTerminateNow
        QuitDecision::Sent => 2,      // NSTerminateLater, answered by reply().
        QuitDecision::Pending | QuitDecision::Unavailable => 0,
    }
}

pub fn install(app: AppHandle) -> io::Result<()> {
    APP.set(app).map_err(|_| io::Error::other("Native quit guard was already installed"))?;
    // Tao installs the app delegate while creating its event loop. Add the
    // optional AppKit method to that live class without replacing the delegate.
    unsafe {
        let application = application();
        if application.is_null() { return Err(io::Error::other("NSApplication is unavailable")); }
        let get_delegate = sel_registerName(c"delegate".as_ptr());
        let send: extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void = std::mem::transmute(objc_msgSend as *const ());
        let delegate = send(application, get_delegate);
        if delegate.is_null() { return Err(io::Error::other("App delegate is unavailable")); }
        let class = object_getClass(delegate);
        let selector = sel_registerName(c"applicationShouldTerminate:".as_ptr());
        if class_addMethod(class, selector, should_terminate as *const c_void, c"q@:@".as_ptr()) == 0 {
            return Err(io::Error::other("Native quit guard could not be installed"));
        }
    }
    Ok(())
}

pub fn reply(accepted: bool) {
    unsafe {
        let application = application();
        if application.is_null() { return; }
        let selector = sel_registerName(c"replyToApplicationShouldTerminate:".as_ptr());
        let send: extern "C" fn(*mut c_void, *mut c_void, i8) = std::mem::transmute(objc_msgSend as *const ());
        send(application, selector, i8::from(accepted));
    }
}
