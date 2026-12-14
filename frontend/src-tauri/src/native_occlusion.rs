//! Keep WebKit informed of full window coverage and redraw it on reveal.
use std::ffi::{c_char, c_void};
use std::io;
use std::sync::OnceLock;

use tauri::WebviewWindow;

static WINDOW: OnceLock<WebviewWindow> = OnceLock::new();
// AppKit does not retain notification observers. Keep this one for app lifetime.
static OBSERVER: OnceLock<usize> = OnceLock::new();
const VISIBLE: usize = 1 << 1; // NSWindowOcclusionStateVisible

#[link(name = "objc")]
extern "C" {
    fn objc_getClass(name: *const c_char) -> *mut c_void;
    fn sel_registerName(name: *const c_char) -> *mut c_void;
    fn objc_msgSend();
    fn objc_allocateClassPair(
        superclass: *mut c_void,
        name: *const c_char,
        extra_bytes: usize,
    ) -> *mut c_void;
    fn objc_registerClassPair(class: *mut c_void);
    fn class_addMethod(
        class: *mut c_void,
        selector: *mut c_void,
        implementation: *const c_void,
        types: *const c_char,
    ) -> i8;
}

#[link(name = "AppKit", kind = "framework")]
extern "C" {
    static NSWindowDidChangeOcclusionStateNotification: *mut c_void;
}

fn is_occluded(state: usize) -> bool {
    state & VISIBLE == 0
}

unsafe fn send_pointer(object: *mut c_void, selector: *mut c_void) -> *mut c_void {
    let send: extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void =
        std::mem::transmute(objc_msgSend as *const ());
    send(object, selector)
}

unsafe fn send_void(object: *mut c_void, selector: *mut c_void) {
    let send: extern "C" fn(*mut c_void, *mut c_void) =
        std::mem::transmute(objc_msgSend as *const ());
    send(object, selector);
}

unsafe fn send_bool(object: *mut c_void, selector: *mut c_void, value: bool) {
    let send: extern "C" fn(*mut c_void, *mut c_void, i8) =
        std::mem::transmute(objc_msgSend as *const ());
    send(object, selector, i8::from(value));
}

unsafe fn publish_native(window: &WebviewWindow, ns_window: *mut c_void, webview: *mut c_void) {
    if ns_window.is_null() || webview.is_null() {
        return;
    }
    let selector = sel_registerName(c"occlusionState".as_ptr());
    let send: extern "C" fn(*mut c_void, *mut c_void) -> usize =
        std::mem::transmute(objc_msgSend as *const ());
    let covered = is_occluded(send(ns_window, selector));
    if !covered {
        // A loaded but fully covered WKWebView can miss its first paint. Ask
        // AppKit to lay out and display it each time the window is revealed.
        send_bool(webview, sel_registerName(c"setNeedsLayout:".as_ptr()), true);
        send_void(webview, sel_registerName(c"layoutSubtreeIfNeeded".as_ptr()));
        send_bool(
            webview,
            sel_registerName(c"setNeedsDisplay:".as_ptr()),
            true,
        );
        send_void(webview, sel_registerName(c"displayIfNeeded".as_ptr()));
        send_void(ns_window, sel_registerName(c"displayIfNeeded".as_ptr()));
    }
    let script = format!("window.__VOSTAVO_OCCLUDED__ = {covered}; window.dispatchEvent(new Event('vostavo:occlusionchange'));");
    let _ = window.eval(&script);
}

pub fn publish(window: WebviewWindow) {
    let target = window.clone();
    let _ = window.with_webview(move |webview| unsafe {
        publish_native(&target, webview.ns_window(), webview.inner());
    });
}

extern "C" fn changed(_: *mut c_void, _: *mut c_void, _: *mut c_void) {
    if let Some(window) = WINDOW.get() {
        publish(window.clone());
    }
}

pub fn install(window: WebviewWindow) -> io::Result<()> {
    WINDOW
        .set(window.clone())
        .map_err(|_| io::Error::other("Occlusion observer was already installed"))?;
    window
        .with_webview(move |webview| unsafe {
            let superclass = objc_getClass(c"NSObject".as_ptr());
            let class = objc_allocateClassPair(superclass, c"VostavoOcclusionObserver".as_ptr(), 0);
            if class.is_null() {
                return;
            }
            let selector = sel_registerName(c"windowOcclusionChanged:".as_ptr());
            if class_addMethod(class, selector, changed as *const c_void, c"v@:@".as_ptr()) == 0 {
                return;
            }
            objc_registerClassPair(class);
            let observer = send_pointer(class, sel_registerName(c"new".as_ptr()));
            if observer.is_null() {
                return;
            }
            let center = send_pointer(
                objc_getClass(c"NSNotificationCenter".as_ptr()),
                sel_registerName(c"defaultCenter".as_ptr()),
            );
            let add: extern "C" fn(
                *mut c_void,
                *mut c_void,
                *mut c_void,
                *mut c_void,
                *mut c_void,
                *mut c_void,
            ) = std::mem::transmute(objc_msgSend as *const ());
            add(
                center,
                sel_registerName(c"addObserver:selector:name:object:".as_ptr()),
                observer,
                selector,
                NSWindowDidChangeOcclusionStateNotification,
                webview.ns_window(),
            );
            let _ = OBSERVER.set(observer as usize);
        })
        .map_err(|error| io::Error::other(error.to_string()))?;
    publish(window);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_occlusion_differs_from_partial_visibility() {
        assert!(is_occluded(0));
        assert!(!is_occluded(VISIBLE));
        assert!(!is_occluded(VISIBLE | 1));
    }
}
