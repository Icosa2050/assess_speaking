//! Microphone level for the setup test: read and set the macOS input volume
//! of the input the learner selected.
//!
//! The webview only knows WebKit's salted device IDs, so the frontend sends the
//! device label (CoreAudio's device name) or nothing for the system default
//! input. The volume changes only when the learner moves the slider; nothing in
//! the app writes it on its own.

use serde::Serialize;

/// Largest label the bridge accepts; CoreAudio names are short.
const MAX_LABEL_LEN: usize = 256;
/// Per-channel fallback for devices without a main-element volume.
const MAX_CHANNEL_ELEMENT: u32 = 8;
const SOUND_INPUT_SETTINGS_URL: &str = "x-apple.systempreferences:com.apple.preference.sound?input";
const MICROPHONE_PRIVACY_URL: &str = "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone";

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct InputVolume {
    /// Linear scalar 0.0 to 1.0, as System Settings shows it.
    pub volume: f32,
    /// CoreAudio name of the device the slider controls.
    pub device: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct InputDevice {
    pub id: u32,
    pub name: String,
}

/// The device the slider controls: the system default input when no label is
/// given, else the one input whose name matches exactly. Ambiguous or missing
/// names control nothing rather than the wrong device.
pub fn pick_device(inputs: &[InputDevice], label: Option<&str>, default_input: Option<u32>) -> Option<InputDevice> {
    match label.map(str::trim).filter(|label| !label.is_empty()) {
        None => default_input.and_then(|id| inputs.iter().find(|input| input.id == id)).cloned(),
        Some(label) => {
            let mut matches = inputs.iter().filter(|input| input.name == label);
            let found = matches.next()?;
            if matches.next().is_some() { None } else { Some(found.clone()) }
        }
    }
}

/// Labels come from the webview; refuse anything that is not a plain device name.
pub fn valid_label(label: &Option<String>) -> bool {
    label.as_deref().map_or(true, |label| label.len() <= MAX_LABEL_LEN && !label.chars().any(char::is_control))
}

/// Property access for one device's input-scope volume, per element.
pub trait VolumeControl {
    fn has(&self, element: u32) -> bool;
    fn settable(&self, element: u32) -> bool;
    fn get(&self, element: u32) -> Option<f32>;
    fn set(&self, element: u32, value: f32) -> bool;
}

/// The main element when it is settable, otherwise every settable channel.
pub fn volume_elements(control: &impl VolumeControl) -> Vec<u32> {
    if control.has(0) && control.settable(0) {
        return vec![0];
    }
    (1..=MAX_CHANNEL_ELEMENT).filter(|&element| control.has(element) && control.settable(element)).collect()
}

/// The current level: the mean over the controlled elements, None when the
/// device exposes no settable input volume.
pub fn read_volume(control: &impl VolumeControl) -> Option<f32> {
    let values: Vec<f32> = volume_elements(control).into_iter().filter_map(|element| control.get(element)).collect();
    if values.is_empty() {
        return None;
    }
    Some((values.iter().sum::<f32>() / values.len() as f32).clamp(0.0, 1.0))
}

/// Sets every controlled element to the requested level and reads it back.
pub fn write_volume(control: &impl VolumeControl, value: f32) -> Result<Option<f32>, String> {
    if !value.is_finite() {
        return Err("Microphone level must be a number".into());
    }
    let elements = volume_elements(control);
    if elements.is_empty() {
        return Ok(None);
    }
    let value = value.clamp(0.0, 1.0);
    if !elements.iter().all(|&element| control.set(element, value)) {
        return Err("Microphone level could not be changed".into());
    }
    Ok(read_volume(control))
}

#[cfg(target_os = "macos")]
mod coreaudio {
    use super::{InputDevice, VolumeControl};
    use std::ffi::{c_char, c_void};

    const fn fourcc(code: &[u8; 4]) -> u32 { u32::from_be_bytes(*code) }
    const SYSTEM_OBJECT: u32 = 1;
    const DEVICES: u32 = fourcc(b"dev#");
    const DEFAULT_INPUT: u32 = fourcc(b"dIn ");
    const NAME: u32 = fourcc(b"lnam");
    const STREAMS: u32 = fourcc(b"stm#");
    const VOLUME_SCALAR: u32 = fourcc(b"volm");
    const SCOPE_GLOBAL: u32 = fourcc(b"glob");
    const SCOPE_INPUT: u32 = fourcc(b"inpt");
    const UTF8: u32 = 0x0800_0100;

    #[repr(C)]
    struct Address { selector: u32, scope: u32, element: u32 }

    #[link(name = "CoreAudio", kind = "framework")]
    extern "C" {
        fn AudioObjectHasProperty(object: u32, address: *const Address) -> u8;
        fn AudioObjectIsPropertySettable(object: u32, address: *const Address, settable: *mut u8) -> i32;
        fn AudioObjectGetPropertyDataSize(object: u32, address: *const Address, qualifier_size: u32, qualifier: *const c_void, size: *mut u32) -> i32;
        fn AudioObjectGetPropertyData(object: u32, address: *const Address, qualifier_size: u32, qualifier: *const c_void, size: *mut u32, data: *mut c_void) -> i32;
        fn AudioObjectSetPropertyData(object: u32, address: *const Address, qualifier_size: u32, qualifier: *const c_void, size: u32, data: *const c_void) -> i32;
    }

    #[link(name = "CoreFoundation", kind = "framework")]
    extern "C" {
        fn CFStringGetCString(string: *const c_void, buffer: *mut c_char, size: isize, encoding: u32) -> u8;
        fn CFRelease(object: *const c_void);
    }

    fn address(selector: u32, scope: u32, element: u32) -> Address { Address { selector, scope, element } }

    fn data_size(object: u32, address: &Address) -> Option<u32> {
        let mut size = 0u32;
        // SAFETY: valid address struct and out pointer for the duration of the call.
        let status = unsafe { AudioObjectGetPropertyDataSize(object, address, 0, std::ptr::null(), &mut size) };
        (status == 0).then_some(size)
    }

    fn device_ids() -> Vec<u32> {
        let address = address(DEVICES, SCOPE_GLOBAL, 0);
        let Some(size) = data_size(SYSTEM_OBJECT, &address) else { return Vec::new() };
        let mut ids = vec![0u32; size as usize / std::mem::size_of::<u32>()];
        let mut size = (ids.len() * std::mem::size_of::<u32>()) as u32;
        // SAFETY: the buffer holds `size` bytes of u32 device IDs.
        let status = unsafe { AudioObjectGetPropertyData(SYSTEM_OBJECT, &address, 0, std::ptr::null(), &mut size, ids.as_mut_ptr().cast()) };
        if status != 0 { return Vec::new(); }
        ids.truncate(size as usize / std::mem::size_of::<u32>());
        ids
    }

    fn has_input_streams(id: u32) -> bool {
        data_size(id, &address(STREAMS, SCOPE_INPUT, 0)).is_some_and(|size| size > 0)
    }

    fn name(id: u32) -> Option<String> {
        let address = address(NAME, SCOPE_GLOBAL, 0);
        let mut string: *const c_void = std::ptr::null();
        let mut size = std::mem::size_of::<*const c_void>() as u32;
        // SAFETY: kAudioObjectPropertyName returns a retained CFStringRef.
        let status = unsafe { AudioObjectGetPropertyData(id, &address, 0, std::ptr::null(), &mut size, (&mut string as *mut *const c_void).cast()) };
        if status != 0 || string.is_null() { return None; }
        let mut buffer = vec![0 as c_char; 1024];
        // SAFETY: `string` is a valid CFString; the buffer length is passed.
        let copied = unsafe { CFStringGetCString(string, buffer.as_mut_ptr(), buffer.len() as isize, UTF8) };
        // SAFETY: balances the retained reference from CoreAudio.
        unsafe { CFRelease(string) };
        if copied == 0 { return None; }
        // SAFETY: CFStringGetCString wrote a NUL-terminated string into the buffer.
        Some(unsafe { std::ffi::CStr::from_ptr(buffer.as_ptr()) }.to_string_lossy().into_owned())
    }

    pub fn inputs() -> Vec<InputDevice> {
        device_ids().into_iter().filter(|&id| has_input_streams(id))
            .filter_map(|id| name(id).map(|name| InputDevice { id, name })).collect()
    }

    pub fn default_input() -> Option<u32> {
        let address = address(DEFAULT_INPUT, SCOPE_GLOBAL, 0);
        let mut id = 0u32;
        let mut size = std::mem::size_of::<u32>() as u32;
        // SAFETY: the out buffer is one u32.
        let status = unsafe { AudioObjectGetPropertyData(SYSTEM_OBJECT, &address, 0, std::ptr::null(), &mut size, (&mut id as *mut u32).cast()) };
        (status == 0 && id != 0).then_some(id)
    }

    pub struct DeviceVolume(pub u32);

    impl VolumeControl for DeviceVolume {
        fn has(&self, element: u32) -> bool {
            // SAFETY: valid address for the call.
            unsafe { AudioObjectHasProperty(self.0, &address(VOLUME_SCALAR, SCOPE_INPUT, element)) != 0 }
        }
        fn settable(&self, element: u32) -> bool {
            let mut settable = 0u8;
            // SAFETY: valid address and out pointer.
            let status = unsafe { AudioObjectIsPropertySettable(self.0, &address(VOLUME_SCALAR, SCOPE_INPUT, element), &mut settable) };
            status == 0 && settable != 0
        }
        fn get(&self, element: u32) -> Option<f32> {
            let mut value = 0f32;
            let mut size = std::mem::size_of::<f32>() as u32;
            // SAFETY: the out buffer is one f32.
            let status = unsafe { AudioObjectGetPropertyData(self.0, &address(VOLUME_SCALAR, SCOPE_INPUT, element), 0, std::ptr::null(), &mut size, (&mut value as *mut f32).cast()) };
            (status == 0 && value.is_finite()).then_some(value)
        }
        fn set(&self, element: u32, value: f32) -> bool {
            // SAFETY: the in buffer is one f32.
            let status = unsafe { AudioObjectSetPropertyData(self.0, &address(VOLUME_SCALAR, SCOPE_INPUT, element), 0, std::ptr::null(), std::mem::size_of::<f32>() as u32, (&value as *const f32).cast()) };
            status == 0
        }
    }
}

#[cfg(target_os = "macos")]
fn selected(label: &Option<String>) -> Option<InputDevice> {
    pick_device(&coreaudio::inputs(), label.as_deref(), coreaudio::default_input())
}

/// The selected input's level, or null when it has no settable input volume.
#[tauri::command]
pub async fn microphone_input_volume(device_label: Option<String>) -> Result<Option<InputVolume>, String> {
    if !valid_label(&device_label) { return Err("Microphone name is not valid".into()); }
    #[cfg(target_os = "macos")]
    {
        let Some(device) = selected(&device_label) else { return Ok(None) };
        Ok(read_volume(&coreaudio::DeviceVolume(device.id)).map(|volume| InputVolume { volume, device: device.name }))
    }
    #[cfg(not(target_os = "macos"))]
    { Ok(None) }
}

/// Applies the learner's own slider move to the selected input.
#[tauri::command]
pub async fn set_microphone_input_volume(device_label: Option<String>, volume: f32) -> Result<Option<InputVolume>, String> {
    if !valid_label(&device_label) { return Err("Microphone name is not valid".into()); }
    #[cfg(target_os = "macos")]
    {
        let Some(device) = selected(&device_label) else { return Ok(None) };
        Ok(write_volume(&coreaudio::DeviceVolume(device.id), volume)?.map(|volume| InputVolume { volume, device: device.name }))
    }
    #[cfg(not(target_os = "macos"))]
    { let _ = volume; Ok(None) }
}

/// Opens System Settings at Sound > Input for devices without a level control.
#[tauri::command]
pub fn open_sound_input_settings() -> Result<(), String> {
    open_settings(SOUND_INPUT_SETTINGS_URL)
}

#[tauri::command]
pub fn open_microphone_privacy() -> Result<(), String> {
    open_settings(MICROPHONE_PRIVACY_URL)
}

fn open_settings(url: &'static str) -> Result<(), String> {
    #[cfg(target_os = "macos")]
    {
        let status = std::process::Command::new("/usr/bin/open").arg(url).status()
            .map_err(|_| "System Settings could not be opened".to_string())?;
        if status.success() { Ok(()) } else { Err("System Settings could not be opened".into()) }
    }
    #[cfg(not(target_os = "macos"))]
    { let _ = url; Err("System Settings are only available on macOS".into()) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::collections::BTreeMap;

    struct FakeVolume { values: RefCell<BTreeMap<u32, f32>>, settable: Vec<u32>, fail_set: bool }

    impl FakeVolume {
        fn new(values: &[(u32, f32)], settable: &[u32]) -> Self {
            Self { values: RefCell::new(values.iter().copied().collect()), settable: settable.to_vec(), fail_set: false }
        }
    }

    impl VolumeControl for FakeVolume {
        fn has(&self, element: u32) -> bool { self.values.borrow().contains_key(&element) }
        fn settable(&self, element: u32) -> bool { self.settable.contains(&element) }
        fn get(&self, element: u32) -> Option<f32> { self.values.borrow().get(&element).copied() }
        fn set(&self, element: u32, value: f32) -> bool {
            if self.fail_set { return false; }
            self.values.borrow_mut().insert(element, value);
            true
        }
    }

    fn inputs() -> Vec<InputDevice> {
        vec![
            InputDevice { id: 96, name: "MacBook Pro Microphone".into() },
            InputDevice { id: 106, name: "Studio Display XDR Microphone".into() },
        ]
    }

    #[test]
    fn default_label_controls_the_system_default_input() {
        assert_eq!(pick_device(&inputs(), None, Some(106)).map(|d| d.id), Some(106));
        assert_eq!(pick_device(&inputs(), Some("  "), Some(96)).map(|d| d.id), Some(96));
        assert_eq!(pick_device(&inputs(), None, None), None);
        assert_eq!(pick_device(&inputs(), None, Some(7)), None, "a default that is not an input controls nothing");
    }

    #[test]
    fn a_named_input_must_match_exactly_once() {
        assert_eq!(pick_device(&inputs(), Some("MacBook Pro Microphone"), Some(106)).map(|d| d.id), Some(96));
        assert_eq!(pick_device(&inputs(), Some("MacBook Pro"), Some(106)), None);
        let mut twins = inputs();
        twins.push(InputDevice { id: 200, name: "MacBook Pro Microphone".into() });
        assert_eq!(pick_device(&twins, Some("MacBook Pro Microphone"), None), None, "ambiguous names control nothing");
    }

    #[test]
    fn labels_from_the_webview_are_bounded() {
        assert!(valid_label(&None));
        assert!(valid_label(&Some("MacBook Pro Microphone".into())));
        assert!(!valid_label(&Some("x".repeat(MAX_LABEL_LEN + 1))));
        assert!(!valid_label(&Some("Mic\u{0}".into())));
    }

    #[test]
    fn main_element_is_preferred() {
        let fake = FakeVolume::new(&[(0, 0.4), (1, 0.9), (2, 0.9)], &[0, 1, 2]);
        assert_eq!(volume_elements(&fake), vec![0]);
        assert_eq!(read_volume(&fake), Some(0.4));
    }

    #[test]
    fn channels_are_the_fallback_without_a_main_volume() {
        let fake = FakeVolume::new(&[(1, 0.2), (2, 0.4)], &[1, 2]);
        assert_eq!(volume_elements(&fake), vec![1, 2]);
        assert!((read_volume(&fake).unwrap() - 0.3).abs() < 1e-6);
        assert!((write_volume(&fake, 0.8).unwrap().unwrap() - 0.8).abs() < 1e-6);
        assert_eq!(fake.get(1), Some(0.8));
        assert_eq!(fake.get(2), Some(0.8));
    }

    #[test]
    fn read_only_or_missing_volume_hides_the_slider() {
        let read_only = FakeVolume::new(&[(0, 0.5)], &[]);
        assert_eq!(read_volume(&read_only), None);
        assert_eq!(write_volume(&read_only, 0.7), Ok(None));
        assert_eq!(read_only.get(0), Some(0.5), "nothing is written to a read-only device");
        assert_eq!(read_volume(&FakeVolume::new(&[], &[])), None);
    }

    #[test]
    fn writes_are_clamped_and_validated() {
        let fake = FakeVolume::new(&[(0, 0.5)], &[0]);
        assert_eq!(write_volume(&fake, 1.7), Ok(Some(1.0)));
        assert_eq!(write_volume(&fake, -0.3), Ok(Some(0.0)));
        assert!(write_volume(&fake, f32::NAN).is_err());
        assert_eq!(fake.get(0), Some(0.0), "an invalid value leaves the level unchanged");
    }

    #[test]
    fn a_failed_write_is_reported() {
        let mut fake = FakeVolume::new(&[(0, 0.5)], &[0]);
        fake.fail_set = true;
        assert!(write_volume(&fake, 0.6).is_err());
    }

    #[test]
    fn sound_settings_url_is_fixed() {
        assert_eq!(SOUND_INPUT_SETTINGS_URL, "x-apple.systempreferences:com.apple.preference.sound?input");
        assert_eq!(MICROPHONE_PRIVACY_URL, "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone");
    }
}
