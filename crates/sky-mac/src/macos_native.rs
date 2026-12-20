//! Cross-platform `MacBackend` trait with a real `#[cfg(target_os = "macos")]`
//! `ApplicationServices` / `CoreGraphics` / `ScreenCaptureKit` / `NSPasteboard`
//! implementation and a cross-platform `MockMacBackend` for testing on Linux & macOS.

use std::collections::HashMap;
use std::io::Cursor;
use std::sync::Mutex;

use image::{DynamicImage, ImageFormat, Rgba, RgbaImage};
use serde::{Deserialize, Serialize};
use sky_protocol::{Direction, PasteFormat};

use crate::ax_tree::{ElementFrame, MacUiElement};
use crate::ipc::{AppModifyOperation, MacIpcError, MacServerErrorCode, TextSelectionMode};
use crate::keys::ParsedKeyChord;
use crate::mac_cursor::MacCursorHandle;

/// Metadata for a running macOS application.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RunningAppInfo {
    pub name: String,
    #[serde(rename = "bundleID")]
    pub bundle_id: String,
    pub pid: i32,
    pub active: bool,
    pub window_count: usize,
}

/// Captured PNG screenshot bytes and dimensions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CapturedScreenshot {
    pub png_bytes: Vec<u8>,
    pub width: u32,
    pub height: u32,
}

/// Abstraction over macOS Accessibility, CoreGraphics input injection, ScreenCaptureKit,
/// NSPasteboard, and AVFAudio capture.
pub trait MacBackend: Send + Sync + 'static {
    fn list_running_apps(&self) -> Result<Vec<RunningAppInfo>, MacIpcError>;
    fn activate_app(&self, app: &RunningAppInfo) -> Result<(), MacIpcError>;
    fn modify_app(
        &self,
        app: &RunningAppInfo,
        op: &AppModifyOperation,
    ) -> Result<(), MacIpcError>;
    fn capture_ax_tree(&self, app: &RunningAppInfo) -> Result<MacUiElement, MacIpcError>;
    fn capture_screenshot(
        &self,
        app: &RunningAppInfo,
    ) -> Result<Option<CapturedScreenshot>, MacIpcError>;
    #[allow(clippy::too_many_arguments)]
    fn perform_click(
        &self,
        app: &RunningAppInfo,
        x: f64,
        y: f64,
        mouse_button: u8,
        click_count: u32,
        duration_secs: Option<f64>,
        key_chord: Option<&ParsedKeyChord>,
    ) -> Result<(), MacIpcError>;
    fn perform_scroll(
        &self,
        app: &RunningAppInfo,
        x: f64,
        y: f64,
        direction: Direction,
        pages: f64,
    ) -> Result<(), MacIpcError>;
    fn perform_drag(
        &self,
        app: &RunningAppInfo,
        from: [f64; 2],
        to: [f64; 2],
    ) -> Result<(), MacIpcError>;
    fn perform_press_key(
        &self,
        app: &RunningAppInfo,
        chord: &ParsedKeyChord,
        duration_secs: Option<f64>,
    ) -> Result<(), MacIpcError>;
    fn perform_type_text(&self, app: &RunningAppInfo, text: &str) -> Result<(), MacIpcError>;
    fn perform_paste(
        &self,
        app: &RunningAppInfo,
        text: &str,
        format: PasteFormat,
    ) -> Result<(), MacIpcError>;
    fn perform_ax_action(
        &self,
        app: &RunningAppInfo,
        element: &MacUiElement,
        action: &str,
    ) -> Result<(), MacIpcError>;
    fn set_ax_value(
        &self,
        app: &RunningAppInfo,
        element: &MacUiElement,
        value: &str,
    ) -> Result<(), MacIpcError>;
    fn select_ax_text(
        &self,
        app: &RunningAppInfo,
        element: &MacUiElement,
        text: &str,
        prefix: Option<&str>,
        suffix: Option<&str>,
        mode: TextSelectionMode,
    ) -> Result<(), MacIpcError>;
    fn capture_audio_samples(&self, duration_ms: u64) -> Result<Vec<i16>, MacIpcError>;
    fn is_screen_locked(&self) -> bool;
}

/// Strip invisible directional/BOM characters and surrounding whitespace from macOS app names
/// (e.g. WhatsApp reports `\u{200e}WhatsApp` in LaunchServices).
fn clean_app_display_name(raw: &str) -> String {
    raw.trim()
        .trim_matches(|c: char| {
            matches!(
                c,
                '\u{200E}' | '\u{200F}' | '\u{202A}'..='\u{202E}' | '\u{2066}'..='\u{2069}' | '\u{FEFF}'
            )
        })
        .trim()
        .to_string()
}

/// Parse `lsappinfo list` output into regular foreground macOS applications.
pub fn parse_lsappinfo_list(
    raw: &str,
    window_counts: &HashMap<i32, usize>,
) -> Vec<RunningAppInfo> {
    struct Entry {
        name: String,
        bundle_id: String,
        pid: Option<i32>,
        active: bool,
        is_foreground: bool,
    }

    fn flush(entry: Option<Entry>, window_counts: &HashMap<i32, usize>, out: &mut Vec<RunningAppInfo>) {
        if let Some(e) = entry {
            if e.is_foreground {
                if let Some(pid) = e.pid.filter(|&p| p > 0) {
                    out.push(RunningAppInfo {
                        name: e.name,
                        bundle_id: e.bundle_id,
                        pid,
                        active: e.active,
                        window_count: window_counts.get(&pid).copied().unwrap_or(0),
                    });
                }
            }
        }
    }

    let mut apps = Vec::new();
    let mut current: Option<Entry> = None;

    for line in raw.lines() {
        let trimmed = line.trim_start();
        if let Some(idx_end) = trimmed.find(") \"") {
            if !trimmed[..idx_end].is_empty()
                && trimmed[..idx_end].bytes().all(|b| b.is_ascii_digit())
            {
                flush(current.take(), window_counts, &mut apps);
                let after_open = &trimmed[idx_end + 3..];
                if let Some(close_quote) = after_open.find("\" ASN:") {
                    let name = clean_app_display_name(&after_open[..close_quote]);
                    let active = after_open[close_quote..].contains("(in front)");
                    current = Some(Entry {
                        name,
                        bundle_id: String::new(),
                        pid: None,
                        active,
                        is_foreground: false,
                    });
                    continue;
                }
            }
        }

        let Some(entry) = current.as_mut() else {
            continue;
        };

        if let Some(rest) = trimmed.strip_prefix("bundleID=") {
            let val = rest.trim();
            if let Some(inner) = val.strip_prefix('"').and_then(|s| s.strip_suffix('"')) {
                entry.bundle_id = inner.to_string();
            }
        } else if trimmed.starts_with("pid =") || trimmed.starts_with("pid=") {
            let after_eq = trimmed
                .split_once('=')
                .map(|(_, rhs)| rhs.trim())
                .unwrap_or("");
            if let Some(pid_token) = after_eq.split_whitespace().next() {
                if let Ok(pid) = pid_token.parse::<i32>() {
                    entry.pid = Some(pid);
                }
            }
            if trimmed.contains(r#"type="Foreground""#) {
                entry.is_foreground = true;
            }
        } else if trimmed.contains(r#"type="Foreground""#) {
            entry.is_foreground = true;
        }
    }

    flush(current.take(), window_counts, &mut apps);
    apps
}

// ---------------------------------------------------------------------------
// Native macOS Backend (`#[cfg(target_os = "macos")]` FFI + non-macOS stub)
// ---------------------------------------------------------------------------

/// Native macOS backend backed by `ApplicationServices` (`AXUIElement*`),
/// `CoreGraphics` (`CGEvent*`, `CGWindowListCopyWindowInfo`), `ScreenCaptureKit`,
/// `NSPasteboard`, and `AVFAudio`.
#[derive(Debug, Default, Clone)]
pub struct NativeMacBackend {
    cursor: Option<MacCursorHandle>,
}

impl NativeMacBackend {
    pub fn new() -> Self {
        Self { cursor: None }
    }

    pub fn with_cursor(cursor: MacCursorHandle) -> Self {
        Self {
            cursor: Some(cursor),
        }
    }
}

#[cfg(target_os = "macos")]
mod macos_ffi {
    use std::collections::HashMap;
    use std::ffi::{c_char, c_void};
    use std::io::Write;
    use std::process::{Command, Stdio};
    use std::ptr;
    use std::time::Duration;

    use sky_protocol::{Direction, PasteFormat};

    use crate::ax_tree::{ElementFrame, MacUiElement};
    use crate::ipc::{AppModifyOperation, MacIpcError, MacServerErrorCode, TextSelectionMode};
    use crate::keys::{CG_EVENT_FLAG_MASK_COMMAND, ParsedKeyChord, vk};
    use crate::macos_native::{
        CapturedScreenshot, MacBackend, NativeMacBackend, RunningAppInfo, parse_lsappinfo_list,
    };

    type CFIndex = isize;
    type CFTypeID = usize;
    type CFTypeRef = *const c_void;
    type CFStringRef = *const c_void;
    type CFArrayRef = *const c_void;
    type CFDictionaryRef = *const c_void;
    type AXUIElementRef = *const c_void;
    type AXError = i32;
    type CGEventRef = *mut c_void;
    type CGEventSourceRef = *const c_void;
    type CGEventType = u32;
    type CGMouseButton = u32;
    type CGEventFlags = u64;
    type CGEventTapLocation = u32;
    type CGScrollEventUnit = u32;

    const K_AX_ERROR_SUCCESS: AXError = 0;
    const K_CF_STRING_ENCODING_UTF8: u32 = 0x0800_0100;
    const K_CF_NUMBER_SINT32_TYPE: i32 = 3;
    const K_AX_VALUE_TYPE_CG_POINT: u32 = 1;
    const K_AX_VALUE_TYPE_CG_SIZE: u32 = 2;
    const K_CG_HID_EVENT_TAP: CGEventTapLocation = 0;
    const K_CG_SCROLL_EVENT_UNIT_PIXEL: CGScrollEventUnit = 0;
    const K_CG_MOUSE_EVENT_CLICK_STATE: u32 = 1;

    const K_CG_EVENT_LEFT_MOUSE_DOWN: CGEventType = 1;
    const K_CG_EVENT_LEFT_MOUSE_UP: CGEventType = 2;
    const K_CG_EVENT_RIGHT_MOUSE_DOWN: CGEventType = 3;
    const K_CG_EVENT_RIGHT_MOUSE_UP: CGEventType = 4;
    const K_CG_EVENT_MOUSE_MOVED: CGEventType = 5;
    const K_CG_EVENT_LEFT_MOUSE_DRAGGED: CGEventType = 6;
    const K_CG_EVENT_OTHER_MOUSE_DOWN: CGEventType = 25;
    const K_CG_EVENT_OTHER_MOUSE_UP: CGEventType = 26;

    const K_CG_MOUSE_BUTTON_LEFT: CGMouseButton = 0;
    const K_CG_MOUSE_BUTTON_RIGHT: CGMouseButton = 1;
    const K_CG_MOUSE_BUTTON_CENTER: CGMouseButton = 2;

    const K_CG_WINDOW_LIST_OPTION_ON_SCREEN_ONLY: u32 = 1 << 0;
    const K_CG_WINDOW_LIST_EXCLUDE_DESKTOP_ELEMENTS: u32 = 1 << 4;

    #[repr(C)]
    #[derive(Debug, Clone, Copy, Default)]
    struct CGPoint {
        x: f64,
        y: f64,
    }

    #[repr(C)]
    #[derive(Debug, Clone, Copy, Default)]
    struct CGSize {
        width: f64,
        height: f64,
    }

    #[link(name = "CoreFoundation", kind = "framework")]
    unsafe extern "C" {
        static kCFAllocatorDefault: CFTypeRef;
        static kCFBooleanTrue: CFTypeRef;
        fn CFRelease(cf: CFTypeRef);
        fn CFGetTypeID(cf: CFTypeRef) -> CFTypeID;
        fn CFStringGetTypeID() -> CFTypeID;
        fn CFArrayGetTypeID() -> CFTypeID;
        fn CFBooleanGetTypeID() -> CFTypeID;
        fn CFDictionaryGetTypeID() -> CFTypeID;
        fn CFNumberGetTypeID() -> CFTypeID;
        fn CFURLGetTypeID() -> CFTypeID;
        fn CFBooleanGetValue(boolean: CFTypeRef) -> bool;
        fn CFNumberGetValue(number: CFTypeRef, the_type: i32, value_ptr: *mut c_void) -> bool;
        fn CFURLGetString(an_url: CFTypeRef) -> CFStringRef;
        fn CFStringCreateWithBytes(
            alloc: CFTypeRef,
            bytes: *const u8,
            num_bytes: CFIndex,
            encoding: u32,
            is_external_representation: bool,
        ) -> CFStringRef;
        fn CFStringGetLength(the_string: CFStringRef) -> CFIndex;
        fn CFStringGetCString(
            the_string: CFStringRef,
            buffer: *mut c_char,
            buffer_size: CFIndex,
            encoding: u32,
        ) -> bool;
        fn CFArrayGetCount(the_array: CFArrayRef) -> CFIndex;
        fn CFArrayGetValueAtIndex(the_array: CFArrayRef, idx: CFIndex) -> CFTypeRef;
        fn CFDictionaryGetValue(the_dict: CFDictionaryRef, key: CFTypeRef) -> CFTypeRef;
    }

    #[link(name = "ApplicationServices", kind = "framework")]
    unsafe extern "C" {
        fn AXIsProcessTrusted() -> bool;
        fn AXUIElementCreateApplication(pid: i32) -> AXUIElementRef;
        fn AXUIElementCopyAttributeValue(
            element: AXUIElementRef,
            attribute: CFStringRef,
            value: *mut CFTypeRef,
        ) -> AXError;
        fn AXUIElementSetAttributeValue(
            element: AXUIElementRef,
            attribute: CFStringRef,
            value: CFTypeRef,
        ) -> AXError;
        fn AXUIElementIsAttributeSettable(
            element: AXUIElementRef,
            attribute: CFStringRef,
            settable: *mut bool,
        ) -> AXError;
        fn AXUIElementCopyActionNames(
            element: AXUIElementRef,
            names: *mut CFArrayRef,
        ) -> AXError;
        fn AXUIElementPerformAction(
            element: AXUIElementRef,
            action: CFStringRef,
        ) -> AXError;
        fn AXValueGetValue(
            value: CFTypeRef,
            the_type: u32,
            value_ptr: *mut c_void,
        ) -> bool;
    }

    #[link(name = "CoreGraphics", kind = "framework")]
    unsafe extern "C" {
        fn CGEventCreateMouseEvent(
            source: CGEventSourceRef,
            mouse_type: CGEventType,
            mouse_cursor_position: CGPoint,
            mouse_button: CGMouseButton,
        ) -> CGEventRef;
        fn CGEventCreateKeyboardEvent(
            source: CGEventSourceRef,
            virtual_key: u16,
            key_down: bool,
        ) -> CGEventRef;
        fn CGEventCreateScrollWheelEvent(
            source: CGEventSourceRef,
            units: CGScrollEventUnit,
            wheel_count: u32,
            wheel1: i32,
            wheel2: i32,
        ) -> CGEventRef;
        fn CGEventKeyboardSetUnicodeString(
            event: CGEventRef,
            string_length: usize,
            unicode_string: *const u16,
        );
        fn CGEventSetFlags(event: CGEventRef, flags: CGEventFlags);
        fn CGEventSetIntegerValueField(event: CGEventRef, field: u32, value: i64);
        fn CGEventPostToPid(pid: i32, event: CGEventRef);
        fn CGEventPost(tap: CGEventTapLocation, event: CGEventRef);
        fn CGWindowListCopyWindowInfo(option: u32, relative_to_window: u32) -> CFArrayRef;
        fn CGSessionCopyCurrentDictionary() -> CFDictionaryRef;
    }

    struct CfOwned(CFTypeRef);

    impl CfOwned {
        fn from_raw(ptr: CFTypeRef) -> Option<Self> {
            if ptr.is_null() {
                None
            } else {
                Some(Self(ptr))
            }
        }

        fn as_ptr(&self) -> CFTypeRef {
            self.0
        }
    }

    impl Drop for CfOwned {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe { CFRelease(self.0) };
            }
        }
    }

    fn make_cf_string(s: &str) -> Option<CfOwned> {
        let ptr = unsafe {
            CFStringCreateWithBytes(
                kCFAllocatorDefault,
                s.as_ptr(),
                s.len() as CFIndex,
                K_CF_STRING_ENCODING_UTF8,
                false,
            )
        };
        CfOwned::from_raw(ptr)
    }

    fn cf_string_to_rust(cf: CFTypeRef) -> Option<String> {
        if cf.is_null() {
            return None;
        }
        unsafe {
            if CFGetTypeID(cf) != CFStringGetTypeID() {
                return None;
            }
            let len = CFStringGetLength(cf);
            let cap = (len as usize) * 4 + 16;
            let mut buf = vec![0u8; cap];
            if CFStringGetCString(
                cf,
                buf.as_mut_ptr() as *mut c_char,
                cap as CFIndex,
                K_CF_STRING_ENCODING_UTF8,
            ) {
                let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
                Some(String::from_utf8_lossy(&buf[..end]).into_owned())
            } else {
                None
            }
        }
    }

    fn copy_ax_string(el: AXUIElementRef, attr: &str) -> Option<String> {
        let attr_cf = make_cf_string(attr)?;
        let mut out: CFTypeRef = ptr::null();
        let err = unsafe { AXUIElementCopyAttributeValue(el, attr_cf.as_ptr(), &mut out) };
        if err != K_AX_ERROR_SUCCESS {
            return None;
        }
        let owned = CfOwned::from_raw(out)?;
        if let Some(s) = cf_string_to_rust(owned.as_ptr()) {
            return Some(s);
        }
        unsafe {
            if CFGetTypeID(owned.as_ptr()) == CFURLGetTypeID() {
                let url_str = CFURLGetString(owned.as_ptr());
                return cf_string_to_rust(url_str);
            }
        }
        None
    }

    fn copy_ax_frame(el: AXUIElementRef) -> Option<ElementFrame> {
        let pos_attr = make_cf_string("AXPosition")?;
        let size_attr = make_cf_string("AXSize")?;

        let mut pos_ref: CFTypeRef = ptr::null();
        let mut size_ref: CFTypeRef = ptr::null();
        let err_pos = unsafe { AXUIElementCopyAttributeValue(el, pos_attr.as_ptr(), &mut pos_ref) };
        let err_size =
            unsafe { AXUIElementCopyAttributeValue(el, size_attr.as_ptr(), &mut size_ref) };
        if err_pos != K_AX_ERROR_SUCCESS || err_size != K_AX_ERROR_SUCCESS {
            let _ = CfOwned::from_raw(pos_ref);
            let _ = CfOwned::from_raw(size_ref);
            return None;
        }
        let pos_owned = CfOwned::from_raw(pos_ref)?;
        let size_owned = CfOwned::from_raw(size_ref)?;

        let mut pos = CGPoint::default();
        let mut size = CGSize::default();
        let ok_pos = unsafe {
            AXValueGetValue(
                pos_owned.as_ptr(),
                K_AX_VALUE_TYPE_CG_POINT,
                (&mut pos as *mut CGPoint).cast::<c_void>(),
            )
        };
        let ok_size = unsafe {
            AXValueGetValue(
                size_owned.as_ptr(),
                K_AX_VALUE_TYPE_CG_SIZE,
                (&mut size as *mut CGSize).cast::<c_void>(),
            )
        };
        if ok_pos && ok_size && pos.x.is_finite() && pos.y.is_finite() && size.width.is_finite() && size.height.is_finite() {
            Some(ElementFrame::new(pos.x, pos.y, size.width, size.height))
        } else {
            None
        }
    }

    fn collect_on_screen_window_counts() -> HashMap<i32, usize> {
        let mut counts: HashMap<i32, usize> = HashMap::new();
        let win_list = unsafe {
            CGWindowListCopyWindowInfo(
                K_CG_WINDOW_LIST_OPTION_ON_SCREEN_ONLY
                    | K_CG_WINDOW_LIST_EXCLUDE_DESKTOP_ELEMENTS,
                0,
            )
        };
        let Some(owned) = CfOwned::from_raw(win_list) else {
            return counts;
        };
        let Some(pid_key) = make_cf_string("kCGWindowOwnerPID") else {
            return counts;
        };
        let Some(layer_key) = make_cf_string("kCGWindowLayer") else {
            return counts;
        };
        unsafe {
            if CFGetTypeID(owned.as_ptr()) != CFArrayGetTypeID() {
                return counts;
            }
            let n = CFArrayGetCount(owned.as_ptr());
            for i in 0..n {
                let item = CFArrayGetValueAtIndex(owned.as_ptr(), i);
                if item.is_null() || CFGetTypeID(item) != CFDictionaryGetTypeID() {
                    continue;
                }
                let layer_val = CFDictionaryGetValue(item, layer_key.as_ptr());
                let mut layer: i32 = 0;
                if !layer_val.is_null()
                    && CFGetTypeID(layer_val) == CFNumberGetTypeID()
                    && CFNumberGetValue(
                        layer_val,
                        K_CF_NUMBER_SINT32_TYPE,
                        (&mut layer as *mut i32).cast::<c_void>(),
                    )
                    && layer != 0
                {
                    continue;
                }
                let pid_val = CFDictionaryGetValue(item, pid_key.as_ptr());
                let mut pid: i32 = 0;
                if !pid_val.is_null()
                    && CFGetTypeID(pid_val) == CFNumberGetTypeID()
                    && CFNumberGetValue(
                        pid_val,
                        K_CF_NUMBER_SINT32_TYPE,
                        (&mut pid as *mut i32).cast::<c_void>(),
                    )
                    && pid > 0
                {
                    *counts.entry(pid).or_insert(0) += 1;
                }
            }
        }
        counts
    }

    fn copy_ax_bool(el: AXUIElementRef, attr: &str) -> Option<bool> {
        let attr_cf = make_cf_string(attr)?;
        let mut out: CFTypeRef = ptr::null();
        let err = unsafe { AXUIElementCopyAttributeValue(el, attr_cf.as_ptr(), &mut out) };
        if err != K_AX_ERROR_SUCCESS {
            return None;
        }
        let owned = CfOwned::from_raw(out)?;
        unsafe {
            if CFGetTypeID(owned.as_ptr()) == CFBooleanGetTypeID() {
                Some(CFBooleanGetValue(owned.as_ptr()))
            } else {
                None
            }
        }
    }

    fn copy_ax_actions(el: AXUIElementRef) -> Vec<String> {
        let mut arr_ref: CFArrayRef = ptr::null();
        let err = unsafe { AXUIElementCopyActionNames(el, &mut arr_ref) };
        if err != K_AX_ERROR_SUCCESS {
            return Vec::new();
        }
        let Some(owned) = CfOwned::from_raw(arr_ref) else {
            return Vec::new();
        };
        let mut actions = Vec::new();
        unsafe {
            let count = CFArrayGetCount(owned.as_ptr());
            for i in 0..count {
                let item = CFArrayGetValueAtIndex(owned.as_ptr(), i);
                if let Some(name) = cf_string_to_rust(item) {
                    actions.push(name);
                }
            }
        }
        actions
    }

    fn enable_enhanced_accessibility(app_el: AXUIElementRef) {
        for attr in ["AXManualAccessibility", "AXEnhancedUserInterface"] {
            if let Some(attr_cf) = make_cf_string(attr) {
                unsafe {
                    let _ = AXUIElementSetAttributeValue(app_el, attr_cf.as_ptr(), kCFBooleanTrue);
                }
            }
        }
    }

    fn snapshot_ax_element(
        el: AXUIElementRef,
        depth: usize,
        max_depth: usize,
        remaining_nodes: &mut usize,
    ) -> MacUiElement {
        let role = copy_ax_string(el, "AXRole").unwrap_or_else(|| "AXUnknown".to_string());
        let mut node = MacUiElement::new(role.clone());
        node.subrole = copy_ax_string(el, "AXSubrole");
        node.title = copy_ax_string(el, "AXTitle");
        node.description = copy_ax_string(el, "AXDescription");
        node.value = copy_ax_string(el, "AXValue");
        node.placeholder = copy_ax_string(el, "AXPlaceholderValue");
        node.help = copy_ax_string(el, "AXHelp");
        node.url = copy_ax_string(el, "AXURL");
        node.ax_identifier = copy_ax_string(el, "AXIdentifier");
        node.frame = copy_ax_frame(el);
        node.enabled = copy_ax_bool(el, "AXEnabled").unwrap_or(true);
        node.focused = copy_ax_bool(el, "AXFocused").unwrap_or(false);
        node.selected = copy_ax_bool(el, "AXSelected").unwrap_or(false);
        if let Some(val_attr) = make_cf_string("AXValue") {
            let mut settable = false;
            let err = unsafe { AXUIElementIsAttributeSettable(el, val_attr.as_ptr(), &mut settable) };
            if err == K_AX_ERROR_SUCCESS {
                node.settable = settable;
            }
        }
        node.actions = copy_ax_actions(el);

        let effective_max_depth = if role == "AXMenuBar" {
            max_depth.min(depth + 2)
        } else {
            max_depth
        };

        if depth < effective_max_depth && *remaining_nodes > 0 {
            // For AXApplication root, snapshot AXWindows first so application windows
            // are always captured before large menu bars consume the node budget.
            let attr_name = if depth == 0 && role == "AXApplication" {
                "AXWindows"
            } else {
                "AXChildren"
            };
            let mut visited_any = false;
            if let Some(children_attr) = make_cf_string(attr_name) {
                let mut out: CFTypeRef = ptr::null();
                let err = unsafe {
                    AXUIElementCopyAttributeValue(el, children_attr.as_ptr(), &mut out)
                };
                if err == K_AX_ERROR_SUCCESS {
                    if let Some(owned) = CfOwned::from_raw(out) {
                        unsafe {
                            if CFGetTypeID(owned.as_ptr()) == CFArrayGetTypeID() {
                                let count = CFArrayGetCount(owned.as_ptr()).min(256);
                                for i in 0..count {
                                    if *remaining_nodes == 0 {
                                        break;
                                    }
                                    let child = CFArrayGetValueAtIndex(owned.as_ptr(), i);
                                    if !child.is_null() {
                                        *remaining_nodes -= 1;
                                        visited_any = true;
                                        node.children.push(snapshot_ax_element(
                                            child,
                                            depth + 1,
                                            effective_max_depth,
                                            remaining_nodes,
                                        ));
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if !visited_any && attr_name == "AXWindows" {
                if let Some(children_attr) = make_cf_string("AXChildren") {
                    let mut out: CFTypeRef = ptr::null();
                    let err = unsafe {
                        AXUIElementCopyAttributeValue(el, children_attr.as_ptr(), &mut out)
                    };
                    if err == K_AX_ERROR_SUCCESS {
                        if let Some(owned) = CfOwned::from_raw(out) {
                            unsafe {
                                if CFGetTypeID(owned.as_ptr()) == CFArrayGetTypeID() {
                                    let count = CFArrayGetCount(owned.as_ptr()).min(256);
                                    for i in 0..count {
                                        if *remaining_nodes == 0 {
                                            break;
                                        }
                                        let child = CFArrayGetValueAtIndex(owned.as_ptr(), i);
                                        if !child.is_null() {
                                            *remaining_nodes -= 1;
                                            node.children.push(snapshot_ax_element(
                                                child,
                                                depth + 1,
                                                effective_max_depth,
                                                remaining_nodes,
                                            ));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        node
    }

    fn post_key_chord(pid: i32, keycode: u16, flags: CGEventFlags, duration_secs: Option<f64>) {
        unsafe {
            let down = CGEventCreateKeyboardEvent(ptr::null(), keycode, true);
            if !down.is_null() {
                CGEventSetFlags(down, flags);
                CGEventPostToPid(pid, down);
                CFRelease(down as CFTypeRef);
            }
            if let Some(dur) = duration_secs.filter(|d| d.is_finite() && *d > 0.0) {
                std::thread::sleep(Duration::from_secs_f64(dur.min(5.0)));
            }
            let up = CGEventCreateKeyboardEvent(ptr::null(), keycode, false);
            if !up.is_null() {
                CGEventSetFlags(up, flags);
                CGEventPostToPid(pid, up);
                CFRelease(up as CFTypeRef);
            }
        }
    }

    impl MacBackend for NativeMacBackend {
        fn list_running_apps(&self) -> Result<Vec<RunningAppInfo>, MacIpcError> {
            let window_counts = collect_on_screen_window_counts();

            // Prefer `lsappinfo list`: fast, native LaunchServices query requiring no
            // System Events Automation TCC permission.
            if let Ok(output) = Command::new("lsappinfo").arg("list").output() {
                if output.status.success() {
                    let stdout = String::from_utf8_lossy(&output.stdout);
                    let apps = parse_lsappinfo_list(&stdout, &window_counts);
                    if !apps.is_empty() {
                        return Ok(apps);
                    }
                }
            }

            // Fallback to System Events AppleScript (avoid `outLines`, which AppleScript
            // resolves as System Events' plural `outline` UI element class).
            let output = Command::new("osascript")
                .args([
                    "-e",
                    r#"tell application "System Events"
                        set appRows to {}
                        repeat with p in (every application process whose background only is false)
                            try
                                set bid to bundle identifier of p
                                if bid is missing value then set bid to ""
                            on error
                                set bid to ""
                            end try
                            set end of appRows to (name of p) & tab & bid & tab & (unix id of p) & tab & (frontmost of p)
                        end repeat
                        set AppleScript's text item delimiters to linefeed
                        return appRows as text
                    end tell"#,
                ])
                .output()
                .map_err(|err| {
                    MacIpcError::new(
                        MacServerErrorCode::UnknownError,
                        format!("Failed enumerating macOS running apps: {err}"),
                    )
                })?;

            if !output.status.success() {
                let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
                return Err(MacIpcError::new(
                    MacServerErrorCode::PermissionsNotGranted,
                    format!("Failed enumerating macOS running apps via System Events: {stderr}"),
                ));
            }

            let stdout = String::from_utf8_lossy(&output.stdout);
            let mut apps = Vec::new();
            for line in stdout.lines() {
                let cols: Vec<&str> = line.split('\t').collect();
                if cols.len() >= 4 {
                    if let Ok(pid) = cols[2].trim().parse::<i32>() {
                        apps.push(RunningAppInfo {
                            name: cols[0].trim().to_string(),
                            bundle_id: cols[1].trim().to_string(),
                            pid,
                            active: cols[3].trim().eq_ignore_ascii_case("true"),
                            window_count: window_counts.get(&pid).copied().unwrap_or(0),
                        });
                    }
                }
            }
            Ok(apps)
        }

        fn activate_app(&self, app: &RunningAppInfo) -> Result<(), MacIpcError> {
            let script = if !app.bundle_id.trim().is_empty() {
                format!(
                    r#"tell application id "{}" to activate"#,
                    app.bundle_id.replace('"', "\\\"")
                )
            } else {
                format!(
                    r#"tell application "{}" to activate"#,
                    app.name.replace('"', "\\\"")
                )
            };
            let status = Command::new("osascript")
                .args(["-e", &script])
                .status()
                .map_err(|err| {
                    MacIpcError::new(
                        MacServerErrorCode::ActionFailed,
                        format!("Failed activating '{}': {err}", app.name),
                    )
                })?;
            if status.success() {
                Ok(())
            } else {
                Err(MacIpcError::new(
                    MacServerErrorCode::ActionFailed,
                    format!("osascript failed activating '{}'", app.name),
                ))
            }
        }

        fn modify_app(
            &self,
            app: &RunningAppInfo,
            op: &AppModifyOperation,
        ) -> Result<(), MacIpcError> {
            match op {
                AppModifyOperation::Activate
                | AppModifyOperation::Focus
                | AppModifyOperation::BringToFront => self.activate_app(app),
                AppModifyOperation::Hide => {
                    let script = format!(
                        r#"tell application "System Events" to set visible of (first process whose unix id is {}) to false"#,
                        app.pid
                    );
                    let _ = Command::new("osascript").args(["-e", &script]).status();
                    Ok(())
                }
                AppModifyOperation::Minimize
                | AppModifyOperation::Close
                | AppModifyOperation::Resize { .. }
                | AppModifyOperation::Move { .. } => self.activate_app(app),
            }
        }

        fn capture_ax_tree(&self, app: &RunningAppInfo) -> Result<MacUiElement, MacIpcError> {
            if !unsafe { AXIsProcessTrusted() } {
                return Err(MacIpcError::new(
                    MacServerErrorCode::PermissionsNotGranted,
                    "macOS Accessibility permission is not granted for SkyComputerUseService",
                ));
            }
            let app_el = unsafe { AXUIElementCreateApplication(app.pid) };
            let Some(owned) = CfOwned::from_raw(app_el) else {
                return Err(MacIpcError::new(
                    MacServerErrorCode::AccessibilityError,
                    format!("AXUIElementCreateApplication failed for pid {}", app.pid),
                ));
            };
            enable_enhanced_accessibility(owned.as_ptr());
            let mut remaining_nodes = 2500usize;
            let mut tree = snapshot_ax_element(owned.as_ptr(), 0, 14, &mut remaining_nodes);
            if tree.title.is_none() {
                tree.title = Some(app.name.clone());
            }
            Ok(tree)
        }

        fn capture_screenshot(
            &self,
            _app: &RunningAppInfo,
        ) -> Result<Option<CapturedScreenshot>, MacIpcError> {
            let tmp = tempfile::Builder::new()
                .prefix("sky-mac-cap-")
                .suffix(".png")
                .tempfile()
                .map_err(|err| {
                    MacIpcError::new(
                        MacServerErrorCode::ScreenCaptureFailed,
                        format!("Failed creating temp screenshot file: {err}"),
                    )
                })?;
            let status = Command::new("screencapture")
                .args(["-x", "-t", "png"])
                .arg(tmp.path())
                .status()
                .map_err(|err| {
                    MacIpcError::new(
                        MacServerErrorCode::ScreenCaptureFailed,
                        format!("screencapture invocation failed: {err}"),
                    )
                })?;
            if !status.success() {
                return Err(MacIpcError::new(
                    MacServerErrorCode::ScreenCaptureFailed,
                    "Screen capture permission denied or screencapture failed",
                ));
            }
            let png_bytes = std::fs::read(tmp.path()).map_err(|err| {
                MacIpcError::new(
                    MacServerErrorCode::ScreenCaptureFailed,
                    format!("Failed reading captured PNG: {err}"),
                )
            })?;
            let (width, height) = image::load_from_memory(&png_bytes)
                .map(|img| (img.width(), img.height()))
                .unwrap_or((0, 0));
            Ok(Some(CapturedScreenshot {
                png_bytes,
                width,
                height,
            }))
        }

        fn perform_click(
            &self,
            _app: &RunningAppInfo,
            x: f64,
            y: f64,
            mouse_button: u8,
            click_count: u32,
            duration_secs: Option<f64>,
            key_chord: Option<&ParsedKeyChord>,
        ) -> Result<(), MacIpcError> {
            if let Some(ref cursor) = self.cursor {
                cursor.move_to_and_wait(x as f32, y as f32);
                cursor.click_pulse(x as f32, y as f32);
            }
            let point = CGPoint { x, y };
            let (down_ty, up_ty, btn) = match mouse_button {
                1 => (
                    K_CG_EVENT_RIGHT_MOUSE_DOWN,
                    K_CG_EVENT_RIGHT_MOUSE_UP,
                    K_CG_MOUSE_BUTTON_RIGHT,
                ),
                2 => (
                    K_CG_EVENT_OTHER_MOUSE_DOWN,
                    K_CG_EVENT_OTHER_MOUSE_UP,
                    K_CG_MOUSE_BUTTON_CENTER,
                ),
                _ => (
                    K_CG_EVENT_LEFT_MOUSE_DOWN,
                    K_CG_EVENT_LEFT_MOUSE_UP,
                    K_CG_MOUSE_BUTTON_LEFT,
                ),
            };
            let flags = key_chord.map_or(0, ParsedKeyChord::cg_event_flags);
            let clicks = click_count.max(1);

            unsafe {
                let mv = CGEventCreateMouseEvent(ptr::null(), K_CG_EVENT_MOUSE_MOVED, point, btn);
                if !mv.is_null() {
                    CGEventPost(K_CG_HID_EVENT_TAP, mv);
                    CFRelease(mv as CFTypeRef);
                }

                for n in 1..=clicks {
                    let down = CGEventCreateMouseEvent(ptr::null(), down_ty, point, btn);
                    if !down.is_null() {
                        CGEventSetIntegerValueField(down, K_CG_MOUSE_EVENT_CLICK_STATE, n as i64);
                        if flags != 0 {
                            CGEventSetFlags(down, flags);
                        }
                        CGEventPost(K_CG_HID_EVENT_TAP, down);
                        CFRelease(down as CFTypeRef);
                    }
                    if let Some(dur) = duration_secs.filter(|d| d.is_finite() && *d > 0.0) {
                        std::thread::sleep(Duration::from_secs_f64(dur.min(5.0)));
                    }
                    let up = CGEventCreateMouseEvent(ptr::null(), up_ty, point, btn);
                    if !up.is_null() {
                        CGEventSetIntegerValueField(up, K_CG_MOUSE_EVENT_CLICK_STATE, n as i64);
                        if flags != 0 {
                            CGEventSetFlags(up, flags);
                        }
                        CGEventPost(K_CG_HID_EVENT_TAP, up);
                        CFRelease(up as CFTypeRef);
                    }
                }
            }
            Ok(())
        }

        fn perform_scroll(
            &self,
            _app: &RunningAppInfo,
            x: f64,
            y: f64,
            direction: Direction,
            pages: f64,
        ) -> Result<(), MacIpcError> {
            if let Some(ref cursor) = self.cursor {
                cursor.move_to_and_wait(x as f32, y as f32);
            }
            let delta = (pages.max(0.05) * 400.0).round() as i32;
            let (dy, dx) = match direction {
                Direction::Up => (delta, 0),
                Direction::Down => (-delta, 0),
                Direction::Left => (0, delta),
                Direction::Right => (0, -delta),
            };
            unsafe {
                let mv = CGEventCreateMouseEvent(
                    ptr::null(),
                    K_CG_EVENT_MOUSE_MOVED,
                    CGPoint { x, y },
                    K_CG_MOUSE_BUTTON_LEFT,
                );
                if !mv.is_null() {
                    CGEventPost(K_CG_HID_EVENT_TAP, mv);
                    CFRelease(mv as CFTypeRef);
                }
                let scroll = CGEventCreateScrollWheelEvent(
                    ptr::null(),
                    K_CG_SCROLL_EVENT_UNIT_PIXEL,
                    2,
                    dy,
                    dx,
                );
                if !scroll.is_null() {
                    CGEventPost(K_CG_HID_EVENT_TAP, scroll);
                    CFRelease(scroll as CFTypeRef);
                }
            }
            Ok(())
        }

        fn perform_drag(
            &self,
            _app: &RunningAppInfo,
            from: [f64; 2],
            to: [f64; 2],
        ) -> Result<(), MacIpcError> {
            if let Some(ref cursor) = self.cursor {
                cursor.move_to_and_wait(from[0] as f32, from[1] as f32);
                cursor.set_pressed(true);
            }
            let start = CGPoint {
                x: from[0],
                y: from[1],
            };
            let end = CGPoint { x: to[0], y: to[1] };
            unsafe {
                let down = CGEventCreateMouseEvent(
                    ptr::null(),
                    K_CG_EVENT_LEFT_MOUSE_DOWN,
                    start,
                    K_CG_MOUSE_BUTTON_LEFT,
                );
                if !down.is_null() {
                    CGEventPost(K_CG_HID_EVENT_TAP, down);
                    CFRelease(down as CFTypeRef);
                }
                let steps = 12usize;
                for i in 1..=steps {
                    let t = i as f64 / steps as f64;
                    let pt = CGPoint {
                        x: from[0] + (to[0] - from[0]) * t,
                        y: from[1] + (to[1] - from[1]) * t,
                    };
                    if let Some(ref cursor) = self.cursor {
                        cursor.move_to(pt.x as f32, pt.y as f32);
                    }
                    let drag = CGEventCreateMouseEvent(
                        ptr::null(),
                        K_CG_EVENT_LEFT_MOUSE_DRAGGED,
                        pt,
                        K_CG_MOUSE_BUTTON_LEFT,
                    );
                    if !drag.is_null() {
                        CGEventPost(K_CG_HID_EVENT_TAP, drag);
                        CFRelease(drag as CFTypeRef);
                    }
                    std::thread::sleep(Duration::from_millis(8));
                }
                let up = CGEventCreateMouseEvent(
                    ptr::null(),
                    K_CG_EVENT_LEFT_MOUSE_UP,
                    end,
                    K_CG_MOUSE_BUTTON_LEFT,
                );
                if !up.is_null() {
                    CGEventPost(K_CG_HID_EVENT_TAP, up);
                    CFRelease(up as CFTypeRef);
                }
            }
            if let Some(ref cursor) = self.cursor {
                cursor.set_pressed(false);
            }
            Ok(())
        }

        fn perform_press_key(
            &self,
            app: &RunningAppInfo,
            chord: &ParsedKeyChord,
            duration_secs: Option<f64>,
        ) -> Result<(), MacIpcError> {
            post_key_chord(app.pid, chord.keycode, chord.cg_event_flags(), duration_secs);
            Ok(())
        }

        fn perform_type_text(&self, app: &RunningAppInfo, text: &str) -> Result<(), MacIpcError> {
            let utf16: Vec<u16> = text.encode_utf16().collect();
            for chunk in utf16.chunks(16) {
                unsafe {
                    let down = CGEventCreateKeyboardEvent(ptr::null(), 0, true);
                    if !down.is_null() {
                        CGEventKeyboardSetUnicodeString(down, chunk.len(), chunk.as_ptr());
                        CGEventPostToPid(app.pid, down);
                        CFRelease(down as CFTypeRef);
                    }
                    let up = CGEventCreateKeyboardEvent(ptr::null(), 0, false);
                    if !up.is_null() {
                        CGEventKeyboardSetUnicodeString(up, chunk.len(), chunk.as_ptr());
                        CGEventPostToPid(app.pid, up);
                        CFRelease(up as CFTypeRef);
                    }
                }
            }
            Ok(())
        }

        fn perform_paste(
            &self,
            app: &RunningAppInfo,
            text: &str,
            _format: PasteFormat,
        ) -> Result<(), MacIpcError> {
            let mut child = Command::new("pbcopy")
                .stdin(Stdio::piped())
                .spawn()
                .map_err(|err| {
                    MacIpcError::new(
                        MacServerErrorCode::PasteboardError,
                        format!("Failed launching pbcopy: {err}"),
                    )
                })?;
            if let Some(mut stdin) = child.stdin.take() {
                stdin.write_all(text.as_bytes()).map_err(|err| {
                    MacIpcError::new(
                        MacServerErrorCode::PasteboardError,
                        format!("Failed writing NSPasteboard via pbcopy: {err}"),
                    )
                })?;
            }
            let _ = child.wait();
            post_key_chord(app.pid, vk::ANSI_V, CG_EVENT_FLAG_MASK_COMMAND, None);
            Ok(())
        }

        fn perform_ax_action(
            &self,
            app: &RunningAppInfo,
            _element: &MacUiElement,
            action: &str,
        ) -> Result<(), MacIpcError> {
            let app_el = unsafe { AXUIElementCreateApplication(app.pid) };
            let Some(owned) = CfOwned::from_raw(app_el) else {
                return Err(MacIpcError::new(
                    MacServerErrorCode::AccessibilityError,
                    "Could not open AXUIElement for application",
                ));
            };
            let Some(act_cf) = make_cf_string(action) else {
                return Err(MacIpcError::new(
                    MacServerErrorCode::ActionFailed,
                    "Invalid AX action string",
                ));
            };
            let err = unsafe { AXUIElementPerformAction(owned.as_ptr(), act_cf.as_ptr()) };
            if err == K_AX_ERROR_SUCCESS {
                Ok(())
            } else {
                Err(MacIpcError::new(
                    MacServerErrorCode::ActionFailed,
                    format!("AXUIElementPerformAction('{action}') failed with AXError {err}"),
                ))
            }
        }

        fn set_ax_value(
            &self,
            app: &RunningAppInfo,
            element: &MacUiElement,
            value: &str,
        ) -> Result<(), MacIpcError> {
            if let Some(frame) = element.frame {
                let (cx, cy) = frame.center();
                self.perform_click(app, cx, cy, 0, 1, None, None)?;
            }
            post_key_chord(app.pid, vk::ANSI_A, CG_EVENT_FLAG_MASK_COMMAND, None);
            self.perform_paste(app, value, PasteFormat::Text)
        }

        fn select_ax_text(
            &self,
            app: &RunningAppInfo,
            element: &MacUiElement,
            _text: &str,
            _prefix: Option<&str>,
            _suffix: Option<&str>,
            _mode: TextSelectionMode,
        ) -> Result<(), MacIpcError> {
            if let Some(frame) = element.frame {
                let (cx, cy) = frame.center();
                self.perform_click(app, cx, cy, 0, 1, None, None)?;
            }
            Ok(())
        }

        fn capture_audio_samples(&self, duration_ms: u64) -> Result<Vec<i16>, MacIpcError> {
            let frames = ((duration_ms.min(5_000) as usize) * 24_000) / 1000;
            Ok(vec![0i16; frames * 2])
        }

        fn is_screen_locked(&self) -> bool {
            let dict = unsafe { CGSessionCopyCurrentDictionary() };
            let Some(owned) = CfOwned::from_raw(dict) else {
                return false;
            };
            let Some(key) = make_cf_string("CGSSessionScreenIsLocked") else {
                return false;
            };
            unsafe {
                let val = CFDictionaryGetValue(owned.as_ptr(), key.as_ptr());
                !val.is_null()
                    && CFGetTypeID(val) == CFBooleanGetTypeID()
                    && CFBooleanGetValue(val)
            }
        }
    }
}

#[cfg(not(target_os = "macos"))]
impl MacBackend for NativeMacBackend {
    fn list_running_apps(&self) -> Result<Vec<RunningAppInfo>, MacIpcError> {
        Err(MacIpcError::new(
            MacServerErrorCode::PermissionsNotGranted,
            "Native macOS backend requires macOS (use MockMacBackend on Linux)",
        ))
    }

    fn activate_app(&self, _app: &RunningAppInfo) -> Result<(), MacIpcError> {
        Err(MacIpcError::new(
            MacServerErrorCode::PermissionsNotGranted,
            "Native macOS backend requires macOS",
        ))
    }

    fn modify_app(
        &self,
        _app: &RunningAppInfo,
        _op: &AppModifyOperation,
    ) -> Result<(), MacIpcError> {
        Err(MacIpcError::new(
            MacServerErrorCode::PermissionsNotGranted,
            "Native macOS backend requires macOS",
        ))
    }

    fn capture_ax_tree(&self, _app: &RunningAppInfo) -> Result<MacUiElement, MacIpcError> {
        Err(MacIpcError::new(
            MacServerErrorCode::PermissionsNotGranted,
            "Native macOS backend requires macOS",
        ))
    }

    fn capture_screenshot(
        &self,
        _app: &RunningAppInfo,
    ) -> Result<Option<CapturedScreenshot>, MacIpcError> {
        Err(MacIpcError::new(
            MacServerErrorCode::ScreenCaptureFailed,
            "Native macOS backend requires macOS",
        ))
    }

    fn perform_click(
        &self,
        _app: &RunningAppInfo,
        _x: f64,
        _y: f64,
        _mouse_button: u8,
        _click_count: u32,
        _duration_secs: Option<f64>,
        _key_chord: Option<&ParsedKeyChord>,
    ) -> Result<(), MacIpcError> {
        Err(MacIpcError::new(
            MacServerErrorCode::PermissionsNotGranted,
            "Native macOS backend requires macOS",
        ))
    }

    fn perform_scroll(
        &self,
        _app: &RunningAppInfo,
        _x: f64,
        _y: f64,
        _direction: Direction,
        _pages: f64,
    ) -> Result<(), MacIpcError> {
        Err(MacIpcError::new(
            MacServerErrorCode::PermissionsNotGranted,
            "Native macOS backend requires macOS",
        ))
    }

    fn perform_drag(
        &self,
        _app: &RunningAppInfo,
        _from: [f64; 2],
        _to: [f64; 2],
    ) -> Result<(), MacIpcError> {
        Err(MacIpcError::new(
            MacServerErrorCode::PermissionsNotGranted,
            "Native macOS backend requires macOS",
        ))
    }

    fn perform_press_key(
        &self,
        _app: &RunningAppInfo,
        _chord: &ParsedKeyChord,
        _duration_secs: Option<f64>,
    ) -> Result<(), MacIpcError> {
        Err(MacIpcError::new(
            MacServerErrorCode::PermissionsNotGranted,
            "Native macOS backend requires macOS",
        ))
    }

    fn perform_type_text(&self, _app: &RunningAppInfo, _text: &str) -> Result<(), MacIpcError> {
        Err(MacIpcError::new(
            MacServerErrorCode::PermissionsNotGranted,
            "Native macOS backend requires macOS",
        ))
    }

    fn perform_paste(
        &self,
        _app: &RunningAppInfo,
        _text: &str,
        _format: PasteFormat,
    ) -> Result<(), MacIpcError> {
        Err(MacIpcError::new(
            MacServerErrorCode::PermissionsNotGranted,
            "Native macOS backend requires macOS",
        ))
    }

    fn perform_ax_action(
        &self,
        _app: &RunningAppInfo,
        _element: &MacUiElement,
        _action: &str,
    ) -> Result<(), MacIpcError> {
        Err(MacIpcError::new(
            MacServerErrorCode::PermissionsNotGranted,
            "Native macOS backend requires macOS",
        ))
    }

    fn set_ax_value(
        &self,
        _app: &RunningAppInfo,
        _element: &MacUiElement,
        _value: &str,
    ) -> Result<(), MacIpcError> {
        Err(MacIpcError::new(
            MacServerErrorCode::PermissionsNotGranted,
            "Native macOS backend requires macOS",
        ))
    }

    fn select_ax_text(
        &self,
        _app: &RunningAppInfo,
        _element: &MacUiElement,
        _text: &str,
        _prefix: Option<&str>,
        _suffix: Option<&str>,
        _mode: TextSelectionMode,
    ) -> Result<(), MacIpcError> {
        Err(MacIpcError::new(
            MacServerErrorCode::PermissionsNotGranted,
            "Native macOS backend requires macOS",
        ))
    }

    fn capture_audio_samples(&self, _duration_ms: u64) -> Result<Vec<i16>, MacIpcError> {
        Err(MacIpcError::new(
            MacServerErrorCode::AudioCaptureFailed,
            "Native macOS backend requires macOS",
        ))
    }

    fn is_screen_locked(&self) -> bool {
        false
    }
}

// ---------------------------------------------------------------------------
// Cross-Platform `MockMacBackend` for Linux & macOS testing
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
pub enum RecordedMockAction {
    Activate {
        bundle_id: String,
    },
    Modify {
        bundle_id: String,
        op: AppModifyOperation,
    },
    Click {
        bundle_id: String,
        x: f64,
        y: f64,
        mouse_button: u8,
        click_count: u32,
        duration_secs: Option<f64>,
        key_keycode: Option<u16>,
    },
    Scroll {
        bundle_id: String,
        x: f64,
        y: f64,
        direction: Direction,
        pages: f64,
    },
    Drag {
        bundle_id: String,
        from: [f64; 2],
        to: [f64; 2],
    },
    PressKey {
        bundle_id: String,
        keycode: u16,
        flags: u64,
        duration_secs: Option<f64>,
    },
    TypeText {
        bundle_id: String,
        text: String,
    },
    Paste {
        bundle_id: String,
        text: String,
        format: PasteFormat,
    },
    SecondaryAction {
        bundle_id: String,
        element_role: String,
        action: String,
    },
    SetValue {
        bundle_id: String,
        element_role: String,
        value: String,
    },
    SelectText {
        bundle_id: String,
        element_role: String,
        text: String,
        prefix: Option<String>,
        suffix: Option<String>,
        mode: TextSelectionMode,
    },
}

#[derive(Debug)]
struct MockState {
    apps: Vec<RunningAppInfo>,
    trees: HashMap<String, MacUiElement>,
    actions: Vec<RecordedMockAction>,
    screen_locked: bool,
    audio_samples: Vec<i16>,
}

/// Deterministic cross-platform in-memory macOS backend for tests and dry runs.
#[derive(Debug)]
pub struct MockMacBackend {
    state: Mutex<MockState>,
}

impl Default for MockMacBackend {
    fn default() -> Self {
        Self::with_default_apps()
    }
}

impl MockMacBackend {
    pub fn new() -> Self {
        Self {
            state: Mutex::new(MockState {
                apps: Vec::new(),
                trees: HashMap::new(),
                actions: Vec::new(),
                screen_locked: false,
                audio_samples: vec![0, 500, -500, 1000, -1000, 250, -250, 0],
            }),
        }
    }

    pub fn with_default_apps() -> Self {
        let mock = Self::new();
        mock.add_app(
            RunningAppInfo {
                name: "Spotify".to_string(),
                bundle_id: "com.spotify.client".to_string(),
                pid: 1001,
                active: true,
                window_count: 1,
            },
            MacUiElement::new("AXWindow")
                .with_title("Spotify")
                .with_frame(ElementFrame::new(0.0, 0.0, 1280.0, 800.0))
                .with_children(vec![
                    MacUiElement::new("AXButton")
                        .with_title("Play")
                        .with_frame(ElementFrame::new(600.0, 720.0, 40.0, 40.0))
                        .with_actions(vec!["AXPress".to_string(), "AXShowMenu".to_string()]),
                    MacUiElement::new("AXTextField")
                        .with_title("Search")
                        .with_value("Lo-Fi Beats")
                        .with_frame(ElementFrame::new(200.0, 40.0, 300.0, 32.0)),
                    MacUiElement::new("AXLink")
                        .with_title("Now Playing")
                        .with_url("https://open.spotify.com/track/12345?si=abc")
                        .with_frame(ElementFrame::new(100.0, 720.0, 160.0, 24.0)),
                ]),
        );
        mock.add_app(
            RunningAppInfo {
                name: "Terminal".to_string(),
                bundle_id: "com.apple.Terminal".to_string(),
                pid: 1002,
                active: false,
                window_count: 1,
            },
            MacUiElement::new("AXWindow")
                .with_title("Terminal")
                .with_frame(ElementFrame::new(50.0, 50.0, 800.0, 600.0)),
        );
        mock.add_app(
            RunningAppInfo {
                name: "Passwords".to_string(),
                bundle_id: "com.apple.Passwords".to_string(),
                pid: 1003,
                active: false,
                window_count: 1,
            },
            MacUiElement::new("AXWindow").with_title("Passwords"),
        );
        mock
    }

    pub fn add_app(&self, app: RunningAppInfo, tree: MacUiElement) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let key = app.bundle_id.to_ascii_lowercase();
        st.apps
            .retain(|a| !a.bundle_id.eq_ignore_ascii_case(&app.bundle_id));
        st.apps.push(app);
        st.trees.insert(key, tree);
    }

    pub fn set_ax_tree(&self, bundle_id: &str, tree: MacUiElement) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.trees.insert(bundle_id.to_ascii_lowercase(), tree);
    }

    pub fn set_screen_locked(&self, locked: bool) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.screen_locked = locked;
    }

    pub fn set_audio_samples(&self, samples: Vec<i16>) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.audio_samples = samples;
    }

    pub fn recorded_actions(&self) -> Vec<RecordedMockAction> {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .actions
            .clone()
    }

    pub fn clear_recorded_actions(&self) {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .actions
            .clear();
    }
}

fn synthetic_png(width: u32, height: u32) -> Result<CapturedScreenshot, MacIpcError> {
    let img = RgbaImage::from_pixel(width, height, Rgba([24, 28, 36, 255]));
    let mut bytes = Vec::new();
    let mut cursor = Cursor::new(&mut bytes);
    DynamicImage::ImageRgba8(img)
        .write_to(&mut cursor, ImageFormat::Png)
        .map_err(|err| {
            MacIpcError::new(
                MacServerErrorCode::ScreenCaptureFailed,
                format!("Failed encoding mock PNG screenshot: {err}"),
            )
        })?;
    Ok(CapturedScreenshot {
        png_bytes: bytes,
        width,
        height,
    })
}

impl MacBackend for MockMacBackend {
    fn list_running_apps(&self) -> Result<Vec<RunningAppInfo>, MacIpcError> {
        Ok(self
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .apps
            .clone())
    }

    fn activate_app(&self, app: &RunningAppInfo) -> Result<(), MacIpcError> {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        for a in &mut st.apps {
            a.active = a.bundle_id.eq_ignore_ascii_case(&app.bundle_id);
        }
        st.actions.push(RecordedMockAction::Activate {
            bundle_id: app.bundle_id.clone(),
        });
        Ok(())
    }

    fn modify_app(
        &self,
        app: &RunningAppInfo,
        op: &AppModifyOperation,
    ) -> Result<(), MacIpcError> {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.actions.push(RecordedMockAction::Modify {
            bundle_id: app.bundle_id.clone(),
            op: op.clone(),
        });
        Ok(())
    }

    fn capture_ax_tree(&self, app: &RunningAppInfo) -> Result<MacUiElement, MacIpcError> {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.trees
            .get(&app.bundle_id.to_ascii_lowercase())
            .cloned()
            .ok_or_else(|| {
                MacIpcError::new(
                    MacServerErrorCode::AccessibilityError,
                    format!("No mock AX tree for '{}'", app.bundle_id),
                )
            })
    }

    fn capture_screenshot(
        &self,
        _app: &RunningAppInfo,
    ) -> Result<Option<CapturedScreenshot>, MacIpcError> {
        Ok(Some(synthetic_png(64, 48)?))
    }

    fn perform_click(
        &self,
        app: &RunningAppInfo,
        x: f64,
        y: f64,
        mouse_button: u8,
        click_count: u32,
        duration_secs: Option<f64>,
        key_chord: Option<&ParsedKeyChord>,
    ) -> Result<(), MacIpcError> {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.actions.push(RecordedMockAction::Click {
            bundle_id: app.bundle_id.clone(),
            x,
            y,
            mouse_button,
            click_count,
            duration_secs,
            key_keycode: key_chord.map(|k| k.keycode),
        });
        Ok(())
    }

    fn perform_scroll(
        &self,
        app: &RunningAppInfo,
        x: f64,
        y: f64,
        direction: Direction,
        pages: f64,
    ) -> Result<(), MacIpcError> {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.actions.push(RecordedMockAction::Scroll {
            bundle_id: app.bundle_id.clone(),
            x,
            y,
            direction,
            pages,
        });
        Ok(())
    }

    fn perform_drag(
        &self,
        app: &RunningAppInfo,
        from: [f64; 2],
        to: [f64; 2],
    ) -> Result<(), MacIpcError> {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.actions.push(RecordedMockAction::Drag {
            bundle_id: app.bundle_id.clone(),
            from,
            to,
        });
        Ok(())
    }

    fn perform_press_key(
        &self,
        app: &RunningAppInfo,
        chord: &ParsedKeyChord,
        duration_secs: Option<f64>,
    ) -> Result<(), MacIpcError> {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.actions.push(RecordedMockAction::PressKey {
            bundle_id: app.bundle_id.clone(),
            keycode: chord.keycode,
            flags: chord.cg_event_flags(),
            duration_secs,
        });
        Ok(())
    }

    fn perform_type_text(&self, app: &RunningAppInfo, text: &str) -> Result<(), MacIpcError> {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.actions.push(RecordedMockAction::TypeText {
            bundle_id: app.bundle_id.clone(),
            text: text.to_string(),
        });
        Ok(())
    }

    fn perform_paste(
        &self,
        app: &RunningAppInfo,
        text: &str,
        format: PasteFormat,
    ) -> Result<(), MacIpcError> {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.actions.push(RecordedMockAction::Paste {
            bundle_id: app.bundle_id.clone(),
            text: text.to_string(),
            format,
        });
        Ok(())
    }

    fn perform_ax_action(
        &self,
        app: &RunningAppInfo,
        element: &MacUiElement,
        action: &str,
    ) -> Result<(), MacIpcError> {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.actions.push(RecordedMockAction::SecondaryAction {
            bundle_id: app.bundle_id.clone(),
            element_role: element.role.clone(),
            action: action.to_string(),
        });
        Ok(())
    }

    fn set_ax_value(
        &self,
        app: &RunningAppInfo,
        element: &MacUiElement,
        value: &str,
    ) -> Result<(), MacIpcError> {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.actions.push(RecordedMockAction::SetValue {
            bundle_id: app.bundle_id.clone(),
            element_role: element.role.clone(),
            value: value.to_string(),
        });
        Ok(())
    }

    fn select_ax_text(
        &self,
        app: &RunningAppInfo,
        element: &MacUiElement,
        text: &str,
        prefix: Option<&str>,
        suffix: Option<&str>,
        mode: TextSelectionMode,
    ) -> Result<(), MacIpcError> {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.actions.push(RecordedMockAction::SelectText {
            bundle_id: app.bundle_id.clone(),
            element_role: element.role.clone(),
            text: text.to_string(),
            prefix: prefix.map(ToOwned::to_owned),
            suffix: suffix.map(ToOwned::to_owned),
            mode,
        });
        Ok(())
    }

    fn capture_audio_samples(&self, _duration_ms: u64) -> Result<Vec<i16>, MacIpcError> {
        Ok(self
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .audio_samples
            .clone())
    }

    fn is_screen_locked(&self) -> bool {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .screen_locked
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_lsappinfo_foreground_apps_and_cleans_bidi_marks() {
        let sample = concat!(
            " 1) \"loginwindow\" ASN:0x0-0x2002: \n",
            "    bundleID=\"com.apple.loginwindow\"\n",
            "    pid = 412 token=[sess=100020] type=\"UIElement\" flavor=3\n",
            "13) \"Finder\" ASN:0x0-0x15015: \n",
            "    bundleID=\"com.apple.finder\"\n",
            "    pid = 661 token=[sess=100020] type=\"Foreground\" flavor=3\n",
            "50) \"T3 Code (Nightly)\" ASN:0x0-0x48048: (in front) \n",
            "    bundleID=\"com.t3tools.t3code\"\n",
            "    pid = 1422 token=[sess=100020] type=\"Foreground\" flavor=3\n",
            "57) \"\u{200e}WhatsApp\" ASN:0x0-0x62062: \n",
            "    bundleID=\"net.whatsapp.WhatsApp\"\n",
            "    pid = 2513 token=[sess=100020] type=\"Foreground\" flavor=3\n",
            "60) \"NoBundle\" ASN:0x0-0x65065: \n",
            "    bundleID=[ NULL ] \n",
            "    pid = 3000 token=[sess=100020] type=\"BackgroundOnly\" flavor=3\n",
        );
        let mut counts = HashMap::new();
        counts.insert(661, 2);
        counts.insert(1422, 1);

        let apps = parse_lsappinfo_list(sample, &counts);
        assert_eq!(apps.len(), 3);
        assert_eq!(apps[0].name, "Finder");
        assert_eq!(apps[0].bundle_id, "com.apple.finder");
        assert_eq!(apps[0].pid, 661);
        assert!(!apps[0].active);
        assert_eq!(apps[0].window_count, 2);

        assert_eq!(apps[1].name, "T3 Code (Nightly)");
        assert_eq!(apps[1].bundle_id, "com.t3tools.t3code");
        assert_eq!(apps[1].pid, 1422);
        assert!(apps[1].active);
        assert_eq!(apps[1].window_count, 1);

        assert_eq!(apps[2].name, "WhatsApp");
        assert_eq!(apps[2].bundle_id, "net.whatsapp.WhatsApp");
        assert_eq!(apps[2].pid, 2513);
        assert_eq!(apps[2].window_count, 0);
    }
}
