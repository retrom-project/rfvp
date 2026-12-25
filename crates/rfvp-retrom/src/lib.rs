//! Retrom browser WASM runtime host for `rfvp` (FAVORITE FVP engine).
//!
//! Runs inside a dedicated Web Worker with:
//! - Bounded synchronous Range Content I/O over SharedArrayBuffer (`rfvpReadAt`)
//! - Native save overlay (`save/rfvp_s000.bin..rfvp_s999.bin` + `save/rfvp_global.bin`) synced
//!   to Retrom `GAME_SAVE`
//! - Hardware WebGL2 (`wgpu` on `OffscreenCanvas`) with automatic fallback to fast scanline CPU
//!   software rendering (`SoftRenderer`)
//! - Pure-Rust incremental streaming audio mixer (`symphonia`) bridged to an AudioWorklet
//! - Self-drawn in-canvas modals for `ExitDialog` & legacy `SaveFile`/`LoadFile` (zero browser
//!   `alert`/`prompt`/`confirm`)

pub mod audio;
pub mod overlay;
pub mod present;
pub mod vfs;

use std::sync::Arc;

use anyhow::Result;
use js_sys::{Array, Uint8Array};
use rfvp::font::Font;
use rfvp::host_api::{RfvpStorage, WallTime};
use rfvp::rfvp_audio::AudioManager;
use rfvp::script::global::GLOBAL;
use rfvp::script::parser::Parser;
use rfvp::subsystem::anzu_scene::AnzuScene;
use rfvp::subsystem::components::syscalls::legacy::{
    legacy_save_load_menu_enabled, legacy_save_load_menu_visible, reset_legacy_ui_state,
    take_pending_save_load_request,
};
use rfvp::subsystem::components::syscalls::utils::take_pending_exit_dialog_request;
use rfvp::subsystem::global_savedata::{save_global_savedata_v1, try_load_global_savedata_v1};
use rfvp::subsystem::resources::input_manager::KeyCode as FvpKeyCode;
use rfvp::subsystem::resources::motion_manager::DissolveType;
use rfvp::subsystem::resources::thread_manager::ThreadManager;
use rfvp::subsystem::resources::vfs::Vfs;
use rfvp::subsystem::resources::window::Window as EngineWindow;
use rfvp::subsystem::save_state::SaveStateSnapshotV1;
use rfvp::subsystem::world::GameData;
use rfvp::text_hook::TextHook;
use rfvp::vm_runner::VmRunner;
use wasm_bindgen::prelude::*;

use crate::audio::WebAudioBackend;
use crate::overlay::{ExitConfirmModal, ExitOutcome, LegacyMenuBar, LegacySaveLoadModal};
use crate::present::WebPresenter;
use crate::vfs::{
    parse_uif_config, select_script, RemoteReader, RemoteStorage, SaveOverlayStorage,
    WasmRemoteReader,
};

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(js_name = rfvpWallTime)]
    fn js_wall_time() -> js_sys::Uint16Array;
}

#[cfg(target_arch = "wasm32")]
fn current_wall_time() -> WallTime {
    let arr = js_wall_time();
    if arr.length() >= 6 {
        let mut buf = [0u16; 6];
        arr.copy_to(&mut buf);
        WallTime {
            year: buf[0],
            month: buf[1] as u8,
            day: buf[2] as u8,
            day_of_week: buf[3] as u8,
            hour: buf[4] as u8,
            minute: buf[5] as u8,
        }
    } else {
        WallTime {
            year: 2026,
            month: 1,
            day: 1,
            day_of_week: 4,
            hour: 0,
            minute: 0,
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn current_wall_time() -> WallTime {
    WallTime {
        year: 2026,
        month: 1,
        day: 1,
        day_of_week: 4,
        hour: 0,
        minute: 0,
    }
}

pub fn map_dom_key(code: &str) -> Option<FvpKeyCode> {
    match code {
        "ShiftLeft" | "ShiftRight" => Some(FvpKeyCode::Shift),
        "ControlLeft" | "ControlRight" => Some(FvpKeyCode::Ctrl),
        "Escape" => Some(FvpKeyCode::Esc),
        "Enter" | "NumpadEnter" => Some(FvpKeyCode::Enter),
        "Space" => Some(FvpKeyCode::Space),
        "ArrowUp" => Some(FvpKeyCode::UpArrow),
        "ArrowDown" => Some(FvpKeyCode::DownArrow),
        "ArrowLeft" => Some(FvpKeyCode::LeftArrow),
        "ArrowRight" => Some(FvpKeyCode::RightArrow),
        "Tab" => Some(FvpKeyCode::Tab),
        "F1" => Some(FvpKeyCode::F1),
        "F2" => Some(FvpKeyCode::F2),
        "F3" => Some(FvpKeyCode::F3),
        "F4" => Some(FvpKeyCode::F4),
        "F5" => Some(FvpKeyCode::F5),
        "F6" => Some(FvpKeyCode::F6),
        "F7" => Some(FvpKeyCode::F7),
        "F8" => Some(FvpKeyCode::F8),
        "F9" => Some(FvpKeyCode::F9),
        "F10" => Some(FvpKeyCode::F10),
        "F11" => Some(FvpKeyCode::F11),
        "F12" => Some(FvpKeyCode::F12),
        _ => None,
    }
}

pub struct RfvpSession {
    game_data: Box<GameData>,
    parser: Parser,
    vm: VmRunner,
    scene: AnzuScene,
    audio: WebAudioBackend,
    presenter: WebPresenter,
    exit_modal: ExitConfirmModal,
    legacy_modal: LegacySaveLoadModal,
    legacy_bar: LegacyMenuBar,
    builtin_exit_ui_enabled: bool,
    last_now_ms: Option<f64>,
    paused: bool,
    exited: bool,
    last_dissolve_type: DissolveType,
    last_dissolve2_transitioning: bool,
    cursor_x: i32,
    cursor_y: i32,
    pressed_keys: Vec<FvpKeyCode>,
    pressed_mouse: [bool; 2],
    last_global_save_hash: Option<u64>,
}

fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

impl RfvpSession {
    #[allow(clippy::too_many_arguments)]
    pub fn create(
        files: Vec<(String, u64)>,
        restored_saves: Vec<(String, Vec<u8>)>,
        font_bytes: Vec<u8>,
        text_encoding: &str,
        sample_rate: u32,
        reader: Arc<dyn RemoteReader>,
        save_storage: Arc<SaveOverlayStorage>,
        text_hook_bytes: Option<Vec<u8>>,
        #[cfg(target_arch = "wasm32")] canvas: JsValue,
    ) -> Result<Self> {
        let default_font = Font::from_vec(font_bytes)
            .map_err(|e| anyhow::anyhow!("invalid default font bytes: {e}"))?;
        let text_hook = match text_hook_bytes {
            Some(bytes) if !bytes.is_empty() => {
                Some(Arc::new(TextHook::parse(&bytes).map_err(|e| {
                    anyhow::anyhow!("invalid RTXTTHK1 text hook payload: {e}")
                })?))
            }
            _ => None,
        };
        reset_legacy_ui_state();

        let storage = Arc::new(RemoteStorage::new(files, reader));
        let selected = select_script(&storage, text_encoding)?;
        let normalized_enc = text_encoding.trim().to_ascii_lowercase();
        let explicit_encoding = !matches!(normalized_enc.as_str(), "" | "auto");
        let explicit_sjis = matches!(
            normalized_enc.as_str(),
            "cp932" | "sjis" | "shiftjis" | "shift_jis" | "shift-jis"
        );
        let uif_config = if !explicit_sjis {
            storage
                .read("uif_config.json")
                .ok()
                .and_then(|bytes| parse_uif_config(&bytes))
        } else {
            None
        };
        let script_nls = if !explicit_encoding {
            uif_config
                .as_ref()
                .and_then(|cfg| cfg.codepage_nls)
                .unwrap_or(selected.nls)
        } else {
            selected.nls
        };
        let mut parser = Parser::from_bytes(selected.bytes, script_nls)?;
        let size = parser.get_screen_size();

        let overlay_nls = match normalized_enc.as_str() {
            "utf8" | "utf-8" => rfvp::script::parser::Nls::UTF8,
            _ => rfvp::script::parser::Nls::GBK,
        };
        let mut save_nls = script_nls;
        if !explicit_sjis {
            if let Ok(patch_bytes) = storage.read("patch.dat") {
                if let Ok(count) = parser.apply_string_patch_dat(&patch_bytes, overlay_nls) {
                    if count > 0 {
                        save_nls = overlay_nls;
                    }
                }
            }
        }

        let mut vfs = Vfs::from_dir(script_nls, storage.clone())?;
        vfs.set_patch_overlay_enabled(!explicit_sjis);

        let entry_point = parser.get_entry_point();
        let non_volatile = parser.get_non_volatile_global_count();
        let volatile = parser.get_volatile_global_count();
        GLOBAL.lock().unwrap().init_with(non_volatile, volatile);

        let audio = WebAudioBackend::new(sample_rate);
        let audio_manager = Arc::new(AudioManager::with_backend(Box::new(audio.clone())));

        let mut game_data = Box::new(GameData::default());
        game_data.set_audio_manager(audio_manager);
        game_data.set_vfs(vfs);
        game_data.set_nls(save_nls);
        game_data.set_can_fullscreen(false);
        game_data.set_window(EngineWindow::new(size, 1.0));
        game_data.motion_manager_mut().text_manager_mut().set_hidpi_enabled(false);
        if let Some(cfg) = uif_config {
            game_data
                .motion_manager_mut()
                .text_manager_mut()
                .set_display_char_map(cfg.replace_chars);
        }
        game_data.fontface_manager_mut().set_default_font(default_font.clone());
        // Load bundled game fonts up to 32 MiB so Pan-CJK faces (e.g. SourceHanSans /
        // NotoSansSC, typically 8-17 MiB) are available for SC coverage probing and
        // rendering while still bounding cold ON_DEMAND launch transfers.
        const MAX_BUNDLED_GAME_FONT_BYTES: u64 = 32 * 1024 * 1024;
        for dir in ["font", "fonts"] {
            if let Ok(names) = storage.list(dir) {
                for name in names {
                    let lower = name.to_ascii_lowercase();
                    if !(lower.ends_with(".ttf")
                        || lower.ends_with(".otf")
                        || lower.ends_with(".ttc"))
                    {
                        continue;
                    }
                    let rel = format!("{dir}/{name}");
                    if storage
                        .entry_size(&rel)
                        .is_some_and(|size| size > 0 && size <= MAX_BUNDLED_GAME_FONT_BYTES)
                    {
                        if let Ok(bytes) = storage.read(&rel) {
                            game_data.fontface_manager_mut().add_font_bytes(&name, bytes);
                        }
                    }
                }
            }
        }
        let _ = game_data.fontface_manager_mut().init_fontface();
        if let Some(hook) = text_hook {
            let prefer_default = hook.font_priority();
            game_data
                .fontface_manager_mut()
                .set_prefer_default_font(prefer_default);
            game_data.set_text_hook(Some(hook));
        }

        game_data
            .save_manager_mut()
            .set_storage(Some(save_storage));
        let _ = try_load_global_savedata_v1(&mut game_data);
        let _ = game_data.save_manager_mut().refresh_all_savedata(save_nls);

        let builtin_exit_ui_enabled = parser
            .get_all_syscalls()
            .values()
            .any(|sc| sc.name == "ConfigEtc");

        let mut tm = ThreadManager::new();
        tm.start_main(entry_point);
        let vm = VmRunner::new(tm);

        let _ = restored_saves;

        #[cfg(target_arch = "wasm32")]
        let presenter = WebPresenter::new(size, canvas);
        #[cfg(not(target_arch = "wasm32"))]
        let presenter = WebPresenter::new(size);

        Ok(Self {
            game_data,
            parser,
            vm,
            scene: AnzuScene::new(),
            audio,
            presenter,
            exit_modal: ExitConfirmModal::new(default_font.clone()),
            legacy_modal: LegacySaveLoadModal::new(default_font.clone()),
            legacy_bar: LegacyMenuBar::new(default_font),
            builtin_exit_ui_enabled,
            last_now_ms: None,
            paused: false,
            exited: false,
            last_dissolve_type: DissolveType::None,
            last_dissolve2_transitioning: false,
            cursor_x: 0,
            cursor_y: 0,
            pressed_keys: Vec::new(),
            pressed_mouse: [false; 2],
            last_global_save_hash: None,
        })
    }

    pub fn width(&self) -> u32 {
        self.presenter.width()
    }

    pub fn height(&self) -> u32 {
        self.presenter.height()
    }

    pub fn uses_gpu(&self) -> bool {
        self.presenter.uses_gpu()
    }

    pub fn frame_seq(&self) -> u32 {
        self.presenter.frame_seq()
    }

    pub fn present_pixels(&self) -> &[u8] {
        self.presenter.present_pixels()
    }

    pub fn is_gpu_context_lost(&self) -> bool {
        self.presenter.is_gpu_context_lost()
    }

    pub fn on_gpu_context_lost(&mut self) {
        self.presenter.on_gpu_context_lost();
    }

    #[cfg(target_arch = "wasm32")]
    pub fn recover_gpu_context(&mut self, canvas: JsValue) -> bool {
        self.presenter.recover_gpu_context(canvas)
    }

    pub fn render_audio(&self, out: &mut [f32]) {
        self.audio.render_audio(out);
    }

    pub fn pause(&mut self) {
        self.paused = true;
        self.last_now_ms = None;
        self.audio.set_paused(true);
        self.release_all_inputs();
    }

    pub fn resume(&mut self) {
        self.paused = false;
        self.last_now_ms = None;
        self.audio.set_paused(false);
    }

    pub fn flush_global_save(&mut self) {
        if let Ok(bytes) = rfvp::subsystem::global_savedata::encode_global_savedata_v1(&self.game_data)
        {
            let hash = fnv1a(&bytes);
            if self.last_global_save_hash != Some(hash) {
                if save_global_savedata_v1(&self.game_data).is_ok() {
                    self.last_global_save_hash = Some(hash);
                }
            }
        }
    }

    fn legacy_bar_visible(&self) -> bool {
        legacy_save_load_menu_enabled()
            && !self.exit_modal.is_active()
            && !self.legacy_modal.is_active()
            && !self.game_data.video_manager().is_modal_active()
    }

    pub fn set_cursor(&mut self, x: i32, y: i32, inside: bool) {
        let w = self.width().max(1) as i32;
        let h = self.height().max(1) as i32;
        let cx = x.clamp(0, w - 1);
        let cy = y.clamp(0, h - 1);
        self.cursor_x = cx;
        self.cursor_y = cy;
        if self.exit_modal.handle_cursor(cx, cy, (self.width(), self.height())) {
            return;
        }
        if self.legacy_modal.handle_cursor(cx, cy, (self.width(), self.height())) {
            return;
        }
        let bar_visible = self.legacy_bar_visible();
        self.legacy_bar.handle_cursor(cx, cy, bar_visible);
        self.game_data.inputs_manager_mut().notify_mouse_move(cx, cy);
        self.game_data.inputs_manager_mut().set_mouse_in(inside);
    }

    pub fn set_cursor_leave(&mut self) {
        self.legacy_bar.clear_state();
        self.game_data.inputs_manager_mut().set_mouse_in(false);
    }

    pub fn set_pointer_button(&mut self, button: i32, pressed: bool) {
        let size = (self.width(), self.height());
        if self.exit_modal.handle_pointer(button, pressed, self.cursor_x, self.cursor_y, size) {
            if let Some(outcome) = self.exit_modal.take_outcome() {
                self.apply_exit_outcome(outcome);
            }
            return;
        }
        if self.legacy_modal.handle_pointer(
            button,
            pressed,
            self.cursor_x,
            self.cursor_y,
            size,
            &mut self.game_data,
        ) {
            return;
        }
        let bar_visible = self.legacy_bar_visible();
        let (consumed, req) =
            self.legacy_bar
                .handle_pointer(button, pressed, self.cursor_x, self.cursor_y, bar_visible);
        if let Some(req) = req {
            self.legacy_modal.open(req, &mut self.game_data);
            return;
        }
        if consumed {
            return;
        }
        let (slot, code) = match button {
            0 => (0usize, FvpKeyCode::MouseLeft),
            2 => (1usize, FvpKeyCode::MouseRight),
            _ => return,
        };
        if pressed {
            self.pressed_mouse[slot] = true;
            self.game_data.inputs_manager_mut().notify_mouse_down(code);
        } else {
            self.pressed_mouse[slot] = false;
            self.game_data.inputs_manager_mut().notify_mouse_up(code);
        }
    }

    pub fn wheel(&mut self, delta: i32) {
        if self.exit_modal.is_active() || self.legacy_modal.is_active() {
            return;
        }
        self.game_data.inputs_manager_mut().notify_mouse_wheel(delta);
    }

    pub fn set_key(&mut self, code: &str, pressed: bool, repeat: bool) {
        if self.exit_modal.handle_key(code, pressed) {
            if let Some(outcome) = self.exit_modal.take_outcome() {
                self.apply_exit_outcome(outcome);
            }
            return;
        }
        if self.legacy_modal.handle_key(code, pressed, &mut self.game_data) {
            return;
        }
        let Some(fvp_key) = map_dom_key(code) else {
            return;
        };
        if pressed {
            if !self.pressed_keys.contains(&fvp_key) {
                self.pressed_keys.push(fvp_key.clone());
            }
            self.game_data
                .inputs_manager_mut()
                .notify_keycode_down(fvp_key, repeat);
        } else {
            self.pressed_keys.retain(|k| k != &fvp_key);
            self.game_data
                .inputs_manager_mut()
                .notify_keycode_up(fvp_key);
        }
    }

    pub fn release_all_inputs(&mut self) {
        self.legacy_bar.clear_state();
        let keys: Vec<FvpKeyCode> = self.pressed_keys.drain(..).collect();
        for key in keys {
            self.game_data.inputs_manager_mut().notify_keycode_up(key);
        }
        if self.pressed_mouse[0] {
            self.pressed_mouse[0] = false;
            self.game_data
                .inputs_manager_mut()
                .notify_mouse_up(FvpKeyCode::MouseLeft);
        }
        if self.pressed_mouse[1] {
            self.pressed_mouse[1] = false;
            self.game_data
                .inputs_manager_mut()
                .notify_mouse_up(FvpKeyCode::MouseRight);
        }
    }

    fn apply_exit_outcome(&mut self, outcome: ExitOutcome) {
        match outcome {
            ExitOutcome::Confirmed => {
                self.flush_global_save();
                self.game_data.set_halt(false);
                if self.game_data.get_close_immediate() {
                    self.game_data.set_game_should_exit(true);
                    self.game_data.set_main_thread_exited(true);
                    self.exited = true;
                } else {
                    self.game_data.set_close_pending(true);
                }
            }
            ExitOutcome::Cancelled => {
                self.game_data.set_halt(false);
            }
        }
    }

    fn process_pending_saves(&mut self) {
        let nls = self.game_data.get_nls();
        self.game_data
            .save_manager_mut()
            .set_wall_time(Some(current_wall_time()));
        // 1. Commit already-prepared local_saved if SaveWrite(slot) arrived.
        if self.game_data.save_manager().is_pending_save_user_initiated()
            && self.game_data.save_manager().has_local_saved()
        {
            self.flush_global_save();
        }
        if let Ok(true) = self
            .game_data
            .save_manager_mut()
            .try_commit_local_savedata(nls)
        {
            self.game_data.save_manager_mut().consume_save_write_result();
        }

        // 2. Capture frame thumbnail + VM state if SaveCreate(3) or fallback SaveWrite requested it.
        if let Some((slot, thumb_w, thumb_h)) = self.game_data.save_manager().pending_save_capture()
        {
            let thumb_rgba = self.presenter.capture_thumbnail(
                self.game_data.motion_manager(),
                thumb_w,
                thumb_h,
            );
            self.game_data
                .save_manager_mut()
                .set_wall_time(Some(current_wall_time()));
            if !self.game_data.save_manager().has_pending_vm_snapshot() {
                let vm_snap = self.vm.thread_manager().capture_snapshot_v1();
                self.game_data
                    .save_manager_mut()
                    .set_pending_vm_snapshot(vm_snap);
            }
            let state_snap = SaveStateSnapshotV1::capture(&mut self.game_data);

            if slot == u32::MAX {
                let _ = self.game_data.save_manager_mut().finalize_local_savedata_prepare(
                    nls,
                    thumb_w,
                    thumb_h,
                    &thumb_rgba,
                    Some(&state_snap),
                );
                if self.game_data.save_manager().is_pending_save_user_initiated() {
                    self.flush_global_save();
                }
                if let Ok(true) = self
                    .game_data
                    .save_manager_mut()
                    .try_commit_local_savedata(nls)
                {
                    self.game_data.save_manager_mut().consume_save_write_result();
                }
            } else {
                if self.game_data.save_manager().is_pending_save_user_initiated() {
                    self.flush_global_save();
                }
                if self
                    .game_data
                    .save_manager_mut()
                    .finalize_save_write(nls, thumb_w, thumb_h, &thumb_rgba, Some(&state_snap))
                    .is_ok()
                {
                    self.game_data.save_manager_mut().consume_save_write_result();
                }
            }
        }
    }

    pub fn prepare_screenshot(&mut self) {
        let bar_visible = self.legacy_bar_visible();
        self.presenter.prepare_screenshot(
            &self.game_data,
            &self.exit_modal,
            &self.legacy_modal,
            &self.legacy_bar,
            bar_visible,
        );
    }

    /// Advance one frame. Returns `1` when the game exited cleanly, `0` otherwise.
    pub fn step(&mut self, now_ms: f64) -> i32 {
        if self.exited {
            return 1;
        }
        if self.paused {
            return 0;
        }

        let dt_ms = match self.last_now_ms {
            Some(prev) => {
                let delta = (now_ms - prev).clamp(1.0, 50.0);
                delta.round() as u64
            }
            None => 16,
        };
        self.last_now_ms = Some(now_ms);

        // Check pending exit dialog and legacy save/load dialog requests.
        if take_pending_exit_dialog_request() {
            if self.builtin_exit_ui_enabled {
                self.exit_modal.open();
            } else {
                self.apply_exit_outcome(ExitOutcome::Confirmed);
            }
        }
        if let Some(req) = take_pending_save_load_request() {
            self.legacy_modal.open(req, &mut self.game_data);
        }
        if self.legacy_modal.is_active() && !legacy_save_load_menu_visible() {
            self.legacy_modal.close();
        }
        let modal_open = self.exit_modal.is_active() || self.legacy_modal.is_active();
        if modal_open {
            self.game_data.set_halt(true);
        }

        self.game_data
            .timer_manager_mut()
            .tick(dt_ms.min(u32::MAX as u64) as u32);
        self.game_data.inputs_manager_mut().begin_frame();

        // Advance inline movie playback (runs even while VM is halted for modal movies).
        let video_failed = {
            let (vmgr, motion) = self.game_data.video_and_motion_mut();
            vmgr.tick_with_dt(motion, Some(dt_ms.min(u32::MAX as u64) as u32))
                .is_err()
        };
        if video_failed {
            let (vmgr, motion) = self.game_data.video_and_motion_mut();
            vmgr.stop(motion);
            self.game_data.set_halt(false);
        }

        // Detect dissolve completions from the prior frame before ticking VM.
        let cur_dissolve = self.game_data.motion_manager().get_dissolve_type();
        let mut notify_dissolve_done = (self.last_dissolve_type != DissolveType::None
            && self.last_dissolve_type != DissolveType::Static)
            && (cur_dissolve == DissolveType::None || cur_dissolve == DissolveType::Static);
        let cur_dissolve2 = self.game_data.motion_manager().is_dissolve2_transitioning();
        if self.last_dissolve2_transitioning && !cur_dissolve2 {
            notify_dissolve_done = true;
        }
        self.last_dissolve2_transitioning = cur_dissolve2;
        self.last_dissolve_type = cur_dissolve;

        self.game_data.set_current_thread(0);
        if self.game_data.get_halt()
            && !modal_open
            && !self.game_data.video_manager().is_modal_active()
        {
            self.game_data.set_halt(false);
        }

        if notify_dissolve_done && !modal_open {
            let _ = self.vm.tick(&mut self.game_data, &mut self.parser, 0);
        }

        if !modal_open {
            let _ = self.vm.tick(&mut self.game_data, &mut self.parser, dt_ms);
            self.scene.update_after_vm(&mut self.game_data, dt_ms);
        }
        self.game_data.set_current_thread(0);

        // Process pending saves BEFORE rendering the new frame (matches desktop SaveCreate(3)
        // capturing the scene frame shown before the save menu overlay appears).
        self.process_pending_saves();

        // Render scene + any active in-canvas modal overlay / legacy menu bar.
        let bar_visible = self.legacy_bar_visible();
        self.presenter.render_frame(
            &self.game_data,
            &self.exit_modal,
            &self.legacy_modal,
            &self.legacy_bar,
            bar_visible,
        );

        if (self.game_data.get_lock_scripter() && self.game_data.get_main_thread_exited())
            || self.exited
        {
            self.flush_global_save();
            self.exited = true;
            return 1;
        }
        0
    }
}

#[wasm_bindgen]
pub struct WebEngine {
    session: RfvpSession,
}

#[wasm_bindgen]
impl WebEngine {
    #[wasm_bindgen(constructor)]
    pub fn new(
        files_js: Array,
        saves_js: Array,
        font_bytes: &[u8],
        text_encoding: &str,
        sample_rate: u32,
        canvas: JsValue,
        text_hook_bytes: Option<Vec<u8>>,
    ) -> Result<WebEngine, JsValue> {
        #[cfg(target_arch = "wasm32")]
        console_error_panic_hook::set_once();

        let mut files = Vec::with_capacity(files_js.length() as usize);
        for item in files_js.iter() {
            let pair = Array::from(&item);
            let path = pair
                .get(0)
                .as_string()
                .ok_or_else(|| JsValue::from_str("RFVP_FILE_ENTRY_INVALID"))?;
            let size = pair
                .get(1)
                .as_f64()
                .ok_or_else(|| JsValue::from_str("RFVP_FILE_SIZE_INVALID"))?;
            if !size.is_finite() || size < 0.0 {
                return Err(JsValue::from_str("RFVP_FILE_SIZE_INVALID"));
            }
            files.push((path, size as u64));
        }

        let mut restored_saves = Vec::with_capacity(saves_js.length() as usize);
        for item in saves_js.iter() {
            let pair = Array::from(&item);
            let path = pair
                .get(0)
                .as_string()
                .ok_or_else(|| JsValue::from_str("RFVP_SAVE_ENTRY_INVALID"))?;
            let bytes = Uint8Array::new(&pair.get(1)).to_vec();
            restored_saves.push((path, bytes));
        }

        let save_storage = Arc::new(SaveOverlayStorage::new_wasm(restored_saves.clone()));
        let reader: Arc<dyn RemoteReader> = Arc::new(WasmRemoteReader);

        #[cfg(target_arch = "wasm32")]
        let session = RfvpSession::create(
            files,
            restored_saves,
            font_bytes.to_vec(),
            text_encoding,
            sample_rate,
            reader,
            save_storage,
            text_hook_bytes,
            canvas,
        )
        .map_err(|e| JsValue::from_str(&format!("RFVP_BOOT_FAILED: {e:#}")))?;

        #[cfg(not(target_arch = "wasm32"))]
        let session = {
            let _ = canvas;
            RfvpSession::create(
                files,
                restored_saves,
                font_bytes.to_vec(),
                text_encoding,
                sample_rate,
                reader,
                save_storage,
                text_hook_bytes,
            )
            .map_err(|e| JsValue::from_str(&format!("RFVP_BOOT_FAILED: {e:#}")))?
        };

        Ok(Self { session })
    }

    pub fn step(&mut self, now_ms: f64) -> i32 {
        self.session.step(now_ms)
    }

    pub fn render_audio(&self, out: &mut [f32]) {
        self.session.render_audio(out);
    }

    pub fn width(&self) -> u32 {
        self.session.width()
    }

    pub fn height(&self) -> u32 {
        self.session.height()
    }

    pub fn uses_gpu(&self) -> bool {
        self.session.uses_gpu()
    }

    pub fn frame_seq(&self) -> u32 {
        self.session.frame_seq()
    }

    pub fn frame_width(&self) -> u32 {
        self.session.width()
    }

    pub fn frame_height(&self) -> u32 {
        self.session.height()
    }

    pub fn frame_ptr(&self) -> *const u8 {
        self.session.present_pixels().as_ptr()
    }

    pub fn frame_len(&self) -> usize {
        self.session.present_pixels().len()
    }

    pub fn prepare_screenshot(&mut self) {
        self.session.prepare_screenshot();
    }

    pub fn screenshot_width(&self) -> u32 {
        self.session.width()
    }

    pub fn screenshot_height(&self) -> u32 {
        self.session.height()
    }

    pub fn screenshot_ptr(&self) -> *const u8 {
        self.session.present_pixels().as_ptr()
    }

    pub fn screenshot_len(&self) -> usize {
        self.session.present_pixels().len()
    }

    pub fn set_cursor(&mut self, x: i32, y: i32, inside: bool) {
        self.session.set_cursor(x, y, inside);
    }

    pub fn set_cursor_leave(&mut self) {
        self.session.set_cursor_leave();
    }

    pub fn set_pointer_button(&mut self, button: i32, pressed: bool) {
        self.session.set_pointer_button(button, pressed);
    }

    pub fn wheel(&mut self, delta: i32) {
        self.session.wheel(delta);
    }

    pub fn set_key(&mut self, code: &str, pressed: bool, repeat: bool) {
        self.session.set_key(code, pressed, repeat);
    }

    pub fn release_all_inputs(&mut self) {
        self.session.release_all_inputs();
    }

    pub fn pause(&mut self) {
        self.session.pause();
    }

    pub fn resume(&mut self) {
        self.session.resume();
    }

    pub fn flush_global_save(&mut self) {
        self.session.flush_global_save();
    }

    pub fn is_gpu_context_lost(&self) -> bool {
        self.session.is_gpu_context_lost()
    }

    pub fn on_gpu_context_lost(&mut self) {
        self.session.on_gpu_context_lost();
    }

    pub fn recover_gpu_context(&mut self, canvas: JsValue) -> bool {
        #[cfg(target_arch = "wasm32")]
        {
            self.session.recover_gpu_context(canvas)
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            let _ = canvas;
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vfs::{detect_script_encoding, is_valid_hcb_bytes, select_script, RemoteStorage};
    use rfvp::script::parser::Nls;
    use std::collections::HashMap;

    struct MemReader(HashMap<u32, Vec<u8>>);

    impl RemoteReader for MemReader {
        fn read_exact(&self, file_id: u32, offset: u64, out: &mut [u8]) -> Result<()> {
            let data = self
                .0
                .get(&file_id)
                .ok_or_else(|| anyhow::anyhow!("missing file {file_id}"))?;
            let start = offset as usize;
            let end = start + out.len();
            if end > data.len() {
                anyhow::bail!("out of bounds");
            }
            out.copy_from_slice(&data[start..end]);
            Ok(())
        }
    }

    fn build_synthetic_hcb(title_bytes: &[u8], body_strings: &[&[u8]]) -> Vec<u8> {
        let mut code = Vec::new();
        // Placeholder for sys_desc_offset (4 bytes)
        code.extend_from_slice(&0u32.to_le_bytes());
        let entry = code.len() as u32;
        // InitStack(0, 0)
        code.push(0x01);
        code.push(0);
        code.push(0);
        // PushString literals
        for s in body_strings {
            code.push(0x0e);
            code.push((s.len() + 1) as u8);
            code.extend_from_slice(s);
            code.push(0);
            code.push(0x00); // nop
        }
        // Ret
        code.push(0x04);

        let sys_off = code.len() as u32;
        code[0..4].copy_from_slice(&sys_off.to_le_bytes());

        // sys_desc
        code.extend_from_slice(&entry.to_le_bytes());
        code.extend_from_slice(&4u16.to_le_bytes()); // non_volatile
        code.extend_from_slice(&4u16.to_le_bytes()); // volatile
        code.push(8u8); // 1280x720
        code.push(0u8);
        code.push((title_bytes.len() + 1) as u8);
        code.extend_from_slice(title_bytes);
        code.push(0);
        // 1 syscall: SaveWrite(1)
        code.extend_from_slice(&1u16.to_le_bytes());
        code.push(1u8);
        let sc = b"SaveWrite\0";
        code.push(sc.len() as u8);
        code.extend_from_slice(sc);
        // custom_syscall_count = 0
        code.extend_from_slice(&0u16.to_le_bytes());
        code
    }

    #[test]
    fn validates_and_detects_bch_gbk_vs_hcb_sjis() {
        let (sjis_title, _, _) = encoding_rs::SHIFT_JIS.encode("星空のメモリア");
        let (sjis_line, _, _) = encoding_rs::SHIFT_JIS.encode("おはようございます。今日もいい天気ですね。");
        let hcb = build_synthetic_hcb(&sjis_title, &[&sjis_line]);

        let (gbk_title, _, _) = encoding_rs::GBK.encode("星空的记忆 永恒之心");
        let (gbk_line, _, _) = encoding_rs::GBK.encode("今天天气真不错，一起去天文台看星星吧。");
        let bch = build_synthetic_hcb(&gbk_title, &[&gbk_line]);

        assert!(is_valid_hcb_bytes(&hcb));
        assert!(is_valid_hcb_bytes(&bch));
        assert_eq!(detect_script_encoding(&hcb), Nls::ShiftJIS);
        assert_eq!(detect_script_encoding(&bch), Nls::GBK);

        let mut data = HashMap::new();
        data.insert(0u32, hcb.clone());
        data.insert(1u32, bch.clone());
        let storage = RemoteStorage::new(
            vec![
                ("game.hcb".to_string(), hcb.len() as u64),
                ("game_cn.bch".to_string(), bch.len() as u64),
            ],
            Arc::new(MemReader(data)),
        );

        let auto_sel = select_script(&storage, "auto").unwrap();
        assert_eq!(auto_sel.path, "game_cn.bch");
        assert_eq!(auto_sel.nls, Nls::GBK);

        let gbk_sel = select_script(&storage, "gbk").unwrap();
        assert_eq!(gbk_sel.path, "game_cn.bch");
        assert_eq!(gbk_sel.nls, Nls::GBK);

        let sjis_sel = select_script(&storage, "sjis").unwrap();
        assert_eq!(sjis_sel.path, "game.hcb");
        assert_eq!(sjis_sel.nls, Nls::ShiftJIS);
    }

    #[test]
    fn save_overlay_round_trips_slots_and_global_save() {
        use rfvp::host_api::RfvpStorage;
        let overlay = SaveOverlayStorage::new_memory(vec![]);
        overlay.write("save/rfvp_s000.bin", b"quick-slot-0").unwrap();
        overlay.write("save/rfvp_s001.bin", b"std-slot-1").unwrap();
        overlay.write("save/rfvp_global.bin", b"global-flags").unwrap();

        let listed = overlay.list("save").unwrap();
        assert_eq!(listed.len(), 3);
        assert_eq!(overlay.read("save/rfvp_s000.bin").unwrap(), b"quick-slot-0");

        let restored = SaveOverlayStorage::new_memory(overlay.snapshot().into_iter().collect());
        assert_eq!(restored.read("save/rfvp_s001.bin").unwrap(), b"std-slot-1");
        assert_eq!(restored.read("save/rfvp_global.bin").unwrap(), b"global-flags");
    }

    #[test]
    fn dot_prefixed_trampoline_hcb_selects_gbk_and_allows_code_jumps() {
        let (sjis_title, _, _) = encoding_rs::SHIFT_JIS.encode("紅い瞳に映るセカイ");
        let (sjis_line, _, _) = encoding_rs::SHIFT_JIS.encode("おはようございます。");
        let base_hcb = build_synthetic_hcb(&sjis_title, &[&sjis_line]);

        // Localized script keeps original SJIS header/title and appends GBK PushString+Jmp
        // trampolines past sys_desc_end.
        let mut patched = base_hcb.clone();
        let trampoline_addr = patched.len() as u32;
        let (gbk_line, _, _) = encoding_rs::GBK.encode("映入红瞳的世界汉化测试台词。");
        patched.push(0x00); // nop
        patched.push(0x0e); // PushString
        patched.push((gbk_line.len() + 1) as u8);
        patched.extend_from_slice(&gbk_line);
        patched.push(0x00);
        patched.push(0x06); // Jmp
        patched.extend_from_slice(&4u32.to_le_bytes());

        let parser = Parser::from_bytes(patched.clone(), Nls::GBK).unwrap();
        assert!(parser.is_code_area(4));
        assert!(!parser.is_code_area(parser.sys_desc_offset));
        assert!(parser.is_code_area(trampoline_addr));
        assert!(parser.is_code_area(trampoline_addr + 1));

        let mut data = HashMap::new();
        data.insert(0u32, base_hcb.clone());
        data.insert(1u32, patched.clone());
        data.insert(2u32, patched.clone());
        let storage = RemoteStorage::new(
            vec![
                ("game.hcb".to_string(), base_hcb.len() as u64),
                (".game.hcb".to_string(), patched.len() as u64),
                ("._game.hcb".to_string(), patched.len() as u64),
            ],
            Arc::new(MemReader(data)),
        );

        let auto_sel = select_script(&storage, "auto").unwrap();
        assert_eq!(auto_sel.path, ".game.hcb");
        assert_eq!(auto_sel.nls, Nls::GBK);
    }

    #[test]
    fn range_window_cache_handles_miss_and_hit_without_reentrant_lock() {
        let big: Vec<u8> = (0..(300 * 1024)).map(|i| (i % 251) as u8).collect();
        let mut data = HashMap::new();
        data.insert(0u32, big.clone());
        let storage = RemoteStorage::new(
            vec![("graph.bin".to_string(), big.len() as u64)],
            Arc::new(MemReader(data)),
        );
        let mut file = storage.open("graph.bin").unwrap();
        let mut slice = vec![0u8; 64];
        assert_eq!(file.read_at(128, &mut slice).unwrap(), 64);
        assert_eq!(&slice, &big[128..192]);
        // Second read crosses the 256 KiB window boundary (hit + miss).
        let mut cross = vec![0u8; 1024];
        assert_eq!(file.read_at(256 * 1024 - 512, &mut cross).unwrap(), 1024);
        assert_eq!(&cross, &big[256 * 1024 - 512..256 * 1024 + 512]);
    }

    #[test]
    fn software_renderer_probe_rejects_swiftshader() {
        assert!(present::is_software_renderer_name(
            "ANGLE (Google, Vulkan 1.3.0 (SwiftShader Device (Subzero) (0x0000C0DE)))"
        ));
        assert!(present::is_software_renderer_name("Mesa llvmpipe"));
        assert!(!present::is_software_renderer_name("NVIDIA GeForce RTX 4090"));
    }

    #[test]
    fn save_create_then_load_then_quick_save_writes_restored_scene_not_stale_title() {
        use rfvp::host_api::RfvpStorage;
        use rfvp::script::Variant;
        use rfvp::subsystem::components::syscalls::legacy::save_quick;
        use rfvp::subsystem::components::syscalls::saveload::{load, save_create, save_write};
        use rfvp::subsystem::resources::save_manager::SaveItem;

        let overlay = Arc::new(SaveOverlayStorage::new_memory(vec![]));
        let mut gd = GameData::default();
        gd.set_nls(Nls::UTF8);
        gd.save_manager_mut().set_storage(Some(overlay.clone()));
        gd.save_manager_mut().set_thumb_size(4, 4);

        let mut vm = VmRunner::new(ThreadManager::new());
        let hcb = build_synthetic_hcb(b"Title", &[b"LineA"]);
        let mut parser = Parser::from_bytes(hcb, Nls::UTF8).unwrap();

        // 1. Save Scene A into Standard Slot 0 (distinct blue thumbnail, "Scene A" script text).
        gd.save_manager_mut().set_current_title("Scene A Title".to_string());
        gd.save_manager_mut().set_current_script_content("Scene A Dialogue".to_string());
        gd.save_manager_mut().set_wall_time(Some(WallTime {
            year: 2026, month: 12, day: 1, day_of_week: 2, hour: 10, minute: 0,
        }));
        save_create(&mut gd, &Variant::Int(3), &Variant::Nil).unwrap();
        let vm_snap_a = vm.thread_manager().capture_snapshot_v1();
        gd.save_manager_mut().set_pending_vm_snapshot(vm_snap_a);
        let state_a = SaveStateSnapshotV1::capture(&mut gd);
        let scene_a_thumb: Vec<u8> = [10u8, 40, 220, 255].repeat(16);
        gd.save_manager_mut()
            .finalize_local_savedata_prepare(Nls::UTF8, 4, 4, &scene_a_thumb, Some(&state_a))
            .unwrap();
        save_write(&mut gd, &Variant::Int(0)).unwrap();
        assert!(gd.save_manager_mut().try_commit_local_savedata(Nls::UTF8).unwrap());
        gd.save_manager_mut().consume_save_write_result();

        // 2. Simulate Title -> CONTINUE calling SaveCreate(3, 800) AND SaveCreate(3, nil) with
        //    stale Title Screen state (red thumbnail, "Title Screen" text).
        gd.save_manager_mut().set_current_title("Title Screen".to_string());
        gd.save_manager_mut().set_current_script_content("Title Screen".to_string());
        save_create(&mut gd, &Variant::Int(3), &Variant::Int(800)).unwrap();
        assert_eq!(gd.save_manager().pending_save_capture(), Some((800, 4, 4)));
        let title_thumb: Vec<u8> = [230u8, 20, 20, 255].repeat(16);
        let state_title = SaveStateSnapshotV1::capture(&mut gd);
        gd.save_manager_mut()
            .finalize_save_write(Nls::UTF8, 4, 4, &title_thumb, Some(&state_title))
            .unwrap();
        gd.save_manager_mut().consume_save_write_result();

        // Also poison `local_saved_bytes` via SaveCreate(3, nil) on Title Screen.
        save_create(&mut gd, &Variant::Int(3), &Variant::Nil).unwrap();
        gd.save_manager_mut()
            .finalize_local_savedata_prepare(Nls::UTF8, 4, 4, &title_thumb, Some(&state_title))
            .unwrap();

        // 3. Load Standard Slot 0 (Scene A) via `Load(0)` + `VmRunner::tick`.
        load(&mut gd, &Variant::Int(0)).unwrap();
        assert!(!gd.save_manager().has_local_saved(), "request_load must clear stale local_saved");
        vm.tick(&mut gd, &mut parser, 16).unwrap();
        assert!(gd.save_manager().has_local_saved(), "successful load should sync local_saved to restored Scene A");

        // 4. Immediately trigger Q.SAVE (`SaveWrite(902)`) at Scene A with updated wall time.
        gd.save_manager_mut().set_wall_time(Some(WallTime {
            year: 2026, month: 12, day: 2, day_of_week: 3, hour: 4, minute: 29,
        }));
        save_write(&mut gd, &Variant::Int(902)).unwrap();
        assert!(gd.save_manager_mut().try_commit_local_savedata(Nls::UTF8).unwrap());
        gd.save_manager_mut().consume_save_write_result();

        // Verify slot 902 has Scene A's blue thumbnail & text (NOT stale red Title Screen!) + fresh timestamp.
        let qbytes = overlay.read("save/rfvp_s902.bin").unwrap();
        let qitem = SaveItem::load_from_mem(&qbytes, Nls::UTF8).unwrap();
        assert_eq!(qitem.title, "Scene A Title");
        assert_eq!(qitem.script_content, "Scene A Dialogue");
        assert_eq!((qitem.year, qitem.month, qitem.day, qitem.hour, qitem.minute), (2026, 12, 2, 4, 29));
        let qthumb = SaveItem::read_thumb_texture_from_mem(&qbytes, 4, 4).unwrap();
        assert_eq!(qthumb, scene_a_thumb);

        // 5. Verify legacy `SaveQuick(0)` ALWAYS forces fresh capture into disjoint slot 900
        //    without reusing cached local_saved or clobbering standard SaveFile slot 0.
        gd.save_manager_mut().set_current_title("Legacy Fresh".to_string());
        gd.save_manager_mut().set_current_script_content("Legacy Live Line".to_string());
        save_quick(&mut gd, &Variant::Int(0)).unwrap();
        assert!(!gd.save_manager_mut().try_commit_local_savedata(Nls::UTF8).unwrap());
        assert_eq!(gd.save_manager().pending_save_capture(), Some((900, 4, 4)));
        let live_green: Vec<u8> = [20u8, 220, 40, 255].repeat(16);
        gd.save_manager_mut()
            .finalize_save_write(Nls::UTF8, 4, 4, &live_green, Some(&state_a))
            .unwrap();
        gd.save_manager_mut().consume_save_write_result();
        let legacy_bytes = overlay.read("save/rfvp_s900.bin").unwrap();
        let legacy_item = SaveItem::load_from_mem(&legacy_bytes, Nls::UTF8).unwrap();
        assert_eq!(legacy_item.title, "Legacy Fresh");
        assert_eq!(SaveItem::read_thumb_texture_from_mem(&legacy_bytes, 4, 4).unwrap(), live_green);
        // Standard slot 0 still preserves Scene A!
        let std0_bytes = overlay.read("save/rfvp_s000.bin").unwrap();
        let std0_item = SaveItem::load_from_mem(&std0_bytes, Nls::UTF8).unwrap();
        assert_eq!(std0_item.title, "Scene A Title");

        // 6. Verify legacy `SaveLoadMenu(flag)` state tracking and post-load re-enable.
        use rfvp::subsystem::components::syscalls::legacy::{
            legacy_save_load_menu_enabled, on_legacy_state_loaded, reset_legacy_ui_state,
            save_load_menu,
        };
        reset_legacy_ui_state();
        assert!(!legacy_save_load_menu_enabled());
        // Modern titles that never call SaveLoadMenu stay disabled even after load.
        on_legacy_state_loaded();
        assert!(!legacy_save_load_menu_enabled());
        // Legacy titles enable via SaveLoadMenu(TRUE), hide via SaveLoadMenu(NIL), and restore on load.
        save_load_menu(&mut gd, &Variant::True).unwrap();
        assert!(legacy_save_load_menu_enabled());
        save_load_menu(&mut gd, &Variant::Nil).unwrap();
        assert!(!legacy_save_load_menu_enabled());
        on_legacy_state_loaded();
        assert!(legacy_save_load_menu_enabled());
        reset_legacy_ui_state();
    }

    #[test]
    fn select_script_prefers_valid_zlib_pck_hcb_in_auto_and_sjis_hcb_when_explicit() {
        // Minimal valid zlib-wrapped HCB container: [u32 uncomp_len][u32 comp_len][zlib].
        // Construct an uncompressed RFC 1950 zlib stream (stored deflate block + Adler-32)
        // so rfvp-retrom tests need zero extra dev-dependencies.
        fn wrap_stored_zlib_pck(payload: &[u8]) -> Vec<u8> {
            assert!(payload.len() <= u16::MAX as usize);
            let mut z = Vec::with_capacity(payload.len() + 11);
            z.push(0x78); // CMF: deflate, 32K window
            z.push(0x01); // FLG: (0x7801 % 31 == 0)
            z.push(0x01); // BFINAL=1, BTYPE=00 (stored)
            let len = payload.len() as u16;
            z.extend_from_slice(&len.to_le_bytes());
            z.extend_from_slice(&(!len).to_le_bytes());
            z.extend_from_slice(payload);
            let (mut s1, mut s2) = (1u32, 0u32);
            for &b in payload {
                s1 = (s1 + b as u32) % 65521;
                s2 = (s2 + s1) % 65521;
            }
            let adler = (s2 << 16) | s1;
            z.extend_from_slice(&adler.to_be_bytes());
            let mut out = Vec::with_capacity(8 + z.len());
            out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            out.extend_from_slice(&(z.len() as u32).to_le_bytes());
            out.extend_from_slice(&z);
            out
        }

        let (sjis_title, _, _) = encoding_rs::SHIFT_JIS.encode("白き永遠");
        let (sjis_line, _, _) = encoding_rs::SHIFT_JIS.encode("おはようございます。雪が降っていますね。");
        let jp_hcb = build_synthetic_hcb(&sjis_title, &[&sjis_line]);

        let (gbk_title, _, _) = encoding_rs::GBK.encode("白色永恒汉化测试");
        let (gbk_line, _, _) = encoding_rs::GBK.encode("今天下雪了，大家一起去庭院看雪吧。");
        let cn_hcb = build_synthetic_hcb(&gbk_title, &[&gbk_line]);
        let cn_pck = wrap_stored_zlib_pck(&cn_hcb);

        let mut data = HashMap::new();
        data.insert(0u32, jp_hcb.clone());
        data.insert(1u32, cn_pck.clone());
        data.insert(2u32, b"not a valid pck container".to_vec());
        let storage = RemoteStorage::new(
            vec![
                ("script.hcb".to_string(), jp_hcb.len() as u64),
                ("script_cn.pck".to_string(), cn_pck.len() as u64),
                ("unrelated.pck".to_string(), 25),
            ],
            Arc::new(MemReader(data)),
        );

        let auto_sel = select_script(&storage, "auto").unwrap();
        assert_eq!(auto_sel.path, "script_cn.pck");
        assert_eq!(auto_sel.nls, Nls::GBK);
        assert_eq!(auto_sel.bytes, cn_hcb);

        let sjis_sel = select_script(&storage, "cp932").unwrap();
        assert_eq!(sjis_sel.path, "script.hcb");
        assert_eq!(sjis_sel.nls, Nls::ShiftJIS);

        let gbk_sel = select_script(&storage, "gbk").unwrap();
        assert_eq!(gbk_sel.path, "script_cn.pck");
        assert_eq!(gbk_sel.nls, Nls::GBK);
    }

    #[test]
    fn parses_uif_config_replace_chars_and_remaps_display_text_only() {
        let json = br#"{
            "locale_emulator": { "enable": true, "codepage": 932 },
            "text_processor": {
                "enable": true,
                "rules": [
                    {
                        "type": "replace_chars",
                        "source_chars": "\u9019\u8aac\u70ba\u51dc\u5011",
                        "target_chars": "\u8fd9\u8bf4\u4e3a\u4f60\u4eec",
                        "apis": ["DrawTextA"]
                    }
                ]
            }
        }"#;
        let cfg = parse_uif_config(json).expect("valid uif_config.json");
        assert_eq!(cfg.codepage_nls, Some(Nls::ShiftJIS));
        assert_eq!(cfg.replace_chars.len(), 5);

        let mut tm = rfvp::subsystem::resources::text_manager::TextManager::new();
        tm.set_display_char_map(cfg.replace_chars);
        assert_eq!(tm.remap_display_text("這説為凜們测试"), "这说为你们测试");
        tm.set_text_content(0, "這説為凜們");
        assert_eq!(tm.text_content(0), "这说为你们");

        // Disabled text_processor or mismatched source/target lengths are rejected.
        assert!(parse_uif_config(br#"{"text_processor":{"enable":false,"rules":[{"type":"replace_chars","source_chars":"a","target_chars":"b"}]}}"#).is_none());
        assert!(parse_uif_config(br#"{"text_processor":{"enable":true,"rules":[{"type":"replace_chars","source_chars":"ab","target_chars":"c"}]}}"#).is_none());
    }

    #[test]
    fn internal_and_auto_save_writes_stay_ephemeral_while_explicit_user_saves_persist() {
        use rfvp::host_api::RfvpStorage;
        use rfvp::script::Variant;
        use rfvp::subsystem::components::syscalls::legacy::{quick_copy, save_quick};
        use rfvp::subsystem::components::syscalls::saveload::{
            save_create, save_data, save_write,
        };
        use rfvp::subsystem::global_savedata::save_global_savedata_v1;
        use std::sync::Mutex;

        let writes: Arc<Mutex<Vec<(String, bool)>>> = Arc::new(Mutex::new(Vec::new()));
        let removes: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let writes_cb = writes.clone();
        let removes_cb = removes.clone();
        let overlay = Arc::new(SaveOverlayStorage::new_with_hooks(
            vec![],
            Some(Arc::new(move |path, _bytes, is_user_save| {
                writes_cb.lock().unwrap().push((path.to_string(), is_user_save));
            })),
            Some(Arc::new(move |path| {
                removes_cb.lock().unwrap().push(path.to_string());
            })),
        ));

        let mut gd = GameData::default();
        gd.set_nls(Nls::UTF8);
        gd.save_manager_mut().set_storage(Some(overlay.clone()));
        gd.save_manager_mut().set_thumb_size(4, 4);

        let vm = VmRunner::new(ThreadManager::new());
        let thumb: Vec<u8> = [64u8, 128, 192, 255].repeat(16);

        let flush_pending = |gd: &mut GameData| {
            let nls = gd.get_nls();
            if let Ok(true) = gd.save_manager_mut().try_commit_local_savedata(nls) {
                gd.save_manager_mut().consume_save_write_result();
            }
            if let Some((slot, w, h)) = gd.save_manager().pending_save_capture() {
                let vm_snap = vm.thread_manager().capture_snapshot_v1();
                gd.save_manager_mut().set_pending_vm_snapshot(vm_snap);
                let state = SaveStateSnapshotV1::capture(gd);
                if slot == u32::MAX {
                    gd.save_manager_mut()
                        .finalize_local_savedata_prepare(nls, w, h, &thumb, Some(&state))
                        .unwrap();
                    if let Ok(true) = gd.save_manager_mut().try_commit_local_savedata(nls) {
                        gd.save_manager_mut().consume_save_write_result();
                    }
                } else {
                    gd.save_manager_mut()
                        .finalize_save_write(nls, w, h, &thumb, Some(&state))
                        .unwrap();
                    gd.save_manager_mut().consume_save_write_result();
                }
            }
        };

        // 1. Engine-internal boot (901), title (906), undo (904 -> copy 903), temp menu (800),
        //    and rotating auto-save (240) via SaveCreate(3, slot) stay strictly RAM-only.
        for slot in [901, 906, 904, 800, 240] {
            save_create(&mut gd, &Variant::Int(3), &Variant::Int(slot)).unwrap();
            flush_pending(&mut gd);
            assert!(
                overlay.exists(&format!("save/rfvp_s{slot:03}.bin")),
                "ephemeral slot {slot} must remain readable in-session"
            );
            assert!(overlay.is_ephemeral(&format!("save/rfvp_s{slot:03}.bin")));
        }
        // Internal undo copy 904 -> 903 and exit scratch deletes 903/904 stay ephemeral.
        save_data(&mut gd, &Variant::Int(3), &Variant::Int(904), &Variant::Int(903)).unwrap();
        assert!(overlay.exists("save/rfvp_s903.bin"));
        assert!(overlay.is_ephemeral("save/rfvp_s903.bin"));
        save_data(&mut gd, &Variant::Int(2), &Variant::Int(903), &Variant::Nil).unwrap();
        save_data(&mut gd, &Variant::Int(2), &Variant::Int(904), &Variant::Nil).unwrap();

        // 2. Opening the Save menu and cancelling (SaveCreate(3, nil) without SaveWrite) writes nothing.
        save_create(&mut gd, &Variant::Int(3), &Variant::Nil).unwrap();
        flush_pending(&mut gd);

        // 3. Automatic exit / return-to-title continue snapshot SaveWrite(905) stays ephemeral.
        save_write(&mut gd, &Variant::Int(905)).unwrap();
        flush_pending(&mut gd);
        assert!(overlay.exists("save/rfvp_s905.bin"));
        assert!(overlay.is_ephemeral("save/rfvp_s905.bin"));

        // 4. Legacy undo/redo ring buffer SaveQuick(1) + QuickCopy(1, 2) stays ephemeral.
        save_quick(&mut gd, &Variant::Int(1)).unwrap();
        flush_pending(&mut gd);
        quick_copy(&mut gd, &Variant::Int(1), &Variant::Int(2)).unwrap();
        assert!(overlay.is_ephemeral("save/rfvp_s901.bin"));
        assert!(overlay.is_ephemeral("save/rfvp_s902.bin"));

        assert!(
            writes.lock().unwrap().is_empty(),
            "no host persistence writes should occur for internal/auto/menu-cancel operations: {:?}",
            *writes.lock().unwrap()
        );
        assert!(
            removes.lock().unwrap().is_empty(),
            "ephemeral deletes must not trigger host removals: {:?}",
            *removes.lock().unwrap()
        );

        // 5. Global/settings save forwards to host with is_user_save = false.
        save_global_savedata_v1(&gd).unwrap();
        assert_eq!(
            *writes.lock().unwrap(),
            vec![("save/rfvp_global.bin".to_string(), false)]
        );
        writes.lock().unwrap().clear();

        // 6. Explicit user Standard Save (`SaveWrite(0)`) and Quick Save (`SaveWrite(902)`)
        //    both forward with is_user_save = true.
        save_create(&mut gd, &Variant::Int(3), &Variant::Nil).unwrap();
        flush_pending(&mut gd);
        save_write(&mut gd, &Variant::Int(0)).unwrap();
        flush_pending(&mut gd);
        save_write(&mut gd, &Variant::Int(902)).unwrap();
        flush_pending(&mut gd);

        // 7. Explicit Legacy Quick Save (`SaveQuick(Nil)`) and Legacy SaveFile modal commit
        //    both forward with is_user_save = true.
        save_quick(&mut gd, &Variant::Nil).unwrap();
        flush_pending(&mut gd);
        gd.save_manager_mut()
            .request_direct_save_write_with_kind(1, true);
        flush_pending(&mut gd);

        assert_eq!(
            *writes.lock().unwrap(),
            vec![
                ("save/rfvp_s000.bin".to_string(), true),
                ("save/rfvp_s902.bin".to_string(), true),
                ("save/rfvp_s900.bin".to_string(), true),
                ("save/rfvp_s001.bin".to_string(), true),
            ]
        );
    }

    fn minimal_test_ttf_bytes(family_name: &str, codepoints: &[u16], advance_units: u16) -> Vec<u8> {
        fn pad4(buf: &mut Vec<u8>) {
            while buf.len() % 4 != 0 {
                buf.push(0);
            }
        }
        let mut sorted = codepoints.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        let num_glyphs = (sorted.len() + 1) as u16;
        let seg_count = sorted.len() + 1;
        let seg_count_x2 = (seg_count * 2) as u16;
        let mut entry_selector = 0u16;
        let mut pow2 = 1usize;
        while pow2 * 2 <= seg_count {
            pow2 *= 2;
            entry_selector += 1;
        }
        let search_range = (pow2 * 2) as u16;
        let range_shift = seg_count_x2.saturating_sub(search_range);
        let subtable_len = (16 + seg_count * 8) as u16;
        let mut cmap = Vec::new();
        cmap.extend_from_slice(&0u16.to_be_bytes());
        cmap.extend_from_slice(&1u16.to_be_bytes());
        cmap.extend_from_slice(&3u16.to_be_bytes());
        cmap.extend_from_slice(&1u16.to_be_bytes());
        cmap.extend_from_slice(&12u32.to_be_bytes());
        cmap.extend_from_slice(&4u16.to_be_bytes());
        cmap.extend_from_slice(&subtable_len.to_be_bytes());
        cmap.extend_from_slice(&0u16.to_be_bytes());
        cmap.extend_from_slice(&seg_count_x2.to_be_bytes());
        cmap.extend_from_slice(&search_range.to_be_bytes());
        cmap.extend_from_slice(&entry_selector.to_be_bytes());
        cmap.extend_from_slice(&range_shift.to_be_bytes());
        for &cp in &sorted {
            cmap.extend_from_slice(&cp.to_be_bytes());
        }
        cmap.extend_from_slice(&0xFFFFu16.to_be_bytes());
        cmap.extend_from_slice(&0u16.to_be_bytes());
        for &cp in &sorted {
            cmap.extend_from_slice(&cp.to_be_bytes());
        }
        cmap.extend_from_slice(&0xFFFFu16.to_be_bytes());
        for (idx, &cp) in sorted.iter().enumerate() {
            let delta = ((idx + 1) as u16).wrapping_sub(cp) as i16;
            cmap.extend_from_slice(&delta.to_be_bytes());
        }
        cmap.extend_from_slice(&1i16.to_be_bytes());
        for _ in 0..seg_count {
            cmap.extend_from_slice(&0u16.to_be_bytes());
        }
        let glyf = vec![0u8; 4];
        let mut head = vec![0u8; 54];
        head[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
        head[4..8].copy_from_slice(&0x0001_0000u32.to_be_bytes());
        head[12..16].copy_from_slice(&0x5F0F_3CF5u32.to_be_bytes());
        head[18..20].copy_from_slice(&1000u16.to_be_bytes());
        head[38..40].copy_from_slice(&(-200i16).to_be_bytes());
        head[40..42].copy_from_slice(&1000i16.to_be_bytes());
        head[42..44].copy_from_slice(&800i16.to_be_bytes());
        head[46..48].copy_from_slice(&8u16.to_be_bytes());
        head[48..50].copy_from_slice(&2i16.to_be_bytes());
        let mut hhea = vec![0u8; 36];
        hhea[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
        hhea[4..6].copy_from_slice(&800i16.to_be_bytes());
        hhea[6..8].copy_from_slice(&(-200i16).to_be_bytes());
        hhea[10..12].copy_from_slice(&advance_units.to_be_bytes());
        hhea[18..20].copy_from_slice(&1i16.to_be_bytes());
        hhea[34..36].copy_from_slice(&num_glyphs.to_be_bytes());
        let mut hmtx = Vec::with_capacity(num_glyphs as usize * 4);
        for _ in 0..num_glyphs {
            hmtx.extend_from_slice(&advance_units.to_be_bytes());
            hmtx.extend_from_slice(&0i16.to_be_bytes());
        }
        let loca = vec![0u8; (num_glyphs as usize + 1) * 2];
        let mut maxp = vec![0u8; 32];
        maxp[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
        maxp[4..6].copy_from_slice(&num_glyphs.to_be_bytes());
        let mut utf16 = Vec::new();
        for unit in family_name.encode_utf16() {
            utf16.extend_from_slice(&unit.to_be_bytes());
        }
        let mut name = Vec::new();
        name.extend_from_slice(&0u16.to_be_bytes());
        name.extend_from_slice(&1u16.to_be_bytes());
        name.extend_from_slice(&18u16.to_be_bytes());
        name.extend_from_slice(&3u16.to_be_bytes());
        name.extend_from_slice(&1u16.to_be_bytes());
        name.extend_from_slice(&0x0409u16.to_be_bytes());
        name.extend_from_slice(&1u16.to_be_bytes());
        name.extend_from_slice(&(utf16.len() as u16).to_be_bytes());
        name.extend_from_slice(&0u16.to_be_bytes());
        name.extend_from_slice(&utf16);
        let tables: [(&[u8; 4], Vec<u8>); 8] = [
            (b"cmap", cmap),
            (b"glyf", glyf),
            (b"head", head),
            (b"hhea", hhea),
            (b"hmtx", hmtx),
            (b"loca", loca),
            (b"maxp", maxp),
            (b"name", name),
        ];
        let mut out = Vec::new();
        out.extend_from_slice(&0x0001_0000u32.to_be_bytes());
        out.extend_from_slice(&(tables.len() as u16).to_be_bytes());
        out.extend_from_slice(&(8u16 * 16).to_be_bytes());
        out.extend_from_slice(&3u16.to_be_bytes());
        out.extend_from_slice(&0u16.to_be_bytes());
        let dir_start = out.len();
        out.resize(dir_start + tables.len() * 16, 0);
        for (idx, (tag, data)) in tables.iter().enumerate() {
            pad4(&mut out);
            let offset = out.len() as u32;
            let len = data.len() as u32;
            out.extend_from_slice(data);
            let rec = dir_start + idx * 16;
            out[rec..rec + 4].copy_from_slice(*tag);
            out[rec + 8..rec + 12].copy_from_slice(&offset.to_be_bytes());
            out[rec + 12..rec + 16].copy_from_slice(&len.to_be_bytes());
        }
        pad4(&mut out);
        out
    }

    fn encode_test_text_hook(
        font_priority: bool,
        speakers: &[(&str, &str)],
        by_id: &[(&str, &str)],
        by_text: &[(&str, &str)],
    ) -> Vec<u8> {
        use rfvp::text_hook::{
            TEXT_HOOK_FLAG_FONT_PRIORITY, TEXT_HOOK_MAGIC, TEXT_HOOK_VERSION,
        };
        let mut out = Vec::new();
        out.extend_from_slice(TEXT_HOOK_MAGIC);
        out.extend_from_slice(&TEXT_HOOK_VERSION.to_le_bytes());
        let flags = if font_priority {
            TEXT_HOOK_FLAG_FONT_PRIORITY
        } else {
            0
        };
        out.extend_from_slice(&flags.to_le_bytes());
        for section in [speakers, by_id, by_text] {
            out.extend_from_slice(&(section.len() as u32).to_le_bytes());
            for &(k, v) in section {
                out.extend_from_slice(&(k.len() as u32).to_le_bytes());
                out.extend_from_slice(k.as_bytes());
                out.extend_from_slice(&(v.len() as u32).to_le_bytes());
                out.extend_from_slice(v.as_bytes());
            }
        }
        out
    }

    #[test]
    fn session_installs_text_hook_font_priority_and_rejects_invalid_rtxtthk1() {
        let (sjis_title, _, _) = encoding_rs::SHIFT_JIS.encode("星空のメモリア");
        let (sjis_line, _, _) = encoding_rs::SHIFT_JIS.encode("おはようございます。");
        let hcb = build_synthetic_hcb(&sjis_title, &[&sjis_line]);
        let default_ttf = minimal_test_ttf_bytes("DefaultSC", &[0x0041, 0x4E2D], 500);
        let game_ttf = minimal_test_ttf_bytes("GameFont", &[0x0041, 0x4E2D], 750);
        let uif_json = br#"{
            "text_processor": {
                "enable": true,
                "rules": [
                    {"type": "replace_chars", "source_chars": "\u4e2d", "target_chars": "X"}
                ]
            }
        }"#
        .to_vec();

        let mut data = HashMap::new();
        data.insert(0u32, hcb.clone());
        data.insert(1u32, game_ttf.clone());
        data.insert(2u32, uif_json.clone());
        let files = vec![
            ("game.hcb".to_string(), hcb.len() as u64),
            ("font/game.ttf".to_string(), game_ttf.len() as u64),
            ("uif_config.json".to_string(), uif_json.len() as u64),
        ];

        // Invalid RTXTTHK1 fails boot cleanly.
        let err = RfvpSession::create(
            files.clone(),
            vec![],
            default_ttf.clone(),
            "auto",
            48000,
            Arc::new(MemReader(data.clone())),
            Arc::new(SaveOverlayStorage::new_memory(vec![])),
            Some(b"NOT_A_VALID_TEXT_HOOK".to_vec()),
        )
        .err()
        .expect("invalid RTXTTHK1 must fail boot");
        assert!(format!("{err:#}").contains("RTXTTHK1"));

        // Valid RTXTTHK1 with font_priority=true installs TextHook, enables prefer_default_font,
        // and suppresses Japanese uif_config display_char_map.
        let hook_bytes =
            encode_test_text_hook(true, &[], &[], &[("おはようございます。", "早上好。")]);
        let session = RfvpSession::create(
            files,
            vec![],
            default_ttf,
            "auto",
            48000,
            Arc::new(MemReader(data)),
            Arc::new(SaveOverlayStorage::new_memory(vec![])),
            Some(hook_bytes),
        )
        .expect("valid RTXTTHK1 session");

        assert!(session.game_data.text_hook().is_some());
        assert!(session.game_data.fontface_manager().prefer_default_font());
        assert_eq!(
            session
                .game_data
                .fontface_manager()
                .get_font(0)
                .metrics('中', 20.0)
                .advance_width,
            10.0
        );
        assert_eq!(
            session
                .game_data
                .motion_manager()
                .text_manager()
                .remap_display_text("中"),
            "中"
        );
    }

    #[test]
    fn legacy_save_modal_translates_display_label_while_keeping_sjis_save_bytes_intact() {
        use rfvp::host_api::RfvpStorage;
        use rfvp::subsystem::resources::save_manager::SaveItem;

        let overlay = Arc::new(SaveOverlayStorage::new_memory(vec![]));
        let mut gd = GameData::default();
        gd.set_nls(Nls::ShiftJIS);
        gd.save_manager_mut().set_storage(Some(overlay.clone()));
        gd.save_manager_mut().set_thumb_size(4, 4);

        let hook_bytes =
            encode_test_text_hook(true, &[], &[], &[("第１章　星空", "第一章 星空")]);
        gd.set_text_hook(Some(Arc::new(TextHook::parse(&hook_bytes).unwrap())));

        // Persist original Shift-JIS scene title via SaveManager (must stay Shift-JIS on disk).
        gd.save_manager_mut()
            .set_current_scene_title("第１章　星空".to_string());
        gd.save_manager_mut()
            .set_current_title("星空のメモリア".to_string());
        gd.save_manager_mut().set_wall_time(Some(WallTime {
            year: 2026,
            month: 12,
            day: 24,
            day_of_week: 4,
            hour: 21,
            minute: 30,
        }));
        gd.save_manager_mut()
            .request_direct_save_write_with_kind(0, true);
        let vm = VmRunner::new(ThreadManager::new());
        gd.save_manager_mut()
            .set_pending_vm_snapshot(vm.thread_manager().capture_snapshot_v1());
        let state = SaveStateSnapshotV1::capture(&mut gd);
        let thumb: Vec<u8> = [0u8, 0, 0, 255].repeat(16);
        gd.save_manager_mut()
            .finalize_save_write(Nls::ShiftJIS, 4, 4, &thumb, Some(&state))
            .unwrap();
        gd.save_manager_mut().consume_save_write_result();
        gd.save_manager_mut()
            .refresh_all_savedata(Nls::ShiftJIS)
            .unwrap();

        // Persisted bytes still decode cleanly as Shift-JIS original title.
        let saved_bytes = overlay.read("save/rfvp_s000.bin").unwrap();
        let decoded = SaveItem::load_from_mem(&saved_bytes, Nls::ShiftJIS).unwrap();
        assert_eq!(decoded.scene_title, "第１章　星空");

        // LegacySaveLoadModal renders the translated display label without altering persisted bytes.
        let label = LegacySaveLoadModal::format_slot_label(&gd, 0);
        assert!(
            label.contains("第一章 星空"),
            "expected translated legacy save label, got: {label}"
        );
    }

    #[test]
    fn session_loads_pan_cjk_game_font_up_to_32mib_probes_sc_and_rasterizes_incident_strings() {
        use rfvp::font::SC_COVERAGE_PROBE;

        const INCIDENT_STRINGS: &[&str] = &[
            "鲷鱼烧",
            "邋遢",
            "【Retrom外置简中】ONScripter-Yuri",
            "『你从以前起就有一位未婚妻。』",
            "「…欢迎光临星象馆」",
        ];

        let (sjis_title, _, _) = encoding_rs::SHIFT_JIS.encode("星空のメモリア");
        let (sjis_line, _, _) = encoding_rs::SHIFT_JIS.encode("おはようございます。");
        let hcb = build_synthetic_hcb(&sjis_title, &[&sjis_line]);

        let mut full_codepoints: Vec<u16> =
            SC_COVERAGE_PROBE.iter().map(|&ch| ch as u16).collect();
        for text in INCIDENT_STRINGS {
            full_codepoints.extend(text.chars().map(|ch| ch as u16));
        }
        let mut subset_codepoints: Vec<u16> = SC_COVERAGE_PROBE[..20]
            .iter()
            .map(|&ch| ch as u16)
            .collect();
        subset_codepoints.extend(['鱼' as u16, '烧' as u16, '骤' as u16]);

        let default_ttf = minimal_test_ttf_bytes("DefaultSC", &full_codepoints, 500);
        // Simulate an > 4 MiB Pan-CJK game font (5 MiB padded valid sfnt, <= 32 MiB cap).
        let mut pan_cjk_ttf = minimal_test_ttf_bytes("SourceHanSansSC", &full_codepoints, 750);
        pan_cjk_ttf.resize(5 * 1024 * 1024, 0);
        let subset_ttf = minimal_test_ttf_bytes("SubsetSC", &subset_codepoints, 850);

        let mut data = HashMap::new();
        data.insert(0u32, hcb.clone());
        data.insert(1u32, pan_cjk_ttf.clone());
        data.insert(2u32, subset_ttf.clone());
        // Entry id 3 declares 33 MiB (> 32 MiB cap) and must never be read.
        let files = vec![
            ("game.hcb".to_string(), hcb.len() as u64),
            ("font/SourceHanSans.otf".to_string(), pan_cjk_ttf.len() as u64),
            ("font/subset.ttf".to_string(), subset_ttf.len() as u64),
            ("font/oversized.ttf".to_string(), 33 * 1024 * 1024),
        ];

        let hook_bytes =
            encode_test_text_hook(true, &[], &[], &[("おはようございます。", "早上好。")]);
        let session = RfvpSession::create(
            files,
            vec![],
            default_ttf,
            "auto",
            48000,
            Arc::new(MemReader(data)),
            Arc::new(SaveOverlayStorage::new_memory(vec![])),
            Some(hook_bytes),
        )
        .expect("session boot with 5 MiB Pan-CJK game font");

        let fm = session.game_data.fontface_manager();
        assert!(fm.prefer_default_font());
        // 5 MiB Pan-CJK + small subset font loaded; 33 MiB oversized font skipped.
        assert_eq!(fm.get_font_count(), 2);

        let full_id = (0..fm.get_font_count())
            .find(|&id| fm.get_font_name(id).as_deref() == Some("SourceHanSansSC"))
            .expect("SourceHanSansSC loaded");
        let subset_id = (0..fm.get_font_count())
            .find(|&id| fm.get_font_name(id).as_deref() == Some("SubsetSC"))
            .expect("SubsetSC loaded");

        // Full-SC >4 MiB game font is preserved; subsetted SC game font switches to DefaultSC.
        assert_eq!(fm.get_font(full_id).metrics('鲷', 20.0).advance_width, 15.0);
        assert_eq!(fm.get_font(subset_id).metrics('这', 20.0).advance_width, 10.0);

        for text in INCIDENT_STRINGS {
            for ch in text.chars() {
                assert!(fm.get_font(full_id).has_glyph(ch), "full_id missing '{ch}'");
                assert!(
                    fm.get_font(subset_id).has_glyph(ch),
                    "default fallback missing '{ch}'"
                );
            }
        }
    }
}
