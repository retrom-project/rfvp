//! Self-drawn in-canvas modal overlays for `ExitDialog` and legacy `SaveFile`/`LoadFile`.
//!
//! Renders purely to RGBA8 using the injected OFL font so zero browser `window.alert`,
//! `window.confirm`, or `window.prompt` calls ever occur on either WebGL2 or software paths.

use rfvp::font::{Font, LineMetrics};
use rfvp::subsystem::components::syscalls::legacy::{
    set_legacy_save_load_menu_visible, LegacySaveLoadRequest,
};
use rfvp::subsystem::world::GameData;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExitOutcome {
    Confirmed,
    Cancelled,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ExitButton {
    Yes,
    No,
}

pub struct ExitConfirmModal {
    active: bool,
    selected: ExitButton,
    hover: Option<ExitButton>,
    pressed: Option<ExitButton>,
    outcome: Option<ExitOutcome>,
    font: Font,
}

impl ExitConfirmModal {
    pub fn new(font: Font) -> Self {
        Self {
            active: false,
            selected: ExitButton::No,
            hover: None,
            pressed: None,
            outcome: None,
            font,
        }
    }

    pub fn is_active(&self) -> bool {
        self.active
    }

    pub fn open(&mut self) {
        self.active = true;
        self.selected = ExitButton::No;
        self.hover = None;
        self.pressed = None;
        self.outcome = None;
    }

    pub fn close(&mut self) {
        self.active = false;
        self.hover = None;
        self.pressed = None;
    }

    pub fn take_outcome(&mut self) -> Option<ExitOutcome> {
        self.outcome.take()
    }

    pub fn handle_key(&mut self, code: &str, pressed: bool) -> bool {
        if !self.active {
            return false;
        }
        if !pressed {
            return true;
        }
        match code {
            "Escape" => {
                self.outcome = Some(ExitOutcome::Cancelled);
                self.close();
            }
            "Enter" | "NumpadEnter" | "Space" => {
                self.outcome = Some(match self.selected {
                    ExitButton::Yes => ExitOutcome::Confirmed,
                    ExitButton::No => ExitOutcome::Cancelled,
                });
                self.close();
            }
            "ArrowLeft" | "ArrowRight" | "ArrowUp" | "ArrowDown" | "Tab" => {
                self.selected = match self.selected {
                    ExitButton::Yes => ExitButton::No,
                    ExitButton::No => ExitButton::Yes,
                };
            }
            _ => {}
        }
        true
    }

    pub fn handle_cursor(&mut self, x: i32, y: i32, size: (u32, u32)) -> bool {
        if !self.active {
            return false;
        }
        self.hover = self.hit_test(x, y, size);
        true
    }

    pub fn handle_pointer(&mut self, button: i32, pressed: bool, x: i32, y: i32, size: (u32, u32)) -> bool {
        if !self.active {
            return false;
        }
        if button != 0 {
            if !pressed && button == 2 {
                self.outcome = Some(ExitOutcome::Cancelled);
                self.close();
            }
            return true;
        }
        let hit = self.hit_test(x, y, size);
        self.hover = hit;
        if pressed {
            self.pressed = hit;
            if let Some(btn) = hit {
                self.selected = btn;
            }
        } else if let (Some(p), Some(h)) = (self.pressed.take(), hit) {
            if p == h {
                self.outcome = Some(match h {
                    ExitButton::Yes => ExitOutcome::Confirmed,
                    ExitButton::No => ExitOutcome::Cancelled,
                });
                self.close();
            }
        }
        true
    }

    fn layout(size: (u32, u32)) -> ((i32, i32, i32, i32), (i32, i32, i32, i32), (i32, i32, i32, i32)) {
        let vw = size.0.max(320) as i32;
        let vh = size.1.max(240) as i32;
        let pw = (vw * 3 / 5).clamp(280, vw - 32);
        let ph = (vh / 3).clamp(132, vh - 32);
        let px = (vw - pw) / 2;
        let py = (vh - ph) / 2;
        let bw = 104;
        let bh = 32;
        let gap = 24;
        let bx = px + (pw - (bw * 2 + gap)) / 2;
        let by = py + ph - 48;
        ((px, py, pw, ph), (bx, by, bw, bh), (bx + bw + gap, by, bw, bh))
    }

    fn hit_test(&self, x: i32, y: i32, size: (u32, u32)) -> Option<ExitButton> {
        let (_, yes, no) = Self::layout(size);
        if inside(x, y, yes) {
            Some(ExitButton::Yes)
        } else if inside(x, y, no) {
            Some(ExitButton::No)
        } else {
            None
        }
    }

    pub fn composite_rgba(&self, pixels: &mut [u8], width: u32, height: u32) {
        if !self.active {
            return;
        }
        let (panel, yes, no) = Self::layout((width, height));
        blend_rect(pixels, width, height, (0, 0, width as i32, height as i32), [0, 0, 0, 160]);
        fill_rect(pixels, width, height, panel, [238, 240, 245, 250]);
        stroke_rect(pixels, width, height, panel, [28, 32, 44, 255]);
        fill_rect(
            pixels,
            width,
            height,
            (panel.0 + 1, panel.1 + 1, panel.2 - 2, 30),
            [56, 76, 120, 255],
        );
        draw_text_left(
            &self.font,
            pixels,
            width,
            height,
            (panel.0 + 12, panel.1 + 5, panel.2 - 24, 22),
            16.0,
            [255, 255, 255, 255],
            "EXIT",
        );
        draw_text_left(
            &self.font,
            pixels,
            width,
            height,
            (panel.0 + 18, panel.1 + 44, panel.2 - 36, 26),
            16.0,
            [18, 22, 30, 255],
            "Are you sure you want to quit?",
        );
        draw_text_left(
            &self.font,
            pixels,
            width,
            height,
            (panel.0 + 18, panel.1 + 74, panel.2 - 36, 20),
            12.0,
            [68, 74, 88, 255],
            "Enter: confirm   Esc: cancel",
        );

        for (btn, rect, label) in [(ExitButton::Yes, yes, "YES"), (ExitButton::No, no, "NO")] {
            let bg = if self.selected == btn {
                [128, 162, 228, 255]
            } else if self.hover == Some(btn) {
                [218, 228, 246, 255]
            } else {
                [248, 249, 252, 255]
            };
            fill_rect(pixels, width, height, rect, bg);
            stroke_rect(pixels, width, height, rect, [32, 36, 48, 255]);
            draw_text_centered(&self.font, pixels, width, height, rect, 14.0, [16, 20, 28, 255], label);
        }
    }
}

const LEGACY_ROWS_PER_PAGE: usize = 10;
const LEGACY_PAGES: usize = 10;

pub struct LegacySaveLoadModal {
    active: bool,
    is_save: bool,
    page: usize,
    selected_row: usize,
    hover_row: Option<usize>,
    font: Font,
}

impl LegacySaveLoadModal {
    pub fn new(font: Font) -> Self {
        Self {
            active: false,
            is_save: false,
            page: 0,
            selected_row: 0,
            hover_row: None,
            font,
        }
    }

    pub fn is_active(&self) -> bool {
        self.active
    }

    pub fn open(&mut self, req: LegacySaveLoadRequest, gd: &mut GameData) {
        self.is_save = matches!(
            req,
            LegacySaveLoadRequest::SaveFile | LegacySaveLoadRequest::SaveTitle
        );
        self.active = true;
        self.hover_row = None;
        let nls = gd.get_nls();
        let _ = gd.save_manager_mut().refresh_all_savedata(nls);
        set_legacy_save_load_menu_visible(true);
    }

    pub fn close(&mut self) {
        self.active = false;
        self.hover_row = None;
        set_legacy_save_load_menu_visible(false);
    }

    fn current_slot(&self) -> u32 {
        (self.page * LEGACY_ROWS_PER_PAGE + self.selected_row) as u32
    }

    fn commit(&mut self, gd: &mut GameData) {
        let slot = self.current_slot();
        if self.is_save {
            gd.save_manager_mut()
                .request_direct_save_write_with_kind(slot, true);
        } else if gd.save_manager().test_save_slot(slot) {
            gd.save_manager_mut().request_load(slot);
        } else {
            return;
        }
        self.close();
    }

    pub fn handle_key(&mut self, code: &str, pressed: bool, gd: &mut GameData) -> bool {
        if !self.active {
            return false;
        }
        if !pressed {
            return true;
        }
        match code {
            "Escape" => self.close(),
            "ArrowUp" => {
                self.selected_row = (self.selected_row + LEGACY_ROWS_PER_PAGE - 1) % LEGACY_ROWS_PER_PAGE;
            }
            "ArrowDown" => {
                self.selected_row = (self.selected_row + 1) % LEGACY_ROWS_PER_PAGE;
            }
            "ArrowLeft" => {
                self.page = (self.page + LEGACY_PAGES - 1) % LEGACY_PAGES;
            }
            "ArrowRight" => {
                self.page = (self.page + 1) % LEGACY_PAGES;
            }
            "Enter" | "NumpadEnter" | "Space" => self.commit(gd),
            _ => {}
        }
        true
    }

    pub fn handle_cursor(&mut self, x: i32, y: i32, size: (u32, u32)) -> bool {
        if !self.active {
            return false;
        }
        let (panel, row_y0, row_h) = Self::layout(size);
        if x >= panel.0 + 16 && x < panel.0 + panel.2 - 16 && y >= row_y0 {
            let idx = ((y - row_y0) / row_h) as usize;
            self.hover_row = (idx < LEGACY_ROWS_PER_PAGE).then_some(idx);
        } else {
            self.hover_row = None;
        }
        true
    }

    pub fn handle_pointer(
        &mut self,
        button: i32,
        pressed: bool,
        x: i32,
        y: i32,
        size: (u32, u32),
        gd: &mut GameData,
    ) -> bool {
        if !self.active {
            return false;
        }
        if button == 2 && !pressed {
            self.close();
            return true;
        }
        if button != 0 || pressed {
            return true;
        }
        let (panel, row_y0, row_h) = Self::layout(size);
        let cancel_rect = (panel.0 + panel.2 - 110, panel.1 + panel.3 - 38, 94, 28);
        if inside(x, y, cancel_rect) {
            self.close();
            return true;
        }
        let prev_rect = (panel.0 + 16, panel.1 + panel.3 - 38, 72, 28);
        let next_rect = (panel.0 + 98, panel.1 + panel.3 - 38, 72, 28);
        if inside(x, y, prev_rect) {
            self.page = (self.page + LEGACY_PAGES - 1) % LEGACY_PAGES;
            return true;
        }
        if inside(x, y, next_rect) {
            self.page = (self.page + 1) % LEGACY_PAGES;
            return true;
        }
        if x >= panel.0 + 16 && x < panel.0 + panel.2 - 16 && y >= row_y0 {
            let idx = ((y - row_y0) / row_h) as usize;
            if idx < LEGACY_ROWS_PER_PAGE {
                self.selected_row = idx;
                self.commit(gd);
            }
        }
        true
    }

    fn layout(size: (u32, u32)) -> ((i32, i32, i32, i32), i32, i32) {
        let vw = size.0.max(320) as i32;
        let vh = size.1.max(240) as i32;
        let pw = (vw * 4 / 5).clamp(300, vw - 32);
        let ph = (vh * 4 / 5).clamp(220, vh - 32);
        let px = (vw - pw) / 2;
        let py = (vh - ph) / 2;
        let row_y0 = py + 42;
        let row_h = ((ph - 92) / LEGACY_ROWS_PER_PAGE as i32).max(16);
        ((px, py, pw, ph), row_y0, row_h)
    }

    pub(crate) fn format_slot_label(gd: &GameData, slot: u32) -> String {
        if gd.save_manager().test_save_slot(slot) {
            let year = gd.save_manager().get_year(slot);
            let month = gd.save_manager().get_month(slot);
            let day = gd.save_manager().get_day(slot);
            let hour = gd.save_manager().get_hour(slot);
            let minute = gd.save_manager().get_minute(slot);
            let stamp = if (2000..=9999).contains(&year)
                && (1..=12).contains(&month)
                && (1..=31).contains(&day)
                && hour <= 23
                && minute <= 59
            {
                format!("{:04}/{:02}/{:02} {:02}:{:02}  ", year, month, day, hour, minute)
            } else {
                String::new()
            };
            let title = gd.save_manager().get_save_scene_title(slot);
            let text = if title.is_empty() {
                gd.save_manager().get_save_title(slot)
            } else {
                title
            };
            let hooked = gd
                .text_hook()
                .and_then(|hook| hook.resolve_text(&text, None))
                .unwrap_or(text);
            let display = gd.motion_manager().text_manager().remap_display_text(&hooked);
            format!(
                "Slot {:03}  {}{}",
                slot + 1,
                stamp,
                if display.is_empty() { "Saved" } else { &display }
            )
        } else {
            format!("Slot {:03}  --- Empty ---", slot + 1)
        }
    }

    pub fn composite_rgba(&self, pixels: &mut [u8], width: u32, height: u32, gd: &GameData) {
        if !self.active {
            return;
        }
        let (panel, row_y0, row_h) = Self::layout((width, height));
        blend_rect(pixels, width, height, (0, 0, width as i32, height as i32), [0, 0, 0, 168]);
        fill_rect(pixels, width, height, panel, [238, 240, 245, 250]);
        stroke_rect(pixels, width, height, panel, [28, 32, 44, 255]);
        fill_rect(
            pixels,
            width,
            height,
            (panel.0 + 1, panel.1 + 1, panel.2 - 2, 32),
            [56, 76, 120, 255],
        );
        let heading = format!(
            "{}  (Page {}/{})",
            if self.is_save { "SAVE" } else { "LOAD" },
            self.page + 1,
            LEGACY_PAGES
        );
        draw_text_left(
            &self.font,
            pixels,
            width,
            height,
            (panel.0 + 12, panel.1 + 6, panel.2 - 24, 22),
            16.0,
            [255, 255, 255, 255],
            &heading,
        );

        for row in 0..LEGACY_ROWS_PER_PAGE {
            let slot = (self.page * LEGACY_ROWS_PER_PAGE + row) as u32;
            let ry = row_y0 + (row as i32) * row_h;
            let rect = (panel.0 + 16, ry, panel.2 - 32, row_h - 2);
            let bg = if row == self.selected_row {
                [140, 174, 234, 255]
            } else if self.hover_row == Some(row) {
                [218, 228, 246, 255]
            } else {
                [248, 249, 252, 255]
            };
            fill_rect(pixels, width, height, rect, bg);
            stroke_rect(pixels, width, height, rect, [180, 188, 204, 255]);
            let label = Self::format_slot_label(gd, slot);
            draw_text_left(
                &self.font,
                pixels,
                width,
                height,
                (rect.0 + 8, rect.1 + 2, rect.2 - 16, rect.3 - 4),
                13.0,
                [18, 22, 30, 255],
                &label,
            );
        }

        let prev_rect = (panel.0 + 16, panel.1 + panel.3 - 38, 72, 28);
        let next_rect = (panel.0 + 98, panel.1 + panel.3 - 38, 72, 28);
        let cancel_rect = (panel.0 + panel.2 - 110, panel.1 + panel.3 - 38, 94, 28);
        for (rect, label) in [(prev_rect, "PREV"), (next_rect, "NEXT"), (cancel_rect, "CANCEL")] {
            fill_rect(pixels, width, height, rect, [246, 248, 252, 255]);
            stroke_rect(pixels, width, height, rect, [32, 36, 48, 255]);
            draw_text_centered(&self.font, pixels, width, height, rect, 12.0, [18, 22, 30, 255], label);
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LegacyMenuButton {
    Save,
    Load,
}

/// Compact self-drawn top-left `[SAVE] [LOAD]` bar rendered ONLY for early FVP titles that
/// call `SaveLoadMenu(TRUE)` to unlock the engine's native menu bar rather than drawing their
/// own script-driven save/load screens.
pub struct LegacyMenuBar {
    hover: Option<LegacyMenuButton>,
    pressed: Option<LegacyMenuButton>,
    font: Font,
}

impl LegacyMenuBar {
    pub fn new(font: Font) -> Self {
        Self {
            hover: None,
            pressed: None,
            font,
        }
    }

    fn rects() -> ((i32, i32, i32, i32), (i32, i32, i32, i32)) {
        ((8, 8, 58, 24), (72, 8, 58, 24))
    }

    fn hit_test(x: i32, y: i32) -> Option<LegacyMenuButton> {
        let (save_r, load_r) = Self::rects();
        if inside(x, y, save_r) {
            Some(LegacyMenuButton::Save)
        } else if inside(x, y, load_r) {
            Some(LegacyMenuButton::Load)
        } else {
            None
        }
    }

    pub fn clear_state(&mut self) {
        self.hover = None;
        self.pressed = None;
    }

    pub fn handle_cursor(&mut self, x: i32, y: i32, visible: bool) {
        if !visible {
            self.hover = None;
            return;
        }
        self.hover = Self::hit_test(x, y);
    }

    pub fn handle_pointer(
        &mut self,
        button: i32,
        pressed: bool,
        x: i32,
        y: i32,
        visible: bool,
    ) -> (bool, Option<LegacySaveLoadRequest>) {
        if !visible {
            self.clear_state();
            return (false, None);
        }
        if button != 0 {
            return (false, None);
        }
        let hit = Self::hit_test(x, y);
        self.hover = hit;
        if pressed {
            if let Some(btn) = hit {
                self.pressed = Some(btn);
                return (true, None);
            }
            return (false, None);
        }
        if let Some(prev) = self.pressed.take() {
            let req = (hit == Some(prev)).then_some(match prev {
                LegacyMenuButton::Save => LegacySaveLoadRequest::SaveFile,
                LegacyMenuButton::Load => LegacySaveLoadRequest::LoadFile,
            });
            return (true, req);
        }
        (false, None)
    }

    pub fn composite_rgba(&self, pixels: &mut [u8], width: u32, height: u32) {
        let (save_r, load_r) = Self::rects();
        for (btn, rect, label) in [
            (LegacyMenuButton::Save, save_r, "SAVE"),
            (LegacyMenuButton::Load, load_r, "LOAD"),
        ] {
            let bg = if self.pressed == Some(btn) {
                [88, 124, 196, 255]
            } else if self.hover == Some(btn) {
                [60, 86, 138, 255]
            } else {
                [24, 34, 58, 255]
            };
            fill_rect(pixels, width, height, rect, bg);
            stroke_rect(pixels, width, height, rect, [172, 196, 240, 255]);
            draw_text_centered(
                &self.font,
                pixels,
                width,
                height,
                rect,
                14.0,
                [255, 255, 255, 255],
                label,
            );
        }
    }
}

fn inside(x: i32, y: i32, rect: (i32, i32, i32, i32)) -> bool {
    x >= rect.0 && x < rect.0 + rect.2 && y >= rect.1 && y < rect.1 + rect.3
}

fn fill_rect(pixels: &mut [u8], w: u32, h: u32, rect: (i32, i32, i32, i32), color: [u8; 4]) {
    let x0 = rect.0.max(0).min(w as i32) as u32;
    let y0 = rect.1.max(0).min(h as i32) as u32;
    let x1 = (rect.0 + rect.2).max(0).min(w as i32) as u32;
    let y1 = (rect.1 + rect.3).max(0).min(h as i32) as u32;
    let stride = (w as usize) * 4;
    for y in y0..y1 {
        let row = (y as usize) * stride;
        for x in x0..x1 {
            let off = row + (x as usize) * 4;
            pixels[off..off + 4].copy_from_slice(&color);
        }
    }
}

fn blend_rect(pixels: &mut [u8], w: u32, h: u32, rect: (i32, i32, i32, i32), color: [u8; 4]) {
    let x0 = rect.0.max(0).min(w as i32) as u32;
    let y0 = rect.1.max(0).min(h as i32) as u32;
    let x1 = (rect.0 + rect.2).max(0).min(w as i32) as u32;
    let y1 = (rect.1 + rect.3).max(0).min(h as i32) as u32;
    let stride = (w as usize) * 4;
    let a = color[3] as u32;
    let inv = 255 - a;
    for y in y0..y1 {
        let row = (y as usize) * stride;
        for x in x0..x1 {
            let off = row + (x as usize) * 4;
            pixels[off] = ((color[0] as u32 * a + pixels[off] as u32 * inv + 127) / 255) as u8;
            pixels[off + 1] = ((color[1] as u32 * a + pixels[off + 1] as u32 * inv + 127) / 255) as u8;
            pixels[off + 2] = ((color[2] as u32 * a + pixels[off + 2] as u32 * inv + 127) / 255) as u8;
            pixels[off + 3] = 255;
        }
    }
}

fn stroke_rect(pixels: &mut [u8], w: u32, h: u32, rect: (i32, i32, i32, i32), color: [u8; 4]) {
    fill_rect(pixels, w, h, (rect.0, rect.1, rect.2, 1), color);
    fill_rect(pixels, w, h, (rect.0, rect.1 + rect.3 - 1, rect.2, 1), color);
    fill_rect(pixels, w, h, (rect.0, rect.1, 1, rect.3), color);
    fill_rect(pixels, w, h, (rect.0 + rect.2 - 1, rect.1, 1, rect.3), color);
}

fn line_metrics(font: &Font, size: f32) -> LineMetrics {
    font.horizontal_line_metrics(size).unwrap_or(LineMetrics {
        ascent: size * 0.8,
        descent: -size * 0.2,
        line_gap: 0.0,
        new_line_size: size,
    })
}

fn draw_text_left(
    font: &Font,
    pixels: &mut [u8],
    w: u32,
    h: u32,
    rect: (i32, i32, i32, i32),
    size: f32,
    color: [u8; 4],
    text: &str,
) {
    let lm = line_metrics(font, size);
    let line_h = (lm.ascent - lm.descent).ceil() as i32;
    let baseline = rect.1 + ((rect.3 - line_h).max(0) / 2) + lm.ascent.ceil() as i32;
    let mut pen_x = rect.0;
    let max_x = rect.0 + rect.2;
    for ch in text.chars() {
        let (m, bmp) = font.rasterize(ch, size);
        let adv = m.advance_width.ceil() as i32;
        if pen_x + adv > max_x {
            break;
        }
        draw_glyph(
            pixels,
            w,
            h,
            pen_x + m.xmin,
            baseline - (m.ymin + m.height as i32),
            m.width as i32,
            m.height as i32,
            &bmp,
            color,
        );
        pen_x += adv;
    }
}

fn draw_text_centered(
    font: &Font,
    pixels: &mut [u8],
    w: u32,
    h: u32,
    rect: (i32, i32, i32, i32),
    size: f32,
    color: [u8; 4],
    text: &str,
) {
    let total_w: i32 = text
        .chars()
        .map(|ch| font.metrics(ch, size).advance_width.ceil() as i32)
        .sum();
    let start_x = rect.0 + ((rect.2 - total_w).max(0) / 2);
    draw_text_left(
        font,
        pixels,
        w,
        h,
        (start_x, rect.1, rect.2, rect.3),
        size,
        color,
        text,
    );
}

#[allow(clippy::too_many_arguments)]
fn draw_glyph(
    pixels: &mut [u8],
    w: u32,
    h: u32,
    gx: i32,
    gy: i32,
    gw: i32,
    gh: i32,
    bmp: &[u8],
    color: [u8; 4],
) {
    let stride = (w as usize) * 4;
    for yy in 0..gh {
        let py = gy + yy;
        if py < 0 || py >= h as i32 {
            continue;
        }
        for xx in 0..gw {
            let px = gx + xx;
            if px < 0 || px >= w as i32 {
                continue;
            }
            let cov = bmp.get((yy * gw + xx) as usize).copied().unwrap_or(0) as u32;
            if cov == 0 {
                continue;
            }
            let a = (color[3] as u32 * cov) / 255;
            let inv = 255 - a;
            let off = (py as usize) * stride + (px as usize) * 4;
            pixels[off] = ((color[0] as u32 * a + pixels[off] as u32 * inv + 127) / 255) as u8;
            pixels[off + 1] = ((color[1] as u32 * a + pixels[off + 1] as u32 * inv + 127) / 255) as u8;
            pixels[off + 2] = ((color[2] as u32 * a + pixels[off + 2] as u32 * inv + 127) / 255) as u8;
            pixels[off + 3] = 255;
        }
    }
}
