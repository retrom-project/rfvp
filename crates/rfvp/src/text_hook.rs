#[cfg(feature = "no_std")]
use alloc::{
    borrow::ToOwned,
    format,
    string::String,
    vec::Vec,
};
use core::fmt;
use std::collections::{HashMap, HashSet};
use std::sync::Mutex;

use anyhow::{bail, ensure, Result};

pub const TEXT_HOOK_MAGIC: &[u8; 8] = b"RTXTTHK1";
pub const TEXT_HOOK_VERSION: u32 = 1;
pub const TEXT_HOOK_FLAG_FONT_PRIORITY: u32 = 1 << 0;

const MAX_TEXT_HOOK_BYTES: usize = 64 * 1024 * 1024;
const MAX_SECTION_ENTRIES: usize = 2_000_000;
const MAX_STRING_BYTES: usize = 1_048_576;
const MAX_RUNTIME_TRANSLATED_OUTPUTS: usize = 65_536;

/// Unified zero-latency `RTXTTHK1` external text hook dictionary for RFVP.
///
/// Supports O(1) optional `by_id` lookups (exact string id or decimal / `0x...` hex
/// HCB `ConstString` payload address), exact UTF-8 lookups (`by_text` / `speakers`),
/// `\r\n` -> `\n` normalization, leading/trailing whitespace & fullwidth space
/// (`\u{3000}`) preservation, `【speaker】` wrapping/unwrapping, FVP `[ruby|base]`
/// stripping fallback, FVP `{n}` wait token preservation/segmentation, `<gaiji>`
/// special-unit preservation, multiline per-line fallback, and a double-translation
/// guard so backlog/history/legacy re-prints are never translated twice.
pub struct TextHook {
    has_text_rules: bool,
    font_priority: bool,
    speakers: HashMap<String, String>,
    by_id: HashMap<String, String>,
    by_addr: HashMap<u32, String>,
    by_text: HashMap<String, String>,
    /// Non-identity translated target strings that do not collide with any source key.
    /// Protects restored-save / backlog display strings from partial or multiline
    /// re-translation even across fresh sessions.
    static_translated_outputs: HashSet<String>,
    /// Runtime outputs emitted by `resolve_text` / `resolve_speaker` in this session
    /// (including composed multiline, `【speaker】`, or `{n}`-wrapped outputs).
    runtime_translated_outputs: Mutex<HashSet<String>>,
}

impl Default for TextHook {
    fn default() -> Self {
        Self {
            has_text_rules: false,
            font_priority: false,
            speakers: HashMap::new(),
            by_id: HashMap::new(),
            by_addr: HashMap::new(),
            by_text: HashMap::new(),
            static_translated_outputs: HashSet::new(),
            runtime_translated_outputs: Mutex::new(HashSet::new()),
        }
    }
}

impl fmt::Debug for TextHook {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TextHook")
            .field("has_text_rules", &self.has_text_rules)
            .field("font_priority", &self.font_priority)
            .field("speakers_len", &self.speakers.len())
            .field("by_id_len", &self.by_id.len())
            .field("by_text_len", &self.by_text.len())
            .finish()
    }
}

impl Clone for TextHook {
    fn clone(&self) -> Self {
        let runtime = self
            .runtime_translated_outputs
            .lock()
            .map(|guard| guard.clone())
            .unwrap_or_default();
        Self {
            has_text_rules: self.has_text_rules,
            font_priority: self.font_priority,
            speakers: self.speakers.clone(),
            by_id: self.by_id.clone(),
            by_addr: self.by_addr.clone(),
            by_text: self.by_text.clone(),
            static_translated_outputs: self.static_translated_outputs.clone(),
            runtime_translated_outputs: Mutex::new(runtime),
        }
    }
}

impl TextHook {
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        ensure!(
            bytes.len() >= 28 && bytes.len() <= MAX_TEXT_HOOK_BYTES,
            "RTXTTHK1 payload size {} is out of bounds",
            bytes.len()
        );
        ensure!(&bytes[..8] == TEXT_HOOK_MAGIC, "RTXTTHK1 has invalid magic");
        let version = u32::from_le_bytes(bytes[8..12].try_into().expect("4-byte version"));
        ensure!(
            version == TEXT_HOOK_VERSION,
            "RTXTTHK1 unsupported version {version}"
        );
        let flags = u32::from_le_bytes(bytes[12..16].try_into().expect("4-byte flags"));
        let font_priority = (flags & TEXT_HOOK_FLAG_FONT_PRIORITY) != 0;

        let mut pos = 16usize;
        let speakers = read_section(bytes, &mut pos, "speakers")?;
        let by_id = read_section(bytes, &mut pos, "by_id")?;
        let by_text = read_section(bytes, &mut pos, "by_text")?;
        if pos != bytes.len() {
            bail!("RTXTTHK1 has {} trailing bytes", bytes.len() - pos);
        }

        let mut by_addr = HashMap::new();
        for (key, value) in &by_id {
            if let Some(addr) = parse_u32_id(key) {
                by_addr.entry(addr).or_insert_with(|| value.clone());
            }
        }

        let mut static_translated_outputs = HashSet::new();
        for (k, v) in speakers.iter().chain(by_id.iter()).chain(by_text.iter()) {
            if v.is_empty() || v == k {
                continue;
            }
            if !by_text.contains_key(v) && !speakers.contains_key(v) {
                static_translated_outputs.insert(v.clone());
            }
            let trimmed = v.trim();
            if !trimmed.is_empty()
                && trimmed != v
                && !by_text.contains_key(trimmed)
                && !speakers.contains_key(trimmed)
            {
                static_translated_outputs.insert(trimmed.to_owned());
            }
        }

        let has_text_rules = !speakers.is_empty() || !by_id.is_empty() || !by_text.is_empty();
        Ok(Self {
            has_text_rules,
            font_priority,
            speakers,
            by_id,
            by_addr,
            by_text,
            static_translated_outputs,
            runtime_translated_outputs: Mutex::new(HashSet::new()),
        })
    }

    pub fn font_priority(&self) -> bool {
        self.font_priority
    }

    pub fn has_text_rules(&self) -> bool {
        self.has_text_rules
    }

    /// Resolve a translation entry by optional string or numeric (`decimal` / `0x...` hex) ID.
    pub fn resolve_by_id(&self, id: &str) -> Option<&str> {
        if !self.has_text_rules || id.is_empty() {
            return None;
        }
        if let Some(mapped) = self.by_id.get(id) {
            return Some(mapped.as_str());
        }
        if let Some(addr) = parse_u32_id(id) {
            if let Some(mapped) = self.by_addr.get(&addr) {
                return Some(mapped.as_str());
            }
        }
        None
    }

    /// Resolve display / dialogue / choice text.
    ///
    /// Lookup order:
    /// 1. Optional `id` match in `by_id` (exact string, decimal, or `0x...` hex address).
    /// 2. Double-translation guard (skips strings already produced by this hook).
    /// 3. Whole-text match (`by_text`, `speakers`, `\r\n` -> `\n` normalization, whitespace &
    ///    `\u{3000}` preservation, `【speaker】` unwrap, outer `{n}` wait peeling,
    ///    `[ruby|base]` stripping fallback, and inline `{n}` wait segmentation while
    ///    keeping `<gaiji>` units untouched).
    /// 4. Multi-line `\n` per-line fallback when at least two non-empty lines are present.
    pub fn resolve_text(&self, text: &str, id: Option<&str>) -> Option<String> {
        if !self.has_text_rules || text.is_empty() {
            return None;
        }

        if let Some(id_str) = id {
            if let Some(mapped) = self.resolve_by_id(id_str) {
                if mapped == text {
                    return None;
                }
                self.record_translated_text(mapped);
                return Some(mapped.to_owned());
            }
        }

        if self.is_already_translated(text) {
            return None;
        }

        let resolved = self
            .resolve_text_whole(text)
            .or_else(|| self.resolve_multiline(text))?;

        if resolved == text {
            return None;
        }
        self.record_translated_text(&resolved);
        Some(resolved)
    }

    /// Resolve a speaker name: checks `speakers`, then `by_text`, `\r\n` normalization,
    /// whitespace & `\u{3000}` preservation, `【speaker】` wrapping/unwrapping, and
    /// `[ruby|base]` fallback, with double-translation protection.
    pub fn resolve_speaker(&self, name: &str) -> Option<String> {
        if !self.has_text_rules || name.is_empty() {
            return None;
        }
        if self.is_already_translated(name) {
            return None;
        }

        let resolved = self.resolve_speaker_inner(name)?;
        if resolved == name {
            return None;
        }
        self.record_translated_speaker(&resolved);
        Some(resolved)
    }

    fn resolve_speaker_inner(&self, name: &str) -> Option<String> {
        if let Some(mapped) = self.speakers.get(name) {
            return Some(mapped.clone());
        }
        if let Some(mapped) = self.by_text.get(name) {
            return Some(mapped.clone());
        }
        if name.contains("\r\n") {
            let normalized = name.replace("\r\n", "\n");
            if let Some(mapped) = self.speakers.get(&normalized) {
                return Some(mapped.clone());
            }
            if let Some(mapped) = self.by_text.get(&normalized) {
                return Some(mapped.clone());
            }
        }

        let (leading, trimmed, trailing) = split_whitespace(name);
        if trimmed.is_empty() {
            return None;
        }
        if trimmed != name {
            if self.is_already_translated(trimmed) {
                return None;
            }
            if let Some(mapped) = self.speakers.get(trimmed) {
                return Some(format!("{leading}{mapped}{trailing}"));
            }
            if let Some(mapped) = self.by_text.get(trimmed) {
                return Some(format!("{leading}{mapped}{trailing}"));
            }
            if trimmed.contains("\r\n") {
                let normalized = trimmed.replace("\r\n", "\n");
                if let Some(mapped) = self.speakers.get(&normalized) {
                    return Some(format!("{leading}{mapped}{trailing}"));
                }
                if let Some(mapped) = self.by_text.get(&normalized) {
                    return Some(format!("{leading}{mapped}{trailing}"));
                }
            }
        }
        if let Some(inner) = unwrap_lenticular_brackets(trimmed) {
            if self.is_already_translated(inner) {
                return None;
            }
            if let Some(mapped) = self.speakers.get(inner) {
                return Some(format!("{leading}\u{3010}{mapped}\u{3011}{trailing}"));
            }
            if let Some(stripped_inner) = strip_fvp_ruby_tags(inner) {
                if let Some(mapped) = self.speakers.get(&stripped_inner) {
                    return Some(format!("{leading}\u{3010}{mapped}\u{3011}{trailing}"));
                }
            }
        }
        if let Some(stripped) = strip_fvp_ruby_tags(trimmed) {
            if let Some(mapped) = self.speakers.get(&stripped) {
                return Some(format!("{leading}{mapped}{trailing}"));
            }
            if let Some(mapped) = self.by_text.get(&stripped) {
                return Some(format!("{leading}{mapped}{trailing}"));
            }
        }
        None
    }

    fn resolve_multiline(&self, text: &str) -> Option<String> {
        if !text.contains('\n') {
            return None;
        }
        let normalized_owned;
        let source = if text.contains("\r\n") {
            normalized_owned = text.replace("\r\n", "\n");
            normalized_owned.as_str()
        } else {
            text
        };

        let non_empty_lines = source
            .split('\n')
            .filter(|line| !line.trim().is_empty())
            .count();
        if non_empty_lines < 2 {
            return None;
        }

        let mut changed = false;
        let mut lines = Vec::new();
        for line in source.split('\n') {
            if !line.is_empty() && !self.is_already_translated(line) {
                if let Some(mapped) = self.resolve_text_whole(line) {
                    if mapped != line {
                        changed = true;
                        lines.push(mapped);
                        continue;
                    }
                }
            }
            lines.push(line.to_owned());
        }
        changed.then(|| lines.join("\n"))
    }

    fn resolve_text_whole(&self, text: &str) -> Option<String> {
        if text.is_empty() || self.is_already_translated(text) {
            return None;
        }
        if let Some(mapped) = self.lookup_direct_text(text) {
            return Some(mapped);
        }

        let (leading, trimmed, trailing) = split_whitespace(text);
        if trimmed.is_empty() {
            return None;
        }
        if let Some(mapped) = self.resolve_trimmed_text(trimmed, trimmed != text) {
            return Some(format!("{leading}{mapped}{trailing}"));
        }
        None
    }

    fn lookup_direct_text(&self, text: &str) -> Option<String> {
        if let Some(mapped) = self.by_text.get(text) {
            return Some(mapped.clone());
        }
        if let Some(mapped) = self.speakers.get(text) {
            return Some(mapped.clone());
        }
        if text.contains("\r\n") {
            let normalized = text.replace("\r\n", "\n");
            if let Some(mapped) = self.by_text.get(&normalized) {
                return Some(mapped.clone());
            }
            if let Some(mapped) = self.speakers.get(&normalized) {
                return Some(mapped.clone());
            }
        }
        None
    }

    fn resolve_trimmed_text(&self, trimmed: &str, check_direct: bool) -> Option<String> {
        if self.is_already_translated(trimmed) {
            return None;
        }
        if check_direct {
            if let Some(mapped) = self.lookup_direct_text(trimmed) {
                return Some(mapped);
            }
        }
        if let Some(inner) = unwrap_lenticular_brackets(trimmed) {
            if self.is_already_translated(inner) {
                return None;
            }
            if let Some(mapped) = self.speakers.get(inner) {
                return Some(format!("\u{3010}{mapped}\u{3011}"));
            }
            if let Some(stripped_inner) = strip_fvp_ruby_tags(inner) {
                if let Some(mapped) = self.speakers.get(&stripped_inner) {
                    return Some(format!("\u{3010}{mapped}\u{3011}"));
                }
            }
        }
        if let Some((lead_waits, core, trail_waits)) = peel_outer_wait_tokens(trimmed) {
            if let Some(mapped) = self.resolve_text_whole(core) {
                return Some(format!("{lead_waits}{mapped}{trail_waits}"));
            }
        }
        if let Some(stripped) = strip_fvp_ruby_tags(trimmed) {
            if let Some(mapped) = self.lookup_direct_text(&stripped) {
                return Some(mapped);
            }
            if let Some(inner) = unwrap_lenticular_brackets(&stripped) {
                if !self.is_already_translated(inner) {
                    if let Some(mapped) = self.speakers.get(inner) {
                        return Some(format!("\u{3010}{mapped}\u{3011}"));
                    }
                }
            }
        }
        if let Some(mapped) = self.resolve_inline_waits(trimmed) {
            return Some(mapped);
        }
        None
    }

    fn resolve_inline_waits(&self, text: &str) -> Option<String> {
        let segments = split_inline_wait_tokens(text)?;
        let mut out = String::with_capacity(text.len());
        let mut changed = false;
        for (is_wait, seg) in segments {
            if is_wait {
                out.push_str(seg);
                continue;
            }
            if !seg.is_empty() && !self.is_already_translated(seg) {
                if let Some(mapped) = self.resolve_text_whole(seg) {
                    if mapped != seg {
                        changed = true;
                        out.push_str(&mapped);
                        continue;
                    }
                }
            }
            out.push_str(seg);
        }
        (changed && out != text).then_some(out)
    }

    fn is_already_translated(&self, text: &str) -> bool {
        if text.is_empty() {
            return false;
        }
        let trimmed = text.trim();
        if self.static_translated_outputs.contains(text)
            || (!trimmed.is_empty()
                && trimmed != text
                && self.static_translated_outputs.contains(trimmed))
        {
            return true;
        }
        if let Ok(guard) = self.runtime_translated_outputs.lock() {
            if guard.contains(text) {
                return true;
            }
            if !trimmed.is_empty() && trimmed != text && guard.contains(trimmed) {
                return true;
            }
        }
        false
    }

    fn record_translated_text(&self, text: &str) {
        if text.is_empty() {
            return;
        }
        if let Ok(mut guard) = self.runtime_translated_outputs.lock() {
            insert_runtime_output(&mut guard, text);
            let trimmed = text.trim();
            if !trimmed.is_empty() && trimmed != text {
                insert_runtime_output(&mut guard, trimmed);
            }
            if let Some(inner) = unwrap_lenticular_brackets(trimmed) {
                if !inner.is_empty() {
                    insert_runtime_output(&mut guard, inner);
                }
            }
        }
    }

    fn record_translated_speaker(&self, name: &str) {
        if name.is_empty() {
            return;
        }
        if let Ok(mut guard) = self.runtime_translated_outputs.lock() {
            insert_runtime_output(&mut guard, name);
            let trimmed = name.trim();
            if !trimmed.is_empty() {
                if trimmed != name {
                    insert_runtime_output(&mut guard, trimmed);
                }
                if let Some(inner) = unwrap_lenticular_brackets(trimmed) {
                    if !inner.is_empty() {
                        insert_runtime_output(&mut guard, inner);
                    }
                } else {
                    let wrapped = format!("\u{3010}{trimmed}\u{3011}");
                    insert_runtime_output(&mut guard, &wrapped);
                }
            }
        }
    }
}

fn insert_runtime_output(set: &mut HashSet<String>, value: &str) {
    if value.is_empty() || set.contains(value) {
        return;
    }
    if set.len() >= MAX_RUNTIME_TRANSLATED_OUTPUTS {
        return;
    }
    set.insert(value.to_owned());
}

fn parse_u32_id(s: &str) -> Option<u32> {
    let s = s.trim();
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        u32::from_str_radix(hex, 16).ok()
    } else {
        s.parse::<u32>().ok()
    }
}

fn split_whitespace(text: &str) -> (&str, &str, &str) {
    let trimmed_start = text.trim_start();
    let lead_len = text.len() - trimmed_start.len();
    let trimmed = trimmed_start.trim_end();
    let trail_start = lead_len + trimmed.len();
    (&text[..lead_len], trimmed, &text[trail_start..])
}

fn unwrap_lenticular_brackets(s: &str) -> Option<&str> {
    s.strip_prefix('\u{3010}')
        .and_then(|rest| rest.strip_suffix('\u{3011}'))
}

/// Parse an FVP `{n}` wait token starting at byte offset `start`.
/// Returns the byte offset immediately after `}` when `n` consists of one or more ASCII digits.
fn parse_wait_token_at(s: &str, start: usize) -> Option<usize> {
    let bytes = s.as_bytes();
    if bytes.get(start) != Some(&b'{') {
        return None;
    }
    let mut j = start + 1;
    while j < bytes.len() && bytes[j].is_ascii_digit() {
        j += 1;
    }
    if j > start + 1 && bytes.get(j) == Some(&b'}') {
        Some(j + 1)
    } else {
        None
    }
}

/// Returns true if byte offset `pos` falls inside an active `<...>` special-unit span.
fn is_inside_gaiji_span(s: &str, pos: usize) -> bool {
    let bytes = s.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() && i <= pos {
        if bytes[i] == b'<' {
            if let Some(rel_end) = s[i + 1..].find('>') {
                let end = i + 1 + rel_end;
                if pos >= i && pos <= end {
                    return true;
                }
                i = end + 1;
                continue;
            }
            return false;
        }
        i += 1;
    }
    false
}

/// Peels one or more leading and/or trailing FVP `{n}` wait tokens while leaving `<...>`
/// special-unit spans intact.
fn peel_outer_wait_tokens(s: &str) -> Option<(&str, &str, &str)> {
    let mut lead_end = 0usize;
    while let Some(next) = parse_wait_token_at(s, lead_end) {
        lead_end = next;
    }

    let bytes = s.as_bytes();
    let mut trail_start = s.len();
    while trail_start > lead_end && bytes[trail_start - 1] == b'}' {
        let mut j = trail_start - 1;
        while j > lead_end && bytes[j - 1].is_ascii_digit() {
            j -= 1;
        }
        if j < trail_start - 1
            && j > lead_end
            && bytes[j - 1] == b'{'
            && !is_inside_gaiji_span(s, j - 1)
        {
            trail_start = j - 1;
        } else {
            break;
        }
    }

    if lead_end == 0 && trail_start == s.len() {
        return None;
    }
    let core = &s[lead_end..trail_start];
    if core.is_empty() {
        return None;
    }
    Some((&s[..lead_end], core, &s[trail_start..]))
}

/// Splits `s` around FVP `{n}` wait tokens, returning `(is_wait_token, slice)` segments.
/// `<...>` special units are treated as opaque literal text so gaiji tags are never split
/// or corrupted. Returns `None` if no `{n}` wait token exists outside `<...>`.
fn split_inline_wait_tokens(s: &str) -> Option<Vec<(bool, &str)>> {
    if !s.contains('{') || !s.contains('}') {
        return None;
    }
    let bytes = s.as_bytes();
    let mut out = Vec::new();
    let mut seg_start = 0usize;
    let mut i = 0usize;
    let mut has_wait = false;

    while i < bytes.len() {
        if bytes[i] == b'<' {
            if let Some(rel_end) = s[i + 1..].find('>') {
                i = i + 1 + rel_end + 1;
                continue;
            }
        }
        if let Some(end) = parse_wait_token_at(s, i) {
            if i > seg_start {
                out.push((false, &s[seg_start..i]));
            }
            out.push((true, &s[i..end]));
            has_wait = true;
            i = end;
            seg_start = end;
            continue;
        }
        let ch_len = s[i..].chars().next().map_or(1, char::len_utf8);
        i += ch_len;
    }

    if !has_wait {
        return None;
    }
    if seg_start < s.len() {
        out.push((false, &s[seg_start..]));
    }
    Some(out)
}

/// Strips FVP inline ruby tags `[ruby|base]` down to `base` for fallback dictionary lookup.
/// `<...>` special-unit gaiji spans are copied verbatim and never corrupted.
fn strip_fvp_ruby_tags(s: &str) -> Option<String> {
    if !s.contains('[') || !s.contains('|') || !s.contains(']') {
        return None;
    }
    let chrs: Vec<char> = s.chars().collect();
    let mut out = String::with_capacity(s.len());
    let mut stripped = false;
    let mut i = 0usize;

    while i < chrs.len() {
        if chrs[i] == '<' {
            if let Some(rel_end) = chrs[i + 1..].iter().position(|&c| c == '>') {
                let end = i + 1 + rel_end;
                for &c in &chrs[i..=end] {
                    out.push(c);
                }
                i = end + 1;
                continue;
            }
        }
        if chrs[i] == '[' {
            let mut bar_idx: Option<usize> = None;
            let mut end_idx: Option<usize> = None;
            let mut j = i + 1;
            while j < chrs.len() {
                if chrs[j] == '|' {
                    bar_idx = Some(j);
                    break;
                }
                if chrs[j] == ']' || chrs[j] == '[' {
                    break;
                }
                j += 1;
            }
            if let Some(bar) = bar_idx {
                let mut k = bar + 1;
                while k < chrs.len() {
                    if chrs[k] == ']' {
                        end_idx = Some(k);
                        break;
                    }
                    if chrs[k] == '[' {
                        break;
                    }
                    k += 1;
                }
            }
            if let (Some(bar), Some(end)) = (bar_idx, end_idx) {
                for &c in &chrs[bar + 1..end] {
                    out.push(c);
                }
                stripped = true;
                i = end + 1;
                continue;
            }
        }
        out.push(chrs[i]);
        i += 1;
    }

    stripped.then_some(out)
}

fn read_section(bytes: &[u8], pos: &mut usize, label: &str) -> Result<HashMap<String, String>> {
    ensure!(
        *pos + 4 <= bytes.len(),
        "RTXTTHK1 truncated reading {label} count"
    );
    let count =
        u32::from_le_bytes(bytes[*pos..*pos + 4].try_into().expect("4-byte count")) as usize;
    *pos += 4;
    ensure!(
        count <= MAX_SECTION_ENTRIES,
        "RTXTTHK1 {label} entry count {count} exceeds limit"
    );
    let remaining_pairs = (bytes.len() - *pos) / 8;
    ensure!(
        count <= remaining_pairs,
        "RTXTTHK1 truncated reading {label} entries"
    );
    let mut map = HashMap::with_capacity(count);
    for index in 0..count {
        let key = read_utf8_string(bytes, pos, label, index)?;
        let value = read_utf8_string(bytes, pos, label, index)?;
        map.insert(key, value);
    }
    Ok(map)
}

fn read_utf8_string(bytes: &[u8], pos: &mut usize, label: &str, index: usize) -> Result<String> {
    ensure!(
        *pos + 4 <= bytes.len(),
        "RTXTTHK1 truncated reading {label}[{index}] length"
    );
    let len = u32::from_le_bytes(bytes[*pos..*pos + 4].try_into().expect("4-byte len")) as usize;
    *pos += 4;
    ensure!(
        len <= MAX_STRING_BYTES,
        "RTXTTHK1 {label}[{index}] exceeds string byte limit"
    );
    let end = pos
        .checked_add(len)
        .ok_or_else(|| anyhow::anyhow!("RTXTTHK1 offset overflow in {label}[{index}]"))?;
    ensure!(
        end <= bytes.len(),
        "RTXTTHK1 {label}[{index}] extends past payload end"
    );
    let text = core::str::from_utf8(&bytes[*pos..end])
        .map_err(|err| anyhow::anyhow!("RTXTTHK1 {label}[{index}] is invalid UTF-8: {err}"))?;
    *pos = end;
    Ok(text.to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(crate) fn encode_text_hook(
        font_priority: bool,
        speakers: &[(&str, &str)],
        by_id: &[(&str, &str)],
        by_text: &[(&str, &str)],
    ) -> Vec<u8> {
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
            for &(key, val) in section {
                out.extend_from_slice(&(key.len() as u32).to_le_bytes());
                out.extend_from_slice(key.as_bytes());
                out.extend_from_slice(&(val.len() as u32).to_le_bytes());
                out.extend_from_slice(val.as_bytes());
            }
        }
        out
    }

    #[test]
    fn parses_and_resolves_text_speakers_and_ids() {
        let payload = encode_text_hook(
            true,
            &[("Alice", "爱丽丝"), ("共有", "说话人译名")],
            &[
                ("4779", "按十进制ID译文"),
                ("0x00002000", "按十六进制ID译文"),
                ("line_01", "按字符串ID译文"),
            ],
            &[
                ("共有", "正文译名"),
                ("おはよう。", "早上好。"),
                ("元気？", "还好吗？"),
                ("一行目\n二行目", "第一行\n第二行"),
                ("漢字のテスト", "汉字测试"),
                ("[とくべつ|特別]", "[特殊|特别]"),
                ("好き<heart>", "喜欢<heart>"),
                ("<star>漢字", "<star>汉字"),
            ],
        );
        let hook = TextHook::parse(&payload).expect("valid RTXTTHK1");
        assert!(hook.has_text_rules());
        assert!(hook.font_priority());

        // ID matching: decimal, hex (case-insensitive / unpadded), and arbitrary string IDs.
        assert_eq!(
            hook.resolve_text("ignored", Some("4779")).as_deref(),
            Some("按十进制ID译文")
        );
        assert_eq!(
            hook.resolve_text("ignored", Some("0x12ab")).as_deref(),
            Some("按十进制ID译文")
        );
        assert_eq!(
            hook.resolve_text("ignored", Some("8192")).as_deref(),
            Some("按十六进制ID译文")
        );
        assert_eq!(
            hook.resolve_text("ignored", Some("0x2000")).as_deref(),
            Some("按十六进制ID译文")
        );
        assert_eq!(
            hook.resolve_text("ignored", Some("line_01")).as_deref(),
            Some("按字符串ID译文")
        );

        // Precedence: resolve_text prefers by_text; resolve_speaker prefers speakers.
        assert_eq!(hook.resolve_text("共有", None).as_deref(), Some("正文译名"));
        assert_eq!(hook.resolve_speaker("共有").as_deref(), Some("说话人译名"));

        // 【speaker】 wrapper & whitespace / fullwidth space (\u{3000}) preservation.
        assert_eq!(
            hook.resolve_text("【Alice】", None).as_deref(),
            Some("【爱丽丝】")
        );
        assert_eq!(
            hook.resolve_text("\u{3000}【Alice】\n", None).as_deref(),
            Some("\u{3000}【爱丽丝】\n")
        );
        assert_eq!(
            hook.resolve_speaker("  【Alice】 ").as_deref(),
            Some("  【爱丽丝】 ")
        );
        assert_eq!(
            hook.resolve_text("\u{3000}おはよう。\n", None).as_deref(),
            Some("\u{3000}早上好。\n")
        );

        // Exact multiline & CRLF normalization.
        assert_eq!(
            hook.resolve_text("一行目\n二行目", None).as_deref(),
            Some("第一行\n第二行")
        );
        assert_eq!(
            hook.resolve_text("一行目\r\n二行目", None).as_deref(),
            Some("第一行\n第二行")
        );

        // Per-line fallback when combined with speaker or untranslated line.
        assert_eq!(
            hook.resolve_text("【Alice】\nおはよう。", None).as_deref(),
            Some("【爱丽丝】\n早上好。")
        );
        assert_eq!(
            hook.resolve_text("【Alice】\r\nおはよう。", None).as_deref(),
            Some("【爱丽丝】\n早上好。")
        );

        // FVP [ruby|base]: exact match wins first, stripped base fallback when full misses.
        assert_eq!(
            hook.resolve_text("[とくべつ|特別]", None).as_deref(),
            Some("[特殊|特别]")
        );
        assert_eq!(
            hook.resolve_text("[かんじ|漢字]のテスト", None).as_deref(),
            Some("汉字测试")
        );

        // FVP {n} wait tokens: outer preservation & inline segmentation.
        assert_eq!(
            hook.resolve_text("{1}おはよう。{0}", None).as_deref(),
            Some("{1}早上好。{0}")
        );
        assert_eq!(
            hook.resolve_text("\u{3000}{2}[かんじ|漢字]のテスト{0}\n", None)
                .as_deref(),
            Some("\u{3000}{2}汉字测试{0}\n")
        );
        assert_eq!(
            hook.resolve_text("おはよう。{5}元気？", None).as_deref(),
            Some("早上好。{5}还好吗？")
        );
        assert_eq!(
            hook.resolve_text("{1}おはよう。{5}untouched{0}", None)
                .as_deref(),
            Some("{1}早上好。{5}untouched{0}")
        );

        // FVP <gaiji> units: exact match works, ruby strip preserves <gaiji>, and never strips <gaiji>.
        assert_eq!(
            hook.resolve_text("好き<heart>", None).as_deref(),
            Some("喜欢<heart>")
        );
        assert_eq!(
            hook.resolve_text("<star>[かんじ|漢字]", None).as_deref(),
            Some("<star>汉字")
        );
        assert_eq!(hook.resolve_text("<gaiji{1}>", None), None);
        assert_eq!(hook.resolve_text("おはよう。<heart>", None), None);
        assert_eq!(hook.resolve_text("untouched", None), None);
    }

    #[test]
    fn double_translation_guard_skips_already_translated_outputs() {
        let payload = encode_text_hook(
            true,
            &[("Alice", "Bob"), ("Bob", "SHOULD_NOT_HAPPEN")],
            &[("100", "阶段一")],
            &[
                ("阶段一", "阶段二"),
                ("原文A", "译文B"),
                ("译文B", "不应该二次翻译"),
                ("おはよう。", "早上好。"),
                ("早上好。", "二次翻译错误"),
            ],
        );
        let hook = TextHook::parse(&payload).expect("valid RTXTTHK1");

        // Direct text chain A -> B -> C must stop after first translation.
        let first = hook.resolve_text("原文A", None).expect("first translation");
        assert_eq!(first, "译文B");
        assert_eq!(hook.resolve_text(&first, None), None);
        assert_eq!(hook.resolve_text("\u{3000}译文B\n", None), None);

        // by_id output must not be re-translated by by_text when reprinted from backlog.
        let by_id_out = hook
            .resolve_text("原句", Some("100"))
            .expect("by_id translation");
        assert_eq!(by_id_out, "阶段一");
        assert_eq!(hook.resolve_text(&by_id_out, None), None);
        assert_eq!(hook.resolve_text(&by_id_out, Some("100")), None);

        // Speaker + dialogue combined into backlog must not double-translate either line.
        let speaker = hook.resolve_speaker("Alice").expect("speaker translation");
        assert_eq!(speaker, "Bob");
        assert_eq!(hook.resolve_speaker(&speaker), None);
        let line = hook.resolve_text("おはよう。", None).expect("line translation");
        assert_eq!(line, "早上好。");
        let backlog = format!("\u{3010}{speaker}\u{3011}\n{line}");
        assert_eq!(hook.resolve_text(&backlog, None), None);
    }

    #[test]
    fn rejects_invalid_rtxtthk1_payloads() {
        assert!(TextHook::parse(b"BADMAGIC").is_err());
        assert!(TextHook::parse(&[0u8; 27]).is_err());

        let mut wrong_version = encode_text_hook(true, &[], &[], &[]);
        wrong_version[8..12].copy_from_slice(&2u32.to_le_bytes());
        assert!(TextHook::parse(&wrong_version).is_err());

        let mut trailing = encode_text_hook(false, &[], &[], &[]);
        trailing.push(0);
        assert!(TextHook::parse(&trailing).is_err());

        // Truncated section with huge forged count must error cleanly without OOM.
        let mut forged = encode_text_hook(false, &[], &[], &[]);
        forged[16..20].copy_from_slice(&2_000_000u32.to_le_bytes());
        assert!(TextHook::parse(&forged).is_err());

        // Invalid UTF-8 in key/value must error.
        let mut bad_utf8 = encode_text_hook(false, &[], &[], &[("ab", "cd")]);
        let last = bad_utf8.len() - 1;
        bad_utf8[last] = 0xff;
        assert!(TextHook::parse(&bad_utf8).is_err());

        // Empty valid table has no text rules but preserves font_priority flag.
        let empty = encode_text_hook(true, &[], &[], &[]);
        let parsed = TextHook::parse(&empty).expect("empty valid table");
        assert!(!parsed.has_text_rules());
        assert!(parsed.font_priority());
    }
}
