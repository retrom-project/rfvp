//! On-demand Range Content I/O storage, generic HCB/BCH script & encoding discovery,
//! and writable native save overlay bridged to the Worker SaveStore.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::sync::{Arc, Mutex};

use anyhow::{anyhow, bail, Result};
use rfvp::host_api::{RfvpError, RfvpFile, RfvpResult, RfvpStorage, RfvpWriteKind};
use rfvp::script::parser::{Nls, Parser};

#[cfg(target_arch = "wasm32")]
use wasm_bindgen::prelude::*;

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(js_name = rfvpReadAt, catch)]
    fn js_read_at(file_id: u32, offset: f64, out: &mut [u8]) -> Result<u32, JsValue>;

    #[wasm_bindgen(js_name = rfvpSaveWrite)]
    fn js_save_write(path: &str, bytes: &[u8], is_user_save: bool);

    #[wasm_bindgen(js_name = rfvpSaveRemove)]
    fn js_save_remove(path: &str);
}

#[cfg(not(target_arch = "wasm32"))]
fn js_read_at(_file_id: u32, _offset: f64, _out: &mut [u8]) -> Result<u32, String> {
    Err("rfvpReadAt is only available on wasm32".to_string())
}

#[cfg(not(target_arch = "wasm32"))]
fn js_save_write(_path: &str, _bytes: &[u8], _is_user_save: bool) {}

#[cfg(not(target_arch = "wasm32"))]
fn js_save_remove(_path: &str) {}

const MAX_RANGE_CHUNK: usize = 4 * 1024 * 1024;
const RANGE_WINDOW_BYTES: u64 = 256 * 1024;
const RANGE_WINDOW_MAX_REQ: usize = 256 * 1024;
const RANGE_WINDOW_BUDGET: usize = 12 * 1024 * 1024;
const SMALL_FILE_CACHE_MAX_FILE: u64 = 8 * 1024 * 1024;
const SMALL_FILE_CACHE_BUDGET: usize = 24 * 1024 * 1024;

pub trait RemoteReader: Send + Sync {
    fn read_exact(&self, file_id: u32, offset: u64, out: &mut [u8]) -> Result<()>;
}

pub struct WasmRemoteReader;

fn read_exact_chunked<F>(
    offset: u64,
    out: &mut [u8],
    max_chunk: usize,
    mut read_chunk: F,
) -> Result<()>
where
    F: FnMut(u64, &mut [u8]) -> Result<usize>,
{
    let step_cap = max_chunk.max(1);
    let mut done = 0usize;
    while done < out.len() {
        let cur_off = offset + done as u64;
        let step = (out.len() - done).min(step_cap);
        let read = read_chunk(cur_off, &mut out[done..done + step])?;
        if read != step {
            bail!("short range read: expected {step}, got {read}");
        }
        done += read;
    }
    Ok(())
}

impl RemoteReader for WasmRemoteReader {
    fn read_exact(&self, file_id: u32, offset: u64, out: &mut [u8]) -> Result<()> {
        // Contiguous chunked reads directly over Retrom Content I/O (`SYNC_WORKER` when available)
        // so Content I/O's AdaptiveWindowTracker scales smoothly from 256 KiB up to 2 MiB without
        // 2 MiB-strided 1-byte probes breaking sequential runs.
        read_exact_chunked(offset, out, MAX_RANGE_CHUNK, |cur_off, buf| {
            js_read_at(file_id, cur_off as f64, buf)
                .map(|n| n as usize)
                .map_err(|e| anyhow!("rfvpReadAt failed: {e:?}"))
        })
    }
}

#[derive(Debug, Clone)]
pub struct RemoteFileEntry {
    pub id: u32,
    pub path: String,
    pub size: u64,
}

#[derive(Default)]
struct RangeWindowCache {
    entries: HashMap<(u32, u64), Arc<[u8]>>,
    order: VecDeque<(u32, u64)>,
    total_bytes: usize,
}

impl RangeWindowCache {
    fn get(&self, key: (u32, u64)) -> Option<Arc<[u8]>> {
        self.entries.get(&key).cloned()
    }

    fn insert(&mut self, key: (u32, u64), data: Arc<[u8]>) {
        if self.entries.contains_key(&key) {
            return;
        }
        let len = data.len();
        while self.total_bytes + len > RANGE_WINDOW_BUDGET {
            let Some(evict) = self.order.pop_front() else {
                break;
            };
            if let Some(old) = self.entries.remove(&evict) {
                self.total_bytes = self.total_bytes.saturating_sub(old.len());
            }
        }
        self.total_bytes += len;
        self.entries.insert(key, data);
        self.order.push_back(key);
    }
}

#[derive(Default)]
struct SmallFileCache {
    entries: HashMap<u32, Arc<[u8]>>,
    order: VecDeque<u32>,
    total_bytes: usize,
}

impl SmallFileCache {
    fn get(&self, id: u32) -> Option<Arc<[u8]>> {
        self.entries.get(&id).cloned()
    }

    fn insert(&mut self, id: u32, data: Arc<[u8]>) {
        if self.entries.contains_key(&id) {
            return;
        }
        let len = data.len();
        if len > SMALL_FILE_CACHE_BUDGET {
            return;
        }
        while self.total_bytes + len > SMALL_FILE_CACHE_BUDGET {
            let Some(evict) = self.order.pop_front() else {
                break;
            };
            if let Some(old) = self.entries.remove(&evict) {
                self.total_bytes = self.total_bytes.saturating_sub(old.len());
            }
        }
        self.total_bytes += len;
        self.entries.insert(id, data);
        self.order.push_back(id);
    }
}

pub struct RemoteStorage {
    /// Lowercase normalized path -> entry (with original case preserved in `entry.path`).
    files: BTreeMap<String, RemoteFileEntry>,
    reader: Arc<dyn RemoteReader>,
    windows: Arc<Mutex<RangeWindowCache>>,
    small_files: Arc<Mutex<SmallFileCache>>,
}

impl RemoteStorage {
    pub fn new(entries: Vec<(String, u64)>, reader: Arc<dyn RemoteReader>) -> Self {
        let mut files = BTreeMap::new();
        for (idx, (raw_path, size)) in entries.into_iter().enumerate() {
            let clean = normalize_display_path(&raw_path);
            let key = clean.to_ascii_lowercase();
            if key.is_empty() {
                continue;
            }
            files.insert(
                key,
                RemoteFileEntry {
                    id: idx as u32,
                    path: clean,
                    size,
                },
            );
        }
        Self {
            files,
            reader,
            windows: Arc::new(Mutex::new(RangeWindowCache::default())),
            small_files: Arc::new(Mutex::new(SmallFileCache::default())),
        }
    }

    pub fn lookup(&self, path: &str) -> Option<&RemoteFileEntry> {
        let key = normalize_key(path);
        self.files.get(&key)
    }

    pub fn root_files(&self) -> Vec<&RemoteFileEntry> {
        self.files
            .values()
            .filter(|e| !e.path.contains('/') && !e.path.starts_with("._"))
            .collect()
    }

    pub fn read_entry_range(
        &self,
        entry: &RemoteFileEntry,
        offset: u64,
        out: &mut [u8],
    ) -> RfvpResult<usize> {
        if offset >= entry.size || out.is_empty() {
            return Ok(0);
        }
        let want = out.len().min((entry.size - offset) as usize);

        // Check small-file cache first.
        let cached = self.small_files.lock().unwrap().get(entry.id);
        if let Some(cached) = cached {
            let start = offset as usize;
            let end = (start + want).min(cached.len());
            let n = end.saturating_sub(start);
            out[..n].copy_from_slice(&cached[start..start + n]);
            return Ok(n);
        }

        // Large direct read bypasses window cache to avoid double-copying.
        if want > RANGE_WINDOW_MAX_REQ {
            self.reader
                .read_exact(entry.id, offset, &mut out[..want])
                .map_err(|_| RfvpError::Io)?;
            return Ok(want);
        }

        // Serve from aligned 256 KiB window cache (ideal for pack indices, OGG streaming, small CGs).
        let mut copied = 0usize;
        while copied < want {
            let cur = offset + copied as u64;
            let win_idx = cur / RANGE_WINDOW_BYTES;
            let win_off = win_idx * RANGE_WINDOW_BYTES;
            let win_len = (entry.size - win_off).min(RANGE_WINDOW_BYTES) as usize;
            let hit = self.windows.lock().unwrap().get((entry.id, win_idx));
            let data = if let Some(hit) = hit {
                hit
            } else {
                let mut buf = vec![0u8; win_len];
                self.reader
                    .read_exact(entry.id, win_off, &mut buf)
                    .map_err(|_| RfvpError::Io)?;
                let arc: Arc<[u8]> = buf.into();
                self.windows
                    .lock()
                    .unwrap()
                    .insert((entry.id, win_idx), arc.clone());
                arc
            };
            let in_win = (cur - win_off) as usize;
            let take = (want - copied).min(data.len().saturating_sub(in_win));
            if take == 0 {
                break;
            }
            out[copied..copied + take].copy_from_slice(&data[in_win..in_win + take]);
            copied += take;
        }
        Ok(copied)
    }

    pub fn entry_size(&self, path: &str) -> Option<u64> {
        self.lookup(path).map(|e| e.size)
    }

    pub fn read_entry_all(&self, entry: &RemoteFileEntry) -> RfvpResult<Vec<u8>> {
        if let Some(cached) = self.small_files.lock().unwrap().get(entry.id) {
            return Ok(cached.to_vec());
        }
        let size = usize::try_from(entry.size).map_err(|_| RfvpError::CapacityExceeded)?;
        let mut buf = vec![0u8; size];
        if size > 0 {
            self.reader
                .read_exact(entry.id, 0, &mut buf)
                .map_err(|_| RfvpError::Io)?;
        }
        if entry.size <= SMALL_FILE_CACHE_MAX_FILE {
            self.small_files
                .lock()
                .unwrap()
                .insert(entry.id, buf.clone().into());
        }
        Ok(buf)
    }
}

struct RemoteRangeFile {
    entry: RemoteFileEntry,
    reader: Arc<dyn RemoteReader>,
    windows: Arc<Mutex<RangeWindowCache>>,
    small_files: Arc<Mutex<SmallFileCache>>,
}

impl RfvpFile for RemoteRangeFile {
    fn len(&mut self) -> RfvpResult<u64> {
        Ok(self.entry.size)
    }

    fn read_at(&mut self, offset: u64, buf: &mut [u8]) -> RfvpResult<usize> {
        if offset >= self.entry.size || buf.is_empty() {
            return Ok(0);
        }
        let want = buf.len().min((self.entry.size - offset) as usize);
        let cached = self.small_files.lock().unwrap().get(self.entry.id);
        if let Some(cached) = cached {
            let start = offset as usize;
            let end = (start + want).min(cached.len());
            let n = end.saturating_sub(start);
            buf[..n].copy_from_slice(&cached[start..start + n]);
            return Ok(n);
        }
        if want > RANGE_WINDOW_MAX_REQ {
            self.reader
                .read_exact(self.entry.id, offset, &mut buf[..want])
                .map_err(|_| RfvpError::Io)?;
            return Ok(want);
        }
        let mut copied = 0usize;
        while copied < want {
            let cur = offset + copied as u64;
            let win_idx = cur / RANGE_WINDOW_BYTES;
            let win_off = win_idx * RANGE_WINDOW_BYTES;
            let win_len = (self.entry.size - win_off).min(RANGE_WINDOW_BYTES) as usize;
            let hit = self.windows.lock().unwrap().get((self.entry.id, win_idx));
            let data = if let Some(hit) = hit {
                hit
            } else {
                let mut tmp = vec![0u8; win_len];
                self.reader
                    .read_exact(self.entry.id, win_off, &mut tmp)
                    .map_err(|_| RfvpError::Io)?;
                let arc: Arc<[u8]> = tmp.into();
                self.windows
                    .lock()
                    .unwrap()
                    .insert((self.entry.id, win_idx), arc.clone());
                arc
            };
            let in_win = (cur - win_off) as usize;
            let take = (want - copied).min(data.len().saturating_sub(in_win));
            if take == 0 {
                break;
            }
            buf[copied..copied + take].copy_from_slice(&data[in_win..in_win + take]);
            copied += take;
        }
        Ok(copied)
    }
}

impl RfvpStorage for RemoteStorage {
    fn read(&self, path: &str) -> RfvpResult<Vec<u8>> {
        let entry = self.lookup(path).ok_or(RfvpError::NotFound)?;
        self.read_entry_all(entry)
    }

    fn write(&self, _path: &str, _bytes: &[u8]) -> RfvpResult<()> {
        Err(RfvpError::Unsupported)
    }

    fn exists(&self, path: &str) -> bool {
        self.lookup(path).is_some()
    }

    fn remove(&self, _path: &str) -> RfvpResult<()> {
        Err(RfvpError::Unsupported)
    }

    fn list(&self, dir: &str) -> RfvpResult<Vec<String>> {
        let dir_key = normalize_key(dir);
        let mut out = Vec::new();
        for (key, entry) in &self.files {
            let rest = if dir_key.is_empty() {
                key.as_str()
            } else {
                let Some(tail) = key.strip_prefix(&dir_key).and_then(|s| s.strip_prefix('/'))
                else {
                    continue;
                };
                tail
            };
            if !rest.is_empty() && !rest.contains('/') {
                let display_name = entry
                    .path
                    .rsplit_once('/')
                    .map(|(_, name)| name)
                    .unwrap_or(&entry.path);
                out.push(display_name.to_string());
            }
        }
        Ok(out)
    }

    fn open(&self, path: &str) -> RfvpResult<Box<dyn RfvpFile + Send>> {
        let entry = self.lookup(path).ok_or(RfvpError::NotFound)?.clone();
        Ok(Box::new(RemoteRangeFile {
            entry,
            reader: self.reader.clone(),
            windows: self.windows.clone(),
            small_files: self.small_files.clone(),
        }))
    }
}

struct SaveOverlayState {
    files: BTreeMap<String, Vec<u8>>,
    persisted: HashSet<String>,
    ephemeral: HashSet<String>,
}

/// Writable in-memory save storage synchronized to the Worker's SaveStore (`GAME_SAVE`).
///
/// Ephemeral engine-internal snapshots (`RfvpWriteKind::Ephemeral`) stay strictly in-RAM for
/// in-session operations (`Load(906)` Return-to-Title, Undo buffers, auto-save scratch) without
/// forwarding to the Worker `SaveStore` or triggering host save screenshots/uploads.
pub struct SaveOverlayStorage {
    state: Mutex<SaveOverlayState>,
    on_write: Option<Arc<dyn Fn(&str, &[u8], bool) + Send + Sync>>,
    on_remove: Option<Arc<dyn Fn(&str) + Send + Sync>>,
}

impl SaveOverlayStorage {
    pub fn new_wasm(initial: Vec<(String, Vec<u8>)>) -> Self {
        Self::new_with_hooks(
            initial,
            Some(Arc::new(|p, b, is_user_save| js_save_write(p, b, is_user_save))),
            Some(Arc::new(|p| js_save_remove(p))),
        )
    }

    pub fn new_memory(initial: Vec<(String, Vec<u8>)>) -> Self {
        Self::new_with_hooks(initial, None, None)
    }

    pub fn new_with_hooks(
        initial: Vec<(String, Vec<u8>)>,
        on_write: Option<Arc<dyn Fn(&str, &[u8], bool) + Send + Sync>>,
        on_remove: Option<Arc<dyn Fn(&str) + Send + Sync>>,
    ) -> Self {
        let mut files = BTreeMap::new();
        let mut persisted = HashSet::new();
        for (path, bytes) in initial {
            let key = normalize_key(&path);
            if !key.is_empty() {
                persisted.insert(key.clone());
                files.insert(key, bytes);
            }
        }
        Self {
            state: Mutex::new(SaveOverlayState {
                files,
                persisted,
                ephemeral: HashSet::new(),
            }),
            on_write,
            on_remove,
        }
    }

    pub fn snapshot(&self) -> BTreeMap<String, Vec<u8>> {
        self.state.lock().unwrap().files.clone()
    }
}

struct MemorySliceFile {
    bytes: Vec<u8>,
}

impl RfvpFile for MemorySliceFile {
    fn len(&mut self) -> RfvpResult<u64> {
        Ok(self.bytes.len() as u64)
    }

    fn read_at(&mut self, offset: u64, buf: &mut [u8]) -> RfvpResult<usize> {
        let Ok(start) = usize::try_from(offset) else {
            return Ok(0);
        };
        if start >= self.bytes.len() {
            return Ok(0);
        }
        let n = buf.len().min(self.bytes.len() - start);
        buf[..n].copy_from_slice(&self.bytes[start..start + n]);
        Ok(n)
    }
}

impl RfvpStorage for SaveOverlayStorage {
    fn read(&self, path: &str) -> RfvpResult<Vec<u8>> {
        let key = normalize_key(path);
        self.state
            .lock()
            .unwrap()
            .files
            .get(&key)
            .cloned()
            .ok_or(RfvpError::NotFound)
    }

    fn write(&self, path: &str, bytes: &[u8]) -> RfvpResult<()> {
        let key = normalize_key(path);
        let kind = if key == "save/rfvp_global.bin" {
            RfvpWriteKind::GlobalOrMetadata
        } else {
            RfvpWriteKind::UserSave
        };
        self.write_with_kind(path, bytes, kind)
    }

    fn write_with_kind(&self, path: &str, bytes: &[u8], kind: RfvpWriteKind) -> RfvpResult<()> {
        let key = normalize_key(path);
        if key.is_empty() {
            return Err(RfvpError::InvalidArgument);
        }
        let forward = {
            let mut st = self.state.lock().unwrap();
            st.files.insert(key.clone(), bytes.to_vec());
            match kind {
                RfvpWriteKind::Ephemeral => {
                    st.ephemeral.insert(key.clone());
                    None
                }
                RfvpWriteKind::GlobalOrMetadata => {
                    st.ephemeral.remove(&key);
                    st.persisted.insert(key.clone());
                    Some(false)
                }
                RfvpWriteKind::UserSave => {
                    st.ephemeral.remove(&key);
                    st.persisted.insert(key.clone());
                    Some(true)
                }
            }
        };
        if let (Some(is_user_save), Some(cb)) = (forward, &self.on_write) {
            cb(&key, bytes, is_user_save);
        }
        Ok(())
    }

    fn is_ephemeral(&self, path: &str) -> bool {
        let key = normalize_key(path);
        self.state.lock().unwrap().ephemeral.contains(&key)
    }

    fn exists(&self, path: &str) -> bool {
        let key = normalize_key(path);
        self.state.lock().unwrap().files.contains_key(&key)
    }

    fn remove(&self, path: &str) -> RfvpResult<()> {
        let key = normalize_key(path);
        let should_forward = {
            let mut st = self.state.lock().unwrap();
            let removed = st.files.remove(&key).is_some();
            let was_ephemeral = st.ephemeral.remove(&key);
            let was_persisted = st.persisted.remove(&key);
            removed && !was_ephemeral && was_persisted
        };
        if should_forward {
            if let Some(cb) = &self.on_remove {
                cb(&key);
            }
        }
        Ok(())
    }

    fn list(&self, dir: &str) -> RfvpResult<Vec<String>> {
        let dir_key = normalize_key(dir);
        let guard = self.state.lock().unwrap();
        let mut out = Vec::new();
        for key in guard.files.keys() {
            let rest = if dir_key.is_empty() {
                key.as_str()
            } else {
                let Some(tail) = key.strip_prefix(&dir_key).and_then(|s| s.strip_prefix('/'))
                else {
                    continue;
                };
                tail
            };
            if !rest.is_empty() && !rest.contains('/') {
                out.push(rest.to_string());
            }
        }
        Ok(out)
    }

    fn open(&self, path: &str) -> RfvpResult<Box<dyn RfvpFile + Send>> {
        let bytes = self.read(path)?;
        Ok(Box::new(MemorySliceFile { bytes }))
    }
}

pub fn normalize_display_path(path: &str) -> String {
    path.replace('\\', "/")
        .trim_start_matches("./")
        .trim_start_matches('/')
        .to_string()
}

pub fn normalize_key(path: &str) -> String {
    normalize_display_path(path).to_ascii_lowercase()
}

/// Parsed UniversalInjectorFramework (`uif_config.json`) display text substitution rules
/// and declared script codepage.
#[derive(Debug, Default, Clone)]
pub struct UifTextConfig {
    pub codepage_nls: Option<Nls>,
    pub replace_chars: BTreeMap<char, char>,
}

/// Structurally parse standard UniversalInjectorFramework `uif_config.json`:
/// - `locale_emulator` (`enable != false`, `codepage`: `932` -> ShiftJIS, `936` -> GBK, `65001` -> UTF8)
/// - `text_processor` (`enable != false`, `rules` with `type == "replace_chars"`,
///   `source_chars` & `target_chars` of equal non-zero Unicode char count)
pub fn parse_uif_config(bytes: &[u8]) -> Option<UifTextConfig> {
    if bytes.is_empty() || bytes.len() > 8 * 1024 * 1024 {
        return None;
    }
    let root: serde_json::Value = serde_json::from_slice(bytes).ok()?;
    let obj = root.as_object()?;

    let mut cfg = UifTextConfig::default();

    if let Some(le) = obj.get("locale_emulator").and_then(|v| v.as_object()) {
        let enabled = le.get("enable").and_then(|v| v.as_bool()).unwrap_or(true);
        if enabled {
            if let Some(cp) = le.get("codepage").and_then(|v| v.as_u64()) {
                cfg.codepage_nls = match cp {
                    932 => Some(Nls::ShiftJIS),
                    936 | 54936 => Some(Nls::GBK),
                    65001 => Some(Nls::UTF8),
                    _ => None,
                };
            }
        }
    }

    if let Some(tp) = obj.get("text_processor").and_then(|v| v.as_object()) {
        let enabled = tp.get("enable").and_then(|v| v.as_bool()).unwrap_or(true);
        if enabled {
            if let Some(rules) = tp.get("rules").and_then(|v| v.as_array()) {
                for rule in rules {
                    let Some(ro) = rule.as_object() else {
                        continue;
                    };
                    if ro.get("enable").and_then(|v| v.as_bool()) == Some(false) {
                        continue;
                    }
                    if ro.get("type").and_then(|v| v.as_str()) != Some("replace_chars") {
                        continue;
                    }
                    let (Some(src), Some(dst)) = (
                        ro.get("source_chars").and_then(|v| v.as_str()),
                        ro.get("target_chars").and_then(|v| v.as_str()),
                    ) else {
                        continue;
                    };
                    let src_chars: Vec<char> = src.chars().collect();
                    let dst_chars: Vec<char> = dst.chars().collect();
                    if src_chars.is_empty() || src_chars.len() != dst_chars.len() {
                        continue;
                    }
                    for (s, d) in src_chars.into_iter().zip(dst_chars.into_iter()) {
                        if (s as u32) >= 0x20 && s != d {
                            cfg.replace_chars.insert(s, d);
                        }
                    }
                }
            }
        }
    }

    if cfg.replace_chars.is_empty() {
        return None;
    }
    Some(cfg)
}

/// Selected FVP script + resolved NLS encoding.
pub struct SelectedScript {
    pub path: String,
    pub bytes: Vec<u8>,
    pub nls: Nls,
}

/// Structurally validate an FVP script file (`.hcb` or `.bch`) and return `(sys_off, sys_desc_end)`.
pub fn parse_hcb_layout(bytes: &[u8]) -> Option<(usize, usize)> {
    if bytes.len() < 16 {
        return None;
    }
    let sys_off = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
    if sys_off < 4 || sys_off + 13 > bytes.len() {
        return None;
    }
    let entry_point = u32::from_le_bytes([
        bytes[sys_off],
        bytes[sys_off + 1],
        bytes[sys_off + 2],
        bytes[sys_off + 3],
    ]) as usize;
    if entry_point < 4 || entry_point >= sys_off {
        return None;
    }
    let title_len = bytes[sys_off + 10] as usize;
    let sc_off = sys_off + 11 + title_len;
    if sc_off + 2 > bytes.len() {
        return None;
    }
    let syscall_count = u16::from_le_bytes([bytes[sc_off], bytes[sc_off + 1]]) as usize;
    if syscall_count == 0 || syscall_count > 1024 {
        return None;
    }
    let mut cur = sc_off + 2;
    for i in 0..syscall_count {
        if cur + 2 > bytes.len() {
            return None;
        }
        let name_len = bytes[cur + 1] as usize;
        cur += 2;
        if name_len == 0 || cur + name_len > bytes.len() {
            return None;
        }
        if i == 0 {
            let raw_name = &bytes[cur..cur + name_len];
            let trimmed = raw_name.split(|&b| b == 0).next().unwrap_or(&[]);
            if trimmed.is_empty() || !trimmed.iter().all(|&b| b.is_ascii_graphic()) {
                return None;
            }
        }
        cur += name_len;
    }
    let sys_desc_end = if cur + 2 <= bytes.len() { cur + 2 } else { cur };
    Some((sys_off, sys_desc_end))
}

/// Structurally validate an FVP script file (`.hcb` or `.bch`).
pub fn is_valid_hcb_bytes(bytes: &[u8]) -> bool {
    parse_hcb_layout(bytes).is_some()
}

fn scan_push_strings(bytes: &[u8], start: usize, end: usize, limit: usize, lenient: bool) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    let mut pc = start;
    while pc < end && out.len() < limit {
        let op = bytes[pc];
        pc += 1;
        match op {
            0x00 | 0x04 | 0x05 | 0x08 | 0x09 | 0x13 | 0x14 | 0x19..=0x27 => {}
            0x0c | 0x10 | 0x12 | 0x16 | 0x18 => pc += 1,
            0x01 | 0x03 | 0x0b | 0x0f | 0x11 | 0x15 | 0x17 => pc += 2,
            0x02 | 0x06 | 0x07 | 0x0a | 0x0d => pc += 4,
            0x0e => {
                if pc >= end {
                    break;
                }
                let len = bytes[pc] as usize;
                pc += 1;
                if pc + len > end {
                    break;
                }
                let raw = bytes[pc..pc + len].split(|&b| b == 0).next().unwrap_or(&[]);
                pc += len;
                if raw.len() >= 4 && raw.iter().any(|&b| b >= 0x80) {
                    out.push(raw.to_vec());
                }
            }
            _ => {
                if !lenient {
                    break;
                }
            }
        }
    }
    out
}

/// Sample non-ASCII string literals from appended trampoline bytecode (if present),
/// otherwise from the HCB title + main bytecode PushString instructions.
fn sample_script_strings(bytes: &[u8]) -> Vec<Vec<u8>> {
    let Some((sys_off, sys_desc_end)) = parse_hcb_layout(bytes) else {
        return Vec::new();
    };
    // Localization patches that append PushString+Jmp trampolines past the syscall table often
    // leave the original header/title in Shift-JIS while all displayed dialogue lives in the
    // appended trampoline region. Prefer those appended strings when present.
    if bytes.len() > sys_desc_end + 8 {
        let appended = scan_push_strings(bytes, sys_desc_end, bytes.len(), 256, true);
        if !appended.is_empty() {
            return appended;
        }
    }

    let mut out = Vec::new();
    let title_len = bytes[sys_off + 10] as usize;
    if sys_off + 11 + title_len <= bytes.len() {
        let title = bytes[sys_off + 11..sys_off + 11 + title_len]
            .split(|&b| b == 0)
            .next()
            .unwrap_or(&[]);
        if title.iter().any(|&b| b >= 0x80) {
            out.push(title.to_vec());
        }
    }
    out.extend(scan_push_strings(bytes, 4, sys_off, 256 - out.len(), false));
    out
}

fn score_encoding(samples: &[Vec<u8>], nls: Nls) -> i64 {
    let mut score: i64 = 0;
    for raw in samples {
        if nls == Nls::UTF8 {
            match std::str::from_utf8(raw) {
                Ok(text) => {
                    for ch in text.chars() {
                        score += char_plausibility(ch, Nls::UTF8);
                    }
                }
                Err(_) => score -= 40,
            }
            continue;
        }
        let (decoded, had_errors) = rfvp::text_codec::decode(nls, raw);
        if had_errors {
            score -= 30;
        }
        for ch in decoded.chars() {
            score += char_plausibility(ch, nls);
        }
    }
    score
}

fn char_plausibility(ch: char, nls: Nls) -> i64 {
    let cp = ch as u32;
    if ch == '\u{FFFD}' {
        return -25;
    }
    if cp < 0x20 && ch != '\n' && ch != '\r' && ch != '\t' {
        return -15;
    }
    if cp <= 0x7E {
        return 1;
    }
    // Hiragana / Katakana strongly favor Japanese (Shift-JIS) when Shift-JIS is scored.
    if (0x3040..=0x30FF).contains(&cp) {
        return if nls == Nls::ShiftJIS { 6 } else { 3 };
    }
    // Common CJK punctuation (。、「」『』！？　)
    if (0x3000..=0x303F).contains(&cp) || (0xFF01..=0xFF5E).contains(&cp) {
        return 4;
    }
    // CJK Unified Ideographs
    if (0x4E00..=0x9FFF).contains(&cp) {
        return 3;
    }
    // Halfwidth katakana in Shift-JIS often indicates GBK bytes misdecoded as Shift-JIS!
    if (0xFF61..=0xFF9F).contains(&cp) {
        return -6;
    }
    // Private use / rare unassigned / Cyrillic / Greek noise from wrong codepage
    if (0xE000..=0xF8FF).contains(&cp) || (0x0400..=0x04FF).contains(&cp) {
        return -8;
    }
    0
}

pub fn detect_script_encoding(bytes: &[u8]) -> Nls {
    let samples = sample_script_strings(bytes);
    if samples.is_empty() {
        return Nls::ShiftJIS;
    }
    // Strict UTF-8 check: if ALL non-ASCII samples are valid UTF-8, prefer UTF-8.
    let all_valid_utf8 = samples.iter().all(|s| std::str::from_utf8(s).is_ok());
    if all_valid_utf8 {
        let utf8_score = score_encoding(&samples, Nls::UTF8);
        let sjis_score = score_encoding(&samples, Nls::ShiftJIS);
        let gbk_score = score_encoding(&samples, Nls::GBK);
        if utf8_score >= sjis_score && utf8_score >= gbk_score {
            return Nls::UTF8;
        }
    }
    let sjis_score = score_encoding(&samples, Nls::ShiftJIS);
    let gbk_score = score_encoding(&samples, Nls::GBK);
    if gbk_score > sjis_score {
        Nls::GBK
    } else {
        Nls::ShiftJIS
    }
}

/// Discover and select the root-level FVP script (`.hcb` or `.bch`) and its `Nls` encoding.
///
/// Generic selection rules (no game-name or hash heuristics):
/// - Validate all root-level `*.hcb` and `*.bch` files by HCB binary structure.
/// - In `"auto"` mode: if both patched `.bch` and original `.hcb` exist, prefer `.bch` and detect
///   its encoding from its title + bytecode strings.
/// - In explicit encoding mode (`"sjis"`, `"gbk"`, `"utf8"`): use that exact `Nls`, and when
///   multiple valid scripts exist, choose the script whose strings score highest for that `Nls`
///   (breaking ties in favor of `.bch` for GBK/UTF-8 and `.hcb` for Shift-JIS).
pub fn select_script(storage: &RemoteStorage, text_encoding: &str) -> Result<SelectedScript> {
    let explicit_nls = match text_encoding.trim().to_ascii_lowercase().as_str() {
        "" | "auto" => None,
        "sjis" | "shiftjis" | "shift-jis" | "shift_jis" | "cp932" => Some(Nls::ShiftJIS),
        "gbk" | "gb2312" | "gb18030" => Some(Nls::GBK),
        "utf8" | "utf-8" => Some(Nls::UTF8),
        other => bail!("unsupported FVP textEncoding: {other}"),
    };

    let mut candidates: Vec<(bool, String, Vec<u8>)> = Vec::new();
    for entry in storage.root_files() {
        let lower = entry.path.to_ascii_lowercase();
        if lower.starts_with("._") {
            continue;
        }
        let is_bch = lower.ends_with(".bch");
        let is_hcb = lower.ends_with(".hcb");
        let is_pck = lower.ends_with(".pck");
        if !is_bch && !is_hcb && !is_pck {
            continue;
        }
        if is_pck && entry.size > 32 * 1024 * 1024 {
            continue;
        }
        let Ok(raw_bytes) = storage.read_entry_all(entry) else {
            continue;
        };
        let bytes = if is_pck {
            let Some(decompressed) = rfvp::script::parser::decompress_zlib_hcb_pck(&raw_bytes)
            else {
                continue;
            };
            decompressed
        } else {
            raw_bytes
        };
        let Some((_, sys_desc_end)) = parse_hcb_layout(&bytes) else {
            continue;
        };
        let is_dot_patched = lower.starts_with('.') && is_hcb;
        let has_trampoline = bytes.len() > sys_desc_end + 8;
        let is_patched = is_bch || is_pck || is_dot_patched || has_trampoline;
        candidates.push((is_patched, entry.path.clone(), bytes));
    }

    if candidates.is_empty() {
        bail!("No valid root-level .hcb or .bch FVP script found in game directory");
    }

    candidates.sort_by(|a, b| a.1.cmp(&b.1));

    let chosen = match explicit_nls {
        None => {
            // Auto mode: prefer patched `.bch` when present alongside `.hcb`.
            let best_idx = candidates
                .iter()
                .enumerate()
                .max_by_key(|(_, (is_bch, _, bytes))| {
                    let nls = detect_script_encoding(bytes);
                    let samples = sample_script_strings(bytes);
                    let score = score_encoding(&samples, nls);
                    (*is_bch as u8, score)
                })
                .map(|(i, _)| i)
                .unwrap_or(0);
            let (_, path, bytes) = candidates.swap_remove(best_idx);
            let nls = detect_script_encoding(&bytes);
            SelectedScript { path, bytes, nls }
        }
        Some(nls) => {
            let prefer_bch = matches!(nls, Nls::GBK | Nls::UTF8);
            let best_idx = candidates
                .iter()
                .enumerate()
                .max_by_key(|(_, (is_bch, _, bytes))| {
                    let samples = sample_script_strings(bytes);
                    let score = score_encoding(&samples, nls);
                    let ext_bonus = if *is_bch == prefer_bch { 1u8 } else { 0u8 };
                    (score, ext_bonus)
                })
                .map(|(i, _)| i)
                .unwrap_or(0);
            let (_, path, bytes) = candidates.swap_remove(best_idx);
            // Verify Parser accepts it.
            let _ = Parser::from_bytes(bytes.clone(), nls)
                .map_err(|e| anyhow!("failed to parse selected FVP script {path}: {e:#}"))?;
            SelectedScript { path, bytes, nls }
        }
    };

    Ok(chosen)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn read_exact_chunked_issues_contiguous_chunks_without_strided_probes() {
        let backing: Vec<u8> = (0..(10 * 1024 * 1024 + 37)).map(|i| (i % 251) as u8).collect();
        let mut out = vec![0u8; backing.len() - 123];
        let mut calls = Vec::new();
        read_exact_chunked(123, &mut out, MAX_RANGE_CHUNK, |off, buf| {
            calls.push((off, buf.len()));
            let start = off as usize;
            buf.copy_from_slice(&backing[start..start + buf.len()]);
            Ok(buf.len())
        })
        .unwrap();

        assert_eq!(out, backing[123..]);
        assert_eq!(
            calls,
            vec![
                (123, 4 * 1024 * 1024),
                (123 + 4 * 1024 * 1024, 4 * 1024 * 1024),
                (123 + 8 * 1024 * 1024, 2 * 1024 * 1024 + 37 - 123),
            ]
        );
        for pair in calls.windows(2) {
            assert_eq!(pair[0].0 + pair[0].1 as u64, pair[1].0);
            assert!(pair[0].1 > 1);
        }
    }
}
