use std::collections::VecDeque;
use std::io::{Read, Seek};
use std::path::Path;
use std::sync::Arc;

use anyhow::{anyhow, Context, Result};

use crate::platform_time::Instant;
use crate::rfvp_audio::AudioManager;
use crate::subsystem::resources::vfs::VfsStream;

use na_mpeg2_decoder::{MpegAvEvent, MpegAvPipeline};
use wmv_decoder::AsfWmv2Decoder;

use super::{MovieFrame, MovieRequest, MovieSource};

const MAX_MOVIE_STASH_FRAMES: usize = 4;
const MPEG_CHUNK_SIZE: usize = 64 * 1024;

#[derive(Clone)]
struct WmvRgbaFrame {
    pts_ms: u32,
    rgba: Vec<u8>,
}

struct WmvPlayback {
    dec: Option<AsfWmv2Decoder<VfsStream>>,
    #[cfg(feature = "native-video")]
    audio_dec: Option<wmv_decoder::AsfWmaDecoder<VfsStream>>,
    #[cfg(feature = "native-video")]
    audio_stream_idle: Option<VfsStream>,
    audio: Option<Arc<AudioManager>>,
    stash: VecDeque<WmvRgbaFrame>,
    started_at: Option<Instant>,
    virtual_elapsed_ms: Option<u64>,
    base_pts_ms: Option<u32>,
    last_presented_pts_ms: u32,
    eof: bool,
    screen_w: u32,
    screen_h: u32,
}

impl WmvPlayback {
    fn open_stream(
        stream: VfsStream,
        audio_stream: Option<VfsStream>,
        audio: Option<Arc<AudioManager>>,
        screen_w: u32,
        screen_h: u32,
    ) -> Result<Self> {
        let dec = AsfWmv2Decoder::open(stream).context("inline WMV AsfWmv2Decoder::open")?;
        #[cfg(feature = "native-video")]
        let audio_dec = if audio.is_some() {
            audio_stream.and_then(|s| wmv_decoder::AsfWmaDecoder::open(s).ok())
        } else {
            let _ = audio_stream;
            None
        };
        #[cfg(not(feature = "native-video"))]
        let _ = audio_stream;
        Ok(Self {
            dec: Some(dec),
            #[cfg(feature = "native-video")]
            audio_dec,
            #[cfg(feature = "native-video")]
            audio_stream_idle: None,
            audio,
            stash: VecDeque::new(),
            started_at: None,
            virtual_elapsed_ms: None,
            base_pts_ms: None,
            last_presented_pts_ms: u32::MAX,
            eof: false,
            screen_w,
            screen_h,
        })
    }

    fn pump_audio(&mut self, up_to_pts_ms: u32) {
        #[cfg(feature = "native-video")]
        {
            let Some(audio) = self.audio.as_ref() else {
                return;
            };
            if self.audio_dec.is_none() {
                return;
            }
            // Keep roughly 250ms of audio decoded ahead of video PTS.
            let target = up_to_pts_ms.saturating_add(250);
            let mut finished = false;
            for _ in 0..8 {
                let Some(audio_dec) = self.audio_dec.as_mut() else {
                    break;
                };
                match audio_dec.next_frame() {
                    Ok(Some(af)) => {
                        audio.push_movie_pcm(
                            af.frame.sample_rate,
                            af.frame.channels,
                            &af.frame.samples,
                        );
                        if af.pts_ms >= target {
                            break;
                        }
                    }
                    Ok(None) | Err(_) => {
                        finished = true;
                        break;
                    }
                }
            }
            if finished {
                if let Some(audio_dec) = self.audio_dec.take() {
                    self.audio_stream_idle = Some(audio_dec.into_inner());
                }
            }
        }
        #[cfg(not(feature = "native-video"))]
        let _ = up_to_pts_ms;
    }

    fn fill_stash(&mut self) -> Result<()> {
        while !self.eof && self.stash.len() < MAX_MOVIE_STASH_FRAMES {
            let Some(dec) = self.dec.as_mut() else {
                self.eof = true;
                break;
            };
            match dec.next_frame().context("inline WMV next_frame")? {
                Some(frame) => {
                    let mut rgba = Vec::new();
                    yuv420_to_rgba_scaled(&frame.frame, self.screen_w, self.screen_h, &mut rgba);
                    self.stash.push_back(WmvRgbaFrame {
                        pts_ms: frame.pts_ms,
                        rgba,
                    });
                }
                None => {
                    self.eof = true;
                    break;
                }
            }
        }
        Ok(())
    }

    fn elapsed_ms(&mut self) -> u32 {
        if let Some(v) = self.virtual_elapsed_ms {
            v.min(u32::MAX as u64) as u32
        } else {
            self.started_at
                .map(|t| t.elapsed().as_millis() as u32)
                .unwrap_or(0)
        }
    }

    fn next_due_frame(&mut self) -> Result<Option<WmvRgbaFrame>> {
        self.fill_stash()?;
        if self.base_pts_ms.is_none() {
            if let Some(front) = self.stash.front() {
                self.started_at = Some(Instant::now());
                self.base_pts_ms = Some(front.pts_ms);
            } else {
                return Ok(None);
            }
        }

        let elapsed_ms = self.elapsed_ms();
        let target_pts_ms = self.base_pts_ms.unwrap_or(0).saturating_add(elapsed_ms);
        self.pump_audio(target_pts_ms);
        let mut latest_due = None;
        while let Some(front) = self.stash.front() {
            if front.pts_ms <= target_pts_ms {
                latest_due = self.stash.pop_front();
            } else {
                break;
            }
        }
        Ok(latest_due)
    }

    fn is_finished(&mut self) -> Result<bool> {
        self.fill_stash()?;
        Ok(self.eof && self.stash.is_empty())
    }

    fn stop_and_cleanup(self) {
        if let Some(audio) = self.audio {
            audio.stop_movie_pcm();
        }
    }
}

#[derive(Clone)]
struct MpegRgbaFrame {
    pts_ms: i64,
    rgba: Vec<u8>,
}

struct MpegPlayback {
    stream: VfsStream,
    pipe: MpegAvPipeline,
    audio: Option<Arc<AudioManager>>,
    stash: VecDeque<MpegRgbaFrame>,
    started_at: Option<Instant>,
    virtual_elapsed_ms: Option<u64>,
    base_pts_ms: Option<i64>,
    last_presented_pts_ms: i64,
    eof: bool,
    flushed: bool,
    screen_w: u32,
    screen_h: u32,
    chunk_buf: Vec<u8>,
}

impl MpegPlayback {
    fn open_stream(
        stream: VfsStream,
        audio: Option<Arc<AudioManager>>,
        screen_w: u32,
        screen_h: u32,
    ) -> Result<Self> {
        Ok(Self {
            stream,
            pipe: MpegAvPipeline::new(),
            audio,
            stash: VecDeque::new(),
            started_at: None,
            virtual_elapsed_ms: None,
            base_pts_ms: None,
            last_presented_pts_ms: i64::MIN,
            eof: false,
            flushed: false,
            screen_w,
            screen_h,
            chunk_buf: vec![0u8; MPEG_CHUNK_SIZE],
        })
    }

    fn push_event(&mut self, ev: MpegAvEvent) {
        match ev {
            MpegAvEvent::Video(v) => {
                let rgba = if v.width == self.screen_w && v.height == self.screen_h {
                    v.rgba
                } else {
                    let mut out = Vec::new();
                    rgba_scale_nearest(
                        &v.rgba,
                        v.width,
                        v.height,
                        self.screen_w,
                        self.screen_h,
                        &mut out,
                    );
                    out
                };
                self.stash.push_back(MpegRgbaFrame {
                    pts_ms: v.pts_ms,
                    rgba,
                });
            }
            MpegAvEvent::Audio(a) => {
                if let Some(audio) = self.audio.as_ref() {
                    audio.push_movie_pcm(a.sample_rate, a.channels, &a.samples);
                }
            }
        }
    }

    fn fill_stash(&mut self) -> Result<()> {
        while self.stash.len() < MAX_MOVIE_STASH_FRAMES && !self.eof {
            let n = self
                .stream
                .read(&mut self.chunk_buf)
                .context("inline MPEG stream read")?;
            if n == 0 {
                self.eof = true;
                break;
            }
            let mut events = Vec::new();
            self.pipe
                .push_with(&self.chunk_buf[..n], None, |ev| events.push(ev))
                .context("inline MPEG push")?;
            for ev in events {
                self.push_event(ev);
            }
        }

        if self.eof && !self.flushed {
            self.flushed = true;
            let mut events = Vec::new();
            self.pipe
                .flush_with(|ev| events.push(ev))
                .context("inline MPEG flush")?;
            for ev in events {
                self.push_event(ev);
            }
        }
        Ok(())
    }

    fn elapsed_ms(&self) -> i64 {
        if let Some(v) = self.virtual_elapsed_ms {
            v as i64
        } else {
            self.started_at
                .map(|t| t.elapsed().as_millis() as i64)
                .unwrap_or(0)
        }
    }

    fn next_due_frame(&mut self) -> Result<Option<MpegRgbaFrame>> {
        self.fill_stash()?;
        if self.base_pts_ms.is_none() {
            if let Some(front) = self.stash.front() {
                self.started_at = Some(Instant::now());
                self.base_pts_ms = Some(front.pts_ms);
            } else {
                return Ok(None);
            }
        }

        let elapsed_ms = self.elapsed_ms();
        let target_pts_ms = self.base_pts_ms.unwrap_or(0).saturating_add(elapsed_ms);
        let mut latest_due = None;
        while let Some(front) = self.stash.front() {
            if front.pts_ms <= target_pts_ms {
                latest_due = self.stash.pop_front();
            } else {
                break;
            }
        }
        Ok(latest_due)
    }

    fn is_finished(&mut self) -> Result<bool> {
        self.fill_stash()?;
        Ok(self.eof && self.flushed && self.stash.is_empty())
    }

    fn stop_and_cleanup(self) {
        if let Some(audio) = self.audio {
            audio.stop_movie_pcm();
        }
    }
}

#[inline]
fn clamp_u8(v: i32) -> u8 {
    if v < 0 {
        0
    } else if v > 255 {
        255
    } else {
        v as u8
    }
}

fn yuv420_to_rgba_scaled(src: &wmv_decoder::YuvFrame, dst_w: u32, dst_h: u32, out: &mut Vec<u8>) {
    let sw = src.width.max(1);
    let sh = src.height.max(1);
    let dw = dst_w.max(1);
    let dh = dst_h.max(1);
    out.clear();
    out.resize(
        (dw as usize).saturating_mul(dh as usize).saturating_mul(4),
        0,
    );

    let uv_w = (sw / 2).max(1);
    let uv_h = (sh / 2).max(1);

    for dy in 0..dh {
        let sy = ((dy as u64 * sh as u64) / dh as u64) as u32;
        let sy = sy.min(sh - 1);
        let suv = (sy / 2).min(uv_h - 1);

        for dx in 0..dw {
            let sx = ((dx as u64 * sw as u64) / dw as u64) as u32;
            let sx = sx.min(sw - 1);
            let sux = (sx / 2).min(uv_w - 1);

            let y = src.y[(sy * sw + sx) as usize] as i32;
            let u = src.cb[(suv * uv_w + sux) as usize] as i32;
            let v = src.cr[(suv * uv_w + sux) as usize] as i32;

            let c = y - 16;
            let d = u - 128;
            let e = v - 128;
            let r = (298 * c + 409 * e + 128) >> 8;
            let g = (298 * c - 100 * d - 208 * e + 128) >> 8;
            let b = (298 * c + 516 * d + 128) >> 8;

            let off = ((dy * dw + dx) as usize) * 4;
            out[off] = clamp_u8(r);
            out[off + 1] = clamp_u8(g);
            out[off + 2] = clamp_u8(b);
            out[off + 3] = 255;
        }
    }
}

fn rgba_scale_nearest(
    src: &[u8],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
    out: &mut Vec<u8>,
) {
    let sw = src_w.max(1);
    let sh = src_h.max(1);
    let dw = dst_w.max(1);
    let dh = dst_h.max(1);
    out.clear();
    out.resize(
        (dw as usize).saturating_mul(dh as usize).saturating_mul(4),
        0,
    );

    for dy in 0..dh {
        let sy = ((dy as u64 * sh as u64) / dh as u64) as u32;
        let sy = sy.min(sh - 1);
        for dx in 0..dw {
            let sx = ((dx as u64 * sw as u64) / dw as u64) as u32;
            let sx = sx.min(sw - 1);
            let so = ((sy * sw + sx) as usize) * 4;
            let doff = ((dy * dw + dx) as usize) * 4;
            out[doff..doff + 4].copy_from_slice(&src[so..so + 4]);
        }
    }
}

impl MovieSource for WmvPlayback {
    fn advance_ms(&mut self, dt_ms: u32) {
        let cur = self.virtual_elapsed_ms.get_or_insert(0);
        *cur = cur.saturating_add(dt_ms as u64);
    }

    fn next_frame(&mut self) -> Result<Option<MovieFrame>> {
        let Some(frame) = self.next_due_frame()? else {
            return Ok(None);
        };
        if frame.pts_ms == self.last_presented_pts_ms {
            return Ok(None);
        }
        self.last_presented_pts_ms = frame.pts_ms;
        Ok(Some(MovieFrame {
            rgba: frame.rgba,
            width: self.screen_w,
            height: self.screen_h,
        }))
    }

    fn is_finished(&mut self) -> Result<bool> {
        WmvPlayback::is_finished(self)
    }

    fn restart(&mut self) -> Result<bool> {
        use std::io::SeekFrom;
        let Some(dec) = self.dec.take() else {
            return Ok(false);
        };
        let mut stream = dec.into_inner();
        stream.seek(SeekFrom::Start(0))?;
        self.dec = Some(AsfWmv2Decoder::open(stream).context("inline WMV restart open")?);
        #[cfg(feature = "native-video")]
        {
            let audio_stream = self
                .audio_dec
                .take()
                .map(|d| d.into_inner())
                .or_else(|| self.audio_stream_idle.take());
            if let Some(mut s) = audio_stream {
                if s.seek(SeekFrom::Start(0)).is_ok() {
                    self.audio_dec = wmv_decoder::AsfWmaDecoder::open(s).ok();
                }
            }
        }
        if let Some(audio) = self.audio.as_ref() {
            audio.stop_movie_pcm();
        }
        self.stash.clear();
        self.started_at = None;
        self.virtual_elapsed_ms = self.virtual_elapsed_ms.map(|_| 0);
        self.base_pts_ms = None;
        self.last_presented_pts_ms = u32::MAX;
        self.eof = false;
        Ok(true)
    }

    fn stop(self: Box<Self>) {
        self.stop_and_cleanup();
    }
}

impl MovieSource for MpegPlayback {
    fn advance_ms(&mut self, dt_ms: u32) {
        let cur = self.virtual_elapsed_ms.get_or_insert(0);
        *cur = cur.saturating_add(dt_ms as u64);
    }

    fn next_frame(&mut self) -> Result<Option<MovieFrame>> {
        let Some(frame) = self.next_due_frame()? else {
            return Ok(None);
        };
        if frame.pts_ms == self.last_presented_pts_ms {
            return Ok(None);
        }
        self.last_presented_pts_ms = frame.pts_ms;
        Ok(Some(MovieFrame {
            rgba: frame.rgba,
            width: self.screen_w,
            height: self.screen_h,
        }))
    }

    fn is_finished(&mut self) -> Result<bool> {
        MpegPlayback::is_finished(self)
    }

    fn restart(&mut self) -> Result<bool> {
        use std::io::SeekFrom;
        self.stream.seek(SeekFrom::Start(0))?;
        self.pipe = MpegAvPipeline::new();
        if let Some(audio) = self.audio.as_ref() {
            audio.stop_movie_pcm();
        }
        self.stash.clear();
        self.started_at = None;
        self.virtual_elapsed_ms = self.virtual_elapsed_ms.map(|_| 0);
        self.base_pts_ms = None;
        self.last_presented_pts_ms = i64::MIN;
        self.eof = false;
        self.flushed = false;
        Ok(true)
    }

    fn stop(self: Box<Self>) {
        self.stop_and_cleanup();
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MovieContainer {
    Wmv,
    Mpeg,
}

const ASF_HEADER_GUID: [u8; 16] = [
    0x30, 0x26, 0xB2, 0x75, 0x8E, 0x66, 0xCF, 0x11,
    0xA6, 0xD9, 0x00, 0xAA, 0x00, 0x62, 0xCE, 0x6C,
];

fn sniff_movie_container(header: &[u8]) -> Option<MovieContainer> {
    if header.len() >= ASF_HEADER_GUID.len() && header[..16] == ASF_HEADER_GUID {
        return Some(MovieContainer::Wmv);
    }
    if header.len() >= 4
        && header[0] == 0x00
        && header[1] == 0x00
        && header[2] == 0x01
        && (header[3] == 0xBA
            || header[3] == 0xB3
            || header[3] == 0xB8
            || (0xE0..=0xEF).contains(&header[3]))
    {
        return Some(MovieContainer::Mpeg);
    }
    if header.len() >= 189 && header[0] == 0x47 && header[188] == 0x47 {
        return Some(MovieContainer::Mpeg);
    }
    None
}

/// Open a movie for the inline decoders, streaming directly from the VFS in bounded chunks.
pub(super) fn open(request: &MovieRequest<'_>) -> Result<Box<dyn MovieSource>> {
    use std::io::SeekFrom;

    let name = request.name;
    let ext = Path::new(name)
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let ext_container = if ext == "wmv" || ext == "asf" {
        Some(MovieContainer::Wmv)
    } else if matches!(
        ext.as_str(),
        "mpg" | "mpeg" | "m2v" | "ts" | "ps" | "vob" | "dat"
    ) {
        Some(MovieContainer::Mpeg)
    } else {
        None
    };

    let mut stream = request
        .vfs
        .open_stream(name)
        .with_context(|| format!("open movie stream {name}"))?;

    let container = match ext_container {
        Some(c) => c,
        None => {
            let mut probe = [0u8; 192];
            let mut filled = 0usize;
            while filled < probe.len() {
                match stream.read(&mut probe[filled..]) {
                    Ok(0) => break,
                    Ok(n) => filled += n,
                    Err(e) => return Err(e).with_context(|| format!("probe movie header {name}")),
                }
            }
            stream
                .seek(SeekFrom::Start(0))
                .with_context(|| format!("rewind movie stream {name}"))?;
            sniff_movie_container(&probe[..filled]).ok_or_else(|| {
                anyhow!("unsupported movie format for the inline decoders: {name}")
            })?
        }
    };

    let audio = request.audio.clone();
    let (w, h) = (request.screen_w, request.screen_h);
    Ok(match container {
        MovieContainer::Wmv => {
            let audio_stream = if audio.is_some() {
                request.vfs.open_stream(name).ok()
            } else {
                None
            };
            Box::new(WmvPlayback::open_stream(stream, audio_stream, audio, w, h)?)
        }
        MovieContainer::Mpeg => Box::new(MpegPlayback::open_stream(stream, audio, w, h)?),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sniff_movie_container_detects_asf_mpeg_ps_mpeg_ts_without_extension() {
        assert_eq!(sniff_movie_container(&ASF_HEADER_GUID), Some(MovieContainer::Wmv));
        assert_eq!(
            sniff_movie_container(&[0x00, 0x00, 0x01, 0xBA, 0x44, 0x00]),
            Some(MovieContainer::Mpeg)
        );
        assert_eq!(
            sniff_movie_container(&[0x00, 0x00, 0x01, 0xB3, 0x32, 0x02]),
            Some(MovieContainer::Mpeg)
        );
        let mut ts = [0u8; 192];
        ts[0] = 0x47;
        ts[188] = 0x47;
        assert_eq!(sniff_movie_container(&ts), Some(MovieContainer::Mpeg));
        assert_eq!(sniff_movie_container(b"not a video header"), None);
    }
}
