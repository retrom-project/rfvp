//! Pure-Rust streaming audio mixer for `rfvp-retrom`, bridged to WebAudio AudioWorklet.
//!
//! Decodes OGG Vorbis, WAV, MP3, and FLAC incrementally on demand as the AudioWorklet pulls
//! stereo f32 PCM chunks (~42ms each), eliminating upfront whole-file decode stalls during
//! rapid-click dialogue progression and BGM switches.

use std::collections::{HashMap, VecDeque};
use std::io::{Cursor, Read, Seek, SeekFrom};
use std::sync::{Arc, Mutex};

use anyhow::{anyhow, Result};
use rfvp::host_api::{AudioParams, AudioStreamId};
use rfvp::rfvp_audio::{AudioBackend, SoundSource, Tween};
use rfvp::subsystem::resources::vfs::{Vfs, VfsStream};
use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::{Decoder, DecoderOptions};
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::{FormatOptions, FormatReader, SeekMode, SeekTo};
use symphonia::core::io::{MediaSource, MediaSourceStream};
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;

/// Small audio clips (UI clicks, short SE) are cached in RAM to avoid repeated range RPCs.
const SMALL_CLIP_CACHE_LIMIT: u64 = 128 * 1024;
/// Maximum buffered movie PCM samples (stereo interleaved f32, ~2 seconds @ 48kHz).
const MAX_MOVIE_PCM_SAMPLES: usize = 48_000 * 2 * 2;

struct VfsMediaSource {
    stream: VfsStream,
    byte_len: Option<u64>,
}

impl Read for VfsMediaSource {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        self.stream.read(buf)
    }
}

impl Seek for VfsMediaSource {
    fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
        self.stream.seek(pos)
    }
}

impl MediaSource for VfsMediaSource {
    fn is_seekable(&self) -> bool {
        true
    }

    fn byte_len(&self) -> Option<u64> {
        self.byte_len
    }
}

#[derive(Clone)]
enum LoadedClip {
    Bytes {
        data: Arc<[u8]>,
        hint_ext: Option<String>,
    },
    Named {
        path: String,
    },
}

struct StreamingDecoder {
    format: Box<dyn FormatReader>,
    decoder: Box<dyn Decoder>,
    track_id: u32,
    sample_rate: u32,
    decoded: VecDeque<f32>,
    eof: bool,
}

impl StreamingDecoder {
    fn open_bytes(bytes: Arc<[u8]>, hint_ext: Option<&str>) -> Result<Self> {
        let len = bytes.len() as u64;
        let source = Cursor::new(bytes);
        Self::open_media(Box::new(source), hint_ext, Some(len))
    }

    fn open_vfs(path: &str, vfs: &Vfs) -> Result<Self> {
        let (stream, byte_len) = vfs.open_stream_with_len(path)?;
        let ext = std::path::Path::new(path)
            .extension()
            .and_then(|s| s.to_str())
            .map(|s| s.to_ascii_lowercase());
        Self::open_media(
            Box::new(VfsMediaSource { stream, byte_len }),
            ext.as_deref(),
            byte_len,
        )
    }

    fn open_media(
        source: Box<dyn MediaSource>,
        hint_ext: Option<&str>,
        _byte_len: Option<u64>,
    ) -> Result<Self> {
        let mss = MediaSourceStream::new(source, Default::default());
        let mut hint = Hint::new();
        if let Some(ext) = hint_ext {
            hint.with_extension(ext);
        }
        let probed = symphonia::default::get_probe().format(
            &hint,
            mss,
            &FormatOptions::default(),
            &MetadataOptions::default(),
        )?;
        let format = probed.format;
        let track = format
            .default_track()
            .ok_or_else(|| anyhow!("audio stream has no default track"))?;
        let track_id = track.id;
        let sample_rate = track.codec_params.sample_rate.unwrap_or(44_100).max(1);
        let decoder =
            symphonia::default::get_codecs().make(&track.codec_params, &DecoderOptions::default())?;
        Ok(Self {
            format,
            decoder,
            track_id,
            sample_rate,
            decoded: VecDeque::new(),
            eof: false,
        })
    }

    /// Decode packets incrementally until at least `min_stereo_frames` stereo frames are buffered.
    fn fill(&mut self, min_stereo_frames: usize, repeat: bool) {
        let need_samples = min_stereo_frames.saturating_mul(2);
        while self.decoded.len() < need_samples && !self.eof {
            match self.format.next_packet() {
                Ok(packet) => {
                    if packet.track_id() != self.track_id {
                        continue;
                    }
                    match self.decoder.decode(&packet) {
                        Ok(buf) => {
                            let spec = *buf.spec();
                            let ch = spec.channels.count().max(1);
                            let frames = buf.frames();
                            if frames == 0 {
                                continue;
                            }
                            let mut sbuf = SampleBuffer::<f32>::new(frames as u64, spec);
                            sbuf.copy_interleaved_ref(buf);
                            let samples = sbuf.samples();
                            if ch == 1 {
                                for &s in samples {
                                    self.decoded.push_back(s);
                                    self.decoded.push_back(s);
                                }
                            } else if ch == 2 {
                                self.decoded.extend(samples.iter().copied());
                            } else {
                                for frame in samples.chunks_exact(ch) {
                                    self.decoded.push_back(frame[0]);
                                    self.decoded.push_back(frame[1]);
                                }
                            }
                        }
                        Err(SymphoniaError::DecodeError(_)) => continue,
                        Err(_) => {
                            self.eof = true;
                            break;
                        }
                    }
                }
                Err(SymphoniaError::ResetRequired) => {
                    self.decoder.reset();
                }
                Err(_) => {
                    if repeat {
                        let seek_ok = self
                            .format
                            .seek(
                                SeekMode::Accurate,
                                SeekTo::Time {
                                    time: symphonia::core::units::Time::new(0, 0.0),
                                    track_id: Some(self.track_id),
                                },
                            )
                            .is_ok();
                        if seek_ok {
                            self.decoder.reset();
                            continue;
                        }
                    }
                    self.eof = true;
                    break;
                }
            }
        }
    }

    fn read_stereo_frame(&mut self, repeat: bool) -> Option<(f32, f32)> {
        if self.decoded.len() < 2 {
            self.fill(256, repeat);
        }
        let l = self.decoded.pop_front()?;
        let r = self.decoded.pop_front().unwrap_or(l);
        Some((l, r))
    }
}

struct ActiveVoice {
    decoder: StreamingDecoder,
    repeat: bool,
    volume: f32,
    target_volume: f32,
    vol_step: f32,
    vol_rem: u64,
    pan: f32,
    target_pan: f32,
    pan_step: f32,
    pan_rem: u64,
    stopping: bool,
    finished: bool,
    // Linear resampler state
    step: f64,
    frac: f64,
    cur: (f32, f32),
    next: (f32, f32),
    primed: bool,
}

impl ActiveVoice {
    fn new(decoder: StreamingDecoder, output_rate: u32, params: AudioParams, fade_in: Tween) -> Self {
        let step = decoder.sample_rate as f64 / output_rate.max(1) as f64;
        let fade_frames = ((fade_in.duration_ms() as u64) * (output_rate as u64)) / 1000;
        let target_vol = params.volume.clamp(0.0, 2.0);
        let (volume, vol_step, vol_rem) = if fade_frames > 0 {
            (0.0, target_vol / fade_frames as f32, fade_frames)
        } else {
            (target_vol, 0.0, 0)
        };
        let pan = params.pan.clamp(-1.0, 1.0);
        Self {
            decoder,
            repeat: params.repeat,
            volume,
            target_volume: target_vol,
            vol_step,
            vol_rem,
            pan,
            target_pan: pan,
            pan_step: 0.0,
            pan_rem: 0,
            stopping: false,
            finished: false,
            step,
            frac: 0.0,
            cur: (0.0, 0.0),
            next: (0.0, 0.0),
            primed: false,
        }
    }

    fn set_params(&mut self, params: AudioParams, tween: Tween, output_rate: u32) {
        let frames = ((tween.duration_ms() as u64) * (output_rate as u64)) / 1000;
        let target_vol = params.volume.clamp(0.0, 2.0);
        let target_pan = params.pan.clamp(-1.0, 1.0);
        if frames == 0 {
            self.volume = target_vol;
            self.target_volume = target_vol;
            self.vol_rem = 0;
            self.pan = target_pan;
            self.target_pan = target_pan;
            self.pan_rem = 0;
        } else {
            self.target_volume = target_vol;
            self.vol_step = (target_vol - self.volume) / frames as f32;
            self.vol_rem = frames;
            self.target_pan = target_pan;
            self.pan_step = (target_pan - self.pan) / frames as f32;
            self.pan_rem = frames;
        }
        self.stopping = false;
    }

    fn stop(&mut self, fade_out: Tween, output_rate: u32) {
        let frames = ((fade_out.duration_ms() as u64) * (output_rate as u64)) / 1000;
        if frames == 0 {
            self.finished = true;
            return;
        }
        self.stopping = true;
        self.target_volume = 0.0;
        self.vol_step = -self.volume / frames as f32;
        self.vol_rem = frames;
    }

    fn mix_into(&mut self, out: &mut [f32], master: f32) {
        if self.finished {
            return;
        }
        if !self.primed {
            let Some(c) = self.decoder.read_stereo_frame(self.repeat) else {
                self.finished = true;
                return;
            };
            self.cur = c;
            self.next = self.decoder.read_stereo_frame(self.repeat).unwrap_or(c);
            self.primed = true;
        }

        let frames = out.len() / 2;
        for i in 0..frames {
            if self.vol_rem > 0 {
                self.volume += self.vol_step;
                self.vol_rem -= 1;
                if self.vol_rem == 0 {
                    self.volume = self.target_volume;
                    if self.stopping {
                        self.finished = true;
                        break;
                    }
                }
            }
            if self.pan_rem > 0 {
                self.pan += self.pan_step;
                self.pan_rem -= 1;
                if self.pan_rem == 0 {
                    self.pan = self.target_pan;
                }
            }

            let t = self.frac as f32;
            let sl = self.cur.0 + (self.next.0 - self.cur.0) * t;
            let sr = self.cur.1 + (self.next.1 - self.cur.1) * t;

            // Pan in [-1, 1] -> [0, 1]
            let p = ((self.pan + 1.0) * 0.5).clamp(0.0, 1.0);
            let gain = self.volume.max(0.0) * master;
            let gl = gain * (1.0 - p).sqrt() * std::f32::consts::SQRT_2;
            let gr = gain * p.sqrt() * std::f32::consts::SQRT_2;

            out[i * 2] += sl * gl;
            out[i * 2 + 1] += sr * gr;

            self.frac += self.step;
            while self.frac >= 1.0 {
                self.frac -= 1.0;
                self.cur = self.next;
                match self.decoder.read_stereo_frame(self.repeat) {
                    Some(n) => self.next = n,
                    None => {
                        self.finished = true;
                        return;
                    }
                }
            }
        }
    }
}

struct MoviePcmQueue {
    sample_rate: u32,
    samples: VecDeque<f32>,
    frac: f64,
    cur: (f32, f32),
    next: (f32, f32),
    primed: bool,
}

impl Default for MoviePcmQueue {
    fn default() -> Self {
        Self {
            sample_rate: 44_100,
            samples: VecDeque::new(),
            frac: 0.0,
            cur: (0.0, 0.0),
            next: (0.0, 0.0),
            primed: false,
        }
    }
}

impl MoviePcmQueue {
    fn push(&mut self, sample_rate: u32, channels: u16, interleaved: &[f32]) {
        if sample_rate == 0 || channels == 0 || interleaved.is_empty() {
            return;
        }
        if self.sample_rate != sample_rate {
            self.sample_rate = sample_rate;
            self.samples.clear();
            self.frac = 0.0;
            self.primed = false;
        }
        let ch = channels as usize;
        if ch == 1 {
            for &s in interleaved {
                self.samples.push_back(s);
                self.samples.push_back(s);
            }
        } else {
            for frame in interleaved.chunks_exact(ch) {
                self.samples.push_back(frame[0]);
                self.samples.push_back(frame[1]);
            }
        }
        while self.samples.len() > MAX_MOVIE_PCM_SAMPLES {
            self.samples.pop_front();
            self.samples.pop_front();
        }
    }

    fn clear(&mut self) {
        self.samples.clear();
        self.frac = 0.0;
        self.primed = false;
    }

    fn pop_frame(&mut self) -> Option<(f32, f32)> {
        let l = self.samples.pop_front()?;
        let r = self.samples.pop_front().unwrap_or(l);
        Some((l, r))
    }

    fn mix_into(&mut self, out: &mut [f32], output_rate: u32, master: f32) {
        if self.samples.len() < 2 && !self.primed {
            return;
        }
        if !self.primed {
            let Some(c) = self.pop_frame() else {
                return;
            };
            self.cur = c;
            self.next = self.pop_frame().unwrap_or(c);
            self.primed = true;
        }
        let step = self.sample_rate as f64 / output_rate.max(1) as f64;
        let frames = out.len() / 2;
        for i in 0..frames {
            let t = self.frac as f32;
            let sl = self.cur.0 + (self.next.0 - self.cur.0) * t;
            let sr = self.cur.1 + (self.next.1 - self.cur.1) * t;
            out[i * 2] += sl * master;
            out[i * 2 + 1] += sr * master;
            self.frac += step;
            while self.frac >= 1.0 {
                self.frac -= 1.0;
                self.cur = self.next;
                match self.pop_frame() {
                    Some(n) => self.next = n,
                    None => {
                        self.primed = false;
                        return;
                    }
                }
            }
        }
    }
}

struct MixerState {
    output_rate: u32,
    master_volume: f32,
    paused: bool,
    loaded: HashMap<u32, LoadedClip>,
    voices: HashMap<u32, ActiveVoice>,
    movie_pcm: MoviePcmQueue,
}

#[derive(Clone)]
pub struct WebAudioBackend {
    state: Arc<Mutex<MixerState>>,
}

impl WebAudioBackend {
    pub fn new(output_rate: u32) -> Self {
        Self {
            state: Arc::new(Mutex::new(MixerState {
                output_rate: output_rate.max(8_000),
                master_volume: 1.0,
                paused: false,
                loaded: HashMap::new(),
                voices: HashMap::new(),
                movie_pcm: MoviePcmQueue::default(),
            })),
        }
    }

    pub fn set_paused(&self, paused: bool) {
        self.state.lock().unwrap().paused = paused;
    }

    /// Mix `out.len() / 2` interleaved stereo f32 frames for the AudioWorklet.
    pub fn render_audio(&self, out: &mut [f32]) {
        out.fill(0.0);
        let mut st = self.state.lock().unwrap();
        if st.paused {
            return;
        }
        let master = st.master_volume;
        let output_rate = st.output_rate;
        let mut ended = Vec::new();
        for (&id, voice) in st.voices.iter_mut() {
            voice.mix_into(out, master);
            if voice.finished {
                ended.push(id);
            }
        }
        for id in ended {
            st.voices.remove(&id);
        }
        st.movie_pcm.mix_into(out, output_rate, master);
        for sample in out.iter_mut() {
            *sample = sample.clamp(-1.0, 1.0);
        }
    }
}

impl AudioBackend for WebAudioBackend {
    fn load(&self, id: AudioStreamId, source: &SoundSource, vfs: &Vfs) -> Result<()> {
        let clip = match source {
            SoundSource::Bytes(bytes) => {
                // Validate header quickly without decoding entire file.
                let _ = StreamingDecoder::open_bytes(bytes.clone(), None)?;
                LoadedClip::Bytes {
                    data: bytes.clone(),
                    hint_ext: None,
                }
            }
            SoundSource::Named(name) => {
                let (_, byte_len) = vfs.open_stream_with_len(name)?;
                let ext = std::path::Path::new(name)
                    .extension()
                    .and_then(|s| s.to_str())
                    .map(|s| s.to_ascii_lowercase());
                if byte_len.is_some_and(|len| len <= SMALL_CLIP_CACHE_LIMIT) {
                    let data: Arc<[u8]> = vfs.read_file(name)?.into();
                    let _ = StreamingDecoder::open_bytes(data.clone(), ext.as_deref())?;
                    LoadedClip::Bytes {
                        data,
                        hint_ext: ext,
                    }
                } else {
                    // Large BGM/voice: validate container header only; stream during play!
                    let _ = StreamingDecoder::open_vfs(name, vfs)?;
                    LoadedClip::Named { path: name.clone() }
                }
            }
            SoundSource::Stream(_) => {
                return Err(anyhow!("raw live streams use push_movie_pcm on web"));
            }
        };
        self.state.lock().unwrap().loaded.insert(id.0, clip);
        Ok(())
    }

    fn unload(&self, id: AudioStreamId) {
        let mut st = self.state.lock().unwrap();
        st.voices.remove(&id.0);
        st.loaded.remove(&id.0);
    }

    fn play(
        &self,
        id: AudioStreamId,
        params: AudioParams,
        fade_in: Tween,
        vfs: &Vfs,
    ) -> Result<()> {
        let (clip, output_rate) = {
            let st = self.state.lock().unwrap();
            let clip = st
                .loaded
                .get(&id.0)
                .cloned()
                .ok_or_else(|| anyhow!("nothing is loaded on audio stream {}", id.0))?;
            (clip, st.output_rate)
        };

        let decoder = match clip {
            LoadedClip::Bytes { data, hint_ext } => {
                StreamingDecoder::open_bytes(data, hint_ext.as_deref())?
            }
            LoadedClip::Named { path } => StreamingDecoder::open_vfs(&path, vfs)?,
        };

        let voice = ActiveVoice::new(decoder, output_rate, params, fade_in);
        self.state.lock().unwrap().voices.insert(id.0, voice);
        Ok(())
    }

    fn set_params(&self, id: AudioStreamId, params: AudioParams, tween: Tween) {
        let mut st = self.state.lock().unwrap();
        let rate = st.output_rate;
        if let Some(voice) = st.voices.get_mut(&id.0) {
            voice.set_params(params, tween, rate);
        }
    }

    fn stop(&self, id: AudioStreamId, fade_out: Tween) {
        let mut st = self.state.lock().unwrap();
        let rate = st.output_rate;
        if let Some(voice) = st.voices.get_mut(&id.0) {
            voice.stop(fade_out, rate);
            if voice.finished {
                st.voices.remove(&id.0);
            }
        }
    }

    fn is_playing(&self, id: AudioStreamId) -> bool {
        self.state
            .lock()
            .unwrap()
            .voices
            .get(&id.0)
            .is_some_and(|v| !v.finished)
    }

    fn set_master_volume(&self, volume: f32) {
        self.state.lock().unwrap().master_volume = volume.clamp(0.0, 2.0);
    }

    fn push_movie_pcm(&self, sample_rate: u32, channels: u16, samples: &[f32]) {
        self.state
            .lock()
            .unwrap()
            .movie_pcm
            .push(sample_rate, channels, samples);
    }

    fn stop_movie_pcm(&self) {
        self.state.lock().unwrap().movie_pcm.clear();
    }
}
