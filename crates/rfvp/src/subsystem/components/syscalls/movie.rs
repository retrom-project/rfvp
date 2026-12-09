#[cfg(feature = "no_std")]
use alloc::{
    boxed::Box,
    format,
    string::{String, ToString},
    vec,
    vec::Vec,
};
use anyhow::Result;

use crate::script::Variant;
use crate::subsystem::resources::videoplayer::{MovieMode, MovieRequest};
use crate::subsystem::world::GameData;

use super::Syscaller;

/// Movie(path, loop_flag)
///
/// Native FVP semantics (Binary-First Verified):
/// - Gen 2 (`Hoshimemo_EH.exe @ 0x435180`, argc=1) and Gen 3 (`WhiteEternity.exe @ 0x43b120`
///   -> `Movie::Load @ 0x422430` / `Movie::Play @ 0x4221c0` / `Movie::Update @ 0x422260`, argc=2)
///   ALWAYS enable movie audio and NEVER halt the script VM (scripts attach the movie prim to
///   texture `-2` and poll `MovieState(0)`/`MovieState(1)` and input).
/// - `loop_flag` (`args[1]`, defaulting to `Nil` for 1-arg scripts) controls looping by Type:
///   - `loop_flag == nil`  => play once with audio
///   - `loop_flag != nil`  => loop playback with audio until `MovieStop()`
pub fn movie_play(game_data: &mut GameData, path: &Variant, flag: &Variant) -> Result<Variant> {
    let mode = MovieMode::LayerWithAudio {
        looping: !flag.is_nil(),
    };
    movie_play_with_mode(game_data, path, mode)
}

pub(crate) fn movie_play_with_mode(
    game_data: &mut GameData,
    path: &Variant,
    mode: MovieMode,
) -> Result<Variant> {
    let path = match path {
        Variant::String(path) | Variant::ConstString(path, _) => path.as_str(),
        _ => return Ok(Variant::Nil),
    };

    log::info!("Movie: path={path:?} mode={mode:?}");

    let (w, h) = (game_data.get_width() as u32, game_data.get_height() as u32);
    let audio = if mode.wants_audio() {
        Some(game_data.audio_manager())
    } else {
        None
    };

    for cand in movie_path_candidates(path) {
        let cand = normalize_vfs_path(&cand);
        let request = MovieRequest {
            name: &cand,
            mode,
            screen_w: w,
            screen_h: h,
            vfs: &game_data.vfs,
            audio: audio.clone(),
        };
        match game_data
            .video_manager
            .start(request, &mut game_data.motion_manager)
        {
            Ok(()) => return Ok(Variant::True),
            Err(e) => {
                log::debug!("Movie: start failed for {} (orig {}): {e:?}", cand, path);
            }
        }
    }

    Ok(Variant::Nil)
}

pub fn movie_state(game_data: &mut GameData, arg: &Variant) -> Result<Variant> {
    let Some(mode) = arg.as_int() else {
        return Ok(Variant::Nil);
    };

    match mode {
        0 => {
            if game_data.video_manager.is_playing() {
                Ok(Variant::True)
            } else {
                Ok(Variant::Nil)
            }
        }
        1 => {
            if !game_data.video_manager.is_loaded() {
                Ok(Variant::True)
            } else {
                Ok(Variant::Nil)
            }
        }
        _ => Ok(Variant::Nil),
    }
}

pub fn movie_stop(game_data: &mut GameData) -> Result<Variant> {
    game_data.video_manager.stop(&mut game_data.motion_manager);
    // If Movie was modal, allow the engine to resume immediately.
    game_data.set_halt(false);
    Ok(Variant::Nil)
}

fn normalize_vfs_path(p: &str) -> String {
    // Scripts usually use forward slashes, but some ports may pass backslashes.
    // Normalize to forward slashes for VFS resolution.
    let p = p.replace('\\', "/");
    // Strip leading "./".
    let p = p.strip_prefix("./").unwrap_or(&p);
    p.to_string()
}

fn movie_path_candidates(path: &str) -> Vec<String> {
    let lower = path.to_ascii_lowercase();

    fn split_ext(p: &str) -> Option<(&str, &str)> {
        let last_slash = p.rfind(['/', '\\']);
        let dot = p.rfind('.')?;
        if last_slash.is_some_and(|slash| dot <= slash + 1) || dot == 0 {
            return None;
        }
        Some((&p[..dot], &p[dot + 1..]))
    }

    let mut out = vec![path.to_string()];

    // Prefer exact path first, then extensionless stem (for early FVP titles storing raw
    // MPEG-PS files like `movie/01`), then alternative container extensions.
    if let Some((stem, _ext)) = split_ext(path) {
        let is_native = lower.ends_with(".wmv")
            || lower.ends_with(".asf")
            || lower.ends_with(".mpg")
            || lower.ends_with(".mpeg")
            || lower.ends_with(".m2v")
            || lower.ends_with(".ts")
            || lower.ends_with(".ps")
            || lower.ends_with(".vob")
            || lower.ends_with(".dat");
        out.push(stem.to_string());
        if is_native {
            let mp4 = format!("{stem}.mp4");
            if mp4 != path {
                out.push(mp4);
            }
        }
    } else {
        for ext in ["wmv", "mpg", "mpeg", "mp4"] {
            out.push(format!("{path}.{ext}"));
        }
    }

    out
}

pub struct Movie;
impl Syscaller for Movie {
    fn call(&self, game_data: &mut GameData, args: &[Variant]) -> Result<Variant> {
        movie_play(
            game_data,
            super::get_var!(args, 0),
            super::get_var!(args, 1),
        )
    }
}

unsafe impl Send for Movie {}
unsafe impl Sync for Movie {}

pub struct MovieState;
impl Syscaller for MovieState {
    fn call(&self, game_data: &mut GameData, args: &[Variant]) -> Result<Variant> {
        movie_state(game_data, super::get_var!(args, 0))
    }
}

unsafe impl Send for MovieState {}
unsafe impl Sync for MovieState {}

pub struct MovieStop;
impl Syscaller for MovieStop {
    fn call(&self, game_data: &mut GameData, _args: &[Variant]) -> Result<Variant> {
        movie_stop(game_data)
    }
}

unsafe impl Send for MovieStop {}
unsafe impl Sync for MovieStop {}
