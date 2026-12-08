use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc, Mutex,
};

use anyhow::Result;

use crate::script::{
    context::{Context, ThreadState},
    global::GLOBAL,
    parser::{Nls, Parser, Syscall},
    Variant,
};
use crate::subsystem::{
    components::syscalls::{
        generated::SYSCALL_SPECS,
        graph::{graph_rgb, prim_set_snow, prim_set_sprt, prim_set_uv, prim_set_wh, prim_set_xy},
        legacy::movie_play_legacy,
        motion::MotionAnim,
        movie::{movie_state, movie_stop},
        parts::{PartsMotionStop, PartsMotionTest, PartsRGB, PartsSelect},
        sound::audio_load,
        Syscaller,
    },
    resources::{
        prim::PrimType,
        thread_manager::ThreadManager,
        vfs::Vfs,
        videoplayer::{MovieFrame, MovieMode, MovieSource},
    },
    save_state::SaveStateSnapshotV1,
    world::GameData,
};
use crate::vm_runner::VmRunner;

static GLOBAL_TEST_LOCK: Mutex<()> = Mutex::new(());

fn assert_nil(v: &Variant) {
    assert!(matches!(v, Variant::Nil), "expected Variant::Nil, got {v:?}");
}

fn assert_true(v: &Variant) {
    assert!(
        matches!(v, Variant::True),
        "expected Variant::True, got {v:?}"
    );
}

fn assert_int(v: &Variant, expected: i32) {
    assert!(
        matches!(v, Variant::Int(n) if *n == expected),
        "expected Variant::Int({expected}), got {v:?}"
    );
}

fn assert_float(v: &Variant, expected: f32) {
    assert!(
        matches!(v, Variant::Float(f) if *f == expected),
        "expected Variant::Float({expected}), got {v:?}"
    );
}

fn synthetic_parser(bytes: Vec<u8>, syscalls: &[(usize, &str, u8)]) -> Parser {
    let mut parser = Parser::default();
    parser.buffer = Arc::new(bytes);
    for &(id, name, args) in syscalls {
        parser.syscalls.insert(
            id,
            Syscall {
                args,
                name: name.into(),
            },
        );
    }
    parser
}

fn synthetic_nvsg() -> Vec<u8> {
    let mut bytes = b"hzc1".to_vec();
    bytes.extend_from_slice(&32_u32.to_le_bytes());
    bytes.extend_from_slice(&32_u32.to_le_bytes());
    bytes.extend_from_slice(b"NVSG");
    for field in [0_u16, 1, 4, 2, 0, 0, 0, 0] {
        bytes.extend_from_slice(&field.to_le_bytes());
    }
    bytes.extend_from_slice(&[0; 12]);
    bytes.extend_from_slice(&[120, 156, 251, 255, 31, 63, 0, 0, 14, 46, 31, 225]);
    bytes
}

fn synthetic_pcm_wav() -> Vec<u8> {
    let sample_rate: u32 = 8000;
    let channels: u16 = 1;
    let bits_per_sample: u16 = 16;
    let num_samples: u32 = 80;
    let data_bytes: u32 = num_samples * (bits_per_sample as u32 / 8) * channels as u32;
    let byte_rate: u32 = sample_rate * channels as u32 * (bits_per_sample as u32 / 8);
    let block_align: u16 = channels * (bits_per_sample / 8);

    let mut out = Vec::with_capacity(44 + data_bytes as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16_u32.to_le_bytes());
    out.extend_from_slice(&1_u16.to_le_bytes()); // PCM
    out.extend_from_slice(&channels.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&bits_per_sample.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    out.resize(44 + data_bytes as usize, 0);
    out
}

struct MockMovieSource {
    total_frames: usize,
    cursor: usize,
    restarts: Arc<AtomicUsize>,
}

impl MovieSource for MockMovieSource {
    fn next_frame(&mut self) -> Result<Option<MovieFrame>> {
        if self.cursor < self.total_frames {
            let v = (self.cursor as u8).saturating_add(1);
            self.cursor += 1;
            Ok(Some(MovieFrame {
                rgba: vec![v, 0, 0, 255, v, 0, 0, 255, v, 0, 0, 255, v, 0, 0, 255],
                width: 2,
                height: 2,
            }))
        } else {
            Ok(None)
        }
    }

    fn is_finished(&mut self) -> Result<bool> {
        Ok(self.cursor >= self.total_frames)
    }

    fn restart(&mut self) -> Result<bool> {
        self.restarts.fetch_add(1, Ordering::SeqCst);
        self.cursor = 0;
        Ok(true)
    }

    fn stop(self: Box<Self>) {}
}

#[test]
fn prim_set_snow_binds_slot_mode_to_texture_id() {
    let mut game = GameData::default();

    prim_set_snow(
        &mut game,
        &Variant::Int(10),
        &Variant::Int(0),
        &Variant::Int(12),
        &Variant::Int(34),
    )
    .unwrap();
    prim_set_snow(
        &mut game,
        &Variant::Int(11),
        &Variant::Int(1),
        &Variant::Int(56),
        &Variant::Int(78),
    )
    .unwrap();

    {
        let p0 = game.motion_manager.prim_manager.get_prim(10);
        assert_eq!(p0.get_type(), PrimType::PrimTypeSnow);
        assert_eq!(p0.get_texture_id(), 0);
        assert_eq!((p0.get_x(), p0.get_y()), (12, 34));

        let p1 = game.motion_manager.prim_manager.get_prim(11);
        assert_eq!(p1.get_type(), PrimType::PrimTypeSnow);
        assert_eq!(p1.get_texture_id(), 1);
        assert_eq!((p1.get_x(), p1.get_y()), (56, 78));
    }

    // Invalid slot mode must be ignored without clobbering existing snow prim.
    prim_set_snow(
        &mut game,
        &Variant::Int(11),
        &Variant::Int(2),
        &Variant::Int(0),
        &Variant::Int(0),
    )
    .unwrap();
    assert_eq!(
        game.motion_manager.prim_manager.get_prim(11).get_texture_id(),
        1
    );
}

#[test]
fn movie_modes_and_looping_match_native_fvp() {
    assert!(MovieMode::LayerWithAudio { looping: false }.wants_audio());
    assert!(!MovieMode::LayerWithAudio { looping: false }.is_modal());
    assert!(!MovieMode::LayerWithAudio { looping: false }.is_looping());

    assert!(MovieMode::LayerWithAudio { looping: true }.wants_audio());
    assert!(!MovieMode::LayerWithAudio { looping: true }.is_modal());
    assert!(MovieMode::LayerWithAudio { looping: true }.is_looping());

    assert!(MovieMode::ModalWithAudio.wants_audio());
    assert!(MovieMode::ModalWithAudio.is_modal());
    assert!(!MovieMode::ModalWithAudio.is_looping());

    let mut game = GameData::default();

    // 1. Non-looping modern Movie(path, nil): plays non-modally and stops at EOF.
    let restarts = Arc::new(AtomicUsize::new(0));
    let src = Box::new(MockMovieSource {
        total_frames: 2,
        cursor: 0,
        restarts: restarts.clone(),
    });
    game.video_manager
        .start_with_source(
            src,
            MovieMode::LayerWithAudio { looping: false },
            640,
            480,
            &mut game.motion_manager,
        )
        .unwrap();
    assert!(game.video_manager.is_playing());
    assert!(!game.video_manager.is_modal_active());
    assert_true(&movie_state(&mut game, &Variant::Int(0)).unwrap());
    assert_nil(&movie_state(&mut game, &Variant::Int(1)).unwrap());

    game.video_manager
        .tick_with_dt(&mut game.motion_manager, Some(16))
        .unwrap();
    assert!(!game.video_manager.is_playing());
    assert_eq!(restarts.load(Ordering::SeqCst), 0);
    assert_nil(&movie_state(&mut game, &Variant::Int(0)).unwrap());
    assert_true(&movie_state(&mut game, &Variant::Int(1)).unwrap());

    // 2. Looping modern Movie(path, true): stays non-modal and restarts cleanly at EOF.
    let restarts_loop = Arc::new(AtomicUsize::new(0));
    let src_loop = Box::new(MockMovieSource {
        total_frames: 2,
        cursor: 0,
        restarts: restarts_loop.clone(),
    });
    game.video_manager
        .start_with_source(
            src_loop,
            MovieMode::LayerWithAudio { looping: true },
            640,
            480,
            &mut game.motion_manager,
        )
        .unwrap();
    assert!(game.video_manager.is_playing());
    assert!(!game.video_manager.is_modal_active());
    assert!(game.video_manager.is_looping());

    // Reaching EOF on a looping movie restarts rather than stopping.
    game.video_manager
        .tick_with_dt(&mut game.motion_manager, Some(16))
        .unwrap();
    assert!(game.video_manager.is_playing());
    assert_eq!(restarts_loop.load(Ordering::SeqCst), 1);

    movie_stop(&mut game).unwrap();
    assert!(!game.video_manager.is_playing());

    // 3. Legacy MoviePlay(path, flag, nil) validates flag in 0..=7.
    let res = movie_play_legacy(
        &mut game,
        &Variant::String("movie/nonexistent".into()),
        &Variant::Int(8),
    )
    .unwrap();
    assert_nil(&res);
    assert!(game.thread_wrapper.pop().is_none());
}

#[test]
fn save_state_apply_sets_true_return_value_for_post_load_recovery() {
    let _global_guard = GLOBAL_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    // Bytecode for Thread 0:
    //   0: Syscall ThreadNext(0)          [03 00 00]
    //   3: PushReturn                     [14]
    //   4: PushTrue                       [09]
    //   5: SetE                           [22]
    //   6: Jz -> 19 (not_loaded)          [07 13 00 00 00]
    //  11: PushI8 42                      [0c 2a]
    //  13: PopGlobal 100                  [15 64 00]
    //  16: Syscall ThreadNext(0)          [03 00 00]
    //  19: PushI8 7                       [0c 07]
    //  21: PopGlobal 100                  [15 64 00]
    //  24: Syscall ThreadNext(0)          [03 00 00]
    let mut code = Vec::new();
    code.extend_from_slice(&[0x03, 0x00, 0x00]); // 0..3: ThreadNext
    code.push(0x14); // 3: PushReturn
    code.push(0x09); // 4: PushTrue
    code.push(0x22); // 5: SetE
    code.push(0x07); // 6: Jz
    code.extend_from_slice(&19_u32.to_le_bytes()); // 7..11
    code.extend_from_slice(&[0x0c, 42]); // 11..13: PushI8 42
    code.extend_from_slice(&[0x15, 100, 0]); // 13..16: PopGlobal 100
    code.extend_from_slice(&[0x03, 0x00, 0x00]); // 16..19: ThreadNext
    code.extend_from_slice(&[0x0c, 7]); // 19..21: PushI8 7
    code.extend_from_slice(&[0x15, 100, 0]); // 21..24: PopGlobal 100
    code.extend_from_slice(&[0x03, 0x00, 0x00]); // 24..27: ThreadNext

    {
        let mut g = GLOBAL.lock().unwrap();
        g.init_with(128, 16);
        g.set(100, Variant::Nil);
    }

    let mut parser = synthetic_parser(code, &[(0, "ThreadNext", 0)]);
    let mut runner = VmRunner::new(ThreadManager::new());
    runner.start_main(0);
    let mut game = GameData::default();

    // Tick 1: Thread 0 calls ThreadNext() and yields at PC = 3 with return_value == Nil.
    runner.tick(&mut game, &mut parser, 16).unwrap();
    assert_eq!(runner.thread_manager().contexts[0].get_pc(), 3);

    // Capture a SaveStateSnapshotV1 at this yield point (just as SaveCreate(3) does).
    let vm_snap = runner.thread_manager().capture_snapshot_v1();
    game.save_manager.set_pending_vm_snapshot(vm_snap);
    let save_snap = SaveStateSnapshotV1::capture(&mut game);

    // Normal execution (without Load): ThreadNext returned Nil, so Global[100] becomes 7.
    runner.tick(&mut game, &mut parser, 16).unwrap();
    assert_int(GLOBAL.lock().unwrap().get(100).unwrap(), 7);

    // Restore from save_snap (simulating Load): all contexts receive return_value == True,
    // so Thread 0 enters the post-load recovery branch and writes Global[100] = 42.
    save_snap
        .apply(&mut game, runner.thread_manager_mut())
        .unwrap();
    runner.tick(&mut game, &mut parser, 16).unwrap();
    assert_int(GLOBAL.lock().unwrap().get(100).unwrap(), 42);
}

#[test]
fn variant_equal_matches_native_fvp_true_wildcard() {
    fn eq(mut a: Variant, b: Variant) -> Variant {
        a.equal(&b);
        a
    }
    fn neq(mut a: Variant, b: Variant) -> Variant {
        a.not_equal(&b);
        a
    }

    assert_true(&eq(Variant::Nil, Variant::Nil));
    assert_nil(&eq(Variant::True, Variant::Nil));
    assert_nil(&eq(Variant::Nil, Variant::True));
    assert_true(&eq(Variant::True, Variant::True));

    // Native FVP SetE table treats True as equal to any non-Nil value (including Int(0)!).
    assert_true(&eq(Variant::True, Variant::Int(0)));
    assert_true(&eq(Variant::Int(0), Variant::True));
    assert_true(&eq(Variant::Int(42), Variant::True));
    assert_true(&eq(Variant::True, Variant::Float(0.0)));
    assert_true(&eq(Variant::Float(1.5), Variant::True));
    assert_true(&eq(Variant::True, Variant::String("x".into())));
    assert_true(&eq(Variant::ConstString("x".into(), 0), Variant::True));

    // Cross-type Int vs Float remains false in native FVP.
    assert_nil(&eq(Variant::Int(1), Variant::Float(1.0)));
    assert_true(&eq(Variant::Int(5), Variant::Int(5)));
    assert_nil(&eq(Variant::Int(5), Variant::Int(6)));

    // SetNE is exact logical negation of SetE.
    assert_nil(&neq(Variant::Int(0), Variant::True));
    assert_true(&neq(Variant::Nil, Variant::True));
}

#[test]
fn opcode_push_top_duplicates_stack_top_even_above_128() {
    let _global_guard = GLOBAL_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    // Push 135 integers (crossing i8::MAX = 127), then execute 0x13 PushTop.
    let mut code = Vec::new();
    for i in 0..135_i32 {
        code.push(0x0a); // PushI32
        code.extend_from_slice(&i.to_le_bytes());
    }
    code.push(0x13); // PushTop -> duplicates 134
    code.push(0x15); // PopGlobal 101
    code.extend_from_slice(&101_u16.to_le_bytes());
    code.push(0x15); // PopGlobal 102
    code.extend_from_slice(&102_u16.to_le_bytes());
    code.extend_from_slice(&[0x03, 0x00, 0x00]); // ThreadNext

    {
        let mut g = GLOBAL.lock().unwrap();
        g.init_with(128, 16);
    }

    let mut parser = synthetic_parser(code, &[(0, "ThreadNext", 0)]);
    let mut ctx = Context::new(0, 0);
    ctx.set_status(ThreadState::CONTEXT_STATUS_RUNNING);
    let mut game = GameData::default();

    for _ in 0..139 {
        ctx.dispatch_opcode(&mut game, &mut parser).unwrap();
    }

    assert_int(GLOBAL.lock().unwrap().get(101).unwrap(), 134);
    assert_int(GLOBAL.lock().unwrap().get(102).unwrap(), 134);
}

#[test]
fn opcode_neg_clears_non_numeric_variants_to_nil() {
    let mut v_int = Variant::Int(17);
    v_int.neg();
    assert_int(&v_int, -17);

    let mut v_min = Variant::Int(i32::MIN);
    v_min.neg();
    assert_int(&v_min, i32::MIN);

    let mut v_float = Variant::Float(3.5);
    v_float.neg();
    assert_float(&v_float, -3.5);

    for mut v in [
        Variant::Nil,
        Variant::True,
        Variant::String("abc".into()),
        Variant::ConstString("abc".into(), 0),
    ] {
        v.neg();
        assert_nil(&v);
    }
}

#[test]
fn audio_load_returns_true_on_success_and_nil_on_failure_or_unload() {
    let mut game = GameData::default();
    let mut vfs = Vfs::new(Nls::ShiftJIS).unwrap();
    vfs.add_loose_file("bgm/test.wav", synthetic_pcm_wav());
    game.vfs = vfs;

    let ok_res = audio_load(
        &mut game,
        &Variant::Int(0),
        &Variant::String("bgm/test.wav".into()),
    )
    .unwrap();
    assert_true(&ok_res);

    let err_res = audio_load(
        &mut game,
        &Variant::Int(0),
        &Variant::String("bgm/does_not_exist.wav".into()),
    )
    .unwrap();
    assert_nil(&err_res);

    let unload_res = audio_load(&mut game, &Variant::Int(0), &Variant::Nil).unwrap();
    assert_nil(&unload_res);
}

#[test]
fn thread_sleep_waits_for_matching_thread_raise_and_does_not_timeout() {
    let _global_guard = GLOBAL_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    // Syscalls: 0 = ThreadNext(0), 1 = ThreadSleep(1), 2 = ThreadRaise(1)
    // Thread 0 (starts at 0):
    //   0: ThreadNext               [03 00 00]
    //   3: PushI8 99; ThreadRaise   [0c 63, 03 02 00]
    //   8: ThreadNext               [03 00 00]
    //  11: PushI8 77; ThreadRaise   [0c 4d, 03 02 00]
    //  16: PushI8 55; PopGlobal 103 [0c 37, 15 67 00]   <-- runs in SAME tick as ThreadRaise!
    //  21: ThreadNext               [03 00 00]
    // Thread 1 (starts at 24):
    //  24: PushI8 77; ThreadSleep   [0c 4d, 03 01 00]
    //  29: PushI8 123; PopGlobal 104[0c 7b, 15 68 00]
    //  34: ThreadNext               [03 00 00]
    let mut code = Vec::new();
    code.extend_from_slice(&[0x03, 0x00, 0x00]); // 0..3
    code.extend_from_slice(&[0x0c, 99, 0x03, 0x02, 0x00]); // 3..8
    code.extend_from_slice(&[0x03, 0x00, 0x00]); // 8..11
    code.extend_from_slice(&[0x0c, 77, 0x03, 0x02, 0x00]); // 11..16
    code.extend_from_slice(&[0x0c, 55, 0x15, 103, 0]); // 16..21
    code.extend_from_slice(&[0x03, 0x00, 0x00]); // 21..24
    code.extend_from_slice(&[0x0c, 77, 0x03, 0x01, 0x00]); // 24..29
    code.extend_from_slice(&[0x0c, 123, 0x15, 104, 0]); // 29..34
    code.extend_from_slice(&[0x03, 0x00, 0x00]); // 34..37

    {
        let mut g = GLOBAL.lock().unwrap();
        g.init_with(128, 16);
        g.set(103, Variant::Nil);
        g.set(104, Variant::Nil);
    }

    let mut parser = synthetic_parser(
        code,
        &[
            (0, "ThreadNext", 0),
            (1, "ThreadSleep", 1),
            (2, "ThreadRaise", 1),
        ],
    );
    let mut runner = VmRunner::new(ThreadManager::new());
    runner.start_main(0);
    runner.thread_manager_mut().thread_start(1, 24);
    let mut game = GameData::default();

    // Tick 1: Thread 0 yields at 0; Thread 1 executes ThreadSleep(77) and suspends.
    runner.tick(&mut game, &mut parser, 100).unwrap();
    assert!(runner
        .thread_manager()
        .get_context_status(1)
        .contains(ThreadState::CONTEXT_STATUS_SLEEP));
    assert_nil(GLOBAL.lock().unwrap().get(104).unwrap());

    // Tick 2 (500ms > 77ms!): Thread 0 calls ThreadRaise(99) (wrong key).
    // Thread 1 must NOT wake from either elapsed time or the mismatched key.
    runner.tick(&mut game, &mut parser, 500).unwrap();
    assert!(runner
        .thread_manager()
        .get_context_status(1)
        .contains(ThreadState::CONTEXT_STATUS_SLEEP));
    assert_nil(GLOBAL.lock().unwrap().get(104).unwrap());

    // Tick 3: Thread 0 calls ThreadRaise(77) and immediately writes Global[103] = 55
    // in the same frame without yielding; Thread 1 wakes up and writes Global[104] = 123.
    runner.tick(&mut game, &mut parser, 16).unwrap();
    assert_int(GLOBAL.lock().unwrap().get(103).unwrap(), 55);
    assert_int(GLOBAL.lock().unwrap().get(104).unwrap(), 123);
}

#[test]
fn graph_rgb_and_prim_set_uv_xy_wh_handle_nil_args_independently() {
    let mut game = GameData::default();
    let nvsg = synthetic_nvsg();
    let mut vfs = Vfs::new(Nls::ShiftJIS).unwrap();
    vfs.add_loose_file("white.nvsg", nvsg.clone());
    game.vfs = vfs;
    game.motion_manager
        .load_graph(5, "white.nvsg", nvsg)
        .unwrap();

    // GraphRGB defaults Nil or out-of-range channels independently to 100.
    graph_rgb(
        &mut game,
        &Variant::Int(5),
        &Variant::Int(50),
        &Variant::Nil,
        &Variant::Int(150),
    )
    .unwrap();
    {
        let g = &game.motion_manager.graphs()[5];
        assert_eq!(
            (g.get_r_value(), g.get_g_value(), g.get_b_value()),
            (50, 100, 150)
        );
    }

    graph_rgb(
        &mut game,
        &Variant::Int(5),
        &Variant::Nil,
        &Variant::Int(250),
        &Variant::Int(-1),
    )
    .unwrap();
    {
        let g = &game.motion_manager.graphs()[5];
        assert_eq!(
            (g.get_r_value(), g.get_g_value(), g.get_b_value()),
            (100, 100, 100)
        );
    }

    // PrimSetUV / XY / WH update each axis independently when the other is Nil.
    prim_set_sprt(
        &mut game,
        &Variant::Int(20),
        &Variant::Int(5),
        &Variant::Int(30),
        &Variant::Int(40),
    )
    .unwrap();
    prim_set_uv(
        &mut game,
        &Variant::Int(20),
        &Variant::Int(10),
        &Variant::Int(20),
    )
    .unwrap();
    prim_set_wh(
        &mut game,
        &Variant::Int(20),
        &Variant::Int(50),
        &Variant::Int(60),
    )
    .unwrap();

    prim_set_uv(
        &mut game,
        &Variant::Int(20),
        &Variant::Int(99),
        &Variant::Nil,
    )
    .unwrap();
    {
        let p = game.motion_manager.prim_manager.get_prim(20);
        assert_eq!((p.get_u(), p.get_v()), (99, 20));
    }

    prim_set_uv(
        &mut game,
        &Variant::Int(20),
        &Variant::Nil,
        &Variant::Int(88),
    )
    .unwrap();
    {
        let p = game.motion_manager.prim_manager.get_prim(20);
        assert_eq!((p.get_u(), p.get_v()), (99, 88));
    }

    prim_set_xy(
        &mut game,
        &Variant::Int(20),
        &Variant::Nil,
        &Variant::Int(77),
    )
    .unwrap();
    {
        let p = game.motion_manager.prim_manager.get_prim(20);
        assert_eq!((p.get_x(), p.get_y()), (30, 77));
    }

    prim_set_wh(
        &mut game,
        &Variant::Int(20),
        &Variant::Int(66),
        &Variant::Nil,
    )
    .unwrap();
    {
        let p = game.motion_manager.prim_manager.get_prim(20);
        assert_eq!((p.get_w(), p.get_h()), (66, 60));
    }
}

#[test]
fn motion_anim_validates_bounds_and_mode() {
    let mut game = GameData::default();
    let ma = MotionAnim;

    // Out-of-range prim_id or time must be ignored.
    ma.call(
        &mut game,
        &[
            Variant::Int(0),
            Variant::Int(2),
            Variant::Int(100),
            Variant::Int(1),
        ],
    )
    .unwrap();
    assert!(!game.motion_manager.test_anim_motion(0));

    ma.call(
        &mut game,
        &[
            Variant::Int(15),
            Variant::Int(2),
            Variant::Int(0),
            Variant::Int(1),
        ],
    )
    .unwrap();
    assert!(!game.motion_manager.test_anim_motion(15));

    // Negative mode must NOT trigger set_anim_motion(..., 1); it falls through to append (no-op if inactive).
    ma.call(
        &mut game,
        &[
            Variant::Int(15),
            Variant::Int(2),
            Variant::Int(100),
            Variant::Int(-1),
        ],
    )
    .unwrap();
    assert!(!game.motion_manager.test_anim_motion(15));

    // Valid mode 1 activates animation.
    ma.call(
        &mut game,
        &[
            Variant::Int(15),
            Variant::Int(2),
            Variant::Int(100),
            Variant::Int(1),
        ],
    )
    .unwrap();
    assert!(game.motion_manager.test_anim_motion(15));
}

#[test]
fn parser_cstring_exact_eof_parts_short_args_and_syscall_specs() {
    // Exact-EOF string (offset + len == buffer.len()) must succeed.
    let mut parser = Parser::default();
    parser.buffer = Arc::new(b"ABhello".to_vec());
    assert_eq!(parser.read_cstring(2, 5).unwrap(), "hello");
    assert!(parser.read_cstring(2, 6).is_err());

    // Parts syscalls must not panic when given fewer args than nominal arity.
    let mut game = GameData::default();
    assert_nil(&PartsMotionStop.call(&mut game, &[]).unwrap());
    assert_nil(&PartsMotionTest.call(&mut game, &[]).unwrap());
    assert_nil(&PartsRGB.call(&mut game, &[]).unwrap());
    assert_nil(&PartsSelect.call(&mut game, &[]).unwrap());

    // SYSCALL_SPECS matches native PE32 registrations.
    let find_argc = |name: &str| {
        SYSCALL_SPECS
            .iter()
            .find(|s| s.name == name)
            .map(|s| s.argc)
    };
    assert_eq!(find_argc("SnowStart"), Some(2));
    assert_eq!(find_argc("SnowStop"), Some(2));
    assert_eq!(find_argc("InputSetClick"), Some(0));
}
