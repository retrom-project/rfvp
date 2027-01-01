import test from "node:test";
import assert from "node:assert/strict";
import {
  IO_BUSY_INDEX,
  IO_EPOCH_INDEX,
  STALL_EPOCH_THRESHOLD_MS,
  createInputGate,
  createWorkerIoGuard,
} from "./io-guard.mjs";
import {attachInput} from "./input.mjs";
import {tryReadDirectChunked} from "./direct-read.mjs";

test("createWorkerIoGuard deducts blocking I/O time from RFVP virtual clock and bumps epoch", () => {
  const shared = new SharedArrayBuffer(16);
  const state = new Int32Array(shared, 0, 4);
  let clock = 2000;
  const guard = createWorkerIoGuard(state, () => clock);

  assert.equal(guard.virtualNow(), 2000);
  guard.enterStep();
  guard.withBlockingRead(() => {
    assert.equal(Atomics.load(state, IO_BUSY_INDEX), 1);
    clock = 2750; // 750ms blocking read
    assert.equal(guard.virtualNow(), 2000);
  });
  assert.equal(Atomics.load(state, IO_BUSY_INDEX), 1);
  guard.leaveStep();

  assert.equal(Atomics.load(state, IO_BUSY_INDEX), 0);
  assert.equal(Atomics.load(state, IO_EPOCH_INDEX), 1);
  assert.equal(guard.totalStallMs(), 750);
  assert.equal(guard.isStaleEpoch(0), true);
  assert.equal(guard.isStaleEpoch(1), false);

  clock = 2766;
  assert.equal(guard.virtualNow(), 2016);

  guard.enterStep();
  guard.withBlockingRead(() => {
    clock += STALL_EPOCH_THRESHOLD_MS - 15;
  });
  guard.leaveStep();
  assert.equal(Atomics.load(state, IO_EPOCH_INDEX), 1);
  assert.equal(guard.virtualNow(), 2016);
});

test("createInputGate + attachInput isolate stale clicks/keys/wheel during RFVP I/O stalls", () => {
  const shared = new SharedArrayBuffer(16);
  const state = new Int32Array(shared, 0, 4);
  const gate = createInputGate(state);
  const canvas = Object.assign(new EventTarget(), {
    width: 1280,
    height: 720,
    focus() {},
    setPointerCapture() {},
    getBoundingClientRect: () => ({left: 0, top: 0, right: 1280, bottom: 720, width: 1280, height: 720}),
  });
  const win = Object.assign(new EventTarget(), {
    setTimeout: () => 0,
    clearTimeout() {},
  });
  const prevWindow = globalThis.window;
  Object.defineProperty(globalThis, "window", {value: win, writable: true, configurable: true});
  try {
    const sent = [];
    const detach = attachInput(canvas, input => sent.push(input), () => {}, gate);

    // Pre-stall Ctrl hold is forwarded.
    win.dispatchEvent(Object.assign(new Event("keydown"), {code: "ControlLeft", isComposing: false, metaKey: false, repeat: false}));
    assert.deepEqual(sent, [{kind: "key", code: "ControlLeft", pressed: true, repeat: false}]);
    sent.length = 0;

    // During I/O stall: drop clicks/wheel/new keys; allow release of pre-stall Ctrl.
    Atomics.store(state, IO_BUSY_INDEX, 1);
    canvas.dispatchEvent(Object.assign(new Event("pointerdown"), {button: 0, clientX: 80, clientY: 90, pointerId: 1}));
    canvas.dispatchEvent(Object.assign(new Event("pointerup"), {button: 0, clientX: 80, clientY: 90, pointerId: 1}));
    canvas.dispatchEvent(Object.assign(new Event("pointerdown"), {button: 2, clientX: 80, clientY: 90, pointerId: 2}));
    canvas.dispatchEvent(Object.assign(new Event("wheel"), {clientX: 80, clientY: 90, deltaY: 120}));
    win.dispatchEvent(Object.assign(new Event("keydown"), {code: "Enter", isComposing: false, metaKey: false, repeat: false}));
    assert.deepEqual(sent, []);

    win.dispatchEvent(Object.assign(new Event("keyup"), {code: "ControlLeft", isComposing: false, metaKey: false, repeat: false}));
    assert.deepEqual(sent, [{kind: "key", code: "ControlLeft", pressed: false, repeat: false}]);
    sent.length = 0;

    // After stall: releases of inputs pressed during stall are swallowed; fresh click delivers.
    Atomics.store(state, IO_BUSY_INDEX, 0);
    canvas.dispatchEvent(Object.assign(new Event("pointerup"), {button: 2, clientX: 80, clientY: 90, pointerId: 2}));
    win.dispatchEvent(Object.assign(new Event("keyup"), {code: "Enter", isComposing: false, metaKey: false, repeat: false}));
    assert.deepEqual(sent, []);

    canvas.dispatchEvent(Object.assign(new Event("pointerdown"), {button: 0, clientX: 200, clientY: 150, pointerId: 3}));
    canvas.dispatchEvent(Object.assign(new Event("pointerup"), {button: 0, clientX: 200, clientY: 150, pointerId: 3}));
    assert.deepEqual(sent, [
      {kind: "cursor", x: 200, y: 150, inside: true},
      {kind: "pointer", button: 0, pressed: true},
      {kind: "cursor", x: 200, y: 150, inside: true},
      {kind: "pointer", button: 0, pressed: false},
    ]);
    detach();
  } finally {
    Object.defineProperty(globalThis, "window", {value: prevWindow, writable: true, configurable: true});
  }
});

test("tryReadDirectChunked returns hot bytes synchronously and null on miss", () => {
  const out = new Uint8Array(4);
  assert.equal(tryReadDirectChunked({tryReadInto: (_id, _off, dst) => {dst.set([5, 6, 7, 8]); return 4;}}, "f", 0, out), 4);
  assert.deepEqual([...out], [5, 6, 7, 8]);
  assert.equal(tryReadDirectChunked({tryReadInto: () => null}, "f", 0, out), null);
});
