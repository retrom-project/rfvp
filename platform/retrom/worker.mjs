// Retrom additions: MPL-2.0. Range transport only; no downloader or resource cache.
import init, {WebEngine} from "../../build/retrom/pkg/rfvp_retrom.js";
import {readDirectChunked, tryReadDirectChunked} from "./direct-read.mjs";
import {SaveStore} from "./save-store.mjs";
import {createWorkerIoGuard} from "./io-guard.mjs";

let wasm, engine, canvas, ctx, store, state, data, ioGuard;
let syncReaders = [], syncByFile = new Map();
let usesGpu = false, gpuContextLost = false, lastWidth = 0, lastHeight = 0;
let stopped = false, paused = false, frames = 0, timer = 0;
let lastPresentedSeq = -1;
let nextFrameDeadline = 0;
const FRAME_INTERVAL_MS = 1000 / 60;

const post = value => globalThis.postMessage(value);
globalThis.rfvpNowMs = () => (ioGuard ? ioGuard.virtualNow() : performance.now());
globalThis.rfvpWallTime = () => {
  const d = new Date();
  return new Uint16Array([
    d.getFullYear(),
    d.getMonth() + 1,
    d.getDate(),
    d.getDay(),
    d.getHours(),
    d.getMinutes(),
  ]);
};

function closeSyncReaders() {
  for (const reader of syncReaders) {
    try {
      reader.close();
    } catch {}
  }
  syncReaders = [];
  syncByFile.clear();
}

async function attachSyncReaders(message) {
  if (!message.syncClientURL || !Array.isArray(message.syncGroups) || !message.syncGroups.length) {
    return;
  }
  const {createSyncGroupContentReader} = await import(/* @vite-ignore */ message.syncClientURL);
  const indexByPath = new Map(message.files.map((file, index) => [file.path, index]));
  for (const group of message.syncGroups) {
    const reader = createSyncGroupContentReader({
      files: group.files.map(({fileId, objectKey, sizeBytes}) => ({fileId, objectKey, sizeBytes})),
      port: group.port,
      buffer: group.buffer,
      sessionId: group.sessionId,
      channelId: group.channelId,
      epoch: group.epoch,
      l1BudgetBytes: group.l1BudgetBytes,
    });
    syncReaders.push(reader);
    for (const entry of group.files) {
      const index = indexByPath.get(entry.path);
      if (index !== undefined) syncByFile.set(index, {reader, fileId: entry.fileId});
    }
  }
}

globalThis.rfvpReadAt = (id, offset, out) => {
  const direct = syncByFile.get(id);
  if (direct) {
    const hot = tryReadDirectChunked(direct.reader, direct.fileId, offset, out);
    if (hot !== null) return hot;
    const readDirect = () => readDirectChunked(direct.reader, direct.fileId, offset, out);
    return ioGuard ? ioGuard.withBlockingRead(readDirect) : readDirect();
  }
  const readFallback = () => {
    for (let copied = 0; copied < out.length;) {
      if (Atomics.load(state, 0) === -2) throw new Error("RFVP_READ_ABORTED");
      const length = Math.min(out.length - copied, data.length);
      Atomics.store(state, 0, 1);
      post({type: "read", file: id, offset: offset + copied, length});
      while (Atomics.load(state, 0) === 1) Atomics.wait(state, 0, 1);
      if (Atomics.load(state, 0) !== 2 || Atomics.load(state, 1) !== length) {
        throw new Error("RFVP_READ_FAILED");
      }
      out.set(data.subarray(0, length), copied);
      copied += length;
    }
    return out.length;
  };
  return ioGuard ? ioGuard.withBlockingRead(readFallback) : readFallback();
};

globalThis.rfvpSaveWrite = (path, bytes, isUserSave = false) => {
  store.write(path, bytes, Boolean(isUserSave));
  post({type: "status", ...store.status(), frames});
};

globalThis.rfvpSaveRemove = path => {
  store.remove(path);
  post({type: "status", ...store.status(), frames});
};

async function captureScreenshot() {
  if (engine) {
    engine.prepare_screenshot();
    const width = engine.screenshot_width();
    const height = engine.screenshot_height();
    const ptr = engine.screenshot_ptr();
    const len = engine.screenshot_len();
    if (ptr && len && width && height) {
      const pixels = new Uint8ClampedArray(wasm.memory.buffer, ptr, len).slice();
      return {kind: "rgba", width, height, buffer: pixels.buffer};
    }
  }
  return await canvas.convertToBlob({type: "image/png"});
}

function presentFrame() {
  if (usesGpu) {
    const width = engine.width();
    const height = engine.height();
    if (width && height && (width !== lastWidth || height !== lastHeight)) {
      lastWidth = width;
      lastHeight = height;
      post({type: "size", width, height});
    }
    return;
  }
  const seq = engine.frame_seq();
  if (seq === lastPresentedSeq) return;
  const width = engine.frame_width();
  const height = engine.frame_height();
  const ptr = engine.frame_ptr();
  const len = engine.frame_len();
  if (!ptr || !len || !width || !height) return;
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
    lastWidth = width;
    lastHeight = height;
    post({type: "size", width, height});
  }
  const buffer = wasm.memory.buffer;
  const isShared = typeof SharedArrayBuffer === "function" && buffer instanceof SharedArrayBuffer;
  const pixels = isShared
    ? new Uint8ClampedArray(buffer, ptr, len).slice()
    : new Uint8ClampedArray(buffer, ptr, len);
  ctx.putImageData(new ImageData(pixels, width, height), 0, 0);
  lastPresentedSeq = seq;
}

function scheduleNextFrame() {
  if (stopped || paused || gpuContextLost) return;
  const now = performance.now();
  if (nextFrameDeadline <= 0) {
    nextFrameDeadline = now + FRAME_INTERVAL_MS;
  } else {
    nextFrameDeadline += FRAME_INTERVAL_MS;
    if (nextFrameDeadline < now - FRAME_INTERVAL_MS) {
      nextFrameDeadline = now;
    }
  }
  const delay = Math.max(0, Math.round(nextFrameDeadline - now));
  timer = setTimeout(() => stepFrame(performance.now()), delay);
}

function stepFrame() {
  if (stopped || paused || gpuContextLost) return;
  try {
    ioGuard.enterStep();
    let code = 0;
    try {
      code = engine.step(ioGuard.virtualNow());
      if (usesGpu && engine.is_gpu_context_lost()) {
        gpuContextLost = true;
        clearTimeout(timer);
        return;
      }
      presentFrame();
      frames += 1;
      post({type: "status", ...store.status(), frames});
    } finally {
      ioGuard.leaveStep();
    }
    if (code !== 0) {
      engine.flush_global_save();
      stopped = true;
      ioGuard?.reset();
      closeSyncReaders();
      post({type: "status", ...store.status(), frames});
      post({type: "exit"});
      return;
    }
  } catch (error) {
    fail(error);
    return;
  }
  if (!stopped) {
    scheduleNextFrame();
  }
}

function fail(error) {
  stopped = true;
  clearTimeout(timer);
  ioGuard?.reset();
  closeSyncReaders();
  post({type: "failure", error: String(error?.stack || error)});
}

async function start(message) {
  state = new Int32Array(message.shared, 0, 4);
  data = new Uint8Array(message.shared, 16);
  ioGuard = createWorkerIoGuard(state);
  [wasm] = await Promise.all([
    init({module_or_path: message.wasmURL}),
    attachSyncReaders(message),
  ]);
  store = new SaveStore(message.identity, message.restore);
  canvas = message.canvas;
  engine = new WebEngine(
    message.files.map(file => [file.path, file.sizeBytes]),
    [...store.files],
    new Uint8Array(message.font),
    message.textEncoding || "auto",
    message.sampleRate || 48000,
    canvas,
    message.textHook ? new Uint8Array(message.textHook) : null,
  );
  usesGpu = Boolean(engine.uses_gpu());
  lastWidth = engine.width();
  lastHeight = engine.height();
  if (!usesGpu) {
    canvas.width = lastWidth;
    canvas.height = lastHeight;
    ctx = canvas.getContext("2d", {alpha: false});
    if (!ctx) {
      throw new Error("RFVP_CANVAS_2D_UNAVAILABLE");
    }
  } else if (typeof canvas?.addEventListener === "function") {
    canvas.addEventListener("webglcontextlost", event => {
      event.preventDefault();
      if (stopped || !engine) return;
      gpuContextLost = true;
      clearTimeout(timer);
      engine.on_gpu_context_lost();
    });
    canvas.addEventListener("webglcontextrestored", () => {
      if (stopped || !engine) return;
      try {
        if (engine.recover_gpu_context(canvas)) {
          gpuContextLost = false;
          if (!paused) {
            nextFrameDeadline = performance.now();
            stepFrame(nextFrameDeadline);
          }
        } else {
          fail(new Error("RFVP_GPU_RESTORE_FAILED"));
        }
      } catch (error) {
        fail(error);
      }
    });
  }
  post({type: "size", width: lastWidth, height: lastHeight});

  if (message.audioPort) {
    message.audioPort.onmessage = event => {
      if (stopped) return;
      try {
        const chunk = new Float32Array(event.data * 2);
        engine.render_audio(chunk);
        message.audioPort.postMessage(chunk, [chunk.buffer]);
      } catch (error) {
        fail(error);
      }
    };
  }

  ioGuard.enterStep();
  let code = 0;
  try {
    code = engine.step(ioGuard.virtualNow());
    presentFrame();
    frames += 1;
  } finally {
    ioGuard.leaveStep();
  }
  post({type: "started", ...store.status(), frames});
  if (code !== 0) {
    engine.flush_global_save();
    stopped = true;
    closeSyncReaders();
    post({type: "exit"});
  } else if (!stopped) {
    nextFrameDeadline = performance.now();
    scheduleNextFrame();
  }
}

function applyInput(input, ioEpoch) {
  if (stopped || !engine) return;
  const stale = ioGuard?.isStaleEpoch(ioEpoch);
  if (input.kind === "cursor") {
    if (!stale) engine.set_cursor(input.x, input.y, Boolean(input.inside));
  } else if (input.kind === "cursor_leave") {
    if (!stale) engine.set_cursor_leave();
  } else if (input.kind === "pointer") {
    if (!stale || !input.pressed) engine.set_pointer_button(input.button, Boolean(input.pressed));
  } else if (input.kind === "wheel") {
    if (!stale) engine.wheel(input.delta);
  } else if (input.kind === "key") {
    if (!stale || !input.pressed) engine.set_key(input.code, Boolean(input.pressed), Boolean(input.repeat));
  } else if (input.kind === "release") {
    engine.release_all_inputs();
  }
}

globalThis.onmessage = async event => {
  const message = event.data;
  try {
    if (message.type === "start") {
      await start(message);
      return;
    }
    let value;
    switch (message.type) {
      case "input":
        applyInput(message.input, message.ioEpoch);
        break;
      case "pause":
        paused = true;
        clearTimeout(timer);
        engine?.pause();
        engine?.flush_global_save();
        post({type: "status", ...store.status(), frames});
        break;
      case "resume":
        if (!stopped && paused) {
          paused = false;
          engine?.resume();
          if (!gpuContextLost) {
            nextFrameDeadline = performance.now();
            scheduleNextFrame();
          }
        }
        break;
      case "export":
        engine?.flush_global_save();
        value = store.export();
        break;
      case "acknowledge":
        store.acknowledge(message.revision);
        post({type: "status", ...store.status(), frames});
        break;
      case "screenshot":
        value = await captureScreenshot();
        break;
      case "close":
        stopped = true;
        clearTimeout(timer);
        ioGuard?.reset();
        closeSyncReaders();
        engine?.release_all_inputs();
        engine?.flush_global_save();
        engine?.free();
        engine = null;
        break;
      default:
        throw new Error("RFVP_COMMAND_INVALID");
    }
    if (message.id) {
      const transfer =
        value && value.kind === "rgba" && value.buffer instanceof ArrayBuffer
          ? [value.buffer]
          : [];
      globalThis.postMessage({type: "result", id: message.id, value}, transfer);
    }
  } catch (error) {
    if (message.id) post({type: "result", id: message.id, error: String(error)});
    else fail(error);
  }
};
