// Retrom additions: MPL-2.0. All game bytes arrive through the host's bounded reader.
import {attachInput} from "./input.mjs";
import {openAudio} from "./audio.mjs";
import {createInputGate} from "./io-guard.mjs";

export const abi = "rfvp-host-v1";
const SYNC_GROUP_MAX_FILES = 128;
const SYNC_MAX_GROUPS = 4;

function isRuntimeMetadataPath(path) {
  const lower = path.replaceAll("\\", "/").toLowerCase();
  const first = lower.split("/").find(part => part && part !== ".");
  return first === ".retrom";
}

function syncPriority(path) {
  const lower = path.replaceAll("\\", "/").toLowerCase();
  if (lower.endsWith(".bin")) return 0;
  if (lower.endsWith(".bch") || lower.endsWith(".hcb") || lower.endsWith(".pck") || lower.endsWith(".dat")) {
    return 1;
  }
  if (lower.endsWith(".exe") || lower.endsWith(".ttf") || lower.endsWith(".otf") || lower.endsWith(".ttc")) {
    return 2;
  }
  return 3;
}

async function openDirectSyncGroups(options, files) {
  if (
    !options.syncClientURL ||
    typeof options.openSyncGroup !== "function" ||
    !Array.isArray(files) ||
    !files.length
  ) {
    return {syncClientURL: undefined, syncGroups: []};
  }
  const seen = new Set();
  const candidates = files
    .filter(file => {
      if (!file || !(file.sizeBytes > 0) || seen.has(file.path)) return false;
      if (isRuntimeMetadataPath(file.path)) return false;
      seen.add(file.path);
      return true;
    })
    .sort((a, b) => {
      const pa = syncPriority(a.path);
      const pb = syncPriority(b.path);
      if (pa !== pb) return pa - pb;
      return (b.sizeBytes || 0) - (a.sizeBytes || 0);
    });
  const syncGroups = [];
  let syncClientURL = options.syncClientURL;
  try {
    for (
      let offset = 0;
      offset < candidates.length && syncGroups.length < SYNC_MAX_GROUPS;
      offset += SYNC_GROUP_MAX_FILES
    ) {
      const chunk = candidates.slice(offset, offset + SYNC_GROUP_MAX_FILES).map(file => file.path);
      const group = await options.openSyncGroup(chunk);
      if (group?.syncClientURL) syncClientURL = group.syncClientURL;
      syncGroups.push(group);
    }
    return {syncClientURL, syncGroups};
  } catch (error) {
    for (const group of syncGroups) {
      try {
        group?.port?.close?.();
      } catch {}
    }
    throw error;
  }
}

function normalizeTextHook(raw) {
  if (raw == null) return null;
  if (raw instanceof ArrayBuffer || Object.prototype.toString.call(raw) === "[object ArrayBuffer]") {
    if (raw.byteLength === 0) return null;
    return new Uint8Array(raw).slice().buffer;
  }
  if (ArrayBuffer.isView(raw)) {
    if (raw.byteLength === 0) return null;
    return new Uint8Array(raw.buffer, raw.byteOffset, raw.byteLength).slice().buffer;
  }
  throw new Error("RFVP_TEXT_HOOK_INVALID");
}

export async function create(options) {
  const {canvas, files, readFile, onFailure, onExit} = options;
  if (!globalThis.crossOriginIsolated || typeof SharedArrayBuffer !== "function") {
    throw new Error("RFVP_ISOLATION_REQUIRED");
  }
  const textHook = normalizeTextHook(options.textHook);
  const shared = new SharedArrayBuffer(16 + 4 * 1024 * 1024);
  const state = new Int32Array(shared, 0, 4);
  const data = new Uint8Array(shared, 16);

  let worker, audio, disposeInput, closing;
  let stopped = false, readyState = false, nextId = 0, frames = 0;
  let status = {progress: false, revision: "0", changed: false};
  let acknowledgedRevision = null;
  let untransferredPorts = [];
  const pending = new Map();

  const command = (type, values = {}) =>
    new Promise((resolve, reject) => {
      if (stopped) {
        reject(new Error("RFVP_STOPPED"));
        return;
      }
      const id = ++nextId;
      pending.set(id, {resolve, reject});
      worker.postMessage({type, id, ...values});
    });

  const notify = (type, values = {}) => {
    if (!stopped && (type !== "input" || readyState)) {
      worker.postMessage({type, ...values});
    }
  };

  const close = () =>
    (closing ??= (async () => {
      stopped = true;
      disposeInput?.();
      for (const port of untransferredPorts) {
        try {
          port.close();
        } catch {}
      }
      untransferredPorts = [];
      Atomics.store(state, 0, -2);
      Atomics.notify(state, 0);
      worker?.terminate();
      for (const {reject} of pending.values()) reject(new Error("RFVP_STOPPED"));
      pending.clear();
      await audio?.close();
    })());

  const failure = error => {
    if (!stopped) {
      onFailure(error);
      void close().catch(onFailure);
    }
  };

  try {
    worker = new Worker(options.workerURL, {type: "module", name: "Retrom RFVP"});
    worker.onerror = event => failure(new Error(event.message || "RFVP_WORKER_ERROR"));
    const ready = new Promise((resolve, reject) => {
      pending.set(0, {resolve, reject});
      worker.onmessage = async event => {
        const message = event.data;
        if (stopped) return;
        if (message.type === "size") {
          canvas.style.aspectRatio = `${message.width} / ${message.height}`;
          disposeInput?.setSize(message.width, message.height);
        } else if (message.type === "read") {
          try {
            const file = files[message.file];
            if (
              !file ||
              !Number.isSafeInteger(message.offset) ||
              message.offset < 0 ||
              !Number.isSafeInteger(message.length) ||
              message.length < 1 ||
              message.length > data.length ||
              message.offset + message.length > file.sizeBytes
            ) {
              throw new Error("RFVP_READ_INVALID");
            }
            const bytes = await readFile(file.path, message.offset, message.length);
            if (stopped || Atomics.load(state, 0) !== 1) return;
            if (bytes.length !== message.length) throw new Error("RFVP_READ_LENGTH_MISMATCH");
            data.set(bytes);
            Atomics.store(state, 1, bytes.length);
            Atomics.store(state, 0, 2);
            Atomics.notify(state, 0);
          } catch (error) {
            Atomics.store(state, 0, -1);
            Atomics.notify(state, 0);
            failure(error);
          }
        } else if (message.type === "started" || message.type === "status") {
          frames = message.frames;
          status = {
            progress: message.progress,
            revision: message.revision,
            changed: Boolean(message.changed) && message.revision !== acknowledgedRevision,
          };
          if (message.type === "started") {
            pending.get(0)?.resolve();
            pending.delete(0);
          }
        } else if (message.type === "result") {
          const call = pending.get(message.id);
          pending.delete(message.id);
          if (message.error) call?.reject(new Error(message.error));
          else call?.resolve(message.value);
        } else if (message.type === "failure") {
          const error = new Error(message.error);
          const startCall = pending.get(0);
          if (startCall) {
            pending.delete(0);
            startCall.reject(error);
          }
          failure(error);
        } else if (message.type === "exit") {
          onExit?.();
        }
      };
    });
    void ready.catch(() => {});

    const [font, directSync] = await Promise.all([
      fetch(options.fontURL).then(response => {
        if (!response.ok) throw new Error("RFVP_FONT_LOAD_FAILED");
        return response.arrayBuffer();
      }),
      openDirectSyncGroups(options, files).then(result => {
        const ports = result.syncGroups.map(group => group?.port).filter(Boolean);
        if (stopped) {
          for (const port of ports) {
            try {
              port.close();
            } catch {}
          }
          return {syncClientURL: undefined, syncGroups: []};
        }
        untransferredPorts = ports;
        return result;
      }),
    ]);
    audio = await openAudio(options.audioWorkletURL);
    const inputGate = createInputGate(state);
    disposeInput = attachInput(
      canvas,
      input => notify("input", {input, ioEpoch: inputGate.epoch()}),
      () => audio.resume().catch(failure),
      inputGate,
    );
    const offscreen = canvas.transferControlToOffscreen();
    const transfer = [
      offscreen,
      font,
      ...(textHook ? [textHook] : []),
      audio.port,
      ...untransferredPorts,
    ];
    untransferredPorts = [];
    worker.postMessage(
      {
        type: "start",
        files,
        canvas: offscreen,
        shared,
        wasmURL: options.wasmURL,
        identity: options.identity,
        restore: options.restore,
        textEncoding: options.textEncoding || "auto",
        textHook,
        syncClientURL: directSync.syncClientURL,
        syncGroups: directSync.syncGroups,
        font,
        sampleRate: audio.sampleRate,
        audioPort: audio.port,
      },
      transfer,
    );

    await ready;
    readyState = true;
    return {
      frames: () => frames,
      status: () => status,
      export: () => command("export"),
      acknowledge: revision => {
        acknowledgedRevision = revision;
        if (status.revision === revision) {
          status = {...status, changed: false};
        }
        notify("acknowledge", {revision});
      },
      screenshot: async () => {
        const result = await command("screenshot");
        if (result && result.kind === "rgba") {
          const imageData = new ImageData(
            new Uint8ClampedArray(result.buffer),
            result.width,
            result.height,
          );
          if (typeof OffscreenCanvas === "function") {
            const off = new OffscreenCanvas(result.width, result.height);
            const offCtx = off.getContext("2d", {alpha: false});
            if (offCtx) {
              offCtx.putImageData(imageData, 0, 0);
              const blob = await off.convertToBlob({type: "image/png"});
              if (blob?.size) return blob;
            }
          }
          const doc = canvas.ownerDocument || document;
          const scratch = doc.createElement("canvas");
          scratch.width = result.width;
          scratch.height = result.height;
          const scratchCtx = scratch.getContext("2d", {alpha: false});
          if (!scratchCtx) throw new Error("RFVP_SCREENSHOT_UNAVAILABLE");
          scratchCtx.putImageData(imageData, 0, 0);
          return await new Promise((resolve, reject) =>
            scratch.toBlob(
              blob =>
                blob?.size
                  ? resolve(blob)
                  : reject(new Error("RFVP_SCREENSHOT_UNAVAILABLE")),
              "image/png",
            ),
          );
        }
        return result;
      },
      pause: async () => {
        disposeInput.release();
        await command("pause");
        await audio.pause();
      },
      resume: async () => {
        await command("resume");
        await audio.resume();
      },
      volume: value => audio.volume(value),
      close,
    };
  } catch (error) {
    await close();
    throw error;
  }
}

globalThis.retromRfvp = Object.freeze({abi, create});
