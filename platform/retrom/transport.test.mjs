import test from "node:test";
import assert from "node:assert/strict";
import vm from "node:vm";
import {create} from "./bridge.mjs";

function environment(t, readFile, extraOptions = {}) {
  const saved = new Map();
  const set = (key, value) => {
    saved.set(key, Object.getOwnPropertyDescriptor(globalThis, key));
    Object.defineProperty(globalThis, key, {
      value,
      writable: true,
      configurable: true,
    });
  };
  t.after(() => {
    for (const [key, descriptor] of saved) {
      if (descriptor) Object.defineProperty(globalThis, key, descriptor);
      else delete globalThis[key];
    }
  });

  class Port {
    closed = false;
    postMessage() {}
    close() {
      this.closed = true;
    }
  }
  class AudioNode {
    connect() {}
    disconnect() {}
    port = new Port();
  }
  class AudioContext {
    sampleRate = 48000;
    destination = {};
    audioWorklet = {addModule: async () => {}};
    createGain() {
      return Object.assign(new AudioNode(), {gain: {value: 1}});
    }
    async close() {}
    async resume() {}
    async suspend() {}
  }
  class Worker {
    static instance;
    static instances = 0;
    constructor() {
      Worker.instance = this;
      Worker.instances += 1;
      this.terminated = false;
      this.messages = [];
      this.transfers = [];
    }
    postMessage(message, transfer) {
      this.messages.push(message);
      this.transfers.push(transfer);
      if (message.type === "start") {
        this.shared = message.shared;
        queueMicrotask(() =>
          this.onmessage({
            data: {
              type: "started",
              frames: 1,
              progress: false,
              revision: "0",
              changed: false,
            },
          }),
        );
      }
    }
    terminate() {
      this.terminated = true;
    }
    read(values) {
      Atomics.store(new Int32Array(this.shared), 0, 1);
      return this.onmessage({
        data: {type: "read", file: 0, offset: 0, length: 4, ...values},
      });
    }
  }

  set("crossOriginIsolated", true);
  set(
    "window",
    Object.assign(new EventTarget(), {
      setTimeout: globalThis.setTimeout.bind(globalThis),
      clearTimeout: globalThis.clearTimeout.bind(globalThis),
    }),
  );
  set("Worker", Worker);
  set("AudioContext", AudioContext);
  set("AudioWorkletNode", AudioNode);
  set("MessageChannel", class {
    port1 = new Port();
    port2 = new Port();
  });
  set("fetch", async () => new Response(new Uint8Array([1])));

  const canvas = Object.assign(new EventTarget(), {
    style: {},
    focus() {},
    transferControlToOffscreen() {
      return {};
    },
  });
  const failures = [];
  return {
    options: {
      canvas,
      files: [{path: "game.hcb", sizeBytes: 16}],
      readFile,
      identity: "scope",
      restore: null,
      fontURL: "blob:font",
      workerURL: "blob:worker",
      wasmURL: "blob:wasm",
      audioWorkletURL: "blob:audio",
      onFailure: error => failures.push(error),
      ...extraOptions,
    },
    worker: () => Worker.instance,
    workerCount: () => Worker.instances,
    failures,
  };
}

test("forwards and transfers cloned Uint8Array subarray and ArrayBuffer textHook without neutering caller", async t => {
  const backing = new Uint8Array([0, 0, 0x52, 0x54, 0x58, 0x54, 0x54, 0x48, 0x4b, 0x31, 99]);
  const slice = backing.subarray(2, 10);
  const e1 = environment(t, async () => new Uint8Array(4), {textHook: slice});
  const game1 = await create(e1.options);
  const startMsg1 = e1.worker().messages.find(m => m.type === "start");
  assert.ok(startMsg1.textHook instanceof ArrayBuffer);
  assert.notEqual(startMsg1.textHook, backing.buffer);
  assert.deepEqual(
    [...new Uint8Array(startMsg1.textHook)],
    [0x52, 0x54, 0x58, 0x54, 0x54, 0x48, 0x4b, 0x31],
  );
  assert.ok(e1.worker().transfers[0].includes(startMsg1.textHook));
  assert.equal(slice.byteLength, 8);
  assert.equal(backing.buffer.byteLength, 11);
  await game1.close();

  const rawBuf = new Uint8Array([1, 2, 3, 4]).buffer;
  const e2 = environment(t, async () => new Uint8Array(4), {textHook: rawBuf});
  const game2 = await create(e2.options);
  const startMsg2 = e2.worker().messages.find(m => m.type === "start");
  assert.ok(startMsg2.textHook instanceof ArrayBuffer);
  assert.notEqual(startMsg2.textHook, rawBuf);
  assert.deepEqual([...new Uint8Array(startMsg2.textHook)], [1, 2, 3, 4]);
  assert.ok(e2.worker().transfers[0].includes(startMsg2.textHook));
  assert.equal(rawBuf.byteLength, 4);
  await game2.close();

  const e3 = environment(t, async () => new Uint8Array(4), {textHook: new Uint8Array(0)});
  const game3 = await create(e3.options);
  const startMsg3 = e3.worker().messages.find(m => m.type === "start");
  assert.equal(startMsg3.textHook, null);
  assert.equal(e3.worker().transfers[0].length, 3);
  await game3.close();

  const e4 = environment(t, async () => new Uint8Array(4), {textHook: new ArrayBuffer(0)});
  const game4 = await create(e4.options);
  const startMsg4 = e4.worker().messages.find(m => m.type === "start");
  assert.equal(startMsg4.textHook, null);
  await game4.close();

  const e5 = environment(t, async () => new Uint8Array(4));
  const game5 = await create(e5.options);
  const startMsg5 = e5.worker().messages.find(m => m.type === "start");
  assert.equal(startMsg5.textHook, null);
  await game5.close();
});

test("accepts cross-realm Uint8Array, subarray, DataView, and ArrayBuffer textHook payloads", async t => {
  const foreignU8 = vm.runInNewContext(
    "new Uint8Array([0x52, 0x54, 0x58, 0x54, 0x54, 0x48, 0x4b, 0x31])",
  );
  assert.equal(foreignU8 instanceof Uint8Array, false);
  const e1 = environment(t, async () => new Uint8Array(4), {textHook: foreignU8});
  const game1 = await create(e1.options);
  const startMsg1 = e1.worker().messages.find(m => m.type === "start");
  assert.ok(startMsg1.textHook instanceof ArrayBuffer);
  assert.deepEqual(
    [...new Uint8Array(startMsg1.textHook)],
    [0x52, 0x54, 0x58, 0x54, 0x54, 0x48, 0x4b, 0x31],
  );
  assert.ok(e1.worker().transfers[0].includes(startMsg1.textHook));
  await game1.close();

  const foreignSubarray = vm.runInNewContext(
    "new Uint8Array([0xff, 0x10, 0x20, 0x30, 0xee]).subarray(1, 4)",
  );
  assert.equal(foreignSubarray instanceof Uint8Array, false);
  const e2 = environment(t, async () => new Uint8Array(4), {textHook: foreignSubarray});
  const game2 = await create(e2.options);
  const startMsg2 = e2.worker().messages.find(m => m.type === "start");
  assert.ok(startMsg2.textHook instanceof ArrayBuffer);
  assert.deepEqual([...new Uint8Array(startMsg2.textHook)], [0x10, 0x20, 0x30]);
  assert.ok(e2.worker().transfers[0].includes(startMsg2.textHook));
  await game2.close();

  const foreignBuf = vm.runInNewContext("new Uint8Array([9, 8, 7, 6]).buffer");
  assert.equal(foreignBuf instanceof ArrayBuffer, false);
  const e3 = environment(t, async () => new Uint8Array(4), {textHook: foreignBuf});
  const game3 = await create(e3.options);
  const startMsg3 = e3.worker().messages.find(m => m.type === "start");
  assert.ok(startMsg3.textHook instanceof ArrayBuffer);
  assert.deepEqual([...new Uint8Array(startMsg3.textHook)], [9, 8, 7, 6]);
  assert.ok(e3.worker().transfers[0].includes(startMsg3.textHook));
  await game3.close();

  const foreignView = vm.runInNewContext(
    "new DataView(new Uint8Array([0, 0xaa, 0xbb, 0xcc, 0]).buffer, 1, 3)",
  );
  assert.equal(foreignView instanceof DataView, false);
  const e4 = environment(t, async () => new Uint8Array(4), {textHook: foreignView});
  const game4 = await create(e4.options);
  const startMsg4 = e4.worker().messages.find(m => m.type === "start");
  assert.ok(startMsg4.textHook instanceof ArrayBuffer);
  assert.deepEqual([...new Uint8Array(startMsg4.textHook)], [0xaa, 0xbb, 0xcc]);
  assert.ok(e4.worker().transfers[0].includes(startMsg4.textHook));
  await game4.close();
});

test("rejects invalid textHook option types before starting worker", async t => {
  for (const invalid of ["RTXTTHK1", 12345, {byteLength: 8}, [1, 2, 3], true]) {
    const e = environment(t, async () => new Uint8Array(4), {textHook: invalid});
    await assert.rejects(() => create(e.options), /RFVP_TEXT_HOOK_INVALID/);
    assert.equal(e.workerCount(), 0);
  }
});

test("early startup failure surfaces readable reason to onFailure and rejects create cleanly", async t => {
  const e = environment(t, async () => new Uint8Array(4));
  const BaseWorker = globalThis.Worker;
  class EarlyFailWorker extends BaseWorker {
    postMessage(message, transfer) {
      this.messages.push(message);
      this.transfers.push(transfer);
      if (message.type === "start") {
        this.shared = message.shared;
        queueMicrotask(() =>
          this.onmessage({
            data: {
              type: "failure",
              error: "RFVP_BOOT_FAILED: invalid RTXTTHK1 text hook payload",
            },
          }),
        );
      }
    }
  }
  Object.defineProperty(globalThis, "Worker", {
    value: EarlyFailWorker,
    writable: true,
    configurable: true,
  });
  await assert.rejects(
    () => create(e.options),
    /RFVP_BOOT_FAILED: invalid RTXTTHK1 text hook payload/,
  );
  assert.equal(e.failures.length, 1);
  assert.match(
    String(e.failures[0]),
    /RFVP_BOOT_FAILED: invalid RTXTTHK1 text hook payload/,
  );
});
