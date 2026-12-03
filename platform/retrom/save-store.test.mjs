import test from "node:test";
import assert from "node:assert/strict";
import {SaveStore, savePath} from "./save-store.mjs";

const slotBytes = (size, fill = 0x5a) => new Uint8Array(size).fill(fill);

test("savePath rejects traversal, empty segments, and backslashes", () => {
  assert.equal(savePath("Save/RFVP_S001.BIN"), "save/rfvp_s001.bin");
  for (const bad of ["", "/save/a.bin", "../a.bin", "save\\a.bin", "save//a.bin", "c:a.bin"]) {
    assert.throws(() => savePath(bad), /RFVP_SAVE_PATH_INVALID/);
  }
});

test("global and non-user writes never claim progress or trigger sync; explicit user saves do", () => {
  const store = new SaveStore("scope-a");
  store.write("save/rfvp_global.bin", slotBytes(256), false);
  store.write("save/rfvp_s901.bin", slotBytes(512), false);
  assert.equal(store.status().progress, false);
  assert.equal(store.status().changed, false);
  assert.throws(() => store.export(), /RFVP_NO_SAVE/);

  store.write("save/rfvp_s001.bin", slotBytes(512, 0x33), true);
  const st = store.status();
  assert.equal(st.progress, true);
  assert.equal(st.changed, true);

  const exported = store.export();
  assert.equal(exported.snapshot.format, "rfvp-save-files");
  assert.equal(exported.snapshot.version, 1);
  assert.equal(exported.screenshot, undefined);
  assert.equal(exported.snapshot.files.length, 3);
  store.acknowledge(exported.revision);
  assert.equal(store.status().changed, false);

  // Round-trip restore into a brand new SaveStore instance starts UNCHANGED.
  const restored = new SaveStore("scope-a", exported.snapshot);
  assert.equal(restored.status().progress, true);
  assert.equal(restored.status().changed, false);
  assert.equal(restored.files.get("save/rfvp_s001.bin").length, 512);
  assert.equal(restored.files.get("save/rfvp_global.bin").length, 256);
});

test("global or non-user updates after acknowledge or restore never flip changed even after delay", () => {
  const store = new SaveStore("scope-b");
  store.write("save/rfvp_s000.bin", slotBytes(128, 0x11), true);
  const first = store.export();
  assert.equal(first.screenshot, undefined);
  store.acknowledge(first.revision);
  assert.equal(store.status().changed, false);

  // Subsequent global/settings writes and non-user slot writes keep changed === false.
  store.write("save/rfvp_global.bin", slotBytes(128, 0x77), false);
  store.write("save/rfvp_s906.bin", slotBytes(256, 0x88), false);
  assert.equal(store.status().progress, true);
  assert.equal(store.status().changed, false);
  // Explicit export without a new save point marks screenshot UNCHANGED.
  const noSavePointExport = store.export();
  assert.equal(noSavePointExport.screenshot, "UNCHANGED");

  // A subsequent explicit user Quick Save flips changed === true and captures a fresh screenshot.
  store.write("save/rfvp_s902.bin", slotBytes(256, 0x99), true);
  assert.equal(store.status().changed, true);
  const second = store.export();
  assert.equal(second.screenshot, undefined);
  // A global write arriving before acknowledge still lets the exported save point acknowledge cleanly.
  store.write("save/rfvp_global.bin", slotBytes(128, 0xaa), false);
  store.acknowledge(second.revision);
  assert.equal(store.status().changed, false);
});

test("restored session stays UNCHANGED across global updates and deletes until a new user save", () => {
  const seed = new SaveStore("scope-c");
  seed.write("save/rfvp_s000.bin", slotBytes(128, 0x42), true);
  const restored = new SaveStore("scope-c", seed.export().snapshot);
  assert.deepEqual(restored.status(), {progress: true, revision: "0", changed: false});

  restored.write("save/rfvp_global.bin", slotBytes(128, 0x55), false);
  restored.remove("save/rfvp_s904.bin");
  assert.equal(restored.status().progress, true);
  assert.equal(restored.status().changed, false);

  restored.write("save/rfvp_s001.bin", slotBytes(128, 0x66), true);
  assert.equal(restored.status().changed, true);
});
