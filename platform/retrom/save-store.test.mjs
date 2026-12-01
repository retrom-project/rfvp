import test from "node:test";
import assert from "node:assert/strict";
import {SaveStore, savePath, systemSyncDelayMs} from "./save-store.mjs";

const slotBytes = size => new Uint8Array(size).fill(0x5a);

test("savePath rejects traversal, empty segments, and backslashes", () => {
  assert.equal(savePath("Save/RFVP_S001.BIN"), "save/rfvp_s001.bin");
  for (const bad of ["", "/save/a.bin", "../a.bin", "save\\a.bin", "save//a.bin", "c:a.bin"]) {
    assert.throws(() => savePath(bad), /RFVP_SAVE_PATH_INVALID/);
  }
});

test("global save alone does not claim progress; slot writes trigger immediate sync", () => {
  const store = new SaveStore("scope-a");
  store.write("save/rfvp_global.bin", slotBytes(256));
  assert.equal(store.status().progress, false);
  assert.throws(() => store.export(), /RFVP_NO_SAVE/);

  store.write("save/rfvp_s001.bin", slotBytes(512));
  const st = store.status();
  assert.equal(st.progress, true);
  assert.equal(st.changed, true);

  const exported = store.export();
  assert.equal(exported.snapshot.format, "rfvp-save-files");
  assert.equal(exported.snapshot.version, 1);
  assert.equal(exported.snapshot.files.length, 2);
  store.acknowledge(exported.revision);
  assert.equal(store.status().changed, false);

  // Round-trip restore into a brand new SaveStore instance.
  const restored = new SaveStore("scope-a", exported.snapshot);
  assert.equal(restored.status().progress, true);
  assert.equal(restored.files.get("save/rfvp_s001.bin").length, 512);
  assert.equal(restored.files.get("save/rfvp_global.bin").length, 256);
});

test("system-only update defers sync until delay or immediate pause flush", () => {
  const store = new SaveStore("scope-b");
  store.write("save/rfvp_s000.bin", slotBytes(128));
  const first = store.export();
  store.acknowledge(first.revision);

  store.write("save/rfvp_global.bin", new Uint8Array(128).fill(0x77));
  const t1 = store.changedAt;
  assert.equal(store.status(t1, false).changed, false);
  assert.equal(store.status(t1, true).changed, true);
  assert.equal(store.status(t1 + systemSyncDelayMs, false).changed, true);
});
