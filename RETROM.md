# Retrom browser integration

`main` mirrors upstream `xmoezzz/rfvp`. Retrom maintains `retrom/g1f0c2795f26e`,
based on upstream commit `1f0c2795f26e3a7d705980f7de2a8891a513281c`.
Use `feat/*`, `fix/*`, `build/*`, or `sync/upstream-*` branches for changes.
The authoritative baseline, ABI, and immutable release names are in `retrom-fork.json`.

## Architecture

- `crates/rfvp-retrom` compiles `rfvp` (with feature `retrom-web` — pure Rust VM,
  VFS, HCB/BCH parser, `GpuPrimRenderer` via `wgpu` 0.19 WebGL2 + optimized scanline
  `SoftRenderer` fallback, inline streaming MPEG-1/2 & WMV decoders, and `external-font`)
  to `wasm32-unknown-unknown` with `wasm-bindgen 0.2.130`.
- Game files arrive on demand over Retrom Public Content I/O via direct `SYNC_WORKER`
  channels (`createSyncGroupContentReader`, falling back to `SharedArrayBuffer` +
  `Atomics.wait` over `rfvpReadAt`) with bounded 256 KiB LRU window caching and Content I/O
  adaptive windowing. Multi-hundred-MB `.bin` archives and `.mpg`/`.wmv` movies are never
  buffered wholesale into WASM memory.
- Script discovery validates root `.hcb` and `.bch` binaries structurally and detects
  `sjis`/`gbk`/`utf8` automatically when `textEncoding` is `"auto"`. Loose override
  files (`graph/*`, etc.) match legacy Shift-JIS / GBK raw-byte equivalent names.
- Native saves (`save/rfvp_s000.bin`..`rfvp_s999.bin` and `save/rfvp_global.bin`) run
  through `SaveOverlayStorage` and synchronize to the Worker `SaveStore` (`GAME_SAVE`).
- Audio (`symphonia` streaming decoder + small-clip cache + live movie PCM queue) mixes
  in pure Rust inside the Worker and streams to `audio-worklet.mjs`.
- Text rendering uses an injected pinned OFL CJK font (`font.ttf`) without bundling
  any proprietary Windows fonts (`crates/rfvp/src/subsystem/resources/fonts/` is excluded
  from both WASM builds and `rfvp-source.tar.gz`).
- Any engine confirmation or legacy save/load dialog renders in-canvas with zero calls
  to browser `alert`/`prompt`/`confirm`.

## Build candidate

```sh
.github/rpg-runtime/build-candidate.sh /absolute/empty/output
```
