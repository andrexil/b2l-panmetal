# PanMetal: a direct Metal driver for the Mali-G76 (macOS port)

Chosen 2026-12-04 for the B2L macOS port as its main GPU route.

## Shape

```
WindowServer / CoreAnimation (macOS 26.5 Metal)
  -> B2LPanMetal.bundle (src/pm_plugin.m)     principal class B2LPanMetalDevice
  -> libhakiosmetal (third_party/scion, unchanged)       MTLDevice + MTLDeviceSPI objects
  -> libpanmetal    (src/pm_core.c, new)      the rwa_* contract (air_metal.h), NO Gallium:
        Metal objects -> Bifrost v7 descriptors and job chains
        reuses from Mesa as libraries only: AIR -> NIR front end (+ air-b2l fixes), Bifrost compiler,
        panfrost hardware description (descriptor packing, texture/blend/framebuffer helpers, job builder)
  -> hakios-drm (third_party/hakios-drm)                  panfrost-style calls over IOKit
  -> HakiosMali in the kernel; IOAccelerator "B2LPanMetal" published by B2LMetalAccel.cpp in the port kernel
```

The core replaces libhakiosair (Mesa Gallium panfrost behind the same contract). The device layer loads it by path
(`/usr/local/lib/b2l-panmetal/libpanmetal.dylib`), so nothing above the contract changes.

## Why not Gallium

On iOS the Gallium layer costs a per-process global lock, OpenGL-style re-validation of every draw, implicit
synchronisation and hidden load/store actions: `CAMetalLayer` full screen runs at about 10 frames/s
(the iOS port's measurements). Metal and the Mali are both explicit and tile-based. Render-pass load/store actions map
1:1 onto the framebuffer descriptor's clear, preload and write-back, so a direct core does less work than Gallium.

## Milestones

| # | What | Done when |
| --- | --- | --- |
| 0 | Shell: device opens HakiosMali, names itself, buffers (CREATE_BO/map/close); every other call refuses with a logged sentence | WindowServer gets a Metal device and the log lists the calls it makes, in order |
| 1 | Textures (incl. IOSurface import, request 0x7e), samplers, blits and clears through fragment jobs | WindowServer's first clears reach the screen |
| 2 | Render pipelines: AIR -> NIR -> Bifrost at pipeline creation; draws batched per pass into one job chain; load/store actions | Textured, blended quads: the desktop on screen and over Screen Sharing |
| 3 | Compute, fences/shared events over sync objects, cross-process surface write barriers | No tearing between app surfaces and WindowServer |
| 4 | Speed: shader disk cache, per-command-buffer memory pools, AFBC | Measured frames/s of full-screen `CAMetalLayer` against iOS's 10.9 |

The contract is immediate-mode (one `rwa_render_draw` per draw). From milestone 2 the core keeps an open batch per
render target set and flushes it at `rwa_flush`/`rwa_finish`; a pass-level extension of the contract
(`rwa_pass_begin/end`) is added once the draws are right.

## Build

`scripts/build.sh` on a Mac or the macOS runner (`.github/workflows/build.yml`,
free in this public repository). arm64e-apple-macos26.0 with `-fno-ptrauth-returns -fno-ptrauth-calls` (no PAC on the Exynos) at compile
time only, the build checks that no `retab`/`pacibsp` is left, then `unsign-branches.py` and ad-hoc signatures.
Install on the macOS root: `/usr/local/lib/b2l-panmetal/{libpanmetal,libhakiosmetal}.dylib` and
`/System/Library/Extensions/B2LPanMetal.bundle`.

## Licences

Mesa and Scion are MIT, this repository's own code BSD-2-Clause/MIT. Do not copy from open-mapple/mapple_gpu_mali
(GPL-3.0 with an attribution term); read it for reference only.
