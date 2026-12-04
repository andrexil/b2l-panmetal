# PanMetal

A direct Metal driver for the **Arm Mali-G76** (Bifrost v7, Job Manager), for an experimental macOS 26 port to the
Samsung Galaxy S10 (Exynos 9820) built on the B2L iOS port's kernel.

"Direct" means Metal objects become Mali hardware descriptors and job chains, with **no translation layer** in
between: no OpenGL/Gallium and no Vulkan. Only Mesa's shader compiler and Mali hardware-description code are used,
as libraries. See [docs/design.md](docs/design.md).

## Status

**Milestone 0, untested on hardware.** The device opens the kernel's GPU service, names itself and owns GPU buffers.
Every other call refuses with a logged reason, so the first WindowServer run lists exactly what it needs, in order.

| # | Milestone | State |
| --- | --- | --- |
| 0 | Device shell: GPU service, buffers; everything else refused and logged | written |
| 1 | Textures (incl. IOSurface), samplers, clears and blits | — |
| 2 | Render pipelines (Apple AIR shaders → NIR → Bifrost), draws batched per pass, load/store actions | — |
| 3 | Compute, fences/shared events, cross-process surface barriers | — |
| 4 | Speed: shader cache, per-command-buffer memory pools, AFBC | — |

## Layout

```
src/pm_core.c          the core: the rwa_* contract (third_party/scion/air_metal.h) on the Mali, no Gallium
src/pm_plugin.m        B2LPanMetalDevice, the class macOS Metal loads from B2LPanMetal.bundle
third_party/scion/     the Objective-C Metal device layer (MTLDevice/MTLDeviceSPI objects), MIT
third_party/hakios-drm/ libdrm's calls over IOKit, to the kernel's HakiosMali service, MIT
scripts/build.sh       macOS SDK build (arm64e-apple-macos26.0, no signed returns), ad-hoc signed
scripts/unsign-branches.py  rewrites PAC branches in linker stubs (the target CPU has no pointer authentication)
```

The kernel side (the `IOAccelerator` service with `MetalPluginName` = `B2LPanMetal`, and the HakiosMali GPU
service) lives in the port's kernel, not here.

## Build

On a Mac with Xcode (macOS 26 SDK), or by the GitHub Actions workflow (`.github/workflows/build.yml`, artifact
`panmetal-macos-<sha>`):

```
curl -LO https://archive.mesa3d.org/mesa-25.0.7.tar.xz && tar xJf mesa-25.0.7.tar.xz
MESA_SRC=$PWD/mesa-25.0.7 bash scripts/build.sh
```

Install on the target's macOS root: `out/*.dylib` → `/usr/local/lib/b2l-panmetal/`, `out/B2LPanMetal.bundle` →
`/System/Library/Extensions/`.

## Licences and credits

- Our code (`src/`, `scripts/`, `docs/`): BSD-2-Clause ([LICENSE](LICENSE)); `src/pm_core.c` is MIT.
- `third_party/scion`: the Metal device layer of the Scion/HakiOS project, MIT ([its licence](third_party/scion/LICENSE)),
  with the B2L iOS port's changes; commit in `SCION-COMMIT`.
- `third_party/hakios-drm`: from HakiOS, MIT, with the B2L iOS port's changes.
- Mesa (MIT) is downloaded at build time and is not part of this repository.
- The design follows Mesa's PanVK (a direct Vulkan driver for Mali).

No Apple software, firmware or device data is in this repository.
