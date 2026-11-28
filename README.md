<h1 align="center">GOW3 Enhanced</h1>

<p align="center"><i>“Hope is what makes us strong. It is why we are here. It is what we fight with when all else is lost.”</i></p>

<p align="center">
  A performance- and upscaling-focused Windows fork of <a href="https://github.com/cuesta4/GOW3rehooked"><b>GOW3rehooked</b></a> for running <b>God of War III Remastered</b> smoothly on modern GPUs — combining upstream <code>v0.2.7-alpha</code> rendering improvements with native <b>Intel XeSS-SR</b>, <b>AMD FSR 4 (INT8)</b>, <b>AMD FSR 3.1.4</b>, <b>XeSS-FG (XMX 2x/3x/4x) + XeLL</b>, <b>FSR 3.1.6 FG (2x)</b>, a live <b>Performance Overlay (F3)</b>, and <b>8 GB RAM / Intel Arc</b> optimizations.
</p>

<p align="center">
  <a href="https://github.com/senrishi/gow3-enhanced/releases/latest">
    <img src="assets/download-button.svg" alt="Download latest release" width="286" height="58">
  </a>
</p>

> [!IMPORTANT]
> No game files or assets are included — you must supply your own legal dump of **God of War III Remastered** (`CUSA01623` US or `CUSA01715` EU, updated to **1.02**).
> This fork is independent from both `shadPS4` and upstream `GOW3rehooked`. Please report issues in this repository's [Issues](../../issues) tab rather than upstream.

---

[What's New in This Build](#whats-new-in-this-build) · [Hardware & Requirements](#hardware--requirements) · [How to Install & Run](#how-to-install--run) · [Recommended Settings](#recommended-settings) · [Settings Reference](#settings-reference) · [Controls & Extras](#controls--extras) · [Troubleshooting](#troubleshooting) · [Credits](#credits)

---

## What's New in This Build

Built on top of **GOW3rehooked (`v0.2.7-alpha`)**, this fork includes all upstream fixes (Fast Adaptive AA, 2-pass Lanczos 2 downscaling, deferred GPL LTO / AOT linking, 4K + 4x MSAA Video Arena sizing, OOM block reclamation, Polaris cubemap fixes, and shader-cache race fixes) plus:

- **Temporal Upscaling (`Graphics → Scaler`):**
  - **Intel XeSS-SR** (`libxess.dll`, XMX hardware acceleration on Intel Arc GPUs, DP4a fallback on other GPUs)
  - **AMD FSR 4** (native Vulkan v07 INT8/DP4a neural upscaler using bundled `fsr4_shaders/`, running cross-vendor on Vulkan 1.3 + `VK_KHR_compute_shader_derivatives` + DP4a GPUs)
  - **AMD FSR 3.1.4** (portable native Vulkan backend)
  - **Native TAA** (+ configurable **RCAS Sharpness** `0%–100%`)
  - Presets: **Native AA (100%)**, **Quality (67%)**, **Balanced (59%)**, **Performance (50%)**
  - *Smart supersampling guard:* if your configured game resolution is larger than your monitor viewport (for example `1080p` + `Native AA` on a `768p` screen), it safely falls back to TAA instead of failing or artifacting.
- **Post-Process AA (`Graphics → Post Effects`):**
  - **CMAA2** and **Fast Adaptive AA (FAAA)** alongside `Off`.
- **Frame Generation & Low Latency (`Graphics → Frame Generation` & `Intel XeLL`):**
  - **Intel XeSS-FG XMX MFG (`2x`, `3x`, `4x`)** on Windows via a triple-buffered Vulkan $\leftrightarrow$ DX12 zero-copy interop swapchain (`libxess_fg.dll`) with lockstep `+1` frame-ID synchronization.
  - **Intel XeLL (`libxell.dll`)** low-latency pacing and `Sim` / `Rnd` / `Pres` pipeline telemetry integrated cleanly with XeSS-FG.
  - **AMD FSR 3.1.6 FG (`2x`)** running natively on Vulkan for non-Intel / non-DX12-interop setups, with crisp HUD preservation.
- **Baked-in Performance Overlay (`F3` / `Display → Perf Overlay`):**
  - Docked top-right (`Off`, `Compact`, `Detailed`) showing **Base vs Output FPS & frame time** (`[multiplier]`), **Response Time** (hardware `XeLL: Sim | Rnd | Pres` or host E2E latency), active **Upscaler & render $\rightarrow$ output dimensions** (plus any fallback reason), **FG + XeLL status**, and hardware telemetry (GPU, VRAM, ReBAR, Memory Mode, process RAM).
- **8 GB RAM, 4-Core CPU & Intel Arc Optimizations:**
  - `Memory Mode` (**Auto**, **Low RAM**, **Standard**) tunes eviction and cache budgets on 8 GB RAM / 4 GB VRAM systems.
  - Worker, shader, and video-decode thread counts scale sensibly on 4-core CPUs, paired with stereo audio queue / pacing fixes and Intel Arc driver safety paths.
- **Clean Menu Layout:** Uniform table-aligned **Rehooked** settings columns across Display, Graphics, and Other pages.

---

## Hardware & Requirements

| Component | Minimum / Supported | Recommended |
| --- | --- | --- |
| **OS** | Windows 10 / 11 (x64) | Windows 11 64-bit (for best DXGI flip/interop pacing) |
| **CPU** | AVX1 (`-AVX1` build for pre-Haswell Intel) | 4th-gen Intel Core (Haswell) / AMD Ryzen 1000+ (AVX2 standard build), 4+ cores |
| **GPU** | Vulkan 1.3 (`AMD RX 5300+`, `NVIDIA GTX 950+`, `Intel Arc`) | **Intel Arc A750 / Alchemist+** (for XeSS-SR XMX + XeSS-FG 2x/3x/4x + XeLL) or modern AMD/NVIDIA Vulkan 1.3 GPU |
| **RAM** | **8 GB RAM** (`Memory Mode: Auto` or `Low RAM`) | 16 GB RAM |
| **Game** | God of War III Remastered **1.02** (`CUSA01623` or `CUSA01715`), extracted next to `eboot.bin` | Same |

> [!NOTE]
> **Feature compatibility by GPU:**
> - **Intel Arc (Windows):** Supports `Intel XeSS-SR` (XMX), `XeSS MFG 2x / 3x / 4x`, and `Intel XeLL` out of the box. Ensure Windows Pagefile is system-managed on 8 GB RAM systems and update Intel Arc drivers to the latest release.
> - **AMD / NVIDIA (Windows):** Use `AMD FSR 3.1` or `Intel XeSS-SR` (DP4a) for upscaling, and `FSR 3.1 FG (2x)` for native Vulkan frame generation (`NVIDIA Reflex` is also available on supported NVIDIA GPUs when XeSS MFG is off).

---

## How to Install & Run

1. Download **`GOW3rehooked-Windows-x86_64.zip`** from the [Releases](../../releases/latest) page *(only use `-AVX1.zip` if your CPU lacks AVX2)*.
2. Extract the entire ZIP directly into your extracted game directory alongside `eboot.bin`:

   ```text
   God of War III Remastered\
   ├── eboot.bin
   ├── sce_module\
   ├── sce_sys\
   ├── EXEC\ ...
   ├── gow3.exe
   ├── gow3_debug.cmd
   ├── libxess.dll
   ├── libxess_fg.dll
   ├── libxell.dll
   ├── fsr4_shaders\      FSR 4 v07 INT8 neural shader & weight blobs
   ├── licenses\
   └── _rehooked_\        shader recipes; settings, saves, and logs live here
   ```

3. Run **`gow3.exe`**. First launch may compile/prepare AOT shaders (progress bar screen).
4. Open **Rehooked** in the title menu to choose Display & Graphics settings.
5. Press **`F3`** anytime during menus or gameplay to cycle the Performance Overlay (`Off` $\rightarrow$ `Compact` $\rightarrow$ `Detailed`).

### Updating or Uninstalling
- **Update:** Extract the new ZIP over the game folder and replace existing files (`gow3.exe`, `libxess*.dll`, `libxell.dll`, `licenses/`). Your `_rehooked_/saves/`, `_rehooked_/settings/config.cfg`, and `_rehooked_/shader_cache/` are preserved.
- **Uninstall:** Delete `gow3.exe`, `gow3_debug.cmd`, `libxess*.dll`, `libxell.dll`, `licenses/` (and `_rehooked_/` if you do not want to keep saves/settings).

---

## Recommended Settings

### Intel Arc (e.g., Arc A750) + `768p` / `1080p` Monitor + 8 GB RAM
- **Resolution:** `1080p` (or `720p`)
- **Upscale Quality:** **`Quality`** when Display is `768p` (`1280×720 → 1365×768`) or `1080p` (`1280×720 → 1920×1080`). Use **`Native AA`** only when `Resolution` $\le$ your monitor resolution (`720p` on a `768p` monitor, or `1080p` on a `1080p+` monitor).
- **Scaler:** **`Intel XeSS-SR`**
- **Sharpness:** **`50%`** or **`75%`**
- **Frame Generation:** **`XeSS MFG 2x`** *(cleanest visuals, lowest GPU/base-FPS cost)* or **`XeSS MFG 3x`** *(higher smoothness; `4x` also works and scales around `3.5x–3.9x` depending on scene cuts, though 3 interpolated frames per real frame can show slight UI/edge shimmer during fast combat).*
- **Intel XeLL:** **`On`**
- **Display Mode:** **`Borderless`** | **VSync:** **`Off`** (or `FIFO` / `VRR` if preferred)
- **Memory Mode:** **`Auto`** *(automatically engages Low RAM caching on 8 GB systems)*

### AMD / NVIDIA GPUs (Vulkan)
- **Scaler:** **`AMD FSR 3.1`** (with `Quality` or `Balanced`) or **`TAA (Native)`**
- **Frame Generation:** **`FSR 3.1 FG (2x)`**
- **NVIDIA Reflex:** **`On`** (supported NVIDIA GPUs with XeSS MFG disabled)

---

## Settings Reference

### Display

| Option | Choices | What it does |
| --- | --- | --- |
| **Resolution** | 480p, 720p, **1080p**, 1440p, 1800p, 4K | Internal base render resolution (1080p is PS4 native). |
| **Frame Rate** | 30, 40, **60**, 120, 240, 480 FPS | Target frame-rate cap with full delta-time pacing. |
| **Display Mode** | Windowed, **Borderless**, Exclusive | Window mode. Borderless is recommended when using XeSS MFG DX12 interop. |
| **VRR** | **Off**, On | Variable Refresh Rate pacing (fullscreen / borderless). |
| **VSync** | **FIFO**, Mailbox, Off | `Off` minimizes latency for unlocked FPS + FG; `FIFO`/`Mailbox` prevents tearing. |
| **NVIDIA Reflex** | **Off**, On | Native Vulkan low-latency pacing (NVIDIA GPUs; unavailable when XeSS MFG is active). |
| **Memory Mode** | **Auto**, Low RAM, Standard | `Auto` enables compact VRAM/RAM limits on low-memory hosts; `Low RAM` forces aggressive cache/texture bounds. |
| **Perf Overlay** | **Off**, Compact, Detailed | Cycles the top-right live telemetry HUD (shortcut: **`F3`**). |

### Graphics

| Option | Choices | What it does |
| --- | --- | --- |
| **MSAA** | Off, **2x**, 4x | Hardware MSAA (automatically disabled when Temporal Scaler or FG is active). |
| **Texture Filtering** | **Trilinear**, 4x, 8x, 16x | Anisotropic texture sharpness. |
| **Post Effects** | **Off**, CMAA2, Fast Adaptive AA | Post-process anti-aliasing pass (`CMAA2` or `Fast Adaptive AA`). |
| **Scaler** | **Bilinear**, FSR 1 / Lanczos 2, TAA (Native), AMD FSR 3.1, AMD FSR 4, Intel XeSS-SR | Upscaling, separable Lanczos 2 downscaling, and temporal AA backend. |
| **Upscale Quality** | **Native AA**, Quality, Balanced, Performance | Render scale for FSR 3.1, FSR 4, and XeSS-SR (`100%` / `67%` / `59%` / `50%`). |
| **Sharpness** | 0%, 25%, 50%, **75%**, 100% | Post-upscale RCAS sharpening strength. |
| **Frame Generation** | **Off**, FSR 3.1 FG (2x), XeSS MFG 2x, XeSS MFG 3x, XeSS MFG 4x | `FSR 3.1 FG` runs on Vulkan; `XeSS MFG` uses Windows DX12 interop (`libxess_fg.dll`). |
| **Intel XeLL** | Off, **On** | Intel Low Latency pacing & frame telemetry alongside XeSS MFG. |

### Other

| Option | Choices | What it does |
| --- | --- | --- |
| **Skip Opening Logos** | **Off**, On | Boots straight to the title menu. |
| **Skip Videos with X** | Off, **On** | Lets Cross skip videos/cutscenes. |
| **Shader Mechanism** | JIT, **AOT** | Ahead-of-time shader translation eliminates gameplay shader stutter. |
| **Shader Recompilation** | Sync, **Async** | Async avoids hitches when new JIT variants appear. |
| **Lazy AOT** | Off, **On** | Splits initial AOT shader prep across launches. |

---

## Controls & Extras

Open **Controls and Extras** from the title menu or pause **Options** menu (`W`/`S` or `↑`/`↓`, `PgUp`/`PgDn` tabs, `Enter`/`Space` activate, `Esc` back):

- **Controls:** Full gamepad and keyboard/mouse remapping.
- **Tools:** Schedule AOT shader compilation, import saves from `shadPS4` / `SpartanPort`, or reset Rehooked settings to defaults.
- **Cheats & Patches:** Vibration strength (`0%–100%`), Infinite Health/Magic/Item/Rage, Max Red Orbs, Infinite Double Jumps, Unlock Chaos, Auto QTE, Remove Motion Blur, Remove Depth of Field.
- **Help:** Built-in descriptions for every setting.

---

## Troubleshooting

- **`EBOOT.BIN NOT FOUND` / `NOT VERSION 1.02`:** Place `gow3.exe` and the XeSS DLLs (`libxess.dll`, `libxess_fg.dll`, `libxell.dll`) directly beside `eboot.bin` of an extracted v1.02 copy (`CUSA01623` / `CUSA01715`).
- **Startup driver crash on 8 GB RAM or low commit limit:** Ensure Windows **Pagefile is set to System Managed** and keep `Memory Mode` on **`Auto`** or **`Low RAM`**.
- **XeSS-FG shows `[IDLE]` or falls back:** XeSS-FG only interpolates active 3D gameplay scenes (it pauses automatically in static menus/videos) and requires `libxess_fg.dll` + `libxell.dll` next to `gow3.exe` on an Intel XeSS-FG capable GPU/driver. If unavailable, select `FSR 3.1 FG (2x)` or `Off`.
- **Overlay shows `Render > Display -> TAA`:** Your configured `Resolution` is larger than your monitor resolution with `Native AA`. Lower `Resolution` to match your display or switch `Upscale Quality` to `Quality`.
- **Reset broken settings:** Delete `_rehooked_/settings/config.cfg` or use **Controls and Extras → Tools → Reset settings**.
- **Debug logs:** Run `gow3_debug.cmd` (`F9` saves a frame dump) and check `_rehooked_/gow3.log`.

---

## Credits & License

- **[cuesta4/GOW3rehooked](https://github.com/cuesta4/GOW3rehooked)** — upstream recompilation, renderer, AOT pipeline, menus, and save system.
- **[shadPS4](https://github.com/shadps4-emu/shadPS4)** — underlying PS4 kernel, loader, and system libraries.
- **kvicken**, **SpartanPort**, and **Celogamez** — resolution patches, cheats, and visual patches.
- **Third-party SDKs & libraries:** [Intel XeSS SDK 3.0.2 (`libxess`, `libxess_fg`, `libxell`)](https://github.com/intel/xess), [UniversalScalers-Vulkan / AMD FidelityFX](licenses/UniversalScalers-Vulkan-MIT.txt), [AMD FSR 1](src/present/fsr/LICENSE.txt), [Intel CMAA2](licenses/Apache-2.0.txt), [Fast Adaptive AA](licenses/Fast-Adaptive-AA.txt), SDL3, Dear ImGui, FFmpeg, shaderc/glslang/SPIRV-Tools, Zydis, Xbyak, xxHash, Zstandard, fmt, magic_enum, stb, LibAtrac9, Cinzel.

Licensed under the **GNU General Public License v2.0 or later** ([COPYING](COPYING)).
