// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once
#include <cstdint>
#include <string>
#include "main/config.h"

namespace Gow3::PerfOverlay {

struct Snapshot {
    // Smoothed frame rates & frame times
    float base_fps = 0.0f;
    float base_frame_ms = 0.0f;
    float output_fps = 0.0f;
    float output_frame_ms = 0.0f;
    float actual_multiplier = 1.0f;

    // Response time / pipeline latency (ms)
    float response_ms = 0.0f;       // Hardware XeLL total (when active) or host end-to-end present response
    float host_response_ms = 0.0f;  // Host Measured flip-to-present or sim-to-present response
    float sim_ms = 0.0f;
    float render_ms = 0.0f;
    float present_ms = 0.0f;
    float pacer_lead_ms = 0.0f;
    bool pacer_locked = false;
    bool has_xell_report = false;

    // Upscaling pipeline
    ScalingFilter requested_scaler = ScalingFilter::Bilinear;
    ScalingFilter active_scaler = ScalingFilter::Bilinear;
    UpscaleQuality upscale_quality = UpscaleQuality::Native;
    uint32_t sharpness = 0;
    uint32_t render_w = 0;
    uint32_t render_h = 0;
    uint32_t output_w = 0;
    uint32_t output_h = 0;
    uint32_t effective_msaa = 1;
    bool upscaled = false;
    bool scene_active = false;
    bool camera_valid = false;
    std::string fallback_note;

    // Frame Generation & Low Latency
    FrameGeneration requested_fg = FrameGeneration::Off;
    bool fg_active = false;
    uint32_t fg_frames_presented = 1;
    int fg_result = 0;
    bool dx12_interop = false;
    bool xell_active = false;
    bool reflex_active = false;

    // Hardware & Memory state
    std::string gpu_name;
    uint64_t vram_mb = 0;
    uint64_t process_ram_mb = 0;
    bool low_sys_ram = false;
    bool rebar_enabled = false;
    bool fsr4_int8_hw = false;
    bool xess_hw = false;
};

void Initialize(PerfOverlayMode mode);
void SetMode(PerfOverlayMode mode);
PerfOverlayMode Mode();
PerfOverlayMode CycleMode();
void Publish(const Snapshot& snapshot);

} // namespace Gow3::PerfOverlay
