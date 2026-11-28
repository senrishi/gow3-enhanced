// SPDX-License-Identifier: GPL-2.0-or-later
#include "ui/perf_overlay.h"
#include <imgui.h>
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <mutex>
#include "ui/imgui_layer.h"
#ifdef _WIN32
#include <windows.h>
#include <psapi.h>
#endif

namespace Gow3::PerfOverlay {
namespace {

std::atomic<PerfOverlayMode> g_mode{PerfOverlayMode::Off};
std::mutex g_snap_mutex;
Snapshot g_snapshot{};

const char* ScalerLabel(ScalingFilter f) {
    switch (f) {
    case ScalingFilter::Bilinear: return "Bilinear";
    case ScalingFilter::Fsr1: return "FSR 1";
    case ScalingFilter::Taa: return "TAA (Native)";
    case ScalingFilter::Fsr3: return "AMD FSR 3.1";
    case ScalingFilter::Fsr4: return "AMD FSR 4";
    case ScalingFilter::Xess: return "Intel XeSS-SR";
    }
    return "Unknown";
}

const char* QualityLabel(UpscaleQuality q) {
    switch (q) {
    case UpscaleQuality::Native: return "Native AA";
    case UpscaleQuality::Quality: return "Quality";
    case UpscaleQuality::Balanced: return "Balanced";
    case UpscaleQuality::Performance: return "Performance";
    }
    return "Unknown";
}

const char* FgLabel(FrameGeneration fg) {
    switch (fg) {
    case FrameGeneration::Off: return "Off";
    case FrameGeneration::Fsr3: return "FSR 3.1 (2x)";
    case FrameGeneration::XessMfg2x: return "XeSS XMX 2x";
    case FrameGeneration::XessMfg3x: return "XeSS XMX 3x";
    case FrameGeneration::XessMfg4x: return "XeSS XMX 4x";
    }
    return "Unknown";
}

const char* XeFgResultLabel(int rc) {
    switch (rc) {
    case 0: return "OK";
    case 2: return "WARN_OLD_DRIVER";
    case 3: return "WARMUP_FRAMES";
    case 4: return "WARN_ID_MISMATCH";
    case 5: return "WARN_NO_STATUS";
    case 6: return "WARN_SIZE_MISMATCH";
    case -1: return "UNSUPPORTED_DEV";
    case -2: return "UNSUPPORTED_DRV";
    case -5: return "OOM";
    case -12: return "INPUT_MISMATCH";
    case -14: return "INPUT_MISSING";
    case -15: return "XELL_UNSUPPORTED";
    case -20: return "BAD_HEAP";
    default: return "STATUS";
    }
}

uint64_t QueryProcessRamMb() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS_EX pmc{};
    if (GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&pmc), sizeof(pmc))) {
        return uint64_t(pmc.WorkingSetSize >> 20);
    }
#endif
    return 0;
}

class OverlayLayer final : public ImGui::Layer {
public:
    void Draw() override {
        const PerfOverlayMode mode = g_mode.load(std::memory_order_acquire);
        if (mode == PerfOverlayMode::Off) return;

        Snapshot s{};
        {
            std::scoped_lock lock(g_snap_mutex);
            s = g_snapshot;
        }
        if (s.process_ram_mb == 0) s.process_ram_mb = QueryProcessRamMb();

        const ImGuiViewport* vp = ImGui::GetMainViewport();
        const ImVec2 pos = vp
            ? ImVec2(vp->WorkPos.x + vp->WorkSize.x - 12.0f, vp->WorkPos.y + 12.0f)
            : ImVec2(12.0f, 12.0f);
        ImGui::SetNextWindowPos(pos, ImGuiCond_Always, vp ? ImVec2(1.0f, 0.0f) : ImVec2(0.0f, 0.0f));
        ImGui::SetNextWindowBgAlpha(0.76f);

        constexpr ImGuiWindowFlags flags =
            ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize |
            ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoFocusOnAppearing |
            ImGuiWindowFlags_NoNav | ImGuiWindowFlags_NoInputs;

        ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 4.0f);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 1.0f);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(10.0f, 7.0f));
        ImGui::PushStyleColor(ImGuiCol_WindowBg, IM_COL32(10, 10, 14, 210));
        ImGui::PushStyleColor(ImGuiCol_Border, IM_COL32(177, 140, 73, 175));

        if (ImGui::Begin("##Gow3PerfOverlay", nullptr, flags)) {
            ImGui::SetWindowFontScale(0.86f);

            const ImVec4 c_gold(0.92f, 0.78f, 0.45f, 1.0f);
            const ImVec4 c_green(0.45f, 0.92f, 0.55f, 1.0f);
            const ImVec4 c_amber(0.98f, 0.74f, 0.25f, 1.0f);
            const ImVec4 c_muted(0.75f, 0.78f, 0.84f, 1.0f);
            const ImVec4 c_white(0.96f, 0.97f, 0.99f, 1.0f);

            // Row 1: Base & Output FPS + Frame Time
            ImGui::TextColored(c_gold, "BASE");
            ImGui::SameLine();
            ImGui::TextColored(c_white, "%5.1f FPS (%4.1f ms)", s.base_fps, s.base_frame_ms);
            ImGui::SameLine();
            ImGui::TextColored(c_muted, " | ");
            ImGui::SameLine();
            ImGui::TextColored(c_gold, "OUT");
            ImGui::SameLine();
            const ImVec4 out_col = s.fg_active ? c_green : c_white;
            ImGui::TextColored(out_col, "%5.1f FPS (%4.1f ms) [%.2fx]",
                               s.output_fps, s.output_frame_ms, s.actual_multiplier);

            // Row 2: Response time / latency
            ImGui::TextColored(c_gold, "RESP");
            ImGui::SameLine();
            if (s.has_xell_report) {
                ImGui::TextColored(c_green, "%4.1f ms", s.response_ms);
                ImGui::SameLine();
                ImGui::TextColored(c_muted, "(XeLL: Sim %.1f | Rnd %.1f | Pres %.1f)",
                                   s.sim_ms, s.render_ms, s.present_ms);
            } else {
                ImGui::TextColored(c_white, "%4.1f ms", s.response_ms);
                ImGui::SameLine();
                if (s.pacer_locked) {
                    ImGui::TextColored(c_muted, "(Host E2E | Pacer %.1f ms)", s.pacer_lead_ms);
                } else {
                    ImGui::TextColored(c_muted, "(Sim %.1f | Rnd %.1f | Pres %.1f)",
                                       s.sim_ms, s.render_ms, s.present_ms);
                }
            }

            // Row 3: Upscaling status
            const bool req_temp = IsTemporalScaler(s.requested_scaler);
            const bool fell_back = !s.fallback_note.empty();
            ImGui::TextColored(c_gold, "UP  ");
            ImGui::SameLine();
            if (!s.scene_active && (req_temp || s.requested_fg != FrameGeneration::Off)) {
                ImGui::TextColored(c_amber, "%s [%s]  %ux%u  (Menu / No 3D Scene)",
                                   ScalerLabel(s.requested_scaler), QualityLabel(s.upscale_quality),
                                   s.output_w, s.output_h);
            } else if (fell_back) {
                ImGui::TextColored(c_amber, "%s (%ux%u -> %ux%u) [%s]",
                                   ScalerLabel(s.active_scaler), s.render_w, s.render_h,
                                   s.output_w, s.output_h, s.fallback_note.c_str());
            } else if (s.upscaled) {
                ImGui::TextColored(c_green, "%s (%s)  %ux%u -> %ux%u",
                                   ScalerLabel(s.active_scaler), QualityLabel(s.upscale_quality),
                                   s.render_w, s.render_h, s.output_w, s.output_h);
            } else {
                ImGui::TextColored(c_white, "%s  %ux%u -> %ux%u",
                                   ScalerLabel(s.active_scaler), s.render_w, s.render_h,
                                   s.output_w, s.output_h);
            }

            // Row 4: Frame Generation & Low Latency
            ImGui::TextColored(c_gold, "FG  ");
            ImGui::SameLine();
            if (s.requested_fg == FrameGeneration::Off) {
                ImGui::TextColored(c_muted, "Off");
            } else if (s.fg_active) {
                ImGui::TextColored(c_green, "%s [ACTIVE %ux]", FgLabel(s.requested_fg), s.fg_frames_presented);
            } else if (!s.scene_active) {
                ImGui::TextColored(c_amber, "%s [IDLE: waiting for 3D scene]", FgLabel(s.requested_fg));
            } else {
                ImGui::TextColored(c_amber, "%s [SKIPPED: %s (%d)]",
                                   FgLabel(s.requested_fg), XeFgResultLabel(s.fg_result), s.fg_result);
            }
            if (s.xell_active || s.reflex_active) {
                ImGui::SameLine();
                ImGui::TextColored(c_muted, " | ");
                ImGui::SameLine();
                ImGui::TextColored(c_green, "%s", s.xell_active ? "XeLL ON" : "Reflex ON");
            }

            // Detailed extra telemetry
            if (mode == PerfOverlayMode::Detailed) {
                ImGui::Separator();
                ImGui::TextColored(c_muted, "Scene: %s | CamVP: %s | MSAA: %ux | Sharp: %u%%",
                                   s.scene_active ? "Depth+MV" : "Off",
                                   s.camera_valid ? "OK" : "Off",
                                   s.effective_msaa, s.sharpness);
                if (s.dx12_interop) {
                    ImGui::TextColored(c_muted, "DX12 XeFG: presented=%u result=%s (%d) | XeLL=%s",
                                       s.fg_frames_presented, XeFgResultLabel(s.fg_result), s.fg_result,
                                       s.xell_active ? "On" : "Off");
                }
                ImGui::TextColored(c_muted, "GPU: %s (%llu MB) | ReBAR: %s | LowRAM: %s | RAM: %llu MB  [F3]",
                                   s.gpu_name.empty() ? "Vulkan" : s.gpu_name.c_str(),
                                   static_cast<unsigned long long>(s.vram_mb),
                                   s.rebar_enabled ? "On" : "Off",
                                   s.low_sys_ram ? "Low" : "Std",
                                   static_cast<unsigned long long>(s.process_ram_mb));
            }
        }
        ImGui::End();

        ImGui::PopStyleColor(2);
        ImGui::PopStyleVar(3);
    }

    bool ShouldKeepDrawing() override {
        return g_mode.load(std::memory_order_acquire) != PerfOverlayMode::Off;
    }
};

OverlayLayer g_layer;

void SyncLayer(PerfOverlayMode mode) {
    if (mode != PerfOverlayMode::Off) ImGui::Layer::AddLayer(&g_layer);
    else ImGui::Layer::RemoveLayer(&g_layer);
}

} // namespace

void Initialize(PerfOverlayMode mode) {
    g_mode.store(mode, std::memory_order_release);
    SyncLayer(mode);
}

void SetMode(PerfOverlayMode mode) {
    g_mode.store(mode, std::memory_order_release);
    SyncLayer(mode);
}

PerfOverlayMode Mode() {
    return g_mode.load(std::memory_order_acquire);
}

PerfOverlayMode CycleMode() {
    PerfOverlayMode cur = g_mode.load(std::memory_order_acquire);
    PerfOverlayMode next = PerfOverlayMode::Off;
    if (cur == PerfOverlayMode::Off) next = PerfOverlayMode::Compact;
    else if (cur == PerfOverlayMode::Compact) next = PerfOverlayMode::Detailed;
    else next = PerfOverlayMode::Off;
    SetMode(next);
    return next;
}

void Publish(const Snapshot& snapshot) {
    if (g_mode.load(std::memory_order_relaxed) == PerfOverlayMode::Off) return;
    std::scoped_lock lock(g_snap_mutex);
    g_snapshot = snapshot;
}

} // namespace Gow3::PerfOverlay
