// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once
#include <vulkan/vulkan.h>
#include <cstdint>
#include "gpu/vk_gpu.h"
#include "main/config.h"

struct SDL_Window;

namespace Gow3::Presenter {

// Zero-copy Windows Vulkan -> DX12 bridge for Intel XeSS-FG (XMX Multi-Frame Generation 2x/3x/4x)
// and Intel XeLL low latency. Owns the window's DXGI proxy swapchain when active so Vulkan swapchain
// creation is skipped cleanly on the same HWND.
class Dx12MfgBridge {
public:
    Dx12MfgBridge() = default;
    ~Dx12MfgBridge();

    bool Initialize(SDL_Window* window, VkInstance vk_instance, VkPhysicalDevice vk_physical,
                    VkDevice vk_device, VkQueue vk_queue, uint32_t vk_family, const Config& config);
    void Shutdown();

    struct Telemetry {
        bool fg_enabled = false;
        uint32_t frames_presented = 1;
        int fg_result = 0;
        bool xell_active = false;
        float xell_total_ms = 0.0f;
        float xell_sim_ms = 0.0f;
        float xell_render_ms = 0.0f;
        float xell_present_ms = 0.0f;
    };

    bool Active() const { return active_; }
    Telemetry LastTelemetry() const;
    VkFormat BackbufferFormat() const { return VK_FORMAT_B8G8R8A8_UNORM; }
    VkExtent2D Extent() const { return extent_; }

    // Acquires shared backbuffer + staging textures for slot (synchronizing with DX12 fence).
    // Returns false if window is minimized or bridge was lost (caller should fall back).
    bool BeginFrame(VkCommandBuffer cmd, uint32_t render_w, uint32_t render_h,
                    VkImageView& out_backbuffer_view, VkImage& out_backbuffer_image, VkExtent2D& out_extent);

    // Copies captured HUDless, depth, and motion textures on Vulkan cmd into the shared DX12 heaps.
    void CopySceneInputs(VkCommandBuffer cmd, VkImage hudless_img, VkExtent2D hudless_ext,
                         const Gpu::SceneBundle& scene);

    // Submits Vulkan cmd signaling both vk_fence (for CPU wait) and the shared timeline fence,
    // then executes DX12 copy + XeSS-FG Present.
    bool EndFrameAndPresent(VkCommandBuffer cmd, VkQueue vk_queue, VkFence vk_fence,
                            const Gpu::SceneBundle& scene, float frame_time_ms, uint64_t present_id);

    // XeLL markers when active.
    void LatencySleep(uint32_t frame_id);
    void Marker(uint32_t frame_id, int marker_type);

private:
    struct Impl;
    Impl* impl_ = nullptr;
    bool active_ = false;
    VkExtent2D extent_{};
};

} // namespace Gow3::Presenter
