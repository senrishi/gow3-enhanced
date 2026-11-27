// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once
#include <vulkan/vulkan.h>
#include <cstdint>
#include "gpu/vk_gpu.h"
#include "main/config.h"

namespace Gow3::Presenter {

class TemporalUpscaler {
public:
    struct Result {
        VkImage final_image = VK_NULL_HANDLE;
        VkImageView final_view = VK_NULL_HANDLE;       // RGBA16F output (scene + HUD)
        VkImage hudless_image = VK_NULL_HANDLE;
        VkImageView hudless_view = VK_NULL_HANDLE;     // RGBA16F output (HUDless scene)
        VkImage fg_interp_image = VK_NULL_HANDLE;
        VkImageView fg_interp_view = VK_NULL_HANDLE;   // RGBA16F interpolated frame (when FSR 3.1 FG ran)
        VkExtent2D output_extent{};
        uint32_t render_w = 0;
        uint32_t render_h = 0;
        ScalingFilter actual_filter = ScalingFilter::Bilinear;
        const char* fallback_note = nullptr;
        bool upscaled = false;
        bool has_hudless = false;
        bool has_fg_interp = false;
    };

    TemporalUpscaler() = default;
    ~TemporalUpscaler();

    void Initialize(VkInstance instance, VkPhysicalDevice physical, VkDevice device,
                    PFN_vkCmdPushDescriptorSetKHR push_desc, VkSampler linear_sampler);
    void RetireFrame(uint64_t completed_frame_id);
    void Destroy();

    // Runs temporal upscaling (+ optional FSR 3.1.6 Frame Generation) when scene capture is available.
    // All images passed/returned remain in VK_IMAGE_LAYOUT_GENERAL.
    Result Process(VkCommandBuffer cmd, uint64_t frame_id,
                   ScalingFilter filter, UpscaleQuality quality, float sharpness, float frame_time_ms,
                   bool run_fsr_fg, VkExtent2D output_extent,
                   VkImageView final_game_view, VkExtent2D render_extent,
                   const Gpu::SceneBundle& scene);

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

} // namespace Gow3::Presenter
