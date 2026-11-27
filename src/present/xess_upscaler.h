// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once
#include <vulkan/vulkan.h>
#include <cstdint>
#include "main/config.h"

namespace Gow3::Presenter {

class XessUpscaler {
public:
    struct DispatchParams {
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        VkImage color_img = VK_NULL_HANDLE;
        VkImageView color_view = VK_NULL_HANDLE;
        VkFormat color_fmt = VK_FORMAT_UNDEFINED;
        VkImage depth_img = VK_NULL_HANDLE;
        VkImageView depth_view = VK_NULL_HANDLE;
        VkFormat depth_fmt = VK_FORMAT_R32_SFLOAT;
        VkImage motion_img = VK_NULL_HANDLE;
        VkImageView motion_view = VK_NULL_HANDLE;
        VkFormat motion_fmt = VK_FORMAT_R16G16_SFLOAT;
        VkImage reactive_img = VK_NULL_HANDLE;
        VkImageView reactive_view = VK_NULL_HANDLE;
        VkFormat reactive_fmt = VK_FORMAT_R8_UNORM;
        VkImage output_img = VK_NULL_HANDLE;
        VkImageView output_view = VK_NULL_HANDLE;
        VkFormat output_fmt = VK_FORMAT_UNDEFINED;
        uint32_t render_w = 0, render_h = 0;
        uint32_t output_w = 0, output_h = 0;
        float jitter_x = 0.0f, jitter_y = 0.0f;
        bool reset_history = false;
    };

    XessUpscaler() = default;
    ~XessUpscaler();

    bool EnsureInitialized(VkInstance instance, VkPhysicalDevice physical, VkDevice device,
                           uint32_t output_w, uint32_t output_h, UpscaleQuality quality);
    bool Execute(const DispatchParams& p);
    void Destroy();

    bool Available() const { return initialized_; }

private:
    struct Impl;
    Impl* impl_ = nullptr;
    bool initialized_ = false;
};

} // namespace Gow3::Presenter
