// SPDX-License-Identifier: GPL-2.0-or-later
#include "present/xess_upscaler.h"
#include "externals/xess/inc/xess/xess_vk.h"
#include "main/host.h"
#include <format>

#ifdef _WIN32
#include <windows.h>
#endif

namespace Gow3::Presenter {

namespace {
#ifdef _WIN32
HMODULE LoadXessDll() {
    static HMODULE mod = [] {
        HMODULE m = LoadLibraryExW(L"libxess.dll", nullptr, LOAD_LIBRARY_SEARCH_APPLICATION_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (!m) m = LoadLibraryW(L"libxess.dll");
        return m;
    }();
    return mod;
}
#endif

xess_quality_settings_t ToXessQuality(UpscaleQuality q) {
    switch (q) {
    case UpscaleQuality::Native: return XESS_QUALITY_SETTING_AA;
    case UpscaleQuality::Quality: return XESS_QUALITY_SETTING_QUALITY;
    case UpscaleQuality::Balanced: return XESS_QUALITY_SETTING_BALANCED;
    case UpscaleQuality::Performance: return XESS_QUALITY_SETTING_PERFORMANCE;
    }
    return XESS_QUALITY_SETTING_AA;
}
} // namespace

struct XessUpscaler::Impl {
    xess_context_handle_t ctx = nullptr;
    uint32_t out_w = 0, out_h = 0;
    UpscaleQuality quality = UpscaleQuality::Native;
    bool load_failed = false;

#ifdef _WIN32
    HMODULE dll = nullptr;
    decltype(&xessVKCreateContext) fn_create = nullptr;
    decltype(&xessVKInit) fn_init = nullptr;
    decltype(&xessVKExecute) fn_execute = nullptr;
    decltype(&xessDestroyContext) fn_destroy = nullptr;
#endif

    bool Load() {
#ifdef _WIN32
        if (load_failed) return false;
        if (dll) return true;
        dll = LoadXessDll();
        if (!dll) {
            load_failed = true;
            Log("XeSS-SR: libxess.dll not found; falling back to FSR 3.1/TAA");
            return false;
        }
        fn_create = reinterpret_cast<decltype(fn_create)>(GetProcAddress(dll, "xessVKCreateContext"));
        fn_init = reinterpret_cast<decltype(fn_init)>(GetProcAddress(dll, "xessVKInit"));
        fn_execute = reinterpret_cast<decltype(fn_execute)>(GetProcAddress(dll, "xessVKExecute"));
        fn_destroy = reinterpret_cast<decltype(fn_destroy)>(GetProcAddress(dll, "xessDestroyContext"));
        if (!fn_create || !fn_init || !fn_execute || !fn_destroy) {
            load_failed = true;
            Log("XeSS-SR: libxess.dll missing required Vulkan exports");
            return false;
        }
        return true;
#else
        load_failed = true;
        return false;
#endif
    }
};

XessUpscaler::~XessUpscaler() {
    Destroy();
    delete impl_;
    impl_ = nullptr;
}

void XessUpscaler::Destroy() {
#ifdef _WIN32
    if (impl_ && impl_->ctx && impl_->fn_destroy) {
        impl_->fn_destroy(impl_->ctx);
        impl_->ctx = nullptr;
    }
#endif
    initialized_ = false;
}

bool XessUpscaler::EnsureInitialized(VkInstance instance, VkPhysicalDevice physical, VkDevice device,
                                     uint32_t output_w, uint32_t output_h, UpscaleQuality quality) {
    if (!impl_) impl_ = new Impl();
    if (initialized_ && impl_->out_w == output_w && impl_->out_h == output_h && impl_->quality == quality)
        return true;

    Destroy();
#ifdef _WIN32
    if (!impl_->Load()) return false;
    if (impl_->fn_create(instance, physical, device, &impl_->ctx) != XESS_RESULT_SUCCESS || !impl_->ctx) {
        impl_->load_failed = true;
        Log("XeSS-SR: xessVKCreateContext failed");
        return false;
    }

    xess_vk_init_params_t params{};
    params.outputResolution = {output_w, output_h};
    params.qualitySetting = ToXessQuality(quality);
    params.initFlags = XESS_INIT_FLAG_LDR_INPUT_COLOR | XESS_INIT_FLAG_ENABLE_AUTOEXPOSURE |
                       XESS_INIT_FLAG_RESPONSIVE_PIXEL_MASK;
    const xess_result_t init_res = impl_->fn_init(impl_->ctx, &params);
    if (init_res != XESS_RESULT_SUCCESS) {
        Log(std::format("XeSS-SR: xessVKInit failed ({})", int(init_res)));
        Destroy();
        impl_->load_failed = true;
        return false;
    }
    impl_->out_w = output_w;
    impl_->out_h = output_h;
    impl_->quality = quality;
    initialized_ = true;
    Log(std::format("XeSS-SR initialized at {}x{} (quality={})", output_w, output_h, int(quality)));
    return true;
#else
    (void)instance;
    (void)physical;
    (void)device;
    (void)output_w;
    (void)output_h;
    (void)quality;
    return false;
#endif
}

bool XessUpscaler::Execute(const DispatchParams& p) {
#ifdef _WIN32
    if (!initialized_ || !impl_ || !impl_->ctx) return false;

    auto transition = [&](VkImage img, VkImageLayout from, VkImageLayout to, VkPipelineStageFlags2 src_s, VkAccessFlags2 src_a,
                          VkPipelineStageFlags2 dst_s, VkAccessFlags2 dst_a) {
        if (!img) return;
        const VkImageMemoryBarrier2 b{
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = src_s,
            .srcAccessMask = src_a,
            .dstStageMask = dst_s,
            .dstAccessMask = dst_a,
            .oldLayout = from,
            .newLayout = to,
            .image = img,
            .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
        };
        const VkDependencyInfo dep{.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &b};
        vkCmdPipelineBarrier2(p.cmd, &dep);
    };

    auto set_layout = [&](VkImage img, VkImageLayout old_l, VkImageLayout new_l, bool to_read) {
        if (to_read) {
            transition(img, old_l, new_l, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                       VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT,
                       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        } else {
            transition(img, old_l, new_l, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                       VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_READ_BIT);
        }
    };

    for (VkImage img : {p.color_img, p.depth_img, p.motion_img, p.reactive_img})
        set_layout(img, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, true);

    xess_vk_execute_params_t exec{};
    exec.colorTexture = {p.color_view, p.color_img, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}, p.color_fmt, p.render_w, p.render_h};
    exec.depthTexture = {p.depth_view, p.depth_img, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}, p.depth_fmt, p.render_w, p.render_h};
    exec.velocityTexture = {p.motion_view, p.motion_img, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}, p.motion_fmt, p.render_w, p.render_h};
    if (p.reactive_img && p.reactive_view)
        exec.responsivePixelMaskTexture = {p.reactive_view, p.reactive_img, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}, p.reactive_fmt, p.render_w, p.render_h};
    exec.outputTexture = {p.output_view, p.output_img, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}, p.output_fmt, p.output_w, p.output_h};
    exec.jitterOffsetX = p.jitter_x;
    exec.jitterOffsetY = p.jitter_y;
    exec.exposureScale = 1.0f;
    exec.resetHistory = p.reset_history ? 1u : 0u;
    exec.inputWidth = p.render_w;
    exec.inputHeight = p.render_h;

    const xess_result_t res = impl_->fn_execute(impl_->ctx, p.cmd, &exec);

    for (VkImage img : {p.color_img, p.depth_img, p.motion_img, p.reactive_img})
        set_layout(img, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL, false);

    return res == XESS_RESULT_SUCCESS;
#else
    (void)p;
    return false;
#endif
}

} // namespace Gow3::Presenter
