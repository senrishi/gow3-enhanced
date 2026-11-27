// SPDX-License-Identifier: GPL-2.0-or-later
#include "present/temporal_upscaler.h"
#include "present/xess_upscaler.h"
#include "externals/fsr-vulkan/include/ffx_vk_portable.h"
#include "externals/fsr-vulkan/include/ffx_vk_fsr3_3_1_5_bridge.h"
#include "externals/fsr-vulkan/include/ffx_vk_fsr4_v07.h"
#include "externals/fsr-vulkan/include/ffx_vk_fsr4_v07_assets.h"
#include "gpu/device.h"
#include "main/host.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#endif

namespace Gow3::Presenter {
namespace {

constexpr uint32_t kTaaSpv[]{
#include "taa_spv.inc"
};
constexpr uint32_t kTaaSharpenSpv[]{
#include "taa_sharpen_spv.inc"
};
constexpr uint32_t kHudComposeSpv[]{
#include "hud_compose_spv.inc"
};

struct Tex {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    uint32_t width = 0, height = 0;
    bool in_general = false;
};

struct ViewKey {
    VkImage image{};
    VkFormat format{};
    bool operator==(const ViewKey&) const = default;
};

struct ViewKeyHash {
    size_t operator()(const ViewKey& k) const {
        return std::hash<uint64_t>{}(uint64_t(uintptr_t(k.image)) ^ (uint64_t(k.format) << 40));
    }
};

struct TaaPush {
    float jitter[2];
    uint32_t reset_history;
    uint32_t pad;
    float proj[4];
    float prev_proj[4];
    float previous_z[4];
    float reproject[16];
};
static_assert(sizeof(TaaPush) == 128);

struct HudComposePush {
    float threshold;
    uint32_t copy_hudless;
};

std::filesystem::path ExecutableDir() {
#ifdef _WIN32
    wchar_t buf[MAX_PATH]{};
    const DWORD len = GetModuleFileNameW(nullptr, buf, MAX_PATH);
    if (len > 0 && len < MAX_PATH) return std::filesystem::path(buf).parent_path();
#endif
    return std::filesystem::current_path();
}

std::vector<uint8_t> ReadFileBytes(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) return {};
    const auto sz = in.tellg();
    if (sz <= 0) return {};
    std::vector<uint8_t> data(static_cast<size_t>(sz));
    in.seekg(0);
    if (!in.read(reinterpret_cast<char*>(data.data()), sz)) return {};
    return data;
}

uint32_t DeviceMemType(VkPhysicalDevice pd, uint32_t bits) {
    VkPhysicalDeviceMemoryProperties props{};
    vkGetPhysicalDeviceMemoryProperties(pd, &props);
    for (uint32_t i = 0; i < props.memoryTypeCount; ++i)
        if ((bits >> i & 1) && (props.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))
            return i;
    return 0;
}

FfxSurfaceFormat ToFfxSurfaceFormat(VkFormat fmt) {
    switch (fmt) {
    case VK_FORMAT_R16G16B16A16_SFLOAT: return FFX_SURFACE_FORMAT_R16G16B16A16_FLOAT;
    case VK_FORMAT_R32G32B32A32_SFLOAT: return FFX_SURFACE_FORMAT_R32G32B32A32_FLOAT;
    case VK_FORMAT_R16G16_SFLOAT: return FFX_SURFACE_FORMAT_R16G16_FLOAT;
    case VK_FORMAT_R32_SFLOAT: return FFX_SURFACE_FORMAT_R32_FLOAT;
    case VK_FORMAT_R8_UNORM: return FFX_SURFACE_FORMAT_R8_UNORM;
    case VK_FORMAT_R8G8B8A8_UNORM: return FFX_SURFACE_FORMAT_R8G8B8A8_UNORM;
    case VK_FORMAT_R8G8B8A8_SRGB: return FFX_SURFACE_FORMAT_R8G8B8A8_SRGB;
    case VK_FORMAT_B8G8R8A8_UNORM: return FFX_SURFACE_FORMAT_B8G8R8A8_UNORM;
    case VK_FORMAT_B8G8R8A8_SRGB: return FFX_SURFACE_FORMAT_B8G8R8A8_SRGB;
    case VK_FORMAT_B10G11R11_UFLOAT_PACK32: return FFX_SURFACE_FORMAT_R11G11B10_FLOAT;
    case VK_FORMAT_A2R10G10B10_UNORM_PACK32:
    case VK_FORMAT_A2B10G10R10_UNORM_PACK32: return FFX_SURFACE_FORMAT_R10G10B10A2_UNORM;
    default: return FFX_SURFACE_FORMAT_R8G8B8A8_UNORM;
    }
}

FfxFsr4ModelPreset ToFsr4Preset(UpscaleQuality q) {
    switch (q) {
    case UpscaleQuality::Native: return FFX_FSR4_MODEL_PRESET_NATIVE_AA;
    case UpscaleQuality::Quality: return FFX_FSR4_MODEL_PRESET_QUALITY;
    case UpscaleQuality::Balanced: return FFX_FSR4_MODEL_PRESET_BALANCED;
    case UpscaleQuality::Performance: return FFX_FSR4_MODEL_PRESET_PERFORMANCE;
    }
    return FFX_FSR4_MODEL_PRESET_QUALITY;
}

void BarrierGeneral(VkCommandBuffer cmd, VkImage img, bool first_use = false) {
    if (!img) return;
    const VkImageMemoryBarrier2 b{
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
        .srcStageMask = first_use ? VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT : VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
        .srcAccessMask = first_use ? 0u : (VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT),
        .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
        .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
        .oldLayout = first_use ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_GENERAL,
        .newLayout = VK_IMAGE_LAYOUT_GENERAL,
        .image = img,
        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
    };
    const VkDependencyInfo dep{.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &b};
    vkCmdPipelineBarrier2(cmd, &dep);
}

void MemoryComputeBarrier(VkCommandBuffer cmd) {
    const VkMemoryBarrier2 mb{
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
        .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
        .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
        .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
    };
    const VkDependencyInfo dep{.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb};
    vkCmdPipelineBarrier2(cmd, &dep);
}

} // namespace

struct TemporalUpscaler::Impl {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physical = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    PFN_vkCmdPushDescriptorSetKHR push_desc = nullptr;
    VkSampler sampler = VK_NULL_HANDLE;

    // Built-in shaders (TAA, RCAS, HUD compose)
    VkDescriptorSetLayout taa_dsl{}, sharpen_dsl{}, hud_dsl{};
    VkPipelineLayout taa_layout{}, sharpen_layout{}, hud_layout{};
    VkPipeline taa_pl{}, sharpen_pl{}, hud_pl{};

    // Cached views for imported GPU scene images
    std::unordered_map<ViewKey, VkImageView, ViewKeyHash> imported_views;

    // Intermediate/output textures
    Tex taa_resolved{}, taa_history[2]{}, upscale_out{}, final_out{}, hudless_out{}, fg_interp_out{};
    uint32_t taa_hist_idx = 0;

    // AMD FSR 3.1.4 portable upscaler
    FfxVkPortableUpscaleContext* fsr3_ctx = nullptr;
    uint32_t fsr3_rw = 0, fsr3_rh = 0, fsr3_ow = 0, fsr3_oh = 0;

    // AMD FSR 4 INT8
    bool fsr4_disabled = false;
    bool fsr4_logged_missing = false;
    const char* fsr4_fail_reason = nullptr;
    FfxInterface fsr4_iface{};
    std::vector<uint8_t> fsr4_scratch;
    ffxContext fsr4_ctx = nullptr;
    uint32_t fsr4_rw = 0, fsr4_rh = 0, fsr4_ow = 0, fsr4_oh = 0;
    UpscaleQuality fsr4_quality = UpscaleQuality::Quality;

    // Intel XeSS-SR
    XessUpscaler xess;
    bool xess_disabled = false;
    const char* xess_fail_reason = nullptr;

    // AMD FSR 3.1.6 Frame Generation
    FfxVkFsr3_3_1_6FrameGenerationContext* fsr_fg_ctx = nullptr;
    uint32_t fg_rw = 0, fg_rh = 0, fg_ow = 0, fg_oh = 0;
    bool fg_first_frame = true;

    void FreeTex(Tex& t) {
        if (!device) return;
        if (t.view) vkDestroyImageView(device, t.view, nullptr);
        if (t.image) vkDestroyImage(device, t.image, nullptr);
        if (t.memory) vkFreeMemory(device, t.memory, nullptr);
        t = {};
    }

    bool EnsureTex(VkCommandBuffer cmd, Tex& t, uint32_t w, uint32_t h, VkFormat fmt, VkImageUsageFlags usage) {
        if (t.image && t.width == w && t.height == h && t.format == fmt) return true;
        FreeTex(t);
        const VkImageCreateInfo ici{
            .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            .imageType = VK_IMAGE_TYPE_2D,
            .format = fmt,
            .extent = {w, h, 1},
            .mipLevels = 1,
            .arrayLayers = 1,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .tiling = VK_IMAGE_TILING_OPTIMAL,
            .usage = usage,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        };
        if (vkCreateImage(device, &ici, nullptr, &t.image) != VK_SUCCESS) return false;
        VkMemoryRequirements req{};
        vkGetImageMemoryRequirements(device, t.image, &req);
        const VkMemoryAllocateInfo mai{
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            .allocationSize = req.size,
            .memoryTypeIndex = DeviceMemType(physical, req.memoryTypeBits),
        };
        if (vkAllocateMemory(device, &mai, nullptr, &t.memory) != VK_SUCCESS) return FreeTex(t), false;
        if (vkBindImageMemory(device, t.image, t.memory, 0) != VK_SUCCESS) return FreeTex(t), false;
        const VkImageViewCreateInfo vci{
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .image = t.image,
            .viewType = VK_IMAGE_VIEW_TYPE_2D,
            .format = fmt,
            .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
        };
        if (vkCreateImageView(device, &vci, nullptr, &t.view) != VK_SUCCESS) return FreeTex(t), false;
        t.format = fmt;
        t.width = w;
        t.height = h;
        t.in_general = false;
        BarrierGeneral(cmd, t.image, true);
        t.in_general = true;
        return true;
    }

    VkImageView ImportedView(VkImage image, VkFormat fmt) {
        if (!image || fmt == VK_FORMAT_UNDEFINED) return VK_NULL_HANDLE;
        const ViewKey key{image, fmt};
        if (auto it = imported_views.find(key); it != imported_views.end()) return it->second;
        if (imported_views.size() > 64) {
            for (auto& [k, v] : imported_views) vkDestroyImageView(device, v, nullptr);
            imported_views.clear();
        }
        VkImageView view = VK_NULL_HANDLE;
        const VkImageViewCreateInfo vci{
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .image = image,
            .viewType = VK_IMAGE_VIEW_TYPE_2D,
            .format = fmt,
            .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
        };
        if (vkCreateImageView(device, &vci, nullptr, &view) == VK_SUCCESS) imported_views[key] = view;
        return view;
    }

    bool MakeCompute(std::span<const VkDescriptorSetLayoutBinding> bindings, uint32_t push_bytes,
                     std::span<const uint32_t> spirv, VkDescriptorSetLayout& dsl, VkPipelineLayout& pl_layout, VkPipeline& pl) {
        const VkDescriptorSetLayoutCreateInfo dci{
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
            .bindingCount = uint32_t(bindings.size()),
            .pBindings = bindings.data(),
        };
        if (vkCreateDescriptorSetLayout(device, &dci, nullptr, &dsl) != VK_SUCCESS) return false;
        const VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes};
        const VkPipelineLayoutCreateInfo plci{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            .setLayoutCount = 1,
            .pSetLayouts = &dsl,
            .pushConstantRangeCount = push_bytes ? 1u : 0u,
            .pPushConstantRanges = push_bytes ? &pcr : nullptr,
        };
        if (vkCreatePipelineLayout(device, &plci, nullptr, &pl_layout) != VK_SUCCESS) return false;
        VkShaderModule mod = VK_NULL_HANDLE;
        const VkShaderModuleCreateInfo smci{
            .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            .codeSize = spirv.size_bytes(),
            .pCode = spirv.data(),
        };
        if (vkCreateShaderModule(device, &smci, nullptr, &mod) != VK_SUCCESS) return false;
        const VkComputePipelineCreateInfo cpci{
            .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = mod, .pName = "main"},
            .layout = pl_layout,
        };
        const VkResult r = vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &cpci, nullptr, &pl);
        vkDestroyShaderModule(device, mod, nullptr);
        return r == VK_SUCCESS;
    }

    void DestroyFsr3() {
        if (fsr3_ctx) {
            ffxVkPortableUpscaleContextDestroy(fsr3_ctx);
            fsr3_ctx = nullptr;
        }
        fsr3_rw = fsr3_rh = fsr3_ow = fsr3_oh = 0;
    }

    void DestroyFsr4() {
        if (fsr4_ctx) {
            ffxFsr4V07DestroyContext(&fsr4_ctx, nullptr);
            fsr4_ctx = nullptr;
        }
        if (fsr4_iface.device) {
            ffxFsr4VkDestroyContext(reinterpret_cast<FfxFsr4VkContext*>(fsr4_iface.device));
            fsr4_iface = {};
        }
        fsr4_rw = fsr4_rh = fsr4_ow = fsr4_oh = 0;
    }

    void DestroyFsrFg() {
        if (fsr_fg_ctx) {
            ffxVkFsr3_3_1_6FrameGenerationContextDestroy(fsr_fg_ctx);
            fsr_fg_ctx = nullptr;
        }
        fg_rw = fg_rh = fg_ow = fg_oh = 0;
        fg_first_frame = true;
    }

    bool EnsureFsr3(uint32_t rw, uint32_t rh, uint32_t ow, uint32_t oh) {
        if (fsr3_ctx && fsr3_rw == rw && fsr3_rh == rh && fsr3_ow == ow && fsr3_oh == oh) return true;
        DestroyFsr3();
        const auto& vk = Vulkan::Get();
        const Gpu::DynamicCaps caps = Gpu::QueryDynamicCaps(physical);
        const FfxVkPortableDeviceInfo di{
            .structSize = sizeof(FfxVkPortableDeviceInfo),
            .instance = instance,
            .physicalDevice = physical,
            .device = device,
            .getDeviceProcAddr = vkGetDeviceProcAddr,
            .queue = vk.queue,
            .queueFamilyIndex = vk.family,
            .shaderFloat16Enabled = caps.shader_float16 ? VK_TRUE : VK_FALSE,
            .subgroupSizeControlEnabled = caps.subgroup_size_control ? VK_TRUE : VK_FALSE,
            .computeFullSubgroupsEnabled = caps.subgroup_size_control ? VK_TRUE : VK_FALSE,
            .synchronization2Enabled = VK_TRUE,
            .shaderStorageImageWriteWithoutFormatEnabled = VK_TRUE,
        };
        const FfxVkPortableUpscaleCreateInfo uci{
            .structSize = sizeof(FfxVkPortableUpscaleCreateInfo),
            .flags = FFX_VK_PORTABLE_CONTEXT_AUTO_EXPOSURE,
            .maxRenderSize = {rw, rh},
            .maxOutputSize = {ow, oh},
        };
        const FfxVkPortableResult res = ffxVkPortableUpscaleContextCreate(&di, &uci, &fsr3_ctx);
        if (res != FFX_VK_PORTABLE_OK || !fsr3_ctx) {
            Log(std::format("FSR 3.1 upscaler init failed ({})", int(res)));
            return false;
        }
        fsr3_rw = rw, fsr3_rh = rh, fsr3_ow = ow, fsr3_oh = oh;
        Log(std::format("FSR 3.1 initialized: {}x{} -> {}x{}", rw, rh, ow, oh));
        return true;
    }

    bool EnsureFsr4(uint32_t rw, uint32_t rh, uint32_t ow, uint32_t oh, UpscaleQuality quality) {
        if (fsr4_disabled || !Vulkan::Get().fsr4_int8_ready) return false;
        if (fsr4_ctx && fsr4_rw == rw && fsr4_rh == rh && fsr4_ow == ow && fsr4_oh == oh && fsr4_quality == quality)
            return true;
        DestroyFsr4();

        const auto base = ExecutableDir() / "fsr4_shaders";
        const FfxFsr4ModelPreset preset = ToFsr4Preset(quality);
        std::vector<std::vector<uint8_t>> shader_blobs;
        std::vector<FfxFsr4VkShaderBlob> vk_blobs;
        std::vector<uint8_t> init_blob, pre_weights;
        FfxFsr4ModelVariant variant = FFX_FSR4_VARIANT_412_LITE_INT8;
        bool loaded = false;

        // Try FSR 4.1.2 INT8 (lite on non-AMD or 4.1.2 navi2 on AMD) first, then v07 INT8.
        const std::array<FfxFsr4ModelVariant, 2> try_variants{
            Vulkan::Get().vendor_id == 0x1002 ? FFX_FSR4_VARIANT_412_NAVI2_INT8 : FFX_FSR4_VARIANT_412_LITE_INT8,
            FFX_FSR4_VARIANT_412_LITE_INT8,
        };
        for (const FfxFsr4ModelVariant v : try_variants) {
            FfxFsr4412AssetSet set412{};
            if (!ffxFsr4412BuildAssetSet(v, preset, ow, oh, &set412)) continue;
            init_blob = ReadFileBytes(base / set412.initializer);
            if (init_blob.size() < set412.expectedInitializerBytes) continue;
            shader_blobs.clear();
            vk_blobs.clear();
            auto load_spv = [&](const char* rel) -> bool {
                auto bytes = ReadFileBytes(base / rel);
                if (bytes.size() < 4 || bytes.size() % 4 != 0) return false;
                shader_blobs.push_back(std::move(bytes));
                const auto& b = shader_blobs.back();
                vk_blobs.push_back({reinterpret_cast<const uint32_t*>(b.data()), b.size(), "main"});
                return true;
            };
            bool ok = load_spv(set412.pre);
            for (uint32_t i = 0; i < set412.modelPassCount && ok; ++i) ok &= load_spv(set412.model[i]);
            ok = ok && load_spv(set412.post) && load_spv(set412.rcas) && load_spv(set412.spdAutoExposure);
            if (ok) {
                variant = v;
                loaded = true;
                break;
            }
        }

        if (!loaded) {
            FfxFsr4V07AssetSet set07{};
            if (ffxFsr4V07BuildAssetSet(preset, ow, oh, &set07)) {
                init_blob = ReadFileBytes(base / set07.initializer);
                pre_weights = ReadFileBytes(base / set07.prePassWeights);
                if (init_blob.size() >= FFX_FSR4_V07_INITIALIZER_BYTES &&
                    pre_weights.size() >= FFX_FSR4_V07_PRE_PASS_WEIGHTS_BYTES) {
                    shader_blobs.clear();
                    vk_blobs.clear();
                    auto load_spv = [&](const char* rel) -> bool {
                        auto bytes = ReadFileBytes(base / rel);
                        if (bytes.size() < 4 || bytes.size() % 4 != 0) return false;
                        shader_blobs.push_back(std::move(bytes));
                        const auto& b = shader_blobs.back();
                        vk_blobs.push_back({reinterpret_cast<const uint32_t*>(b.data()), b.size(), "main"});
                        return true;
                    };
                    bool ok = load_spv(set07.pre);
                    for (uint32_t i = 0; i < FFX_FSR4_MODEL_PASS_COUNT && ok; ++i) ok &= load_spv(set07.model[i]);
                    ok = ok && load_spv(set07.post) && load_spv(set07.rcas) && load_spv(set07.spdAutoExposure);
                    if (ok) {
                        variant = FFX_FSR4_VARIANT_V07_INT8;
                        loaded = true;
                    }
                }
            }
        }

        if (!loaded) {
            fsr4_disabled = true;
            fsr4_fail_reason = "No fsr4_shaders -> FSR 3.1";
            if (!fsr4_logged_missing) {
                fsr4_logged_missing = true;
                Log("FSR 4 INT8 shader bundle not found in fsr4_shaders/; falling back to FSR 3.1");
            }
            return false;
        }

        fsr4_scratch.resize(ffxFsr4VkGetScratchMemorySize());
        FfxFsr4VkCreateInfo vk_ci{};
        vk_ci.device = device;
        vk_ci.physicalDevice = physical;
        vk_ci.modelInitializer = init_blob.data();
        vk_ci.modelInitializerSize = init_blob.size();
        vk_ci.prePassWeights = pre_weights.empty() ? nullptr : pre_weights.data();
        vk_ci.prePassWeightsSize = pre_weights.size();
        vk_ci.scratchBuffer = fsr4_scratch.data();
        vk_ci.scratchBufferSize = fsr4_scratch.size();
        vk_ci.modelVariant = variant;
        if (variant == FFX_FSR4_VARIANT_V07_INT8) {
            for (size_t i = 0; i < FFX_FSR4_VK_PASS_COUNT && i < vk_blobs.size(); ++i) vk_ci.shaders[i] = vk_blobs[i];
        } else {
            vk_ci.extShaders = vk_blobs.data();
            vk_ci.extShaderCount = uint32_t(vk_blobs.size());
        }

        if (ffxFsr4VkCreateContext(&vk_ci, &fsr4_iface) != VK_SUCCESS) {
            fsr4_disabled = true;
            Log("FSR 4 INT8 backend init failed; falling back to FSR 3.1");
            return false;
        }

        ffxFsr4V07SetBackendInterface(&fsr4_iface);
        ffxCreateContextDescUpscale up_ci{};
        up_ci.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE;
        up_ci.flags = FFX_UPSCALE_ENABLE_AUTO_EXPOSURE | FFX_UPSCALE_ENABLE_NON_LINEAR_COLORSPACE;
        up_ci.maxRenderSize = {rw, rh};
        up_ci.maxUpscaleSize = {ow, oh};
        const ffxReturnCode_t rc = ffxFsr4V07CreateContext(&fsr4_ctx, &up_ci.header, nullptr);
        ffxFsr4V07SetBackendInterface(nullptr);
        if (rc != FFX_API_RETURN_OK || !fsr4_ctx) {
            DestroyFsr4();
            fsr4_disabled = true;
            Log("FSR 4 INT8 context creation failed; falling back to FSR 3.1");
            return false;
        }
        fsr4_rw = rw, fsr4_rh = rh, fsr4_ow = ow, fsr4_oh = oh, fsr4_quality = quality;
        Log(std::format("FSR 4 INT8 ({}) initialized: {}x{} -> {}x{}", ffxFsr4ModelVariantName(variant), rw, rh, ow, oh));
        return true;
    }

    bool EnsureFsrFg(uint32_t rw, uint32_t rh, uint32_t ow, uint32_t oh) {
        if (fsr_fg_ctx && fg_rw == rw && fg_rh == rh && fg_ow == ow && fg_oh == oh) return true;
        DestroyFsrFg();
        const FfxVkFsr3_3_1_6FrameGenerationCreateInfo fgci{
            .physicalDevice = physical,
            .device = device,
            .maxRenderWidth = rw,
            .maxRenderHeight = rh,
            .displayWidth = ow,
            .displayHeight = oh,
            .colorFormat = VK_FORMAT_R16G16B16A16_SFLOAT,
        };
        const auto res = ffxVkFsr3_3_1_6FrameGenerationContextCreate(&fgci, &fsr_fg_ctx);
        if (res != FFX_VK_FSR3_3_1_6_FRAMEGEN_OK || !fsr_fg_ctx) {
            Log(std::format("FSR 3.1.6 Frame Generation init failed ({})", int(res)));
            return false;
        }
        fg_rw = rw, fg_rh = rh, fg_ow = ow, fg_oh = oh;
        fg_first_frame = true;
        Log(std::format("FSR 3.1.6 Frame Generation initialized: render {}x{} display {}x{}", rw, rh, ow, oh));
        return true;
    }
};

TemporalUpscaler::~TemporalUpscaler() {
    Destroy();
    delete impl_;
    impl_ = nullptr;
}

void TemporalUpscaler::Initialize(VkInstance instance, VkPhysicalDevice physical, VkDevice device,
                                  PFN_vkCmdPushDescriptorSetKHR push_desc, VkSampler linear_sampler) {
    if (!impl_) impl_ = new Impl();
    impl_->instance = instance;
    impl_->physical = physical;
    impl_->device = device;
    impl_->push_desc = push_desc;
    impl_->sampler = linear_sampler;

    const VkDescriptorSetLayoutBinding taa_b[]{
        {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT},
        {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT},
        {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT},
        {3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT},
        {4, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT},
        {5, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT},
        {6, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT},
    };
    impl_->MakeCompute(taa_b, sizeof(TaaPush), kTaaSpv, impl_->taa_dsl, impl_->taa_layout, impl_->taa_pl);

    const VkDescriptorSetLayoutBinding sharp_b[]{
        {0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT},
    };
    impl_->MakeCompute(sharp_b, sizeof(float), kTaaSharpenSpv, impl_->sharpen_dsl, impl_->sharpen_layout, impl_->sharpen_pl);

    const VkDescriptorSetLayoutBinding hud_b[]{
        {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT},
        {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT},
        {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT},
        {3, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT},
        {4, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT},
    };
    impl_->MakeCompute(hud_b, sizeof(HudComposePush), kHudComposeSpv, impl_->hud_dsl, impl_->hud_layout, impl_->hud_pl);
}

void TemporalUpscaler::RetireFrame(uint64_t completed_frame_id) {
    if (!impl_ || completed_frame_id == 0) return;
    if (impl_->fsr4_iface.device) ffxFsr4VkRetireFrame(&impl_->fsr4_iface, completed_frame_id);
    if (impl_->fsr_fg_ctx) ffxVkFsr3_3_1_6FrameGenerationContextRetireFrame(impl_->fsr_fg_ctx, completed_frame_id);
}

void TemporalUpscaler::Destroy() {
    if (!impl_ || !impl_->device) return;
    impl_->xess.Destroy();
    impl_->DestroyFsrFg();
    impl_->DestroyFsr4();
    impl_->DestroyFsr3();
    for (auto& [k, v] : impl_->imported_views) vkDestroyImageView(impl_->device, v, nullptr);
    impl_->imported_views.clear();
    for (Tex* t : {&impl_->taa_resolved, &impl_->taa_history[0], &impl_->taa_history[1],
                   &impl_->upscale_out, &impl_->final_out, &impl_->hudless_out, &impl_->fg_interp_out}) {
        impl_->FreeTex(*t);
    }
    for (VkPipeline p : {impl_->taa_pl, impl_->sharpen_pl, impl_->hud_pl})
        if (p) vkDestroyPipeline(impl_->device, p, nullptr);
    for (VkPipelineLayout l : {impl_->taa_layout, impl_->sharpen_layout, impl_->hud_layout})
        if (l) vkDestroyPipelineLayout(impl_->device, l, nullptr);
    for (VkDescriptorSetLayout d : {impl_->taa_dsl, impl_->sharpen_dsl, impl_->hud_dsl})
        if (d) vkDestroyDescriptorSetLayout(impl_->device, d, nullptr);
    impl_->taa_pl = impl_->sharpen_pl = impl_->hud_pl = VK_NULL_HANDLE;
    impl_->taa_layout = impl_->sharpen_layout = impl_->hud_layout = VK_NULL_HANDLE;
    impl_->taa_dsl = impl_->sharpen_dsl = impl_->hud_dsl = VK_NULL_HANDLE;
    impl_->device = VK_NULL_HANDLE;
}

TemporalUpscaler::Result TemporalUpscaler::Process(
    VkCommandBuffer cmd, uint64_t frame_id,
    ScalingFilter filter, UpscaleQuality quality, float sharpness, float frame_time_ms,
    bool run_fsr_fg, VkExtent2D output_extent,
    VkImageView final_game_view, VkExtent2D render_extent,
    const Gpu::SceneBundle& scene) {

    Result out{};
    if (!impl_ || !impl_->device || !scene.valid || !scene.hudless_image ||
        !scene.depth_image || !scene.motion_image || !impl_->hud_pl) {
        return out;
    }

    const uint32_t rw = scene.width;
    const uint32_t rh = scene.height;
    const uint32_t ow = std::max(1u, output_extent.width);
    const uint32_t oh = std::max(1u, output_extent.height);
    if (!rw || !rh || rw != render_extent.width || rh != render_extent.height) return out;

    const VkImageView scene_view = impl_->ImportedView(scene.hudless_image, scene.hudless_format);
    const VkImageView depth_view = impl_->ImportedView(scene.depth_image, VK_FORMAT_R32_SFLOAT);
    const VkImageView motion_view = impl_->ImportedView(scene.motion_image, VK_FORMAT_R16G16_SFLOAT);
    const VkImageView react_view = scene.reactive_image ? impl_->ImportedView(scene.reactive_image, VK_FORMAT_R8_UNORM) : VK_NULL_HANDLE;
    if (!scene_view || !depth_view || !motion_view) return out;

    const VkImageUsageFlags rw_usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    if (!impl_->EnsureTex(cmd, impl_->final_out, ow, oh, VK_FORMAT_R16G16B16A16_SFLOAT, rw_usage)) return out;
    if (!impl_->EnsureTex(cmd, impl_->hudless_out, ow, oh, VK_FORMAT_R16G16B16A16_SFLOAT, rw_usage)) return out;

    VkImageView upscaled_view = VK_NULL_HANDLE;
    const float fov_y = 2.0f * std::atan(1.0f / std::max(0.25f, scene.proj_m11));
    const float dt_ms = std::clamp(frame_time_ms, 1.0f, 100.0f);
    const float jx = -scene.jitter[0];
    const float jy = -scene.jitter[1];

    ScalingFilter active_filter = filter;
    const char* fallback_note = nullptr;
    if (active_filter == ScalingFilter::Xess && impl_->xess_disabled) {
        active_filter = ScalingFilter::Fsr3;
        fallback_note = impl_->xess_fail_reason ? impl_->xess_fail_reason : "XeSS unavailable -> FSR 3.1";
    }
    if (active_filter == ScalingFilter::Fsr4 && impl_->fsr4_disabled) {
        active_filter = ScalingFilter::Fsr3;
        fallback_note = impl_->fsr4_fail_reason ? impl_->fsr4_fail_reason : "FSR 4 unavailable -> FSR 3.1";
    }
    ScalingFilter executed_filter = active_filter;

    // 1. Intel XeSS-SR
    if (active_filter == ScalingFilter::Xess) {
        if (impl_->EnsureTex(cmd, impl_->upscale_out, ow, oh, VK_FORMAT_R16G16B16A16_SFLOAT, rw_usage) &&
            impl_->xess.EnsureInitialized(impl_->instance, impl_->physical, impl_->device, ow, oh, quality)) {
            XessUpscaler::DispatchParams xp{};
            xp.cmd = cmd;
            xp.color_img = scene.hudless_image, xp.color_view = scene_view, xp.color_fmt = scene.hudless_format;
            xp.depth_img = scene.depth_image, xp.depth_view = depth_view, xp.depth_fmt = VK_FORMAT_R32_SFLOAT;
            xp.motion_img = scene.motion_image, xp.motion_view = motion_view, xp.motion_fmt = VK_FORMAT_R16G16_SFLOAT;
            xp.reactive_img = scene.reactive_image, xp.reactive_view = react_view, xp.reactive_fmt = VK_FORMAT_R8_UNORM;
            xp.output_img = impl_->upscale_out.image, xp.output_view = impl_->upscale_out.view, xp.output_fmt = impl_->upscale_out.format;
            xp.render_w = rw, xp.render_h = rh;
            xp.output_w = ow, xp.output_h = oh;
            xp.jitter_x = jx, xp.jitter_y = jy;
            xp.reset_history = scene.reset_history;
            if (impl_->xess.Execute(xp)) {
                MemoryComputeBarrier(cmd);
                upscaled_view = impl_->upscale_out.view;
                if (sharpness > 0.001f && impl_->sharpen_pl &&
                    impl_->EnsureTex(cmd, impl_->taa_resolved, ow, oh, VK_FORMAT_R16G16B16A16_SFLOAT, rw_usage)) {
                    const float amount = sharpness * 1.5f;
                    const VkDescriptorImageInfo s_di[2]{
                        {VK_NULL_HANDLE, impl_->upscale_out.view, VK_IMAGE_LAYOUT_GENERAL},
                        {VK_NULL_HANDLE, impl_->taa_resolved.view, VK_IMAGE_LAYOUT_GENERAL},
                    };
                    const VkWriteDescriptorSet s_w[2]{
                        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &s_di[0]},
                        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &s_di[1]},
                    };
                    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->sharpen_pl);
                    impl_->push_desc(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->sharpen_layout, 0, 2, s_w);
                    vkCmdPushConstants(cmd, impl_->sharpen_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(amount), &amount);
                    vkCmdDispatch(cmd, (ow + 7) / 8, (oh + 7) / 8, 1);
                    MemoryComputeBarrier(cmd);
                    upscaled_view = impl_->taa_resolved.view;
                }
            } else {
                impl_->xess_disabled = true;
                impl_->xess_fail_reason = "XeSS execute failed -> FSR 3.1";
                fallback_note = impl_->xess_fail_reason;
                active_filter = ScalingFilter::Fsr3;
            }
        } else {
            impl_->xess_disabled = true;
            impl_->xess_fail_reason = "XeSS init failed -> FSR 3.1";
            fallback_note = impl_->xess_fail_reason;
            active_filter = ScalingFilter::Fsr3;
        }
    }

    // 2. AMD FSR 4 INT8
    if (!upscaled_view && active_filter == ScalingFilter::Fsr4) {
        if (impl_->EnsureTex(cmd, impl_->upscale_out, ow, oh, VK_FORMAT_R16G16B16A16_SFLOAT, rw_usage) &&
            impl_->EnsureFsr4(rw, rh, ow, oh, quality) &&
            ffxFsr4VkBeginFrame(&impl_->fsr4_iface, frame_id) == VK_SUCCESS) {
            auto reg_img = [&](VkImage img, VkImageView view, bool is_out) {
                const FfxFsr4VkExternalImageState st{
                    .structSize = sizeof(FfxFsr4VkExternalImageState),
                    .image = img,
                    .view = view,
                    .layout = VK_IMAGE_LAYOUT_GENERAL,
                    .stageMask = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                    .accessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
                    .restoreLayout = VK_IMAGE_LAYOUT_GENERAL,
                    .restoreStageMask = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                    .restoreAccessMask = VkAccessFlags(is_out ? (VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT) : VK_ACCESS_SHADER_READ_BIT),
                };
                ffxFsr4VkSetExternalImageState(&impl_->fsr4_iface, &st);
            };
            reg_img(scene.hudless_image, scene_view, false);
            reg_img(scene.depth_image, depth_view, false);
            reg_img(scene.motion_image, motion_view, false);
            if (react_view) reg_img(scene.reactive_image, react_view, false);
            reg_img(impl_->upscale_out.image, impl_->upscale_out.view, true);

            auto make_res = [](VkImageView v, uint32_t w, uint32_t h, VkFormat f, bool out_uav) {
                FfxApiResource r{};
                r.resource = reinterpret_cast<void*>(v);
                r.state = out_uav ? FFX_API_RESOURCE_STATE_UNORDERED_ACCESS : FFX_API_RESOURCE_STATE_COMPUTE_READ;
                r.description.type = FFX_API_RESOURCE_TYPE_TEXTURE2D;
                r.description.format = ToFfxSurfaceFormat(f);
                r.description.width = w;
                r.description.height = h;
                r.description.depth = 1;
                r.description.mipCount = 1;
                return r;
            };

            ffxDispatchDescUpscale dd{};
            dd.header.type = FFX_API_DISPATCH_DESC_TYPE_UPSCALE;
            dd.commandList = cmd;
            dd.color = make_res(scene_view, rw, rh, scene.hudless_format, false);
            dd.depth = make_res(depth_view, rw, rh, VK_FORMAT_R32_SFLOAT, false);
            dd.motionVectors = make_res(motion_view, rw, rh, VK_FORMAT_R16G16_SFLOAT, false);
            if (react_view) dd.reactive = make_res(react_view, rw, rh, VK_FORMAT_R8_UNORM, false);
            dd.output = make_res(impl_->upscale_out.view, ow, oh, impl_->upscale_out.format, true);
            dd.jitterOffset = {jx, jy};
            dd.motionVectorScale = {1.0f, 1.0f};
            dd.renderSize = {rw, rh};
            dd.upscaleSize = {ow, oh};
            dd.enableSharpening = sharpness > 0.001f;
            dd.enableAutoExposure = true;
            dd.sharpness = sharpness;
            dd.frameTimeDelta = dt_ms;
            dd.preExposure = 1.0f;
            dd.reset = scene.reset_history;
            dd.cameraNear = 0.1f;
            dd.cameraFar = 1000.0f;
            dd.cameraFovAngleVertical = fov_y;
            dd.viewSpaceToMetersFactor = 1.0f;

            if (ffxFsr4V07Dispatch(&impl_->fsr4_ctx, &dd.header) == FFX_API_RETURN_OK) {
                MemoryComputeBarrier(cmd);
                upscaled_view = impl_->upscale_out.view;
                executed_filter = ScalingFilter::Fsr4;
            } else {
                impl_->fsr4_disabled = true;
                impl_->fsr4_fail_reason = "FSR4 dispatch failed -> FSR 3.1";
                fallback_note = impl_->fsr4_fail_reason;
                active_filter = ScalingFilter::Fsr3;
            }
        } else {
            fallback_note = impl_->fsr4_fail_reason ? impl_->fsr4_fail_reason : "FSR4 init failed -> FSR 3.1";
            active_filter = ScalingFilter::Fsr3;
        }
    }

    // 3. AMD FSR 3.1.4 (portable native Vulkan)
    if (!upscaled_view && (active_filter == ScalingFilter::Fsr3 ||
                           (active_filter == ScalingFilter::Taa && (ow != rw || oh != rh)))) {
        if (impl_->EnsureTex(cmd, impl_->upscale_out, ow, oh, VK_FORMAT_R16G16B16A16_SFLOAT, rw_usage) &&
            impl_->EnsureFsr3(rw, rh, ow, oh)) {
            auto port_img = [](VkImage img, VkImageView view, VkFormat fmt, uint32_t w, uint32_t h, bool is_out) {
                return FfxVkPortableImage{
                    .structSize = sizeof(FfxVkPortableImage),
                    .image = img,
                    .format = fmt,
                    .extent = {w, h},
                    .mipCount = 1,
                    .arrayLayers = 1,
                    .usage = VkImageUsageFlags(is_out ? (VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT)
                                                      : (VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT)),
                    .aspect = VK_IMAGE_ASPECT_COLOR_BIT,
                    .state = is_out ? FFX_VK_PORTABLE_RESOURCE_STATE_UNORDERED_ACCESS : FFX_VK_PORTABLE_RESOURCE_STATE_COMPUTE_READ,
                    .view = view,
                };
            };
            FfxVkPortableUpscaleDispatchInfo di{
                .structSize = sizeof(FfxVkPortableUpscaleDispatchInfo),
                .commandBuffer = cmd,
                .color = port_img(scene.hudless_image, scene_view, scene.hudless_format, rw, rh, false),
                .depth = port_img(scene.depth_image, depth_view, VK_FORMAT_R32_SFLOAT, rw, rh, false),
                .motionVectors = port_img(scene.motion_image, motion_view, VK_FORMAT_R16G16_SFLOAT, rw, rh, false),
                .reactiveMask = react_view ? port_img(scene.reactive_image, react_view, VK_FORMAT_R8_UNORM, rw, rh, false) : FfxVkPortableImage{.structSize = sizeof(FfxVkPortableImage)},
                .output = port_img(impl_->upscale_out.image, impl_->upscale_out.view, impl_->upscale_out.format, ow, oh, true),
                .jitterOffset = {jx, jy},
                .motionVectorScale = {1.0f, 1.0f},
                .renderSize = {rw, rh},
                .outputSize = {ow, oh},
                .frameTimeMilliseconds = dt_ms,
                .preExposure = 1.0f,
                .cameraNear = 0.1f,
                .cameraFar = 1000.0f,
                .cameraVerticalFovRadians = fov_y,
                .viewSpaceToMeters = 1.0f,
                .sharpness = sharpness,
                .enableSharpening = sharpness > 0.001f ? VK_TRUE : VK_FALSE,
                .reset = scene.reset_history ? VK_TRUE : VK_FALSE,
                .frameId = frame_id,
            };
            if (ffxVkPortableUpscaleContextRecordDispatch(impl_->fsr3_ctx, &di) == FFX_VK_PORTABLE_OK) {
                MemoryComputeBarrier(cmd);
                upscaled_view = impl_->upscale_out.view;
                executed_filter = ScalingFilter::Fsr3;
            }
        }
    }

    // 4. Built-in Native-Resolution TAA (+ RCAS sharpening)
    if (!upscaled_view && active_filter == ScalingFilter::Taa && impl_->taa_pl) {
        const uint32_t cur = impl_->taa_hist_idx & 1u;
        const uint32_t prev = cur ^ 1u;
        if (impl_->EnsureTex(cmd, impl_->taa_resolved, rw, rh, VK_FORMAT_R16G16B16A16_SFLOAT, rw_usage) &&
            impl_->EnsureTex(cmd, impl_->taa_history[0], rw, rh, VK_FORMAT_R32G32B32A32_SFLOAT, rw_usage) &&
            impl_->EnsureTex(cmd, impl_->taa_history[1], rw, rh, VK_FORMAT_R32G32B32A32_SFLOAT, rw_usage)) {
            TaaPush tp{};
            tp.jitter[0] = scene.jitter[0], tp.jitter[1] = scene.jitter[1];
            tp.reset_history = scene.reset_history ? 1u : 0u;
            tp.pad = (1u << 24) | (1u << 25);  // view-projection depth + 8-bit LDR GoW3 tuning
            tp.proj[0] = scene.depth_range[0], tp.proj[1] = scene.depth_range[1];
            tp.prev_proj[0] = scene.depth_range[0], tp.prev_proj[1] = scene.depth_range[1];
            std::memcpy(tp.previous_z, scene.viewport.data(), sizeof(tp.previous_z));
            std::memcpy(tp.reproject, scene.reproject.data(), sizeof(tp.reproject));

            const VkDescriptorImageInfo t_di[7]{
                {impl_->sampler, scene_view, VK_IMAGE_LAYOUT_GENERAL},
                {impl_->sampler, depth_view, VK_IMAGE_LAYOUT_GENERAL},
                {impl_->sampler, motion_view, VK_IMAGE_LAYOUT_GENERAL},
                {impl_->sampler, impl_->taa_history[prev].view, VK_IMAGE_LAYOUT_GENERAL},
                {VK_NULL_HANDLE, impl_->taa_resolved.view, VK_IMAGE_LAYOUT_GENERAL},
                {VK_NULL_HANDLE, impl_->taa_history[cur].view, VK_IMAGE_LAYOUT_GENERAL},
                {VK_NULL_HANDLE, impl_->hudless_out.view, VK_IMAGE_LAYOUT_GENERAL},
            };
            VkWriteDescriptorSet t_w[7]{};
            for (uint32_t i = 0; i < 7; ++i) {
                t_w[i] = {
                    .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                    .dstBinding = i,
                    .descriptorCount = 1,
                    .descriptorType = i < 4 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                    .pImageInfo = &t_di[i],
                };
            }
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->taa_pl);
            impl_->push_desc(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->taa_layout, 0, 7, t_w);
            vkCmdPushConstants(cmd, impl_->taa_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(tp), &tp);
            vkCmdDispatch(cmd, (rw + 7) / 8, (rh + 7) / 8, 1);
            MemoryComputeBarrier(cmd);
            impl_->taa_hist_idx ^= 1u;
            upscaled_view = impl_->taa_resolved.view;
            executed_filter = ScalingFilter::Taa;

            if (sharpness > 0.001f && impl_->sharpen_pl &&
                impl_->EnsureTex(cmd, impl_->upscale_out, ow, oh, VK_FORMAT_R16G16B16A16_SFLOAT, rw_usage)) {
                const float amount = sharpness * 1.5f;
                const VkDescriptorImageInfo s_di[2]{
                    {VK_NULL_HANDLE, impl_->taa_resolved.view, VK_IMAGE_LAYOUT_GENERAL},
                    {VK_NULL_HANDLE, impl_->upscale_out.view, VK_IMAGE_LAYOUT_GENERAL},
                };
                const VkWriteDescriptorSet s_w[2]{
                    {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &s_di[0]},
                    {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &s_di[1]},
                };
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->sharpen_pl);
                impl_->push_desc(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->sharpen_layout, 0, 2, s_w);
                vkCmdPushConstants(cmd, impl_->sharpen_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(amount), &amount);
                vkCmdDispatch(cmd, (rw + 7) / 8, (rh + 7) / 8, 1);
                MemoryComputeBarrier(cmd);
                upscaled_view = impl_->upscale_out.view;
            }
        }
    }

    // Fall back to HUDless scene texture if FG is requested with non-temporal scaler (e.g. Bilinear/FSR1)
    const VkImageView compose_src = upscaled_view ? upscaled_view : scene_view;
    {
        const HudComposePush hp{0.025f, 1u};
        const VkDescriptorImageInfo h_di[5]{
            {impl_->sampler, final_game_view, VK_IMAGE_LAYOUT_GENERAL},
            {impl_->sampler, scene_view, VK_IMAGE_LAYOUT_GENERAL},
            {impl_->sampler, compose_src, VK_IMAGE_LAYOUT_GENERAL},
            {VK_NULL_HANDLE, impl_->final_out.view, VK_IMAGE_LAYOUT_GENERAL},
            {VK_NULL_HANDLE, impl_->hudless_out.view, VK_IMAGE_LAYOUT_GENERAL},
        };
        VkWriteDescriptorSet h_w[5]{};
        for (uint32_t i = 0; i < 5; ++i) {
            h_w[i] = {
                .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                .dstBinding = i,
                .descriptorCount = 1,
                .descriptorType = i < 3 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                .pImageInfo = &h_di[i],
            };
        }
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->hud_pl);
        impl_->push_desc(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->hud_layout, 0, 5, h_w);
        vkCmdPushConstants(cmd, impl_->hud_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(hp), &hp);
        vkCmdDispatch(cmd, (ow + 7) / 8, (oh + 7) / 8, 1);
        MemoryComputeBarrier(cmd);
    }

    out.final_image = impl_->final_out.image;
    out.final_view = impl_->final_out.view;
    out.hudless_image = impl_->hudless_out.image;
    out.hudless_view = impl_->hudless_out.view;
    out.output_extent = {ow, oh};
    out.render_w = rw;
    out.render_h = rh;
    out.actual_filter = upscaled_view ? executed_filter : filter;
    out.fallback_note = fallback_note;
    out.upscaled = upscaled_view != VK_NULL_HANDLE;
    out.has_hudless = true;

    // 5. Optional native Vulkan FSR 3.1.6 Frame Generation
    if (run_fsr_fg && impl_->EnsureTex(cmd, impl_->fg_interp_out, ow, oh, VK_FORMAT_R16G16B16A16_SFLOAT, rw_usage) &&
        impl_->EnsureFsrFg(rw, rh, ow, oh)) {
        const VkImage fg_mv_img = scene.fg_motion_image ? scene.fg_motion_image : scene.motion_image;
        const FfxVkFsr3_3_1_6FrameGenerationImage fg_color{impl_->hudless_out.image, VK_FORMAT_R16G16B16A16_SFLOAT, ow, oh,
                                                          VK_IMAGE_LAYOUT_GENERAL, rw_usage};
        const FfxVkFsr3_3_1_6FrameGenerationImage fg_depth{scene.depth_image, VK_FORMAT_R32_SFLOAT, rw, rh,
                                                          VK_IMAGE_LAYOUT_GENERAL, rw_usage};
        const FfxVkFsr3_3_1_6FrameGenerationImage fg_mv{fg_mv_img, VK_FORMAT_R16G16_SFLOAT, rw, rh,
                                                       VK_IMAGE_LAYOUT_GENERAL, rw_usage};
        const FfxVkFsr3_3_1_6FrameGenerationImage fg_out{impl_->fg_interp_out.image, VK_FORMAT_R16G16B16A16_SFLOAT, ow, oh,
                                                        VK_IMAGE_LAYOUT_GENERAL, rw_usage};

        const FfxVkFsr3_3_1_6FrameGenerationPrepareInfo prep{
            .commandBuffer = cmd,
            .color = fg_color,
            .depth = fg_depth,
            .motionVectors = fg_mv,
            .renderWidth = rw,
            .renderHeight = rh,
            .jitterOffsetX = jx,
            .jitterOffsetY = jy,
            .motionVectorScaleX = 1.0f,
            .motionVectorScaleY = 1.0f,
            .frameTimeMilliseconds = dt_ms,
            .minLuminance = 0.0f,
            .maxLuminance = 1.0f,
            .transferFunction = FFX_VK_FSR3_3_1_6_FRAMEGEN_TRANSFER_SRGB,
            .cameraNear = 0.1f,
            .cameraFar = 1000.0f,
            .viewSpaceToMeters = 1.0f,
            .cameraVerticalFovRadians = fov_y,
            .cameraPosition = {0.0f, 0.0f, 0.0f},
            .cameraUp = {0.0f, 1.0f, 0.0f},
            .cameraRight = {1.0f, 0.0f, 0.0f},
            .cameraForward = {0.0f, 0.0f, 1.0f},
            .frameId = frame_id,
            .reset = (scene.reset_history || impl_->fg_first_frame) ? VK_TRUE : VK_FALSE,
        };
        const FfxVkFsr3_3_1_6FrameGenerationDispatchInfo disp{
            .commandBuffer = cmd,
            .color = fg_color,
            .output = fg_out,
            .displayWidth = ow,
            .displayHeight = oh,
            .frameTimeMilliseconds = dt_ms,
            .cameraNear = 0.1f,
            .cameraFar = 1000.0f,
            .viewSpaceToMeters = 1.0f,
            .cameraVerticalFovRadians = fov_y,
            .minLuminance = 0.0f,
            .maxLuminance = 1.0f,
            .transferFunction = FFX_VK_FSR3_3_1_6_FRAMEGEN_TRANSFER_SRGB,
            .frameId = frame_id,
            .reset = (scene.reset_history || impl_->fg_first_frame) ? VK_TRUE : VK_FALSE,
        };
        if (ffxVkFsr3_3_1_6FrameGenerationContextRecordPrepare(impl_->fsr_fg_ctx, &prep) == FFX_VK_FSR3_3_1_6_FRAMEGEN_OK &&
            ffxVkFsr3_3_1_6FrameGenerationContextRecordDispatch(impl_->fsr_fg_ctx, &disp) == FFX_VK_FSR3_3_1_6_FRAMEGEN_OK) {
            MemoryComputeBarrier(cmd);
            // Reuse hud_compose with copy_hudless=0 to overlay crisp HUD onto fg_interp in out.fg_interp_view.
            // Store composed interpolated result into upscale_out so fg_interp remains distinct if needed.
            if (!impl_->fg_first_frame &&
                impl_->EnsureTex(cmd, impl_->upscale_out, ow, oh, VK_FORMAT_R16G16B16A16_SFLOAT, rw_usage)) {
                const HudComposePush hp_fg{0.025f, 0u};
                const VkDescriptorImageInfo h_di[5]{
                    {impl_->sampler, final_game_view, VK_IMAGE_LAYOUT_GENERAL},
                    {impl_->sampler, scene_view, VK_IMAGE_LAYOUT_GENERAL},
                    {impl_->sampler, impl_->fg_interp_out.view, VK_IMAGE_LAYOUT_GENERAL},
                    {VK_NULL_HANDLE, impl_->upscale_out.view, VK_IMAGE_LAYOUT_GENERAL},
                    {VK_NULL_HANDLE, impl_->hudless_out.view, VK_IMAGE_LAYOUT_GENERAL},
                };
                VkWriteDescriptorSet h_w[5]{};
                for (uint32_t i = 0; i < 5; ++i) {
                    h_w[i] = {
                        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                        .dstBinding = i,
                        .descriptorCount = 1,
                        .descriptorType = i < 3 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                        .pImageInfo = &h_di[i],
                    };
                }
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->hud_pl);
                impl_->push_desc(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->hud_layout, 0, 5, h_w);
                vkCmdPushConstants(cmd, impl_->hud_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(hp_fg), &hp_fg);
                vkCmdDispatch(cmd, (ow + 7) / 8, (oh + 7) / 8, 1);
                MemoryComputeBarrier(cmd);
                out.fg_interp_image = impl_->upscale_out.image;
                out.fg_interp_view = impl_->upscale_out.view;
                out.has_fg_interp = true;
            }
            impl_->fg_first_frame = false;
        }
    }

    return out;
}

} // namespace Gow3::Presenter
