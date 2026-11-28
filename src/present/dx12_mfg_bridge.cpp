// SPDX-License-Identifier: GPL-2.0-or-later
#include "present/dx12_mfg_bridge.h"
#include "gpu/device.h"
#include "main/host.h"
#include <SDL3/SDL.h>
#include <algorithm>
#include <array>
#include <cstring>
#include <format>

#ifdef _WIN32
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <vulkan/vulkan_win32.h>
#include "externals/xess/inc/xess_fg/xefg_swapchain_d3d12.h"
#include "externals/xess/inc/xell/xell_d3d12.h"
#endif

namespace Gow3::Presenter {

#ifdef _WIN32
namespace {

template <typename T>
void SafeRelease(T*& p) {
    if (p) {
        p->Release();
        p = nullptr;
    }
}

uint32_t FindMemoryType(VkPhysicalDevice pd, uint32_t bits, VkMemoryPropertyFlags flags) {
    VkPhysicalDeviceMemoryProperties mp{};
    vkGetPhysicalDeviceMemoryProperties(pd, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
        if ((bits >> i & 1) && (mp.memoryTypes[i].propertyFlags & flags) == flags) return i;
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
        if ((bits >> i & 1) && (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) return i;
    return ~0u;
}

struct SharedImage {
    ID3D12Resource* d3d = nullptr;
    HANDLE nt_handle = nullptr;
    VkImage vk_image = VK_NULL_HANDLE;
    VkDeviceMemory vk_mem = VK_NULL_HANDLE;
    VkImageView vk_view = VK_NULL_HANDLE;
    VkFormat vk_fmt = VK_FORMAT_UNDEFINED;
    DXGI_FORMAT dxgi_fmt = DXGI_FORMAT_UNKNOWN;
    uint32_t width = 0, height = 0;
    bool initialized = false;
};

void DestroySharedImage(VkDevice vk_dev, SharedImage& s) {
    if (vk_dev) {
        if (s.vk_view) vkDestroyImageView(vk_dev, s.vk_view, nullptr);
        if (s.vk_image) vkDestroyImage(vk_dev, s.vk_image, nullptr);
        if (s.vk_mem) vkFreeMemory(vk_dev, s.vk_mem, nullptr);
    }
    if (s.nt_handle) CloseHandle(s.nt_handle);
    SafeRelease(s.d3d);
    s = {};
}

bool CreateSharedImage(ID3D12Device* d3d_dev, VkPhysicalDevice vk_pd, VkDevice vk_dev,
                       uint32_t w, uint32_t h, DXGI_FORMAT dxgi_fmt, VkFormat vk_fmt,
                       D3D12_RESOURCE_FLAGS d3d_flags, VkImageUsageFlags vk_usage, SharedImage& out) {
    if (out.vk_image && out.width == w && out.height == h && out.vk_fmt == vk_fmt) return true;
    DestroySharedImage(vk_dev, out);

    const D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT, D3D12_CPU_PAGE_PROPERTY_UNKNOWN, D3D12_MEMORY_POOL_UNKNOWN, 1, 1};
    const D3D12_RESOURCE_DESC rd{
        D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, w, h, 1, 1, dxgi_fmt, {1, 0}, D3D12_TEXTURE_LAYOUT_UNKNOWN, d3d_flags,
    };
    if (FAILED(d3d_dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_SHARED, &rd, D3D12_RESOURCE_STATE_COMMON,
                                                nullptr, IID_PPV_ARGS(&out.d3d)))) {
        return false;
    }
    if (FAILED(d3d_dev->CreateSharedHandle(out.d3d, nullptr, GENERIC_ALL, nullptr, &out.nt_handle))) {
        DestroySharedImage(vk_dev, out);
        return false;
    }

    const VkExternalMemoryImageCreateInfo ext_info{
        .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
        .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_RESOURCE_BIT,
    };
    const VkImageCreateInfo ici{
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .pNext = &ext_info,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = vk_fmt,
        .extent = {w, h, 1},
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = vk_usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    if (vkCreateImage(vk_dev, &ici, nullptr, &out.vk_image) != VK_SUCCESS) {
        DestroySharedImage(vk_dev, out);
        return false;
    }

    VkMemoryRequirements mr{};
    vkGetImageMemoryRequirements(vk_dev, out.vk_image, &mr);
    const uint32_t mem_idx = FindMemoryType(vk_pd, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (mem_idx == ~0u) {
        DestroySharedImage(vk_dev, out);
        return false;
    }

    const VkMemoryDedicatedAllocateInfo ded_info{
        .sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
        .image = out.vk_image,
    };
    const VkImportMemoryWin32HandleInfoKHR import_info{
        .sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_WIN32_HANDLE_INFO_KHR,
        .pNext = &ded_info,
        .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_RESOURCE_BIT,
        .handle = out.nt_handle,
    };
    const VkMemoryAllocateInfo mai{
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .pNext = &import_info,
        .allocationSize = mr.size,
        .memoryTypeIndex = mem_idx,
    };
    if (vkAllocateMemory(vk_dev, &mai, nullptr, &out.vk_mem) != VK_SUCCESS ||
        vkBindImageMemory(vk_dev, out.vk_image, out.vk_mem, 0) != VK_SUCCESS) {
        DestroySharedImage(vk_dev, out);
        return false;
    }

    const VkImageViewCreateInfo vci{
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = out.vk_image,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = vk_fmt,
        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
    };
    if (vkCreateImageView(vk_dev, &vci, nullptr, &out.vk_view) != VK_SUCCESS) {
        DestroySharedImage(vk_dev, out);
        return false;
    }

    out.vk_fmt = vk_fmt;
    out.dxgi_fmt = dxgi_fmt;
    out.width = w;
    out.height = h;
    out.initialized = false;
    return true;
}

void ImageBarrier(VkCommandBuffer cmd, VkImage img, VkImageLayout old_l, VkImageLayout new_l,
                  VkPipelineStageFlags2 src_s, VkAccessFlags2 src_a,
                  VkPipelineStageFlags2 dst_s, VkAccessFlags2 dst_a) {
    if (!img) return;
    const VkImageMemoryBarrier2 b{
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
        .srcStageMask = src_s,
        .srcAccessMask = src_a,
        .dstStageMask = dst_s,
        .dstAccessMask = dst_a,
        .oldLayout = old_l,
        .newLayout = new_l,
        .image = img,
        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
    };
    const VkDependencyInfo dep{.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &b};
    vkCmdPipelineBarrier2(cmd, &dep);
}

} // namespace

struct Dx12MfgBridge::Impl {
    SDL_Window* window = nullptr;
    HWND hwnd = nullptr;
    VkPhysicalDevice vk_pd = VK_NULL_HANDLE;
    VkDevice vk_dev = VK_NULL_HANDLE;

    IDXGIFactory4* factory = nullptr;
    ID3D12Device* d3d_dev = nullptr;
    ID3D12CommandQueue* d3d_queue = nullptr;
    ID3D12CommandAllocator* cmd_alloc[3]{};
    ID3D12GraphicsCommandList* cmd_list = nullptr;
    IDXGISwapChain3* swapchain = nullptr;
    ID3D12Resource* sc_backbuffers[3]{};

    // Synchronisation
    ID3D12Fence* shared_fence = nullptr;
    HANDLE fence_handle = nullptr;
    VkSemaphore vk_timeline_sem = VK_NULL_HANDLE;
    uint64_t fence_val = 0;
    uint64_t d3d_done_val[3]{};

    // Interop shared textures
    std::array<SharedImage, 3> backbuffers{};
    std::array<SharedImage, 3> hudless{};
    std::array<SharedImage, 3> depth{};
    std::array<SharedImage, 3> motion{};
    uint32_t slot = 0;
    uint32_t render_w = 0, render_h = 0;
    bool vsync_on = true;
    bool allow_tearing = false;

    // XeSS-FG & XeLL DLLs + APIs
    HMODULE xefg_dll = nullptr;
    HMODULE xell_dll = nullptr;
    xefg_swapchain_handle_t xefg_ctx = nullptr;
    xell_context_handle_t xell_ctx = nullptr;

    decltype(&xefgSwapChainD3D12CreateContext) fn_fg_create = nullptr;
    decltype(&xefgSwapChainD3D12GetProperties) fn_fg_props = nullptr;
    decltype(&xefgSwapChainD3D12InitFromSwapChainDesc) fn_fg_init_desc = nullptr;
    decltype(&xefgSwapChainD3D12GetSwapChainPtr) fn_fg_get_sc = nullptr;
    decltype(&xefgSwapChainD3D12TagFrameResource) fn_fg_tag_res = nullptr;
    decltype(&xefgSwapChainD3D12GetInitializationParameters) fn_fg_get_init = nullptr;
    decltype(&xefgSwapChainTagFrameConstants) fn_fg_tag_const = nullptr;
    decltype(&xefgSwapChainSetEnabled) fn_fg_set_enabled = nullptr;
    decltype(&xefgSwapChainSetPresentId) fn_fg_set_pid = nullptr;
    decltype(&xefgSwapChainSetNumInterpolatedFrames) fn_fg_set_num_interp = nullptr;
    decltype(&xefgSwapChainSetUiCompositionState) fn_fg_set_ui_state = nullptr;
    decltype(&xefgSwapChainSetLatencyReduction) fn_fg_set_xell = nullptr;
    decltype(&xefgSwapChainSetLoggingCallback) fn_fg_set_log = nullptr;
    decltype(&xefgSwapChainGetLastPresentStatus) fn_fg_last_status = nullptr;
    decltype(&xefgSwapChainDestroy) fn_fg_destroy = nullptr;
    uint32_t log_status_count = 0;
    int last_logged_fg_result = -999999;

    decltype(&xellD3D12CreateContext) fn_xell_create = nullptr;
    decltype(&xellDestroyContext) fn_xell_destroy = nullptr;
    decltype(&xellSetSleepMode) fn_xell_sleep_mode = nullptr;
    decltype(&xellSleep) fn_xell_sleep = nullptr;
    decltype(&xellAddMarkerData) fn_xell_marker = nullptr;
    decltype(&xellGetFramesReports) fn_xell_reports = nullptr;

    mutable std::mutex telemetry_mutex;
    std::mutex xell_marker_mutex;
    Dx12MfgBridge::Telemetry telemetry{};

    bool LoadApis(bool enable_xell) {
        xefg_dll = LoadLibraryExW(L"libxess_fg.dll", nullptr, LOAD_LIBRARY_SEARCH_APPLICATION_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (!xefg_dll) xefg_dll = LoadLibraryW(L"libxess_fg.dll");
        if (!xefg_dll) {
            Log("XeSS-FG: libxess_fg.dll not found; using Vulkan presentation");
            return false;
        }
        fn_fg_create = reinterpret_cast<decltype(fn_fg_create)>(GetProcAddress(xefg_dll, "xefgSwapChainD3D12CreateContext"));
        fn_fg_props = reinterpret_cast<decltype(fn_fg_props)>(GetProcAddress(xefg_dll, "xefgSwapChainD3D12GetProperties"));
        fn_fg_init_desc = reinterpret_cast<decltype(fn_fg_init_desc)>(GetProcAddress(xefg_dll, "xefgSwapChainD3D12InitFromSwapChainDesc"));
        fn_fg_get_sc = reinterpret_cast<decltype(fn_fg_get_sc)>(GetProcAddress(xefg_dll, "xefgSwapChainD3D12GetSwapChainPtr"));
        fn_fg_tag_res = reinterpret_cast<decltype(fn_fg_tag_res)>(GetProcAddress(xefg_dll, "xefgSwapChainD3D12TagFrameResource"));
        fn_fg_get_init = reinterpret_cast<decltype(fn_fg_get_init)>(GetProcAddress(xefg_dll, "xefgSwapChainD3D12GetInitializationParameters"));
        fn_fg_tag_const = reinterpret_cast<decltype(fn_fg_tag_const)>(GetProcAddress(xefg_dll, "xefgSwapChainTagFrameConstants"));
        fn_fg_set_enabled = reinterpret_cast<decltype(fn_fg_set_enabled)>(GetProcAddress(xefg_dll, "xefgSwapChainSetEnabled"));
        fn_fg_set_pid = reinterpret_cast<decltype(fn_fg_set_pid)>(GetProcAddress(xefg_dll, "xefgSwapChainSetPresentId"));
        fn_fg_set_num_interp = reinterpret_cast<decltype(fn_fg_set_num_interp)>(GetProcAddress(xefg_dll, "xefgSwapChainSetNumInterpolatedFrames"));
        fn_fg_set_ui_state = reinterpret_cast<decltype(fn_fg_set_ui_state)>(GetProcAddress(xefg_dll, "xefgSwapChainSetUiCompositionState"));
        fn_fg_set_xell = reinterpret_cast<decltype(fn_fg_set_xell)>(GetProcAddress(xefg_dll, "xefgSwapChainSetLatencyReduction"));
        fn_fg_set_log = reinterpret_cast<decltype(fn_fg_set_log)>(GetProcAddress(xefg_dll, "xefgSwapChainSetLoggingCallback"));
        fn_fg_last_status = reinterpret_cast<decltype(fn_fg_last_status)>(GetProcAddress(xefg_dll, "xefgSwapChainGetLastPresentStatus"));
        fn_fg_destroy = reinterpret_cast<decltype(fn_fg_destroy)>(GetProcAddress(xefg_dll, "xefgSwapChainDestroy"));

        if (!fn_fg_create || !fn_fg_init_desc || !fn_fg_get_sc || !fn_fg_tag_res ||
            !fn_fg_tag_const || !fn_fg_set_enabled || !fn_fg_set_pid || !fn_fg_destroy) {
            Log("XeSS-FG: libxess_fg.dll missing required exports");
            return false;
        }

        // XeLL is required by XeSS-FG on all GPUs (SDK docs). Load it whenever XeSS-FG initializes.
        (void)enable_xell;
        xell_dll = LoadLibraryExW(L"libxell.dll", nullptr, LOAD_LIBRARY_SEARCH_APPLICATION_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (!xell_dll) xell_dll = LoadLibraryW(L"libxell.dll");
        if (xell_dll) {
            fn_xell_create = reinterpret_cast<decltype(fn_xell_create)>(GetProcAddress(xell_dll, "xellD3D12CreateContext"));
            fn_xell_destroy = reinterpret_cast<decltype(fn_xell_destroy)>(GetProcAddress(xell_dll, "xellDestroyContext"));
            fn_xell_sleep_mode = reinterpret_cast<decltype(fn_xell_sleep_mode)>(GetProcAddress(xell_dll, "xellSetSleepMode"));
            fn_xell_sleep = reinterpret_cast<decltype(fn_xell_sleep)>(GetProcAddress(xell_dll, "xellSleep"));
            fn_xell_marker = reinterpret_cast<decltype(fn_xell_marker)>(GetProcAddress(xell_dll, "xellAddMarkerData"));
            fn_xell_reports = reinterpret_cast<decltype(fn_xell_reports)>(GetProcAddress(xell_dll, "xellGetFramesReports"));
        }
        return true;
    }

    void WaitD3dIdle() {
        if (!d3d_queue || !shared_fence) return;
        const uint64_t val = ++fence_val;
        if (SUCCEEDED(d3d_queue->Signal(shared_fence, val)) && shared_fence->GetCompletedValue() < val) {
            HANDLE ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);
            if (ev) {
                shared_fence->SetEventOnCompletion(val, ev);
                WaitForSingleObject(ev, 5000);
                CloseHandle(ev);
            }
        }
    }

    void ReleaseBackbuffers() {
        for (auto*& bb : sc_backbuffers) SafeRelease(bb);
    }

    bool RefreshSwapchainBackbuffers() {
        ReleaseBackbuffers();
        for (uint32_t i = 0; i < 3; ++i) {
            if (FAILED(swapchain->GetBuffer(i, IID_PPV_ARGS(&sc_backbuffers[i])))) return false;
        }
        return true;
    }
};
#else
struct Dx12MfgBridge::Impl {};
#endif

Dx12MfgBridge::~Dx12MfgBridge() {
    Shutdown();
    delete impl_;
    impl_ = nullptr;
}

bool Dx12MfgBridge::Initialize(SDL_Window* window, VkInstance vk_instance, VkPhysicalDevice vk_physical,
                               VkDevice vk_device, VkQueue, uint32_t, const Config& config) {
#ifdef _WIN32
    Shutdown();
    if (!IsXessMfg(config.frame_generation) || !Vulkan::Get().win32_interop_ready) return false;
    if (!impl_) impl_ = new Impl();
    impl_->window = window;
    impl_->vk_pd = vk_physical;
    impl_->vk_dev = vk_device;
    impl_->vsync_on = config.vsync != VSync::Off;

    impl_->hwnd = static_cast<HWND>(SDL_GetPointerProperty(SDL_GetWindowProperties(window), SDL_PROP_WINDOW_WIN32_HWND_POINTER, nullptr));
    if (!impl_->hwnd || !impl_->LoadApis(config.intel_xell)) {
        Shutdown();
        return false;
    }

    if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&impl_->factory)))) {
        Shutdown();
        return false;
    }

    // Match the exact DXGI adapter to Vulkan device LUID (or vendor ID).
    IDXGIAdapter1* matched = nullptr;
    const auto& vk = Vulkan::Get();
    for (UINT i = 0; ; ++i) {
        IDXGIAdapter1* cand = nullptr;
        if (impl_->factory->EnumAdapters1(i, &cand) == DXGI_ERROR_NOT_FOUND) break;
        DXGI_ADAPTER_DESC1 desc{};
        cand->GetDesc1(&desc);
        if (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) {
            cand->Release();
            continue;
        }
        LUID vk_luid{};
        std::memcpy(&vk_luid, vk.device_luid.data(), sizeof(vk_luid));
        if ((vk.luid_valid && std::memcmp(&desc.AdapterLuid, &vk_luid, sizeof(LUID)) == 0) ||
            (!vk.luid_valid && desc.VendorId == vk.vendor_id)) {
            matched = cand;
            break;
        }
        cand->Release();
    }
    if (!matched) {
        Log("XeSS-FG: matching DXGI adapter not found");
        Shutdown();
        return false;
    }

    const HRESULT dev_hr = D3D12CreateDevice(matched, D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&impl_->d3d_dev));
    matched->Release();
    if (FAILED(dev_hr)) {
        Log("XeSS-FG: D3D12CreateDevice failed");
        Shutdown();
        return false;
    }

    const D3D12_COMMAND_QUEUE_DESC qd{D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_QUEUE_PRIORITY_NORMAL, D3D12_COMMAND_QUEUE_FLAG_NONE, 0};
    if (FAILED(impl_->d3d_dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&impl_->d3d_queue))) ||
        FAILED(impl_->d3d_dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&impl_->cmd_alloc[0]))) ||
        FAILED(impl_->d3d_dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&impl_->cmd_alloc[1]))) ||
        FAILED(impl_->d3d_dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&impl_->cmd_alloc[2]))) ||
        FAILED(impl_->d3d_dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, impl_->cmd_alloc[0], nullptr, IID_PPV_ARGS(&impl_->cmd_list)))) {
        Shutdown();
        return false;
    }
    impl_->cmd_list->Close();

    // Shared ID3D12Fence <-> Vulkan timeline semaphore
    if (FAILED(impl_->d3d_dev->CreateFence(0, D3D12_FENCE_FLAG_SHARED, IID_PPV_ARGS(&impl_->shared_fence))) ||
        FAILED(impl_->d3d_dev->CreateSharedHandle(impl_->shared_fence, nullptr, GENERIC_ALL, nullptr, &impl_->fence_handle))) {
        Shutdown();
        return false;
    }
    const VkSemaphoreTypeCreateInfo tl_ci{
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
        .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE,
        .initialValue = 0,
    };
    const VkSemaphoreCreateInfo sci{.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, .pNext = &tl_ci};
    if (vkCreateSemaphore(vk_device, &sci, nullptr, &impl_->vk_timeline_sem) != VK_SUCCESS) {
        Shutdown();
        return false;
    }
    auto fn_import_sem = reinterpret_cast<PFN_vkImportSemaphoreWin32HandleKHR>(vkGetDeviceProcAddr(vk_device, "vkImportSemaphoreWin32HandleKHR"));
    if (!fn_import_sem) {
        Shutdown();
        return false;
    }
    const VkImportSemaphoreWin32HandleInfoKHR imp_sem{
        .sType = VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_WIN32_HANDLE_INFO_KHR,
        .semaphore = impl_->vk_timeline_sem,
        .handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_D3D12_FENCE_BIT,
        .handle = impl_->fence_handle,
    };
    if (fn_import_sem(vk_device, &imp_sem) != VK_SUCCESS) {
        Shutdown();
        return false;
    }

    // Create XeLL BEFORE XeSS-FG properties/swapchain initialization (SDK requirement)
    if (impl_->fn_xell_create) {
        if (impl_->fn_xell_create(impl_->d3d_dev, &impl_->xell_ctx) == XELL_RESULT_SUCCESS && impl_->xell_ctx) {
            const xell_sleep_params_t sp{0u, 1u, 0u, 0u};
            if (impl_->fn_xell_sleep_mode) impl_->fn_xell_sleep_mode(impl_->xell_ctx, &sp);
            Log("Intel XeLL latency reduction active");
        }
    }

    // Create XeSS-FG context, logging callback, and bind XeLL
    if (impl_->fn_fg_create(impl_->d3d_dev, &impl_->xefg_ctx) != XEFG_SWAPCHAIN_RESULT_SUCCESS || !impl_->xefg_ctx) {
        Log("XeSS-FG: xefgSwapChainD3D12CreateContext failed");
        Shutdown();
        return false;
    }
    if (impl_->fn_fg_set_log) {
        impl_->fn_fg_set_log(
            impl_->xefg_ctx, XEFG_SWAPCHAIN_LOGGING_LEVEL_INFO,
            [](const char* msg, xefg_swapchain_logging_level_t lvl, void*) {
                if (msg) Log(std::format("XeSS-FG [{}]: {}", int(lvl), msg));
            },
            nullptr);
    }
    if (impl_->xell_ctx && impl_->fn_fg_set_xell) {
        const auto xrc = impl_->fn_fg_set_xell(impl_->xefg_ctx, impl_->xell_ctx);
        if (xrc != XEFG_SWAPCHAIN_RESULT_SUCCESS) Log(std::format("XeSS-FG: xefgSwapChainSetLatencyReduction failed ({})", int(xrc)));
    }

    int w = 0, h = 0;
    SDL_GetWindowSizeInPixels(window, &w, &h);
    extent_ = {std::max(1u, uint32_t(w)), std::max(1u, uint32_t(h))};

    const uint32_t mult = FgMultiplier(config.frame_generation);
    const uint32_t req_interp = mult > 1u ? (mult - 1u) : 1u;

    xefg_swapchain_d3d12_init_params_t init_params{};
    init_params.maxInterpolatedFrames = XEFG_SWAPCHAIN_USE_MAX_SUPPORTED_INTERPOLATED_FRAMES;
    init_params.uiMode = XEFG_SWAPCHAIN_UI_MODE_AUTO;

    xefg_swapchain_properties_t props{};
    if (impl_->fn_fg_props &&
        impl_->fn_fg_props(impl_->xefg_ctx, &init_params, extent_.width, extent_.height, DXGI_FORMAT_B8G8R8A8_UNORM, &props) == XEFG_SWAPCHAIN_RESULT_SUCCESS) {
        Log(std::format("XeSS-FG capabilities: maxSupportedInterpolations={} requested={}",
                        props.maxSupportedInterpolations, req_interp));
    }

    BOOL tearing = FALSE;
    IDXGIFactory5* f5 = nullptr;
    if (SUCCEEDED(impl_->factory->QueryInterface(IID_PPV_ARGS(&f5))) && f5) {
        f5->CheckFeatureSupport(DXGI_FEATURE_PRESENT_ALLOW_TEARING, &tearing, sizeof(tearing));
        f5->Release();
    }
    impl_->allow_tearing = tearing != FALSE;

    DXGI_SWAP_CHAIN_DESC1 scd{};
    scd.Width = extent_.width;
    scd.Height = extent_.height;
    scd.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
    scd.SampleDesc = {1, 0};
    scd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
    scd.BufferCount = 3;
    scd.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
    scd.Flags = impl_->allow_tearing ? DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING : 0u;

    const auto init_rc = impl_->fn_fg_init_desc(impl_->xefg_ctx, impl_->hwnd, &scd, nullptr,
                                                impl_->d3d_queue, impl_->factory, &init_params);
    if (init_rc != XEFG_SWAPCHAIN_RESULT_SUCCESS) {
        Log(std::format("XeSS-FG: xefgSwapChainD3D12InitFromSwapChainDesc failed ({})", int(init_rc)));
        Shutdown();
        return false;
    }

    if (FAILED(impl_->fn_fg_get_sc(impl_->xefg_ctx, IID_PPV_ARGS(&impl_->swapchain))) || !impl_->swapchain ||
        !impl_->RefreshSwapchainBackbuffers()) {
        Log("XeSS-FG: failed to retrieve proxy IDXGISwapChain3");
        Shutdown();
        return false;
    }

    impl_->factory->MakeWindowAssociation(impl_->hwnd, DXGI_MWA_NO_ALT_ENTER);
    uint32_t active_interp = req_interp;
    if (impl_->fn_fg_get_init) {
        xefg_swapchain_d3d12_init_params_t applied{};
        if (impl_->fn_fg_get_init(impl_->xefg_ctx, &applied) == XEFG_SWAPCHAIN_RESULT_SUCCESS && applied.maxInterpolatedFrames > 0) {
            active_interp = std::min(req_interp, applied.maxInterpolatedFrames);
        }
    } else if (props.maxSupportedInterpolations > 0) {
        active_interp = std::min(req_interp, props.maxSupportedInterpolations);
    }
    if (impl_->fn_fg_set_num_interp) impl_->fn_fg_set_num_interp(impl_->xefg_ctx, active_interp);
    if (impl_->fn_fg_set_ui_state) impl_->fn_fg_set_ui_state(impl_->xefg_ctx, XEFG_SWAPCHAIN_UI_COMPOSITION_STATE_ENABLED);
    impl_->fn_fg_set_enabled(impl_->xefg_ctx, 1u);

    active_ = true;
    Log(std::format("Intel XeSS-FG (XMX MFG {}x, interp={}) active on DX12 interop swapchain ({}x{})",
                    active_interp + 1u, active_interp, extent_.width, extent_.height));
    (void)vk_instance;
    return true;
#else
    (void)window;
    (void)vk_instance;
    (void)vk_physical;
    (void)vk_device;
    (void)config;
    return false;
#endif
}

void Dx12MfgBridge::Shutdown() {
#ifdef _WIN32
    active_ = false;
    if (!impl_) return;
    if (impl_->vk_dev) vkDeviceWaitIdle(impl_->vk_dev);
    impl_->WaitD3dIdle();
    for (uint32_t i = 0; i < 3; ++i) {
        DestroySharedImage(impl_->vk_dev, impl_->backbuffers[i]);
        DestroySharedImage(impl_->vk_dev, impl_->hudless[i]);
        DestroySharedImage(impl_->vk_dev, impl_->depth[i]);
        DestroySharedImage(impl_->vk_dev, impl_->motion[i]);
    }
    if (impl_->xefg_ctx && impl_->fn_fg_set_xell) impl_->fn_fg_set_xell(impl_->xefg_ctx, nullptr);
    impl_->ReleaseBackbuffers();
    SafeRelease(impl_->swapchain);
    if (impl_->xefg_ctx && impl_->fn_fg_destroy) {
        impl_->fn_fg_destroy(impl_->xefg_ctx);
        impl_->xefg_ctx = nullptr;
    }
    if (impl_->xell_ctx && impl_->fn_xell_destroy) {
        impl_->fn_xell_destroy(impl_->xell_ctx);
        impl_->xell_ctx = nullptr;
    }
    if (impl_->vk_dev && impl_->vk_timeline_sem) {
        vkDestroySemaphore(impl_->vk_dev, impl_->vk_timeline_sem, nullptr);
        impl_->vk_timeline_sem = VK_NULL_HANDLE;
    }
    if (impl_->fence_handle) {
        CloseHandle(impl_->fence_handle);
        impl_->fence_handle = nullptr;
    }
    SafeRelease(impl_->shared_fence);
    SafeRelease(impl_->cmd_list);
    for (auto*& ca : impl_->cmd_alloc) SafeRelease(ca);
    SafeRelease(impl_->d3d_queue);
    SafeRelease(impl_->d3d_dev);
    SafeRelease(impl_->factory);
    if (impl_->xell_dll) { FreeLibrary(impl_->xell_dll); impl_->xell_dll = nullptr; }
    if (impl_->xefg_dll) { FreeLibrary(impl_->xefg_dll); impl_->xefg_dll = nullptr; }
    impl_->slot = 0;
    impl_->fence_val = 0;
    impl_->d3d_done_val[0] = impl_->d3d_done_val[1] = impl_->d3d_done_val[2] = 0;
    impl_->log_status_count = 0;
    impl_->last_logged_fg_result = -999999;
    extent_ = {};
#endif
}

bool Dx12MfgBridge::BeginFrame(VkCommandBuffer cmd, uint32_t render_w, uint32_t render_h,
                               VkImageView& out_backbuffer_view, VkImage& out_backbuffer_image, VkExtent2D& out_extent) {
#ifdef _WIN32
    if (!active_ || !impl_ || !impl_->swapchain) return false;
    int w = 0, h = 0;
    SDL_GetWindowSizeInPixels(impl_->window, &w, &h);
    if (w <= 0 || h <= 0) return false;

    const VkExtent2D cur_ext{uint32_t(w), uint32_t(h)};
    if (cur_ext.width != extent_.width || cur_ext.height != extent_.height) {
        vkDeviceWaitIdle(impl_->vk_dev);
        impl_->WaitD3dIdle();
        impl_->ReleaseBackbuffers();
        for (uint32_t i = 0; i < 3; ++i) {
            DestroySharedImage(impl_->vk_dev, impl_->backbuffers[i]);
            DestroySharedImage(impl_->vk_dev, impl_->hudless[i]);
        }
        const UINT flags = impl_->allow_tearing ? DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING : 0u;
        if (FAILED(impl_->swapchain->ResizeBuffers(3, cur_ext.width, cur_ext.height, DXGI_FORMAT_B8G8R8A8_UNORM, flags)) ||
            !impl_->RefreshSwapchainBackbuffers()) {
            Shutdown();
            return false;
        }
        extent_ = cur_ext;
    }

    const uint32_t s = impl_->slot;
    if (impl_->d3d_done_val[s] > 0 && impl_->shared_fence->GetCompletedValue() < impl_->d3d_done_val[s]) {
        const VkSemaphoreWaitInfo wi{
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
            .semaphoreCount = 1,
            .pSemaphores = &impl_->vk_timeline_sem,
            .pValues = &impl_->d3d_done_val[s],
        };
        vkWaitSemaphores(impl_->vk_dev, &wi, UINT64_MAX);
    }

    if (!CreateSharedImage(impl_->d3d_dev, impl_->vk_pd, impl_->vk_dev, extent_.width, extent_.height,
                           DXGI_FORMAT_B8G8R8A8_UNORM, VK_FORMAT_B8G8R8A8_UNORM,
                           D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                           VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, impl_->backbuffers[s])) {
        return false;
    }
    if (!CreateSharedImage(impl_->d3d_dev, impl_->vk_pd, impl_->vk_dev, extent_.width, extent_.height,
                           DXGI_FORMAT_B8G8R8A8_UNORM, VK_FORMAT_B8G8R8A8_UNORM,
                           D3D12_RESOURCE_FLAG_NONE,
                           VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, impl_->hudless[s])) {
        return false;
    }

    if (render_w > 0 && render_h > 0) {
        impl_->render_w = render_w, impl_->render_h = render_h;
        CreateSharedImage(impl_->d3d_dev, impl_->vk_pd, impl_->vk_dev, render_w, render_h,
                          DXGI_FORMAT_R32_FLOAT, VK_FORMAT_R32_SFLOAT,
                          D3D12_RESOURCE_FLAG_NONE,
                          VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, impl_->depth[s]);
        CreateSharedImage(impl_->d3d_dev, impl_->vk_pd, impl_->vk_dev, render_w, render_h,
                          DXGI_FORMAT_R16G16_FLOAT, VK_FORMAT_R16G16_SFLOAT,
                          D3D12_RESOURCE_FLAG_NONE,
                          VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, impl_->motion[s]);
    }

    auto& bb = impl_->backbuffers[s];
    ImageBarrier(cmd, bb.vk_image,
                 bb.initialized ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_UNDEFINED,
                 VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                 VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
                 VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                 VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT);
    bb.initialized = true;

    out_backbuffer_view = bb.vk_view;
    out_backbuffer_image = bb.vk_image;
    out_extent = extent_;
    return true;
#else
    (void)cmd;
    (void)render_w;
    (void)render_h;
    (void)out_backbuffer_view;
    (void)out_backbuffer_image;
    (void)out_extent;
    return false;
#endif
}

void Dx12MfgBridge::CopySceneInputs(VkCommandBuffer cmd, VkImage hudless_img, VkExtent2D hudless_ext,
                                    const Gpu::SceneBundle& scene) {
#ifdef _WIN32
    if (!active_ || !impl_) return;
    const uint32_t s = impl_->slot;

    auto prep_dst = [&](SharedImage& si) {
        if (!si.vk_image) return;
        ImageBarrier(cmd, si.vk_image,
                     si.initialized ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_UNDEFINED,
                     VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                     VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
                     VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
        si.initialized = true;
    };

    if (hudless_img && impl_->hudless[s].vk_image) {
        prep_dst(impl_->hudless[s]);
        const VkImageBlit blit{
            .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
            .srcOffsets = {{0, 0, 0}, {int32_t(hudless_ext.width), int32_t(hudless_ext.height), 1}},
            .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
            .dstOffsets = {{0, 0, 0}, {int32_t(extent_.width), int32_t(extent_.height), 1}},
        };
        vkCmdBlitImage(cmd, hudless_img, VK_IMAGE_LAYOUT_GENERAL,
                       impl_->hudless[s].vk_image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_LINEAR);
        ImageBarrier(cmd, impl_->hudless[s].vk_image,
                     VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                     VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                     VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, 0);
    }

    if (scene.valid && scene.depth_image && impl_->depth[s].vk_image &&
        scene.width == impl_->depth[s].width && scene.height == impl_->depth[s].height) {
        prep_dst(impl_->depth[s]);
        const VkImageCopy cp{{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {},
                             {scene.width, scene.height, 1}};
        vkCmdCopyImage(cmd, scene.depth_image, VK_IMAGE_LAYOUT_GENERAL,
                       impl_->depth[s].vk_image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &cp);
        ImageBarrier(cmd, impl_->depth[s].vk_image,
                     VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                     VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                     VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, 0);
    }

    const VkImage mv_src = scene.fg_motion_image ? scene.fg_motion_image : scene.motion_image;
    if (scene.valid && mv_src && impl_->motion[s].vk_image &&
        scene.width == impl_->motion[s].width && scene.height == impl_->motion[s].height) {
        prep_dst(impl_->motion[s]);
        const VkImageCopy cp{{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {},
                             {scene.width, scene.height, 1}};
        vkCmdCopyImage(cmd, mv_src, VK_IMAGE_LAYOUT_GENERAL,
                       impl_->motion[s].vk_image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &cp);
        ImageBarrier(cmd, impl_->motion[s].vk_image,
                     VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                     VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                     VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, 0);
    }
#else
    (void)cmd;
    (void)hudless_img;
    (void)hudless_ext;
    (void)scene;
#endif
}

bool Dx12MfgBridge::EndFrameAndPresent(VkCommandBuffer cmd, VkQueue vk_queue, VkFence vk_fence,
                                       const Gpu::SceneBundle& scene, float frame_time_ms, uint64_t present_id) {
#ifdef _WIN32
    if (!active_ || !impl_ || !impl_->swapchain) return false;
    const uint32_t s = impl_->slot;
    auto& bb = impl_->backbuffers[s];

    // Transition shared backbuffer to GENERAL for DX12 cross-API access and submit Vulkan command buffer.
    ImageBarrier(cmd, bb.vk_image,
                 VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                 VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                 VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, 0);
    vkEndCommandBuffer(cmd);

    const uint64_t vk_sig_val = ++impl_->fence_val;
    const VkTimelineSemaphoreSubmitInfo tl_si{
        .sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
        .signalSemaphoreValueCount = 1,
        .pSignalSemaphoreValues = &vk_sig_val,
    };
    const VkSubmitInfo si{
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .pNext = &tl_si,
        .commandBufferCount = 1,
        .pCommandBuffers = &cmd,
        .signalSemaphoreCount = 1,
        .pSignalSemaphores = &impl_->vk_timeline_sem,
    };
    {
        std::scoped_lock lock(Vulkan::QueueMutex());
        if (vkQueueSubmit(vk_queue, 1, &si, vk_fence) != VK_SUCCESS) return false;
    }

    // DX12 side waits on the GPU timeline semaphore before reading shared textures.
    impl_->d3d_queue->Wait(impl_->shared_fence, vk_sig_val);

    if (FAILED(impl_->cmd_alloc[s]->Reset()) || FAILED(impl_->cmd_list->Reset(impl_->cmd_alloc[s], nullptr))) {
        return false;
    }

    const UINT sc_idx = impl_->swapchain->GetCurrentBackBufferIndex();
    if (sc_idx >= 3u || !impl_->sc_backbuffers[sc_idx]) return false;
    ID3D12Resource* sc_bb = impl_->sc_backbuffers[sc_idx];

    const D3D12_RESOURCE_BARRIER to_copy[]{
        {.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION, .Transition = {sc_bb, 0, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_COPY_DEST}},
        {.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION, .Transition = {bb.d3d, 0, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE}},
    };
    impl_->cmd_list->ResourceBarrier(2, to_copy);
    impl_->cmd_list->CopyResource(sc_bb, bb.d3d);
    const D3D12_RESOURCE_BARRIER back_state[]{
        {.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION, .Transition = {sc_bb, 0, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PRESENT}},
        {.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION, .Transition = {bb.d3d, 0, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON}},
    };
    impl_->cmd_list->ResourceBarrier(2, back_state);

    const uint32_t pid = uint32_t(present_id);
    const bool enable_fg = scene.valid && impl_->depth[s].d3d && impl_->motion[s].d3d;
    impl_->fn_fg_set_enabled(impl_->xefg_ctx, enable_fg ? 1u : 0u);
    if (enable_fg) {
        D3D12_RESOURCE_BARRIER to_srv[3]{};
        UINT srv_n = 0;
        if (impl_->hudless[s].d3d) {
            to_srv[srv_n++] = {.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                .Transition = {impl_->hudless[s].d3d, 0, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE}};
        }
        to_srv[srv_n++] = {.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            .Transition = {impl_->depth[s].d3d, 0, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE}};
        to_srv[srv_n++] = {.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            .Transition = {impl_->motion[s].d3d, 0, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE}};
        impl_->cmd_list->ResourceBarrier(srv_n, to_srv);

        if (impl_->hudless[s].d3d) {
            const xefg_swapchain_d3d12_resource_data_t hud_res{
                XEFG_SWAPCHAIN_RES_HUDLESS_COLOR, XEFG_SWAPCHAIN_RV_ONLY_NOW, {0, 0}, {extent_.width, extent_.height},
                impl_->hudless[s].d3d, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE};
            impl_->fn_fg_tag_res(impl_->xefg_ctx, impl_->cmd_list, pid, &hud_res);
        }
        const xefg_swapchain_d3d12_resource_data_t z_res{
            XEFG_SWAPCHAIN_RES_DEPTH, XEFG_SWAPCHAIN_RV_ONLY_NOW, {0, 0}, {impl_->depth[s].width, impl_->depth[s].height},
            impl_->depth[s].d3d, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE};
        impl_->fn_fg_tag_res(impl_->xefg_ctx, impl_->cmd_list, pid, &z_res);

        const xefg_swapchain_d3d12_resource_data_t mv_res{
            XEFG_SWAPCHAIN_RES_MOTION_VECTOR, XEFG_SWAPCHAIN_RV_ONLY_NOW, {0, 0}, {impl_->motion[s].width, impl_->motion[s].height},
            impl_->motion[s].d3d, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE};
        impl_->fn_fg_tag_res(impl_->xefg_ctx, impl_->cmd_list, pid, &mv_res);

        for (UINT i = 0; i < srv_n; ++i) std::swap(to_srv[i].Transition.StateBefore, to_srv[i].Transition.StateAfter);
        impl_->cmd_list->ResourceBarrier(srv_n, to_srv);

        xefg_swapchain_frame_constant_data_t fc{};
        fc.viewMatrix[0] = fc.viewMatrix[5] = fc.viewMatrix[10] = fc.viewMatrix[15] = 1.0f;
        // Convert column-major VP to row-major matrix for XeSS-FG
        for (int r = 0; r < 4; ++r)
            for (int c = 0; c < 4; ++c)
                fc.projectionMatrix[r * 4 + c] = scene.view_proj[c * 4 + r];
        fc.jitterOffsetX = -scene.jitter[0];
        fc.jitterOffsetY = -scene.jitter[1];
        fc.motionVectorScaleX = 1.0f;
        fc.motionVectorScaleY = 1.0f;
        fc.resetHistory = scene.reset_history ? 1u : 0u;
        fc.frameRenderTime = std::clamp(frame_time_ms, 1.0f, 100.0f);
        impl_->fn_fg_tag_const(impl_->xefg_ctx, pid, &fc);
    }

    impl_->cmd_list->Close();
    ID3D12CommandList* lists[]{impl_->cmd_list};
    impl_->d3d_queue->ExecuteCommandLists(1, lists);

    if (impl_->xell_ctx && impl_->fn_xell_marker) {
        std::scoped_lock lk(impl_->xell_marker_mutex);
        impl_->fn_xell_marker(impl_->xell_ctx, pid, XELL_RENDERSUBMIT_END);
        impl_->fn_xell_marker(impl_->xell_ctx, pid, XELL_PRESENT_START);
    }
    impl_->fn_fg_set_pid(impl_->xefg_ctx, pid);
    const UINT sync = impl_->vsync_on ? 1u : 0u;
    const UINT flags = (!impl_->vsync_on && impl_->allow_tearing) ? DXGI_PRESENT_ALLOW_TEARING : 0u;
    const HRESULT phr = impl_->swapchain->Present(sync, flags);
    if (impl_->xell_ctx && impl_->fn_xell_marker) {
        std::scoped_lock lk(impl_->xell_marker_mutex);
        impl_->fn_xell_marker(impl_->xell_ctx, pid, XELL_PRESENT_END);
    }
    if (FAILED(phr)) {
        Log(std::format("XeSS-FG: swapchain Present failed (0x{:08X}); resetting DX12 bridge", uint32_t(phr)));
        Shutdown();
        return false;
    }

    Telemetry t{};
    t.fg_enabled = enable_fg;
    t.xell_active = impl_->xell_ctx != nullptr;
    if (impl_->fn_fg_last_status) {
        xefg_swapchain_present_status_t st{};
        if (impl_->fn_fg_last_status(impl_->xefg_ctx, &st) == XEFG_SWAPCHAIN_RESULT_SUCCESS) {
            t.fg_enabled = st.isFrameGenEnabled != 0;
            t.frames_presented = (t.fg_enabled && st.framesPresented > 0u) ? st.framesPresented : 1u;
            t.fg_result = int(st.frameGenResult);
            if (enable_fg && impl_->log_status_count < 12u &&
                (int(st.frameGenResult) != impl_->last_logged_fg_result || impl_->log_status_count < 3u)) {
                impl_->last_logged_fg_result = int(st.frameGenResult);
                ++impl_->log_status_count;
                Log(std::format("XeSS-FG status: pid={} enabled={} framesPresented={} result={}",
                                pid, st.isFrameGenEnabled, st.framesPresented, int(st.frameGenResult)));
            }
        }
    }
    if (impl_->xell_ctx && impl_->fn_xell_reports) {
        xell_frame_report_t reports[64]{};
        if (impl_->fn_xell_reports(impl_->xell_ctx, reports) == XELL_RESULT_SUCCESS) {
            const xell_frame_report_t* latest = nullptr;
            for (const auto& r : reports) {
                if (r.m_sim_start_ts != 0 && r.m_present_end_ts > r.m_sim_start_ts &&
                    (!latest || r.m_frame_id >= latest->m_frame_id)) {
                    latest = &r;
                }
            }
            if (latest) {
                t.xell_total_ms = float(double(latest->m_present_end_ts - latest->m_sim_start_ts) * 1e-6);
                if (latest->m_sim_end_ts > latest->m_sim_start_ts)
                    t.xell_sim_ms = float(double(latest->m_sim_end_ts - latest->m_sim_start_ts) * 1e-6);
                if (latest->m_render_submit_end_ts > latest->m_render_submit_start_ts)
                    t.xell_render_ms = float(double(latest->m_render_submit_end_ts - latest->m_render_submit_start_ts) * 1e-6);
                if (latest->m_present_end_ts > latest->m_present_start_ts)
                    t.xell_present_ms = float(double(latest->m_present_end_ts - latest->m_present_start_ts) * 1e-6);
            }
        }
    }
    {
        std::scoped_lock lock(impl_->telemetry_mutex);
        impl_->telemetry = t;
    }

    const uint64_t d3d_sig = ++impl_->fence_val;
    impl_->d3d_queue->Signal(impl_->shared_fence, d3d_sig);
    impl_->d3d_done_val[s] = d3d_sig;
    impl_->slot = (impl_->slot + 1u) % 3u;
    return true;
#else
    (void)cmd;
    (void)vk_queue;
    (void)scene;
    (void)frame_time_ms;
    (void)present_id;
    return false;
#endif
}

void Dx12MfgBridge::LatencySleep(uint32_t frame_id) {
#ifdef _WIN32
    if (impl_ && impl_->xell_ctx && impl_->fn_xell_sleep) impl_->fn_xell_sleep(impl_->xell_ctx, frame_id);
#else
    (void)frame_id;
#endif
}

void Dx12MfgBridge::Marker(uint32_t frame_id, int marker_type) {
#ifdef _WIN32
    if (impl_ && impl_->xell_ctx && impl_->fn_xell_marker) {
        std::scoped_lock lk(impl_->xell_marker_mutex);
        impl_->fn_xell_marker(impl_->xell_ctx, frame_id, static_cast<xell_latency_marker_type_t>(marker_type));
    }
#else
    (void)frame_id;
    (void)marker_type;
#endif
}

Dx12MfgBridge::Telemetry Dx12MfgBridge::LastTelemetry() const {
#ifdef _WIN32
    if (!impl_) return {};
    std::scoped_lock lock(impl_->telemetry_mutex);
    return impl_->telemetry;
#else
    return {};
#endif
}

} // namespace Gow3::Presenter
