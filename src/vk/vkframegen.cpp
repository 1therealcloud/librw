#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "../rwbase.h"
#include "../rwerror.h"
#include "../rwplg.h"
#include "../rwrender.h"
#include "../rwengine.h"
#include "../rwpipeline.h"
#include "../rwobjects.h"
#if defined(RW_VULKAN) && defined(USE_AMD_FSR)
#include "rwvk.h"
#include "vkdevice.h"
#include "vkstream.h"
#include "vkstate.h"
#include "vktarget.h"
#include "vkprofile.h"
#include "vkffx.h"
#include "FidelityFX-SDK/Kits/FidelityFX/framegeneration/include/ffx_framegeneration.h"
#include "FidelityFX-SDK/Kits/FidelityFX/framegeneration/include/vk/ffx_api_framegeneration_vk.h"

#define PLUGIN_ID ID_DRIVER

namespace rw {
namespace vk {

/*
 * amd fsr frame generation through ffx's swapchain, which presents a generated frame before each of ours from its
 * own threads. the frame generation context is used by the main thread and by our present thread's present, which
 * calls dispatchCB: never at once, the main thread waits for the present before it records a prepare or configures
 */

// frames whose prepare is remembered, more than ffx has in flight
static const uint32 PREPARED_FRAMES = 4;
static const VkImageUsageFlags HUDLESS_USAGE = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
	VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
// a unit is a metre
static const float32 VIEW_TO_METERS = 1.0f;

struct HudlessImage
{
	VkImage image;
	VmaAllocation alloc;
	VkImageView view;
	VkImageLayout layout;
	VkExtent2D extent;
	VkFormat format;
};

static bool32 wanted;	// setFrameGen's
static bool32 failed;	// no swapchain for it, not tried again until it changes
static VkDevice supportDevice;	// the device the providers were looked for on
static bool32 supported;

static ffxContext swapchainCtx;
static ffxContext fgCtx;
static ffxQueryDescSwapchainReplacementFunctionsVK fns;
static VkSwapchainKHR fgSwapchain;
// the frame being made, one up for each present. from 1, the one before the first isn't prepared
static uint64 frameId = 1;
// frameId+1 of the frames that had their prepare
static uint64 prepared[PREPARED_FRAMES];
static HudlessImage hudless;
static bool32 hudlessTaken;	// this frame

static bool32
hasProvider(const FsrApi *api, uint64_t descType)
{
	ffxCreateBackendVKDesc backend;
	fsrBackendDesc(&backend);
	uint64_t count = 0;
	ffxQueryDescGetVersions q;
	memset(&q, 0, sizeof(q));
	q.header.type = FFX_API_QUERY_DESC_TYPE_GET_VERSIONS;
	q.createDescType = descType;
	q.device = &backend.deviceContext;
	q.outputCount = &count;
	return api->query(nil, &q.header) == FFX_API_RETURN_OK && count > 0;
}

bool32
frameGenSupported(void)
{
	if(vkGlobals.device == VK_NULL_HANDLE || vkGlobals.fgPresentQueue == VK_NULL_HANDLE ||
	   vkGlobals.fgAcquireQueue == VK_NULL_HANDLE || !vkGlobals.timelineSemaphore)
		return 0;
	const FsrApi *api = fsrApi();
	if(api == nil || api->configure == nil)
		return 0;
	if(supportDevice != vkGlobals.device){
		supportDevice = vkGlobals.device;
		supported = hasProvider(api, FFX_API_CREATE_CONTEXT_DESC_TYPE_FRAMEGENERATION) &&
			hasProvider(api, FFX_API_CREATE_CONTEXT_DESC_TYPE_FGSWAPCHAIN_VK);
	}
	return supported;
}

void
setFrameGen(bool32 on)
{
	on = on != 0;
	if(on == wanted)
		return;
	wanted = on;
	failed = 0;
}

bool32
frameGenActive(void)
{
	return fgSwapchain != VK_NULL_HANDLE;
}

bool32
frameGenWanted(void)
{
	return wanted && !failed && frameGenSupported();
}

static void
destroyHudlessCB(void *arg)
{
	HudlessImage *img = (HudlessImage*)arg;
	vkDestroyImageView(vkGlobals.device, img->view, nil);
	vmaDestroyImage(vkGlobals.allocator, img->image, img->alloc);
	rwFree(img);
}

// the frames in flight may still use it
static void
retireHudless(void)
{
	if(hudless.image){
		HudlessImage *old = rwNewT(HudlessImage, 1, MEMDUR_EVENT | ID_DRIVER);
		*old = hudless;
		deferDestroy(destroyHudlessCB, old);
	}
	memset(&hudless, 0, sizeof(hudless));
	hudlessTaken = 0;
}

// as the swapchain's images
static bool32
reserveHudless(void)
{
	if(hudless.image && hudless.format == vkGlobals.colorFormat &&
	   hudless.extent.width == vkGlobals.extent.width && hudless.extent.height == vkGlobals.extent.height)
		return 1;
	retireHudless();
	VkImageCreateInfo ici = { VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
	ici.imageType = VK_IMAGE_TYPE_2D;
	ici.format = vkGlobals.colorFormat;
	ici.extent.width = vkGlobals.extent.width;
	ici.extent.height = vkGlobals.extent.height;
	ici.extent.depth = 1;
	ici.mipLevels = 1;
	ici.arrayLayers = 1;
	ici.samples = VK_SAMPLE_COUNT_1_BIT;
	ici.tiling = VK_IMAGE_TILING_OPTIMAL;
	ici.usage = HUDLESS_USAGE;
	ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
	ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
	VmaAllocationCreateInfo aci = {};
	aci.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
	aci.flags = VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT;
	if(vmaCreateImage(vkGlobals.allocator, &ici, &aci, &hudless.image, &hudless.alloc, nil) != VK_SUCCESS){
		memset(&hudless, 0, sizeof(hudless));
		return 0;
	}
	VkImageViewCreateInfo vci = { VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
	vci.image = hudless.image;
	vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
	vci.format = vkGlobals.colorFormat;
	vci.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
	vci.subresourceRange.levelCount = 1;
	vci.subresourceRange.layerCount = 1;
	if(vkCreateImageView(vkGlobals.device, &vci, nil, &hudless.view) != VK_SUCCESS){
		vmaDestroyImage(vkGlobals.allocator, hudless.image, hudless.alloc);
		memset(&hudless, 0, sizeof(hudless));
		return 0;
	}
	hudless.layout = VK_IMAGE_LAYOUT_UNDEFINED;
	hudless.extent = vkGlobals.extent;
	hudless.format = vkGlobals.colorFormat;
	return 1;
}

static bool32
preparedFrame(uint64 id)
{
	return prepared[id % PREPARED_FRAMES] == id+1;
}

// from our present's present
static ffxReturnCode_t
dispatchCB(ffxDispatchDescFrameGeneration *params, void *user)
{
	// without its inputs the frame is repeated
	if(!preparedFrame(params->frameID))
		params->reset = true;
	return fsrApi()->dispatch(&fgCtx, &params->header);
}

static void
destroyContexts(void)
{
	const FsrApi *api = fsrApi();
	if(fgCtx){
		api->destroyContext(&fgCtx, nil);
		fgCtx = nil;
	}
	if(swapchainCtx){
		api->destroyContext(&swapchainCtx, nil);
		swapchainCtx = nil;
	}
	if(fgSwapchain && fns.pOutDestroySwapchainFFXAPI)
		fns.pOutDestroySwapchainFFXAPI(vkGlobals.device, fgSwapchain, nil, nil);
	fgSwapchain = VK_NULL_HANDLE;
	memset(&fns, 0, sizeof(fns));
}

VkSwapchainKHR
frameGenCreateSwapchain(const VkSwapchainCreateInfoKHR *ci)
{
	const FsrApi *api = fsrApi();
	if(fgSwapchain || !frameGenWanted())
		return VK_NULL_HANDLE;
	VkSwapchainKHR sc = VK_NULL_HANDLE;

	ffxCreateContextDescFrameGenerationSwapChainVK desc;
	memset(&desc, 0, sizeof(desc));
	desc.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_FGSWAPCHAIN_VK;
	desc.physicalDevice = vkGlobals.physDevice;
	desc.device = vkGlobals.device;
	// none to replace, ffx makes its own
	desc.swapchain = &sc;
	desc.createInfo = *ci;
	desc.createInfo.oldSwapchain = VK_NULL_HANDLE;
	desc.gameQueue.queue = vkGlobals.queue;
	desc.gameQueue.familyIndex = vkGlobals.queueFamily;
	// no async compute: the hudless image and the inputs aren't shared with another queue
	desc.presentQueue.queue = vkGlobals.fgPresentQueue;
	desc.presentQueue.familyIndex = vkGlobals.fgPresentFamily;
	desc.imageAcquireQueue.queue = vkGlobals.fgAcquireQueue;
	desc.imageAcquireQueue.familyIndex = vkGlobals.fgAcquireFamily;
	ffxCreateContextDescFrameGenerationSwapChainVersionVK scVersion;
	memset(&scVersion, 0, sizeof(scVersion));
	scVersion.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_FRAMEGENERATIONSWAPCHAIN_VERSION_VK;
	scVersion.version = FFX_FRAMEGENERATION_SWAPCHAIN_VK_VERSION;
	desc.header.pNext = &scVersion.header;
	ffxReturnCode_t ret = api->createContext(&swapchainCtx, &desc.header, nil);
	if(ret != FFX_API_RETURN_OK || sc == VK_NULL_HANDLE){
		fprintf(stderr, "fsr frame generation: no swapchain, error %u\n", ret);
		swapchainCtx = nil;
		failed = 1;
		return VK_NULL_HANDLE;
	}
	fgSwapchain = sc;

	memset(&fns, 0, sizeof(fns));
	fns.header.type = FFX_API_QUERY_DESC_TYPE_FGSWAPCHAIN_FUNCTIONS_VK;
	ret = api->query(&swapchainCtx, &fns.header);
	if(ret != FFX_API_RETURN_OK || fns.pOutDestroySwapchainFFXAPI == nil){
		fprintf(stderr, "fsr frame generation: no swapchain functions, error %u\n", ret);
		// the context goes, the swapchain is leaked rather than destroyed the wrong way
		fgSwapchain = VK_NULL_HANDLE;
		destroyContexts();
		failed = 1;
		return VK_NULL_HANDLE;
	}

	ffxCreateContextDescFrameGeneration fg;
	memset(&fg, 0, sizeof(fg));
	fg.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_FRAMEGENERATION;
	fg.displaySize.width = ci->imageExtent.width;
	fg.displaySize.height = ci->imageExtent.height;
	fg.maxRenderSize = fg.displaySize;
	fg.backBufferFormat = ffxApiGetSurfaceFormatVK(ci->imageFormat);
	ffxCreateBackendVKDesc backend;
	fsrBackendDesc(&backend);
	ffxCreateContextDescFrameGenerationVersion fgVersion;
	memset(&fgVersion, 0, sizeof(fgVersion));
	fgVersion.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_FRAMEGENERATION_VERSION;
	fgVersion.version = FFX_FRAMEGENERATION_VERSION;
	fg.header.pNext = &backend.header;
	backend.header.pNext = &fgVersion.header;
	ret = api->createContext(&fgCtx, &fg.header, nil);
	if(ret != FFX_API_RETURN_OK){
		fprintf(stderr, "fsr frame generation: no context, error %u\n", ret);
		fgCtx = nil;
		destroyContexts();
		failed = 1;
		return VK_NULL_HANDLE;
	}
	// the first frames have no history
	memset(prepared, 0, sizeof(prepared));
	hudlessTaken = 0;
	return fgSwapchain;
}

void
frameGenDestroySwapchain(void)
{
	if(fgSwapchain == VK_NULL_HANDLE)
		return;
	const FsrApi *api = fsrApi();
	if(fgCtx){
		// ffx's present threads stop
		ffxConfigureDescFrameGeneration c;
		memset(&c, 0, sizeof(c));
		c.header.type = FFX_API_CONFIGURE_DESC_TYPE_FRAMEGENERATION;
		c.swapChain = fgSwapchain;
		c.frameGenerationEnabled = false;
		c.frameID = frameId;
		api->configure(&fgCtx, &c.header);
	}
	ffxDispatchDescFrameGenerationSwapChainWaitForPresentsVK w;
	memset(&w, 0, sizeof(w));
	w.header.type = FFX_API_DISPATCH_DESC_TYPE_FGSWAPCHAIN_WAIT_FOR_PRESENTS_VK;
	api->dispatch(&swapchainCtx, &w.header);
	destroyContexts();
	hudlessTaken = 0;
}

VkResult
frameGenGetImages(uint32 *count, VkImage *images)
{
	return fns.pOutGetSwapchainImagesKHR(vkGlobals.device, fgSwapchain, count, images);
}

VkResult
frameGenAcquire(VkSemaphore sem, uint32 *index)
{
	return fns.pOutAcquireNextImageKHR(vkGlobals.device, fgSwapchain, UINT64_MAX, sem, VK_NULL_HANDLE, index);
}

VkResult
frameGenPresent(VkQueue queue, const VkPresentInfoKHR *pi)
{
	return fns.pOutQueuePresentKHR(queue, pi);
}

void
frameGenWaitPresents(void)
{
	if(swapchainCtx == nil)
		return;
	ffxDispatchDescFrameGenerationSwapChainWaitForPresentsVK w;
	memset(&w, 0, sizeof(w));
	w.header.type = FFX_API_DISPATCH_DESC_TYPE_FGSWAPCHAIN_WAIT_FOR_PRESENTS_VK;
	fsrApi()->dispatch(&swapchainCtx, &w.header);
}

void
frameGenConfigure(void)
{
	if(fgCtx == nil)
		return;
	ffxConfigureDescFrameGeneration c;
	memset(&c, 0, sizeof(c));
	c.header.type = FFX_API_CONFIGURE_DESC_TYPE_FRAMEGENERATION;
	c.swapChain = fgSwapchain;
	c.frameGenerationCallback = dispatchCB;
	c.frameGenerationEnabled = true;
	c.allowAsyncWorkloads = false;
	if(hudlessTaken){
		UpscaleImage img;
		memset(&img, 0, sizeof(img));
		img.image = hudless.image;
		img.format = hudless.format;
		img.width = hudless.extent.width;
		img.height = hudless.extent.height;
		img.usage = HUDLESS_USAGE;
		c.HUDLessColor = fsrImageResource(&img, FFX_API_RESOURCE_STATE_COMPUTE_READ);
	}
	c.frameID = frameId;
	fsrApi()->configure(&fgCtx, &c.header);
	hudlessTaken = 0;
	frameId++;
}

void
frameGenShutdown(void)
{
	// the device is idle
	if(hudless.image){
		vkDestroyImageView(vkGlobals.device, hudless.view, nil);
		vmaDestroyImage(vkGlobals.allocator, hudless.image, hudless.alloc);
	}
	memset(&hudless, 0, sizeof(hudless));
	hudlessTaken = 0;
	supportDevice = VK_NULL_HANDLE;
	supported = 0;
}

// before the compute's reads and back to the layout it was in
static void
readBarrier(VkImageMemoryBarrier2 *b, const UpscaleImage *img, VkImageLayout from, VkImageLayout to, bool32 before)
{
	VkPipelineStageFlags2 stage;
	VkAccessFlags2 access;
	memset(b, 0, sizeof(*b));
	b->sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
	b->oldLayout = from;
	b->newLayout = to;
	b->srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	b->dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	b->image = img->image;
	VkFormat fmt = (VkFormat)img->format;
	VkImageAspectFlags aspect = 0;
	if(ffxApiIsDepthFormat(fmt)) aspect |= VK_IMAGE_ASPECT_DEPTH_BIT;
	if(ffxApiIsStencilFormat(fmt)) aspect |= VK_IMAGE_ASPECT_STENCIL_BIT;
	b->subresourceRange.aspectMask = aspect ? aspect : VK_IMAGE_ASPECT_COLOR_BIT;
	b->subresourceRange.levelCount = VK_REMAINING_MIP_LEVELS;
	b->subresourceRange.layerCount = VK_REMAINING_ARRAY_LAYERS;
	if(before){
		layoutMasks(from, &stage, &access);
		b->srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
		b->srcAccessMask = access;
		b->dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
		b->dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT;
	}else{
		layoutMasks(to, &stage, &access);
		b->srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
		b->srcAccessMask = 0;
		b->dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
		b->dstAccessMask = access;
	}
}

void
frameGenPrepare(const UpscaleDispatch *d, Camera *cam)
{
	if(fgCtx == nil || !vkGlobals.frameStarted)
		return;
	// the prepare flips the resources the last present's generation reads, that has to be recorded first
	waitPresentDone();
	endRendering();
	VkCommandBuffer cmd = recordCmd();
	TracyVkZone(tracyCtx, cmd, "fsr frame generation prepare");

	const UpscaleImage *images[2] = { &d->depth, &d->motion };
	VkImageMemoryBarrier2 before[2], after[2];
	for(int32 i = 0; i < 2; i++){
		VkImageLayout layout = (VkImageLayout)images[i]->layout;
		readBarrier(&before[i], images[i], layout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, 1);
		readBarrier(&after[i], images[i], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, layout, 0);
	}
	VkDependencyInfo dep = { VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
	dep.imageMemoryBarrierCount = 2;
	dep.pImageMemoryBarriers = before;
	vkCmdPipelineBarrier2(cmd, &dep);

	ffxDispatchDescFrameGenerationPrepareV2 p;
	memset(&p, 0, sizeof(p));
	p.header.type = FFX_API_DISPATCH_DESC_TYPE_FRAMEGENERATION_PREPARE_V2;
	p.frameID = frameId;
	p.commandList = cmd;
	p.renderSize.width = d->renderWidth;
	p.renderSize.height = d->renderHeight;
	p.jitterOffset.x = d->jitter[0];
	p.jitterOffset.y = d->jitter[1];
	p.motionVectorScale.x = d->motionScale[0];
	p.motionVectorScale.y = d->motionScale[1];
	p.frameTimeDelta = d->frameTimeMs;
	// a camera cut, or the frame before had none: the history is too old
	p.reset = d->reset || !preparedFrame(frameId-1);
	p.cameraNear = d->cameraNear;
	p.cameraFar = d->cameraFar;
	p.cameraFovAngleVertical = d->fovY;
	p.viewSpaceToMetersFactor = VIEW_TO_METERS;
	p.depth = fsrImageResource(&d->depth, FFX_API_RESOURCE_STATE_COMPUTE_READ);
	p.motionVectors = fsrImageResource(&d->motion, FFX_API_RESOURCE_STATE_COMPUTE_READ);
	Matrix *ltm = cam->getFrame()->getLTM();
	p.cameraPosition[0] = ltm->pos.x;
	p.cameraPosition[1] = ltm->pos.y;
	p.cameraPosition[2] = ltm->pos.z;
	p.cameraUp[0] = ltm->up.x;
	p.cameraUp[1] = ltm->up.y;
	p.cameraUp[2] = ltm->up.z;
	// the view flips x, the screen's right is the frame's left
	p.cameraRight[0] = -ltm->right.x;
	p.cameraRight[1] = -ltm->right.y;
	p.cameraRight[2] = -ltm->right.z;
	p.cameraForward[0] = ltm->at.x;
	p.cameraForward[1] = ltm->at.y;
	p.cameraForward[2] = ltm->at.z;
	if(fsrApi()->dispatch(&fgCtx, &p.header) == FFX_API_RETURN_OK)
		prepared[frameId % PREPARED_FRAMES] = frameId+1;
	dirtyCmdState();

	dep.pImageMemoryBarriers = after;
	vkCmdPipelineBarrier2(cmd, &dep);
}

void
frameGenHudless(void)
{
	// over a scene that had its prepare, the swapchain holds it
	if(fgCtx == nil || !vkGlobals.frameStarted || vkGlobals.minimized || !preparedFrame(frameId) ||
	   !reserveHudless())
		return;
	bool32 wasRendering = inRendering();
	endRendering();
	VkCommandBuffer cmd = recordCmd();
	TracyVkZone(tracyCtx, cmd, "fsr frame generation hudless");
	VkImage image = getSwapchainImage();
	VkImageLayout *layout = getSwapchainLayout();
	transitionImage(cmd, image, VK_IMAGE_ASPECT_COLOR_BIT, *layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
	*layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
	// the old contents go
	transitionImage(cmd, hudless.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
		VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
	hudless.layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
	VkImageCopy copy = {};
	copy.srcSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
	copy.srcSubresource.layerCount = 1;
	copy.dstSubresource = copy.srcSubresource;
	copy.extent.width = hudless.extent.width;
	copy.extent.height = hudless.extent.height;
	copy.extent.depth = 1;
	vkCmdCopyImage(cmd, image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
		hudless.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
	// as the frame will be shown, else all of it differs and counts as hud
	applyGammaTo(cmd, hudless.image, hudless.view, &hudless.layout);
	transitionImage(cmd, hudless.image, VK_IMAGE_ASPECT_COLOR_BIT, hudless.layout,
		VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
	hudless.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	dirtyCmdState();
	hudlessTaken = 1;
	if(wasRendering)
		beginRendering();
}

}
}

#endif
