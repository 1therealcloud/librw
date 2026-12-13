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
#include "FidelityFX-SDK/Kits/FidelityFX/upscalers/include/ffx_upscale.h"

#define PLUGIN_ID ID_DRIVER

namespace rw {
namespace vk {

float32
upscaleMipBias(uint32 renderWidth, uint32 displayWidth)
{
	if(renderWidth == 0 || displayWidth == 0)
		return 0.0f;
	return log2f((float32)renderWidth/displayWidth) - 1.0f;
}

// the loader picks the effect dlls (amd_fidelityfx_upscaler_vk.dll) from the exe's folder
static const char *loaderName = "amd_fidelityfx_loader_vk.dll";

enum {
	NUM_IMAGES = 6,
	OUTPUT_IMAGE = 5
};

// a context's creation descs, they live as long as it does
struct UpscaleContext
{
	ffxContext ctx;
	ffxCreateContextDescUpscale desc;
	ffxCreateBackendVKDesc backend;
	ffxCreateContextDescUpscaleVersion version;
	ffxOverrideVersion versionOverride;
	uint32 flags;	// UpscaleFlags
	uint32 renderWidth, renderHeight;
	uint32 displayWidth, displayHeight;
	uint64 versionId;
};

static SDL_SharedObject *loader;
static bool32 loadTried;
static PfnFfxCreateContext fnCreateContext;
static PfnFfxDestroyContext fnDestroyContext;
static PfnFfxQuery fnQuery;
static PfnFfxDispatch fnDispatch;
static PfnFfxConfigure fnConfigure;

static VkDevice versionsDevice;	// the device the versions were queried for
static UpscaleVersion versions[UPSCALE_MAX_VERSIONS];
static int32 numVersions;

static UpscaleContext *current;
static char activeName[sizeof(versions[0].name)];

static void releaseSceneImages(void);

static bool32
loadLoader(void)
{
	if(loadTried)
		return loader != nil;
	loadTried = 1;
	loader = SDL_LoadObject(loaderName);
	if(loader == nil)
		return 0;
	fnCreateContext = (PfnFfxCreateContext)SDL_LoadFunction(loader, "ffxCreateContext");
	fnDestroyContext = (PfnFfxDestroyContext)SDL_LoadFunction(loader, "ffxDestroyContext");
	fnQuery = (PfnFfxQuery)SDL_LoadFunction(loader, "ffxQuery");
	fnDispatch = (PfnFfxDispatch)SDL_LoadFunction(loader, "ffxDispatch");
	// frame generation's only
	fnConfigure = (PfnFfxConfigure)SDL_LoadFunction(loader, "ffxConfigure");
	if(fnCreateContext == nil || fnDestroyContext == nil || fnQuery == nil || fnDispatch == nil){
		SDL_UnloadObject(loader);
		loader = nil;
		return 0;
	}
	return 1;
}

const FsrApi*
fsrApi(void)
{
	static FsrApi api;
	if(!loadLoader())
		return nil;
	api.createContext = fnCreateContext;
	api.destroyContext = fnDestroyContext;
	api.configure = fnConfigure;
	api.query = fnQuery;
	api.dispatch = fnDispatch;
	return &api;
}

void
fsrBackendDesc(ffxCreateBackendVKDesc *backend)
{
	memset(backend, 0, sizeof(*backend));
	backend->header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_VK;
	backend->deviceContext.vkDevice = vkGlobals.device;
	backend->deviceContext.vkPhysicalDevice = vkGlobals.physDevice;
	backend->deviceContext.vkDeviceProcAddr = vkGetDeviceProcAddr;
}

static void
queryVersions(void)
{
	numVersions = 0;
	versionsDevice = vkGlobals.device;

	ffxCreateBackendVKDesc backend;
	fsrBackendDesc(&backend);
	uint64_t count = 0;
	ffxQueryDescGetVersions q;
	memset(&q, 0, sizeof(q));
	q.header.type = FFX_API_QUERY_DESC_TYPE_GET_VERSIONS;
	q.createDescType = FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE;
	q.device = &backend.deviceContext;
	q.outputCount = &count;
	if(fnQuery(nil, &q.header) != FFX_API_RETURN_OK || count == 0)
		return;
	uint64_t ids[UPSCALE_MAX_VERSIONS];
	const char *names[UPSCALE_MAX_VERSIONS];
	if(count > UPSCALE_MAX_VERSIONS)
		count = UPSCALE_MAX_VERSIONS;
	memset(names, 0, sizeof(names));
	q.versionIds = ids;
	q.versionNames = names;
	if(fnQuery(nil, &q.header) != FFX_API_RETURN_OK)
		return;
	for(uint64_t i = 0; i < count; i++){
		UpscaleVersion *v = &versions[numVersions++];
		v->id = ids[i];
		// names may be overwritten by later queries
		snprintf(v->name, sizeof(v->name), "%s", names[i] ? names[i] : "FSR");
		const char *s = v->name;
		while(*s && (*s < '0' || *s > '9'))
			s++;
		v->major = atoi(s);
		size_t len = strlen(v->name);
		v->driver = len > 0 && v->name[len-1] == '*';
	}
}

bool32
upscaleSupported(void)
{
	if(vkGlobals.device == VK_NULL_HANDLE || !loadLoader())
		return 0;
	if(versionsDevice != vkGlobals.device)
		queryVersions();
	return numVersions > 0;
}

int32
upscaleGetVersions(UpscaleVersion *out, int32 max)
{
	if(!upscaleSupported())
		return 0;
	int32 n = numVersions < max ? numVersions : max;
	memcpy(out, versions, n*sizeof(UpscaleVersion));
	return n;
}

void
fsrMessage(uint32_t type, const wchar_t *msg)
{
	fprintf(stderr, "fsr %s: %ls\n", type == FFX_API_MESSAGE_TYPE_ERROR ? "error" : "warning", msg);
}

static void
destroyContextCB(void *arg)
{
	UpscaleContext *c = (UpscaleContext*)arg;
	fnDestroyContext(&c->ctx, nil);
	rwFree(c);
}

void
upscaleDestroy(void)
{
	if(current == nil)
		return;
	deferDestroy(destroyContextCB, current);
	current = nil;
	activeName[0] = '\0';
	releaseSceneImages();
}

void
upscaleShutdown(void)
{
	if(current){
		deviceWaitIdle();
		destroyContextCB(current);
		current = nil;
	}
	activeName[0] = '\0';
	releaseSceneImages();
	versionsDevice = VK_NULL_HANDLE;
	numVersions = 0;
	// the dll stays loaded, deferred destroys may still call into it
}

static uint32
createFlags(uint32 flags)
{
	uint32 f = 0;
	if(flags & UPSCALE_HDR) f |= FFX_UPSCALE_ENABLE_HIGH_DYNAMIC_RANGE;
	if(flags & UPSCALE_DEPTH_INVERTED) f |= FFX_UPSCALE_ENABLE_DEPTH_INVERTED;
	if(flags & UPSCALE_DEPTH_INFINITE) f |= FFX_UPSCALE_ENABLE_DEPTH_INFINITE;
	if(flags & UPSCALE_AUTO_EXPOSURE) f |= FFX_UPSCALE_ENABLE_AUTO_EXPOSURE;
	if(flags & UPSCALE_JITTERED_MOTION) f |= FFX_UPSCALE_ENABLE_MOTION_VECTORS_JITTER_CANCELLATION;
	if(flags & UPSCALE_DISPLAY_MOTION) f |= FFX_UPSCALE_ENABLE_DISPLAY_RESOLUTION_MOTION_VECTORS;
	if(flags & UPSCALE_DYNAMIC_RESOLUTION) f |= FFX_UPSCALE_ENABLE_DYNAMIC_RESOLUTION;
	if(flags & UPSCALE_NON_LINEAR) f |= FFX_UPSCALE_ENABLE_NON_LINEAR_COLORSPACE;
	if(flags & UPSCALE_DEBUG_CHECKS) f |= FFX_UPSCALE_ENABLE_DEBUG_CHECKING;
	return f;
}

bool32
upscaleCreate(uint32 renderWidth, uint32 renderHeight, uint32 displayWidth, uint32 displayHeight,
	uint32 flags, uint64 versionId)
{
	upscaleDestroy();
	if(!upscaleSupported() || renderWidth == 0 || renderHeight == 0 || displayWidth == 0 || displayHeight == 0)
		return 0;

	UpscaleContext *c = (UpscaleContext*)rwMalloc(sizeof(UpscaleContext), MEMDUR_EVENT | ID_DRIVER);
	memset(c, 0, sizeof(*c));
	c->flags = flags;
	c->renderWidth = renderWidth;
	c->renderHeight = renderHeight;
	c->displayWidth = displayWidth;
	c->displayHeight = displayHeight;
	c->versionId = versionId;
	c->desc.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE;
	c->desc.flags = createFlags(flags);
	c->desc.maxRenderSize.width = renderWidth;
	c->desc.maxRenderSize.height = renderHeight;
	c->desc.maxUpscaleSize.width = displayWidth;
	c->desc.maxUpscaleSize.height = displayHeight;
	if(flags & UPSCALE_DEBUG_CHECKS)
		c->desc.fpMessage = fsrMessage;
	fsrBackendDesc(&c->backend);
	c->version.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE_VERSION;
	c->version.version = FFX_UPSCALER_VERSION;
	c->desc.header.pNext = &c->backend.header;
	c->backend.header.pNext = &c->version.header;
	if(versionId){
		c->versionOverride.header.type = FFX_API_DESC_TYPE_OVERRIDE_VERSION;
		c->versionOverride.versionId = versionId;
		c->version.header.pNext = &c->versionOverride.header;
	}

	ffxReturnCode_t ret = fnCreateContext(&c->ctx, &c->desc.header, nil);
	if(ret != FFX_API_RETURN_OK){
		fprintf(stderr, "fsr: no context, error %u\n", ret);
		rwFree(c);
		return 0;
	}
	current = c;

	ffxQueryGetProviderVersion pv;
	memset(&pv, 0, sizeof(pv));
	pv.header.type = FFX_API_QUERY_DESC_TYPE_GET_PROVIDER_VERSION;
	if(fnQuery(&c->ctx, &pv.header) == FFX_API_RETURN_OK && pv.versionName)
		snprintf(activeName, sizeof(activeName), "%s", pv.versionName);
	else
		snprintf(activeName, sizeof(activeName), "FSR");
	return 1;
}

const char*
upscaleActiveVersion(void)
{
	return current ? activeName : nil;
}

// on the context, else on the device without one
static bool32
query(ffxQueryDescHeader *q)
{
	if(current)
		return fnQuery(&current->ctx, q) == FFX_API_RETURN_OK;
	if(!upscaleSupported())
		return 0;
	ffxCreateBackendVKDesc backend;
	fsrBackendDesc(&backend);
	q->pNext = &backend.header;
	bool32 ok = fnQuery(nil, q) == FFX_API_RETURN_OK;
	q->pNext = nil;
	return ok;
}

bool32
upscaleRenderSize(int32 quality, uint32 displayWidth, uint32 displayHeight, uint32 *renderWidth, uint32 *renderHeight)
{
	if(quality < UPSCALE_NATIVE_AA || quality > UPSCALE_ULTRA_PERFORMANCE)
		return 0;
	uint32_t w = 0, h = 0;
	ffxQueryDescUpscaleGetRenderResolutionFromQualityMode q;
	memset(&q, 0, sizeof(q));
	q.header.type = FFX_API_QUERY_DESC_TYPE_UPSCALE_GETRENDERRESOLUTIONFROMQUALITYMODE;
	q.displayWidth = displayWidth;
	q.displayHeight = displayHeight;
	// UpscaleQuality is ffx's FfxApiUpscaleQualityMode
	q.qualityMode = quality;
	q.pOutRenderWidth = &w;
	q.pOutRenderHeight = &h;
	if(!query(&q.header) || w == 0 || h == 0)
		return 0;
	*renderWidth = w;
	*renderHeight = h;
	return 1;
}

int32
upscaleJitterPhaseCount(uint32 renderWidth, uint32 displayWidth)
{
	int32_t count = 0;
	ffxQueryDescUpscaleGetJitterPhaseCount q;
	memset(&q, 0, sizeof(q));
	q.header.type = FFX_API_QUERY_DESC_TYPE_UPSCALE_GETJITTERPHASECOUNT;
	q.renderWidth = renderWidth;
	q.displayWidth = displayWidth;
	q.pOutPhaseCount = &count;
	if(!query(&q.header))
		return 0;
	return count;
}

bool32
upscaleJitterOffset(int32 index, int32 phaseCount, float32 *x, float32 *y)
{
	float jx = 0.0f, jy = 0.0f;
	ffxQueryDescUpscaleGetJitterOffset q;
	memset(&q, 0, sizeof(q));
	q.header.type = FFX_API_QUERY_DESC_TYPE_UPSCALE_GETJITTEROFFSET;
	q.index = index;
	q.phaseCount = phaseCount;
	q.pOutX = &jx;
	q.pOutY = &jy;
	if(!query(&q.header))
		return 0;
	*x = jx;
	*y = jy;
	return 1;
}

FfxApiResource
fsrImageResource(const UpscaleImage *img, uint32 state)
{
	FfxApiResource res;
	memset(&res, 0, sizeof(res));
	if(img->image == VK_NULL_HANDLE)
		return res;
	VkImageCreateInfo ci = { VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
	ci.imageType = VK_IMAGE_TYPE_2D;
	ci.format = (VkFormat)img->format;
	ci.extent.width = img->width;
	ci.extent.height = img->height;
	ci.extent.depth = 1;
	ci.mipLevels = 1;
	ci.arrayLayers = 1;
	ci.samples = VK_SAMPLE_COUNT_1_BIT;
	ci.usage = img->usage;
	return ffxApiGetResourceVK((void*)img->image, ffxApiGetImageResourceDescriptionVK(img->image, ci, 0), state);
}

static void
initBarrier(VkImageMemoryBarrier2 *b, const UpscaleImage *img, VkImageLayout oldLayout, VkImageLayout newLayout)
{
	memset(b, 0, sizeof(*b));
	b->sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
	b->oldLayout = oldLayout;
	b->newLayout = newLayout;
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
}

bool32
upscaleDispatch(const UpscaleDispatch *d)
{
	if(current == nil)
		return 0;
	if(d->color.image == VK_NULL_HANDLE || d->depth.image == VK_NULL_HANDLE ||
	   d->motion.image == VK_NULL_HANDLE || d->output.image == VK_NULL_HANDLE ||
	   (d->output.usage & VK_IMAGE_USAGE_STORAGE_BIT) == 0)
		return 0;

	beginFrame();
	if(inRendering())
		endRendering();
	VkCommandBuffer cmd = recordCmd();

	// the inputs are read in compute in SHADER_READ_ONLY_OPTIMAL, the output written in GENERAL.
	// the backend puts them back in those when it's done
	const UpscaleImage *images[NUM_IMAGES] = {
		&d->color, &d->depth, &d->motion, &d->reactive, &d->transparency, &d->output
	};
	VkImageMemoryBarrier2 before[NUM_IMAGES], after[NUM_IMAGES];
	uint32 n = 0;
	for(int32 i = 0; i < NUM_IMAGES; i++){
		const UpscaleImage *img = images[i];
		if(img->image == VK_NULL_HANDLE)
			continue;
		bool32 isOutput = i == OUTPUT_IMAGE;
		VkImageLayout from = (VkImageLayout)img->layout;
		VkImageLayout use = isOutput ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
		VkImageLayout to = img->finalLayout != VK_IMAGE_LAYOUT_UNDEFINED ? (VkImageLayout)img->finalLayout :
			from != VK_IMAGE_LAYOUT_UNDEFINED ? from : use;
		VkPipelineStageFlags2 stage;
		VkAccessFlags2 access;

		// always, even without a layout change: layoutMasks' read stages are the fragment shader's
		initBarrier(&before[n], img, from, use);
		layoutMasks(from, &stage, &access);
		before[n].srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
		before[n].srcAccessMask = access;
		before[n].dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
		before[n].dstAccessMask = isOutput ? VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT :
			VK_ACCESS_2_SHADER_READ_BIT;

		initBarrier(&after[n], img, use, to);
		layoutMasks(to, &stage, &access);
		after[n].srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
		after[n].srcAccessMask = isOutput ? VK_ACCESS_2_SHADER_WRITE_BIT : 0;
		after[n].dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
		after[n].dstAccessMask = access;
		n++;
	}
	VkDependencyInfo dep = { VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
	dep.imageMemoryBarrierCount = n;
	dep.pImageMemoryBarriers = before;
	vkCmdPipelineBarrier2(cmd, &dep);

	ffxDispatchDescUpscale u;
	memset(&u, 0, sizeof(u));
	u.header.type = FFX_API_DISPATCH_DESC_TYPE_UPSCALE;
	u.commandList = cmd;
	u.color = fsrImageResource(&d->color, FFX_API_RESOURCE_STATE_COMPUTE_READ);
	u.depth = fsrImageResource(&d->depth, FFX_API_RESOURCE_STATE_COMPUTE_READ);
	u.motionVectors = fsrImageResource(&d->motion, FFX_API_RESOURCE_STATE_COMPUTE_READ);
	u.reactive = fsrImageResource(&d->reactive, FFX_API_RESOURCE_STATE_COMPUTE_READ);
	u.transparencyAndComposition = fsrImageResource(&d->transparency, FFX_API_RESOURCE_STATE_COMPUTE_READ);
	u.output = fsrImageResource(&d->output, FFX_API_RESOURCE_STATE_UNORDERED_ACCESS);
	u.jitterOffset.x = d->jitter[0];
	u.jitterOffset.y = d->jitter[1];
	u.motionVectorScale.x = d->motionScale[0];
	u.motionVectorScale.y = d->motionScale[1];
	u.renderSize.width = d->renderWidth ? d->renderWidth : current->renderWidth;
	u.renderSize.height = d->renderHeight ? d->renderHeight : current->renderHeight;
	u.upscaleSize.width = d->output.width;
	u.upscaleSize.height = d->output.height;
	u.enableSharpening = d->sharpness > 0.0f;
	u.sharpness = d->sharpness;
	u.frameTimeDelta = d->frameTimeMs;
	u.preExposure = 1.0f;
	u.reset = d->reset != 0;
	u.cameraNear = d->cameraNear;
	u.cameraFar = d->cameraFar;
	u.cameraFovAngleVertical = d->fovY;
	// a unit is a metre
	u.viewSpaceToMetersFactor = 1.0f;
	if(current->flags & UPSCALE_NON_LINEAR)
		u.flags |= FFX_UPSCALE_FLAG_NON_LINEAR_COLOR_SRGB;
	ffxReturnCode_t ret = fnDispatch(&current->ctx, &u.header);
	dirtyCmdState();

	dep.pImageMemoryBarriers = after;
	vkCmdPipelineBarrier2(cmd, &dep);
	return ret == FFX_API_RETURN_OK;
}

/*
 * the main camera's scene (beginScene) upscaled into the swapchain
 */

// the colour is the frame's as shown, gamma encoded
static const uint32 SCENE_FLAGS = UPSCALE_AUTO_EXPOSURE | UPSCALE_NON_LINEAR;
// storage, not the swapchain's bgra
static const VkFormat OUTPUT_FORMAT = VK_FORMAT_R8G8B8A8_UNORM;
static const VkFormat REACTIVE_FORMAT = VK_FORMAT_R8_UNORM;
// the auto reactive mask's, as ffx's samples have them
static const float32 REACTIVE_SCALE = 1.0f;
static const float32 REACTIVE_CUTOFF = 0.2f;
static const float32 REACTIVE_BINARY = 0.9f;
static const uint32 REACTIVE_FLAGS = FFX_UPSCALE_AUTOREACTIVEFLAGS_APPLY_TONEMAP |
	FFX_UPSCALE_AUTOREACTIVEFLAGS_APPLY_THRESHOLD | FFX_UPSCALE_AUTOREACTIVEFLAGS_USE_COMPONENTS_MAX;
static const VkImageUsageFlags SCENE_COLOR_USAGE = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
	VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
static const VkImageUsageFlags SCENE_DEPTH_USAGE = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
	VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
static const VkImageUsageFlags SCENE_MOTION_USAGE = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
	VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;

struct SceneImage
{
	VkImage image;
	VmaAllocation alloc;
	VkImageLayout layout;
	VkExtent2D extent;
	VkFormat format;
	VkImageUsageFlags usage;
};

static SceneImage outputImage;	// display size
static SceneImage opaqueImage;	// the scene before what's see through, render size
static SceneImage reactiveImage;
static bool32 sceneUpscaling;	// begun this frame
static bool32 opaqueTaken;
// what a context failed for, not tried again
static uint32 failedRender[2], failedDisplay[2];
static uint64 failedVersion;

static void
destroySceneImageCB(void *arg)
{
	SceneImage *img = (SceneImage*)arg;
	vmaDestroyImage(vkGlobals.allocator, img->image, img->alloc);
	rwFree(img);
}

// the frames in flight may still use it
static void
retireSceneImage(SceneImage *img)
{
	if(img->image && vkGlobals.device){
		SceneImage *old = rwNewT(SceneImage, 1, MEMDUR_EVENT | ID_DRIVER);
		*old = *img;
		deferDestroy(destroySceneImageCB, old);
	}
	memset(img, 0, sizeof(*img));
}

static void
releaseSceneImages(void)
{
	retireSceneImage(&outputImage);
	retireSceneImage(&opaqueImage);
	retireSceneImage(&reactiveImage);
}

static bool32
reserveSceneImage(SceneImage *img, VkFormat format, VkExtent2D extent, VkImageUsageFlags usage)
{
	if(img->image && img->format == format && img->extent.width == extent.width && img->extent.height == extent.height)
		return 1;
	retireSceneImage(img);
	VkImageCreateInfo ici = { VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
	ici.imageType = VK_IMAGE_TYPE_2D;
	ici.format = format;
	ici.extent.width = extent.width;
	ici.extent.height = extent.height;
	ici.extent.depth = 1;
	ici.mipLevels = 1;
	ici.arrayLayers = 1;
	ici.samples = VK_SAMPLE_COUNT_1_BIT;
	ici.tiling = VK_IMAGE_TILING_OPTIMAL;
	ici.usage = usage;
	ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
	ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
	VmaAllocationCreateInfo aci = {};
	aci.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
	aci.flags = VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT;
	if(vmaCreateImage(vkGlobals.allocator, &ici, &aci, &img->image, &img->alloc, nil) != VK_SUCCESS){
		memset(img, 0, sizeof(*img));
		return 0;
	}
	img->layout = VK_IMAGE_LAYOUT_UNDEFINED;
	img->extent = extent;
	img->format = format;
	img->usage = usage;
	return 1;
}

bool32
upscaleBeginScene(int32 quality, uint64 versionId)
{
	beginFrame();
	if(!vkGlobals.frameStarted || vkGlobals.msaaSamples > 1 || !motionSupported() || !upscaleSupported())
		return 0;
	uint32 dw = vkGlobals.extent.width;
	uint32 dh = vkGlobals.extent.height;
	uint32 rw, rh;
	if(!upscaleRenderSize(quality, dw, dh, &rw, &rh))
		return 0;
	if(current == nil || current->renderWidth != rw || current->renderHeight != rh ||
	   current->displayWidth != dw || current->displayHeight != dh || current->versionId != versionId){
		if(failedRender[0] == rw && failedRender[1] == rh && failedDisplay[0] == dw && failedDisplay[1] == dh &&
		   failedVersion == versionId)
			return 0;
		if(!upscaleCreate(rw, rh, dw, dh, SCENE_FLAGS, versionId)){
			failedRender[0] = rw;
			failedRender[1] = rh;
			failedDisplay[0] = dw;
			failedDisplay[1] = dh;
			failedVersion = versionId;
			return 0;
		}
	}
	if(!beginScene(rw, rh))
		return 0;
	setMotionJitter(upscaleJitterPhaseCount(rw, dw));
	setTextureLodBias(upscaleMipBias(rw, dw));
	sceneUpscaling = 1;
	opaqueTaken = 0;
	return 1;
}

void
upscaleSceneOpaque(void)
{
	Camera *cam = (Camera*)engine->currentCamera;
	if(!sceneUpscaling || opaqueTaken || !sceneActive() || cam == nil ||
	   cam->frameBuffer->parent->type != Raster::CAMERA)
		return;
	VkExtent2D ext = getCameraExtent();
	if(!reserveSceneImage(&opaqueImage, vkGlobals.colorFormat, ext,
	                      VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT))
		return;
	bool32 wasRendering = inRendering();
	endRendering();
	VkCommandBuffer cmd = recordCmd();
	TracyVkZone(tracyCtx, cmd, "fsr opaque copy");
	// the old contents go
	transitionImage(cmd, opaqueImage.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
		VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
	opaqueImage.layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
	opaqueTaken = blitTargetColorImage(opaqueImage.image, ext.width, ext.height);
	if(wasRendering)
		beginRendering();
}

// from any use to the compute's
static void
computeBarrier(VkImageMemoryBarrier2 *b, VkImage image, VkImageAspectFlags aspect, VkImageLayout from, VkImageLayout to)
{
	VkPipelineStageFlags2 stage;
	VkAccessFlags2 access;
	layoutMasks(from, &stage, &access);
	memset(b, 0, sizeof(*b));
	b->sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
	b->srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
	b->srcAccessMask = access;
	b->dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
	b->dstAccessMask = to == VK_IMAGE_LAYOUT_GENERAL ? VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT :
		VK_ACCESS_2_SHADER_READ_BIT;
	b->oldLayout = from;
	b->newLayout = to;
	b->srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	b->dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	b->image = image;
	b->subresourceRange.aspectMask = aspect;
	b->subresourceRange.levelCount = 1;
	b->subresourceRange.layerCount = 1;
}

static UpscaleImage
sceneImageDesc(VkImage image, VkFormat format, VkExtent2D extent, VkImageUsageFlags usage, VkImageLayout layout)
{
	UpscaleImage u;
	memset(&u, 0, sizeof(u));
	u.image = image;
	u.format = format;
	u.width = extent.width;
	u.height = extent.height;
	u.usage = usage;
	u.layout = layout;
	return u;
}

// fsr's reactive mask from the scene's difference to its opaque copy: what's see through doesn't ghost
static bool32
generateReactive(VkCommandBuffer cmd, VkImageLayout *colorLayout, VkExtent2D ext)
{
	if(!opaqueTaken || !reserveSceneImage(&reactiveImage, REACTIVE_FORMAT, ext,
	                                      VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT))
		return 0;
	VkImageMemoryBarrier2 b[3];
	computeBarrier(&b[0], opaqueImage.image, VK_IMAGE_ASPECT_COLOR_BIT, opaqueImage.layout,
		VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
	computeBarrier(&b[1], getCameraImage(), VK_IMAGE_ASPECT_COLOR_BIT, *colorLayout,
		VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
	// all of it is written
	computeBarrier(&b[2], reactiveImage.image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
		VK_IMAGE_LAYOUT_GENERAL);
	VkDependencyInfo dep = { VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
	dep.imageMemoryBarrierCount = 3;
	dep.pImageMemoryBarriers = b;
	vkCmdPipelineBarrier2(cmd, &dep);
	opaqueImage.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	*colorLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	reactiveImage.layout = VK_IMAGE_LAYOUT_GENERAL;

	UpscaleImage opaque = sceneImageDesc(opaqueImage.image, opaqueImage.format, ext, opaqueImage.usage,
		opaqueImage.layout);
	UpscaleImage color = sceneImageDesc(getCameraImage(), vkGlobals.colorFormat, ext, SCENE_COLOR_USAGE,
		*colorLayout);
	UpscaleImage reactive = sceneImageDesc(reactiveImage.image, reactiveImage.format, ext, reactiveImage.usage,
		reactiveImage.layout);
	ffxDispatchDescUpscaleGenerateReactiveMask g;
	memset(&g, 0, sizeof(g));
	g.header.type = FFX_API_DISPATCH_DESC_TYPE_UPSCALE_GENERATEREACTIVEMASK;
	g.commandList = cmd;
	g.colorOpaqueOnly = fsrImageResource(&opaque, FFX_API_RESOURCE_STATE_COMPUTE_READ);
	g.colorPreUpscale = fsrImageResource(&color, FFX_API_RESOURCE_STATE_COMPUTE_READ);
	g.outReactive = fsrImageResource(&reactive, FFX_API_RESOURCE_STATE_UNORDERED_ACCESS);
	g.renderSize.width = ext.width;
	g.renderSize.height = ext.height;
	g.scale = REACTIVE_SCALE;
	g.cutoffThreshold = REACTIVE_CUTOFF;
	g.binaryValue = REACTIVE_BINARY;
	g.flags = REACTIVE_FLAGS;
	ffxReturnCode_t ret = fnDispatch(&current->ctx, &g.header);
	dirtyCmdState();
	return ret == FFX_API_RETURN_OK;
}

bool32
upscaleEndScene(float32 sharpness, float32 frameTimeMs)
{
	if(!sceneUpscaling)
		return 0;
	sceneUpscaling = 0;
	if(!sceneActive())
		return 0;
	Camera *cam = (Camera*)engine->currentCamera;
	VkExtent2D ext = getCameraExtent();
	MotionInfo mi;
	bool32 ok = current && cam &&
		(getMotionInfo(&mi) || motionResolve() && getMotionInfo(&mi)) &&
		mi.width == ext.width && mi.height == ext.height &&
		reserveSceneImage(&outputImage, OUTPUT_FORMAT, vkGlobals.extent,
		                  VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
	if(ok){
		endRendering();
		VkCommandBuffer cmd = recordCmd();
		TracyVkZone(tracyCtx, cmd, "fsr");
		VkImageLayout *colorLayout = getCameraLayout();
		bool32 reactive = generateReactive(cmd, colorLayout, ext);

		UpscaleDispatch d;
		memset(&d, 0, sizeof(d));
		d.color = sceneImageDesc(getCameraImage(), vkGlobals.colorFormat, ext, SCENE_COLOR_USAGE, *colorLayout);
		d.depth = sceneImageDesc(mi.depth, (VkFormat)mi.depthFormat, ext, SCENE_DEPTH_USAGE,
			(VkImageLayout)mi.depthLayout);
		d.motion = sceneImageDesc(mi.motion, (VkFormat)mi.motionFormat, ext, SCENE_MOTION_USAGE,
			(VkImageLayout)mi.motionLayout);
		if(reactive)
			d.reactive = sceneImageDesc(reactiveImage.image, reactiveImage.format, ext, reactiveImage.usage,
				reactiveImage.layout);
		d.output = sceneImageDesc(outputImage.image, outputImage.format, outputImage.extent, outputImage.usage,
			VK_IMAGE_LAYOUT_UNDEFINED);
		d.output.finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
		// uv to pixels
		d.motionScale[0] = (float32)mi.width;
		d.motionScale[1] = (float32)mi.height;
		d.jitter[0] = mi.jitter[0];
		d.jitter[1] = mi.jitter[1];
		d.renderWidth = ext.width;
		d.renderHeight = ext.height;
		d.frameTimeMs = frameTimeMs;
		d.cameraNear = cam->nearPlane;
		d.cameraFar = cam->farPlane;
		d.fovY = 2.0f*atanf(cam->viewWindow.y);
		d.sharpness = sharpness < 0.0f ? 0.0f : sharpness > 1.0f ? 1.0f : sharpness;
		d.reset = mi.reset;
		ok = upscaleDispatch(&d);
		outputImage.layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
		if(ok)
			frameGenPrepare(&d, cam);
	}
	if(ok)
		endSceneWith(outputImage.image, &outputImage.layout, outputImage.extent);
	else
		endScene();
	return ok;
}

}
}

#endif
