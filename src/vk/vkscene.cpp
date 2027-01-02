#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>

#include <algorithm>
#include <atomic>
#include <cmath>

#include "../rwbase.h"
#include "../rwerror.h"
#include "../rwplg.h"
#include "../rwengine.h"
#include "../rwpipeline.h"
#include "../rwobjects.h"

#include "rwvk.h"
#include "rwvkpipe.h"
#ifdef RW_VULKAN
#include "vkdevice.h"
#include "vkstream.h"
#include "vkraster.h"
#include "vkstate.h"
#include "vktarget.h"
#include "vkscene.h"
#include <tracy/Tracy.hpp>

#define PLUGIN_ID ID_DRIVER

namespace rw {
namespace vk {

// the cameras still draw to a screen of its full size, only the image and the depth under them are smaller. so nothing
// above knows, what's in pixels is scaled by the viewport

#include "shaders/spv/scene_frag.spv.inc"

struct SceneTarget
{
	VkImage image;
	VmaAllocation alloc;
	VkImageView view;
	VkDescriptorPool pool;
	VkDescriptorSet set;
	VkExtent2D extent;
	VkFormat format;
};
static SceneTarget scene;
static VkImageLayout sceneLayout;
static VkDescriptorSetLayout sceneSetLayout;
static VkPipelineLayout scenePipeLayout;
static VkPipeline scenePipeline;
static VkFormat scenePipelineFormat, scenePipelineDepth;
static bool32 sceneFailed;

struct OverlayDepth
{
	VkImage image;
	VmaAllocation alloc;
	VkImageView view;
	VkExtent2D extent;
	VkFormat format;
};
static OverlayDepth overlayDepth;

static std::atomic<float32> wantedScale(1.0f);
static VkExtent2D frameExtent;
static bool32 frameScaled;
static int32 frameMipBias;
static uint32 mipBiasSerial;
static bool32 sceneActive;

void setSceneScale(float32 scale) { wantedScale = scale; }

static void
scaleBy(float32 scale, int32 *w, int32 *h)
{
	// whole blocks of 2x2 pixels for the passes of half the size
	*w = std::max((int32)(*w*scale + 1.0f) & ~1, 2);
	*h = std::max((int32)(*h*scale + 1.0f) & ~1, 2);
}

void
sceneNewFrame(void)
{
	const float32 scale = wantedScale;
	sceneActive = 0;
	frameExtent = vkGlobals.extent;
	frameScaled = scale > 0.0f && scale < 1.0f && !sceneFailed;
	if(frameScaled){
		int32 w = frameExtent.width, h = frameExtent.height;
		scaleBy(scale, &w, &h);
		frameExtent.width = w;
		frameExtent.height = h;
	}
	int32 bias = 0;
#ifndef __APPLE__	// metal's samplers don't have it
	if(frameScaled)
		bias = std::min((int32)(-2.0f*std::log2(scale) + 0.5f), (int32)MAX_MIP_BIAS);
#endif
	if(bias != frameMipBias){
		frameMipBias = bias;
		mipBiasSerial++;
	}
}

bool32 sceneScaled(void) { return frameScaled; }
bool32 inScene(void) { return sceneActive; }
int32 getSceneMipBias(void) { return frameMipBias; }
uint32 getSceneMipBiasSerial(void) { return mipBiasSerial; }
VkExtent2D getSceneExtent(void) { return frameScaled ? frameExtent : vkGlobals.extent; }
VkExtent2D getScreenExtent(void) { return sceneActive ? frameExtent : vkGlobals.extent; }
VkImage getSceneImage(void) { return scene.image; }
VkImageView getSceneView(void) { return scene.view; }
VkImageLayout *getSceneLayout(void) { return &sceneLayout; }
VkImage getOverlayDepth(void) { return overlayDepth.image; }

static void
destroyOverlayDepth(OverlayDepth *d)
{
	if(d->view)
		vkDestroyImageView(vkGlobals.device, d->view, nil);
	if(d->image)
		vmaDestroyImage(vkGlobals.allocator, d->image, d->alloc);
	memset(d, 0, sizeof(*d));
}

static void
destroyOverlayDepthCB(void *arg)
{
	destroyOverlayDepth((OverlayDepth*)arg);
	rwFree(arg);
}

VkImageView
getOverlayDepthView(void)
{
	OverlayDepth *d = &overlayDepth;
	if(d->image && d->format == vkGlobals.depthFormat &&
	   d->extent.width == vkGlobals.extent.width && d->extent.height == vkGlobals.extent.height)
		return d->view;
	if(d->image){
		OverlayDepth *old = rwNewT(OverlayDepth, 1, MEMDUR_EVENT | ID_DRIVER);
		*old = *d;
		deferDestroy(destroyOverlayDepthCB, old);
		memset(d, 0, sizeof(*d));
	}
	VkImageCreateInfo ici = { VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
	ici.imageType = VK_IMAGE_TYPE_2D;
	ici.format = vkGlobals.depthFormat;
	ici.extent.width = vkGlobals.extent.width;
	ici.extent.height = vkGlobals.extent.height;
	ici.extent.depth = 1;
	ici.mipLevels = 1;
	ici.arrayLayers = 1;
	ici.samples = VK_SAMPLE_COUNT_1_BIT;
	ici.tiling = VK_IMAGE_TILING_OPTIMAL;
	// optimisation: a tiled gpu has it in its tiles alone, without memory
	ici.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSIENT_ATTACHMENT_BIT;
	VmaAllocationCreateInfo aci = {};
	aci.usage = VMA_MEMORY_USAGE_AUTO;
	aci.flags = VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT;
	aci.preferredFlags = VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT;
	if(vmaCreateImage(vkGlobals.allocator, &ici, &aci, &d->image, &d->alloc, nil) != VK_SUCCESS){
		d->image = VK_NULL_HANDLE;
		return VK_NULL_HANDLE;
	}
	VkImageViewCreateInfo vci = { VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
	vci.image = d->image;
	vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
	vci.format = ici.format;
	vci.subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT |
		(hasStencil(ici.format) ? VK_IMAGE_ASPECT_STENCIL_BIT : 0);
	vci.subresourceRange.levelCount = 1;
	vci.subresourceRange.layerCount = 1;
	if(vkCreateImageView(vkGlobals.device, &vci, nil, &d->view) != VK_SUCCESS){
		d->view = VK_NULL_HANDLE;
		destroyOverlayDepth(d);
		return VK_NULL_HANDLE;
	}
	d->format = ici.format;
	d->extent = vkGlobals.extent;
	return d->view;
}

void
scaleToScene(int32 *w, int32 *h)
{
	const float32 scale = wantedScale;
	if(scale > 0.0f && scale < 1.0f)
		scaleBy(scale, w, h);
}

static void
destroySceneTarget(SceneTarget *t)
{
	if(t->pool)
		vkDestroyDescriptorPool(vkGlobals.device, t->pool, nil);
	if(t->view)
		vkDestroyImageView(vkGlobals.device, t->view, nil);
	if(t->image)
		vmaDestroyImage(vkGlobals.allocator, t->image, t->alloc);
	memset(t, 0, sizeof(*t));
}

static void
destroySceneTargetCB(void *arg)
{
	destroySceneTarget((SceneTarget*)arg);
	rwFree(arg);
}

static void
destroyScenePipelineCB(void *arg)
{
	vkDestroyPipeline(vkGlobals.device, (VkPipeline)arg, nil);
}

void
closeScene(void)
{
	destroySceneTarget(&scene);
	destroyOverlayDepth(&overlayDepth);
	if(scenePipeline)
		vkDestroyPipeline(vkGlobals.device, scenePipeline, nil);
	if(scenePipeLayout)
		vkDestroyPipelineLayout(vkGlobals.device, scenePipeLayout, nil);
	if(sceneSetLayout)
		vkDestroyDescriptorSetLayout(vkGlobals.device, sceneSetLayout, nil);
	scenePipeline = VK_NULL_HANDLE;
	scenePipeLayout = VK_NULL_HANDLE;
	sceneSetLayout = VK_NULL_HANDLE;
	sceneActive = 0;
	frameScaled = 0;
	sceneFailed = 0;
}

static bool32
makeScenePipeline(void)
{
	if(scenePipeLayout == VK_NULL_HANDLE){
		VkDescriptorSetLayoutBinding bind = {};
		bind.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
		bind.descriptorCount = 1;
		bind.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
		VkDescriptorSetLayoutCreateInfo linfo = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
		linfo.bindingCount = 1;
		linfo.pBindings = &bind;
		if(sceneSetLayout == VK_NULL_HANDLE &&
		   vkCreateDescriptorSetLayout(vkGlobals.device, &linfo, nil, &sceneSetLayout) != VK_SUCCESS){
			sceneSetLayout = VK_NULL_HANDLE;
			return 0;
		}
		VkPipelineLayoutCreateInfo pinfo = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
		pinfo.setLayoutCount = 1;
		pinfo.pSetLayouts = &sceneSetLayout;
		if(vkCreatePipelineLayout(vkGlobals.device, &pinfo, nil, &scenePipeLayout) != VK_SUCCESS){
			scenePipeLayout = VK_NULL_HANDLE;
			return 0;
		}
	}
	if(scenePipeline && scenePipelineFormat == vkGlobals.colorFormat && scenePipelineDepth == vkGlobals.depthFormat)
		return 1;
	if(scenePipeline)
		deferDestroy(destroyScenePipelineCB, (void*)scenePipeline);
	scenePipelineFormat = vkGlobals.colorFormat;
	scenePipelineDepth = vkGlobals.depthFormat;
	return makeScreenPipeline(scenePipeLayout, scene_frag_spv, sizeof(scene_frag_spv), &scenePipeline, scenePipelineDepth);
}

static bool32
createSceneTarget(SceneTarget *t, VkExtent2D extent)
{
	memset(t, 0, sizeof(*t));
	t->extent = extent;
	t->format = vkGlobals.colorFormat;
	VkImageCreateInfo ici = { VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
	ici.imageType = VK_IMAGE_TYPE_2D;
	ici.format = t->format;
	ici.extent.width = extent.width;
	ici.extent.height = extent.height;
	ici.extent.depth = 1;
	ici.mipLevels = 1;
	ici.arrayLayers = 1;
	ici.samples = VK_SAMPLE_COUNT_1_BIT;
	ici.tiling = VK_IMAGE_TILING_OPTIMAL;
	ici.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
		VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
	VmaAllocationCreateInfo aci = {};
	aci.usage = VMA_MEMORY_USAGE_AUTO;
	aci.flags = VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT;
	VkImageViewCreateInfo vci = { VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
	vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
	vci.format = t->format;
	vci.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
	vci.subresourceRange.levelCount = 1;
	vci.subresourceRange.layerCount = 1;
	VkDescriptorPoolSize size = { VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1 };
	VkDescriptorPoolCreateInfo dinfo = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
	dinfo.maxSets = 1;
	dinfo.poolSizeCount = 1;
	dinfo.pPoolSizes = &size;
	VkDescriptorSetAllocateInfo ainfo = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
	ainfo.descriptorSetCount = 1;
	ainfo.pSetLayouts = &sceneSetLayout;
	if(vmaCreateImage(vkGlobals.allocator, &ici, &aci, &t->image, &t->alloc, nil) != VK_SUCCESS)
		t->image = VK_NULL_HANDLE;
	else{
		vci.image = t->image;
		if(vkCreateImageView(vkGlobals.device, &vci, nil, &t->view) != VK_SUCCESS)
			t->view = VK_NULL_HANDLE;
		else if(vkCreateDescriptorPool(vkGlobals.device, &dinfo, nil, &t->pool) != VK_SUCCESS)
			t->pool = VK_NULL_HANDLE;
		else{
			ainfo.descriptorPool = t->pool;
			if(vkAllocateDescriptorSets(vkGlobals.device, &ainfo, &t->set) == VK_SUCCESS){
				VkDescriptorImageInfo img = {};
				img.sampler = getSampler(Texture::LINEAR, Texture::CLAMP, Texture::CLAMP, 1, 0);
				img.imageView = t->view;
				img.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
				VkWriteDescriptorSet w = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
				w.dstSet = t->set;
				w.descriptorCount = 1;
				w.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
				w.pImageInfo = &img;
				vkUpdateDescriptorSets(vkGlobals.device, 1, &w, 0, nil);
				return 1;
			}
		}
	}
	destroySceneTarget(t);
	return 0;
}

void
beginScene(void)
{
	beginFrame();
	if(!vkGlobals.frameStarted || !frameScaled || sceneActive)
		return;
	ZoneScopedN("vk beginScene");
	endRendering();
	if(!makeScenePipeline() || getOverlayDepthView() == VK_NULL_HANDLE){
		sceneFailed = 1;
		return;
	}
	if(scene.image == VK_NULL_HANDLE || scene.format != vkGlobals.colorFormat ||
	   scene.extent.width != frameExtent.width || scene.extent.height != frameExtent.height){
		// the frames in flight still use it
		if(scene.image){
			SceneTarget *old = rwNewT(SceneTarget, 1, MEMDUR_EVENT | ID_DRIVER);
			*old = scene;
			deferDestroy(destroySceneTargetCB, old);
		}
		if(!createSceneTarget(&scene, frameExtent)){
			sceneFailed = 1;
			return;
		}
	}
	// nothing is kept of the last frame's
	sceneLayout = VK_IMAGE_LAYOUT_UNDEFINED;
	sceneActive = 1;
}

void
dropScene(void)
{
	if(!sceneActive)
		return;
	resolveColor();
	sceneActive = 0;
}

struct StretchRecord
{
	VkPipeline pipeline;
	VkDescriptorSet set;
};

static void
recordStretch(VkCommandBuffer cmd, const void *data)
{
	const StretchRecord *r = (const StretchRecord*)data;
	vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, r->pipeline);
	vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, scenePipeLayout, 0, 1, &r->set, 0, nil);
	vkCmdDraw(cmd, 3, 1, 0, 0);
}

void
endScene(Camera *cam)
{
	if(!sceneActive)
		return;
	ZoneScopedN("vk endScene");
	endRendering();
	resolveColor();
	const bool32 drawn = sceneLayout != VK_IMAGE_LAYOUT_UNDEFINED;
	if(drawn)
		queueTransitionImage(scene.image, VK_IMAGE_ASPECT_COLOR_BIT, sceneLayout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
	sceneLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	sceneActive = 0;
	setScreenTarget(cam);
	if(!drawn)
		return;
	// optimisation: the first draw of the interface's pass, not one of its own
	beginRendering();
	StretchRecord rec = { scenePipeline, scene.set };
#ifdef TRACY_ENABLE
	static const char zoneName[] = "scene stretch";
	streamZoneBegin(zoneName, sizeof(zoneName)-1);
#endif
	streamCall(recordStretch, &rec, sizeof(rec));
#ifdef TRACY_ENABLE
	streamZoneEnd();
#endif
	dirtyCmdState();
}

}
}

#endif
