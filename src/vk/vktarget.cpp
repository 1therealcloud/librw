#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>

#include "../rwbase.h"
#include "../rwerror.h"
#include "../rwplg.h"
#include "../rwengine.h"
#include "../rwpipeline.h"
#include "../rwobjects.h"

#include "rwvk.h"
#include "rwvkpipe.h"
#include "vkdevice.h"
#include "vkstream.h"
#include "vkraster.h"
#include "vkstate.h"
#include "vktarget.h"
#include "vkshader.h"
#include "vkpipe.h"
#include "vkcontext.h"
#ifdef RW_VULKAN
#include "vktaa.h"
#include "vkscene.h"
#include "vkprofile.h"
#include <tracy/Tracy.hpp>
#endif

#define PLUGIN_ID ID_DRIVER

namespace rw {
namespace vk {

#ifdef RW_VULKAN

struct Target
{
	Raster *fb;		// camera's frame buffer, maybe a subraster
	Raster *zb;
	VkImage colorImage;
	VkImageView colorView;
	VkImageView depthView;
	uint32 samples;
	VkFormat colorFormat;
	VkFormat depthFormat;
	VkExtent2D extent;
	Rect rect;		// viewport in the image's rows
	bool bottomUp;	// camera textures keep gl's row order, row 0 is the bottom
	bool overlay;	// over the smaller world, without a z raster but with a depth view
};

static Target target;
static bool rendering;
// the multisampled images have what their single sampled ones don't yet
static bool colorDirty, depthDirty;
static bool32 farDepth;
static float32 plainProj[16];

const float32 *currentProjection(void) { return plainProj; }

void
layoutMasks(VkImageLayout layout, VkPipelineStageFlags2 *stage, VkAccessFlags2 *access)
{
	switch(layout){
	case VK_IMAGE_LAYOUT_UNDEFINED:
		*stage = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
		*access = 0;
		break;
	case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL:
		*stage = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
		*access = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
		break;
	case VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL:
	case VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL:
		*stage = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
		*access = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
		break;
	case VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL:
		*stage = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
			VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
		*access = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
		break;
	case VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL:
		*stage = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
		*access = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
		break;
	case VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL:
		*stage = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
		*access = VK_ACCESS_2_TRANSFER_READ_BIT;
		break;
	case VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL:
		*stage = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
		*access = VK_ACCESS_2_TRANSFER_WRITE_BIT;
		break;
	case VK_IMAGE_LAYOUT_PRESENT_SRC_KHR:
		// the semaphore orders presentation, nothing to wait on
		*stage = VK_PIPELINE_STAGE_2_NONE;
		*access = 0;
		break;
	default:
		*stage = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
		*access = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
		break;
	}
}

static bool32
makeImageBarrier(VkImageMemoryBarrier2 *out, VkImage image, VkImageAspectFlags aspect,
	VkImageLayout oldLayout, VkImageLayout newLayout)
{
	if(oldLayout == newLayout)
		return 0;
	VkImageMemoryBarrier2 b = { VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2 };
	layoutMasks(oldLayout, &b.srcStageMask, &b.srcAccessMask);
	layoutMasks(newLayout, &b.dstStageMask, &b.dstAccessMask);
	// the swapchain's acquire semaphore waits at color output, start the transition there too
	if(oldLayout == VK_IMAGE_LAYOUT_UNDEFINED || oldLayout == VK_IMAGE_LAYOUT_PRESENT_SRC_KHR){
		b.srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
		// the stand-in is the last frame's too
		b.srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
	}
	b.oldLayout = oldLayout;
	b.newLayout = newLayout;
	b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	b.image = image;
	b.subresourceRange.aspectMask = aspect;
	b.subresourceRange.levelCount = VK_REMAINING_MIP_LEVELS;
	b.subresourceRange.layerCount = VK_REMAINING_ARRAY_LAYERS;
	*out = b;
	return 1;
}

void
transitionImage(VkCommandBuffer cmd, VkImage image, VkImageAspectFlags aspect,
	VkImageLayout oldLayout, VkImageLayout newLayout)
{
	VkImageMemoryBarrier2 b;
	if(!makeImageBarrier(&b, image, aspect, oldLayout, newLayout))
		return;
	VkDependencyInfo dep = { VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
	dep.imageMemoryBarrierCount = 1;
	dep.pImageMemoryBarriers = &b;
	vkCmdPipelineBarrier2(cmd, &dep);
}

void
queueTransitionImage(VkImage image, VkImageAspectFlags aspect, VkImageLayout oldLayout, VkImageLayout newLayout)
{
	VkImageMemoryBarrier2 b;
	if(makeImageBarrier(&b, image, aspect, oldLayout, newLayout))
		streamBarrier(&b);
}

// color image of a camera raster, the swapchain for Raster::CAMERA
static void
transitionColor(VkCommandBuffer cmd, Raster *fb, VkImageLayout layout)
{
	if(fb->type == Raster::CAMERA){
		VkImageLayout *l = getSwapchainLayout();
		transitionImage(cmd, getSwapchainImage(), VK_IMAGE_ASPECT_COLOR_BIT, *l, layout);
		*l = layout;
	}else
		transitionRaster(cmd, fb, layout);
}

static void
queueTransitionColor(Raster *fb, VkImageLayout layout)
{
	if(fb->type == Raster::CAMERA){
		VkImageLayout *l = getSwapchainLayout();
		queueTransitionImage(getSwapchainImage(), VK_IMAGE_ASPECT_COLOR_BIT, *l, layout);
		*l = layout;
	}else
		queueTransitionRaster(fb, layout);
}

static Rect
getFramebufferRect(Raster *frameBuffer, VkExtent2D extent)
{
	Rect r;
	r.x = 0;
	r.y = 0;
	r.w = extent.width;
	r.h = extent.height;
	// Got a subraster, vulkan's y is from the top
	if(frameBuffer != frameBuffer->parent){
		r.x = frameBuffer->offsetX;
		r.y = frameBuffer->offsetY;
		r.w = frameBuffer->width;
		r.h = frameBuffer->height;
		if(inScene() && frameBuffer->parent->type == Raster::CAMERA){
			const float32 sx = (float32)getScreenExtent().width/vkGlobals.extent.width;
			const float32 sy = (float32)getScreenExtent().height/vkGlobals.extent.height;
			r.x = (int32)(r.x*sx);
			r.y = (int32)(r.y*sy);
			r.w = (int32)(r.w*sx);
			r.h = (int32)(r.h*sy);
		}
	}
	// gl's rows count from the bottom
	if(frameBuffer->parent->type == Raster::CAMERATEXTURE)
		r.y = frameBuffer->parent->height - r.y - r.h;
	return r;
}

static void
setFrameBuffer(Camera *cam)
{
	Raster *fb = cam->frameBuffer->parent;
	Raster *zb = cam->zBuffer ? cam->zBuffer->parent : nil;
	assert(fb);
	assert(fb->type == Raster::CAMERA || fb->type == Raster::CAMERATEXTURE);

	// the z raster is the smaller world's
	const bool overlay = fb->type == Raster::CAMERA && sceneScaled() && !inScene();
	if(overlay)
		zb = nil;
	// the window or the world was resized since the z raster's image was made
	bool32 resized = 0;
	if(zb && fb->type == Raster::CAMERA && inScene())
		resized = resizeZbuffer(zb, getScreenExtent().width, getScreenExtent().height);
	else if(zb)
		resized = resizeZbuffer(zb, zb->width, zb->height);
	if(rendering && (resized || target.fb == nil || target.fb->parent != fb || target.zb != zb))
		endRendering();

	target.fb = cam->frameBuffer;
	target.zb = zb;
	target.overlay = false;
	if(fb->type == Raster::CAMERA){
		target.colorImage = getSwapchainImage();
		target.colorView = getSwapchainView();
		target.colorFormat = vkGlobals.colorFormat;
		target.extent = getScreenExtent();
		target.samples = vkGlobals.msaaSamples > 1 && !overlay ? vkGlobals.msaaSamples : 1;
	}else{
		VkRaster *natfb = GETVKRASTEREXT(fb);
		target.colorImage = natfb->image;
		target.colorView = natfb->view;
		target.colorFormat = natfb->format;
		target.extent.width = fb->width;
		target.extent.height = fb->height;
		target.samples = 1;
	}
	if(target.samples > 1)
		target.colorView = vkGlobals.msaaColorView;
	if(zb){
		VkRaster *natzb = GETVKRASTEREXT(zb);
		// the z raster isn't read back, multisampled depth takes its place as gl's default framebuffer does
		target.depthView = target.samples > 1 ? vkGlobals.msaaDepthView : natzb->view;
		target.depthFormat = natzb->format;
		// a z-buffer smaller than the color target limits the render area
		if((uint32)natzb->imageWidth < target.extent.width) target.extent.width = natzb->imageWidth;
		if((uint32)natzb->imageHeight < target.extent.height) target.extent.height = natzb->imageHeight;
	}else if(overlay && (target.depthView = getOverlayDepthView()) != VK_NULL_HANDLE){
		target.overlay = true;
		target.depthFormat = vkGlobals.depthFormat;
	}else{
		target.depthView = VK_NULL_HANDLE;
		target.depthFormat = VK_FORMAT_UNDEFINED;
	}
	target.rect = getFramebufferRect(cam->frameBuffer, target.extent);
	target.bottomUp = fb->type == Raster::CAMERATEXTURE;
}

void
setScreenTarget(Camera *cam)
{
	setFrameBuffer(cam);
}

static void
getViewport(VkViewport *vp, VkRect2D *sc)
{
	Rect r = target.rect;
	// the shaders turn gl's clip space into vulkan's,
	// a negative height flips it back for bottom up images
	vp->x = (float)r.x;
	vp->y = (float)(target.bottomUp ? r.y + r.h : r.y);
	vp->width = (float)r.w;
	vp->height = (float)(target.bottomUp ? -r.h : r.h);
	vp->minDepth = farDepth ? 1.0f : 0.0f;
	vp->maxDepth = 1.0f;
	sc->offset.x = r.x;
	sc->offset.y = r.y;
	sc->extent.width = r.w;
	sc->extent.height = r.h;
}

static void
setViewport(VkCommandBuffer cmd)
{
	VkViewport vp;
	VkRect2D sc;
	getViewport(&vp, &sc);
	vkCmdSetViewport(cmd, 0, 1, &vp);
	vkCmdSetScissor(cmd, 0, 1, &sc);
}

static void
queueViewport(void)
{
	VkViewport vp;
	VkRect2D sc;
	getViewport(&vp, &sc);
	streamViewport(&vp, &sc);
}

// a barrier without the masks of a layout
static void
queueImageBarrier(VkImage image, VkImageAspectFlags aspect, VkImageLayout oldLayout, VkImageLayout newLayout,
	VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess, VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess)
{
	VkImageMemoryBarrier2 b = { VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2 };
	b.srcStageMask = srcStage;
	b.srcAccessMask = srcAccess;
	b.dstStageMask = dstStage;
	b.dstAccessMask = dstAccess;
	b.oldLayout = oldLayout;
	b.newLayout = newLayout;
	b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	b.image = image;
	b.subresourceRange.aspectMask = aspect;
	b.subresourceRange.levelCount = 1;
	b.subresourceRange.layerCount = 1;
	streamBarrier(&b);
}

// the clears the next pass begins with, as load ops (see clearCamera)
static uint32 loadClear;
static VkClearValue loadClearColor, loadClearDepth;

void
beginRendering(void)
{
	if(rendering)
		return;
	assert(target.fb);
	beginFrame();
	Raster *fb = target.fb->parent;

	// optimisation: nothing of the last frame is kept, a tiled gpu would load it from memory
	if(fb->type == Raster::CAMERA && *getSwapchainLayout() == VK_IMAGE_LAYOUT_UNDEFINED &&
	   !(loadClear & VK_IMAGE_ASPECT_COLOR_BIT)){
		loadClear |= VK_IMAGE_ASPECT_COLOR_BIT;
		loadClearColor = {};
	}
	// optimisation: with the draws, the main thread doesn't wait for them
	queueTransitionColor(fb, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
	if(target.zb && target.samples == 1)
		queueTransitionRaster(target.zb, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
	if(target.overlay){
		const VkPipelineStageFlags2 tests = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
			VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
		const VkImageAspectFlags aspect = VK_IMAGE_ASPECT_DEPTH_BIT |
			(hasStencil(target.depthFormat) ? VK_IMAGE_ASPECT_STENCIL_BIT : 0);
		queueImageBarrier(getOverlayDepth(), aspect,
			VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
			tests, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
			tests, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
		loadClear |= aspect;
		loadClearDepth.depthStencil.depth = 1.0f;
		loadClearDepth.depthStencil.stencil = 0;
	}

	VkRenderingAttachmentInfo color = { VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
	color.imageView = target.colorView;
	color.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
	color.loadOp = loadClear & VK_IMAGE_ASPECT_COLOR_BIT ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
	color.clearValue = loadClearColor;
	color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
	// optimisation: resolved when it's read, not at the end of each pass
	if(target.samples > 1)
		colorDirty = depthDirty = true;

	VkRenderingAttachmentInfo depth = { VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
	depth.imageView = target.depthView;
	depth.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
	depth.loadOp = loadClear & VK_IMAGE_ASPECT_DEPTH_BIT ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
	depth.storeOp = target.overlay ? VK_ATTACHMENT_STORE_OP_DONT_CARE : VK_ATTACHMENT_STORE_OP_STORE;
	depth.clearValue = loadClearDepth;
	VkRenderingAttachmentInfo stencil = depth;
	stencil.loadOp = loadClear & VK_IMAGE_ASPECT_STENCIL_BIT ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
	loadClear = 0;

	VkRenderingInfo info = { VK_STRUCTURE_TYPE_RENDERING_INFO };
	info.renderArea.extent = target.extent;
	info.layerCount = 1;
	info.colorAttachmentCount = 1;
	setRenderTargetFormats(target.colorFormat, target.depthFormat, target.samples, target.bottomUp);
	info.pColorAttachments = &color;
	if(target.depthView){
		info.pDepthAttachment = &depth;
		if(hasStencil(target.depthFormat))
			info.pStencilAttachment = &stencil;
	}
	streamBeginRendering(&info);
	rendering = true;
	queueViewport();
}

void
endRendering(void)
{
	if(!rendering)
		return;
	streamEndRendering();
	rendering = false;
}

bool inRendering(void) { return rendering; }

#ifdef __ANDROID__
static void
recordColorResolve(VkCommandBuffer cmd, const void *data)
{
	const VkImage *images = (const VkImage*)data;
	VkImageResolve region = {};
	region.srcSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
	region.srcSubresource.layerCount = 1;
	region.dstSubresource = region.srcSubresource;
	region.extent.width = vkGlobals.msaaExtent.width;
	region.extent.height = vkGlobals.msaaExtent.height;
	region.extent.depth = 1;
	vkCmdResolveImage(cmd, images[0], VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
		images[1], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
}
#endif

void
resolveColor(void)
{
	if(!colorDirty)
		return;
	endRendering();
	colorDirty = false;
	VkImageLayout *l = getSwapchainLayout();
#ifdef __ANDROID__
	// adreno's driver drops a pass without draws, its resolve too
	VkImage images[2] = { vkGlobals.msaaColor, getSwapchainImage() };
	const VkPipelineStageFlags2 output = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
	const VkAccessFlags2 attachment = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
	queueImageBarrier(images[0], VK_IMAGE_ASPECT_COLOR_BIT,
		VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
		output, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
		VK_PIPELINE_STAGE_2_RESOLVE_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
	// all of it is written
	queueImageBarrier(images[1], VK_IMAGE_ASPECT_COLOR_BIT,
		VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
		VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
		VK_PIPELINE_STAGE_2_RESOLVE_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
	streamCall(recordColorResolve, images, sizeof(images));
	queueImageBarrier(images[0], VK_IMAGE_ASPECT_COLOR_BIT,
		VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
		VK_PIPELINE_STAGE_2_RESOLVE_BIT, VK_ACCESS_2_NONE, output, attachment);
	queueImageBarrier(images[1], VK_IMAGE_ASPECT_COLOR_BIT,
		VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
		VK_PIPELINE_STAGE_2_RESOLVE_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, output, attachment);
	*l = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
#else
	queueTransitionImage(getSwapchainImage(), VK_IMAGE_ASPECT_COLOR_BIT, *l, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
	*l = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
	const VkAccessFlags2 access = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
	queueImageBarrier(vkGlobals.msaaColor, VK_IMAGE_ASPECT_COLOR_BIT,
		VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
		VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
		VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, access);

	// a pass without draws
	VkRenderingAttachmentInfo color = { VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
	color.imageView = vkGlobals.msaaColorView;
	color.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
	color.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
	color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
	color.resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
	color.resolveImageView = getSwapchainView();
	color.resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
	VkRenderingInfo info = { VK_STRUCTURE_TYPE_RENDERING_INFO };
	info.renderArea.extent = vkGlobals.msaaExtent;
	info.layerCount = 1;
	info.colorAttachmentCount = 1;
	info.pColorAttachments = &color;
	streamBeginRendering(&info);
	streamEndRendering();
#endif
}

// the farthest sample of the multisampled depth into the z raster, left readable. nothing else has a use for the
// raster's image while the camera is multisampled
static bool
resolveDepth(void)
{
	VkRaster *natzb = GETVKRASTEREXT(target.zb);
	if(!vkGlobals.depthResolveMax || natzb->image == VK_NULL_HANDLE || natzb->view == VK_NULL_HANDLE ||
	   natzb->format != vkGlobals.depthFormat ||
	   (uint32)natzb->imageWidth < target.extent.width || (uint32)natzb->imageHeight < target.extent.height)
		return false;
	endRendering();
	natzb->useSerial = recordSerial;
	if(!depthDirty && natzb->layout == VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL)
		return true;
	depthDirty = false;

	const VkImageAspectFlags aspect = VK_IMAGE_ASPECT_DEPTH_BIT |
		(hasStencil(natzb->format) ? VK_IMAGE_ASPECT_STENCIL_BIT : 0);
	const VkPipelineStageFlags2 tests = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
		VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
	const VkPipelineStageFlags2 readers = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
	// a resolve reads and writes at the colour output, depth too
	const VkPipelineStageFlags2 output = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
	queueImageBarrier(vkGlobals.msaaDepth, aspect,
		VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
		tests, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
		tests | output, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT);
	// what it had is dropped
	queueImageBarrier(natzb->image, aspect,
		VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
		tests | readers | output, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
		output, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);

	VkRenderingAttachmentInfo depth = { VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
	depth.imageView = vkGlobals.msaaDepthView;
	depth.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
	depth.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
	depth.storeOp = VK_ATTACHMENT_STORE_OP_NONE;
	depth.resolveMode = VK_RESOLVE_MODE_MAX_BIT;
	depth.resolveImageView = natzb->view;
	depth.resolveImageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
	VkRenderingInfo info = { VK_STRUCTURE_TYPE_RENDERING_INFO };
	info.renderArea.extent = target.extent;
	info.layerCount = 1;
	info.pDepthAttachment = &depth;
	streamBeginRendering(&info);
	streamEndRendering();

	// the draws after it write the multisampled one
	queueImageBarrier(vkGlobals.msaaDepth, aspect,
		VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
		output, VK_ACCESS_2_NONE,
		tests, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
	queueImageBarrier(natzb->image, aspect,
		VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
		output, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, readers, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
	natzb->layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
	return true;
}

void
setFarDepth(bool32 on)
{
	if(inList()){
		dc->farDepth = on;
		return;
	}
	farDepth = on;
	setFarDepthState(on);
	if(rendering)
		queueViewport();
}

// the open pass reads the multisampled depth itself
static bool depthReadMsaa;

bool32
queueDepthReadPass(DepthReadPass *pass, uint32 flags)
{
	beginFrame();
	if(!vkGlobals.frameStarted || target.fb == nil || target.zb == nil)
		return 0;
	bool resolved = target.samples > 1 && flags & DEPTHREAD_RESOLVED && resolveDepth();
	VkImageView depthView;
	if(target.samples > 1 && !resolved)
		depthView = vkGlobals.msaaDepthReadView;
	else
		depthView = GETVKRASTEREXT(target.zb)->view;
	if(depthView == VK_NULL_HANDLE)
		return 0;

	endRendering();
	if(flags & DEPTHREAD_COLOR && target.samples > 1)
		resolveColor();
	depthReadMsaa = target.samples > 1 && !resolved;
	if(depthReadMsaa)
		queueTransitionImage(vkGlobals.msaaDepth, VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT,
			VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL);
	else if(!resolved)
		queueTransitionRaster(target.zb, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL);

	pass->depthView = depthView;
	pass->colorFormat = target.colorFormat;
	pass->depthFormat = target.depthFormat;
	pass->samples = resolved ? 1 : target.samples;
	pass->rect = target.rect;
	pass->bottomUp = target.bottomUp;
	return 1;
}

bool32
beginDepthReadPass(DepthReadPass *pass, uint32 flags)
{
	if(!queueDepthReadPass(pass, flags))
		return 0;
	recordCmd();
	return 1;
}

void
beginDepthReadColor(bool32 depthTest)
{
	VkCommandBuffer cmd = recordCmd();
	transitionColor(cmd, target.fb->parent, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
	if(target.samples > 1)
		colorDirty = true;
	VkRenderingAttachmentInfo color = { VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
	color.imageView = target.colorView;
	color.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
	color.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
	color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
	VkRenderingInfo info = { VK_STRUCTURE_TYPE_RENDERING_INFO };
	info.renderArea.extent = target.extent;
	info.layerCount = 1;
	info.colorAttachmentCount = 1;
	info.pColorAttachments = &color;
	// the depth stays read only, it's sampled too
	VkRenderingAttachmentInfo depth = { VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
	depth.imageView = target.depthView;
	depth.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
	depth.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
	depth.storeOp = VK_ATTACHMENT_STORE_OP_NONE;
	if(depthTest){
		info.pDepthAttachment = &depth;
		if(hasStencil(target.depthFormat))
			info.pStencilAttachment = &depth;
	}
	vkCmdBeginRendering(cmd, &info);
	setViewport(cmd);
}

void
endDepthReadPass(bool32 colorBegun)
{
	if(colorBegun)
		vkCmdEndRendering(recordCmd());
	// beginRendering takes the z raster back
	if(depthReadMsaa)
		queueTransitionImage(vkGlobals.msaaDepth, VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT,
			VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
	beginRendering();
}

bool32
beginColorReadPass(VkPipelineStageFlags2 readers)
{
	if(!vkGlobals.frameStarted || vkGlobals.minimized || target.fb == nil ||
	   target.fb->parent->type != Raster::CAMERA || target.samples > 1)
		return 0;
	VkImageLayout *l = getSwapchainLayout();
	if(*l == VK_IMAGE_LAYOUT_UNDEFINED)
		return 0;
	endRendering();
	VkPipelineStageFlags2 stage;
	VkAccessFlags2 access;
	layoutMasks(*l, &stage, &access);
	queueImageBarrier(getSwapchainImage(), VK_IMAGE_ASPECT_COLOR_BIT, *l, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
		stage, access, readers, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
	*l = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	return 1;
}

void
endColorReadPass(VkPipelineStageFlags2 readers)
{
	VkImageLayout *l = getSwapchainLayout();
	queueImageBarrier(getSwapchainImage(), VK_IMAGE_ASPECT_COLOR_BIT, *l, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
		readers, VK_ACCESS_2_NONE, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
		VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
	*l = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
}

// the camera's viewport into the top left w by h of dst, a transfer destination
static void
blitColor(VkImage dst, int32 w, int32 h, VkFilter filter)
{
	Rect r = target.rect;
	VkCommandBuffer cmd = recordCmd();
	Raster *fb = target.fb->parent;
	// what's resolved, the swapchain when multisampled
	transitionColor(cmd, fb, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
	VkImageBlit blit = {};
	blit.srcSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
	blit.srcSubresource.layerCount = 1;
	blit.dstSubresource = blit.srcSubresource;
	blit.srcOffsets[0].x = r.x;
	blit.srcOffsets[1].x = r.x + r.w;
	blit.srcOffsets[1].z = 1;
	// top row first, bottom up images are flipped
	if(target.bottomUp){
		blit.srcOffsets[0].y = r.y + r.h;
		blit.srcOffsets[1].y = r.y;
	}else{
		blit.srcOffsets[0].y = r.y;
		blit.srcOffsets[1].y = r.y + r.h;
	}
	blit.dstOffsets[1].x = w;
	blit.dstOffsets[1].y = h;
	blit.dstOffsets[1].z = 1;
	vkCmdBlitImage(cmd, target.colorImage, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
		dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, filter);
	transitionColor(cmd, fb, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
}

bool32
blitTargetColor(Raster *dst, VkFilter filter)
{
	VkRaster *natdst = GETVKRASTEREXT(dst);
	if(target.fb == nil || rendering || natdst->image == VK_NULL_HANDLE)
		return 0;
	transitionRaster(recordCmd(), dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
	blitColor(natdst->image, dst->width, dst->height, filter);
	return 1;
}

bool32
blitTargetColorImage(VkImage dst, uint32 width, uint32 height)
{
	Rect r = target.rect;
	if(target.fb == nil || rendering || dst == VK_NULL_HANDLE || width < (uint32)r.w || height < (uint32)r.h)
		return 0;
	blitColor(dst, r.w, r.h, VK_FILTER_NEAREST);
	return 1;
}

/*
 * the camera's depth set aside and put back.
 * single sampled the saved image is made like the z raster
 * and takes its place, the old one is the next saved one.
 * multisampled depth is copied back
 */

struct SavedDepth
{
	VkImage image;
	VmaAllocation alloc;
	VkImageView view;	// single sampled only, the z raster's view when swapped in
	VkImageLayout layout;
	VkFormat format;
	uint32 samples;
	VkExtent2D extent;
};

static SavedDepth savedDepth;
static Raster *savedZb;		// z raster it was saved from, nil if not valid

static void
destroySavedDepthCB(void *arg)
{
	SavedDepth *d = (SavedDepth*)arg;
	if(d->view)
		vkDestroyImageView(vkGlobals.device, d->view, nil);
	vmaDestroyImage(vkGlobals.allocator, d->image, d->alloc);
	rwFree(d);
}

// the frame may still use the old one
static void
retireSavedDepth(void)
{
	if(savedDepth.image && vkGlobals.device){
		SavedDepth *old = rwNewT(SavedDepth, 1, MEMDUR_EVENT | ID_DRIVER);
		*old = savedDepth;
		deferDestroy(destroySavedDepthCB, old);
	}
	memset(&savedDepth, 0, sizeof(savedDepth));
}

void
closeTarget(void)
{
	if(savedDepth.view)
		vkDestroyImageView(vkGlobals.device, savedDepth.view, nil);
	if(savedDepth.image)
		vmaDestroyImage(vkGlobals.allocator, savedDepth.image, savedDepth.alloc);
	memset(&savedDepth, 0, sizeof(savedDepth));
	savedZb = nil;
}

static bool
reserveSavedDepth(VkFormat format, uint32 samples, VkExtent2D extent)
{
	// single sampled it must fit the z raster exactly to take its place
	if(savedDepth.image && savedDepth.format == format && savedDepth.samples == samples &&
	   (samples > 1 ? savedDepth.extent.width >= extent.width && savedDepth.extent.height >= extent.height :
	                  savedDepth.extent.width == extent.width && savedDepth.extent.height == extent.height))
		return true;
	retireSavedDepth();
	VkImageCreateInfo ici = { VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
	ici.imageType = VK_IMAGE_TYPE_2D;
	ici.format = format;
	ici.extent.width = extent.width;
	ici.extent.height = extent.height;
	ici.extent.depth = 1;
	ici.mipLevels = 1;
	ici.arrayLayers = 1;
	ici.samples = (VkSampleCountFlagBits)samples;
	ici.tiling = VK_IMAGE_TILING_OPTIMAL;
	// multisampled images need an attachment usage,
	// single sampled ones the z raster's
	ici.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
		VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
	if(samples == 1)
		ici.usage |= VK_IMAGE_USAGE_SAMPLED_BIT;
	ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
	ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
	VmaAllocationCreateInfo aci = {};
	aci.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
	aci.flags = VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT;
	if(vmaCreateImage(vkGlobals.allocator, &ici, &aci, &savedDepth.image, &savedDepth.alloc, nil) != VK_SUCCESS){
		memset(&savedDepth, 0, sizeof(savedDepth));
		return false;
	}
	if(samples == 1){
		// as the z raster's, depth views can only have one aspect
		VkImageViewCreateInfo vci = { VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
		vci.image = savedDepth.image;
		vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
		vci.format = format;
		vci.subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
		vci.subresourceRange.levelCount = 1;
		vci.subresourceRange.layerCount = 1;
		if(vkCreateImageView(vkGlobals.device, &vci, nil, &savedDepth.view) != VK_SUCCESS){
			vmaDestroyImage(vkGlobals.allocator, savedDepth.image, savedDepth.alloc);
			memset(&savedDepth, 0, sizeof(savedDepth));
			return false;
		}
	}
	savedDepth.layout = VK_IMAGE_LAYOUT_UNDEFINED;
	savedDepth.format = format;
	savedDepth.samples = samples;
	savedDepth.extent = extent;
	return true;
}

// to a transfer destination, the old contents are dropped
// but what last used them is waited on
static void
discardToTransferDst(VkCommandBuffer cmd, VkImage image, VkImageAspectFlags aspect, VkImageLayout from)
{
	VkImageMemoryBarrier2 b = { VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2 };
	layoutMasks(from, &b.srcStageMask, &b.srcAccessMask);
	layoutMasks(VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &b.dstStageMask, &b.dstAccessMask);
	if(from == VK_IMAGE_LAYOUT_UNDEFINED)
		b.srcStageMask = VK_PIPELINE_STAGE_2_NONE;
	b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
	b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
	b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	b.image = image;
	b.subresourceRange.aspectMask = aspect;
	b.subresourceRange.levelCount = 1;
	b.subresourceRange.layerCount = 1;
	VkDependencyInfo dep = { VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
	dep.imageMemoryBarrierCount = 1;
	dep.pImageMemoryBarriers = &b;
	vkCmdPipelineBarrier2(cmd, &dep);
}

// copies between the camera's depth and the saved one, the camera's ends up where it was
static void
copyDepth(bool toSaved)
{
	VkCommandBuffer cmd = recordCmd();
	VkImageAspectFlags aspect = VK_IMAGE_ASPECT_DEPTH_BIT;
	if(hasStencil(savedDepth.format))
		aspect |= VK_IMAGE_ASPECT_STENCIL_BIT;
	VkImageLayout camLayout = toSaved ? VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL : VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
	VkImageLayout savedLayout = toSaved ? VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL : VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
	VkImage camImage;
	VkExtent2D extent;
	if(target.samples > 1){
		camImage = vkGlobals.msaaDepth;
		transitionImage(cmd, camImage, aspect, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, camLayout);
		extent = target.extent;
	}else{
		camImage = GETVKRASTEREXT(target.zb)->image;
		transitionRaster(cmd, target.zb, camLayout);
		// all of it, the saved one becomes the z raster
		extent = savedDepth.extent;
	}
	if(toSaved)
		discardToTransferDst(cmd, savedDepth.image, aspect, savedDepth.layout);
	else
		transitionImage(cmd, savedDepth.image, aspect, savedDepth.layout, savedLayout);
	savedDepth.layout = savedLayout;

	VkImageCopy r = {};
	r.srcSubresource.aspectMask = aspect;
	r.srcSubresource.layerCount = 1;
	r.dstSubresource = r.srcSubresource;
	r.extent.width = extent.width;
	r.extent.height = extent.height;
	r.extent.depth = 1;
	if(toSaved)
		vkCmdCopyImage(cmd, camImage, camLayout, savedDepth.image, savedLayout, 1, &r);
	else
		vkCmdCopyImage(cmd, savedDepth.image, savedLayout, camImage, camLayout, 1, &r);

	if(target.samples > 1)
		transitionImage(cmd, camImage, aspect, camLayout, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
	else
		transitionRaster(cmd, target.zb, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
}

// the saved image becomes the z raster's, the z raster's the next saved one
static void
swapDepth(void)
{
	VkRaster *natzb = GETVKRASTEREXT(target.zb);
	VkImage image = natzb->image;
	VmaAllocation alloc = natzb->alloc;
	VkImageView view = natzb->view;
	VkImageLayout layout = natzb->layout;
	natzb->image = savedDepth.image;
	natzb->alloc = savedDepth.alloc;
	natzb->view = savedDepth.view;
	natzb->layout = savedDepth.layout;
	int32 width = natzb->imageWidth;
	int32 height = natzb->imageHeight;
	natzb->imageWidth = savedDepth.extent.width;
	natzb->imageHeight = savedDepth.extent.height;
	savedDepth.image = image;
	savedDepth.alloc = alloc;
	savedDepth.view = view;
	savedDepth.layout = layout;
	savedDepth.extent.width = width;
	savedDepth.extent.height = height;
	// the frame's commands so far used the old one, both are kept until it's done
	natzb->useSerial = recordSerial;
	target.depthView = natzb->view;
	rasterReplaced(target.zb);
}

bool32
saveDepth(void)
{
	savedZb = nil;
	beginFrame();
	if(!vkGlobals.frameStarted || target.fb == nil || target.zb == nil)
		return 0;
	VkRaster *natzb = GETVKRASTEREXT(target.zb);
	VkExtent2D extent = target.extent;
	// all of the image, that may not have the raster's size yet
	if(target.samples == 1){
		extent.width = natzb->imageWidth;
		extent.height = natzb->imageHeight;
	}
	if((target.samples > 1 && vkGlobals.msaaDepth == VK_NULL_HANDLE) ||
	   natzb->image == VK_NULL_HANDLE || natzb->numMips != 1 ||
	   !reserveSavedDepth(natzb->format, target.samples, extent))
		return 0;
	endRendering();
	{
		TracyVkZone(tracyCtx, recordCmd(), "rt depth save");
		copyDepth(true);
	}
	savedZb = target.zb;
	return 1;
}

void
restoreDepth(void)
{
	Raster *zb = savedZb;
	savedZb = nil;
	if(zb == nil || !vkGlobals.frameStarted || target.fb == nil || target.zb != zb)
		return;
	endRendering();
	if(target.samples == 1 && savedDepth.samples == 1){
		swapDepth();
		return;
	}
	TracyVkZone(tracyCtx, recordCmd(), "rt depth restore");
	copyDepth(false);
	depthDirty = true;
}

void
beginUpdate(Camera *cam)
{
	if(inList()){
		listBeginUpdate(cam);
		return;
	}
	flushGpuWork();
	ZoneScopedN("vk beginUpdate");
	float view[16], proj[16];
	beginFrame();
	// View Matrix
	Matrix inv;
	Matrix::invert(&inv, cam->getFrame()->getLTM());
	// Since we're looking into positive Z,
	// flip x to get a left handed view space
	view[0]  = -inv.right.x;
	view[1]  =  inv.right.y;
	view[2]  =  inv.right.z;
	view[3]  =  0.0f;
	view[4]  = -inv.up.x;
	view[5]  =  inv.up.y;
	view[6]  =  inv.up.z;
	view[7]  =  0.0f;
	view[8]  =  -inv.at.x;
	view[9]  =   inv.at.y;
	view[10] =  inv.at.z;
	view[11] =  0.0f;
	view[12] = -inv.pos.x;
	view[13] =  inv.pos.y;
	view[14] =  inv.pos.z;
	view[15] =  1.0f;
	memcpy(&cam->devView, &view, sizeof(RawMatrix));
	setViewMatrix(view);

	// Projection Matrix
	float32 invwx = 1.0f/cam->viewWindow.x;
	float32 invwy = 1.0f/cam->viewWindow.y;
	float32 invz = 1.0f/(cam->farPlane-cam->nearPlane);

	proj[0] = invwx;
	proj[1] = 0.0f;
	proj[2] = 0.0f;
	proj[3] = 0.0f;

	proj[4] = 0.0f;
	proj[5] = invwy;
	proj[6] = 0.0f;
	proj[7] = 0.0f;

	proj[8] = cam->viewOffset.x*invwx;
	proj[9] = cam->viewOffset.y*invwy;
	proj[12] = -proj[8];
	proj[13] = -proj[9];
	if(cam->projection == Camera::PERSPECTIVE){
		proj[10] = (cam->farPlane+cam->nearPlane)*invz;
		proj[11] = 1.0f;

		proj[14] = -2.0f*cam->nearPlane*cam->farPlane*invz;
		proj[15] = 0.0f;
	}else{
		proj[10] = 2.0f*invz;
		proj[11] = 0.0f;

		proj[14] = -(cam->farPlane+cam->nearPlane)*invz;
		proj[15] = 1.0f;
	}
	memcpy(plainProj, proj, sizeof(plainProj));
	dc->motion = taaJitter(cam, proj);
	memcpy(&cam->devProj, &proj, sizeof(RawMatrix));
	setProjectionMatrix(proj);

	setFogPlanes(cam->fogPlane, cam->farPlane);

	setFrameBuffer(cam);
	if(rendering)
		queueViewport();
}

void
endUpdate(Camera *cam)
{
	if(inList()){
		listEndUpdate();
		return;
	}
	// optimisation: the frame's own pass stays open, the next update of the camera mostly goes on in it. what can't be
	// in a pass ends it
	if(target.fb == nil || target.fb->parent->type != Raster::CAMERA)
		endRendering();
}

void
clearCamera(Camera *cam, RGBA *col, uint32 mode)
{
	if(inList()){
		listClearCamera(cam, col, mode);
		return;
	}
	flushGpuWork();
	ZoneScopedN("vk clearCamera");
	RGBAf colf;

	beginFrame();
	setFrameBuffer(cam);

	convColor(&colf, col);
	VkClearAttachment att[2];
	int n = 0;
	if(mode & Camera::CLEARIMAGE){
		att[n].aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
		att[n].colorAttachment = 0;
		att[n].clearValue.color.float32[0] = colf.red;
		att[n].clearValue.color.float32[1] = colf.green;
		att[n].clearValue.color.float32[2] = colf.blue;
		att[n].clearValue.color.float32[3] = colf.alpha;
		n++;
	}
	if(target.depthView && mode & (Camera::CLEARZ|Camera::CLEARSTENCIL)){
		VkImageAspectFlags aspect = 0;
		if(mode & Camera::CLEARZ)
			aspect |= VK_IMAGE_ASPECT_DEPTH_BIT;
		if(mode & Camera::CLEARSTENCIL && hasStencil(target.depthFormat))
			aspect |= VK_IMAGE_ASPECT_STENCIL_BIT;
		if(aspect){
			att[n].aspectMask = aspect;
			att[n].colorAttachment = 0;
			att[n].clearValue.depthStencil.depth = 1.0f;
			att[n].clearValue.depthStencil.stencil = 0;
			n++;
		}
	}
	if(n == 0){
		beginRendering();
		return;
	}

	// optimisation: a pass that isn't begun yet clears as it begins, a fast clear on most gpus
	if(!rendering && target.rect.x == 0 && target.rect.y == 0 &&
	   (uint32)target.rect.w == target.extent.width && (uint32)target.rect.h == target.extent.height){
		for(int i = 0; i < n; i++){
			loadClear |= att[i].aspectMask;
			if(att[i].aspectMask & VK_IMAGE_ASPECT_COLOR_BIT)
				loadClearColor = att[i].clearValue;
			else
				loadClearDepth = att[i].clearValue;
		}
		beginRendering();
		return;
	}
	beginRendering();

	// only the part of the framebuffer that is subrastered
	VkClearRect rect;
	rect.rect.offset.x = target.rect.x;
	rect.rect.offset.y = target.rect.y;
	rect.rect.extent.width = target.rect.w;
	rect.rect.extent.height = target.rect.h;
	rect.baseArrayLayer = 0;
	rect.layerCount = 1;
	streamClearAttachments(n, att, &rect);
}

bool32
rasterRenderFast(Raster *raster, int32 x, int32 y)
{
	if(inList()){
		listRenderFast(raster, x, y);
		return 1;
	}
	beginFrame();
	Raster *src = raster;
	Raster *dst = Raster::getCurrentContext();

	switch(dst->type){
	case Raster::NORMAL:
	case Raster::TEXTURE:
	case Raster::CAMERATEXTURE:
		switch(src->type){
		case Raster::CAMERA:
			{
			// copies can't happen inside a render pass, the next draw begins it again
			bool wasRendering = rendering;
			endRendering();
			resolveColor();
			VkCommandBuffer cmd = recordCmd();
			VkRaster *natdst = GETVKRASTEREXT(dst);
			VkImageLayout dstLayout = natdst->layout;

			transitionColor(cmd, src, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
			transitionRaster(cmd, dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);

			// blit converts the swapchain's bgra, copy sizes are 1:1
			// camera size can be ahead of the swapchain after a resize
			int32 w = src->width;
			int32 h = src->height;
			if(w > (int32)vkGlobals.extent.width) w = vkGlobals.extent.width;
			if(h > (int32)vkGlobals.extent.height) h = vkGlobals.extent.height;
			VkImageBlit blit = {};
			blit.srcSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
			blit.srcSubresource.layerCount = 1;
			const VkExtent2D screen = getScreenExtent();
			blit.srcOffsets[1].x = w*screen.width/vkGlobals.extent.width;
			blit.srcOffsets[1].y = h*screen.height/vkGlobals.extent.height;
			blit.srcOffsets[1].z = 1;
			blit.dstSubresource = blit.srcSubresource;
			// the swapchain is top down, the texture has gl's rows: flip into rows from the bottom
			blit.dstOffsets[0].x = x;
			blit.dstOffsets[0].y = dst->height - y;
			blit.dstOffsets[1].x = x + w;
			blit.dstOffsets[1].y = dst->height - y - h;
			blit.dstOffsets[1].z = 1;
			VkImage srcImage = getSwapchainImage();
			vkCmdBlitImage(cmd, srcImage, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
				natdst->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, inScene() ? VK_FILTER_LINEAR : VK_FILTER_NEAREST);

			transitionColor(cmd, src, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
			transitionRaster(cmd, dst, dstLayout == VK_IMAGE_LAYOUT_UNDEFINED ?
				VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : dstLayout);
			if(wasRendering)
				beginRendering();
			}
			return 1;
		}
		break;
	}
	return 0;
}

bool32
readbackRaster(Raster *raster, uint8 *out)
{
	beginFrame();
	Raster *fb = raster->parent;
	if(fb->type != Raster::CAMERA && fb->type != Raster::CAMERATEXTURE){
		RWERROR((ERR_INVRASTER));
		return 0;
	}
	VkImage image;
	VkFormat format;
	uint32 w, h;
	if(fb->type == Raster::CAMERA){
		image = getSwapchainImage();
		format = vkGlobals.colorFormat;
		w = getScreenExtent().width;
		h = getScreenExtent().height;
	}else{
		VkRaster *nat = GETVKRASTEREXT(fb);
		image = nat->image;
		format = nat->format;
		w = fb->width;
		h = fb->height;
	}
	bool bgra = format == VK_FORMAT_B8G8R8A8_UNORM || format == VK_FORMAT_B8G8R8A8_SRGB;
	if(!bgra && format != VK_FORMAT_R8G8B8A8_UNORM && format != VK_FORMAT_R8G8B8A8_SRGB){
		RWERROR((ERR_INVRASTER));
		return 0;
	}
	// a subraster reads its own rect
	int32 ox = 0, oy = 0;
	if(raster != fb){
		ox = raster->offsetX;
		oy = raster->offsetY;
		w = raster->width;
		h = raster->height;
		if(fb->type == Raster::CAMERATEXTURE)
			oy = fb->height - oy - h;
	}

	VkBufferCreateInfo bi = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
	bi.size = (VkDeviceSize)w*h*4;
	bi.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
	VmaAllocationCreateInfo ai = {};
	ai.usage = VMA_MEMORY_USAGE_AUTO;
	ai.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
	VkBuffer buf;
	VmaAllocation alloc;
	VmaAllocationInfo allocInfo;
	if(vmaCreateBuffer(vkGlobals.allocator, &bi, &ai, &buf, &alloc, &allocInfo) != VK_SUCCESS){
		RWERROR((ERR_ALLOC, (uint32)bi.size));
		return 0;
	}

	// what the frame drew so far has to be finished first
	bool wasRendering = rendering;
	endRendering();
	if(fb->type == Raster::CAMERA)
		resolveColor();
	submitAndWait();

	VkCommandBuffer cmd = beginOneTimeCmd();
	VkImageLayout old;
	if(fb->type == Raster::CAMERA)
		old = *getSwapchainLayout();
	else
		old = GETVKRASTEREXT(fb)->layout;
	transitionImage(cmd, image, VK_IMAGE_ASPECT_COLOR_BIT, old, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
	VkBufferImageCopy copy = {};
	copy.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
	copy.imageSubresource.layerCount = 1;
	copy.imageOffset.x = ox;
	copy.imageOffset.y = oy;
	copy.imageExtent.width = w;
	copy.imageExtent.height = h;
	copy.imageExtent.depth = 1;
	vkCmdCopyImageToBuffer(cmd, image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, buf, 1, &copy);
	// back to where it was, the tracked layout stays right
	transitionImage(cmd, image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
		old == VK_IMAGE_LAYOUT_UNDEFINED ? VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL : old);
	endOneTimeCmd(cmd);
	if(old == VK_IMAGE_LAYOUT_UNDEFINED){
		if(fb->type == Raster::CAMERA)
			*getSwapchainLayout() = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
		else
			GETVKRASTEREXT(fb)->layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
	}

	vmaInvalidateAllocation(vkGlobals.allocator, alloc, 0, VK_WHOLE_SIZE);
	uint8 *in = (uint8*)allocInfo.pMappedData;
	uint32 n = w*h;
	for(uint32 i = 0; i < n; i++){
		out[0] = in[bgra ? 2 : 0];
		out[1] = in[1];
		out[2] = in[bgra ? 0 : 2];
		// the swapchain's alpha means nothing
		out[3] = fb->type == Raster::CAMERA ? 0xFF : in[3];
		in += 4;
		out += 4;
	}
	vmaDestroyBuffer(vkGlobals.allocator, buf, alloc);

	if(wasRendering)
		beginRendering();
	return 1;
}

#endif

}
}
