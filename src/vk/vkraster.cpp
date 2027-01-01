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
#include "vkrt.h"

#define PLUGIN_ID ID_DRIVER

namespace rw {
namespace vk {

int32 nativeRasterOffset;

#ifdef RW_VULKAN

// all uncompressed textures but allocate16's are kept as RGBA8, like gl3 on gles
#define TEXFORMAT VK_FORMAT_R8G8B8A8_UNORM

static int32
calcNumMips(int32 w, int32 h)
{
	int32 n = 1;
	while(w != 1 || h != 1){
		n++;
		if(w > 1) w /= 2;
		if(h > 1) h /= 2;
	}
	return n;
}

bool
hasStencil(VkFormat fmt)
{
	return fmt == VK_FORMAT_D24_UNORM_S8_UINT ||
		fmt == VK_FORMAT_D32_SFLOAT_S8_UINT ||
		fmt == VK_FORMAT_D16_UNORM_S8_UINT;
}

// of the raster's size unless another one is given
static bool
createImage(Raster *raster, VkImageUsageFlags usage, int32 width = 0, int32 height = 0)
{
	VkRaster *natras = GETVKRASTEREXT(raster);

	VkImageCreateInfo ici = { VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
	ici.imageType = VK_IMAGE_TYPE_2D;
	ici.format = natras->format;
	ici.extent.width = width ? width : raster->width;
	ici.extent.height = height ? height : raster->height;
	ici.extent.depth = 1;
	ici.mipLevels = natras->numMips;
	ici.arrayLayers = 1;
	ici.samples = VK_SAMPLE_COUNT_1_BIT;
	ici.tiling = VK_IMAGE_TILING_OPTIMAL;
	ici.usage = usage;
	ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
	ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

	VmaAllocationCreateInfo aci = {};
	aci.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
	if(usage & (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT|VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT))
		aci.flags = VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT;

	if(vmaCreateImage(vkGlobals.allocator, &ici, &aci, &natras->image, &natras->alloc, nil) != VK_SUCCESS){
		natras->image = VK_NULL_HANDLE;
		natras->alloc = nil;
		RWERROR((ERR_NOTEXTURE));
		return false;
	}
	natras->layout = VK_IMAGE_LAYOUT_UNDEFINED;
	natras->imageWidth = ici.extent.width;
	natras->imageHeight = ici.extent.height;

	VkImageViewCreateInfo vci = { VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
	vci.image = natras->image;
	vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
	vci.format = natras->format;
	// opaque textures sample alpha as 1, matters for DXT1 without alpha
	if(!natras->hasAlpha && raster->type != Raster::ZBUFFER && natras->isCompressed)
		vci.components.a = VK_COMPONENT_SWIZZLE_ONE;
	// depth views can only have one aspect
	vci.subresourceRange.aspectMask = natras->aspect & ~VK_IMAGE_ASPECT_STENCIL_BIT;
	vci.subresourceRange.levelCount = natras->numMips;
	vci.subresourceRange.layerCount = 1;
	if(vkCreateImageView(vkGlobals.device, &vci, nil, &natras->view) != VK_SUCCESS){
		vmaDestroyImage(vkGlobals.allocator, natras->image, natras->alloc);
		natras->image = VK_NULL_HANDLE;
		natras->alloc = nil;
		RWERROR((ERR_NOTEXTURE));
		return false;
	}
	return true;
}

struct DeadImage
{
	VkImage image;
	VmaAllocation alloc;
	VkImageView view;
};

static void
destroyDeadImage(void *arg)
{
	DeadImage *d = (DeadImage*)arg;
	if(d->view)
		vkDestroyImageView(vkGlobals.device, d->view, nil);
	if(d->image)
		vmaDestroyImage(vkGlobals.allocator, d->image, d->alloc);
	rwFree(d);
}

static void
destroyImage(VkRaster *natras)
{
	if(natras->image == VK_NULL_HANDLE)
		return;
	// device is gone after Engine::stop, it took the image with it
	if(vkGlobals.device == VK_NULL_HANDLE){
		natras->image = VK_NULL_HANDLE;
		natras->alloc = nil;
		natras->view = VK_NULL_HANDLE;
		return;
	}
	// between frames its uploads would go out after the frame that frees it
	if(!vkGlobals.frameStarted)
		cancelImageUploads(natras->image);
	// may still be used by frames in flight
	DeadImage *d = rwNewT(DeadImage, 1, MEMDUR_EVENT | ID_DRIVER);
	d->image = natras->image;
	d->alloc = natras->alloc;
	d->view = natras->view;
	deferDestroy(destroyDeadImage, d);
	natras->image = VK_NULL_HANDLE;
	natras->alloc = nil;
	natras->view = VK_NULL_HANDLE;
	natras->layout = VK_IMAGE_LAYOUT_UNDEFINED;
}

// used by commands of the frame that are not submitted yet
// submitted frames need no care here: uploads and one-time commands
// come after them in submission order and their barriers wait for them
static bool
usedUnsubmitted(VkRaster *natras)
{
	return vkGlobals.frameStarted && natras->useSerial == recordSerial;
}

static void
makeLevelBarrier(VkImageMemoryBarrier2 *out, VkRaster *natras, int32 base, int32 count,
	VkImageLayout from, VkImageLayout to)
{
	VkImageMemoryBarrier2 b = { VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2 };
	layoutMasks(from, &b.srcStageMask, &b.srcAccessMask);
	layoutMasks(to, &b.dstStageMask, &b.dstAccessMask);
	// textures may also be sampled in the vertex stage
	if(to == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)
		b.dstStageMask |= VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT;
	b.oldLayout = from;
	b.newLayout = to;
	b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	b.image = natras->image;
	b.subresourceRange.aspectMask = natras->aspect;
	b.subresourceRange.baseMipLevel = base;
	b.subresourceRange.levelCount = count;
	b.subresourceRange.layerCount = 1;
	*out = b;
}

static void
levelBarrier(VkCommandBuffer cmd, VkRaster *natras, int32 base, int32 count,
	VkImageLayout from, VkImageLayout to)
{
	VkImageMemoryBarrier2 b;
	makeLevelBarrier(&b, natras, base, count, from, to);
	VkDependencyInfo dep = { VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
	dep.imageMemoryBarrierCount = 1;
	dep.pImageMemoryBarriers = &b;
	vkCmdPipelineBarrier2(cmd, &dep);
}

void
transitionRaster(VkCommandBuffer cmd, Raster *raster, VkImageLayout layout)
{
	VkRaster *natras = GETVKRASTEREXT(raster);
	// render targets and blits come through here
	if(cmd == vkGlobals.cmd)
		natras->useSerial = recordSerial;
	if(natras->image == VK_NULL_HANDLE || natras->layout == layout)
		return;
	levelBarrier(cmd, natras, 0, natras->numMips, natras->layout, layout);
	natras->layout = layout;
}

void
queueTransitionRaster(Raster *raster, VkImageLayout layout)
{
	VkRaster *natras = GETVKRASTEREXT(raster);
	natras->useSerial = recordSerial;
	if(natras->image == VK_NULL_HANDLE || natras->layout == layout)
		return;
	VkImageMemoryBarrier2 b;
	makeLevelBarrier(&b, natras, 0, natras->numMips, natras->layout, layout);
	streamBarrier(&b);
	natras->layout = layout;
}

struct Staging
{
	VkBuffer buf;
	VmaAllocation alloc;
	uint8 *data;
};

static bool
createStaging(Staging *s, uint32 size, bool readback)
{
	VkBufferCreateInfo bci = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
	bci.size = size;
	bci.usage = readback ? VK_BUFFER_USAGE_TRANSFER_DST_BIT : VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
	bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

	VmaAllocationCreateInfo aci = {};
	aci.usage = VMA_MEMORY_USAGE_AUTO;
	aci.flags = VMA_ALLOCATION_CREATE_MAPPED_BIT |
		(readback ? VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT :
		            VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT);

	VmaAllocationInfo info;
	if(vmaCreateBuffer(vkGlobals.allocator, &bci, &aci, &s->buf, &s->alloc, &info) != VK_SUCCESS)
		return false;
	s->data = (uint8*)info.pMappedData;
	return true;
}

static void
destroyStaging(Staging *s)
{
	vmaDestroyBuffer(vkGlobals.allocator, s->buf, s->alloc);
}

static VkBufferImageCopy
levelCopy(Raster *raster, VkRaster *natras, int32 level)
{
	VkBufferImageCopy r = {};
	r.imageSubresource.aspectMask = natras->aspect & ~VK_IMAGE_ASPECT_STENCIL_BIT;
	r.imageSubresource.mipLevel = level;
	r.imageSubresource.layerCount = 1;
	// raster dimensions are those of the locked level
	r.imageExtent.width = raster->width;
	r.imageExtent.height = raster->height;
	r.imageExtent.depth = 1;
	return r;
}

// a level that's written waits to be copied
struct LevelUpload
{
	Raster *raster;
	VkBuffer buf;
	VmaAllocation alloc;
	uint64 hold;
	VkBufferImageCopy region;
};

// queues the copy of a written level, it goes out before the frame's commands
static void
uploadLevel(const LevelUpload *up)
{
	Raster *raster = up->raster;
	VkRaster *natras = GETVKRASTEREXT(raster);
	const int32 level = up->region.imageSubresource.mipLevel;
	VkImage keepFrom = VK_NULL_HANDLE;
	VkImageLayout keepLayout = natras->layout;
	bool genMips = level == 0 && natras->autogenMipmap && natras->numMips > 1;
	// draws recorded so far must still see the old contents, they keep the old image
	if(usedUnsubmitted(natras)){
		bool all = level == 0 && (natras->numMips == 1 || natras->autogenMipmap);
		VkImage old = natras->image;
		destroyImage(natras);
		// cached sets still point at the old one, even if no new one can be made
		rasterReplaced(raster);
		rtReleaseRaster(raster);
		if(!createImage(raster, VK_IMAGE_USAGE_SAMPLED_BIT |
		                VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT)){
			if(up->alloc)
				vmaDestroyBuffer(vkGlobals.allocator, up->buf, up->alloc);
			releaseStaging(up->hold);
			return;
		}
		// the old one lives until the frame retires
		if(!all && keepLayout != VK_IMAGE_LAYOUT_UNDEFINED)
			keepFrom = old;
	}
	queueImageUpload(natras->image, natras->aspect, natras->numMips, natras->layout, up->buf, up->alloc, &up->region);
	if(keepFrom)
		queueImageKeep(natras->image, keepFrom, keepLayout, raster->originalWidth, raster->originalHeight);
	if(genMips)
		queueImageMips(natras->image, raster->originalWidth, raster->originalHeight);
	natras->layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	releaseStaging(up->hold);
}

static void
queueLevel(Raster *raster, int32 level, VkBuffer buf, VkDeviceSize offset, VmaAllocation alloc, uint64 hold)
{
	LevelUpload up;
	up.raster = raster;
	up.buf = buf;
	up.alloc = alloc;
	up.hold = hold;
	up.region = levelCopy(raster, GETVKRASTEREXT(raster), level);
	up.region.bufferOffset = offset;
	gpuUpload([up] { uploadLevel(&up); });
}

#endif

static uint32
getLevelSize(Raster *raster, int32 level)
{
	int i;
	VkRaster *natras = GETVKRASTEREXT(raster);

	int w = raster->originalWidth;
	int h = raster->originalHeight;

	for(i = 0; i < level; i++){
		if(w > 1)
			w /= 2;
		if(h > 1)
			h /= 2;
	}

	// whole 4x4 blocks, the size needn't be a multiple of 4
	if(natras->isCompressed)
		return (w+3)/4 * ((h+3)/4) * (natras->dxt > 1 || natras->dxt == 0 && natras->hasAlpha ? 16 : 8);

	// halving the stride is wrong for odd widths
	int s = level > 0 ? w*natras->bpp : raster->originalStride;
	return s*h;
}

#ifdef RW_VULKAN

static Raster*
rasterCreateTexture(Raster *raster)
{
	if(raster->format & (Raster::PAL4 | Raster::PAL8)){
		RWERROR((ERR_NOTEXTURE));
		return nil;
	}

	VkRaster *natras = GETVKRASTEREXT(raster);
	switch(raster->format & 0xF00){
	case Raster::C8888:
		natras->hasAlpha = 1;
		raster->depth = 32;
		break;
	case Raster::C888:
		natras->hasAlpha = 0;
		raster->depth = 24;
		break;
	case Raster::C1555:
		natras->hasAlpha = 1;
		raster->depth = 16;
		break;
	default:
		RWERROR((ERR_INVRASTER));
		return nil;
	}
	natras->format = TEXFORMAT;
	natras->aspect = VK_IMAGE_ASPECT_COLOR_BIT;
	natras->bpp = 4;

	raster->stride = raster->width*natras->bpp;

	if(raster->format & Raster::MIPMAP)
		natras->numLevels = calcNumMips(raster->width, raster->height);
	natras->autogenMipmap = (raster->format & (Raster::MIPMAP|Raster::AUTOMIPMAP)) == (Raster::MIPMAP|Raster::AUTOMIPMAP);
	natras->numMips = natras->numLevels;
	if(natras->autogenMipmap)
		natras->numLevels = 1;

	if(!createImage(raster, VK_IMAGE_USAGE_SAMPLED_BIT |
	                VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT))
		return nil;
	return raster;
}

static Raster*
rasterCreateCameraTexture(Raster *raster)
{
	if(raster->format & (Raster::PAL4 | Raster::PAL8)){
		RWERROR((ERR_NOTEXTURE));
		return nil;
	}

	VkRaster *natras = GETVKRASTEREXT(raster);
	switch(raster->format & 0xF00){
	case Raster::C8888:
	case Raster::C1555:
		natras->hasAlpha = 1;
		break;
	case Raster::C888:
	default:
		natras->hasAlpha = 0;
		break;
	}
	natras->format = TEXFORMAT;
	natras->aspect = VK_IMAGE_ASPECT_COLOR_BIT;
	natras->bpp = 4;
	raster->stride = raster->width*natras->bpp;

	natras->autogenMipmap = 0;
	natras->numMips = 1;
	natras->fboMate = nil;

	if(!createImage(raster, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
	                VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT))
		return nil;
	return raster;
}

static Raster*
rasterCreateCamera(Raster *raster)
{
	VkRaster *natras = GETVKRASTEREXT(raster);

	// the swapchain is the camera's image, owned by the device
	// used for locking right now
	raster->format = Raster::C888;
	natras->format = vkGlobals.colorFormat;
	natras->aspect = VK_IMAGE_ASPECT_COLOR_BIT;
	natras->hasAlpha = 0;
	natras->bpp = 3;
	natras->autogenMipmap = 0;
	natras->numMips = 1;
	natras->image = VK_NULL_HANDLE;
	natras->fboMate = nil;

	return raster;
}

static Raster*
rasterCreateZbuffer(Raster *raster, int32 width, int32 height)
{
	VkRaster *natras = GETVKRASTEREXT(raster);

	natras->format = vkGlobals.depthFormat;
	natras->aspect = VK_IMAGE_ASPECT_DEPTH_BIT;
	if(hasStencil(natras->format))
		natras->aspect |= VK_IMAGE_ASPECT_STENCIL_BIT;
	natras->bpp = 4;
	natras->autogenMipmap = 0;
	natras->numMips = 1;
	natras->fboMate = nil;

	// saveDepth copies it aside and the copy takes its place, reserveSavedDepth makes it alike
	if(!createImage(raster, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
	                VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
	                width, height))
		return nil;
	return raster;
}

// a camera's z raster changes size with the window and the world's scale, the image has to follow.
// returns 1 if it got a new one
bool32
resizeZbuffer(Raster *raster, int32 width, int32 height)
{
	VkRaster *natras = GETVKRASTEREXT(raster);
	if(raster->type != Raster::ZBUFFER || natras->image == VK_NULL_HANDLE ||
	   width <= 0 || height <= 0 || natras->imageWidth == width && natras->imageHeight == height)
		return 0;
	waitDrawn();
	// frames in flight keep the old one
	destroyImage(natras);
	rasterReplaced(raster);
	rasterCreateZbuffer(raster, width, height);
	return 1;
}

// a camera texture librw fills: the scene copy's colour and its depth's levels (sceneCopy), the distance
// (sceneDistance)
static bool
createCopyImage(Raster *raster, VkFormat format, int32 levels, VkImageUsageFlags usage)
{
	VkRaster *natras = GETVKRASTEREXT(raster);
	int32 maxLevels = calcNumMips(raster->width, raster->height);
	natras->format = format;
	natras->aspect = VK_IMAGE_ASPECT_COLOR_BIT;
	natras->hasAlpha = 1;
	natras->bpp = format == VK_FORMAT_R16_SFLOAT ? 2 : format == VK_FORMAT_R16G16B16A16_SFLOAT ? 8 : 4;
	natras->autogenMipmap = 0;
	natras->numMips = levels < 1 ? 1 : levels < maxLevels ? levels : maxLevels;
	natras->fboMate = nil;
	raster->stride = raster->width*natras->bpp;
	raster->originalWidth = raster->width;
	raster->originalHeight = raster->height;
	raster->originalStride = raster->stride;
	return createImage(raster, usage | VK_IMAGE_USAGE_SAMPLED_BIT);
}

Raster*
createCopyCameraTexture(int32 width, int32 height, VkFormat format, int32 levels, VkImageUsageFlags usage)
{
	Raster *raster = Raster::create(width, height, 64, Raster::C8888 | Raster::CAMERATEXTURE | Raster::DONTALLOCATE,
		PLATFORM_VULKAN);
	if(raster == nil)
		return nil;
	if(!createCopyImage(raster, format, levels, usage)){
		raster->destroy();
		return nil;
	}
	raster->flags &= ~Raster::DONTALLOCATE;
	return raster;
}

bool32
resizeCopyCameraTexture(Raster *raster, int32 width, int32 height, VkFormat format, int32 levels,
	VkImageUsageFlags usage)
{
	VkRaster *natras = GETVKRASTEREXT(raster);
	if(natras->image && natras->imageWidth == width && natras->imageHeight == height && natras->format == format)
		return 1;
	waitDrawn();
	// frames in flight keep the old one
	destroyImage(natras);
	rasterReplaced(raster);
	raster->width = width;
	raster->height = height;
	return createCopyImage(raster, format, levels, usage);
}

#endif

void
allocateDXT(Raster *raster, int32 dxt, int32 numLevels, bool32 hasAlpha)
{
#ifdef RW_VULKAN
	assert(raster->type == Raster::TEXTURE);

	VkRaster *natras = GETVKRASTEREXT(raster);
	switch(dxt){
	case 1:
		natras->format = hasAlpha ? VK_FORMAT_BC1_RGBA_UNORM_BLOCK : VK_FORMAT_BC1_RGB_UNORM_BLOCK;
		// bogus, but stride*height should be the size of the image
		// 4x4 in 8 bytes
		raster->stride = raster->width/2;
		break;
	case 3:
		natras->format = VK_FORMAT_BC2_UNORM_BLOCK;
		// 4x4 in 16 bytes
		raster->stride = raster->width;
		break;
	case 5:
		natras->format = VK_FORMAT_BC3_UNORM_BLOCK;
		// 4x4 in 16 bytes
		raster->stride = raster->width;
		break;
	default:
		assert(0 && "invalid DXT format");
	}
	natras->dxt = dxt;
	natras->aspect = VK_IMAGE_ASPECT_COLOR_BIT;
	natras->hasAlpha = hasAlpha;
	natras->bpp = 2;
	raster->depth = 16;

	natras->isCompressed = 1;
	if(raster->format & Raster::MIPMAP)
		natras->numLevels = numLevels;
	// can't blit compressed images, so no autogen
	natras->autogenMipmap = 0;
	natras->numMips = natras->numLevels;

	raster->originalStride = raster->stride;

	if(createImage(raster, VK_IMAGE_USAGE_SAMPLED_BIT |
	               VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT))
		raster->flags &= ~Raster::DONTALLOCATE;
#endif
}

void
allocateETC(Raster *raster, int32 numLevels, bool32 hasAlpha)
{
#ifdef RW_VULKAN
	assert(raster->type == Raster::TEXTURE);

	VkRaster *natras = GETVKRASTEREXT(raster);
	// etc1's blocks are valid etc2 ones
	natras->format = hasAlpha ? VK_FORMAT_ETC2_R8G8B8A8_UNORM_BLOCK : VK_FORMAT_ETC2_R8G8B8_UNORM_BLOCK;
	// 4x4 in 8 bytes as dxt1, or in 16 with alpha
	raster->stride = hasAlpha ? raster->width : raster->width/2;
	natras->dxt = 0;
	natras->aspect = VK_IMAGE_ASPECT_COLOR_BIT;
	natras->hasAlpha = hasAlpha;
	natras->bpp = 2;
	raster->depth = 16;

	natras->isCompressed = 1;
	if(raster->format & Raster::MIPMAP)
		natras->numLevels = numLevels;
	natras->autogenMipmap = 0;
	natras->numMips = natras->numLevels;

	raster->originalStride = raster->stride;

	if(createImage(raster, VK_IMAGE_USAGE_SAMPLED_BIT |
	               VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT))
		raster->flags &= ~Raster::DONTALLOCATE;
#endif
}

void
allocate16(Raster *raster, int32 numLevels, bool32 hasAlpha)
{
#ifdef RW_VULKAN
	assert(raster->type == Raster::TEXTURE);

	VkRaster *natras = GETVKRASTEREXT(raster);
	switch(raster->format & 0xF00){
	case Raster::C4444: natras->format = VK_FORMAT_B4G4R4A4_UNORM_PACK16; break;
	case Raster::C1555: natras->format = VK_FORMAT_A1R5G5B5_UNORM_PACK16; break;
	case Raster::C565: natras->format = VK_FORMAT_R5G6B5_UNORM_PACK16; break;
	default: assert(0 && "not a 16 bit format");
	}
	natras->aspect = VK_IMAGE_ASPECT_COLOR_BIT;
	natras->hasAlpha = hasAlpha;
	natras->bpp = 2;
	raster->depth = 16;
	raster->stride = raster->width*2;

	if(raster->format & Raster::MIPMAP)
		natras->numLevels = numLevels;
	natras->autogenMipmap = 0;
	natras->numMips = natras->numLevels;

	raster->originalStride = raster->stride;

	if(createImage(raster, VK_IMAGE_USAGE_SAMPLED_BIT |
	               VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT))
		raster->flags &= ~Raster::DONTALLOCATE;
#endif
}

Raster*
rasterCreate(Raster *raster)
{
	VkRaster *natras = GETVKRASTEREXT(raster);

	natras->isCompressed = 0;
	natras->hasAlpha = 0;
	natras->numLevels = 1;
	natras->numMips = 1;
	natras->dxt = 0;
	natras->bpp = 4;
	natras->filterMode = 0;
	natras->addressU = 0;
	natras->addressV = 0;
	natras->maxAnisotropy = 1;

	Raster *ret = raster;

	if(raster->width == 0 || raster->height == 0){
		raster->flags |= Raster::DONTALLOCATE;
		raster->stride = 0;
		goto ret;
	}
	if(raster->flags & Raster::DONTALLOCATE)
		goto ret;

	switch(raster->type){
#ifdef RW_VULKAN
	case Raster::NORMAL:
	case Raster::TEXTURE:
		ret = rasterCreateTexture(raster);
		break;
	case Raster::CAMERATEXTURE:
		ret = rasterCreateCameraTexture(raster);
		break;
	case Raster::ZBUFFER:
		ret = rasterCreateZbuffer(raster, raster->width, raster->height);
		break;
	case Raster::CAMERA:
		ret = rasterCreateCamera(raster);
		break;
#endif

	default:
		RWERROR((ERR_INVRASTER));
		return nil;
	}

ret:
	raster->originalWidth = raster->width;
	raster->originalHeight = raster->height;
	raster->originalStride = raster->stride;
	raster->originalPixels = raster->pixels;
	return ret;
}

uint8*
rasterLock(Raster *raster, int32 level, int32 lockMode)
{
#ifdef RW_VULKAN
	VkRaster *natras = GETVKRASTEREXT(raster);
	uint8 *px;
	uint32 allocSz;
	int i;

	assert(raster->privateFlags == 0);
	// what's read is what was written before
	if(lockMode & Raster::LOCKREAD || !(lockMode & Raster::LOCKNOFETCH))
		flushGpuWork();

	switch(raster->type){
	case Raster::NORMAL:
	case Raster::TEXTURE:
	case Raster::CAMERATEXTURE:
		for(i = 0; i < level; i++){
			if(raster->width > 1){
				raster->width /= 2;
				raster->stride /= 2;
			}
			if(raster->height > 1)
				raster->height /= 2;
		}
		if(!natras->isCompressed && level > 0)
			raster->stride = raster->width*natras->bpp;

		allocSz = getLevelSize(raster, level);
		assert(raster->pixels == nil);
		natras->lockBuf = VK_NULL_HANDLE;
		if((lockMode & Raster::LOCKREAD || !(lockMode & Raster::LOCKNOFETCH)) &&
		   natras->image != VK_NULL_HANDLE && natras->layout != VK_IMAGE_LAYOUT_UNDEFINED)
			px = nil;
		else if(lockMode & Raster::LOCKWRITE && raster->type != Raster::CAMERATEXTURE &&
		        natras->image != VK_NULL_HANDLE)
			// nothing to fetch, write straight into staging memory
			px = allocStaging(allocSz, 16, &natras->lockHold, &natras->lockBuf, &natras->lockOffset, &natras->lockAlloc);
		else
			px = nil;
		if(px){
			raster->pixels = px;
			raster->privateFlags = lockMode;
			break;
		}
		natras->lockBuf = VK_NULL_HANDLE;
		px = (uint8*)rwMalloc(allocSz, MEMDUR_EVENT | ID_DRIVER);
		raster->pixels = px;

		if((lockMode & Raster::LOCKREAD || !(lockMode & Raster::LOCKNOFETCH)) &&
		   natras->image != VK_NULL_HANDLE && natras->layout != VK_IMAGE_LAYOUT_UNDEFINED){
			Staging s;
			if(createStaging(&s, allocSz, true)){
				// the frame may have drawn to it or moved its layout, finish that first
				if(usedUnsubmitted(natras))
					submitAndWait();
				VkImageLayout prev = natras->layout;
				VkCommandBuffer cmd = beginOneTimeCmd();
				transitionRaster(cmd, raster, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
				VkBufferImageCopy r = levelCopy(raster, natras, level);
				vkCmdCopyImageToBuffer(cmd, natras->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, s.buf, 1, &r);
				transitionRaster(cmd, raster, prev);
				endOneTimeCmd(cmd);
				vmaInvalidateAllocation(vkGlobals.allocator, s.alloc, 0, VK_WHOLE_SIZE);
				memcpy(px, s.data, allocSz);
				destroyStaging(&s);
			}else
				memset(px, 0, allocSz);
		}

		raster->privateFlags = lockMode;
		break;

	case Raster::CAMERA:
		if(lockMode & Raster::PRIVATELOCK_WRITE)
			assert(0 && "can't lock framebuffer for writing");
		{
		// the unlock puts back the size the app gave the camera since its creation, not the creation size
		raster->originalWidth = raster->width;
		raster->originalHeight = raster->height;
		raster->originalStride = raster->stride;
		raster->width = vkGlobals.extent.width;
		raster->height = vkGlobals.extent.height;
		// rgb as gl3's glReadPixels
		raster->stride = raster->width*3;
		natras->bpp = 3;
		allocSz = raster->height*raster->stride;
		uint8 *rows = (uint8*)rwMalloc(raster->height*raster->width*4, MEMDUR_EVENT | ID_DRIVER);
		px = (uint8*)rwMalloc(allocSz, MEMDUR_EVENT | ID_DRIVER);
		if(!readbackRaster(raster, rows))
			memset(rows, 0, raster->height*raster->width*4);
		// bottom row first, as gl3 has it
		for(i = 0; i < raster->height; i++){
			uint8 *src = rows + (raster->height-1-i)*raster->width*4;
			uint8 *dst = px + i*raster->stride;
			for(int32 x = 0; x < raster->width; x++){
				dst[0] = src[0];
				dst[1] = src[1];
				dst[2] = src[2];
				src += 4;
				dst += 3;
			}
		}
		rwFree(rows);
		assert(raster->pixels == nil);
		raster->pixels = px;
		}
		raster->privateFlags = lockMode;
		break;

	default:
		assert(0 && "cannot lock this type of raster yet");
		return nil;
	}

	return px;
#else
	return nil;
#endif
}

void
rasterUnlock(Raster *raster, int32 level)
{
#ifdef RW_VULKAN
	VkRaster *natras = GETVKRASTEREXT(raster);

	assert(raster->pixels);

	switch(raster->type){
	case Raster::NORMAL:
	case Raster::TEXTURE:
		if(natras->lockBuf){
			queueLevel(raster, level, natras->lockBuf, natras->lockOffset, natras->lockAlloc, natras->lockHold);
			natras->lockBuf = VK_NULL_HANDLE;
			// not ours to free
			raster->pixels = nil;
		}else if(raster->privateFlags & Raster::LOCKWRITE && natras->image != VK_NULL_HANDLE){
			uint32 size = getLevelSize(raster, level);
			VkBuffer buf;
			VkDeviceSize offset;
			VmaAllocation alloc;
			uint64 hold;
			uint8 *data = allocStaging(size, 16, &hold, &buf, &offset, &alloc);
			if(data){
				memcpy(data, raster->pixels, size);
				queueLevel(raster, level, buf, offset, alloc, hold);
			}
		}
		break;

	case Raster::CAMERATEXTURE:
		// a render target, the blocking way
		if(raster->privateFlags & Raster::LOCKWRITE && natras->image != VK_NULL_HANDLE){
			flushGpuWork();
			uint32 size = getLevelSize(raster, level);
			Staging s;
			if(!createStaging(&s, size, false))
				break;
			memcpy(s.data, raster->pixels, size);
			vmaFlushAllocation(vkGlobals.allocator, s.alloc, 0, VK_WHOLE_SIZE);
			// draws recorded so far must still see the old contents
			if(usedUnsubmitted(natras))
				submitAndWait();

			VkCommandBuffer cmd = beginOneTimeCmd();
			transitionRaster(cmd, raster, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
			VkBufferImageCopy r = levelCopy(raster, natras, level);
			vkCmdCopyBufferToImage(cmd, s.buf, natras->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r);
			transitionRaster(cmd, raster, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
			endOneTimeCmd(cmd);
			destroyStaging(&s);
		}
		break;

	case Raster::CAMERA:
		// TODO: write?
		break;
	}

	if(raster->pixels)
		rwFree(raster->pixels);
	raster->pixels = nil;
#endif
	raster->width = raster->originalWidth;
	raster->height = raster->originalHeight;
	raster->stride = raster->originalStride;
	raster->pixels = raster->originalPixels;
	raster->privateFlags = 0;
}

int32
rasterNumLevels(Raster *raster)
{
	return GETVKRASTEREXT(raster)->numLevels;
}

// Almost the same as d3d9 and ps2 function
bool32
imageFindRasterFormat(Image *img, int32 type,
	int32 *pWidth, int32 *pHeight, int32 *pDepth, int32 *pFormat)
{
	int32 width, height, depth, format;

	assert((type&0xF) == Raster::TEXTURE);

	width = img->width;
	height = img->height;

	depth = img->depth;

	if(depth <= 8)
		depth = 32;

	switch(depth){
	case 32:
		if(img->hasAlpha())
			format = Raster::C8888;
		else{
			format = Raster::C888;
			depth = 24;
		}
		break;
	case 24:
		format = Raster::C888;
		break;
	case 16:
		format = Raster::C1555;
		break;

	case 8:
	case 4:
	default:
		RWERROR((ERR_INVRASTER));
		return 0;
	}

	format |= type;

	*pWidth = width;
	*pHeight = height;
	*pDepth = depth;
	*pFormat = format;

	return 1;
}

static void
conv_ARGB1555_from_RGBA8888(uint8 *out, uint8 *in)
{
	uint32 r, g, b, a;
	a = (in[3] >> 7) & 1;
	r = in[0] >> 3;
	g = in[1] >> 3;
	b = in[2] >> 3;
	uint16 v = (uint16)(a<<15 | r<<10 | g<<5 | b);
	out[0] = v & 0xFF;
	out[1] = v >> 8;
}

// no pixel has alpha under half
static bool
imageSolidAlpha(Image *image)
{
	if(image->depth != 32)
		return false;
	for(int32 y = 0; y < image->height; y++){
		uint8 *line = image->pixels + y*image->stride;
		for(int32 x = 0; x < image->width; x++)
			if(line[x*image->bpp + 3] < 128)
				return false;
	}
	return true;
}

bool32
rasterHasAlpha(Raster *raster)
{
	return GETVKRASTEREXT(raster)->hasAlpha;
}

void
setSolidAlpha(Raster *raster, bool32 solid)
{
	GETVKRASTEREXT(raster)->solidAlpha = !!solid;
}

bool32
rasterFromImage(Raster *raster, Image *image)
{
	if((raster->type&0xF) != Raster::TEXTURE)
		return 0;

	void (*conv)(uint8 *out, uint8 *in) = nil;

	// Unpalettize image if necessary but don't change original
	Image *truecolimg = nil;
	if(image->depth <= 8){
		truecolimg = Image::create(image->width, image->height, image->depth);
		truecolimg->pixels = image->pixels;
		truecolimg->stride = image->stride;
		truecolimg->palette = image->palette;
		truecolimg->unpalettize();
		image = truecolimg;
	}

	VkRaster *natras = GETVKRASTEREXT(raster);
	int32 format = raster->format&0xF00;
	assert(!natras->isCompressed);
	// everything is RGBA8 on the gpu
	switch(image->depth){
	case 32:
		if(format == Raster::C8888 || format == Raster::C888)
			conv = conv_RGBA8888_from_RGBA8888;
		else
			goto err;
		break;
	case 24:
		if(format == Raster::C8888 || format == Raster::C888)
			conv = conv_RGBA8888_from_RGB888;
		else
			goto err;
		break;
	case 16:
		if(format == Raster::C1555)
			conv = conv_RGBA8888_from_ARGB1555;
		else
			goto err;
		break;

	case 8:
	case 4:
	default:
	err:
		if(truecolimg)
			truecolimg->destroy();
		RWERROR((ERR_INVRASTER));
		return 0;
	}

	// only level 0 decides alpha, smaller mips must not overwrite it
	if(raster->width == raster->originalWidth && raster->height == raster->originalHeight){
		natras->hasAlpha = image->hasAlpha();
		natras->solidAlpha = natras->hasAlpha && imageSolidAlpha(image);
	}

	bool unlock = false;
	if(raster->pixels == nil){
		raster->lock(0, Raster::LOCKWRITE|Raster::LOCKNOFETCH);
		unlock = true;
	}

	uint8 *pixels = raster->pixels;
	assert(pixels);
	uint8 *imgpixels = image->pixels + (image->height-1)*image->stride;

	int x, y;
	assert(image->width == raster->width);
	assert(image->height == raster->height);
	for(y = 0; y < image->height; y++){
		uint8 *imgrow = imgpixels;
		uint8 *rasrow = pixels;
		for(x = 0; x < image->width; x++){
			conv(rasrow, imgrow);
			// no alpha in C888
			if(format == Raster::C888)
				rasrow[3] = 0xFF;
			imgrow += image->bpp;
			rasrow += natras->bpp;
		}
		imgpixels -= image->stride;
		pixels += raster->stride;
	}
	if(unlock)
		raster->unlock(0);

	if(truecolimg)
		truecolimg->destroy();

	return 1;
}

// allocate16's pixels
static void
conv_RGBA8888_from_B4G4R4A4(uint8 *out, uint8 *in)
{
	out[0] = (in[0] >> 4)*17;
	out[1] = (in[1] & 15)*17;
	out[2] = (in[1] >> 4)*17;
	out[3] = (in[0] & 15)*17;
}

static void
conv_RGBA8888_from_A1R5G5B5(uint8 *out, uint8 *in)
{
	uint32 v = in[0] | in[1]<<8;
	out[0] = (v>>10 & 31)*255/31;
	out[1] = (v>>5 & 31)*255/31;
	out[2] = (v & 31)*255/31;
	out[3] = v>>15 ? 255 : 0;
}

static void
conv_RGB888_from_R5G6B5(uint8 *out, uint8 *in)
{
	uint32 v = in[0] | in[1]<<8;
	out[0] = (v>>11)*255/31;
	out[1] = (v>>5 & 63)*255/63;
	out[2] = (v & 31)*255/31;
}

Image*
rasterToImage(Raster *raster)
{
	int32 depth;
	Image *image;

	VkRaster *natras = GETVKRASTEREXT(raster);
	// no decoder for etc
	if(natras->isCompressed && natras->dxt == 0){
		RWERROR((ERR_INVRASTER));
		return nil;
	}
	if(natras->isCompressed){
		bool unlock = false;
		if(raster->pixels == nil){
			if(raster->lock(0, Raster::LOCKREAD) == nil)
				return nil;
			unlock = true;
		}
		// the blocks cover at least 4x4
		image = Image::create(raster->width < 4 ? 4 : raster->width, raster->height < 4 ? 4 : raster->height, 32);
		image->allocate();
		image->setPixelsDXT(natras->dxt, raster->pixels);
		if(natras->dxt == 1 && !natras->hasAlpha)
			image->removeMask();
		image->width = raster->width;
		image->height = raster->height;
		// the raster has the last row first
		for(int32 y = 0; y < image->height/2; y++){
			uint8 *a = image->pixels + y*image->stride;
			uint8 *b = image->pixels + (image->height-1-y)*image->stride;
			for(int32 x = 0; x < image->stride; x++){
				uint8 tmp = a[x];
				a[x] = b[x];
				b[x] = tmp;
			}
		}
		if(unlock)
			raster->unlock(0);
		return image;
	}

	void (*conv)(uint8 *out, uint8 *in) = nil;
	switch(raster->format & 0xF00){
	case Raster::C1555:
		// either kept as it is or as rgba8
		depth = natras->bpp == 2 ? 32 : 16;
		conv = natras->bpp == 2 ? conv_RGBA8888_from_A1R5G5B5 : conv_ARGB1555_from_RGBA8888;
		break;
	case Raster::C4444:
		depth = 32;
		conv = conv_RGBA8888_from_B4G4R4A4;
		break;
	case Raster::C565:
		depth = 24;
		conv = conv_RGB888_from_R5G6B5;
		break;
	case Raster::C8888:
		depth = 32;
		conv = conv_RGBA8888_from_RGBA8888;
		break;
	case Raster::C888:
		depth = 24;
		// takes the first three bytes
		conv = conv_RGB888_from_RGB888;
		break;

	default:
	case Raster::C555:
	case Raster::LUM8:
		RWERROR((ERR_INVRASTER));
		return nil;
	}

	if(raster->format & Raster::PAL4 ||
	   raster->format & Raster::PAL8){
		RWERROR((ERR_INVRASTER));
		return nil;
	}

	// lock only after validating so error returns don't leave it locked
	bool unlock = false;
	if(raster->pixels == nil){
		if(raster->lock(0, Raster::LOCKREAD) == nil)
			return nil;
		unlock = true;
	}

	image = Image::create(raster->width, raster->height, depth);
	image->allocate();

	uint8 *imgpixels = image->pixels + (image->height-1)*image->stride;
	uint8 *pixels = raster->pixels;

	int x, y;
	assert(image->width == raster->width);
	assert(image->height == raster->height);
	for(y = 0; y < image->height; y++){
		uint8 *imgrow = imgpixels;
		uint8 *rasrow = pixels;
		for(x = 0; x < image->width; x++){
			conv(imgrow, rasrow);
			imgrow += image->bpp;
			rasrow += natras->bpp;
		}
		imgpixels -= image->stride;
		pixels += raster->stride;
	}

	if(unlock)
		raster->unlock(0);

	return image;
}

static void*
createNativeRaster(void *object, int32 offset, int32)
{
	VkRaster *ras = PLUGINOFFSET(VkRaster, object, offset);
	memset(ras, 0, sizeof(VkRaster));
	ras->layout = VK_IMAGE_LAYOUT_UNDEFINED;
	return object;
}

#ifdef RW_VULKAN
static void
deleteNativeRaster(Raster *raster)
{
	VkRaster *natras = GETVKRASTEREXT(raster);
	evictRaster(raster);
	switch(raster->type){
	case Raster::CAMERATEXTURE:
	case Raster::ZBUFFER:
	case Raster::CAMERA:
		if(natras->fboMate){
			// Break apart from currently associated mate
			VkRaster *mate = GETVKRASTEREXT(natras->fboMate);
			mate->fboMate = nil;
			natras->fboMate = nil;
		}
		break;
	}
	rtReleaseRaster(raster);
	if(raster->type != Raster::CAMERA)
		destroyImage(natras);
}
#endif

// Raster::destroy frees the raster after it
static void*
destroyNativeRaster(void *object, int32 offset, int32)
{
#ifdef RW_VULKAN
	Raster *raster = (Raster*)object;
	VkRaster *natras = PLUGINOFFSET(VkRaster, object, offset);
	forgetRaster(raster);
	// destroyed while locked for writing into staging memory, the gpu never saw it
	if(natras->lockBuf){
		if(natras->lockAlloc)
			vmaDestroyBuffer(vkGlobals.allocator, natras->lockBuf, natras->lockAlloc);
		natras->lockBuf = VK_NULL_HANDLE;
		releaseStaging(natras->lockHold);
	}else if(raster->privateFlags && raster->pixels)
		rwFree(raster->pixels);
	gpuDelete([raster] { deleteNativeRaster(raster); });
#endif
	return object;
}

static void*
copyNativeRaster(void *dst, void *, int32 offset, int32)
{
	VkRaster *d = PLUGINOFFSET(VkRaster, dst, offset);
	d->image = VK_NULL_HANDLE;
	d->alloc = nil;
	d->view = VK_NULL_HANDLE;
	d->layout = VK_IMAGE_LAYOUT_UNDEFINED;
	d->fboMate = nil;
	d->texSet = VK_NULL_HANDLE;
	d->rtSlot = 0;
	d->batchSamplerKey = 0;
	return dst;
}

// convert desktop gl3 pixel data (RGB8, RGBA5551) into our RGBA8
static void
convertGl3Level(uint8 *dst, uint8 *src, int32 numPixels, int32 format)
{
	int32 i;
	switch(format & 0xF00){
	case Raster::C888:
		for(i = 0; i < numPixels; i++){
			conv_RGBA8888_from_RGB888(dst, src);
			dst += 4;
			src += 3;
		}
		break;
	case Raster::C1555:
		for(i = 0; i < numPixels; i++){
			uint8 tmp[2];
			conv_ARGB1555_from_RGBA5551(tmp, src);
			conv_RGBA8888_from_ARGB1555(dst, tmp);
			dst += 4;
			src += 2;
		}
		break;
	default:
		memcpy(dst, src, numPixels*4);
		break;
	}
}

Texture*
readNativeTexture(Stream *stream)
{
	uint32 platform;
	if(!findChunk(stream, ID_STRUCT, nil, nil)){
		RWERROR((ERR_CHUNK, "STRUCT"));
		return nil;
	}
	platform = stream->readU32();
	// gl3 textures can be read too
	if(platform != PLATFORM_VULKAN && platform != PLATFORM_GL3){
		RWERROR((ERR_PLATFORM, platform));
		return nil;
	}
	Texture *tex = Texture::create(nil);
	if(tex == nil)
		return nil;

	// Texture
	tex->filterAddressing = stream->readU32();
	stream->read8(tex->name, 32);
	stream->read8(tex->mask, 32);

	// Raster
	uint32 format = stream->readU32();
	int32 width = stream->readI32();
	int32 height = stream->readI32();
	int32 depth = stream->readI32();
	int32 numLevels = stream->readI32();

	// Native raster
	int32 subplatform = stream->readI32();
	int32 flags = stream->readI32();
	int32 compression = stream->readI32();

	// desktop gl3 data has to be converted, gles gl3 is RGBA8 like ours
	bool convert = platform == PLATFORM_GL3 && subplatform == 0 && !(flags & 2);

	Raster *raster;
	if(flags & 2){
		raster = Raster::create(width, height, depth, format | Raster::TEXTURE | Raster::DONTALLOCATE, PLATFORM_VULKAN);
		if(raster)
			allocateDXT(raster, compression, numLevels, flags & 1);
	}else{
		raster = Raster::create(width, height, depth, format | Raster::TEXTURE, PLATFORM_VULKAN);
	}
	if(raster == nil){
		tex->destroy();
		return nil;
	}
	tex->raster = raster;

	uint32 size;
	uint8 *data;
	for(int32 i = 0; i < numLevels; i++){
		size = stream->readU32();
		data = raster->lock(i, Raster::LOCKWRITE|Raster::LOCKNOFETCH);
		if(convert && (format & 0xF00) != Raster::C8888){
			uint8 *tmp = rwNewT(uint8, size, MEMDUR_FUNCTION | ID_DRIVER);
			stream->read8(tmp, size);
			convertGl3Level(data, tmp, raster->width*raster->height, format);
			rwFree(tmp);
		}else
			stream->read8(data, size);
		raster->unlock(i);
	}
	return tex;
}

void
writeNativeTexture(Texture *tex, Stream *stream)
{
	Raster *raster = tex->raster;
	VkRaster *natras = GETVKRASTEREXT(raster);

	int32 chunksize = getSizeNativeTexture(tex);
	writeChunkHeader(stream, ID_STRUCT, chunksize-12);
	stream->writeU32(PLATFORM_VULKAN);

	// Texture
	stream->writeU32(tex->filterAddressing);
	stream->write8(tex->name, 32);
	stream->write8(tex->mask, 32);

	// Raster
	int32 numLevels = natras->numLevels;
	stream->writeI32(raster->format);
	stream->writeI32(raster->width);
	stream->writeI32(raster->height);
	stream->writeI32(raster->depth);
	stream->writeI32(numLevels);

	// Native raster
	int32 flags = 0;
	int32 compression = 0;
	if(natras->hasAlpha)
		flags |= 1;
	if(natras->isCompressed){
		flags |= 2;
		compression = natras->dxt;
	}
	stream->writeI32(0);
	stream->writeI32(flags);
	stream->writeI32(compression);
	// TODO: auto mipmaps?

	uint32 size;
	uint8 *data;
	for(int32 i = 0; i < numLevels; i++){
		size = getLevelSize(raster, i);
		stream->writeU32(size);
		data = raster->lock(i, Raster::LOCKREAD);
		stream->write8(data, size);
		raster->unlock(i);
	}
}

uint32
getSizeNativeTexture(Texture *tex)
{
	uint32 size = 12 + 72 + 32;
	int32 levels = tex->raster->getNumLevels();
	for(int32 i = 0; i < levels; i++)
		size += 4 + getLevelSize(tex->raster, i);
	return size;
}

void registerNativeRaster(void)
{
	nativeRasterOffset = Raster::registerPlugin(sizeof(VkRaster),
	                                            ID_RASTERVULKAN,
	                                            createNativeRaster,
	                                            destroyNativeRaster,
	                                            copyNativeRaster);
}

}
}
