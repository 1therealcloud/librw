namespace rw {
namespace vk {

// needs vulkan (volk) and vk_mem_alloc.h included before

struct VkRaster
{
	VkImage image;
	VmaAllocation alloc;
	VkImageView view;
	VkFormat format;
	VkImageLayout layout;	// layout of all mip levels
	VkImageAspectFlags aspect;
	int32 bpp;	// bytes per pixel of locked data
	int32 numMips;	// mips in the vulkan image, can be > numLevels with autogen
	// size of the image, the app resizes a camera's z raster by its width and height
	int32 imageWidth;
	int32 imageHeight;

	bool isCompressed;
	bool hasAlpha;
	bool solidAlpha;	// has alpha, never under half
	// in the ray traced shadows' texture array, slot+1 or 0. of that rtEpoch
	int32 rtSlot;
	uint32 rtEpoch;
	bool autogenMipmap;
	int8 numLevels;
	// cached filtermode and addressing
	uint8 filterMode;
	uint8 addressU;
	uint8 addressV;
	int32 maxAnisotropy;

	int32 dxt;	// 0, 1, 3, 5
	Raster *fboMate;	// color or zbuffer raster mate of this one
	uint32 useSerial;	// recordSerial when last used by the frame command buffer
	// staging memory a write lock hands out, nil buffer if it's rwMalloc'd
	VkBuffer lockBuf;
	VkDeviceSize lockOffset;
	VmaAllocation lockAlloc;
	uint64 lockHold;	// releaseStaging's
	// texture set with only this raster bound, valid while texSetEpoch matches
	// and the filter, addressing and anisotropy it was made for
	VkDescriptorSet texSet;
	uint32 texSetEpoch;
	int32 texSetFilter;
	int32 texSetAddressU;
	int32 texSetAddressV;
	int32 texSetMaxAniso;
	int32 texSetMipBias;
	// the batched draws' sampler for the key it was found for, 0 none yet (vkstate.cpp)
	uint32 batchSamplerKey;
	int32 batchSampler;
};

extern int32 nativeRasterOffset;
#define GETVKRASTEREXT(raster) PLUGINOFFSET(rw::vk::VkRaster, raster, rw::vk::nativeRasterOffset)

void registerNativeRaster(void);
bool hasStencil(VkFormat fmt);
void transitionRaster(VkCommandBuffer cmd, Raster *raster, VkImageLayout layout);
// into the frame's command buffer with the queued draws (vkstream.h), for what goes through them after it
void queueTransitionRaster(Raster *raster, VkImageLayout layout);
bool32 resizeZbuffer(Raster *raster, int32 width, int32 height);
// a camera texture of format that librw fills, sampled, with up to levels mip levels. the resize keeps the raster,
// it makes a new image when the size or the format changed and returns 1 if it has one
Raster *createCopyCameraTexture(int32 width, int32 height, VkFormat format, int32 levels, VkImageUsageFlags usage);
bool32 resizeCopyCameraTexture(Raster *raster, int32 width, int32 height, VkFormat format, int32 levels,
	VkImageUsageFlags usage);

Raster *rasterCreate(Raster *raster);
uint8 *rasterLock(Raster*, int32 level, int32 lockMode);
void rasterUnlock(Raster*, int32);
int32 rasterNumLevels(Raster*);
bool32 imageFindRasterFormat(Image *img, int32 type,
	int32 *width, int32 *height, int32 *depth, int32 *format);
bool32 rasterFromImage(Raster *raster, Image *image);
Image *rasterToImage(Raster *raster);

void allocateDXT(Raster *raster, int32 dxt, int32 numLevels, bool32 hasAlpha);
void allocateETC(Raster *raster, int32 numLevels, bool32 hasAlpha);
Texture *readNativeTexture(Stream *stream);
void writeNativeTexture(Texture *tex, Stream *stream);
uint32 getSizeNativeTexture(Texture *tex);

}
}
