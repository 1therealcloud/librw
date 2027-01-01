#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
#include <thread>
#include <mutex>
#include <vector>
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <chrono>

#include "../rwbase.h"
#include "../rwerror.h"
#include "../rwplg.h"
#include "../rwrender.h"
#include "../rwengine.h"
#include "../rwpipeline.h"
#include "../rwobjects.h"
#ifdef RW_VULKAN

#include "rwvk.h"
#include "rwvkpipe.h"
#include "vkdevice.h"
#include "vkraster.h"
#include "vkshader.h"
#include "vkstate.h"
#include "vktarget.h"
#include "vkimmed.h"
#include "vkpipe.h"
#include "vkrt.h"
#include "vkcmaa.h"
#include "vktaa.h"
#include "vkprofile.h"
#include "vkstream.h"
#include "vkcompat.h"
#include <tracy/Tracy.hpp>
#include <SDL3/SDL_vulkan.h>
#ifdef __ANDROID__
#include <android/native_window.h>
#endif
#include <VkBootstrap.h>
#ifdef _WIN32
// VK_EXT_full_screen_exclusive's types are windows' (none of its functions are called)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <vulkan/vulkan_win32.h>
#endif

#define PLUGIN_ID 0

namespace rw {
namespace vk {

VkGlobals vkGlobals;
TracyVkCtx tracyCtx;
VkCaps vkCaps;

#ifdef TRACY_ENABLE
// a list's, open where it's drawn
static thread_local std::vector<ProfileZone*> listZones;

ProfileZone::ProfileZone(const char *name)
{
	size_t len = strlen(name);
	cpu = new tracy::ScopedZone(0, "", 0, name, len, name, len, 0);
	gpu = nil;
	if(inList()){
		later([name] { listZones.push_back(new ProfileZone(name)); });
		gpu = this;
		return;
	}
	// queued, the frame it's in remembered: one still open at its end is ended there
	if(tracyCtx && vkGlobals.frameStarted){
		streamZoneBegin(name, len);
		gpu = (void*)(uintptr)(vkGlobals.frameIndex+1);
	}
}

ProfileZone::~ProfileZone(void)
{
	if(gpu == this)
		later([] { delete listZones.back(); listZones.pop_back(); });
	else if(gpu && vkGlobals.frameStarted && (uintptr)gpu == vkGlobals.frameIndex+1)
		streamZoneEnd();
	delete (tracy::ScopedZone*)cpu;
}
#endif

// the swapchain can be kept out of the driver's exclusive fullscreen (VK_EXT_full_screen_exclusive)
static bool32 fullScreenExclusiveControl;

#define VKCHECK(x) checkResult(x, #x)

static bool32
checkResult(VkResult res, const char *what)
{
	if(res == VK_SUCCESS)
		return 1;
	char msg[256];
	snprintf(msg, sizeof(msg), "%s: VkResult %d", what, res);
	RWERROR((ERR_GENERAL, msg));
	return 0;
}

/*
 * Frames and deferred destruction
 */

// the parts' threads defer too
static std::mutex deferLock;

void
deferDestroy(void (*fn)(void*), void *arg)
{
	std::lock_guard<std::mutex> l(deferLock);
	// between frames the last submitted frame is the one that may still use it
	int i = vkGlobals.frameStarted ? vkGlobals.frame : (vkGlobals.frame+vkGlobals.numFrames-1) % vkGlobals.numFrames;
	VkFrame *f = &vkGlobals.frames[i];
	if(f->numDeferred >= f->maxDeferred){
		f->maxDeferred = f->maxDeferred ? f->maxDeferred*2 : 64;
		f->deferred = (DeferredDestroy*)rwRealloc(f->deferred, f->maxDeferred*sizeof(DeferredDestroy),
			MEMDUR_EVENT | ID_DRIVER);
	}
	f->deferred[f->numDeferred].fn = fn;
	f->deferred[f->numDeferred].arg = arg;
	f->numDeferred++;
}

static const int32 allDeferred = 0x7FFFFFFF;

static void
runDeferred(VkFrame *f, int32 max)
{
	int32 i;
	// a callback may defer again, that goes to the end of the list
	for(i = 0; i < f->numDeferred && i < max; i++)
		f->deferred[i].fn(f->deferred[i].arg);
	f->numDeferred -= i;
	if(f->numDeferred)
		memmove(f->deferred, f->deferred+i, f->numDeferred*sizeof(DeferredDestroy));
}

/*
 * The gpu's work of other threads than the one that draws: uploads and deletions. they wait for the next list of a frame,
 * and are done before it's drawn. deletions while a list is filled are done after it, it may have what they delete
 */

struct GpuWork
{
	void (*fn)(const void*);
	uint32 size;	// of the data after it, padded
};
typedef std::vector<uint64> WorkQueue;

struct DeadObject
{
	void (*fn)(void*);
	void *object;
	uint32 list;	// the last one that may have it
};

static std::mutex workLock;
static WorkQueue workNow, workAfter;
static bool32 workQueued;
static bool32 listOpen;		// a frame's list is being filled
static thread_local bool32 drawsLists;	// this thread's work is done at once, it draws
static uint32 lastList;
static std::atomic<uint32> lastDrawn;
static std::vector<DeadObject> deadObjects;
static thread_local bool32 deletesDrawn;	// what's in a deleted object goes with it
static void (*drawWait)(void);

static void
runWork(WorkQueue *queue)
{
	// what it does may queue again
	WorkQueue q;
	q.swap(*queue);
	for(size_t i = 0; i < q.size();){
		const GpuWork *w = (const GpuWork*)&q[i];
		i += sizeof(GpuWork)/sizeof(uint64);
		w->fn(&q[i]);
		i += w->size;
	}
}

void
gpuWork(void (*fn)(const void*), const void *data, uint32 size, bool32 deletes)
{
	if(!workQueued || drawsLists){
		fn(data);
		return;
	}
	std::lock_guard<std::mutex> l(workLock);
	WorkQueue *q = deletes && listOpen ? &workAfter : &workNow;
	const size_t at = q->size();
	const uint32 n = (size + sizeof(uint64)-1)/sizeof(uint64);
	q->resize(at + sizeof(GpuWork)/sizeof(uint64) + n);
	GpuWork *w = (GpuWork*)&(*q)[at];
	w->fn = fn;
	w->size = n;
	memcpy(w+1, data, size);
}

bool32
deleteLater(void (*fn)(void*), void *object)
{
	if(!workQueued || drawsLists || deletesDrawn)
		return 0;
	std::lock_guard<std::mutex> l(workLock);
	deadObjects.push_back({ fn, object, lastList });
	return 1;
}

void
deleteDrawn(void)
{
	std::vector<DeadObject> drawn;
	{
		std::lock_guard<std::mutex> l(workLock);
		const uint32 last = lastDrawn.load(std::memory_order_acquire);
		auto it = std::stable_partition(deadObjects.begin(), deadObjects.end(),
			[last](const DeadObject &d) { return (int32)(d.list - last) > 0; });
		drawn.assign(it, deadObjects.end());
		deadObjects.erase(it, deadObjects.end());
	}
	// they're called again for what they hold, that's in no list either
	deletesDrawn = 1;
	for(const DeadObject &d : drawn)
		d.fn(d.object);
	deletesDrawn = 0;
}

void
setDrawThread(bool32 on)
{
	drawsLists = on;
}

void
setDrawWait(void (*wait)(void))
{
	drawWait = wait;
}

void
waitDrawn(void)
{
	if(drawWait && !drawsLists)
		drawWait();
}

void
flushGpuWork(void)
{
	if(drawsLists || !workQueued)
		return;
	waitDrawn();
	WorkQueue q;
	{
		std::lock_guard<std::mutex> l(workLock);
		q.swap(workNow);
	}
	drawsLists = 1;
	runWork(&q);
	drawsLists = 0;
}

void
queueGpuWork(bool32 on)
{
	if(on == workQueued)
		return;
	assert(!listOpen);
	waitDrawn();
	if(!on){
		lastDrawn = lastList;
		// a geometry's may have more to delete
		do{
			deleteDrawn();
			flushGpuWork();
		}while(!deadObjects.empty());
	}
	workQueued = on;
}

struct FrameList
{
	DrawList *draws;
	WorkQueue work;
	uint32 number;
	uint64 latencyId;	// its markers'
};

static uint64 latencyFrameId;	// of the frame being made
static uint64 latencyDrawId;	// of the frame being drawn

FrameList*
createFrameList(void)
{
	FrameList *list = new FrameList;
	list->draws = createDrawList();
	list->number = 0;
	list->latencyId = 0;
	return list;
}

void
destroyFrameList(FrameList *list)
{
	assert(list->work.empty());
	destroyDrawList(list->draws);
	delete list;
}

void
beginFrameList(FrameList *list)
{
	assert(list->work.empty());
	{
		std::lock_guard<std::mutex> l(workLock);
		listOpen = 1;
		list->number = ++lastList;
	}
	openList(list->draws);
	beginList(list->draws);
}

void
endFrameList(FrameList *list)
{
	endList(list->draws);
	list->latencyId = latencyFrameId;
	std::lock_guard<std::mutex> l(workLock);
	listOpen = 0;
	list->work.swap(workNow);
	workNow.swap(workAfter);
}

void
drawFrameList(FrameList *list)
{
	const bool32 draws = drawsLists;
	drawsLists = 1;
	latencyDrawId = list->latencyId;
	runWork(&list->work);
	drawList(list->draws, 0, listLength(list->draws));
	drawsLists = draws;
	lastDrawn.store(list->number, std::memory_order_release);
}

/*
 * Uploads
 */

static const uint32 stagingRingSize = 32*1024*1024;

struct ImageUpload
{
	VkImage image;	// nil when cancelled
	VkImageAspectFlags aspect;
	VkImageLayout oldLayout;
	int32 numMips;
	VkBuffer src;
	bool32 genMips;
	int32 width, height;	// of level 0, for mips and kept levels
	// levels not written are copied from here, the image it replaces
	VkImage keepFrom;
	VkImageLayout keepLayout;
	uint32 givenLevels;	// levels written explicitly, not generated
	int32 numRegions;
	VkBufferImageCopy regions[16];
};

struct BufferUpload
{
	VkBuffer dst;	// nil when cancelled
	VkBuffer src;
	VkBufferCopy region;
};

struct OwnStaging
{
	VkBuffer buf;
	VmaAllocation alloc;
};

// written to the ring and not queued yet: locked rasters, and what waits in the gpu's work. where they start
static std::vector<uint64> stagingHolds;
// reflex's calls come from the game's thread, the one that draws makes a new one
static std::recursive_mutex swapchainLock;
// the ring's, any thread may write to it
static std::mutex stagingLock;

static ImageUpload *imageUploads;
static int32 numImageUploads, maxImageUploads;
static BufferUpload *bufferUploads;
static int32 numBufferUploads, maxBufferUploads;
// staging buffers that didn't fit the ring, freed once their uploads are recorded
static OwnStaging *ownStaging;
static int32 numOwnStaging, maxOwnStaging;
static VkImageMemoryBarrier2 *barriers;
static int32 maxBarriers;

static bool32
createStagingRing(void)
{
	VkBufferCreateInfo bci = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
	bci.size = stagingRingSize;
	bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
	bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
	VmaAllocationCreateInfo aci = {};
	aci.usage = VMA_MEMORY_USAGE_AUTO;
	aci.flags = VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT;
	VmaAllocationInfo info;
	if(!VKCHECK(vmaCreateBuffer(vkGlobals.allocator, &bci, &aci,
	                            &vkGlobals.stagingBuf, &vkGlobals.stagingAlloc, &info)))
		return 0;
	vkGlobals.stagingData = (uint8*)info.pMappedData;
	vkGlobals.stagingSize = stagingRingSize;
	vkGlobals.stagingHead = 0;
	vkGlobals.stagingTail = 0;
	stagingHolds.clear();
	return 1;
}

static void
destroyOwnStagingCB(void *arg)
{
	OwnStaging *s = (OwnStaging*)arg;
	vmaDestroyBuffer(vkGlobals.allocator, s->buf, s->alloc);
	rwFree(s);
}

uint8*
allocStaging(uint32 size, uint32 align, uint64 *hold,
	VkBuffer *buf, VkDeviceSize *offset, VmaAllocation *alloc)
{
	if(hold)
		*hold = NO_STAGING_HOLD;
	std::unique_lock<std::mutex> l(stagingLock);
	uint64 ringSize = vkGlobals.stagingSize;
	uint64 a = vkGlobals.props.limits.optimalBufferCopyOffsetAlignment;
	if(a < align)
		a = align;
	uint64 pos = (vkGlobals.stagingHead + a-1)/a*a;
	// no wrapping inside an allocation
	if(pos%ringSize + size > ringSize)
		pos = (pos/ringSize + 1)*ringSize;
	if(size <= ringSize/4 && pos+size - vkGlobals.stagingTail <= ringSize){
		if(hold){
			*hold = pos;
			stagingHolds.push_back(pos);
		}
		vkGlobals.stagingHead = pos+size;
		*buf = vkGlobals.stagingBuf;
		*offset = pos%ringSize;
		*alloc = nil;
		return vkGlobals.stagingData + *offset;
	}

	l.unlock();

	// ring is full or this is too big, never wait for the gpu
	VkBufferCreateInfo bci = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
	bci.size = size ? size : 4;
	bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
	bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
	VmaAllocationCreateInfo aci = {};
	aci.usage = VMA_MEMORY_USAGE_AUTO;
	aci.flags = VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT;
	VmaAllocationInfo info;
	if(!VKCHECK(vmaCreateBuffer(vkGlobals.allocator, &bci, &aci, buf, alloc, &info)))
		return nil;
	*offset = 0;
	return (uint8*)info.pMappedData;
}

void
releaseStaging(uint64 hold)
{
	if(hold == NO_STAGING_HOLD)
		return;
	std::lock_guard<std::mutex> l(stagingLock);
	// mostly the oldest
	auto it = std::find(stagingHolds.begin(), stagingHolds.end(), hold);
	assert(it != stagingHolds.end());
	stagingHolds.erase(it);
}

// ring memory up to here is used by what is submitted now
static uint64
stagingLimit(void)
{
	std::lock_guard<std::mutex> l(stagingLock);
	return stagingHolds.empty() ? vkGlobals.stagingHead : *std::min_element(stagingHolds.begin(), stagingHolds.end());
}

static void
retireStaging(uint64 end)
{
	std::lock_guard<std::mutex> l(stagingLock);
	if(end > vkGlobals.stagingTail)
		vkGlobals.stagingTail = end;
}

static void
addOwnStaging(VkBuffer buf, VmaAllocation alloc)
{
	if(alloc == nil)
		return;
	if(numOwnStaging >= maxOwnStaging){
		maxOwnStaging = maxOwnStaging ? maxOwnStaging*2 : 16;
		ownStaging = rwResizeT(OwnStaging, ownStaging, maxOwnStaging, MEMDUR_EVENT | ID_DRIVER);
	}
	ownStaging[numOwnStaging].buf = buf;
	ownStaging[numOwnStaging].alloc = alloc;
	numOwnStaging++;
}

static ImageUpload*
findImageUpload(VkImage image)
{
	// usually the last one, levels come one after another
	for(int32 i = numImageUploads-1; i >= 0; i--)
		if(imageUploads[i].image == image)
			return &imageUploads[i];
	return nil;
}

void
queueImageUpload(VkImage image, VkImageAspectFlags aspect, int32 numMips, VkImageLayout oldLayout,
	VkBuffer src, VmaAllocation srcAlloc, const VkBufferImageCopy *region)
{
	addOwnStaging(src, srcAlloc);
	ImageUpload *u = findImageUpload(image);
	uint32 level = region->imageSubresource.mipLevel;
	if(u && u->src == src){
		// one copy can't have two regions for the same level, the newer one wins
		for(int32 i = 0; i < u->numRegions; i++)
			if(u->regions[i].imageSubresource.mipLevel == level){
				u->regions[i] = *region;
				u->givenLevels |= 1u<<level;
				return;
			}
		if(u->numRegions < nelem(u->regions)){
			u->regions[u->numRegions++] = *region;
			u->givenLevels |= 1u<<level;
			return;
		}
	}
	if(numImageUploads >= maxImageUploads){
		maxImageUploads = maxImageUploads ? maxImageUploads*2 : 64;
		imageUploads = rwResizeT(ImageUpload, imageUploads, maxImageUploads, MEMDUR_EVENT | ID_DRIVER);
	}
	u = &imageUploads[numImageUploads++];
	memset(u, 0, sizeof(ImageUpload));
	u->image = image;
	u->aspect = aspect;
	u->oldLayout = oldLayout;
	u->numMips = numMips;
	u->src = src;
	u->regions[0] = *region;
	u->numRegions = 1;
	u->givenLevels = 1u<<level;
}

void
queueImageMips(VkImage image, int32 width, int32 height)
{
	ImageUpload *u = findImageUpload(image);
	if(u == nil)
		return;
	u->genMips = 1;
	u->width = width;
	u->height = height;
}

void
queueImageKeep(VkImage image, VkImage from, VkImageLayout fromLayout, int32 width, int32 height)
{
	ImageUpload *u = findImageUpload(image);
	if(u == nil)
		return;
	u->keepFrom = from;
	u->keepLayout = fromLayout;
	u->width = width;
	u->height = height;
}

void
queueBufferUpload(VkBuffer dst, VkDeviceSize dstOffset, VkBuffer src, VmaAllocation srcAlloc,
	VkDeviceSize srcOffset, VkDeviceSize size)
{
	addOwnStaging(src, srcAlloc);
	if(numBufferUploads >= maxBufferUploads){
		maxBufferUploads = maxBufferUploads ? maxBufferUploads*2 : 64;
		bufferUploads = rwResizeT(BufferUpload, bufferUploads, maxBufferUploads, MEMDUR_EVENT | ID_DRIVER);
	}
	BufferUpload *u = &bufferUploads[numBufferUploads++];
	u->dst = dst;
	u->src = src;
	u->region.srcOffset = srcOffset;
	u->region.dstOffset = dstOffset;
	u->region.size = size;
}

void
cancelImageUploads(VkImage image)
{
	for(int32 i = 0; i < numImageUploads; i++){
		if(imageUploads[i].image == image)
			imageUploads[i].image = VK_NULL_HANDLE;
		if(imageUploads[i].keepFrom == image)
			imageUploads[i].keepFrom = VK_NULL_HANDLE;
	}
}

void
cancelBufferUploads(VkBuffer buffer, VkDeviceSize offset, VkDeviceSize size)
{
	// buffers can share a vulkan buffer, only cancel the range
	for(int32 i = 0; i < numBufferUploads; i++){
		BufferUpload *u = &bufferUploads[i];
		if(u->dst == buffer && u->region.dstOffset < offset+size &&
		   offset < u->region.dstOffset+u->region.size)
			u->dst = VK_NULL_HANDLE;
	}
}

static bool32
haveUploads(void)
{
	return numImageUploads || numBufferUploads;
}

static VkImageMemoryBarrier2*
addBarrier(int32 *n, VkImage image, VkImageAspectFlags aspect, int32 base, int32 count,
	VkImageLayout from, VkImageLayout to)
{
	if(*n >= maxBarriers){
		maxBarriers = maxBarriers ? maxBarriers*2 : 64;
		barriers = rwResizeT(VkImageMemoryBarrier2, barriers, maxBarriers, MEMDUR_EVENT | ID_DRIVER);
	}
	VkImageMemoryBarrier2 *b = &barriers[(*n)++];
	memset(b, 0, sizeof(*b));
	b->sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
	layoutMasks(from, &b->srcStageMask, &b->srcAccessMask);
	layoutMasks(to, &b->dstStageMask, &b->dstAccessMask);
	// textures may also be sampled in the vertex stage
	if(from == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)
		b->srcStageMask |= VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT;
	if(to == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)
		b->dstStageMask |= VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT;
	b->oldLayout = from;
	b->newLayout = to;
	b->srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	b->dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	b->image = image;
	b->subresourceRange.aspectMask = aspect;
	b->subresourceRange.baseMipLevel = base;
	b->subresourceRange.levelCount = count;
	b->subresourceRange.layerCount = 1;
	return b;
}

static void
barrierBatch(VkCommandBuffer cmd, int32 n, VkMemoryBarrier2 *mem)
{
	if(n == 0 && mem == nil)
		return;
	VkDependencyInfo dep = { VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
	dep.imageMemoryBarrierCount = n;
	dep.pImageMemoryBarriers = barriers;
	if(mem){
		dep.memoryBarrierCount = 1;
		dep.pMemoryBarriers = mem;
	}
	vkCmdPipelineBarrier2(cmd, &dep);
}

// an image is in a batch only once, as destination or as source of kept levels
static bool32
inBatch(int32 start, int32 end, VkImage image)
{
	for(int32 i = start; i < end; i++)
		if(imageUploads[i].image == image || imageUploads[i].keepFrom == image)
			return 1;
	return 0;
}

static int32
batchEnd(int32 start)
{
	int32 i;
	for(i = start+1; i < numImageUploads; i++){
		ImageUpload *u = &imageUploads[i];
		if(u->image == VK_NULL_HANDLE)
			continue;
		if(inBatch(start, i, u->image) || u->keepFrom && inBatch(start, i, u->keepFrom))
			break;
	}
	return i;
}

static void
keepLevels(VkCommandBuffer cmd, ImageUpload *u)
{
	VkImageCopy copies[16];
	int32 i, j, n;
	n = 0;
	for(i = 0; i < u->numMips; i++){
		for(j = 0; j < u->numRegions; j++)
			if(u->regions[j].imageSubresource.mipLevel == (uint32)i)
				break;
		if(j < u->numRegions)
			continue;
		VkImageCopy *c = &copies[n++];
		memset(c, 0, sizeof(*c));
		c->srcSubresource.aspectMask = u->aspect;
		c->srcSubresource.mipLevel = i;
		c->srcSubresource.layerCount = 1;
		c->dstSubresource = c->srcSubresource;
		c->extent.width = u->width>>i ? u->width>>i : 1;
		c->extent.height = u->height>>i ? u->height>>i : 1;
		c->extent.depth = 1;
	}
	if(n)
		vkCmdCopyImage(cmd, u->keepFrom, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
			u->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, n, copies);
}

// blit down the mip chains from level 0, one barrier per level for all images
static void
generateMips(VkCommandBuffer cmd, int32 start, int32 end)
{
	int32 i, level, n, maxMips;
	maxMips = 0;
	for(i = start; i < end; i++)
		if(imageUploads[i].image && imageUploads[i].genMips && imageUploads[i].numMips > maxMips)
			maxMips = imageUploads[i].numMips;
	for(level = 1; level < maxMips; level++){
		n = 0;
		for(i = start; i < end; i++){
			ImageUpload *u = &imageUploads[i];
			if(u->image && u->genMips && level < u->numMips)
				addBarrier(&n, u->image, u->aspect, level-1, 1,
					VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
		}
		barrierBatch(cmd, n, nil);
		for(i = start; i < end; i++){
			ImageUpload *u = &imageUploads[i];
			if(u->image == VK_NULL_HANDLE || !u->genMips || level >= u->numMips)
				continue;
			if(u->givenLevels & 1u<<level)
				continue;
			int32 w = u->width>>(level-1) ? u->width>>(level-1) : 1;
			int32 h = u->height>>(level-1) ? u->height>>(level-1) : 1;
			VkImageBlit blit = {};
			blit.srcSubresource.aspectMask = u->aspect;
			blit.srcSubresource.mipLevel = level-1;
			blit.srcSubresource.layerCount = 1;
			blit.srcOffsets[1].x = w;
			blit.srcOffsets[1].y = h;
			blit.srcOffsets[1].z = 1;
			blit.dstSubresource.aspectMask = u->aspect;
			blit.dstSubresource.mipLevel = level;
			blit.dstSubresource.layerCount = 1;
			blit.dstOffsets[1].x = w > 1 ? w/2 : 1;
			blit.dstOffsets[1].y = h > 1 ? h/2 : 1;
			blit.dstOffsets[1].z = 1;
			vkCmdBlitImage(cmd, u->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
				u->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
				1, &blit, vkGlobals.mipFilter);
		}
	}
}

static void
recordImageBatch(VkCommandBuffer cmd, int32 start, int32 end, VkMemoryBarrier2 *mem)
{
	int32 i, n;
	ImageUpload *u;

	n = 0;
	for(i = start; i < end; i++){
		u = &imageUploads[i];
		if(u->image == VK_NULL_HANDLE)
			continue;
		addBarrier(&n, u->image, u->aspect, 0, u->numMips,
			u->oldLayout, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
		if(u->keepFrom)
			addBarrier(&n, u->keepFrom, u->aspect, 0, u->numMips,
				u->keepLayout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
	}
	barrierBatch(cmd, n, nil);

	for(i = start; i < end; i++){
		u = &imageUploads[i];
		if(u->image == VK_NULL_HANDLE)
			continue;
		if(u->keepFrom)
			keepLevels(cmd, u);
		vkCmdCopyBufferToImage(cmd, u->src, u->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
			u->numRegions, u->regions);
	}

	generateMips(cmd, start, end);

	n = 0;
	for(i = start; i < end; i++){
		u = &imageUploads[i];
		if(u->image == VK_NULL_HANDLE)
			continue;
		if(u->genMips && u->numMips > 1){
			addBarrier(&n, u->image, u->aspect, 0, u->numMips-1,
				VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
			addBarrier(&n, u->image, u->aspect, u->numMips-1, 1,
				VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
		}else
			addBarrier(&n, u->image, u->aspect, 0, u->numMips,
				VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
		if(u->keepFrom)
			addBarrier(&n, u->keepFrom, u->aspect, 0, u->numMips,
				VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, u->keepLayout);
	}
	barrierBatch(cmd, n, mem);
}

// records everything queued, buffers first, then images in batches
static void
flushUploads(VkCommandBuffer cmd)
{
	ZoneScopedN("vk flushUploads");
	int32 i, start, end;

	vmaFlushAllocation(vkGlobals.allocator, vkGlobals.stagingAlloc, 0, VK_WHOLE_SIZE);
	for(i = 0; i < numOwnStaging; i++)
		vmaFlushAllocation(vkGlobals.allocator, ownStaging[i].alloc, 0, VK_WHOLE_SIZE);

	// buffers are always new, nothing to wait for before the copies
	bool32 haveBuffers = 0;
	for(i = 0; i < numBufferUploads; i++){
		BufferUpload *u = &bufferUploads[i];
		if(u->dst == VK_NULL_HANDLE)
			continue;
		vkCmdCopyBuffer(cmd, u->src, u->dst, 1, &u->region);
		haveBuffers = 1;
	}
	VkMemoryBarrier2 mem = { VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
	mem.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
	mem.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
	mem.dstStageMask = VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT;
	mem.dstAccessMask = VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_2_INDEX_READ_BIT;

	// the buffer barrier goes with the first batch's last one
	start = 0;
	while(start < numImageUploads){
		end = batchEnd(start);
		recordImageBatch(cmd, start, end, haveBuffers ? &mem : nil);
		haveBuffers = 0;
		start = end;
	}
	if(haveBuffers)
		barrierBatch(cmd, 0, &mem);

	for(i = 0; i < numOwnStaging; i++){
		OwnStaging *s = rwNewT(OwnStaging, 1, MEMDUR_EVENT | ID_DRIVER);
		*s = ownStaging[i];
		deferDestroy(destroyOwnStagingCB, s);
	}
	numOwnStaging = 0;
	numImageUploads = 0;
	numBufferUploads = 0;
}

static void
destroyUploads(void)
{
	for(int32 i = 0; i < numOwnStaging; i++)
		vmaDestroyBuffer(vkGlobals.allocator, ownStaging[i].buf, ownStaging[i].alloc);
	numOwnStaging = 0;
	numImageUploads = 0;
	numBufferUploads = 0;
	rwFree(imageUploads);
	rwFree(bufferUploads);
	rwFree(ownStaging);
	rwFree(barriers);
	imageUploads = nil;
	bufferUploads = nil;
	ownStaging = nil;
	barriers = nil;
	maxImageUploads = 0;
	maxBufferUploads = 0;
	maxOwnStaging = 0;
	maxBarriers = 0;
	if(vkGlobals.stagingBuf)
		vmaDestroyBuffer(vkGlobals.allocator, vkGlobals.stagingBuf, vkGlobals.stagingAlloc);
	vkGlobals.stagingBuf = VK_NULL_HANDLE;
	vkGlobals.stagingAlloc = nil;
	vkGlobals.stagingData = nil;
}

/*
 * Present thread
 */

// submit and present of a frame run on their own thread, which also acquires the image for the next frame.
// queue access of both threads goes through queueLock

struct PresentJob
{
	VkCommandBufferSubmitInfo cbi[1 + MAX_FRAME_CMDS];	// the uploads first
	uint32 numCmds;
	VkSemaphore waitSem;	// null if the frame waited on its acquire already
	VkSemaphore renderSem;
	VkFence fence;
	uint32 imageIndex;
	// image for the next frame
	bool32 acquire;
	VkFence nextFence;
	VkSemaphore nextSem;
	uint64 presentId;	// reflex's frame, 0 for none
	uint64 recorded;	// what the stream's worker has to have recorded, 0 when it has
};

static std::mutex queueLock;
static std::mutex presentLock;
static std::condition_variable presentCond;
static std::thread presentThread;
static PresentJob presentJob;
static bool32 presentQuit;
static bool32 presentBusy;	// a job is queued or running
static bool32 presentSubmitted;	// the job's submit is on the queue
static bool32 presentAcquired;	// the job's acquire is done
static bool32 presentStale;	// swapchain has to be made again
static VkResult acquireResult;
static VkResult presentResult;
static uint32 acquiredIndex;
// the window has another surface now or none, android takes it from an app in the background
static std::atomic<bool> surfaceLost;

// the swapchain has to be made again after this
static bool32
isStaleResult(VkResult res)
{
	if(res == VK_ERROR_SURFACE_LOST_KHR)
		surfaceLost = true;
#ifndef __ANDROID__
	// android's compositor turns the image to the display's orientation, that's always suboptimal there
	if(res == VK_SUBOPTIMAL_KHR)
		return 1;
#endif
	return res == VK_ERROR_OUT_OF_DATE_KHR || res == VK_ERROR_SURFACE_LOST_KHR;
}

static VkResult
queueSubmit(const VkSubmitInfo2 *si, VkFence fence)
{
	std::lock_guard<std::mutex> l(queueLock);
	return vkQueueSubmit2(vkGlobals.queue, 1, si, fence);
}

// reflex's markers go with the present id of their frame. the spec asks no external sync of them,
// the present thread sets its own
static void
setLatencyMarker(VkLatencyMarkerNV marker, uint64 presentId)
{
	if(!vkGlobals.lowLatency || presentId == 0 || vkGlobals.swapchain == VK_NULL_HANDLE)
		return;
	VkSetLatencyMarkerInfoNV mi = { VK_STRUCTURE_TYPE_SET_LATENCY_MARKER_INFO_NV };
	mi.presentID = presentId;
	mi.marker = marker;
	vkSetLatencyMarkerNV(vkGlobals.device, vkGlobals.swapchain, &mi);
}

static void
presentMain(void)
{
#ifdef TRACY_ENABLE
	tracy::SetThreadName("vk present");
#endif
	std::unique_lock<std::mutex> l(presentLock);
	for(;;){
		presentCond.wait(l, []{ return presentBusy || presentQuit; });
		if(!presentBusy)
			return;
		PresentJob job = presentJob;
		l.unlock();
		if(job.recorded){
			ZoneScopedN("vk record wait");
			streamWaitRecorded(job.recorded);
		}

		VkSemaphoreSubmitInfo wait = { VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO };
		wait.semaphore = job.waitSem;
		wait.stageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT;
		VkSemaphoreSubmitInfo signal = { VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO };
		signal.semaphore = job.renderSem;
		signal.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
		VkSubmitInfo2 si = { VK_STRUCTURE_TYPE_SUBMIT_INFO_2 };
		si.waitSemaphoreInfoCount = job.waitSem ? 1 : 0;
		si.pWaitSemaphoreInfos = &wait;
		si.commandBufferInfoCount = job.numCmds;
		si.pCommandBufferInfos = job.cbi;
		si.signalSemaphoreInfoCount = 1;
		si.pSignalSemaphoreInfos = &signal;
		// the driver ties the gpu's work to the frame
		VkLatencySubmissionPresentIdNV submitId = { VK_STRUCTURE_TYPE_LATENCY_SUBMISSION_PRESENT_ID_NV };
		submitId.presentID = job.presentId;
		if(job.presentId)
			si.pNext = &submitId;
		{
			ZoneScopedN("vk submit");
			VKCHECK(queueSubmit(&si, job.fence));
		}
		setLatencyMarker(VK_LATENCY_MARKER_RENDERSUBMIT_END_NV, job.presentId);
		l.lock();
		presentSubmitted = 1;
		l.unlock();
		presentCond.notify_all();

		VkPresentInfoKHR pi = { VK_STRUCTURE_TYPE_PRESENT_INFO_KHR };
		pi.waitSemaphoreCount = 1;
		pi.pWaitSemaphores = &job.renderSem;
		pi.swapchainCount = 1;
		pi.pSwapchains = &vkGlobals.swapchain;
		pi.pImageIndices = &job.imageIndex;
		VkPresentIdKHR presentId = { VK_STRUCTURE_TYPE_PRESENT_ID_KHR };
		presentId.swapchainCount = 1;
		presentId.pPresentIds = &job.presentId;
		if(job.presentId)
			pi.pNext = &presentId;
		VkResult res;
		setLatencyMarker(VK_LATENCY_MARKER_PRESENT_START_NV, job.presentId);
		{
			ZoneScopedN("vk present");
			std::lock_guard<std::mutex> q(queueLock);
			res = vkQueuePresentKHR(vkGlobals.queue, &pi);
		}
		setLatencyMarker(VK_LATENCY_MARKER_PRESENT_END_NV, job.presentId);
		bool32 stale = isStaleResult(res);

		// after the present: until then this frame's image is still acquired too, the acquire waited for the
		// display with few images. a stale swapchain is made again before the next frame anyway
		bool32 acquired = job.acquire && !stale;
		uint32 index = 0;
		VkResult acquireRes = VK_SUCCESS;
		if(acquired){
			ZoneScopedN("vk acquire next");
			vkWaitForFences(vkGlobals.device, 1, &job.nextFence, VK_TRUE, UINT64_MAX);
			acquireRes = vkAcquireNextImageKHR(vkGlobals.device, vkGlobals.swapchain, UINT64_MAX,
				job.nextSem, VK_NULL_HANDLE, &index);
		}

		l.lock();
		if(acquired){
			acquireResult = acquireRes;
			acquiredIndex = index;
			presentAcquired = 1;
		}
		if(stale)
			presentStale = 1;
		else if(res != VK_SUCCESS && res != VK_SUBOPTIMAL_KHR)
			presentResult = res;
		presentBusy = 0;
		presentCond.notify_all();
	}
}

static void
waitPresent(void)
{
	std::unique_lock<std::mutex> l(presentLock);
	presentCond.wait(l, []{ return !presentBusy; });
}

static void
waitPresentSubmit(void)
{
	std::unique_lock<std::mutex> l(presentLock);
	presentCond.wait(l, []{ return !presentBusy || presentSubmitted; });
}

// waits for the image the last job acquired, 0 if there is none
static bool32
takeAcquired(void)
{
	std::unique_lock<std::mutex> l(presentLock);
	presentCond.wait(l, []{ return !presentBusy || presentAcquired; });
	if(!presentAcquired)
		return 0;
	presentAcquired = 0;
	VkResult res = acquireResult;
	if(res == VK_SUCCESS || res == VK_SUBOPTIMAL_KHR){
		vkGlobals.imageIndex = acquiredIndex;
		return 1;
	}
	if(!isStaleResult(res))
		checkResult(res, "vkAcquireNextImageKHR");
	return 0;
}

static void
startPresentThread(void)
{
	presentQuit = 0;
	presentBusy = 0;
	presentAcquired = 0;
	presentStale = 0;
	presentResult = VK_SUCCESS;
	presentThread = std::thread(presentMain);
}

static void
stopPresentThread(void)
{
	if(!presentThread.joinable())
		return;
	{
		std::lock_guard<std::mutex> l(presentLock);
		presentQuit = 1;
	}
	presentCond.notify_all();
	presentThread.join();
}

void
deviceWaitIdle(void)
{
	waitPresent();
	std::lock_guard<std::mutex> q(queueLock);
	vkDeviceWaitIdle(vkGlobals.device);
}

// the command buffer that goes before the frame's in its submit, if anything was queued
static uint32
recordUploads(VkFrame *f, VkCommandBufferSubmitInfo *cbi)
{
	ZoneScopedN("vk recordUploads");
	f->stagingEnd = stagingLimit();
	if(!haveUploads())
		return 0;
	VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
	bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
	vkBeginCommandBuffer(f->uploadCmd, &bi);
	flushUploads(f->uploadCmd);
	vkEndCommandBuffer(f->uploadCmd);
	cbi->sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
	cbi->pNext = nil;
	cbi->commandBuffer = f->uploadCmd;
	cbi->deviceMask = 0;
	return 1;
}

VkCommandBuffer
beginOneTimeCmd(void)
{
	VkCommandBuffer cmd = vkGlobals.oneTimeCmd;
	vkResetCommandBuffer(cmd, 0);
	VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
	bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
	vkBeginCommandBuffer(cmd, &bi);
	// whatever reads or draws after this expects them done
	if(haveUploads())
		flushUploads(cmd);
	return cmd;
}

void
endOneTimeCmd(VkCommandBuffer cmd)
{
	uint64 end = stagingLimit();
	vkEndCommandBuffer(cmd);
	VkCommandBufferSubmitInfo cbi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO };
	cbi.commandBuffer = cmd;
	VkSubmitInfo2 si = { VK_STRUCTURE_TYPE_SUBMIT_INFO_2 };
	si.commandBufferInfoCount = 1;
	si.pCommandBufferInfos = &cbi;
	// the last frame has to be on the queue before this
	waitPresentSubmit();
	VKCHECK(queueSubmit(&si, vkGlobals.oneTimeFence));
	// the fence also covers everything submitted before
	vkWaitForFences(vkGlobals.device, 1, &vkGlobals.oneTimeFence, VK_TRUE, UINT64_MAX);
	vkResetFences(vkGlobals.device, 1, &vkGlobals.oneTimeFence);
	retireStaging(end);
}

/*
 * Swapchain
 */

static void
destroySemaphoreCB(void *arg)
{
	vkDestroySemaphore(vkGlobals.device, (VkSemaphore)arg, nil);
}

static void
destroySwapchainResources(void)
{
	uint32 i;
	for(i = 0; i < vkGlobals.numImages; i++){
		vkDestroyImageView(vkGlobals.device, vkGlobals.imageViews[i], nil);
		// a present may still wait on it, idle devices don't tell
		deferDestroy(destroySemaphoreCB, (void*)vkGlobals.renderSems[i]);
	}
	rwFree(vkGlobals.images);
	rwFree(vkGlobals.imageViews);
	rwFree(vkGlobals.renderSems);
	rwFree(vkGlobals.imageLayouts);
	vkGlobals.imageLayouts = nil;
	vkGlobals.images = nil;
	vkGlobals.imageViews = nil;
	vkGlobals.renderSems = nil;
	vkGlobals.numImages = 0;
}

static void destroyGammaTarget(void);
static void applyLatencySleepMode(void);

// without vsync as gl's swap interval 0, mailbox is capped at the refresh rate in fullscreen on some drivers.
// immediate isn't there with some laptops' own present
static VkPresentModeKHR
choosePresentMode(void)
{
	if(vkGlobals.vsync)
		return VK_PRESENT_MODE_FIFO_KHR;
	VkPresentModeKHR modes[16];
	uint32 n = nelem(modes);
	if(vkGetPhysicalDeviceSurfacePresentModesKHR(vkGlobals.physDevice, vkGlobals.surface, &n, modes) < 0)
		n = 0;
	bool32 mailbox = 0;
	for(uint32 i = 0; i < n; i++){
		if(modes[i] == VK_PRESENT_MODE_IMMEDIATE_KHR)
			return VK_PRESENT_MODE_IMMEDIATE_KHR;
		if(modes[i] == VK_PRESENT_MODE_MAILBOX_KHR)
			mailbox = 1;
	}
	return mailbox ? VK_PRESENT_MODE_MAILBOX_KHR : VK_PRESENT_MODE_FIFO_KHR;
}

static bool32 preferRgba8;

void
preferRgba8Swapchain(bool32 enabled)
{
	preferRgba8 = enabled;
}

const char*
getSwapchainFormatName(void)
{
	switch(vkGlobals.colorFormat){
	case VK_FORMAT_R8G8B8A8_UNORM: return "RGBA8";
	case VK_FORMAT_B8G8R8A8_UNORM: return "BGRA8";
	default: return "other";
	}
}

static float32 surfaceScale = 1.0f;

void
setSurfaceScale(float32 scale)
{
	surfaceScale = scale;
}

void
scaleToSurface(int32 *w, int32 *h)
{
#ifdef __ANDROID__
	if(surfaceScale < 1.0f && *w > 0 && *h > 0){
		*w = std::max((int32)(*w*surfaceScale + 2.0f) & ~3, 4);
		*h = std::max((int32)(*h*surfaceScale + 2.0f) & ~3, 4);
	}
#endif
}

#ifdef __ANDROID__
// what the surface was last asked to have
static int32 askedWidth, askedHeight;
#endif

static bool32
createSwapchain(void)
{
	int w, h;
	SDL_GetWindowSizeInPixels(vkGlobals.window, &w, &h);
#ifdef __ANDROID__
	scaleToSurface(&w, &h);
	ANativeWindow *native = (ANativeWindow*)SDL_GetPointerProperty(SDL_GetWindowProperties(vkGlobals.window),
		SDL_PROP_WINDOW_ANDROID_WINDOW_POINTER, nil);
	// the surface's current extent follows it
	if(native && w > 0 && h > 0)
		ANativeWindow_setBuffersGeometry(native, w, h, 0);
	askedWidth = w;
	askedHeight = h;
#endif

	vkb::SwapchainBuilder builder(vkGlobals.physDevice, vkGlobals.device, vkGlobals.surface,
		vkGlobals.queueFamily, vkGlobals.queueFamily);
	VkPresentModeKHR presentMode = choosePresentMode();
	VkImageUsageFlags usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
		VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
	// the gamma curve's input
	VkSurfaceCapabilitiesKHR caps;
	if(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(vkGlobals.physDevice, vkGlobals.surface, &caps) != VK_SUCCESS)
		caps = {};
	bool32 localRead = vkGlobals.localRead && (caps.supportedUsageFlags & VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT);
	if(localRead)
		usage |= VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT;
	// cmaa's
	bool32 sampled = (caps.supportedUsageFlags & VK_IMAGE_USAGE_SAMPLED_BIT) != 0;
	if(sampled)
		usage |= VK_IMAGE_USAGE_SAMPLED_BIT;
	const VkSurfaceFormatKHR rgba = { VK_FORMAT_R8G8B8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR };
	const VkSurfaceFormatKHR bgra = { VK_FORMAT_B8G8R8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR };
	builder.set_desired_format(preferRgba8 ? rgba : bgra)
	       .add_fallback_format(preferRgba8 ? bgra : rgba)
	       .set_desired_extent(w, h)
	       // mailbox keeps one queued besides the shown one, dwm may hold another
	       .set_desired_min_image_count(presentMode == VK_PRESENT_MODE_MAILBOX_KHR ? 4 : 3)
	       .set_image_usage_flags(usage)
	       .set_old_swapchain(vkGlobals.swapchain);
#ifdef _WIN32
	// a window over the whole screen stays a window: the driver's own exclusive mode set the display's mode again on
	// each focus change, alt-tab and minimize blanked the screen for seconds. flip through dwm is as fast
	VkSurfaceFullScreenExclusiveInfoEXT fse = { VK_STRUCTURE_TYPE_SURFACE_FULL_SCREEN_EXCLUSIVE_INFO_EXT };
	fse.fullScreenExclusive = VK_FULL_SCREEN_EXCLUSIVE_DISALLOWED_EXT;
	if(fullScreenExclusiveControl)
		builder.add_pNext(&fse);
#endif
#ifdef __ANDROID__
	if(caps.supportedTransforms & VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR)
		builder.set_pre_transform_flags(VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR);
	if(!(caps.supportedCompositeAlpha & VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR))
		builder.set_composite_alpha_flags(VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR);
#endif
	// reflex works only on swapchains made for it
	VkSwapchainLatencyCreateInfoNV lci = { VK_STRUCTURE_TYPE_SWAPCHAIN_LATENCY_CREATE_INFO_NV };
	lci.latencyModeEnable = VK_TRUE;
	if(vkGlobals.lowLatency)
		builder.add_pNext(&lci);
	builder.set_desired_present_mode(presentMode);
	builder.add_fallback_present_mode(VK_PRESENT_MODE_FIFO_KHR);
	auto ret = builder.build();
	if(!ret){
		isStaleResult(ret.vk_result());
		RWERROR((ERR_GENERAL, ret.error().message().c_str()));
		return 0;
	}
	vkb::Swapchain sc = ret.value();

	destroySwapchainResources();
	destroyGammaTarget();
	if(vkGlobals.swapchain)
		vkDestroySwapchainKHR(vkGlobals.device, vkGlobals.swapchain, nil);
	vkGlobals.swapchainLocalRead = localRead;
	vkGlobals.swapchainSampled = sampled;

	vkGlobals.swapchain = sc.swapchain;
	vkGlobals.presentMode = sc.present_mode;
	vkGlobals.colorFormat = sc.image_format;
	vkGlobals.extent = sc.extent;

	auto images = sc.get_images().value();
	auto views = sc.get_image_views().value();
	vkGlobals.numImages = (uint32)images.size();
	vkGlobals.images = rwNewT(VkImage, vkGlobals.numImages, MEMDUR_EVENT | ID_DRIVER);
	vkGlobals.imageViews = rwNewT(VkImageView, vkGlobals.numImages, MEMDUR_EVENT | ID_DRIVER);
	vkGlobals.renderSems = rwNewT(VkSemaphore, vkGlobals.numImages, MEMDUR_EVENT | ID_DRIVER);
	vkGlobals.imageLayouts = rwNewT(VkImageLayout, vkGlobals.numImages, MEMDUR_EVENT | ID_DRIVER);
	VkSemaphoreCreateInfo sci = { VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO };
	for(uint32 i = 0; i < vkGlobals.numImages; i++){
		vkGlobals.images[i] = images[i];
		vkGlobals.imageViews[i] = views[i];
		compatAddView(views[i], vkGlobals.colorFormat, VK_SAMPLE_COUNT_1_BIT);
		vkGlobals.imageLayouts[i] = VK_IMAGE_LAYOUT_UNDEFINED;
		vkCreateSemaphore(vkGlobals.device, &sci, nil, &vkGlobals.renderSems[i]);
	}
	// the sleep mode is the swapchain's
	applyLatencySleepMode();

	return 1;
}

static void
destroyStandin(void)
{
	if(vkGlobals.standinView)
		vkDestroyImageView(vkGlobals.device, vkGlobals.standinView, nil);
	if(vkGlobals.standinImage)
		vmaDestroyImage(vkGlobals.allocator, vkGlobals.standinImage, vkGlobals.standinAlloc);
	vkGlobals.standinView = VK_NULL_HANDLE;
	vkGlobals.standinImage = VK_NULL_HANDLE;
	vkGlobals.standinAlloc = nil;
}

// the rest of the driver keeps rendering to the camera, give it an image of the old size
static bool32
createStandin(void)
{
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
	ici.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
		VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
	VmaAllocationCreateInfo aci = {};
	aci.usage = VMA_MEMORY_USAGE_AUTO;
	if(!VKCHECK(vmaCreateImage(vkGlobals.allocator, &ici, &aci,
	                           &vkGlobals.standinImage, &vkGlobals.standinAlloc, nil)))
		return 0;
	VkImageViewCreateInfo vci = { VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
	vci.image = vkGlobals.standinImage;
	vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
	vci.format = vkGlobals.colorFormat;
	vci.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
	vci.subresourceRange.levelCount = 1;
	vci.subresourceRange.layerCount = 1;
	if(!VKCHECK(vkCreateImageView(vkGlobals.device, &vci, nil, &vkGlobals.standinView))){
		destroyStandin();
		return 0;
	}
	vkGlobals.standinLayout = VK_IMAGE_LAYOUT_UNDEFINED;
	return 1;
}

/*
 * Multisampling
 */

uint32
getMaxSamples(void)
{
	if(vkGlobals.physDevice == VK_NULL_HANDLE)
		return 1;
	VkPhysicalDeviceLimits *l = &vkGlobals.props.limits;
	VkSampleCountFlags counts = l->framebufferColorSampleCounts &
		l->framebufferDepthSampleCounts & l->framebufferStencilSampleCounts;
	uint32 n = 1;
	while(n < 64 && counts & (n<<1))
		n <<= 1;
	return n;
}

static void
destroyMsaa(void)
{
	if(vkGlobals.msaaColorView)
		vkDestroyImageView(vkGlobals.device, vkGlobals.msaaColorView, nil);
	if(vkGlobals.msaaColor)
		vmaDestroyImage(vkGlobals.allocator, vkGlobals.msaaColor, vkGlobals.msaaColorAlloc);
	if(vkGlobals.msaaDepthView)
		vkDestroyImageView(vkGlobals.device, vkGlobals.msaaDepthView, nil);
	if(vkGlobals.msaaDepthReadView)
		vkDestroyImageView(vkGlobals.device, vkGlobals.msaaDepthReadView, nil);
	if(vkGlobals.msaaDepth)
		vmaDestroyImage(vkGlobals.allocator, vkGlobals.msaaDepth, vkGlobals.msaaDepthAlloc);
	vkGlobals.msaaColorView = VK_NULL_HANDLE;
	vkGlobals.msaaColor = VK_NULL_HANDLE;
	vkGlobals.msaaColorAlloc = nil;
	vkGlobals.msaaDepthView = VK_NULL_HANDLE;
	vkGlobals.msaaDepthReadView = VK_NULL_HANDLE;
	vkGlobals.msaaDepth = VK_NULL_HANDLE;
	vkGlobals.msaaDepthAlloc = nil;
	vkGlobals.msaaSamples = 1;
}

static bool32
createMsaaImage(VkFormat format, VkImageUsageFlags usage, VkImageAspectFlags aspect,
	VkImage *image, VmaAllocation *alloc, VkImageView *view)
{
	VkImageCreateInfo ici = { VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
	ici.imageType = VK_IMAGE_TYPE_2D;
	ici.format = format;
	ici.extent.width = vkGlobals.extent.width;
	ici.extent.height = vkGlobals.extent.height;
	ici.extent.depth = 1;
	ici.mipLevels = 1;
	ici.arrayLayers = 1;
	ici.samples = (VkSampleCountFlagBits)vkGlobals.msaaSamples;
	ici.tiling = VK_IMAGE_TILING_OPTIMAL;
	ici.usage = usage;
	VmaAllocationCreateInfo aci = {};
	aci.usage = VMA_MEMORY_USAGE_AUTO;
	aci.flags = VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT;
	if(!VKCHECK(vmaCreateImage(vkGlobals.allocator, &ici, &aci, image, alloc, nil)))
		return 0;
	VkImageViewCreateInfo vci = { VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
	vci.image = *image;
	vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
	vci.format = format;
	vci.subresourceRange.aspectMask = aspect;
	vci.subresourceRange.levelCount = 1;
	vci.subresourceRange.layerCount = 1;
	return VKCHECK(vkCreateImageView(vkGlobals.device, &vci, nil, view));
}

// (re)makes the attachments for the requested level and the swapchain size, outside a frame
static void
updateMsaa(void)
{
	ZoneScopedN("vk updateMsaa");
	uint32 n = vkGlobals.numSamples;
	uint32 max = getMaxSamples();
	if(n > max)
		n = max;
	// only powers of two
	uint32 samples = 1;
	while(samples*2 <= n)
		samples *= 2;
	if(samples == vkGlobals.msaaSamples &&
	   (samples == 1 || vkGlobals.msaaExtent.width == vkGlobals.extent.width &&
	                    vkGlobals.msaaExtent.height == vkGlobals.extent.height))
		return;

	deviceWaitIdle();
	destroyMsaa();
	if(samples == 1)
		return;
	vkGlobals.msaaSamples = samples;
	vkGlobals.msaaExtent = vkGlobals.extent;
	// the passes over it, the ray traced shadows and the ssao, sample the depth
	bool32 readDepth = (vkGlobals.props.limits.sampledImageDepthSampleCounts & samples) != 0;
	if(!createMsaaImage(vkGlobals.colorFormat, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
	                    VK_IMAGE_ASPECT_COLOR_BIT, &vkGlobals.msaaColor, &vkGlobals.msaaColorAlloc,
	                    &vkGlobals.msaaColorView) ||
	   !createMsaaImage(vkGlobals.depthFormat, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
	                    VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
	                    (readDepth ? VK_IMAGE_USAGE_SAMPLED_BIT : 0),
	                    VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, &vkGlobals.msaaDepth,
	                    &vkGlobals.msaaDepthAlloc, &vkGlobals.msaaDepthView)){
		destroyMsaa();
		return;
	}
	if(readDepth){
		VkImageViewCreateInfo vci = { VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
		vci.image = vkGlobals.msaaDepth;
		vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
		vci.format = vkGlobals.depthFormat;
		vci.subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
		vci.subresourceRange.levelCount = 1;
		vci.subresourceRange.layerCount = 1;
		if(vkCreateImageView(vkGlobals.device, &vci, nil, &vkGlobals.msaaDepthReadView) != VK_SUCCESS)
			vkGlobals.msaaDepthReadView = VK_NULL_HANDLE;
	}
	// they stay in their attachment layouts
	VkCommandBuffer cmd = beginOneTimeCmd();
	transitionImage(cmd, vkGlobals.msaaColor, VK_IMAGE_ASPECT_COLOR_BIT,
		VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
	transitionImage(cmd, vkGlobals.msaaDepth, VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT,
		VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
	endOneTimeCmd(cmd);
}

// the surface knows before SDL does that the window went away
static void
getSurfaceSize(int *w, int *h)
{
	ZoneScopedN("vk getSurfaceSize");
#ifdef __ANDROID__
	if(SDL_GetWindowFlags(vkGlobals.window) & SDL_WINDOW_MINIMIZED)
		surfaceLost = true;
#endif
	VkSurfaceCapabilitiesKHR caps;
	VkResult res = VK_ERROR_SURFACE_LOST_KHR;
	if(!surfaceLost)
		res = vkGetPhysicalDeviceSurfaceCapabilitiesKHR(vkGlobals.physDevice, vkGlobals.surface, &caps);
	if(res == VK_ERROR_SURFACE_LOST_KHR){
		surfaceLost = true;
		*w = *h = 0;
		return;
	}
	if(res == VK_SUCCESS && caps.currentExtent.width != 0xFFFFFFFF){
		*w = caps.currentExtent.width;
		*h = caps.currentExtent.height;
#ifdef __ANDROID__
		// it stays what the last swapchain asked for
		int ww, wh;
		SDL_GetWindowSizeInPixels(vkGlobals.window, &ww, &wh);
		scaleToSurface(&ww, &wh);
		if(*w > 0 && *h > 0 && ww > 0 && wh > 0 && (ww != askedWidth || wh != askedHeight)){
			*w = ww;
			*h = wh;
		}
#endif
		return;
	}
	SDL_GetWindowSizeInPixels(vkGlobals.window, w, h);
}

static bool32
windowHasPixels(void)
{
	int w, h;
	getSurfaceSize(&w, &h);
	return w > 0 && h > 0;
}

static void
setMinimized(bool32 minimized)
{
	if(minimized == vkGlobals.minimized)
		return;
	if(minimized){
		if(vkGlobals.standinImage == VK_NULL_HANDLE && !createStandin())
			return;
		vkGlobals.minimized = 1;
	}else{
		deviceWaitIdle();
		destroyStandin();
		vkGlobals.minimized = 0;
	}
}

// sdl has no native window for the surface until the app is back, the driver crashes without it
static bool32
hasNativeWindow(void)
{
#ifdef __ANDROID__
	if(SDL_GetWindowFlags(vkGlobals.window) & SDL_WINDOW_MINIMIZED)
		return 0;
	// it learns that the app was left only from the events, nobody takes them while the game loads
	SDL_PumpEvents();
#endif
	return !(SDL_GetWindowFlags(vkGlobals.window) & SDL_WINDOW_MINIMIZED);
}

// nothing is presented or acquired while minimized, so the old one can go
static void
recreateSurface(void)
{
	if(!hasNativeWindow())
		return;
	std::lock_guard<std::recursive_mutex> l(swapchainLock);
	deviceWaitIdle();
	if(vkGlobals.swapchain){
		destroySwapchainResources();
		vkDestroySwapchainKHR(vkGlobals.device, vkGlobals.swapchain, nil);
		vkGlobals.swapchain = VK_NULL_HANDLE;
	}
	if(vkGlobals.surface)
		vkDestroySurfaceKHR(vkGlobals.instance, vkGlobals.surface, nil);
	vkGlobals.surface = VK_NULL_HANDLE;
	if(SDL_Vulkan_CreateSurface(vkGlobals.window, vkGlobals.instance, nil, &vkGlobals.surface))
		surfaceLost = false;
}

#ifdef __ANDROID__
// started behind the lock screen or left while starting: there's no surface until the app is back.
// the driver has no error of its own for that, in the foreground it's a failure after a few seconds.
// returns 0 if the app is closed instead
static bool32
waitForSurface(int *tries)
{
	do{
		SDL_Delay(50);
		SDL_PumpEvents();
		if(SDL_HasEvent(SDL_EVENT_QUIT))
			return 0;
	}while(SDL_GetWindowFlags(vkGlobals.window) & SDL_WINDOW_MINIMIZED);
	return ++*tries < 60;
}
#endif

static bool32
createFirstSurface(void)
{
#ifdef __ANDROID__
	int tries = 0;
	while(!hasNativeWindow() ||
	      !SDL_Vulkan_CreateSurface(vkGlobals.window, vkGlobals.instance, nil, &vkGlobals.surface))
		if(!waitForSurface(&tries))
			return 0;
	return 1;
#else
	return SDL_Vulkan_CreateSurface(vkGlobals.window, vkGlobals.instance, nil, &vkGlobals.surface);
#endif
}

static bool32
createFirstSwapchain(void)
{
#ifdef __ANDROID__
	int tries = 0;
	while(vkGlobals.surface == VK_NULL_HANDLE || !createSwapchain()){
		if(!waitForSurface(&tries))
			return 0;
		recreateSurface();
	}
	return 1;
#else
	return createSwapchain();
#endif
}

// returns 0 if the window has no pixels, nothing to present to then
static bool32
recreateSwapchain(void)
{
	if(!windowHasPixels())
		return 0;
	std::lock_guard<std::recursive_mutex> l(swapchainLock);
	deviceWaitIdle();
	return createSwapchain();
}

static uint32 timestampBits;	// the queue's valid timestamp bits, 0 without them
static float32 gpuFrameTime;
// the cpu's waits for the gpu and the present, of the frame being made and the last
static std::chrono::steady_clock::duration curWait, lastWait;

struct WaitTimer
{
	std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
	~WaitTimer(void) { curWait += std::chrono::steady_clock::now() - start; }
};

// the finished frame's time, its fence was waited on
static void
readFrameTime(VkFrame *f)
{
	if(!f->timed)
		return;
	f->timed = 0;
	uint64 ts[2];
	if(vkGetQueryPoolResults(vkGlobals.device, f->timestamps, 0, 2, sizeof(ts), ts, sizeof(ts[0]), VK_QUERY_RESULT_64_BIT) != VK_SUCCESS)
		return;
	uint64 mask = timestampBits >= 64 ? ~(uint64)0 : ((uint64)1 << timestampBits) - 1;
	uint64 ticks = (ts[1] - ts[0]) & mask;
	gpuFrameTime = (float32)((double)ticks * vkGlobals.props.limits.timestampPeriod / 1000000.0);
}

static void
endFrameTime(VkFrame *f, VkCommandBuffer cmd)
{
	if(!f->timestamps)
		return;
	vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, f->timestamps, 1);
	f->timed = 1;
}

float32
getGpuFrameTime(void)
{
	return gpuFrameTime;
}

float32
getWaitTime(void)
{
	return std::chrono::duration<float32, std::milli>(lastWait).count();
}

const char*
getPresentModeName(void)
{
	switch(vkGlobals.presentMode){
	case VK_PRESENT_MODE_IMMEDIATE_KHR: return "immediate";
	case VK_PRESENT_MODE_MAILBOX_KHR: return "mailbox";
	case VK_PRESENT_MODE_FIFO_KHR: return "fifo";
	case VK_PRESENT_MODE_FIFO_RELAXED_KHR: return "fifo relaxed";
	default: return "other";
	}
}

// frames between vma's budget fetches
static const uint32 budgetFrames = 64;

// optimisation: without the local read the frame is drawn into an image of its own, the gamma curve puts it into the
// swapchain's. that's no copy and one pass less, a lot on tiled gpus
static bool32 gammaIndirect;
static VkImage gammaImage;
static VkImageView gammaView;
static VkImageLayout gammaImageLayout;
static bool32 wantsGammaImage(void);

void
beginFrame(void)
{
	if(vkGlobals.frameStarted)
		return;
	ZoneScopedN("vk beginFrame");
	TracyPlot("im2d draws", (int64_t)im2dDrawCount.load());
	im2dDrawCount = 0;

	VkFrame *f = &vkGlobals.frames[vkGlobals.frame];
	// the present thread usually got the image already
	bool32 acquired;
	{
		ZoneScopedN("vk acquire wait");
		WaitTimer t;
		acquired = takeAcquired();
	}
	bool32 stale;
	VkResult presentRes;
	{
		std::lock_guard<std::mutex> l(presentLock);
		stale = presentStale;
		presentRes = presentResult;
		presentResult = VK_SUCCESS;
	}
	if(presentRes != VK_SUCCESS)
		checkResult(presentRes, "vkQueuePresentKHR");

	if(surfaceLost && vkGlobals.minimized)
		recreateSurface();
	int w, h;
	getSurfaceSize(&w, &h);
	if(w == 0 || h == 0 || vkGlobals.minimized || stale ||
	   (uint32)w != vkGlobals.extent.width || (uint32)h != vkGlobals.extent.height){
		waitPresent();
		if(acquired){
			// the image goes with the old swapchain, its semaphore still has to be waited on
			VkSemaphoreSubmitInfo wait = { VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO };
			wait.semaphore = f->acquireSem;
			wait.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
			VkSubmitInfo2 si = { VK_STRUCTURE_TYPE_SUBMIT_INFO_2 };
			si.waitSemaphoreInfoCount = 1;
			si.pWaitSemaphoreInfos = &wait;
			VKCHECK(queueSubmit(&si, VK_NULL_HANDLE));
			deviceWaitIdle();
			acquired = 0;
		}
		presentStale = 0;
		if(w == 0 || h == 0)
			setMinimized(1);
		else{
			if(vkGlobals.minimized)
				setMinimized(0);
			// gone again since the size was asked for
			if(!recreateSwapchain() && surfaceLost)
				setMinimized(1);
		}
	}
	updateMsaa();

	{
		ZoneScopedN("vk fence wait");
		WaitTimer t;
		vkWaitForFences(vkGlobals.device, 1, &f->fence, VK_TRUE, UINT64_MAX);
	}
	{
		ZoneScopedN("vk retire");
		retireStaging(f->stagingEnd);
		readFrameTime(f);
		// all that was deferred while the frame was in flight, new ones wait
		runDeferred(f, f->numDeferred);
	}

	if(!acquired)
		waitPresent();
	while(!acquired && !vkGlobals.minimized){
		VkResult res = vkAcquireNextImageKHR(vkGlobals.device, vkGlobals.swapchain, UINT64_MAX,
			f->acquireSem, VK_NULL_HANDLE, &vkGlobals.imageIndex);
		if(res == VK_SUCCESS || res == VK_SUBOPTIMAL_KHR)
			break;
		if(isStaleResult(res)){
			if(!recreateSwapchain()){
				setMinimized(1);
				// no stand-in either, skip the frame
				if(!vkGlobals.minimized)
					return;
			}
			continue;
		}
		checkResult(res, "vkAcquireNextImageKHR");
		return;
	}

	{
		ZoneScopedN("vk reset cmd");
		vkResetFences(vkGlobals.device, 1, &f->fence);
		vkResetCommandPool(vkGlobals.device, f->pool, 0);
		vkResetCommandPool(vkGlobals.device, f->uploadPool, 0);
	}
	streamBeginCmd(f->cmd);
	if(f->timestamps){
		vkCmdResetQueryPool(f->cmd, f->timestamps, 0, 2);
		vkCmdWriteTimestamp2(f->cmd, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, f->timestamps, 0);
	}
	vkGlobals.frameStarted = 1;
	// vma fetches the budget again. optimisation: not every frame, it's a call into the kernel and only the console
	// shows it. vma counts its own allocations in between
	if(++vkGlobals.frameIndex % budgetFrames == 0)
		vmaSetCurrentFrameIndex(vkGlobals.allocator, vkGlobals.frameIndex);
	{
		ZoneScopedN("vk tracy collect");
		TracyVkCollect(tracyCtx, f->cmd);
	}

	gammaIndirect = wantsGammaImage();
	// contents of the last frame are not kept, as with a flip swap effect
	*getSwapchainLayout() = VK_IMAGE_LAYOUT_UNDEFINED;
	// nothing was acquired while minimized
	vkGlobals.acquireWaited = vkGlobals.minimized;
	beginFrameState();
	rtNewFrame();
}

VkImage
getSwapchainImage(void)
{
	if(gammaIndirect)
		return gammaImage;
	return vkGlobals.minimized ? vkGlobals.standinImage : vkGlobals.images[vkGlobals.imageIndex];
}

VkImageView
getSwapchainView(void)
{
	if(gammaIndirect)
		return gammaView;
	return vkGlobals.minimized ? vkGlobals.standinView : vkGlobals.imageViews[vkGlobals.imageIndex];
}

VkImageLayout*
getSwapchainLayout(void)
{
	if(gammaIndirect)
		return &gammaImageLayout;
	return vkGlobals.minimized ? &vkGlobals.standinLayout : &vkGlobals.imageLayouts[vkGlobals.imageIndex];
}

// submit what the frame has so far, wait for it and go on recording in the same frame
void
submitAndWait(void)
{
	if(!vkGlobals.frameStarted)
		return;
	endRendering();
	vkEndCommandBuffer(streamFinishCmd());

	VkFrame *f = &vkGlobals.frames[vkGlobals.frame];
	VkSemaphoreSubmitInfo wait = { VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO };
	wait.semaphore = f->acquireSem;
	wait.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
	VkCommandBufferSubmitInfo cbi[1 + MAX_FRAME_CMDS];
	uint32 n = recordUploads(f, &cbi[0]);
	n += streamGetCmds(&cbi[n]);
	VkSubmitInfo2 si = { VK_STRUCTURE_TYPE_SUBMIT_INFO_2 };
	si.waitSemaphoreInfoCount = vkGlobals.acquireWaited ? 0 : 1;
	si.pWaitSemaphoreInfos = &wait;
	si.commandBufferInfoCount = n;
	si.pCommandBufferInfos = cbi;
	// the last frame has to be on the queue before this
	waitPresentSubmit();
	VKCHECK(queueSubmit(&si, f->fence));
	vkGlobals.acquireWaited = 1;
	vkWaitForFences(vkGlobals.device, 1, &f->fence, VK_TRUE, UINT64_MAX);
	vkResetFences(vkGlobals.device, 1, &f->fence);
	retireStaging(f->stagingEnd);

	vkResetCommandPool(vkGlobals.device, f->pool, 0);
	vkResetCommandPool(vkGlobals.device, f->uploadPool, 0);
	streamBeginCmd(f->cmd);
	// nothing is bound in the new recording
	invalidateCmdState();
}

/*
 * Gamma
 */

// the finished frame is copied out and drawn back into the swapchain image through the curve.
// a copy is cheaper here than a camera that renders somewhere else: everything targets the swapchain directly
// and msaa resolves into it

#include "shaders/spv/gamma_vert.spv.inc"
#include "shaders/spv/gamma_frag.spv.inc"

static float32 gammaExponent = 1.0f;
static VkDescriptorSetLayout gammaSetLayout;
static VkPipelineLayout gammaLayout;
static VkDescriptorPool gammaPool;
static VkDescriptorSet gammaSet;
// made at the first use, dropped with the swapchain
static VkPipeline gammaPipeline;
static VmaAllocation gammaAlloc;
// optimisation: with local read the swapchain image is read where it's drawn. a set for each image
#include "shaders/spv/gamma_local_frag.spv.inc"
static VkDescriptorSetLayout gammaLocalSetLayout;
static VkPipelineLayout gammaLocalLayout;
static VkDescriptorPool gammaLocalPool;
static VkDescriptorSet *gammaLocalSets;
static VkPipeline gammaLocalPipeline;

void
setGamma(float32 exponent)
{
	gammaExponent = exponent;
}

static void
openGamma(void)
{
	VkDescriptorSetLayoutBinding bind = {};
	bind.binding = 0;
	bind.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
	bind.descriptorCount = 1;
	bind.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
	VkDescriptorSetLayoutCreateInfo linfo = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
	linfo.bindingCount = 1;
	linfo.pBindings = &bind;
	vkCreateDescriptorSetLayout(vkGlobals.device, &linfo, nil, &gammaSetLayout);

	VkPushConstantRange push = { VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(float32) };
	VkPipelineLayoutCreateInfo pinfo = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
	pinfo.setLayoutCount = 1;
	pinfo.pSetLayouts = &gammaSetLayout;
	pinfo.pushConstantRangeCount = 1;
	pinfo.pPushConstantRanges = &push;
	vkCreatePipelineLayout(vkGlobals.device, &pinfo, nil, &gammaLayout);

	VkDescriptorPoolSize size = { VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1 };
	VkDescriptorPoolCreateInfo dinfo = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
	dinfo.maxSets = 1;
	dinfo.poolSizeCount = 1;
	dinfo.pPoolSizes = &size;
	vkCreateDescriptorPool(vkGlobals.device, &dinfo, nil, &gammaPool);
	VkDescriptorSetAllocateInfo ainfo = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
	ainfo.descriptorPool = gammaPool;
	ainfo.descriptorSetCount = 1;
	ainfo.pSetLayouts = &gammaSetLayout;
	vkAllocateDescriptorSets(vkGlobals.device, &ainfo, &gammaSet);

	if(vkGlobals.localRead){
		bind.descriptorType = VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT;
		vkCreateDescriptorSetLayout(vkGlobals.device, &linfo, nil, &gammaLocalSetLayout);
		pinfo.pSetLayouts = &gammaLocalSetLayout;
		vkCreatePipelineLayout(vkGlobals.device, &pinfo, nil, &gammaLocalLayout);
	}
}

// the device is idle
static void
destroyGammaTarget(void)
{
	if(gammaPipeline)
		vkDestroyPipeline(vkGlobals.device, gammaPipeline, nil);
	if(gammaView)
		vkDestroyImageView(vkGlobals.device, gammaView, nil);
	if(gammaImage)
		vmaDestroyImage(vkGlobals.allocator, gammaImage, gammaAlloc);
	gammaPipeline = VK_NULL_HANDLE;
	gammaView = VK_NULL_HANDLE;
	gammaImage = VK_NULL_HANDLE;
	gammaIndirect = 0;
	gammaAlloc = nil;

	if(gammaLocalPipeline)
		vkDestroyPipeline(vkGlobals.device, gammaLocalPipeline, nil);
	if(gammaLocalPool)
		vkDestroyDescriptorPool(vkGlobals.device, gammaLocalPool, nil);
	if(gammaLocalSets)
		rwFree(gammaLocalSets);
	gammaLocalPipeline = VK_NULL_HANDLE;
	gammaLocalPool = VK_NULL_HANDLE;
	gammaLocalSets = nil;
}

static void
closeGamma(void)
{
	destroyGammaTarget();
	vkDestroyDescriptorPool(vkGlobals.device, gammaPool, nil);
	vkDestroyPipelineLayout(vkGlobals.device, gammaLayout, nil);
	vkDestroyDescriptorSetLayout(vkGlobals.device, gammaSetLayout, nil);
	if(gammaLocalLayout)
		vkDestroyPipelineLayout(vkGlobals.device, gammaLocalLayout, nil);
	if(gammaLocalSetLayout)
		vkDestroyDescriptorSetLayout(vkGlobals.device, gammaLocalSetLayout, nil);
	gammaPool = VK_NULL_HANDLE;
	gammaSet = VK_NULL_HANDLE;
	gammaLayout = VK_NULL_HANDLE;
	gammaSetLayout = VK_NULL_HANDLE;
	gammaLocalLayout = VK_NULL_HANDLE;
	gammaLocalSetLayout = VK_NULL_HANDLE;
}

// the curve over the swapchain image's format
static bool32
makeGammaPipeline(VkPipelineLayout layout, const uint32 *frag, size_t fragSize, VkPipeline *pipeline)
{
	VkShaderModule vs, fs;
	VkShaderModuleCreateInfo mci = { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
	mci.codeSize = sizeof(gamma_vert_spv);
	mci.pCode = gamma_vert_spv;
	vkCreateShaderModule(vkGlobals.device, &mci, nil, &vs);
	mci.codeSize = fragSize;
	mci.pCode = frag;
	vkCreateShaderModule(vkGlobals.device, &mci, nil, &fs);
	VkPipelineShaderStageCreateInfo stages[2] = {};
	stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
	stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
	stages[0].module = vs;
	stages[0].pName = "main";
	stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
	stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
	stages[1].module = fs;
	stages[1].pName = "main";
	VkPipelineVertexInputStateCreateInfo vi = { VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO };
	VkPipelineInputAssemblyStateCreateInfo ia = { VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO };
	ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
	VkPipelineViewportStateCreateInfo vp = { VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO };
	vp.viewportCount = 1;
	vp.scissorCount = 1;
	VkPipelineRasterizationStateCreateInfo rs = { VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO };
	rs.polygonMode = VK_POLYGON_MODE_FILL;
	rs.cullMode = VK_CULL_MODE_NONE;
	rs.lineWidth = 1.0f;
	VkPipelineMultisampleStateCreateInfo ms = { VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO };
	ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
	VkPipelineColorBlendAttachmentState att = {};
	att.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
		VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
	VkPipelineColorBlendStateCreateInfo cb = { VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO };
	cb.attachmentCount = 1;
	cb.pAttachments = &att;
	VkDynamicState dyn[2] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
	VkPipelineDynamicStateCreateInfo ds = { VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO };
	ds.dynamicStateCount = 2;
	ds.pDynamicStates = dyn;
	VkPipelineRenderingCreateInfo ri = { VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO };
	ri.colorAttachmentCount = 1;
	ri.pColorAttachmentFormats = &vkGlobals.colorFormat;
	VkGraphicsPipelineCreateInfo gpi = { VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO };
	gpi.pNext = &ri;
	gpi.stageCount = 2;
	gpi.pStages = stages;
	gpi.pVertexInputState = &vi;
	gpi.pInputAssemblyState = &ia;
	gpi.pViewportState = &vp;
	gpi.pRasterizationState = &rs;
	gpi.pMultisampleState = &ms;
	gpi.pColorBlendState = &cb;
	gpi.pDynamicState = &ds;
	gpi.layout = layout;
	VkResult res = vkCreateGraphicsPipelines(vkGlobals.device, VK_NULL_HANDLE, 1, &gpi, nil, pipeline);
	vkDestroyShaderModule(vkGlobals.device, vs, nil);
	vkDestroyShaderModule(vkGlobals.device, fs, nil);
	if(!VKCHECK(res)){
		*pipeline = VK_NULL_HANDLE;
		return 0;
	}
	return 1;
}

// the swapchain images' sets and the local read pipeline
static bool32
createGammaLocal(void)
{
	VkDescriptorPoolSize size = { VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT, vkGlobals.numImages };
	VkDescriptorPoolCreateInfo dinfo = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
	dinfo.maxSets = vkGlobals.numImages;
	dinfo.poolSizeCount = 1;
	dinfo.pPoolSizes = &size;
	if(!VKCHECK(vkCreateDescriptorPool(vkGlobals.device, &dinfo, nil, &gammaLocalPool)))
		return 0;
	gammaLocalSets = rwNewT(VkDescriptorSet, vkGlobals.numImages, MEMDUR_EVENT | ID_DRIVER);
	for(uint32 i = 0; i < vkGlobals.numImages; i++){
		VkDescriptorSetAllocateInfo ainfo = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
		ainfo.descriptorPool = gammaLocalPool;
		ainfo.descriptorSetCount = 1;
		ainfo.pSetLayouts = &gammaLocalSetLayout;
		vkAllocateDescriptorSets(vkGlobals.device, &ainfo, &gammaLocalSets[i]);
		VkDescriptorImageInfo img = {};
		img.imageView = vkGlobals.imageViews[i];
		img.imageLayout = VK_IMAGE_LAYOUT_RENDERING_LOCAL_READ_KHR;
		VkWriteDescriptorSet w = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
		w.dstSet = gammaLocalSets[i];
		w.descriptorCount = 1;
		w.descriptorType = VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT;
		w.pImageInfo = &img;
		vkUpdateDescriptorSets(vkGlobals.device, 1, &w, 0, nil);
	}
	if(!makeGammaPipeline(gammaLocalLayout, gamma_local_frag_spv, sizeof(gamma_local_frag_spv), &gammaLocalPipeline)){
		destroyGammaTarget();
		return 0;
	}
	return 1;
}

// drawn to in place of the swapchain image
static bool32
createGammaTarget(void)
{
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
	ici.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
		VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
	VmaAllocationCreateInfo aci = {};
	aci.usage = VMA_MEMORY_USAGE_AUTO;
	aci.flags = VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT;
	if(!VKCHECK(vmaCreateImage(vkGlobals.allocator, &ici, &aci, &gammaImage, &gammaAlloc, nil)))
		return 0;
	gammaImageLayout = VK_IMAGE_LAYOUT_UNDEFINED;
	VkImageViewCreateInfo vci = { VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
	vci.image = gammaImage;
	vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
	vci.format = vkGlobals.colorFormat;
	vci.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
	vci.subresourceRange.levelCount = 1;
	vci.subresourceRange.layerCount = 1;
	if(!VKCHECK(vkCreateImageView(vkGlobals.device, &vci, nil, &gammaView))){
		destroyGammaTarget();
		return 0;
	}
	// the set isn't in use, the last frame that read it was before the idle swapchain change
	VkDescriptorImageInfo img = {};
	img.sampler = getSampler(Texture::NEAREST, Texture::CLAMP, Texture::CLAMP, 1, 0);
	img.imageView = gammaView;
	img.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	VkWriteDescriptorSet w = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
	w.dstSet = gammaSet;
	w.descriptorCount = 1;
	w.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
	w.pImageInfo = &img;
	vkUpdateDescriptorSets(vkGlobals.device, 1, &w, 0, nil);

	if(!makeGammaPipeline(gammaLayout, gamma_frag_spv, sizeof(gamma_frag_spv), &gammaPipeline)){
		destroyGammaTarget();
		return 0;
	}
	return 1;
}

// for the frame that begins
static bool32
wantsGammaImage(void)
{
	// optimisation: the curve is the identity
	if(vkGlobals.minimized || vkGlobals.swapchainLocalRead || gammaExponent == 1.0f)
		return 0;
	return gammaImage != VK_NULL_HANDLE || createGammaTarget();
}

/*
 * Overlay
 */

static void (*overlayCallback)(VkCommandBuffer cmd);
static void (*overlayPrepareCallback)(VkCommandBuffer cmd);

void
getOverlayInfo(OverlayInfo *info)
{
	info->apiVersion = vkGlobals.apiVersion;
	info->instance = vkGlobals.instance;
	info->physDevice = vkGlobals.physDevice;
	info->device = vkGlobals.device;
	info->queueFamily = vkGlobals.queueFamily;
	info->queue = vkGlobals.queue;
	info->colorFormat = vkGlobals.colorFormat;
	info->numImages = vkGlobals.numImages;
	info->numFrames = vkGlobals.numFrames;
	info->width = vkGlobals.extent.width;
	info->height = vkGlobals.extent.height;
}

void
setOverlayCallback(void (*cb)(VkCommandBuffer cmd))
{
	overlayCallback = cb;
}

void
setOverlayPrepareCallback(void (*cb)(VkCommandBuffer cmd))
{
	overlayPrepareCallback = cb;
}

void
getDeviceInfo(DeviceInfo *info)
{
	VkPhysicalDeviceDriverProperties driver = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES };
	VkPhysicalDeviceProperties2 props = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2 };
	props.pNext = &driver;
	vkGetPhysicalDeviceProperties2(vkGlobals.physDevice, &props);
	info->name = vkGlobals.props.deviceName;
	info->vendorId = vkGlobals.props.vendorID;
	info->deviceId = vkGlobals.props.deviceID;
	// the phones' drivers are known by their version, the others' info has it
	uint32 v = vkGlobals.props.driverVersion;
	if(vkGlobals.batchDirect)
		snprintf(info->driver, sizeof(info->driver), "%s %u.%u.%u (%s)", driver.driverName,
			VK_VERSION_MAJOR(v), VK_VERSION_MINOR(v), VK_VERSION_PATCH(v), driver.driverInfo);
	else
		snprintf(info->driver, sizeof(info->driver), "%s %s", driver.driverName, driver.driverInfo);
	info->apiVersion = vkGlobals.props.apiVersion;
	info->memory = 0;
	VkPhysicalDeviceMemoryProperties mem;
	vkGetPhysicalDeviceMemoryProperties(vkGlobals.physDevice, &mem);
	for(uint32 i = 0; i < mem.memoryHeapCount; i++)
		if(mem.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
			info->memory += mem.memoryHeaps[i].size;
}

void
lockQueue(void)
{
	queueLock.lock();
}

void
unlockQueue(void)
{
	queueLock.unlock();
}

void
getVideoMemory(uint64 *used, uint64 *budget)
{
	*used = 0;
	*budget = 0;
	if(vkGlobals.allocator == VK_NULL_HANDLE)
		return;
	const VkPhysicalDeviceMemoryProperties *props;
	vmaGetMemoryProperties(vkGlobals.allocator, &props);
	VmaBudget budgets[VK_MAX_MEMORY_HEAPS];
	vmaGetHeapBudgets(vkGlobals.allocator, budgets);
	for(uint32 i = 0; i < props->memoryHeapCount; i++)
		if(props->memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT){
			*used += budgets[i].usage;
			*budget += budgets[i].budget;
		}
}

// the last pass of the frame: the gamma curve and the overlay over it, not curved
static void
drawLast(VkCommandBuffer cmd)
{
	ZoneScopedN("vk last pass");
	uint32 i = vkGlobals.imageIndex;
	VkImage image = vkGlobals.images[i];
	VkImageLayout *layout = &vkGlobals.imageLayouts[i];
	bool32 indirect = 0, local = 0;
	if(gammaIndirect){
		gammaIndirect = 0;
		*layout = VK_IMAGE_LAYOUT_UNDEFINED;
		// nothing was drawn this frame otherwise
		indirect = gammaImageLayout != VK_IMAGE_LAYOUT_UNDEFINED;
		if(indirect)
			transitionImage(cmd, gammaImage, VK_IMAGE_ASPECT_COLOR_BIT, gammaImageLayout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
		gammaImageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	}else if(vkGlobals.swapchainLocalRead && gammaExponent != 1.0f && *layout != VK_IMAGE_LAYOUT_UNDEFINED)
		local = gammaLocalPipeline != VK_NULL_HANDLE || createGammaLocal();
	if(overlayCallback && overlayPrepareCallback)
		overlayPrepareCallback(cmd);
	if(!indirect && !local && overlayCallback == nil)
		return;

	VkRenderingAttachmentInfo color = { VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
	color.imageView = vkGlobals.imageViews[i];
	color.imageLayout = local ? VK_IMAGE_LAYOUT_RENDERING_LOCAL_READ_KHR : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
	color.loadOp = indirect ? VK_ATTACHMENT_LOAD_OP_DONT_CARE :
		*layout == VK_IMAGE_LAYOUT_UNDEFINED ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
	color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
	transitionImage(cmd, image, VK_IMAGE_ASPECT_COLOR_BIT, *layout, color.imageLayout);
	*layout = color.imageLayout;
	VkRenderingInfo info = { VK_STRUCTURE_TYPE_RENDERING_INFO };
	info.renderArea.extent = vkGlobals.extent;
	info.layerCount = 1;
	info.colorAttachmentCount = 1;
	info.pColorAttachments = &color;
	vkCmdBeginRendering(cmd, &info);
	if(indirect || local){
		VkViewport vp = { 0.0f, 0.0f, (float)vkGlobals.extent.width, (float)vkGlobals.extent.height, 0.0f, 1.0f };
		VkRect2D scissor = { { 0, 0 }, vkGlobals.extent };
		VkPipelineLayout pipeLayout = local ? gammaLocalLayout : gammaLayout;
		vkCmdSetViewport(cmd, 0, 1, &vp);
		vkCmdSetScissor(cmd, 0, 1, &scissor);
		vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, local ? gammaLocalPipeline : gammaPipeline);
		vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeLayout, 0, 1,
			local ? &gammaLocalSets[i] : &gammaSet, 0, nil);
		vkCmdPushConstants(cmd, pipeLayout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(float32), &gammaExponent);
		vkCmdDraw(cmd, 3, 1, 0, 0);
	}
	if(overlayCallback)
		overlayCallback(cmd);
	vkCmdEndRendering(cmd);
}

/*
 * Reflex
 */

// VK_NV_low_latency2: the sleep before a frame's input keeps the gpu's queue short, the markers tell the driver
// where the frame's time goes. a frame's markers and its present share its id

static VkSemaphore latencySem;	// timeline, the sleep signals it when the frame should start
static uint64 latencySemValue;
static int32 latencyMode;
static uint32 latencyInterval;
static uint64 latencyPresentId;	// of the last present, they only grow
static const uint64 latencySleepTimeout = 200*1000*1000;	// ns

static bool32
createLatencySem(void)
{
	VkSemaphoreTypeCreateInfo tci = { VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO };
	tci.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
	tci.initialValue = 0;
	VkSemaphoreCreateInfo sci = { VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO };
	sci.pNext = &tci;
	latencySemValue = 0;
	latencyFrameId = 0;
	latencyPresentId = 0;
	return vkCreateSemaphore(vkGlobals.device, &sci, nil, &latencySem) == VK_SUCCESS;
}

static void
destroyLatencySem(void)
{
	if(latencySem)
		vkDestroySemaphore(vkGlobals.device, latencySem, nil);
	latencySem = VK_NULL_HANDLE;
}

static void
applyLatencySleepMode(void)
{
	std::lock_guard<std::recursive_mutex> l(swapchainLock);
	if(!vkGlobals.lowLatency || vkGlobals.swapchain == VK_NULL_HANDLE)
		return;
	VkLatencySleepModeInfoNV mi = { VK_STRUCTURE_TYPE_LATENCY_SLEEP_MODE_INFO_NV };
	mi.lowLatencyMode = latencyMode != REFLEX_OFF;
	mi.lowLatencyBoost = latencyMode == REFLEX_BOOST;
	mi.minimumIntervalUs = latencyMode != REFLEX_OFF ? latencyInterval : 0;
	VKCHECK(vkSetLatencySleepModeNV(vkGlobals.device, vkGlobals.swapchain, &mi));
}

bool32
reflexSupported(void)
{
	return vkGlobals.lowLatency;
}

void
setReflexMode(int32 mode, uint32 intervalUs)
{
	if(mode < REFLEX_OFF || mode > REFLEX_BOOST)
		mode = REFLEX_OFF;
	if(mode == REFLEX_OFF)
		intervalUs = 0;
	if(mode == latencyMode && intervalUs == latencyInterval)
		return;
	latencyMode = mode;
	latencyInterval = intervalUs;
	applyLatencySleepMode();
}

bool32
reflexSleep(void)
{
	if(!vkGlobals.lowLatency || latencyMode == REFLEX_OFF || latencySem == VK_NULL_HANDLE ||
	   vkGlobals.swapchain == VK_NULL_HANDLE || vkGlobals.minimized)
		return 0;
	ZoneScopedN("vk reflex sleep");
	VkLatencySleepInfoNV si = { VK_STRUCTURE_TYPE_LATENCY_SLEEP_INFO_NV };
	si.signalSemaphore = latencySem;
	si.value = latencySemValue+1;
	{
		std::lock_guard<std::recursive_mutex> l(swapchainLock);
		if(vkGlobals.swapchain == VK_NULL_HANDLE || vkLatencySleepNV(vkGlobals.device, vkGlobals.swapchain, &si) != VK_SUCCESS)
			return 0;
	}
	latencySemValue = si.value;
	VkSemaphoreWaitInfo wi = { VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO };
	wi.semaphoreCount = 1;
	wi.pSemaphores = &latencySem;
	wi.pValues = &latencySemValue;
	// a signal that never comes doesn't hang the game
	vkWaitSemaphores(vkGlobals.device, &wi, latencySleepTimeout);
	return 1;
}

void
reflexMarker(int32 marker)
{
	static const VkLatencyMarkerNV markers[] = {
		VK_LATENCY_MARKER_SIMULATION_START_NV,
		VK_LATENCY_MARKER_SIMULATION_END_NV,
		VK_LATENCY_MARKER_RENDERSUBMIT_START_NV,
		VK_LATENCY_MARKER_INPUT_SAMPLE_NV
	};
	if(!vkGlobals.lowLatency || marker < 0 || marker >= (int32)nelem(markers))
		return;
	if(marker == REFLEX_SIMULATION_START)
		latencyFrameId++;
	std::lock_guard<std::recursive_mutex> l(swapchainLock);
	setLatencyMarker(markers[marker], latencyFrameId);
}

// the id of the frame being shown. a show without a new frame (loading screens) gets one of its own
static uint64
takeLatencyPresentId(void)
{
	if(!vkGlobals.lowLatency)
		return 0;
	// the game may be in its next frame by now
	uint64 id = latencyDrawId;
	if(id <= latencyPresentId){
		if(latencyFrameId <= latencyPresentId)
			latencyFrameId = latencyPresentId+1;
		id = latencyFrameId;
	}
	latencyPresentId = id;
	return id;
}

static void
showRaster(Raster *raster, uint32 flags)
{
	ZoneScopedN("vk showRaster");
	waitDrawn();
	bool32 vsync = !!(flags & Raster::FLIPWAITVSYNCH);

	beginFrame();
	if(!vkGlobals.frameStarted)
		return;
	endRendering();
	resolveColor();
	// everything queued goes in before the frame ends. optimisation: the present thread waits for it, the next frame doesn't
	VkCommandBuffer cmd = vkGlobals.minimized ? VK_NULL_HANDLE : streamTailCmd();
	const bool32 tail = cmd != VK_NULL_HANDLE;
	if(!tail){
		recordCmd();
#ifdef TRACY_ENABLE
		streamCloseZones();
#endif
		cmd = streamFinishCmd();
	}
	if(!vkGlobals.minimized)
		drawLast(cmd);

	VkFrame *f = &vkGlobals.frames[vkGlobals.frame];
	if(vkGlobals.minimized){
		// finish the frame so its resources retire, but don't present
		endFrameTime(f, cmd);
		vkEndCommandBuffer(cmd);
		VkCommandBufferSubmitInfo cbi[1 + MAX_FRAME_CMDS];
		uint32 n = recordUploads(f, &cbi[0]);
		n += streamGetCmds(&cbi[n]);
		VkSubmitInfo2 si = { VK_STRUCTURE_TYPE_SUBMIT_INFO_2 };
		si.commandBufferInfoCount = n;
		si.pCommandBufferInfos = cbi;
		VKCHECK(queueSubmit(&si, f->fence));
		vkGlobals.cmd = VK_NULL_HANDLE;
		vkGlobals.frameStarted = 0;
		vkGlobals.frame = (vkGlobals.frame+1) % vkGlobals.numFrames;
		// swapchain is made again when the window comes back
		vkGlobals.vsync = vsync;
		// no vblank to pace us, don't burn a core
		if(vsync)
			SDL_Delay(16);
		return;
	}
	transitionImage(cmd, vkGlobals.images[vkGlobals.imageIndex], VK_IMAGE_ASPECT_COLOR_BIT,
		vkGlobals.imageLayouts[vkGlobals.imageIndex], VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);
	vkGlobals.imageLayouts[vkGlobals.imageIndex] = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
	uint64 recorded = 0;
	{
		ZoneScopedN("vk end cmd");
		endFrameTime(f, cmd);
		if(tail)
			recorded = streamEndTail();
		else
			vkEndCommandBuffer(cmd);
	}

	// one job at a time, the last present is normally done by now
	{
		ZoneScopedN("vk present wait");
		WaitTimer t;
		waitPresent();
	}
	lastWait = curWait;
	curWait = {};
	int next = (vkGlobals.frame+1) % vkGlobals.numFrames;
	PresentJob *j = &presentJob;
	j->numCmds = recordUploads(f, &j->cbi[0]);
	j->numCmds += streamGetCmds(&j->cbi[j->numCmds]);
	j->waitSem = vkGlobals.acquireWaited ? VK_NULL_HANDLE : f->acquireSem;
	j->renderSem = vkGlobals.renderSems[vkGlobals.imageIndex];
	j->fence = f->fence;
	j->imageIndex = vkGlobals.imageIndex;
	// a new present mode needs a new swapchain, nothing to acquire from the old one
	j->acquire = vsync == vkGlobals.vsync;
	j->nextFence = vkGlobals.frames[next].fence;
	j->nextSem = vkGlobals.frames[next].acquireSem;
	j->presentId = takeLatencyPresentId();
	j->recorded = recorded;
	{
		std::lock_guard<std::mutex> l(presentLock);
		presentBusy = 1;
		presentSubmitted = 0;
		presentAcquired = 0;
		if(!j->acquire)
			presentStale = 1;
	}
	presentCond.notify_all();
	vkGlobals.vsync = vsync;

	vkGlobals.cmd = VK_NULL_HANDLE;
	vkGlobals.frameStarted = 0;
	vkGlobals.frame = next;
}

/*
 * Window
 */

static void
addVideoMode(const SDL_DisplayMode *mode)
{
	int i;

	// deviation: only the 32 bit modes, one per resolution whatever the format
#ifndef __ANDROID__
	// sdl says rgb565 there whatever the display is
	if(SDL_BITSPERPIXEL(mode->format) <= 16)
		return;
#endif

	for(i = 1; i < vkGlobals.numModes; i++){
		if(vkGlobals.modes[i].mode.w == mode->w &&
		   vkGlobals.modes[i].mode.h == mode->h){
			// had this mode already, remember highest refresh rate
			if(mode->refresh_rate > vkGlobals.modes[i].mode.refresh_rate)
				vkGlobals.modes[i].mode.refresh_rate = mode->refresh_rate;
			return;
		}
	}

	// none found, add
	vkGlobals.modes[vkGlobals.numModes].mode = *mode;
	vkGlobals.modes[vkGlobals.numModes].flags = VIDEOMODEEXCLUSIVE;
	vkGlobals.numModes++;
}

static void
makeVideoModeList(SDL_DisplayID displayIndex, SDL_DisplayID *displays)
{
	int i, num, depth;
	const SDL_DisplayMode *currentMode;
	SDL_DisplayMode **modes;

	currentMode = SDL_GetCurrentDisplayMode(displays[displayIndex]);
	modes = SDL_GetFullscreenDisplayModes(displays[displayIndex], &num);

	rwFree(vkGlobals.modes);
	// +1 more: the desktop's mode again as a fullscreen one when sdl lists none
	vkGlobals.modes = rwNewT(DisplayMode, num+(currentMode != nil ? 2 : 0), ID_DRIVER | MEMDUR_EVENT);
	vkGlobals.numModes = 0;

	if(currentMode){
		vkGlobals.modes[0].mode = *currentMode;
		vkGlobals.modes[0].flags = 0;
		vkGlobals.numModes = 1;
	}

	for(i = 0; i < num; i++)
		addVideoMode(modes[i]);
	// sdl can list no fullscreen modes (wine's display driver still starting, the modes being refreshed):
	// the desktop's mode is one, without it the game has no fullscreen mode at all and doesn't start
	if(vkGlobals.numModes <= 1 && currentMode)
		addVideoMode(currentMode);

	for(i = 0; i < vkGlobals.numModes; i++){
#ifdef __ANDROID__
		vkGlobals.modes[i].mode.format = SDL_PIXELFORMAT_RGBA32;
#endif
		depth = SDL_BITSPERPIXEL(vkGlobals.modes[i].mode.format);
		// set depth to power of two
		for(vkGlobals.modes[i].depth = 1; vkGlobals.modes[i].depth < depth; vkGlobals.modes[i].depth <<= 1);
	}

	SDL_free(modes);
}

static int
openSDL3(EngineOpenParams *openparams)
{
	vkGlobals.winWidth = openparams->width;
	vkGlobals.winHeight = openparams->height;
	vkGlobals.winTitle = openparams->windowtitle;
	vkGlobals.pWindow = openparams->window;
	vkGlobals.externalWindow = *openparams->window != nil;
	vkGlobals.numFrames = VK_MAX_FRAMES;

	if(!SDL_InitSubSystem(SDL_INIT_VIDEO)){
		RWERROR((ERR_GENERAL, SDL_GetError()));
		return 0;
	}

	vkGlobals.currentDisplay = 0;
	SDL_DisplayID *displays = SDL_GetDisplays(&vkGlobals.numDisplays);

	if(vkGlobals.currentDisplay >= vkGlobals.numDisplays){
		RWERROR((ERR_GENERAL, SDL_GetError()));
		return 0;
	}

	makeVideoModeList(vkGlobals.currentDisplay, displays);
	SDL_free(displays);

	return 1;
}

static int
closeSDL3(void)
{
	rwFree(vkGlobals.modes);
	vkGlobals.modes = nil;
	SDL_QuitSubSystem(SDL_INIT_VIDEO);
	return 1;
}

static int
startSDL3(void)
{
	SDL_Window *win;
	DisplayMode *mode;

	// the application owns the window, its size and fullscreen
	if(vkGlobals.externalWindow){
		vkGlobals.window = *vkGlobals.pWindow;
		return 1;
	}

	mode = &vkGlobals.modes[vkGlobals.currentMode];
	if(mode->flags & VIDEOMODEEXCLUSIVE){
		win = SDL_CreateWindow(vkGlobals.winTitle, mode->mode.w, mode->mode.h, SDL_WINDOW_RESIZABLE | SDL_WINDOW_VULKAN);
		if(win){
			SDL_SetWindowFullscreenMode(win, &mode->mode);
			SDL_SetWindowFullscreen(win, true);
		}
	}else{
		win = SDL_CreateWindow(vkGlobals.winTitle, vkGlobals.winWidth, vkGlobals.winHeight, SDL_WINDOW_RESIZABLE | SDL_WINDOW_VULKAN);
		if(win)
			SDL_SetWindowFullscreenMode(win, nil);
	}
	if(win == nil){
		RWERROR((ERR_GENERAL, SDL_GetError()));
		return 0;
	}
	vkGlobals.window = win;
	*vkGlobals.pWindow = win;
	return 1;
}

static int
stopSDL3(void)
{
	if(!vkGlobals.externalWindow)
		SDL_DestroyWindow(vkGlobals.window);
	vkGlobals.window = nil;
	return 1;
}

/*
 * Vulkan
 */

static VkFormat
findDepthFormat(void)
{
	static VkFormat formats[] = { VK_FORMAT_D24_UNORM_S8_UINT, VK_FORMAT_D32_SFLOAT_S8_UINT };
	for(int i = 0; i < nelem(formats); i++){
		VkFormatProperties fp;
		vkGetPhysicalDeviceFormatProperties(vkGlobals.physDevice, formats[i], &fp);
		if(fp.optimalTilingFeatures & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT)
			return formats[i];
	}
	return VK_FORMAT_UNDEFINED;
}

// LIBRW_VULKAN, to test on a new driver what old ones get: 1.1 is a 1.1 device with the extensions it has,
// 1.1min one without them and without the features that aren't required
static bool32 test11, testMin;
// direct: the batched draws of QUIRK_DIRECT_DRAWS
static bool32 testDirect;

// what a gpu is better off without, whatever its driver says it has. only what was seen on one
enum {
	// an indirect draw took longer than what it saved, adreno 650. the other tile based ones weren't measured
	QUIRK_DIRECT_DRAWS = 1
};
static const struct { uint32 vendor; uint32 quirks; } gpuQuirks[] = {
	{ 0x5143, QUIRK_DIRECT_DRAWS },	// qualcomm
	{ 0x13B5, QUIRK_DIRECT_DRAWS },	// arm
	{ 0x1010, QUIRK_DIRECT_DRAWS },	// imagination
	{ 0x144D, QUIRK_DIRECT_DRAWS },	// samsung
	{ 0x19E5, QUIRK_DIRECT_DRAWS }	// huawei
};

static uint32
findQuirks(uint32 vendor)
{
	for(uint32 i = 0; i < nelem(gpuQuirks); i++)
		if(gpuQuirks[i].vendor == vendor)
			return gpuQuirks[i].quirks;
	return 0;
}

static bool32
hasExtension(const vkb::PhysicalDevice &phys, const char *name)
{
	return !testMin && phys.is_extension_present(name);
}

static bool32
enableExtension(vkb::PhysicalDevice &phys, const char *name)
{
	return !testMin && phys.enable_extension_if_present(name);
}

// of a core version, or of an extension on devices older than it
template <typename T> static bool32
enableFeatures(vkb::PhysicalDevice &phys, uint32 version, const char *ext, const T &features)
{
	return (vkGlobals.apiVersion >= version || enableExtension(phys, ext)) &&
		phys.enable_extension_features_if_present(features);
}

// what the batched draws and the ray queries need of 1.2, of the extensions on 1.1
static void
getFeatures12(const vkb::PhysicalDevice &phys, VkPhysicalDeviceVulkan12Features *f12)
{
	*f12 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES };
	VkPhysicalDeviceFeatures2 features = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 };
	if(vkGlobals.apiVersion >= VK_API_VERSION_1_2){
		features.pNext = f12;
		vkGetPhysicalDeviceFeatures2(phys.physical_device, &features);
		f12->pNext = nil;
		return;
	}
	if(!hasExtension(phys, VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME) ||
	   !hasExtension(phys, VK_EXT_DESCRIPTOR_INDEXING_EXTENSION_NAME))
		return;
	VkPhysicalDeviceBufferDeviceAddressFeatures bda = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES };
	VkPhysicalDeviceDescriptorIndexingFeatures di = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES };
	features.pNext = &bda;
	bda.pNext = &di;
	vkGetPhysicalDeviceFeatures2(phys.physical_device, &features);
	f12->bufferDeviceAddress = bda.bufferDeviceAddress;
	f12->runtimeDescriptorArray = di.runtimeDescriptorArray;
	f12->descriptorBindingPartiallyBound = di.descriptorBindingPartiallyBound;
	f12->descriptorBindingSampledImageUpdateAfterBind = di.descriptorBindingSampledImageUpdateAfterBind;
	f12->descriptorBindingUpdateUnusedWhilePending = di.descriptorBindingUpdateUnusedWhilePending;
	f12->shaderSampledImageArrayNonUniformIndexing = di.shaderSampledImageArrayNonUniformIndexing;
	f12->drawIndirectCount = hasExtension(phys, VK_KHR_DRAW_INDIRECT_COUNT_EXTENSION_NAME);
}

static bool32
enableBindless(vkb::PhysicalDevice &phys, bool32 drawIndirectCount)
{
	if(vkGlobals.apiVersion >= VK_API_VERSION_1_2){
		VkPhysicalDeviceVulkan12Features f12 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES };
		f12.bufferDeviceAddress = VK_TRUE;
		f12.runtimeDescriptorArray = VK_TRUE;
		f12.descriptorBindingPartiallyBound = VK_TRUE;
		f12.descriptorBindingSampledImageUpdateAfterBind = VK_TRUE;
		f12.descriptorBindingUpdateUnusedWhilePending = VK_TRUE;
		f12.shaderSampledImageArrayNonUniformIndexing = VK_TRUE;
		f12.drawIndirectCount = drawIndirectCount;
		return phys.enable_extension_features_if_present(f12);
	}
	VkPhysicalDeviceBufferDeviceAddressFeatures bda = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES };
	bda.bufferDeviceAddress = VK_TRUE;
	VkPhysicalDeviceDescriptorIndexingFeatures di = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES };
	di.runtimeDescriptorArray = VK_TRUE;
	di.descriptorBindingPartiallyBound = VK_TRUE;
	di.descriptorBindingSampledImageUpdateAfterBind = VK_TRUE;
	di.descriptorBindingUpdateUnusedWhilePending = VK_TRUE;
	di.shaderSampledImageArrayNonUniformIndexing = VK_TRUE;
	return enableFeatures(phys, VK_API_VERSION_1_2, VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME, bda) &&
		enableFeatures(phys, VK_API_VERSION_1_2, VK_EXT_DESCRIPTOR_INDEXING_EXTENSION_NAME, di) &&
		(!drawIndirectCount || enableExtension(phys, VK_KHR_DRAW_INDIRECT_COUNT_EXTENSION_NAME));
}

// what's core in 1.3
static void
enableFeatures13(vkb::PhysicalDevice &phys)
{
	VkPhysicalDeviceDynamicRenderingFeatures dr = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES };
	dr.dynamicRendering = VK_TRUE;
	// on 1.1 it needs these two
	vkGlobals.dynamicRendering = (vkGlobals.apiVersion >= VK_API_VERSION_1_2 ||
			(enableExtension(phys, VK_KHR_CREATE_RENDERPASS_2_EXTENSION_NAME) &&
			 enableExtension(phys, VK_KHR_DEPTH_STENCIL_RESOLVE_EXTENSION_NAME))) &&
		enableFeatures(phys, VK_API_VERSION_1_3, VK_KHR_DYNAMIC_RENDERING_EXTENSION_NAME, dr);
	VkPhysicalDeviceSynchronization2Features s2 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES };
	s2.synchronization2 = VK_TRUE;
	vkGlobals.synchronization2 =
		enableFeatures(phys, VK_API_VERSION_1_3, VK_KHR_SYNCHRONIZATION_2_EXTENSION_NAME, s2);
	VkPhysicalDeviceShaderDemoteToHelperInvocationFeatures dh = {
		VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_DEMOTE_TO_HELPER_INVOCATION_FEATURES };
	dh.shaderDemoteToHelperInvocation = VK_TRUE;
	vkGlobals.demote =
		enableFeatures(phys, VK_API_VERSION_1_3, VK_EXT_SHADER_DEMOTE_TO_HELPER_INVOCATION_EXTENSION_NAME, dh);
	VkPhysicalDevicePipelineCreationCacheControlFeatures cc = {
		VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_CREATION_CACHE_CONTROL_FEATURES };
	cc.pipelineCreationCacheControl = VK_TRUE;
	vkGlobals.cacheControl =
		enableFeatures(phys, VK_API_VERSION_1_3, VK_EXT_PIPELINE_CREATION_CACHE_CONTROL_EXTENSION_NAME, cc);
	// 1.3 has no feature for it
	VkPhysicalDeviceExtendedDynamicStateFeaturesEXT ds = {
		VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_FEATURES_EXT };
	ds.extendedDynamicState = VK_TRUE;
	vkGlobals.extendedDynamicState = vkGlobals.apiVersion >= VK_API_VERSION_1_3 ||
		enableFeatures(phys, VK_API_VERSION_1_3, VK_EXT_EXTENDED_DYNAMIC_STATE_EXTENSION_NAME, ds);
}

static int
startVulkan(void)
{
#ifdef __APPLE__
	// moltenvk may be there twice (the sdk's and the app's own), and the surface has to come from ours: sdl's
	PFN_vkGetInstanceProcAddr getProc = (PFN_vkGetInstanceProcAddr)SDL_Vulkan_GetVkGetInstanceProcAddr();
	if(getProc == nil){
		RWERROR((ERR_GENERAL, SDL_GetError()));
		return 0;
	}
	volkInitializeCustom(getProc);
#else
	if(!VKCHECK(volkInitialize()))
		return 0;
#endif

	const char *test = getenv("LIBRW_VULKAN");
	testMin = test && strcmp(test, "1.1min") == 0;
	test11 = testMin || (test && strcmp(test, "1.1") == 0);
	testDirect = test && strcmp(test, "direct") == 0;

	// instance
	uint32 loader = volkGetInstanceVersion();
	uint32 version = test11 ? VK_API_VERSION_1_1 : VK_API_VERSION_1_3;
	if(version > loader)
		version = VK_MAKE_API_VERSION(0, VK_API_VERSION_MAJOR(loader), VK_API_VERSION_MINOR(loader), 0);
	if(version < VK_API_VERSION_1_1){
		RWERROR((ERR_GENERAL, "vulkan 1.1 is needed, the loader is older"));
		return 0;
	}
	vkb::InstanceBuilder ib(vkGetInstanceProcAddr);
	ib.set_app_name(vkGlobals.winTitle ? vkGlobals.winTitle : "librw")
	  .set_engine_name("librw")
	  .require_api_version(version);
#ifdef DEBUG
	// only if the layers are installed
	ib.request_validation_layers(true)
	  .use_default_debug_messenger();
#endif
	uint32 numExt;
	const char *const *exts = SDL_Vulkan_GetInstanceExtensions(&numExt);
	for(uint32 i = 0; i < numExt; i++){
		// the loader's, moltenvk alone doesn't have it; vk-bootstrap enables it where it's there
		if(strcmp(exts[i], "VK_KHR_portability_enumeration") == 0)
			continue;
		ib.enable_extension(exts[i]);
	}
#ifdef _WIN32
	// VK_EXT_full_screen_exclusive needs it
	auto sysInfo = vkb::SystemInfo::get_system_info(vkGetInstanceProcAddr);
	bool32 surfaceCaps2 = sysInfo.has_value() &&
		sysInfo.value().is_extension_available(VK_KHR_GET_SURFACE_CAPABILITIES_2_EXTENSION_NAME);
	if(surfaceCaps2)
		ib.enable_extension(VK_KHR_GET_SURFACE_CAPABILITIES_2_EXTENSION_NAME);
#endif
	auto instRet = ib.build();
	if(!instRet){
		RWERROR((ERR_GENERAL, instRet.error().message().c_str()));
		return 0;
	}
	vkb::Instance inst = instRet.value();
	vkGlobals.instance = inst.instance;
	vkGlobals.messenger = inst.debug_messenger;
	volkLoadInstance(vkGlobals.instance);

	if(!createFirstSurface()){
		RWERROR((ERR_GENERAL, SDL_GetError()));
		return 0;
	}

	// physical device and device
	VkPhysicalDeviceFeatures f10 = {};
	f10.samplerAnisotropy = VK_TRUE;
	vkb::PhysicalDeviceSelector sel(inst);
	auto physRet = sel.set_surface(vkGlobals.surface)
	                  .set_minimum_version(1, 1)
	                  .set_required_features(f10)
	                  .prefer_gpu_device_type(vkb::PreferredDeviceType::discrete)
	                  .select();
	if(!physRet){
		RWERROR((ERR_GENERAL, physRet.error().message().c_str()));
		return 0;
	}
	vkb::PhysicalDevice phys = physRet.value();
	// dxt where we have it, it isn't required
	VkPhysicalDeviceFeatures avail;
	vkGetPhysicalDeviceFeatures(phys.physical_device, &avail);
	if(testMin)
		avail = {};
	vkGlobals.apiVersion = VK_MAKE_API_VERSION(0, VK_API_VERSION_MAJOR(phys.properties.apiVersion),
		VK_API_VERSION_MINOR(phys.properties.apiVersion), 0);
	if(vkGlobals.apiVersion > version)
		vkGlobals.apiVersion = version;
	enableFeatures13(phys);
	// 128 is what every device has
	vkGlobals.maxPushConstants = testMin ? 128 : phys.properties.limits.maxPushConstantsSize;
	if(avail.textureCompressionBC){
		f10.textureCompressionBC = VK_TRUE;
		phys.enable_features_if_present(f10);
	}
	vkCaps.dxtSupported = avail.textureCompressionBC;
	// phones have it in place of bc
	if(avail.textureCompressionETC2){
		VkPhysicalDeviceFeatures ef = {};
		ef.textureCompressionETC2 = VK_TRUE;
		phys.enable_features_if_present(ef);
	}
	vkCaps.etcSupported = avail.textureCompressionETC2;
	// the curved triangles where we have it
	vkGlobals.tessellation = 0;
	if(avail.tessellationShader){
		VkPhysicalDeviceFeatures tf = {};
		tf.tessellationShader = VK_TRUE;
		vkGlobals.tessellation = phys.enable_features_if_present(tf);
	}
	// the occlusion's blend skips the sky by its depth where we have it
	vkGlobals.depthBounds = 0;
	if(avail.depthBounds){
		VkPhysicalDeviceFeatures bf = {};
		bf.depthBounds = VK_TRUE;
		vkGlobals.depthBounds = phys.enable_features_if_present(bf);
	}
	// cmaa's points of 2x2 pixels where we have it
	vkGlobals.largePoints = 0;
	if(avail.largePoints){
		VkPhysicalDeviceFeatures pf = {};
		pf.largePoints = VK_TRUE;
		vkGlobals.largePoints = phys.enable_features_if_present(pf);
	}
	// the batched draws where we have it
	vkGlobals.multiDrawIndirect = 0;
	if(avail.multiDrawIndirect && avail.drawIndirectFirstInstance){
		VkPhysicalDeviceFeatures mf = {};
		mf.multiDrawIndirect = VK_TRUE;
		mf.drawIndirectFirstInstance = VK_TRUE;
		vkGlobals.multiDrawIndirect = phys.enable_features_if_present(mf);
	}
	// coarser shading of what's smooth where we have it
	VkPhysicalDeviceFragmentShadingRateFeaturesKHR fsr = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_FEATURES_KHR };
	fsr.pipelineFragmentShadingRate = VK_TRUE;
	vkGlobals.shadingRate = vkGlobals.apiVersion >= VK_API_VERSION_1_2 &&
		enableExtension(phys, VK_KHR_FRAGMENT_SHADING_RATE_EXTENSION_NAME) &&
		phys.enable_extension_features_if_present(fsr);
	VkPhysicalDeviceDynamicRenderingLocalReadFeaturesKHR lr = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_LOCAL_READ_FEATURES_KHR };
	lr.dynamicRenderingLocalRead = VK_TRUE;
	vkGlobals.localRead = vkGlobals.dynamicRendering &&
		enableExtension(phys, VK_KHR_DYNAMIC_RENDERING_LOCAL_READ_EXTENSION_NAME) &&
		phys.enable_extension_features_if_present(lr);
	// vertex layouts out of the pipeline key where we have it
	VkPhysicalDeviceVertexInputDynamicStateFeaturesEXT vi = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_INPUT_DYNAMIC_STATE_FEATURES_EXT };
	vi.vertexInputDynamicState = VK_TRUE;
	vkGlobals.vertexInputDynamic = enableExtension(phys, VK_EXT_VERTEX_INPUT_DYNAMIC_STATE_EXTENSION_NAME) &&
		phys.enable_extension_features_if_present(vi);
	// ray traced shadows where we have it
	static const char *rtExts[] = {
		VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
		VK_KHR_RAY_QUERY_EXTENSION_NAME,
		VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME
	};
	VkPhysicalDeviceVulkan12Features f12;
	getFeatures12(phys, &f12);
	VkPhysicalDeviceAccelerationStructureFeaturesKHR asf = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR };
	VkPhysicalDeviceRayQueryFeaturesKHR rqf = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR };
	bool32 haveRtExts = vkGlobals.apiVersion >= VK_API_VERSION_1_2 && hasExtension(phys, rtExts[0]) &&
		hasExtension(phys, rtExts[1]) && hasExtension(phys, rtExts[2]);
	if(haveRtExts){
		VkPhysicalDeviceFeatures2 features = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 };
		features.pNext = &asf;
		asf.pNext = &rqf;
		vkGetPhysicalDeviceFeatures2(phys.physical_device, &features);
	}
	vkGlobals.drawIndirectCount = f12.drawIndirectCount;
	vkGlobals.bindless = f12.bufferDeviceAddress && f12.runtimeDescriptorArray &&
		f12.descriptorBindingPartiallyBound && f12.descriptorBindingSampledImageUpdateAfterBind &&
		f12.descriptorBindingUpdateUnusedWhilePending && f12.shaderSampledImageArrayNonUniformIndexing;
	// alpha tested casters sample their textures from the array
	vkGlobals.rayQuery = vkGlobals.bindless && haveRtExts && asf.accelerationStructure && rqf.rayQuery;
	if(vkGlobals.bindless)
		// only what is used
		vkGlobals.bindless = enableBindless(phys, vkGlobals.drawIndirectCount);
	if(!vkGlobals.bindless)
		vkGlobals.drawIndirectCount = vkGlobals.rayQuery = 0;
	vkGlobals.batchDirect = testDirect || findQuirks(phys.properties.vendorID) & QUIRK_DIRECT_DRAWS;
	if(vkGlobals.rayQuery){
		asf = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR };
		asf.accelerationStructure = VK_TRUE;
		rqf = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR };
		rqf.rayQuery = VK_TRUE;
		vkGlobals.rayQuery = phys.enable_extensions_if_present(nelem(rtExts), rtExts) &&
			phys.enable_extension_features_if_present(asf) &&
			phys.enable_extension_features_if_present(rqf);
	}
	// the driver's numbers for getVideoMemory, vma's own estimate without it
	vkGlobals.memoryBudget = enableExtension(phys, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
#ifdef _WIN32
	fullScreenExclusiveControl = surfaceCaps2 &&
		enableExtension(phys, VK_EXT_FULL_SCREEN_EXCLUSIVE_EXTENSION_NAME);
#endif
	// nvidia reflex where we have it: its sleep signals a timeline semaphore, its markers go with present ids
	static const char *llExts[] = {
		VK_NV_LOW_LATENCY_2_EXTENSION_NAME,
		VK_KHR_PRESENT_ID_EXTENSION_NAME
	};
	vkGlobals.lowLatency = 0;
	if(vkGlobals.apiVersion >= VK_API_VERSION_1_2 && vkGlobals.synchronization2 &&
	   hasExtension(phys, llExts[0]) && hasExtension(phys, llExts[1])){
		VkPhysicalDeviceVulkan12Features tl = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES };
		VkPhysicalDevicePresentIdFeaturesKHR pid = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_ID_FEATURES_KHR };
		VkPhysicalDeviceFeatures2 f2 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 };
		f2.pNext = &tl;
		tl.pNext = &pid;
		vkGetPhysicalDeviceFeatures2(phys.physical_device, &f2);
		if(tl.timelineSemaphore && pid.presentId){
			tl = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES };
			tl.timelineSemaphore = VK_TRUE;
			pid = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_ID_FEATURES_KHR };
			pid.presentId = VK_TRUE;
			vkGlobals.lowLatency = phys.enable_extensions_if_present(nelem(llExts), llExts) &&
				phys.enable_extension_features_if_present(tl) &&
				phys.enable_extension_features_if_present(pid);
		}
	}

	vkb::DeviceBuilder db(phys);
	auto devRet = db.build();
	if(!devRet){
		RWERROR((ERR_GENERAL, devRet.error().message().c_str()));
		return 0;
	}
	vkb::Device dev = devRet.value();
	vkGlobals.physDevice = phys.physical_device;
	vkGlobals.device = dev.device;
	volkLoadDevice(vkGlobals.device);
	openCompat();
	vkGlobals.queue = dev.get_queue(vkb::QueueType::graphics).value();
	vkGlobals.queueFamily = dev.get_queue_index(vkb::QueueType::graphics).value();
	vkGetPhysicalDeviceProperties(vkGlobals.physDevice, &vkGlobals.props);
	vkCaps.maxAnisotropy = vkGlobals.props.limits.maxSamplerAnisotropy;
	VkPhysicalDeviceDepthStencilResolveProperties resolveProps = {
		VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_STENCIL_RESOLVE_PROPERTIES };
	// only dynamic rendering has it here, and that has the extension on 1.1
	if(vkGlobals.dynamicRendering){
		VkPhysicalDeviceProperties2 props2 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2 };
		props2.pNext = &resolveProps;
		vkGetPhysicalDeviceProperties2(vkGlobals.physDevice, &props2);
	}
	vkGlobals.depthResolveMax = (resolveProps.supportedDepthResolveModes & VK_RESOLVE_MODE_MAX_BIT) != 0;

	// memory
	VmaVulkanFunctions vf = {};
	vf.vkGetInstanceProcAddr = vkGetInstanceProcAddr;
	vf.vkGetDeviceProcAddr = vkGetDeviceProcAddr;
	VmaAllocatorCreateInfo aci = {};
	aci.vulkanApiVersion = vkGlobals.apiVersion;
	aci.physicalDevice = vkGlobals.physDevice;
	aci.device = vkGlobals.device;
	aci.instance = vkGlobals.instance;
	aci.pVulkanFunctions = &vf;
	// fewer, bigger blocks, so streaming rarely allocates device memory
	aci.preferredLargeHeapBlockSize = 64*1024*1024;
	if(vkGlobals.bindless)
		aci.flags |= VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT;
	if(vkGlobals.memoryBudget)
		aci.flags |= VMA_ALLOCATOR_CREATE_EXT_MEMORY_BUDGET_BIT;
	if(!VKCHECK(vmaCreateAllocator(&aci, &vkGlobals.allocator)))
		return 0;

	vkGlobals.depthFormat = findDepthFormat();

	// frames
	uint32 numFamilies = 0;
	vkGetPhysicalDeviceQueueFamilyProperties(vkGlobals.physDevice, &numFamilies, nil);
	VkQueueFamilyProperties *families = rwNewT(VkQueueFamilyProperties, numFamilies, ID_DRIVER | MEMDUR_FUNCTION);
	vkGetPhysicalDeviceQueueFamilyProperties(vkGlobals.physDevice, &numFamilies, families);
	timestampBits = vkGlobals.queueFamily < numFamilies ? families[vkGlobals.queueFamily].timestampValidBits : 0;
	rwFree(families);
	VkCommandPoolCreateInfo pci = { VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
	pci.queueFamilyIndex = vkGlobals.queueFamily;
	pci.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
	VkFenceCreateInfo fci = { VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
	fci.flags = VK_FENCE_CREATE_SIGNALED_BIT;
	VkSemaphoreCreateInfo sci = { VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO };
	for(int i = 0; i < vkGlobals.numFrames; i++){
		VkFrame *f = &vkGlobals.frames[i];
		vkCreateCommandPool(vkGlobals.device, &pci, nil, &f->pool);
		vkCreateCommandPool(vkGlobals.device, &pci, nil, &f->uploadPool);
		VkCommandBufferAllocateInfo ai = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
		ai.commandPool = f->pool;
		ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
		ai.commandBufferCount = 1;
		vkAllocateCommandBuffers(vkGlobals.device, &ai, &f->cmd);
		ai.commandPool = f->uploadPool;
		vkAllocateCommandBuffers(vkGlobals.device, &ai, &f->uploadCmd);
		vkCreateFence(vkGlobals.device, &fci, nil, &f->fence);
		vkCreateSemaphore(vkGlobals.device, &sci, nil, &f->acquireSem);
		f->stagingEnd = 0;
		f->timestamps = VK_NULL_HANDLE;
		f->timed = 0;
		if(timestampBits){
			VkQueryPoolCreateInfo qi = { VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO };
			qi.queryType = VK_QUERY_TYPE_TIMESTAMP;
			qi.queryCount = 2;
			if(vkCreateQueryPool(vkGlobals.device, &qi, nil, &f->timestamps) != VK_SUCCESS)
				f->timestamps = VK_NULL_HANDLE;
		}
	}
	pci.flags |= VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
	vkCreateCommandPool(vkGlobals.device, &pci, nil, &vkGlobals.uploadPool);
	VkCommandBufferAllocateInfo ai = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
	ai.commandPool = vkGlobals.uploadPool;
	ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
	ai.commandBufferCount = 1;
	vkAllocateCommandBuffers(vkGlobals.device, &ai, &vkGlobals.oneTimeCmd);
	fci.flags = 0;
	vkCreateFence(vkGlobals.device, &fci, nil, &vkGlobals.oneTimeFence);
	if(vkGlobals.lowLatency && !createLatencySem())
		vkGlobals.lowLatency = 0;
	tracyCtx = TracyVkContext(vkGlobals.physDevice, vkGlobals.device, vkGlobals.queue, vkGlobals.oneTimeCmd);
	if(!createStagingRing())
		return 0;
	// mips are blitted from the level above
	VkFormatProperties fp;
	vkGetPhysicalDeviceFormatProperties(vkGlobals.physDevice, VK_FORMAT_R8G8B8A8_UNORM, &fp);
	vkGlobals.mipFilter = fp.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT ?
		VK_FILTER_LINEAR : VK_FILTER_NEAREST;
	vkGlobals.frame = 0;
	vkGlobals.frameStarted = 0;
	vkGlobals.cmd = VK_NULL_HANDLE;

	// optimisation: the present mode of a show without FLIPWAITVSYNCH, as the game asks for, a first show that
	// differs makes the swapchain again
	vkGlobals.vsync = 0;
	if(!createFirstSwapchain())
		return 0;
	startPresentThread();
	openStream();
	vkGlobals.presentWidth = 0;
	vkGlobals.presentHeight = 0;
	vkGlobals.presentOffX = 0;
	vkGlobals.presentOffY = 0;
	return 1;
}

static int
stopVulkan(void)
{
	int i;
	closeStream();
	stopPresentThread();
	deviceWaitIdle();
	// defers its semaphores, the loop below runs them
	destroySwapchainResources();
	destroyStandin();
	destroyMsaa();
	vkGlobals.minimized = 0;
	surfaceLost = false;
	destroyUploads();
	for(i = 0; i < vkGlobals.numFrames; i++){
		VkFrame *f = &vkGlobals.frames[i];
		runDeferred(f, allDeferred);
		rwFree(f->deferred);
		f->deferred = nil;
		f->maxDeferred = 0;
		vkDestroySemaphore(vkGlobals.device, f->acquireSem, nil);
		vkDestroyFence(vkGlobals.device, f->fence, nil);
		if(f->timestamps)
			vkDestroyQueryPool(vkGlobals.device, f->timestamps, nil);
		vkDestroyCommandPool(vkGlobals.device, f->pool, nil);
		vkDestroyCommandPool(vkGlobals.device, f->uploadPool, nil);
	}
	streamDestroyCmds();
	destroyBufferArena();
	TracyVkDestroy(tracyCtx);
	tracyCtx = nil;
	vkDestroyFence(vkGlobals.device, vkGlobals.oneTimeFence, nil);
	destroyLatencySem();
	vkDestroyCommandPool(vkGlobals.device, vkGlobals.uploadPool, nil);
	vkDestroySwapchainKHR(vkGlobals.device, vkGlobals.swapchain, nil);
	vkGlobals.swapchain = VK_NULL_HANDLE;
	// vma asserts on leaks, leave them to the validation layer
	VmaTotalStatistics stats;
	vmaCalculateStatistics(vkGlobals.allocator, &stats);
	if(stats.total.statistics.allocationCount == 0)
		vmaDestroyAllocator(vkGlobals.allocator);
	else
		fprintf(stderr, "vk: %u allocations still alive at shutdown, rasters or geometry not destroyed\n",
			stats.total.statistics.allocationCount);
	vkGlobals.allocator = nil;
	closeCompat();
	vkDestroyDevice(vkGlobals.device, nil);
	vkDestroySurfaceKHR(vkGlobals.instance, vkGlobals.surface, nil);
	if(vkGlobals.messenger)
		vkb::destroy_debug_utils_messenger(vkGlobals.instance, vkGlobals.messenger);
	vkDestroyInstance(vkGlobals.instance, nil);
	vkGlobals.device = VK_NULL_HANDLE;
	vkGlobals.instance = VK_NULL_HANDLE;
	return 1;
}

static int
initVulkan(void)
{
	if(!openShaders())
		return 0;
	openState();
	openRt();
	openGamma();
	openIm2D();
	openIm3D();
	return 1;
}

static int
termVulkan(void)
{
	// everything is destroyed through the deferred lists
	deviceWaitIdle();
	for(int i = 0; i < vkGlobals.numFrames; i++)
		runDeferred(&vkGlobals.frames[i], allDeferred);
	closeIm3D();
	closeIm2D();
	closeGamma();
	closeCmaa();
	closeTaa();
	closeState();
	closeRt();
	closeTarget();
	closeShaders();
	deviceWaitIdle();
	for(int i = 0; i < vkGlobals.numFrames; i++)
		runDeferred(&vkGlobals.frames[i], allDeferred);
	return 1;
}

static int
deviceSystemSDL3(DeviceReq req, void *arg, int32 n)
{
	VideoMode *rwmode;

	switch(req){
	case DEVICEOPEN:
		return openSDL3((EngineOpenParams*)arg);
	case DEVICECLOSE:
		return closeSDL3();

	case DEVICEINIT:
		return startSDL3() && startVulkan() && initVulkan();
	case DEVICETERM:
		return termVulkan() && stopVulkan() && stopSDL3();

	case DEVICEFINALIZE:
		return 1;

	case DEVICEGETNUMSUBSYSTEMS:
		return vkGlobals.numDisplays;

	case DEVICEGETCURRENTSUBSYSTEM:
		return vkGlobals.currentDisplay;

	case DEVICESETSUBSYSTEM:
		if(n >= vkGlobals.numDisplays)
			return 0;
		vkGlobals.currentDisplay = n;
		return 1;

	case DEVICEGETSUBSSYSTEMINFO: {
		// sdl3 names a display by its id, not its index
		int count;
		SDL_DisplayID *displays = SDL_GetDisplays(&count);
		const char *display_name = displays && n >= 0 && n < count ? SDL_GetDisplayName(displays[n]) : nil;
		SDL_free(displays);
		if(display_name == nil)
			return 0;
		strncpy(((SubSystemInfo*)arg)->name, display_name, sizeof(SubSystemInfo::name));
		return 1;
	}

	case DEVICEGETNUMVIDEOMODES:
		return vkGlobals.numModes;

	case DEVICEGETCURRENTVIDEOMODE:
		return vkGlobals.currentMode;

	case DEVICESETVIDEOMODE:
		waitDrawn();
		if(n >= vkGlobals.numModes)
			return 0;
		vkGlobals.currentMode = n;
		return 1;

	case DEVICEGETVIDEOMODEINFO:
		if(n < 0)
			return 0;
		rwmode = (VideoMode*)arg;
		rwmode->width = vkGlobals.modes[n].mode.w;
		rwmode->height = vkGlobals.modes[n].mode.h;
		rwmode->depth = vkGlobals.modes[n].depth;
		rwmode->flags = vkGlobals.modes[n].flags;
		return 1;

	// levels are sample counts, a new one is applied at the next frame
	case DEVICEGETMAXMULTISAMPLINGLEVELS:
		return getMaxSamples();
	case DEVICEGETMULTISAMPLINGLEVELS:
		if(vkGlobals.numSamples == 0)
			return 1;
		return vkGlobals.numSamples;
	case DEVICESETMULTISAMPLINGLEVELS:
		waitDrawn();
		vkGlobals.numSamples = (uint32)n;
		return 1;
	default:
		assert(0 && "not implemented");
		return 0;
	}
}

Device renderdevice = {
	0.0f, 1.0f,
	vk::beginUpdate,
	vk::endUpdate,
	vk::clearCamera,
	vk::showRaster,
	vk::rasterRenderFast,
	vk::setRenderState,
	vk::getRenderState,
	vk::im2DRenderLine,
	vk::im2DRenderTriangle,
	vk::im2DRenderPrimitive,
	vk::im2DRenderIndexedPrimitive,
	vk::im3DTransform,
	vk::im3DRenderPrimitive,
	vk::im3DRenderIndexedPrimitive,
	vk::im3DEnd,
	vk::deviceSystemSDL3
};

}
}

#endif
