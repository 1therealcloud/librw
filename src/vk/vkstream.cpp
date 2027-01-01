#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
#include <thread>
#include <atomic>
#include <mutex>
#include <condition_variable>
#if defined(_M_X64) || defined(__x86_64__) || defined(_M_IX86) || defined(__i386__)
#include <immintrin.h>
#define cpuRelax() _mm_pause()
#define cpuYield() _mm_pause()
#else
// a pause as long as x86's. a yield is a call into the kernel, STREAM_SPIN of them are milliseconds of a core for nothing
#if defined(__aarch64__)
#define cpuRelax() __asm__ __volatile__("isb")
#else
#define cpuRelax() std::this_thread::yield()
#endif
// where the wait has no end: the one waited for may need this core
#define cpuYield() std::this_thread::yield()
#endif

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
#include "vkshader.h"
#include "vkstream.h"
#include "vkraster.h"
#include "vkstate.h"
#include "vkcontext.h"
#include "vktarget.h"
#include "vkprofile.h"
#include <tracy/Tracy.hpp>

namespace rw {
namespace vk {

// big enough that the main thread rarely waits for room
#define STREAM_SIZE (4*1024*1024)
// how long the worker looks for more before it sleeps, in pauses
#define STREAM_SPIN 4000
// the main thread hands over what it queued every this many bytes, more often costs it more than the worker gains
#define STREAM_PUBLISH 4096

enum {
	OP_WRAP,	// the rest of the ring is unused, go on from its start
	OP_PIPELINE,
	OP_SETS,
	OP_PUSH,
	OP_VERTEX_BUFFERS,
	OP_INDEX_BUFFER,
	OP_DRAW,
	OP_DRAW_INDEXED,
	OP_VERTEX_INPUT,
	OP_DYNAMIC,
	OP_BARRIER,
	OP_BEGIN_RENDERING,
	OP_END_RENDERING,
	OP_VIEWPORT,
	OP_CLEAR,
	OP_ZONE_BEGIN,
	OP_ZONE_END,
	OP_CALL,
	OP_PART,
	OP_NEXT_CMD,
	OP_END_CMD
};

struct Packet
{
	uint32 op;
	uint32 size;	// all of it, a multiple of 8
};

struct SetsPacket : Packet
{
	VkPipelineLayout layout;
	uint32 first, count, numDynamic;
	VkDescriptorSet sets[4];
	uint32 dynamicOffsets[NUM_UNIFORM_BINDINGS];
};

struct PushPacket : Packet
{
	VkPipelineLayout layout;
	VkShaderStageFlags stages;
	uint32 dataSize;
	// the data follows
};

struct VertexBuffersPacket : Packet
{
	uint32 first, count;
	VkBuffer buffers[8];
	VkDeviceSize offsets[8];
};

struct IndexBufferPacket : Packet
{
	VkBuffer buffer;
	VkDeviceSize offset;
};

struct DrawPacket : Packet
{
	uint32 num, first;
	int32 vertexOffset;
	uint32 firstInstance, numInstances;
};

struct VertexInputPacket : Packet
{
	uint32 numBindings, numAttribs;
	// the bindings and the attributes follow
};

struct DynamicPacket : Packet
{
	uint32 mask;
	StreamDynState state;
};

struct PipelinePacket : Packet
{
	VkPipeline pipeline;
};

struct BarrierPacket : Packet
{
	VkImageMemoryBarrier2 barrier;
};

struct BeginRenderingPacket : Packet
{
	VkRenderingInfo info;
	VkRenderingAttachmentInfo colors[2];
	VkRenderingAttachmentInfo depth;
	bool32 hasDepth, hasStencil;
};

struct ViewportPacket : Packet
{
	VkViewport viewport;
	VkRect2D scissor;
};

struct ClearPacket : Packet
{
	uint32 count;
	VkClearAttachment attachments[2];
	VkClearRect rect;
};

struct CallPacket : Packet
{
	StreamCallback fn;
	// the data follows
};

// a tracy gpu zone
struct ZonePacket : Packet
{
	const char *name;
	size_t len;
};

// commands another thread queues, the worker records them where the main thread has put the part
#define PART_CHUNK_SIZE (64*1024)
#define PART_PUBLISH (4*1024)
#define MAX_PART_CHUNKS 256

// in chunks that stay where they are, the worker follows while it's built
struct StreamPart
{
	uint8 *chunks[MAX_PART_CHUNKS];	// kept for the next frame's, nil past the last
	uint32 size;	// the builder's
	std::atomic<uint32> published;	// the worker may take what's before
	std::atomic<bool> done;	// all published
};

struct PartPacket : Packet
{
	StreamPart *part;
};

struct NextCmdPacket : Packet
{
	VkCommandBuffer cmd;
};

static uint8 *ring;
// positions only grow, the ring wraps them
static uint64 writePos;	// main thread's
static uint64 publishedPos;	// main thread's copy of what it handed over last
alignas(64) static std::atomic<uint64> handedPos;	// what the worker may record up to
alignas(64) static std::atomic<uint64> donePos;	// what the worker has recorded
// the present thread sleeps until the frame is recorded
static std::atomic<bool> recordWaited;
static std::mutex recordLock;
static std::condition_variable recordCond;
alignas(64) static std::atomic<bool> sleeping;
static std::mutex sleepLock;
static std::condition_variable sleepCond;
static std::thread worker;
static bool quit;
static bool streaming;
static uint64 partPos;	// main thread's, after the last part put

/*
 * the frame's command buffers. mostly one, the worker's. when the main thread has to record itself and a part before
 * isn't queued yet it doesn't wait: it takes a buffer of its own and the worker goes on in another one after it,
 * they're submitted in this order. each thread records from its own pool
 */

struct FrameCmds
{
	VkCommandPool pool, directPool;
	VkCommandBuffer cmds[MAX_CMD_SPLITS], directCmds[MAX_CMD_SPLITS];
	bool used;	// to be reset
};
static FrameCmds frameCmds[VK_MAX_FRAMES];
static VkCommandBuffer firstCmd;	// the frame's own
static VkCommandBuffer workerCmd;	// the worker's current one, the main thread's when nothing is queued
static uint32 numSplits;
static uint64 directPos;	// where vkGlobals.cmd is the main thread's own while nothing is queued after, 0 for nowhere
static bool directOpen;

#ifdef TRACY_ENABLE
// the open gpu zones, the worker's while streaming
#define MAX_ZONES 32
static tracy::VkCtxScope *zones[MAX_ZONES];
static int32 numZones;

static void
beginZone(VkCommandBuffer cmd, const char *name, size_t len)
{
	tracy::VkCtxScope *z = new tracy::VkCtxScope(tracyCtx, 0, "", 0, name, len, name, len, cmd, true);
	if(numZones < MAX_ZONES)
		zones[numZones++] = z;
	else
		delete z;
}

static void
endZone(void)
{
	if(numZones)
		delete zones[--numZones];
}
#endif

static void
execute(VkCommandBuffer cmd, const Packet *p)
{
	switch(p->op){
#ifdef TRACY_ENABLE
	case OP_ZONE_BEGIN: {
		const ZonePacket *z = (const ZonePacket*)p;
		beginZone(cmd, z->name, z->len);
		break;
	}
	case OP_ZONE_END:
		endZone();
		break;
#endif
	case OP_PIPELINE:
		vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, ((const PipelinePacket*)p)->pipeline);
		break;
	case OP_SETS: {
		const SetsPacket *s = (const SetsPacket*)p;
		vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, s->layout, s->first, s->count, s->sets,
			s->numDynamic, s->dynamicOffsets);
		break;
	}
	case OP_PUSH: {
		const PushPacket *s = (const PushPacket*)p;
		vkCmdPushConstants(cmd, s->layout, s->stages, 0, s->dataSize, s+1);
		break;
	}
	case OP_VERTEX_BUFFERS: {
		const VertexBuffersPacket *s = (const VertexBuffersPacket*)p;
		vkCmdBindVertexBuffers(cmd, s->first, s->count, s->buffers, s->offsets);
		break;
	}
	case OP_INDEX_BUFFER: {
		const IndexBufferPacket *s = (const IndexBufferPacket*)p;
		vkCmdBindIndexBuffer(cmd, s->buffer, s->offset, VK_INDEX_TYPE_UINT16);
		break;
	}
	case OP_DRAW: {
		const DrawPacket *s = (const DrawPacket*)p;
		vkCmdDraw(cmd, s->num, 1, s->first, 0);
		break;
	}
	case OP_DRAW_INDEXED: {
		const DrawPacket *s = (const DrawPacket*)p;
		vkCmdDrawIndexed(cmd, s->num, s->numInstances, s->first, s->vertexOffset, s->firstInstance);
		break;
	}
	case OP_VERTEX_INPUT: {
		const VertexInputPacket *s = (const VertexInputPacket*)p;
		const VkVertexInputBindingDescription2EXT *bindings = (const VkVertexInputBindingDescription2EXT*)(s+1);
		const VkVertexInputAttributeDescription2EXT *attribs =
			(const VkVertexInputAttributeDescription2EXT*)(bindings + s->numBindings);
		vkCmdSetVertexInputEXT(cmd, s->numBindings, bindings, s->numAttribs, attribs);
		break;
	}
	case OP_BARRIER: {
		VkDependencyInfo dep = { VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
		dep.imageMemoryBarrierCount = 1;
		dep.pImageMemoryBarriers = &((const BarrierPacket*)p)->barrier;
		vkCmdPipelineBarrier2(cmd, &dep);
		break;
	}
	case OP_BEGIN_RENDERING: {
		const BeginRenderingPacket *s = (const BeginRenderingPacket*)p;
		VkRenderingInfo info = s->info;
		info.pColorAttachments = s->colors;
		info.pDepthAttachment = s->hasDepth ? &s->depth : nil;
		info.pStencilAttachment = s->hasStencil ? &s->depth : nil;
		vkCmdBeginRendering(cmd, &info);
		break;
	}
	case OP_END_RENDERING:
		vkCmdEndRendering(cmd);
		break;
	case OP_VIEWPORT: {
		const ViewportPacket *s = (const ViewportPacket*)p;
		vkCmdSetViewport(cmd, 0, 1, &s->viewport);
		vkCmdSetScissor(cmd, 0, 1, &s->scissor);
		break;
	}
	case OP_CLEAR: {
		const ClearPacket *s = (const ClearPacket*)p;
		vkCmdClearAttachments(cmd, s->count, s->attachments, 1, &s->rect);
		break;
	}
	case OP_CALL:
		((const CallPacket*)p)->fn(cmd, (const CallPacket*)p+1);
		break;
	case OP_DYNAMIC: {
		const DynamicPacket *s = (const DynamicPacket*)p;
		const StreamDynState *c = &s->state;
		uint32 m = s->mask;
		if(m & DYN_CULL)
			vkCmdSetCullMode(cmd, c->cullMode);
		if(m & DYN_FRONT)
			vkCmdSetFrontFace(cmd, c->frontFace);
		if(m & DYN_TOPOLOGY)
			vkCmdSetPrimitiveTopology(cmd, c->topology);
		if(m & DYN_SHADING_RATE){
			VkExtent2D size = { c->shadingRate, c->shadingRate };
			VkFragmentShadingRateCombinerOpKHR ops[2] = { VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR,
				VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR };
			vkCmdSetFragmentShadingRateKHR(cmd, &size, ops);
		}
		if(m & DYN_DEPTH_TEST)
			vkCmdSetDepthTestEnable(cmd, c->depthTest);
		if(m & DYN_DEPTH_WRITE)
			vkCmdSetDepthWriteEnable(cmd, c->depthWrite);
		if(m & DYN_DEPTH_COMPARE)
			vkCmdSetDepthCompareOp(cmd, c->depthCompare);
		if(m & DYN_STENCIL_TEST)
			vkCmdSetStencilTestEnable(cmd, c->stencilTest);
		if(m & DYN_STENCIL_OP){
			vkCmdSetStencilOp(cmd, VK_STENCIL_FACE_FRONT_AND_BACK,
				c->stencilFail, c->stencilPass, c->stencilZFail, c->stencilCompare);
			if(c->stencilBackZFail != c->stencilZFail)
				vkCmdSetStencilOp(cmd, VK_STENCIL_FACE_BACK_BIT,
					c->stencilFail, c->stencilPass, c->stencilBackZFail, c->stencilCompare);
		}
		if(m & DYN_STENCIL_REF)
			vkCmdSetStencilReference(cmd, VK_STENCIL_FACE_FRONT_AND_BACK, c->stencilRef);
		if(m & DYN_STENCIL_MASK)
			vkCmdSetStencilCompareMask(cmd, VK_STENCIL_FACE_FRONT_AND_BACK, c->stencilMask);
		if(m & DYN_STENCIL_WRITE_MASK)
			vkCmdSetStencilWriteMask(cmd, VK_STENCIL_FACE_FRONT_AND_BACK, c->stencilWriteMask);
		break;
	}
	}
}

// optimisation: a pass that only loads and stores is begun with its first draw, without one it isn't at all. on tiled
// gpus each costs the whole screen's read and write. the recording thread's, the main one's while nothing is queued
static BeginRenderingPacket lazyPass;
static bool hasLazyPass;

static void
beginLazyPass(VkCommandBuffer cmd)
{
	if(hasLazyPass)
		execute(cmd, &lazyPass);
	hasLazyPass = false;
}

static bool
onlyLoads(const BeginRenderingPacket *p)
{
	for(uint32 i = 0; i < p->info.colorAttachmentCount; i++)
		if(p->colors[i].loadOp != VK_ATTACHMENT_LOAD_OP_LOAD || p->colors[i].resolveMode != VK_RESOLVE_MODE_NONE)
			return false;
	return !p->hasDepth || (p->depth.loadOp == VK_ATTACHMENT_LOAD_OP_LOAD && p->depth.resolveMode == VK_RESOLVE_MODE_NONE);
}

static void
executeLazy(VkCommandBuffer cmd, const Packet *p)
{
	switch(p->op){
	case OP_BEGIN_RENDERING:
		if(onlyLoads((const BeginRenderingPacket*)p)){
			lazyPass = *(const BeginRenderingPacket*)p;
			hasLazyPass = true;
			return;
		}
		break;
	case OP_END_RENDERING:
		if(hasLazyPass){
			hasLazyPass = false;
			return;
		}
		break;
	case OP_DRAW:
	case OP_DRAW_INDEXED:
	case OP_CLEAR:
	case OP_CALL:
	case OP_ZONE_BEGIN:
	case OP_ZONE_END:
		beginLazyPass(cmd);
		break;
	}
	execute(cmd, p);
}

static void
beginCmd(VkCommandBuffer cmd)
{
	VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
	bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
	vkBeginCommandBuffer(cmd, &bi);
}

static void
executePart(VkCommandBuffer cmd, StreamPart *part)
{
	uint32 pos = 0;
	int spin = 0;
	for(;;){
		// done first, nothing is published after it
		bool done = part->done.load(std::memory_order_acquire);
		uint32 end = part->published.load(std::memory_order_acquire);
		if(pos == end){
			if(done)
				return;
			if(spin++ < STREAM_SPIN){
				cpuRelax();
				continue;
			}
			std::unique_lock<std::mutex> l(sleepLock);
			sleeping.store(true);
			sleepCond.wait(l, [&]{ return part->done.load() || part->published.load() != pos; });
			sleeping.store(false);
			continue;
		}
		spin = 0;
		while(pos != end){
			const Packet *p = (const Packet*)(part->chunks[pos/PART_CHUNK_SIZE] + pos%PART_CHUNK_SIZE);
			executeLazy(cmd, p);
			pos += p->size;
		}
	}
}

static void
workerMain(void)
{
#ifdef TRACY_ENABLE
	tracy::SetThreadName("vk record");
#endif
	uint64 pos = 0;
	for(;;){
		uint64 end = handedPos.load(std::memory_order_acquire);
		if(end == pos){
			int spin = 0;
			while(spin < STREAM_SPIN && (end = handedPos.load(std::memory_order_acquire)) == pos){
				cpuRelax();
				spin++;
			}
			if(end == pos){
				std::unique_lock<std::mutex> l(sleepLock);
				sleeping.store(true);
				sleepCond.wait(l, [&]{ return quit || handedPos.load() != pos; });
				sleeping.store(false);
				if(quit)
					return;
				continue;
			}
		}
		VkCommandBuffer cmd = workerCmd;
		{
			ZoneScopedN("vk record");
			while(pos != end){
				const Packet *p = (const Packet*)(ring + pos%STREAM_SIZE);
				if(p->op == OP_PART)
					executePart(cmd, ((const PartPacket*)p)->part);
				else if(p->op == OP_NEXT_CMD){
					vkEndCommandBuffer(cmd);
					cmd = ((const NextCmdPacket*)p)->cmd;
					beginCmd(cmd);
				}else if(p->op == OP_END_CMD){
					vkEndCommandBuffer(cmd);
					cmd = VK_NULL_HANDLE;
				}else
					executeLazy(cmd, p);
				pos += p->size;
			}
		}
		workerCmd = cmd;
		donePos.store(pos, std::memory_order_seq_cst);
		if(recordWaited.load(std::memory_order_seq_cst)){
			std::lock_guard<std::mutex> l(recordLock);
			recordCond.notify_one();
		}
	}
}

static void
publish(void)
{
	publishedPos = writePos;
	handedPos.store(writePos, std::memory_order_seq_cst);
	if(sleeping.load(std::memory_order_seq_cst)){
		std::lock_guard<std::mutex> l(sleepLock);
		sleepCond.notify_one();
	}
}

static void
publishPart(StreamPart *part)
{
	part->published.store(part->size, std::memory_order_seq_cst);
	if(sleeping.load(std::memory_order_seq_cst)){
		std::lock_guard<std::mutex> l(sleepLock);
		sleepCond.notify_one();
	}
}

// room for a packet of size bytes, a multiple of 8
static void*
allocPacket(uint32 op, uint32 size)
{
	if(StreamPart *part = dc->stream){
		assert(size <= PART_CHUNK_SIZE);
		uint32 off = part->size % PART_CHUNK_SIZE;
		if(off + size > PART_CHUNK_SIZE){
			Packet *w = (Packet*)(part->chunks[part->size/PART_CHUNK_SIZE] + off);
			w->op = OP_WRAP;
			w->size = PART_CHUNK_SIZE - off;
			part->size += w->size;
			off = 0;
		}
		assert(part->size < MAX_PART_CHUNKS*PART_CHUNK_SIZE);
		uint8 *&chunk = part->chunks[part->size/PART_CHUNK_SIZE];
		if(chunk == nil)
			chunk = (uint8*)malloc(PART_CHUNK_SIZE);
		Packet *p = (Packet*)(chunk + off);
		p->op = op;
		p->size = size;
		return p;
	}
	uint32 off = (uint32)(writePos % STREAM_SIZE);
	uint32 skip = off + size > STREAM_SIZE ? STREAM_SIZE - off : 0;
	if(writePos + skip + size - donePos.load(std::memory_order_acquire) > STREAM_SIZE){
		ZoneScopedN("vk stream full");
		publish();
		while(writePos + skip + size - donePos.load(std::memory_order_acquire) > STREAM_SIZE)
			cpuYield();
	}
	if(skip){
		Packet *w = (Packet*)(ring + off);
		w->op = OP_WRAP;
		w->size = skip;
		writePos += skip;
		off = 0;
	}
	Packet *p = (Packet*)(ring + off);
	p->op = op;
	p->size = size;
	return p;
}

static void
commit(const void *p)
{
	if(dc->stream){
		StreamPart *part = dc->stream;
		part->size += ((const Packet*)p)->size;
		if(part->size - part->published.load(std::memory_order_relaxed) >= PART_PUBLISH)
			publishPart(part);
		return;
	}
	writePos += ((const Packet*)p)->size;
	if(writePos - publishedPos >= STREAM_PUBLISH)
		publish();
}

#define ALIGN8(x) (((x)+7) & ~7u)

void
openStream(void)
{
	if(worker.joinable())
		return;
	ring = (uint8*)malloc(STREAM_SIZE);
	writePos = publishedPos = 0;
	partPos = directPos = 0;
	handedPos.store(0);
	donePos.store(0);
	sleeping.store(false);
	quit = false;
	worker = std::thread(workerMain);
	streaming = true;
}

void
closeStream(void)
{
	if(!worker.joinable())
		return;
	recordCmd();
	{
		std::lock_guard<std::mutex> l(sleepLock);
		quit = true;
	}
	sleepCond.notify_one();
	worker.join();
	free(ring);
	ring = nil;
	streaming = false;
}

static void
closeDirectCmd(void)
{
	if(directOpen)
		vkEndCommandBuffer(vkGlobals.cmd);
	directOpen = false;
}

// waits for everything queued, the worker's command buffer is the main thread's until more is
static void
waitStream(void)
{
	if(donePos.load(std::memory_order_acquire) == writePos)
		return;
	ZoneScopedN("vk stream wait");
	if(publishedPos != writePos)
		publish();
	while(donePos.load(std::memory_order_acquire) != writePos)
		cpuYield();
}

// a command buffer of the main thread's own after what's queued, nil when there's none left
static VkCommandBuffer
splitCmd(void)
{
#ifdef TRACY_ENABLE
	// its open zones end in the command buffer they began in
	return VK_NULL_HANDLE;
#else
	if(numSplits >= MAX_CMD_SPLITS)
		return VK_NULL_HANDLE;
	FrameCmds *f = &frameCmds[vkGlobals.frame];
	if(f->pool == VK_NULL_HANDLE){
		// all at once, the pool is the worker's after the first
		VkCommandPoolCreateInfo pci = { VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
		pci.queueFamilyIndex = vkGlobals.queueFamily;
		pci.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
		vkCreateCommandPool(vkGlobals.device, &pci, nil, &f->pool);
		vkCreateCommandPool(vkGlobals.device, &pci, nil, &f->directPool);
		VkCommandBufferAllocateInfo ai = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
		ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
		ai.commandBufferCount = MAX_CMD_SPLITS;
		ai.commandPool = f->pool;
		vkAllocateCommandBuffers(vkGlobals.device, &ai, f->cmds);
		ai.commandPool = f->directPool;
		vkAllocateCommandBuffers(vkGlobals.device, &ai, f->directCmds);
	}
	f->used = true;
	closeDirectCmd();
	NextCmdPacket *p = (NextCmdPacket*)allocPacket(OP_NEXT_CMD, ALIGN8(sizeof(NextCmdPacket)));
	p->cmd = f->cmds[numSplits];
	commit(p);
	publish();
	VkCommandBuffer cmd = f->directCmds[numSplits++];
	beginCmd(cmd);
	directOpen = true;
	directPos = writePos;
	return cmd;
#endif
}

VkCommandBuffer
recordCmd(void)
{
	assert(dc->stream == nil);
	if(!streaming || (directPos && directPos == writePos))
		return vkGlobals.cmd;
	if(donePos.load(std::memory_order_acquire) < partPos && !inRendering())
		if(VkCommandBuffer cmd = splitCmd()){
			vkGlobals.cmd = cmd;
			return cmd;
		}
	waitStream();
	// what the main thread records is in the pass
	beginLazyPass(workerCmd);
	closeDirectCmd();
	return vkGlobals.cmd = workerCmd;
}

void
streamBeginCmd(VkCommandBuffer cmd)
{
	FrameCmds *f = &frameCmds[vkGlobals.frame];
	if(f->used){
		f->used = false;
		vkResetCommandPool(vkGlobals.device, f->pool, 0);
		vkResetCommandPool(vkGlobals.device, f->directPool, 0);
	}
	beginCmd(cmd);
	numSplits = 0;
	directPos = 0;
	vkGlobals.cmd = firstCmd = workerCmd = cmd;
}

VkCommandBuffer
streamFinishCmd(void)
{
	if(streaming)
		waitStream();
	closeDirectCmd();
	directPos = 0;
	return vkGlobals.cmd = workerCmd;
}

VkCommandBuffer
streamTailCmd(void)
{
	assert(dc->stream == nil);
	if(!streaming)
		return VK_NULL_HANDLE;
	if(directPos && directPos == writePos)
		return vkGlobals.cmd;
	if(donePos.load(std::memory_order_acquire) == writePos)
		return VK_NULL_HANDLE;
	VkCommandBuffer cmd = splitCmd();
	if(cmd)
		vkGlobals.cmd = cmd;
	return cmd;
}

uint64
streamEndTail(void)
{
	closeDirectCmd();
	directPos = 0;
	// the worker's after it
	Packet *p = (Packet*)allocPacket(OP_END_CMD, ALIGN8(sizeof(Packet)));
	commit(p);
	publish();
	return writePos;
}

void
streamWaitRecorded(uint64 pos)
{
	for(int spin = 0; spin < STREAM_SPIN; spin++){
		if(donePos.load(std::memory_order_acquire) >= pos)
			return;
		cpuRelax();
	}
	std::unique_lock<std::mutex> l(recordLock);
	recordWaited.store(true, std::memory_order_seq_cst);
	recordCond.wait(l, [&]{ return donePos.load(std::memory_order_seq_cst) >= pos; });
	recordWaited.store(false);
}

uint32
streamGetCmds(VkCommandBufferSubmitInfo *cbi)
{
	FrameCmds *f = &frameCmds[vkGlobals.frame];
	uint32 n = 0;
	for(uint32 i = 0; i < 1 + 2*numSplits; i++){
		cbi[n] = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO };
		cbi[n++].commandBuffer = i == 0 ? firstCmd : i & 1 ? f->directCmds[i/2] : f->cmds[i/2-1];
	}
	return n;
}

void
streamDestroyCmds(void)
{
	for(int i = 0; i < VK_MAX_FRAMES; i++){
		vkDestroyCommandPool(vkGlobals.device, frameCmds[i].pool, nil);
		vkDestroyCommandPool(vkGlobals.device, frameCmds[i].directPool, nil);
		frameCmds[i] = {};
	}
	numSplits = 0;
}

/*
 * parts
 */

StreamPart*
streamCreatePart(void)
{
	StreamPart *part = new StreamPart;
	memset(part->chunks, 0, sizeof(part->chunks));
	part->size = 0;
	part->published.store(0);
	part->done.store(false);
	return part;
}

void
streamDestroyPart(StreamPart *part)
{
	for(uint32 i = 0; i < MAX_PART_CHUNKS; i++)
		free(part->chunks[i]);
	delete part;
}

bool32
streamOpenPart(StreamPart *part)
{
	if(!streaming)
		return 0;
	part->size = 0;
	part->published.store(0);
	part->done.store(false);
	return 1;
}

bool32
streamPutPart(StreamPart *part)
{
	if(!streaming)
		return 0;
	PartPacket *p = (PartPacket*)allocPacket(OP_PART, ALIGN8(sizeof(PartPacket)));
	p->part = part;
	commit(p);
	partPos = writePos;
	return 1;
}

void
streamPartDone(StreamPart *part)
{
	part->published.store(part->size, std::memory_order_seq_cst);
	part->done.store(true, std::memory_order_seq_cst);
	if(sleeping.load(std::memory_order_seq_cst)){
		std::lock_guard<std::mutex> l(sleepLock);
		sleepCond.notify_one();
	}
}

#ifdef TRACY_ENABLE
void
streamZoneBegin(const char *name, size_t len)
{
	if(!streaming){
		beginZone(vkGlobals.cmd, name, len);
		return;
	}
	ZonePacket *p = (ZonePacket*)allocPacket(OP_ZONE_BEGIN, ALIGN8(sizeof(ZonePacket)));
	p->name = name;
	p->len = len;
	commit(p);
}

void
streamZoneEnd(void)
{
	if(!streaming){
		endZone();
		return;
	}
	Packet *p = (Packet*)allocPacket(OP_ZONE_END, ALIGN8(sizeof(Packet)));
	commit(p);
}

void
streamCloseZones(void)
{
	// by the worker, the thread they began on
	recordCmd();
	for(int32 n = numZones; n > 0; n--)
		streamZoneEnd();
	recordCmd();
}
#endif

void
streamBindPipeline(VkPipeline pipeline)
{
	if(!streaming){
		vkCmdBindPipeline(vkGlobals.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
		return;
	}
	PipelinePacket *p = (PipelinePacket*)allocPacket(OP_PIPELINE, ALIGN8(sizeof(PipelinePacket)));
	p->pipeline = pipeline;
	commit(p);
}

void
streamBindSets(VkPipelineLayout layout, uint32 first, uint32 count, const VkDescriptorSet *sets,
	uint32 numDynamic, const uint32 *dynamicOffsets)
{
	if(!streaming){
		vkCmdBindDescriptorSets(vkGlobals.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, first, count, sets,
			numDynamic, dynamicOffsets);
		return;
	}
	assert(count <= nelem(((SetsPacket*)0)->sets) && numDynamic <= NUM_UNIFORM_BINDINGS);
	SetsPacket *p = (SetsPacket*)allocPacket(OP_SETS, ALIGN8(sizeof(SetsPacket)));
	p->layout = layout;
	p->first = first;
	p->count = count;
	p->numDynamic = numDynamic;
	memcpy(p->sets, sets, count*sizeof(VkDescriptorSet));
	memcpy(p->dynamicOffsets, dynamicOffsets, numDynamic*sizeof(uint32));
	commit(p);
}

void
streamPushConstants(VkPipelineLayout layout, VkShaderStageFlags stages, uint32 size, const void *data)
{
	if(!streaming){
		vkCmdPushConstants(vkGlobals.cmd, layout, stages, 0, size, data);
		return;
	}
	PushPacket *p = (PushPacket*)allocPacket(OP_PUSH, ALIGN8(sizeof(PushPacket) + size));
	p->layout = layout;
	p->stages = stages;
	p->dataSize = size;
	memcpy(p+1, data, size);
	commit(p);
}

void
streamBindVertexBuffers(uint32 first, uint32 count, const VkBuffer *buffers, const VkDeviceSize *offsets)
{
	if(!streaming){
		vkCmdBindVertexBuffers(vkGlobals.cmd, first, count, buffers, offsets);
		return;
	}
	assert(count <= nelem(((VertexBuffersPacket*)0)->buffers));
	VertexBuffersPacket *p = (VertexBuffersPacket*)allocPacket(OP_VERTEX_BUFFERS, ALIGN8(sizeof(VertexBuffersPacket)));
	p->first = first;
	p->count = count;
	memcpy(p->buffers, buffers, count*sizeof(VkBuffer));
	memcpy(p->offsets, offsets, count*sizeof(VkDeviceSize));
	commit(p);
}

void
streamBindIndexBuffer(VkBuffer buffer, VkDeviceSize offset)
{
	if(!streaming){
		vkCmdBindIndexBuffer(vkGlobals.cmd, buffer, offset, VK_INDEX_TYPE_UINT16);
		return;
	}
	IndexBufferPacket *p = (IndexBufferPacket*)allocPacket(OP_INDEX_BUFFER, ALIGN8(sizeof(IndexBufferPacket)));
	p->buffer = buffer;
	p->offset = offset;
	commit(p);
}

void
streamDraw(uint32 numVertices, uint32 firstVertex)
{
	if(!streaming){
		vkCmdDraw(vkGlobals.cmd, numVertices, 1, firstVertex, 0);
		return;
	}
	DrawPacket *p = (DrawPacket*)allocPacket(OP_DRAW, ALIGN8(sizeof(DrawPacket)));
	p->num = numVertices;
	p->first = firstVertex;
	p->vertexOffset = 0;
	commit(p);
}

void
streamDrawIndexed(uint32 numIndices, uint32 firstIndex, int32 vertexOffset, uint32 firstInstance, uint32 numInstances)
{
	if(!streaming){
		vkCmdDrawIndexed(vkGlobals.cmd, numIndices, numInstances, firstIndex, vertexOffset, firstInstance);
		return;
	}
	DrawPacket *p = (DrawPacket*)allocPacket(OP_DRAW_INDEXED, ALIGN8(sizeof(DrawPacket)));
	p->num = numIndices;
	p->first = firstIndex;
	p->vertexOffset = vertexOffset;
	p->firstInstance = firstInstance;
	p->numInstances = numInstances;
	commit(p);
}

void
streamVertexInput(uint32 numBindings, const VkVertexInputBindingDescription2EXT *bindings,
	uint32 numAttribs, const VkVertexInputAttributeDescription2EXT *attribs)
{
	if(!streaming){
		vkCmdSetVertexInputEXT(vkGlobals.cmd, numBindings, bindings, numAttribs, attribs);
		return;
	}
	uint32 bsize = numBindings*sizeof(VkVertexInputBindingDescription2EXT);
	uint32 asize = numAttribs*sizeof(VkVertexInputAttributeDescription2EXT);
	VertexInputPacket *p = (VertexInputPacket*)allocPacket(OP_VERTEX_INPUT, ALIGN8(sizeof(VertexInputPacket) + bsize + asize));
	p->numBindings = numBindings;
	p->numAttribs = numAttribs;
	uint8 *d = (uint8*)(p+1);
	memcpy(d, bindings, bsize);
	memcpy(d + bsize, attribs, asize);
	// the descriptions' pNext stay nil
	commit(p);
}

void
streamCall(StreamCallback fn, const void *data, uint32 size)
{
	if(!streaming){
		fn(vkGlobals.cmd, data);
		return;
	}
	CallPacket *p = (CallPacket*)allocPacket(OP_CALL, ALIGN8(sizeof(CallPacket) + size));
	p->fn = fn;
	memcpy(p+1, data, size);
	commit(p);
}

void
streamBarrier(const VkImageMemoryBarrier2 *barrier)
{
	BarrierPacket b;
	BarrierPacket *p = streaming ? (BarrierPacket*)allocPacket(OP_BARRIER, ALIGN8(sizeof(BarrierPacket))) : &b;
	p->op = OP_BARRIER;
	p->barrier = *barrier;
	if(!streaming){
		execute(vkGlobals.cmd, p);
		return;
	}
	commit(p);
}

void
streamBeginRendering(const VkRenderingInfo *info)
{
	BeginRenderingPacket b;
	BeginRenderingPacket *p = streaming ?
		(BeginRenderingPacket*)allocPacket(OP_BEGIN_RENDERING, ALIGN8(sizeof(BeginRenderingPacket))) : &b;
	assert(info->colorAttachmentCount <= 2 && info->pNext == nil);
	assert(info->pStencilAttachment == nil || info->pDepthAttachment == nil ||
		info->pStencilAttachment->imageView == info->pDepthAttachment->imageView);
	p->op = OP_BEGIN_RENDERING;
	p->info = *info;
	memcpy(p->colors, info->pColorAttachments, info->colorAttachmentCount*sizeof(VkRenderingAttachmentInfo));
	p->hasDepth = info->pDepthAttachment != nil;
	p->hasStencil = info->pStencilAttachment != nil;
	if(p->hasDepth)
		p->depth = *info->pDepthAttachment;
	if(!streaming){
		execute(vkGlobals.cmd, p);
		return;
	}
	commit(p);
}

void
streamEndRendering(void)
{
	if(!streaming){
		vkCmdEndRendering(vkGlobals.cmd);
		return;
	}
	Packet *p = (Packet*)allocPacket(OP_END_RENDERING, ALIGN8(sizeof(Packet)));
	commit(p);
}

void
streamViewport(const VkViewport *viewport, const VkRect2D *scissor)
{
	ViewportPacket b;
	ViewportPacket *p = streaming ? (ViewportPacket*)allocPacket(OP_VIEWPORT, ALIGN8(sizeof(ViewportPacket))) : &b;
	p->op = OP_VIEWPORT;
	p->viewport = *viewport;
	p->scissor = *scissor;
	if(!streaming){
		execute(vkGlobals.cmd, p);
		return;
	}
	commit(p);
}

void
streamClearAttachments(uint32 count, const VkClearAttachment *attachments, const VkClearRect *rect)
{
	ClearPacket b;
	ClearPacket *p = streaming ? (ClearPacket*)allocPacket(OP_CLEAR, ALIGN8(sizeof(ClearPacket))) : &b;
	assert(count <= 2);
	p->op = OP_CLEAR;
	p->count = count;
	memcpy(p->attachments, attachments, count*sizeof(VkClearAttachment));
	p->rect = *rect;
	if(!streaming){
		execute(vkGlobals.cmd, p);
		return;
	}
	commit(p);
}

void
streamDynamicState(uint32 mask, const StreamDynState *state)
{
	DynamicPacket *p;
	if(!streaming){
		DynamicPacket d;
		d.op = OP_DYNAMIC;
		d.mask = mask;
		d.state = *state;
		execute(vkGlobals.cmd, &d);
		return;
	}
	p = (DynamicPacket*)allocPacket(OP_DYNAMIC, ALIGN8(sizeof(DynamicPacket)));
	p->mask = mask;
	p->state = *state;
	commit(p);
}

}
}

#endif
