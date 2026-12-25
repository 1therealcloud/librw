#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>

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
#include "vkstream.h"
#include "vkshader.h"
#include "vkstate.h"
#include "vkcontext.h"
#include "vkpipe.h"

namespace rw {
namespace vk {

// the least error setTessellation takes, in pixels
#define MIN_TESS_ERROR_PIXELS 0.05f

void setCurrentShader(int shader) { dc->curShader = shader; }

/*
 * buffers
 */

// small buffers are ranges of big shared ones, draws from the same one need no rebinding
#define ARENA_CHUNK_SIZE (16*1024*1024)

struct ArenaChunk
{
	VkBuffer buffer;
	VmaAllocation alloc;
	VmaVirtualBlock block;
	VkDeviceAddress address;	// with ray queries
};
static ArenaChunk *arenaChunks;
static int32 numArenaChunks;

static bool32
createOwnBuffer(VkBuffer *buffer, VmaAllocation *alloc, uint32 size, VkBufferUsageFlags usage)
{
	VkBufferCreateInfo info = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
	info.size = size ? size : 4;
	info.usage = usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
	// blases are built from the vertex buffers and skinned from them
	if(vkGlobals.rayQuery)
		info.usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
			VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
	info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
	VmaAllocationCreateInfo ainfo = {};
	ainfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
	return vmaCreateBuffer(vkGlobals.allocator, &info, &ainfo, buffer, alloc, nil) == VK_SUCCESS;
}

static bool32
allocArena(VkBuf *buf, uint32 size, uint32 stride)
{
	VmaVirtualAllocationCreateInfo info = {};
	// room to move the start to a multiple of the stride
	info.size = (size ? size : 4) + stride-1;
	info.alignment = 4;
	VkDeviceSize offset;
	int32 i;
	for(i = numArenaChunks-1; i >= 0; i--)
		if(vmaVirtualAllocate(arenaChunks[i].block, &info, &buf->range, &offset) == VK_SUCCESS)
			break;
	if(i < 0){
		ArenaChunk c;
		if(!createOwnBuffer(&c.buffer, &c.alloc, ARENA_CHUNK_SIZE,
		                    VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT))
			return 0;
		VmaVirtualBlockCreateInfo binfo = {};
		binfo.size = ARENA_CHUNK_SIZE;
		vmaCreateVirtualBlock(&binfo, &c.block);
		c.address = 0;
		if(vkGlobals.rayQuery){
			VkBufferDeviceAddressInfo ainfo = { VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO };
			ainfo.buffer = c.buffer;
			c.address = vkGetBufferDeviceAddress(vkGlobals.device, &ainfo);
		}
		arenaChunks = rwResizeT(ArenaChunk, arenaChunks, numArenaChunks+1, MEMDUR_EVENT | ID_DRIVER);
		i = numArenaChunks++;
		arenaChunks[i] = c;
		if(vmaVirtualAllocate(c.block, &info, &buf->range, &offset) != VK_SUCCESS)
			return 0;
	}
	buf->buffer = arenaChunks[i].buffer;
	buf->chunk = i;
	buf->offset = (uint32)((offset + stride-1)/stride*stride);
	return 1;
}

// buffers still in a chunk are leaks, the device goes away with them
void
destroyBufferArena(void)
{
	int32 n = 0;
	for(int32 i = 0; i < numArenaChunks; i++){
		ArenaChunk *c = &arenaChunks[i];
		if(!vmaIsVirtualBlockEmpty(c->block)){
			vmaClearVirtualBlock(c->block);
			n++;
		}
		vmaDestroyVirtualBlock(c->block);
		vmaDestroyBuffer(vkGlobals.allocator, c->buffer, c->alloc);
	}
	if(n)
		fprintf(stderr, "vk: %d buffer chunks still in use at shutdown, geometry not destroyed\n", n);
	rwFree(arenaChunks);
	arenaChunks = nil;
	numArenaChunks = 0;
}

void
createBuffer(VkBuf *buf, uint32 size, uint32 stride, VkBufferUsageFlags usage)
{
	buf->alloc = nil;
	buf->range = VK_NULL_HANDLE;
	buf->chunk = -1;
	buf->offset = 0;
	buf->size = size;
	if(stride == 0)
		stride = 1;
	if(size <= ARENA_CHUNK_SIZE/4 && allocArena(buf, size, stride))
		return;
	buf->chunk = -1;
	if(!createOwnBuffer(&buf->buffer, &buf->alloc, size, usage)){
		buf->buffer = VK_NULL_HANDLE;
		buf->alloc = nil;
		buf->size = 0;
	}
}

VkDeviceAddress
getBufferAddress(VkBuf *buf)
{
	if(buf->chunk >= 0)
		return arenaChunks[buf->chunk].address + buf->offset;
	VkBufferDeviceAddressInfo info = { VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO };
	info.buffer = buf->buffer;
	return vkGetBufferDeviceAddress(vkGlobals.device, &info) + buf->offset;
}

// queued, the copy goes out before the frame's commands
void
uploadBuffer(VkBuf *buf, void *data, uint32 size)
{
	if(buf->buffer == VK_NULL_HANDLE || size == 0)
		return;
	assert(size <= buf->size);

	VkBuffer staging;
	VkDeviceSize offset;
	VmaAllocation alloc;
	uint8 *dst = allocStaging(size, 4, 0, &staging, &offset, &alloc);
	if(dst == nil)
		return;
	memcpy(dst, data, size);
	queueBufferUpload(buf->buffer, buf->offset, staging, alloc, offset, size);
}

static void
destroyBufferCB(void *arg)
{
	VkBuf *buf = (VkBuf*)arg;
	if(buf->chunk >= 0)
		vmaVirtualFree(arenaChunks[buf->chunk].block, buf->range);
	else
		vmaDestroyBuffer(vkGlobals.allocator, buf->buffer, buf->alloc);
	rwFree(buf);
}

void
deleteBuffer(VkBuf *buf)
{
	if(buf->buffer == VK_NULL_HANDLE)
		return;
	// device is gone after Engine::stop, it took the buffer with it
	if(vkGlobals.device == VK_NULL_HANDLE){
		buf->buffer = VK_NULL_HANDLE;
		buf->alloc = nil;
		buf->size = 0;
		return;
	}
	// between frames its upload would go out after the frame that frees it
	if(!vkGlobals.frameStarted)
		cancelBufferUploads(buf->buffer, buf->offset, buf->size);
	// the gpu may still read it this frame
	VkBuf *old = rwNewT(VkBuf, 1, MEMDUR_EVENT | ID_DRIVER);
	*old = *buf;
	deferDestroy(destroyBufferCB, old);
	buf->buffer = VK_NULL_HANDLE;
	buf->alloc = nil;
	buf->size = 0;
}

/*
 * vertex input
 */

static void
bindVertexInput(void)
{
	dc->bindSerial = recordSerial;
	streamBindVertexBuffers(0, dc->bindNum, dc->bindBufs, dc->bindOffsets);
	streamBindIndexBuffer(dc->bindIbo, 0);
}

void
buildVertexLayout(InstanceDataHeader *header)
{
	VertexLayout *l = &getVkHeader(header)->layout;
	bool hasNormal = false;
	int n = 0;

	memset(l, 0, sizeof(*l));
	l->bindings[0].binding = 0;
	l->bindings[0].stride = header->numAttribs ? header->attribDesc[0].stride : 0;
	l->bindings[0].inputRate = VK_VERTEX_INPUT_RATE_VERTEX;
	l->numBindings = 1;
	AttribDesc *a;
	for(a = header->attribDesc; a != &header->attribDesc[header->numAttribs]; a++){
		l->attribs[n].location = a->index;
		l->attribs[n].binding = 0;
		l->attribs[n].format = (VkFormat)a->format;
		l->attribs[n].offset = a->offset;
		n++;
		if(a->index == ATTRIB_NORMAL)
			hasNormal = true;
	}
	// a missing normal stream reads zero as in d3d
	if(!hasNormal){
		l->bindings[1].binding = 1;
		l->bindings[1].stride = 0;
		l->bindings[1].inputRate = VK_VERTEX_INPUT_RATE_VERTEX;
		l->numBindings = 2;
		l->attribs[n].location = ATTRIB_NORMAL;
		l->attribs[n].binding = 1;
		l->attribs[n].format = VK_FORMAT_R32G32B32_SFLOAT;
		l->attribs[n].offset = 0;
		n++;
	}
	l->numAttribs = n;
	hashVertexLayout(l);
}

void
resetVertexInput(void)
{
	dc->bindSerial = 0;
}

void
setupVertexInput(InstanceDataHeader *header)
{
	VertexLayout *l = &getVkHeader(header)->layout;
	if(l->hash == 0)
		buildVertexLayout(header);	// header not made by our instance callbacks
	bool32 dirty = setVertexLayoutCached(l);
	setPrimitiveTopology((VkPrimitiveTopology)header->primType);
	assert(l->bindings[0].stride == 0 || getVkHeader(header)->vbo.offset % l->bindings[0].stride == 0);
	dc->vertexBase = l->bindings[0].stride ? getVkHeader(header)->vbo.offset/l->bindings[0].stride : 0;
	dc->indexBase = getVkHeader(header)->ibo.offset/2;

	VkBuffer vbo = getVkHeader(header)->vbo.buffer;
	VkBuffer nrm = l->numBindings > 1 ? getZeroBuffer() : VK_NULL_HANDLE;
	if(!dirty && dc->bindSerial == recordSerial && dc->bindNum == l->numBindings &&
	   dc->bindBufs[0] == vbo && dc->bindBufs[1] == nrm && dc->bindIbo == getVkHeader(header)->ibo.buffer)
		return;
	dc->bindBufs[0] = vbo;
	dc->bindBufs[1] = nrm;
	dc->bindOffsets[0] = 0;
	dc->bindOffsets[1] = 0;
	dc->bindNum = l->numBindings;
	dc->bindIbo = getVkHeader(header)->ibo.buffer;
	bindVertexInput();
}

// as setupVertexInput without a header, the draws' first index and vertex are their own
void
setupVertexInputRaw(const VertexLayout *l, VkBuffer vbo, VkBuffer ibo, uint32 primType)
{
	bool32 dirty = setVertexLayoutCached(l);
	setPrimitiveTopology((VkPrimitiveTopology)primType);
	dc->vertexBase = 0;
	dc->indexBase = 0;
	VkBuffer nrm = l->numBindings > 1 ? getZeroBuffer() : VK_NULL_HANDLE;
	if(!dirty && dc->bindSerial == recordSerial && dc->bindNum == l->numBindings &&
	   dc->bindBufs[0] == vbo && dc->bindBufs[1] == nrm && dc->bindIbo == ibo)
		return;
	dc->bindBufs[0] = vbo;
	dc->bindBufs[1] = nrm;
	dc->bindOffsets[0] = 0;
	dc->bindOffsets[1] = 0;
	dc->bindNum = l->numBindings;
	dc->bindIbo = ibo;
	bindVertexInput();
}

void
teardownVertexInput(InstanceDataHeader *header)
{
	// nothing, bindings are replaced by the next setup
}

/*
 * drawing
 */

void
drawInst_simple(InstanceDataHeader *header, InstanceData *inst)
{
	bindPipeline(dc->curShader);
	flushUniforms();
	if(dc->bindSerial != recordSerial)
		bindVertexInput();
	if(dc->patchDraw){
		// the patches' indices for this draw, the mesh's after it
		InstanceDataHeaderVk *h = getVkHeader(header);
		uint32 m = inst - header->inst;
		streamBindIndexBuffer(h->pnIbo.buffer, 0);
		streamDrawIndexed(h->pnOffsets[m+1] - h->pnOffsets[m], h->pnIbo.offset/2 + h->pnOffsets[m], dc->vertexBase);
		streamBindIndexBuffer(dc->bindIbo, 0);
		return;
	}
	if(dc->batchRecord)
		bindBatchSet();
	streamDrawIndexed(inst->numIndex, dc->indexBase + inst->offset/2, dc->vertexBase, dc->batchRecord ? dc->batchRecord-1 : 0);
}

// emulate ps2 alpha test FB_ONLY: failed alpha writes to frame but not depth buffer
static void
drawInst_GSemu(InstanceDataHeader *header, InstanceData *inst)
{
	uint32 hasAlpha;
	int alphafunc, alpharef, gsalpharef;
	int zwrite;
	hasAlpha = getAlphaBlend();
	if(hasAlpha){
		zwrite = rw::GetRenderState(rw::ZWRITEENABLE);
		alphafunc = rw::GetRenderState(rw::ALPHATESTFUNC);
		if(zwrite){
			alpharef = rw::GetRenderState(rw::ALPHATESTREF);
			gsalpharef = rw::GetRenderState(rw::GSALPHATESTREF);

			SetRenderState(rw::ALPHATESTFUNC, rw::ALPHAGREATEREQUAL);
			SetRenderState(rw::ALPHATESTREF, gsalpharef);
			drawInst_simple(header, inst);
			SetRenderState(rw::ALPHATESTFUNC, rw::ALPHALESS);
			SetRenderState(rw::ZWRITEENABLE, 0);
			drawInst_simple(header, inst);
			SetRenderState(rw::ZWRITEENABLE, 1);
			SetRenderState(rw::ALPHATESTFUNC, alphafunc);
			SetRenderState(rw::ALPHATESTREF, alpharef);
		}else{
			SetRenderState(rw::ALPHATESTFUNC, rw::ALPHAALWAYS);
			drawInst_simple(header, inst);
			SetRenderState(rw::ALPHATESTFUNC, alphafunc);
		}
	}else
		drawInst_simple(header, inst);
}

void
drawInst(InstanceDataHeader *header, InstanceData *inst)
{
	if(rw::GetRenderState(rw::GSALPHATEST))
		drawInst_GSemu(header, inst);
	else
		drawInst_simple(header, inst);
}

/*
 * curved triangles
 */

static Camera *tessCamera;
static float32 tessMaxFactor;
static float32 tessErrorPixels;
static float32 tessFadeStart;
static float32 tessFadeEnd;

bool32
tessellationSupported(void)
{
	return vkGlobals.tessellation;
}

void
setTessellation(Camera *camera, float32 maxFactor, float32 errorPixels, float32 fadeStart, float32 fadeEnd)
{
	tessCamera = vkGlobals.tessellation && maxFactor > 1.0f && fadeEnd > fadeStart ? camera : nil;
	tessMaxFactor = maxFactor;
	tessErrorPixels = errorPixels > MIN_TESS_ERROR_PIXELS ? errorPixels : MIN_TESS_ERROR_PIXELS;
	tessFadeStart = fadeStart;
	tessFadeEnd = fadeEnd;
}

bool32
setupTessellation(Atomic *atomic, InstanceDataHeader *header)
{
	Camera *cam = currentCamera();
	if(tessCamera == nil || cam != tessCamera || cam->frameBuffer == nil)
		return 0;
	// optimisation: what's further away is drawn as it is
	Sphere *s = atomic->getWorldBoundingSphere();
	V3d d = sub(s->center, cam->getFrame()->getLTM()->pos);
	float32 dist = length(d) - s->radius;
	float32 t = (tessFadeEnd - dist)/(tessFadeEnd - tessFadeStart);
	if(t <= 0.0f || !getPatches(header))
		return 0;
	if(t > 1.0f)
		t = 1.0f;
	// fades to flat triangles of factor 1, which the plain pipeline draws past the end
	float32 params[4];
	params[0] = 1.0f + (tessMaxFactor - 1.0f)*t;
	// pixels of a world unit at distance 1, over the error
	params[1] = fabsf(cam->devProj.up.y) * 0.5f * cam->frameBuffer->height / tessErrorPixels;
	params[2] = t;
	params[3] = 0.0f;
	setTessParams(params);
	return 1;
}

void
drawInstTess(InstanceDataHeader *header, InstanceData *inst)
{
	setPrimitiveTopology(VK_PRIMITIVE_TOPOLOGY_PATCH_LIST);
	dc->patchDraw = 1;
	drawInst(header, inst);
	dc->patchDraw = 0;
	setPrimitiveTopology((VkPrimitiveTopology)header->primType);
}

/*
 * object uniforms
 */

thread_local DrawSwaps drawSwaps = { nil, 0, nil, 0, -1, nil };
// what materialCB is asked for, and its last answer
static thread_local Atomic *swapAtomic;
static thread_local MaterialSwap lastSwap;

void
setSwapAtomic(Atomic *atomic)
{
	swapAtomic = atomic;
	lastSwap.material = nil;
}

// nil for the material's own
static const MaterialSwap*
findSwap(Material *m)
{
	for(int32 i = 0; i < drawSwaps.numMaterials; i++)
		if(drawSwaps.materials[i].material == m)
			return &drawSwaps.materials[i];
	if(drawSwaps.materialCB == nil || swapAtomic == nil)
		return nil;
	// optimisation: a mesh's texture, color and the rest are asked for one after another
	if(lastSwap.material != m){
		lastSwap.material = m;
		lastSwap.texture = m->texture;
		lastSwap.color = m->color;
		lastSwap.surfaceProps = m->surfaceProps;
		drawSwaps.materialCB(swapAtomic, &lastSwap);
	}
	return &lastSwap;
}

Texture*
drawTexture(Material *m)
{
	const MaterialSwap *swap = findSwap(m);
	return swap ? swap->texture : m->texture;
}

RGBA
drawColor(Material *m)
{
	const MaterialSwap *swap = findSwap(m);
	RGBA c = swap ? swap->color : m->color;
	if(drawSwaps.maxAlpha >= 0 && c.alpha > drawSwaps.maxAlpha)
		c.alpha = drawSwaps.maxAlpha;
	return c;
}

SurfaceProperties
drawSurfaceProps(Material *m)
{
	const MaterialSwap *swap = findSwap(m);
	return swap ? swap->surfaceProps : m->surfaceProps;
}

uint32
drawFlags(Geometry *geo)
{
	if(drawSwaps.maxAlpha >= 0)
		return geo->flags | Geometry::MODULATE;
	for(int32 i = 0; i < drawSwaps.numModulated; i++)
		if(drawSwaps.modulated[i] == geo)
			return geo->flags | Geometry::MODULATE;
	return geo->flags;
}

int32
lightingCB(Atomic *atomic)
{
	WorldLights lightData;
	Light *directionals[8];
	Light *locals[8];
	lightData.directionals = directionals;
	lightData.numDirectionals = 8;
	lightData.locals = locals;
	lightData.numLocals = 8;

	if(atomic->geometry->flags & rw::Geometry::LIGHT)
		currentWorld()->enumerateLights(atomic, &lightData);
	else
		memset(&lightData, 0, sizeof(lightData));
	return setLights(&lightData);
}

int32
lightingCB(void)
{
	WorldLights lightData;
	Light *directionals[8];
	Light *locals[8];
	lightData.directionals = directionals;
	lightData.numDirectionals = 8;
	lightData.locals = locals;
	lightData.numLocals = 8;

	currentWorld()->enumerateLights(&lightData);
	return setLights(&lightData);
}

void
defaultRenderCB(Atomic *atomic, InstanceDataHeader *header)
{
	Material *m;

	uint32 flags = drawFlags(atomic->geometry);
	setWorldMatrix(atomic->getFrame()->getLTM());
	int32 vsBits = lightingCB(atomic);

	setupVertexInput(header);

	InstanceData *inst = header->inst;
	int32 n = header->numMeshes;

	while(n--){
		m = inst->material;

		RGBA color = drawColor(m);
		setMaterial(flags, color, drawSurfaceProps(m));

		setTexture(0, drawTexture(m));

		rw::SetRenderState(VERTEXALPHA, inst->vertexAlpha || color.alpha != 0xFF);

		// fog and alpha ref are state uniforms, flushUniforms picks them up
		if((vsBits & VSLIGHT_MASK) == 0){
			if(getAlphaTest())
				dc->curShader = SHADER_DEFAULT;
			else
				dc->curShader = SHADER_DEFAULT_NOAT;
		}else{
			if(getAlphaTest())
				dc->curShader = SHADER_DEFAULT_FULLLIGHT;
			else
				dc->curShader = SHADER_DEFAULT_FULLLIGHT_NOAT;
		}

		drawInst(header, inst);
		inst++;
	}
	teardownVertexInput(header);
}

}
}

#endif
