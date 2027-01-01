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
#include "../rwanim.h"
#include "../rwplugins.h"
#include "vkskin.h"
#include "vkmotion.h"

#include <atomic>
#include <mutex>
#include <thread>
#include <vector>
#include "vkimmed.h"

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
// a fixed place for each, others read theirs while one is added
#define MAX_ARENA_CHUNKS 256
static ArenaChunk arenaChunks[MAX_ARENA_CHUNKS];
static std::mutex arenaLock;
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
	VkDeviceSize offset = 0;
	int32 i;
	std::lock_guard<std::mutex> l(arenaLock);
	for(i = numArenaChunks-1; i >= 0; i--)
		if(vmaVirtualAllocate(arenaChunks[i].block, &info, &buf->range, &offset) == VK_SUCCESS)
			break;
	if(i < 0){
		if(numArenaChunks >= MAX_ARENA_CHUNKS)
			return 0;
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
	uint64 hold;
	uint8 *dst = allocStaging(size, 4, &hold, &staging, &offset, &alloc);
	if(dst == nil)
		return;
	memcpy(dst, data, size);
	gpuUpload([buffer = buf->buffer, at = buf->offset, staging, alloc, offset, size, hold] {
		queueBufferUpload(buffer, at, staging, alloc, offset, size);
		releaseStaging(hold);
	});
}

static void
destroyBufferCB(void *arg)
{
	VkBuf *buf = (VkBuf*)arg;
	if(buf->chunk >= 0){
		std::lock_guard<std::mutex> l(arenaLock);
		vmaVirtualFree(arenaChunks[buf->chunk].block, buf->range);
	}else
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
	   dc->bindBufs[0] == vbo && dc->bindBufs[1] == nrm && dc->bindOffsets[1] == 0 && dc->bindIbo == getVkHeader(header)->ibo.buffer)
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
setupVertexInputRaw(const VertexLayout *l, VkBuffer vbo, VkBuffer ibo, uint32 primType, VkBuffer second, VkDeviceSize secondOffset)
{
	bool32 dirty = setVertexLayoutCached(l);
	setPrimitiveTopology((VkPrimitiveTopology)primType);
	dc->vertexBase = 0;
	dc->indexBase = 0;
	if(second == VK_NULL_HANDLE && l->numBindings > 1)
		second = getZeroBuffer();
	if(!dirty && dc->bindSerial == recordSerial && dc->bindNum == l->numBindings &&
	   dc->bindBufs[0] == vbo && dc->bindBufs[1] == second && dc->bindOffsets[1] == secondOffset && dc->bindIbo == ibo)
		return;
	dc->bindBufs[0] = vbo;
	dc->bindBufs[1] = second;
	dc->bindOffsets[0] = 0;
	dc->bindOffsets[1] = secondOffset;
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
	if(dc->batchRun){
		batchDrawRun();
		return;
	}
	streamDrawIndexed(inst->numIndex, dc->indexBase + inst->offset/2, dc->vertexBase);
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
setupTessellation(const DrawItem *item, InstanceDataHeader *header)
{
	Camera *cam = currentCamera();
	if(tessCamera == nil || !isCurrentCamera(tessCamera) || cam->frameBuffer == nil)
		return 0;
	// optimisation: what's further away is drawn as it is
	const Sphere *s = &item->sphere;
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
int32 (*atomicAlphaCB)(Atomic *atomic);
static thread_local int32 swapAlpha = -1;

void
setSwapAtomic(Atomic *atomic)
{
	swapAtomic = atomic;
	lastSwap.material = nil;
	swapAlpha = atomic && atomicAlphaCB ? atomicAlphaCB(atomic) : -1;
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
	if(swapAlpha >= 0)
		c.alpha = swapAlpha;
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
	if(drawSwaps.maxAlpha >= 0 || swapAlpha >= 0)
		return geo->flags | Geometry::MODULATE;
	for(int32 i = 0; i < drawSwaps.numModulated; i++)
		if(drawSwaps.modulated[i] == geo)
			return geo->flags | Geometry::MODULATE;
	return geo->flags;
}

static void
takeLights(LightSet *lights, Atomic *atomic)
{
	WorldLights lightData;
	Light *directionals[8];
	Light *locals[8];
	lightData.directionals = directionals;
	lightData.numDirectionals = 8;
	lightData.locals = locals;
	lightData.numLocals = 8;

	// all of the world's for im3d
	if(atomic == nil)
		currentWorld()->enumerateLights(&lightData);
	else if(atomic->geometry->flags & rw::Geometry::LIGHT)
		currentWorld()->enumerateLights(atomic, &lightData);
	else
		memset(&lightData, 0, sizeof(lightData));
	convLights(lights, &lightData);
}

void
takeAtomic(DrawItem *item, ObjPipeline *pipe, Atomic *atomic, InstanceDataHeader *header, DrawMesh *meshes,
	LightSet *lights, Matrix *bones)
{
	Geometry *geo = atomic->geometry;
	memset(item, 0, sizeof(*item));
	item->geometry = geo;
	item->header = header;
	item->pipeline = pipe;
	item->world = *atomic->getFrame()->getLTM();
	item->sphere = *atomic->getWorldBoundingSphere();
	item->matfx = MatFX::getEffects(atomic) != 0;
	setSwapAtomic(atomic);
	item->flags = drawFlags(geo);
	for(uint32 i = 0; i < header->numMeshes; i++){
		Material *m = header->inst[i].material;
		meshes[i].texture = drawTexture(m);
		meshes[i].color = drawColor(m);
		meshes[i].surfaceProps = drawSurfaceProps(m);
	}
	setSwapAtomic(nil);
	item->meshes = meshes;
	if(lights){
		takeLights(lights, atomic);
		item->lights = lights;
	}
	if(bones && pipe->pluginID == ID_SKIN){
		item->numBones = computeSkinMatrices(atomic, bones);
		item->bones = bones;
	}
	if(pipe->takeCB)
		pipe->takeCB(atomic, item);
}

int32
lightingCB(const DrawItem *item)
{
	return setLights(item->lights);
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
defaultRenderCB(const DrawItem *item, InstanceDataHeader *header)
{
	uint32 flags = item->flags;
	setWorldMatrix(&item->world);
	int32 vsBits = lightingCB(item);
	if(batchDefault(item, header))
		return;

	setupVertexInput(header);

	InstanceData *inst = header->inst;
	int32 n = header->numMeshes;

	while(n--){
		const DrawMesh *mesh = drawMesh(item, header, inst);
		setMaterial(flags, mesh->color, mesh->surfaceProps);

		setTexture(0, mesh->texture);

		rw::SetRenderState(VERTEXALPHA, inst->vertexAlpha || mesh->color.alpha != 0xFF);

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

/*
 * lists
 */

// the render states a list's item is drawn with. the texture stages and vertex alpha are each draw's
struct DrawState
{
	uint32 srcblend, destblend;
	uint32 zwrite, ztest;
	uint32 cullmode;
	uint32 fogEnable;
	uint32 vertexAlpha;
	uint32 alphaFunc;
	uint32 gsalpha, gsalpharef;
	uint32 stencil[8];
	uint32 stencilBackZFail;	// setStencilBackZFail's, a VkStencilOp
	float32 alphaRef;
	RGBAf fogColor;
	bool32 farDepth;
	uint32 shadingRate;
};

struct ImDraw
{
	void *vertices;
	int32 numVertices;
	uint32 flags;
	PrimitiveType primType;
	void *indices;
	int32 numIndices;	// none without indices
	bool32 is2D;
	Shader *shader;	// im3dOverrideShader, im2dOverrideShader
	RwRasterStateCache texture;
	Texture *texture1;	// stage 1, its raster is looked at when it's drawn
	// listCall's, instead of all that's to draw
	void (*call)(const void *data);
	void *data;
	RGBA color;
	SurfaceProperties surfaceProps;
};

#define LIST_CHUNK_SIZE (256*1024)

struct DrawList
{
	DrawContext context;
	DrawContext *prev;
	std::thread::id mainThread;
	bool32 worker;	// it's filled by another thread
	std::vector<DrawItem> items;
	std::vector<DrawState> states;
	const LightSet *lastLights;
	DrawItem im;	// the last im3DTransform
	ImDraw imDraw;
	// optimisation: im2d triangles drawn one after another with the same states are one draw
	std::vector<Im2DVertex> vertices2D;
	std::vector<uint16> indices2D;
	ImDraw im2D;	// theirs, none without indices
	int32 state2D;
	Texture *texture1;
	// what the items point to, chunks are kept
	std::vector<uint8*> chunks;
	int32 numChunks;	// used, the last one up to chunkPos
	uint32 chunkPos;
	std::vector<uint8*> big;
};

static void*
listAlloc(DrawList *list, uint32 size)
{
	size = (size + 15) & ~15u;
	if(size > LIST_CHUNK_SIZE){
		uint8 *p = (uint8*)malloc(size);
		list->big.push_back(p);
		return p;
	}
	if(list->numChunks == 0 || list->chunkPos + size > LIST_CHUNK_SIZE){
		if(list->numChunks == (int32)list->chunks.size())
			list->chunks.push_back((uint8*)malloc(LIST_CHUNK_SIZE));
		list->numChunks++;
		list->chunkPos = 0;
	}
	void *p = list->chunks[list->numChunks-1] + list->chunkPos;
	list->chunkPos += size;
	return p;
}

static void
clearList(DrawList *list)
{
	for(uint8 *p : list->big)
		free(p);
	list->big.clear();
	list->items.clear();
	list->states.clear();
	list->vertices2D.clear();
	list->indices2D.clear();
	list->texture1 = nil;
	list->lastLights = nil;
	list->numChunks = 0;
	list->chunkPos = 0;
}

DrawList*
createDrawList(void)
{
	return new DrawList();
}

void
destroyDrawList(DrawList *list)
{
	if(list == nil)
		return;
	clearList(list);
	for(uint8 *p : list->chunks)
		free(p);
	delete list;
}

void
openList(DrawList *list, World *world, Camera *camera)
{
	assert(!inPart());
	clearList(list);
	list->context = *dc;
	list->context.list = list;
	list->context.batch = nil;
	list->context.camera = camera ? camera : currentCamera();
	list->context.world = world ? world : currentWorld();
	list->mainThread = std::this_thread::get_id();
}

void
beginList(DrawList *list)
{
	assert(dc != &list->context);
	list->prev = dc;
	list->worker = std::this_thread::get_id() != list->mainThread;
	dc = &list->context;
}

static void flushList2D(DrawList *list);

DrawContext*
listPrev(const DrawList *list)
{
	return list->prev;
}

void
endList(DrawList *list)
{
	assert(dc == &list->context);
	flushList2D(list);
	dc = list->prev;
}

bool32
inList(void)
{
	return dc->list != nil;
}

bool32
inWorkerList(void)
{
	return dc->list && dc->list->worker;
}

int32
listLength(DrawList *list)
{
	flushList2D(list);
	return (int32)list->items.size();
}

const DrawItem*
listItem(const DrawList *list, int32 i)
{
	const DrawItem *item = &list->items[i];
	return item->geometry ? item : nil;
}

static void
getState(DrawState *s)
{
	const RwStateCache *c = &dc->rwStateCache;
	s->srcblend = c->srcblend;
	s->destblend = c->destblend;
	s->zwrite = c->zwrite;
	s->ztest = c->ztest;
	s->cullmode = c->cullmode;
	s->fogEnable = c->fogEnable;
	s->vertexAlpha = c->vertexAlpha;
	s->alphaFunc = c->alphaFunc;
	s->gsalpha = c->gsalpha;
	s->gsalpharef = c->gsalpharef;
	s->stencil[0] = c->stencilenable;
	s->stencil[1] = c->stencilfail;
	s->stencil[2] = c->stencilzfail;
	s->stencil[3] = c->stencilpass;
	s->stencil[4] = c->stencilfunc;
	s->stencil[5] = c->stencilref;
	s->stencil[6] = c->stencilmask;
	s->stencil[7] = c->stencilwritemask;
	s->stencilBackZFail = dc->curDynState.stencilBackZFail;
	s->alphaRef = dc->alphaRef;
	s->fogColor = dc->uniformState.fogColor;
	s->farDepth = dc->farDepth;
	s->shadingRate = dc->curDynState.shadingRate;
}

static void
setState(const DrawState *s)
{
	static const int32 stencil[8] = { STENCILENABLE, STENCILFAIL, STENCILZFAIL, STENCILPASS, STENCILFUNCTION,
		STENCILFUNCTIONREF, STENCILFUNCTIONMASK, STENCILFUNCTIONWRITEMASK };
	DrawState cur;
	getState(&cur);
	// most of them do nothing when it's the same
	SetRenderState(SRCBLEND, s->srcblend);
	SetRenderState(DESTBLEND, s->destblend);
	SetRenderState(ZWRITEENABLE, s->zwrite);
	SetRenderState(ZTESTENABLE, s->ztest);
	SetRenderState(CULLMODE, s->cullmode);
	SetRenderState(FOGENABLE, s->fogEnable);
	SetRenderState(VERTEXALPHA, s->vertexAlpha);
	SetRenderState(ALPHATESTFUNC, s->alphaFunc);
	SetRenderState(GSALPHATEST, s->gsalpha);
	SetRenderState(GSALPHATESTREF, s->gsalpharef);
	for(int32 i = 0; i < 8; i++)
		if(cur.stencil[i] != s->stencil[i])
			SetRenderState(stencil[i], s->stencil[i]);
	// STENCILZFAIL sets it too
	dc->curDynState.stencilBackZFail = (VkStencilOp)s->stencilBackZFail;
	if(dc->alphaRef != s->alphaRef){
		dc->alphaRef = s->alphaRef;
		dc->stateDirty = 1;
	}
	if(memcmp(&cur.fogColor, &s->fogColor, sizeof(RGBAf)) != 0){
		dc->uniformState.fogColor = s->fogColor;
		dc->stateDirty = 1;
	}
	if(cur.farDepth != s->farDepth)
		setFarDepth(s->farDepth);
	dc->curDynState.shadingRate = s->shadingRate;
}

static int32
listState(DrawList *list)
{
	DrawState s;
	getState(&s);
	if(list->states.empty() || memcmp(&s, &list->states.back(), sizeof(s)) != 0)
		list->states.push_back(s);
	return (int32)list->states.size()-1;
}

// the last draw's when they're the same
static const LightSet*
listLights(DrawList *list, const LightSet *l)
{
	const LightSet *last = list->lastLights;
	if(last && last->num == l->num && last->bits == l->bits &&
	   memcmp(&last->ambient, &l->ambient, sizeof(RGBAf)) == 0 &&
	   memcmp(last->params, l->params, l->num*sizeof(V4d)) == 0 &&
	   memcmp(last->position, l->position, l->num*sizeof(V4d)) == 0 &&
	   memcmp(last->direction, l->direction, l->num*sizeof(V4d)) == 0 &&
	   memcmp(last->color, l->color, l->num*sizeof(RGBAf)) == 0)
		return last;
	LightSet *set = (LightSet*)listAlloc(list, sizeof(LightSet));
	*set = *l;
	list->lastLights = set;
	return set;
}

void
listAtomic(ObjPipeline *pipe, Atomic *atomic, InstanceDataHeader *header)
{
	DrawList *list = dc->list;
	flushList2D(list);
	DrawMesh *meshes = (DrawMesh*)listAlloc(list, header->numMeshes*sizeof(DrawMesh));
	Matrix *bones = nil;
	if(pipe->pluginID == ID_SKIN)
		bones = (Matrix*)listAlloc(list, MAXBONES*sizeof(Matrix));
	LightSet lights;
	list->items.emplace_back();
	DrawItem *item = &list->items.back();
	takeAtomic(item, pipe, atomic, header, meshes, &lights, bones);
	// what the skin doesn't have of the palette goes back
	if(bones)
		list->chunkPos -= (MAXBONES - item->numBones)*sizeof(Matrix);
	item->lights = listLights(list, &lights);
	item->state = listState(list);
	static thread_local DrawMotion motion;
	static thread_local Matrix lastBones[MAXBONES];
	if(takeMotion(atomic, item, &motion, lastBones)){
		DrawMotion *last = (DrawMotion*)listAlloc(list, sizeof(DrawMotion));
		*last = motion;
		if(motion.bones){
			Matrix *b = (Matrix*)listAlloc(list, item->numBones*sizeof(Matrix));
			memcpy((void*)b, motion.bones, item->numBones*sizeof(Matrix));
			last->bones = b;
		}
		item->last = last;
	}
}

void
listIm3DTransform(void *vertices, int32 numVertices, Matrix *world, uint32 flags)
{
	DrawList *list = dc->list;
	memset(&list->im, 0, sizeof(list->im));
	if(world)
		list->im.world = *world;
	else
		list->im.world.setIdentity();
	if(flags & im3d::LIGHTING){
		LightSet lights;
		takeLights(&lights, nil);
		list->im.lights = listLights(list, &lights);
	}
	ImDraw *im = &list->imDraw;
	memset((void*)im, 0, sizeof(*im));
	im->vertices = listAlloc(list, numVertices*sizeof(Im3DVertex));
	memcpy(im->vertices, vertices, numVertices*sizeof(Im3DVertex));
	im->numVertices = numVertices;
	im->flags = flags;
	im->shader = im3dOverrideShader;
	im->color = im3dMaterialColor;
	im->surfaceProps = im3dSurfaceProps;
}

void
listIm3DRender(PrimitiveType primType, void *indices, int32 numIndices)
{
	DrawList *list = dc->list;
	flushList2D(list);
	// as drawing it leaves them
	if((list->imDraw.flags & im3d::VERTEXUV) == 0)
		SetRenderStatePtr(TEXTURERASTER, nil);
	SetRenderState(VERTEXALPHA, !(list->imDraw.flags & im3d::ALLOPAQUE));
	ImDraw *im = (ImDraw*)listAlloc(list, sizeof(ImDraw));
	*im = list->imDraw;
	im->primType = primType;
	im->texture = dc->rwStateCache.texstage[0];
	im->texture1 = list->texture1;
	if(indices){
		im->indices = listAlloc(list, numIndices*sizeof(uint16));
		memcpy(im->indices, indices, numIndices*sizeof(uint16));
		im->numIndices = numIndices;
	}
	DrawItem item = list->im;
	item.im = im;
	item.state = listState(list);
	list->items.push_back(item);
}

void
listTexture1(Texture *tex)
{
	dc->list->texture1 = tex;
}

void
listCall(void (*call)(const void *data), const void *data, uint32 size)
{
	if(!inList()){
		call(data);
		return;
	}
	DrawList *list = dc->list;
	flushList2D(list);
	ImDraw *im = (ImDraw*)listAlloc(list, sizeof(ImDraw));
	memset((void*)im, 0, sizeof(*im));
	im->call = call;
	im->data = listAlloc(list, size);
	memcpy(im->data, data, size);
	im->texture = dc->rwStateCache.texstage[0];
	list->items.emplace_back();
	DrawItem *item = &list->items.back();
	memset((void*)item, 0, sizeof(*item));
	item->im = im;
	item->state = listState(list);
}

/*
 * the cameras in a list. they're drawn with copies, the game's can be somewhere else by then
 */

struct ListCamera
{
	Camera *cam;
	World *world;
	Matrix ltm;
	V2d viewWindow, viewOffset;
	float32 nearPlane, farPlane, fogPlane;
	float32 zScale, zShift;
	int32 projection;
	Raster *frameBuffer, *zBuffer;
};

struct CameraCopy
{
	const Camera *of;
	Camera *cam;
};
static std::vector<CameraCopy> cameraCopies;

static ListCamera
takeCamera(Camera *cam)
{
	ListCamera c;
	c.cam = cam;
	c.world = cam->world;
	c.ltm = *cam->getFrame()->getLTM();
	c.viewWindow = cam->viewWindow;
	c.viewOffset = cam->viewOffset;
	c.nearPlane = cam->nearPlane;
	c.farPlane = cam->farPlane;
	c.fogPlane = cam->fogPlane;
	c.zScale = cam->zScale;
	c.zShift = cam->zShift;
	c.projection = cam->projection;
	c.frameBuffer = cam->frameBuffer;
	c.zBuffer = cam->zBuffer;
	return c;
}

static Camera*
copyCamera(const ListCamera *c)
{
	Camera *cam = nil;
	for(const CameraCopy &copy : cameraCopies)
		if(copy.of == c->cam)
			cam = copy.cam;
	if(cam == nil){
		cam = Camera::create();
		cam->setFrame(Frame::create());
		cam->getFrame()->syncHierarchy();
		cameraCopies.push_back({ c->cam, cam });
	}
	cam->getFrame()->matrix = c->ltm;
	cam->getFrame()->ltm = c->ltm;
	cam->viewWindow = c->viewWindow;
	cam->viewOffset = c->viewOffset;
	cam->nearPlane = c->nearPlane;
	cam->farPlane = c->farPlane;
	cam->fogPlane = c->fogPlane;
	cam->zScale = c->zScale;
	cam->zShift = c->zShift;
	cam->projection = c->projection;
	cam->frameBuffer = c->frameBuffer;
	cam->zBuffer = c->zBuffer;
	return cam;
}

void
destroyListCameras(void)
{
	for(const CameraCopy &copy : cameraCopies){
		Frame *frame = copy.cam->getFrame();
		copy.cam->destroy();
		frame->destroy();
	}
	cameraCopies.clear();
}

bool32
isCurrentCamera(const Camera *cam)
{
	const Camera *cur = currentCamera();
	if(cur == cam)
		return 1;
	for(const CameraCopy &copy : cameraCopies)
		if(copy.cam == cur)
			return copy.of == cam;
	return 0;
}

void
listBeginUpdate(Camera *cam)
{
	dc->camera = cam;
	dc->world = cam->world;
	const ListCamera c = takeCamera(cam);
	later([c] {
		Camera *cam = copyCamera(&c);
		engine->currentCamera = cam;
		engine->currentWorld = c.world;
		engine->device.beginUpdate(cam);
	});
}

void
listEndUpdate(void)
{
	later([] { engine->device.endUpdate((Camera*)engine->currentCamera); });
}

void
listClearCamera(Camera *cam, RGBA *col, uint32 mode)
{
	const ListCamera c = takeCamera(cam);
	const RGBA color = *col;
	later([c, color, mode] {
		RGBA col = color;
		engine->device.clearCamera(copyCamera(&c), &col, mode);
	});
}

void
listRenderFast(Raster *raster, int32 x, int32 y)
{
	Raster *context = Raster::getCurrentContext();
	later([raster, context, x, y] {
		Raster::pushContext(context);
		engine->device.rasterRenderFast(raster, x, y);
		Raster::popContext();
	});
}

static void
listIm2D(DrawList *list, const ImDraw *draw, int32 state)
{
	ImDraw *im = (ImDraw*)listAlloc(list, sizeof(ImDraw));
	*im = *draw;
	im->vertices = listAlloc(list, im->numVertices*sizeof(Im2DVertex));
	memcpy(im->vertices, draw->vertices, im->numVertices*sizeof(Im2DVertex));
	if(im->numIndices){
		im->indices = listAlloc(list, im->numIndices*sizeof(uint16));
		memcpy(im->indices, draw->indices, im->numIndices*sizeof(uint16));
	}
	list->items.emplace_back();
	DrawItem *item = &list->items.back();
	memset(item, 0, sizeof(*item));
	item->im = im;
	item->state = state;
}

static void
flushList2D(DrawList *list)
{
	if(list->indices2D.empty())
		return;
	ImDraw im = list->im2D;
	im.vertices = list->vertices2D.data();
	im.numVertices = (int32)list->vertices2D.size();
	im.indices = list->indices2D.data();
	im.numIndices = (int32)list->indices2D.size();
	listIm2D(list, &im, list->state2D);
	list->vertices2D.clear();
	list->indices2D.clear();
}

void
listIm2DRender(PrimitiveType primType, void *vertices, int32 numVertices, void *indices, int32 numIndices)
{
	DrawList *list = dc->list;
	if(numVertices <= 0)
		return;
	ImDraw im;
	memset((void*)&im, 0, sizeof(im));
	im.is2D = 1;
	im.primType = primType;
	im.shader = im2dOverrideShader;
	im.texture = dc->rwStateCache.texstage[0];
	im.texture1 = list->texture1;
	int32 state = listState(list);
	if(primType != PRIMTYPETRILIST && primType != PRIMTYPETRISTRIP && primType != PRIMTYPETRIFAN){
		flushList2D(list);
		im.vertices = vertices;
		im.numVertices = numVertices;
		im.indices = indices;
		im.numIndices = numIndices;
		listIm2D(list, &im, state);
		return;
	}

	const RwRasterStateCache *a = &im.texture, *b = &list->im2D.texture;
	if(list->indices2D.empty() || state != list->state2D || im.shader != list->im2D.shader || im.texture1 != list->im2D.texture1 ||
	   a->raster != b->raster || a->filter != b->filter || a->addressingU != b->addressingU || a->addressingV != b->addressingV ||
	   list->vertices2D.size() + numVertices > 0xFFFF){
		flushList2D(list);
		im.primType = PRIMTYPETRILIST;
		list->im2D = im;
		list->state2D = state;
	}
	int32 base = (int32)list->vertices2D.size();
	Im2DVertex *verts = (Im2DVertex*)vertices;
	list->vertices2D.insert(list->vertices2D.end(), verts, verts + numVertices);
	const uint16 *ix = (const uint16*)indices;
	int32 count = indices ? numIndices : numVertices;
	for(int32 i = 0; i+2 < count; i += primType == PRIMTYPETRILIST ? 3 : 1){
		int32 tri[3] = { i, i+1, i+2 };
		if(primType == PRIMTYPETRISTRIP && i & 1){
			tri[0] = i+1;
			tri[1] = i;
		}else if(primType == PRIMTYPETRIFAN)
			tri[0] = 0;
		for(int32 j = 0; j < 3; j++)
			list->indices2D.push_back((uint16)(base + (ix ? ix[tri[j]] : tri[j])));
	}
}

static void
setImTextures(const ImDraw *im)
{
	SetRenderStatePtr(TEXTURERASTER, im->texture.raster);
	SetRenderState(TEXTUREFILTER, im->texture.filter);
	SetRenderState(TEXTUREADDRESSU, im->texture.addressingU);
	SetRenderState(TEXTUREADDRESSV, im->texture.addressingV);
	if(im->texture1)
		setTexture(1, im->texture1);
}

static void
drawIm2D(const DrawItem *item)
{
	const ImDraw *im = item->im;
	Shader *shader = im2dOverrideShader;
	im2dOverrideShader = im->shader;
	setImTextures(im);
	if(im->indices)
		im2DRenderIndexedPrimitive(im->primType, im->vertices, im->numVertices, im->indices, im->numIndices);
	else
		im2DRenderPrimitive(im->primType, im->vertices, im->numVertices);
	im2dOverrideShader = shader;
	if(im->texture1)
		setTexture(1, nil);
}

static void
drawIm3D(const DrawItem *item)
{
	const ImDraw *im = item->im;
	Shader *shader = im3dOverrideShader;
	im3dOverrideShader = im->shader;
	setImTextures(im);
	im3DTransformLit(im->vertices, im->numVertices, &item->world, im->flags, item->lights, im->color, im->surfaceProps);
	if(im->indices)
		im3DRenderIndexedPrimitive(im->primType, im->indices, im->numIndices);
	else
		im3DRenderPrimitive(im->primType);
	im3DEnd();
	im3dOverrideShader = shader;
	if(im->texture1)
		setTexture(1, nil);
}

struct ListRange
{
	DrawList *list;
	int32 first, last;
};

static void
drawListRange(const void *data)
{
	const ListRange *r = (const ListRange*)data;
	drawList(r->list, r->first, r->last);
}

void
drawList(DrawList *list, int32 first, int32 last)
{
	if(first >= last)
		return;
	assert(last <= listLength(list));
	if(inList()){
		ListRange r = { list, first, last };
		listCall(drawListRange, &r, sizeof(r));
		return;
	}
	DrawState saved;
	getState(&saved);
	int32 state = -1;
	for(int32 i = first; i < last; i++){
		const DrawItem *item = &list->items[i];
		// the im3d and the env maps' draws leave some changed
		if(item->state != state){
			state = item->state;
			setState(&list->states[state]);
		}
		if(item->geometry){
			item->pipeline->renderCB(item, item->header);
			if(item->last && dc->motion)
				addMotion(item);
		}else if(item->im->call){
			setImTextures(item->im);
			item->im->call(item->im->data);
			// it leaves what it likes
			state = -1;
		}else if(item->im->is2D)
			drawIm2D(item);
		else
			drawIm3D(item);
	}
	setState(&saved);
}

}
}

#endif
