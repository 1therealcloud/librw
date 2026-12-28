#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
#include <atomic>
#include <mutex>
#include <vector>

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
#include "vkimmed.h"
#include "vkpipe.h"

namespace rw {
namespace vk {

thread_local Shader *im2dOverrideShader;
thread_local Shader *im3dOverrideShader;

// immediate geometry is appended to per frame host visible ring buffers
// a full ring is replaced by a bigger one, the old one dies with the frame
static const uint32 IM_RING_VERTEX_SIZE = 4*1024*1024;
static const uint32 IM_RING_INDEX_SIZE = 1024*1024;

struct ImBuffer
{
	VkBuffer buffer;
	VmaAllocation alloc;
	uint8 *data;
	uint32 size;
};

struct ImRing
{
	VkBufferUsageFlags usage;
	uint32 size;	// a new buffer's, the other frames' may still be smaller
	uint32 offset;
	int32 frame;	// frame the offset belongs to
	ImBuffer bufs[VK_MAX_FRAMES];
};
static ImRing im2DVertexRing, im2DIndexRing;
static ImRing im3DVertexRing, im3DIndexRing;
// the parts' and the main thread's are in the same rings
static std::mutex ringLock;

// the layouts never change, hashed once instead of at every draw
static VertexLayout im2dLayout, im3dLayout;

static void
imLayoutInit(VertexLayout *l, const VkVertexInputBindingDescription *binding,
	const VkVertexInputAttributeDescription *attribs, int numAttribs)
{
	memset(l, 0, sizeof(*l));
	l->bindings[0] = *binding;
	l->numBindings = 1;
	memcpy(l->attribs, attribs, numAttribs*sizeof(*attribs));
	l->numAttribs = numAttribs;
	hashVertexLayout(l);
}

static void
imBufferCreate(ImBuffer *b, uint32 size, VkBufferUsageFlags usage)
{
	VkBufferCreateInfo bi = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
	bi.size = size;
	bi.usage = usage;
	bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
	VmaAllocationCreateInfo ai = {};
	ai.usage = VMA_MEMORY_USAGE_AUTO;
	ai.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
		VMA_ALLOCATION_CREATE_MAPPED_BIT;
	VmaAllocationInfo info;
	VkResult res = vmaCreateBuffer(vkGlobals.allocator, &bi, &ai, &b->buffer, &b->alloc, &info);
	assert(res == VK_SUCCESS);
	(void)res;
	b->data = (uint8*)info.pMappedData;
	b->size = size;
}

static void
imBufferDestroy(ImBuffer *b)
{
	if(b->buffer)
		vmaDestroyBuffer(vkGlobals.allocator, b->buffer, b->alloc);
	b->buffer = VK_NULL_HANDLE;
	b->alloc = nil;
	b->data = nil;
}

static void
imBufferDestroyDeferred(void *arg)
{
	imBufferDestroy((ImBuffer*)arg);
	rwFree(arg);
}

static void
imRingOpen(ImRing *ring, VkBufferUsageFlags usage, uint32 size)
{
	assert(vkGlobals.numFrames <= VK_MAX_FRAMES);
	ring->usage = usage;
	ring->size = size;
	ring->offset = 0;
	ring->frame = -1;
	for(int i = 0; i < vkGlobals.numFrames; i++)
		imBufferCreate(&ring->bufs[i], size, usage);
}

static void
imRingClose(ImRing *ring)
{
	for(int i = 0; i < VK_MAX_FRAMES; i++)
		imBufferDestroy(&ring->bufs[i]);
}

// returns the buffer of the current frame and the byte offset the data went to
static VkBuffer
imRingUpload(ImRing *ring, void *data, uint32 len, uint32 align, uint32 *offset)
{
	int f = vkGlobals.frame;
	VkBuffer buffer;
	uint8 *dst;
	{
	std::lock_guard<std::mutex> l(ringLock);
	if(ring->frame != f){
		ring->frame = f;
		ring->offset = 0;
	}
	ImBuffer *b = &ring->bufs[f];
	uint32 off = (ring->offset + align-1)/align*align;
	if(off + len > b->size){
		// the gpu may still read the old buffer this frame
		ImBuffer *old = rwNewT(ImBuffer, 1, MEMDUR_EVENT);
		*old = *b;
		deferDestroy(imBufferDestroyDeferred, old);
		// it grows, else a frame that needs more makes a new buffer each time it fills
		// another frame's buffer that did already gives the size
		if(ring->size == b->size || len > ring->size)
			ring->size = len > ring->size ? len*2 : ring->size*2;
		imBufferCreate(b, ring->size, ring->usage);
		off = 0;
	}
	ring->offset = off + len;
	buffer = b->buffer;
	dst = b->data + off;
	*offset = off;
	}
	// a buffer that's replaced meanwhile lives as long as the frame
	if(len)
		memcpy(dst, data, len);
	return buffer;
}

static VkPrimitiveTopology primTypeMap[] = {
	VK_PRIMITIVE_TOPOLOGY_POINT_LIST,	// invalid
	VK_PRIMITIVE_TOPOLOGY_LINE_LIST,
	VK_PRIMITIVE_TOPOLOGY_LINE_STRIP,
	VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
	VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP,
	VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN,
	VK_PRIMITIVE_TOPOLOGY_POINT_LIST
};

// metal has no fans, moltenvk makes them of triangles only where the pipeline's own topology is one, ours is dynamic
#if defined(__APPLE__)
#define FANS_AS_LISTS
#endif

#ifdef FANS_AS_LISTS
static thread_local std::vector<uint16> fanIndices;

// a fan of numIndices (of indices, nil for plain vertices) as a triangle list, the provoking vertices stay
static int32
fanToList(const uint16 *indices, int32 numIndices)
{
	fanIndices.clear();
	for(int32 i = 1; i+1 < numIndices; i++){
		fanIndices.push_back(indices ? indices[i] : i);
		fanIndices.push_back(indices ? indices[i+1] : i+1);
		fanIndices.push_back(indices ? indices[0] : 0);
	}
	return (int32)fanIndices.size();
}
#endif

static VkVertexInputBindingDescription im2dBinding = {
	0, sizeof(Im2DVertex), VK_VERTEX_INPUT_RATE_VERTEX
};
static VkVertexInputAttributeDescription im2dAttribs[3] = {
	{ ATTRIB_POS,        0, VK_FORMAT_R32G32B32A32_SFLOAT, 0 },
	{ ATTRIB_COLOR,      0, VK_FORMAT_R8G8B8A8_UNORM,      offsetof(Im2DVertex, r) },
	{ ATTRIB_TEXCOORDS0, 0, VK_FORMAT_R32G32_SFLOAT,       offsetof(Im2DVertex, u) },
};

void
openIm2D(void)
{
	imRingOpen(&im2DIndexRing, VK_BUFFER_USAGE_INDEX_BUFFER_BIT, IM_RING_INDEX_SIZE);
	imRingOpen(&im2DVertexRing, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, IM_RING_VERTEX_SIZE);
	imLayoutInit(&im2dLayout, &im2dBinding, im2dAttribs, 3);
}

void
closeIm2D(void)
{
	imRingClose(&im2DIndexRing);
	imRingClose(&im2DVertexRing);
}

static thread_local Im2DVertex tmpprimbuf[3];
std::atomic<int32> im2dDrawCount;

void
im2DRenderLine(void *vertices, int32 numVertices, int32 vert1, int32 vert2)
{
	Im2DVertex *verts = (Im2DVertex*)vertices;
	tmpprimbuf[0] = verts[vert1];
	tmpprimbuf[1] = verts[vert2];
	im2DRenderPrimitive(PRIMTYPELINELIST, tmpprimbuf, 2);
}

void
im2DRenderTriangle(void *vertices, int32 numVertices, int32 vert1, int32 vert2, int32 vert3)
{
	Im2DVertex *verts = (Im2DVertex*)vertices;
	tmpprimbuf[0] = verts[vert1];
	tmpprimbuf[1] = verts[vert2];
	tmpprimbuf[2] = verts[vert3];
	im2DRenderPrimitive(PRIMTYPETRILIST, tmpprimbuf, 3);
}

static void
im2DSetXform(void)
{
	float32 xform[4];
	Camera *cam;
	cam = currentCamera();
	// gl clip space as gl3, the shader converts to vulkan's
	xform[0] = 2.0f/cam->frameBuffer->width;
	xform[1] = -2.0f/cam->frameBuffer->height;
	xform[2] = -1.0f;
	xform[3] = 1.0f;
	setUniform(U_XFORM, xform);
}

static void
im2DSetup(PrimitiveType primType)
{
	assert(!inList());
	// optimisation: only a new layout is set on the command buffer
	setVertexLayoutCached(&im2dLayout);
	resetVertexInput();
	setPrimitiveTopology(primTypeMap[primType]);
	bindPipeline(im2dOverrideShader ? im2dOverrideShader->id : SHADER_IM2D);
	im2DSetXform();
	flushUniforms();
}

void
im2DRenderPrimitive(PrimitiveType primType, void *vertices, int32 numVertices)
{
	if(inList()){
		listIm2DRender(primType, vertices, numVertices, nil, 0);
		return;
	}
#ifdef FANS_AS_LISTS
	if(primType == PRIMTYPETRIFAN){
		int32 numIndices = fanToList(nil, numVertices);
		if(numIndices)
			im2DRenderIndexedPrimitive(PRIMTYPETRILIST, vertices, numVertices, fanIndices.data(), numIndices);
		return;
	}
#endif
	uint32 vbase;
	VkBuffer vb = imRingUpload(&im2DVertexRing, vertices,
		numVertices*sizeof(Im2DVertex), sizeof(Im2DVertex), &vbase);

	im2DSetup(primType);
	im2dDrawCount.fetch_add(1, std::memory_order_relaxed);

	VkDeviceSize off = 0;
	streamBindVertexBuffers(0, 1, &vb, &off);
	streamDraw(numVertices, vbase/sizeof(Im2DVertex));
}

void
im2DRenderIndexedPrimitive(PrimitiveType primType,
	void *vertices, int32 numVertices,
	void *indices, int32 numIndices)
{
	if(inList()){
		listIm2DRender(primType, vertices, numVertices, indices, numIndices);
		return;
	}
#ifdef FANS_AS_LISTS
	if(primType == PRIMTYPETRIFAN){
		numIndices = fanToList((uint16*)indices, numIndices);
		if(numIndices == 0)
			return;
		indices = fanIndices.data();
		primType = PRIMTYPETRILIST;
	}
#endif
	uint32 ibase, vbase;
	VkBuffer ib = imRingUpload(&im2DIndexRing, indices, numIndices*2, 4, &ibase);
	VkBuffer vb = imRingUpload(&im2DVertexRing, vertices,
		numVertices*sizeof(Im2DVertex), sizeof(Im2DVertex), &vbase);

	im2DSetup(primType);
	im2dDrawCount.fetch_add(1, std::memory_order_relaxed);

	// indices are relative to the first vertex
	VkDeviceSize off = 0;
	streamBindVertexBuffers(0, 1, &vb, &off);
	streamBindIndexBuffer(ib, ibase);
	streamDrawIndexed(numIndices, 0, vbase/sizeof(Im2DVertex));
}

// Im3D

static VkVertexInputBindingDescription im3dBinding = {
	0, sizeof(Im3DVertex), VK_VERTEX_INPUT_RATE_VERTEX
};
static VkVertexInputAttributeDescription im3dAttribs[4] = {
	{ ATTRIB_POS,        0, VK_FORMAT_R32G32B32_SFLOAT, 0 },
	{ ATTRIB_NORMAL,     0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Im3DVertex, normal) },
	{ ATTRIB_COLOR,      0, VK_FORMAT_R8G8B8A8_UNORM,   offsetof(Im3DVertex, r) },
	{ ATTRIB_TEXCOORDS0, 0, VK_FORMAT_R32G32_SFLOAT,    offsetof(Im3DVertex, u) },
};
// the last im3DTransform's
static thread_local int32 num3DVertices;
static thread_local uint32 im3DFlags;
static thread_local int32 im3DShader;
static thread_local VkBuffer im3DVb;
static thread_local uint32 im3DVbase;

void
openIm3D(void)
{
	imRingOpen(&im3DIndexRing, VK_BUFFER_USAGE_INDEX_BUFFER_BIT, IM_RING_INDEX_SIZE);
	imRingOpen(&im3DVertexRing, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, IM_RING_VERTEX_SIZE);
	imLayoutInit(&im3dLayout, &im3dBinding, im3dAttribs, 4);
}

void
closeIm3D(void)
{
	imRingClose(&im3DIndexRing);
	imRingClose(&im3DVertexRing);
}

// settable by user - TOOD: make this less shit
thread_local RGBA im3dMaterialColor = { 255, 255, 255, 255 };
thread_local SurfaceProperties im3dSurfaceProps = { 1.0f, 1.0f, 1.0f };

void
im3DTransform(void *vertices, int32 numVertices, Matrix *world, uint32 flags)
{
	if(inList()){
		listIm3DTransform(vertices, numVertices, world, flags);
		return;
	}
	if(world == nil){
		static thread_local Matrix ident;
		ident.setIdentity();
		world = &ident;
	}
	if(flags & im3d::LIGHTING)
		lightingCB();
	im3DTransformLit(vertices, numVertices, world, flags, nil, im3dMaterialColor, im3dSurfaceProps);
}

void
im3DTransformLit(void *vertices, int32 numVertices, const Matrix *world, uint32 flags, const LightSet *lights,
	RGBA color, SurfaceProperties surfaceProps)
{
	setWorldMatrix(world);
	if(flags & im3d::LIGHTING){
		setMaterial(color, surfaceProps);
		if(lights)
			setLights(lights);
		im3DShader = SHADER_DEFAULT_FULLLIGHT;
	}else
		im3DShader = im3dOverrideShader ? im3dOverrideShader->id : SHADER_IM3D;

	if((flags & im3d::VERTEXUV) == 0)
		SetRenderStatePtr(TEXTURERASTER, nil);

	im3DVb = imRingUpload(&im3DVertexRing, vertices,
		numVertices*sizeof(Im3DVertex), sizeof(Im3DVertex), &im3DVbase);
	num3DVertices = numVertices;
	im3DFlags = flags;
}

// rw's d3d9 im3d submit node: vertex alpha on unless allopaque, and it stays set
static void
im3DSetup(PrimitiveType primType)
{
	SetRenderState(VERTEXALPHA, !(im3DFlags & im3d::ALLOPAQUE));
	// optimisation: only a new layout is set on the command buffer
	setVertexLayoutCached(&im3dLayout);
	resetVertexInput();
	setPrimitiveTopology(primTypeMap[primType]);
	bindPipeline(im3DShader);
	flushUniforms();
	// buffer starts at the vertices so plain and indexed draws both index from 0
	VkDeviceSize off = im3DVbase;
	streamBindVertexBuffers(0, 1, &im3DVb, &off);
}

void
im3DRenderPrimitive(PrimitiveType primType)
{
	if(inList()){
		listIm3DRender(primType, nil, 0);
		return;
	}
#ifdef FANS_AS_LISTS
	if(primType == PRIMTYPETRIFAN){
		int32 numIndices = fanToList(nil, num3DVertices);
		if(numIndices)
			im3DRenderIndexedPrimitive(PRIMTYPETRILIST, fanIndices.data(), numIndices);
		return;
	}
#endif
	im3DSetup(primType);
	streamDraw(num3DVertices, 0);
}

void
im3DRenderIndexedPrimitive(PrimitiveType primType, void *indices, int32 numIndices)
{
	if(inList()){
		listIm3DRender(primType, indices, numIndices);
		return;
	}
#ifdef FANS_AS_LISTS
	if(primType == PRIMTYPETRIFAN){
		numIndices = fanToList((uint16*)indices, numIndices);
		if(numIndices == 0)
			return;
		indices = fanIndices.data();
		primType = PRIMTYPETRILIST;
	}
#endif
	uint32 ibase;
	VkBuffer ib = imRingUpload(&im3DIndexRing, indices, numIndices*2, 4, &ibase);

	im3DSetup(primType);
	streamBindIndexBuffer(ib, ibase);
	streamDrawIndexed(numIndices, 0, 0);
}

void
im3DEnd(void)
{
}

}
}

#endif
