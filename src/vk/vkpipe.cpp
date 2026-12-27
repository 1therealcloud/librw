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
#include "vkshader.h"
#include "vkstate.h"
#include "vkpipe.h"
#include "vkrt.h"
#include "vkskin.h"
#include <vector>
#include <tracy/Tracy.hpp>

namespace rw {
namespace vk {

// TODO: make some of these things platform-independent

#ifdef RW_VULKAN

static void
freeHeader(InstanceDataHeader *header)
{
	rtReleaseHeader(header, 1);
	deleteBuffer(&getVkHeader(header)->ibo);
	deleteBuffer(&getVkHeader(header)->vbo);
	deleteBuffer(&getVkHeader(header)->pnIbo);
	rwFree(getVkHeader(header)->pnOffsets);
	batchFreeCache(header);
	rwFree(header->indexBuffer);
	rwFree(header->vertexBuffer);
	rwFree(header->attribDesc);
	rwFree(header->inst);
	rwFree(header);
}

void
freeInstanceData(Geometry *geometry)
{
	if(geometry->instData == nil ||
	   geometry->instData->platform != PLATFORM_VULKAN)
		return;
	InstanceDataHeader *header = (InstanceDataHeader*)geometry->instData;
	geometry->instData = nil;
	gpuDelete([header] { freeHeader(header); });
}

void*
destroyNativeData(void *object, int32, int32)
{
	freeInstanceData((Geometry*)object);
	return object;
}

static InstanceDataHeader*
instanceMesh(rw::ObjPipeline *rwpipe, Geometry *geo)
{
	InstanceDataHeader *header = rwNewT(InstanceDataHeaderVk, 1, MEMDUR_EVENT | ID_GEOMETRY);
	MeshHeader *meshh = geo->meshHeader;
	geo->instData = header;
	header->platform = PLATFORM_VULKAN;

	header->serialNumber = meshh->serialNum;
	header->numMeshes = meshh->numMeshes;
	header->primType = meshh->flags == 1 ? VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
	header->totalNumVertex = geo->numVertices;
	header->totalNumIndex = meshh->totalIndices;
	header->inst = rwNewT(InstanceData, header->numMeshes, MEMDUR_EVENT | ID_GEOMETRY);

	header->indexBuffer = rwNewT(uint16, header->totalNumIndex, MEMDUR_EVENT | ID_GEOMETRY);
	InstanceData *inst = header->inst;
	Mesh *mesh = meshh->getMeshes();
	uint32 offset = 0;
	for(uint32 i = 0; i < header->numMeshes; i++){
		findMinVertAndNumVertices(mesh->indices, mesh->numIndices,
		                          &inst->minVert, &inst->numVertices);
		assert(inst->minVert != 0xFFFFFFFF);
		inst->numIndex = mesh->numIndices;
		inst->material = mesh->material;
		inst->vertexAlpha = 0;
		inst->program = 0;
		inst->offset = offset;
		memcpy((uint8*)header->indexBuffer + inst->offset,
		       mesh->indices, inst->numIndex*2);
		offset += inst->numIndex*2;
		mesh++;
		inst++;
	}

	header->vertexBuffer = nil;
	header->numAttribs = 0;
	header->attribDesc = nil;
	memset(&getVkHeader(header)->ibo, 0, sizeof(VkBuf));
	memset(&getVkHeader(header)->vbo, 0, sizeof(VkBuf));
	memset(&getVkHeader(header)->layout, 0, sizeof(VertexLayout));
	memset(&getVkHeader(header)->pnIbo, 0, sizeof(VkBuf));
	getVkHeader(header)->pnOffsets = nil;
	getVkHeader(header)->pnState = 0;
	getVkHeader(header)->batch = nil;
	rtInitHeader(header);

	if(header->totalNumIndex){
		createBuffer(&getVkHeader(header)->ibo, header->totalNumIndex*2, 2,
			VK_BUFFER_USAGE_INDEX_BUFFER_BIT);
		uploadBuffer(&getVkHeader(header)->ibo, header->indexBuffer, header->totalNumIndex*2);
	}

	return header;
}

bool32
isInstanced(Geometry *geo)
{
	InstanceDataHeader *header = (InstanceDataHeader*)geo->instData;
	return header && header->serialNumber == geo->meshHeader->serialNum && !geo->lockedSinceInst;
}

static void
instance(rw::ObjPipeline *rwpipe, Atomic *atomic)
{
	ObjPipeline *pipe = (ObjPipeline*)rwpipe;
	Geometry *geo = atomic->geometry;
	// don't try to (re)instance native data
	if(geo->flags & Geometry::NATIVE)
		return;

	InstanceDataHeader *header = (InstanceDataHeader*)geo->instData;
	if(geo->instData){
		// Already have instanced data, so check if we have to reinstance
		assert(header->platform == PLATFORM_VULKAN);
		if(header->serialNumber != geo->meshHeader->serialNum){
			// Mesh changed, so reinstance everything
			freeInstanceData(geo);
		}
	}

	// no instance or complete reinstance
	if(geo->instData == nil){
		geo->instData = instanceMesh(rwpipe, geo);
		pipe->instanceCB(geo, (InstanceDataHeader*)geo->instData, 0);
	}else if(geo->lockedSinceInst)
		pipe->instanceCB(geo, (InstanceDataHeader*)geo->instData, 1);

	geo->lockedSinceInst = 0;
}

static void
uninstance(rw::ObjPipeline *rwpipe, Atomic *atomic)
{
	assert(0 && "can't uninstance");
}

static void
render(rw::ObjPipeline *rwpipe, Atomic *atomic)
{
	ObjPipeline *pipe = (ObjPipeline*)rwpipe;
	Geometry *geo = atomic->geometry;
	// a part can't upload, what wasn't instanced before it isn't drawn
	if(inPart() && !(geo->flags & Geometry::NATIVE) && !isInstanced(geo))
		return;
	pipe->instance(atomic);
	assert(geo->instData != nil);
	assert(geo->instData->platform == PLATFORM_VULKAN);
	if(pipe->renderCB == nil)
		return;
	InstanceDataHeader *header = (InstanceDataHeader*)geo->instData;
	if(inList()){
		listAtomic(pipe, atomic, header);
		return;
	}
	static thread_local std::vector<DrawMesh> meshes;
	static thread_local LightSet lights;
	static thread_local Matrix bones[MAXBONES];
	if(meshes.size() < header->numMeshes)
		meshes.resize(header->numMeshes);
	DrawItem item;
	takeAtomic(&item, pipe, atomic, header, meshes.data(), &lights, bones);
	pipe->renderCB(&item, header);
}

void
ObjPipeline::init(void)
{
	this->rw::ObjPipeline::init(PLATFORM_VULKAN);
	this->impl.instance = vk::instance;
	this->impl.uninstance = vk::uninstance;
	this->impl.render = vk::render;
	this->instanceCB = nil;
	this->uninstanceCB = nil;
	this->renderCB = nil;
	this->takeCB = nil;
}

ObjPipeline*
ObjPipeline::create(void)
{
	ObjPipeline *pipe = rwNewT(ObjPipeline, 1, MEMDUR_GLOBAL);
	pipe->init();
	return pipe;
}

void
defaultInstanceCB(Geometry *geo, InstanceDataHeader *header, bool32 reinstance)
{
	AttribDesc *attribs, *a;

	bool isPrelit = !!(geo->flags & Geometry::PRELIT);
	bool hasNormals = !!(geo->flags & Geometry::NORMALS);

	if(!reinstance){
		AttribDesc tmpAttribs[12];
		uint32 stride;

		//
		// Create attribute descriptions
		//
		a = tmpAttribs;
		stride = 0;

		// Positions
		a->index = ATTRIB_POS;
		a->format = VK_FORMAT_R32G32B32_SFLOAT;
		a->offset = stride;
		stride += 12;
		a++;

		// Normals
		// TODO: compress
		if(hasNormals){
			a->index = ATTRIB_NORMAL;
			a->format = VK_FORMAT_R32G32B32_SFLOAT;
			a->offset = stride;
			stride += 12;
			a++;
		}

		// Prelighting
		if(isPrelit){
			a->index = ATTRIB_COLOR;
			a->format = VK_FORMAT_R8G8B8A8_UNORM;
			a->offset = stride;
			stride += 4;
			a++;
		}

		// Texture coordinates
		for(int32 n = 0; n < geo->numTexCoordSets; n++){
			a->index = ATTRIB_TEXCOORDS0+n;
			a->format = VK_FORMAT_R32G32_SFLOAT;
			a->offset = stride;
			stride += 8;
			a++;
		}

		header->numAttribs = a - tmpAttribs;
		for(a = tmpAttribs; a != &tmpAttribs[header->numAttribs]; a++)
			a->stride = stride;
		header->attribDesc = rwNewT(AttribDesc, header->numAttribs, MEMDUR_EVENT | ID_GEOMETRY);
		memcpy(header->attribDesc, tmpAttribs,
		       header->numAttribs*sizeof(AttribDesc));
		buildVertexLayout(header);

		//
		// Allocate vertex buffer
		//
		header->vertexBuffer = rwNewT(uint8, header->totalNumVertex*stride, MEMDUR_EVENT | ID_GEOMETRY);
		assert(getVkHeader(header)->vbo.buffer == VK_NULL_HANDLE);
		createBuffer(&getVkHeader(header)->vbo, header->totalNumVertex*stride, stride,
			VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
	}

	attribs = header->attribDesc;

	//
	// Fill vertex buffer
	//

	uint8 *verts = header->vertexBuffer;

	// Positions
	if(!reinstance || geo->lockedSinceInst&Geometry::LOCKVERTICES){
		for(a = attribs; a->index != ATTRIB_POS; a++)
			;
		instV3d(VERT_FLOAT3, verts + a->offset,
			geo->morphTargets[0].vertices,
			header->totalNumVertex, a->stride);
	}

	// Normals
	if(hasNormals && (!reinstance || geo->lockedSinceInst&Geometry::LOCKNORMALS)){
		for(a = attribs; a->index != ATTRIB_NORMAL; a++)
			;
		instV3d(VERT_FLOAT3, verts + a->offset,
			geo->morphTargets[0].normals,
			header->totalNumVertex, a->stride);
	}

	// Prelighting
	if(isPrelit && (!reinstance || geo->lockedSinceInst&Geometry::LOCKPRELIGHT)){
		for(a = attribs; a->index != ATTRIB_COLOR; a++)
			;
		int n = header->numMeshes;
		InstanceData *inst = header->inst;
		while(n--){
			assert(inst->minVert != 0xFFFFFFFF);
			inst->vertexAlpha = instColor(VERT_RGBA,
				verts + a->offset + a->stride*inst->minVert,
				geo->colors + inst->minVert,
				inst->numVertices, a->stride);
			inst++;
		}
	}

	// Texture coordinates
	for(int32 n = 0; n < geo->numTexCoordSets; n++){
		if(!reinstance || geo->lockedSinceInst&(Geometry::LOCKTEXCOORDS<<n)){
			for(a = attribs; a->index != ATTRIB_TEXCOORDS0+n; a++)
				;
			instTexCoords(VERT_FLOAT2, verts + a->offset,
				geo->texCoords[n],
				header->totalNumVertex, a->stride);
		}
	}

	if(reinstance)
		uploadVertexBuffer(header, geo->lockedSinceInst&Geometry::LOCKVERTICES);
	else
		uploadBuffer(&getVkHeader(header)->vbo, header->vertexBuffer,
			header->totalNumVertex*attribs[0].stride);
}

// a reinstance may overwrite a buffer the gpu still reads,
// so make a fresh one and retire the old
void
uploadVertexBuffer(InstanceDataHeader *header, bool32 moved)
{
	uint32 size = header->totalNumVertex*header->attribDesc[0].stride;
	VkBuf vbo;
	createBuffer(&vbo, size, header->attribDesc[0].stride, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
	uploadBuffer(&vbo, header->vertexBuffer, size);
	gpuUpload([header, vbo, moved] {
		InstanceDataHeaderVk *h = getVkHeader(header);
		rtReleaseHeader(header, moved);
		deleteBuffer(&h->vbo);
		h->vbo = vbo;
		sceneMoveVertices();
		// the patches' neighbours go by the positions
		if(moved){
			deleteBuffer(&h->pnIbo);
			rwFree(h->pnOffsets);
			h->pnOffsets = nil;
			h->pnState = 0;
		}
	});
}

/*
 * pn triangle patches
 */

static uint32
hashKey(uint64 k)
{
	k ^= k >> 33;
	k *= 0xFF51AFD7ED558CCDULL;
	k ^= k >> 33;
	return (uint32)k;
}

// 0 and -0 are the same position
static uint32
floatBits(float32 f)
{
	uint32 u;
	if(f == 0.0f)
		return 0;
	memcpy(&u, &f, 4);
	return u;
}

static uint32
tableSize(uint32 n)
{
	uint32 size = 16;
	while(size < n*2)
		size *= 2;
	return size;
}

// for every vertex the first one at its position
static void
findPositions(InstanceDataHeader *header, AttribDesc *a, uint16 *pos)
{
	uint32 n = header->totalNumVertex;
	uint32 size = tableSize(n);
	int32 *table = rwNewT(int32, size, MEMDUR_FUNCTION | ID_DRIVER);
	memset(table, 0xFF, size*sizeof(int32));
	for(uint32 i = 0; i < n; i++){
		float32 *p = (float32*)(header->vertexBuffer + a->offset + i*a->stride);
		uint32 x = floatBits(p[0]), y = floatBits(p[1]), z = floatBits(p[2]);
		uint32 h = hashKey(((uint64)x<<32 | y) ^ (uint64)z*0x9E3779B97F4A7C15ULL) & (size-1);
		for(;;){
			int32 j = table[h];
			if(j < 0){
				table[h] = i;
				pos[i] = i;
				break;
			}
			float32 *q = (float32*)(header->vertexBuffer + a->offset + j*a->stride);
			if(floatBits(q[0]) == x && floatBits(q[1]) == y && floatBits(q[2]) == z){
				pos[i] = j;
				break;
			}
			h = (h+1) & (size-1);
		}
	}
	rwFree(table);
}

// the triangles of all meshes with their winding, without degenerates (also two vertices at one
// position, its other two edges would count twice on one), pos from findPositions
// first gets the first triangle of every mesh and the total after them
static uint32
collectTriangles(InstanceDataHeader *header, uint16 *pos, uint16 *tris, uint32 *first)
{
	bool32 strip = header->primType == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
	uint32 n = 0;
	for(uint32 m = 0; m < header->numMeshes; m++){
		InstanceData *inst = &header->inst[m];
		uint16 *idx = (uint16*)((uint8*)header->indexBuffer + inst->offset);
		uint32 num = strip ? (inst->numIndex > 2 ? inst->numIndex-2 : 0) : inst->numIndex/3;
		first[m] = n;
		for(uint32 i = 0; i < num; i++){
			uint16 t[3];
			if(strip){
				// every other one of a strip is turned around
				t[0] = idx[i + (i&1)];
				t[1] = idx[i + 1-(i&1)];
				t[2] = idx[i+2];
			}else{
				t[0] = idx[i*3];
				t[1] = idx[i*3+1];
				t[2] = idx[i*3+2];
			}
			if(t[0] == t[1] || t[1] == t[2] || t[0] == t[2])
				continue;
			if(t[0] >= header->totalNumVertex || t[1] >= header->totalNumVertex || t[2] >= header->totalNumVertex)
				continue;
			if(pos[t[0]] == pos[t[1]] || pos[t[1]] == pos[t[2]] || pos[t[0]] == pos[t[2]])
				continue;
			tris[n*3] = t[0];
			tris[n*3+1] = t[1];
			tris[n*3+2] = t[2];
			n++;
		}
	}
	first[header->numMeshes] = n;
	return n;
}

// an edge between two positions, the first two triangle edges on it (tri*3+edge) and how many
struct PnEdge
{
	uint32 a, b;
	int32 first, second;
	uint32 num;
};

static PnEdge*
findEdge(PnEdge *table, uint32 size, uint32 a, uint32 b)
{
	if(a > b){
		uint32 t = a;
		a = b;
		b = t;
	}
	uint32 h = hashKey((uint64)a<<32 | b) & (size-1);
	for(;;){
		PnEdge *e = &table[h];
		if(e->first < 0){
			e->a = a;
			e->b = b;
			return e;
		}
		if(e->a == a && e->b == b)
			return e;
		h = (h+1) & (size-1);
	}
}

// the patches' index buffer, pn-aen's layout (mcdonald and kilgard 2010) and the third vertices: the neighbour
// across an edge is the triangle with an edge between the same two positions, its vertices there may have other normals.
// only an edge of exactly two triangles has one, the rest (the borders, where other atomics may
// go on, and edges of three and more) get the triangle's own two vertices the other way round,
// which pntess.glsl keeps straight
static void
buildPatches(InstanceDataHeader *header)
{
	ZoneScopedN("buildPatches");
	InstanceDataHeaderVk *h = getVkHeader(header);
	h->pnState = -1;
	if(header->vertexBuffer == nil || header->indexBuffer == nil || header->numMeshes == 0)
		return;
	AttribDesc *a;
	for(a = header->attribDesc; a != &header->attribDesc[header->numAttribs]; a++)
		if(a->index == ATTRIB_POS)
			break;
	if(a == &header->attribDesc[header->numAttribs] || a->format != VK_FORMAT_R32G32B32_SFLOAT)
		return;

	uint32 maxTris = 0;
	for(uint32 m = 0; m < header->numMeshes; m++)
		maxTris += header->inst[m].numIndex;	// enough for strips and lists
	uint16 *pos = rwNewT(uint16, header->totalNumVertex, MEMDUR_FUNCTION | ID_DRIVER);
	uint16 *tris = rwNewT(uint16, maxTris*3, MEMDUR_FUNCTION | ID_DRIVER);
	uint32 *first = rwNewT(uint32, header->numMeshes+1, MEMDUR_EVENT | ID_GEOMETRY);
	findPositions(header, a, pos);
	uint32 numTris = collectTriangles(header, pos, tris, first);
	if(numTris == 0){
		rwFree(pos);
		rwFree(tris);
		rwFree(first);
		return;
	}

	uint32 size = tableSize(numTris*3);
	PnEdge *edges = rwNewT(PnEdge, size, MEMDUR_FUNCTION | ID_DRIVER);
	for(uint32 i = 0; i < size; i++){
		edges[i].first = edges[i].second = -1;
		edges[i].num = 0;
	}
	for(uint32 i = 0; i < numTris*3; i++){
		uint32 t = i/3, e = i%3;
		PnEdge *edge = findEdge(edges, size, pos[tris[i]], pos[tris[t*3 + (e+1)%3]]);
		if(edge->first < 0)
			edge->first = i;
		else if(edge->second < 0)
			edge->second = i;
		edge->num++;
	}

	uint16 *patches = rwNewT(uint16, numTris*TESS_PATCH_SIZE, MEMDUR_FUNCTION | ID_DRIVER);
	for(uint32 t = 0; t < numTris; t++){
		uint16 *p = &patches[t*TESS_PATCH_SIZE];
		p[0] = tris[t*3];
		p[1] = tris[t*3+1];
		p[2] = tris[t*3+2];
		for(uint32 e = 0; e < 3; e++){
			uint16 va = tris[t*3+e];
			uint16 vb = tris[t*3 + (e+1)%3];
			PnEdge *edge = findEdge(edges, size, pos[va], pos[vb]);
			p[3+e*2] = vb;
			p[4+e*2] = va;
			p[9+e] = tris[t*3 + (e+2)%3];
			if(edge->num != 2)
				continue;
			int32 other = edge->first == (int32)(t*3+e) ? edge->second : edge->first;
			uint16 vc = tris[other];
			uint16 vd = tris[other/3*3 + (other%3+1)%3];
			p[9+e] = tris[other/3*3 + (other%3+2)%3];
			if(pos[vc] == pos[va]){
				p[3+e*2] = vc;
				p[4+e*2] = vd;
			}else{
				p[3+e*2] = vd;
				p[4+e*2] = vc;
			}
		}
	}

	uint32 bytes = numTris*TESS_PATCH_SIZE*2;
	createBuffer(&h->pnIbo, bytes, 2, VK_BUFFER_USAGE_INDEX_BUFFER_BIT);
	if(h->pnIbo.buffer != VK_NULL_HANDLE){
		uploadBuffer(&h->pnIbo, patches, bytes);
		for(uint32 m = 0; m <= header->numMeshes; m++)
			first[m] *= TESS_PATCH_SIZE;
		h->pnOffsets = first;
		h->pnState = 1;
	}else
		rwFree(first);
	rwFree(patches);
	rwFree(edges);
	rwFree(tris);
	rwFree(pos);
}

bool32
getPatches(InstanceDataHeader *header)
{
	InstanceDataHeaderVk *h = getVkHeader(header);
	if(h->pnState == 0)
		buildPatches(header);
	return h->pnState > 0;
}

void
defaultUninstanceCB(Geometry *geo, InstanceDataHeader *header)
{
	assert(0 && "can't uninstance");
}

ObjPipeline*
makeDefaultPipeline(void)
{
	ObjPipeline *pipe = ObjPipeline::create();
	pipe->instanceCB = defaultInstanceCB;
	pipe->uninstanceCB = defaultUninstanceCB;
	pipe->renderCB = defaultRenderCB;
	return pipe;
}

#else
void *destroyNativeData(void *object, int32, int32) { return object; }
#endif

}
}
