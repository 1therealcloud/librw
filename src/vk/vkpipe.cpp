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
	getVkHeader(header)->merged = nil;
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
			for(a = attribs; a->index != (uint32)(ATTRIB_TEXCOORDS0+n); a++)
				;
			instTexCoords(VERT_FLOAT2, verts + a->offset,
				geo->texCoords[n],
				header->totalNumVertex, a->stride);
		}
	}

	if(reinstance)
		uploadVertexBuffer(header, geo->lockedSinceInst&Geometry::LOCKVERTICES,
			(geo->lockedSinceInst & ~Geometry::LOCKPRELIGHT) == 0);
	else
		uploadBuffer(&getVkHeader(header)->vbo, header->vertexBuffer,
			header->totalNumVertex*attribs[0].stride);
}

// a reinstance may overwrite a buffer the gpu still reads,
// so make a fresh one and retire the old
void
uploadVertexBuffer(InstanceDataHeader *header, bool32 moved, bool32 onlyColors)
{
	uint32 size = header->totalNumVertex*header->attribDesc[0].stride;
	VkBuf vbo;
	createBuffer(&vbo, size, header->attribDesc[0].stride, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
	uploadBuffer(&vbo, header->vertexBuffer, size);
	gpuUpload([header, vbo, moved, onlyColors] {
		InstanceDataHeaderVk *h = getVkHeader(header);
		rtReleaseHeader(header, moved);
		if(!onlyColors)
			h->shapeSerial = h->rtSerial;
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

static V3d*
vertexVec(InstanceDataHeader *header, AttribDesc *a, uint32 i)
{
	return (V3d*)(header->vertexBuffer + a->offset + i*a->stride);
}

// what says where the mesh is an arc and where a panel meets a bevel: the vertex normals alone are
// the same for both, halfway between the two faces
struct PnShape
{
	V3d *normals;	// of the faces around a vertex on its side of a crease, by their areas
	uint32 *sharpStart;	// where a position's begin in sharp, one more at the end
	uint16 *sharp;	// the positions next to it along the mesh's borders and creases
	uint8 *layered;	// triangles close over or under others, a decal and its panel
};

// a face is on a vertex' side with its normal nearer than this to the vertex' (cos 66)
#define PN_SMOOTH_COS 0.4f
// a bend has to have at least this much of it with the faces' own normals
#define PN_MIN_SHAPE 0.5f
// borders and creases are an arc where it turns by these angles at both ends (cos 12 and 60)
#define PN_ARC_MAX_COS 0.978f
#define PN_ARC_MIN_COS 0.5f
// and bends by no more than this of its triangles' heights over it
#define PN_ARC_WIDTH 0.5f
// two faces with their normals further apart make a crease (cos 25)
#define PN_CREASE_COS 0.906f
// a layer is this near to the one below, with the normals nearer than this (cos 18)
#define PN_LAYER_DIST 0.02f
#define PN_LAYER_COS 0.95f
// layers overlap by more than this, triangles next to each other don't
#define PN_LAYER_OVERLAP 0.002f

static bool32
isSharp(PnEdge *edge, V3d *faces)
{
	if(edge->num != 2)
		return edge->num == 1;
	V3d a = faces[edge->first/3];
	V3d b = faces[edge->second/3];
	return dot(a, b) < PN_CREASE_COS*length(a)*length(b);
}

// how far v is along n from p
static float32
planeDist(V3d n, V3d p, V3d v)
{
	return dot(n, sub(v, p));
}

// true if b lies along a, n is a's normal
static bool32
isAlong(V3d *a, V3d n, V3d *b)
{
	for(int32 i = 0; i < 3; i++)
		if(fabsf(planeDist(n, a[0], b[i])) > PN_LAYER_DIST)
			return 0;
	return 1;
}

// true if a and b overlap as seen along n, by the separating axes of a's sides
static bool32
overlapsAlong(V3d *a, V3d n, V3d *b)
{
	for(int32 i = 0; i < 3; i++){
		V3d axis = cross(sub(a[(i+1)%3], a[i]), n);
		float32 l = length(axis);
		if(l <= 0.0f)
			return 0;
		axis = scale(axis, 1.0f/l);
		float32 side = planeDist(axis, a[i], a[(i+2)%3]);
		float32 most = -INFINITY;
		for(int32 j = 0; j < 3; j++){
			float32 d = planeDist(axis, a[i], b[j]);
			most = fmaxf(most, side < 0.0f ? -d : d);
		}
		if(most < PN_LAYER_OVERLAP)
			return 0;
	}
	return 1;
}

struct PnBox
{
	V3d inf, sup;
	V3d v[3];
	V3d normal;
	uint32 tri;
};

static int
compareBoxes(const void *a, const void *b)
{
	float32 xa = ((PnBox*)a)->inf.x;
	float32 xb = ((PnBox*)b)->inf.x;
	return xa < xb ? -1 : xa > xb;
}

static void
findLayers(InstanceDataHeader *header, AttribDesc *posDesc, uint16 *tris, uint32 numTris, V3d *faces, uint8 *layered)
{
	memset(layered, 0, numTris*sizeof(uint8));
	PnBox *boxes = rwNewT(PnBox, numTris, MEMDUR_FUNCTION | ID_DRIVER);
	uint32 num = 0;
	for(uint32 t = 0; t < numTris; t++){
		float32 l = length(faces[t]);
		if(l <= 0.0f)
			continue;
		PnBox *b = &boxes[num++];
		for(int32 i = 0; i < 3; i++)
			b->v[i] = *vertexVec(header, posDesc, tris[t*3+i]);
		b->inf.x = fminf(fminf(b->v[0].x, b->v[1].x), b->v[2].x);
		b->inf.y = fminf(fminf(b->v[0].y, b->v[1].y), b->v[2].y) - PN_LAYER_DIST;
		b->inf.z = fminf(fminf(b->v[0].z, b->v[1].z), b->v[2].z) - PN_LAYER_DIST;
		b->sup.x = fmaxf(fmaxf(b->v[0].x, b->v[1].x), b->v[2].x) + PN_LAYER_DIST;
		b->sup.y = fmaxf(fmaxf(b->v[0].y, b->v[1].y), b->v[2].y);
		b->sup.z = fmaxf(fmaxf(b->v[0].z, b->v[1].z), b->v[2].z);
		b->normal = scale(faces[t], 1.0f/l);
		b->tri = t;
	}
	qsort(boxes, num, sizeof(PnBox), compareBoxes);
	for(uint32 i = 0; i < num; i++){
		PnBox *a = &boxes[i];
		for(uint32 j = i+1; j < num && boxes[j].inf.x <= a->sup.x; j++){
			PnBox *b = &boxes[j];
			if(b->inf.y > a->sup.y || a->inf.y > b->sup.y || b->inf.z > a->sup.z || a->inf.z > b->sup.z ||
			   dot(a->normal, b->normal) < PN_LAYER_COS || layered[a->tri] && layered[b->tri])
				continue;
			if((isAlong(a->v, a->normal, b->v) || isAlong(b->v, b->normal, a->v)) &&
			   overlapsAlong(a->v, a->normal, b->v) && overlapsAlong(b->v, a->normal, a->v))
				layered[a->tri] = layered[b->tri] = 1;
		}
	}
	rwFree(boxes);
}

static void
findShape(InstanceDataHeader *header, AttribDesc *posDesc, AttribDesc *normDesc, uint16 *pos, uint16 *tris, uint32 numTris,
	PnEdge *edges, uint32 numEdges, PnShape *shape)
{
	uint32 n = header->totalNumVertex;
	shape->normals = rwNewT(V3d, n, MEMDUR_FUNCTION | ID_DRIVER);
	shape->sharpStart = rwNewT(uint32, n+1, MEMDUR_FUNCTION | ID_DRIVER);
	shape->sharp = rwNewT(uint16, numTris*6, MEMDUR_FUNCTION | ID_DRIVER);
	shape->layered = rwNewT(uint8, numTris, MEMDUR_FUNCTION | ID_DRIVER);

	// the faces at every position, their normals as long as the areas and the way their vertices' point
	V3d *faces = rwNewT(V3d, numTris, MEMDUR_FUNCTION | ID_DRIVER);
	uint32 *start = rwNewT(uint32, n+1, MEMDUR_FUNCTION | ID_DRIVER);
	uint32 *list = rwNewT(uint32, numTris*3, MEMDUR_FUNCTION | ID_DRIVER);
	memset(start, 0, (n+1)*sizeof(uint32));
	for(uint32 t = 0; t < numTris; t++){
		uint16 *v = &tris[t*3];
		V3d a = *vertexVec(header, posDesc, v[0]);
		V3d f = cross(sub(*vertexVec(header, posDesc, v[1]), a), sub(*vertexVec(header, posDesc, v[2]), a));
		V3d sum = add(add(*vertexVec(header, normDesc, v[0]), *vertexVec(header, normDesc, v[1])), *vertexVec(header, normDesc, v[2]));
		faces[t] = dot(f, sum) < 0.0f ? scale(f, -1.0f) : f;
		for(int32 i = 0; i < 3; i++)
			start[pos[v[i]]+1]++;
	}
	for(uint32 i = 0; i < n; i++)
		start[i+1] += start[i];
	for(uint32 i = 0; i < numTris*3; i++)
		list[start[pos[tris[i]]]++] = i/3;
	for(uint32 i = n; i > 0; i--)
		start[i] = start[i-1];
	start[0] = 0;

	for(uint32 i = 0; i < n; i++){
		V3d vn = *vertexVec(header, normDesc, i);
		V3d sum = { 0.0f, 0.0f, 0.0f };
		for(uint32 j = start[pos[i]]; j < start[pos[i]+1]; j++){
			V3d f = faces[list[j]];
			if(dot(f, vn) > PN_SMOOTH_COS*length(f)*length(vn))
				sum = add(sum, f);
		}
		float32 l = length(sum);
		shape->normals[i] = l > 0.0f ? scale(sum, 1.0f/l) : vn;
	}

	memset(shape->sharpStart, 0, (n+1)*sizeof(uint32));
	for(uint32 i = 0; i < numEdges; i++)
		if(isSharp(&edges[i], faces)){
			shape->sharpStart[edges[i].a]++;
			shape->sharpStart[edges[i].b]++;
		}
	for(uint32 i = 0; i < n; i++)
		shape->sharpStart[i+1] += shape->sharpStart[i];
	for(uint32 i = 0; i < numEdges; i++)
		if(isSharp(&edges[i], faces)){
			shape->sharp[--shape->sharpStart[edges[i].a]] = edges[i].b;
			shape->sharp[--shape->sharpStart[edges[i].b]] = edges[i].a;
		}
	findLayers(header, posDesc, tris, numTris, faces, shape->layered);
	rwFree(faces);
	rwFree(start);
	rwFree(list);
}

// pntess.glsl's PnSideBend, without its trust
static float32
sideBend(V3d e, V3d na, V3d nb)
{
	float32 ta = -dot(e, na);
	float32 tb = dot(e, nb);
	float32 s = ta + tb;
	float32 sym = fmaxf(fabsf(s) - fabsf(ta - tb), 0.0f);
	return s < 0.0f ? -sym : sym;
}

// true if the faces around the edge's ends turn as the vertex normals say, va vb and vc vd the two sides'
static bool32
isEdgeCurved(InstanceDataHeader *header, AttribDesc *posDesc, AttribDesc *normDesc, PnShape *shape, uint16 va, uint16 vb, uint16 vc, uint16 vd)
{
	V3d e = sub(*vertexVec(header, posDesc, vb), *vertexVec(header, posDesc, va));
	float32 normals = sideBend(e, *vertexVec(header, normDesc, va), *vertexVec(header, normDesc, vb)) +
		sideBend(e, *vertexVec(header, normDesc, vc), *vertexVec(header, normDesc, vd));
	float32 faces = sideBend(e, shape->normals[va], shape->normals[vb]) + sideBend(e, shape->normals[vc], shape->normals[vd]);
	return normals*faces > 0.0f && fabsf(faces) >= fabsf(normals)*PN_MIN_SHAPE;
}

static float32
heightOver(V3d a, V3d b, V3d c)
{
	return length(cross(sub(b, a), sub(c, a)))/length(sub(b, a));
}

// the position after b along the border or crease from a: the one it turns the least to. false if it
// doesn't turn as much as an arc or more
static bool32
findArcNext(InstanceDataHeader *header, AttribDesc *posDesc, PnShape *shape, uint16 a, uint16 b, uint16 *next)
{
	V3d p = *vertexVec(header, posDesc, b);
	V3d e = sub(p, *vertexVec(header, posDesc, a));
	float32 most = -1.0f;
	bool32 found = 0;
	for(uint32 i = shape->sharpStart[b]; i < shape->sharpStart[b+1]; i++){
		if(shape->sharp[i] == a){
			found = 1;
			continue;
		}
		V3d f = sub(*vertexVec(header, posDesc, shape->sharp[i]), p);
		float32 c = dot(e, f)/(length(e)*length(f));
		if(c > most){
			most = c;
			*next = shape->sharp[i];
		}
	}
	// without the edge itself among them it's neither
	return found && most > PN_ARC_MIN_COS && most < PN_ARC_MAX_COS;
}

// the positions before a and after b on an arc of borders and creases, false if the edge isn't of one.
// c and d are the third vertices of its triangles
static bool32
findArc(InstanceDataHeader *header, AttribDesc *posDesc, PnShape *shape, uint16 a, uint16 b, uint16 c, uint16 d,
	uint16 *prev, uint16 *next)
{
	// the same for both of the edge's patches
	if(a > b)
		return findArc(header, posDesc, shape, b, a, c, d, next, prev);
	uint16 pa, pb;
	if(!findArcNext(header, posDesc, shape, b, a, &pa) || !findArcNext(header, posDesc, shape, a, b, &pb))
		return 0;
	V3d p[4] = { *vertexVec(header, posDesc, pa), *vertexVec(header, posDesc, a), *vertexVec(header, posDesc, b),
		*vertexVec(header, posDesc, pb) };
	V3d e = sub(p[2], p[1]);
	// both ends the same way round
	if(dot(cross(sub(p[1], p[0]), e), cross(e, sub(p[3], p[2]))) <= 0.0f)
		return 0;
	// pntess.glsl's PnArcBend
	V3d ta = sub(p[2], p[0]);
	V3d tb = sub(p[3], p[1]);
	float32 bend = length(sub(scale(ta, 1.0f/length(ta)), scale(tb, 1.0f/length(tb))))*length(e)/8.0f;
	float32 height = fminf(heightOver(p[1], p[2], *vertexVec(header, posDesc, c)), heightOver(p[1], p[2], *vertexVec(header, posDesc, d)));
	if(bend > height*PN_ARC_WIDTH)
		return 0;
	*prev = pa;
	*next = pb;
	return 1;
}

// the patches' index buffer, pn-aen's layout (mcdonald and kilgard 2010) and the third vertices: the neighbour
// across an edge is the triangle with an edge between the same two positions, its vertices there may have other normals.
// only an edge of exactly two triangles has one, the rest get the triangle's own two vertices the
// other way round, which pntess.glsl keeps straight, and so do the edges that aren't curved by the
// faces around them and those of layers, a panel would come through its decal. an arc of the mesh's
// border or of a crease gets the vertices before and after it, and its first vertex once more as the third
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
	AttribDesc *norm;
	for(norm = header->attribDesc; norm != &header->attribDesc[header->numAttribs]; norm++)
		if(norm->index == ATTRIB_NORMAL)
			break;
	if(norm == &header->attribDesc[header->numAttribs] || norm->format != VK_FORMAT_R32G32B32_SFLOAT)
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

	PnShape shape;
	findShape(header, a, norm, pos, tris, numTris, edges, size, &shape);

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
			uint16 third = tris[t*3 + (e+2)%3];
			p[3+e*2] = vb;
			p[4+e*2] = va;
			p[9+e] = third;
			if(edge->num > 2 || shape.layered[t])
				continue;
			int32 other = edge->first == (int32)(t*3+e) ? edge->second : edge->first;
			uint16 vf = third;
			if(edge->num == 2){
				if(shape.layered[other/3])
					continue;
				vf = tris[other/3*3 + (other%3+2)%3];
			}
			if(findArc(header, a, &shape, pos[va], pos[vb], third, vf, &p[3+e*2], &p[4+e*2])){
				p[9+e] = va;
				continue;
			}
			if(edge->num == 1)
				continue;
			uint16 vc = tris[other];
			uint16 vd = tris[other/3*3 + (other%3+1)%3];
			if(pos[vc] != pos[va]){
				uint16 v = vc;
				vc = vd;
				vd = v;
			}
			if(!isEdgeCurved(header, a, norm, &shape, va, vb, vc, vd))
				continue;
			p[9+e] = vf;
			p[3+e*2] = vc;
			p[4+e*2] = vd;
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
	rwFree(shape.normals);
	rwFree(shape.sharpStart);
	rwFree(shape.sharp);
	rwFree(shape.layered);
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
