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
#include "../rwanim.h"
#include "../rwplugins.h"

#include "rwvk.h"
#include "rwvkpipe.h"
#include "vkdevice.h"
#include "vkshader.h"
#include "vkstate.h"
#include "vkpipe.h"
#include "vkmatfx.h"
#include "vkskin.h"

namespace rw {
namespace vk {

#ifdef RW_VULKAN

void
skinInstanceCB(Geometry *geo, InstanceDataHeader *header, bool32 reinstance)
{
	AttribDesc *attribs, *a;

	bool isPrelit = !!(geo->flags & Geometry::PRELIT);
	bool hasNormals = !!(geo->flags & Geometry::NORMALS);

	if(!reinstance){
		AttribDesc tmpAttribs[14];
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

		// Weights
		a->index = ATTRIB_WEIGHTS;
		a->format = VK_FORMAT_R32G32B32A32_SFLOAT;
		a->offset = stride;
		stride += 16;
		a++;

		// Indices, not float ones like gl3, phones have no scaled formats
		a->index = ATTRIB_INDICES;
		a->format = VK_FORMAT_R8G8B8A8_UINT;
		a->offset = stride;
		stride += 4;
		a++;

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
		createBuffer(&getVkHeader(header)->vbo, header->totalNumVertex*stride, stride,
			VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
	}

	Skin *skin = Skin::get(geo);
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
		bool32 vertexAlpha = instColor(VERT_RGBA, verts + a->offset,
			  geo->colors,
			  header->totalNumVertex, a->stride);
		// the render cb reads it per mesh
		for(uint32 i = 0; i < header->numMeshes; i++)
			header->inst[i].vertexAlpha = vertexAlpha;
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

	// Weights
	if(!reinstance){
		for(a = attribs; a->index != ATTRIB_WEIGHTS; a++)
			;
		float *w = skin->weights;
		instV4d(VERT_FLOAT4, verts + a->offset,
			(V4d*)w,
			header->totalNumVertex, a->stride);
	}

	// Indices
	if(!reinstance){
		for(a = attribs; a->index != ATTRIB_INDICES; a++)
			;
		// not really colors of course but what the heck
		instColor(VERT_RGBA, verts + a->offset,
			  (RGBA*)skin->indices,
			  header->totalNumVertex, a->stride);
		// optimisation: only the skin's bones are uploaded, the rest of the palette
		// is stale ring memory, so no vertex may index past them (even with weight 0)
		uint8 maxBone = skin->numBones < MAXBONES ? skin->numBones : MAXBONES;
		maxBone = maxBone > 0 ? maxBone-1 : 0;
		uint8 *idx = verts + a->offset;
		for(uint32 i = 0; i < header->totalNumVertex; i++, idx += a->stride)
			for(int32 j = 0; j < 4; j++)
				if(idx[j] > maxBone)
					idx[j] = maxBone;
	}

	// the first is there at once, a draw outside the frame's list may come before the queued work
	if(reinstance)
		uploadVertexBuffer(header, 1);
	else
		uploadBuffer(&getVkHeader(header)->vbo, header->vertexBuffer,
			header->totalNumVertex*attribs[0].stride);
}

void
skinUninstanceCB(Geometry *geo, InstanceDataHeader *header)
{
	assert(0 && "can't uninstance");
}

int32
computeSkinMatrices(Atomic *a, Matrix *m)
{
	int i;
	Skin *skin = Skin::get(a->geometry);
	HAnimHierarchy *hier = Skin::getHierarchy(a);
	// palette holds MAXBONES bones
	int n = hier && hier->numNodes < MAXBONES ? hier->numNodes : MAXBONES;
	int nb = skin->numBones < MAXBONES ? skin->numBones : MAXBONES;

	// the uniform block range is fixed to the full palette, but the vertices
	// never index past the skin's bones (clamped at instancing)
	if(nb < 1)
		nb = 1;
	Matrix *start = m;

	if(hier){
		Matrix *invMats = (Matrix*)skin->inverseMatrices;
		Matrix tmp;

		assert(skin->numBones == hier->numNodes);
		if(hier->flags & HAnimHierarchy::LOCALSPACEMATRICES){
			for(i = 0; i < n; i++){
				invMats[i].flags = 0;
				Matrix::mult(m, &invMats[i], &hier->matrices[i]);
				m++;
			}
		}else{
			Matrix invAtmMat;
			Matrix::invert(&invAtmMat, a->getFrame()->getLTM());
			for(i = 0; i < n; i++){
				invMats[i].flags = 0;
				Matrix::mult(&tmp, &hier->matrices[i], &invAtmMat);
				Matrix::mult(m, &invMats[i], &tmp);
				m++;
			}
		}
	}else{
		for(i = 0; i < nb; i++){
			m->setIdentity();
			m++;
		}
	}
	// optimisation: identity only up to the bones the vertices can index
	for(i = m - start; i < nb; i++){
		m->setIdentity();
		m->flags = 0;
		m++;
	}
	return m - start;
}

void
uploadSkinMatrices(const DrawItem *item)
{
	uint32 offset;
	memcpy(allocUniform(MAXBONES*16*sizeof(float), &offset), item->bones, item->numBones*sizeof(Matrix));
	setBoneMatrices(offset);
}

void
skinRenderCB(const DrawItem *item, InstanceDataHeader *header)
{
	// the skin pipeline wins over matfx's, so render the effects from here
	if(item->matfx){
		matfxSkinRenderCB(item, header);
		return;
	}

	uint32 flags = item->flags;
	setWorldMatrix(&item->world);
	int32 vsBits = lightingCB(item);

	setupVertexInput(header);

	InstanceData *inst = header->inst;
	int32 n = header->numMeshes;

	uploadSkinMatrices(item);

	// curved triangles near the camera
	bool32 tess = setupTessellation(item, header);

	while(n--){
		const DrawMesh *mesh = drawMesh(item, header, inst);
		setMaterial(flags, mesh->color, mesh->surfaceProps);

		setTexture(0, mesh->texture);

		rw::SetRenderState(VERTEXALPHA, inst->vertexAlpha || mesh->color.alpha != 0xFF);

		if((vsBits & VSLIGHT_MASK) == 0){
			if(getAlphaTest())
				setCurrentShader(tess ? SHADER_SKIN_TESS : SHADER_SKIN);
			else
				setCurrentShader(tess ? SHADER_SKIN_TESS_NOAT : SHADER_SKIN_NOAT);
		}else{
			if(getAlphaTest())
				setCurrentShader(tess ? SHADER_SKIN_TESS_FULLLIGHT : SHADER_SKIN_FULLLIGHT);
			else
				setCurrentShader(tess ? SHADER_SKIN_TESS_FULLLIGHT_NOAT : SHADER_SKIN_FULLLIGHT_NOAT);
		}
		flushUniforms();

		if(tess)
			drawInstTess(header, inst);
		else
			drawInst(header, inst);
		inst++;
	}
	teardownVertexInput(header);
}

static void*
skinOpen(void *o, int32, int32)
{
	// shader modules are owned by vkshader.cpp
	skinGlobals.pipelines[PLATFORM_VULKAN] = makeSkinPipeline();
	return o;
}

static void*
skinClose(void *o, int32, int32)
{
	((ObjPipeline*)skinGlobals.pipelines[PLATFORM_VULKAN])->destroy();
	skinGlobals.pipelines[PLATFORM_VULKAN] = nil;
	return o;
}

void
initSkin(void)
{
	Driver::registerPlugin(PLATFORM_VULKAN, 0, ID_SKIN,
	                       skinOpen, skinClose);
}

ObjPipeline*
makeSkinPipeline(void)
{
	ObjPipeline *pipe = ObjPipeline::create();
	pipe->instanceCB = skinInstanceCB;
	pipe->uninstanceCB = skinUninstanceCB;
	pipe->renderCB = skinRenderCB;
	pipe->pluginID = ID_SKIN;
	pipe->pluginData = 1;
	return pipe;
}

#else

void initSkin(void) { }

#endif

}
}
