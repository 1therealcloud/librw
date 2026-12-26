#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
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
#include "vkskin.h"
#include "vkmatfx.h"

namespace rw {
namespace vk {

#ifdef RW_VULKAN

// shader ids in gl3 order: [skinned][kind] -> { lit/AT, noAT, fullLight/AT, fullLight/noAT }
enum { FX_DEFAULT, FX_UV, FX_ENV, NUM_FX };
static const int fxShaders[2][NUM_FX][4] = {
	{
		{ SHADER_DEFAULT, SHADER_DEFAULT_NOAT, SHADER_DEFAULT_FULLLIGHT, SHADER_DEFAULT_FULLLIGHT_NOAT },
		{ SHADER_UV, SHADER_UV_NOAT, SHADER_UV_FULLLIGHT, SHADER_UV_FULLLIGHT_NOAT },
		{ SHADER_ENV, SHADER_ENV_NOAT, SHADER_ENV_FULLLIGHT, SHADER_ENV_FULLLIGHT_NOAT },
	},
	// gl3 has no skinned matfx shaders, these add the effects to skin.vert
	{
		{ SHADER_SKIN, SHADER_SKIN_NOAT, SHADER_SKIN_FULLLIGHT, SHADER_SKIN_FULLLIGHT_NOAT },
		{ SHADER_SKIN_UV, SHADER_SKIN_UV_NOAT, SHADER_SKIN_UV_FULLLIGHT, SHADER_SKIN_UV_FULLLIGHT_NOAT },
		{ SHADER_SKIN_ENV, SHADER_SKIN_ENV_NOAT, SHADER_SKIN_ENV_FULLLIGHT, SHADER_SKIN_ENV_FULLLIGHT_NOAT },
	}
};

static void
useShader(bool32 skinned, int fx, int32 vsBits)
{
	int i = ((vsBits & VSLIGHT_MASK) ? 2 : 0) + (getAlphaTest() ? 0 : 1);
	setCurrentShader(fxShaders[!!skinned][fx][i]);
	flushUniforms();
}

// as d3d9's ApplyAnimTextureMatrix: stage 0's D3DTTFF_COUNT2 transform of (u, v, 1),
// u' = right.x*u + up.x*v + pos.x and v' = right.y*u + up.y*v + pos.y
static void
uploadUVMatrix(Matrix *uv)
{
	RawMatrix texMat;
	texMat.right.set(uv->right.x, uv->right.y, 0.0f);
	texMat.rightw = 0.0f;
	texMat.up.set(uv->up.x, uv->up.y, 0.0f);
	texMat.upw = 0.0f;
	texMat.at.set(0.0f, 0.0f, 1.0f);
	texMat.atw = 0.0f;
	texMat.pos.set(uv->pos.x, uv->pos.y, 0.0f);
	texMat.posw = 1.0f;
	setUniform(U_TEXMATRIX0, &texMat);
}

// uv is the uv animation's base transform, nil for none
static void
matfxDefaultRender(const DrawItem *item, InstanceDataHeader *header, InstanceData *inst, int32 vsBits, uint32 flags, bool32 skinned, Matrix *uv = nil)
{
	const DrawMesh *mesh = drawMesh(item, header, inst);
	RGBA color = mesh->color;
	Texture *texture = mesh->texture;
	setMaterial(flags, color, mesh->surfaceProps);

	setTexture(0, texture);

	rw::SetRenderState(VERTEXALPHA, inst->vertexAlpha || color.alpha != 0xFF);

	// as d3d9, an identity transform is left off
	if(texture && uv && !(uv->flags & Matrix::IDENTITY)){
		uploadUVMatrix(uv);
		useShader(skinned, FX_UV, vsBits);
	}else
		useShader(skinned, FX_DEFAULT, vsBits);

	drawInst(header, inst);
}

static const RawMatrix normal2texcoord = {
	{ 0.5f,  0.0f, 0.0f }, 0.0f,
	{ 0.0f, -0.5f, 0.0f }, 0.0f,
	{ 0.0f,  0.0f, 1.0f }, 0.0f,
	{ 0.5f,  0.5f, 0.0f }, 1.0f
};

void
uploadEnvMatrix(Frame *frame)
{
	Matrix invMat;
	bool32 flipU = MatFX::envMapFlipU;
	if(frame == nil){
		frame = currentCamera()->getFrame();
		// rw d3d9 view space is mirrored in x
		flipU = !flipU;
	}

	// not cached, the frame matrix may change between meshes
	RawMatrix envMtx, invMtx;
	Matrix::invert(&invMat, frame->getLTM());
	convMatrix(&invMtx, &invMat);
	invMtx.pos.set(0.0f, 0.0f, 0.0f);
	RawMatrix texcoord = normal2texcoord;
	if(flipU)
		texcoord.right.x = -texcoord.right.x;
	RawMatrix::mult(&envMtx, &invMtx, &texcoord);
	setUniform(U_TEXMATRIX, &envMtx);
}

static void
matfxEnvRender(const DrawItem *item, InstanceDataHeader *header, InstanceData *inst, int32 vsBits, uint32 flags, bool32 skinned, MatFX::Env *env)
{
	if(env->tex == nil || env->coefficient == 0.0f){
		matfxDefaultRender(item, header, inst, vsBits, flags, skinned);
		return;
	}

	const DrawMesh *mesh = drawMesh(item, header, inst);
	RGBA color = mesh->color;
	setTexture(0, mesh->texture);
	setTexture(1, env->tex);
	uploadEnvMatrix(env->frame);

	setMaterial(flags, color, mesh->surfaceProps);

	float fxparams[4];
	fxparams[0] = env->coefficient;
	fxparams[1] = env->fbAlpha ? 0.0f : 1.0f;
	fxparams[2] = fxparams[3] = 0.0f;

	setUniform(U_FXPARAMS, fxparams);
	static float zero[4];
	static float one[4] = { 1.0f, 1.0f, 1.0f, 1.0f };
	// clamps the vertex color, gives both PC and PS2 style matfx
	if(MatFX::envMapApplyLight)
		setUniform(U_COLORCLAMP, zero);
	else
		setUniform(U_COLORCLAMP, one);
	RGBAf envcol[4];
	if(MatFX::envMapUseMatColor)
		convColor(envcol, &color);
	else
		convColor(envcol, &MatFX::envMapColor);
	setUniform(U_ENVCOLOR, envcol);

	rw::SetRenderState(VERTEXALPHA, 1);
	int32 savedSrcBlend = rw::GetRenderState(SRCBLEND);
	rw::SetRenderState(SRCBLEND, BLENDONE);

	useShader(skinned, FX_ENV, vsBits);

	drawInst(header, inst);

	rw::SetRenderState(SRCBLEND, savedSrcBlend);
}

static void
matfxRender(const DrawItem *item, InstanceDataHeader *header, bool32 skinned)
{
	uint32 flags = item->flags;
	setWorldMatrix(&item->world);
	int32 vsBits = lightingCB(item);

	setupVertexInput(header);

	if(skinned)
		uploadSkinMatrices(item);

	InstanceData *inst = header->inst;
	int32 n = header->numMeshes;

	while(n--){
		MatFX *matfx = MatFX::get(inst->material);

		if(matfx == nil)
			matfxDefaultRender(item, header, inst, vsBits, flags, skinned);
		else switch(matfx->type){
		case MatFX::ENVMAP:
			matfxEnvRender(item, header, inst, vsBits, flags, skinned, &matfx->fx[0].env);
			break;
		case MatFX::UVTRANSFORM:
		// deviation: no dual pass, a dual uv transform's base transform goes to stage 0 (as d3d9's dual pass does)
		case MatFX::DUALUVTRANSFORM:
			matfxDefaultRender(item, header, inst, vsBits, flags, skinned, matfx->fx[0].uvtransform.baseTransform);
			break;
		default:
			matfxDefaultRender(item, header, inst, vsBits, flags, skinned);
			break;
		}
		inst++;
	}
	teardownVertexInput(header);
}

void
matfxRenderCB(const DrawItem *item, InstanceDataHeader *header)
{
	matfxRender(item, header, false);
}

void
matfxSkinRenderCB(const DrawItem *item, InstanceDataHeader *header)
{
	matfxRender(item, header, true);
}

ObjPipeline*
makeMatFXPipeline(void)
{
	ObjPipeline *pipe = ObjPipeline::create();
	pipe->instanceCB = defaultInstanceCB;
	pipe->uninstanceCB = defaultUninstanceCB;
	pipe->renderCB = matfxRenderCB;
	pipe->pluginID = ID_MATFX;
	pipe->pluginData = 0;
	return pipe;
}

static void*
matfxOpen(void *o, int32, int32)
{
	// shader modules and pipelines are owned by vkshader/vkstate, nothing to compile here
	matFXGlobals.pipelines[PLATFORM_VULKAN] = makeMatFXPipeline();
	return o;
}

static void*
matfxClose(void *o, int32, int32)
{
	((ObjPipeline*)matFXGlobals.pipelines[PLATFORM_VULKAN])->destroy();
	matFXGlobals.pipelines[PLATFORM_VULKAN] = nil;
	return o;
}

void
initMatFX(void)
{

	Driver::registerPlugin(PLATFORM_VULKAN, 0, ID_MATFX,
	                       matfxOpen, matfxClose);
}

#else

void initMatFX(void) { }

#endif

}
}
