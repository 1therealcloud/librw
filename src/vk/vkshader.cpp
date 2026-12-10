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
#include "vkshader.h"
#include "vkstate.h"
#include "vkpipe.h"

#define PLUGIN_ID ID_DRIVER

namespace rw {
namespace vk {

#include "shaders/spv/im2d_vert.spv.inc"
#include "shaders/spv/im3d_vert.spv.inc"
#include "shaders/spv/default_vert.spv.inc"
#include "shaders/spv/default_fullLight_vert.spv.inc"
#include "shaders/spv/uv_vert.spv.inc"
#include "shaders/spv/uv_fullLight_vert.spv.inc"
#include "shaders/spv/skin_vert.spv.inc"
#include "shaders/spv/skin_fullLight_vert.spv.inc"
#include "shaders/spv/skin_uv_vert.spv.inc"
#include "shaders/spv/skin_uv_fullLight_vert.spv.inc"
#include "shaders/spv/skin_env_vert.spv.inc"
#include "shaders/spv/skin_env_fullLight_vert.spv.inc"
#include "shaders/spv/matfx_env_vert.spv.inc"
#include "shaders/spv/matfx_env_fullLight_vert.spv.inc"
#include "shaders/spv/simple_frag.spv.inc"
#include "shaders/spv/simple_noAT_frag.spv.inc"
#include "shaders/spv/matfx_env_frag.spv.inc"
#include "shaders/spv/matfx_env_noAT_frag.spv.inc"
#include "shaders/spv/skin_tess_vert.spv.inc"
#include "shaders/spv/skin_tess_fullLight_vert.spv.inc"
#include "shaders/spv/skin_tesc.spv.inc"
#include "shaders/spv/skin_tese.spv.inc"

enum {
	VS_IM2D, VS_IM3D,
	VS_DEFAULT, VS_DEFAULT_FULLLIGHT,
	VS_UV, VS_UV_FULLLIGHT,
	VS_SKIN, VS_SKIN_FULLLIGHT,
	VS_ENV, VS_ENV_FULLLIGHT,
	VS_SKIN_UV, VS_SKIN_UV_FULLLIGHT,
	VS_SKIN_ENV, VS_SKIN_ENV_FULLLIGHT,
	FS_SIMPLE, FS_SIMPLE_NOAT,
	FS_ENV, FS_ENV_NOAT,
	// the curved triangles', only made with the device's tessellation
	VS_SKIN_TESS, VS_SKIN_TESS_FULLLIGHT,
	TCS_SKIN, TES_SKIN,
	NUM_MODULES
};

#define CODE(a) { a, sizeof(a) }
static struct { const uint32 *code; size_t size; } moduleCode[NUM_MODULES] = {
	CODE(im2d_vert_spv), CODE(im3d_vert_spv),
	CODE(default_vert_spv), CODE(default_fullLight_vert_spv),
	CODE(uv_vert_spv), CODE(uv_fullLight_vert_spv),
	CODE(skin_vert_spv), CODE(skin_fullLight_vert_spv),
	CODE(matfx_env_vert_spv), CODE(matfx_env_fullLight_vert_spv),
	CODE(skin_uv_vert_spv), CODE(skin_uv_fullLight_vert_spv),
	CODE(skin_env_vert_spv), CODE(skin_env_fullLight_vert_spv),
	CODE(simple_frag_spv), CODE(simple_noAT_frag_spv),
	CODE(matfx_env_frag_spv), CODE(matfx_env_noAT_frag_spv),
	CODE(skin_tess_vert_spv), CODE(skin_tess_fullLight_vert_spv),
	CODE(skin_tesc_spv), CODE(skin_tese_spv),
};
#undef CODE

// vs, fs per shader id, same combinations as the gl3 Shader::create calls
static int shaderModules[NUM_SHADERS][2] = {
	{ VS_IM2D, FS_SIMPLE },
	{ VS_IM3D, FS_SIMPLE },
	{ VS_DEFAULT, FS_SIMPLE },
	{ VS_DEFAULT, FS_SIMPLE_NOAT },
	{ VS_DEFAULT_FULLLIGHT, FS_SIMPLE },
	{ VS_DEFAULT_FULLLIGHT, FS_SIMPLE_NOAT },
	{ VS_SKIN, FS_SIMPLE },
	{ VS_SKIN, FS_SIMPLE_NOAT },
	{ VS_SKIN_FULLLIGHT, FS_SIMPLE },
	{ VS_SKIN_FULLLIGHT, FS_SIMPLE_NOAT },
	{ VS_ENV, FS_ENV },
	{ VS_ENV, FS_ENV_NOAT },
	{ VS_ENV_FULLLIGHT, FS_ENV },
	{ VS_ENV_FULLLIGHT, FS_ENV_NOAT },
	{ VS_UV, FS_SIMPLE },
	{ VS_UV, FS_SIMPLE_NOAT },
	{ VS_UV_FULLLIGHT, FS_SIMPLE },
	{ VS_UV_FULLLIGHT, FS_SIMPLE_NOAT },
	// skinned matfx, no gl3 equivalent
	{ VS_SKIN_ENV, FS_ENV },
	{ VS_SKIN_ENV, FS_ENV_NOAT },
	{ VS_SKIN_ENV_FULLLIGHT, FS_ENV },
	{ VS_SKIN_ENV_FULLLIGHT, FS_ENV_NOAT },
	{ VS_SKIN_UV, FS_SIMPLE },
	{ VS_SKIN_UV, FS_SIMPLE_NOAT },
	{ VS_SKIN_UV_FULLLIGHT, FS_SIMPLE },
	{ VS_SKIN_UV_FULLLIGHT, FS_SIMPLE_NOAT },
	// skin as curved triangles, with TCS_SKIN and TES_SKIN
	{ VS_SKIN_TESS, FS_SIMPLE },
	{ VS_SKIN_TESS, FS_SIMPLE_NOAT },
	{ VS_SKIN_TESS_FULLLIGHT, FS_SIMPLE },
	{ VS_SKIN_TESS_FULLLIGHT, FS_SIMPLE_NOAT },
};

static bool32
isTessShader(int shader)
{
	return shader >= SHADER_SKIN_TESS && shader <= SHADER_SKIN_TESS_FULLLIGHT_NOAT;
}

static bool32
isTessModule(int module)
{
	return module >= VS_SKIN_TESS;
}

static VkShaderModule modules[NUM_MODULES];
static bool32 moduleMotion[NUM_MODULES];

// shaders of the application, id NUM_SHADERS+i
struct ExtShader
{
	VkShaderModule vs, fs;
	VkShaderModule tcs, tes;	// null without tessellation
	uint64 hash;
	bool32 motion;	// hasShaderMotion
	Shader *shader;
};
static ExtShader *extShaders;
static int32 numExtShaders;

static const uint32 SPIRV_HEADER_WORDS = 5;
static const uint32 SPIRV_OP_DECORATE = 71;
static const uint32 SPIRV_DECORATION_SPEC_ID = 1;

// whether the spir-v has motion.glsl's specialization constant
static bool32
hasMotionSpec(const uint32 *code, size_t size)
{
	size_t n = size/4;
	for(size_t i = SPIRV_HEADER_WORDS; i < n; ){
		uint32 op = code[i] & 0xFFFF;
		uint32 len = code[i] >> 16;
		if(len == 0)
			return 0;
		if(op == SPIRV_OP_DECORATE && len == 4 && i+3 < n &&
		   code[i+2] == SPIRV_DECORATION_SPEC_ID && code[i+3] == MOTION_SPEC_ID)
			return 1;
		i += len;
	}
	return 0;
}

static bool32
createModule(const uint32 *code, size_t size, VkShaderModule *module)
{
	VkShaderModuleCreateInfo info = {};
	info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
	info.codeSize = size;
	info.pCode = code;
	if(vkCreateShaderModule(vkGlobals.device, &info, nil, module) != VK_SUCCESS){
		*module = VK_NULL_HANDLE;
		RWERROR((ERR_GENERAL, "vkCreateShaderModule failed"));
		return 0;
	}
	return 1;
}

bool32
openShaders(void)
{
	for(int i = 0; i < NUM_MODULES; i++){
		// their capability needs the feature
		if(isTessModule(i) && !vkGlobals.tessellation){
			modules[i] = VK_NULL_HANDLE;
			continue;
		}
		if(!createModule(moduleCode[i].code, moduleCode[i].size, &modules[i])){
			closeShaders();
			return 0;
		}
		moduleMotion[i] = hasMotionSpec(moduleCode[i].code, moduleCode[i].size);
	}
	return 1;
}

static void
destroyExtModules(ExtShader *e)
{
	if(e->vs != VK_NULL_HANDLE)
		vkDestroyShaderModule(vkGlobals.device, e->vs, nil);
	if(e->fs != VK_NULL_HANDLE)
		vkDestroyShaderModule(vkGlobals.device, e->fs, nil);
	if(e->tcs != VK_NULL_HANDLE)
		vkDestroyShaderModule(vkGlobals.device, e->tcs, nil);
	if(e->tes != VK_NULL_HANDLE)
		vkDestroyShaderModule(vkGlobals.device, e->tes, nil);
	e->vs = VK_NULL_HANDLE;
	e->fs = VK_NULL_HANDLE;
	e->tcs = VK_NULL_HANDLE;
	e->tes = VK_NULL_HANDLE;
}

void
closeShaders(void)
{
	for(int i = 0; i < NUM_MODULES; i++)
		if(modules[i] != VK_NULL_HANDLE){
			vkDestroyShaderModule(vkGlobals.device, modules[i], nil);
			modules[i] = VK_NULL_HANDLE;
		}
	// the application's shaders go with the device, it still destroys its Shader objects
	for(int32 i = 0; i < numExtShaders; i++)
		destroyExtModules(&extShaders[i]);
	rwFree(extShaders);
	extShaders = nil;
	numExtShaders = 0;
}

bool32
isShaderValid(int shader)
{
	if(shader >= 0 && shader < NUM_SHADERS)
		return !isTessShader(shader) || vkGlobals.tessellation;
	shader -= NUM_SHADERS;
	return shader >= 0 && shader < numExtShaders && extShaders[shader].vs != VK_NULL_HANDLE;
}

bool32
hasShaderMotion(int shader)
{
	if(shader >= 0 && shader < NUM_SHADERS){
		bool32 motion = moduleMotion[shaderModules[shader][0]] && moduleMotion[shaderModules[shader][1]];
		if(isTessShader(shader))
			motion = motion && moduleMotion[TCS_SKIN] && moduleMotion[TES_SKIN];
		return motion;
	}
	if(!isShaderValid(shader))
		return 0;
	return extShaders[shader-NUM_SHADERS].motion;
}

bool32
getShaderModules(int shader, VkShaderModule *vs, VkShaderModule *fs)
{
	if(shader >= 0 && shader < NUM_SHADERS){
		*vs = modules[shaderModules[shader][0]];
		*fs = modules[shaderModules[shader][1]];
		return 1;
	}
	if(!isShaderValid(shader))
		return 0;
	*vs = extShaders[shader-NUM_SHADERS].vs;
	*fs = extShaders[shader-NUM_SHADERS].fs;
	return 1;
}

bool32
getShaderTessModules(int shader, VkShaderModule *tcs, VkShaderModule *tes)
{
	if(!isShaderValid(shader))
		return 0;
	if(shader < NUM_SHADERS){
		if(!isTessShader(shader))
			return 0;
		*tcs = modules[TCS_SKIN];
		*tes = modules[TES_SKIN];
		return 1;
	}
	ExtShader *e = &extShaders[shader-NUM_SHADERS];
	if(e->tcs == VK_NULL_HANDLE)
		return 0;
	*tcs = e->tcs;
	*tes = e->tes;
	return 1;
}

uint64
getShaderHash(int shader)
{
	if(shader >= 0 && shader < NUM_SHADERS)
		return shader;
	shader -= NUM_SHADERS;
	if(shader < 0 || shader >= numExtShaders)
		return 0;
	return extShaders[shader].hash;
}

// fnv-1a
static uint64
hashCode(uint64 h, const uint32 *code, uint32 size)
{
	const uint8 *p = (const uint8*)code;
	for(uint32 i = 0; i < size; i++){
		h ^= p[i];
		h *= 0x100000001B3ULL;
	}
	return h;
}

static Shader*
createShader(const uint32 *vsCode, uint32 vsSize, const uint32 *tcsCode, uint32 tcsSize,
	const uint32 *tesCode, uint32 tesSize, const uint32 *fsCode, uint32 fsSize)
{
	ExtShader e = {};
	if(!createModule(vsCode, vsSize, &e.vs))
		return nil;
	if(!createModule(fsCode, fsSize, &e.fs) ||
	   (tcsCode && !createModule(tcsCode, tcsSize, &e.tcs)) ||
	   (tesCode && !createModule(tesCode, tesSize, &e.tes))){
		destroyExtModules(&e);
		return nil;
	}
	e.shader = rwNewT(Shader, 1, MEMDUR_EVENT | ID_DRIVER);
	e.shader->id = NUM_SHADERS + numExtShaders;
	e.hash = hashCode(hashCode(0xCBF29CE484222325ULL, vsCode, vsSize), fsCode, fsSize);
	if(tcsCode)
		e.hash = hashCode(hashCode(e.hash, tcsCode, tcsSize), tesCode, tesSize);
	e.hash |= 1ULL<<63;
	e.motion = hasMotionSpec(vsCode, vsSize) && hasMotionSpec(fsCode, fsSize) &&
		(tcsCode == nil || (hasMotionSpec(tcsCode, tcsSize) && hasMotionSpec(tesCode, tesSize)));
	extShaders = rwResizeT(ExtShader, extShaders, numExtShaders+1, MEMDUR_EVENT | ID_DRIVER);
	extShaders[numExtShaders++] = e;
	warmUpShader(e.shader->id, e.hash);
	return e.shader;
}

Shader*
Shader::create(const uint32 *vsCode, uint32 vsSize, const uint32 *fsCode, uint32 fsSize)
{
	return createShader(vsCode, vsSize, nil, 0, nil, 0, fsCode, fsSize);
}

Shader*
Shader::createTess(const uint32 *vsCode, uint32 vsSize, const uint32 *tcsCode, uint32 tcsSize,
	const uint32 *tesCode, uint32 tesSize, const uint32 *fsCode, uint32 fsSize)
{
	if(!vkGlobals.tessellation)
		return nil;
	return createShader(vsCode, vsSize, tcsCode, tcsSize, tesCode, tesSize, fsCode, fsSize);
}

void
Shader::use(void)
{
	setCurrentShader(this->id);
}

// pipelines don't need the modules once they're made
void
Shader::destroy(void)
{
	int32 i = this->id - NUM_SHADERS;
	if(i >= 0 && i < numExtShaders && extShaders[i].shader == this){
		destroyExtModules(&extShaders[i]);
		extShaders[i].shader = nil;
	}
	rwFree(this);
}

}
}

#endif
