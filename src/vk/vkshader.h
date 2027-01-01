// vulkan ports of the gl3 shaders
// set 0: dynamic uniform buffers State, Scene, Object, Bones, User
// set 1: tex0 and tex1 (env map)
//	a merged shader's (Shader::createMerged) is an array of NUM_MERGE_TEXTURES
// sets 2 and 3: the ray traced reflections' and their textures, with ray queries (shaders/rtreflect.glsl)
// gl clip space and texcoords are converted in the shaders as gl3 samples them
//
// application shaders
// an application registers its own spir-v pairs with Shader::create, the
// vulkan version of gl3::Shader::create. the result's id is set with
// Shader::use (or setCurrentShader) and drawn by drawInst like the built-in ones.
// the render cb api (setWorldMatrix, lightingCB, drawInst...) is in rwvkpipe.h.
// Shader::createTess adds tessellation control and evaluation stages, its
// draws are the pn triangles' patches of drawInstTess (shaders/pntess.glsl).
// their pipelines go into the keys file by a hash of the spir-v since the ids
// depend on the order of creation, Shader::create warms them up.
// the shaders are written like the ones in shaders/:
//	#version 450
//	#extension GL_GOOGLE_include_directive : require
//	#define USER_UNIFORMS vec4 u_tint;	// optional, see below
//	#include "header.vert"	// or header.frag, both include header_ubo.glsl
// and compiled to spir-v for vulkan 1.1 with the shaders directory as include path:
//	python gen.py <glslangValidator> -o out.spv.inc -n name src.vert [-DDEFINE ...]
// which writes a C array name_spv[] (gen.py without -o rebuilds the built-in shaders).
// the defines of the gl3 variants work the same: DIRECTIONALS, POINTLIGHTS and
// SPOTLIGHTS for the full lighting vertex shader that (vsBits & VSLIGHT_MASK) picks,
// NO_ALPHATEST for the fragment shader used when getAlphaTest() is false.
// vertex inputs are ATTRIB_* of vkpipe.h, all of pos..tex1 are always bound.
//
// application uniforms
// registerUniform(name, type) adds a member to the User block (set 0, binding 4,
// USER_UNIFORM_SIZE bytes), setUniform(id, data) writes it for the next draws.
// members are laid out in the order of registration, vec4, ivec4 and mat4 are
// all 16 byte aligned in std140 so the block declares them in the same order:
//	u_tint = registerUniform("u_tint", UNIFORM_VEC4);	// app
//	#define USER_UNIFORMS vec4 u_tint;	// glsl, before the header

namespace rw {
namespace vk {

enum {
	MAX_LIGHTS = 8,
	MAX_BONES = 64
};

struct UniformState
{
	float32 alphaRefLow;
	float32 alphaRefHigh;
	float32 pad[2];
	float32 fogStart;
	float32 fogEnd;
	float32 fogRange;
	float32 fogDisable;
	RGBAf fogColor;
};

struct UniformScene
{
	float32 proj[16];
	float32 view[16];
	// the batched draws' records and light sets (drawInstBatched), device addresses
	uint32 batchAddr[4];
};

// changes with every draw
struct UniformPush
{
	RawMatrix world;
	RGBAf matColor;
	float32 surfProps[4];	// amb, spec, diff, extra
	float32 tessParams[4];	// max factor, error scale, curve amount, unused (setupTessellation)
};

struct UniformObject
{
	RGBAf ambLight;
	V4d lightParams[MAX_LIGHTS];	// type, radius, minusCosAngle, hardSpot
	V4d lightPosition[MAX_LIGHTS];
	V4d lightDirection[MAX_LIGHTS];
	RGBAf lightColor[MAX_LIGHTS];
	float32 texMatrix0[16];	// uv anim
	float32 texMatrix[16];	// env map
	RGBAf colorClamp;
	RGBAf envColor;
	float32 fxparams[4];	// shininess, disableFBA
	float32 xform[4];	// im2d
};

struct UniformBones
{
	float32 boneMatrices[MAX_BONES][16];
};

// USER_UNIFORM_SIZE bytes, see registerUniform in rwvkpipe.h
struct UniformUser
{
	float32 data[USER_UNIFORM_SIZE/4];
};

enum {
	SET_UNIFORMS = 0,
	SET_TEXTURES = 1,
	SET_RT_REFLECT = 2,
	SET_RT_TEXTURES = 3,

	BINDING_STATE = 0,
	BINDING_SCENE = 1,
	BINDING_OBJECT = 2,
	BINDING_BONES = 3,
	BINDING_USER = 4,
	NUM_UNIFORM_BINDINGS = 5,

	BINDING_TEX0 = 0,
	BINDING_TEX1 = 1,
	BINDING_TEX2 = 2,	// the scene copy's depth levels of the screen space reflections
	NUM_TEXTURE_BINDINGS = 3,

	// in place of SET_TEXTURES' with the merged meshes' shaders (Shader::createMerged), keep in sync with the app's
	NUM_MERGE_TEXTURES = 8
};

bool32 openShaders(void);
void closeShaders(void);
// false for an id that isn't a registered shader
bool32 getShaderModules(int shader, VkShaderModule *vs, VkShaderModule *fs);
// false for a shader without tessellation stages
bool32 getShaderTessModules(int shader, VkShaderModule *tcs, VkShaderModule *tes);
bool32 isShaderValid(int shader);
// stable over runs: the id of a built-in shader, a hash of the spir-v with the top bit set otherwise
uint64 getShaderHash(int shader);
// its textures are the merged meshes'
bool32 isMergeShader(int shader);

}
}
