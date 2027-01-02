#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
#include <algorithm>
#include <thread>
#include <atomic>
#include <system_error>
#ifdef _WIN32
#include <windows.h>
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
#include "vkstream.h"
#include "vkraster.h"
#include "vkshader.h"
#include "vkstate.h"
#include "vkcontext.h"
#include "vkpipe.h"
#include "vktarget.h"
#include "vkscene.h"
#include "vkrt.h"
#include "vkprofile.h"
#include <mutex>
#include <unordered_map>
#include <vector>
#include <tracy/Tracy.hpp>

#define PLUGIN_ID 0

namespace rw {
namespace vk {

// the alpha test compares 8-bit alphas as d3d and the ps2 did, its bounds half a step off the ref: an alpha at the
// ref (the cars' glass, 128 under the dual pass's 128) doesn't pass or fail by the interpolation's rounding per pixel
static const float32 ALPHA_HALF_STEP = 0.5f/255.0f;

#define PIPELINE_CACHE_FILE "vkpipeline.cache"
#define PIPELINE_CACHE_TMP "vkpipeline.cache.tmp"
#define PIPELINE_KEYS_FILE "vkpipeline.keys"
#define PIPELINE_KEYS_TMP "vkpipeline.keys.tmp"
#define PIPELINE_KEYS_MAGIC 0x53504B56	// "VKPS"
#define PIPELINE_KEYS_VERSION 6
#define PIPELINE_SAVE_FRAMES 600	// save a changed cache at most this often
#define UNIFORM_RING_SIZE (16*1024*1024)	// initial size per frame, grows
#define PART_UNIFORM_RING_SIZE (512*1024)
#define SETS_PER_POOL 4096
#define PIPELINE_MAP_SIZE 8192	// 4096 pipelines before it grows

// the main thread's
static DrawContext mainContext;
thread_local DrawContext *dc = &mainContext;
static DrawContext lentContext;	// of the thread that lent its own

void
lendStates(bool32 on)
{
	if(on){
		assert(dc == &mainContext);
		lentContext = mainContext;
		lentContext.batch = nil;
		dc = &lentContext;
	}else{
		assert(dc == &lentContext);
		dc = &mainContext;
	}
}

VkPipelineLayout pipelineLayout;
// its textures are NUM_MERGE_TEXTURES ones. set 0 and the push constants are the same as the other's
static VkPipelineLayout mergePipelineLayout;
uint32 recordSerial = 1;
static VkDescriptorSetLayout uniformSetLayout, textureSetLayout, mergeSetLayout;
static VkPipelineCache pipelineCache;
static char cacheDir[1024];

// members of the User block, ids NUM_UNIFORMS+i
struct UserUniform
{
	char name[32];
	UniformType type;
	int32 num;
	uint32 offset;
	uint32 size;
};
#define MAX_USER_UNIFORMS 32
static UserUniform userUniforms[MAX_USER_UNIFORMS];
static int32 numUserUniforms;
static uint32 userUniformSize;

/*
 * uniform ring buffers, one per frame
 * a full ring is replaced by a bigger one, the old one dies with the frame
 */

struct UniformRing {
	VkBuffer buf;
	VmaAllocation alloc;
	uint8 *data;
	uint32 size;
	VkDescriptorPool pool;	// holds just the set
	VkDescriptorSet set;
};
// a context's, the parts have their own
struct UniformRings {
	UniformRing rings[VK_MAX_FRAMES];
	uint32 pos;
};
static UniformRings mainUniforms;
static uint32 ringAlign;

/*
 * texture descriptor sets, cached per (view, sampler) of both stages
 * dropped when a raster's image is replaced or destroyed, the set is
 * reused once the frames that may use it have finished
 */

struct TexSetEntry {
	Raster *rasters[NUM_TEXTURE_BINDINGS];
	VkImageView views[NUM_TEXTURE_BINDINGS];
	VkSampler samplers[NUM_TEXTURE_BINDINGS];
	VkDescriptorSet set;
	int32 next;	// in bucket or free entry list
};
static TexSetEntry *texSets;
static int32 numTexSets, maxTexSets;
static int32 freeTexSetEntry = -1;
static int32 *texSetBuckets;
static uint32 numTexSetBuckets;	// power of two
// bumped when all sets go away, invalidates the sets cached in rasters
static uint32 texSetEpoch = 1;
// optimisation: the last sets of more than one texture by their rasters and sampling, without the hashing
// getTextureSet does. dropTexSets and the epoch invalidate them
struct TexComboEntry
{
	Raster *rasters[NUM_TEXTURE_BINDINGS];
	uint32 sampling[NUM_TEXTURE_BINDINGS];
	uint32 epoch;
	VkDescriptorSet set;
};
#define TEX_COMBO_SIZE 256
static TexComboEntry mainTexCombos[TEX_COMBO_SIZE];
// how many entries reference rasters with this hash, to skip the scan on eviction
#define RASTER_COUNT_SIZE 4096
static uint16 rasterCounts[RASTER_COUNT_SIZE];
static VkDescriptorPool *texPools;
static int32 numTexPools;
static int32 texPoolUsed;	// sets allocated from the last pool
static VkDescriptorPool spareTexPool;	// made in beginFrameState before the last one runs out
static VkDescriptorSet *freeSets;	// dropped sets that are safe to rewrite
static int32 numFreeSets, maxFreeSets;

// for the texture sets, the samplers and the pipelines, the parts' threads look them up too
static std::mutex cacheLock;

/*
 * parts of the frame's draws that other threads build
 */

struct DrawPart
{
	DrawContext context;
	DrawContext *prev;	// of the thread that builds it
	UniformRings uniforms;
	TexComboEntry texCombos[TEX_COMBO_SIZE];
	struct BatchPass *batch;
};
#define MAX_DRAW_PARTS 32
static DrawPart *parts[MAX_DRAW_PARTS];
static int32 numParts;	// queued this frame

// what reads the uniforms and push constants, the pn triangles' stages with tessellation
static VkShaderStageFlags
uniformStages(void)
{
	VkShaderStageFlags stages = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
	if(vkGlobals.tessellation)
		stages |= VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT | VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT;
	return stages;
}

// shaders read all of pos..tex1, attributes a layout doesn't have come from a stride 0 buffer of zeroes
#define ZERO_BINDING 7
// the batched draws' records without bindless
#define INSTANCE_BINDING 6
#define NUM_SHADER_INPUTS 7
// a merged draw's records' uniform block, and the merged draws' indices of a frame, in bytes
static const uint32 mergeTableSize = 16384;
static const VkDeviceSize mergeIndexSize = 2<<20;
static VkBuffer zeroBuffer;
static VmaAllocation zeroAlloc;

// a pipeline as it goes into the keys file, with the layout unless it's dynamic
struct PipelineRecord {
	PipelineKey key;	// shader is set from shaderHash when read
	uint64 shaderHash;
	int32 numBindings;
	int32 numAttribs;
	VkVertexInputBindingDescription bindings[MAX_VTX_BINDINGS];
	VkVertexInputAttributeDescription attribs[MAX_VTX_ATTRIBS];
};

struct PipelineKeysHeader {
	uint32 magic;
	uint32 version;
	uint32 vendorID;
	uint32 deviceID;
	uint32 vertexInputDynamic;
	uint32 extendedDynamicState;
	uint32 recordSize;
};
static FILE *keysFile;	// new pipelines are appended
// records of application shaders that aren't created yet
static PipelineRecord *pendingRecs;
static int32 numPendingRecs;
static bool32 cacheDirty;
static uint32 framesSinceSave;

static void dropTexSets(Raster *raster);

static VkImage whiteImage;
static VmaAllocation whiteAlloc;
static VkImageView whiteView;

static float maxAnisotropy;

static VkBlendFactor blendMap[] = {
	VK_BLEND_FACTOR_ZERO,	// actually invalid
	VK_BLEND_FACTOR_ZERO,
	VK_BLEND_FACTOR_ONE,
	VK_BLEND_FACTOR_SRC_COLOR,
	VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR,
	VK_BLEND_FACTOR_SRC_ALPHA,
	VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
	VK_BLEND_FACTOR_DST_ALPHA,
	VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA,
	VK_BLEND_FACTOR_DST_COLOR,
	VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR,
	VK_BLEND_FACTOR_SRC_ALPHA_SATURATE,
};

static VkStencilOp stencilOpMap[] = {
	VK_STENCIL_OP_KEEP,	// actually invalid
	VK_STENCIL_OP_KEEP,
	VK_STENCIL_OP_ZERO,
	VK_STENCIL_OP_REPLACE,
	VK_STENCIL_OP_INCREMENT_AND_CLAMP,
	VK_STENCIL_OP_DECREMENT_AND_CLAMP,
	VK_STENCIL_OP_INVERT,
	VK_STENCIL_OP_INCREMENT_AND_WRAP,
	VK_STENCIL_OP_DECREMENT_AND_WRAP
};

static VkCompareOp stencilFuncMap[] = {
	VK_COMPARE_OP_NEVER,	// actually invalid
	VK_COMPARE_OP_NEVER,
	VK_COMPARE_OP_LESS,
	VK_COMPARE_OP_EQUAL,
	VK_COMPARE_OP_LESS_OR_EQUAL,
	VK_COMPARE_OP_GREATER,
	VK_COMPARE_OP_NOT_EQUAL,
	VK_COMPARE_OP_GREATER_OR_EQUAL,
	VK_COMPARE_OP_ALWAYS
};

/*
 * pipeline hash map, open addressing
 */

struct PipelineEntry {
	PipelineKey key;
	VkPipeline pipeline;
};
static PipelineEntry *pipelineMap;
static uint32 pipelineMapSize;	// power of two
static uint32 numPipelines;

static uint64
fnv1a(const void *data, size_t size, uint64 h = 0xcbf29ce484222325ULL)
{
	const uint8 *p = (const uint8*)data;
	while(size--){
		h ^= *p++;
		h *= 0x100000001b3ULL;
	}
	return h;
}

static PipelineEntry*
findPipelineEntry(const PipelineKey *key)
{
	uint32 i = (uint32)fnv1a(key, sizeof(*key)) & (pipelineMapSize-1);
	for(;;){
		PipelineEntry *e = &pipelineMap[i];
		if(e->pipeline == VK_NULL_HANDLE || memcmp(&e->key, key, sizeof(*key)) == 0)
			return e;
		i = (i+1) & (pipelineMapSize-1);
	}
}

static void
growPipelineMap(void)
{
	PipelineEntry *old = pipelineMap;
	uint32 oldSize = pipelineMapSize;
	pipelineMapSize = oldSize ? oldSize*2 : 256;
	pipelineMap = rwNewT(PipelineEntry, pipelineMapSize, MEMDUR_EVENT | ID_DRIVER);
	memset(pipelineMap, 0, pipelineMapSize*sizeof(PipelineEntry));
	for(uint32 i = 0; i < oldSize; i++)
		if(old[i].pipeline != VK_NULL_HANDLE)
			*findPipelineEntry(&old[i].key) = old[i];
	rwFree(old);
}

/*
 * pipeline creation
 */

// the state that is set with commands, for the key where the driver doesn't have them. what a disabled test has doesn't
// split it
static uint32
packDynState(const VkDynState *s)
{
	uint32 k = s->topology | s->cullMode<<4 | s->frontFace<<6;
	if(s->depthTest)
		k |= 1<<7 | (s->depthWrite ? 1<<8 : 0) | s->depthCompare<<9;
	if(s->stencilTest)
		k |= 1<<12 | s->stencilFail<<13 | s->stencilPass<<16 | s->stencilZFail<<19 | s->stencilCompare<<22 |
			s->stencilBackZFail<<25;
	return k;
}

// in a key's blend: the colour stays as it is, and nothing's discarded either
enum {
	BLEND_KEEPS_COLOR = 1<<9,
	BLEND_NO_FRAGMENTS = 1<<10
};

static VkResult
createPipeline(const PipelineRecord *rec, VkPipelineCreateFlags flags, VkPipeline *pipeline)
{
	const PipelineKey *key = &rec->key;
	VkShaderModule vs, fs, tcs, tes;
	if(!getShaderModules(key->shader, &vs, &fs))
		return VK_ERROR_INITIALIZATION_FAILED;
	// the pn triangles' patches
	bool32 tess = getShaderTessModules(key->shader, &tcs, &tes);
	if(tess != (key->topologyClass == 3))
		return VK_ERROR_INITIALIZATION_FAILED;

	VkPipelineShaderStageCreateInfo stages[4] = {};
	stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
	stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
	stages[0].module = vs;
	stages[0].pName = "main";
	stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
	stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
	stages[1].module = fs;
	stages[1].pName = "main";
	stages[2].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
	stages[2].stage = VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT;
	stages[2].module = tess ? tcs : VK_NULL_HANDLE;
	stages[2].pName = "main";
	stages[3].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
	stages[3].stage = VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT;
	stages[3].module = tess ? tes : VK_NULL_HANDLE;
	stages[3].pName = "main";

	// gl's domain, so the shaders' ccw keeps the triangles' winding
	VkPipelineTessellationDomainOriginStateCreateInfo domain = {};
	domain.sType = VK_STRUCTURE_TYPE_PIPELINE_TESSELLATION_DOMAIN_ORIGIN_STATE_CREATE_INFO;
	domain.domainOrigin = VK_TESSELLATION_DOMAIN_ORIGIN_LOWER_LEFT;
	VkPipelineTessellationStateCreateInfo tessState = {};
	tessState.sType = VK_STRUCTURE_TYPE_PIPELINE_TESSELLATION_STATE_CREATE_INFO;
	tessState.pNext = &domain;
	tessState.patchControlPoints = TESS_PATCH_SIZE;

	VkPipelineVertexInputStateCreateInfo vertexInput = {};
	vertexInput.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
	vertexInput.vertexBindingDescriptionCount = rec->numBindings;
	vertexInput.pVertexBindingDescriptions = rec->bindings;
	vertexInput.vertexAttributeDescriptionCount = rec->numAttribs;
	vertexInput.pVertexAttributeDescriptions = rec->attribs;

	// topology itself is dynamic, only the class matters
	static VkPrimitiveTopology classTopology[] = {
		VK_PRIMITIVE_TOPOLOGY_POINT_LIST,
		VK_PRIMITIVE_TOPOLOGY_LINE_LIST,
		VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
		VK_PRIMITIVE_TOPOLOGY_PATCH_LIST
	};
	VkPipelineInputAssemblyStateCreateInfo inputAssembly = {};
	inputAssembly.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
	inputAssembly.topology = classTopology[key->topologyClass];

	VkPipelineViewportStateCreateInfo viewport = {};
	viewport.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
	viewport.viewportCount = 1;
	viewport.scissorCount = 1;

	VkPipelineRasterizationStateCreateInfo raster = {};
	raster.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
	raster.polygonMode = VK_POLYGON_MODE_FILL;
	raster.lineWidth = 1.0f;

	VkPipelineMultisampleStateCreateInfo multisample = {};
	multisample.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
	multisample.rasterizationSamples = (VkSampleCountFlagBits)key->samples;

	VkPipelineDepthStencilStateCreateInfo depthStencil = {};
	depthStencil.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;

	VkPipelineColorBlendAttachmentState blendAttach = {};
	blendAttach.blendEnable = key->blend & 1;
	blendAttach.srcColorBlendFactor = blendMap[(key->blend>>1) & 0xF];
	blendAttach.dstColorBlendFactor = blendMap[(key->blend>>5) & 0xF];
	blendAttach.colorBlendOp = VK_BLEND_OP_ADD;
	blendAttach.srcAlphaBlendFactor = blendAttach.srcColorBlendFactor;
	blendAttach.dstAlphaBlendFactor = blendAttach.dstColorBlendFactor;
	blendAttach.alphaBlendOp = VK_BLEND_OP_ADD;
	blendAttach.colorWriteMask = (key->blend & BLEND_KEEPS_COLOR) ? 0 : VK_COLOR_COMPONENT_R_BIT |
		VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;

	VkPipelineColorBlendStateCreateInfo blend = {};
	blend.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
	blend.attachmentCount = key->colorFormat != VK_FORMAT_UNDEFINED ? 1 : 0;
	blend.pAttachments = &blendAttach;

	// the first five were always dynamic
	static VkDynamicState dynStates[] = {
		VK_DYNAMIC_STATE_VIEWPORT,
		VK_DYNAMIC_STATE_SCISSOR,
		VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK,
		VK_DYNAMIC_STATE_STENCIL_WRITE_MASK,
		VK_DYNAMIC_STATE_STENCIL_REFERENCE,
		VK_DYNAMIC_STATE_CULL_MODE,
		VK_DYNAMIC_STATE_FRONT_FACE,
		VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY,
		VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE,
		VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE,
		VK_DYNAMIC_STATE_DEPTH_COMPARE_OP,
		VK_DYNAMIC_STATE_STENCIL_TEST_ENABLE,
		VK_DYNAMIC_STATE_STENCIL_OP,
	};
	VkDynamicState dyn[nelem(dynStates) + 2];
	uint32 numDyn = vkGlobals.extendedDynamicState ? nelem(dynStates) : 5;
	memcpy(dyn, dynStates, numDyn*sizeof(*dynStates));
	if(!vkGlobals.extendedDynamicState){
		uint32 k = key->dynState;
		inputAssembly.topology = (VkPrimitiveTopology)(k & 0xF);
		raster.cullMode = k>>4 & 3;
		raster.frontFace = (VkFrontFace)(k>>6 & 1);
		depthStencil.depthTestEnable = k>>7 & 1;
		depthStencil.depthWriteEnable = k>>8 & 1;
		depthStencil.depthCompareOp = (VkCompareOp)(k>>9 & 7);
		depthStencil.stencilTestEnable = k>>12 & 1;
		depthStencil.front.failOp = (VkStencilOp)(k>>13 & 7);
		depthStencil.front.passOp = (VkStencilOp)(k>>16 & 7);
		depthStencil.front.depthFailOp = (VkStencilOp)(k>>19 & 7);
		depthStencil.front.compareOp = (VkCompareOp)(k>>22 & 7);
		depthStencil.back = depthStencil.front;
		depthStencil.back.depthFailOp = (VkStencilOp)(k>>25 & 7);
	}
	if(vkGlobals.vertexInputDynamic)
		dyn[numDyn++] = VK_DYNAMIC_STATE_VERTEX_INPUT_EXT;
	if(vkGlobals.shadingRate)
		dyn[numDyn++] = VK_DYNAMIC_STATE_FRAGMENT_SHADING_RATE_KHR;
	VkPipelineDynamicStateCreateInfo dynamic = {};
	dynamic.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
	dynamic.dynamicStateCount = numDyn;
	dynamic.pDynamicStates = dyn;

	VkPipelineRenderingCreateInfo rendering = {};
	rendering.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
	rendering.colorAttachmentCount = blend.attachmentCount;
	rendering.pColorAttachmentFormats = &key->colorFormat;
	rendering.depthAttachmentFormat = key->depthFormat;
	if(hasStencil(key->depthFormat))
		rendering.stencilAttachmentFormat = key->depthFormat;

	VkGraphicsPipelineCreateInfo info = {};
	info.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
	info.pNext = &rendering;
	info.flags = flags;
	// optimisation: only the depth and stencil are wanted, the fragment shader isn't run for them
	info.stageCount = tess ? 4 : (key->blend & BLEND_NO_FRAGMENTS) ? 1 : 2;
	info.pStages = stages;
	info.pTessellationState = tess ? &tessState : nil;
	info.pVertexInputState = vkGlobals.vertexInputDynamic ? nil : &vertexInput;
	info.pInputAssemblyState = &inputAssembly;
	info.pViewportState = &viewport;
	info.pRasterizationState = &raster;
	info.pMultisampleState = &multisample;
	info.pDepthStencilState = &depthStencil;
	info.pColorBlendState = &blend;
	info.pDynamicState = &dynamic;
	info.layout = isMergeShader(key->shader) ? mergePipelineLayout : pipelineLayout;

	*pipeline = VK_NULL_HANDLE;
	return vkCreateGraphicsPipelines(vkGlobals.device, pipelineCache, 1, &info, nil, pipeline);
}

static VkPipeline
getPipeline(const PipelineKey *key)
{
	std::lock_guard<std::mutex> l(cacheLock);
	if((numPipelines+1)*2 > pipelineMapSize)
		growPipelineMap();
	PipelineEntry *e = findPipelineEntry(key);
	if(e->pipeline == VK_NULL_HANDLE){
		static PipelineRecord rec;	// pad stays zero for the keys file
		rec.key = *key;
		rec.shaderHash = getShaderHash(key->shader);
		rec.numBindings = 0;
		rec.numAttribs = 0;
		if(!vkGlobals.vertexInputDynamic){
			rec.numBindings = dc->curNumBindings;
			rec.numAttribs = dc->curNumAttribs;
			memcpy(rec.bindings, dc->curBindings, dc->curNumBindings*sizeof(*dc->curBindings));
			memcpy(rec.attribs, dc->curAttribs, dc->curNumAttribs*sizeof(*dc->curAttribs));
		}
		VkPipeline p;
		if(createPipeline(&rec, 0, &p) != VK_SUCCESS){
			RWERROR((ERR_GENERAL, "vkCreateGraphicsPipelines failed"));
			return VK_NULL_HANDLE;
		}
		e->key = *key;
		e->pipeline = p;
		numPipelines++;
		cacheDirty = 1;
		if(keysFile){
			fwrite(&rec, sizeof(rec), 1, keysFile);
			fflush(keysFile);
		}
	}
	return e->pipeline;
}

static void
destroyPipelines(void)
{
	for(uint32 i = 0; i < pipelineMapSize; i++)
		if(pipelineMap[i].pipeline != VK_NULL_HANDLE)
			vkDestroyPipeline(vkGlobals.device, pipelineMap[i].pipeline, nil);
	rwFree(pipelineMap);
	pipelineMap = nil;
	pipelineMapSize = 0;
	numPipelines = 0;
}

/*
 * warm-up from the keys of earlier runs
 * pipelines the cache has are made right away, the rest compile on all cores
 */

void
setCacheDir(const char *path)
{
	if(strlen(path) < sizeof(cacheDir))
		strcpy(cacheDir, path);
}

// a cache file's path, utf-8
struct CachePath
{
	char path[sizeof(cacheDir) + 32];

	CachePath(const char *name)
	{
		snprintf(path, sizeof(path), "%s%s%s", cacheDir, cacheDir[0] ? "/" : "", name);
	}
};

static FILE*
openCacheFile(const char *name, const char *mode)
{
	CachePath file(name);
#ifdef _WIN32
	// fopen takes the ansi codepage
	wchar_t wpath[MAX_PATH], wmode[8];
	if(MultiByteToWideChar(CP_UTF8, 0, file.path, -1, wpath, MAX_PATH) == 0 ||
	   MultiByteToWideChar(CP_UTF8, 0, mode, -1, wmode, nelem(wmode)) == 0)
		return nil;
	return _wfopen(wpath, wmode);
#else
	return fopen(file.path, mode);
#endif
}

static void
removeCacheFile(const char *name)
{
	CachePath file(name);
#ifdef _WIN32
	wchar_t wpath[MAX_PATH];
	if(MultiByteToWideChar(CP_UTF8, 0, file.path, -1, wpath, MAX_PATH) != 0)
		_wremove(wpath);
#else
	remove(file.path);
#endif
}

// rename that replaces an existing file, windows' rename doesn't
static bool32
replaceCacheFile(const char *fromName, const char *toName)
{
	CachePath from(fromName), to(toName);
#ifdef _WIN32
	wchar_t wfrom[MAX_PATH], wto[MAX_PATH];
	if(MultiByteToWideChar(CP_UTF8, 0, from.path, -1, wfrom, MAX_PATH) == 0 ||
	   MultiByteToWideChar(CP_UTF8, 0, to.path, -1, wto, MAX_PATH) == 0)
		return 0;
	return MoveFileExW(wfrom, wto, MOVEFILE_REPLACE_EXISTING) != 0;
#else
	return rename(from.path, to.path) == 0;
#endif
}

static bool32
validRecord(const PipelineRecord *rec)
{
	const PipelineKey *k = &rec->key;
	if(!isShaderValid(k->shader) || k->topologyClass > 3 ||
	   (k->dynState & 0xF) > VK_PRIMITIVE_TOPOLOGY_PATCH_LIST ||
	   ((k->blend>>1) & 0xF) >= nelem(blendMap) || ((k->blend>>5) & 0xF) >= nelem(blendMap))
		return 0;
	if(vkGlobals.vertexInputDynamic)
		return rec->numBindings == 0 && rec->numAttribs == 0 && k->layoutHash == 0;
	if(rec->numBindings <= 0 || rec->numBindings > MAX_VTX_BINDINGS ||
	   rec->numAttribs <= 0 || rec->numAttribs > MAX_VTX_ATTRIBS)
		return 0;
	for(int32 i = 0; i < rec->numBindings; i++)
		if(rec->bindings[i].binding > ZERO_BINDING)
			return 0;
	for(int32 i = 0; i < rec->numAttribs; i++)
		if(rec->attribs[i].binding > ZERO_BINDING || rec->attribs[i].location >= MAX_VTX_ATTRIBS)
			return 0;
	return 1;
}

static void
compileRecords(PipelineRecord *recs, VkPipeline *pipelines, int32 *todo, int32 numTodo)
{
	std::atomic<int32> next(0);
	auto work = [&](){
		int32 i;
		while((i = next++) < numTodo)
			if(createPipeline(&recs[todo[i]], 0, &pipelines[todo[i]]) != VK_SUCCESS)
				pipelines[todo[i]] = VK_NULL_HANDLE;
	};
	int32 numThreads = (int32)std::thread::hardware_concurrency();
	if(numThreads > numTodo) numThreads = numTodo;
	if(numThreads < 1) numThreads = 1;
	std::thread *threads = new std::thread[numThreads-1];
	int32 numStarted = 0;
	// what doesn't get a thread is done by this one
	try{
		for(; numStarted < numThreads-1; numStarted++)
			threads[numStarted] = std::thread(work);
	}catch(const std::system_error &){
	}
	work();
	for(int32 i = 0; i < numStarted; i++)
		threads[i].join();
	delete[] threads;
}

// writeKeys is false for records that are already in the keys file
static void
warmUpPipelines(PipelineRecord *recs, int32 numRecs, bool32 writeKeys)
{
	VkPipeline *pipelines = rwNewT(VkPipeline, numRecs, MEMDUR_FUNCTION | ID_DRIVER);
	int32 *todo = rwNewT(int32, numRecs, MEMDUR_FUNCTION | ID_DRIVER);
	int32 numTodo = 0;
	for(int32 i = 0; i < numRecs; i++){
		pipelines[i] = VK_NULL_HANDLE;
		if(validRecord(&recs[i]))
			todo[numTodo++] = i;
	}
	// cache hits first, they don't need the threads
	int32 numMisses = 0;
	for(int32 i = 0; i < numTodo; i++){
		int32 r = todo[i];
		VkResult res = vkGlobals.cacheControl ?
			createPipeline(&recs[r], VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT, &pipelines[r]) :
			VK_PIPELINE_COMPILE_REQUIRED;
		if(res != VK_SUCCESS){
			pipelines[r] = VK_NULL_HANDLE;
			todo[numMisses++] = r;
		}
	}
	if(numMisses > 0){
		compileRecords(recs, pipelines, todo, numMisses);
		cacheDirty = 1;
	}
	for(int32 i = 0; i < numRecs; i++){
		if(pipelines[i] == VK_NULL_HANDLE)
			continue;
		if((numPipelines+1)*2 > pipelineMapSize)
			growPipelineMap();
		PipelineEntry *e = findPipelineEntry(&recs[i].key);
		if(e->pipeline != VK_NULL_HANDLE){
			// duplicate record
			vkDestroyPipeline(vkGlobals.device, pipelines[i], nil);
			continue;
		}
		e->key = recs[i].key;
		e->pipeline = pipelines[i];
		numPipelines++;
		if(keysFile && writeKeys)
			fwrite(&recs[i], sizeof(PipelineRecord), 1, keysFile);
	}
	rwFree(todo);
	rwFree(pipelines);
}

static void
openPipelineKeys(void)
{
	PipelineKeysHeader want = {};
	want.magic = PIPELINE_KEYS_MAGIC;
	want.version = PIPELINE_KEYS_VERSION;
	want.vendorID = vkGlobals.props.vendorID;
	want.deviceID = vkGlobals.props.deviceID;
	want.vertexInputDynamic = !!vkGlobals.vertexInputDynamic;
	want.extendedDynamicState = !!vkGlobals.extendedDynamicState;
	want.recordSize = sizeof(PipelineRecord);

	PipelineRecord *recs = nil;
	int32 numRecs = 0;
	FILE *f = openCacheFile(PIPELINE_KEYS_FILE, "rb");
	if(f){
		PipelineKeysHeader head;
		if(fread(&head, sizeof(head), 1, f) == 1 && memcmp(&head, &want, sizeof(head)) == 0){
			fseek(f, 0, SEEK_END);
			long len = ftell(f) - (long)sizeof(head);
			fseek(f, sizeof(head), SEEK_SET);
			int32 n = (int32)(len / (long)sizeof(PipelineRecord));
			if(n > 0){
				recs = rwNewT(PipelineRecord, n, MEMDUR_FUNCTION | ID_DRIVER);
				numRecs = (int32)fread(recs, sizeof(PipelineRecord), n, f);
			}
		}
		fclose(f);
	}
	// rewritten with what was made: drops other devices' records, duplicates and torn writes
	keysFile = openCacheFile(PIPELINE_KEYS_TMP, "wb");
	if(keysFile)
		fwrite(&want, sizeof(want), 1, keysFile);
	// built-in shaders are made now, the application's when it creates them
	int32 numBuiltin = 0;
	for(int32 i = 0; i < numRecs; i++){
		if(recs[i].shaderHash < NUM_SHADERS){
			recs[i].key.shader = (int32)recs[i].shaderHash;
			recs[numBuiltin++] = recs[i];
		}else if(recs[i].shaderHash & 1ULL<<63){
			if(pendingRecs == nil)
				pendingRecs = rwNewT(PipelineRecord, numRecs, MEMDUR_EVENT | ID_DRIVER);
			pendingRecs[numPendingRecs] = recs[i];
			// kept in the file even when the shader doesn't come this run
			if(keysFile)
				fwrite(&pendingRecs[numPendingRecs], sizeof(PipelineRecord), 1, keysFile);
			numPendingRecs++;
		}
	}
	if(numBuiltin > 0)
		warmUpPipelines(recs, numBuiltin, 1);
	rwFree(recs);
	if(keysFile == nil)
		return;
	// a crash before this leaves the old file intact, new pipelines are appended after
	bool32 ok = fclose(keysFile) == 0;
	keysFile = nil;
	if(ok && replaceCacheFile(PIPELINE_KEYS_TMP, PIPELINE_KEYS_FILE))
		keysFile = openCacheFile(PIPELINE_KEYS_FILE, "ab");
	else
		removeCacheFile(PIPELINE_KEYS_TMP);
}

void
warmUpShader(int shader, uint64 hash)
{
	int32 n = 0;
	for(int32 i = 0; i < numPendingRecs; i++)
		if(pendingRecs[i].shaderHash == hash)
			n++;
	if(n == 0)
		return;
	PipelineRecord *recs = rwNewT(PipelineRecord, n, MEMDUR_FUNCTION | ID_DRIVER);
	int32 j = 0, k = 0;
	for(int32 i = 0; i < numPendingRecs; i++)
		if(pendingRecs[i].shaderHash == hash){
			recs[j] = pendingRecs[i];
			recs[j++].key.shader = shader;
		}else
			pendingRecs[k++] = pendingRecs[i];
	numPendingRecs = k;
	warmUpPipelines(recs, n, 0);
	rwFree(recs);
}

/*
 * pipeline cache on disk
 */

static void
loadPipelineCache(void)
{
	void *data = nil;
	size_t size = 0;
	FILE *f = openCacheFile(PIPELINE_CACHE_FILE, "rb");
	if(f){
		fseek(f, 0, SEEK_END);
		long len = ftell(f);
		fseek(f, 0, SEEK_SET);
		if(len > 0){
			data = rwMalloc(len, MEMDUR_FUNCTION | ID_DRIVER);
			size = fread(data, 1, len, f);
		}
		fclose(f);
	}
	// drivers should check this too, not all do
	VkPipelineCacheHeaderVersionOne *head = (VkPipelineCacheHeaderVersionOne*)data;
	if(size < sizeof(*head) || head->headerSize < sizeof(*head) ||
	   head->headerVersion != VK_PIPELINE_CACHE_HEADER_VERSION_ONE ||
	   head->vendorID != vkGlobals.props.vendorID || head->deviceID != vkGlobals.props.deviceID ||
	   memcmp(head->pipelineCacheUUID, vkGlobals.props.pipelineCacheUUID, VK_UUID_SIZE) != 0)
		size = 0;
	VkPipelineCacheCreateInfo info = {};
	info.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
	info.initialDataSize = size;
	info.pInitialData = data;
	if(vkCreatePipelineCache(vkGlobals.device, &info, nil, &pipelineCache) != VK_SUCCESS){
		info.initialDataSize = 0;
		info.pInitialData = nil;
		vkCreatePipelineCache(vkGlobals.device, &info, nil, &pipelineCache);
	}
	rwFree(data);
}

static void
savePipelineCache(void)
{
	size_t size = 0;
	if(pipelineCache == VK_NULL_HANDLE ||
	   vkGetPipelineCacheData(vkGlobals.device, pipelineCache, &size, nil) != VK_SUCCESS || size == 0)
		return;
	void *data = rwMalloc(size, MEMDUR_FUNCTION | ID_DRIVER);
	if(vkGetPipelineCacheData(vkGlobals.device, pipelineCache, &size, data) == VK_SUCCESS){
		// a crash while writing leaves the old file intact
		FILE *f = openCacheFile(PIPELINE_CACHE_TMP, "wb");
		if(f){
			bool32 ok = fwrite(data, 1, size, f) == size;
			ok = fclose(f) == 0 && ok;
			ok = ok && replaceCacheFile(PIPELINE_CACHE_TMP, PIPELINE_CACHE_FILE);
			if(!ok)
				removeCacheFile(PIPELINE_CACHE_TMP);
		}
	}
	rwFree(data);
	cacheDirty = 0;
	framesSinceSave = 0;
}

/*
 * sampler cache
 */

struct SamplerEntry {
	uint32 key;
	VkSampler sampler;
	uint32 batchEpoch;	// the rt texture set's it was written to for the batched draws, 0 not yet
};
// never moved, the batched draws read it while a part may add one
#define MAX_SAMPLERS 1024
static SamplerEntry samplers[MAX_SAMPLERS];
static int32 numSamplers;

static VkSamplerAddressMode addressConvMap[] = {
	VK_SAMPLER_ADDRESS_MODE_REPEAT,	// actually invalid
	VK_SAMPLER_ADDRESS_MODE_REPEAT,
	VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT,
	VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
	VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER
};

static int32
findSampler(int32 filter, int32 addressU, int32 addressV, int32 maxAniso, bool32 mipmaps, int32 mipBias)
{
	if(filter < Texture::NEAREST || filter > Texture::LINEARMIPLINEAR) filter = Texture::NEAREST;
	if(addressU < Texture::WRAP || addressU > Texture::BORDER) addressU = Texture::WRAP;
	if(addressV < Texture::WRAP || addressV > Texture::BORDER) addressV = Texture::WRAP;
	if(maxAniso < 1) maxAniso = 1;
	if(maxAniso > (int32)maxAnisotropy) maxAniso = (int32)maxAnisotropy;
	if(maxAniso > 255) maxAniso = 255;
	if(!mipmaps || filter < Texture::MIPNEAREST) mipBias = 0;
	uint32 key = filter | addressU<<4 | addressV<<8 | maxAniso<<12 | (mipmaps ? 1 : 0)<<20 | mipBias<<21;

	std::lock_guard<std::mutex> l(cacheLock);
	for(int32 i = 0; i < numSamplers; i++)
		if(samplers[i].key == key)
			return i;

	if(numSamplers >= MAX_SAMPLERS)
		return 0;
	VkSamplerCreateInfo info = {};
	info.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
	// odd filters are nearest, even ones linear: NEAREST LINEAR MIPNEAREST MIPLINEAR LINEARMIPNEAREST LINEARMIPLINEAR
	info.magFilter = (filter & 1) ? VK_FILTER_NEAREST : VK_FILTER_LINEAR;
	info.minFilter = info.magFilter;
	info.mipmapMode = filter >= Texture::LINEARMIPNEAREST ? VK_SAMPLER_MIPMAP_MODE_LINEAR : VK_SAMPLER_MIPMAP_MODE_NEAREST;
	info.addressModeU = addressConvMap[addressU];
	info.addressModeV = addressConvMap[addressV];
	info.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
	info.anisotropyEnable = maxAniso > 1;
	info.maxAnisotropy = (float)maxAniso;
	info.mipLodBias = mipBias*-0.5f;
	info.minLod = 0.0f;
	// like GL without a mipmap filter: only the base level
	info.maxLod = (mipmaps && filter >= Texture::MIPNEAREST) ? VK_LOD_CLAMP_NONE : 0.25f;
	info.borderColor = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;

	VkSampler sampler = VK_NULL_HANDLE;
	vkCreateSampler(vkGlobals.device, &info, nil, &sampler);
	// cached texture sets use it, so it has to live until shutdown
	samplers[numSamplers].key = key;
	samplers[numSamplers].sampler = sampler;
	samplers[numSamplers].batchEpoch = 0;
	return numSamplers++;
}

VkSampler
getSampler(int32 filter, int32 addressU, int32 addressV, int32 maxAniso, bool32 mipmaps, int32 mipBias)
{
	int32 i = findSampler(filter, addressU, addressV, maxAniso, mipmaps, mipBias);
	return samplers[i].sampler;
}

/*
 * render states
 */

void
setAlphaBlend(bool32 enable)
{
	dc->rwStateCache.blendEnable = enable;
}

bool32
getAlphaBlend(void)
{
	return dc->rwStateCache.blendEnable;
}

bool32 getAlphaTest(void) { return dc->rwStateCache.alphaTestEnable; }

static void
updateDepthState(void)
{
	if(dc->farDepth){
		// only where nothing's been drawn, the depth's still the clear's
		dc->curDynState.depthTest = VK_TRUE;
		dc->curDynState.depthCompare = VK_COMPARE_OP_LESS_OR_EQUAL;
		dc->curDynState.depthWrite = VK_FALSE;
		return;
	}
	if(dc->rwStateCache.zwrite && !dc->rwStateCache.ztest){
		// have to switch on ztest so writing can work
		dc->curDynState.depthTest = VK_TRUE;
		dc->curDynState.depthCompare = VK_COMPARE_OP_ALWAYS;
	}else{
		dc->curDynState.depthTest = dc->rwStateCache.ztest ? VK_TRUE : VK_FALSE;
		dc->curDynState.depthCompare = VK_COMPARE_OP_LESS_OR_EQUAL;
	}
	dc->curDynState.depthWrite = dc->rwStateCache.zwrite ? VK_TRUE : VK_FALSE;
}

static void
setDepthTest(bool32 enable)
{
	enable = enable ? 1 : 0;
	if(dc->rwStateCache.ztest != (uint32)enable){
		dc->rwStateCache.ztest = enable;
		updateDepthState();
	}
}

static void
setDepthWrite(bool32 enable)
{
	enable = enable ? 1 : 0;
	if(dc->rwStateCache.zwrite != (uint32)enable){
		dc->rwStateCache.zwrite = enable;
		updateDepthState();
	}
}

static void
updateAlphaFunc(void)
{
	uint32 shaderfunc = dc->rwStateCache.alphaTestEnable ? dc->rwStateCache.alphaFunc : ALPHAALWAYS;
	if(dc->alphaFunc != (int32)shaderfunc){
		dc->alphaFunc = shaderfunc;
		dc->stateDirty = 1;
	}
}

static void
setAlphaTest(bool32 enable)
{
	if(dc->rwStateCache.alphaTestEnable != (uint32)enable){
		dc->rwStateCache.alphaTestEnable = enable;
		updateAlphaFunc();
	}
}

static void
setAlphaTestFunction(uint32 function)
{
	if(dc->rwStateCache.alphaFunc != function){
		dc->rwStateCache.alphaFunc = function;
		updateAlphaFunc();
	}
}

static void
setVertexAlpha(bool32 enable)
{
	if(dc->rwStateCache.vertexAlpha != enable){
		if(!dc->rwStateCache.textureAlpha){
			setAlphaBlend(enable);
			setAlphaTest(enable);
		}
		dc->rwStateCache.vertexAlpha = enable;
	}
}

// filter and addressing only select a sampler in vulkan, nothing to do on the raster
static void
setFilterMode(uint32 stage, int32 filter, int32 maxAniso = 1)
{
	RwRasterStateCache *ts = &dc->rwStateCache.texstage[stage];
	if(ts->filter != (Texture::FilterMode)filter || ts->maxAniso != maxAniso){
		ts->filter = (Texture::FilterMode)filter;
		ts->maxAniso = maxAniso;
		dc->textureSetDirty = 1;
	}
}

static void
setAddressU(uint32 stage, int32 addressing)
{
	if(dc->rwStateCache.texstage[stage].addressingU != (Texture::Addressing)addressing){
		dc->rwStateCache.texstage[stage].addressingU = (Texture::Addressing)addressing;
		dc->textureSetDirty = 1;
	}
}

static void
setAddressV(uint32 stage, int32 addressing)
{
	if(dc->rwStateCache.texstage[stage].addressingV != (Texture::Addressing)addressing){
		dc->rwStateCache.texstage[stage].addressingV = (Texture::Addressing)addressing;
		dc->textureSetDirty = 1;
	}
}

static void
setRasterStage(uint32 stage, Raster *raster)
{
	bool32 alpha;
	if(raster != dc->rwStateCache.texstage[stage].raster){
		dc->rwStateCache.texstage[stage].raster = raster;
		dc->textureSetDirty = 1;
		if(raster){
			VkRaster *natras = PLUGINOFFSET(VkRaster, raster, nativeRasterOffset);
			alpha = natras->hasAlpha;
		}else
			alpha = 0;

		if(stage == 0){
			if(alpha != dc->rwStateCache.textureAlpha){
				dc->rwStateCache.textureAlpha = alpha;
				if(!dc->rwStateCache.vertexAlpha){
					setAlphaBlend(alpha);
					setAlphaTest(alpha);
				}
			}
		}
	}
}

void
evictRaster(Raster *raster)
{
	int i;
	for(i = 0; i < MAXNUMSTAGES; i++){
		if(dc->rwStateCache.texstage[i].raster != raster)
			continue;
		setRasterStage(i, nil);
	}
	dropTexSets(raster);
}

void
forgetRaster(Raster *raster)
{
	DrawContext *cur = dc;
	// the lists are filled over the thread's own
	while(dc->list)
		dc = listPrev(dc->list);
	for(int i = 0; i < MAXNUMSTAGES; i++)
		if(dc->rwStateCache.texstage[i].raster == raster)
			setRasterStage(i, nil);
	dc = cur;
}

void
rasterReplaced(Raster *raster)
{
	for(int i = 0; i < MAXNUMSTAGES; i++)
		if(dc->rwStateCache.texstage[i].raster == raster)
			dc->textureSetDirty = 1;
	dropTexSets(raster);
}

void
setTexture(int32 stage, Texture *tex)
{
	if(stage == 1 && inList()){
		listTexture1(tex);
		return;
	}
	if(tex == nil || tex->raster == nil){
		setRasterStage(stage, nil);
		return;
	}
	setRasterStage(stage, tex->raster);
	setFilterMode(stage, tex->getFilter(), tex->getMaxAnisotropy());
	setAddressU(stage, tex->getAddressU());
	setAddressV(stage, tex->getAddressV());
}

void
setRenderState(int32 state, void *pvalue)
{
	uint32 value = (uint32)(uintptr)pvalue;
	switch(state){
	case TEXTURERASTER:
		setRasterStage(0, (Raster*)pvalue);
		break;
	case TEXTUREADDRESS:
		setAddressU(0, value);
		setAddressV(0, value);
		break;
	case TEXTUREADDRESSU:
		setAddressU(0, value);
		break;
	case TEXTUREADDRESSV:
		setAddressV(0, value);
		break;
	case TEXTUREFILTER:
		setFilterMode(0, value);
		break;
	case VERTEXALPHA:
		setVertexAlpha(value);
		break;
	case SRCBLEND:
		if(value < nelem(blendMap))
			dc->rwStateCache.srcblend = value;
		break;
	case DESTBLEND:
		if(value < nelem(blendMap))
			dc->rwStateCache.destblend = value;
		break;
	case ZTESTENABLE:
		setDepthTest(value);
		break;
	case ZWRITEENABLE:
		setDepthWrite(value);
		break;
	case FOGENABLE:
		if(dc->rwStateCache.fogEnable != value){
			dc->rwStateCache.fogEnable = value;
			dc->stateDirty = 1;
		}
		break;
	case FOGCOLOR:
		RGBA c;
		c.red = value;
		c.green = value>>8;
		c.blue = value>>16;
		c.alpha = value>>24;
		convColor(&dc->uniformState.fogColor, &c);
		dc->stateDirty = 1;
		break;
	case CULLMODE:
		if(dc->rwStateCache.cullmode != value){
			dc->rwStateCache.cullmode = value;
			dc->curDynState.cullMode = value == CULLNONE ? VK_CULL_MODE_NONE :
				value == CULLBACK ? VK_CULL_MODE_BACK_BIT : VK_CULL_MODE_FRONT_BIT;
		}
		break;

	case STENCILENABLE:
		dc->rwStateCache.stencilenable = value;
		dc->curDynState.stencilTest = !!value;
		break;
	case STENCILFAIL:
		dc->rwStateCache.stencilfail = value;
		dc->curDynState.stencilFail = stencilOpMap[value < nelem(stencilOpMap) ? value : 0];
		break;
	case STENCILZFAIL:
		dc->rwStateCache.stencilzfail = value;
		dc->curDynState.stencilZFail = stencilOpMap[value < nelem(stencilOpMap) ? value : 0];
		dc->curDynState.stencilBackZFail = dc->curDynState.stencilZFail;
		break;
	case STENCILPASS:
		dc->rwStateCache.stencilpass = value;
		dc->curDynState.stencilPass = stencilOpMap[value < nelem(stencilOpMap) ? value : 0];
		break;
	case STENCILFUNCTION:
		dc->rwStateCache.stencilfunc = value;
		dc->curDynState.stencilCompare = stencilFuncMap[value < nelem(stencilFuncMap) ? value : 0];
		break;
	case STENCILFUNCTIONREF:
		dc->rwStateCache.stencilref = value;
		dc->curDynState.stencilRef = value;
		break;
	case STENCILFUNCTIONMASK:
		dc->rwStateCache.stencilmask = value;
		dc->curDynState.stencilMask = value;
		break;
	case STENCILFUNCTIONWRITEMASK:
		dc->rwStateCache.stencilwritemask = value;
		dc->curDynState.stencilWriteMask = value;
		break;

	case ALPHATESTFUNC:
		setAlphaTestFunction(value);
		break;
	case ALPHATESTREF:
		if(dc->alphaRef != value/255.0f){
			dc->alphaRef = value/255.0f;
			dc->stateDirty = 1;
		}
		break;
	case GSALPHATEST:
		dc->rwStateCache.gsalpha = value;
		break;
	case GSALPHATESTREF:
		dc->rwStateCache.gsalpharef = value;
	}
}

void*
getRenderState(int32 state)
{
	uint32 val;
	RGBA rgba;
	switch(state){
	case TEXTURERASTER:
		return dc->rwStateCache.texstage[0].raster;
	case TEXTUREADDRESS:
		if(dc->rwStateCache.texstage[0].addressingU == dc->rwStateCache.texstage[0].addressingV)
			val = dc->rwStateCache.texstage[0].addressingU;
		else
			val = 0;	// invalid
		break;
	case TEXTUREADDRESSU:
		val = dc->rwStateCache.texstage[0].addressingU;
		break;
	case TEXTUREADDRESSV:
		val = dc->rwStateCache.texstage[0].addressingV;
		break;
	case TEXTUREFILTER:
		val = dc->rwStateCache.texstage[0].filter;
		break;

	case VERTEXALPHA:
		val = dc->rwStateCache.vertexAlpha;
		break;
	case SRCBLEND:
		val = dc->rwStateCache.srcblend;
		break;
	case DESTBLEND:
		val = dc->rwStateCache.destblend;
		break;
	case ZTESTENABLE:
		val = dc->rwStateCache.ztest;
		break;
	case ZWRITEENABLE:
		val = dc->rwStateCache.zwrite;
		break;
	case FOGENABLE:
		val = dc->rwStateCache.fogEnable;
		break;
	case FOGCOLOR:
		convColor(&rgba, &dc->uniformState.fogColor);
		val = RWRGBAINT(rgba.red, rgba.green, rgba.blue, rgba.alpha);
		break;
	case CULLMODE:
		val = dc->rwStateCache.cullmode;
		break;

	case STENCILENABLE:
		val = dc->rwStateCache.stencilenable;
		break;
	case STENCILFAIL:
		val = dc->rwStateCache.stencilfail;
		break;
	case STENCILZFAIL:
		val = dc->rwStateCache.stencilzfail;
		break;
	case STENCILPASS:
		val = dc->rwStateCache.stencilpass;
		break;
	case STENCILFUNCTION:
		val = dc->rwStateCache.stencilfunc;
		break;
	case STENCILFUNCTIONREF:
		val = dc->rwStateCache.stencilref;
		break;
	case STENCILFUNCTIONMASK:
		val = dc->rwStateCache.stencilmask;
		break;
	case STENCILFUNCTIONWRITEMASK:
		val = dc->rwStateCache.stencilwritemask;
		break;

	case ALPHATESTFUNC:
		val = dc->rwStateCache.alphaFunc;
		break;
	case ALPHATESTREF:
		val = (uint32)(dc->alphaRef*255.0f + 0.5f);
		break;
	case GSALPHATEST:
		val = dc->rwStateCache.gsalpha;
		break;
	case GSALPHATESTREF:
		val = dc->rwStateCache.gsalpharef;
		break;
	default:
		val = 0;
	}
	return (void*)(uintptr)val;
}

void
resetRenderState(void)
{
	dc->rwStateCache.alphaFunc = ALPHAGREATEREQUAL;
	dc->alphaFunc = 0;
	dc->alphaRef = 10.0f/255.0f;
	dc->uniformState.fogDisable = 1.0f;
	dc->uniformState.fogStart = 0.0f;
	dc->uniformState.fogEnd = 0.0f;
	dc->uniformState.fogRange = 0.0f;
	dc->uniformState.fogColor = { 1.0f, 1.0f, 1.0f, 1.0f };
	dc->rwStateCache.gsalpha = 0;
	dc->rwStateCache.gsalpharef = 128;
	dc->stateDirty = 1;
	dc->sceneDirty = 1;
	dc->objectDirty = 1;

	dc->rwStateCache.vertexAlpha = 0;
	dc->rwStateCache.textureAlpha = 0;
	dc->rwStateCache.alphaTestEnable = 0;

	dc->rwStateCache.blendEnable = 0;
	dc->rwStateCache.srcblend = BLENDSRCALPHA;
	dc->rwStateCache.destblend = BLENDINVSRCALPHA;

	dc->rwStateCache.zwrite = 1;
	dc->rwStateCache.ztest = 1;
	updateDepthState();

	dc->rwStateCache.cullmode = CULLNONE;
	dc->curDynState.cullMode = VK_CULL_MODE_NONE;
	dc->curDynState.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;

	dc->rwStateCache.stencilenable = 0;
	dc->curDynState.stencilTest = VK_FALSE;
	dc->rwStateCache.stencilfail = STENCILKEEP;
	dc->curDynState.stencilFail = VK_STENCIL_OP_KEEP;
	dc->rwStateCache.stencilzfail = STENCILKEEP;
	dc->curDynState.stencilZFail = VK_STENCIL_OP_KEEP;
	dc->curDynState.stencilBackZFail = VK_STENCIL_OP_KEEP;
	dc->rwStateCache.stencilpass = STENCILKEEP;
	dc->curDynState.stencilPass = VK_STENCIL_OP_KEEP;
	dc->rwStateCache.stencilfunc = STENCILALWAYS;
	dc->curDynState.stencilCompare = VK_COMPARE_OP_ALWAYS;
	dc->rwStateCache.stencilref = 0;
	dc->curDynState.stencilRef = 0;
	dc->rwStateCache.stencilmask = 0xFFFFFFFF;
	dc->curDynState.stencilMask = 0xFFFFFFFF;
	dc->rwStateCache.stencilwritemask = 0xFFFFFFFF;
	dc->curDynState.stencilWriteMask = 0xFFFFFFFF;

	dc->curDynState.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
	dc->curDynState.shadingRate = 1;

	for(int i = 0; i < MAXNUMSTAGES; i++){
		dc->rwStateCache.texstage[i].raster = nil;
		dc->rwStateCache.texstage[i].filter = Texture::NEAREST;
		dc->rwStateCache.texstage[i].addressingU = Texture::WRAP;
		dc->rwStateCache.texstage[i].addressingV = Texture::WRAP;
		dc->rwStateCache.texstage[i].maxAniso = 1;
	}
	dc->textureSetDirty = 1;
	// force everything onto the command buffer again
	dc->lastCmd = VK_NULL_HANDLE;
}

void
setRenderTargetFormats(VkFormat color, VkFormat depth, uint32 samples, bool bottomUp)
{
	dc->curColorFormat = color;
	dc->curDepthFormat = depth;
	dc->curSamples = samples;
	// the shaders flip y so the picture is gl's and its winding stays counter clockwise,
	// targets stored bottom up like gl's flip it once more
	dc->curDynState.frontFace = bottomUp ? VK_FRONT_FACE_CLOCKWISE : VK_FRONT_FACE_COUNTER_CLOCKWISE;
	// rendering (re)started, sampled rasters may have changed layout
	dc->texCheckDirty = 1;
}

void
setFogPlanes(float32 start, float32 end)
{
	if(dc->rwStateCache.fogStart != start || dc->rwStateCache.fogEnd != end){
		dc->rwStateCache.fogStart = start;
		dc->rwStateCache.fogEnd = end;
		dc->stateDirty = 1;
	}
}

/*
 * pipelines
 */

static const uint64 INSTANCE_LAYOUT_HASH = 0x9E3779B97F4A7C15ull;
static void addInstanceLayout(void);

void
setVertexLayout(const VkVertexInputBindingDescription *bindings, int numBindings,
	const VkVertexInputAttributeDescription *attribs, int numAttribs)
{
	// room for the zero binding
	assert(numBindings < MAX_VTX_BINDINGS && numAttribs <= MAX_VTX_ATTRIBS);
	dc->curNumBindings = numBindings;
	dc->curNumAttribs = numAttribs;
	memcpy(dc->curBindings, bindings, numBindings*sizeof(*bindings));
	memcpy(dc->curAttribs, attribs, numAttribs*sizeof(*attribs));
	uint32 have = 0;
	for(int i = 0; i < numAttribs; i++)
		have |= 1<<attribs[i].location;
	if((have & ((1<<NUM_SHADER_INPUTS)-1)) != (1<<NUM_SHADER_INPUTS)-1){
		VkVertexInputBindingDescription *b = &dc->curBindings[dc->curNumBindings++];
		b->binding = ZERO_BINDING;
		b->stride = 0;
		b->inputRate = VK_VERTEX_INPUT_RATE_VERTEX;
		for(uint32 loc = 0; loc < NUM_SHADER_INPUTS; loc++){
			if(have & (1<<loc))
				continue;
			assert(dc->curNumAttribs < MAX_VTX_ATTRIBS);
			VkVertexInputAttributeDescription *a = &dc->curAttribs[dc->curNumAttribs++];
			a->location = loc;
			a->binding = ZERO_BINDING;
			a->format = loc == ATTRIB_INDICES ? VK_FORMAT_R8G8B8A8_UINT : VK_FORMAT_R32G32B32A32_SFLOAT;
			a->offset = 0;
		}
	}
	uint64 h = fnv1a(&numBindings, sizeof(numBindings));
	h = fnv1a(bindings, numBindings*sizeof(*bindings), h);
	h = fnv1a(&numAttribs, sizeof(numAttribs), h);
	dc->curLayoutHash = fnv1a(attribs, numAttribs*sizeof(*attribs), h);
	if(dc->batchInstances){
		addInstanceLayout();
		dc->curLayoutHash ^= INSTANCE_LAYOUT_HASH;
	}
	dc->vertexInputDirty = 1;
}

void
hashVertexLayout(VertexLayout *l)
{
	uint64 h = fnv1a(&l->numBindings, sizeof(l->numBindings));
	h = fnv1a(l->bindings, l->numBindings*sizeof(*l->bindings), h);
	h = fnv1a(&l->numAttribs, sizeof(l->numAttribs), h);
	l->hash = fnv1a(l->attribs, l->numAttribs*sizeof(*l->attribs), h);
}

bool32
setVertexLayoutCached(const VertexLayout *l)
{
	if((dc->batchInstances ? l->hash ^ INSTANCE_LAYOUT_HASH : l->hash) == dc->curLayoutHash)
		return 0;
	setVertexLayout(l->bindings, l->numBindings, l->attribs, l->numAttribs);
	return 1;
}

void
setPrimitiveTopology(VkPrimitiveTopology topology)
{
	dc->curDynState.topology = topology;
}

static uint32
topologyClass(VkPrimitiveTopology t)
{
	switch(t){
	case VK_PRIMITIVE_TOPOLOGY_POINT_LIST: return 0;
	case VK_PRIMITIVE_TOPOLOGY_LINE_LIST:
	case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP: return 1;
	case VK_PRIMITIVE_TOPOLOGY_PATCH_LIST: return 3;
	default: return 2;
	}
}

// new command buffer: nothing is bound, all dynamic state is undefined
VkBuffer getZeroBuffer(void) { return zeroBuffer; }

static void
checkCommandBuffer(void)
{
	VkCommandBuffer cmd = dc->stream ? dc->partCmd : vkGlobals.cmd;
	if(dc->lastCmd == cmd)
		return;
	dc->lastCmd = cmd;
	dc->boundPipeline = VK_NULL_HANDLE;
	VkDeviceSize zeroOffset = 0;
	streamBindVertexBuffers(ZERO_BINDING, 1, &zeroBuffer, &zeroOffset);
	memset(&dc->oldDynState, 0xFE, sizeof(dc->oldDynState));
	dc->uniformSetDirty = 1;
	dc->textureSetDirty = 1;
	dc->texCheckDirty = 1;
	dc->rtSetsDirty = 1;
	dc->boundTexSet = VK_NULL_HANDLE;
	dc->boundBatchSet = VK_NULL_HANDLE;
	dc->boundInstances = 0;
	dc->pushDirty = 1;
	dc->vertexInputDirty = 1;
}

static void
flushVertexInput(void)
{
	VkVertexInputBindingDescription2EXT bindings[MAX_VTX_BINDINGS] = {};
	VkVertexInputAttributeDescription2EXT attribs[MAX_VTX_ATTRIBS] = {};
	for(int i = 0; i < dc->curNumBindings; i++){
		bindings[i].sType = VK_STRUCTURE_TYPE_VERTEX_INPUT_BINDING_DESCRIPTION_2_EXT;
		bindings[i].binding = dc->curBindings[i].binding;
		bindings[i].stride = dc->curBindings[i].stride;
		bindings[i].inputRate = dc->curBindings[i].inputRate;
		bindings[i].divisor = 1;
	}
	for(int i = 0; i < dc->curNumAttribs; i++){
		attribs[i].sType = VK_STRUCTURE_TYPE_VERTEX_INPUT_ATTRIBUTE_DESCRIPTION_2_EXT;
		attribs[i].location = dc->curAttribs[i].location;
		attribs[i].binding = dc->curAttribs[i].binding;
		attribs[i].format = dc->curAttribs[i].format;
		attribs[i].offset = dc->curAttribs[i].offset;
	}
	streamVertexInput(dc->curNumBindings, bindings, dc->curNumAttribs, attribs);
	dc->vertexInputDirty = 0;
}

static void
flushDynamicState(void)
{
	VkDynState *c = &dc->curDynState, *o = &dc->oldDynState;
	uint32 mask = 0;
	if(o->cullMode != c->cullMode)
		mask |= DYN_CULL;
	if(o->frontFace != c->frontFace)
		mask |= DYN_FRONT;
	if(o->topology != c->topology)
		mask |= DYN_TOPOLOGY;
	if(vkGlobals.shadingRate && o->shadingRate != c->shadingRate)
		mask |= DYN_SHADING_RATE;
	if(o->depthTest != c->depthTest)
		mask |= DYN_DEPTH_TEST;
	if(o->depthWrite != c->depthWrite)
		mask |= DYN_DEPTH_WRITE;
	if(o->depthCompare != c->depthCompare)
		mask |= DYN_DEPTH_COMPARE;
	if(o->stencilTest != c->stencilTest)
		mask |= DYN_STENCIL_TEST;
	if(o->stencilFail != c->stencilFail || o->stencilPass != c->stencilPass ||
	   o->stencilZFail != c->stencilZFail || o->stencilBackZFail != c->stencilBackZFail || o->stencilCompare != c->stencilCompare)
		mask |= DYN_STENCIL_OP;
	if(o->stencilRef != c->stencilRef)
		mask |= DYN_STENCIL_REF;
	if(o->stencilMask != c->stencilMask)
		mask |= DYN_STENCIL_MASK;
	if(o->stencilWriteMask != c->stencilWriteMask)
		mask |= DYN_STENCIL_WRITE_MASK;
	// the rest is the pipeline's
	if(!vkGlobals.extendedDynamicState)
		mask &= DYN_SHADING_RATE | DYN_STENCIL_REF | DYN_STENCIL_MASK | DYN_STENCIL_WRITE_MASK;
	if(mask == 0)
		return;
	*o = *c;
	StreamDynState s;
	s.cullMode = c->cullMode;
	s.frontFace = c->frontFace;
	s.topology = c->topology;
	s.shadingRate = c->shadingRate;
	s.depthTest = c->depthTest;
	s.depthWrite = c->depthWrite;
	s.depthCompare = c->depthCompare;
	s.stencilTest = c->stencilTest;
	s.stencilFail = c->stencilFail;
	s.stencilPass = c->stencilPass;
	s.stencilZFail = c->stencilZFail;
	s.stencilBackZFail = c->stencilBackZFail;
	s.stencilCompare = c->stencilCompare;
	s.stencilRef = c->stencilRef;
	s.stencilMask = c->stencilMask;
	s.stencilWriteMask = c->stencilWriteMask;
	streamDynamicState(mask, &s);
}

static FrameStats lastFrameStats;

void
getFrameStats(FrameStats *stats)
{
	*stats = lastFrameStats;
	stats->gpuTime = getGpuFrameTime();
	stats->waitTime = getWaitTime();
	stats->presentMode = getPresentModeName();
	stats->numImages = vkGlobals.numImages;
}

void
setCoarseShading(bool32 coarse)
{
	dc->curDynState.shadingRate = coarse ? 2 : 1;
}

// until the next STENCILZFAIL, which is for both sides
void
setStencilBackZFail(uint32 op)
{
	dc->curDynState.stencilBackZFail = stencilOpMap[op < nelem(stencilOpMap) ? op : 0];
}

void
setFarDepthState(bool32 on)
{
	dc->farDepth = on;
	updateDepthState();
}

void
bindPipeline(int shader)
{
	dc->curFrameStats.numDraws++;
	checkCommandBuffer();
	// a part is put into one
	if(dc->stream == nil && !inRendering())
		beginRendering();

	// like gl3 a disabled blend keeps no factors, so they don't split the key
	uint32 blend = 0;
	if(dc->rwStateCache.blendEnable)
		blend = 1 | dc->rwStateCache.srcblend<<1 | dc->rwStateCache.destblend<<5;
	// optimisation: a blend that only puts the same colour back reads and writes the whole target for nothing
	if(dc->rwStateCache.blendEnable && dc->rwStateCache.srcblend == BLENDZERO && dc->rwStateCache.destblend == BLENDONE)
		blend = BLEND_KEEPS_COLOR | (dc->alphaFunc == ALPHAALWAYS ? BLEND_NO_FRAGMENTS : 0);
	uint32 topo = topologyClass(dc->curDynState.topology);
	uint32 dynState = vkGlobals.extendedDynamicState ? 0 : packDynState(&dc->curDynState);
	// a dynamic vertex layout is set on the command buffer, not part of the pipeline
	uint64 layoutHash = dc->curLayoutHash;
	if(vkGlobals.vertexInputDynamic){
		layoutHash = 0;
		if(dc->vertexInputDirty)
			flushVertexInput();
	}
	// usually nothing changed since the last draw
	PipelineKey &key = dc->pipeKey;
	if(dc->boundPipeline != VK_NULL_HANDLE &&
	   key.layoutHash == layoutHash && key.shader == shader && key.blend == blend &&
	   key.colorFormat == dc->curColorFormat && key.depthFormat == dc->curDepthFormat &&
	   key.samples == dc->curSamples && key.topologyClass == topo && key.dynState == dynState){
		flushDynamicState();
		return;
	}
	key.layoutHash = layoutHash;
	key.shader = shader;
	key.blend = blend;
	key.colorFormat = dc->curColorFormat;
	key.depthFormat = dc->curDepthFormat;
	key.samples = dc->curSamples;
	key.topologyClass = topo;
	key.dynState = dynState;

	VkPipeline p = getPipeline(&key);
	if(p == VK_NULL_HANDLE)
		key.shader = -1;	// look up again next time
	if(p != dc->boundPipeline && p != VK_NULL_HANDLE){
		dc->boundPipeline = p;
		streamBindPipeline(p);
		dc->curFrameStats.numPipelineBinds++;
	}
	flushDynamicState();
}

/*
 * uniforms
 */

void
setTessParams(const float32 *params)
{
	if(memcmp(dc->uniformPush.tessParams, params, sizeof(dc->uniformPush.tessParams)) == 0)
		return;
	memcpy(dc->uniformPush.tessParams, params, sizeof(dc->uniformPush.tessParams));
	dc->pushDirty = 1;
}

void
setWorldMatrix(const Matrix *mat)
{
	convMatrix(&dc->uniformPush.world, (Matrix*)mat);
	dc->pushDirty = 1;
}

// optimisation: memcmp is a call for the sizes that aren't constant, this inlines. size is a multiple of 4
static inline bool
differs(const void *a, const void *b, uint32 size)
{
	const uint32 *x = (const uint32*)a;
	const uint32 *y = (const uint32*)b;
	uint32 diff = 0;
	for(uint32 i = 0; i < size/4; i++)
		diff |= x[i] ^ y[i];
	return diff != 0;
}

static bool
lightsDiffer(int32 n)
{
	return !dc->lastObjectValid ||
		differs(&dc->uniformObject.ambLight, &dc->lastObject.ambLight, sizeof(RGBAf)) ||
		differs(dc->uniformObject.lightParams, dc->lastObject.lightParams, n*sizeof(V4d)) ||
		differs(dc->uniformObject.lightPosition, dc->lastObject.lightPosition, n*sizeof(V4d)) ||
		differs(dc->uniformObject.lightDirection, dc->lastObject.lightDirection, n*sizeof(V4d)) ||
		differs(dc->uniformObject.lightColor, dc->lastObject.lightColor, n*sizeof(RGBAf));
}

void
convLights(LightSet *set, const WorldLights *lightData)
{
	int32 i, n;

	memset(set, 0, sizeof(*set));
	set->ambient = lightData->ambient;
	if(lightData->numAmbients)
		set->bits |= VSLIGHT_AMBIENT;

	n = 0;
	for(i = 0; i < lightData->numDirectionals && n < MAX_LIGHTS; i++, n++){
		Light *l = lightData->directionals[i];
		set->params[n].x = 1.0f;
		set->color[n] = l->color;
		memcpy(&set->direction[n], &l->getFrame()->getLTM()->at, sizeof(V3d));
		set->bits |= VSLIGHT_DIRECT;
	}

	for(i = 0; i < lightData->numLocals && n < MAX_LIGHTS; i++){
		Light *l = lightData->locals[i];

		switch(l->getType()){
		case Light::POINT:
			set->params[n].x = 2.0f;
			set->bits |= VSLIGHT_POINT;
			break;
		case Light::SPOT:
		case Light::SOFTSPOT:
			set->params[n].x = 3.0f;
			set->params[n].z = l->minusCosAngle;
			// lower bound of falloff
			set->params[n].w = l->getType() == Light::SOFTSPOT ? 0.0f : 1.0f;
			memcpy(&set->direction[n], &l->getFrame()->getLTM()->at, sizeof(V3d));
			set->bits |= VSLIGHT_SPOT;
			break;
		default:
			continue;
		}
		set->params[n].y = l->radius;
		set->color[n] = l->color;
		memcpy(&set->position[n], &l->getFrame()->getLTM()->pos, sizeof(V3d));
		n++;
	}

	// the list ends at the first type 0, a full list has none
	set->num = n < MAX_LIGHTS ? n+1 : n;
}

int32
setLights(const LightSet *l)
{
	static_assert(sizeof(l->params) == sizeof(dc->uniformObject.lightParams), "MAX_LIGHTS");
	int32 n = l->num;
	dc->uniformObject.ambLight = l->ambient;
	memcpy(dc->uniformObject.lightParams, l->params, n*sizeof(V4d));
	memcpy(dc->uniformObject.lightPosition, l->position, n*sizeof(V4d));
	memcpy(dc->uniformObject.lightDirection, l->direction, n*sizeof(V4d));
	memcpy(dc->uniformObject.lightColor, l->color, n*sizeof(RGBAf));
	dc->numLights = n;
	// mostly the same lights as last time, only look at the ones in use
	if(!dc->objectDirty && lightsDiffer(n))
		dc->objectDirty = 1;
	return l->bits;
}

int32
setLights(WorldLights *lightData)
{
	LightSet set;
	convLights(&set, lightData);
	return setLights(&set);
}

void
setProjectionMatrix(float32 *mat)
{
	memcpy(&dc->uniformScene.proj, mat, 64);
	dc->sceneDirty = 1;
}

void
setViewMatrix(float32 *mat)
{
	memcpy(&dc->uniformScene.view, mat, 64);
	dc->sceneDirty = 1;
}

static uint32 uniformSizes[NUM_UNIFORMS] = { 16, 16, 64, 64, 16, 16, 16, 16 };

void
setUniform(int32 id, const void *data)
{
	void *dst;
	switch(id){
	case U_MATCOLOR:
	case U_SURFPROPS:
		dst = id == U_MATCOLOR ? (void*)&dc->uniformPush.matColor : (void*)dc->uniformPush.surfProps;
		if(differs(dst, data, 16)){
			memcpy(dst, data, 16);
			dc->pushDirty = 1;
		}
		return;
	case U_TEXMATRIX0: dst = dc->uniformObject.texMatrix0; break;
	case U_TEXMATRIX: dst = dc->uniformObject.texMatrix; break;
	case U_COLORCLAMP: dst = &dc->uniformObject.colorClamp; break;
	case U_ENVCOLOR: dst = &dc->uniformObject.envColor; break;
	case U_FXPARAMS: dst = dc->uniformObject.fxparams; break;
	case U_XFORM: dst = dc->uniformObject.xform; break;
	default:
		id -= NUM_UNIFORMS;
		if(id >= 0 && id < numUserUniforms){
			UserUniform *u = &userUniforms[id];
			dst = (uint8*)dc->uniformUser.data + u->offset;
			if(differs(dst, data, u->size)){
				memcpy(dst, data, u->size);
				dc->userDirty = 1;
			}
		}
		return;
	}
	if(differs(dst, data, uniformSizes[id])){
		memcpy(dst, data, uniformSizes[id]);
		dc->objectDirty = 1;
	}
}

int32
findUniform(const char *name)
{
	for(int32 i = 0; i < numUserUniforms; i++)
		if(strcmp(userUniforms[i].name, name) == 0)
			return NUM_UNIFORMS + i;
	return -1;
}

// std140: vec4, ivec4 and mat4 (arrays too) are 16 byte aligned with no padding
int32
registerUniform(const char *name, UniformType type, int32 num)
{
	int32 id = findUniform(name);
	if(id >= 0){
		assert(userUniforms[id-NUM_UNIFORMS].type == type);
		assert(userUniforms[id-NUM_UNIFORMS].num == num);
		return id;
	}
	uint32 size = (type == UNIFORM_MAT4 ? 64 : 16)*num;
	if(type == UNIFORM_NA || num < 1 || strlen(name) >= sizeof(userUniforms[0].name) ||
	   numUserUniforms >= MAX_USER_UNIFORMS || userUniformSize + size > USER_UNIFORM_SIZE){
		RWERROR((ERR_GENERAL, "no space for uniform"));
		return -1;
	}
	UserUniform *u = &userUniforms[numUserUniforms];
	strcpy(u->name, name);
	u->type = type;
	u->num = num;
	u->offset = userUniformSize;
	u->size = size;
	userUniformSize += size;
	return NUM_UNIFORMS + numUserUniforms++;
}

void
setBoneMatrices(uint32 offset)
{
	if(dc->dynOffsets[BINDING_BONES] != offset){
		dc->dynOffsets[BINDING_BONES] = offset;
		dc->uniformSetDirty = 1;
	}
}

void
setMaterial(const RGBA &color, const SurfaceProperties &surfaceprops, float extraSurfProp)
{
	RGBAf col;
	convColor(&col, &color);
	setUniform(U_MATCOLOR, &col);
	float surfProps[4];
	surfProps[0] = surfaceprops.ambient;
	surfProps[1] = surfaceprops.specular;
	surfProps[2] = surfaceprops.diffuse;
	surfProps[3] = extraSurfProp;
	setUniform(U_SURFPROPS, surfProps);
}

// the merged draws' records are there too
static uint32
bonesRange(void)
{
	return mergeTableSize;
}

static void
createRing(UniformRing *ring, uint32 size)
{
	VkBufferCreateInfo binfo = {};
	binfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
	// the bones' range may go past the last of them
	binfo.size = size + bonesRange();
	binfo.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
	VmaAllocationCreateInfo ainfo = {};
	ainfo.usage = VMA_MEMORY_USAGE_AUTO;
	// random access, growing reads the old contents back
	ainfo.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
	VmaAllocationInfo allocInfo;
	vmaCreateBuffer(vkGlobals.allocator, &binfo, &ainfo, &ring->buf, &ring->alloc, &allocInfo);
	ring->data = (uint8*)allocInfo.pMappedData;
	ring->size = size;

	VkDescriptorPoolSize psize = { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, NUM_UNIFORM_BINDINGS };
	VkDescriptorPoolCreateInfo pinfo = {};
	pinfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
	pinfo.maxSets = 1;
	pinfo.poolSizeCount = 1;
	pinfo.pPoolSizes = &psize;
	vkCreateDescriptorPool(vkGlobals.device, &pinfo, nil, &ring->pool);

	VkDescriptorSetAllocateInfo sinfo = {};
	sinfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
	sinfo.descriptorPool = ring->pool;
	sinfo.descriptorSetCount = 1;
	sinfo.pSetLayouts = &uniformSetLayout;
	vkAllocateDescriptorSets(vkGlobals.device, &sinfo, &ring->set);

	VkDescriptorBufferInfo bufs[NUM_UNIFORM_BINDINGS] = {
		{ ring->buf, 0, sizeof(UniformState) },
		{ ring->buf, 0, sizeof(UniformScene) },
		{ ring->buf, 0, sizeof(UniformObject) },
		{ ring->buf, 0, bonesRange() },
		{ ring->buf, 0, sizeof(UniformUser) },
	};
	VkWriteDescriptorSet writes[NUM_UNIFORM_BINDINGS] = {};
	for(int i = 0; i < NUM_UNIFORM_BINDINGS; i++){
		writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
		writes[i].dstSet = ring->set;
		writes[i].dstBinding = i;
		writes[i].descriptorCount = 1;
		writes[i].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
		writes[i].pBufferInfo = &bufs[i];
	}
	vkUpdateDescriptorSets(vkGlobals.device, NUM_UNIFORM_BINDINGS, writes, 0, nil);
}

static void
destroyRing(void *arg)
{
	UniformRing *ring = (UniformRing*)arg;
	vkDestroyDescriptorPool(vkGlobals.device, ring->pool, nil);
	vmaDestroyBuffer(vkGlobals.allocator, ring->buf, ring->alloc);
	rwFree(ring);
}

static void
growUniformRing(UniformRings *u, uint32 need)
{
	UniformRing *ring = &u->rings[vkGlobals.frame];
	uint32 size = ring->size;
	while(size < need)
		size *= 2;
	// draws recorded so far keep the old buffer and set
	UniformRing *old = rwNewT(UniformRing, 1, MEMDUR_EVENT | ID_DRIVER);
	*old = *ring;
	createRing(ring, size);
	// offsets handed out this frame (bones, bound blocks) stay valid in the new buffer
	memcpy(ring->data, old->data, u->pos);
	deferDestroy(destroyRing, old);
	dc->uniformSetDirty = 1;
}

// before the frame uses it, so frames like the last one don't grow it midway
static void
beginUniformRings(UniformRings *u, uint32 minSize)
{
	UniformRing *ring = &u->rings[vkGlobals.frame];
	uint32 need = u->pos + u->pos/4;
	u->pos = 0;
	if(ring->size == 0)
		createRing(ring, minSize);
	if(ring->size < need)
		growUniformRing(u, need);
}

static void
destroyUniformRings(UniformRings *u)
{
	for(int i = 0; i < VK_MAX_FRAMES; i++){
		vkDestroyDescriptorPool(vkGlobals.device, u->rings[i].pool, nil);
		vmaDestroyBuffer(vkGlobals.allocator, u->rings[i].buf, u->rings[i].alloc);
	}
	*u = {};
}

uint8*
allocUniform(uint32 size, uint32 *offset)
{
	UniformRings *u = dc->uniforms;
	UniformRing *ring = &u->rings[vkGlobals.frame];
	uint32 pos = (u->pos + ringAlign-1) & ~(ringAlign-1);
	if(pos + size > ring->size)
		growUniformRing(u, pos + size);
	u->pos = pos + size;
	*offset = pos;
	return ring->data + pos;
}

static uint32
rasterSlot(Raster *r)
{
	return (uint32)(((uintptr)r >> 4) * 2654435761u) % RASTER_COUNT_SIZE;
}

static uint32
texSetHash(const VkImageView *views, const VkSampler *samplers)
{
	return (uint32)fnv1a(samplers, NUM_TEXTURE_BINDINGS*sizeof(VkSampler),
		fnv1a(views, NUM_TEXTURE_BINDINGS*sizeof(VkImageView)));
}

static void
freeSetCB(void *arg)
{
	if(numTexPools == 0)	// closed meanwhile
		return;
	if(numFreeSets >= maxFreeSets){
		maxFreeSets = maxFreeSets ? maxFreeSets*2 : 256;
		freeSets = (VkDescriptorSet*)rwRealloc(freeSets, maxFreeSets*sizeof(VkDescriptorSet),
			MEMDUR_EVENT | ID_DRIVER);
	}
	freeSets[numFreeSets++] = (VkDescriptorSet)(uintptr)arg;
}

static void
dropTexCombos(TexComboEntry *combos, Raster *raster)
{
	for(int32 c = 0; c < TEX_COMBO_SIZE; c++)
		for(int32 i = 0; i < NUM_TEXTURE_BINDINGS; i++)
			if(combos[c].rasters[i] == raster){
				combos[c].set = VK_NULL_HANDLE;
				break;
			}
}

static void
dropTexSets(Raster *raster)
{
	std::lock_guard<std::mutex> l(cacheLock);
	GETVKRASTEREXT(raster)->texSet = VK_NULL_HANDLE;
	if(rasterCounts[rasterSlot(raster)] == 0)
		return;
	dropTexCombos(mainTexCombos, raster);
	for(int32 i = 0; i < MAX_DRAW_PARTS; i++)
		if(parts[i])
			dropTexCombos(parts[i]->texCombos, raster);
	for(uint32 b = 0; b < numTexSetBuckets; b++){
		int32 *link = &texSetBuckets[b];
		while(*link >= 0){
			TexSetEntry *e = &texSets[*link];
			int32 i;
			for(i = 0; i < NUM_TEXTURE_BINDINGS; i++)
				if(e->rasters[i] == raster)
					break;
			if(i == NUM_TEXTURE_BINDINGS){
				link = &e->next;
				continue;
			}
			int32 idx = *link;
			*link = e->next;
			for(i = 0; i < NUM_TEXTURE_BINDINGS; i++)
				if(e->rasters[i])
					rasterCounts[rasterSlot(e->rasters[i])]--;
			// frames in flight may still use it
			deferDestroy(freeSetCB, (void*)(uintptr)e->set);
			e->next = freeTexSetEntry;
			freeTexSetEntry = idx;
			numTexSets--;
		}
	}
}

static VkDescriptorPool
createTexPool(void)
{
	VkDescriptorPoolSize size = { VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, SETS_PER_POOL*NUM_TEXTURE_BINDINGS };
	VkDescriptorPoolCreateInfo pinfo = {};
	pinfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
	pinfo.maxSets = SETS_PER_POOL;
	pinfo.poolSizeCount = 1;
	pinfo.pPoolSizes = &size;
	VkDescriptorPool pool;
	vkCreateDescriptorPool(vkGlobals.device, &pinfo, nil, &pool);
	return pool;
}

static VkDescriptorSet
allocTextureSet(void)
{
	if(numFreeSets > 0)
		return freeSets[--numFreeSets];
	VkDescriptorSet set = VK_NULL_HANDLE;
	VkDescriptorSetAllocateInfo info = {};
	info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
	info.descriptorSetCount = 1;
	info.pSetLayouts = &textureSetLayout;
	if(numTexPools && texPoolUsed < SETS_PER_POOL){
		info.descriptorPool = texPools[numTexPools-1];
		if(vkAllocateDescriptorSets(vkGlobals.device, &info, &set) == VK_SUCCESS){
			texPoolUsed++;
			return set;
		}
	}
	// pool full, take the spare or make a new one
	VkDescriptorPool pool = spareTexPool;
	spareTexPool = VK_NULL_HANDLE;
	if(pool == VK_NULL_HANDLE)
		pool = createTexPool();
	texPools = (VkDescriptorPool*)rwRealloc(texPools, (numTexPools+1)*sizeof(VkDescriptorPool),
		MEMDUR_EVENT | ID_DRIVER);
	texPools[numTexPools++] = pool;
	info.descriptorPool = pool;
	vkAllocateDescriptorSets(vkGlobals.device, &info, &set);
	texPoolUsed = 1;
	return set;
}

static void
growTexSetBuckets(void)
{
	uint32 n = numTexSetBuckets ? numTexSetBuckets*2 : 1024;
	rwFree(texSetBuckets);
	texSetBuckets = rwNewT(int32, n, MEMDUR_EVENT | ID_DRIVER);
	for(uint32 i = 0; i < n; i++)
		texSetBuckets[i] = -1;
	numTexSetBuckets = n;
	// rehash live entries, free ones are on the free list
	uint8 *dead = rwNewT(uint8, maxTexSets, MEMDUR_FUNCTION | ID_DRIVER);
	memset(dead, 0, maxTexSets);
	for(int32 i = freeTexSetEntry; i >= 0; i = texSets[i].next)
		dead[i] = 1;
	for(int32 i = 0; i < maxTexSets; i++){
		if(dead[i])
			continue;
		uint32 b = texSetHash(texSets[i].views, texSets[i].samplers) & (n-1);
		texSets[i].next = texSetBuckets[b];
		texSetBuckets[b] = i;
	}
	rwFree(dead);
}

static VkDescriptorSet
getTextureSet(Raster **rasters, VkImageView *views, VkSampler *samplers)
{
	std::lock_guard<std::mutex> l(cacheLock);
	uint32 h = texSetHash(views, samplers);
	if(numTexSetBuckets){
		for(int32 i = texSetBuckets[h & (numTexSetBuckets-1)]; i >= 0; i = texSets[i].next){
			TexSetEntry *e = &texSets[i];
			if(memcmp(e->views, views, sizeof(e->views)) == 0 &&
			   memcmp(e->samplers, samplers, sizeof(e->samplers)) == 0)
				return e->set;
		}
	}

	// new entry
	if((uint32)numTexSets+1 > numTexSetBuckets)
		growTexSetBuckets();
	if(freeTexSetEntry < 0){
		int32 n = maxTexSets ? maxTexSets*2 : 1024;
		texSets = (TexSetEntry*)rwRealloc(texSets, n*sizeof(TexSetEntry), MEMDUR_EVENT | ID_DRIVER);
		// the new ones go on the free list
		for(int32 i = n-1; i >= maxTexSets; i--){
			texSets[i].next = freeTexSetEntry;
			freeTexSetEntry = i;
		}
		maxTexSets = n;
	}
	int32 idx = freeTexSetEntry;
	freeTexSetEntry = texSets[idx].next;
	TexSetEntry *e = &texSets[idx];
	memcpy(e->rasters, rasters, sizeof(e->rasters));
	memcpy(e->views, views, sizeof(e->views));
	memcpy(e->samplers, samplers, sizeof(e->samplers));
	e->set = allocTextureSet();
	uint32 b = h & (numTexSetBuckets-1);
	e->next = texSetBuckets[b];
	texSetBuckets[b] = idx;
	numTexSets++;
	for(int i = 0; i < NUM_TEXTURE_BINDINGS; i++)
		if(rasters[i])
			rasterCounts[rasterSlot(rasters[i])]++;

	VkDescriptorImageInfo images[NUM_TEXTURE_BINDINGS];
	for(int i = 0; i < NUM_TEXTURE_BINDINGS; i++){
		images[i].imageView = views[i];
		images[i].sampler = samplers[i];
		images[i].imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	}
	// one each: a write that goes on over the next bindings only sets the first with adreno's 2021 drivers
	VkWriteDescriptorSet writes[NUM_TEXTURE_BINDINGS] = {};
	for(int i = 0; i < NUM_TEXTURE_BINDINGS; i++){
		writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
		writes[i].dstSet = e->set;
		writes[i].dstBinding = i;
		writes[i].descriptorCount = 1;
		writes[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
		writes[i].pImageInfo = &images[i];
	}
	vkUpdateDescriptorSets(vkGlobals.device, NUM_TEXTURE_BINDINGS, writes, 0, nil);
	return e->set;
}

static void
bindTextureSet(VkDescriptorSet set, VkPipelineLayout layout = pipelineLayout)
{
	if(set != dc->boundTexSet){
		dc->boundTexSet = set;
		streamBindSets(layout, SET_TEXTURES, 1, &set, 0, nil);
	}
}

static void
flushTextures(void)
{
	// mostly one texture, its raster remembers the set. for the main thread only
	RwRasterStateCache *ts = &dc->rwStateCache.texstage[0];
	VkRaster *natras = ts->raster ? GETVKRASTEREXT(ts->raster) : nil;
	bool single = natras != nil && dc->stream == nil;
	for(int i = 1; i < NUM_TEXTURE_BINDINGS; i++)
		if(dc->rwStateCache.texstage[i].raster)
			single = false;
	const int32 mipBias = inScene() ? getSceneMipBias() : 0;
	if(single && natras->texSet && natras->texSetEpoch == texSetEpoch && natras->texSetMipBias == mipBias &&
	   natras->texSetFilter == ts->filter && natras->texSetMaxAniso == ts->maxAniso &&
	   natras->texSetAddressU == ts->addressingU && natras->texSetAddressV == ts->addressingV){
		bindTextureSet(natras->texSet);
		return;
	}

	TexComboEntry *combo = nil;
	uint32 sampling[NUM_TEXTURE_BINDINGS];
	if(!single){
		uint32 h = 0;
		for(int i = 0; i < NUM_TEXTURE_BINDINGS; i++){
			RwRasterStateCache *s = &dc->rwStateCache.texstage[i];
			sampling[i] = (uint32)s->filter | (uint32)s->addressingU<<8 | (uint32)s->addressingV<<16 | (uint32)s->maxAniso<<24 |
				(uint32)mipBias<<30;
			h = h*31 + (uint32)((uintptr)s->raster >> 4) + sampling[i];
		}
		combo = &dc->texCombos[(h * 2654435761u) >> 24];
		bool hit = combo->set != VK_NULL_HANDLE && combo->epoch == texSetEpoch;
		for(int i = 0; hit && i < NUM_TEXTURE_BINDINGS; i++)
			hit = combo->rasters[i] == dc->rwStateCache.texstage[i].raster && combo->sampling[i] == sampling[i];
		if(hit){
			bindTextureSet(combo->set);
			return;
		}
	}

	Raster *rasters[NUM_TEXTURE_BINDINGS];
	VkImageView views[NUM_TEXTURE_BINDINGS];
	VkSampler samplers[NUM_TEXTURE_BINDINGS];
	for(int i = 0; i < NUM_TEXTURE_BINDINGS; i++){
		RwRasterStateCache *stage = &dc->rwStateCache.texstage[i];
		rasters[i] = stage->raster;
		if(stage->raster){
			VkRaster *stageRas = PLUGINOFFSET(VkRaster, stage->raster, nativeRasterOffset);
			views[i] = stageRas->view;
			// autogenerated mips are only in the image
			samplers[i] = getSampler(stage->filter, stage->addressingU, stage->addressingV,
				stage->maxAniso, stageRas->numMips > 1, mipBias);
		}else{
			views[i] = whiteView;
			samplers[i] = getSampler(Texture::NEAREST, Texture::WRAP, Texture::WRAP, 1, 0);
		}
	}
	VkDescriptorSet set = getTextureSet(rasters, views, samplers);
	if(combo){
		memcpy(combo->rasters, rasters, sizeof(combo->rasters));
		memcpy(combo->sampling, sampling, sizeof(combo->sampling));
		combo->epoch = texSetEpoch;
		combo->set = set;
	}
	if(single){
		natras->texSet = set;
		natras->texSetEpoch = texSetEpoch;
		natras->texSetFilter = ts->filter;
		natras->texSetMaxAniso = ts->maxAniso;
		natras->texSetMipBias = mipBias;
		natras->texSetAddressU = ts->addressingU;
		natras->texSetAddressV = ts->addressingV;
	}
	bindTextureSet(set);
}

// the raster can be sampled by the next draw, false for a part that can't have it. it may restart the rendering
static bool32
makeReadable(Raster *r, int32 stage)
{
	VkRaster *natras = GETVKRASTEREXT(r);
	if(dc->stream){
		// preparePartRaster's were readable where the part is, the main thread may be past that
		if(natras->useSerial == recordSerial)
			return 1;
		// a part can't leave the rendering it's in
		if(natras->layout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL){
			if(natras->image != VK_NULL_HANDLE)
				fprintf(stderr, "a part's texture isn't readable: stage %d, type %d, format %X, %dx%d, layout %d, used %u, now %u\n",
					stage, r->type, r->format, r->width, r->height, natras->layout, natras->useSerial, recordSerial);
			assert(natras->image == VK_NULL_HANDLE);
			return 0;
		}
		natras->useSerial = recordSerial;
		return 1;
	}
	natras->useSerial = recordSerial;
	if(natras->layout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL){
		endRendering();
		queueTransitionRaster(r, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
		beginRendering();
	}
	return 1;
}

void
flushUniforms(void)
{
	checkCommandBuffer();
	uint8 *p;

	if(dc->stateDirty){
		switch(dc->alphaFunc){
		case ALPHAALWAYS:
		default:
			dc->uniformState.alphaRefLow = -1000.0f;
			dc->uniformState.alphaRefHigh = 1000.0f;
			break;
		case ALPHAGREATEREQUAL:
			dc->uniformState.alphaRefLow = dc->alphaRef - ALPHA_HALF_STEP;
			dc->uniformState.alphaRefHigh = 1000.0f;
			break;
		case ALPHALESS:
			dc->uniformState.alphaRefLow = -1000.0f;
			dc->uniformState.alphaRefHigh = dc->alphaRef - ALPHA_HALF_STEP;
			break;
		case ALPHAGREATER:
			dc->uniformState.alphaRefLow = dc->alphaRef + ALPHA_HALF_STEP;
			dc->uniformState.alphaRefHigh = 1000.0f;
			break;
		}
		dc->uniformState.fogDisable = dc->rwStateCache.fogEnable ? 0.0f : 1.0f;
		dc->uniformState.fogStart = dc->rwStateCache.fogStart;
		dc->uniformState.fogEnd = dc->rwStateCache.fogEnd;
		dc->uniformState.fogRange = 1.0f/(dc->rwStateCache.fogStart - dc->rwStateCache.fogEnd);
		p = allocUniform(sizeof(UniformState), &dc->dynOffsets[BINDING_STATE]);
		memcpy(p, &dc->uniformState, sizeof(UniformState));
		dc->stateDirty = 0;
		dc->uniformSetDirty = 1;
	}
	if(dc->sceneDirty){
		p = allocUniform(sizeof(UniformScene), &dc->dynOffsets[BINDING_SCENE]);
		memcpy(p, &dc->uniformScene, sizeof(UniformScene));
		dc->sceneDirty = 0;
		dc->uniformSetDirty = 1;
	}
	// setters only flag it when something changed
	if(dc->objectDirty){
		p = allocUniform(sizeof(UniformObject), &dc->dynOffsets[BINDING_OBJECT]);
		memcpy(p, &dc->uniformObject, sizeof(UniformObject));
		dc->lastObject = dc->uniformObject;
		dc->lastObjectValid = 1;
		dc->uniformSetDirty = 1;
		dc->objectDirty = 0;
	}
	if(dc->userDirty){
		p = allocUniform(sizeof(UniformUser), &dc->dynOffsets[BINDING_USER]);
		// optimisation: only what's registered
		memcpy(p, &dc->uniformUser, userUniformSize);
		dc->userDirty = 0;
		dc->uniformSetDirty = 1;
	}
	if(dc->pushDirty){
		streamPushConstants(pipelineLayout, uniformStages(), sizeof(UniformPush), &dc->uniformPush);
		dc->pushDirty = 0;
	}
	if(dc->uniformSetDirty){
		streamBindSets(pipelineLayout, SET_UNIFORMS, 1, &dc->uniforms->rings[vkGlobals.frame].set, NUM_UNIFORM_BINDINGS, dc->dynOffsets);
		dc->uniformSetDirty = 0;
	}
	// sampled rasters have to be shader readable, which can't change while rendering
	// layouts only change outside of rendering, so check when it restarted
	if(dc->textureSetDirty || dc->texCheckDirty){
		for(int i = 0; i < NUM_TEXTURE_BINDINGS; i++){
			Raster *r = dc->rwStateCache.texstage[i].raster;
			if(r && !makeReadable(r, i))
				dc->rwStateCache.texstage[i].raster = nil;
		}
		dc->texCheckDirty = 0;
	}
	if(dc->textureSetDirty){
		flushTextures();
		dc->textureSetDirty = 0;
	}
	// the ray traced reflections' sets, bound once
	if(dc->rtSetsDirty){
		rtBindReflectSets();
		dc->rtSetsDirty = 0;
	}
}

/*
 * batched draws: a pass's opaque meshes are records in a host buffer and indirect draws, by their vertex input and
 * cull mode, drawn at batchFlush. a record is a mesh's world matrix, material, texture and sampler slots and light
 * set, the shader finds it by its instance. with multi draw indirect, the textures' array and
 * device addresses.
 * without the two latter (mobile gpus) a bucket is its textures' and lights' too, they're bound for it, and its
 * meshes are direct draws, the same ones one instanced: on adreno 6xx an indirect draw took longer than what it
 * saved, and so did lights read from a storage buffer. the records are instanced vertex attributes
 */

// keep in sync with source/Pipes/MBR/vk/pipe_batch.vert
struct BatchDraw
{
	RawMatrix world;
	RGBAf matColor;
	float32 surfProps[4];
	uint32 lights, texture, samplers, envTexture;	// lights: the app's flags <<24, samplers: the env map's <<16
	float32 envFactor[4];
};
// UniformObject's start
struct BatchLights
{
	RGBAf ambLight;
	V4d lightParams[MAX_LIGHTS];
	V4d lightPosition[MAX_LIGHTS];
	V4d lightDirection[MAX_LIGHTS];
	RGBAf lightColor[MAX_LIGHTS];
};
enum {
	// per frame in flight, past them the meshes aren't batched
	BATCH_DRAWS = 16384,
	BATCH_LIGHT_SETS = 1024,
	BATCH_SAMPLERS = 64,	// keep in sync with vkrt.cpp
	// a flush's vertex inputs, cull modes and bound textures
	BATCH_BUCKETS = 1024,
	BATCH_BUCKET_HASH = BATCH_BUCKETS*2
};
// the texture slot of no texture, white in the shader
static const uint32 BATCH_NO_TEXTURE = 0xFFFFFFFF;
struct BatchBucket
{
	InstanceDataHeader *header;	// the first one's, for the vertex input
	VkBuffer vbo, ibo;
	uint64 layoutHash;
	uint32 primType;
	VkCullModeFlags cullMode;
	// without bindless
	Texture *texture, *envTexture;
	int32 lights;	// BatchPass::lightSets
	uint32 numDraws;
	uint32 next;	// at the flush, where its next command goes
};
struct BatchCmd
{
	VkDrawIndexedIndirectCommand cmd;
	uint32 bucket;
};
struct BatchLightSet
{
	BatchLights lights;
	int32 num;
};
// the merged meshes', see flushMerged
// keep in sync with the app's shader
struct MergeRecord
{
	float32 world[3][4];	// right, up and at, the position in w
	uint32 color;
	uint32 surfProps[2];	// halves as BatchDraw's: ambient, specular, diffuse, its power
	uint32 flags;	// the app's, the texture's place in its draw's set <<8, the env map's <<12
	uint32 envFactor[2];
	uint32 envXform[2];
};
struct MergeModel;
struct MergeDraw
{
	MergeModel *model;
	uint32 slot;
	VkCullModeFlags cullMode;
	Texture *texture, *envTexture;
	bool32 noTexture, noEnvTexture;
	int32 lights;
	uint32 group;	// batchGroup's count
	int32 textures;	// a blended one's in mergeTable, once it's made
	MergeRecord record;
};
// a context's pass and its buckets and commands since the last flush
struct BatchPass
{
	int32 shader = -1;	// -1 not in a pass
	BatchLights lastLights;
	int32 lastNumLights = -1;	// -1 for none this frame
	uint32 lastLightSet;
	BatchBucket buckets[BATCH_BUCKETS];
	int16 bucketHash[BATCH_BUCKET_HASH];	// index+1, 0 free
	int32 numBuckets;
	int32 lastBucket;
	BatchCmd *cmds;
	uint32 numPending, maxPending;
	// without bindless
	BatchDraw *draws;	// the cmds' records, written at the flush in their order
	uint64 *order;
	BatchLightSet *lightSets;	// since batchBegin
	int32 numLightSets, maxLightSets;
	// the merged meshes, a group's are from groups' on
	int32 mergeShader = -1, mergeBlendedShader = -1;
	int32 numDefaults = -1;	// batchDefaults' meshes, -1 it's off
	MergeModel *group = nil;	// nil they're not merged
	uint32 groupStamp = 0;
	uint32 slotStamps[256] = {};	// the group the slot was last drawn in
	std::vector<MergeDraw> merged;
	std::vector<uint32> groups;
	std::vector<MergeDraw> blended;	// since batchBegin
	std::vector<MergeDraw> statics;	// batchAtomic's
	MergeModel *staticPage;	// of the item batchAtomic is at
	uint32 staticSerial;	// this flush's
};
struct BatchIndirect
{
	VkBuffer buffer;
	VkDeviceSize offset;
	uint32 count;
};

// else the meshes are direct draws with their textures bound, and merged where they can be
static bool32
batchIndirect(void)
{
	return vkGlobals.bindless && !vkGlobals.batchDirect;
}

// BatchDraw as attributes past the meshes' own, keep in sync with the app's shader
static void
addInstanceLayout(void)
{
	// the coordinates past the shaders' two aren't used
	int32 n = 0;
	for(int32 i = 0; i < dc->curNumAttribs; i++)
		if(dc->curAttribs[i].location < NUM_SHADER_INPUTS)
			dc->curAttribs[n++] = dc->curAttribs[i];
	VkVertexInputBindingDescription *b = &dc->curBindings[dc->curNumBindings++];
	b->binding = INSTANCE_BINDING;
	b->stride = sizeof(BatchDraw);
	b->inputRate = VK_VERTEX_INPUT_RATE_INSTANCE;
	static_assert(sizeof(BatchDraw) == 8*16 && NUM_SHADER_INPUTS + 8 <= MAX_VTX_ATTRIBS, "the record's attributes");
	for(uint32 i = 0; i < 8; i++){
		VkVertexInputAttributeDescription *a = &dc->curAttribs[n++];
		a->location = MAX_VTX_ATTRIBS - 8 + i;
		a->binding = INSTANCE_BINDING;
		a->format = i*16 == offsetof(BatchDraw, lights) ? VK_FORMAT_R32G32B32A32_UINT : VK_FORMAT_R32G32B32A32_SFLOAT;
		a->offset = i*16;
	}
	dc->curNumAttribs = n;
}

static VkBuffer batchBuf;
static VmaAllocation batchAlloc;
static uint8 *batchData;
static bool32 batchFailed;
static uint32 batchAddr[4];
static VkDeviceSize batchLightsOffset, batchCmdsOffset;
// the frame's records, light sets and commands, the parts' too
static std::atomic<uint32> batchNumDraws, batchNumLights, batchNumCmds;

static void
destroyBatchBuffer(void)
{
	if(batchBuf)
		vmaDestroyBuffer(vkGlobals.allocator, batchBuf, batchAlloc);
	batchBuf = VK_NULL_HANDLE;
	batchData = nil;
	batchFailed = 0;
}

static bool32
createBatchBuffer(void)
{
	VkDeviceSize drawsSize = (VkDeviceSize)VK_MAX_FRAMES*BATCH_DRAWS*sizeof(BatchDraw);
	VkDeviceSize lightsSize = (VkDeviceSize)VK_MAX_FRAMES*BATCH_LIGHT_SETS*sizeof(BatchLights);
	VkDeviceSize cmdsSize = (VkDeviceSize)VK_MAX_FRAMES*BATCH_DRAWS*sizeof(VkDrawIndexedIndirectCommand);
	VkBufferCreateInfo info = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
	info.size = drawsSize + lightsSize + cmdsSize;
	info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
		VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
	if(!batchIndirect()){
		// the merged draws' indices in place of the commands
		lightsSize = 0;
		info.size = drawsSize + VK_MAX_FRAMES*mergeIndexSize;
		info.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT;
	}
	info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
	VmaAllocationCreateInfo ainfo = {};
	ainfo.usage = VMA_MEMORY_USAGE_AUTO;
	ainfo.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
	VmaAllocationInfo allocInfo;
	if(vmaCreateBuffer(vkGlobals.allocator, &info, &ainfo, &batchBuf, &batchAlloc, &allocInfo) != VK_SUCCESS){
		batchBuf = VK_NULL_HANDLE;
		return 0;
	}
	batchData = (uint8*)allocInfo.pMappedData;
	batchLightsOffset = drawsSize;
	batchCmdsOffset = drawsSize + lightsSize;
	if(!batchIndirect())
		return 1;
	VkBufferDeviceAddressInfo dinfo = { VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO };
	dinfo.buffer = batchBuf;
	VkDeviceAddress draws = vkGetBufferDeviceAddress(vkGlobals.device, &dinfo);
	VkDeviceAddress lights = draws + batchLightsOffset;
	batchAddr[0] = (uint32)draws;
	batchAddr[1] = (uint32)(draws>>32);
	batchAddr[2] = (uint32)lights;
	batchAddr[3] = (uint32)(lights>>32);
	return 1;
}

bool32
batchSupported(void)
{
	return vkGlobals.multiDrawIndirect || !batchIndirect();
}

bool32
batchBindsTextures(void)
{
	return !batchIndirect();
}

static void clearMerged(BatchPass *bp);

// the next flush's
static void
clearBuckets(BatchPass *bp)
{
	if(bp->numBuckets)
		memset(bp->bucketHash, 0, sizeof(bp->bucketHash));
	bp->numBuckets = 0;
	bp->lastBucket = -1;
	bp->numPending = 0;
	clearMerged(bp);
}

// the buffer's made
static bool32
batchReady(void)
{
	// the set may come later
	if(!batchSupported() || (batchIndirect() && rtTextureSet() == VK_NULL_HANDLE))
		return 0;
	if(batchData == nil){
		if(batchFailed)
			return 0;
		if(!createBatchBuffer()){
			batchFailed = 1;
			return 0;
		}
	}
	return 1;
}

bool32
batchBegin(Shader *shader, Shader *merged, Shader *mergedBlended)
{
	if(dc->batch == nil)
		dc->batch = new BatchPass();
	BatchPass *bp = dc->batch;
	bp->shader = -1;
	if(shader == nil || !batchReady())
		return 0;
	bp->shader = shader->id;
	bp->numDefaults = -1;
	clearBuckets(bp);
	if(!batchIndirect()){
		bp->lastNumLights = -1;
		bp->numLightSets = 0;
		bp->mergeShader = merged ? merged->id : -1;
		bp->mergeBlendedShader = mergedBlended ? mergedBlended->id : -1;
		bp->blended.clear();
		return 1;
	}
	if(memcmp(dc->uniformScene.batchAddr, batchAddr, sizeof(batchAddr)) != 0){
		memcpy(dc->uniformScene.batchAddr, batchAddr, sizeof(batchAddr));
		dc->sceneDirty = 1;
	}
	return 1;
}

// what a header's mesh was batched from and its record's and draw's parts (InstanceDataHeaderVk::batch)
struct BatchCacheMesh
{
	// the material's, checked each time
	Texture *texture;
	Raster *raster;	// without bindless, nothing else tells it's another
	RGBA color;
	SurfaceProperties surfProps;
	int32 kind;	// BATCH_MESH_*
	RGBAf matColor;
	float32 recSurfProps[4];
	uint32 slot, samplers, envSlot, flags;
	Texture *drawTexture, *envTexture;	// the bucket's
	float32 envFactor[4];
	uint32 numIndex, firstIndex;
	int32 vertexOffset;
	RGBA recColor;
	bool32 noMerge;
};
struct BatchCache
{
	bool32 valid;
	// what the meshes' records and draws were made with
	VkBuffer vbo, ibo;
	VkDeviceSize vboOffset, iboOffset;
	uint32 texSerial;
	uint32 gen;
	int32 numMeshes;
	int32 numDraws;
	bool32 none;	// a mesh it can't batch
	bool32 skipped;	// blended ones left out
	bool32 lit;	// the geometry has normals and lights
	int32 sceneModel;	// -1 none
	BatchCacheMesh meshes[1];
};

static void freeStatics(InstanceDataHeader *header);
static void sceneUpdateModel(BatchCache *c, InstanceDataHeader *header);
static void sceneFreeModel(int32 model);

void
sceneFreeCache(BatchCache **cache)
{
	BatchCache *c = *cache;
	*cache = nil;
	if(c == nil)
		return;
	gpuDelete([c] {
		if(c->sceneModel >= 0)
			sceneFreeModel(c->sceneModel);
		rwFree(c);
	});
}

void
batchFreeCache(InstanceDataHeader *header)
{
	sceneFreeCache(&getVkHeader(header)->batch);
	freeStatics(header);
}

static int32
findBucket(InstanceDataHeader *header, Texture *texture, Texture *envTexture, int32 lights)
{
	InstanceDataHeaderVk *h = getVkHeader(header);
	VkCullModeFlags cull = dc->curDynState.cullMode;
	BatchPass *bp = dc->batch;
	// the records have them
	if(batchIndirect()){
		texture = envTexture = nil;
		lights = 0;
	}
	auto is = [&](const BatchBucket *b){
		return b->vbo == h->vbo.buffer && b->ibo == h->ibo.buffer && b->layoutHash == h->layout.hash &&
			b->primType == header->primType && b->cullMode == cull && b->texture == texture && b->envTexture == envTexture &&
			b->lights == lights;
	};
	// mostly the last one's
	if(bp->lastBucket >= 0 && is(&bp->buckets[bp->lastBucket]))
		return bp->lastBucket;
	uint64 key = h->layout.hash ^ (uint64)lights<<16 ^ (uint64)header->primType<<8 ^ cull;
	key = key*31 + ((uintptr)h->vbo.buffer >> 4);
	key = key*31 + ((uintptr)h->ibo.buffer >> 4);
	key = key*31 + ((uintptr)texture >> 4);
	key = key*31 + ((uintptr)envTexture >> 4);
	uint32 slot = (key*0x9E3779B97F4A7C15ull) >> 32;
	for(;; slot++){
		slot %= BATCH_BUCKET_HASH;
		int32 i = bp->bucketHash[slot] - 1;
		if(i < 0)
			break;
		if(is(&bp->buckets[i]))
			return bp->lastBucket = i;
	}
	if(bp->numBuckets >= BATCH_BUCKETS)
		return -1;
	BatchBucket *b = &bp->buckets[bp->numBuckets];
	b->header = header;
	b->vbo = h->vbo.buffer;
	b->ibo = h->ibo.buffer;
	b->layoutHash = h->layout.hash;
	b->primType = header->primType;
	b->cullMode = cull;
	b->texture = texture;
	b->envTexture = envTexture;
	b->lights = lights;
	b->numDraws = 0;
	bp->bucketHash[slot] = bp->numBuckets + 1;
	return bp->lastBucket = bp->numBuckets++;
}

// of the slots and samplers the caches keep
static uint32 batchTextureSerial(void) { return rtTextureSerial() + getSceneMipBiasSerial(); }

// the texture's slot and sampler for the batched shader, false if it can't sample it now
static bool32
batchTexture(Texture *tex, uint32 *slot, uint32 *sampler)
{
	*slot = BATCH_NO_TEXTURE;
	*sampler = 0;
	Raster *r = tex ? tex->raster : nil;
	// bound without bindless
	if(r == nil || !batchIndirect())
		return 1;
	VkRaster *natras = GETVKRASTEREXT(r);
	if(natras->layout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)
		return 0;
	*slot = rtRasterSlot(r);
	if(*slot == BATCH_NO_TEXTURE)
		return 0;
	// optimisation: the sampler of its last texture's filter and addressing
	int32 filter = tex->getFilter();
	int32 addressU = tex->getAddressU();
	int32 addressV = tex->getAddressV();
	int32 maxAniso = tex->getMaxAnisotropy();
	int32 mipBias = getSceneMipBias();
	uint32 key = 0x80000000 | filter | addressU<<4 | addressV<<8 | (maxAniso & 0xFF)<<12 | mipBias<<20;
	// the part's thread and the main one may both find it, the sampler is there before its key
	int32 s;
	if(natras->batchSamplerKey == key){
		std::atomic_thread_fence(std::memory_order_acquire);
		s = natras->batchSampler;
	}else{
		s = findSampler(filter, addressU, addressV, maxAniso, natras->numMips > 1, mipBias);
		natras->batchSampler = s;
		std::atomic_thread_fence(std::memory_order_release);
		natras->batchSamplerKey = key;
	}
	if(s >= BATCH_SAMPLERS)
		return 0;
	uint32 epoch = rtTextureEpoch();
	if(samplers[s].batchEpoch != epoch){
		if(!rtSetSampler(s, samplers[s].sampler))
			return 0;
		samplers[s].batchEpoch = epoch;
	}
	*sampler = s;
	return 1;
}

// the meshes' records and draws from the materials and cb, nil if it can't now
static BatchCache*
buildCache(BatchCache **cache, const DrawItem *item, InstanceDataHeader *header, BatchMeshCB cb, uint32 gen)
{
	ZoneScopedN("vk batch cache");
	InstanceDataHeaderVk *h = getVkHeader(header);
	// the layout is built by the first unbatched draw
	if(h->layout.hash == 0)
		return nil;
	int32 n = header->numMeshes;
	BatchCache *c = *cache;
	if(c == nil || c->numMeshes != n){
		sceneFreeCache(cache);
		c = (BatchCache*)rwMalloc(sizeof(BatchCache) + (n > 1 ? n-1 : 0)*sizeof(BatchCacheMesh),
			MEMDUR_EVENT | ID_DRIVER);
		*cache = c;
		if(c == nil)
			return nil;
		c->sceneModel = -1;
	}
	c->valid = 0;
	c->vbo = h->vbo.buffer;
	c->ibo = h->ibo.buffer;
	c->vboOffset = h->vbo.offset;
	c->iboOffset = h->ibo.offset;
	c->texSerial = batchTextureSerial();
	c->gen = gen;
	c->numMeshes = n;
	c->numDraws = 0;
	c->none = 0;
	c->skipped = 0;
	c->lit = (item->geometry->flags & Geometry::LIGHT) != 0;
	uint32 stride = h->layout.bindings[0].stride;
	for(int32 i = 0; i < n; i++){
		InstanceData *inst = &header->inst[i];
		BatchCacheMesh *cm = &c->meshes[i];
		cm->texture = item->meshes[i].texture;
		cm->raster = cm->texture ? cm->texture->raster : nil;
		cm->color = item->meshes[i].color;
		cm->surfProps = item->meshes[i].surfaceProps;
		BatchMesh bm;
		bm.color = cm->color;
		bm.texture = nil;
		bm.envTexture = nil;
		memset(bm.envFactor, 0, sizeof(bm.envFactor));
		bm.flags = 0;
		bm.noMerge = 0;
		cm->kind = cb(item, header, inst, &bm);
		if(cm->kind == BATCH_MESH_SKIP){
			c->skipped = 1;
			continue;
		}
		if(cm->kind != BATCH_MESH_DRAW){
			c->none = 1;
			continue;
		}
		uint32 sampler, envSampler = 0;
		if(!batchTexture(bm.texture, &cm->slot, &sampler))
			return nil;
		cm->envSlot = BATCH_NO_TEXTURE;
		if(bm.envTexture && !batchTexture(bm.envTexture, &cm->envSlot, &envSampler))
			return nil;
		cm->samplers = sampler | envSampler<<16;
		cm->flags = bm.flags<<24;
		cm->drawTexture = bm.texture;
		cm->envTexture = bm.envTexture;
		memcpy(cm->envFactor, bm.envFactor, sizeof(cm->envFactor));
		convColor(&cm->matColor, &bm.color);
		cm->recColor = bm.color;
		cm->noMerge = bm.noMerge;
		cm->recSurfProps[0] = cm->surfProps.ambient;
		cm->recSurfProps[1] = cm->surfProps.specular;
		cm->recSurfProps[2] = cm->surfProps.diffuse;
		cm->recSurfProps[3] = 0.0f;
		cm->numIndex = inst->numIndex;
		cm->firstIndex = h->ibo.offset/2 + inst->offset/2;
		cm->vertexOffset = stride ? h->vbo.offset/stride : 0;
		c->numDraws++;
	}
	c->valid = 1;
	if(c->sceneModel >= 0)
		sceneUpdateModel(c, header);
	return c;
}

// made from the same buffers, textures, materials and gen
static bool32
cacheValid(BatchCache *c, const DrawItem *item, InstanceDataHeader *header, uint32 gen)
{
	InstanceDataHeaderVk *h = getVkHeader(header);
	if(c == nil || !c->valid || c->gen != gen || c->texSerial != batchTextureSerial() ||
	   c->vbo != h->vbo.buffer || c->ibo != h->ibo.buffer || c->vboOffset != h->vbo.offset ||
	   c->iboOffset != h->ibo.offset || c->numMeshes != (int32)header->numMeshes)
		return 0;
	for(int32 i = 0; i < c->numMeshes; i++){
		const DrawMesh *m = &item->meshes[i];
		BatchCacheMesh *cm = &c->meshes[i];
		if(m->texture != cm->texture || memcmp(&m->color, &cm->color, sizeof(RGBA)) != 0 ||
		   memcmp(&m->surfaceProps, &cm->surfProps, sizeof(SurfaceProperties)) != 0)
			return 0;
		if(!batchIndirect() && m->texture && m->texture->raster != cm->raster)
			return 0;
	}
	return 1;
}

static void
batchReserve(uint32 n)
{
	BatchPass *bp = dc->batch;
	if(bp->numPending + n <= bp->maxPending)
		return;
	while(bp->numPending + n > bp->maxPending)
		bp->maxPending = bp->maxPending ? bp->maxPending*2 : 1024;
	bp->cmds = (BatchCmd*)realloc(bp->cmds, bp->maxPending*sizeof(BatchCmd));
	if(!batchIndirect()){
		bp->draws = (BatchDraw*)realloc(bp->draws, bp->maxPending*sizeof(BatchDraw));
		bp->order = (uint64*)realloc(bp->order, bp->maxPending*sizeof(uint64));
	}
}

static bool
sameLights(const BatchLights *a, const BatchLights *b, int32 n)
{
	return memcmp(&a->ambLight, &b->ambLight, sizeof(RGBAf)) == 0 &&
		memcmp(a->lightParams, b->lightParams, n*sizeof(V4d)) == 0 &&
		memcmp(a->lightPosition, b->lightPosition, n*sizeof(V4d)) == 0 &&
		memcmp(a->lightDirection, b->lightDirection, n*sizeof(V4d)) == 0 &&
		memcmp(a->lightColor, b->lightColor, n*sizeof(RGBAf)) == 0;
}

// the pass's set of them, the fewer there are the fewer buckets
static int32
findLightSet(const BatchLights *l, int32 n)
{
	BatchPass *bp = dc->batch;
	for(int32 i = bp->numLightSets-1; i >= 0; i--)
		if(bp->lightSets[i].num == n && sameLights(&bp->lightSets[i].lights, l, n))
			return i;
	if(bp->numLightSets >= bp->maxLightSets){
		bp->maxLightSets = bp->maxLightSets ? bp->maxLightSets*2 : 64;
		bp->lightSets = (BatchLightSet*)realloc(bp->lightSets, bp->maxLightSets*sizeof(BatchLightSet));
	}
	BatchLightSet *s = &bp->lightSets[bp->numLightSets];
	s->lights = *l;
	s->num = n;
	return bp->numLightSets++;
}

// whether b is a but for its strength, k then
static bool32
scaledColor(const RGBAf *a, const RGBAf *b, float32 *k)
{
	const float32 *x = &a->red, *y = &b->red;
	int32 m = x[0] > x[1] ? 0 : 1;
	if(x[2] > x[m])
		m = 2;
	float32 s = *k >= 0.0f ? *k : x[m] > 0.0f ? y[m]/x[m] : 1.0f;
	for(int32 i = 0; i < 3; i++)
		if(fabsf(x[i]*s - y[i]) > 1.0f/2048.0f)
			return 0;
	*k = s;
	return 1;
}

// the pass's set of the same lights but brighter or dimmer, which the record's surface properties make up for. as
// objects are lit by where they stand, findLightSet has one for each of them
static int32
findScaledLightSet(const BatchLights *l, int32 n, float32 *ambient, float32 *diffuse)
{
	BatchPass *bp = dc->batch;
	for(int32 i = 0; i < bp->numLightSets; i++){
		const BatchLightSet *s = &bp->lightSets[i];
		*ambient = *diffuse = -1.0f;
		if(s->num != n || !scaledColor(&s->lights.ambLight, &l->ambLight, ambient) ||
		   memcmp(s->lights.lightParams, l->lightParams, n*sizeof(V4d)) != 0 ||
		   memcmp(s->lights.lightPosition, l->lightPosition, n*sizeof(V4d)) != 0 ||
		   memcmp(s->lights.lightDirection, l->lightDirection, n*sizeof(V4d)) != 0)
			continue;
		int32 j = 0;
		while(j < n && scaledColor(&s->lights.lightColor[j], &l->lightColor[j], diffuse))
			j++;
		if(j < n || *ambient > 4.0f || *diffuse > 4.0f)
			continue;
		if(n == 0)
			*diffuse = 1.0f;
		return i;
	}
	*ambient = *diffuse = 1.0f;
	return findLightSet(l, n);
}

// the last setLights' as a set, -1 when the frame's are used up
static int32
batchCurLights(void)
{
	// optimisation: mostly the same lights as the last atomic's. only the ones setLights used
	BatchPass *bp = dc->batch;
	const BatchLights *cur = (const BatchLights*)&dc->uniformObject;
	int32 n = dc->numLights;
	if(n != bp->lastNumLights || !sameLights(cur, &bp->lastLights, n)){
		if(!batchIndirect()){
			bp->lastLights = *cur;
			bp->lastNumLights = n;
			return bp->lastLightSet = findLightSet(cur, n);
		}
		uint32 set = batchNumLights.fetch_add(1);
		if(set >= BATCH_LIGHT_SETS)
			return -1;
		bp->lastLights = *cur;
		bp->lastNumLights = n;
		bp->lastLightSet = vkGlobals.frame*BATCH_LIGHT_SETS + set;
		memcpy(batchData + batchLightsOffset + (VkDeviceSize)bp->lastLightSet*sizeof(BatchLights), cur, sizeof(BatchLights));
	}
	return bp->lastLightSet;
}

struct MergeStatics;
static const MergeStatics *getStatics(BatchPass *bp, const DrawItem *item, InstanceDataHeader *header, const BatchCache *c);
static bool32 mergeStatic(BatchPass *bp, const MergeStatics *s, int32 i, const DrawItem *item, const BatchCacheMesh *cm, int32 lights);

bool32
batchAtomic(const DrawItem *item, InstanceDataHeader *header, BatchMeshCB cb, uint32 gen, bool32 *skipped)
{
	BatchPass *bp = dc->batch;
	if(bp == nil || bp->shader < 0)
		return 0;
	BatchCache *c = getVkHeader(header)->batch;
	if(!cacheValid(c, item, header, gen)){
		c = buildCache(&getVkHeader(header)->batch, item, header, cb, gen);
		if(c == nil)
			return 0;
	}
	if(c->none)
		return 0;
	*skipped = c->skipped;
	if(c->numDraws == 0)
		return 1;
	int32 lights = batchCurLights();
	if(lights < 0)
		return 0;
	// each mesh has its textures' without bindless
	int32 bucket = -1;
	if(batchIndirect()){
		bucket = findBucket(header, nil, nil, 0);
		if(bucket < 0)
			return 0;
	}else if(dc->batch->numBuckets + c->numDraws > BATCH_BUCKETS)
		return 0;
	uint32 first = batchNumDraws.fetch_add(c->numDraws);
	if(first + c->numDraws > BATCH_DRAWS)
		return 0;
	batchReserve(c->numDraws);

	// the rasters aren't marked used: they're destroyed after the frames in flight anyway, and a static texture's
	// upload mid frame is all that would go out before its draws
	RawMatrix world;
	convMatrix(&world, (Matrix*)&item->world);
	const MergeStatics *statics = getStatics(bp, item, header, c);
	for(int32 i = 0; i < c->numMeshes; i++){
		BatchCacheMesh *cm = &c->meshes[i];
		if(cm->kind != BATCH_MESH_DRAW)
			continue;
		if(statics && mergeStatic(bp, statics, i, item, cm, lights))
			continue;
		uint32 index = vkGlobals.frame*BATCH_DRAWS + first++;
		BatchDraw *d = batchIndirect() ? (BatchDraw*)(batchData + (VkDeviceSize)index*sizeof(BatchDraw)) :
			&bp->draws[bp->numPending];
		d->world = world;
		d->matColor = cm->matColor;
		memcpy(d->surfProps, cm->recSurfProps, sizeof(d->surfProps));
		d->lights = lights | cm->flags;
		d->texture = cm->slot;
		d->samplers = cm->samplers;
		d->envTexture = cm->envSlot;
		memcpy(d->envFactor, cm->envFactor, sizeof(d->envFactor));
		BatchCmd *bc = &bp->cmds[bp->numPending++];
		bc->cmd.indexCount = cm->numIndex;
		bc->cmd.instanceCount = 1;
		bc->cmd.firstIndex = cm->firstIndex;
		bc->cmd.vertexOffset = cm->vertexOffset;
		bc->cmd.firstInstance = index;
		if(!batchIndirect())
			bucket = findBucket(header, cm->drawTexture, cm->envTexture, lights);
		bc->bucket = bucket;
		bp->buckets[bucket].numDraws++;
	}
	dc->curFrameStats.numBatched += c->numDraws;
	return 1;
}

static bool32 mergeMesh(BatchPass *bp, const DrawItem *item, InstanceDataHeader *header, InstanceData *inst, const BatchMesh *mesh, int32 lights, bool32 blended);

bool32
batchMesh(const DrawItem *item, InstanceDataHeader *header, InstanceData *inst, const BatchMesh *mesh, BatchRecord *record)
{
	BatchPass *bp = dc->batch;
	InstanceDataHeaderVk *h = getVkHeader(header);
	// the layout is built by the first unbatched draw
	if(bp == nil || bp->shader < 0 || h->layout.hash == 0)
		return 0;
	uint32 slot, envSlot, sampler, envSampler;
	if(!batchTexture(mesh->texture, &slot, &sampler) || !batchTexture(mesh->envTexture, &envSlot, &envSampler))
		return 0;
	int32 lights = batchCurLights();
	if(record){
		record->header = header;
		record->inst = inst;
		record->index = 0;
		record->texture = mesh->texture;
		record->envTexture = mesh->envTexture;
		record->pass = bp;
		record->lights = lights;
		record->merged = -1;
	}
	if(bp->group && !mesh->noMerge && (!record || bp->mergeBlendedShader >= 0) &&
	   mergeMesh(bp, item, header, inst, mesh, lights, record != nil)){
		if(record)
			record->merged = bp->blended.size()-1;
		return 1;
	}
	int32 bucket = record ? 0 : findBucket(header, mesh->texture, mesh->envTexture, lights);
	if(lights < 0 || bucket < 0)
		return 0;
	uint32 index = batchNumDraws.fetch_add(1);
	if(index >= BATCH_DRAWS)
		return 0;
	// without bindless the records' places are given at the flush, a blended one's now. there are no more of them
	if(!batchIndirect() && record)
		index = batchNumCmds.fetch_add(1);
	index += vkGlobals.frame*BATCH_DRAWS;
	if(!record)
		batchReserve(1);

	BatchDraw *d = batchIndirect() || record ? (BatchDraw*)(batchData + (VkDeviceSize)index*sizeof(BatchDraw)) :
		&bp->draws[bp->numPending];
	RawMatrix world;
	convMatrix(&world, (Matrix*)&item->world);
	world.rightw = mesh->envXform[0];
	world.upw = mesh->envXform[1];
	world.atw = mesh->envXform[2];
	world.posw = mesh->envXform[3];
	d->world = world;
	RGBAf color;
	convColor(&color, &mesh->color);
	d->matColor = color;
	SurfaceProperties surfProps = drawMesh(item, header, inst)->surfaceProps;
	d->surfProps[0] = surfProps.ambient;
	d->surfProps[1] = mesh->specular;
	d->surfProps[2] = surfProps.diffuse;
	d->surfProps[3] = mesh->specularPower;
	d->lights = lights | mesh->flags<<24;
	d->texture = slot;
	d->samplers = sampler | envSampler<<16;
	d->envTexture = envSlot;
	memcpy(d->envFactor, mesh->envFactor, sizeof(d->envFactor));
	dc->curFrameStats.numBatched++;
	if(record){
		record->index = index;
		return 1;
	}

	uint32 stride = h->layout.bindings[0].stride;
	BatchCmd *bc = &bp->cmds[bp->numPending++];
	bc->cmd.indexCount = inst->numIndex;
	bc->cmd.instanceCount = 1;
	bc->cmd.firstIndex = h->ibo.offset/2 + inst->offset/2;
	bc->cmd.vertexOffset = stride ? h->vbo.offset/stride : 0;
	bc->cmd.firstInstance = index;
	bc->bucket = bucket;
	bp->buckets[bucket].numDraws++;
	return 1;
}

static uint32 packHalves(float32 x, float32 y);

void
batchDefaults(void)
{
	if(dc->batch && dc->batch->shader >= 0)
		dc->batch->numDefaults = 0;
}

// optimisation: what peds carry and wear, mostly
bool32
batchDefault(const DrawItem *item, InstanceDataHeader *header)
{
	enum { GROUP = 0x80000000, GROUP_MESHES = 100 };
	BatchPass *bp = dc->batch;
	if(bp == nil || bp->shader < 0 || bp->numDefaults < 0 || !rw::GetRenderState(ZWRITEENABLE) || !rw::GetRenderState(ZTESTENABLE))
		return 0;
	int32 n = header->numMeshes;
	for(int32 i = 0; i < n; i++){
		const DrawMesh *mesh = &item->meshes[i];
		if(header->inst[i].vertexAlpha || mesh->color.alpha != 0xFF ||
		   mesh->texture && mesh->texture->raster && rasterHasAlpha(mesh->texture->raster))
			return 0;
	}
	// a flush ends the group
	if(bp->group == nil || bp->numDefaults/GROUP_MESHES != (bp->numDefaults+n)/GROUP_MESHES)
		batchGroup(GROUP + (bp->numDefaults+n)/GROUP_MESHES);
	bp->numDefaults += n;
	size_t firstMerged = bp->merged.size();
	for(int32 i = 0; i < n; i++){
		static const RGBA white = { 255, 255, 255, 255 };
		BatchMesh bm = {};
		bm.color = item->flags & Geometry::MODULATE ? item->meshes[i].color : white;
		bm.texture = item->meshes[i].texture;
		bm.noEnvTexture = 1;
		// the plain shader takes the world matrix as it is
		bm.envXform[3] = 1.0f;
		// drawn again as usual the ones before are the same
		if(!batchMesh(item, header, &header->inst[i], &bm))
			return 0;
	}
	if(bp->merged.size() < firstMerged + n)
		return 1;
	// all of them merged, as the same light where it's only its strength that isn't
	float32 ambient, diffuse;
	int32 lights = findScaledLightSet((const BatchLights*)&dc->uniformObject, dc->numLights, &ambient, &diffuse);
	for(int32 i = 0; i < n; i++){
		MergeDraw *d = &bp->merged[firstMerged + i];
		const SurfaceProperties &surfProps = item->meshes[i].surfaceProps;
		d->lights = lights;
		d->record.surfProps[0] = packHalves(surfProps.ambient*ambient, 0.0f);
		d->record.surfProps[1] = packHalves(surfProps.diffuse*diffuse, 0.0f);
	}
	return 1;
}

// what the batched draws' records are read from
void
bindBatchSet(void)
{
	if(!batchIndirect()){
		if(!dc->boundInstances){
			dc->boundInstances = 1;
			VkDeviceSize offset = 0;
			streamBindVertexBuffers(INSTANCE_BINDING, 1, &batchBuf, &offset);
		}
		return;
	}
	VkDescriptorSet set = rtTextureSet();
	if(dc->boundBatchSet != set){
		dc->boundBatchSet = set;
		streamBindSets(pipelineLayout, SET_RT_TEXTURES, 1, &set, 0, nil);
	}
}

static void
drawIndirectCB(VkCommandBuffer cmd, const void *data)
{
	const BatchIndirect *d = (const BatchIndirect*)data;
	vkCmdDrawIndexedIndirect(cmd, d->buffer, d->offset, d->count, sizeof(VkDrawIndexedIndirectCommand));
}

// the frame's indirect draws from first on, the state is set
static void
batchDrawIndirect(uint32 first, uint32 count)
{
	BatchIndirect ind;
	ind.buffer = batchBuf;
	ind.offset = batchCmdsOffset + ((VkDeviceSize)vkGlobals.frame*BATCH_DRAWS + first)*sizeof(VkDrawIndexedIndirectCommand);
	ind.count = count;
	streamCall(drawIndirectCB, &ind, sizeof(ind));
	dc->curFrameStats.numDraws += count - 1;
}

static const BatchRecord*
runRecord(uint32 i)
{
	return (const BatchRecord*)((const uint8*)dc->batchRecords + i*dc->batchRecordStride);
}

static void
recordCmd(const BatchRecord *r, VkDrawIndexedIndirectCommand *c)
{
	InstanceDataHeaderVk *h = getVkHeader(r->header);
	uint32 stride = h->layout.bindings[0].stride;
	c->indexCount = r->inst->numIndex;
	c->instanceCount = 1;
	c->firstIndex = h->ibo.offset/2 + r->inst->offset/2;
	c->vertexOffset = stride ? h->vbo.offset/stride : 0;
	c->firstInstance = r->index;
}

// drawInst's of batchDrawRecords, the state is set
void
batchDrawRun(void)
{
	if(dc->mergeSet){
		bindTextureSet(dc->mergeSet, mergePipelineLayout);
		streamDrawIndexed(dc->mergeNum, dc->mergeFirst, 0);
		return;
	}
	bindBatchSet();
	if(batchIndirect() && dc->batchRun > 1){
		batchDrawIndirect(dc->batchRunFirst, dc->batchRun);
		return;
	}
	for(uint32 i = 0; i < dc->batchRun; i++){
		VkDrawIndexedIndirectCommand c;
		recordCmd(runRecord(i), &c);
		streamDrawIndexed(c.indexCount, c.firstIndex, c.vertexOffset, c.firstInstance);
	}
	dc->curFrameStats.numDraws += dc->batchRun - 1;
}

static void
setPassLights(const BatchPass *bp, int32 lights)
{
	const BatchLightSet *s = &bp->lightSets[lights];
	BatchLights *cur = (BatchLights*)&dc->uniformObject;
	if(s->num != dc->numLights || !sameLights(cur, &s->lights, s->num)){
		*cur = s->lights;
		dc->numLights = s->num;
		dc->objectDirty = 1;
	}
}

// without bindless what the records don't have: the textures, and of the object's uniforms the lights
static void
setBatchBucket(Texture *texture, Texture *envTexture, const BatchPass *bp, int32 lights)
{
	if(batchIndirect()){
		setRasterStage(0, nil);
		return;
	}
	setTexture(0, texture);
	setTexture(1, envTexture);
	setPassLights(bp, lights);
}

static int32 drawMergedRecords(const BatchRecord *records, int32 n);

int32
batchDrawRecords(Shader *shader, const BatchRecord *records, int32 stride, int32 n)
{
	// optimisation: the state is set once for the ones one after another with the same vertex input and textures, and
	// with bindless they're one indirect draw
	dc->batchRecords = records;
	dc->batchRecordStride = stride;
	if(records->merged >= 0)
		return drawMergedRecords(records, n);
	InstanceDataHeader *header = records->header;
	InstanceDataHeaderVk *h = getVkHeader(header);
	int32 run = 1;
	for(; run < n; run++){
		const BatchRecord *r = runRecord(run);
		if(r->merged >= 0)
			break;
		InstanceDataHeaderVk *rh = getVkHeader(r->header);
		if(rh->vbo.buffer != h->vbo.buffer || rh->ibo.buffer != h->ibo.buffer || rh->layout.hash != h->layout.hash ||
		   r->header->primType != header->primType)
			break;
		if(!batchIndirect() && (r->texture != records->texture || r->envTexture != records->envTexture ||
		   r->pass != records->pass || r->lights != records->lights))
			break;
	}
	dc->batchRun = run;
	if(batchIndirect() && run > 1){
		// each record is a command once, there's room
		dc->batchRunFirst = batchNumCmds.fetch_add(run);
		VkDrawIndexedIndirectCommand *cmds = (VkDrawIndexedIndirectCommand*)(batchData + batchCmdsOffset) +
			(VkDeviceSize)vkGlobals.frame*BATCH_DRAWS + dc->batchRunFirst;
		for(int32 i = 0; i < run; i++)
			recordCmd(runRecord(i), &cmds[i]);
	}

	dc->batchInstances = !batchIndirect();
	setupVertexInput(header);
	setBatchBucket(records->texture, records->envTexture, records->pass, records->lights);
	setVertexAlpha(1);
	int32 cur = dc->curShader;
	setCurrentShader(shader->id);
	drawInst(header, records->inst);
	dc->batchRun = 0;
	dc->batchInstances = 0;
	setCurrentShader(cur);
	if(!batchIndirect())
		setRasterStage(1, nil);
	return run;
}

// without bindless
static void
flushBuckets(BatchPass *bp)
{
	// fewer changes of the pipeline, the buffers and the lights
	int32 buckets[BATCH_BUCKETS];
	uint32 rank[BATCH_BUCKETS];
	for(int32 i = 0; i < bp->numBuckets; i++)
		buckets[i] = i;
	std::sort(buckets, buckets + bp->numBuckets, [bp](int32 i, int32 j){
		const BatchBucket *a = &bp->buckets[i], *b = &bp->buckets[j];
		if(a->cullMode != b->cullMode) return a->cullMode < b->cullMode;
		if(a->primType != b->primType) return a->primType < b->primType;
		if(a->layoutHash != b->layoutHash) return a->layoutHash < b->layoutHash;
		if(a->vbo != b->vbo) return a->vbo < b->vbo;
		if(a->lights != b->lights) return a->lights < b->lights;
		return i < j;
	});
	for(int32 i = 0; i < bp->numBuckets; i++)
		rank[buckets[i]] = i;
	// by bucket, the same meshes one after another
	static_assert(BATCH_BUCKETS <= 1<<12 && BATCH_DRAWS <= 1<<16, "the order's bits");
	for(uint32 i = 0; i < bp->numPending; i++)
		bp->order[i] = (uint64)rank[bp->cmds[i].bucket]<<48 | (uint64)bp->cmds[i].cmd.firstIndex<<16 | i;
	std::sort(bp->order, bp->order + bp->numPending);

	uint32 first = vkGlobals.frame*BATCH_DRAWS + batchNumCmds.fetch_add(bp->numPending);
	BatchDraw *draws = (BatchDraw*)batchData + first;
	dc->batchInstances = 1;
	uint32 numDraws = 0;
	for(uint32 i = 0; i < bp->numPending;){
		BatchBucket *b = &bp->buckets[buckets[bp->order[i]>>48]];
		dc->curDynState.cullMode = b->cullMode;
		setBatchBucket(b->texture, b->envTexture, bp, b->lights);
		setupVertexInput(b->header);
		bindPipeline(bp->shader);
		flushUniforms();
		// a new recording binds the buffers again
		setupVertexInput(b->header);
		bindBatchSet();
		for(uint32 end = i + b->numDraws; i < end;){
			const VkDrawIndexedIndirectCommand *c = &bp->cmds[bp->order[i] & 0xFFFF].cmd;
			uint32 n = 0;
			for(; i + n < end; n++){
				uint32 k = bp->order[i + n] & 0xFFFF;
				const VkDrawIndexedIndirectCommand *d = &bp->cmds[k].cmd;
				if(d->firstIndex != c->firstIndex || d->indexCount != c->indexCount || d->vertexOffset != c->vertexOffset)
					break;
				draws[i + n] = bp->draws[k];
			}
			streamDrawIndexed(c->indexCount, c->firstIndex, c->vertexOffset, first + i, n);
			i += n;
			numDraws++;
		}
		// bindPipeline counted one
		numDraws--;
	}
	dc->curFrameStats.numDraws += numDraws;
	dc->batchInstances = 0;
	setRasterStage(1, nil);
}

/*
 * merged meshes: without bindless a group's (batchGroup) opaque meshes are one draw, draws are what took longest on
 * adreno 6xx. so are its blended ones one after another with the same state. a draw has a set of up to
 * NUM_MERGE_TEXTURES textures, a mesh's record which of them it samples, and the shader branches on that.
 * batchAtomic's are merged by where they stand, see getStatics. a model's vertex buffer has the meshes drawn with its
 * key so far, each vertex with its mesh's slot, where its record is in the group's table, a uniform block in place of the bones. a mesh drawn
 * more than once in a group (the wheels) is there as often. the indices of what's drawn are copied for every draw
 */

struct MergeVertex
{
	V3d pos, normal;
	uint8 color[4];
	float32 tex[2][2];
	uint8 slot[4];
};
enum {
	// as much of a uniform block as any device has
	MERGE_TABLE = mergeTableSize,
	MERGE_SLOTS = MERGE_TABLE/sizeof(MergeRecord),
	MERGE_VERTICES = 65536,
	MERGE_INDICES = mergeIndexSize/2,	// a frame's
	MERGE_KEEP = 600,	// frames without a draw until it's freed
	// the static pages'
	STATIC_VERTICES = 16384,
	STATIC_ADDED = 8192,	// a frame's, the others wait unmerged
	STATIC_CELL = 256	// units
};
static_assert(MERGE_SLOTS <= 256, "the slots are bytes");
struct MergeMesh
{
	uint32 firstIndex, numIndices;
	uint32 firstVertex, numVertices;
	uint32 colorVersion;
	uint32 used;	// a group's: the frame
};
struct MergeModel
{
	VkBuffer buf;
	VmaAllocation alloc;
	MergeVertex *data;
	uint32 numVertices, maxVertices;	// the buffer's
	std::vector<MergeVertex> added;	// not in it yet
	std::vector<uint16> indices;
	std::vector<MergeMesh> meshes;	// by slot
	std::unordered_map<uint64, uint8> slots;	// by the vertex buffer, mesh and which one in the group
	uint32 made, used;	// frames
	bool32 full;
	// a static page's colours are apart, the day and night ones change often: a copy for each frame in flight
	uint32 id;	// 0 it isn't one
	std::vector<uint32> colors;
	std::vector<uint16> sources;	// the vertices' in their headers
	uint32 colorVersion, colorVersions[VK_MAX_FRAMES];
	VkBuffer colorBuf;
	VmaAllocation colorAlloc;
	uint8 *colorData;
};
// a header's meshes in a page
struct MergeStatics
{
	uint32 page;
	uint32 shapeSerial, colorSerial;
	uint32 drawn;	// BatchPass::staticSerial
	int32 numMeshes;
	int16 slots[1];	// -1 none
};
// a draw's
struct MergeTextures
{
	Texture *tex[NUM_MERGE_TEXTURES];
	int32 num;
};
struct MergeBucket
{
	VkCullModeFlags cullMode;
	int32 lights;
	MergeTextures textures;
	uint32 numIndices;
	uint32 first;
};

static std::unordered_map<uint32, MergeModel*> mergeModels;
static std::unordered_map<uint32, MergeModel*> staticPages;	// by id
static std::unordered_map<uint32, uint32> staticCells;	// the cell's page with room
static uint32 lastStaticPage, staticAdded;
static std::atomic<uint32> lastStaticSerial;
// of these, two parts may have the same model
static std::mutex mergeLock;
static uint32 mergeFrame;
static std::atomic<uint32> mergeReserved, mergeNumIndices;
static VertexLayout mergeLayout, staticLayout;

// a frame's sets, made again each time: a raster's view may be another then
struct MergeSet
{
	uint64 hash;
	VkImageView views[NUM_MERGE_TEXTURES];
	VkSampler samplers[NUM_MERGE_TEXTURES];
	VkDescriptorSet set;
};
struct MergeSets
{
	std::vector<VkDescriptorPool> pools;
	std::vector<MergeSet> sets;
};
static MergeSets mergeSets[VK_MAX_FRAMES];
static std::mutex mergeSetLock;
enum { MERGE_SETS_PER_POOL = 128 };

static void
clearMerged(BatchPass *bp)
{
	bp->merged.clear();
	bp->groups.clear();
	bp->group = nil;
	bp->statics.clear();
	bp->staticSerial = ++lastStaticSerial;
}

static uint32
floatToHalf(float32 f)
{
	uint32 u;
	memcpy(&u, &f, 4);
	uint32 sign = u>>16 & 0x8000;
	u &= 0x7FFFFFFF;
	if(u < 0x38800000) return sign;	// less than the least normal one
	if(u >= 0x477FF000) return sign | 0x7BFF;
	return sign | ((u - 0x38000000 + 0x1000) >> 13);
}

static uint32
packHalves(float32 x, float32 y)
{
	return floatToHalf(x) | floatToHalf(y)<<16;
}

struct MergeOldBuffer
{
	VkBuffer buf;
	VmaAllocation alloc;
};

static void
freeMergeBufferCB(void *arg)
{
	MergeOldBuffer *b = (MergeOldBuffer*)arg;
	vmaDestroyBuffer(vkGlobals.allocator, b->buf, b->alloc);
	delete b;
}

// a quarter of it wasn't drawn in the last frame, to either limit
static bool32
isMergeStale(const MergeModel *m)
{
	uint32 numMeshes = 0, numVertices = 0;
	for(const MergeMesh &mesh : m->meshes)
		if(mergeFrame - mesh.used <= 1){
			numMeshes++;
			numVertices += mesh.numVertices;
		}
	return numMeshes*4 <= m->meshes.size()*3 && numVertices*4 <= (m->numVertices + m->added.size())*3;
}

static void
retireMergeBuffer(MergeModel *m)
{
	if(m->buf)
		deferDestroy(freeMergeBufferCB, new MergeOldBuffer{ m->buf, m->alloc });
	m->buf = VK_NULL_HANDLE;
	if(m->colorBuf)
		deferDestroy(freeMergeBufferCB, new MergeOldBuffer{ m->colorBuf, m->colorAlloc });
	m->colorBuf = VK_NULL_HANDLE;
}

// before the frame's parts
static void
beginMergeFrame(void)
{
	mergeReserved = 0;
	mergeNumIndices = 0;
	mergeFrame++;
	MergeSets *s = &mergeSets[vkGlobals.frame];
	for(VkDescriptorPool pool : s->pools)
		vkResetDescriptorPool(vkGlobals.device, pool, 0);
	s->sets.clear();
	bool32 remade = 0;
	for(auto it = mergeModels.begin(); it != mergeModels.end();){
		MergeModel *m = it->second;
		// a full one is made again of what's drawn now, one a frame: the fading buildings' fill up as the camera moves
		bool32 remake = m->full && (mergeFrame - m->made > MERGE_KEEP || !remade && isMergeStale(m));
		if(remake || mergeFrame - m->used > MERGE_KEEP){
			remade |= remake;
			retireMergeBuffer(m);
			delete m;
			it = mergeModels.erase(it);
		}else
			++it;
	}
	staticAdded = 0;
	for(auto it = staticPages.begin(); it != staticPages.end();){
		MergeModel *m = it->second;
		if(mergeFrame - m->used > MERGE_KEEP){
			retireMergeBuffer(m);
			delete m;
			it = staticPages.erase(it);
		}else
			++it;
	}
}

static void
closeMerge(void)
{
	for(auto &it : mergeModels){
		if(it.second->buf)
			vmaDestroyBuffer(vkGlobals.allocator, it.second->buf, it.second->alloc);
		delete it.second;
	}
	mergeModels.clear();
	for(auto &it : staticPages){
		MergeModel *m = it.second;
		if(m->buf)
			vmaDestroyBuffer(vkGlobals.allocator, m->buf, m->alloc);
		if(m->colorBuf)
			vmaDestroyBuffer(vkGlobals.allocator, m->colorBuf, m->colorAlloc);
		delete m;
	}
	staticPages.clear();
	staticCells.clear();
	for(MergeSets &s : mergeSets){
		for(VkDescriptorPool pool : s.pools)
			vkDestroyDescriptorPool(vkGlobals.device, pool, nil);
		s.pools.clear();
		s.sets.clear();
	}
}

// before the draw's state: it may restart the rendering. null if there's no room for it
static VkDescriptorSet
getMergeSet(const MergeTextures *t)
{
	MergeSet key;
	for(int32 i = 0; i < NUM_MERGE_TEXTURES; i++){
		Texture *tex = i < t->num ? t->tex[i] : nil;
		Raster *r = tex ? tex->raster : nil;
		if(r && makeReadable(r, i)){
			VkRaster *natras = GETVKRASTEREXT(r);
			key.views[i] = natras->view;
			key.samplers[i] = getSampler(tex->getFilter(), tex->getAddressU(), tex->getAddressV(),
				tex->getMaxAnisotropy(), natras->numMips > 1, getSceneMipBias());
		}else{
			key.views[i] = whiteView;
			key.samplers[i] = getSampler(Texture::NEAREST, Texture::WRAP, Texture::WRAP, 1, 0);
		}
	}
	key.hash = fnv1a(key.samplers, sizeof(key.samplers), fnv1a(key.views, sizeof(key.views)));

	std::lock_guard<std::mutex> l(mergeSetLock);
	MergeSets *s = &mergeSets[vkGlobals.frame];
	for(const MergeSet &e : s->sets)
		if(e.hash == key.hash && memcmp(e.views, key.views, sizeof(key.views)) == 0 &&
		   memcmp(e.samplers, key.samplers, sizeof(key.samplers)) == 0)
			return e.set;
	size_t pool = s->sets.size()/MERGE_SETS_PER_POOL;
	if(pool >= s->pools.size()){
		VkDescriptorPoolSize size = { VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, MERGE_SETS_PER_POOL*NUM_MERGE_TEXTURES };
		VkDescriptorPoolCreateInfo pinfo = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
		pinfo.maxSets = MERGE_SETS_PER_POOL;
		pinfo.poolSizeCount = 1;
		pinfo.pPoolSizes = &size;
		VkDescriptorPool p;
		if(vkCreateDescriptorPool(vkGlobals.device, &pinfo, nil, &p) != VK_SUCCESS)
			return VK_NULL_HANDLE;
		s->pools.push_back(p);
	}
	VkDescriptorSetAllocateInfo info = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
	info.descriptorPool = s->pools[pool];
	info.descriptorSetCount = 1;
	info.pSetLayouts = &mergeSetLayout;
	if(vkAllocateDescriptorSets(vkGlobals.device, &info, &key.set) != VK_SUCCESS)
		return VK_NULL_HANDLE;
	VkDescriptorImageInfo images[NUM_MERGE_TEXTURES];
	for(int32 i = 0; i < NUM_MERGE_TEXTURES; i++)
		images[i] = { key.samplers[i], key.views[i], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
	VkWriteDescriptorSet write = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
	write.dstSet = key.set;
	write.descriptorCount = NUM_MERGE_TEXTURES;
	write.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
	write.pImageInfo = images;
	vkUpdateDescriptorSets(vkGlobals.device, 1, &write, 0, nil);
	s->sets.push_back(key);
	return key.set;
}

// the mesh's textures as some of the draw's and their places in the record, false if they don't fit
static bool32
addMergeTextures(MergeTextures *t, MergeDraw *d)
{
	Texture *tex[2] = { d->texture, d->envTexture };
	bool32 none[2] = { d->noTexture, d->noEnvTexture };
	int32 num = t->num;
	uint32 flags = d->record.flags & 0xFF;
	for(int32 i = 0; i < 2; i++){
		if(none[i])
			continue;
		int32 j = 0;
		while(j < num && t->tex[j] != tex[i])
			j++;
		if(j == NUM_MERGE_TEXTURES)
			return 0;
		if(j == num)
			t->tex[num++] = tex[i];
		flags |= j << (8 + i*4);
	}
	t->num = num;
	d->record.flags = flags;
	return 1;
}

// the merged draws' textures aren't the other ones', which are bound again
static void
endMergedDraws(void)
{
	dc->textureSetDirty = 1;
	dc->rtSetsDirty = 1;
	dc->boundBatchSet = VK_NULL_HANDLE;
}

static void
buildMergeLayout(void)
{
	static const struct { uint32 location; VkFormat format; uint32 offset; } attribs[] = {
		{ ATTRIB_POS, VK_FORMAT_R32G32B32_SFLOAT, offsetof(MergeVertex, pos) },
		{ ATTRIB_NORMAL, VK_FORMAT_R32G32B32_SFLOAT, offsetof(MergeVertex, normal) },
		{ ATTRIB_COLOR, VK_FORMAT_R8G8B8A8_UNORM, offsetof(MergeVertex, color) },
		{ ATTRIB_INDICES, VK_FORMAT_R8G8B8A8_UINT, offsetof(MergeVertex, slot) },
		{ ATTRIB_TEXCOORDS0, VK_FORMAT_R32G32_SFLOAT, offsetof(MergeVertex, tex[0]) },
		{ ATTRIB_TEXCOORDS1, VK_FORMAT_R32G32_SFLOAT, offsetof(MergeVertex, tex[1]) },
	};
	VertexLayout *l = &mergeLayout;
	memset(l, 0, sizeof(*l));
	l->bindings[0].stride = sizeof(MergeVertex);
	l->bindings[0].inputRate = VK_VERTEX_INPUT_RATE_VERTEX;
	l->numBindings = 1;
	for(uint32 i = 0; i < nelem(attribs); i++){
		l->attribs[i].location = attribs[i].location;
		l->attribs[i].format = attribs[i].format;
		l->attribs[i].offset = attribs[i].offset;
	}
	l->numAttribs = nelem(attribs);
	hashVertexLayout(l);

	staticLayout = *l;
	l = &staticLayout;
	l->bindings[1].binding = 1;
	l->bindings[1].stride = 4;
	l->bindings[1].inputRate = VK_VERTEX_INPUT_RATE_VERTEX;
	l->numBindings = 2;
	for(int32 i = 0; i < l->numAttribs; i++)
		if(l->attribs[i].location == ATTRIB_COLOR){
			l->attribs[i].binding = 1;
			l->attribs[i].offset = 0;
		}
	hashVertexLayout(l);
}

// the mesh's vertices and triangles as the slot's, false if there's no room or they're of another kind
static bool32
addMergeMesh(MergeModel *m, InstanceDataHeader *header, InstanceData *inst)
{
	if(header->vertexBuffer == nil || header->indexBuffer == nil || m->meshes.size() >= MERGE_SLOTS)
		return 0;
	const AttribDesc *pos = nil, *normal = nil, *color = nil, *tex[2] = {};
	for(int32 i = 0; i < header->numAttribs; i++){
		const AttribDesc *a = &header->attribDesc[i];
		uint32 format = VK_FORMAT_R32G32B32_SFLOAT;
		switch(a->index){
		case ATTRIB_POS: pos = a; break;
		case ATTRIB_NORMAL: normal = a; break;
		case ATTRIB_COLOR: color = a; format = VK_FORMAT_R8G8B8A8_UNORM; break;
		case ATTRIB_TEXCOORDS0: tex[0] = a; format = VK_FORMAT_R32G32_SFLOAT; break;
		case ATTRIB_TEXCOORDS1: tex[1] = a; format = VK_FORMAT_R32G32_SFLOAT; break;
		default: continue;
		}
		if(a->format != format)
			return 0;
	}
	bool32 strip = header->primType == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
	if(pos == nil || !strip && header->primType != VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST)
		return 0;

	static thread_local std::vector<int32> remap;
	remap.assign(header->totalNumVertex, -1);
	uint32 first = m->numVertices + m->added.size();
	uint32 n = first;
	const uint16 *idx = (const uint16*)((uint8*)header->indexBuffer + inst->offset);
	for(uint32 i = 0; i < inst->numIndex; i++)
		if(remap[idx[i]] < 0)
			remap[idx[i]] = n++;
	if(n > (m->id ? STATIC_VERTICES : MERGE_VERTICES))
		return 0;

	MergeMesh mesh;
	mesh.firstIndex = m->indices.size();
	if(strip){
		for(uint32 i = 0; i+2 < inst->numIndex; i++){
			uint16 a = idx[i], b = idx[i+1], c = idx[i+2];
			if(a == b || b == c || a == c)
				continue;
			if(i & 1)
				std::swap(a, b);
			m->indices.push_back(remap[a]);
			m->indices.push_back(remap[b]);
			m->indices.push_back(remap[c]);
		}
	}else
		for(uint32 i = 0; i < inst->numIndex/3*3; i++)
			m->indices.push_back(remap[idx[i]]);
	mesh.numIndices = m->indices.size() - mesh.firstIndex;
	mesh.firstVertex = first;
	mesh.numVertices = n - first;
	mesh.colorVersion = 0;
	if(m->id){
		m->colors.resize(n);
		m->sources.resize(n);
		mesh.colorVersion = ++m->colorVersion;
	}

	m->added.resize(n - m->numVertices);
	MergeVertex *dst = &m->added[0] - m->numVertices;
	for(uint32 i = 0; i < header->totalNumVertex; i++){
		if(remap[i] < 0)
			continue;
		MergeVertex *v = &dst[remap[i]];
		// what's missing as the unmerged draws read it
		memset(v, 0, sizeof(*v));
		v->color[3] = 255;
		v->slot[0] = m->meshes.size();
		const uint8 *src = header->vertexBuffer + i*pos->stride;
		memcpy(&v->pos, src + pos->offset, sizeof(V3d));
		if(normal) memcpy(&v->normal, src + normal->offset, sizeof(V3d));
		if(color) memcpy(v->color, src + color->offset, 4);
		for(int32 j = 0; j < 2; j++)
			if(tex[j]) memcpy(v->tex[j], src + tex[j]->offset, 8);
		if(m->id){
			memcpy(&m->colors[remap[i]], v->color, 4);
			m->sources[remap[i]] = i;
		}
	}
	m->meshes.push_back(mesh);
	return 1;
}

// this frame's copy of a page's colours
static bool32
updateStaticColors(MergeModel *m)
{
	if(m->colorBuf == VK_NULL_HANDLE){
		VkBufferCreateInfo info = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
		info.size = (VkDeviceSize)VK_MAX_FRAMES*STATIC_VERTICES*4;
		info.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
		VmaAllocationCreateInfo ainfo = {};
		ainfo.usage = VMA_MEMORY_USAGE_AUTO;
		ainfo.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
		VmaAllocationInfo allocInfo;
		if(vmaCreateBuffer(vkGlobals.allocator, &info, &ainfo, &m->colorBuf, &m->colorAlloc, &allocInfo) != VK_SUCCESS){
			m->colorBuf = VK_NULL_HANDLE;
			return 0;
		}
		m->colorData = (uint8*)allocInfo.pMappedData;
		memset(m->colorVersions, 0, sizeof(m->colorVersions));
	}
	uint32 *version = &m->colorVersions[vkGlobals.frame];
	if(*version == m->colorVersion)
		return 1;
	VkDeviceSize start = (VkDeviceSize)vkGlobals.frame*STATIC_VERTICES*4;
	for(const MergeMesh &mesh : m->meshes)
		if(mesh.colorVersion > *version)
			memcpy(m->colorData + start + mesh.firstVertex*4, &m->colors[mesh.firstVertex], mesh.numVertices*4);
	vmaFlushAllocation(vkGlobals.allocator, m->colorAlloc, start, STATIC_VERTICES*4);
	*version = m->colorVersion;
	return 1;
}

// what was added goes to the buffer, past what frames in flight read
static bool32
updateMergeBuffer(MergeModel *m)
{
	if(m->added.empty())
		return m->buf != VK_NULL_HANDLE;
	uint32 n = m->numVertices + m->added.size();
	if(n > m->maxVertices || m->buf == VK_NULL_HANDLE){
		VkBufferCreateInfo info = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
		uint32 max = m->id ? STATIC_VERTICES : n + n/4;
		info.size = (VkDeviceSize)max*sizeof(MergeVertex);
		info.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
		VmaAllocationCreateInfo ainfo = {};
		ainfo.usage = VMA_MEMORY_USAGE_AUTO;
		ainfo.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
		VkBuffer buf;
		VmaAllocation alloc;
		VmaAllocationInfo allocInfo;
		if(vmaCreateBuffer(vkGlobals.allocator, &info, &ainfo, &buf, &alloc, &allocInfo) != VK_SUCCESS)
			return 0;
		MergeVertex *data = (MergeVertex*)allocInfo.pMappedData;
		if(m->numVertices)
			memcpy(data, m->data, m->numVertices*sizeof(MergeVertex));
		retireMergeBuffer(m);
		m->buf = buf;
		m->alloc = alloc;
		m->data = data;
		m->maxVertices = max;
	}
	memcpy(m->data + m->numVertices, &m->added[0], m->added.size()*sizeof(MergeVertex));
	vmaFlushAllocation(vkGlobals.allocator, m->alloc, m->numVertices*sizeof(MergeVertex), m->added.size()*sizeof(MergeVertex));
	m->numVertices = n;
	std::vector<MergeVertex>().swap(m->added);
	return 1;
}

void
batchGroup(uint32 key)
{
	BatchPass *bp = dc->batch;
	if(batchIndirect() || bp == nil || bp->shader < 0 || bp->mergeShader < 0)
		return;
	std::lock_guard<std::mutex> l(mergeLock);
	MergeModel *&m = mergeModels[key];
	if(m == nil){
		m = new MergeModel();
		m->made = mergeFrame;
	}
	m->used = mergeFrame;
	if(mergeLayout.hash == 0)
		buildMergeLayout();
	bp->group = m;
	bp->groupStamp++;
	bp->groups.push_back(bp->merged.size());
}

// the mesh as one of the group's, false if it's drawn on its own
static bool32
mergeMesh(BatchPass *bp, const DrawItem *item, InstanceDataHeader *header, InstanceData *inst, const BatchMesh *mesh, int32 lights, bool32 blended)
{
	MergeModel *m = bp->group;
	uint32 numIndices = header->primType == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP ? inst->numIndex*3 : inst->numIndex;
	if(mergeReserved.fetch_add(numIndices) + numIndices > MERGE_INDICES)
		return 0;
	int32 slot = -1;
	{
		std::lock_guard<std::mutex> l(mergeLock);
		uint64 key = (uint64)getVkHeader(header)->rtSerial<<32 | (uint64)(inst - header->inst)<<8;
		for(; slot < 0; key++){
			auto it = m->slots.find(key);
			if(it == m->slots.end()){
				if(m->full)
					return 0;
				if(!addMergeMesh(m, header, inst)){
					m->full = 1;
					return 0;
				}
				slot = m->meshes.size()-1;
				m->slots[key] = slot;
			}else if(bp->slotStamps[it->second] != bp->groupStamp)
				slot = it->second;
		}
		m->meshes[slot].used = mergeFrame;
	}
	bp->slotStamps[slot] = bp->groupStamp;

	std::vector<MergeDraw> &draws = blended ? bp->blended : bp->merged;
	draws.emplace_back();
	MergeDraw *d = &draws.back();
	d->model = m;
	d->group = bp->groupStamp;
	d->slot = slot;
	d->cullMode = dc->curDynState.cullMode;
	d->texture = mesh->texture;
	d->envTexture = mesh->envTexture;
	d->noTexture = mesh->noTexture;
	d->noEnvTexture = mesh->noEnvTexture;
	d->lights = lights;
	MergeRecord *r = &d->record;
	const Matrix *w = &item->world;
	*(V3d*)r->world[0] = w->right;
	*(V3d*)r->world[1] = w->up;
	*(V3d*)r->world[2] = w->at;
	r->world[0][3] = w->pos.x;
	r->world[1][3] = w->pos.y;
	r->world[2][3] = w->pos.z;
	memcpy(&r->color, &mesh->color, 4);
	const SurfaceProperties &surfProps = drawMesh(item, header, inst)->surfaceProps;
	r->surfProps[0] = packHalves(surfProps.ambient, mesh->specular);
	r->surfProps[1] = packHalves(surfProps.diffuse, mesh->specularPower);
	r->flags = mesh->flags;
	r->envFactor[0] = packHalves(mesh->envFactor[0], mesh->envFactor[1]);
	r->envFactor[1] = packHalves(mesh->envFactor[2], mesh->envFactor[3]);
	r->envXform[0] = packHalves(mesh->envXform[0], mesh->envXform[1]);
	r->envXform[1] = packHalves(mesh->envXform[2], mesh->envXform[3]);
	dc->curFrameStats.numBatched++;
	return 1;
}

// the header's colours changed
static void
updateStatics(MergeModel *m, const MergeStatics *s, InstanceDataHeader *header)
{
	const AttribDesc *color = nil;
	for(int32 i = 0; i < header->numAttribs; i++)
		if(header->attribDesc[i].index == ATTRIB_COLOR)
			color = &header->attribDesc[i];
	if(color == nil || header->vertexBuffer == nil)
		return;
	const uint8 *src = header->vertexBuffer + color->offset;
	m->colorVersion++;
	for(int32 i = 0; i < s->numMeshes; i++){
		if(s->slots[i] < 0)
			continue;
		MergeMesh *mesh = &m->meshes[s->slots[i]];
		mesh->colorVersion = m->colorVersion;
		for(uint32 j = mesh->firstVertex; j < mesh->firstVertex + mesh->numVertices; j++)
			memcpy(&m->colors[j], src + m->sources[j]*color->stride, 4);
	}
}

static void
freeStatics(InstanceDataHeader *header)
{
	MergeStatics *s = getVkHeader(header)->merged;
	getVkHeader(header)->merged = nil;
	if(s)
		gpuDelete([s] { rwFree(s); });
}

// optimisation: batchAtomic's meshes that stand in the same cell are a page, drawn as a group. they're copied to it when
// they're first drawn, a few each frame, and stay for as long as any of the page is drawn. nil they're drawn unmerged:
// not copied yet, or drawn in this pass before, which is an instance more of the same draw
static const MergeStatics*
getStatics(BatchPass *bp, const DrawItem *item, InstanceDataHeader *header, const BatchCache *c)
{
	if(batchIndirect() || bp->mergeShader < 0)
		return nil;
	InstanceDataHeaderVk *h = getVkHeader(header);
	std::lock_guard<std::mutex> l(mergeLock);
	MergeStatics *s = h->merged;
	MergeModel *m = nil;
	if(s && s->shapeSerial == h->shapeSerial){
		if(s->page == 0)	// it doesn't fit in one
			return nil;
		auto it = staticPages.find(s->page);
		if(it != staticPages.end())
			m = it->second;
	}
	if(m == nil){
		if(staticAdded >= STATIC_ADDED)
			return nil;
		staticAdded += header->totalNumVertex;
		if(mergeLayout.hash == 0)
			buildMergeLayout();
		if(s == nil){
			int32 n = header->numMeshes;
			s = (MergeStatics*)rwMalloc(sizeof(MergeStatics) + n*sizeof(int16), MEMDUR_EVENT | ID_DRIVER);
			if(s == nil)
				return nil;
			s->numMeshes = n;
			s->drawn = 0;
			h->merged = s;
		}
		s->page = 0;
		s->shapeSerial = h->shapeSerial;
		s->colorSerial = h->rtSerial;
		const V3d *pos = &item->world.pos;
		uint32 cell = ((int32)floorf(pos->x/STATIC_CELL) & 0xFFFF) | ((int32)floorf(pos->y/STATIC_CELL) & 0xFFFF)<<16;
		// the cell's page, or a new one when it's full
		for(int32 tries = 0; tries < 2 && s->page == 0; tries++){
			uint32 *id = &staticCells[cell];
			auto it = staticPages.find(*id);
			if(it == staticPages.end() || tries == 1){
				m = new MergeModel();
				m->id = *id = ++lastStaticPage;
				staticPages[m->id] = m;
			}else
				m = it->second;
			s->page = m->id;
			for(int32 i = 0; i < s->numMeshes; i++){
				s->slots[i] = -1;
				if(c->meshes[i].kind != BATCH_MESH_DRAW || c->meshes[i].noMerge)
					continue;
				if(!addMergeMesh(m, header, &header->inst[i])){
					s->page = 0;
					break;
				}
				s->slots[i] = m->meshes.size()-1;
			}
			m->used = mergeFrame;
		}
		if(s->page == 0)
			return nil;
	}
	m->used = mergeFrame;
	if(s->colorSerial != h->rtSerial){
		updateStatics(m, s, header);
		s->colorSerial = h->rtSerial;
	}
	if(s->drawn == bp->staticSerial)
		return nil;
	s->drawn = bp->staticSerial;
	bp->staticPage = m;
	return s;
}

// one of batchAtomic's meshes as its page's, false if it's drawn on its own
static bool32
mergeStatic(BatchPass *bp, const MergeStatics *s, int32 i, const DrawItem *item, const BatchCacheMesh *cm, int32 lights)
{
	if(s->slots[i] < 0 || cm->noMerge)
		return 0;
	uint32 numIndices = cm->numIndex*3;
	if(mergeReserved.fetch_add(numIndices) + numIndices > MERGE_INDICES)
		return 0;
	bp->statics.emplace_back();
	MergeDraw *d = &bp->statics.back();
	d->model = bp->staticPage;
	d->slot = s->slots[i];
	d->cullMode = dc->curDynState.cullMode;
	d->texture = cm->drawTexture;
	d->envTexture = cm->envTexture;
	d->noTexture = 0;
	d->noEnvTexture = cm->envFactor[0] == 0.0f && cm->envFactor[1] == 0.0f && cm->envFactor[2] == 0.0f && cm->envFactor[3] == 0.0f;
	d->lights = lights;
	MergeRecord *r = &d->record;
	const Matrix *w = &item->world;
	*(V3d*)r->world[0] = w->right;
	*(V3d*)r->world[1] = w->up;
	*(V3d*)r->world[2] = w->at;
	r->world[0][3] = w->pos.x;
	r->world[1][3] = w->pos.y;
	r->world[2][3] = w->pos.z;
	memcpy(&r->color, &cm->recColor, 4);
	r->surfProps[0] = packHalves(cm->recSurfProps[0], cm->recSurfProps[1]);
	r->surfProps[1] = packHalves(cm->recSurfProps[2], cm->recSurfProps[3]);
	r->flags = cm->flags>>24;
	r->envFactor[0] = packHalves(cm->envFactor[0], cm->envFactor[1]);
	r->envFactor[1] = packHalves(cm->envFactor[2], cm->envFactor[3]);
	r->envXform[0] = r->envXform[1] = 0;
	return 1;
}

static int32
findMergeBucket(std::vector<MergeBucket> &buckets, MergeDraw *d)
{
	for(MergeBucket &b : buckets)
		if(b.cullMode == d->cullMode && b.lights == d->lights && addMergeTextures(&b.textures, d))
			return &b - &buckets[0];
	buckets.push_back({});
	MergeBucket &b = buckets.back();
	b.cullMode = d->cullMode;
	b.lights = d->lights;
	addMergeTextures(&b.textures, d);
	return buckets.size()-1;
}

static void
flushMergedGroup(BatchPass *bp, MergeDraw *draws, uint32 n)
{
	static thread_local std::vector<MergeBucket> buckets;
	static thread_local std::vector<int32> bucketOf;
	MergeModel *m = draws->model;
	buckets.clear();
	bucketOf.assign(n, -1);
	uint32 maxSlot = 0;
	for(uint32 i = 0; i < n; i++){
		bucketOf[i] = findMergeBucket(buckets, &draws[i]);
		if(draws[i].slot > maxSlot)
			maxSlot = draws[i].slot;
	}

	uint32 offset;
	MergeRecord *table = (MergeRecord*)allocUniform((maxSlot+1)*sizeof(MergeRecord), &offset);
	for(uint32 i = 0; i < n; i++)
		table[draws[i].slot] = draws[i].record;

	VkBuffer buf;
	uint32 base = 0;
	{
		std::lock_guard<std::mutex> l(mergeLock);
		// the colours last, the first vertices make a new buffer
		if(!updateMergeBuffer(m) || m->id && !updateStaticColors(m))
			return;
		buf = m->buf;
		uint32 total = 0;
		for(uint32 i = 0; i < n; i++)
			buckets[bucketOf[i]].numIndices += m->meshes[draws[i].slot].numIndices;
		for(MergeBucket &b : buckets){
			b.first = total;
			total += b.numIndices;
			b.numIndices = 0;
		}
		// mergeMesh made sure there's room
		base = batchCmdsOffset/2 + vkGlobals.frame*MERGE_INDICES + mergeNumIndices.fetch_add(total);
		uint16 *indices = (uint16*)batchData + base;
		for(uint32 i = 0; i < n; i++){
			MergeBucket &b = buckets[bucketOf[i]];
			const MergeMesh &mesh = m->meshes[draws[i].slot];
			memcpy(indices + b.first + b.numIndices, m->indices.data() + mesh.firstIndex, mesh.numIndices*2);
			b.numIndices += mesh.numIndices;
		}
	}

	const VertexLayout *layout = m->id ? &staticLayout : &mergeLayout;
	VkBuffer colors = m->id ? m->colorBuf : VK_NULL_HANDLE;
	VkDeviceSize colorStart = m->id ? (VkDeviceSize)vkGlobals.frame*STATIC_VERTICES*4 : 0;
	setBoneMatrices(offset);
	for(const MergeBucket &b : buckets){
		if(b.numIndices == 0)
			continue;
		VkDescriptorSet set = getMergeSet(&b.textures);
		if(set == VK_NULL_HANDLE)
			continue;
		dc->curDynState.cullMode = b.cullMode;
		setPassLights(bp, b.lights);
		setupVertexInputRaw(layout, buf, batchBuf, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, colors, colorStart);
		bindPipeline(bp->mergeShader);
		flushUniforms();
		// a new recording binds the buffers again
		setupVertexInputRaw(layout, buf, batchBuf, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, colors, colorStart);
		bindTextureSet(set, mergePipelineLayout);
		streamDrawIndexed(b.numIndices, base + b.first, 0);
	}
}

// the group's blended meshes' records and textures, made at the first of its draws for all of them
struct MergeTable
{
	const BatchPass *pass;
	const UniformRings *uniforms;
	uint32 group, frame;
	uint32 offset;
	std::vector<MergeTextures> textures;
};
static thread_local MergeTable mergeTable;

static void
makeMergeTable(BatchPass *bp, int32 i)
{
	MergeTable *t = &mergeTable;
	uint32 group = bp->blended[i].group;
	if(t->pass == bp && t->uniforms == dc->uniforms && t->group == group && t->frame == mergeFrame)
		return;
	t->pass = bp;
	t->uniforms = dc->uniforms;
	t->group = group;
	t->frame = mergeFrame;
	t->textures.clear();
	int32 first = i, end = i+1;
	while(first > 0 && bp->blended[first-1].group == group)
		first--;
	while(end < (int32)bp->blended.size() && bp->blended[end].group == group)
		end++;
	uint32 maxSlot = 0;
	for(int32 j = first; j < end; j++){
		MergeDraw *d = &bp->blended[j];
		if(t->textures.empty() || !addMergeTextures(&t->textures.back(), d)){
			t->textures.push_back({});
			addMergeTextures(&t->textures.back(), d);
		}
		d->textures = t->textures.size()-1;
		if(d->slot > maxSlot)
			maxSlot = d->slot;
	}
	MergeRecord *table = (MergeRecord*)allocUniform((maxSlot+1)*sizeof(MergeRecord), &t->offset);
	for(int32 j = first; j < end; j++)
		table[bp->blended[j].slot] = bp->blended[j].record;
}

// batchDrawRecords' merged ones, in their order
static int32
drawMergedRecords(const BatchRecord *records, int32 n)
{
	BatchPass *bp = records->pass;
	makeMergeTable(bp, records->merged);
	const MergeDraw *first = &bp->blended[records->merged];
	int32 run = 1;
	for(; run < n; run++){
		const BatchRecord *r = runRecord(run);
		if(r->merged < 0 || r->pass != bp)
			break;
		const MergeDraw *d = &bp->blended[r->merged];
		if(d->group != first->group || d->lights != first->lights || d->textures != first->textures)
			break;
	}

	MergeModel *m = first->model;
	VkBuffer buf;
	uint32 num = 0, base;
	{
		std::lock_guard<std::mutex> l(mergeLock);
		if(!updateMergeBuffer(m))
			return run;
		buf = m->buf;
		for(int32 i = 0; i < run; i++)
			num += m->meshes[bp->blended[runRecord(i)->merged].slot].numIndices;
		// mergeMesh made sure there's room
		base = batchCmdsOffset/2 + vkGlobals.frame*MERGE_INDICES + mergeNumIndices.fetch_add(num);
		uint16 *indices = (uint16*)batchData + base;
		for(int32 i = 0; i < run; i++){
			const MergeMesh &mesh = m->meshes[bp->blended[runRecord(i)->merged].slot];
			memcpy(indices, m->indices.data() + mesh.firstIndex, mesh.numIndices*2);
			indices += mesh.numIndices;
		}
	}
	VkDescriptorSet set = num ? getMergeSet(&mergeTable.textures[first->textures]) : VK_NULL_HANDLE;
	if(set == VK_NULL_HANDLE)
		return run;

	uint32 bones = dc->dynOffsets[BINDING_BONES];
	setBoneMatrices(mergeTable.offset);
	setPassLights(bp, first->lights);
	setRasterStage(0, nil);
	setRasterStage(1, nil);
	setVertexAlpha(1);
	int32 cur = dc->curShader;
	setCurrentShader(bp->mergeBlendedShader);
	setupVertexInputRaw(&mergeLayout, buf, batchBuf, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST);
	dc->mergeSet = set;
	dc->mergeFirst = base;
	dc->mergeNum = num;
	dc->batchRun = 1;
	drawInst(records->header, records->inst);
	dc->batchRun = 0;
	dc->mergeSet = VK_NULL_HANDLE;
	setCurrentShader(cur);
	setBoneMatrices(bones);
	endMergedDraws();
	return run;
}

static void
flushMerged(BatchPass *bp)
{
	if(bp->merged.empty() && bp->statics.empty())
		return;
	ZoneScopedN("vk merged");
	uint32 bones = dc->dynOffsets[BINDING_BONES];
	setCurrentShader(bp->mergeShader);
	bp->groups.push_back(bp->merged.size());
	for(size_t i = 0; i+1 < bp->groups.size(); i++)
		if(bp->groups[i+1] > bp->groups[i])
			flushMergedGroup(bp, &bp->merged[bp->groups[i]], bp->groups[i+1] - bp->groups[i]);
	// by page, the same textures in the same draws
	static thread_local std::vector<uint32> order;
	static thread_local std::vector<MergeDraw> draws;
	order.resize(bp->statics.size());
	for(uint32 i = 0; i < order.size(); i++)
		order[i] = i;
	std::sort(order.begin(), order.end(), [bp](uint32 i, uint32 j){
		const MergeDraw *a = &bp->statics[i], *b = &bp->statics[j];
		if(a->model != b->model) return a->model->id < b->model->id;
		if(a->texture != b->texture) return a->texture < b->texture;
		return i < j;
	});
	for(size_t i = 0; i < order.size();){
		MergeModel *m = bp->statics[order[i]].model;
		draws.clear();
		for(; i < order.size() && bp->statics[order[i]].model == m; i++)
			draws.push_back(bp->statics[order[i]]);
		flushMergedGroup(bp, &draws[0], draws.size());
	}
	setBoneMatrices(bones);
	setCurrentShader(bp->shader);
	endMergedDraws();
}

void
batchFlush(void)
{
	BatchPass *bp = dc->batch;
	if(bp == nil || bp->shader < 0 || bp->numPending == 0 && bp->merged.empty() && bp->statics.empty())
		return;
	ZoneScopedN("vk batchFlush");

	// opaque, the texture is the record's or the bucket's
	Raster *raster = dc->rwStateCache.texstage[0].raster;
	bool32 vertexAlpha = dc->rwStateCache.vertexAlpha;
	VkCullModeFlags cull = dc->curDynState.cullMode;
	int32 shader = dc->curShader;
	setRasterStage(0, nil);
	setVertexAlpha(0);
	setCurrentShader(bp->shader);
	if(!batchIndirect()){
		flushMerged(bp);
		flushBuckets(bp);
	}else{
		// the commands by bucket into the frame's
		VkDrawIndexedIndirectCommand *cmds = (VkDrawIndexedIndirectCommand*)(batchData + batchCmdsOffset) +
			(VkDeviceSize)vkGlobals.frame*BATCH_DRAWS;
		uint32 first = batchNumCmds.fetch_add(bp->numPending);
		uint32 pos = first;
		for(int32 i = 0; i < bp->numBuckets; i++){
			bp->buckets[i].next = pos;
			pos += bp->buckets[i].numDraws;
		}
		for(uint32 i = 0; i < bp->numPending; i++)
			cmds[bp->buckets[bp->cmds[i].bucket].next++] = bp->cmds[i].cmd;
		pos = first;
		for(int32 i = 0; i < bp->numBuckets; i++){
			BatchBucket *b = &bp->buckets[i];
			if(b->numDraws == 0)
				continue;
			dc->curDynState.cullMode = b->cullMode;
			setupVertexInput(b->header);
			bindPipeline(bp->shader);
			flushUniforms();
			// a new recording binds the buffers again
			setupVertexInput(b->header);
			bindBatchSet();
			batchDrawIndirect(pos, b->numDraws);
			pos += b->numDraws;
		}
	}
	dc->curDynState.cullMode = cull;
	setCurrentShader(shader);
	setRasterStage(0, raster);
	setVertexAlpha(vertexAlpha);
	clearBuckets(bp);
}

void
batchEnd(void)
{
	batchFlush();
	if(dc->batch)
		dc->batch->shader = -1;
}

int32
batchLightSet(bool32 lit)
{
	if(!batchIndirect() || !vkGlobals.frameStarted || !batchReady())
		return -1;
	uint32 lightSet = batchNumLights.fetch_add(1);
	if(lightSet >= BATCH_LIGHT_SETS)
		return -1;
	uint8 *dst = batchData + batchLightsOffset +
		((VkDeviceSize)vkGlobals.frame*BATCH_LIGHT_SETS + lightSet)*sizeof(BatchLights);
	if(lit){
		WorldLights lights;
		Light *directionals[8];
		Light *locals[8];
		lights.directionals = directionals;
		lights.numDirectionals = 8;
		lights.locals = locals;
		lights.numLocals = 8;
		((World*)engine->currentWorld)->enumerateLights(&lights);
		// it lists the ones that are off too, an atomic's leaves them out
		int32 n = 0;
		for(int32 i = 0; i < lights.numDirectionals; i++)
			if(directionals[i]->getFlags() & Light::LIGHTATOMICS)
				directionals[n++] = directionals[i];
		lights.numDirectionals = n;
		setLights(&lights);
		memcpy(dst, &dc->uniformObject, sizeof(BatchLights));
	}else
		// as lightingCB's for an unlit atomic: no ambient, the list ends at once
		memset(dst, 0, sizeof(BatchLights));
	// batchAtomic's next atomic gets its own
	if(dc->batch)
		dc->batch->lastNumLights = -1;
	return vkGlobals.frame*BATCH_LIGHT_SETS + lightSet;
}

/*
 * gpu culled draws (sceneInit in rwvkpipe.h): models are BatchCaches' meshes, instances the app's. both have a host
 * copy, what changed goes to the device tables by copies from the frame's upload ring at the dispatch. the app's
 * compute shader culls the frame's candidates and writes the visible meshes' records and draws into their bucket's
 * room, which the host counted from the candidates' models
 */

enum {
	SCENE_UPLOAD = 8<<20,	// a frame's upload ring
	SCENE_INDICES = SCENE_BUCKETS*SCENE_VARIANTS,
	SCENE_MODEL_BITS = 14,	// SCENE_MODELS
	SCENE_GEN_MASK = 0x1FFFF,
	SCENE_GROUP_SIZE = 64	// keep in sync with the app's shader
};
enum { INST_FREE, INST_NEW, INST_LIVE };

struct SceneBucket
{
	VertexLayout layout;
	VkBuffer vbo, ibo;
	uint32 primType;
};
struct SceneModelInfo
{
	InstanceDataHeader *header;	// nil free
	uint32 gen;
	uint32 stamp;	// the dispatch it was checked for
	bool32 ok;
	bool32 dirty;
	uint32 firstMesh, maxMeshes, numMeshes;
	int32 bucket;
	bool32 lit;
	VkBuffer vbo;	// what the meshes' offsets are in
	VkDeviceSize vboOffset;
};
struct SceneRing
{
	VkBuffer buf;
	VmaAllocation alloc;
	uint8 *data;
	VkDeviceAddress addr;
};
struct SceneRange
{
	uint32 first, count;
};
struct SceneDispatch
{
	VkBuffer ring, dev;
	const VkBufferCopy *copies;
	uint32 numCopies;
	VkDeviceSize countsOffset, countsSize;
	uint32 numGroups;
	ScenePush push;
};
struct SceneIndirect
{
	VkBuffer buf;
	VkDeviceSize cmdOffset, countOffset;
	uint32 max;
};

static VkPipelineLayout sceneLayout;
static VkPipeline scenePipeline;
static bool32 sceneFailed;
// the device tables, one buffer
static VkBuffer sceneDev;
static VmaAllocation sceneDevAlloc;
static VkDeviceAddress sceneDevAddr;
static VkDeviceSize sceneInstOffset, sceneModelOffset, sceneMeshOffset, sceneRecordOffset,
	sceneCmdOffset, sceneCountOffset;
static SceneRing sceneRings[VK_MAX_FRAMES];
// the host copies
static SceneInstance *sceneInsts;
static int32 *sceneInstModel;	// the handle
static uint8 *sceneInstState, *sceneInstDirty;
static int32 *sceneInstFree, sceneNumInstFree, sceneNumInsts;
static int32 *sceneDirtyInsts, sceneNumDirtyInsts;
static SceneModelInfo *sceneModels;
static SceneModel *sceneModelData;
static SceneMesh *sceneMeshData;
static int32 *sceneModelFree, sceneNumModelFree, sceneNumModels;
static int32 *sceneDirtyModels, sceneNumDirtyModels;
static SceneRange *sceneMeshFree;
static int32 sceneNumMeshFree;
static uint32 sceneNumMeshes;
static SceneBucket sceneBuckets[SCENE_BUCKETS];
static int32 sceneNumBuckets;
static VkBufferCopy *sceneCopies;	// per frame in flight, the record worker reads them later
static VkBufferCopy *sceneFrameCopies;
static uint32 sceneMaxCopies;
static uint32 sceneFrame;	// the dispatches
static bool32 sceneMoved;	// a vertex buffer was replaced since the last
// the frame's buckets with draws
static uint32 sceneCaps[SCENE_INDICES];
static uint32 sceneBases[SCENE_INDICES];
static uint32 sceneUsed[SCENE_INDICES];
static int32 sceneNumUsed;
static bool32 sceneDispatched;	// dispatched this frame
// the app's feedback, and the dispatch each frame in flight has
static VkBuffer sceneFeedbackBuf;
static VmaAllocation sceneFeedbackAlloc;
static uint32 *sceneFeedbackData;
static VkDeviceAddress sceneFeedbackAddr;
static uint32 sceneFrameDispatch[VK_MAX_FRAMES];
static uint32 sceneDone;

static VkDeviceSize
sceneAlign(VkDeviceSize size, VkDeviceSize align)
{
	return (size + align-1)/align*align;
}

static int32
sceneHandle(int32 model)
{
	return (int32)((sceneModels[model].gen & SCENE_GEN_MASK)<<SCENE_MODEL_BITS | (uint32)model);
}

static void
sceneDirtyModel(int32 model)
{
	if(sceneModels[model].dirty)
		return;
	sceneModels[model].dirty = 1;
	sceneDirtyModels[sceneNumDirtyModels++] = model;
}

static int32
sceneFindBucket(InstanceDataHeader *header)
{
	InstanceDataHeaderVk *h = getVkHeader(header);
	for(int32 i = 0; i < sceneNumBuckets; i++){
		SceneBucket *b = &sceneBuckets[i];
		if(b->vbo == h->vbo.buffer && b->ibo == h->ibo.buffer && b->layout.hash == h->layout.hash &&
		   b->primType == header->primType)
			return i;
	}
	if(sceneNumBuckets >= SCENE_BUCKETS)
		return -1;
	SceneBucket *b = &sceneBuckets[sceneNumBuckets];
	b->layout = h->layout;
	b->vbo = h->vbo.buffer;
	b->ibo = h->ibo.buffer;
	b->primType = header->primType;
	return sceneNumBuckets++;
}

// a model's room in the mesh table
static bool32
sceneAllocMeshes(uint32 n, uint32 *first)
{
	for(int32 i = 0; i < sceneNumMeshFree; i++){
		SceneRange *r = &sceneMeshFree[i];
		if(r->count < n)
			continue;
		*first = r->first;
		r->first += n;
		r->count -= n;
		if(r->count == 0)
			sceneMeshFree[i] = sceneMeshFree[--sceneNumMeshFree];
		return 1;
	}
	if(sceneNumMeshes + n > SCENE_MESHES)
		return 0;
	*first = sceneNumMeshes;
	sceneNumMeshes += n;
	return 1;
}

static void
sceneFreeMeshes(uint32 first, uint32 n)
{
	if(n == 0)
		return;
	if(sceneNumMeshFree >= SCENE_MODELS){
		// lost, as good as fragmented
		return;
	}
	sceneMeshFree[sceneNumMeshFree].first = first;
	sceneMeshFree[sceneNumMeshFree].count = n;
	sceneNumMeshFree++;
}

static void
sceneFreeModel(int32 model)
{
	SceneModelInfo *m = &sceneModels[model];
	sceneFreeMeshes(m->firstMesh, m->maxMeshes);
	m->header = nil;
	m->ok = 0;
	// its instances' handles are stale from now
	m->gen++;
	sceneModelFree[sceneNumModelFree++] = model;
}

// the cache's meshes into the model's
static void
sceneUpdateModel(BatchCache *c, InstanceDataHeader *header)
{
	SceneModelInfo *m = &sceneModels[c->sceneModel];
	m->ok = 0;
	if(!c->valid || c->none || c->skipped || c->numDraws == 0 || c->numDraws > (int32)m->maxMeshes)
		return;
	int32 b = sceneFindBucket(header);
	if(b < 0)
		return;
	m->bucket = b;
	m->vbo = c->vbo;
	m->vboOffset = c->vboOffset;
	m->lit = c->lit;
	m->numMeshes = 0;
	for(int32 i = 0; i < c->numMeshes; i++){
		BatchCacheMesh *cm = &c->meshes[i];
		if(cm->kind != BATCH_MESH_DRAW)
			continue;
		SceneMesh *sm = &sceneMeshData[m->firstMesh + m->numMeshes++];
		sm->numIndex = cm->numIndex;
		sm->firstIndex = cm->firstIndex;
		sm->vertexOffset = cm->vertexOffset;
		sm->flags = cm->flags;
		memcpy(sm->matColor, &cm->matColor, sizeof(sm->matColor));
		memcpy(sm->surfProps, cm->recSurfProps, sizeof(sm->surfProps));
		sm->texture = cm->slot;
		sm->samplers = cm->samplers;
		sm->envTexture = cm->envSlot;
		sm->pad = 0;
		memcpy(sm->envFactor, cm->envFactor, sizeof(sm->envFactor));
	}
	SceneModel *d = &sceneModelData[c->sceneModel];
	d->firstMesh = m->firstMesh;
	d->numMeshes = m->numMeshes;
	d->bucket = b;
	d->flags = m->lit ? SCENE_MODEL_LIT : 0;
	m->ok = 1;
	sceneDirtyModel(c->sceneModel);
}

void
sceneMoveVertices(void)
{
	sceneMoved = 1;
}

// a kept model isn't checked against its header's buffer, the old one is gone by then
static void
sceneFollowVertices(void)
{
	sceneMoved = 0;
	for(int32 i = 0; i < sceneNumModels; i++){
		SceneModelInfo *m = &sceneModels[i];
		if(m->header == nil || !m->ok)
			continue;
		InstanceDataHeaderVk *h = getVkHeader(m->header);
		if(m->vbo == h->vbo.buffer && m->vboOffset == h->vbo.offset)
			continue;
		uint32 stride = h->layout.bindings[0].stride;
		int32 b = sceneFindBucket(m->header);
		if(b < 0)
			m->ok = 0;
		else{
			m->bucket = b;
			sceneModelData[i].bucket = b;
			for(uint32 j = 0; j < m->numMeshes; j++)
				sceneMeshData[m->firstMesh + j].vertexOffset = stride ? h->vbo.offset/stride : 0;
		}
		m->vbo = h->vbo.buffer;
		m->vboOffset = h->vbo.offset;
		sceneDirtyModel(i);
	}
}

static int32
sceneAllocModel(InstanceDataHeader *header)
{
	int32 i;
	if(sceneNumModelFree > 0)
		i = sceneModelFree[--sceneNumModelFree];
	else if(sceneNumModels < SCENE_MODELS)
		i = sceneNumModels++;
	else
		return -1;
	SceneModelInfo *m = &sceneModels[i];
	uint32 first;
	if(!sceneAllocMeshes(header->numMeshes, &first)){
		sceneModelFree[sceneNumModelFree++] = i;
		return -1;
	}
	m->header = header;
	m->firstMesh = first;
	m->maxMeshes = header->numMeshes;
	m->numMeshes = 0;
	m->ok = 0;
	m->stamp = sceneFrame-1;
	return i;
}

// host: 1 the host writes it, 2 reads it
static bool32
sceneCreateBuffer(VkDeviceSize size, VkBufferUsageFlags usage, int32 host, VkBuffer *buf, VmaAllocation *alloc,
	uint8 **data, VkDeviceAddress *addr)
{
	VkBufferCreateInfo info = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
	info.size = size;
	info.usage = usage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
	info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
	VmaAllocationCreateInfo ainfo = {};
	ainfo.usage = VMA_MEMORY_USAGE_AUTO;
	if(host == 2)
		ainfo.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
	else if(host)
		ainfo.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
	else
		ainfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
	VmaAllocationInfo allocInfo;
	if(vmaCreateBuffer(vkGlobals.allocator, &info, &ainfo, buf, alloc, &allocInfo) != VK_SUCCESS){
		*buf = VK_NULL_HANDLE;
		return 0;
	}
	if(data)
		*data = (uint8*)allocInfo.pMappedData;
	VkBufferDeviceAddressInfo dinfo = { VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO };
	dinfo.buffer = *buf;
	*addr = vkGetBufferDeviceAddress(vkGlobals.device, &dinfo);
	return 1;
}

static void
sceneClose(void)
{
	VkDevice dev = vkGlobals.device;
	if(scenePipeline)
		vkDestroyPipeline(dev, scenePipeline, nil);
	if(sceneLayout)
		vkDestroyPipelineLayout(dev, sceneLayout, nil);
	scenePipeline = VK_NULL_HANDLE;
	sceneLayout = VK_NULL_HANDLE;
	if(sceneDev)
		vmaDestroyBuffer(vkGlobals.allocator, sceneDev, sceneDevAlloc);
	sceneDev = VK_NULL_HANDLE;
	if(sceneFeedbackBuf)
		vmaDestroyBuffer(vkGlobals.allocator, sceneFeedbackBuf, sceneFeedbackAlloc);
	sceneFeedbackBuf = VK_NULL_HANDLE;
	sceneFeedbackData = nil;
	sceneDone = 0;
	memset(sceneFrameDispatch, 0, sizeof(sceneFrameDispatch));
	for(int32 i = 0; i < VK_MAX_FRAMES; i++){
		if(sceneRings[i].buf)
			vmaDestroyBuffer(vkGlobals.allocator, sceneRings[i].buf, sceneRings[i].alloc);
		sceneRings[i] = SceneRing{};
	}
	rwFree(sceneInsts);
	rwFree(sceneInstModel);
	rwFree(sceneInstState);
	rwFree(sceneInstDirty);
	rwFree(sceneInstFree);
	rwFree(sceneDirtyInsts);
	rwFree(sceneModels);
	rwFree(sceneModelData);
	rwFree(sceneMeshData);
	rwFree(sceneModelFree);
	rwFree(sceneDirtyModels);
	rwFree(sceneMeshFree);
	rwFree(sceneCopies);
	sceneInsts = nil;
	sceneInstModel = nil;
	sceneInstState = nil;
	sceneInstDirty = nil;
	sceneInstFree = nil;
	sceneDirtyInsts = nil;
	sceneModels = nil;
	sceneModelData = nil;
	sceneMeshData = nil;
	sceneModelFree = nil;
	sceneDirtyModels = nil;
	sceneMeshFree = nil;
	sceneCopies = nil;
	sceneNumInstFree = sceneNumInsts = sceneNumDirtyInsts = 0;
	sceneNumModelFree = sceneNumModels = sceneNumDirtyModels = 0;
	sceneNumMeshFree = 0;
	sceneNumMeshes = 0;
	sceneNumBuckets = 0;
	sceneNumUsed = 0;
	sceneDispatched = 0;
	sceneMoved = 0;
	sceneFailed = 0;
}

bool32
sceneSupported(void)
{
	return batchSupported() && batchIndirect() && vkGlobals.drawIndirectCount;
}

bool32
sceneInit(const uint32 *code, uint32 size)
{
	if(scenePipeline)
		return 1;
	if(sceneFailed || !sceneSupported())
		return 0;
	sceneFailed = 1;
	VkDevice dev = vkGlobals.device;
	VkPushConstantRange push = { VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ScenePush) };
	VkPipelineLayoutCreateInfo linfo = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
	linfo.pushConstantRangeCount = 1;
	linfo.pPushConstantRanges = &push;
	if(vkCreatePipelineLayout(dev, &linfo, nil, &sceneLayout) != VK_SUCCESS){
		sceneLayout = VK_NULL_HANDLE;
		return 0;
	}
	VkShaderModuleCreateInfo mci = { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
	mci.codeSize = size;
	mci.pCode = code;
	VkShaderModule module;
	if(vkCreateShaderModule(dev, &mci, nil, &module) != VK_SUCCESS){
		sceneClose();
		return 0;
	}
	VkComputePipelineCreateInfo pci = { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
	pci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
	pci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
	pci.stage.module = module;
	pci.stage.pName = "main";
	pci.layout = sceneLayout;
	VkResult res = vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &pci, nil, &scenePipeline);
	vkDestroyShaderModule(dev, module, nil);
	if(res != VK_SUCCESS){
		scenePipeline = VK_NULL_HANDLE;
		sceneClose();
		return 0;
	}

	VkDeviceSize pos = 0;
	sceneInstOffset = pos;
	pos += sceneAlign((VkDeviceSize)SCENE_INSTANCES*sizeof(SceneInstance), 256);
	sceneModelOffset = pos;
	pos += sceneAlign((VkDeviceSize)SCENE_MODELS*sizeof(SceneModel), 256);
	sceneMeshOffset = pos;
	pos += sceneAlign((VkDeviceSize)SCENE_MESHES*sizeof(SceneMesh), 256);
	sceneRecordOffset = pos;
	pos += sceneAlign((VkDeviceSize)SCENE_DRAWS*sizeof(BatchDraw), 256);
	sceneCmdOffset = pos;
	pos += sceneAlign((VkDeviceSize)SCENE_DRAWS*sizeof(VkDrawIndexedIndirectCommand), 256);
	sceneCountOffset = pos;
	pos += SCENE_INDICES*sizeof(uint32);
	if(!sceneCreateBuffer(pos, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
	                      VK_BUFFER_USAGE_TRANSFER_DST_BIT, 0, &sceneDev, &sceneDevAlloc, nil, &sceneDevAddr)){
		sceneClose();
		return 0;
	}
	for(int32 i = 0; i < vkGlobals.numFrames; i++){
		SceneRing *r = &sceneRings[i];
		if(!sceneCreateBuffer(SCENE_UPLOAD, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, 1,
		                      &r->buf, &r->alloc, &r->data, &r->addr)){
			sceneClose();
			return 0;
		}
	}
	uint8 *feedback;
	if(!sceneCreateBuffer((VkDeviceSize)(SCENE_INSTANCES + SCENE_TESTS)*sizeof(uint32), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 2,
	                      &sceneFeedbackBuf, &sceneFeedbackAlloc, &feedback, &sceneFeedbackAddr)){
		sceneClose();
		return 0;
	}
	sceneFeedbackData = (uint32*)feedback;
	memset(sceneFeedbackData, 0, (SCENE_INSTANCES + SCENE_TESTS)*sizeof(uint32));
	vmaFlushAllocation(vkGlobals.allocator, sceneFeedbackAlloc, 0, VK_WHOLE_SIZE);

	uint32 dur = MEMDUR_EVENT | ID_DRIVER;
	sceneInsts = rwNewT(SceneInstance, SCENE_INSTANCES, dur);
	sceneInstModel = rwNewT(int32, SCENE_INSTANCES, dur);
	sceneInstState = rwNewT(uint8, SCENE_INSTANCES, dur);
	sceneInstDirty = rwNewT(uint8, SCENE_INSTANCES, dur);
	sceneInstFree = rwNewT(int32, SCENE_INSTANCES, dur);
	sceneDirtyInsts = rwNewT(int32, SCENE_INSTANCES, dur);
	sceneModels = rwNewT(SceneModelInfo, SCENE_MODELS, dur);
	sceneModelData = rwNewT(SceneModel, SCENE_MODELS, dur);
	sceneMeshData = rwNewT(SceneMesh, SCENE_MESHES, dur);
	sceneModelFree = rwNewT(int32, SCENE_MODELS, dur);
	sceneDirtyModels = rwNewT(int32, SCENE_MODELS, dur);
	sceneMeshFree = rwNewT(SceneRange, SCENE_MODELS, dur);
	sceneMaxCopies = SCENE_INSTANCES + 2*SCENE_MODELS;
	sceneCopies = rwNewT(VkBufferCopy, sceneMaxCopies*VK_MAX_FRAMES, dur);
	if(sceneInsts == nil || sceneInstModel == nil || sceneInstState == nil || sceneInstDirty == nil ||
	   sceneInstFree == nil || sceneDirtyInsts == nil || sceneModels == nil || sceneModelData == nil ||
	   sceneMeshData == nil || sceneModelFree == nil || sceneDirtyModels == nil || sceneMeshFree == nil ||
	   sceneCopies == nil){
		sceneClose();
		return 0;
	}
	memset(sceneInstState, INST_FREE, SCENE_INSTANCES);
	memset(sceneInstDirty, 0, SCENE_INSTANCES);
	memset(sceneModels, 0, SCENE_MODELS*sizeof(SceneModelInfo));
	sceneFailed = 0;
	return 1;
}

int32
sceneModel(Atomic *atomic, InstanceDataHeader *header, BatchMeshCB cb, uint32 gen)
{
	return sceneModel(atomic, header, cb, gen, &getVkHeader(header)->batch);
}

int32
sceneModel(Atomic *atomic, InstanceDataHeader *header, BatchMeshCB cb, uint32 gen, BatchCache **cache)
{
	if(scenePipeline == VK_NULL_HANDLE)
		return -1;
	BatchCache *c = *cache;
	// optimisation: once a dispatch
	if(c && c->sceneModel >= 0 && sceneModels[c->sceneModel].stamp == sceneFrame)
		return sceneModels[c->sceneModel].ok ? sceneHandle(c->sceneModel) : -1;
	static std::vector<DrawMesh> meshes;
	if(meshes.size() < header->numMeshes)
		meshes.resize(header->numMeshes);
	DrawItem item;
	takeAtomic(&item, (ObjPipeline*)atomic->getPipeline(), atomic, header, meshes.data(), nil, nil);
	if(!cacheValid(c, &item, header, gen)){
		c = buildCache(cache, &item, header, cb, gen);
		if(c == nil){
			c = *cache;
			if(c && c->sceneModel >= 0){
				sceneModels[c->sceneModel].ok = 0;
				sceneModels[c->sceneModel].stamp = sceneFrame;
			}
			return -1;
		}
	}
	if(c->none || c->skipped || c->numDraws == 0)
		return -1;
	if(c->sceneModel < 0){
		int32 m = sceneAllocModel(header);
		if(m < 0)
			return -1;
		c->sceneModel = m;
		sceneUpdateModel(c, header);
	}
	SceneModelInfo *m = &sceneModels[c->sceneModel];
	m->stamp = sceneFrame;
	return m->ok ? sceneHandle(c->sceneModel) : -1;
}

int32
sceneKeepModel(int32 model)
{
	if(scenePipeline == VK_NULL_HANDLE || model < 0)
		return -1;
	SceneModelInfo *m = &sceneModels[model & (SCENE_MODELS-1)];
	if(m->header == nil || !m->ok || (m->gen & SCENE_GEN_MASK) != (uint32)model>>SCENE_MODEL_BITS)
		return -1;
	m->stamp = sceneFrame;
	return model;
}

int32
sceneNewInstance(void)
{
	if(scenePipeline == VK_NULL_HANDLE)
		return -1;
	int32 i;
	if(sceneNumInstFree > 0)
		i = sceneInstFree[--sceneNumInstFree];
	else if(sceneNumInsts < SCENE_INSTANCES)
		i = sceneNumInsts++;
	else
		return -1;
	sceneInstState[i] = INST_NEW;
	sceneInstModel[i] = -1;
	return i;
}

void
sceneFreeInstance(int32 i)
{
	gpuDelete([i] {
		if(scenePipeline == VK_NULL_HANDLE || i < 0 || i >= sceneNumInsts || sceneInstState[i] == INST_FREE)
			return;
		sceneInstState[i] = INST_FREE;
		sceneInstFree[sceneNumInstFree++] = i;
	});
}

void
sceneSetInstance(int32 i, int32 model, const Matrix *world, uint32 flags, uint32 lights, uint32 app,
	const float32 *appData)
{
	if(scenePipeline == VK_NULL_HANDLE || i < 0 || i >= sceneNumInsts || sceneInstState[i] == INST_FREE)
		return;
	SceneInstance *s = &sceneInsts[i];
	s->rows[0] = world->right.x;
	s->rows[1] = world->up.x;
	s->rows[2] = world->at.x;
	s->rows[3] = world->pos.x;
	s->rows[4] = world->right.y;
	s->rows[5] = world->up.y;
	s->rows[6] = world->at.y;
	s->rows[7] = world->pos.y;
	s->rows[8] = world->right.z;
	s->rows[9] = world->up.z;
	s->rows[10] = world->at.z;
	s->rows[11] = world->pos.z;
	s->model = (uint32)model & (SCENE_MODELS-1);
	s->flags = flags;
	s->lights = lights;
	s->app = app;
	if(appData)
		memcpy(s->appData, appData, sizeof(s->appData));
	else
		memset(s->appData, 0, sizeof(s->appData));
	sceneInstModel[i] = model;
	if(!sceneInstDirty[i]){
		sceneInstDirty[i] = 1;
		sceneDirtyInsts[sceneNumDirtyInsts++] = i;
	}
}

bool32
sceneBeginFrame(void)
{
	if(scenePipeline == VK_NULL_HANDLE)
		return 0;
	flushGpuWork();
	beginFrame();
	if(!vkGlobals.frameStarted)
		return 0;
	return batchReady();
}

static void
sceneBarrier(VkCommandBuffer cmd, VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess,
	VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess)
{
	VkMemoryBarrier2 mb = { VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
	mb.srcStageMask = srcStage;
	mb.srcAccessMask = srcAccess;
	mb.dstStageMask = dstStage;
	mb.dstAccessMask = dstAccess;
	VkDependencyInfo dep = { VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
	dep.memoryBarrierCount = 1;
	dep.pMemoryBarriers = &mb;
	vkCmdPipelineBarrier2(cmd, &dep);
}

static void
sceneDispatchCB(VkCommandBuffer cmd, const void *data)
{
	const SceneDispatch *d = (const SceneDispatch*)data;
	// the frames before read the tables and wrote the records and draws
	sceneBarrier(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
		VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
		VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
	if(d->numCopies)
		vkCmdCopyBuffer(cmd, d->ring, d->dev, d->numCopies, d->copies);
	vkCmdFillBuffer(cmd, d->dev, d->countsOffset, d->countsSize, 0);
	sceneBarrier(cmd, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
		VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
	vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, scenePipeline);
	vkCmdPushConstants(cmd, sceneLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ScenePush), &d->push);
	vkCmdDispatch(cmd, d->numGroups, 1, 1);
	sceneBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
		VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_HOST_BIT,
		VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_HOST_READ_BIT);
}

// size bytes of the ring, nil if it's full
static uint8*
sceneRingAlloc(SceneRing *r, VkDeviceSize *pos, VkDeviceSize end, VkDeviceSize size, VkDeviceSize *offset)
{
	VkDeviceSize p = sceneAlign(*pos, 16);
	if(p + size > end)
		return nil;
	*offset = p;
	*pos = p + size;
	return r->data + p;
}

static void
sceneAddCopy(uint32 *n, VkDeviceSize src, VkDeviceSize dst, VkDeviceSize size)
{
	// optimisation: what follows the last one in both is the same copy
	if(*n > 0){
		VkBufferCopy *last = &sceneFrameCopies[*n-1];
		if(last->srcOffset + last->size == src && last->dstOffset + last->size == dst){
			last->size += size;
			return;
		}
	}
	if(*n >= sceneMaxCopies)
		return;
	VkBufferCopy *c = &sceneFrameCopies[(*n)++];
	c->srcOffset = src;
	c->dstOffset = dst;
	c->size = size;
}

// the last frame's draws are gone, a dispatch counts its own
static void
sceneResetDraws(void)
{
	sceneDispatched = 0;
	for(int32 i = 0; i < sceneNumUsed; i++)
		sceneCaps[sceneUsed[i]] = 0;
	sceneNumUsed = 0;
}

// the frame's fence was waited on, its dispatch is done
static void
sceneFrameDone(void)
{
	uint32 f = sceneFrameDispatch[vkGlobals.frame];
	if(f > sceneDone)
		sceneDone = f;
	sceneFrameDispatch[vkGlobals.frame] = 0;
}

static void
sceneCopyCB(VkCommandBuffer cmd, const void *data)
{
	const SceneDispatch *d = (const SceneDispatch*)data;
	sceneBarrier(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
		VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
	vkCmdCopyBuffer(cmd, d->ring, d->dev, d->numCopies, d->copies);
	sceneBarrier(cmd, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
		VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
}

bool32
sceneDispatch(const uint32 *candidates, int32 n, const void *params, uint32 size, const SceneTest *tests,
	int32 numTests, uint32 *number)
{
	if(number)
		*number = 0;
	sceneResetDraws();
	if(scenePipeline == VK_NULL_HANDLE)
		return 0;
	uint32 frame = sceneFrame++;
	if(!sceneBeginFrame())
		return 0;
	ZoneScopedN("vk sceneDispatch");
	if(sceneMoved)
		sceneFollowVertices();
	// the camera's update isn't begun yet, a pass that is open ends for the copies and the dispatch
	bool32 wasRendering = inRendering();
	endRendering();

	SceneRing *r = &sceneRings[vkGlobals.frame];
	sceneFrameCopies = sceneCopies + vkGlobals.frame*sceneMaxCopies;
	VkDeviceSize pos = 0;
	VkDeviceSize off;
	uint32 numCopies = 0;
	if(n > SCENE_CANDIDATES)
		n = SCENE_CANDIDATES;
	if(numTests > SCENE_TESTS)
		numTests = SCENE_TESTS;
	// the candidates, tests, bases and params get their room first
	VkDeviceSize end = SCENE_UPLOAD - sceneAlign((VkDeviceSize)n*8, 16) - sceneAlign(SCENE_INDICES*8, 16) -
		sceneAlign(size, 16) - numTests*sizeof(SceneTest) - 64;

	// models
	int32 kept = 0;
	for(int32 i = 0; i < sceneNumDirtyModels; i++){
		int32 mi = sceneDirtyModels[i];
		SceneModelInfo *m = &sceneModels[mi];
		if(m->header == nil){
			m->dirty = 0;
			continue;
		}
		VkDeviceSize meshSize = m->numMeshes*sizeof(SceneMesh);
		uint8 *dm = sceneRingAlloc(r, &pos, end, sizeof(SceneModel), &off);
		VkDeviceSize meshOff = 0;
		uint8 *dmesh = dm && meshSize ? sceneRingAlloc(r, &pos, end, meshSize, &meshOff) : nil;
		if(dm == nil || (meshSize && dmesh == nil)){
			sceneDirtyModels[kept++] = mi;
			continue;
		}
		memcpy(dm, &sceneModelData[mi], sizeof(SceneModel));
		sceneAddCopy(&numCopies, off, sceneModelOffset + mi*sizeof(SceneModel), sizeof(SceneModel));
		if(meshSize){
			memcpy(dmesh, &sceneMeshData[m->firstMesh], meshSize);
			sceneAddCopy(&numCopies, meshOff, sceneMeshOffset + m->firstMesh*sizeof(SceneMesh), meshSize);
		}
		m->dirty = 0;
	}
	sceneNumDirtyModels = kept;

	// instances
	kept = 0;
	for(int32 i = 0; i < sceneNumDirtyInsts; i++){
		int32 ii = sceneDirtyInsts[i];
		if(sceneInstState[ii] == INST_FREE){
			sceneInstDirty[ii] = 0;
			continue;
		}
		uint8 *d = sceneRingAlloc(r, &pos, end, sizeof(SceneInstance), &off);
		if(d == nil){
			sceneDirtyInsts[kept++] = ii;
			continue;
		}
		memcpy(d, &sceneInsts[ii], sizeof(SceneInstance));
		sceneAddCopy(&numCopies, off, sceneInstOffset + (VkDeviceSize)ii*sizeof(SceneInstance), sizeof(SceneInstance));
		sceneInstDirty[ii] = 0;
		sceneInstState[ii] = INST_LIVE;
	}
	sceneNumDirtyInsts = kept;

	// the candidates of checked models' uploaded instances, the room of their buckets
	end = SCENE_UPLOAD;
	VkDeviceSize candOff, testsOff, basesOff, paramsOff;
	uint32 *cand = (uint32*)sceneRingAlloc(r, &pos, end, (VkDeviceSize)(n > 0 ? n : 1)*8, &candOff);
	uint8 *dtests = sceneRingAlloc(r, &pos, end, (numTests > 0 ? numTests : 1)*sizeof(SceneTest), &testsOff);
	uint32 *bases = (uint32*)sceneRingAlloc(r, &pos, end, SCENE_INDICES*8, &basesOff);
	uint8 *dparams = sceneRingAlloc(r, &pos, end, size > 0 ? size : 16, &paramsOff);
	if(cand == nil || dtests == nil || bases == nil || dparams == nil){
		if(wasRendering)
			beginRendering();
		return 0;
	}
	uint32 total = 0;
	int32 m = 0;
	for(int32 i = 0; i < n; i++){
		uint32 ii = candidates[i*2];
		if(ii >= (uint32)sceneNumInsts || sceneInstState[ii] != INST_LIVE)
			continue;
		int32 h = sceneInstModel[ii];
		if(h < 0)
			continue;
		SceneModelInfo *mi = &sceneModels[h & (SCENE_MODELS-1)];
		if(!mi->ok || mi->dirty || mi->stamp != frame || (mi->gen & SCENE_GEN_MASK) != (uint32)h>>SCENE_MODEL_BITS)
			continue;
		if(total + mi->numMeshes > SCENE_DRAWS)
			break;
		uint32 b = mi->bucket*SCENE_VARIANTS + (sceneInsts[ii].flags & (SCENE_VARIANTS-1));
		if(sceneCaps[b] == 0)
			sceneUsed[sceneNumUsed++] = b;
		sceneCaps[b] += mi->numMeshes;
		total += mi->numMeshes;
		cand[m*2] = ii;
		cand[m*2+1] = candidates[i*2+1];
		m++;
	}
	// the buckets' rooms one after the other, none for the rest
	memset(bases, 0, SCENE_INDICES*8);
	uint32 base = 0;
	for(int32 i = 0; i < sceneNumUsed; i++){
		uint32 b = sceneUsed[i];
		sceneBases[b] = base;
		bases[b*2] = base;
		bases[b*2+1] = sceneCaps[b];
		base += sceneCaps[b];
	}
	if(size)
		memcpy(dparams, params, size);
	if(numTests > 0)
		memcpy(dtests, tests, numTests*sizeof(SceneTest));
	vmaFlushAllocation(vkGlobals.allocator, r->alloc, 0, pos);

	if(m > 0 || numTests > 0){
		SceneDispatch d;
		d.ring = r->buf;
		d.dev = sceneDev;
		d.copies = sceneFrameCopies;
		d.numCopies = numCopies;
		d.countsOffset = sceneCountOffset;
		d.countsSize = SCENE_INDICES*sizeof(uint32);
		d.numGroups = (m + numTests + SCENE_GROUP_SIZE-1)/SCENE_GROUP_SIZE;
		ScenePush *p = &d.push;
		memset(p, 0, sizeof(*p));
		p->candidates = r->addr + candOff;
		p->instances = sceneDevAddr + sceneInstOffset;
		p->models = sceneDevAddr + sceneModelOffset;
		p->meshes = sceneDevAddr + sceneMeshOffset;
		p->records = sceneDevAddr + sceneRecordOffset;
		p->cmds = sceneDevAddr + sceneCmdOffset;
		p->counts = sceneDevAddr + sceneCountOffset;
		p->bases = r->addr + basesOff;
		p->params = r->addr + paramsOff;
		p->feedback = sceneFeedbackAddr;
		p->numCandidates = m;
		p->frame = frame+1;
		p->tests = r->addr + testsOff;
		p->numTests = numTests;
		streamCall(sceneDispatchCB, &d, sizeof(d));
		sceneFrameDispatch[vkGlobals.frame] = frame+1;
		sceneDispatched = m > 0;
		if(number)
			*number = frame+1;
	}else if(numCopies){
		// the tables still change
		SceneDispatch d = {};
		d.ring = r->buf;
		d.dev = sceneDev;
		d.copies = sceneFrameCopies;
		d.numCopies = numCopies;
		d.countsOffset = sceneCountOffset;
		d.countsSize = SCENE_INDICES*sizeof(uint32);
		d.numGroups = 0;
		streamCall(sceneCopyCB, &d, sizeof(d));
	}
	if(!sceneDispatched)
		sceneResetDraws();
	if(wasRendering)
		beginRendering();
	return sceneDispatched;
}

const uint32*
sceneFeedback(uint32 *done)
{
	*done = sceneDone;
	if(sceneFeedbackData == nil)
		return nil;
	vmaInvalidateAllocation(vkGlobals.allocator, sceneFeedbackAlloc, 0, VK_WHOLE_SIZE);
	return sceneFeedbackData;
}

static void
drawIndirectCountCB(VkCommandBuffer cmd, const void *data)
{
	const SceneIndirect *d = (const SceneIndirect*)data;
	vkCmdDrawIndexedIndirectCount(cmd, d->buf, d->cmdOffset, d->buf, d->countOffset, d->max,
		sizeof(VkDrawIndexedIndirectCommand));
}

void
sceneDraw(int32 group, Shader *shader)
{
	if(!sceneDispatched || shader == nil)
		return;
	bool32 any = 0;
	for(int32 i = 0; i < sceneNumUsed; i++)
		if((int32)(sceneUsed[i] & (SCENE_VARIANTS-1))>>SCENE_GROUP_SHIFT == group)
			any = 1;
	if(!any)
		return;
	ZoneScopedN("vk sceneDraw");
	// opaque, the texture is the record's, as batchFlush
	Raster *raster = dc->rwStateCache.texstage[0].raster;
	bool32 vertexAlpha = dc->rwStateCache.vertexAlpha;
	VkCullModeFlags cull = dc->curDynState.cullMode;
	int32 cur = dc->curShader;
	uint32 addr[4];
	memcpy(addr, dc->uniformScene.batchAddr, sizeof(addr));
	VkDeviceAddress records = sceneDevAddr + sceneRecordOffset;
	dc->uniformScene.batchAddr[0] = (uint32)records;
	dc->uniformScene.batchAddr[1] = (uint32)(records>>32);
	dc->uniformScene.batchAddr[2] = batchAddr[2];
	dc->uniformScene.batchAddr[3] = batchAddr[3];
	dc->sceneDirty = 1;
	setRasterStage(0, nil);
	setVertexAlpha(0);
	setCurrentShader(shader->id);
	VkDescriptorSet set = rtTextureSet();
	for(int32 i = 0; i < sceneNumUsed; i++){
		uint32 b = sceneUsed[i];
		if((int32)(b & (SCENE_VARIANTS-1))>>SCENE_GROUP_SHIFT != group)
			continue;
		SceneBucket *bk = &sceneBuckets[b/SCENE_VARIANTS];
		dc->curDynState.cullMode = (b & SCENE_CULL_NONE) ? VK_CULL_MODE_NONE : cull;
		setupVertexInputRaw(&bk->layout, bk->vbo, bk->ibo, bk->primType);
		bindPipeline(shader->id);
		flushUniforms();
		// a new recording binds the buffers again
		setupVertexInputRaw(&bk->layout, bk->vbo, bk->ibo, bk->primType);
		if(dc->boundBatchSet != set){
			dc->boundBatchSet = set;
			streamBindSets(pipelineLayout, SET_RT_TEXTURES, 1, &set, 0, nil);
		}
		SceneIndirect ind;
		ind.buf = sceneDev;
		ind.cmdOffset = sceneCmdOffset + (VkDeviceSize)sceneBases[b]*sizeof(VkDrawIndexedIndirectCommand);
		ind.countOffset = sceneCountOffset + (VkDeviceSize)b*sizeof(uint32);
		ind.max = sceneCaps[b];
		streamCall(drawIndirectCountCB, &ind, sizeof(ind));
		dc->curFrameStats.numDraws++;
	}
	dc->curDynState.cullMode = cull;
	setCurrentShader(cur);
	setRasterStage(0, raster);
	setVertexAlpha(vertexAlpha);
	memcpy(dc->uniformScene.batchAddr, addr, sizeof(addr));
	dc->sceneDirty = 1;
}


/*
 * lifetime
 */

static void
createLayouts(void)
{
	VkDescriptorSetLayoutBinding ubinds[NUM_UNIFORM_BINDINGS] = {};
	for(int i = 0; i < NUM_UNIFORM_BINDINGS; i++){
		ubinds[i].binding = i;
		ubinds[i].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
		ubinds[i].descriptorCount = 1;
		ubinds[i].stageFlags = uniformStages();
	}
	VkDescriptorSetLayoutCreateInfo linfo = {};
	linfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
	linfo.bindingCount = NUM_UNIFORM_BINDINGS;
	linfo.pBindings = ubinds;
	vkCreateDescriptorSetLayout(vkGlobals.device, &linfo, nil, &uniformSetLayout);

	VkDescriptorSetLayoutBinding tbinds[NUM_TEXTURE_BINDINGS] = {};
	for(int i = 0; i < NUM_TEXTURE_BINDINGS; i++){
		tbinds[i].binding = i;
		tbinds[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
		tbinds[i].descriptorCount = 1;
		tbinds[i].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
	}
	linfo.bindingCount = NUM_TEXTURE_BINDINGS;
	linfo.pBindings = tbinds;
	vkCreateDescriptorSetLayout(vkGlobals.device, &linfo, nil, &textureSetLayout);

	VkDescriptorSetLayoutBinding mbind = {};
	mbind.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
	mbind.descriptorCount = NUM_MERGE_TEXTURES;
	mbind.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
	linfo.bindingCount = 1;
	linfo.pBindings = &mbind;
	vkCreateDescriptorSetLayout(vkGlobals.device, &linfo, nil, &mergeSetLayout);

	// the reflections' set, empty without ray queries, and the textures' array
	VkDescriptorSetLayout setLayouts[4] = { uniformSetLayout, textureSetLayout };
	VkPipelineLayoutCreateInfo pinfo = {};
	pinfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
	pinfo.setLayoutCount = 2 + rtMainSetLayouts(&setLayouts[2]);
	pinfo.pSetLayouts = setLayouts;
	VkPushConstantRange push = { uniformStages(), 0, sizeof(UniformPush) };
	pinfo.pushConstantRangeCount = 1;
	pinfo.pPushConstantRanges = &push;
	vkCreatePipelineLayout(vkGlobals.device, &pinfo, nil, &pipelineLayout);
	setLayouts[SET_TEXTURES] = mergeSetLayout;
	pinfo.setLayoutCount = 2;
	vkCreatePipelineLayout(vkGlobals.device, &pinfo, nil, &mergePipelineLayout);
}

static void
createUniformRing(void)
{
	VkPhysicalDeviceProperties props;
	vkGetPhysicalDeviceProperties(vkGlobals.physDevice, &props);
	ringAlign = (uint32)props.limits.minUniformBufferOffsetAlignment;
	if(ringAlign < 16) ringAlign = 16;
	maxAnisotropy = props.limits.maxSamplerAnisotropy;

	for(int i = 0; i < vkGlobals.numFrames; i++)
		createRing(&mainUniforms.rings[i], UNIFORM_RING_SIZE);
	mainUniforms.pos = 0;
}

static void
createZeroBuffer(void)
{
	VkBufferCreateInfo bi = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
	bi.size = 16;
	bi.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
	VmaAllocationCreateInfo ai = {};
	ai.usage = VMA_MEMORY_USAGE_AUTO;
	ai.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
	VmaAllocationInfo info;
	vmaCreateBuffer(vkGlobals.allocator, &bi, &ai, &zeroBuffer, &zeroAlloc, &info);
	// what gl gives a disabled attribute
	float32 zero[4] = { 0.0f, 0.0f, 0.0f, 1.0f };
	memcpy(info.pMappedData, zero, 16);
	vmaFlushAllocation(vkGlobals.allocator, zeroAlloc, 0, VK_WHOLE_SIZE);
}

// 1x1 white texture for unbound stages, cleared instead of uploaded
static void
createWhiteTexture(void)
{
	VkImageCreateInfo iinfo = {};
	iinfo.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
	iinfo.imageType = VK_IMAGE_TYPE_2D;
	iinfo.format = VK_FORMAT_R8G8B8A8_UNORM;
	iinfo.extent = { 1, 1, 1 };
	iinfo.mipLevels = 1;
	iinfo.arrayLayers = 1;
	iinfo.samples = VK_SAMPLE_COUNT_1_BIT;
	iinfo.tiling = VK_IMAGE_TILING_OPTIMAL;
	iinfo.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
	iinfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
	VmaAllocationCreateInfo ainfo = {};
	ainfo.usage = VMA_MEMORY_USAGE_AUTO;
	vmaCreateImage(vkGlobals.allocator, &iinfo, &ainfo, &whiteImage, &whiteAlloc, nil);

	VkImageViewCreateInfo vinfo = {};
	vinfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
	vinfo.image = whiteImage;
	vinfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
	vinfo.format = VK_FORMAT_R8G8B8A8_UNORM;
	vinfo.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
	vkCreateImageView(vkGlobals.device, &vinfo, nil, &whiteView);

	VkCommandBuffer cmd = beginOneTimeCmd();
	VkImageMemoryBarrier2 barrier = {};
	barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
	barrier.srcStageMask = VK_PIPELINE_STAGE_2_NONE;
	barrier.dstStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT;
	barrier.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
	barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
	barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
	barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.image = whiteImage;
	barrier.subresourceRange = vinfo.subresourceRange;
	VkDependencyInfo dep = {};
	dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
	dep.imageMemoryBarrierCount = 1;
	dep.pImageMemoryBarriers = &barrier;
	vkCmdPipelineBarrier2(cmd, &dep);

	VkClearColorValue white = {{ 1.0f, 1.0f, 1.0f, 1.0f }};
	vkCmdClearColorImage(cmd, whiteImage, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &white, 1, &vinfo.subresourceRange);

	barrier.srcStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT;
	barrier.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
	barrier.dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
	barrier.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
	barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
	barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	vkCmdPipelineBarrier2(cmd, &dep);
	endOneTimeCmd(cmd);
}

void
openState(void)
{
	assert(vkGlobals.numFrames <= VK_MAX_FRAMES);
	dc->uniforms = &mainUniforms;
	dc->texCombos = mainTexCombos;
	createLayouts();
	createUniformRing();
	createWhiteTexture();
	createZeroBuffer();
	pipelineMapSize = PIPELINE_MAP_SIZE;
	pipelineMap = rwNewT(PipelineEntry, pipelineMapSize, MEMDUR_EVENT | ID_DRIVER);
	memset(pipelineMap, 0, pipelineMapSize*sizeof(PipelineEntry));
	loadPipelineCache();
	openPipelineKeys();
	if(cacheDirty)
		savePipelineCache();
	dc->curColorFormat = vkGlobals.colorFormat;
	dc->curDepthFormat = vkGlobals.depthFormat;
	dc->curSamples = 1;
	resetRenderState();
}

void
dirtyCmdState(void)
{
	dc->lastCmd = VK_NULL_HANDLE;
}

void
invalidateCmdState(void)
{
	// everything recorded so far has finished
	recordSerial++;
	dc->lastCmd = VK_NULL_HANDLE;
}

void
beginFrameState(void)
{
	ZoneScopedN("vk beginFrameState");
	lastFrameStats = dc->curFrameStats;
	dc->curFrameStats = {};
	for(int32 i = 0; i < numParts; i++){
		lastFrameStats.numDraws += parts[i]->context.curFrameStats.numDraws;
		lastFrameStats.numPipelineBinds += parts[i]->context.curFrameStats.numPipelineBinds;
		lastFrameStats.numBatched += parts[i]->context.curFrameStats.numBatched;
	}
	numParts = 0;
	recordSerial++;
	batchNumDraws = 0;
	batchNumLights = 0;
	batchNumCmds = 0;
	beginMergeFrame();
	if(mainContext.batch)
		mainContext.batch->lastNumLights = -1;
	sceneResetDraws();
	sceneFrameDone();
	beginUniformRings(&mainUniforms, UNIFORM_RING_SIZE);
	// the next texture pool is ready before the last one runs out
	if(spareTexPool == VK_NULL_HANDLE && texPoolUsed > SETS_PER_POOL*3/4)
		spareTexPool = createTexPool();
	if(cacheDirty && ++framesSinceSave >= PIPELINE_SAVE_FRAMES)
		savePipelineCache();
	// the offsets point into the previous frame's region
	dc->stateDirty = 1;
	dc->sceneDirty = 1;
	dc->objectDirty = 1;
	dc->userDirty = 1;
	dc->lastObjectValid = 0;
	// the bones binding must always be valid: a zero block for non-skin shaders
	memset(allocUniform(sizeof(UniformBones), &dc->dynOffsets[BINDING_BONES]), 0, sizeof(UniformBones));
	dc->lastCmd = VK_NULL_HANDLE;
}

DrawPart*
openPart(void)
{
	assert(dc == &mainContext);
	beginFrame();
	if(!vkGlobals.frameStarted || numParts >= MAX_DRAW_PARTS)
		return nil;
	DrawPart *part = parts[numParts];
	if(part == nil){
		part = parts[numParts] = new DrawPart();
		part->context.stream = streamCreatePart();
	}
	StreamPart *stream = part->context.stream;
	beginRendering();
	if(!streamOpenPart(stream))
		return nil;
	numParts++;

	// it goes on from the states here with nothing bound
	part->context = mainContext;
	DrawContext *c = &part->context;
	c->stream = stream;
	c->camera = engine->currentCamera;
	c->world = (World*)engine->currentWorld;
	c->partCmd = vkGlobals.cmd;
	c->lastCmd = VK_NULL_HANDLE;
	c->uniforms = &part->uniforms;
	c->texCombos = part->texCombos;
	// not the textures: one the main thread draws to later in the frame may be bound still, and nobody prepared it
	for(int32 i = 0; i < MAXNUMSTAGES; i++)
		c->rwStateCache.texstage[i].raster = nil;
	if(part->batch == nil)
		part->batch = new BatchPass();
	c->batch = part->batch;
	c->batch->shader = -1;
	c->batch->lastNumLights = -1;
	c->stateDirty = 1;
	c->sceneDirty = 1;
	c->objectDirty = 1;
	c->userDirty = 1;
	c->lastObjectValid = 0;
	c->bindSerial = 0;
	c->curFrameStats = {};
	dc = c;
	beginUniformRings(&part->uniforms, PART_UNIFORM_RING_SIZE);
	memset(allocUniform(sizeof(UniformBones), &dc->dynOffsets[BINDING_BONES]), 0, sizeof(UniformBones));
	dc = &mainContext;
	return part;
}

void
putPart(DrawPart *part)
{
	assert(dc == &mainContext);
	beginRendering();
	streamPutPart(part->context.stream);
	// the part leaves its own things bound
	dirtyCmdState();
	resetVertexInput();
}

void
beginPart(DrawPart *part)
{
	part->prev = dc;
	dc = &part->context;
}

void
endPart(DrawPart *part)
{
	assert(dc == &part->context);
	dc = part->prev;
	streamPartDone(part->context.stream);
}

void
setPartWorld(DrawPart *part, World *world)
{
	part->context.world = world;
}

bool32
inPart(void)
{
	return dc->stream != nil || inWorkerList();
}

Camera*
currentCamera(void)
{
	return dc->camera ? dc->camera : engine->currentCamera;
}

World*
currentWorld(void)
{
	return dc->world ? dc->world : (World*)engine->currentWorld;
}

void
preparePartRaster(Raster *raster)
{
	VkRaster *natras = GETVKRASTEREXT(raster);
	natras->useSerial = recordSerial;
	if(natras->image == VK_NULL_HANDLE || natras->layout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)
		return;
	endRendering();
	queueTransitionRaster(raster, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
}

void
closeState(void)
{
	VkDevice dev = vkGlobals.device;
	deviceWaitIdle();
	destroyListCameras();
	savePipelineCache();
	if(keysFile){
		fclose(keysFile);
		keysFile = nil;
	}
	rwFree(pendingRecs);
	pendingRecs = nil;
	numPendingRecs = 0;
	sceneClose();
	destroyBatchBuffer();
	closeMerge();
	destroyPipelines();
	vkDestroyPipelineCache(dev, pipelineCache, nil);
	pipelineCache = VK_NULL_HANDLE;
	for(int32 i = 0; i < numSamplers; i++)
		vkDestroySampler(dev, samplers[i].sampler, nil);
	numSamplers = 0;
	for(int i = 0; i < numTexPools; i++)
		vkDestroyDescriptorPool(dev, texPools[i], nil);
	rwFree(texPools);
	texPools = nil;
	numTexPools = 0;
	texPoolUsed = 0;
	vkDestroyDescriptorPool(dev, spareTexPool, nil);
	spareTexPool = VK_NULL_HANDLE;
	rwFree(texSets);
	texSets = nil;
	texSetEpoch++;
	numTexSets = maxTexSets = 0;
	freeTexSetEntry = -1;
	rwFree(texSetBuckets);
	texSetBuckets = nil;
	numTexSetBuckets = 0;
	rwFree(freeSets);
	freeSets = nil;
	numFreeSets = maxFreeSets = 0;
	memset(rasterCounts, 0, sizeof(rasterCounts));
	dc->boundTexSet = VK_NULL_HANDLE;
	destroyUniformRings(&mainUniforms);
	for(int32 i = 0; i < MAX_DRAW_PARTS; i++)
		if(parts[i]){
			destroyUniformRings(&parts[i]->uniforms);
			streamDestroyPart(parts[i]->context.stream);
			if(parts[i]->batch){
				free(parts[i]->batch->cmds);
				free(parts[i]->batch->draws);
				free(parts[i]->batch->order);
				free(parts[i]->batch->lightSets);
			}
			delete parts[i]->batch;
			delete parts[i];
			parts[i] = nil;
		}
	numParts = 0;
	vmaDestroyBuffer(vkGlobals.allocator, zeroBuffer, zeroAlloc);
	vkDestroyImageView(dev, whiteView, nil);
	vmaDestroyImage(vkGlobals.allocator, whiteImage, whiteAlloc);
	vkDestroyPipelineLayout(dev, pipelineLayout, nil);
	vkDestroyPipelineLayout(dev, mergePipelineLayout, nil);
	vkDestroyDescriptorSetLayout(dev, uniformSetLayout, nil);
	vkDestroyDescriptorSetLayout(dev, textureSetLayout, nil);
	vkDestroyDescriptorSetLayout(dev, mergeSetLayout, nil);
	rtDestroyLayouts();
	dc->lastCmd = VK_NULL_HANDLE;
}

}
}

#endif
