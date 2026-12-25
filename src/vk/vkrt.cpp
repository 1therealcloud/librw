#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
#include <thread>
#include <atomic>
#include <system_error>

#include "../rwbase.h"
#include "../rwerror.h"
#include "../rwplg.h"
#include "../rwrender.h"
#include "../rwengine.h"
#include "../rwpipeline.h"
#include "../rwobjects.h"
#include "../rwanim.h"
#include "../rwplugins.h"
#ifdef RW_VULKAN
#include "rwvk.h"
#include "rwvkpipe.h"
#include "vkdevice.h"
#include "vkstream.h"
#include "vkraster.h"
#include "vkshader.h"
#include "vkstate.h"
#include "vktarget.h"
#include "vkpipe.h"
#include "vkskin.h"
#include "vkrt.h"
#include "vkprofile.h"
#include <tracy/Tracy.hpp>

#define PLUGIN_ID ID_DRIVER

namespace rw {
namespace vk {

#include "shaders/spv/rtskin_comp.spv.inc"
#include "shaders/spv/rtwind_comp.spv.inc"
#include "shaders/spv/rtshadow_vert.spv.inc"
#include "shaders/spv/rttrace_frag.spv.inc"
#include "shaders/spv/rttrace_msaa_frag.spv.inc"
#include "shaders/spv/ssao_frag.spv.inc"
#include "shaders/spv/ssao_msaa_frag.spv.inc"
#include "shaders/spv/gtao_frag.spv.inc"
#include "shaders/spv/gtao_msaa_frag.spv.inc"
#include "shaders/spv/scenedist_frag.spv.inc"
#include "shaders/spv/scenedist_msaa_frag.spv.inc"
#include "shaders/spv/scenelevels_comp.spv.inc"
#include "shaders/spv/scenelevels_msaa_comp.spv.inc"
#include "shaders/spv/occldepth_comp.spv.inc"
#include "shaders/spv/occldepth_msaa_comp.spv.inc"
#include "shaders/spv/rtshadow_lights_frag.spv.inc"
#include "shaders/spv/rtshadow_lights_msaa_frag.spv.inc"
#include "shaders/spv/rtshadow_frag.spv.inc"
#include "shaders/spv/rtshadow_msaa_frag.spv.inc"
#include "shaders/spv/rtshadow_ao_frag.spv.inc"
#include "shaders/spv/rtshadow_ao_msaa_frag.spv.inc"
#include "shaders/spv/clouds_frag.spv.inc"
#include "shaders/spv/clouds_msaa_frag.spv.inc"
#include "shaders/spv/clouds_high_frag.spv.inc"
#include "shaders/spv/clouds_high_msaa_frag.spv.inc"
#include "shaders/spv/cloudsresolve_frag.spv.inc"
#include "shaders/spv/cloudsresolve_msaa_frag.spv.inc"
#include "shaders/spv/cloudsblend_frag.spv.inc"
#include "shaders/spv/cloudshadow_frag.spv.inc"
#include "shaders/spv/rtaccum_comp.spv.inc"
#include "shaders/spv/rtscatter_frag.spv.inc"
#include "shaders/spv/rtscatter_msaa_frag.spv.inc"
#include "shaders/spv/rtlightscatter_frag.spv.inc"
#include "shaders/spv/rtlightscatter_msaa_frag.spv.inc"
#include "shaders/spv/rtwet_frag.spv.inc"
#include "shaders/spv/rtwet_msaa_frag.spv.inc"
#include "shaders/spv/rtwetblend_frag.spv.inc"
#include "shaders/spv/rtwetblend_msaa_frag.spv.inc"

enum {
	TLAS_MIN_INSTANCES = 1024,
	// optimisation: a tlas whose instances keep their blases is updated, built again after this many for its quality
	TLAS_MAX_UPDATES = 30,
	MIN_QUERIES = 256,
	// blas builds of one command share at most this much scratch
	SCRATCH_BATCH = 64*1024*1024,
	MIN_HOST_SIZE = 1024*1024,
	HOST_ALIGN = 256,
	SKIN_GROUP_SIZE = 64,	// local_size_x of rtskin.comp
	WIND_GROUP_SIZE = 64,	// local_size_x of rtwind.comp
	ACCUM_GROUP_SIZE = 8,	// local_size_x and y of rtaccum.comp
	// the scene copy's levels, its hierarchical depth from 2 up to 256 pixels a texel. keep in sync with scenelevels.comp
	SCENE_LEVELS = 8,
	// scenelevels.comp's: a group makes the levels up to this of a tile of 64 pixels
	LEVELS_TILE_LEVELS = 6,
	// scenelevels.comp's sets of a frame, for a few copies
	MAX_LEVEL_SETS = 4,
	// a wind atomic's blas outlives its last add by this many frames
	WIND_KEEP_FRAMES = 300,
	// sets of the shadow passes of a frame, a few per camera
	MAX_SHADOW_SETS = 16,
	// color formats, sample counts and kinds the blends have a pipeline for
	MAX_SHADOW_PIPES = 24,
	NUM_LIGHT_STAGES = 3,	// keep in sync with rtshadow.frag
	// textures of alpha tested casters, and of everything the reflections hit
	MAX_TEXTURES = 16384,
	NO_TEXTURE = 0xFFFFFFFF,
	// the stage's other resources: the passes' and the render state's sets
	TEXTURE_HEADROOM = 16,
	// the batched draws' samplers (vkstate.cpp), next to the textures
	BATCH_SAMPLERS = 64,
	// a vertex attribute a geometry doesn't have, for the shaders
	NO_ATTRIB = 0xFFFFFFFF,
	// RtHitGeometry's flags, keep in sync with rtgeometry.glsl
	GEOMETRY_ALPHA = 1,
	// their mip that the rays test is about this big
	ALPHA_TEST_SIZE = 64,

	SHADOW_BINDING_TLAS = 0,
	SHADOW_BINDING_DEPTH = 1,
	SHADOW_BINDING_GEOMETRIES = 2,
	SHADOW_BINDING_TRACE = 3,
	SHADOW_BINDING_SAMPLER = 4,
	SHADOW_BINDING_LIGHT = 5,
	SHADOW_BINDING_NOISE = 6,
	SHADOW_BINDING_HIST_TRACE = 7,	// rtaccum.comp's last frame
	SHADOW_BINDING_HIST_LIGHT = 8,
	SHADOW_BINDING_CLOUD_SHADOW = 9,	// cloudshadow.frag's
	SHADOW_BINDING_HAZE = 10,	// rtlightscatter.frag's
	NUM_SHADOW_BINDINGS = 11,
	// what rtscatter.frag adds, its RtShadowPush stage
	SCATTER_SUN = 1,
	SCATTER_LIGHTS = 2,
	// rtaccum.comp's set: the SHADOW_BINDING_ it reads and the history it writes
	ACCUM_BINDING_OUT_TRACE = 11,
	ACCUM_BINDING_OUT_LIGHT = 12,
	NUM_ACCUM_BINDINGS = 6,

	// the reflections' set of the render state's pipeline layout and the wet pass's, keep in sync with rtreflect.glsl
	REFLECT_BINDING_TLAS = 0,
	REFLECT_BINDING_GEOMETRIES = 1,
	REFLECT_BINDING_SAMPLER = 2,
	REFLECT_BINDING_PARAMS = 3,
	NUM_REFLECT_BINDINGS = 4,
	// a frame's builds' sets of them
	MAX_REFLECT_SETS = 4,

	// the clouds' noise, a tile of it on each side
	CLOUD_NOISE_SIZE = 64,
	// the clouds' shadow below them, a tile of the noise on each side. keep in sync with cloudshadow.glsl
	CLOUD_SHADOW_SIZE = 512,
	// the skinned instances' bounds the trace tests its short rays against, with more it traces them everywhere.
	// keep in sync with rttrace.frag
	MAX_SKIN_BOUNDS = 32,
	// the cameras of a frame that get the bounds near them, the others get all of them
	MAX_VIEW_BOUNDS = 4
};

// a skinned instance's bounds that every ray reaches
static const float32 SKIN_BOUND_ALL = 1.0e18f;
// the farthest depth short of the sky's 1, in float and in 24 bits
static const float32 MAX_SCENE_DEPTH = 0.99999994f;
static const VkBuildAccelerationStructureFlagsKHR TLAS_FLAGS = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR |
	VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;
// the clouds' shadow, how much of the sun gets through
static const VkFormat CLOUD_SHADOW_FORMAT = VK_FORMAT_R16_SFLOAT;

// the clouds' drift wraps at this, keep in sync with clouds.frag
static const float32 CLOUD_TILE = 6000.0f;

// how the passes' pipelines blend onto their target
enum PassBlend
{
	BLEND_NONE,
	BLEND_SHADOW,	// what's there scaled by the alpha and lit by the colour
	BLEND_OVER	// premultiplied, what's there scaled by the alpha
};

// the blends' pipelines
enum ShadowPipeKind
{
	PIPE_SHADOW,
	PIPE_LIGHTS,	// with the ray traced lights' image
	PIPE_CLOUDS,
	PIPE_SCATTER,	// the light the air scatters, the sun's and the lights', added
	PIPE_WET,	// the wet ground's reflection, over what's there
	PIPE_AO	// optimisation: the screen space occlusion alone, without the sun, the clouds and the lights
};

// how far it is lit, the distance and how unoccluded, per 2x2 pixels
static const VkFormat TRACE_FORMAT = VK_FORMAT_R16G16B16A16_SFLOAT;
// the lights' colour that reaches them
static const VkFormat LIGHT_FORMAT = VK_FORMAT_R16G16B16A16_SFLOAT;
// the light the air round the lights scatters, before it saturates
static const VkFormat HAZE_FORMAT = VK_FORMAT_R16G16B16A16_SFLOAT;
// the scene copy's colour if the camera's format can't be blitted into or filtered, its depth levels'
// (scenelevels.comp's rg32f: half floats step by several units far away), and the distance alone's
static const VkFormat SCENE_COLOR_FALLBACK = VK_FORMAT_R16G16B16A16_SFLOAT;
static const VkFormat SCENE_LEVELS_FORMAT = VK_FORMAT_R32G32_SFLOAT;
static const VkFormat DIST_FORMAT = VK_FORMAT_R16_SFLOAT;

static const uint32 ID_RTSKIN = MAKEPLUGINID(VEND_DRIVER, PLATFORM_VULKAN);

enum {
	BUFFER_DEVICE,
	BUFFER_HOST,	// written by the cpu, read by the gpu over the bus
	BUFFER_MAPPED	// written once by the cpu, device memory if it can be mapped
};

struct RtBuffer
{
	VkBuffer buf;
	VmaAllocation alloc;
	VkDeviceAddress address;
	uint8 *data;	// mapped, host buffers only
	VkDeviceSize size;
};

struct RtAs
{
	VkAccelerationStructureKHR as;
	RtBuffer buf;
	VkDeviceAddress address;	// what instances reference
};

enum {
	BLAS_BUILT,	// or will be before the tlas reads it
	BLAS_EMPTY	// nothing casts a shadow
};

enum {
	CAST_NONE,
	CAST_OPAQUE,
	CAST_ALPHA	// the rays test the texture's alpha
};

// a mesh that casts shadows
struct RtGeometry
{
	uint32 numTriangles;
	uint32 indexOffset;	// bytes
	int32 mesh;
	bool32 alpha;
};

struct RtBlas
{
	RtAs as;
	int32 state;
	// waiting for its compacted size, -1 for none
	int32 queryFrame;
	int32 query;
	// with alpha tested meshes, or reflections, the triangles stay for the shadow pass and the reflections
	RtBuffer indices;
	RtGeometry *geometries;
	int32 numGeometries;
	bool32 alpha;	// has alpha tested meshes
	// its geometries in the table of the build tableSerial, shared by its instances that have the same
	uint32 tableSerial;
	uint32 tableIndex;
};

// a skinned atomic, or one swayed by the wind
struct RtSkin
{
	// made for this header with this vertex buffer, wind ones for the header's rtId
	InstanceDataHeader *header;
	uint32 rtSerial;
	uint32 numVertices;
	// in words for the shader
	uint32 stride;
	uint32 posOffset;
	uint32 weightOffset;
	uint32 indexOffset;
	uint32 colorOffset;
	RtBuffer positions;	// float3 per vertex, written by rtskin.comp or rtwind.comp
	RtBuffer indices;	// triangle lists of the meshes that cast shadows, host written once
	RtGeometry *geometries;
	int32 numGeometries;	// 0 when nothing casts a shadow
	bool32 alpha;
	RtAs as;
	VkBuildAccelerationStructureFlagsKHR buildFlags;
	VkDeviceSize buildScratch;
	VkDeviceSize updateScratch;
	bool32 built;
	// of the frame it was added to
	uint32 addSerial;
	int32 firstBone;
	int32 numBones;
	// wind: its atomic, the frame's u_pipeWind and where it is in windSkins
	bool32 wind;
	Atomic *atomic;
	float32 windParams[4];
	int32 windIndex;
	uint32 windSerial;	// rtSerial of the vertex buffer it was last swayed from
	// its bind pose's bounds, a sphere, the radius under 0 without the cpu's copy of the vertices
	float32 bound[4];
};

// keep in sync with rtskin.comp
struct RtSkinPush
{
	VkDeviceAddress src;
	VkDeviceAddress bones;
	VkDeviceAddress dst;
	uint32 stride;
	uint32 posOffset;
	uint32 weightOffset;
	uint32 indexOffset;
	uint32 numVertices;
};

// keep in sync with rtwind.comp
struct RtWindPush
{
	VkDeviceAddress src;
	VkDeviceAddress dst;
	float32 wind[4];
	uint32 stride;
	uint32 posOffset;
	uint32 colorOffset;
	uint32 numVertices;
};

// keep in sync with rtcommon.glsl
struct RtShadowPush
{
	float32 invViewProj[16];	// gl's clip space to the world, relative to the camera
	float32 camPos[4];	// w the casters' range
	float32 sun[4];
	float32 pixelToNdc[4];
	int32 rect[4];
	float32 ao[4];	// strength, radius, range, pixels per unit at a distance of 1
	uint32 lights[2];	// the RtLights' address
	uint32 numLights;
	uint32 stage;	// the lights' blend's, rtscatter.frag's SCATTER_ bits
	float32 clouds[4];	// the cloud layer's drift, its bottom, its thickness
	float32 cloudCover[4];	// its coverage, 0 without it, how dark its shadow
	float32 sky[4];	// how dark where the sky's hidden, how far its rays look
	float32 skyTint[4];	// the sky's colour at a brightness of 1, how much it tints the sun's shadows
	float32 frame[4];	// the frame's number, the sun's radius (its tangent), the lights', how far the air scatters
	float32 scatter[4];	// the sun's colour the air scatters, how dense the air is
};

// rtaccum.comp's, the same as RtShadowPush up to rect. keep in sync with rtcommon.glsl
struct RtAccumPush
{
	float32 invViewProj[16];
	float32 camPos[4];
	float32 sun[4];
	float32 pixelToNdc[4];
	int32 rect[4];
	float32 reproject[16];	// relative to the camera's last position to its gl clip space then
	float32 camDelta[4];	// the camera's position relative to its last one, 0 without a history
	float32 accum[4];	// how much of this frame goes in: the sun's and the clouds', the lights', the occlusion's
};

// what the rays read where they hit, keep in sync with rtgeometry.glsl
struct RtHitGeometry
{
	VkDeviceAddress indices;
	VkDeviceAddress vertices;
	uint32 stride;	// in floats
	uint32 uvOffset;	// NO_ATTRIB without them
	uint32 texture;
	float32 lod;
	uint32 colorOffset;	// the prelight's
	uint32 normalOffset;
	uint32 color;	// the material's, rgba8
	uint32 flags;	// GEOMETRY_ALPHA
};

// a mesh's material as it was added, the vehicles' colours are set only while they're drawn
struct RtMeshInfo
{
	uint32 color;
	uint32 texture;
};

// rtSetReflections's, keep in sync with rtreflect.glsl
struct RtReflectBlock
{
	float32 skyTop[4];
	float32 skyBottom[4];
	float32 ambient[4];
	float32 sunColor[4];
	float32 toSun[4];
	float32 fog[4];	// its colour, a its start
	float32 range[4];	// the fog's end, how far the rays look
};

struct RtShadowPipe
{
	VkFormat format;
	VkFormat depthFormat;	// tested against, undefined for none
	uint32 samples;
	int32 kind;
	VkPipeline pipeline;
};

struct RtTlas
{
	RtAs as;
	uint32 maxInstances;
	VkDeviceSize scratchSize;	// for maxInstances, a build's or an update's
	// the blases of the last build's instances, none before it
	uint64 *refs;
	uint32 numRefs;
	bool32 built;
	int32 numUpdates;	// since that build
};

struct RtFrame
{
	RtTlas tlas;
	// instances, bone matrices and blas indices of the frame's builds
	RtBuffer host;
	VkDeviceSize hostPos;
	RtBuffer scratch;
	// compacted sizes of the blases the frame built
	VkQueryPool queries;
	int32 maxQueries;
	int32 numQueries;
	RtBlas **queried;	// per query, nil when the blas went away
	uint32 serial;	// frameSerial of its last build
	VkDescriptorPool shadowPool;	// sets of the shadow passes, reset with the frame
	// the geometries of the last build's instances, the alpha tested ones' or with reflections all of them
	VkBuffer geometryBuf;
	VkDeviceSize geometryPos;
	// the skinned instances' bounds and the lights of the last build
	VkDeviceAddress lightAddress;
	VkDeviceSize lightPos;
	int32 numLights;
	bool32 haze;	// any of them makes the air glow
	// rtRenderShadows's copies of them, with only the bounds near its camera
	VkDeviceSize viewBoundsPos;
	int32 numViewBounds;
	VkDeviceSize geometrySize;
	// the reflections' set of the last build, reset with the frame
	VkDescriptorPool reflectPool;
	VkDescriptorSet reflectSet;
	uint32 reflectSerial;	// frameSerial of it
};

struct RtInstance
{
	VkTransformMatrixKHR transform;
	InstanceDataHeader *header;	// rigid
	RtSkin *skin;	// skinned
	int32 firstMesh;	// its meshes' materials in meshInfos, -1 without reflections
};

static RtFrame rtFrames[VK_MAX_FRAMES];
static VkDescriptorSetLayout shadowSetLayout;
static VkPipelineLayout shadowLayout;
static VkSampler shadowSampler;
static VkSampler alphaSampler;
static VkShaderModule shadowVert;
static VkShaderModule traceFrag;
static VkShaderModule traceFragMsaa;
static VkShaderModule shadowFrag;
static VkShaderModule shadowFragMsaa;
static VkShaderModule shadowFragLights;
static VkShaderModule shadowFragLightsMsaa;
static VkShaderModule shadowFragAo[2];	// single sampled and multisampled depth
static VkShaderModule ssaoFrags[2][2];	// per SsaoMode, single sampled and multisampled depth
static VkPipeline tracePipes[2];	// single sampled and multisampled depth
static VkPipeline ssaoPipes[2][2];
static VkShaderModule cloudFrags[2][2];	// low and high, single sampled and multisampled depth
static VkShaderModule cloudBlendFrag;
static VkPipeline cloudPipes[2][2];
static VkShaderModule cloudResolveFrags[2];	// single sampled and multisampled depth
static VkPipeline cloudResolvePipes[2];
static VkShaderModule cloudShadowFrag;
static VkPipeline cloudShadowPipe;
static VkDescriptorSetLayout accumSetLayout;
static VkPipelineLayout accumLayout;
static VkPipeline accumPipeline;
static VkShaderModule scatterFrags[2];
static VkShaderModule lightScatterFrags[2];	// single sampled and multisampled depth
static VkPipeline hazePipes[2];
// single sampled and multisampled depth: the distance alone
static VkShaderModule sceneDistFrags[2];
static VkPipeline sceneDistPipes[2];
// the scene copy's colour and its depth's levels, made on its first frame and resized with the camera
static Raster *sceneRaster;
static Raster *levelsRaster;
// the camera's colour format the copy's was picked for, and that
static VkFormat sceneSrcFormat;
static VkFormat sceneColorFormat;
// the views of the levels and the image they're of, and scenelevels.comp's. a pool of sets per frame,
// emptied by the frame's first copy
struct SceneLevels
{
	VkImage image;
	int32 numLevels;
	VkImageView views[SCENE_LEVELS];
};
// keep in sync with scenelevels.comp
struct LevelsPush
{
	float32 invViewProj[16];
	float32 pixelToNdc[4];
	int32 rect[4];
	int32 numLevels;
};
static SceneLevels sceneLevels;
static VkDescriptorSetLayout levelsSetLayout;
// single sampled and multisampled depth
static VkPipelineLayout levelsLayouts[2];
static VkPipeline levelsPipelines[2];
// scenelevels.comp's count of its groups done, zeroed before the first
static VkBuffer levelsCounter;
static VmaAllocation levelsCounterAlloc;
static bool32 levelsCounterZeroed;
static VkDescriptorPool levelsPools[VK_MAX_FRAMES];
static uint32 levelsSerials[VK_MAX_FRAMES];	// frameSerial of the pool's last frame
static bool32 levelsFailed;	// not tried again until the passes open again
// the scene's distance alone, sceneDistance's, and the frame and camera it's of
static Raster *distRaster;
static uint32 distSerial;
static Camera *distCam;
static void closeSceneLevels(void);
static void closeOcclusion(void);
static void occlusionNewFrame(void);
// the passes over the camera's depth, the ray traced ones too with ray queries
static bool32 passesOpen;
static RtShadowPipe shadowPipes[MAX_SHADOW_PIPES];
static int32 numShadowPipes;
// the reflections' set: made with the render state's layouts, before openRt
static VkDescriptorSetLayout reflectSetLayout;
static VkSampler reflectSampler;
// the wet ground's passes: the shadow passes' sets, the textures and the reflections'
static VkPipelineLayout wetLayout;
static VkShaderModule wetFrags[2];	// single sampled and multisampled depth
static VkShaderModule wetBlendFrags[2];
static VkPipeline wetPipes[2];
// as rtSetReflections set them, off without
static bool32 reflectOn;
static RtReflectBlock reflectBlock;

// the half resolution trace, grown as needed
struct RtImage
{
	VkImage image;
	VmaAllocation alloc;
	VkImageView view;
	VkExtent2D extent;
};
static RtImage traceImage;
static VkImageLayout traceLayout;
// the ray traced pass's second target
static RtImage lightImage;
static VkImageLayout lightLayout;
// rtlightscatter.frag's, the lights' haze at half resolution that rtscatter.frag upsamples
static RtImage hazeImage;
static VkImageLayout hazeLayout;
// rtaccum.comp's, the ray traced pass gathered over the frames: this frame's and the last's, they take turns
static RtImage histTrace[2];
static RtImage histLight[2];
static VkImageLayout histTraceLayout[2];
static VkImageLayout histLightLayout[2];
static int32 histCur;	// the last frame's
static uint32 histSerial;	// frameSerial of the last frame's
static double histViewProj[16];	// the last frame's camera, without its position
static float32 histCamPos[3];
static uint32 histStillFrames;	// the camera's frames in the same place and view
static int32 histRect[4];
static bool32 histValid;
// the camera's this frame, setShadowPush's
static double shadowViewProj[16];
// the clouds' noise, made on their first frame
static RtImage noiseImage;
// the clouds' shadow below them, cloudshadow.frag's, and what it was marched for
static RtImage cloudShadowImage;
static VkImageLayout cloudShadowLayout;
static float32 cloudShadowKey[6];
static VkImageView cloudShadowNoise;
// its shape on the cpu, to see how much of the sun gets through
static uint8 *cloudShape;
// the layer as set this frame, the coverage at most 1
static CloudParams cloudLayer;
static bool32 cloudLayerSet;
static float32 cloudDrift[2];	// wrapped where the noise repeats
// the layer at half resolution, this frame's and the last's, they take turns. cloudsresolve.frag reprojects the last
static RtImage cloudHist[2];
static VkImageLayout cloudHistLayout[2];
static int32 cloudHistCur;	// the last frame's
static uint32 cloudHistSerial;
static Camera *cloudHistCam;
static double cloudHistViewProj[16];	// without its position
static float32 cloudHistCamPos[3];	// drifted with the clouds
static int32 cloudHistRect[4];
static bool32 cloudHistHigh;
static bool32 cloudHistValid;
// bound in the noise's place until the clouds make it
static RtImage blankVolume;
static bool32 createVolume(RtImage *img, uint32 n, const uint8 *texels);
static VkSampler linearSampler;
static VkSampler noiseSampler;

// textures of alpha tested casters and of what the reflections hit, a slot per raster from its first use until it
// goes away. the layout is made with the render state's
static VkDescriptorSetLayout textureSetLayout;
static VkDescriptorPool texturePool;
static VkDescriptorSet textureSet;
static uint32 maxTextures;
static uint32 nextSlot;
static uint32 *freeSlots;
static uint32 numFreeSlots;
static uint32 rtEpoch;	// slots of rasters from before openRt are gone
static uint32 rtSlotsFreed;	// for rtTextureSerial
static VkPipelineLayout skinLayout;
static VkPipeline skinPipeline;
static VkPipelineLayout windLayout;
static VkPipeline windPipeline;
static VkDeviceSize scratchAlign;
static int32 skinOffset;	// RtSkin* of an atomic

static uint32 frameSerial;	// bumped by every frame
static uint32 builtSerial;	// frame of the last build
static uint32 addSerial;	// bumped by rtBeginFrame
static uint32 headerSerial;
static float32 sunDir[4];	// as rtSetSun gave it
static float32 sunRange;
static float32 aoParams[4];	// as rtSetAo gave them
static float32 skyParams[4];	// as rtSetSky gave them
static float32 skyTint[4] = { 1.0f, 1.0f, 1.0f, 0.0f };	// as rtSetSkyTint gave it
static float32 softness[2];	// as rtSetSoftness gave it
static float32 scatterParams[4];	// as rtSetScatter gave them
static float32 scatterLength;
static RtLight lights[RT_MAX_LIGHTS];	// as rtSetLights gave them
static int32 numLights;

// what was added since rtBeginFrame
static RtInstance *instances;
static int32 numInstances, maxInstances;
static RtSkin **skins;	// each once
// the added meshes' materials, with reflections
static RtMeshInfo *meshInfos;
static int32 numMeshInfos, maxMeshInfos;
static uint32 tableSerial;	// bumped by every build
static int32 numSkins, maxSkins;
// every wind one that has a blas, to drop those not added for a while
static RtSkin **windSkins;
static int32 numWindSkins, maxWindSkins;
static Matrix *bones;
static int32 numBones, maxBones;
// the skinned instances' bounds in the world, spheres
static float32 (*skinBounds)[4];
static int32 numSkinBounds, maxSkinBounds;
static void writeLightBlock(RtFrame *f, VkDeviceSize pos, const float32 *cam);
static VkDeviceSize lightBlockSize(void);
// of a build
static InstanceDataHeader **newHeaders;
static int32 maxNewHeaders;
// optimisation: a build's instances and geometry table are put together in cached memory and copied to the host
// buffer at once, that one is write combined and the table's sharing reads its rows back
static VkAccelerationStructureInstanceKHR *buildInstances;
static int32 maxBuildInstances;
static RtHitGeometry *buildTable;
static uint32 maxBuildTable;

static VkDeviceSize
alignSize(VkDeviceSize size, VkDeviceSize align)
{
	return (size + align-1)/align*align;
}

/*
 * buffers and acceleration structures
 */

static bool32
createRtBuffer(RtBuffer *b, VkDeviceSize size, VkBufferUsageFlags usage, int32 kind, VkDeviceSize align)
{
	VkBufferCreateInfo info = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
	info.size = size ? size : 4;
	info.usage = usage;
	// the clouds' volumes are made with these too, without ray queries the allocator has no addresses
	if(vkGlobals.rayQuery)
		info.usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
	info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
	VmaAllocationCreateInfo ainfo = {};
	ainfo.usage = kind == BUFFER_HOST ? VMA_MEMORY_USAGE_AUTO : VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
	if(kind != BUFFER_DEVICE)
		ainfo.flags = VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT;
	VmaAllocationInfo allocInfo;
	if(vmaCreateBufferWithAlignment(vkGlobals.allocator, &info, &ainfo, align,
	                                &b->buf, &b->alloc, &allocInfo) != VK_SUCCESS){
		memset(b, 0, sizeof(*b));
		return 0;
	}
	b->data = (uint8*)allocInfo.pMappedData;
	b->size = info.size;
	b->address = 0;
	if(info.usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT){
		VkBufferDeviceAddressInfo dinfo = { VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO };
		dinfo.buffer = b->buf;
		b->address = vkGetBufferDeviceAddress(vkGlobals.device, &dinfo);
	}
	return 1;
}

static void
destroyRtBuffer(RtBuffer *b)
{
	if(b->buf)
		vmaDestroyBuffer(vkGlobals.allocator, b->buf, b->alloc);
	memset(b, 0, sizeof(*b));
}

static void
destroyRtBufferCB(void *arg)
{
	destroyRtBuffer((RtBuffer*)arg);
	rwFree(arg);
}

// the gpu may still read it this frame
static void
retireRtBuffer(RtBuffer *b)
{
	// device is gone after Engine::stop, it took the buffer with it
	if(b->buf && vkGlobals.device){
		RtBuffer *old = rwNewT(RtBuffer, 1, MEMDUR_EVENT | ID_DRIVER);
		*old = *b;
		deferDestroy(destroyRtBufferCB, old);
	}
	memset(b, 0, sizeof(*b));
}

static bool32
createAs(RtAs *a, VkAccelerationStructureTypeKHR type, VkDeviceSize size)
{
	if(!createRtBuffer(&a->buf, size, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR, BUFFER_DEVICE, 256)){
		memset(a, 0, sizeof(*a));
		return 0;
	}
	VkAccelerationStructureCreateInfoKHR info = { VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR };
	info.buffer = a->buf.buf;
	info.size = size;
	info.type = type;
	if(vkCreateAccelerationStructureKHR(vkGlobals.device, &info, nil, &a->as) != VK_SUCCESS){
		destroyRtBuffer(&a->buf);
		memset(a, 0, sizeof(*a));
		return 0;
	}
	VkAccelerationStructureDeviceAddressInfoKHR dinfo = { VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR };
	dinfo.accelerationStructure = a->as;
	a->address = vkGetAccelerationStructureDeviceAddressKHR(vkGlobals.device, &dinfo);
	return 1;
}

static void
destroyAs(RtAs *a)
{
	if(a->as)
		vkDestroyAccelerationStructureKHR(vkGlobals.device, a->as, nil);
	destroyRtBuffer(&a->buf);
	memset(a, 0, sizeof(*a));
}

static void
destroyAsCB(void *arg)
{
	destroyAs((RtAs*)arg);
	rwFree(arg);
}

static void
retireAs(RtAs *a)
{
	if(a->as && vkGlobals.device){
		RtAs *old = rwNewT(RtAs, 1, MEMDUR_EVENT | ID_DRIVER);
		*old = *a;
		deferDestroy(destroyAsCB, old);
	}
	memset(a, 0, sizeof(*a));
}

static void
memoryBarrier(VkCommandBuffer cmd, VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess,
	VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess)
{
	VkMemoryBarrier2 mem = { VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
	mem.srcStageMask = srcStage;
	mem.srcAccessMask = srcAccess;
	mem.dstStageMask = dstStage;
	mem.dstAccessMask = dstAccess;
	VkDependencyInfo dep = { VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
	dep.memoryBarrierCount = 1;
	dep.pMemoryBarriers = &mem;
	vkCmdPipelineBarrier2(cmd, &dep);
}

// a colour image's levels' transition with explicit masks
static void
levelsBarrier(VkCommandBuffer cmd, VkImage image, uint32 base, uint32 count, VkImageLayout oldLayout,
	VkImageLayout newLayout, VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess, VkPipelineStageFlags2 dstStage,
	VkAccessFlags2 dstAccess)
{
	VkImageMemoryBarrier2 b = { VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2 };
	b.srcStageMask = srcStage;
	b.srcAccessMask = srcAccess;
	b.dstStageMask = dstStage;
	b.dstAccessMask = dstAccess;
	b.oldLayout = oldLayout;
	b.newLayout = newLayout;
	b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	b.image = image;
	b.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
	b.subresourceRange.baseMipLevel = base;
	b.subresourceRange.levelCount = count;
	b.subresourceRange.layerCount = 1;
	VkDependencyInfo dep = { VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
	dep.imageMemoryBarrierCount = 1;
	dep.pImageMemoryBarriers = &b;
	vkCmdPipelineBarrier2(cmd, &dep);
}

// a colour image's transition with explicit masks, for what transitionImage's miss
static void
imageBarrier(VkCommandBuffer cmd, VkImage image, VkImageLayout oldLayout, VkImageLayout newLayout,
	VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess, VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess)
{
	VkImageMemoryBarrier2 b = { VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2 };
	b.srcStageMask = srcStage;
	b.srcAccessMask = srcAccess;
	b.dstStageMask = dstStage;
	b.dstAccessMask = dstAccess;
	b.oldLayout = oldLayout;
	b.newLayout = newLayout;
	b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	b.image = image;
	b.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
	b.subresourceRange.levelCount = 1;
	b.subresourceRange.layerCount = 1;
	VkDependencyInfo dep = { VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
	dep.imageMemoryBarrierCount = 1;
	dep.pImageMemoryBarriers = &b;
	vkCmdPipelineBarrier2(cmd, &dep);
}

/*
 * geometry
 */

static AttribDesc*
findAttrib(InstanceDataHeader *header, uint32 index)
{
	for(int32 i = 0; i < header->numAttribs; i++)
		if(header->attribDesc[i].index == index)
			return &header->attribDesc[i];
	return nil;
}

// glass casts nothing. the rays test the alpha of textures that have it, unless it's never under half
static int32
casterType(InstanceDataHeader *header, Material *m)
{
	if(m->color.alpha != 0xFF)
		return CAST_NONE;
	Raster *r = m->texture ? m->texture->raster : nil;
	if(r == nil)
		return CAST_OPAQUE;
	VkRaster *natras = GETVKRASTEREXT(r);
	if(!natras->hasAlpha || natras->solidAlpha)
		return CAST_OPAQUE;
	AttribDesc *uv = findAttrib(header, ATTRIB_TEXCOORDS0);
	return uv && uv->format == VK_FORMAT_R32G32_SFLOAT ? CAST_ALPHA : CAST_NONE;
}

static uint32
maxMeshIndices(InstanceDataHeader *header, InstanceData *inst)
{
	if(header->primType == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP)
		return inst->numIndex > 2 ? (inst->numIndex-2)*3 : 0;
	return inst->numIndex/3*3;
}

// the mesh as a triangle list without degenerates, returns the number of triangles
static uint32
meshTriangles(InstanceDataHeader *header, InstanceData *inst, uint16 *out)
{
	uint16 *idx = (uint16*)((uint8*)header->indexBuffer + inst->offset);
	bool32 strip = header->primType == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
	uint32 numTris = maxMeshIndices(header, inst)/3;
	uint32 n = 0;
	for(uint32 i = 0; i < numTris; i++){
		uint16 *t = strip ? &idx[i] : &idx[i*3];
		if(t[0] == t[1] || t[1] == t[2] || t[0] == t[2])
			continue;
		if(t[0] >= header->totalNumVertex || t[1] >= header->totalNumVertex || t[2] >= header->totalNumVertex)
			continue;
		out[n*3] = t[0];
		out[n*3+1] = t[1];
		out[n*3+2] = t[2];
		n++;
	}
	return n;
}

static void
setTriangles(VkAccelerationStructureGeometryKHR *g, VkDeviceAddress vertices, uint32 stride,
	uint32 numVertices, VkDeviceAddress indices, bool32 alpha)
{
	memset(g, 0, sizeof(*g));
	g->sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
	g->geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
	// optimisation: alpha tested ones may be tested twice, the test gives the same answer and the rays stop at
	// the first hit. guaranteeing once keeps the builder from splitting big triangles, as palm leaves are,
	// so their boxes are loose and the rays test far more of them
	g->flags = alpha ? 0 : VK_GEOMETRY_OPAQUE_BIT_KHR;
	VkAccelerationStructureGeometryTrianglesDataKHR *t = &g->geometry.triangles;
	t->sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
	t->vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
	t->vertexData.deviceAddress = vertices;
	t->vertexStride = stride;
	t->maxVertex = numVertices-1;
	t->indexType = VK_INDEX_TYPE_UINT16;
	t->indexData.deviceAddress = indices;
}

static void
setTransform(VkTransformMatrixKHR *t, Matrix *m)
{
	t->matrix[0][0] = m->right.x;
	t->matrix[0][1] = m->up.x;
	t->matrix[0][2] = m->at.x;
	t->matrix[0][3] = m->pos.x;
	t->matrix[1][0] = m->right.y;
	t->matrix[1][1] = m->up.y;
	t->matrix[1][2] = m->at.y;
	t->matrix[1][3] = m->pos.y;
	t->matrix[2][0] = m->right.z;
	t->matrix[2][1] = m->up.z;
	t->matrix[2][2] = m->at.z;
	t->matrix[2][3] = m->pos.z;
}

/*
 * rigid blases, one per header
 */

static void
destroyBlas(RtBlas *b)
{
	if(b->queryFrame >= 0)
		rtFrames[b->queryFrame].queried[b->query] = nil;
	retireAs(&b->as);
	retireRtBuffer(&b->indices);
	rwFree(b->geometries);
	rwFree(b);
}

void
rtInitHeader(InstanceDataHeader *header)
{
	getVkHeader(header)->blas = nil;
	getVkHeader(header)->rtSerial = ++headerSerial;
	getVkHeader(header)->rtId = headerSerial;
}

void
rtReleaseHeader(InstanceDataHeader *header, bool32 moved)
{
	InstanceDataHeaderVk *h = getVkHeader(header);
	// optimisation: the blas has its own copy of the positions and the shadow pass reads
	// the uvs from the current vertex buffer, so a reinstance of only the colours keeps it.
	// the day/night colours reinstance all the buildings at dawn and dusk
	if(h->blas && moved){
		destroyBlas(h->blas);
		h->blas = nil;
	}
	h->rtSerial = ++headerSerial;
}

/*
 * skinned atomics and the ones swayed by the wind
 */

static void
destroySkin(RtSkin *skin)
{
	if(skin->windIndex >= 0){
		RtSkin *last = windSkins[--numWindSkins];
		windSkins[skin->windIndex] = last;
		last->windIndex = skin->windIndex;
	}
	retireRtBuffer(&skin->positions);
	retireRtBuffer(&skin->indices);
	retireAs(&skin->as);
	rwFree(skin->geometries);
	rwFree(skin);
}

static RtSkin*
newSkin(InstanceDataHeader *header)
{
	RtSkin *skin = rwNewT(RtSkin, 1, MEMDUR_EVENT | ID_DRIVER);
	memset(skin, 0, sizeof(*skin));
	skin->header = header;
	skin->numVertices = header->totalNumVertex;
	skin->windIndex = -1;
	AttribDesc *pos = findAttrib(header, ATTRIB_POS);
	skin->stride = pos->stride/4;
	skin->posOffset = pos->offset/4;
	// round its box
	skin->bound[3] = -1.0f;
	if(header->vertexBuffer && header->totalNumVertex){
		float32 *p = (float32*)(header->vertexBuffer + pos->offset);
		float32 lo[3] = { p[0], p[1], p[2] };
		float32 hi[3] = { p[0], p[1], p[2] };
		for(uint32 i = 1; i < header->totalNumVertex; i++){
			p = (float32*)(header->vertexBuffer + pos->offset + i*pos->stride);
			for(int32 j = 0; j < 3; j++){
				lo[j] = p[j] < lo[j] ? p[j] : lo[j];
				hi[j] = p[j] > hi[j] ? p[j] : hi[j];
			}
		}
		float32 r = 0.0f;
		for(int32 j = 0; j < 3; j++){
			skin->bound[j] = (lo[j] + hi[j])*0.5f;
			r += (hi[j] - lo[j])*(hi[j] - lo[j]);
		}
		skin->bound[3] = sqrtf(r)*0.5f;
	}
	return skin;
}

// the casters' indices, the positions the shader writes and the blas.
// numGeometries stays 0 if nothing casts a shadow or it failed
static void
initSkinBlas(RtSkin *skin, VkBuildAccelerationStructureFlagsKHR flags)
{
	InstanceDataHeader *header = skin->header;
	int32 n = 0;
	uint32 numIndices = 0;
	InstanceData *inst = header->inst;
	// each mesh starts 4 aligned, the shadow pass reads words
	for(uint32 i = 0; i < header->numMeshes; i++, inst++)
		if(casterType(header, inst->material) != CAST_NONE){
			numIndices += alignSize(maxMeshIndices(header, inst), 2);
			n++;
		}
	if(n == 0 || numIndices == 0)
		return;

	if(!createRtBuffer(&skin->indices, numIndices*2,
	                   VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR, BUFFER_MAPPED, 4) ||
	   !createRtBuffer(&skin->positions, header->totalNumVertex*12,
	                   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR,
	                   BUFFER_DEVICE, 16)){
		destroyRtBuffer(&skin->indices);
		destroyRtBuffer(&skin->positions);
		return;
	}
	skin->geometries = rwNewT(RtGeometry, n, MEMDUR_EVENT | ID_DRIVER);
	VkAccelerationStructureGeometryKHR *geoms = rwNewT(VkAccelerationStructureGeometryKHR, n, MEMDUR_FUNCTION | ID_DRIVER);
	uint32 *counts = rwNewT(uint32, n, MEMDUR_FUNCTION | ID_DRIVER);
	uint32 offset = 0;
	int32 g = 0;
	inst = header->inst;
	for(uint32 i = 0; i < header->numMeshes; i++, inst++){
		int32 type = casterType(header, inst->material);
		if(type == CAST_NONE)
			continue;
		uint32 nt = meshTriangles(header, inst, (uint16*)(skin->indices.data + offset));
		RtGeometry *rg = &skin->geometries[g];
		rg->numTriangles = nt;
		rg->indexOffset = offset;
		rg->mesh = i;
		rg->alpha = type == CAST_ALPHA;
		if(rg->alpha)
			skin->alpha = 1;
		setTriangles(&geoms[g], skin->positions.address, 12, skin->numVertices, skin->indices.address + offset, rg->alpha);
		counts[g] = nt;
		offset = alignSize(offset + nt*3*2, 4);
		g++;
	}
	vmaFlushAllocation(vkGlobals.allocator, skin->indices.alloc, 0, VK_WHOLE_SIZE);

	VkAccelerationStructureBuildGeometryInfoKHR info = { VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR };
	info.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
	info.flags = flags;
	info.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
	info.geometryCount = n;
	info.pGeometries = geoms;
	VkAccelerationStructureBuildSizesInfoKHR sizes = { VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR };
	vkGetAccelerationStructureBuildSizesKHR(vkGlobals.device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
		&info, counts, &sizes);
	rwFree(counts);
	rwFree(geoms);
	if(!createAs(&skin->as, VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR, sizes.accelerationStructureSize)){
		destroyRtBuffer(&skin->indices);
		destroyRtBuffer(&skin->positions);
		return;
	}
	skin->buildFlags = flags;
	skin->buildScratch = sizes.buildScratchSize;
	skin->updateScratch = sizes.updateScratchSize;
	skin->numGeometries = n;
}

// numGeometries stays 0 if nothing casts a shadow or it failed
static RtSkin*
createSkin(InstanceDataHeader *header)
{
	RtSkin *skin = newSkin(header);
	skin->rtSerial = getVkHeader(header)->rtSerial;
	AttribDesc *weights = findAttrib(header, ATTRIB_WEIGHTS);
	AttribDesc *indices = findAttrib(header, ATTRIB_INDICES);
	if(weights->format != VK_FORMAT_R32G32B32A32_SFLOAT || indices->format != VK_FORMAT_R8G8B8A8_USCALED)
		return skin;
	skin->weightOffset = weights->offset/4;
	skin->indexOffset = indices->offset/4;
	initSkinBlas(skin, VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR |
		VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR);
	return skin;
}

// a vertex with a prelight alpha under 255 sways
static bool32
hasWindMask(InstanceDataHeader *header, AttribDesc *color)
{
	// can't tell without the cpu's copy
	if(header->vertexBuffer == nil)
		return 1;
	uint8 *alpha = header->vertexBuffer + color->offset + 3;
	for(uint32 i = 0; i < header->totalNumVertex; i++, alpha += color->stride)
		if(*alpha != 0xFF)
			return 1;
	return 0;
}

// numGeometries stays 0 if it doesn't sway, nothing casts a shadow or it failed.
// reinstancing only changes the colours, so it keeps it
static RtSkin*
createWindSkin(Atomic *atomic, InstanceDataHeader *header)
{
	RtSkin *skin = newSkin(header);
	skin->rtSerial = getVkHeader(header)->rtId;
	skin->wind = 1;
	skin->atomic = atomic;
	if(numWindSkins >= maxWindSkins){
		maxWindSkins = maxWindSkins ? maxWindSkins*2 : 256;
		windSkins = rwResizeT(RtSkin*, windSkins, maxWindSkins, MEMDUR_EVENT | ID_DRIVER);
	}
	skin->windIndex = numWindSkins;
	windSkins[numWindSkins++] = skin;

	AttribDesc *color = findAttrib(header, ATTRIB_COLOR);
	if(color == nil || color->format != VK_FORMAT_R8G8B8A8_UNORM || !hasWindMask(header, color))
		return skin;
	skin->colorOffset = color->offset/4;
	// optimisation: built once and refitted, the sway is small, so it's built for tracing
	initSkinBlas(skin, VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR |
		VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR);
	return skin;
}

// wind blases not added for a while go, their atomics make them again when they're near
static void
dropOldWindSkins(void)
{
	for(int32 i = numWindSkins-1; i >= 0; i--){
		RtSkin *skin = windSkins[i];
		if(addSerial - skin->addSerial <= WIND_KEEP_FRAMES)
			continue;
		*PLUGINOFFSET(RtSkin*, skin->atomic, skinOffset) = nil;
		destroySkin(skin);
	}
}

static void*
createSkinPlugin(void *object, int32 offset, int32)
{
	*PLUGINOFFSET(RtSkin*, object, offset) = nil;
	return object;
}

static void*
destroySkinPlugin(void *object, int32 offset, int32)
{
	RtSkin **skin = PLUGINOFFSET(RtSkin*, object, offset);
	if(*skin)
		destroySkin(*skin);
	*skin = nil;
	return object;
}

static void*
copySkinPlugin(void *dst, void *src, int32 offset, int32)
{
	// made again for the copy when it's added
	*PLUGINOFFSET(RtSkin*, dst, offset) = nil;
	return dst;
}

void
registerRtPlugin(void)
{
	skinOffset = Atomic::registerPlugin(sizeof(RtSkin*), ID_RTSKIN,
	                                    createSkinPlugin, destroySkinPlugin, copySkinPlugin);
}

/*
 * top level, one per frame in flight
 */

static void
setInstances(VkAccelerationStructureGeometryKHR *g, VkDeviceAddress data)
{
	memset(g, 0, sizeof(*g));
	g->sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
	g->geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
	g->geometry.instances.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
	g->geometry.instances.data.deviceAddress = data;
}

static bool32
createTlas(RtTlas *t, uint32 maxInstances)
{
	VkAccelerationStructureGeometryKHR geo;
	setInstances(&geo, 0);
	VkAccelerationStructureBuildGeometryInfoKHR info = { VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR };
	info.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
	info.flags = TLAS_FLAGS;
	info.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
	info.geometryCount = 1;
	info.pGeometries = &geo;
	VkAccelerationStructureBuildSizesInfoKHR sizes = { VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR };
	vkGetAccelerationStructureBuildSizesKHR(vkGlobals.device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
		&info, &maxInstances, &sizes);
	memset(t, 0, sizeof(*t));
	if(!createAs(&t->as, VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR, sizes.accelerationStructureSize))
		return 0;
	t->maxInstances = maxInstances;
	t->scratchSize = sizes.buildScratchSize > sizes.updateScratchSize ? sizes.buildScratchSize : sizes.updateScratchSize;
	t->refs = rwNewT(uint64, maxInstances, MEMDUR_EVENT | ID_DRIVER);
	return 1;
}

static void
destroyTlas(RtTlas *t)
{
	destroyAs(&t->as);
	rwFree(t->refs);
	memset(t, 0, sizeof(*t));
}

// commands of this frame may still use it
static void
retireTlas(RtTlas *t)
{
	retireAs(&t->as);
	rwFree(t->refs);
	memset(t, 0, sizeof(*t));
}

// updated in place when the last build had the same blases
static void
recordTlasBuild(VkCommandBuffer cmd, RtFrame *f, VkDeviceAddress instances,
	const VkAccelerationStructureInstanceKHR *list, uint32 n)
{
	RtTlas *t = &f->tlas;
	bool32 update = t->built && t->numRefs == n && t->numUpdates < TLAS_MAX_UPDATES;
	for(uint32 i = 0; update && i < n; i++)
		update = t->refs[i] == list[i].accelerationStructureReference;
	if(update)
		t->numUpdates++;
	else{
		for(uint32 i = 0; i < n; i++)
			t->refs[i] = list[i].accelerationStructureReference;
		t->numRefs = n;
		t->built = 1;
		t->numUpdates = 0;
	}
	VkAccelerationStructureGeometryKHR geo;
	setInstances(&geo, instances);
	VkAccelerationStructureBuildGeometryInfoKHR info = { VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR };
	info.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
	info.flags = TLAS_FLAGS;
	info.mode = update ? VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR : VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
	info.srcAccelerationStructure = update ? t->as.as : VK_NULL_HANDLE;
	info.dstAccelerationStructure = t->as.as;
	info.geometryCount = 1;
	info.pGeometries = &geo;
	info.scratchData.deviceAddress = f->scratch.address;
	VkAccelerationStructureBuildRangeInfoKHR range = {};
	range.primitiveCount = n;
	const VkAccelerationStructureBuildRangeInfoKHR *pRange = &range;
	vkCmdBuildAccelerationStructuresKHR(cmd, 1, &info, &pRange);
	TracyPlot("rt tlas updated", (int64)update);
}

static bool32
reserveScratch(RtFrame *f, VkDeviceSize size)
{
	if(f->scratch.size >= size)
		return 1;
	retireRtBuffer(&f->scratch);
	return createRtBuffer(&f->scratch, size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, BUFFER_DEVICE, scratchAlign);
}

// a new buffer starts at 0, the old one goes with the frame
static bool32
reserveHost(RtFrame *f, VkDeviceSize size)
{
	if(f->hostPos + size <= f->host.size)
		return 1;
	VkDeviceSize newSize = f->host.size*2;
	if(newSize < size)
		newSize = size;
	if(newSize < MIN_HOST_SIZE)
		newSize = MIN_HOST_SIZE;
	retireRtBuffer(&f->host);
	f->hostPos = 0;
	return createRtBuffer(&f->host, newSize,
		VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
		BUFFER_HOST, HOST_ALIGN);
}

static VkDeviceSize
allocHost(RtFrame *f, VkDeviceSize size)
{
	VkDeviceSize pos = f->hostPos;
	f->hostPos = alignSize(pos + size, HOST_ALIGN);
	return pos;
}

/*
 * the trace's image
 */

static void
destroyTraceImage(RtImage *t)
{
	if(t->view)
		vkDestroyImageView(vkGlobals.device, t->view, nil);
	if(t->image)
		vmaDestroyImage(vkGlobals.allocator, t->image, t->alloc);
	memset(t, 0, sizeof(*t));
}

static void
destroyTraceImageCB(void *arg)
{
	destroyTraceImage((RtImage*)arg);
	rwFree(arg);
}

// usage: what it's used for besides a colour attachment that's sampled
static bool32
reserveImageUsage(RtImage *t, VkImageLayout *layout, VkFormat format, uint32 width, uint32 height,
	VkImageUsageFlags usage)
{
	if(t->image && t->extent.width >= width && t->extent.height >= height)
		return 1;
	if(width < t->extent.width)
		width = t->extent.width;
	if(height < t->extent.height)
		height = t->extent.height;
	// passes of this frame may still read the old one
	if(t->image){
		RtImage *old = rwNewT(RtImage, 1, MEMDUR_EVENT | ID_DRIVER);
		*old = *t;
		deferDestroy(destroyTraceImageCB, old);
		memset(t, 0, sizeof(*t));
	}
	*layout = VK_IMAGE_LAYOUT_UNDEFINED;

	VkImageCreateInfo ici = { VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
	ici.imageType = VK_IMAGE_TYPE_2D;
	ici.format = format;
	ici.extent.width = width;
	ici.extent.height = height;
	ici.extent.depth = 1;
	ici.mipLevels = 1;
	ici.arrayLayers = 1;
	ici.samples = VK_SAMPLE_COUNT_1_BIT;
	ici.tiling = VK_IMAGE_TILING_OPTIMAL;
	ici.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | usage;
	ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
	ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
	VmaAllocationCreateInfo aci = {};
	aci.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
	aci.flags = VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT;
	if(vmaCreateImage(vkGlobals.allocator, &ici, &aci, &t->image, &t->alloc, nil) != VK_SUCCESS){
		memset(t, 0, sizeof(*t));
		return 0;
	}
	VkImageViewCreateInfo vci = { VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
	vci.image = t->image;
	vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
	vci.format = format;
	vci.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
	vci.subresourceRange.levelCount = 1;
	vci.subresourceRange.layerCount = 1;
	if(vkCreateImageView(vkGlobals.device, &vci, nil, &t->view) != VK_SUCCESS){
		destroyTraceImage(t);
		return 0;
	}
	t->extent.width = width;
	t->extent.height = height;
	return 1;
}

static bool32
reserveImage(RtImage *t, VkImageLayout *layout, VkFormat format, uint32 width, uint32 height)
{
	return reserveImageUsage(t, layout, format, width, height, 0);
}

/*
 * textures of alpha tested casters
 */

static void
freeSlotCB(void *arg)
{
	// rt is closed, the slots went with it
	if(freeSlots)
		freeSlots[numFreeSlots++] = (uint32)(uintptr)arg - 1;
}

void
rtReleaseRaster(Raster *raster)
{
	VkRaster *natras = GETVKRASTEREXT(raster);
	if(natras->rtSlot == 0)
		return;
	// frames in flight may still sample it
	if(freeSlots && natras->rtEpoch == rtEpoch && vkGlobals.device)
		deferDestroy(freeSlotCB, (void*)(uintptr)natras->rtSlot);
	natras->rtSlot = 0;
	rtSlotsFreed++;
}

uint32
rtRasterSlot(Raster *r)
{
	if(r == nil || (r->type != Raster::TEXTURE && r->type != Raster::NORMAL))
		return NO_TEXTURE;
	VkRaster *natras = GETVKRASTEREXT(r);
	if(natras->rtSlot && natras->rtEpoch == rtEpoch)
		return natras->rtSlot - 1;
	if(natras->view == VK_NULL_HANDLE || natras->layout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)
		return NO_TEXTURE;
	ZoneScopedN("rt texture slot");
	uint32 slot;
	if(numFreeSlots)
		slot = freeSlots[--numFreeSlots];
	else if(nextSlot < maxTextures)
		slot = nextSlot++;
	else
		return NO_TEXTURE;
	VkDescriptorImageInfo img = {};
	img.imageView = natras->view;
	img.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	VkWriteDescriptorSet w = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
	w.dstSet = textureSet;
	w.dstBinding = 0;
	w.dstArrayElement = slot;
	w.descriptorCount = 1;
	w.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
	w.pImageInfo = &img;
	vkUpdateDescriptorSets(vkGlobals.device, 1, &w, 0, nil);
	natras->rtSlot = slot + 1;
	natras->rtEpoch = rtEpoch;
	return slot;
}

static uint32
textureSlot(Material *m)
{
	return rtRasterSlot(m->texture ? m->texture->raster : nil);
}

bool32
rtSetSampler(uint32 slot, VkSampler sampler)
{
	if(textureSet == VK_NULL_HANDLE || slot >= BATCH_SAMPLERS)
		return 0;
	VkDescriptorImageInfo img = {};
	img.sampler = sampler;
	VkWriteDescriptorSet w = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
	w.dstSet = textureSet;
	w.dstBinding = 1;
	w.dstArrayElement = slot;
	w.descriptorCount = 1;
	w.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
	w.pImageInfo = &img;
	vkUpdateDescriptorSets(vkGlobals.device, 1, &w, 0, nil);
	return 1;
}

VkDescriptorSet rtTextureSet(void) { return textureSet; }
uint32 rtTextureEpoch(void) { return rtEpoch; }
uint32 rtTextureSerial(void) { return rtEpoch + rtSlotsFreed; }

// the mip about ALPHA_TEST_SIZE big, the sampler clamps it to the ones there are
static float32
alphaTestLod(Material *m)
{
	Raster *r = m->texture ? m->texture->raster : nil;
	if(r == nil)
		return 0.0f;
	int32 size = r->width > r->height ? r->width : r->height;
	float32 lod = 0.0f;
	while(size > ALPHA_TEST_SIZE){
		size /= 2;
		lod += 1.0f;
	}
	return lod;
}

// the textures' and the reflections' set layouts, the render state's pipeline layout has them
static bool32
createRtLayouts(void)
{
	VkPhysicalDeviceVulkan12Properties p12 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES };
	VkPhysicalDeviceProperties2 props = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2 };
	props.pNext = &p12;
	vkGetPhysicalDeviceProperties2(vkGlobals.physDevice, &props);
	maxTextures = MAX_TEXTURES;
	if(maxTextures > p12.maxDescriptorSetUpdateAfterBindSampledImages)
		maxTextures = p12.maxDescriptorSetUpdateAfterBindSampledImages;
	if(maxTextures > p12.maxPerStageDescriptorUpdateAfterBindSampledImages)
		maxTextures = p12.maxPerStageDescriptorUpdateAfterBindSampledImages;
	// the stage's other resources
	if(maxTextures + TEXTURE_HEADROOM + BATCH_SAMPLERS > p12.maxPerStageUpdateAfterBindResources)
		maxTextures = p12.maxPerStageUpdateAfterBindResources > TEXTURE_HEADROOM + BATCH_SAMPLERS ?
			p12.maxPerStageUpdateAfterBindResources - TEXTURE_HEADROOM - BATCH_SAMPLERS : 0;
	if(maxTextures == 0)
		return 0;

	VkDescriptorSetLayoutBinding tbinds[2] = {};
	tbinds[0].binding = 0;
	tbinds[0].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
	tbinds[0].descriptorCount = maxTextures;
	tbinds[0].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
	tbinds[1].binding = 1;
	tbinds[1].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
	tbinds[1].descriptorCount = BATCH_SAMPLERS;
	tbinds[1].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
	// slots are written while frames in flight use others
	VkDescriptorBindingFlags flags[2];
	flags[0] = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT |
		VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT | VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT;
	flags[1] = flags[0];
	VkDescriptorSetLayoutBindingFlagsCreateInfo finfo = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO };
	finfo.bindingCount = 2;
	finfo.pBindingFlags = flags;
	VkDescriptorSetLayoutCreateInfo sinfo = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
	sinfo.pNext = &finfo;
	sinfo.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT;
	sinfo.bindingCount = 2;
	sinfo.pBindings = tbinds;
	// past maxPerSetDescriptors the driver says which ones it can
	VkDescriptorSetLayoutSupport support = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_SUPPORT };
	for(;;){
		vkGetDescriptorSetLayoutSupport(vkGlobals.device, &sinfo, &support);
		if(support.supported)
			break;
		maxTextures /= 2;
		if(maxTextures == 0)
			return 0;
		tbinds[0].descriptorCount = maxTextures;
	}
	if(vkCreateDescriptorSetLayout(vkGlobals.device, &sinfo, nil, &textureSetLayout) != VK_SUCCESS){
		textureSetLayout = VK_NULL_HANDLE;
		return 0;
	}

	VkDescriptorSetLayoutCreateInfo rinfo = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
	// without ray queries an empty set, the textures' keeps its number
	if(!vkGlobals.rayQuery){
		if(vkCreateDescriptorSetLayout(vkGlobals.device, &rinfo, nil, &reflectSetLayout) != VK_SUCCESS){
			reflectSetLayout = VK_NULL_HANDLE;
			return 0;
		}
		return 1;
	}

	// the hit textures are sampled with their mips
	VkSamplerCreateInfo smp = { VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO };
	smp.magFilter = VK_FILTER_LINEAR;
	smp.minFilter = VK_FILTER_LINEAR;
	smp.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
	smp.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
	smp.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT;
	smp.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
	smp.maxLod = VK_LOD_CLAMP_NONE;
	if(vkCreateSampler(vkGlobals.device, &smp, nil, &reflectSampler) != VK_SUCCESS){
		reflectSampler = VK_NULL_HANDLE;
		return 0;
	}
	static const VkDescriptorType types[NUM_REFLECT_BINDINGS] = {
		VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,	// REFLECT_BINDING_TLAS
		VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,	// REFLECT_BINDING_GEOMETRIES
		VK_DESCRIPTOR_TYPE_SAMPLER,	// REFLECT_BINDING_SAMPLER
		VK_DESCRIPTOR_TYPE_STORAGE_BUFFER	// REFLECT_BINDING_PARAMS
	};
	VkDescriptorSetLayoutBinding binds[NUM_REFLECT_BINDINGS] = {};
	for(int32 i = 0; i < NUM_REFLECT_BINDINGS; i++){
		binds[i].binding = i;
		binds[i].descriptorType = types[i];
		binds[i].descriptorCount = 1;
		binds[i].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
	}
	binds[REFLECT_BINDING_SAMPLER].pImmutableSamplers = &reflectSampler;
	rinfo.bindingCount = NUM_REFLECT_BINDINGS;
	rinfo.pBindings = binds;
	if(vkCreateDescriptorSetLayout(vkGlobals.device, &rinfo, nil, &reflectSetLayout) != VK_SUCCESS){
		reflectSetLayout = VK_NULL_HANDLE;
		return 0;
	}
	return 1;
}

void
rtDestroyLayouts(void)
{
	VkDevice dev = vkGlobals.device;
	if(reflectSetLayout)
		vkDestroyDescriptorSetLayout(dev, reflectSetLayout, nil);
	if(textureSetLayout)
		vkDestroyDescriptorSetLayout(dev, textureSetLayout, nil);
	if(reflectSampler)
		vkDestroySampler(dev, reflectSampler, nil);
	reflectSetLayout = VK_NULL_HANDLE;
	textureSetLayout = VK_NULL_HANDLE;
	reflectSampler = VK_NULL_HANDLE;
	maxTextures = 0;
}

int32
rtMainSetLayouts(VkDescriptorSetLayout *layouts)
{
	if(!vkGlobals.bindless)
		return 0;
	if(reflectSetLayout == VK_NULL_HANDLE && !createRtLayouts()){
		rtDestroyLayouts();
		if(vkGlobals.rayQuery)
			RWERROR((ERR_GENERAL, "ray tracing setup failed, no ray traced shadows"));
		vkGlobals.rayQuery = 0;
		vkGlobals.bindless = 0;
		return 0;
	}
	layouts[0] = reflectSetLayout;
	layouts[1] = textureSetLayout;
	return 2;
}

// the textures' set, its layout is createRtLayouts's
static bool32
createTextureSet(void)
{
	if(textureSetLayout == VK_NULL_HANDLE)
		return 0;
	VkDescriptorPoolSize sizes[2] = {
		{ VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, maxTextures },
		{ VK_DESCRIPTOR_TYPE_SAMPLER, BATCH_SAMPLERS }
	};
	VkDescriptorPoolCreateInfo pinfo = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
	pinfo.flags = VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT;
	pinfo.maxSets = 1;
	pinfo.poolSizeCount = 2;
	pinfo.pPoolSizes = sizes;
	if(vkCreateDescriptorPool(vkGlobals.device, &pinfo, nil, &texturePool) != VK_SUCCESS){
		texturePool = VK_NULL_HANDLE;
		return 0;
	}
	VkDescriptorSetAllocateInfo ainfo = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
	ainfo.descriptorPool = texturePool;
	ainfo.descriptorSetCount = 1;
	ainfo.pSetLayouts = &textureSetLayout;
	if(vkAllocateDescriptorSets(vkGlobals.device, &ainfo, &textureSet) != VK_SUCCESS){
		textureSet = VK_NULL_HANDLE;
		return 0;
	}
	freeSlots = rwNewT(uint32, maxTextures, MEMDUR_EVENT | ID_DRIVER);
	numFreeSlots = 0;
	nextSlot = 0;
	return 1;
}

/*
 * lifetime
 */

void
closeRt(void)
{
	VkDevice dev = vkGlobals.device;
	closeSceneLevels();
	closeOcclusion();
	if(sceneRaster)
		sceneRaster->destroy();
	sceneRaster = nil;
	if(levelsRaster)
		levelsRaster->destroy();
	levelsRaster = nil;
	sceneSrcFormat = VK_FORMAT_UNDEFINED;
	if(distRaster)
		distRaster->destroy();
	distRaster = nil;
	distCam = nil;
	for(int32 i = 0; i < VK_MAX_FRAMES; i++){
		RtFrame *f = &rtFrames[i];
		destroyTlas(&f->tlas);
		destroyRtBuffer(&f->host);
		destroyRtBuffer(&f->scratch);
		if(f->queries)
			vkDestroyQueryPool(dev, f->queries, nil);
		for(int32 j = 0; j < f->numQueries; j++)
			if(f->queried[j])
				f->queried[j]->queryFrame = -1;
		rwFree(f->queried);
		if(f->shadowPool)
			vkDestroyDescriptorPool(dev, f->shadowPool, nil);
		if(f->reflectPool)
			vkDestroyDescriptorPool(dev, f->reflectPool, nil);
		memset(f, 0, sizeof(*f));
	}
	destroyTraceImage(&traceImage);
	destroyTraceImage(&lightImage);
	destroyTraceImage(&hazeImage);
	for(int32 i = 0; i < 2; i++){
		destroyTraceImage(&histTrace[i]);
		destroyTraceImage(&histLight[i]);
	}
	histValid = 0;
	destroyTraceImage(&noiseImage);
	destroyTraceImage(&blankVolume);
	destroyTraceImage(&cloudShadowImage);
	cloudShadowNoise = VK_NULL_HANDLE;
	for(int32 i = 0; i < 2; i++)
		destroyTraceImage(&cloudHist[i]);
	cloudHistValid = 0;
	rwFree(cloudShape);
	cloudShape = nil;
	cloudLayerSet = 0;
	for(int32 i = 0; i < 2; i++){
		if(tracePipes[i])
			vkDestroyPipeline(dev, tracePipes[i], nil);
		for(int32 j = 0; j < 2; j++){
			if(ssaoPipes[i][j])
				vkDestroyPipeline(dev, ssaoPipes[i][j], nil);
			ssaoPipes[i][j] = VK_NULL_HANDLE;
		}
		for(int32 j = 0; j < 2; j++){
			if(cloudPipes[i][j])
				vkDestroyPipeline(dev, cloudPipes[i][j], nil);
			cloudPipes[i][j] = VK_NULL_HANDLE;
		}
		if(hazePipes[i])
			vkDestroyPipeline(dev, hazePipes[i], nil);
		if(sceneDistPipes[i])
			vkDestroyPipeline(dev, sceneDistPipes[i], nil);
		sceneDistPipes[i] = VK_NULL_HANDLE;
		hazePipes[i] = VK_NULL_HANDLE;
		tracePipes[i] = VK_NULL_HANDLE;
		if(cloudResolvePipes[i])
			vkDestroyPipeline(dev, cloudResolvePipes[i], nil);
		cloudResolvePipes[i] = VK_NULL_HANDLE;
	}
	if(cloudShadowPipe)
		vkDestroyPipeline(dev, cloudShadowPipe, nil);
	cloudShadowPipe = VK_NULL_HANDLE;
	for(int32 i = 0; i < 2; i++){
		if(wetPipes[i])
			vkDestroyPipeline(dev, wetPipes[i], nil);
		wetPipes[i] = VK_NULL_HANDLE;
	}
	if(wetLayout)
		vkDestroyPipelineLayout(dev, wetLayout, nil);
	wetLayout = VK_NULL_HANDLE;
	reflectOn = 0;
	passesOpen = 0;
	// the layouts go with the render state's
	if(texturePool)
		vkDestroyDescriptorPool(dev, texturePool, nil);
	texturePool = VK_NULL_HANDLE;
	textureSet = VK_NULL_HANDLE;
	rwFree(freeSlots);
	freeSlots = nil;
	numFreeSlots = 0;
	nextSlot = 0;
	if(skinPipeline)
		vkDestroyPipeline(dev, skinPipeline, nil);
	if(skinLayout)
		vkDestroyPipelineLayout(dev, skinLayout, nil);
	skinPipeline = VK_NULL_HANDLE;
	skinLayout = VK_NULL_HANDLE;
	if(windPipeline)
		vkDestroyPipeline(dev, windPipeline, nil);
	if(windLayout)
		vkDestroyPipelineLayout(dev, windLayout, nil);
	windPipeline = VK_NULL_HANDLE;
	windLayout = VK_NULL_HANDLE;
	for(int32 i = 0; i < numShadowPipes; i++)
		vkDestroyPipeline(dev, shadowPipes[i].pipeline, nil);
	numShadowPipes = 0;
	VkShaderModule *mods[29] = { &shadowVert, &traceFrag, &traceFragMsaa, &shadowFrag, &shadowFragMsaa,
		&shadowFragLights, &shadowFragLightsMsaa, &shadowFragAo[0], &shadowFragAo[1], &ssaoFrags[0][0], &ssaoFrags[0][1],
		&ssaoFrags[1][0], &ssaoFrags[1][1], &cloudFrags[0][0], &cloudFrags[0][1], &cloudFrags[1][0], &cloudFrags[1][1],
		&cloudBlendFrag, &cloudShadowFrag, &cloudResolveFrags[0], &cloudResolveFrags[1],
		&scatterFrags[0], &scatterFrags[1], &sceneDistFrags[0], &sceneDistFrags[1],
		&wetFrags[0], &wetFrags[1], &wetBlendFrags[0], &wetBlendFrags[1] };
	for(int32 i = 0; i < 29; i++){
		if(*mods[i])
			vkDestroyShaderModule(dev, *mods[i], nil);
		*mods[i] = VK_NULL_HANDLE;
	}
	for(int32 i = 0; i < 2; i++){
		if(lightScatterFrags[i])
			vkDestroyShaderModule(dev, lightScatterFrags[i], nil);
		lightScatterFrags[i] = VK_NULL_HANDLE;
	}
	if(accumPipeline)
		vkDestroyPipeline(dev, accumPipeline, nil);
	if(accumLayout)
		vkDestroyPipelineLayout(dev, accumLayout, nil);
	if(accumSetLayout)
		vkDestroyDescriptorSetLayout(dev, accumSetLayout, nil);
	accumPipeline = VK_NULL_HANDLE;
	accumLayout = VK_NULL_HANDLE;
	accumSetLayout = VK_NULL_HANDLE;
	if(shadowLayout)
		vkDestroyPipelineLayout(dev, shadowLayout, nil);
	if(shadowSetLayout)
		vkDestroyDescriptorSetLayout(dev, shadowSetLayout, nil);
	if(shadowSampler)
		vkDestroySampler(dev, shadowSampler, nil);
	if(alphaSampler)
		vkDestroySampler(dev, alphaSampler, nil);
	if(linearSampler)
		vkDestroySampler(dev, linearSampler, nil);
	if(noiseSampler)
		vkDestroySampler(dev, noiseSampler, nil);
	linearSampler = VK_NULL_HANDLE;
	noiseSampler = VK_NULL_HANDLE;
	shadowLayout = VK_NULL_HANDLE;
	shadowSetLayout = VK_NULL_HANDLE;
	shadowSampler = VK_NULL_HANDLE;
	alphaSampler = VK_NULL_HANDLE;
	// the atomics make them again
	for(int32 i = 0; i < numWindSkins; i++){
		RtSkin *skin = windSkins[i];
		*PLUGINOFFSET(RtSkin*, skin->atomic, skinOffset) = nil;
		destroyRtBuffer(&skin->positions);
		destroyRtBuffer(&skin->indices);
		destroyAs(&skin->as);
		rwFree(skin->geometries);
		rwFree(skin);
	}
	rwFree(windSkins);
	windSkins = nil;
	numWindSkins = maxWindSkins = 0;
	rwFree(instances);
	rwFree(skins);
	rwFree(bones);
	rwFree(skinBounds);
	rwFree(newHeaders);
	rwFree(meshInfos);
	rwFree(buildInstances);
	rwFree(buildTable);
	buildInstances = nil;
	buildTable = nil;
	maxBuildInstances = 0;
	maxBuildTable = 0;
	meshInfos = nil;
	numMeshInfos = maxMeshInfos = 0;
	instances = nil;
	skins = nil;
	bones = nil;
	skinBounds = nil;
	newHeaders = nil;
	numInstances = maxInstances = 0;
	numSkins = maxSkins = 0;
	numBones = maxBones = 0;
	numSkinBounds = maxSkinBounds = 0;
	maxNewHeaders = 0;
}

static bool32
createComputePipeline(const uint32 *code, size_t size, uint32 pushSize, VkDescriptorSetLayout set,
	VkPipelineLayout *layout, VkPipeline *pipeline)
{
	VkPushConstantRange push = { VK_SHADER_STAGE_COMPUTE_BIT, 0, pushSize };
	VkPipelineLayoutCreateInfo linfo = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
	linfo.setLayoutCount = set ? 1 : 0;
	linfo.pSetLayouts = &set;
	linfo.pushConstantRangeCount = 1;
	linfo.pPushConstantRanges = &push;
	if(vkCreatePipelineLayout(vkGlobals.device, &linfo, nil, layout) != VK_SUCCESS){
		*layout = VK_NULL_HANDLE;
		return 0;
	}
	VkShaderModuleCreateInfo mci = { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
	mci.codeSize = size;
	mci.pCode = code;
	VkShaderModule module;
	if(vkCreateShaderModule(vkGlobals.device, &mci, nil, &module) != VK_SUCCESS)
		return 0;
	VkComputePipelineCreateInfo pci = { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
	pci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
	pci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
	pci.stage.module = module;
	pci.stage.pName = "main";
	pci.layout = *layout;
	VkResult res = vkCreateComputePipelines(vkGlobals.device, VK_NULL_HANDLE, 1, &pci, nil, pipeline);
	vkDestroyShaderModule(vkGlobals.device, module, nil);
	if(res != VK_SUCCESS){
		*pipeline = VK_NULL_HANDLE;
		return 0;
	}
	return 1;
}

static bool32
createModule(const uint32 *code, size_t size, VkShaderModule *module)
{
	VkShaderModuleCreateInfo mci = { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
	mci.codeSize = size;
	mci.pCode = code;
	if(vkCreateShaderModule(vkGlobals.device, &mci, nil, module) != VK_SUCCESS){
		*module = VK_NULL_HANDLE;
		return 0;
	}
	return 1;
}

static bool32
createSampler(VkFilter filter, VkSamplerAddressMode address, VkSampler *sampler)
{
	VkSamplerCreateInfo sci = { VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO };
	sci.magFilter = filter;
	sci.minFilter = filter;
	sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
	sci.addressModeU = address;
	sci.addressModeV = address;
	sci.addressModeW = address;
	sci.maxLod = VK_LOD_CLAMP_NONE;
	if(vkCreateSampler(vkGlobals.device, &sci, nil, sampler) != VK_SUCCESS){
		*sampler = VK_NULL_HANDLE;
		return 0;
	}
	return 1;
}

// the shadow passes' pipelines are made for the targets they draw to. without ray queries there's
// only the depth and the half resolution image, for the ssao
static bool32
createShadowLayout(void)
{
	bool32 rays = vkGlobals.rayQuery;
	if(!createSampler(VK_FILTER_NEAREST, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, &shadowSampler) ||
	   !createSampler(VK_FILTER_NEAREST, VK_SAMPLER_ADDRESS_MODE_REPEAT, &alphaSampler) ||
	   !createSampler(VK_FILTER_LINEAR, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, &linearSampler) ||
	   !createSampler(VK_FILTER_LINEAR, VK_SAMPLER_ADDRESS_MODE_REPEAT, &noiseSampler))
		return 0;

	static const VkDescriptorType types[NUM_SHADOW_BINDINGS] = {
		VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,	// SHADOW_BINDING_TLAS
		VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,	// SHADOW_BINDING_DEPTH
		VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,	// SHADOW_BINDING_GEOMETRIES
		VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,	// SHADOW_BINDING_TRACE
		VK_DESCRIPTOR_TYPE_SAMPLER,	// SHADOW_BINDING_SAMPLER
		VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,	// SHADOW_BINDING_LIGHT
		VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,	// SHADOW_BINDING_NOISE
		VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,	// SHADOW_BINDING_HIST_TRACE
		VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,	// SHADOW_BINDING_HIST_LIGHT
		VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,	// SHADOW_BINDING_CLOUD_SHADOW
		VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER	// SHADOW_BINDING_HAZE
	};
	VkDescriptorSetLayoutBinding binds[NUM_SHADOW_BINDINGS] = {};
	uint32 numBinds = 0;
	for(int32 i = 0; i < NUM_SHADOW_BINDINGS; i++){
		// the clouds' history is read without them too
		if(!rays && i != SHADOW_BINDING_DEPTH && i != SHADOW_BINDING_TRACE && i != SHADOW_BINDING_NOISE &&
		   i != SHADOW_BINDING_HIST_TRACE)
			continue;
		VkDescriptorSetLayoutBinding *b = &binds[numBinds++];
		b->binding = i;
		b->descriptorType = types[i];
		b->descriptorCount = 1;
		b->stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
		if(i == SHADOW_BINDING_SAMPLER)
			b->pImmutableSamplers = &alphaSampler;
	}
	VkDescriptorSetLayoutCreateInfo sinfo = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
	sinfo.bindingCount = numBinds;
	sinfo.pBindings = binds;
	if(vkCreateDescriptorSetLayout(vkGlobals.device, &sinfo, nil, &shadowSetLayout) != VK_SUCCESS){
		shadowSetLayout = VK_NULL_HANDLE;
		return 0;
	}
	if(vkGlobals.bindless && !createTextureSet()){
		if(rays)
			return 0;
		// no batched draws, the passes don't need it
		vkGlobals.bindless = 0;
	}

	VkDescriptorSetLayout sets[2] = { shadowSetLayout, textureSetLayout };
	VkPushConstantRange push = { VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(RtShadowPush) };
	VkPipelineLayoutCreateInfo linfo = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
	linfo.setLayoutCount = rays ? 2 : 1;
	linfo.pSetLayouts = sets;
	linfo.pushConstantRangeCount = 1;
	linfo.pPushConstantRanges = &push;
	if(vkCreatePipelineLayout(vkGlobals.device, &linfo, nil, &shadowLayout) != VK_SUCCESS){
		shadowLayout = VK_NULL_HANDLE;
		return 0;
	}
	// rtaccum.comp's, what it reads and writes
	if(rays){
		static const uint32 accumBindings[NUM_ACCUM_BINDINGS] = {
			SHADOW_BINDING_TRACE, SHADOW_BINDING_LIGHT, SHADOW_BINDING_HIST_TRACE, SHADOW_BINDING_HIST_LIGHT,
			ACCUM_BINDING_OUT_TRACE, ACCUM_BINDING_OUT_LIGHT
		};
		VkDescriptorSetLayoutBinding abinds[NUM_ACCUM_BINDINGS] = {};
		for(int32 i = 0; i < NUM_ACCUM_BINDINGS; i++){
			abinds[i].binding = accumBindings[i];
			abinds[i].descriptorType = i < 4 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
			abinds[i].descriptorCount = 1;
			abinds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
		}
		VkDescriptorSetLayoutCreateInfo ainfo = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
		ainfo.bindingCount = NUM_ACCUM_BINDINGS;
		ainfo.pBindings = abinds;
		if(vkCreateDescriptorSetLayout(vkGlobals.device, &ainfo, nil, &accumSetLayout) != VK_SUCCESS){
			accumSetLayout = VK_NULL_HANDLE;
			return 0;
		}
		if(!createComputePipeline(rtaccum_comp_spv, sizeof(rtaccum_comp_spv), sizeof(RtAccumPush), accumSetLayout,
		                          &accumLayout, &accumPipeline))
			return 0;
	}
	// the wet ground's, with the reflections' set
	if(rays){
		VkDescriptorSetLayout wetSets[3] = { shadowSetLayout, textureSetLayout, reflectSetLayout };
		linfo.setLayoutCount = 3;
		linfo.pSetLayouts = wetSets;
		if(vkCreatePipelineLayout(vkGlobals.device, &linfo, nil, &wetLayout) != VK_SUCCESS){
			wetLayout = VK_NULL_HANDLE;
			return 0;
		}
	}

	if(rays &&
	   (!createModule(rttrace_frag_spv, sizeof(rttrace_frag_spv), &traceFrag) ||
	    !createModule(rttrace_msaa_frag_spv, sizeof(rttrace_msaa_frag_spv), &traceFragMsaa) ||
	    !createModule(rtshadow_lights_frag_spv, sizeof(rtshadow_lights_frag_spv), &shadowFragLights) ||
	    !createModule(rtshadow_lights_msaa_frag_spv, sizeof(rtshadow_lights_msaa_frag_spv), &shadowFragLightsMsaa) ||
	    !createModule(rtscatter_frag_spv, sizeof(rtscatter_frag_spv), &scatterFrags[0]) ||
	    !createModule(rtscatter_msaa_frag_spv, sizeof(rtscatter_msaa_frag_spv), &scatterFrags[1]) ||
	    !createModule(rtlightscatter_frag_spv, sizeof(rtlightscatter_frag_spv), &lightScatterFrags[0]) ||
	    !createModule(rtlightscatter_msaa_frag_spv, sizeof(rtlightscatter_msaa_frag_spv), &lightScatterFrags[1]) ||
	    !createModule(cloudshadow_frag_spv, sizeof(cloudshadow_frag_spv), &cloudShadowFrag) ||
	    !createModule(rtwet_frag_spv, sizeof(rtwet_frag_spv), &wetFrags[0]) ||
	    !createModule(rtwet_msaa_frag_spv, sizeof(rtwet_msaa_frag_spv), &wetFrags[1]) ||
	    !createModule(rtwetblend_frag_spv, sizeof(rtwetblend_frag_spv), &wetBlendFrags[0]) ||
	    !createModule(rtwetblend_msaa_frag_spv, sizeof(rtwetblend_msaa_frag_spv), &wetBlendFrags[1])))
		return 0;
	return createModule(rtshadow_vert_spv, sizeof(rtshadow_vert_spv), &shadowVert) &&
		createModule(ssao_frag_spv, sizeof(ssao_frag_spv), &ssaoFrags[SSAO_SIMPLE][0]) &&
		createModule(ssao_msaa_frag_spv, sizeof(ssao_msaa_frag_spv), &ssaoFrags[SSAO_SIMPLE][1]) &&
		createModule(gtao_frag_spv, sizeof(gtao_frag_spv), &ssaoFrags[SSAO_GTAO][0]) &&
		createModule(gtao_msaa_frag_spv, sizeof(gtao_msaa_frag_spv), &ssaoFrags[SSAO_GTAO][1]) &&
		createModule(rtshadow_frag_spv, sizeof(rtshadow_frag_spv), &shadowFrag) &&
		createModule(rtshadow_msaa_frag_spv, sizeof(rtshadow_msaa_frag_spv), &shadowFragMsaa) &&
		createModule(rtshadow_ao_frag_spv, sizeof(rtshadow_ao_frag_spv), &shadowFragAo[0]) &&
		createModule(rtshadow_ao_msaa_frag_spv, sizeof(rtshadow_ao_msaa_frag_spv), &shadowFragAo[1]) &&
		createModule(clouds_frag_spv, sizeof(clouds_frag_spv), &cloudFrags[0][0]) &&
		createModule(clouds_msaa_frag_spv, sizeof(clouds_msaa_frag_spv), &cloudFrags[0][1]) &&
		createModule(clouds_high_frag_spv, sizeof(clouds_high_frag_spv), &cloudFrags[1][0]) &&
		createModule(clouds_high_msaa_frag_spv, sizeof(clouds_high_msaa_frag_spv), &cloudFrags[1][1]) &&
		createModule(cloudsblend_frag_spv, sizeof(cloudsblend_frag_spv), &cloudBlendFrag) &&
		createModule(cloudsresolve_frag_spv, sizeof(cloudsresolve_frag_spv), &cloudResolveFrags[0]) &&
		createModule(cloudsresolve_msaa_frag_spv, sizeof(cloudsresolve_msaa_frag_spv), &cloudResolveFrags[1]) &&
		createModule(scenedist_frag_spv, sizeof(scenedist_frag_spv), &sceneDistFrags[0]) &&
		createModule(scenedist_msaa_frag_spv, sizeof(scenedist_msaa_frag_spv), &sceneDistFrags[1]);
}

// a full screen triangle. the half resolution passes write their own images, the shadow blends
// onto the camera's. with skipSky the depth isn't tested, only whether it's the sky's
static VkPipeline
createPassPipeline(VkShaderModule frag, const VkFormat *formats, uint32 numColors, VkFormat depthFormat,
	uint32 samples, int32 blend, VkPipelineLayout layout, bool32 skipSky = 0)
{
	VkPipelineShaderStageCreateInfo stages[2] = {};
	stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
	stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
	stages[0].module = shadowVert;
	stages[0].pName = "main";
	stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
	stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
	stages[1].module = frag;
	stages[1].pName = "main";

	VkPipelineVertexInputStateCreateInfo vi = { VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO };
	VkPipelineInputAssemblyStateCreateInfo ia = { VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO };
	ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
	VkPipelineViewportStateCreateInfo vp = { VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO };
	vp.viewportCount = 1;
	vp.scissorCount = 1;
	VkPipelineRasterizationStateCreateInfo rs = { VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO };
	rs.polygonMode = VK_POLYGON_MODE_FILL;
	rs.cullMode = VK_CULL_MODE_NONE;
	rs.lineWidth = 1.0f;
	VkPipelineMultisampleStateCreateInfo ms = { VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO };
	ms.rasterizationSamples = (VkSampleCountFlagBits)samples;
	// what's there scaled by the alpha: for the shadow darkened where shadowed and occluded, and
	// lit by the colour, the lights reaching it, for the clouds under them. alpha stays
	VkPipelineColorBlendAttachmentState att[2] = {};
	for(uint32 i = 0; i < numColors; i++){
		att[i].blendEnable = blend != BLEND_NONE;
		att[i].srcColorBlendFactor = blend == BLEND_OVER ? VK_BLEND_FACTOR_ONE : VK_BLEND_FACTOR_DST_COLOR;
		att[i].dstColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
		att[i].colorBlendOp = VK_BLEND_OP_ADD;
		att[i].srcAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
		att[i].dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
		att[i].alphaBlendOp = VK_BLEND_OP_ADD;
		att[i].colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT;
		if(blend == BLEND_NONE)
			att[i].colorWriteMask |= VK_COLOR_COMPONENT_A_BIT;
	}
	VkPipelineColorBlendStateCreateInfo cb = { VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO };
	cb.attachmentCount = numColors;
	cb.pAttachments = att;
	VkDynamicState dyn[2] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
	VkPipelineDynamicStateCreateInfo ds = { VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO };
	ds.dynamicStateCount = 2;
	ds.pDynamicStates = dyn;
	VkPipelineRenderingCreateInfo ri = { VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO };
	ri.colorAttachmentCount = numColors;
	ri.pColorAttachmentFormats = formats;
	// tested against a depth that isn't written
	VkPipelineDepthStencilStateCreateInfo dss = { VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO };
	dss.depthTestEnable = !skipSky;
	dss.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
	dss.depthBoundsTestEnable = skipSky;
	dss.minDepthBounds = 0.0f;
	dss.maxDepthBounds = MAX_SCENE_DEPTH;
	if(depthFormat != VK_FORMAT_UNDEFINED){
		ri.depthAttachmentFormat = depthFormat;
		if(hasStencil(depthFormat))
			ri.stencilAttachmentFormat = depthFormat;
	}

	VkGraphicsPipelineCreateInfo info = { VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO };
	info.pNext = &ri;
	info.stageCount = 2;
	info.pStages = stages;
	info.pVertexInputState = &vi;
	info.pInputAssemblyState = &ia;
	info.pViewportState = &vp;
	info.pRasterizationState = &rs;
	info.pMultisampleState = &ms;
	info.pColorBlendState = &cb;
	info.pDynamicState = &ds;
	if(depthFormat != VK_FORMAT_UNDEFINED)
		info.pDepthStencilState = &dss;
	info.layout = layout;
	VkPipeline pipeline;
	if(vkCreateGraphicsPipelines(vkGlobals.device, VK_NULL_HANDLE, 1, &info, nil, &pipeline) != VK_SUCCESS)
		return VK_NULL_HANDLE;
	return pipeline;
}

static VkPipeline
getTracePipeline(bool32 msaa)
{
	if(tracePipes[msaa] == VK_NULL_HANDLE){
		static const VkFormat formats[2] = { TRACE_FORMAT, LIGHT_FORMAT };
		tracePipes[msaa] = createPassPipeline(msaa ? traceFragMsaa : traceFrag, formats, 2, VK_FORMAT_UNDEFINED, 1, BLEND_NONE,
			shadowLayout);
	}
	return tracePipes[msaa];
}

static VkPipeline
getHazePipeline(bool32 msaa)
{
	if(hazePipes[msaa] == VK_NULL_HANDLE)
		hazePipes[msaa] = createPassPipeline(lightScatterFrags[msaa], &HAZE_FORMAT, 1, VK_FORMAT_UNDEFINED, 1, BLEND_NONE,
			shadowLayout);
	return hazePipes[msaa];
}

static VkPipeline
getSsaoPipeline(int32 mode, bool32 msaa)
{
	if(ssaoPipes[mode][msaa] == VK_NULL_HANDLE)
		ssaoPipes[mode][msaa] = createPassPipeline(ssaoFrags[mode][msaa], &TRACE_FORMAT, 1, VK_FORMAT_UNDEFINED, 1,
			BLEND_NONE, shadowLayout);
	return ssaoPipes[mode][msaa];
}

static VkPipeline
getSceneDistPipeline(bool32 msaa)
{
	if(sceneDistPipes[msaa] == VK_NULL_HANDLE)
		sceneDistPipes[msaa] = createPassPipeline(sceneDistFrags[msaa], &DIST_FORMAT, 1, VK_FORMAT_UNDEFINED, 1,
			BLEND_NONE, shadowLayout);
	return sceneDistPipes[msaa];
}

static VkPipeline
getCloudPipeline(bool32 high, bool32 msaa)
{
	if(cloudPipes[high][msaa] == VK_NULL_HANDLE)
		cloudPipes[high][msaa] = createPassPipeline(cloudFrags[high][msaa], &TRACE_FORMAT, 1, VK_FORMAT_UNDEFINED, 1, BLEND_NONE,
			shadowLayout);
	return cloudPipes[high][msaa];
}

static VkPipeline
getCloudResolvePipeline(bool32 msaa)
{
	if(cloudResolvePipes[msaa] == VK_NULL_HANDLE)
		cloudResolvePipes[msaa] = createPassPipeline(cloudResolveFrags[msaa], &TRACE_FORMAT, 1, VK_FORMAT_UNDEFINED, 1,
			BLEND_NONE, shadowLayout);
	return cloudResolvePipes[msaa];
}

static VkPipeline
getCloudShadowPipeline(void)
{
	if(cloudShadowPipe == VK_NULL_HANDLE)
		cloudShadowPipe = createPassPipeline(cloudShadowFrag, &CLOUD_SHADOW_FORMAT, 1, VK_FORMAT_UNDEFINED, 1, BLEND_NONE,
			shadowLayout);
	return cloudShadowPipe;
}

static VkPipeline
getWetPipeline(bool32 msaa)
{
	if(wetPipes[msaa] == VK_NULL_HANDLE)
		wetPipes[msaa] = createPassPipeline(wetFrags[msaa], &TRACE_FORMAT, 1, VK_FORMAT_UNDEFINED, 1, BLEND_NONE, wetLayout);
	return wetPipes[msaa];
}

// optimisation: the occlusion's blend skips the sky by its depth's bounds before it's shaded. not multisampled,
// those would leave a pixel's samples of the sky out that the first sample's blend covers
static bool32
aoSkipsSky(uint32 samples)
{
	return vkGlobals.depthBounds && samples == 1;
}

static VkPipeline
getShadowPipeline(VkFormat format, VkFormat depthFormat, uint32 samples, int32 kind)
{
	// only the clouds test the depth, they're behind what's in front of them
	if(kind != PIPE_CLOUDS && !(kind == PIPE_AO && aoSkipsSky(samples)))
		depthFormat = VK_FORMAT_UNDEFINED;
	for(int32 i = 0; i < numShadowPipes; i++)
		if(shadowPipes[i].format == format && shadowPipes[i].depthFormat == depthFormat &&
		   shadowPipes[i].samples == samples && shadowPipes[i].kind == kind)
			return shadowPipes[i].pipeline;
	if(numShadowPipes >= MAX_SHADOW_PIPES)
		return VK_NULL_HANDLE;
	VkShaderModule frag;
	switch(kind){
	case PIPE_LIGHTS: frag = samples > 1 ? shadowFragLightsMsaa : shadowFragLights; break;
	case PIPE_CLOUDS: frag = cloudBlendFrag; break;
	case PIPE_SCATTER: frag = scatterFrags[samples > 1]; break;
	case PIPE_WET: frag = wetBlendFrags[samples > 1]; break;
	case PIPE_AO: frag = shadowFragAo[samples > 1]; break;
	default: frag = samples > 1 ? shadowFragMsaa : shadowFrag; break;
	}
	VkPipeline pipeline = createPassPipeline(frag, &format, 1, depthFormat, samples,
		kind == PIPE_CLOUDS || kind == PIPE_SCATTER || kind == PIPE_WET ? BLEND_OVER : BLEND_SHADOW,
		kind == PIPE_WET ? wetLayout : shadowLayout, kind == PIPE_AO && depthFormat != VK_FORMAT_UNDEFINED);
	if(pipeline == VK_NULL_HANDLE)
		return VK_NULL_HANDLE;
	RtShadowPipe *p = &shadowPipes[numShadowPipes++];
	p->format = format;
	p->depthFormat = depthFormat;
	p->samples = samples;
	p->kind = kind;
	p->pipeline = pipeline;
	return pipeline;
}

// the passes over the camera's depth
static bool32
startPasses(void)
{
	VkPhysicalDeviceProperties props;
	vkGetPhysicalDeviceProperties(vkGlobals.physDevice, &props);
	// more than the 128 every device has
	if(props.limits.maxPushConstantsSize < sizeof(RtShadowPush) || !createShadowLayout())
		return 0;
	bool32 rays = vkGlobals.rayQuery;
	for(int32 i = 0; i < vkGlobals.numFrames; i++){
		RtFrame *f = &rtFrames[i];
		// rtaccum.comp's sets come out of it too
		VkDescriptorPoolSize sizes[5] = {
			{ VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 8*MAX_SHADOW_SETS },
			{ VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, MAX_SHADOW_SETS },
			{ VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2*MAX_SHADOW_SETS },
			{ VK_DESCRIPTOR_TYPE_SAMPLER, MAX_SHADOW_SETS },
			{ VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 2*MAX_SHADOW_SETS }
		};
		VkDescriptorPoolCreateInfo pinfo = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
		pinfo.maxSets = MAX_SHADOW_SETS;
		pinfo.poolSizeCount = rays ? 5 : 1;
		pinfo.pPoolSizes = sizes;
		if(vkCreateDescriptorPool(vkGlobals.device, &pinfo, nil, &f->shadowPool) != VK_SUCCESS){
			f->shadowPool = VK_NULL_HANDLE;
			return 0;
		}
	}
	return 1;
}

static bool32
startRt(void)
{
	VkPhysicalDeviceAccelerationStructurePropertiesKHR asProps = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR };
	VkPhysicalDeviceProperties2 props = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2 };
	props.pNext = &asProps;
	vkGetPhysicalDeviceProperties2(vkGlobals.physDevice, &props);
	scratchAlign = asProps.minAccelerationStructureScratchOffsetAlignment;
	if(scratchAlign < 1)
		scratchAlign = 1;

	if(!createComputePipeline(rtskin_comp_spv, sizeof(rtskin_comp_spv), sizeof(RtSkinPush), VK_NULL_HANDLE,
	                          &skinLayout, &skinPipeline) ||
	   !createComputePipeline(rtwind_comp_spv, sizeof(rtwind_comp_spv), sizeof(RtWindPush), VK_NULL_HANDLE,
	                          &windLayout, &windPipeline))
		return 0;

	for(int32 i = 0; i < vkGlobals.numFrames; i++){
		RtFrame *f = &rtFrames[i];
		if(!createTlas(&f->tlas, TLAS_MIN_INSTANCES) ||
		   !reserveScratch(f, f->tlas.scratchSize) ||
		   !reserveHost(f, MIN_HOST_SIZE))
			return 0;
		f->hostPos = 0;
		VkDescriptorPoolSize sizes[3] = {
			{ VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, MAX_REFLECT_SETS },
			{ VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2*MAX_REFLECT_SETS },
			{ VK_DESCRIPTOR_TYPE_SAMPLER, MAX_REFLECT_SETS }
		};
		VkDescriptorPoolCreateInfo pinfo = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
		pinfo.maxSets = MAX_REFLECT_SETS;
		pinfo.poolSizeCount = 3;
		pinfo.pPoolSizes = sizes;
		if(vkCreateDescriptorPool(vkGlobals.device, &pinfo, nil, &f->reflectPool) != VK_SUCCESS){
			f->reflectPool = VK_NULL_HANDLE;
			return 0;
		}
	}
	return 1;
}

void
openRt(void)
{
	rtEpoch++;
	if(startPasses() && (!vkGlobals.rayQuery || startRt())){
		passesOpen = 1;
		return;
	}
	closeRt();
	if(vkGlobals.rayQuery){
		RWERROR((ERR_GENERAL, "ray tracing setup failed, no ray traced shadows"));
		// the ssao without it
		vkGlobals.rayQuery = 0;
		if(startPasses()){
			passesOpen = 1;
			return;
		}
		closeRt();
	}
	vkGlobals.bindless = 0;
	RWERROR((ERR_GENERAL, "no passes over the depth, no ambient occlusion"));
}

/*
 * frames
 */

void
rtNewFrame(void)
{
	ZoneScopedN("vk rtNewFrame");
	if(!passesOpen)
		return;
	frameSerial++;
	cloudLayerSet = 0;
	occlusionNewFrame();
	// the frame slot's last passes are done
	RtFrame *f = &rtFrames[vkGlobals.frame];
	vkResetDescriptorPool(vkGlobals.device, f->shadowPool, 0);
	if(f->reflectPool)
		vkResetDescriptorPool(vkGlobals.device, f->reflectPool, 0);
	f->reflectSet = VK_NULL_HANDLE;
}

bool32
rtSupported(void)
{
	return vkGlobals.rayQuery;
}

void
rtSetSun(const V3d *dir, float32 strength, float32 range)
{
	if(!vkGlobals.rayQuery)
		return;
	sunRange = range;
	float32 len = length(*dir);
	if(len > 0.0f){
		sunDir[0] = dir->x/len;
		sunDir[1] = dir->y/len;
		sunDir[2] = dir->z/len;
		sunDir[3] = strength < 0.0f ? 0.0f : strength > 1.0f ? 1.0f : strength;
	}else
		sunDir[3] = 0.0f;
}

void
rtSetAo(float32 strength, float32 radius, float32 range)
{
	aoParams[0] = strength < 0.0f ? 0.0f : strength > 1.0f ? 1.0f : strength;
	aoParams[1] = radius;
	aoParams[2] = range;
	aoParams[3] = 0.0f;
}

void
rtSetSky(float32 strength, float32 length, float32 range)
{
	skyParams[0] = strength < 0.0f ? 0.0f : strength > 1.0f ? 1.0f : strength;
	skyParams[1] = length;
	skyParams[2] = range;
	skyParams[3] = 0.0f;
}

void
rtSetSoftness(float32 sun, float32 lights)
{
	softness[0] = sun < 0.0f ? 0.0f : sun;
	softness[1] = lights < 0.0f ? 0.0f : lights;
}

void
rtSetScatter(const RGBAf *colour, float32 density, float32 length)
{
	scatterParams[0] = colour->red;
	scatterParams[1] = colour->green;
	scatterParams[2] = colour->blue;
	scatterParams[3] = density < 0.0f ? 0.0f : density;
	scatterLength = length;
}

void
rtSetSkyTint(const RGBAf *colour, float32 strength)
{
	// only its colour, the brightness stays. not past twice it, so one channel doesn't blow up
	float32 lum = 0.2126f*colour->red + 0.7152f*colour->green + 0.0722f*colour->blue;
	if(lum < 0.001f)
		lum = 0.001f;
	skyTint[0] = colour->red/lum < 2.0f ? colour->red/lum : 2.0f;
	skyTint[1] = colour->green/lum < 2.0f ? colour->green/lum : 2.0f;
	skyTint[2] = colour->blue/lum < 2.0f ? colour->blue/lum : 2.0f;
	skyTint[3] = strength < 0.0f ? 0.0f : strength > 1.0f ? 1.0f : strength;
}

void
rtSetLights(const RtLight *l, int32 num)
{
	numLights = num < 0 ? 0 : num > RT_MAX_LIGHTS ? RT_MAX_LIGHTS : num;
	memcpy(lights, l, numLights*sizeof(RtLight));
}

void
rtSetReflections(const RtReflectParams *params)
{
	reflectOn = params && vkGlobals.rayQuery && passesOpen;
	if(!reflectOn)
		return;
	RtReflectBlock *b = &reflectBlock;
	memset(b, 0, sizeof(*b));
	memcpy(b->skyTop, &params->skyTop, sizeof(b->skyTop));
	memcpy(b->skyBottom, &params->skyBottom, sizeof(b->skyBottom));
	memcpy(b->ambient, &params->ambient, sizeof(b->ambient));
	memcpy(b->sunColor, &params->sunColor, sizeof(b->sunColor));
	float32 len = length(params->toSun);
	if(len > 0.0f){
		b->toSun[0] = params->toSun.x/len;
		b->toSun[1] = params->toSun.y/len;
		b->toSun[2] = params->toSun.z/len;
	}
	b->fog[0] = params->fogColor.red;
	b->fog[1] = params->fogColor.green;
	b->fog[2] = params->fogColor.blue;
	b->fog[3] = params->fogStart;
	// a fog that ends before it starts would divide by nothing
	b->range[0] = params->fogEnd > params->fogStart + 1.0f ? params->fogEnd : params->fogStart + 1.0f;
	b->range[1] = params->range;
}

void
rtBeginFrame(void)
{
	numInstances = 0;
	numSkins = 0;
	numBones = 0;
	numMeshInfos = 0;
	addSerial++;
}

// deformed this frame, once
static void
addSkin(RtSkin *skin)
{
	if(numSkins >= maxSkins){
		maxSkins = maxSkins ? maxSkins*2 : 64;
		skins = rwResizeT(RtSkin*, skins, maxSkins, MEMDUR_EVENT | ID_DRIVER);
	}
	skins[numSkins++] = skin;
}

static void
addAtomic(Atomic *atomic, const float32 *wind)
{
	if(!vkGlobals.rayQuery)
		return;
	Geometry *geo = atomic->geometry;
	Frame *frame = atomic->getFrame();
	rw::ObjPipeline *pipe = atomic->getPipeline();
	if(geo == nil || frame == nil || pipe->platform != PLATFORM_VULKAN)
		return;
	// casters off the screen may not be drawn yet
	if(geo->instData == nil && (geo->meshHeader == nil || geo->flags & Geometry::NATIVE))
		return;
	pipe->instance(atomic);
	InstanceDataHeader *header = (InstanceDataHeader*)geo->instData;
	if(header == nil || header->platform != PLATFORM_VULKAN || header->totalNumVertex == 0 ||
	   getVkHeader(header)->vbo.buffer == VK_NULL_HANDLE)
		return;
	AttribDesc *pos = findAttrib(header, ATTRIB_POS);
	if(pos == nil || pos->format != VK_FORMAT_R32G32B32_SFLOAT)
		return;

	RtSkin *skin = nil;
	if(findAttrib(header, ATTRIB_WEIGHTS) && findAttrib(header, ATTRIB_INDICES) && Skin::get(geo)){
		RtSkin **ps = PLUGINOFFSET(RtSkin*, atomic, skinOffset);
		if(*ps && ((*ps)->wind || (*ps)->header != header || (*ps)->rtSerial != getVkHeader(header)->rtSerial)){
			destroySkin(*ps);
			*ps = nil;
		}
		if(*ps == nil)
			*ps = createSkin(header);
		skin = *ps;
		if(skin->numGeometries == 0)
			return;
		// skinned and refitted once a frame
		if(skin->addSerial != addSerial){
			skin->addSerial = addSerial;
			if(numBones+MAXBONES > maxBones){
				maxBones = (numBones+MAXBONES)*2;
				bones = rwResizeT(Matrix, bones, maxBones, MEMDUR_EVENT | ID_DRIVER);
			}
			skin->firstBone = numBones;
			skin->numBones = computeSkinMatrices(atomic, &bones[numBones]);
			numBones += skin->numBones;
			addSkin(skin);
		}
	}else if(wind){
		RtSkin **ps = PLUGINOFFSET(RtSkin*, atomic, skinOffset);
		if(*ps && (!(*ps)->wind || (*ps)->header != header || (*ps)->rtSerial != getVkHeader(header)->rtId)){
			destroySkin(*ps);
			*ps = nil;
		}
		if(*ps == nil)
			*ps = createWindSkin(atomic, header);
		skin = *ps;
		bool32 first = skin->addSerial != addSerial;
		skin->addSerial = addSerial;
		// one that doesn't sway has the header's rigid blas
		if(skin->numGeometries == 0)
			skin = nil;
		// swayed and refitted.
		// optimisation: not when it would come out the same, as while the game is paused. every other frame, half
		// of them each, the sway is slow
		else if(first && (!skin->built || skin->windSerial != getVkHeader(header)->rtSerial ||
		                  (((addSerial ^ skin->windIndex) & 1) == 0 &&
		                   memcmp(skin->windParams, wind, sizeof(skin->windParams)) != 0))){
			memcpy(skin->windParams, wind, sizeof(skin->windParams));
			skin->windSerial = getVkHeader(header)->rtSerial;
			addSkin(skin);
		}
	}

	if(numInstances >= maxInstances){
		maxInstances = maxInstances ? maxInstances*2 : 1024;
		instances = rwResizeT(RtInstance, instances, maxInstances, MEMDUR_EVENT | ID_DRIVER);
	}
	RtInstance *inst = &instances[numInstances++];
	setTransform(&inst->transform, frame->getLTM());
	inst->header = skin ? nil : header;
	inst->skin = skin;
	inst->firstMesh = -1;
	// the materials as they are now, the reflections see them
	if(reflectOn){
		if(numMeshInfos + (int32)header->numMeshes > maxMeshInfos){
			maxMeshInfos = (numMeshInfos + header->numMeshes)*2;
			meshInfos = rwResizeT(RtMeshInfo, meshInfos, maxMeshInfos, MEMDUR_EVENT | ID_DRIVER);
		}
		inst->firstMesh = numMeshInfos;
		bool32 modulate = (geo->flags & Geometry::MODULATE) != 0;
		bool32 textured = (geo->flags & (Geometry::TEXTURED | Geometry::TEXTURED2)) != 0;
		for(uint32 i = 0; i < header->numMeshes; i++){
			Material *m = header->inst[i].material;
			RtMeshInfo *mi = &meshInfos[numMeshInfos++];
			RGBA c = modulate ? m->color : RGBA{ 255, 255, 255, 255 };
			mi->color = c.red | c.green<<8 | c.blue<<16 | (uint32)c.alpha<<24;
			mi->texture = textured ? textureSlot(m) : NO_TEXTURE;
		}
	}
}

void
rtAddAtomic(Atomic *atomic)
{
	addAtomic(atomic, nil);
}

void
rtAddWindAtomic(Atomic *atomic, const float32 *wind)
{
	addAtomic(atomic, wind);
}

// a skinned instance's bounds in the world, a sphere that reaches every ray SKIN_BOUND_ALL
static void
skinBound(RtInstance *inst, float32 *out)
{
	RtSkin *skin = inst->skin;
	const float32 *b = skin->bound;
	if(b[3] < 0.0f){
		out[0] = out[1] = out[2] = 0.0f;
		out[3] = SKIN_BOUND_ALL;
		return;
	}
	float32 c[3], r;
	// rtskin.comp's vertices are weighed sums of the bind pose's moved by the bones: in the box round where
	// they take its bounds, and the origin for weights under 1
	float32 lo[3] = { 0.0f, 0.0f, 0.0f };
	float32 hi[3] = { 0.0f, 0.0f, 0.0f };
	for(int32 i = 0; i < skin->numBones; i++){
		Matrix *m = &bones[skin->firstBone + i];
		float32 p[3] = {
			m->right.x*b[0] + m->up.x*b[1] + m->at.x*b[2] + m->pos.x,
			m->right.y*b[0] + m->up.y*b[1] + m->at.y*b[2] + m->pos.y,
			m->right.z*b[0] + m->up.z*b[1] + m->at.z*b[2] + m->pos.z
		};
		float32 s = b[3]*sqrtf(dot(m->right, m->right) + dot(m->up, m->up) + dot(m->at, m->at));
		for(int32 j = 0; j < 3; j++){
			lo[j] = p[j] - s < lo[j] ? p[j] - s : lo[j];
			hi[j] = p[j] + s > hi[j] ? p[j] + s : hi[j];
		}
	}
	r = 0.0f;
	for(int32 j = 0; j < 3; j++){
		c[j] = (lo[j] + hi[j])*0.5f;
		r += (hi[j] - lo[j])*(hi[j] - lo[j]);
	}
	// weights may add up to a little more than 1
	r = sqrtf(r)*0.5f*1.01f + 0.01f;
	const VkTransformMatrixKHR *t = &inst->transform;
	float32 scale = 0.0f;
	for(int32 j = 0; j < 3; j++){
		out[j] = t->matrix[j][0]*c[0] + t->matrix[j][1]*c[1] + t->matrix[j][2]*c[2] + t->matrix[j][3];
		scale += t->matrix[j][0]*t->matrix[j][0] + t->matrix[j][1]*t->matrix[j][1] + t->matrix[j][2]*t->matrix[j][2];
	}
	out[3] = r*sqrtf(scale);
}

// the skinned instances' bounds of the build
static void
findSkinBounds(void)
{
	ZoneScopedN("rt skin bounds");
	numSkinBounds = 0;
	for(int32 i = 0; i < numInstances; i++){
		if(instances[i].skin == nil || instances[i].skin->wind)
			continue;
		if(numSkinBounds >= maxSkinBounds){
			maxSkinBounds = maxSkinBounds ? maxSkinBounds*2 : 64;
			skinBounds = (float32(*)[4])rwResize(skinBounds, maxSkinBounds*4*sizeof(float32), MEMDUR_EVENT | ID_DRIVER);
		}
		skinBound(&instances[i], skinBounds[numSkinBounds++]);
	}
}

// the blases of a build, one command takes at most SCRATCH_BATCH of scratch
struct RtBuild
{
	VkAccelerationStructureBuildGeometryInfoKHR *infos;
	const VkAccelerationStructureBuildRangeInfoKHR **ranges;
	VkDeviceSize *scratchOffsets;	// ~0 where a new command starts
	RtBlas **queried;	// rigid ones, for their compacted size
	int32 numInfos;
	int32 numQueried;
};

// new rigid blases into the build, their indices into the frame's host buffer.
// the ones with alpha tested meshes keep theirs
static void
addRigidBuilds(RtFrame *f, RtBuild *b, int32 numNew, VkAccelerationStructureGeometryKHR *geoms,
	VkAccelerationStructureBuildRangeInfoKHR *ranges, uint32 *counts, VkDeviceSize *scratch)
{
	ZoneScopedN("rt rigid builds");
	int32 g = 0;
	for(int32 i = 0; i < numNew; i++){
		InstanceDataHeader *header = newHeaders[i];
		InstanceDataHeaderVk *h = getVkHeader(header);
		RtBlas *blas = h->blas;
		AttribDesc *pos = findAttrib(header, ATTRIB_POS);
		VkDeviceAddress vertices = getBufferAddress(&h->vbo) + pos->offset;
		int32 g0 = g;
		uint32 offset = 0;
		InstanceData *inst = header->inst;
		for(uint32 j = 0; j < header->numMeshes; j++, inst++){
			int32 type = casterType(header, inst->material);
			if(type == CAST_NONE)
				continue;
			uint32 nt;
			VkDeviceAddress indices;
			if(blas->geometries){
				nt = meshTriangles(header, inst, (uint16*)(blas->indices.data + offset));
				indices = blas->indices.address + offset;
				RtGeometry *rg = &blas->geometries[g-g0];
				rg->numTriangles = nt;
				rg->indexOffset = offset;
				rg->mesh = j;
				rg->alpha = type == CAST_ALPHA;
				offset = alignSize(offset + nt*3*2, 4);
			}else{
				VkDeviceSize at = f->hostPos;
				nt = meshTriangles(header, inst, (uint16*)(f->host.data + at));
				indices = f->host.address + at;
				f->hostPos = alignSize(at + nt*3*2, 4);
			}
			setTriangles(&geoms[g], vertices, pos->stride, header->totalNumVertex, indices, type == CAST_ALPHA);
			memset(&ranges[g], 0, sizeof(ranges[g]));
			ranges[g].primitiveCount = nt;
			counts[g] = nt;
			g++;
		}
		if(blas->geometries)
			vmaFlushAllocation(vkGlobals.allocator, blas->indices.alloc, 0, VK_WHOLE_SIZE);
		VkAccelerationStructureBuildGeometryInfoKHR *info = &b->infos[b->numInfos];
		*info = { VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR };
		info->type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
		info->flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR |
			VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR;
		info->mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
		info->geometryCount = g - g0;
		info->pGeometries = &geoms[g0];
		VkAccelerationStructureBuildSizesInfoKHR sizes = { VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR };
		vkGetAccelerationStructureBuildSizesKHR(vkGlobals.device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
			info, &counts[g0], &sizes);
		if(!createAs(&blas->as, VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR, sizes.accelerationStructureSize)){
			blas->state = BLAS_EMPTY;
			continue;
		}
		info->dstAccelerationStructure = blas->as.as;
		b->ranges[b->numInfos] = &ranges[g0];
		scratch[b->numInfos] = sizes.buildScratchSize;
		b->numInfos++;
		b->queried[b->numQueried++] = blas;
	}
}

// skinned and wind blases: built the first time, refitted after
static void
addSkinBuilds(RtBuild *b, VkAccelerationStructureGeometryKHR *geoms,
	VkAccelerationStructureBuildRangeInfoKHR *ranges, VkDeviceSize *scratch)
{
	ZoneScopedN("rt skin builds");
	for(int32 i = 0; i < numSkins; i++){
		RtSkin *skin = skins[i];
		VkAccelerationStructureGeometryKHR *g = geoms;
		for(int32 j = 0; j < skin->numGeometries; j++){
			setTriangles(&geoms[j], skin->positions.address, 12, skin->numVertices,
				skin->indices.address + skin->geometries[j].indexOffset, skin->geometries[j].alpha);
			memset(&ranges[j], 0, sizeof(ranges[j]));
			ranges[j].primitiveCount = skin->geometries[j].numTriangles;
		}
		VkAccelerationStructureBuildGeometryInfoKHR *info = &b->infos[b->numInfos];
		*info = { VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR };
		info->type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
		info->flags = skin->buildFlags;
		info->mode = skin->built ? VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR :
			VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
		info->srcAccelerationStructure = skin->built ? skin->as.as : VK_NULL_HANDLE;
		info->dstAccelerationStructure = skin->as.as;
		info->geometryCount = skin->numGeometries;
		info->pGeometries = g;
		b->ranges[b->numInfos] = ranges;
		scratch[b->numInfos] = skin->built ? skin->updateScratch : skin->buildScratch;
		b->numInfos++;
		skin->built = 1;
		geoms += skin->numGeometries;
		ranges += skin->numGeometries;
	}
}

// what this frame slot built last time is done, its compacted copies replace them
static void
compactBlases(VkCommandBuffer cmd, RtFrame *f)
{
	if(f->numQueries == 0)
		return;
	ZoneScopedN("rt compact");
	uint64 *sizes = rwNewT(uint64, f->numQueries, MEMDUR_FUNCTION | ID_DRIVER);
	VkResult res = vkGetQueryPoolResults(vkGlobals.device, f->queries, 0, f->numQueries,
		f->numQueries*sizeof(uint64), sizes, sizeof(uint64), VK_QUERY_RESULT_64_BIT);
	for(int32 i = 0; i < f->numQueries; i++){
		RtBlas *b = f->queried[i];
		if(b == nil)
			continue;
		b->queryFrame = -1;
		if(res != VK_SUCCESS || sizes[i] == 0 || sizes[i] >= b->as.buf.size)
			continue;
		RtAs compact;
		if(!createAs(&compact, VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR, sizes[i]))
			continue;
		VkCopyAccelerationStructureInfoKHR copy = { VK_STRUCTURE_TYPE_COPY_ACCELERATION_STRUCTURE_INFO_KHR };
		copy.src = b->as.as;
		copy.dst = compact.as;
		copy.mode = VK_COPY_ACCELERATION_STRUCTURE_MODE_COMPACT_KHR;
		vkCmdCopyAccelerationStructureKHR(cmd, &copy);
		retireAs(&b->as);
		b->as = compact;
	}
	rwFree(sizes);
	f->numQueries = 0;
}

static bool32
reserveQueries(RtFrame *f, int32 n)
{
	if(n <= f->maxQueries)
		return 1;
	// nothing of this frame slot is in flight
	if(f->queries)
		vkDestroyQueryPool(vkGlobals.device, f->queries, nil);
	f->queries = VK_NULL_HANDLE;
	f->maxQueries = f->maxQueries*2 > n ? f->maxQueries*2 : n;
	if(f->maxQueries < MIN_QUERIES)
		f->maxQueries = MIN_QUERIES;
	VkQueryPoolCreateInfo info = { VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO };
	info.queryType = VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR;
	info.queryCount = f->maxQueries;
	if(vkCreateQueryPool(vkGlobals.device, &info, nil, &f->queries) != VK_SUCCESS){
		f->queries = VK_NULL_HANDLE;
		f->maxQueries = 0;
		return 0;
	}
	f->queried = rwResizeT(RtBlas*, f->queried, f->maxQueries, MEMDUR_EVENT | ID_DRIVER);
	return 1;
}

// what an attribute's offset is to the shaders, NO_ATTRIB if it isn't there as they read it
static uint32
attribOffset(InstanceDataHeader *header, uint32 index, VkFormat format)
{
	AttribDesc *a = findAttrib(header, index);
	return a && a->format == format ? a->offset/4 : NO_ATTRIB;
}

// an instance's geometries in the table: the shadows test the alpha tested ones' textures, the reflections read all
// of them with the materials as they were added
static void
writeHitGeometries(RtHitGeometry *out, RtInstance *inst, InstanceDataHeader *header, RtGeometry *geometries,
	int32 numGeometries, VkDeviceAddress indices)
{
	AttribDesc *pos = findAttrib(header, ATTRIB_POS);
	uint32 uvOffset = attribOffset(header, ATTRIB_TEXCOORDS0, VK_FORMAT_R32G32_SFLOAT);
	uint32 colorOffset = attribOffset(header, ATTRIB_COLOR, VK_FORMAT_R8G8B8A8_UNORM);
	uint32 normalOffset = attribOffset(header, ATTRIB_NORMAL, VK_FORMAT_R32G32B32_SFLOAT);
	VkDeviceAddress vertices = getBufferAddress(&getVkHeader(header)->vbo);
	for(int32 j = 0; j < numGeometries; j++){
		RtGeometry *rg = &geometries[j];
		RtHitGeometry *hg = &out[j];
		Material *m = header->inst[rg->mesh].material;
		hg->indices = indices + rg->indexOffset;
		hg->vertices = vertices;
		hg->stride = pos->stride/4;
		hg->uvOffset = uvOffset;
		hg->lod = alphaTestLod(m);
		hg->colorOffset = colorOffset;
		hg->normalOffset = normalOffset;
		hg->flags = rg->alpha ? GEOMETRY_ALPHA : 0;
		if(inst->firstMesh >= 0){
			RtMeshInfo *mi = &meshInfos[inst->firstMesh + rg->mesh];
			hg->texture = mi->texture;
			hg->color = mi->color;
		}else{
			hg->texture = rg->alpha ? textureSlot(m) : NO_TEXTURE;
			hg->color = 0xFFFFFFFF;
		}
	}
}

// the reflections' set of this build: its tlas, its geometries and the reflections' parameters
static void
writeReflectSet(RtFrame *f, VkDeviceSize paramsPos)
{
	ZoneScopedN("rt reflect set");
	VkDescriptorSetAllocateInfo ainfo = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
	ainfo.descriptorPool = f->reflectPool;
	ainfo.descriptorSetCount = 1;
	ainfo.pSetLayouts = &reflectSetLayout;
	VkDescriptorSet set;
	f->reflectSet = VK_NULL_HANDLE;
	if(f->reflectPool == VK_NULL_HANDLE ||
	   vkAllocateDescriptorSets(vkGlobals.device, &ainfo, &set) != VK_SUCCESS)
		return;
	VkWriteDescriptorSetAccelerationStructureKHR as = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR };
	as.accelerationStructureCount = 1;
	as.pAccelerationStructures = &f->tlas.as.as;
	VkDescriptorBufferInfo bufs[2];
	bufs[0].buffer = f->geometryBuf;
	bufs[0].offset = f->geometryPos;
	bufs[0].range = f->geometrySize;
	bufs[1].buffer = f->host.buf;
	bufs[1].offset = paramsPos;
	bufs[1].range = sizeof(RtReflectBlock);
	VkWriteDescriptorSet w[3] = {};
	for(int32 i = 0; i < 3; i++){
		w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
		w[i].dstSet = set;
		w[i].descriptorCount = 1;
	}
	w[0].dstBinding = REFLECT_BINDING_TLAS;
	w[0].pNext = &as;
	w[0].descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
	w[1].dstBinding = REFLECT_BINDING_GEOMETRIES;
	w[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
	w[1].pBufferInfo = &bufs[0];
	w[2].dstBinding = REFLECT_BINDING_PARAMS;
	w[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
	w[2].pBufferInfo = &bufs[1];
	vkUpdateDescriptorSets(vkGlobals.device, 3, w, 0, nil);
	f->reflectSet = set;
	f->reflectSerial = frameSerial;
	// the render state binds it again
	dirtyCmdState();
}

// the next build tries them again
static void
dropNewBlases(int32 numNew)
{
	for(int32 i = 0; i < numNew; i++){
		InstanceDataHeaderVk *h = getVkHeader(newHeaders[i]);
		destroyBlas(h->blas);
		h->blas = nil;
	}
}

void
rtBuild(void)
{
	if(!vkGlobals.rayQuery)
		return;
	// the acquire's wait isn't the build's
	beginFrame();
	if(!vkGlobals.frameStarted)
		return;
	ZoneScopedN("rtBuild");
	RtFrame *f = &rtFrames[vkGlobals.frame];
	bool32 first = f->serial != frameSerial;
	if(first)
		f->hostPos = 0;
	dropOldWindSkins();

	// headers without a blas get one
	int32 numNew = 0;
	int32 numGeoms = 0;
	VkDeviceSize numIndices = 0;
	{
		ZoneScopedN("rt blas setup");
		for(int32 i = 0; i < numInstances; i++){
			InstanceDataHeader *header = instances[i].header;
			if(header == nil)
				continue;
			// the reflections read every blas's triangles, one built without them is built again
			RtBlas *old = getVkHeader(header)->blas;
			if(old && reflectOn && old->state == BLAS_BUILT && old->geometries == nil){
				destroyBlas(old);
				getVkHeader(header)->blas = nil;
			}
			if(getVkHeader(header)->blas)
				continue;
			RtBlas *blas = rwNewT(RtBlas, 1, MEMDUR_EVENT | ID_DRIVER);
			memset(blas, 0, sizeof(*blas));
			blas->state = BLAS_BUILT;
			blas->queryFrame = -1;
			getVkHeader(header)->blas = blas;
			int32 ng = 0;
			uint32 ni = 0;
			bool32 alpha = 0;
			InstanceData *inst = header->inst;
			// each mesh starts 4 aligned, the shadow pass reads words
			for(uint32 j = 0; j < header->numMeshes; j++, inst++){
				int32 type = casterType(header, inst->material);
				if(type != CAST_NONE){
					ni += alignSize(maxMeshIndices(header, inst), 2);
					ng++;
				}
				if(type == CAST_ALPHA)
					alpha = 1;
			}
			if(ng == 0 || ni == 0){
				blas->state = BLAS_EMPTY;
				continue;
			}
			// the shadow pass reads alpha tested triangles and the reflections all of them, they get their own indices
			blas->alpha = alpha;
			if(alpha || reflectOn){
				if(!createRtBuffer(&blas->indices, ni*2,
				                   VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR, BUFFER_MAPPED, 4)){
					blas->state = BLAS_EMPTY;
					continue;
				}
				blas->geometries = rwNewT(RtGeometry, ng, MEMDUR_EVENT | ID_DRIVER);
				blas->numGeometries = ng;
				ni = 0;
			}
			if(numNew >= maxNewHeaders){
				maxNewHeaders = maxNewHeaders ? maxNewHeaders*2 : 256;
				newHeaders = rwResizeT(InstanceDataHeader*, newHeaders, maxNewHeaders, MEMDUR_EVENT | ID_DRIVER);
			}
			newHeaders[numNew++] = header;
			numGeoms += ng;
			numIndices += ni;
		}
	}
	int32 numSkinGeoms = 0;
	for(int32 i = 0; i < numSkins; i++)
		numSkinGeoms += skins[i]->numGeometries;
	// the shadow pass's alpha tested geometries or the reflections' all, at least one for the descriptor
	uint32 numAlpha = 1;
	for(int32 i = 0; i < numInstances; i++){
		RtInstance *inst = &instances[i];
		if(inst->skin)
			numAlpha += inst->skin->alpha || reflectOn ? inst->skin->numGeometries : 0;
		else
			numAlpha += getVkHeader(inst->header)->blas->numGeometries;
	}

	// everything the gpu reads from the host this build
	VkDeviceSize instSize = numInstances*sizeof(VkAccelerationStructureInstanceKHR);
	VkDeviceSize boneSize = numBones*sizeof(Matrix);
	VkDeviceSize alphaSize = numAlpha*sizeof(RtHitGeometry);
	VkDeviceSize boundsSize = (MAX_SKIN_BOUNDS+1)*4*sizeof(float32);
	VkDeviceSize lightSize = boundsSize + numLights*sizeof(RtLight);
	VkDeviceSize hostSize = alignSize(instSize, HOST_ALIGN) + alignSize(boneSize, HOST_ALIGN) +
		alignSize(alphaSize, HOST_ALIGN) + alignSize(lightSize, HOST_ALIGN) +
		MAX_VIEW_BOUNDS*lightBlockSize() + alignSize(numIndices*2, HOST_ALIGN) +
		alignSize(sizeof(RtReflectBlock), HOST_ALIGN);
	if(numInstances > (int32)f->tlas.maxInstances){
		uint32 max = f->tlas.maxInstances*2;
		if(max < (uint32)numInstances)
			max = numInstances;
		RtTlas tlas;
		if(!createTlas(&tlas, max)){
			dropNewBlases(numNew);
			return;
		}
		retireTlas(&f->tlas);
		f->tlas = tlas;
	}
	if(!reserveHost(f, hostSize)){
		dropNewBlases(numNew);
		return;
	}
	VkDeviceSize instPos = allocHost(f, instSize);
	VkDeviceSize bonePos = allocHost(f, boneSize);
	VkDeviceSize alphaPos = allocHost(f, alphaSize);
	VkDeviceSize lightPos = allocHost(f, lightSize);
	VkDeviceSize reflectPos = allocHost(f, sizeof(RtReflectBlock));
	memcpy(f->host.data + reflectPos, &reflectBlock, sizeof(RtReflectBlock));
	f->viewBoundsPos = allocHost(f, MAX_VIEW_BOUNDS*lightBlockSize());
	f->numViewBounds = 0;
	if(boneSize)
		memcpy(f->host.data + bonePos, bones, boneSize);
	findSkinBounds();
	if(numLights)
		memcpy(f->host.data + lightPos + boundsSize, lights, numLights*sizeof(RtLight));
	f->lightAddress = f->host.address + lightPos;
	f->lightPos = lightPos;
	f->numLights = numLights;
	writeLightBlock(f, lightPos, nil);
	int32 numHazy = 0;
	for(int32 i = 0; i < numLights; i++)
		if(lights[i].haze[0] > 0.0f || lights[i].haze[1] > 0.0f || lights[i].haze[2] > 0.0f)
			numHazy++;
	f->haze = numHazy > 0;
	TracyPlot("rt lights", (int64)numLights);
	TracyPlot("rt hazy lights", (int64)numHazy);

	bool wasRendering = inRendering();
	endRendering();
	VkCommandBuffer cmd = recordCmd();
	TracyVkZone(tracyCtx, cmd, "rt build");
	// uploads and the last builds of anything, readers of what is rebuilt
	memoryBarrier(cmd,
		VK_PIPELINE_STAGE_2_COPY_BIT | VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR |
		VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
		VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
		VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR |
		VK_ACCESS_2_SHADER_WRITE_BIT,
		VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
		VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT |
		VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR);
	// the blases this frame slot built last time are done, their compacted copies replace them
	if(first){
		TracyVkZone(tracyCtx, cmd, "rt compact");
		compactBlases(cmd, f);
		reserveQueries(f, numNew);
		f->serial = frameSerial;
	}

	RtBuild b;
	int32 numInfos = numNew + numSkins;
	int32 totalGeoms = numGeoms + numSkinGeoms;
	b.infos = rwNewT(VkAccelerationStructureBuildGeometryInfoKHR, numInfos, MEMDUR_FUNCTION | ID_DRIVER);
	b.ranges = rwNewT(const VkAccelerationStructureBuildRangeInfoKHR*, numInfos, MEMDUR_FUNCTION | ID_DRIVER);
	b.scratchOffsets = rwNewT(VkDeviceSize, numInfos, MEMDUR_FUNCTION | ID_DRIVER);
	b.queried = rwNewT(RtBlas*, numNew, MEMDUR_FUNCTION | ID_DRIVER);
	b.numInfos = 0;
	b.numQueried = 0;
	VkAccelerationStructureGeometryKHR *geoms = rwNewT(VkAccelerationStructureGeometryKHR, totalGeoms, MEMDUR_FUNCTION | ID_DRIVER);
	VkAccelerationStructureBuildRangeInfoKHR *ranges = rwNewT(VkAccelerationStructureBuildRangeInfoKHR, totalGeoms, MEMDUR_FUNCTION | ID_DRIVER);
	uint32 *counts = rwNewT(uint32, numGeoms, MEMDUR_FUNCTION | ID_DRIVER);
	VkDeviceSize *scratch = rwNewT(VkDeviceSize, numInfos, MEMDUR_FUNCTION | ID_DRIVER);
	addRigidBuilds(f, &b, numNew, geoms, ranges, counts, scratch);
	addSkinBuilds(&b, geoms+numGeoms, ranges+numGeoms, scratch);
	f->hostPos = alignSize(f->hostPos, HOST_ALIGN);
#ifdef TRACY_ENABLE
	int64 numSkinRefits = 0, numWindRefits = 0, numRefitTris = 0;
	for(int32 i = 0; i < numSkins; i++){
		if(skins[i]->wind)
			numWindRefits++;
		else
			numSkinRefits++;
		for(int32 j = 0; j < skins[i]->numGeometries; j++)
			numRefitTris += skins[i]->geometries[j].numTriangles;
	}
	TracyPlot("rt new blases", (int64)numNew);
	TracyPlot("rt skin refits", numSkinRefits);
	TracyPlot("rt wind refits", numWindRefits);
	TracyPlot("rt refit triangles", numRefitTris);
#endif

	// scratch of the batches, then of the tlas
	VkDeviceSize pos = 0;
	VkDeviceSize maxScratch = f->tlas.scratchSize;
	for(int32 i = 0; i < b.numInfos; i++){
		pos = alignSize(pos, scratchAlign);
		if(pos > 0 && pos + scratch[i] > SCRATCH_BATCH)
			pos = 0;
		b.scratchOffsets[i] = pos;
		pos += scratch[i];
		if(pos > maxScratch)
			maxScratch = pos;
	}
	bool32 ok = reserveScratch(f, maxScratch);
	for(int32 i = 0; i < b.numInfos; i++)
		b.infos[i].scratchData.deviceAddress = f->scratch.address + b.scratchOffsets[i];

	if(ok){
		if(numSkins){
			{
				TracyVkZone(tracyCtx, cmd, "rt skin");
				bool32 bound = 0;
				for(int32 i = 0; i < numSkins; i++){
					RtSkin *skin = skins[i];
					if(skin->wind)
						continue;
					if(!bound){
						vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, skinPipeline);
						bound = 1;
					}
					RtSkinPush push;
					push.src = getBufferAddress(&getVkHeader(skin->header)->vbo);
					push.bones = f->host.address + bonePos + skin->firstBone*sizeof(Matrix);
					push.dst = skin->positions.address;
					push.stride = skin->stride;
					push.posOffset = skin->posOffset;
					push.weightOffset = skin->weightOffset;
					push.indexOffset = skin->indexOffset;
					push.numVertices = skin->numVertices;
					vkCmdPushConstants(cmd, skinLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
					vkCmdDispatch(cmd, (skin->numVertices + SKIN_GROUP_SIZE-1)/SKIN_GROUP_SIZE, 1, 1);
				}
			}
			{
				TracyVkZone(tracyCtx, cmd, "rt wind");
				bool32 bound = 0;
				for(int32 i = 0; i < numSkins; i++){
					RtSkin *skin = skins[i];
					if(!skin->wind)
						continue;
					if(!bound){
						vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, windPipeline);
						bound = 1;
					}
					RtWindPush push;
					push.src = getBufferAddress(&getVkHeader(skin->header)->vbo);
					push.dst = skin->positions.address;
					memcpy(push.wind, skin->windParams, sizeof(push.wind));
					push.stride = skin->stride;
					push.posOffset = skin->posOffset;
					push.colorOffset = skin->colorOffset;
					push.numVertices = skin->numVertices;
					vkCmdPushConstants(cmd, windLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
					vkCmdDispatch(cmd, (skin->numVertices + WIND_GROUP_SIZE-1)/WIND_GROUP_SIZE, 1, 1);
				}
			}
			memoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
				VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, VK_ACCESS_2_SHADER_READ_BIT);
			// the push constants of the render state's layout are gone
			dirtyCmdState();
		}

		TracyVkZone(tracyCtx, cmd, "rt blas");
		int32 start = 0;
		for(int32 i = 1; i <= b.numInfos; i++){
			if(i < b.numInfos && b.scratchOffsets[i] != 0)
				continue;
			vkCmdBuildAccelerationStructuresKHR(cmd, i-start, &b.infos[start], &b.ranges[start]);
			// the next batch reuses the scratch
			if(i < b.numInfos)
				memoryBarrier(cmd, VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
					VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
					VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
					VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR);
			start = i;
		}
		memoryBarrier(cmd, VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
			VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
			VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
			VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR);

		// compacted sizes, what doesn't fit the pool isn't compacted
		int32 nq = b.numQueried;
		if(nq > f->maxQueries - f->numQueries)
			nq = f->maxQueries - f->numQueries;
		if(nq > 0){
			VkAccelerationStructureKHR *ases = rwNewT(VkAccelerationStructureKHR, nq, MEMDUR_FUNCTION | ID_DRIVER);
			for(int32 i = 0; i < nq; i++){
				RtBlas *blas = b.queried[i];
				ases[i] = blas->as.as;
				blas->queryFrame = vkGlobals.frame;
				blas->query = f->numQueries + i;
				f->queried[blas->query] = blas;
			}
			// optimisation: only the queries written, not the pool every frame
			vkCmdResetQueryPool(cmd, f->queries, f->numQueries, nq);
			vkCmdWriteAccelerationStructuresPropertiesKHR(cmd, nq, ases,
				VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR, f->queries, f->numQueries);
			f->numQueries += nq;
			rwFree(ases);
		}
	}else{
		// nothing was built
		dropNewBlases(numNew);
		for(int32 i = 0; i < numSkins; i++)
			skins[i]->built = 0;
	}

	// the instances of everything that has a blas.
	// alpha tested ones have their geometries in the table from the custom index on, with reflections all of them
	uint32 numTable = 1;
	uint32 n = 0;
	{
		ZoneScopedN("rt instances");
		if(numInstances > maxBuildInstances){
			maxBuildInstances = maxInstances;
			buildInstances = rwResizeT(VkAccelerationStructureInstanceKHR, buildInstances, maxBuildInstances,
				MEMDUR_EVENT | ID_DRIVER);
		}
		if(numAlpha > maxBuildTable){
			maxBuildTable = maxBuildTable*2 > numAlpha ? maxBuildTable*2 : numAlpha;
			buildTable = rwResizeT(RtHitGeometry, buildTable, maxBuildTable, MEMDUR_EVENT | ID_DRIVER);
		}
		VkAccelerationStructureInstanceKHR *out = buildInstances;
		RtHitGeometry *table = buildTable;
		memset(&table[0], 0xFF, sizeof(table[0]));
		tableSerial++;
		for(int32 i = 0; ok && i < numInstances; i++){
			RtInstance *inst = &instances[i];
			VkDeviceAddress address;
			InstanceDataHeader *header;
			RtBlas *blas = nil;
			RtGeometry *geometries;
			int32 numGeometries;
			VkDeviceAddress indices;
			bool32 alpha;
			if(inst->skin){
				RtSkin *skin = inst->skin;
				address = skin->as.address;
				header = skin->header;
				geometries = skin->geometries;
				numGeometries = skin->numGeometries;
				indices = skin->indices.address;
				alpha = skin->alpha;
			}else{
				blas = getVkHeader(inst->header)->blas;
				address = blas->state == BLAS_BUILT ? blas->as.address : 0;
				header = inst->header;
				geometries = blas->geometries;
				numGeometries = geometries ? blas->numGeometries : 0;
				indices = blas->indices.address;
				alpha = blas->alpha;
			}
			if(address == 0)
				continue;
			if(!alpha && !reflectOn)
				numGeometries = 0;
			uint32 index = 0;
			if(numGeometries){
				index = numTable;
				writeHitGeometries(&table[numTable], inst, header, geometries, numGeometries, indices);
				numTable += numGeometries;
				// optimisation: instances of a blas whose materials are the same share its rows
				if(blas && blas->tableSerial == tableSerial &&
				   memcmp(&table[blas->tableIndex], &table[index], numGeometries*sizeof(RtHitGeometry)) == 0){
					numTable = index;
					index = blas->tableIndex;
				}else if(blas){
					blas->tableSerial = tableSerial;
					blas->tableIndex = index;
				}
			}
			out[n].transform = inst->transform;
			out[n].instanceCustomIndex = index;
			// keep in sync with rttrace.frag's MASK_. the wind's sway hardly moves them, they occlude as the rigid ones
			out[n].mask = inst->skin && !inst->skin->wind ? 0x02 : 0x01;
			out[n].instanceShaderBindingTableRecordOffset = 0;
			out[n].flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR |
				(alpha ? 0 : VK_GEOMETRY_INSTANCE_FORCE_OPAQUE_BIT_KHR);
			out[n].accelerationStructureReference = address;
			n++;
		}
		memcpy(f->host.data + instPos, out, n*sizeof(VkAccelerationStructureInstanceKHR));
		memcpy(f->host.data + alphaPos, table, numTable*sizeof(RtHitGeometry));
	}
	f->geometryBuf = f->host.buf;
	f->geometryPos = alphaPos;
	f->geometrySize = numTable*sizeof(RtHitGeometry);
	vmaFlushAllocation(vkGlobals.allocator, f->host.alloc, 0, VK_WHOLE_SIZE);
	if(ok){
		TracyVkZone(tracyCtx, cmd, "rt tlas");
		recordTlasBuild(cmd, f, f->host.address + instPos, buildInstances, n);
		memoryBarrier(cmd, VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
			VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
			VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
			VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR);
		builtSerial = frameSerial;
		if(reflectOn)
			writeReflectSet(f, reflectPos);
	}
	TracyPlot("rt tlas instances", (int64)n);

	rwFree(scratch);
	rwFree(counts);
	rwFree(ranges);
	rwFree(geoms);
	rwFree(b.queried);
	rwFree(b.scratchOffsets);
	rwFree(b.ranges);
	rwFree(b.infos);
	if(wasRendering)
		beginRendering();
}

/*
 * shadow pass
 */

// m and out are column major
static bool32
invertMatrix4(const double *m, double *out)
{
	double inv[16];
	inv[0] = m[5]*m[10]*m[15] - m[5]*m[11]*m[14] - m[9]*m[6]*m[15] + m[9]*m[7]*m[14] + m[13]*m[6]*m[11] - m[13]*m[7]*m[10];
	inv[4] = -m[4]*m[10]*m[15] + m[4]*m[11]*m[14] + m[8]*m[6]*m[15] - m[8]*m[7]*m[14] - m[12]*m[6]*m[11] + m[12]*m[7]*m[10];
	inv[8] = m[4]*m[9]*m[15] - m[4]*m[11]*m[13] - m[8]*m[5]*m[15] + m[8]*m[7]*m[13] + m[12]*m[5]*m[11] - m[12]*m[7]*m[9];
	inv[12] = -m[4]*m[9]*m[14] + m[4]*m[10]*m[13] + m[8]*m[5]*m[14] - m[8]*m[6]*m[13] - m[12]*m[5]*m[10] + m[12]*m[6]*m[9];
	inv[1] = -m[1]*m[10]*m[15] + m[1]*m[11]*m[14] + m[9]*m[2]*m[15] - m[9]*m[3]*m[14] - m[13]*m[2]*m[11] + m[13]*m[3]*m[10];
	inv[5] = m[0]*m[10]*m[15] - m[0]*m[11]*m[14] - m[8]*m[2]*m[15] + m[8]*m[3]*m[14] + m[12]*m[2]*m[11] - m[12]*m[3]*m[10];
	inv[9] = -m[0]*m[9]*m[15] + m[0]*m[11]*m[13] + m[8]*m[1]*m[15] - m[8]*m[3]*m[13] - m[12]*m[1]*m[11] + m[12]*m[3]*m[9];
	inv[13] = m[0]*m[9]*m[14] - m[0]*m[10]*m[13] - m[8]*m[1]*m[14] + m[8]*m[2]*m[13] + m[12]*m[1]*m[10] - m[12]*m[2]*m[9];
	inv[2] = m[1]*m[6]*m[15] - m[1]*m[7]*m[14] - m[5]*m[2]*m[15] + m[5]*m[3]*m[14] + m[13]*m[2]*m[7] - m[13]*m[3]*m[6];
	inv[6] = -m[0]*m[6]*m[15] + m[0]*m[7]*m[14] + m[4]*m[2]*m[15] - m[4]*m[3]*m[14] - m[12]*m[2]*m[7] + m[12]*m[3]*m[6];
	inv[10] = m[0]*m[5]*m[15] - m[0]*m[7]*m[13] - m[4]*m[1]*m[15] + m[4]*m[3]*m[13] + m[12]*m[1]*m[7] - m[12]*m[3]*m[5];
	inv[14] = -m[0]*m[5]*m[14] + m[0]*m[6]*m[13] + m[4]*m[1]*m[14] - m[4]*m[2]*m[13] - m[12]*m[1]*m[6] + m[12]*m[2]*m[5];
	inv[3] = -m[1]*m[6]*m[11] + m[1]*m[7]*m[10] + m[5]*m[2]*m[11] - m[5]*m[3]*m[10] - m[9]*m[2]*m[7] + m[9]*m[3]*m[6];
	inv[7] = m[0]*m[6]*m[11] - m[0]*m[7]*m[10] - m[4]*m[2]*m[11] + m[4]*m[3]*m[10] + m[8]*m[2]*m[7] - m[8]*m[3]*m[6];
	inv[11] = -m[0]*m[5]*m[11] + m[0]*m[7]*m[9] + m[4]*m[1]*m[11] - m[4]*m[3]*m[9] - m[8]*m[1]*m[7] + m[8]*m[3]*m[5];
	inv[15] = m[0]*m[5]*m[10] - m[0]*m[6]*m[9] - m[4]*m[1]*m[10] + m[4]*m[2]*m[9] + m[8]*m[1]*m[6] - m[8]*m[2]*m[5];
	double det = m[0]*inv[0] + m[1]*inv[4] + m[2]*inv[8] + m[3]*inv[12];
	if(det == 0.0)
		return 0;
	for(int32 i = 0; i < 16; i++)
		out[i] = inv[i]/det;
	return 1;
}

// from the camera's gl clip space back to the world, without the camera's position for precision
static bool32
setShadowPush(RtShadowPush *push, Camera *cam)
{
	const float32 *proj = (const float32*)&cam->devProj;
	float32 view[16];
	memcpy(view, &cam->devView, sizeof(view));
	view[12] = view[13] = view[14] = 0.0f;
	double vp[16], inv[16];
	for(int32 c = 0; c < 4; c++)
		for(int32 r = 0; r < 4; r++){
			double sum = 0.0;
			for(int32 k = 0; k < 4; k++)
				sum += (double)proj[k*4+r]*view[c*4+k];
			vp[c*4+r] = sum;
		}
	if(!invertMatrix4(vp, inv))
		return 0;
	memcpy(shadowViewProj, vp, sizeof(shadowViewProj));
	for(int32 i = 0; i < 16; i++)
		push->invViewProj[i] = (float32)inv[i];
	V3d pos = cam->getFrame()->getLTM()->pos;
	push->camPos[0] = pos.x;
	push->camPos[1] = pos.y;
	push->camPos[2] = pos.z;
	push->camPos[3] = sunRange;
	memcpy(push->sun, sunDir, sizeof(push->sun));
	memcpy(push->ao, aoParams, sizeof(push->ao));
	memcpy(push->sky, skyParams, sizeof(push->sky));
	memcpy(push->skyTint, skyTint, sizeof(push->skyTint));
	push->frame[0] = (float32)(frameSerial & 1023);
	push->frame[1] = softness[0];
	push->frame[2] = softness[1];
	push->frame[3] = scatterLength;
	memcpy(push->scatter, scatterParams, sizeof(push->scatter));
	push->lights[0] = push->lights[1] = 0;
	push->numLights = 0;
	push->stage = 0;
	memset(push->clouds, 0, sizeof(push->clouds));
	memset(push->cloudCover, 0, sizeof(push->cloudCover));
	if(cloudLayerSet){
		push->clouds[0] = cloudDrift[0];
		push->clouds[1] = cloudDrift[1];
		push->clouds[2] = cloudLayer.bottom;
		push->clouds[3] = cloudLayer.thickness;
		push->cloudCover[0] = cloudLayer.coverage;
		push->cloudCover[1] = cloudLayer.shadow;
	}
	return 1;
}

// the passes work in the pixels of the camera's viewport
static void
setPassPush(RtShadowPush *push, DepthReadPass *pass)
{
	Rect r = pass->rect;
	push->rect[0] = r.x;
	push->rect[1] = r.y;
	push->rect[2] = r.w;
	push->rect[3] = r.h;
	push->pixelToNdc[0] = 2.0f/r.w;
	push->pixelToNdc[2] = -1.0f - 2.0f*r.x/r.w;
	// gl's y is up, the image's rows go down unless they're bottom up
	if(pass->bottomUp){
		push->pixelToNdc[1] = 2.0f/r.h;
		push->pixelToNdc[3] = -1.0f - 2.0f*r.y/r.h;
	}else{
		push->pixelToNdc[1] = -2.0f/r.h;
		push->pixelToNdc[3] = 1.0f + 2.0f*r.y/r.h;
	}
}

// rays: the ray traced passes' bindings too. what's read as the trace and the lights, the history and the haze
static VkDescriptorSet
allocShadowSet(RtFrame *f, VkImageView depthView, bool32 rays, VkImageView traceView, VkImageView lightView,
	VkImageView histTraceView, VkImageView histLightView, VkImageView hazeView)
{
	VkDescriptorSetAllocateInfo ainfo = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
	ainfo.descriptorPool = f->shadowPool;
	ainfo.descriptorSetCount = 1;
	ainfo.pSetLayouts = &shadowSetLayout;
	VkDescriptorSet set;
	if(vkAllocateDescriptorSets(vkGlobals.device, &ainfo, &set) != VK_SUCCESS)
		return VK_NULL_HANDLE;
	VkWriteDescriptorSetAccelerationStructureKHR as = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR };
	as.accelerationStructureCount = 1;
	as.pAccelerationStructures = &f->tlas.as.as;
	VkDescriptorImageInfo depth;
	depth.sampler = shadowSampler;
	depth.imageView = depthView;
	depth.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
	VkDescriptorBufferInfo geometries;
	geometries.buffer = f->geometryBuf;
	geometries.offset = f->geometryPos;
	geometries.range = f->geometrySize;
	VkDescriptorImageInfo trace;
	trace.sampler = shadowSampler;
	trace.imageView = traceView;
	trace.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	VkDescriptorImageInfo light;
	light.sampler = shadowSampler;
	light.imageView = lightView;
	light.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	VkDescriptorImageInfo hist[2];
	hist[0].sampler = shadowSampler;
	hist[0].imageView = histTraceView;
	hist[0].imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	hist[1] = hist[0];
	hist[1].imageView = histLightView;
	VkDescriptorImageInfo haze = hist[0];
	haze.imageView = hazeView;
	// the clouds' shadows, a blank volume before they have their noise
	if(rays && noiseImage.view == VK_NULL_HANDLE && blankVolume.view == VK_NULL_HANDLE){
		static const uint8 blank[2] = { 0, 0 };
		if(!createVolume(&blankVolume, 1, blank))
			return VK_NULL_HANDLE;
	}
	VkDescriptorImageInfo noise;
	noise.sampler = noiseSampler;
	noise.imageView = noiseImage.view ? noiseImage.view : blankVolume.view;
	noise.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	// renderPasses made it first
	VkDescriptorImageInfo cloudShadow;
	cloudShadow.sampler = noiseSampler;
	cloudShadow.imageView = cloudShadowImage.view;
	cloudShadow.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	// all but the sampler, the depth and the trace first
	VkWriteDescriptorSet w[10] = {};
	static const uint32 bindings[10] = {
		SHADOW_BINDING_DEPTH, SHADOW_BINDING_TRACE, SHADOW_BINDING_TLAS, SHADOW_BINDING_GEOMETRIES,
		SHADOW_BINDING_LIGHT, SHADOW_BINDING_NOISE, SHADOW_BINDING_HIST_TRACE, SHADOW_BINDING_HIST_LIGHT,
		SHADOW_BINDING_CLOUD_SHADOW, SHADOW_BINDING_HAZE
	};
	for(int32 i = 0; i < 10; i++){
		w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
		w[i].dstSet = set;
		w[i].dstBinding = bindings[i];
		w[i].descriptorCount = 1;
	}
	w[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
	w[0].pImageInfo = &depth;
	w[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
	w[1].pImageInfo = &trace;
	w[2].pNext = &as;
	w[2].descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
	w[3].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
	w[3].pBufferInfo = &geometries;
	w[4].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
	w[4].pImageInfo = &light;
	w[5].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
	w[5].pImageInfo = &noise;
	w[6].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
	w[6].pImageInfo = &hist[0];
	w[7].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
	w[7].pImageInfo = &hist[1];
	w[8].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
	w[8].pImageInfo = &cloudShadow;
	w[9].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
	w[9].pImageInfo = &haze;
	vkUpdateDescriptorSets(vkGlobals.device, rays ? 10 : 2, w, 0, nil);
	return set;
}

// how much of a frame goes into the history: the sun's shadow and the clouds', the lights' and the scattered light's,
// they change faster, and the occlusion's: its texels go through all 16 of their block's directions in 16 frames
static const float32 ACCUM_SHADOW = 0.15f;
static const float32 ACCUM_LIGHTS = 0.3f;
static const float32 ACCUM_AO = 1.0f/16.0f;
// the occlusion's while the camera stays: the mean of all its frames since, so it settles instead of staying alive,
// down to this, so what moves still shows
static const float32 ACCUM_AO_STILL = 1.0f/64.0f;
// a camera that jumped further has no history
static const float32 ACCUM_MAX_MOVE = 20.0f;

// both frames' history images, a new one has none
static bool32
reserveHistory(VkCommandBuffer cmd, uint32 width, uint32 height)
{
	for(int32 i = 0; i < 2; i++){
		// rtaccum.comp writes them
		if(!reserveImageUsage(&histTrace[i], &histTraceLayout[i], TRACE_FORMAT, width, height, VK_IMAGE_USAGE_STORAGE_BIT) ||
		   !reserveImageUsage(&histLight[i], &histLightLayout[i], LIGHT_FORMAT, width, height, VK_IMAGE_USAGE_STORAGE_BIT))
			return 0;
		// they're bound before they're written
		if(histTraceLayout[i] == VK_IMAGE_LAYOUT_UNDEFINED || histLightLayout[i] == VK_IMAGE_LAYOUT_UNDEFINED){
			histValid = 0;
			transitionImage(cmd, histTrace[i].image, VK_IMAGE_ASPECT_COLOR_BIT, histTraceLayout[i],
				VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
			transitionImage(cmd, histLight[i].image, VK_IMAGE_ASPECT_COLOR_BIT, histLightLayout[i],
				VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
			histTraceLayout[i] = histLightLayout[i] = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
		}
	}
	return 1;
}

// the trace's targets, written in a half resolution pass
static void
beginHalfPass(VkCommandBuffer cmd, VkExtent2D half, RtImage **images, VkImageLayout **layouts, uint32 num)
{
	VkRenderingAttachmentInfo color[2];
	for(uint32 i = 0; i < num; i++){
		transitionImage(cmd, images[i]->image, VK_IMAGE_ASPECT_COLOR_BIT, *layouts[i],
			VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
		color[i] = { VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
		color[i].imageView = images[i]->view;
		color[i].imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
		color[i].loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
		color[i].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
	}
	VkRenderingInfo info = { VK_STRUCTURE_TYPE_RENDERING_INFO };
	info.renderArea.extent = half;
	info.layerCount = 1;
	info.colorAttachmentCount = num;
	info.pColorAttachments = color;
	vkCmdBeginRendering(cmd, &info);
	VkViewport vp = { 0.0f, 0.0f, (float)half.width, (float)half.height, 0.0f, 1.0f };
	VkRect2D sc = { { 0, 0 }, half };
	vkCmdSetViewport(cmd, 0, 1, &vp);
	vkCmdSetScissor(cmd, 0, 1, &sc);
}

static void
endHalfPass(VkCommandBuffer cmd, RtImage **images, VkImageLayout **layouts, uint32 num)
{
	vkCmdEndRendering(cmd);
	for(uint32 i = 0; i < num; i++){
		transitionImage(cmd, images[i]->image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
			VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
		*layouts[i] = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	}
}

// rtaccum.comp's set: this frame's trace and the last frame's history read, this frame's history written
static VkDescriptorSet
allocAccumSet(RtFrame *f, int32 cur)
{
	VkDescriptorSetAllocateInfo ainfo = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
	ainfo.descriptorPool = f->shadowPool;
	ainfo.descriptorSetCount = 1;
	ainfo.pSetLayouts = &accumSetLayout;
	VkDescriptorSet set;
	if(vkAllocateDescriptorSets(vkGlobals.device, &ainfo, &set) != VK_SUCCESS)
		return VK_NULL_HANDLE;
	static const uint32 bindings[NUM_ACCUM_BINDINGS] = {
		SHADOW_BINDING_TRACE, SHADOW_BINDING_LIGHT, SHADOW_BINDING_HIST_TRACE, SHADOW_BINDING_HIST_LIGHT,
		ACCUM_BINDING_OUT_TRACE, ACCUM_BINDING_OUT_LIGHT
	};
	VkImageView views[NUM_ACCUM_BINDINGS] = {
		traceImage.view, lightImage.view, histTrace[histCur].view, histLight[histCur].view,
		histTrace[cur].view, histLight[cur].view
	};
	VkDescriptorImageInfo images[NUM_ACCUM_BINDINGS];
	VkWriteDescriptorSet w[NUM_ACCUM_BINDINGS] = {};
	for(int32 i = 0; i < NUM_ACCUM_BINDINGS; i++){
		bool32 out = i >= 4;
		images[i].sampler = out ? VK_NULL_HANDLE : shadowSampler;
		images[i].imageView = views[i];
		images[i].imageLayout = out ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
		w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
		w[i].dstSet = set;
		w[i].dstBinding = bindings[i];
		w[i].descriptorCount = 1;
		w[i].descriptorType = out ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
		w[i].pImageInfo = &images[i];
	}
	vkUpdateDescriptorSets(vkGlobals.device, NUM_ACCUM_BINDINGS, w, 0, nil);
	return set;
}

// this frame's trace into the history, where the last frame's was: the blend reads it
static bool32
accumulate(VkCommandBuffer cmd, RtShadowPush *push, VkExtent2D half)
{
	int32 cur = histCur ^ 1;
	VkDescriptorSet set = allocAccumSet(&rtFrames[vkGlobals.frame], cur);
	if(set == VK_NULL_HANDLE)
		return 0;
	TracyVkZone(tracyCtx, cmd, "rt accumulate");
	RtAccumPush ap;
	memcpy(&ap, push, offsetof(RtAccumPush, reproject));
	for(int32 i = 0; i < 16; i++)
		ap.reproject[i] = (float32)histViewProj[i];
	float32 move = 0.0f;
	for(int32 i = 0; i < 3; i++){
		ap.camDelta[i] = push->camPos[i] - histCamPos[i];
		move += ap.camDelta[i]*ap.camDelta[i];
	}
	bool32 valid = histValid && histSerial + 1 == frameSerial && memcmp(histRect, push->rect, sizeof(histRect)) == 0 &&
		move < ACCUM_MAX_MOVE*ACCUM_MAX_MOVE;
	ap.camDelta[3] = valid ? 1.0f : 0.0f;
	ap.accum[0] = ACCUM_SHADOW;
	ap.accum[1] = ACCUM_LIGHTS;
	bool32 still = valid && move == 0.0f && memcmp(histViewProj, shadowViewProj, sizeof(histViewProj)) == 0;
	histStillFrames = still ? histStillFrames + 1 : 0;
	float32 ao = 1.0f/(1.0f/ACCUM_AO + histStillFrames);
	ap.accum[2] = ao > ACCUM_AO_STILL ? ao : ACCUM_AO_STILL;
	ap.accum[3] = 0.0f;

	// the trace's targets and the last history's writes, and this one's last readers, the blends and the last
	// accumulation. fragment too, the transitions below go on from there
	memoryBarrier(cmd, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
		VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_SHADER_WRITE_BIT,
		VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
		VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
	RtImage *images[2] = { &histTrace[cur], &histLight[cur] };
	VkImageLayout *layouts[2] = { &histTraceLayout[cur], &histLightLayout[cur] };
	for(int32 i = 0; i < 2; i++){
		transitionImage(cmd, images[i]->image, VK_IMAGE_ASPECT_COLOR_BIT, *layouts[i], VK_IMAGE_LAYOUT_GENERAL);
		*layouts[i] = VK_IMAGE_LAYOUT_GENERAL;
	}
	vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, accumPipeline);
	vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, accumLayout, 0, 1, &set, 0, nil);
	vkCmdPushConstants(cmd, accumLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ap), &ap);
	vkCmdDispatch(cmd, (half.width + ACCUM_GROUP_SIZE-1)/ACCUM_GROUP_SIZE, (half.height + ACCUM_GROUP_SIZE-1)/ACCUM_GROUP_SIZE, 1);
	for(int32 i = 0; i < 2; i++){
		transitionImage(cmd, images[i]->image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL,
			VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
		*layouts[i] = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	}

	histCur = cur;
	histSerial = frameSerial;
	memcpy(histViewProj, shadowViewProj, sizeof(histViewProj));
	memcpy(histCamPos, push->camPos, sizeof(histCamPos));
	memcpy(histRect, push->rect, sizeof(histRect));
	histValid = 1;
	return 1;
}

// the clouds' shadow below them for the trace. optimisation: marched again only when they or the sun change, the
// drift only moves where it's read
static bool32
renderCloudShadow(VkCommandBuffer cmd, RtShadowPush *push, VkDescriptorSet set)
{
	// all lit without the shadow or with the sun this low, as cloudshadow.frag has it
	float32 key[6] = {};
	if(push->cloudCover[1] > 0.0f && push->sun[2] > 0.01f){
		key[0] = push->sun[0];
		key[1] = push->sun[1];
		key[2] = push->sun[2];
		key[3] = push->clouds[2];
		key[4] = push->clouds[3];
		key[5] = push->cloudCover[0];
	}
	if(cloudShadowLayout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL && cloudShadowNoise == noiseImage.view &&
	   memcmp(key, cloudShadowKey, sizeof(key)) == 0)
		return 1;
	VkPipeline pipeline = getCloudShadowPipeline();
	if(pipeline == VK_NULL_HANDLE)
		return 0;
	TracyVkZone(tracyCtx, cmd, "clouds shadow");
	VkExtent2D size = { CLOUD_SHADOW_SIZE, CLOUD_SHADOW_SIZE };
	RtImage *images[1] = { &cloudShadowImage };
	VkImageLayout *layouts[1] = { &cloudShadowLayout };
	beginHalfPass(cmd, size, images, layouts, 1);
	vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
	vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, shadowLayout, 0, 1, &set, 0, nil);
	vkCmdPushConstants(cmd, shadowLayout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(*push), push);
	vkCmdDraw(cmd, 3, 1, 0, 0);
	endHalfPass(cmd, images, layouts, 1);
	memcpy(cloudShadowKey, key, sizeof(key));
	cloudShadowNoise = noiseImage.view;
	return 1;
}

// the most any colour of the lights the camera sees can add up to, those of rtSetLights as rtBuild has them
static float32
viewLightBound(RtFrame *f, Camera *cam)
{
	float32 bound = 0.0f;
	for(int32 i = 0; i < f->numLights; i++){
		RtLight *l = &lights[i];
		float32 c = l->color[0];
		if(l->color[1] > c) c = l->color[1];
		if(l->color[2] > c) c = l->color[2];
		if(c <= 0.0f)
			continue;
		// what it lights is within its range
		Sphere s;
		s.center = l->pos;
		s.radius = l->range;
		if(cam->frustumTestSphere(&s) != Camera::SPHEREOUTSIDE)
			bound += c;
	}
	return bound;
}

// the half resolution pass, traced with rays or ssaoMode's estimator, then its blend onto the camera's pixels. the
// traced one is gathered over the frames first, the blend reads that, and the air's scattered light is added after
static void
renderPasses(RtShadowPush *push, Camera *cam, bool32 rays, int32 ssaoMode)
{
	VkCommandBuffer cmd;
	VkPipeline shadow;
	VkPipeline scatter = VK_NULL_HANDLE;
	VkPipeline haze = VK_NULL_HANDLE;
	uint32 scatterBits = 0;
	VkDescriptorSet blendSet;
	bool32 skipSky;
	{
		// the camera's pass ends for its depth to be read, then the half resolution one
		TracyVkZone(tracyCtx, cmd, "depth pass half res");
		DepthReadPass pass;
		if(!beginDepthReadPass(&pass))
			return;
		cmd = recordCmd();
		setPassPush(push, &pass);
		// pixels per unit at a distance of 1
		push->ao[3] = fabsf(cam->devProj.up.y)*pass.rect.h*0.5f;
		RtFrame *f = &rtFrames[vkGlobals.frame];
		// a texel per 2x2 pixels
		VkExtent2D half = { (uint32)(pass.rect.w+1)/2, (uint32)(pass.rect.h+1)/2 };
		bool32 msaa = pass.samples > 1;
		VkPipeline trace = rays ? getTracePipeline(msaa) : getSsaoPipeline(ssaoMode, msaa);
		shadow = getShadowPipeline(pass.colorFormat, pass.depthFormat, pass.samples,
			!rays ? PIPE_AO : push->numLights > 0 ? PIPE_LIGHTS : PIPE_SHADOW);
		// the blend's rendering has the depth too, read only, for its bounds
		skipSky = !rays && aoSkipsSky(pass.samples);
		// optimisation: the lights' haze at half resolution, added with the sun's in one pass
		if(rays && push->scatter[3] > 0.0f && push->sun[3] > 0.0f)
			scatterBits |= SCATTER_SUN;
		if(rays && push->numLights > 0 && rtFrames[vkGlobals.frame].haze){
			haze = getHazePipeline(msaa);
			if(haze && reserveImage(&hazeImage, &hazeLayout, HAZE_FORMAT, half.width, half.height))
				scatterBits |= SCATTER_LIGHTS;
		}
		if(scatterBits)
			scatter = getShadowPipeline(pass.colorFormat, pass.depthFormat, pass.samples, PIPE_SCATTER);
		VkDescriptorSet set = VK_NULL_HANDLE;
		blendSet = VK_NULL_HANDLE;
		if(trace && shadow &&
		   reserveImage(&traceImage, &traceLayout, TRACE_FORMAT, half.width, half.height)){
			if(!rays)
				set = blendSet = allocShadowSet(f, pass.depthView, 0, traceImage.view, VK_NULL_HANDLE,
					VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE);
			else if(reserveImage(&lightImage, &lightLayout, LIGHT_FORMAT, half.width, half.height) &&
			        reserveHistory(cmd, half.width, half.height) &&
			        reserveImage(&cloudShadowImage, &cloudShadowLayout, CLOUD_SHADOW_FORMAT,
			                     CLOUD_SHADOW_SIZE, CLOUD_SHADOW_SIZE)){
				int32 cur = histCur ^ 1;
				// the trace and the accumulation read this frame's trace and the last frame's history, the blend
				// the haze. what's bound for no haze isn't read
				set = allocShadowSet(f, pass.depthView, 1, traceImage.view, lightImage.view,
					histTrace[histCur].view, histLight[histCur].view, lightImage.view);
				blendSet = allocShadowSet(f, pass.depthView, 1, histTrace[cur].view, histLight[cur].view,
					histTrace[histCur].view, histLight[histCur].view,
					scatterBits & SCATTER_LIGHTS ? hazeImage.view : lightImage.view);
			}
		}
		if(set == VK_NULL_HANDLE || blendSet == VK_NULL_HANDLE || (rays && !renderCloudShadow(cmd, push, set))){
			endDepthReadPass(0);
			return;
		}

		{
			TracyVkZone(tracyCtx, cmd, "half res trace");
			RtImage *images[2] = { &traceImage, &lightImage };
			VkImageLayout *layouts[2] = { &traceLayout, &lightLayout };
			beginHalfPass(cmd, half, images, layouts, rays ? 2 : 1);
			VkDescriptorSet sets[2] = { set, textureSet };
			vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, trace);
			vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, shadowLayout, 0, rays ? 2 : 1, sets, 0, nil);
			vkCmdPushConstants(cmd, shadowLayout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(*push), push);
			vkCmdDraw(cmd, 3, 1, 0, 0);
			endHalfPass(cmd, images, layouts, rays ? 2 : 1);
		}
		if(scatterBits & SCATTER_LIGHTS){
			TracyVkZone(tracyCtx, cmd, "light scatter");
			RtImage *images[1] = { &hazeImage };
			VkImageLayout *layouts[1] = { &hazeLayout };
			beginHalfPass(cmd, half, images, layouts, 1);
			vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, haze);
			vkCmdDraw(cmd, 3, 1, 0, 0);
			endHalfPass(cmd, images, layouts, 1);
		}
		if(rays){
			if(!accumulate(cmd, push, half)){
				endDepthReadPass(0);
				return;
			}
			// the compute pass's push constants replaced them
			vkCmdPushConstants(cmd, shadowLayout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(*push), push);
		}
	}

	beginDepthReadColor(skipSky);
	{
		TracyVkZone(tracyCtx, cmd, "depth pass blend");
		VkDescriptorSet sets[2] = { blendSet, textureSet };
		vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, shadowLayout, 0, rays ? 2 : 1, sets, 0, nil);
		vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, shadow);
		vkCmdDraw(cmd, 3, 1, 0, 0);
		// the blend at most doubles what's there, the lights brighten it further in more. a stage at least doubles
		// what the ones before it could add, 1, 2, 4, the least where nothing else lights it.
		// optimisation: one only when the lights in view together can add more than those before it
		float32 bound = push->numLights > 0 ? viewLightBound(&rtFrames[vkGlobals.frame], cam) : 0.0f;
		if(bound > 1.0f){
			TracyVkZone(tracyCtx, cmd, "light stages");
			for(uint32 stage = 1; stage < NUM_LIGHT_STAGES && bound > (float32)(1 << (stage-1)); stage++){
				push->stage = stage;
				vkCmdPushConstants(cmd, shadowLayout, VK_SHADER_STAGE_FRAGMENT_BIT,
					offsetof(RtShadowPush, stage), sizeof(push->stage), &push->stage);
				vkCmdDraw(cmd, 3, 1, 0, 0);
			}
		}
		if(scatter){
			TracyVkZone(tracyCtx, cmd, "scatter");
			push->stage = scatterBits;
			vkCmdPushConstants(cmd, shadowLayout, VK_SHADER_STAGE_FRAGMENT_BIT,
				offsetof(RtShadowPush, stage), sizeof(push->stage), &push->stage);
			vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, scatter);
			vkCmdDraw(cmd, 3, 1, 0, 0);
		}
	}
	// the render state's pipeline, sets and push constants are bound again
	dirtyCmdState();
	endDepthReadPass(1);
}

// the bounds of the skinned instances that may be near the trace's short rays, and the lights after them.
// optimisation: with the camera, only those near it
static void
writeLightBlock(RtFrame *f, VkDeviceSize pos, const float32 *cam)
{
	float32 *out = (float32*)(f->host.data + pos);
	int32 n = 0;
	// as far as the occlusion's rays start, at their longest
	float32 reach = aoParams[2]*1.01f + aoParams[1] + 1.0f;
	for(int32 i = 0; aoParams[0] > 0.0f && i < numSkinBounds; i++){
		const float32 *s = skinBounds[i];
		if(cam){
			float32 dx = s[0] - cam[0], dy = s[1] - cam[1], dz = s[2] - cam[2];
			float32 r = reach + s[3];
			if(dx*dx + dy*dy + dz*dz >= r*r)
				continue;
		}
		// more than it tests, every ray reaches them
		if(n == MAX_SKIN_BOUNDS){
			out[0] = out[1] = out[2] = 0.0f;
			out[3] = SKIN_BOUND_ALL;
			n = 1;
			break;
		}
		memcpy(&out[n*4], s, 4*sizeof(float32));
		n++;
	}
	memset(&out[n*4], 0, 4*sizeof(float32));
	VkDeviceSize boundsSize = (MAX_SKIN_BOUNDS+1)*4*sizeof(float32);
	// optimisation: from rtSetLights's, the host buffer is write combined
	if(pos != f->lightPos)
		memcpy(f->host.data + pos + boundsSize, lights, f->numLights*sizeof(RtLight));
	vmaFlushAllocation(vkGlobals.allocator, f->host.alloc, pos, boundsSize + f->numLights*sizeof(RtLight));
}

static VkDeviceSize
lightBlockSize(void)
{
	return alignSize((MAX_SKIN_BOUNDS+1)*4*sizeof(float32) + RT_MAX_LIGHTS*sizeof(RtLight), HOST_ALIGN);
}

// the camera's own copy of the frame's bounds and lights while there's room, the frame's after
static VkDeviceAddress
viewBounds(RtFrame *f, const float32 *cam)
{
	if(f->numViewBounds >= MAX_VIEW_BOUNDS)
		return f->lightAddress;
	VkDeviceSize pos = f->viewBoundsPos + f->numViewBounds*lightBlockSize();
	f->numViewBounds++;
	writeLightBlock(f, pos, cam);
	return f->host.address + pos;
}

void
rtRenderShadows(void)
{
	ZoneScopedN("rtRenderShadows");
	// rays only through this frame's tlas
	if(!vkGlobals.rayQuery || builtSerial != frameSerial)
		return;
	RtFrame *f = &rtFrames[vkGlobals.frame];
	if(sunDir[3] <= 0.0f && aoParams[0] <= 0.0f && f->numLights == 0 && !(cloudLayerSet && cloudLayer.shadow > 0.0f))
		return;
	Camera *cam = (Camera*)engine->currentCamera;
	RtShadowPush push;
	if(cam == nil || !setShadowPush(&push, cam))
		return;
	VkDeviceAddress lights = viewBounds(f, push.camPos);
	push.lights[0] = (uint32)lights;
	push.lights[1] = (uint32)(lights >> 32);
	push.numLights = f->numLights;
	TracyVkZone(tracyCtx, recordCmd(), "rt shadows");
	renderPasses(&push, cam, 1, 0);
}

/*
 * reflections
 */

bool32
rtReflectionsReady(void)
{
	RtFrame *f = &rtFrames[vkGlobals.frame];
	return reflectOn && builtSerial == frameSerial && f->reflectSet != VK_NULL_HANDLE && f->reflectSerial == frameSerial;
}

void
rtBindReflectSets(void)
{
	if(!rtReflectionsReady())
		return;
	VkDescriptorSet sets[2] = { rtFrames[vkGlobals.frame].reflectSet, textureSet };
	streamBindSets(pipelineLayout, SET_RT_REFLECT, 2, sets, 0, nil);
}

// how far from the camera the ground is wet, it fades out from the start. keep in sync with rtwet.frag's use of u_ao
static const float32 WET_FADE_START = 60.0f;
static const float32 WET_RANGE = 80.0f;

// the depth and the wet pass's image, for rtwetblend.frag
static VkDescriptorSet
allocWetSet(RtFrame *f, VkImageView depthView, VkImageView traceView)
{
	VkDescriptorSetAllocateInfo ainfo = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
	ainfo.descriptorPool = f->shadowPool;
	ainfo.descriptorSetCount = 1;
	ainfo.pSetLayouts = &shadowSetLayout;
	VkDescriptorSet set;
	if(vkAllocateDescriptorSets(vkGlobals.device, &ainfo, &set) != VK_SUCCESS)
		return VK_NULL_HANDLE;
	VkDescriptorImageInfo img[2];
	img[0].sampler = shadowSampler;
	img[0].imageView = depthView;
	img[0].imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
	img[1].sampler = shadowSampler;
	img[1].imageView = traceView;
	img[1].imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	VkWriteDescriptorSet w[2] = {};
	for(int32 i = 0; i < 2; i++){
		w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
		w[i].dstSet = set;
		w[i].dstBinding = i == 0 ? SHADOW_BINDING_DEPTH : SHADOW_BINDING_TRACE;
		w[i].descriptorCount = 1;
		w[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
		w[i].pImageInfo = &img[i];
	}
	vkUpdateDescriptorSets(vkGlobals.device, 2, w, 0, nil);
	return set;
}

void
rtRenderWet(float32 wetness, float32 ripples, float32 time)
{
	ZoneScopedN("rtRenderWet");
	if(wetness <= 0.0f || !rtReflectionsReady())
		return;
	Camera *cam = (Camera*)engine->currentCamera;
	RtShadowPush push;
	if(cam == nil || !setShadowPush(&push, cam))
		return;
	push.ao[0] = wetness > 1.0f ? 1.0f : wetness;
	push.ao[1] = WET_FADE_START;
	push.ao[2] = WET_RANGE;
	push.ao[3] = 0.0f;
	// the wet passes have no clouds, rtwetblend.frag's ripples go in their place
	memset(push.clouds, 0, sizeof(push.clouds));
	push.clouds[0] = ripples > 1.0f ? 1.0f : ripples < 0.0f ? 0.0f : ripples;
	push.clouds[1] = time;
	RtFrame *f = &rtFrames[vkGlobals.frame];
	TracyVkZone(tracyCtx, cmd, "rt wet");
	// the camera's pass ends for its depth to be read, the reflections are traced at half resolution and blended
	// onto it. the trace's image is free, the shadows' pass writes it after
	DepthReadPass pass;
	if(!beginDepthReadPass(&pass))
		return;
	VkCommandBuffer cmd = recordCmd();
	setPassPush(&push, &pass);
	VkExtent2D half = { (uint32)(pass.rect.w+1)/2, (uint32)(pass.rect.h+1)/2 };
	bool32 msaa = pass.samples > 1;
	VkPipeline trace = getWetPipeline(msaa);
	VkPipeline blend = getShadowPipeline(pass.colorFormat, pass.depthFormat, pass.samples, PIPE_WET);
	VkDescriptorSet set = VK_NULL_HANDLE;
	if(trace && blend && reserveImage(&traceImage, &traceLayout, TRACE_FORMAT, half.width, half.height))
		set = allocWetSet(f, pass.depthView, traceImage.view);
	if(set == VK_NULL_HANDLE){
		endDepthReadPass(0);
		return;
	}

	VkDescriptorSet sets[3] = { set, textureSet, f->reflectSet };
	{
		TracyVkZone(tracyCtx, cmd, "rt wet trace");
		RtImage *images[1] = { &traceImage };
		VkImageLayout *layouts[1] = { &traceLayout };
		beginHalfPass(cmd, half, images, layouts, 1);
		vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, trace);
		vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, wetLayout, 0, 3, sets, 0, nil);
		vkCmdPushConstants(cmd, wetLayout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(push), &push);
		vkCmdDraw(cmd, 3, 1, 0, 0);
		endHalfPass(cmd, images, layouts, 1);
	}

	beginDepthReadColor(0);
	{
		TracyVkZone(tracyCtx, cmd, "rt wet blend");
		vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, blend);
		vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, wetLayout, 0, 3, sets, 0, nil);
		vkCmdPushConstants(cmd, wetLayout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(push), &push);
		vkCmdDraw(cmd, 3, 1, 0, 0);
	}
	// the render state's pipeline, sets and push constants are bound again
	dirtyCmdState();
	endDepthReadPass(1);
}

bool32
ssaoSupported(void)
{
	return passesOpen;
}

void
ssaoRender(int32 mode, float32 strength, float32 radius, float32 range)
{
	ZoneScopedN("ssaoRender");
	if(!passesOpen || strength <= 0.0f || mode < SSAO_SIMPLE || mode > SSAO_GTAO)
		return;
	Camera *cam = (Camera*)engine->currentCamera;
	RtShadowPush push;
	if(cam == nil || !setShadowPush(&push, cam))
		return;
	push.sun[3] = 0.0f;
	// no cloud shadow, only the traced shadows have it
	push.cloudCover[0] = push.cloudCover[1] = 0.0f;
	push.ao[0] = strength > 1.0f ? 1.0f : strength;
	push.ao[1] = radius;
	push.ao[2] = range;
	TracyVkZone(tracyCtx, recordCmd(), "ssao");
	renderPasses(&push, cam, 0, mode);
}

/*
 * the scene copy
 */

// only the depth, without the ray traced passes' bindings
static VkDescriptorSet
allocDepthSet(RtFrame *f, VkImageView depthView)
{
	VkDescriptorSetAllocateInfo ainfo = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
	ainfo.descriptorPool = f->shadowPool;
	ainfo.descriptorSetCount = 1;
	ainfo.pSetLayouts = &shadowSetLayout;
	VkDescriptorSet set;
	if(vkAllocateDescriptorSets(vkGlobals.device, &ainfo, &set) != VK_SUCCESS)
		return VK_NULL_HANDLE;
	VkDescriptorImageInfo depth;
	depth.sampler = shadowSampler;
	depth.imageView = depthView;
	depth.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
	VkWriteDescriptorSet w = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
	w.dstSet = set;
	w.dstBinding = SHADOW_BINDING_DEPTH;
	w.descriptorCount = 1;
	w.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
	w.pImageInfo = &depth;
	vkUpdateDescriptorSets(vkGlobals.device, 1, &w, 0, nil);
	return set;
}

bool32
sceneCopySupported(void)
{
	return passesOpen;
}

static void
destroySceneLevels(SceneLevels *l)
{
	for(int32 i = 0; i < l->numLevels; i++)
		if(l->views[i])
			vkDestroyImageView(vkGlobals.device, l->views[i], nil);
	memset(l, 0, sizeof(*l));
}

static void
destroySceneLevelsCB(void *arg)
{
	destroySceneLevels((SceneLevels*)arg);
	rwFree(arg);
}

// before the levels' image goes, frames in flight may still use the views
static void
retireSceneLevels(void)
{
	if(sceneLevels.image == VK_NULL_HANDLE)
		return;
	SceneLevels *old = rwNewT(SceneLevels, 1, MEMDUR_EVENT | ID_DRIVER);
	*old = sceneLevels;
	deferDestroy(destroySceneLevelsCB, old);
	memset(&sceneLevels, 0, sizeof(sceneLevels));
}

static void
closeSceneLevels(void)
{
	VkDevice dev = vkGlobals.device;
	destroySceneLevels(&sceneLevels);
	for(int32 i = 0; i < VK_MAX_FRAMES; i++){
		if(levelsPools[i])
			vkDestroyDescriptorPool(dev, levelsPools[i], nil);
		levelsPools[i] = VK_NULL_HANDLE;
		levelsSerials[i] = 0;
	}
	for(int32 i = 0; i < 2; i++){
		if(levelsPipelines[i])
			vkDestroyPipeline(dev, levelsPipelines[i], nil);
		if(levelsLayouts[i])
			vkDestroyPipelineLayout(dev, levelsLayouts[i], nil);
		levelsPipelines[i] = VK_NULL_HANDLE;
		levelsLayouts[i] = VK_NULL_HANDLE;
	}
	if(levelsSetLayout)
		vkDestroyDescriptorSetLayout(dev, levelsSetLayout, nil);
	levelsSetLayout = VK_NULL_HANDLE;
	if(levelsCounter)
		vmaDestroyBuffer(vkGlobals.allocator, levelsCounter, levelsCounterAlloc);
	levelsCounter = VK_NULL_HANDLE;
	levelsCounterAlloc = nil;
	levelsCounterZeroed = 0;
	levelsFailed = 0;
}

static bool32
startSceneLevels(void)
{
	VkDevice dev = vkGlobals.device;
	// the last group reads the others' levels back
	VkFormatProperties props;
	vkGetPhysicalDeviceFormatProperties(vkGlobals.physDevice, SCENE_LEVELS_FORMAT, &props);
	if(!(props.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT))
		return 0;
	// the camera's depth, the levels, the count of groups done
	VkDescriptorSetLayoutBinding binds[3] = {};
	VkDescriptorType types[3] = { VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
		VK_DESCRIPTOR_TYPE_STORAGE_BUFFER };
	for(int32 i = 0; i < 3; i++){
		binds[i].binding = i;
		binds[i].descriptorType = types[i];
		binds[i].descriptorCount = i == 1 ? SCENE_LEVELS : 1;
		binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
	}
	VkDescriptorSetLayoutCreateInfo sinfo = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
	sinfo.bindingCount = 3;
	sinfo.pBindings = binds;
	if(vkCreateDescriptorSetLayout(dev, &sinfo, nil, &levelsSetLayout) != VK_SUCCESS){
		levelsSetLayout = VK_NULL_HANDLE;
		return 0;
	}
	if(!createComputePipeline(scenelevels_comp_spv, sizeof(scenelevels_comp_spv), sizeof(LevelsPush),
	                          levelsSetLayout, &levelsLayouts[0], &levelsPipelines[0]) ||
	   !createComputePipeline(scenelevels_msaa_comp_spv, sizeof(scenelevels_msaa_comp_spv), sizeof(LevelsPush),
	                          levelsSetLayout, &levelsLayouts[1], &levelsPipelines[1]))
		return 0;
	VkDescriptorPoolSize sizes[3];
	for(int32 i = 0; i < 3; i++){
		sizes[i].type = types[i];
		sizes[i].descriptorCount = binds[i].descriptorCount*MAX_LEVEL_SETS;
	}
	VkDescriptorPoolCreateInfo pinfo = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
	pinfo.maxSets = MAX_LEVEL_SETS;
	pinfo.poolSizeCount = 3;
	pinfo.pPoolSizes = sizes;
	for(int32 i = 0; i < vkGlobals.numFrames; i++)
		if(vkCreateDescriptorPool(dev, &pinfo, nil, &levelsPools[i]) != VK_SUCCESS){
			levelsPools[i] = VK_NULL_HANDLE;
			return 0;
		}
	VkBufferCreateInfo binfo = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
	binfo.size = sizeof(uint32);
	binfo.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
	binfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
	VmaAllocationCreateInfo ainfo = {};
	ainfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
	if(vmaCreateBuffer(vkGlobals.allocator, &binfo, &ainfo, &levelsCounter, &levelsCounterAlloc, nil) != VK_SUCCESS){
		levelsCounter = VK_NULL_HANDLE;
		levelsCounterAlloc = nil;
		return 0;
	}
	levelsCounterZeroed = 0;
	return 1;
}

// a view of each level, for scenelevels.comp
static bool32
makeSceneLevels(Raster *raster)
{
	VkRaster *natras = GETVKRASTEREXT(raster);
	if(sceneLevels.image == natras->image)
		return 1;
	retireSceneLevels();
	VkImageViewCreateInfo vci = { VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
	vci.image = natras->image;
	vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
	vci.format = natras->format;
	vci.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
	vci.subresourceRange.levelCount = 1;
	vci.subresourceRange.layerCount = 1;
	for(int32 i = 0; i < natras->numMips; i++){
		vci.subresourceRange.baseMipLevel = i;
		if(vkCreateImageView(vkGlobals.device, &vci, nil, &sceneLevels.views[i]) != VK_SUCCESS){
			sceneLevels.views[i] = VK_NULL_HANDLE;
			destroySceneLevels(&sceneLevels);
			return 0;
		}
		sceneLevels.numLevels = i+1;
	}
	sceneLevels.image = natras->image;
	return 1;
}

// the levels from the camera's depth in the pass, all of them sampled after
static bool32
buildSceneLevels(VkCommandBuffer cmd, Raster *raster, DepthReadPass *pass, RtShadowPush *shadowPush)
{
	VkRaster *natras = GETVKRASTEREXT(raster);
	int32 n = sceneLevels.numLevels;
	VkDescriptorPool pool = levelsPools[vkGlobals.frame];
	// the frame slot's last frame is done with its sets
	if(levelsSerials[vkGlobals.frame] != frameSerial){
		vkResetDescriptorPool(vkGlobals.device, pool, 0);
		levelsSerials[vkGlobals.frame] = frameSerial;
	}
	VkDescriptorSetAllocateInfo ainfo = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
	ainfo.descriptorPool = pool;
	ainfo.descriptorSetCount = 1;
	ainfo.pSetLayouts = &levelsSetLayout;
	VkDescriptorSet set;
	if(vkAllocateDescriptorSets(vkGlobals.device, &ainfo, &set) != VK_SUCCESS)
		return 0;
	VkDescriptorImageInfo depth;
	depth.sampler = shadowSampler;
	depth.imageView = pass->depthView;
	depth.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
	// the ones past the last level aren't written
	VkDescriptorImageInfo images[SCENE_LEVELS];
	for(int32 i = 0; i < SCENE_LEVELS; i++){
		images[i].sampler = VK_NULL_HANDLE;
		images[i].imageView = sceneLevels.views[i < n ? i : n-1];
		images[i].imageLayout = VK_IMAGE_LAYOUT_GENERAL;
	}
	VkDescriptorBufferInfo counter = { levelsCounter, 0, VK_WHOLE_SIZE };
	VkWriteDescriptorSet w[3] = {};
	for(int32 i = 0; i < 3; i++){
		w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
		w[i].dstSet = set;
		w[i].dstBinding = i;
		w[i].descriptorCount = 1;
	}
	w[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
	w[0].pImageInfo = &depth;
	w[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
	w[1].descriptorCount = SCENE_LEVELS;
	w[1].pImageInfo = images;
	w[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
	w[2].pBufferInfo = &counter;
	vkUpdateDescriptorSets(vkGlobals.device, 3, w, 0, nil);
	LevelsPush push;
	memcpy(push.invViewProj, shadowPush->invViewProj, sizeof(push.invViewProj));
	memcpy(push.pixelToNdc, shadowPush->pixelToNdc, sizeof(push.pixelToNdc));
	memcpy(push.rect, shadowPush->rect, sizeof(push.rect));
	// the viewport's pixels are the level below the first
	push.numLevels = n + 1;

	TracyVkZone(tracyCtx, cmd, "scene levels");
	// the last group sets it back to 0 after
	if(!levelsCounterZeroed){
		vkCmdFillBuffer(cmd, levelsCounter, 0, VK_WHOLE_SIZE, 0);
		memoryBarrier(cmd, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
			VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
		levelsCounterZeroed = 1;
	}
	// the depth the camera's pass wrote, the count the last copy's last group did
	memoryBarrier(cmd, VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
		VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
		VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
		VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
	// all of every level is written, after the last copy's are read
	levelsBarrier(cmd, natras->image, 0, n, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
		VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, 0,
		VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
	// optimisation: one dispatch, a group a tile, instead of one a level with a barrier between
	int32 msaa = pass->samples > 1;
	vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, levelsPipelines[msaa]);
	vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, levelsLayouts[msaa], 0, 1, &set, 0, nil);
	vkCmdPushConstants(cmd, levelsLayouts[msaa], VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
	uint32 tilesX = push.rect[2] >> LEVELS_TILE_LEVELS;
	uint32 tilesY = push.rect[3] >> LEVELS_TILE_LEVELS;
	vkCmdDispatch(cmd, tilesX ? tilesX : 1, tilesY ? tilesY : 1, 1);
	// textures may also be sampled in the vertex stage. the camera's depth is written again after
	levelsBarrier(cmd, natras->image, 0, n, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
		VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
		VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
		VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
		VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
	natras->layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	return 1;
}

// the camera's colour format if the copy can be blitted into and filtered with it
static VkFormat
pickSceneColorFormat(VkFormat src)
{
	if(src == sceneSrcFormat)
		return sceneColorFormat;
	VkFormatProperties props;
	vkGetPhysicalDeviceFormatProperties(vkGlobals.physDevice, src, &props);
	VkFormatFeatureFlags need = VK_FORMAT_FEATURE_BLIT_DST_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
	sceneSrcFormat = src;
	sceneColorFormat = (props.optimalTilingFeatures & need) == need ? src : SCENE_COLOR_FALLBACK;
	return sceneColorFormat;
}

// the current camera's colour and its depth's levels, made or resized to half its viewport.
// optimisation: the colour as the camera has it, not storage, the depth apart. half the size, the reflections are
// faint and soft
static bool32
copyScene(void)
{
	if(!passesOpen)
		return 0;
	if(levelsSetLayout == VK_NULL_HANDLE){
		if(levelsFailed)
			return 0;
		if(!startSceneLevels()){
			RWERROR((ERR_GENERAL, "scene copy levels setup failed"));
			closeSceneLevels();
			levelsFailed = 1;
			return 0;
		}
	}
	Camera *cam = (Camera*)engine->currentCamera;
	RtShadowPush push;
	if(cam == nil || !setShadowPush(&push, cam))
		return 0;
	// the camera's pass ends, it resolves the multisampled colour, and its depth turns readable
	DepthReadPass pass;
	if(!beginDepthReadPass(&pass))
		return 0;
	VkCommandBuffer cmd = recordCmd();
	TracyVkZone(tracyCtx, cmd, "scene copy");
	setPassPush(&push, &pass);
	int32 w = pass.rect.w > 1 ? pass.rect.w >> 1 : 1;
	int32 h = pass.rect.h > 1 ? pass.rect.h >> 1 : 1;
	VkFormat format = pickSceneColorFormat(pass.colorFormat);
	// the camera's own format is the one that filters
	VkFilter filter = format == pass.colorFormat ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
	bool32 ok;
	if(sceneRaster == nil){
		sceneRaster = createCopyCameraTexture(w, h, format, 1, VK_IMAGE_USAGE_TRANSFER_DST_BIT);
		ok = sceneRaster != nil;
	}else
		ok = resizeCopyCameraTexture(sceneRaster, w, h, format, 1, VK_IMAGE_USAGE_TRANSFER_DST_BIT);
	if(ok && levelsRaster == nil){
		levelsRaster = createCopyCameraTexture(w, h, SCENE_LEVELS_FORMAT, SCENE_LEVELS, VK_IMAGE_USAGE_STORAGE_BIT);
		ok = levelsRaster != nil;
	}else if(ok){
		// the views go before the image they're of
		if(levelsRaster->width != w || levelsRaster->height != h)
			retireSceneLevels();
		ok = resizeCopyCameraTexture(levelsRaster, w, h, SCENE_LEVELS_FORMAT, SCENE_LEVELS, VK_IMAGE_USAGE_STORAGE_BIT);
	}
	ok = ok && makeSceneLevels(levelsRaster) && blitTargetColor(sceneRaster, filter);
	if(ok){
		transitionRaster(cmd, sceneRaster, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
		ok = buildSceneLevels(cmd, levelsRaster, &pass, &push);
	}
	// the render state's pipeline, sets and push constants are bound again
	dirtyCmdState();
	endDepthReadPass(0);
	return ok;
}

// the current camera's distance into *raster, made or resized to its viewport
static bool32
copySceneDist(Raster **raster)
{
	if(!passesOpen)
		return 0;
	Camera *cam = (Camera*)engine->currentCamera;
	RtShadowPush push;
	if(cam == nil || !setShadowPush(&push, cam))
		return 0;
	DepthReadPass pass;
	if(!beginDepthReadPass(&pass))
		return 0;
	VkCommandBuffer cmd = recordCmd();
	TracyVkZone(tracyCtx, cmd, "scene distance");
	setPassPush(&push, &pass);
	int32 w = pass.rect.w;
	int32 h = pass.rect.h;
	bool32 ok;
	if(*raster == nil){
		*raster = createCopyCameraTexture(w, h, DIST_FORMAT, 1, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
		ok = *raster != nil;
	}else
		ok = resizeCopyCameraTexture(*raster, w, h, DIST_FORMAT, 1, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
	RtFrame *f = &rtFrames[vkGlobals.frame];
	VkPipeline pipeline = getSceneDistPipeline(pass.samples > 1);
	VkDescriptorSet set = VK_NULL_HANDLE;
	if(ok && pipeline)
		set = allocDepthSet(f, pass.depthView);
	if(set == VK_NULL_HANDLE){
		endDepthReadPass(0);
		return 0;
	}

	transitionRaster(cmd, *raster, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
	VkRenderingAttachmentInfo color = { VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
	color.imageView = GETVKRASTEREXT(*raster)->view;
	color.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
	color.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
	color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
	VkExtent2D extent = { (uint32)w, (uint32)h };
	VkRenderingInfo info = { VK_STRUCTURE_TYPE_RENDERING_INFO };
	info.renderArea.extent = extent;
	info.layerCount = 1;
	info.colorAttachmentCount = 1;
	info.pColorAttachments = &color;
	vkCmdBeginRendering(cmd, &info);
	VkViewport vp = { 0.0f, 0.0f, (float)w, (float)h, 0.0f, 1.0f };
	VkRect2D sc = { { 0, 0 }, extent };
	vkCmdSetViewport(cmd, 0, 1, &vp);
	vkCmdSetScissor(cmd, 0, 1, &sc);
	vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
	vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, shadowLayout, 0, 1, &set, 0, nil);
	vkCmdPushConstants(cmd, shadowLayout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(push), &push);
	vkCmdDraw(cmd, 3, 1, 0, 0);
	vkCmdEndRendering(cmd);
	transitionRaster(cmd, *raster, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

	// the render state's pipeline, sets and push constants are bound again
	dirtyCmdState();
	endDepthReadPass(0);
	return 1;
}

Raster*
sceneCopy(void)
{
	ZoneScopedN("sceneCopy");
	return copyScene() ? sceneRaster : nil;
}

Raster*
sceneCopyLevels(void)
{
	return levelsRaster;
}

Raster*
sceneDistance(void)
{
	Camera *cam = (Camera*)engine->currentCamera;
	if(distRaster && distSerial == frameSerial && distCam == cam)
		return distRaster;
	ZoneScopedN("sceneDistance");
	distCam = nil;
	if(!copySceneDist(&distRaster))
		return nil;
	distSerial = frameSerial;
	distCam = cam;
	return distRaster;
}

/*
 * occlusion depth
 */

// keep in sync with occldepth.comp
enum { OCCL_GROUP_SIZE = 16, OCCL_GROUP_LEVELS = 4 };
struct OcclPush
{
	float32 invViewProj[16];
	float32 pixelToNdc[4];
	int32 rect[4];
	int32 firstLevel;
};
// the captures' copies for the cpu: one a frame in flight, the one being read, a spare
enum { OCCL_BUFFERS = VK_MAX_FRAMES + 2 };
struct OcclBuffer
{
	VkBuffer buf;
	VmaAllocation alloc;
	OcclusionDepth depth;
};
static OcclBuffer occlBuffers[OCCL_BUFFERS];
// the gpu's own levels, each capture writes them over in the queue's order, and the last one's view
static VkBuffer occlDev;
static VmaAllocation occlDevAlloc;
static VkDeviceAddress occlDevAddr;
static OcclusionDepth occlDevDepth;
static bool32 occlDevValid;
// the buffer each frame slot's capture went to plus 1
static int32 occlPending[VK_MAX_FRAMES];
static int32 occlLatest = -1;
static bool32 occlCaptured;
static VkDescriptorSetLayout occlSetLayout;
static VkPipelineLayout occlLayouts[2];
static VkPipeline occlPipelines[2];
static VkDescriptorPool occlPools[VK_MAX_FRAMES];
static bool32 occlFailed;

static void
closeOcclusion(void)
{
	VkDevice dev = vkGlobals.device;
	for(int32 i = 0; i < OCCL_BUFFERS; i++)
		if(occlBuffers[i].buf)
			vmaDestroyBuffer(vkGlobals.allocator, occlBuffers[i].buf, occlBuffers[i].alloc);
	memset(occlBuffers, 0, sizeof(occlBuffers));
	if(occlDev)
		vmaDestroyBuffer(vkGlobals.allocator, occlDev, occlDevAlloc);
	occlDev = VK_NULL_HANDLE;
	occlDevAddr = 0;
	occlDevValid = 0;
	memset(occlPending, 0, sizeof(occlPending));
	occlLatest = -1;
	occlCaptured = 0;
	for(int32 i = 0; i < VK_MAX_FRAMES; i++){
		if(occlPools[i])
			vkDestroyDescriptorPool(dev, occlPools[i], nil);
		occlPools[i] = VK_NULL_HANDLE;
	}
	for(int32 i = 0; i < 2; i++){
		if(occlPipelines[i])
			vkDestroyPipeline(dev, occlPipelines[i], nil);
		if(occlLayouts[i])
			vkDestroyPipelineLayout(dev, occlLayouts[i], nil);
		occlPipelines[i] = VK_NULL_HANDLE;
		occlLayouts[i] = VK_NULL_HANDLE;
	}
	if(occlSetLayout)
		vkDestroyDescriptorSetLayout(dev, occlSetLayout, nil);
	occlSetLayout = VK_NULL_HANDLE;
	occlFailed = 0;
}

static int32
occlusionLevelSize(int32 level)
{
	return (((OCCLUSION_W-1) >> level) + 1)*(((OCCLUSION_H-1) >> level) + 1);
}

static bool32
startOcclusion(void)
{
	VkDevice dev = vkGlobals.device;
	VkDescriptorSetLayoutBinding binds[2] = {};
	VkDescriptorType types[2] = { VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER };
	for(int32 i = 0; i < 2; i++){
		binds[i].binding = i;
		binds[i].descriptorType = types[i];
		binds[i].descriptorCount = 1;
		binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
	}
	VkDescriptorSetLayoutCreateInfo sinfo = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
	sinfo.bindingCount = 2;
	sinfo.pBindings = binds;
	if(vkCreateDescriptorSetLayout(dev, &sinfo, nil, &occlSetLayout) != VK_SUCCESS){
		occlSetLayout = VK_NULL_HANDLE;
		return 0;
	}
	if(!createComputePipeline(occldepth_comp_spv, sizeof(occldepth_comp_spv), sizeof(OcclPush),
	                          occlSetLayout, &occlLayouts[0], &occlPipelines[0]) ||
	   !createComputePipeline(occldepth_msaa_comp_spv, sizeof(occldepth_msaa_comp_spv), sizeof(OcclPush),
	                          occlSetLayout, &occlLayouts[1], &occlPipelines[1]))
		return 0;
	VkDescriptorPoolSize sizes[2];
	for(int32 i = 0; i < 2; i++){
		sizes[i].type = types[i];
		sizes[i].descriptorCount = 1;
	}
	VkDescriptorPoolCreateInfo pinfo = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
	pinfo.maxSets = 1;
	pinfo.poolSizeCount = 2;
	pinfo.pPoolSizes = sizes;
	for(int32 i = 0; i < vkGlobals.numFrames; i++)
		if(vkCreateDescriptorPool(dev, &pinfo, nil, &occlPools[i]) != VK_SUCCESS){
			occlPools[i] = VK_NULL_HANDLE;
			return 0;
		}
	VkBufferCreateInfo binfo = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
	for(int32 l = 0; l < OCCLUSION_LEVELS; l++)
		binfo.size += occlusionLevelSize(l)*sizeof(float32);
	binfo.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
	if(vkGlobals.bindless)
		binfo.usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
	binfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
	VmaAllocationCreateInfo ainfo = {};
	ainfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
	if(vmaCreateBuffer(vkGlobals.allocator, &binfo, &ainfo, &occlDev, &occlDevAlloc, nil) != VK_SUCCESS){
		occlDev = VK_NULL_HANDLE;
		return 0;
	}
	if(vkGlobals.bindless){
		VkBufferDeviceAddressInfo dinfo = { VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO };
		dinfo.buffer = occlDev;
		occlDevAddr = vkGetBufferDeviceAddress(dev, &dinfo);
	}
	binfo.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
	ainfo.usage = VMA_MEMORY_USAGE_AUTO;
	ainfo.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
	for(int32 i = 0; i < OCCL_BUFFERS; i++){
		OcclBuffer *b = &occlBuffers[i];
		VmaAllocationInfo info;
		if(vmaCreateBuffer(vkGlobals.allocator, &binfo, &ainfo, &b->buf, &b->alloc, &info) != VK_SUCCESS){
			b->buf = VK_NULL_HANDLE;
			b->alloc = nil;
			return 0;
		}
		const float32 *data = (const float32*)info.pMappedData;
		for(int32 l = 0; l < OCCLUSION_LEVELS; l++){
			b->depth.levels[l] = data;
			data += occlusionLevelSize(l);
		}
	}
	return 1;
}

static void
occlusionNewFrame(void)
{
	occlCaptured = 0;
	int32 done = occlPending[vkGlobals.frame];
	if(done){
		occlPending[vkGlobals.frame] = 0;
		occlLatest = done-1;
		vmaInvalidateAllocation(vkGlobals.allocator, occlBuffers[occlLatest].alloc, 0, VK_WHOLE_SIZE);
	}
	if(occlPools[vkGlobals.frame])
		vkResetDescriptorPool(vkGlobals.device, occlPools[vkGlobals.frame], 0);
}

struct OcclRecord
{
	VkPipeline pipeline;
	VkPipelineLayout layout;
	VkDescriptorSet set;
	VkBuffer dev, host;
	VkDeviceSize size;
	OcclPush push;
};

static void
recordOcclusion(VkCommandBuffer cmd, const void *data)
{
	const OcclRecord *r = (const OcclRecord*)data;
	// the levels of the last capture were copied and read by the culling, the frames before wrote them
	memoryBarrier(cmd, VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
		VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
		VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
		VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
	vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, r->pipeline);
	vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, r->layout, 0, 1, &r->set, 0, nil);
	vkCmdPushConstants(cmd, r->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(r->push), &r->push);
	vkCmdDispatch(cmd, OCCLUSION_W/OCCL_GROUP_SIZE, OCCLUSION_H/OCCL_GROUP_SIZE, 1);
	// the levels a group's tile is too small for
	memoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
		VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
	int32 firstLevel = OCCL_GROUP_LEVELS;
	vkCmdPushConstants(cmd, r->layout, VK_SHADER_STAGE_COMPUTE_BIT, offsetof(OcclPush, firstLevel), sizeof(firstLevel), &firstLevel);
	vkCmdDispatch(cmd, 1, 1, 1);
	// the culling's reads wait at its own barrier (sceneDispatch)
	memoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
		VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
	VkBufferCopy copy = { 0, 0, r->size };
	vkCmdCopyBuffer(cmd, r->dev, r->host, 1, &copy);
	memoryBarrier(cmd, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
		VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT);
}

void
occlusionCapture(uint32 tag)
{
	if(!passesOpen || occlCaptured)
		return;
	if(occlSetLayout == VK_NULL_HANDLE){
		if(occlFailed)
			return;
		if(!startOcclusion()){
			RWERROR((ERR_GENERAL, "occlusion depth setup failed"));
			closeOcclusion();
			occlFailed = 1;
			return;
		}
	}
	ZoneScopedN("occlusionCapture");
	Camera *cam = (Camera*)engine->currentCamera;
	RtShadowPush push;
	if(cam == nil || !setShadowPush(&push, cam))
		return;
	int32 target = -1;
	for(int32 i = 0; i < OCCL_BUFFERS && target < 0; i++){
		bool32 used = i == occlLatest;
		for(int32 j = 0; j < VK_MAX_FRAMES; j++)
			if(occlPending[j] == i+1)
				used = 1;
		if(!used)
			target = i;
	}
	if(target < 0)
		return;
	VkDescriptorSetAllocateInfo ainfo = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
	ainfo.descriptorPool = occlPools[vkGlobals.frame];
	ainfo.descriptorSetCount = 1;
	ainfo.pSetLayouts = &occlSetLayout;
	VkDescriptorSet set;
	if(vkAllocateDescriptorSets(vkGlobals.device, &ainfo, &set) != VK_SUCCESS)
		return;
	DepthReadPass pass;
	if(!queueDepthReadPass(&pass))
		return;
	setPassPush(&push, &pass);
	OcclBuffer *b = &occlBuffers[target];

	VkDescriptorImageInfo depth;
	depth.sampler = shadowSampler;
	depth.imageView = pass.depthView;
	depth.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
	VkDescriptorBufferInfo levels = { occlDev, 0, VK_WHOLE_SIZE };
	VkWriteDescriptorSet w[2] = {};
	for(int32 i = 0; i < 2; i++){
		w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
		w[i].dstSet = set;
		w[i].dstBinding = i;
		w[i].descriptorCount = 1;
	}
	w[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
	w[0].pImageInfo = &depth;
	w[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
	w[1].pBufferInfo = &levels;
	vkUpdateDescriptorSets(vkGlobals.device, 2, w, 0, nil);
	OcclRecord rec;
	int32 msaa = pass.samples > 1;
	rec.pipeline = occlPipelines[msaa];
	rec.layout = occlLayouts[msaa];
	rec.set = set;
	rec.dev = occlDev;
	rec.host = b->buf;
	rec.size = 0;
	for(int32 l = 0; l < OCCLUSION_LEVELS; l++)
		rec.size += occlusionLevelSize(l)*sizeof(float32);
	rec.push.firstLevel = 0;
	memcpy(rec.push.invViewProj, push.invViewProj, sizeof(rec.push.invViewProj));
	memcpy(rec.push.pixelToNdc, push.pixelToNdc, sizeof(rec.push.pixelToNdc));
	memcpy(rec.push.rect, push.rect, sizeof(rec.push.rect));
	// optimisation: on the stream's worker, the main thread doesn't wait for the draws before it
#ifdef TRACY_ENABLE
	// a tracy zone recorded on the worker itself hung the game
	static const char zoneName[] = "occlusion depth";
	streamZoneBegin(zoneName, sizeof(zoneName)-1);
#endif
	streamCall(recordOcclusion, &rec, sizeof(rec));
#ifdef TRACY_ENABLE
	streamZoneEnd();
#endif

	dirtyCmdState();
	endDepthReadPass(0);

	OcclusionDepth *d = &occlDevDepth;
	for(int32 i = 0; i < 16; i++)
		d->viewProj[i] = (float32)shadowViewProj[i];
	d->camPos.x = push.camPos[0];
	d->camPos.y = push.camPos[1];
	d->camPos.z = push.camPos[2];
	memcpy(d->pixelToNdc, push.pixelToNdc, sizeof(d->pixelToNdc));
	memcpy(d->rect, push.rect, sizeof(d->rect));
	d->tag = tag;
	occlDevValid = 1;
	// the copy's the same but for its levels
	OcclusionDepth host = *d;
	memcpy(host.levels, b->depth.levels, sizeof(host.levels));
	b->depth = host;
	occlPending[vkGlobals.frame] = target+1;
	occlCaptured = 1;
}

bool32
occlusionSupported(void)
{
	return passesOpen;
}

const OcclusionDepth*
occlusionDepth(void)
{
	return occlLatest >= 0 ? &occlBuffers[occlLatest].depth : nil;
}

const OcclusionDepth*
occlusionDepth(uint64 *address)
{
	*address = occlDevAddr;
	return occlDevValid && occlDevAddr ? &occlDevDepth : nil;
}

/*
 * the cloud layer
 */

// keep in sync with clouds.glsl, the same as RtShadowPush up to sunColor
struct CloudPush
{
	float32 invViewProj[16];
	float32 camPos[4];	// xy drifted with the clouds, w the layer's bottom
	float32 sun[4];	// w the layer's thickness
	float32 pixelToNdc[4];
	int32 rect[4];
	float32 sunColor[4];	// w the coverage
	float32 ambient[4];
	float32 reproject[16];	// relative to the camera's last position in the clouds to its gl clip space then
	float32 camDelta[4];	// the camera's move in the clouds since then
	int32 pattern[4];	// the texel of each 2x2 marched this frame, how far apart they are
};

// the texel of each 2x2 the clouds march in a frame, all four in four frames
static const int32 CLOUD_PATTERN[4][2] = { { 0, 0 }, { 1, 1 }, { 1, 0 }, { 0, 1 } };

static uint32
noiseHash(int32 x, int32 y, int32 z, uint32 seed)
{
	uint32 h = (uint32)x*0x8da6b343u ^ (uint32)y*0xd8163841u ^ (uint32)z*0xcb1ab31fu ^ seed*0x165667b1u;
	h ^= h >> 15;
	h *= 0x2c1b3c6du;
	h ^= h >> 12;
	h *= 0x297a2d39u;
	h ^= h >> 15;
	return h;
}

static float32
noiseRand(uint32 h)
{
	return (h & 0xFFFFFF)/16777216.0f;
}

// one point and one gradient per cell, tiling every period cells (a power of two)
struct NoiseLattice
{
	int32 period;
	float32 *points;
	uint8 *grads;
};

static void
initLattice(NoiseLattice *l, int32 period, uint32 seed)
{
	int32 num = period*period*period;
	l->period = period;
	l->points = rwNewT(float32, num*3, MEMDUR_FUNCTION | ID_DRIVER);
	l->grads = rwNewT(uint8, num, MEMDUR_FUNCTION | ID_DRIVER);
	for(int32 z = 0; z < period; z++)
	for(int32 y = 0; y < period; y++)
	for(int32 x = 0; x < period; x++){
		int32 i = (z*period + y)*period + x;
		uint32 h = noiseHash(x, y, z, seed);
		l->points[i*3+0] = noiseRand(h);
		l->points[i*3+1] = noiseRand(h*0x9e3779b9u);
		l->points[i*3+2] = noiseRand(h*0x85ebca6bu);
		l->grads[i] = h % 12;
	}
}

static void
freeLattice(NoiseLattice *l)
{
	rwFree(l->points);
	rwFree(l->grads);
}

static int32
latticeCell(const NoiseLattice *l, int32 x, int32 y, int32 z)
{
	int32 m = l->period - 1;
	return ((z & m)*l->period + (y & m))*l->period + (x & m);
}

// 0 at a cell's point, about 1 between them
static float32
worley(const NoiseLattice *l, float32 x, float32 y, float32 z)
{
	x *= l->period;
	y *= l->period;
	z *= l->period;
	int32 cx = (int32)floorf(x), cy = (int32)floorf(y), cz = (int32)floorf(z);
	float32 best = 1.0f;
	for(int32 k = -1; k <= 1; k++)
	for(int32 j = -1; j <= 1; j++)
	for(int32 i = -1; i <= 1; i++){
		const float32 *pt = &l->points[latticeCell(l, cx+i, cy+j, cz+k)*3];
		float32 dx = cx+i + pt[0] - x;
		float32 dy = cy+j + pt[1] - y;
		float32 dz = cz+k + pt[2] - z;
		float32 d = dx*dx + dy*dy + dz*dz;
		if(d < best)
			best = d;
	}
	return sqrtf(best);
}

static float32
fade(float32 t)
{
	return t*t*t*(t*(t*6.0f - 15.0f) + 10.0f);
}

static float32
lerp(float32 a, float32 b, float32 t)
{
	return a + (b - a)*t;
}

// about -1 to 1
static float32
perlin(const NoiseLattice *l, float32 x, float32 y, float32 z)
{
	// one of the cube's twelve edges
	static const int8 g[12][3] = {
		{1,1,0}, {-1,1,0}, {1,-1,0}, {-1,-1,0}, {1,0,1}, {-1,0,1},
		{1,0,-1}, {-1,0,-1}, {0,1,1}, {0,-1,1}, {0,1,-1}, {0,-1,-1}
	};
	x *= l->period;
	y *= l->period;
	z *= l->period;
	int32 cx = (int32)floorf(x), cy = (int32)floorf(y), cz = (int32)floorf(z);
	float32 fx = x - cx, fy = y - cy, fz = z - cz;
	float32 v[8];
	for(int32 i = 0; i < 8; i++){
		int32 ox = i & 1, oy = (i >> 1) & 1, oz = i >> 2;
		const int8 *d = g[l->grads[latticeCell(l, cx+ox, cy+oy, cz+oz)]];
		v[i] = d[0]*(fx-ox) + d[1]*(fy-oy) + d[2]*(fz-oz);
	}
	float32 u = fade(fx), w = fade(fy), s = fade(fz);
	return lerp(lerp(lerp(v[0], v[1], u), lerp(v[2], v[3], u), w),
		lerp(lerp(v[4], v[5], u), lerp(v[6], v[7], u), w), s);
}

static float32
clamp01(float32 v)
{
	return v < 0.0f ? 0.0f : v > 1.0f ? 1.0f : v;
}

enum {
	LATTICE_PERLIN4, LATTICE_PERLIN8, LATTICE_PERLIN16,
	LATTICE_SHAPE4, LATTICE_SHAPE8, LATTICE_SHAPE16,
	LATTICE_DETAIL8, LATTICE_DETAIL16, LATTICE_DETAIL32,
	NUM_LATTICES
};

// r the shape: perlin billows cut by worley cells, g finer worley cells to erode its edges
static void
makeCloudSlice(uint8 *out, const NoiseLattice *l, int32 z)
{
	const int32 n = CLOUD_NOISE_SIZE;
	float32 pz = (z + 0.5f)/n;
	for(int32 y = 0; y < n; y++)
	for(int32 x = 0; x < n; x++){
		float32 px = (x + 0.5f)/n, py = (y + 0.5f)/n;
		float32 p = perlin(&l[LATTICE_PERLIN4], px, py, pz)*0.5f +
			perlin(&l[LATTICE_PERLIN8], px, py, pz)*0.25f +
			perlin(&l[LATTICE_PERLIN16], px, py, pz)*0.125f;
		p = clamp01(p*0.9f + 0.5f);
		float32 w = (1.0f - worley(&l[LATTICE_SHAPE4], px, py, pz))*0.625f +
			(1.0f - worley(&l[LATTICE_SHAPE8], px, py, pz))*0.25f +
			(1.0f - worley(&l[LATTICE_SHAPE16], px, py, pz))*0.125f;
		float32 shape = clamp01((p - (w - 1.0f))/(1.0f - (w - 1.0f)));
		shape = clamp01((shape - 0.3f)/0.7f);
		float32 detail = (1.0f - worley(&l[LATTICE_DETAIL8], px, py, pz))*0.625f +
			(1.0f - worley(&l[LATTICE_DETAIL16], px, py, pz))*0.25f +
			(1.0f - worley(&l[LATTICE_DETAIL32], px, py, pz))*0.125f;
		uint8 *t = &out[((z*n + y)*n + x)*2];
		t[0] = (uint8)(clamp01(shape)*255.0f + 0.5f);
		t[1] = (uint8)(clamp01(detail)*255.0f + 0.5f);
	}
}

static void
makeCloudNoise(uint8 *out)
{
	static const int32 lattices[NUM_LATTICES][2] = {
		{ 4, 1 }, { 8, 1 }, { 16, 1 },
		{ 4, 2 }, { 8, 3 }, { 16, 4 },
		{ 8, 5 }, { 16, 6 }, { 32, 7 }
	};
	NoiseLattice l[NUM_LATTICES];
	for(int32 i = 0; i < NUM_LATTICES; i++)
		initLattice(&l[i], lattices[i][0], lattices[i][1]);

	// the slices are independent, spread them over the cores
	std::atomic<int32> next(0);
	auto work = [&](){
		int32 z;
		while((z = next++) < CLOUD_NOISE_SIZE)
			makeCloudSlice(out, l, z);
	};
	int32 numThreads = (int32)std::thread::hardware_concurrency();
	if(numThreads > CLOUD_NOISE_SIZE) numThreads = CLOUD_NOISE_SIZE;
	if(numThreads < 1) numThreads = 1;
	std::thread *threads = new std::thread[numThreads-1];
	int32 numStarted = 0;
	try{
		for(; numStarted < numThreads-1; numStarted++)
			threads[numStarted] = std::thread(work);
	}catch(const std::system_error &){
	}
	work();
	for(int32 i = 0; i < numStarted; i++)
		threads[i].join();
	delete[] threads;

	for(int32 i = 0; i < NUM_LATTICES; i++)
		freeLattice(&l[i]);
}

// an R8G8 volume of n texels a side, filled from texels
static bool32
createVolume(RtImage *img, uint32 n, const uint8 *texels)
{
	RtBuffer staging;
	if(!createRtBuffer(&staging, n*n*n*2, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, BUFFER_HOST, 16))
		return 0;
	memcpy(staging.data, texels, n*n*n*2);

	VkImageCreateInfo ici = { VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
	ici.imageType = VK_IMAGE_TYPE_3D;
	ici.format = VK_FORMAT_R8G8_UNORM;
	ici.extent.width = n;
	ici.extent.height = n;
	ici.extent.depth = n;
	ici.mipLevels = 1;
	ici.arrayLayers = 1;
	ici.samples = VK_SAMPLE_COUNT_1_BIT;
	ici.tiling = VK_IMAGE_TILING_OPTIMAL;
	ici.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
	ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
	ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
	VmaAllocationCreateInfo aci = {};
	aci.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
	if(vmaCreateImage(vkGlobals.allocator, &ici, &aci, &img->image, &img->alloc, nil) != VK_SUCCESS){
		memset(img, 0, sizeof(*img));
		destroyRtBuffer(&staging);
		return 0;
	}
	VkImageViewCreateInfo vci = { VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
	vci.image = img->image;
	vci.viewType = VK_IMAGE_VIEW_TYPE_3D;
	vci.format = ici.format;
	vci.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
	vci.subresourceRange.levelCount = 1;
	vci.subresourceRange.layerCount = 1;
	if(vkCreateImageView(vkGlobals.device, &vci, nil, &img->view) != VK_SUCCESS){
		destroyTraceImage(img);
		destroyRtBuffer(&staging);
		return 0;
	}
	img->extent.width = n;
	img->extent.height = n;

	VkCommandBuffer cmd = beginOneTimeCmd();
	transitionImage(cmd, img->image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
		VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
	VkBufferImageCopy copy = {};
	copy.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
	copy.imageSubresource.layerCount = 1;
	copy.imageExtent = ici.extent;
	vkCmdCopyBufferToImage(cmd, staging.buf, img->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
	transitionImage(cmd, img->image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
		VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
	endOneTimeCmd(cmd);
	destroyRtBuffer(&staging);
	return 1;
}

static bool32
createCloudNoise(void)
{
	ZoneScopedN("createCloudNoise");
	const uint32 n = CLOUD_NOISE_SIZE;
	uint8 *texels = rwNewT(uint8, n*n*n*2, MEMDUR_FUNCTION | ID_DRIVER);
	makeCloudNoise(texels);
	bool32 ok = createVolume(&noiseImage, n, texels);
	if(ok){
		cloudShape = rwNewT(uint8, n*n*n, MEMDUR_EVENT | ID_DRIVER);
		for(uint32 i = 0; i < n*n*n; i++)
			cloudShape[i] = texels[i*2];
	}
	rwFree(texels);
	return ok;
}

// trace: what the blend reads, or the march's texels for cloudsresolve.frag, history: the last frame's for it
static VkDescriptorSet
allocCloudSet(RtFrame *f, VkImageView depthView, VkImageView traceView, VkImageView histView)
{
	VkDescriptorSetAllocateInfo ainfo = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
	ainfo.descriptorPool = f->shadowPool;
	ainfo.descriptorSetCount = 1;
	ainfo.pSetLayouts = &shadowSetLayout;
	VkDescriptorSet set;
	if(vkAllocateDescriptorSets(vkGlobals.device, &ainfo, &set) != VK_SUCCESS)
		return VK_NULL_HANDLE;
	// the march reads the depth, what hides the layer
	VkDescriptorImageInfo images[4];
	images[0].sampler = linearSampler;
	images[0].imageView = traceView;
	images[0].imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	images[1].sampler = noiseSampler;
	images[1].imageView = noiseImage.view;
	images[1].imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	images[2].sampler = shadowSampler;
	images[2].imageView = depthView;
	images[2].imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
	images[3].sampler = shadowSampler;
	images[3].imageView = histView;
	images[3].imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	static const uint32 bindings[4] = {
		SHADOW_BINDING_TRACE, SHADOW_BINDING_NOISE, SHADOW_BINDING_DEPTH, SHADOW_BINDING_HIST_TRACE
	};
	VkWriteDescriptorSet w[4] = {};
	for(int32 i = 0; i < 4; i++){
		w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
		w[i].dstSet = set;
		w[i].dstBinding = bindings[i];
		w[i].descriptorCount = 1;
		w[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
		w[i].pImageInfo = &images[i];
	}
	vkUpdateDescriptorSets(vkGlobals.device, 4, w, 0, nil);
	return set;
}

// the shape channel filtered like the shader's sampler, repeating
static float32
sampleCloudShape(float32 x, float32 y, float32 z)
{
	const int32 n = CLOUD_NOISE_SIZE;
	x = x*n - 0.5f;
	y = y*n - 0.5f;
	z = z*n - 0.5f;
	float32 fx = floorf(x), fy = floorf(y), fz = floorf(z);
	int32 ix = (int32)fx, iy = (int32)fy, iz = (int32)fz;
	fx = x - fx;
	fy = y - fy;
	fz = z - fz;
	float32 v[8];
	for(int32 i = 0; i < 8; i++){
		int32 cx = (ix + (i & 1)) & (n-1);
		int32 cy = (iy + ((i >> 1) & 1)) & (n-1);
		int32 cz = (iz + (i >> 2)) & (n-1);
		v[i] = cloudShape[(cz*n + cy)*n + cx];
	}
	return lerp(lerp(lerp(v[0], v[1], fx), lerp(v[2], v[3], fx), fy),
		lerp(lerp(v[4], v[5], fx), lerp(v[6], v[7], fx), fy), fz)/255.0f;
}

float32
cloudsTransmittance(V3d dir)
{
	// keep these in sync with clouds.frag and clouds.glsl
	const float32 SHAPE_FREQ = 1.0f/6000.0f;
	const float32 FAR = 16000.0f;
	const float32 MAX_MARCH = 3000.0f;
	const float32 SIGMA = 0.02f;
	const int32 STEPS = 32;

	Camera *cam = (Camera*)engine->currentCamera;
	if(!cloudLayerSet || cloudShape == nil || cam == nil)
		return 1.0f;
	V3d pos = cam->getFrame()->getLTM()->pos;
	float32 bottom = cloudLayer.bottom;
	float32 top = bottom + cloudLayer.thickness;
	float32 z = pos.z;
	float32 t0 = 0.0f, t1 = FAR;
	if(fabsf(dir.z) > 1e-4f){
		float32 tb = (bottom - z)/dir.z;
		float32 tt = (top - z)/dir.z;
		t0 = tb < tt ? tb : tt;
		t1 = tb < tt ? tt : tb;
		if(t0 < 0.0f) t0 = 0.0f;
		if(t1 > FAR) t1 = FAR;
	}else if(z < bottom || z > top)
		return 1.0f;
	if(t1 > t0 + MAX_MARCH)
		t1 = t0 + MAX_MARCH;
	if(t0 >= t1)
		return 1.0f;
	float32 dt = (t1 - t0)/STEPS;
	float32 sum = 0.0f;
	for(int32 i = 0; i < STEPS; i++){
		float32 t = t0 + dt*(i + 0.5f);
		float32 px = pos.x + cloudDrift[0] + dir.x*t;
		float32 py = pos.y + cloudDrift[1] + dir.y*t;
		float32 pz = z + dir.z*t;
		float32 h = (pz - bottom)/cloudLayer.thickness;
		float32 profile = clamp01(h/0.1f);
		profile = profile*profile*(3.0f - 2.0f*profile);
		float32 thin = clamp01((h - 0.4f)/0.6f);
		profile *= 1.0f - thin*thin*(3.0f - 2.0f*thin);
		if(profile <= 0.0f)
			continue;
		float32 shape = sampleCloudShape(px*SHAPE_FREQ, py*SHAPE_FREQ, pz*2.0f*SHAPE_FREQ)*profile;
		sum += clamp01((shape - (1.0f - cloudLayer.coverage))/cloudLayer.coverage);
	}
	return expf(-sum*SIGMA*dt);
}

bool32
cloudsSupported(void)
{
	return passesOpen;
}

void
cloudsSetLayer(const CloudParams *params)
{
	cloudLayerSet = 0;
	if(!passesOpen || params->coverage <= 0.0f)
		return;
	if(noiseImage.image == VK_NULL_HANDLE && !createCloudNoise())
		return;
	cloudLayer = *params;
	if(cloudLayer.coverage > 1.0f)
		cloudLayer.coverage = 1.0f;
	// optimisation: the drift wraps where the noise repeats, it stays small
	cloudDrift[0] = fmodf(params->drift[0], CLOUD_TILE);
	cloudDrift[1] = fmodf(params->drift[1], CLOUD_TILE);
	cloudLayerSet = 1;
}

void
cloudsRender(bool32 high)
{
	ZoneScopedN("cloudsRender");
	if(!cloudLayerSet)
		return;
	const CloudParams *params = &cloudLayer;
	Camera *cam = (Camera*)engine->currentCamera;
	RtShadowPush shadowPush;
	if(cam == nil || !setShadowPush(&shadowPush, cam))
		return;
	TracyVkZone(tracyCtx, cmd, "clouds");
	DepthReadPass pass;
	if(!beginDepthReadPass(&pass))
		return;
	VkCommandBuffer cmd = recordCmd();
	setPassPush(&shadowPush, &pass);
	CloudPush push;
	assert(offsetof(CloudPush, sunColor) == offsetof(RtShadowPush, ao));
	memcpy(&push, &shadowPush, offsetof(CloudPush, sunColor));
	push.camPos[0] += cloudDrift[0];
	push.camPos[1] += cloudDrift[1];
	push.camPos[3] = params->bottom;
	push.sun[0] = params->toSun.x;
	push.sun[1] = params->toSun.y;
	push.sun[2] = params->toSun.z;
	push.sun[3] = params->thickness;
	memcpy(push.sunColor, params->sunColor, sizeof(params->sunColor));
	push.sunColor[3] = params->coverage;
	memcpy(push.ambient, params->ambient, sizeof(params->ambient));
	push.ambient[3] = 0.0f;

	RtFrame *f = &rtFrames[vkGlobals.frame];
	VkExtent2D half = { (uint32)(pass.rect.w+1)/2, (uint32)(pass.rect.h+1)/2 };
	// optimisation: a texel of each 2x2 marched a frame, the rest reprojected from the last frame's
	VkExtent2D quarter = { (half.width+1)/2, (half.height+1)/2 };
	bool32 msaa = pass.samples > 1;
	VkPipeline march = getCloudPipeline(high ? 1 : 0, msaa);
	VkPipeline resolve = getCloudResolvePipeline(msaa);
	VkPipeline blend = getShadowPipeline(pass.colorFormat, pass.depthFormat, pass.samples, PIPE_CLOUDS);
	int32 cur = cloudHistCur ^ 1;
	VkDescriptorSet set = VK_NULL_HANDLE;
	VkDescriptorSet blendSet = VK_NULL_HANDLE;
	if(march && resolve && blend && reserveImage(&traceImage, &traceLayout, TRACE_FORMAT, quarter.width, quarter.height) &&
	   reserveImage(&cloudHist[0], &cloudHistLayout[0], TRACE_FORMAT, half.width, half.height) &&
	   reserveImage(&cloudHist[1], &cloudHistLayout[1], TRACE_FORMAT, half.width, half.height)){
		// they're bound before they're written
		for(int32 i = 0; i < 2; i++)
			if(cloudHistLayout[i] == VK_IMAGE_LAYOUT_UNDEFINED){
				cloudHistValid = 0;
				transitionImage(cmd, cloudHist[i].image, VK_IMAGE_ASPECT_COLOR_BIT, cloudHistLayout[i],
					VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
				cloudHistLayout[i] = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
			}
		set = allocCloudSet(f, pass.depthView, traceImage.view, cloudHist[cloudHistCur].view);
		blendSet = allocCloudSet(f, pass.depthView, cloudHist[cur].view, cloudHist[cloudHistCur].view);
	}
	if(set == VK_NULL_HANDLE || blendSet == VK_NULL_HANDLE){
		endDepthReadPass(0);
		return;
	}

	// the last frame's camera, the drift wraps where the noise repeats
	float32 move = 0.0f;
	for(int32 i = 0; i < 3; i++){
		float32 d = push.camPos[i] - cloudHistCamPos[i];
		d -= CLOUD_TILE*floorf(d/CLOUD_TILE + 0.5f);
		push.camDelta[i] = d;
		move += d*d;
	}
	push.camDelta[3] = 0.0f;
	for(int32 i = 0; i < 16; i++)
		push.reproject[i] = (float32)cloudHistViewProj[i];
	bool32 reproject = cloudHistValid && cloudHistSerial + 1 == frameSerial && cloudHistCam == cam &&
		cloudHistHigh == high && memcmp(cloudHistRect, push.rect, sizeof(cloudHistRect)) == 0 &&
		move < ACCUM_MAX_MOVE*ACCUM_MAX_MOVE;
	// without a history all of them, straight into it
	const int32 *pattern = CLOUD_PATTERN[frameSerial & 3];
	push.pattern[0] = reproject ? pattern[0] : 0;
	push.pattern[1] = reproject ? pattern[1] : 0;
	push.pattern[2] = reproject ? 2 : 1;
	push.pattern[3] = 0;
	assert(sizeof(push) <= sizeof(RtShadowPush));

	{
		TracyVkZone(tracyCtx, cmd, "clouds half res");
		RtImage *images[1] = { reproject ? &traceImage : &cloudHist[cur] };
		VkImageLayout *layouts[1] = { reproject ? &traceLayout : &cloudHistLayout[cur] };
		beginHalfPass(cmd, reproject ? quarter : half, images, layouts, 1);
		vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, march);
		vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, shadowLayout, 0, 1, &set, 0, nil);
		vkCmdPushConstants(cmd, shadowLayout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(push), &push);
		vkCmdDraw(cmd, 3, 1, 0, 0);
		endHalfPass(cmd, images, layouts, 1);
	}
	if(reproject){
		TracyVkZone(tracyCtx, cmd, "clouds reconstruct");
		RtImage *images[1] = { &cloudHist[cur] };
		VkImageLayout *layouts[1] = { &cloudHistLayout[cur] };
		beginHalfPass(cmd, half, images, layouts, 1);
		vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, resolve);
		vkCmdDraw(cmd, 3, 1, 0, 0);
		endHalfPass(cmd, images, layouts, 1);
	}
	cloudHistCur = cur;
	cloudHistSerial = frameSerial;
	cloudHistCam = cam;
	memcpy(cloudHistViewProj, shadowViewProj, sizeof(cloudHistViewProj));
	memcpy(cloudHistCamPos, push.camPos, sizeof(cloudHistCamPos));
	memcpy(cloudHistRect, push.rect, sizeof(cloudHistRect));
	cloudHistHigh = high;
	cloudHistValid = 1;

	beginDepthReadColor(1);
	{
		TracyVkZone(tracyCtx, cmd, "clouds blend");
		vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, blend);
		vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, shadowLayout, 0, 1, &blendSet, 0, nil);
		vkCmdDraw(cmd, 3, 1, 0, 0);
	}
	dirtyCmdState();
	endDepthReadPass(1);
}
}
}

#endif
