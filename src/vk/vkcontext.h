// the state draws are built from, one per thread that builds them. the main thread's is the default

namespace rw {
namespace vk {

#define MAX_VTX_BINDINGS 5
#define MAX_VTX_ATTRIBS 16

struct RwRasterStateCache {
	Raster *raster;
	Texture::Addressing addressingU;
	Texture::Addressing addressingV;
	Texture::FilterMode filter;
	int32 maxAniso;
};

// cached RW render states
struct RwStateCache {
	bool32 vertexAlpha;
	uint32 alphaTestEnable;
	uint32 alphaFunc;
	bool32 textureAlpha;
	bool32 blendEnable;
	uint32 srcblend, destblend;
	uint32 zwrite;
	uint32 ztest;
	uint32 cullmode;
	uint32 stencilenable;
	uint32 stencilpass;
	uint32 stencilfail;
	uint32 stencilzfail;
	uint32 stencilfunc;
	uint32 stencilref;
	uint32 stencilmask;
	uint32 stencilwritemask;
	uint32 fogEnable;
	float32 fogStart;
	float32 fogEnd;

	// emulation of PS2 GS
	bool32 gsalpha;
	uint32 gsalpharef;

	RwRasterStateCache texstage[MAXNUMSTAGES];
};

// vulkan state that is dynamic, set on the command buffer
struct VkDynState {
	VkCullModeFlags cullMode;
	VkFrontFace frontFace;
	VkBool32 depthTest;
	VkBool32 depthWrite;
	VkCompareOp depthCompare;
	VkBool32 stencilTest;
	VkStencilOp stencilFail, stencilPass, stencilZFail;
	VkStencilOp stencilBackZFail;	// setStencilBackZFail, else the same
	VkCompareOp stencilCompare;
	uint32 stencilRef, stencilMask, stencilWriteMask;
	VkPrimitiveTopology topology;
	uint32 shadingRate;
};

// state that goes into the pipeline key
struct PipelineKey {
	uint64 layoutHash;
	int32 shader;
	uint32 blend;	// enable | src<<1 | dst<<5
	VkFormat colorFormat;
	VkFormat depthFormat;
	uint32 topologyClass;
	uint32 samples;
	uint32 dynState;	// packDynState, 0 where it's dynamic
	uint32 pad;
};

struct StreamPart;
struct UniformRings;
struct TexComboEntry;
struct DrawList;

struct DrawContext
{
	// a part's, nil for the main thread's
	StreamPart *stream;
	DrawList *list;	// what's drawn goes in it
	bool32 motion;	// taa needs where what's drawn was the last frame
	Camera *camera;	// the ones a part's draws see, nil for the engine's current
	World *world;
	VkCommandBuffer partCmd;	// stands for the one it's recorded into, that isn't known yet
	UniformRings *uniforms;
	TexComboEntry *texCombos;

	// vkstate.cpp
	RwStateCache rwStateCache;
	int32 alphaFunc;
	float32 alphaRef;
	bool32 farDepth;

	UniformState uniformState;
	UniformScene uniformScene;
	UniformObject uniformObject;
	UniformObject lastObject;	// as last written to the ring
	int32 numLights;	// setLights' entries in uniformObject, the end's too
	UniformPush uniformPush;
	UniformUser uniformUser;
	bool32 stateDirty = 1;
	bool32 sceneDirty = 1;
	bool32 objectDirty = 1;
	bool32 lastObjectValid;
	bool32 pushDirty = 1;
	bool32 userDirty = 1;
	uint32 dynOffsets[NUM_UNIFORM_BINDINGS];

	VkDynState curDynState, oldDynState;
	VkFormat curColorFormat, curDepthFormat;
	uint32 curSamples;

	// current vertex layout
	VkVertexInputBindingDescription curBindings[MAX_VTX_BINDINGS];
	VkVertexInputAttributeDescription curAttribs[MAX_VTX_ATTRIBS];
	int curNumBindings, curNumAttribs;
	uint64 curLayoutHash;
	bool32 vertexInputDirty;	// for vkCmdSetVertexInputEXT

	// what is bound on the current command buffer
	VkCommandBuffer lastCmd;
	VkPipeline boundPipeline;
	PipelineKey pipeKey;	// of boundPipeline
	VkDescriptorSet boundTexSet;
	bool32 uniformSetDirty;
	bool32 textureSetDirty;
	bool32 texCheckDirty = 1;
	bool32 rtSetsDirty;
	struct BatchPass *batch;
	// batchDrawRecords' drawInst is this many of these instead, 0 none
	uint32 batchRun, batchRunFirst;
	const struct BatchRecord *batchRecords;
	int32 batchRecordStride;
	// or the merged ones as this draw, no set none
	VkDescriptorSet mergeSet;
	uint32 mergeFirst, mergeNum;
	VkDescriptorSet boundBatchSet;	// the textures' of the batched draws
	bool32 batchInstances;	// the vertex layouts are with the records
	bool32 boundInstances;	// their buffer

	FrameStats curFrameStats;

	// vkrender.cpp
	// shader picked by the render cb, rebound before every draw since
	// the gs alpha emulation changes render states between draws
	int curShader;
	// drawInstTess sets it, the draws are the header's patches
	bool32 patchDraw;
	// current bindings, rebound in a new recording. submitAndWait restarts
	// the same command buffer, so the handle can't tell, the serial can
	uint32 bindSerial;
	VkBuffer bindBufs[2];
	VkDeviceSize bindOffsets[2];
	int bindNum;
	VkBuffer bindIbo;
	// where the current header's buffers start, in elements
	int32 vertexBase;
	uint32 indexBase;
};

extern thread_local DrawContext *dc;
// what it's filled over
DrawContext *listPrev(const DrawList *list);

}
}
