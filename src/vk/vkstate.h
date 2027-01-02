// render state, pipelines, descriptors and uniforms of the vulkan backend

namespace rw {
namespace vk {

#define MAXNUMSTAGES 8

struct LightSet;
struct DrawItem;
struct DrawMesh;

// in a list another thread than the main one fills
bool32 inWorkerList(void);

// descriptor layout and uniform structs are in vkshader.h

// gl3-like uniform ids, they write into UniformObject
enum {
	U_MATCOLOR,	// RGBAf
	U_SURFPROPS,	// float[4]
	U_TEXMATRIX0,	// float[16]
	U_TEXMATRIX,	// float[16]
	U_COLORCLAMP,	// RGBAf
	U_ENVCOLOR,	// RGBAf
	U_FXPARAMS,	// float[4]
	U_XFORM,	// float[4]
	NUM_UNIFORMS
};

extern VkPipelineLayout pipelineLayout;

// lifetime, called by the device
void openState(void);
void closeState(void);	// also writes the pipeline cache to disk
void beginFrameState(void);
void invalidateCmdState(void);	// the frame's command buffer was restarted
void dirtyCmdState(void);	// others bound things on the command buffer, everything is bound again

// rw render states, for the device system
void setRenderState(int32 state, void *pvalue);
void *getRenderState(int32 state);
void resetRenderState(void);

// the formats of the attachments being rendered to, set by the targets on beginRendering
// VK_FORMAT_UNDEFINED for none, bottomUp for images stored with gl's row order
void setRenderTargetFormats(VkFormat color, VkFormat depth, uint32 samples, bool bottomUp);
void setFogPlanes(float32 start, float32 end);

// pipelines
void setVertexLayout(const VkVertexInputBindingDescription *bindings, int numBindings,
	const VkVertexInputAttributeDescription *attribs, int numAttribs);
void setPrimitiveTopology(VkPrimitiveTopology topology);
VkBuffer getZeroBuffer(void);	// stride 0 vertex buffer of (0, 0, 0, 1)
// prebuilt layout, hash as setVertexLayout computes it
struct VertexLayout
{
	VkVertexInputBindingDescription bindings[2];
	VkVertexInputAttributeDescription attribs[16];
	int numBindings;
	int numAttribs;
	uint64 hash;
};
void hashVertexLayout(VertexLayout *layout);
bool32 setVertexLayoutCached(const VertexLayout *layout);	// false if already current
void setupVertexInputRaw(const VertexLayout *layout, VkBuffer vbo, VkBuffer ibo, uint32 primType,
	VkBuffer second = VK_NULL_HANDLE, VkDeviceSize secondOffset = 0);	// of the layout's second binding, else the zero buffer
void warmUpShader(int shader, uint64 hash);	// makes the pipelines the keys file has for a new shader
void bindPipeline(int shader);	// builds key from rw render states + current target formats, binds

// the lights as a set, what isn't used of it is zero
void convLights(LightSet *set, const WorldLights *lightData);
// uniforms, the ones for render cbs are in rwvkpipe.h
void setBoneMatrices(uint32 offset);	// from allocUniform, sizeof(UniformBones)
void setTessParams(const float32 *params);	// u_tessParams, 4 floats
uint8 *allocUniform(uint32 size, uint32 *offset);	// offset into the ring buffer of this frame
void flushUniforms(void);	// object/scene/state uniforms into ring buffer, binds descriptor sets
void batchFreeCache(InstanceDataHeader *header);
// a header got another vertex buffer, the models follow before the next dispatch
void sceneMoveVertices(void);
void batchDrawRun(void);

// textures
void evictRaster(Raster *raster);
// out of the states of this thread, those of a list stay
void forgetRaster(Raster *raster);
void rasterReplaced(Raster *raster);	// image or view changed, rebind if bound

// counts recordings of the frame command buffer: bumped by every frame and
// every submitAndWait. a raster whose useSerial is this was used by commands
// that have not been submitted yet
extern uint32 recordSerial;
// mipBias: half mips sharper
VkSampler getSampler(int32 filter, int32 addressU, int32 addressV, int32 maxAniso, bool32 mipmaps, int32 mipBias = 0);

}
}
