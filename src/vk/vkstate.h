// render state, pipelines, descriptors and uniforms of the vulkan backend

namespace rw {
namespace vk {

#define MAXNUMSTAGES 8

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
// VK_FORMAT_UNDEFINED for none, bottomUp for images stored with gl's row order, motion with the motion attachment
void setRenderTargetFormats(VkFormat color, VkFormat depth, uint32 samples, bool bottomUp, bool32 motion);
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
void setupVertexInputRaw(const VertexLayout *layout, VkBuffer vbo, VkBuffer ibo, uint32 primType);
void warmUpShader(int shader, uint64 hash);	// makes the pipelines the keys file has for a new shader
void bindPipeline(int shader);	// builds key from rw render states + current target formats, binds

// uniforms, the ones for render cbs are in rwvkpipe.h
void setBoneMatrices(uint32 offset);	// from allocUniform, sizeof(UniformBones)
uint32 getBoneMatrices(void);
// the moving atomic's last frame (vkmotion.h)
struct UniformMotion;
void setPrevBoneMatrices(uint32 offset);	// as setBoneMatrices
void setMotionUniforms(const UniformMotion *motion);
void setMotionMatrices(const float32 *viewProj, const float32 *prevViewProj);
void setTessParams(const float32 *params);	// u_tessParams, 4 floats
uint8 *allocUniform(uint32 size, uint32 *offset);	// offset into the ring buffer of this frame
void flushUniforms(void);	// object/scene/state uniforms into ring buffer, binds descriptor sets
void batchFreeCache(InstanceDataHeader *header);

// textures
void evictRaster(Raster *raster);
void rasterReplaced(Raster *raster);	// image or view changed, rebind if bound

// counts recordings of the frame command buffer: bumped by every frame and
// every submitAndWait. a raster whose useSerial is this was used by commands
// that have not been submitted yet
extern uint32 recordSerial;
// lodBias in 1/16ths, only for mipmaps
VkSampler getSampler(int32 filter, int32 addressU, int32 addressV, int32 maxAniso, bool32 mipmaps, int32 lodBias = 0);
// the render state's mipmapped textures sample with it, a scene drawn smaller than it's shown (setSceneSize)
void setTextureLodBias(float32 bias);

}
}
