// ray traced sun shadows with ray queries, the api is in rwvk.h
//
// rigid geometry has a bottom level acceleration structure per InstanceDataHeaderVk, built the
// first time an atomic with it is added and compacted when its frame comes around again.
// skinned atomics have their own, skinned by a compute shader and refitted each frame they're added.
// so have the ones swayed by the wind near the camera (rtAddWindAtomic, rtwind.comp), dropped
// when they haven't been added for a while
// the top level one is built per frame in flight. rtRenderShadows traces it once per 2x2 pixels
// from the camera's depth (rttrace.frag) and blends that onto the camera's pixels (rtshadow.frag).
// meshes whose textures have alpha are tested by the rays: their textures get a slot in one
// big descriptor array and each build writes a table of the geometries for the shader.
// ssaoRender has the same passes without the rays, on any device (ssao.frag, gtao.frag)
// with reflections (rtSetReflections) the table has every geometry, its texture and material colour, and the render
// state's pipeline layout has the reflections' set and the textures' as sets 2 and 3 (rtreflect.glsl). rtRenderWet
// traces the wet surfaces' from the depth (rtwet.frag) and blends them on (rtwetblend.frag)

namespace rw {
namespace vk {

#ifdef RW_VULKAN

struct RtBlas;

void registerRtPlugin(void);
// the reflections' and the textures' set layouts for the render state's pipeline layout, before openRt. writes them
// to layouts and returns 2, 0 without the textures' array (bindless). turns it and the ray queries off if it fails
int32 rtMainSetLayouts(VkDescriptorSetLayout *layouts);
void rtDestroyLayouts(void);	// after closing the render state
// binds this frame's reflections' sets with the render state's layout, if it has them
void rtBindReflectSets(void);
// the passes over the depth, with ray queries the ray tracing too: turns them off if anything fails
void openRt(void);
void closeRt(void);
void rtNewFrame(void);	// by beginFrame

// for other passes too
bool32 createComputePipeline(const uint32 *code, size_t size, uint32 pushSize, VkDescriptorSetLayout set,
	VkPipelineLayout *layout, VkPipeline *pipeline);
// m and out are column major
bool32 invertMatrix4(const double *m, double *out);
bool32 createModule(const uint32 *code, size_t size, VkShaderModule *module);
void memoryBarrier(VkCommandBuffer cmd, VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess,
	VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess);

// a header made, or its vertex buffer replaced or going away. moved if the positions
// changed or it goes, its blas goes with them
void rtInitHeader(InstanceDataHeader *header);
void rtReleaseHeader(InstanceDataHeader *header, bool32 moved);
// its image is going away or replaced
void rtReleaseRaster(Raster *raster);
// the batched draws' (vkrender.cpp) textures and samplers, in the ray traced casters' texture set
uint32 rtRasterSlot(Raster *raster);	// 0xFFFFFFFF if it can't be sampled yet
bool32 rtSetSampler(uint32 slot, VkSampler sampler);
VkDescriptorSet rtTextureSet(void);
uint32 rtTextureEpoch(void);	// a new set and slots when it changes
// changes with the epoch and when a slot is freed, a raster's slot may be another's after it
uint32 rtTextureSerial(void);

#endif

}
}
