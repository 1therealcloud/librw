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
// ssaoRender has the same passes without the rays, on any device (ssao.frag)

namespace rw {
namespace vk {

#ifdef RW_VULKAN

struct RtBlas;

void registerRtPlugin(void);
// the passes over the depth, with ray queries the ray tracing too: turns them off if anything fails
void openRt(void);
void closeRt(void);
void rtNewFrame(void);	// by beginFrame

// a header made, or its vertex buffer replaced or going away. moved if the positions
// changed or it goes, its blas goes with them
void rtInitHeader(InstanceDataHeader *header);
void rtReleaseHeader(InstanceDataHeader *header, bool32 moved);
// its image is going away or replaced
void rtReleaseRaster(Raster *raster);

#endif

}
}
