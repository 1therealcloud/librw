// temporal antialiasing over the camera's finished picture, the api is in rwvk.h, the shaders taa.comp and taa.frag

namespace rw {
namespace vk {

#ifdef RW_VULKAN

// moves the projection of a camera on the screen between taaBegin and taa, false for others
bool32 taaJitter(const Camera *cam, float32 *proj);
void closeTaa(void);

#endif

}
}
