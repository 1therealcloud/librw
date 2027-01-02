// the world smaller than the screen, the api is in rwvk.h (setSceneScale)

namespace rw {
namespace vk {

#ifdef RW_VULKAN

// before the frame's images are made, the scale is the frame's from here on
void sceneNewFrame(void);
// the frame's world is smaller than the screen
bool32 sceneScaled(void);
// between beginScene and endScene of such a frame: the camera's image isn't the swapchain's but this one
bool32 inScene(void);
enum { MAX_MIP_BIAS = 3 };	// two bits of the samplers' keys
// how many half mips sharper the world's textures are: as sharp as they'd be at the screen's size
int32 getSceneMipBias(void);
// changes with it
uint32 getSceneMipBiasSerial(void);
// the world's size, the swapchain's when it isn't scaled
VkExtent2D getSceneExtent(void);
// of what a camera on the screen draws to now
VkExtent2D getScreenExtent(void);
VkImage getSceneImage(void);
VkImageView getSceneView(void);
VkImageLayout *getSceneLayout(void);
// the depth of what's drawn over the smaller world, of the swapchain's size. nothing of it is kept between the passes
VkImage getOverlayDepth(void);
VkImageView getOverlayDepthView(void);
// a shown frame that never got to endScene
void dropScene(void);
void closeScene(void);

#endif

}
}
