namespace rw {
namespace vk {

#ifdef RW_VULKAN

// camera, set by beginUpdate/clearCamera
void beginUpdate(Camera *cam);
void endUpdate(Camera *cam);
void clearCamera(Camera *cam, RGBA *col, uint32 mode);
bool32 rasterRenderFast(Raster *raster, int32 x, int32 y);

// dynamic rendering into the current target, begun lazily before a draw
void beginRendering(void);
void endRendering(void);
bool inRendering(void);
// vkstate's depth test for setFarDepth
void setFarDepthState(bool32 on);

// full screen passes over what the camera drew: its depth turns shader readable,
// beginDepthReadColor then renders into the color, depth tested against it but not written with depthTest.
// false without a readable depth buffer
struct DepthReadPass
{
	VkImageView depthView;	// multisampled when samples > 1
	VkFormat colorFormat;
	VkFormat depthFormat;
	uint32 samples;
	Rect rect;	// the camera's viewport in the image's rows
	bool32 bottomUp;	// row 0 is gl's bottom one
};
bool32 beginDepthReadPass(DepthReadPass *pass);
// the same but only queued, for what records on the stream's worker
bool32 queueDepthReadPass(DepthReadPass *pass);
void beginDepthReadColor(bool32 depthTest);
void endDepthReadPass(bool32 colorBegun);
// in a depth read pass before beginDepthReadColor: the camera's resolved colour in its viewport scaled into all of
// dst with filter, top row first. dst is left a transfer destination
bool32 blitTargetColor(Raster *dst, VkFilter filter);
// the same into the top left of an image at least the viewport's size, already a transfer destination
bool32 blitTargetColorImage(VkImage dst, uint32 width, uint32 height);
void closeTarget(void);

// what a Raster::CAMERA draws into now: the swapchain, or the scene's image while it's begun (beginScene)
VkImage getCameraImage(void);
VkImageLayout *getCameraLayout(void);
VkExtent2D getCameraExtent(void);
// the z raster cam draws with now, the scene's in place of the main camera's
Raster *getCameraZbuffer(Camera *cam);
// the size cam's frame buffer is drawn at
void getCameraRenderSize(Camera *cam, int32 *w, int32 *h);
bool32 sceneActive(void);
// shown this frame: the main camera draws at the display's size again
bool32 sceneEnded(void);
void sceneNewFrame(void);	// by beginFrame
// src, of srcExtent, scaled into the swapchain in place of the scene's own colour
void endSceneWith(VkImage src, VkImageLayout *srcLayout, VkExtent2D srcExtent);
void closeScene(void);

void layoutMasks(VkImageLayout layout, VkPipelineStageFlags2 *stage, VkAccessFlags2 *access);
// image layout transition with synchronization2, coarse stage/access masks derived from the layouts
void transitionImage(VkCommandBuffer cmd, VkImage image, VkImageAspectFlags aspect,
	VkImageLayout oldLayout, VkImageLayout newLayout);
// into the frame's command buffer with the queued draws (vkstream.h), for what goes through them after it
void queueTransitionImage(VkImage image, VkImageAspectFlags aspect, VkImageLayout oldLayout, VkImageLayout newLayout);

// read a camera raster (the swapchain for Raster::CAMERA) back as RGBA8888 rows, top row first,
// out is width*height*4 bytes. flushes and waits for the frame's work
bool32 readbackRaster(Raster *raster, uint8 *out);

#endif

}
}
