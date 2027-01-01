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
// the camera's own target again, after what's under it changed. outside a pass
void setScreenTarget(Camera *cam);
// the multisampled colour into the swapchain image, before that is read, ends the rendering. nothing when it has it all
void resolveColor(void);
// vkstate's depth test for setFarDepth
void setFarDepthState(bool32 on);

// full screen passes over what the camera drew: its depth turns shader readable,
// beginDepthReadColor then renders into the color, depth tested against it but not written with depthTest.
// false without a readable depth buffer
struct DepthReadPass
{
	VkImageView depthView;	// multisampled when samples > 1. single sampled with DEPTHREAD_RESOLVED
	VkFormat colorFormat;
	VkFormat depthFormat;
	uint32 samples;
	Rect rect;	// the camera's viewport in the image's rows
	bool32 bottomUp;	// row 0 is gl's bottom one
};
enum {
	// optimisation: one sample of the multisampled depth, the farthest, where the device can. the multisampled one
	// costs more to make readable. not with beginDepthReadColor
	DEPTHREAD_RESOLVED = 1,
	// blitTargetColor is used in it
	DEPTHREAD_COLOR = 2
};
bool32 beginDepthReadPass(DepthReadPass *pass, uint32 flags = 0);
// the same but only queued, for what records on the stream's worker
bool32 queueDepthReadPass(DepthReadPass *pass, uint32 flags = 0);
void beginDepthReadColor(bool32 depthTest);
void endDepthReadPass(bool32 colorBegun);
// in a DEPTHREAD_COLOR pass before beginDepthReadColor: the camera's resolved colour in its viewport scaled into all of
// dst with filter, top row first. dst is left a transfer destination
bool32 blitTargetColor(Raster *dst, VkFilter filter);
// the same into the top left of an image at least the viewport's size, already a transfer destination
bool32 blitTargetColorImage(VkImage dst, uint32 width, uint32 height);
// the screen's colour turns shader readable for what's queued before endColorReadPass, for readers' stages. false when the
// camera isn't on the screen or is multisampled, or nothing was drawn yet
bool32 beginColorReadPass(VkPipelineStageFlags2 readers);
void endColorReadPass(VkPipelineStageFlags2 readers);
// the current camera's projection without taa's jitter, devProj has it
const float32 *currentProjection(void);
void closeTarget(void);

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
