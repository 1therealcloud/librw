// motion vectors of the motion camera (setMotionCamera), the api is in rwvk.h
//
// its pass gets a second colour attachment, MOTION_FORMAT. the draws of an atomic that moved since the last frame
// (its frame, its bones or its setMotionParams) write their own motion into it with the MOTION specialization of
// their shaders (shaders/motion.glsl), from the atomic's last frame kept in a plugin. the rest only leaves it
// alone. motionResolve takes the own motion where its clip w still matches the depth's, the camera's motion over
// the depth elsewhere (shaders/motionresolve.frag)

namespace rw {
namespace vk {

#ifdef RW_VULKAN

// gl's ndc of the last frame minus this one's, the clip w, 1 where written
static const VkFormat MOTION_FORMAT = VK_FORMAT_R16G16B16A16_SFLOAT;
// the resolved motion, in the image's uv
static const VkFormat MOTION_RESOLVED_FORMAT = VK_FORMAT_R16G16_SFLOAT;

void registerMotionPlugin(void);
void motionNewFrame(void);	// by beginFrame
void closeMotion(void);

// the camera's pass gets the motion attachment
bool32 motionEligible(Camera *cam);
// by beginUpdate before the projection's set: jitters proj, the motion camera's matrices for this frame
void motionCameraUpdate(Camera *cam, float32 *proj, const float32 *view);
// the attachment's view for the motion camera's pass, cleared by its first in the frame. nil if it can't be made
VkImageView motionBeginRendering(VkCommandBuffer cmd, VkExtent2D extent, VkAttachmentLoadOp *loadOp);
void motionSetTarget(bool32 motion);	// the pass about to be rendered has it

// around an atomic's render cb
void motionBeginAtomic(Atomic *atomic);
void motionEndAtomic(void);
// the palette uploadSkinMatrices uploaded, num matrices
void motionSkinMatrices(const float32 *bones, int32 num);
// the draw writes its own motion: the atomic moved
bool32 motionDrawWanted(void);
// its last frame's uniforms, before a draw motionDrawWanted wanted
void motionPrepareDraw(void);

#endif

}
}
