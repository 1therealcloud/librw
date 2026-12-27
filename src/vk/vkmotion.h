// where what moves by itself was the last frame, for taa (vktaa.cpp), the shaders are motion.vert and motion.frag

namespace rw {
namespace vk {

#ifdef RW_VULKAN

// an atomic as it was the last frame
struct DrawMotion
{
	Matrix world;
	const Matrix *bones;	// as many as the item's
};

void registerMotionPlugin(void);
// the item's last frame, false when it stood still or there's none. bones has room for MAXBONES
bool32 takeMotion(Atomic *atomic, const DrawItem *item, DrawMotion *motion, Matrix *bones);
// an item with a last frame is drawn on the screen, by any thread. it stays until the frame is recorded
void addMotion(const DrawItem *item);
void clearMotions(void);

// keep in sync with motion.glsl
struct MotionPush
{
	float32 jitter[4];
	float32 depth[4];
	int32 rect[4];
};

struct MotionPass
{
	MotionPush push;
	// the camera's and the last frame's, column major, without the jitter and their positions
	double viewProj[16], lastViewProj[16];
	V3d pos, lastPos;
	// prepareMotion's
	VkImage image;
	VkImageView view;
	VkDescriptorSet set;
	int32 frame;
};

// xy where it was in pixels from where it is, x is MOTION_NONE where nothing moves by itself
#define MOTION_NONE 32768.0f
// the frame's image for the shaders after it, nil when it can't be made. the depth has to be readable
VkImageView prepareMotion(MotionPass *pass, VkImageView depth);
// where the stream records, all that's drawn before is known there
void recordMotion(VkCommandBuffer cmd, const MotionPass *pass);
// out = a*b, column major
void mulMatrix4(double *out, const double *a, const double *b);
void closeMotion(void);

#endif

}
}
