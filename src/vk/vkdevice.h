#include <SDL3/SDL.h>
#include <volk.h>
#include <vk_mem_alloc.h>

namespace rw {
namespace vk {

#define VK_MAX_FRAMES 3

struct DisplayMode
{
	SDL_DisplayMode mode;
	int32 depth;
	uint32 flags;
};

struct DeferredDestroy
{
	void (*fn)(void*);
	void *arg;
};

struct VkFrame
{
	VkCommandPool pool;
	VkCommandBuffer cmd;
	VkCommandBuffer uploadCmd;	// submitted before cmd when there are uploads
	VkFence fence;
	uint64 stagingEnd;	// staging ring position the frame's submits used up to
	VkSemaphore acquireSem;
	VkQueryPool timestamps;	// the frame's start and end on the gpu, nil without timestamps
	bool32 timed;	// both written and not read yet
	DeferredDestroy *deferred;
	int32 numDeferred;
	int32 maxDeferred;
};

struct VkGlobals
{
	VkInstance instance;
	VkDebugUtilsMessengerEXT messenger;
	VkPhysicalDevice physDevice;
	VkDevice device;
	VmaAllocator allocator;
	VkQueue queue;
	uint32 queueFamily;
	VkSurfaceKHR surface;

	VkFormat colorFormat;
	VkFormat depthFormat;

	// swapchain
	VkSwapchainKHR swapchain;
	uint32 numImages;
	VkImage *images;
	VkImageView *imageViews;
	VkImageLayout *imageLayouts;	// tracked by the targets
	VkSemaphore *renderSems;	// per image, signalled by the submit, waited on by present
	VkExtent2D extent;
	VkPresentModeKHR presentMode;
	bool32 vsync;
	uint32 imageIndex;
	// window has no pixels, frames render into a stand-in and aren't presented
	bool32 minimized;
	VkImage standinImage;
	VmaAllocation standinAlloc;
	VkImageView standinView;
	VkImageLayout standinLayout;
	// multisampled attachments of the camera, resolved into the swapchain image
	uint32 msaaSamples;	// of the attachments, 1 for none
	VkExtent2D msaaExtent;
	VkImage msaaColor;
	VmaAllocation msaaColorAlloc;
	VkImageView msaaColorView;
	VkImage msaaDepth;
	VmaAllocation msaaDepthAlloc;
	VkImageView msaaDepthView;
	VkImageView msaaDepthReadView;	// depth only for sampling, when the device can, ray traced shadows read it

	VkFrame frames[VK_MAX_FRAMES];
	int numFrames;
	int frame;
	VkCommandBuffer cmd;	// current frame, nil outside a frame
	bool32 frameStarted;
	bool32 acquireWaited;	// a submit of this frame waited on the acquire already

	VkCommandPool uploadPool;
	VkCommandBuffer oneTimeCmd;
	VkFence oneTimeFence;

	// staging ring, positions grow forever and wrap around in the buffer
	VkBuffer stagingBuf;
	VmaAllocation stagingAlloc;
	uint8 *stagingData;
	uint64 stagingSize;
	uint64 stagingHead;	// next free position
	uint64 stagingTail;	// everything before is retired
	int32 numStagingHolds;	// locked rasters writing into the ring
	uint64 stagingHoldPos;	// where the oldest hold starts
	VkFilter mipFilter;

	VkPhysicalDeviceProperties props;
	bool32 vertexInputDynamic;	// VK_EXT_vertex_input_dynamic_state
	// VK_KHR_acceleration_structure, VK_KHR_ray_query and buffer device addresses, see vkrt.h
	bool32 rayQuery;
	bool32 memoryBudget;	// VK_EXT_memory_budget
	uint32 frameIndex;	// vma's, for its budget
	// tessellationShader, the curved triangles (setupTessellation)
	bool32 tessellation;
	// depthBounds, the occlusion's blend's test
	bool32 depthBounds;
	// independentBlend, the motion vectors (vkmotion.h)
	bool32 independentBlend;
	bool32 multiDrawIndirect;	// and the first instance of indirect draws
	bool32 drawIndirectCount;	// with ray queries, the gpu culled draws
	// pipelineFragmentShadingRate, setCoarseShading
	bool32 shadingRate;
	// VK_KHR_dynamic_rendering_local_read, the gamma curve reads the frame where it's drawn
	bool32 localRead;
	bool32 swapchainLocalRead;	// its images are input attachments too
	// VK_NV_low_latency2 with present ids, nvidia reflex
	bool32 lowLatency;
#ifdef USE_AMD_FSR
	// frame generation's own present and image acquire queues beside queue, null without them
	VkQueue fgPresentQueue;
	uint32 fgPresentFamily;
	VkQueue fgAcquireQueue;
	uint32 fgAcquireFamily;
	bool32 timelineSemaphore;	// ffx's swapchain needs it
#endif

	// window
	SDL_Window **pWindow;
	SDL_Window *window;
	bool32 externalWindow;
	int numDisplays;
	int currentDisplay;

	DisplayMode *modes;
	int numModes;
	int currentMode;
	int presentWidth, presentHeight;
	int presentOffX, presentOffY;

	// for opening the window
	int winWidth, winHeight;
	const char *winTitle;
	uint32 numSamples;
	bool32 msaaBlocked;	// blockMultisampling, numSamples is kept
};

extern VkGlobals vkGlobals;

// runs when the current frame is retired
void deferDestroy(void (*fn)(void*), void *arg);
// blocking commands, for readbacks. queued uploads go first
VkCommandBuffer beginOneTimeCmd(void);
void endOneTimeCmd(VkCommandBuffer cmd);

// staging memory, written by the cpu and copied by the next submit.
// alloc is nil for the ring, else a buffer of its own that the upload frees.
// a hold keeps the ring memory across submits until releaseStaging
uint8 *allocStaging(uint32 size, uint32 align, bool32 hold,
	VkBuffer *buf, VkDeviceSize *offset, VmaAllocation *alloc);
void releaseStaging(void);
// queued uploads, recorded into the command buffer that goes before the frame's.
// layouts of the destination are those after all queued uploads
void queueImageUpload(VkImage image, VkImageAspectFlags aspect, int32 numMips, VkImageLayout oldLayout,
	VkBuffer src, VmaAllocation srcAlloc, const VkBufferImageCopy *region);
void queueImageMips(VkImage image, int32 width, int32 height);
void queueImageKeep(VkImage image, VkImage from, VkImageLayout fromLayout, int32 width, int32 height);
void queueBufferUpload(VkBuffer dst, VkDeviceSize dstOffset, VkBuffer src, VmaAllocation srcAlloc,
	VkDeviceSize srcOffset, VkDeviceSize size);
// the destination dies before the uploads were submitted
void cancelImageUploads(VkImage image);
void cancelBufferUploads(VkBuffer buffer, VkDeviceSize offset, VkDeviceSize size);

VkImage getSwapchainImage(void);
VkImageView getSwapchainView(void);
VkImageLayout *getSwapchainLayout(void);
uint32 getMaxSamples(void);
void submitAndWait(void);
// waits for the present thread and the gpu
void deviceWaitIdle(void);

// starts the frame's command buffer and gets a swapchain image if not done yet
void beginFrame(void);
// FrameStats' times
float32 getGpuFrameTime(void);
float32 getWaitTime(void);
const char *getPresentModeName(void);
// waits for the present thread's last job
void waitPresentDone(void);
// the gamma curve over image, of the swapchain's format and size. nothing with the curve off or the image undefined
void applyGammaTo(VkCommandBuffer cmd, VkImage image, VkImageView view, VkImageLayout *layout);

#ifdef USE_AMD_FSR
// frame generation's swapchain (vkframegen.cpp). the present thread does acquire and present, the rest is done with it
// idle and the queue locked
bool32 frameGenWanted(void);
// ffx makes it from ci. null if it can't, not tried again until setFrameGen changes
VkSwapchainKHR frameGenCreateSwapchain(const VkSwapchainCreateInfoKHR *ci);
void frameGenDestroySwapchain(void);
VkResult frameGenGetImages(uint32 *count, VkImage *images);
VkResult frameGenAcquire(VkSemaphore sem, uint32 *index);
VkResult frameGenPresent(VkQueue queue, const VkPresentInfoKHR *pi);
// before the device waits idle, ffx's threads use its queues
void frameGenWaitPresents(void);
// the frame about to be presented, after the last present
void frameGenConfigure(void);
void frameGenShutdown(void);
#endif

}
}
