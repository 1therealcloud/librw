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
	// submitted before cmd when there are uploads. from its own pool, the stream's worker may still record cmd
	VkCommandPool uploadPool;
	VkCommandBuffer uploadCmd;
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
	VkFilter mipFilter;

	VkPhysicalDeviceProperties props;
	uint32 apiVersion;	// major and minor, what both the loader and the device have
	// what's core in 1.3, vkcompat.cpp does without
	uint32 maxPushConstants;
	bool32 dynamicRendering;
	bool32 synchronization2;
	bool32 extendedDynamicState;	// else they are in the pipeline key
	bool32 demote;
	bool32 cacheControl;
	bool32 vertexInputDynamic;	// VK_EXT_vertex_input_dynamic_state
	// one array of all textures and buffer device addresses, for the batched draws and the ray queries
	bool32 bindless;
	// the batched draws go without it and indirect draws (QUIRK_DIRECT_DRAWS)
	bool32 batchDirect;
	// VK_KHR_acceleration_structure and VK_KHR_ray_query, with bindless, see vkrt.h
	bool32 rayQuery;
	bool32 memoryBudget;	// VK_EXT_memory_budget
	uint32 frameIndex;	// vma's, for its budget
	// tessellationShader, the curved triangles (setupTessellation)
	bool32 tessellation;
	// depthBounds, the occlusion's blend's test
	bool32 depthBounds;
	bool32 depthResolveMax;	// a multisampled depth's farthest sample
	bool32 multiDrawIndirect;	// and the first instance of indirect draws
	bool32 drawIndirectCount;	// with ray queries, the gpu culled draws
	// pipelineFragmentShadingRate, setCoarseShading
	bool32 shadingRate;
	// VK_KHR_dynamic_rendering_local_read, the gamma curve reads the frame where it's drawn
	bool32 localRead;
	bool32 swapchainLocalRead;	// its images are input attachments too
	bool32 swapchainSampled;	// and are read by shaders, cmaa
	bool32 largePoints;
	// VK_NV_low_latency2 with present ids, nvidia reflex
	bool32 lowLatency;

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
};

extern VkGlobals vkGlobals;

// runs when the current frame is retired
void deferDestroy(void (*fn)(void*), void *arg);
// a full screen triangle with v_uv over the swapchain's format. without a depth test, depthFormat is what its pass has
bool32 makeScreenPipeline(VkPipelineLayout layout, const uint32 *frag, size_t fragSize, VkPipeline *pipeline,
	VkFormat depthFormat = VK_FORMAT_UNDEFINED);
// blocking commands, for readbacks. queued uploads go first
VkCommandBuffer beginOneTimeCmd(void);
void endOneTimeCmd(VkCommandBuffer cmd);

// staging memory, written by the cpu and copied by the next submit.
// alloc is nil for the ring, else a buffer of its own that the upload frees.
// a hold keeps the ring memory across submits until releaseStaging
static const uint64 NO_STAGING_HOLD = ~(uint64)0;
uint8 *allocStaging(uint32 size, uint32 align, uint64 *hold,
	VkBuffer *buf, VkDeviceSize *offset, VmaAllocation *alloc);
void releaseStaging(uint64 hold);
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

}
}
