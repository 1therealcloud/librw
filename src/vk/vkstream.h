namespace rw {
namespace vk {

// the draws' commands: the main thread queues them and a worker records them into the frame's command buffer, so the
// driver's recording runs next to the game. whatever records into it directly takes it with recordCmd(), which waits
// for what's queued

void openStream(void);
void closeStream(void);
// the frame's command buffer once everything queued is in it
// or, before a part that isn't, one of its own that's submitted after it. valid until something is queued
VkCommandBuffer recordCmd(void);

// how often a frame can go on in another command buffer, it waits after that
#define MAX_CMD_SPLITS 8
#define MAX_FRAME_CMDS (1 + 2*MAX_CMD_SPLITS)
// starts the frame's recording, or restarts it after a submit that was waited for
void streamBeginCmd(VkCommandBuffer cmd);
// waits for everything, returns the frame's last command buffer. the ones before it are ended, it isn't
VkCommandBuffer streamFinishCmd(void);
// the frame's last command buffer, the main thread's own, when the worker still has some to record: it isn't waited for
// then. nil when there's nothing to gain or no buffer left, streamFinishCmd is for that
VkCommandBuffer streamTailCmd(void);
// ends it, returns what streamWaitRecorded waits for before the submit
uint64 streamEndTail(void);
void streamWaitRecorded(uint64 pos);
// the frame's command buffers for the submit, returns how many
uint32 streamGetCmds(VkCommandBufferSubmitInfo *cbi);
void streamDestroyCmds(void);

// a place in the queue for commands that another thread queues meanwhile, with the part as its DrawContext's stream
struct StreamPart;
StreamPart *streamCreatePart(void);
void streamDestroyPart(StreamPart *part);
// before it's built, 0 when nothing is queued
bool32 streamOpenPart(StreamPart *part);
bool32 streamPutPart(StreamPart *part);	// by the main thread. false when nothing is queued but recorded at once
void streamPartDone(StreamPart *part);	// by the other one, it's all queued

#ifdef TRACY_ENABLE
// tracy gpu zones in the queue's order, the worker opens and closes them. only around queued commands, the name has
// to outlive the zone
void streamZoneBegin(const char *name, size_t len);
void streamZoneEnd(void);
// the frame's end: the ones still open end in its command buffer
void streamCloseZones(void);
#endif
void streamBindPipeline(VkPipeline pipeline);
void streamBindSets(VkPipelineLayout layout, uint32 first, uint32 count, const VkDescriptorSet *sets,
	uint32 numDynamic, const uint32 *dynamicOffsets);
void streamPushConstants(VkPipelineLayout layout, VkShaderStageFlags stages, uint32 size, const void *data);
void streamBindVertexBuffers(uint32 first, uint32 count, const VkBuffer *buffers, const VkDeviceSize *offsets);
void streamBindIndexBuffer(VkBuffer buffer, VkDeviceSize offset);
void streamDraw(uint32 numVertices, uint32 firstVertex);
void streamDrawIndexed(uint32 numIndices, uint32 firstIndex, int32 vertexOffset,
	uint32 firstInstance = 0, uint32 numInstances = 1);
void streamVertexInput(uint32 numBindings, const VkVertexInputBindingDescription2EXT *bindings,
	uint32 numAttribs, const VkVertexInputAttributeDescription2EXT *attribs);
void streamBarrier(const VkImageMemoryBarrier2 *barrier);
// fn records into the command buffer on the worker, with a copy of data aligned to 8
typedef void (*StreamCallback)(VkCommandBuffer cmd, const void *data);
void streamCall(StreamCallback fn, const void *data, uint32 size);
// at most two colour attachments, the stencil's is the depth's or none
void streamBeginRendering(const VkRenderingInfo *info);
void streamEndRendering(void);
void streamViewport(const VkViewport *viewport, const VkRect2D *scissor);
void streamClearAttachments(uint32 count, const VkClearAttachment *attachments, const VkClearRect *rect);

// the dynamic states that changed, set in the order of the mask's bits
enum {
	DYN_CULL = 1<<0,
	DYN_FRONT = 1<<1,
	DYN_TOPOLOGY = 1<<2,
	DYN_SHADING_RATE = 1<<3,
	DYN_DEPTH_TEST = 1<<4,
	DYN_DEPTH_WRITE = 1<<5,
	DYN_DEPTH_COMPARE = 1<<6,
	DYN_STENCIL_TEST = 1<<7,
	DYN_STENCIL_OP = 1<<8,
	DYN_STENCIL_REF = 1<<9,
	DYN_STENCIL_MASK = 1<<10,
	DYN_STENCIL_WRITE_MASK = 1<<11
};
struct StreamDynState
{
	VkCullModeFlags cullMode;
	VkFrontFace frontFace;
	VkPrimitiveTopology topology;
	uint32 shadingRate;
	VkBool32 depthTest, depthWrite;
	VkCompareOp depthCompare;
	VkBool32 stencilTest;
	VkStencilOp stencilFail, stencilPass, stencilZFail, stencilBackZFail;
	VkCompareOp stencilCompare;
	uint32 stencilRef, stencilMask, stencilWriteMask;
};
void streamDynamicState(uint32 mask, const StreamDynState *state);

}
}
