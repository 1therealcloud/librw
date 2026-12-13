// tracy gpu zones: TracyVkZone(tracyCtx, cmd, "name"), nothing without TRACY_ENABLE
#include <tracy/TracyVulkan.hpp>

#ifdef TRACY_ENABLE
#undef TracyVkZone
#define TracyVkZone(ctx, cmd, name) static constexpr tracy::SourceLocationData TracyConcat(__tracy_gpu_source_location, TracyLine) { name, TracyFunction, TracyFile, (uint32_t)TracyLine, 0 }; \
	rw::vk::StreamVkZone TracyConcat(___tracy_gpu_zone, TracyLine)(&TracyConcat(__tracy_gpu_source_location, TracyLine))
#endif

namespace rw {
namespace vk {

extern TracyVkCtx tracyCtx;

#ifdef TRACY_ENABLE
VkCommandBuffer recordCmd(void);

// starts and ends after what's queued (vkstream.h), the given cmd isn't used. synchronous: what it's around
// records into the command buffer directly
struct StreamVkZone
{
	tracy::VkCtxScope scope;
	StreamVkZone(const tracy::SourceLocationData *loc) : scope(tracyCtx, loc, recordCmd(), true) {}
	~StreamVkZone(void) { recordCmd(); }
};
#endif

}
}
