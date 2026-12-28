// what a vulkan 1.1 driver may miss of 1.2 and 1.3: the extensions' functions in place of the core ones or, without
// them, our own. volk's pointers are replaced, so all that calls vulkan through volk just uses the 1.3 functions

namespace rw {
namespace vk {

#ifdef RW_VULKAN

// after volkLoadDevice
void openCompat(void);
// before the device goes, nothing is in flight
void closeCompat(void);
// a view made past volk, attachments of render passes have to be known
void compatAddView(VkImageView view, VkFormat format, VkSampleCountFlagBits samples);

#endif

}
}
