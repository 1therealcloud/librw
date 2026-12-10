// what the fidelityfx loader gives vkupscale.cpp and vkframegen.cpp
#if defined(RW_VULKAN) && defined(USE_AMD_FSR)
#include "FidelityFX-SDK/Kits/FidelityFX/api/include/vk/ffx_api_vk.h"

namespace rw {
namespace vk {

// the loader's entry points, configure is nil in a loader without it
struct FsrApi
{
	PfnFfxCreateContext createContext;
	PfnFfxDestroyContext destroyContext;
	PfnFfxConfigure configure;
	PfnFfxQuery query;
	PfnFfxDispatch dispatch;
};
// nil without the loader dll
const FsrApi *fsrApi(void);
void fsrBackendDesc(ffxCreateBackendVKDesc *backend);
// empty for a nil image
FfxApiResource fsrImageResource(const UpscaleImage *img, uint32 state);
// ffx's warnings to stderr
void fsrMessage(uint32_t type, const wchar_t *msg);

// frame generation's inputs from the upscaled scene, after its dispatch in the frame's command buffer
void frameGenPrepare(const UpscaleDispatch *d, Camera *cam);

}
}
#endif
