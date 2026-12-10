#ifdef RW_VULKAN
#include <SDL3/SDL.h>

// vulkan's dispatchable handles as vulkan_core.h declares them, for the overlay without its headers
typedef struct VkInstance_T *VkInstance;
typedef struct VkPhysicalDevice_T *VkPhysicalDevice;
typedef struct VkDevice_T *VkDevice;
typedef struct VkQueue_T *VkQueue;
typedef struct VkCommandBuffer_T *VkCommandBuffer;
#endif

namespace rw {

#ifdef RW_VULKAN
struct EngineOpenParams
{
	SDL_Window **window;	// a window here is used instead of making one, it needs SDL_WINDOW_VULKAN
	bool32 fullscreen;
	int width, height;
	const char *windowtitle;
};
#endif

namespace vk {

void registerPlatformPlugins(void);

extern Device renderdevice;

struct VkCaps
{
	bool32 dxtSupported;
	float maxAnisotropy;
};
extern VkCaps vkCaps;

void initSkin(void);
void initMatFX(void);

// exponent of the curve the finished frame goes through before it is shown, 1 leaves it alone.
// screenshots are read before it
void setGamma(float32 exponent);

#ifdef RW_VULKAN
// an overlay over the finished frame (dear imgui's vulkan backend): drawn after the gamma curve on the
// swapchain image, it isn't in screenshots. what its renderer needs of the device
struct OverlayInfo
{
	uint32 apiVersion;
	VkInstance instance;
	VkPhysicalDevice physDevice;
	VkDevice device;
	uint32 queueFamily;
	VkQueue queue;
	int32 colorFormat;	// VkFormat of the swapchain's images, a new swapchain can change it
	uint32 numImages;	// of the swapchain
	uint32 numFrames;	// in flight: what a frame's commands use is free again that many frames later
};
void getOverlayInfo(OverlayInfo *info);
// called by the show of each frame that's presented, inside dynamic rendering of the swapchain image
// (its colour only, loaded, no depth) with the frame's command buffer. nil for none
void setOverlayCallback(void (*cb)(VkCommandBuffer cmd));
// the queue to the caller alone, for an overlay's own submits: the device's submits and presents
// wait until unlockQueue
void lockQueue(void);
void unlockQueue(void);
#endif

// nvidia reflex, VK_NV_low_latency2. all of it does nothing without the extension
enum ReflexMode
{
	REFLEX_OFF,
	REFLEX_ON,
	REFLEX_BOOST	// on, the gpu's clocks kept up
};
// the frame's points in time for the driver's latency measures
enum ReflexMarker
{
	REFLEX_SIMULATION_START,	// starts the next frame
	REFLEX_SIMULATION_END,
	REFLEX_RENDERSUBMIT_START,
	REFLEX_INPUT_SAMPLE
};
bool32 reflexSupported(void);
// intervalUs is the shortest time between frames the sleep keeps to, 0 for none.
// cheap when nothing changed, it stays across swapchains
void setReflexMode(int32 mode, uint32 intervalUs);
// waits until the next frame should start, before its input is read.
// returns 0 if it didn't wait: reflex off or nothing presented to
bool32 reflexSleep(void);
// the end of the frame's submit and its present are marked by the device
void reflexMarker(int32 marker);

// ray traced sun shadows and ambient occlusion, only with ray queries. each frame:
// rtBeginFrame, rtAddAtomic for every caster, rtSetSun, rtSetAo, then rtBuild before
// the scene is drawn.
// the atomics must stay alive until rtBuild
bool32 rtSupported(void);
void rtBeginFrame(void);
void rtAddAtomic(Atomic *atomic);
// a caster that sways like the WIND vertex shader of the game's building pipes: wind is
// its u_pipeWind (the noise's offset in xy, the strength in z), the prelight alpha the mask.
// it gets a blas of its own, refitted each frame, dropped a while after it's last added
void rtAddWindAtomic(Atomic *atomic, const float32 *wind);
// dir towards the sun, strength 0 casts no rays. range is how far from the camera the
// casters were added, the shadows fade out before it
void rtSetSun(const V3d *dir, float32 strength, float32 range);
// how dark the fully occluded is, 0 for none. radius is how far its rays go, it fades out
// up to range from the camera
void rtSetAo(float32 strength, float32 radius, float32 range);
// with the occlusion, how dark where the sky's hidden, 0 for none: under bridges, in tunnels
// and alleys. length is how far its rays look for what hides it, it fades out up to range from the camera
void rtSetSky(float32 strength, float32 length, float32 range);
// the sky's colour the sun's shadows take, it lights them, by strength, 0 for none
void rtSetSkyTint(const RGBAf *colour, float32 strength);
// how big the sun and the lights are, their shadows soften away from what casts them: the sun's radius as
// its tangent, the lights' in units
void rtSetSoftness(float32 sun, float32 lights);
// the sun's light the air scatters towards the camera, its shafts between what casts shadows: its colour, how
// dense the air is (0 for none) and how far along the view it's looked for
void rtSetScatter(const RGBAf *colour, float32 density, float32 length);
// a light that rtRenderShadows adds where its ray reaches: a point light, or a spot light
// when spotCos, the cosine of its cone's half angle, isn't 0. it fades out to range.
// keep in sync with rttrace.frag
struct RtLight
{
	V3d pos;
	float32 range;
	V3d dir;	// spot lights. point lights: where their haze is centred, from pos
	float32 spotCos;
	float32 color[3];	// what's lit is scaled by 1 plus this
	float32 clear;	// how far short of it its shadow rays stop, what's nearer doesn't shadow it. 0 for the least
	// how bright the air round it glows towards the camera, its light scattered, 0 for none: the inverse square
	// of the distance from it, but within the core's radius, up to its range
	float32 haze[3];
	float32 hazeCore;
};
enum { RT_MAX_LIGHTS = 32 };
// the frame's lights, at most RT_MAX_LIGHTS, before rtBuild
void rtSetLights(const RtLight *lights, int32 num);
void rtBuild(void);
// darkens what the current camera drew where the sun doesn't reach, by the strength, and
// where it's occluded, and lights it where the lights reach.
// after the opaque scene, it traces from the depth buffer. needs this frame's rtBuild
void rtRenderShadows(void);

// ray traced reflections: everything added to rtBuild is what they see, with its texture, its material's colour as
// it was added and its prelight, or lit by the ambient and the sun, fogged. a ray that hits nothing sees the sky's
// colours. a shader that traces them includes shaders/rtreflect.glsl, the render state binds its sets
struct RtReflectParams
{
	RGBAf skyTop;	// above
	RGBAf skyBottom;	// at the horizon, darker below it
	RGBAf ambient;	// what isn't prelit is lit by it and the sun
	RGBAf sunColor;
	V3d toSun;
	RGBAf fogColor;
	float32 fogStart;
	float32 fogEnd;
	float32 range;	// how far the rays look
};
// on with params, off with nil, before the frame's rtAddAtomic
void rtSetReflections(const RtReflectParams *params);
// this frame's rtBuild made them, a shader can trace them
bool32 rtReflectionsReady(void);
// what the current camera drew gets wet, by how wet it is (0 to 1): what faces up mirrors what's round it, the flat
// ground most with puddles, the walls are only darker. traced from the depth at half resolution, the near surfaces
// only, where something's over them they stay dry. after the opaque scene, what's drawn after stays dry.
// ripples (0 to 1, 0 for none) is how strong the rain's rings on the flat ground are, time their time in seconds,
// wrapped at a whole number of rtwetblend.frag's RIPPLE_PERIOD
void rtRenderWet(float32 wetness, float32 ripples, float32 time);

// screen space ambient occlusion from the current camera's depth, after the opaque scene, before rtRenderShadows.
// the estimator (SsaoMode), how dark the fully occluded is, how far round it looks, and how far it fades out to
enum SsaoMode
{
	SSAO_SIMPLE,	// ssao.frag, depth samples on a spiral
	SSAO_GTAO,	// gtao.frag, ground truth ao, better and about as fast
};
bool32 ssaoSupported(void);
void ssaoRender(int32 mode, float32 strength, float32 radius, float32 range);

// curved triangles (shaders/pntess.glsl): what render cbs draw with setupTessellation (rwvkpipe.h), the skin's
// included, gets round silhouettes near the camera. only with the device's tessellation shaders
bool32 tessellationSupported(void);
// what camera draws tessellated, nil for none: up to maxFactor segments an edge, enough for the segments to
// be about errorPixels off the curve on the screen, fading out to the flat triangles between fadeStart and fadeEnd from it
void setTessellation(Camera *camera, float32 maxFactor, float32 errorPixels, float32 fadeStart, float32 fadeEnd);

// a layer of clouds over the sky, marched through at half resolution and blended over what the
// current camera drew
struct CloudParams
{
	V3d toSun;	// or the moon
	float32 sunColor[3];	// its light on them
	float32 ambient[3];	// the sky's light on them
	float32 coverage;	// how much of the sky they cover, 0 to 1
	float32 bottom;	// the layer's height
	float32 thickness;
	float32 drift[2];	// how far they moved with the wind
	float32 shadow;	// how much their shadow darkens the ground, 0 to 1
};
bool32 cloudsSupported(void);
// high marches more, lights them through more and erodes their edges
// the layer this frame, before the sun's shadow is traced: they shadow it
void cloudsSetLayer(const CloudParams *params);
// over what's drawn already, behind what's in front of the layer
void cloudsRender(bool32 high);
// how much of the light from dir gets through the layer set to the camera, 1 without it
float32 cloudsTransmittance(V3d dir);

// a copy of what the current camera drew, for reflections in the next frame: its colour, and in alpha its depth
// along the camera's view (gl's clip w), 10000 where there's nothing. its mip levels above the first are the
// depth's hierarchy, each texel the nearest and farthest depth (red, green) of the viewport's pixels under it,
// for texelFetch. a half float camera texture of the camera's viewport, top row first, that stays librw's until
// the engine closes. once a frame, after the scene and before the 2d. nil if it can't, it works without ray queries
bool32 sceneCopySupported(void);
Raster *sceneCopy(void);
// how far each pixel is from the camera (no colour), 10000 where there's nothing, in its only channel, red, of the
// current camera as it is now, for soft particles: made by the frame's first call, after the opaque scene, the later
// ones of the frame return it. nil if it can't
Raster *sceneDistance(void);

// eye adaptation: the current camera's frame metered on the gpu, the eye's level kept there and moved towards it by
// dt. what's far brighter than it glares, what's far darker sinks into black.
// once a frame, after the scene, before the 2d
struct EyeAdaptParams
{
	float32 dt;	// seconds since the last frame
	// the average luminance (0 to 1) the eye follows within
	float32 minLuminance;
	float32 maxLuminance;
	float32 strength;	// EV more per EV past the ranges
	float32 shadowRange;	// EV below the eye's level seen as they are
	float32 highlightRange;	// and above
	float32 maxBrighten;	// in EV
	float32 maxDarken;
	float32 darkTime;	// time constants in seconds, getting used to the dark
	float32 brightTime;	// and to bright light
	bool32 reset;	// starts adapted, as when turned on
};
bool32 eyeAdaptSupported(void);
void eyeAdapt(const EyeAdaptParams *params);

// the current camera's depth set aside and put back, so that what's drawn in between
// can write depth that what's drawn after doesn't see
bool32 saveDepth(void);
void restoreDepth(void);

void *destroyNativeData(void *object, int32, int32);

void allocateDXT(Raster *raster, int32 dxt, int32 numLevels, bool32 hasAlpha);
// a raster with alpha that is never under half, the shadows' alpha test keeps all of it
void setSolidAlpha(Raster *raster, bool32 solid);

Texture *readNativeTexture(Stream *stream);
void writeNativeTexture(Texture *tex, Stream *stream);
uint32 getSizeNativeTexture(Texture *tex);

struct Im3DVertex
{
	V3d     position;
	V3d     normal;		// librw extension
	uint8   r, g, b, a;
	float32 u, v;

	void setX(float32 x) { this->position.x = x; }
	void setY(float32 y) { this->position.y = y; }
	void setZ(float32 z) { this->position.z = z; }
	void setNormalX(float32 x) { this->normal.x = x; }
	void setNormalY(float32 y) { this->normal.y = y; }
	void setNormalZ(float32 z) { this->normal.z = z; }
	void setColor(uint8 r, uint8 g, uint8 b, uint8 a) {
		this->r = r; this->g = g; this->b = b; this->a = a; }
	void setU(float32 u) { this->u = u; }
	void setV(float32 v) { this->v = v; }

	float getX(void) { return this->position.x; }
	float getY(void) { return this->position.y; }
	float getZ(void) { return this->position.z; }
	float getNormalX(void) { return this->normal.x; }
	float getNormalY(void) { return this->normal.y; }
	float getNormalZ(void) { return this->normal.z; }
	RGBA getColor(void) { return makeRGBA(this->r, this->g, this->b, this->a); }
	float getU(void) { return this->u; }
	float getV(void) { return this->v; }
};
extern RGBA im3dMaterialColor;
extern SurfaceProperties im3dSurfaceProps;

struct Im2DVertex
{
	float32 x, y, z, w;
	uint8   r, g, b, a;
	float32 u, v;

	void setScreenX(float32 x) { this->x = x; }
	void setScreenY(float32 y) { this->y = y; }
	void setScreenZ(float32 z) { this->z = z; }
	// w is multiplied back in the shader to counteract the divide
	void setCameraZ(float32 z) { this->w = z; }
	void setRecipCameraZ(float32 recipz) { this->w = 1.0f/recipz; }
	void setColor(uint8 r, uint8 g, uint8 b, uint8 a) {
		this->r = r; this->g = g; this->b = b; this->a = a; }
	void setU(float32 u, float recipz) { this->u = u; }
	void setV(float32 v, float recipz) { this->v = v; }

	float getScreenX(void) { return this->x; }
	float getScreenY(void) { return this->y; }
	float getScreenZ(void) { return this->z; }
	float getCameraZ(void) { return this->w; }
	float getRecipCameraZ(void) { return 1.0f/this->w; }
	RGBA getColor(void) { return makeRGBA(this->r, this->g, this->b, this->a); }
	float getU(void) { return this->u; }
	float getV(void) { return this->v; }
};

// Vertex shader bits
enum
{
	// These should be low so they could be used as indices
	VSLIGHT_DIRECT	= 1,
	VSLIGHT_POINT	= 2,
	VSLIGHT_SPOT	= 4,
	VSLIGHT_MASK	= 7,	// all the above
	// less critical
	VSLIGHT_AMBIENT = 8,
};

}
}
