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
	bool32 etcSupported;
	float maxAnisotropy;
};
extern VkCaps vkCaps;

void initSkin(void);
void initMatFX(void);

// exponent of the curve the finished frame goes through before it is shown, 1 leaves it alone.
// screenshots are read before it
void setGamma(float32 exponent);
// what back faces do to the stencil where the depth test fails, a STENCIL* op. STENCILZFAIL sets it for both sides again
void setStencilBackZFail(uint32 op);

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
	uint32 width, height;	// of the swapchain's images
};
void getOverlayInfo(OverlayInfo *info);
// called by the show of each frame that's presented, inside dynamic rendering of the swapchain image
// (its colour only, what was drawn before is kept, no depth) with the frame's command buffer. nil for none
void setOverlayCallback(void (*cb)(VkCommandBuffer cmd));
// called before that, outside of rendering, for what the overlay draws into its own images
void setOverlayPrepareCallback(void (*cb)(VkCommandBuffer cmd));
// the queue to the caller alone, for an overlay's own submits: the device's submits and presents
// wait until unlockQueue
void lockQueue(void);
void unlockQueue(void);
// until all that was drawn is done
void deviceWaitIdle(void);
// the device's own memory, in bytes: what the game has of it and what the driver lets it have
void getVideoMemory(uint64 *used, uint64 *budget);
// the device the engine runs on
struct DeviceInfo
{
	const char *name;
	uint32 vendorId;
	uint32 deviceId;
	char driver[512];	// the driver's name and version
	uint32 apiVersion;
	uint64 memory;	// bytes of the device's own heaps
};
void getDeviceInfo(DeviceInfo *info);
// the last whole frame's draws through the state cache, the pipelines bound for them and its times
struct FrameStats
{
	uint32 numDraws;
	uint32 numPipelineBinds;
	uint32 numBatched;	// batchMesh's
	float32 gpuTime;	// ms of the frame's commands on the gpu, of the last one that finished. 0 without timestamps
	float32 waitTime;	// ms the cpu waited for the gpu and the present
	const char *presentMode;	// of the swapchain
	uint32 numImages;
};
void getFrameStats(FrameStats *stats);

// what the thread's draws have in place of a model's materials: the model is shared and another thread may be drawing it
struct MaterialSwap
{
	Material *material;
	Texture *texture;
	RGBA color;
	SurfaceProperties surfaceProps;
};
struct DrawSwaps
{
	const MaterialSwap *materials;
	int32 numMaterials;
	Geometry *const *modulated;	// drawn as if they had Geometry::MODULATE
	int32 numModulated;
	int32 maxAlpha;	// of all the materials, with MODULATE. negative for none
	// changes the swap, the material's own, to what this atomic is drawn with. for the materials not in the list
	void (*materialCB)(Atomic *atomic, MaterialSwap *swap);
};
extern thread_local DrawSwaps drawSwaps;
// an atomic's own alpha in place of all its materials', with MODULATE, negative for none. nil when the app has none
extern int32 (*atomicAlphaCB)(Atomic *atomic);
Texture *drawTexture(Material *m);
RGBA drawColor(Material *m);
SurfaceProperties drawSurfaceProps(Material *m);
uint32 drawFlags(Geometry *geo);

// a part of the frame's draws that another thread builds while the main one goes on after it. the main thread puts it
// where its draws belong, with the render states set there. it's in the camera's rendering then: no camera update or
// render target in it, only what render cbs do and im2d and im3d. its textures are given to preparePartRaster and its
// geometry is instanced before, and nothing of it is destroyed or changed until endPart
struct DrawPart;
// nil when there can't be one, the draws are done at once then. each has to be built, showing the frame waits for it
DrawPart *openPart(void);
// where its draws belong, it may be begun or done already
void putPart(DrawPart *part);
void preparePartRaster(Raster *raster);
// whether a part may draw it, instance its atomic before if not
bool32 isInstanced(Geometry *geometry);
// around its draws on the thread that builds it, SetRenderState and the rest are the part's own there
void beginPart(DrawPart *part);
void endPart(DrawPart *part);
// whose lights light the part, the current one's without it. set before it's begun
void setPartWorld(DrawPart *part, World *world);
bool32 inPart(void);
// the part's on the thread that builds one, the engine's current else
Camera *currentCamera(void);
// cam is the current one, or what's drawn is of a list that it was updated in
bool32 isCurrentCamera(const Camera *cam);
World *currentWorld(void);

// Set before device creation. The surface must support the requested format.
void preferRgba8Swapchain(bool32 enabled);
// the folder of the pipeline cache files, utf-8. Set before device creation, the working folder without it
void setCacheDir(const char *path);
const char *getSwapchainFormatName(void);
// what's drawn between beginScene and endScene is this part of the screen's width and height, endScene stretches it over
// the screen. the cameras keep the screen's size. what's drawn to the screen after it, or in a frame without it, has an
// empty depth buffer of its own. 1 draws to the screen at once
void setSceneScale(float32 scale);
void beginScene(void);
void endScene(Camera *cam);
// for the rasters that follow the world's size
void scaleToScene(int32 *w, int32 *h);

// a tracy zone over its scope, on the cpu and in the frame's commands, for the game's passes. nothing without
// TRACY_ENABLE
struct ProfileZone
{
#ifdef TRACY_ENABLE
	void *cpu;
	void *gpu;
	ProfileZone(const char *name);
	~ProfileZone(void);
#else
	ProfileZone(const char *name) {}
#endif
};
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

// a copy of what the current camera drew, for reflections in the next frame: its colour, in the camera's format
// where it can be. sceneCopyLevels' are its depth along the camera's view (gl's clip w), 10000 where there's nothing,
// as a hierarchy: each texel of each mip level the nearest and farthest depth (red, green) of the viewport's pixels
// under it, floats for texelFetch. camera textures of half the camera's viewport, top row first, that stay librw's
// until the engine closes. once a frame, after the scene and before the 2d. nil if it can't, it works without ray
// queries
bool32 sceneCopySupported(void);
Raster *sceneCopy(void);
// the last sceneCopy's levels, nil before the first
Raster *sceneCopyLevels(void);

// intel's CMAA2: smooths the edges of what the current camera drew on the screen, instead of multisampling, it does
// nothing with that. once a frame, after the scene and before the 2d, text would lose its shape a little
enum CmaaQuality
{
	CMAA_LOW,
	CMAA_MEDIUM,
	CMAA_HIGH,
	NUM_CMAA_QUALITIES
};
bool32 cmaaSupported(void);	// once the device is open
void cmaa(int32 quality);

// temporal antialiasing: from taaBegin to taa the cameras on the screen see a part of a pixel to the side, another one
// each frame, and taa mixes the picture into the frames before it. smooths what's thinner than a pixel too, which
// flickers otherwise. not with multisampling. once a frame each, taaBegin before the scene, taa after it with its camera
// current and before the 2d. the better, the more frames there are in the picture
enum TaaQuality
{
	TAA_LOW,
	TAA_MEDIUM,
	TAA_HIGH,
	NUM_TAA_QUALITIES
};
bool32 taaSupported(void);	// once the device is open
void taaBegin(int32 quality);
void taa(void);
// before a frame's lists are filled: with it on what moves by itself takes where it was the last frame
void trackMotion(bool32 on);
// each pixel's depth along the camera's view (no colour), 10000 where there's nothing, in its only channel, red, of the
// current camera as it is now, for soft particles: made by the frame's first call, after the opaque scene, the later
// ones of the frame return it. with half one of 2x2 pixels. nil if it can't
Raster *sceneDistance(bool32 half = 0);

// the camera's depth for occlusion culling: each texel the farthest view depth (gl's clip w) of the
// pixels under it, 10000 for the sky, each level above the farthest of the 2x2 under it, down to 1x1.
// a level is ((OCCLUSION_W-1)>>l)+1 wide, as high from OCCLUSION_H, they're one after the other
enum { OCCLUSION_W = 256, OCCLUSION_H = 144, OCCLUSION_LEVELS = 9 };
struct OcclusionDepth
{
	float32 viewProj[16];	// relative to camPos to gl's clip space, column major: clip[r] is the sum of [c*4+r]*v[c]
	V3d camPos;
	float32 pixelToNdc[4];	// ndc = pixel*[0,1] + [2,3]
	int32 rect[4];	// the viewport in pixels
	uint32 tag;
};
// the batched draws (batchBegin in rwvkpipe.h)
bool32 batchSupported(void);
// without descriptor indexing or buffer addresses their shaders are others: tex0 and tex1 are bound, the lights are the
// object's uniforms and the records the vertex attributes 8 to 15
bool32 batchBindsTextures(void);
// the gpu culled draws (sceneInit in rwvkpipe.h), with the batched draws, descriptor indexing and draw indirect count
bool32 sceneSupported(void);
// once a frame after the opaque scene, ends the camera's pass
void occlusionCapture(uint32 tag);
// the last one captured, for the gpu's work queued after it (a sceneDispatch of the next frame): address is its levels'
// floats. nil before the first or without buffer addresses
const OcclusionDepth *occlusionDepth(uint64 *address);

// the current camera's depth set aside and put back, so that what's drawn in between
// can write depth that what's drawn after doesn't see
bool32 saveDepth(void);
void restoreDepth(void);

void *destroyNativeData(void *object, int32, int32);

void allocateDXT(Raster *raster, int32 dxt, int32 numLevels, bool32 hasAlpha);
// etc1 or etc2 rgb8, etc2 rgba8 with alpha. only where vkCaps.etcSupported
void allocateETC(Raster *raster, int32 numLevels, bool32 hasAlpha);
// 16 bit pixels kept as they are, of the raster's format: C4444 (b4g4r4a4, a in the low bits), C1555 or C565
void allocate16(Raster *raster, int32 numLevels, bool32 hasAlpha);
bool32 rasterHasAlpha(Raster *raster);
// shades 2x2 pixels at once, for what's smooth over the screen. ignored where the device can't
void setCoarseShading(bool32 coarse);
// drawn at the far plane, only where nothing's been drawn: the sky after the world
void setFarDepth(bool32 on);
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
extern thread_local RGBA im3dMaterialColor;
extern thread_local SurfaceProperties im3dSurfaceProps;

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
