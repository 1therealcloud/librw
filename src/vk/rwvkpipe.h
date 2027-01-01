// the pipeline api of the vulkan backend for applications that draw with
// their own shaders and uniforms, like rwgl3.h and rwgl3shader.h for gl3.
// include after rw.h, needs no vulkan headers: formats and topologies are
// the values of VkFormat and VkPrimitiveTopology.
// vkshader.h explains how the shaders are made

namespace rw {
namespace vk {

#ifdef RW_VULKAN

// mirrors the gl3 Shader objects
enum ShaderId {
	SHADER_IM2D,
	SHADER_IM3D,
	SHADER_DEFAULT,
	SHADER_DEFAULT_NOAT,
	SHADER_DEFAULT_FULLLIGHT,
	SHADER_DEFAULT_FULLLIGHT_NOAT,
	SHADER_SKIN,
	SHADER_SKIN_NOAT,
	SHADER_SKIN_FULLLIGHT,
	SHADER_SKIN_FULLLIGHT_NOAT,
	SHADER_ENV,
	SHADER_ENV_NOAT,
	SHADER_ENV_FULLLIGHT,
	SHADER_ENV_FULLLIGHT_NOAT,
	SHADER_UV,
	SHADER_UV_NOAT,
	SHADER_UV_FULLLIGHT,
	SHADER_UV_FULLLIGHT_NOAT,
	// skinned matfx, not in gl3
	SHADER_SKIN_ENV,
	SHADER_SKIN_ENV_NOAT,
	SHADER_SKIN_ENV_FULLLIGHT,
	SHADER_SKIN_ENV_FULLLIGHT_NOAT,
	SHADER_SKIN_UV,
	SHADER_SKIN_UV_NOAT,
	SHADER_SKIN_UV_FULLLIGHT,
	SHADER_SKIN_UV_FULLLIGHT_NOAT,
	// skin as curved triangles, drawn by drawInstTess, valid with tessellationSupported only
	SHADER_SKIN_TESS,
	SHADER_SKIN_TESS_NOAT,
	SHADER_SKIN_TESS_FULLLIGHT,
	SHADER_SKIN_TESS_FULLLIGHT_NOAT,
	NUM_SHADERS
};

// application uniforms, see registerUniform
enum {
	USER_UNIFORM_SIZE = 512
};

enum UniformType
{
	UNIFORM_NA,	// not used by vulkan, for gl3 compatibility
	UNIFORM_VEC4,
	UNIFORM_IVEC4,
	UNIFORM_MAT4
};

// ids are passed to setUniform, the same name returns the same id
// -1 when the User block is full
int32 registerUniform(const char *name, UniformType type = UNIFORM_VEC4, int32 num = 1);
int32 findUniform(const char *name);
void setUniform(int32 id, const void *data);

// spir-v pair of the application, sizes in bytes
struct Shader
{
	int32 id;	// >= NUM_SHADERS, for setCurrentShader and bindPipeline

	static Shader *create(const uint32 *vsCode, uint32 vsSize, const uint32 *fsCode, uint32 fsSize);
	// for batchBegin's merged meshes: its set 1 is their textures, sampler2D[8] at binding 0
	static Shader *createMerged(const uint32 *vsCode, uint32 vsSize, const uint32 *fsCode, uint32 fsSize);
	// with tessellation control and evaluation stages, for drawInstTess. nil without tessellationSupported
	static Shader *createTess(const uint32 *vsCode, uint32 vsSize, const uint32 *tcsCode, uint32 tcsSize,
		const uint32 *tesCode, uint32 tesSize, const uint32 *fsCode, uint32 fsSize);
	void use(void);
	// ids aren't reused, pipelines made with it stay until the engine closes
	void destroy(void);
};

// used instead of the im2d shader, nil for none. the thread's, as the other one
extern thread_local Shader *im2dOverrideShader;
// used instead of the im3d shader for unlit im3d geometry, nil for none
extern thread_local Shader *im3dOverrideShader;

// render states and uniforms
bool32 getAlphaTest(void);
void setAlphaBlend(bool32 enable);
bool32 getAlphaBlend(void);
void setWorldMatrix(const Matrix *mat);
int32 setLights(WorldLights *lightData);
// what lights a draw, as the shaders have it
struct LightSet
{
	RGBAf ambient;
	V4d params[8];
	V4d position[8];
	V4d direction[8];
	RGBAf color[8];
	int32 num;	// how many are set, the list's end too
	int32 bits;	// VSLIGHT_*
};
int32 setLights(const LightSet *lights);
void setProjectionMatrix(float32 *mat);
void setViewMatrix(float32 *mat);
void setMaterial(const RGBA &color, const SurfaceProperties &surfaceprops, float extraSurfProp = 0.0f);
void setTexture(int32 stage, Texture *tex);

enum AttribIndices
{
	ATTRIB_POS = 0,
	ATTRIB_NORMAL,
	ATTRIB_COLOR,
	ATTRIB_WEIGHTS,
	ATTRIB_INDICES,
	ATTRIB_TEXCOORDS0,
	ATTRIB_TEXCOORDS1,
	ATTRIB_TEXCOORDS2,
	ATTRIB_TEXCOORDS3,
	ATTRIB_TEXCOORDS4,
	ATTRIB_TEXCOORDS5,
	ATTRIB_TEXCOORDS6,
	ATTRIB_TEXCOORDS7,
};

// one interleaved binding (0), so an attrib is location/format/offset
struct AttribDesc
{
	uint32 index;		// shader location
	uint32 format;		// VkFormat
	uint32 stride;
	uint32 offset;
};

struct InstanceData
{
	uint32    numIndex;
	uint32    minVert;	// not used for rendering
	int32     numVertices;	//
	Material *material;
	bool32    vertexAlpha;
	uint32    program;
	uint32    offset;	// in bytes into the index buffer
};

// the device buffers and vertex layout follow in the backend's InstanceDataHeaderVk
struct InstanceDataHeader : rw::InstanceDataHeader
{
	uint32      serialNumber;
	uint32      numMeshes;
	uint16     *indexBuffer;
	uint32      primType;	// VkPrimitiveTopology
	uint8      *vertexBuffer;
	int32       numAttribs;
	AttribDesc *attribDesc;
	uint32      totalNumIndex;
	uint32      totalNumVertex;

	InstanceData *inst;
};

inline void setMaterial(uint32 flags, const RGBA &color, const SurfaceProperties &surfaceprops, float extraSurfProp = 0.0f)
{
	static RGBA white = { 255, 255, 255, 255 };
	if(flags & Geometry::MODULATE)
		setMaterial(color, surfaceprops, extraSurfProp);
	else
		setMaterial(white, surfaceprops, extraSurfProp);
}

class ObjPipeline;
// what a mesh is drawn with, its material's or drawSwaps' in place of it
struct DrawMesh
{
	Texture *texture;
	RGBA color;
	SurfaceProperties surfaceProps;
};
enum { DRAW_APP_DATA = 12 };
// an atomic as it's drawn, all that render cbs read of it: the atomic, its frame, clump and lights can change after.
// the geometry and its textures have to stay until it's drawn
struct DrawItem
{
	Geometry *geometry;
	struct InstanceDataHeader *header;	// its as the item was made, the geometry may have another by the draw
	ObjPipeline *pipeline;
	Matrix world;
	Sphere sphere;	// its bounds in the world
	const LightSet *lights;
	const DrawMesh *meshes;	// one for each of the instance data's
	const Matrix *bones;	// a skin's palette, nil for none
	int32 numBones;
	uint32 flags;	// the geometry's, with MODULATE where drawSwaps adds it
	bool32 matfx;	// has effects
	// the app's, its pipeline's takeCB fills them. 0 else
	uint32 appFlags;
	float32 appData[DRAW_APP_DATA];
	int32 state;	// a list's own
	struct ImDraw *im;	// a list's own, im3d's then and there's no geometry
	const struct DrawMotion *last;	// a list's own, where it was the last frame, nil if it didn't move
};
inline const DrawMesh *drawMesh(const DrawItem *item, const InstanceDataHeader *header, const InstanceData *inst)
{
	return &item->meshes[inst - header->inst];
}

// what a thread draws between beginList and endList (atomics, im2d and im3d) is put in the list instead, with the render
// states and lights it has then, and is drawn by drawList any number of times, by any thread, until the list is opened
// again. render targets, camera updates and the rest that isn't a draw go in it by listCall. a list can be filled while
// another is being filled, and drawn into it
struct DrawList;
DrawList *createDrawList(void);
void destroyDrawList(DrawList *list);
// empties it. the main thread's, the list's render states start as they are here. its lights are world's, the current
// one's without it
void openList(DrawList *list, World *world = nil, Camera *camera = nil);
// around what's put in it, on one thread at a time. on another than the main one what isn't instanced is left out
void beginList(DrawList *list);
void endList(DrawList *list);
bool32 inList(void);
int32 listLength(DrawList *list);
// draws from first up to last, the render states are left as they were
void drawList(DrawList *list, int32 first, int32 last);
// in a list drawList calls it there with a copy of the data, else it's called at once. what it leaves of the render
// states isn't seen by what's drawn after it
void listCall(void (*call)(const void *data), const void *data, uint32 size);
// the same of a lambda with values
template<typename F> inline void
later(const F &f)
{
	static_assert(__is_trivially_copyable(F), "a list copies it as bytes");
	listCall([](const void *data) { (*(const F*)data)(); }, &f, sizeof(F));
}
// a list with all of a frame, one is filled at a time. with queueGpuWork what else touches the gpu, the uploads and the
// deletions of rasters and geometry, waits to be done with it: by the thread that draws, before its draws. what's deleted
// lives until the lists that may have it are drawn, and goes in deleteDrawn on the thread that calls it, the game's
struct FrameList;
FrameList *createFrameList(void);
void destroyFrameList(FrameList *list);
void beginFrameList(FrameList *list);
void endFrameList(FrameList *list);
void drawFrameList(FrameList *list);
void queueGpuWork(bool32 on);
void deleteDrawn(void);
// all that waits is done now, by this thread, after what's drawn meanwhile
void flushGpuWork(void);
// this thread draws the lists, its own work on the gpu waits for nobody
void setDrawThread(bool32 on);
// called by a thread that has to touch the gpu itself, returns when nothing is drawn by another
void setDrawWait(void (*wait)(void));
// the states of the thread that draws are another's meanwhile, this one sets states that go nowhere
void lendStates(bool32 on);
// nil for im2d's and im3d's
const DrawItem *listItem(const DrawList *list, int32 i);

// re-uploads header->vertexBuffer (fresh buffer, old one deferred), moved if the positions changed
void uploadVertexBuffer(InstanceDataHeader *header, bool32 moved, bool32 onlyColors = 0);
void setupVertexInput(InstanceDataHeader *header);
// im2d and im3d bind their own buffers, the next header binds its own again
void resetVertexInput(void);
void teardownVertexInput(InstanceDataHeader *header);
// the shader drawInst binds, render cbs that pick their own set it
void setCurrentShader(int shader);
void drawInst_simple(InstanceDataHeader *header, InstanceData *inst);
void drawInst(InstanceDataHeader *header, InstanceData *inst);
// curved triangles (shaders/pntess.glsl): true if the atomic is tessellated, near setTessellation's camera,
// its patches are made and its u_tessParams set. a shader of createTess then draws it with drawInstTess
bool32 setupTessellation(const DrawItem *item, InstanceDataHeader *header);
void drawInstTess(InstanceDataHeader *header, InstanceData *inst);
// the batched draws (batchSupported in rwvk.h): a pass's opaque meshes as records, drawn by shader, a pipe_batch
// shader, at batchFlush or batchEnd. the state it draws them with is the pass's when batchFlush is called but the
// cull mode, which is each mesh's, and blending, which is off. false if it can't, they're drawn as usual then
// without bindless batchAtomic's meshes and the ones of a batchGroup are drawn by merged, the blended ones by
// mergedBlended, pipe_batch's MERGED variants
bool32 batchBegin(Shader *shader, Shader *merged = nil, Shader *mergedBlended = nil);
// the default pipeline's opaque atomics until the pass' end are batched too
void batchDefaults(void);
// the app's choice for a mesh: drawn as it sets mesh, left out, or the atomic isn't batched
enum { BATCH_MESH_DRAW, BATCH_MESH_SKIP, BATCH_MESH_NONE };
struct BatchMesh
{
	RGBA color;
	Texture *texture;
	// added over it: the env map at the camera space normal (the shader's u_pipeCamNormal) times envFactor's rgb,
	// or the lit colour if envFactor[3] is 1
	Texture *envTexture;
	float32 envFactor[4];
	uint32 flags;	// the app's, 8 bits, the shader's slots.x>>24
	// batchMesh's alone, for the app's shader: in the world matrix's last row and the free surface properties
	float32 envXform[4];
	float32 specular, specularPower;
	// batchMesh's alone: the shader doesn't sample it, any texture may be bound
	bool32 noTexture, noEnvTexture;
	bool32 noMerge;	// the merged shader can't draw it
};
typedef int32 (*BatchMeshCB)(const DrawItem *item, InstanceDataHeader *header, InstanceData *inst, BatchMesh *mesh);
// an atomic's meshes with its world matrix and the lights of the last lightingCB. the header keeps what cb chose and
// librw made of it until its buffers, the textures' slots, gen (the app's) or a material's texture, colour or
// surface properties change. false if it isn't batched, skipped whether meshes were left out
bool32 batchAtomic(const DrawItem *item, InstanceDataHeader *header, BatchMeshCB cb, uint32 gen, bool32 *skipped);
// one mesh, with the lights of the last lightingCB and the material's surface properties: drawn at batchFlush, or, for a
// blended one, only its record is made, to be drawn in its order by batchDrawRecords with the state then. false if it
// can't. the instance header has to stay until then
struct BatchRecord
{
	InstanceDataHeader *header;
	InstanceData *inst;
	uint32 index;
	// without bindless. the lights are the context's it was made in, the draws may be another's
	Texture *texture, *envTexture;
	struct BatchPass *pass;
	int32 lights;
	int32 merged;	// the pass' merged one, -1 none
};
bool32 batchMesh(const DrawItem *item, InstanceDataHeader *header, InstanceData *inst, const BatchMesh *mesh, BatchRecord *record = nil);
// without bindless: the meshes until the next one or the pass' end are a model's parts, as many as
// their textures allow are one draw. key is the model's, what was drawn with it stays in a vertex buffer. nothing else
void batchGroup(uint32 key);	// the high bit is librw's
// how many of the n were drawn, stride bytes apart: the first ones that need the same textures and buffers
int32 batchDrawRecords(Shader *shader, const BatchRecord *records, int32 stride, int32 n);
void batchFlush(void);
void batchEnd(void);
// the current lights (lightingCB(void)) as a light set of this frame's batched and scene draws, none (black) if not
// lit. its index for a record's, -1 if the frame's sets are used up. after the frame began (sceneBeginFrame)
int32 batchLightSet(bool32 lit);

// gpu culled draws (sceneSupported in rwvk.h): atomics' headers' batched meshes as models, their instances in device
// tables. a frame's candidates are culled by the app's compute shader (sceneInit), which writes the visible meshes'
// records (the batch shader's) and indirect draws, drawn by group with the batch shader. the tables change by copies
// at the dispatch, in the queue's order, so the frames in flight keep what they read
enum {
	SCENE_INSTANCES = 32768,
	SCENE_MODELS = 16384,
	SCENE_MESHES = 65536,
	SCENE_DRAWS = 131072,	// a frame's records and draws, the candidates' meshes past it aren't drawn
	SCENE_CANDIDATES = 32768,	// a dispatch's
	SCENE_TESTS = 8192,	// a dispatch's spheres, their feedback slots after the instances'
	SCENE_BUCKETS = 256,	// vertex inputs, a model of another one isn't made
	// an instance's flags: its group's draws are sceneDraw's, the rest are the app's
	SCENE_CULL_NONE = 1,
	SCENE_GROUP_SHIFT = 1,
	SCENE_GROUPS = 4,
	SCENE_VARIANTS = 8,	// a bucket's: the group <<1 | cull none
	SCENE_MODEL_LIT = 1	// SceneModel's flags: geometry with normals and lights
};
// keep in sync with the app's cull shader
struct SceneInstance
{
	float32 rows[12];	// the world matrix's x, y and z rows: right, up, at and pos's
	uint32 model;	// sceneModel's index
	uint32 flags;	// SCENE_CULL_NONE | group<<SCENE_GROUP_SHIFT, the app's from bit 3
	uint32 lights;	// the app's
	uint32 app;	// the app's
	float32 appData[16];	// the app's
};
struct SceneModel
{
	uint32 firstMesh, numMeshes;
	uint32 bucket;	// its draws' are bucket*SCENE_VARIANTS + the instance's variant
	uint32 flags;	// SCENE_MODEL_*
};
// a mesh's draw and record parts, as batchAtomic's
struct SceneMesh
{
	uint32 numIndex, firstIndex;
	int32 vertexOffset;
	uint32 flags;	// the BatchMesh's <<24
	float32 matColor[4];
	float32 surfProps[4];
	uint32 texture, samplers, envTexture, pad;
	float32 envFactor[4];
};
// a sphere or a box that's only tested, nothing's drawn for it
struct SceneTest
{
	float32 sphere[4];	// the centre and radius, what's added to the box's sides
	float32 axes[3][4];	// the box's, unit ones, with half its size along them
	uint32 slot;	// below SCENE_TESTS, the app's: its feedback is SCENE_INSTANCES + it
	uint32 box;
	uint32 pad[2];
};
// the cull shader's push constants, device addresses
struct ScenePush
{
	uint64 candidates;	// two uint32 each: the instance, the app's lights
	uint64 instances, models, meshes;
	uint64 records;	// the batch shader's, the draw's first instance is its record
	uint64 cmds;	// VkDrawIndexedIndirectCommand
	uint64 counts;	// uint32 a bucket: its draws, zero at the start
	uint64 bases;	// two uint32 a bucket: its first command and record, how many it has room for
	uint64 params;	// sceneDispatch's
	uint64 feedback;	// the app's, a uint32 an instance the host reads (sceneFeedback)
	uint32 numCandidates;
	uint32 frame;	// the dispatch's number, from 1
	uint64 tests;	// SceneTest
	uint32 numTests;
	uint32 pad;
};
struct BatchCache;
// once, the app's cull shader: local size 64, a candidate or a test a thread, the tests after the
// candidates. false if it can't
bool32 sceneInit(const uint32 *code, uint32 size);
// the header's meshes as a model, its handle, -1 if they can't be: as batchAtomic's, but all meshes drawn. once a
// frame for each the frame's candidates have, before the dispatch, the dispatch leaves out what wasn't checked
int32 sceneModel(Atomic *atomic, InstanceDataHeader *header, BatchMeshCB cb, uint32 gen);
// a model of the header's meshes with other materials, the atomic has them now. cache is the app's, nil at first, for
// the same header until sceneFreeCache
int32 sceneModel(Atomic *atomic, InstanceDataHeader *header, BatchMeshCB cb, uint32 gen, BatchCache **cache);
void sceneFreeCache(BatchCache **cache);
// a handle sceneModel gave before, checked for this dispatch without its atomic: what changed in the atomic's
// materials since isn't seen until sceneModel checks it again. -1 if the model's gone
int32 sceneKeepModel(int32 model);
// an instance's slot, -1 if they're used up. a freed one isn't drawn from the next dispatch
int32 sceneNewInstance(void);
void sceneFreeInstance(int32 instance);
// what it draws from the next dispatch: the model's handle, the world matrix, the rest as SceneInstance's
void sceneSetInstance(int32 instance, int32 model, const Matrix *world, uint32 flags, uint32 lights, uint32 app,
	const float32 *appData);
// the frame's commands begin, false if there's no frame. before batchLightSet
bool32 sceneBeginFrame(void);
// the frame's candidates, n pairs of an instance and the app's lights, culled with the app's params. after
// sceneBeginFrame, outside the camera's update. false if nothing's drawn this frame. number is the dispatch's as in
// sceneFeedback, 0 if there's none and the tests weren't made
bool32 sceneDispatch(const uint32 *candidates, int32 n, const void *params, uint32 size,
	const SceneTest *tests = nil, int32 numTests = 0, uint32 *number = nil);
// the group's draws in the pass's state, as batchFlush's. any number of times a frame
void sceneDraw(int32 group, Shader *shader);
// what the app's shader wrote to the feedback table, the instances' then the tests', nil if there's none. done is the
// last dispatch's number the gpu finished, 0 if none yet. later ones' writes may be in it too
const uint32 *sceneFeedback(uint32 *done);

// the item's lights
int32 lightingCB(const DrawItem *item);
int32 lightingCB(void);

void freeInstanceData(Geometry *geometry);

class ObjPipeline : public rw::ObjPipeline
{
public:
	void init(void);
	static ObjPipeline *create(void);

	void (*instanceCB)(Geometry *geo, InstanceDataHeader *header, bool32 reinstance);
	void (*uninstanceCB)(Geometry *geo, InstanceDataHeader *header);
	void (*renderCB)(const DrawItem *item, InstanceDataHeader *header);
	// fills the item's app data from the atomic, the rest of it is there. nil for none
	void (*takeCB)(Atomic *atomic, DrawItem *item);
};

void defaultInstanceCB(Geometry *geo, InstanceDataHeader *header, bool32 reinstance);
void defaultUninstanceCB(Geometry *geo, InstanceDataHeader *header);
void defaultRenderCB(const DrawItem *item, InstanceDataHeader *header);
ObjPipeline *makeDefaultPipeline(void);

#endif

}
}
