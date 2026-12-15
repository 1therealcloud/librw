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
	// with tessellation control and evaluation stages, for drawInstTess. nil without tessellationSupported
	static Shader *createTess(const uint32 *vsCode, uint32 vsSize, const uint32 *tcsCode, uint32 tcsSize,
		const uint32 *tesCode, uint32 tesSize, const uint32 *fsCode, uint32 fsSize);
	void use(void);
	// ids aren't reused, pipelines made with it stay until the engine closes
	void destroy(void);
};

// used instead of the im2d shader, nil for none
extern Shader *im2dOverrideShader;
// used instead of the im3d shader for unlit im3d geometry, nil for none
extern Shader *im3dOverrideShader;

// render states and uniforms
bool32 getAlphaTest(void);
void setAlphaBlend(bool32 enable);
bool32 getAlphaBlend(void);
void setWorldMatrix(Matrix *mat);
int32 setLights(WorldLights *lightData);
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

// re-uploads header->vertexBuffer (fresh buffer, old one deferred), moved if the positions changed
void uploadVertexBuffer(InstanceDataHeader *header, bool32 moved);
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
bool32 setupTessellation(Atomic *atomic, InstanceDataHeader *header);
void drawInstTess(InstanceDataHeader *header, InstanceData *inst);
// the batched draws (batchSupported in rwvk.h): a pass's opaque meshes as records, drawn by shader, a pipe_batch
// shader, at batchFlush or batchEnd. the state it draws them with is the pass's when batchFlush is called but the
// cull mode, which is each mesh's, and blending, which is off. false if it can't, they're drawn as usual then
bool32 batchBegin(Shader *shader);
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
};
typedef int32 (*BatchMeshCB)(Atomic *atomic, InstanceDataHeader *header, InstanceData *inst, BatchMesh *mesh);
// an atomic's meshes with its world matrix and the lights of the last lightingCB. the header keeps what cb chose and
// librw made of it until its buffers, the textures' slots, gen (the app's) or a material's texture, colour or
// surface properties change. false if it isn't batched, skipped whether meshes were left out
bool32 batchAtomic(Atomic *atomic, InstanceDataHeader *header, BatchMeshCB cb, uint32 gen, bool32 *skipped);
void batchFlush(void);
void batchEnd(void);

int32 lightingCB(Atomic *atomic);
int32 lightingCB(void);

void freeInstanceData(Geometry *geometry);

class ObjPipeline : public rw::ObjPipeline
{
public:
	void init(void);
	static ObjPipeline *create(void);

	void (*instanceCB)(Geometry *geo, InstanceDataHeader *header, bool32 reinstance);
	void (*uninstanceCB)(Geometry *geo, InstanceDataHeader *header);
	void (*renderCB)(Atomic *atomic, InstanceDataHeader *header);
};

void defaultInstanceCB(Geometry *geo, InstanceDataHeader *header, bool32 reinstance);
void defaultUninstanceCB(Geometry *geo, InstanceDataHeader *header);
void defaultRenderCB(Atomic *atomic, InstanceDataHeader *header);
ObjPipeline *makeDefaultPipeline(void);

#endif

}
}
