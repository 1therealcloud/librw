namespace rw {
namespace vk {

#ifdef RW_VULKAN

// the app facing part of the pipeline is in rwvkpipe.h

// device local, a range of a shared buffer or a buffer of its own
struct VkBuf
{
	VkBuffer      buffer;
	VmaAllocation alloc;	// own buffer
	VmaVirtualAllocation range;	// shared buffer
	int32         chunk;	// shared buffer index, -1 for an own buffer
	uint32        offset;	// in bytes, a multiple of the element size
	uint32        size;
};

struct RtBlas;

// every InstanceDataHeader of the backend is one of these
struct InstanceDataHeaderVk : InstanceDataHeader
{
	VkBuf       ibo;
	VkBuf       vbo;
	VertexLayout layout;	// built from attribDesc by buildVertexLayout
	// ray tracing, see vkrt.h
	RtBlas     *blas;	// nil until an atomic is added to a frame
	uint32      rtSerial;	// new for every vertex buffer
	uint32      rtId;	// new for every header, reinstancing keeps it
	// the curved triangles' patches (getPatches), made on their first draw
	VkBuf       pnIbo;
	uint32     *pnOffsets;	// numMeshes+1, a mesh's patches in indices into pnIbo
	int32       pnState;	// 0 not made yet, 1 made, -1 none
	// the batched draws' meshes (vkstate.cpp), nil until it's batched
	struct BatchCache *batch;
	uint32      shapeSerial;	// rtSerial when anything but the colours last changed
	struct MergeStatics *merged;	// its meshes in a merged page (vkstate.cpp), nil until they are
};

// a pn triangle's control points: the triangle, then for each edge i to i+1 the vertices of
// the triangle across it at the same two positions, or its own at i+1 and i where there's none,
// then for each edge the third vertex of the triangle across it, or its own
enum { TESS_PATCH_SIZE = 12 };

inline InstanceDataHeaderVk *getVkHeader(InstanceDataHeader *header) { return (InstanceDataHeaderVk*)header; }

// the atomic as an item, with its lights and bones when there's room for them. meshes are the header's many
void takeAtomic(DrawItem *item, ObjPipeline *pipe, Atomic *atomic, InstanceDataHeader *header, DrawMesh *meshes,
	LightSet *lights, Matrix *bones);
void listAtomic(ObjPipeline *pipe, Atomic *atomic, InstanceDataHeader *header);
// im3d in a list, the arguments are im3d's
void listIm3DTransform(void *vertices, int32 numVertices, Matrix *world, uint32 flags);
void listIm3DRender(PrimitiveType primType, void *indices, int32 numIndices);
void listIm2DRender(PrimitiveType primType, void *vertices, int32 numVertices, void *indices, int32 numIndices);
// a batchDefaults pass', false it's drawn as usual
bool32 batchDefault(const DrawItem *item, InstanceDataHeader *header);
// until no other thread draws
void waitDrawn(void);
// what a raster or a geometry does to the gpu, now or with the next list of a frame
void gpuWork(void (*fn)(const void*), const void *data, uint32 size, bool32 deletes);
template<typename F> inline void
gpuUpload(const F &f)
{
	static_assert(__is_trivially_copyable(F), "it's copied as bytes");
	gpuWork([](const void *data) { (*(const F*)data)(); }, &f, sizeof(F), 0);
}
template<typename F> inline void
gpuDelete(const F &f)
{
	static_assert(__is_trivially_copyable(F), "it's copied as bytes");
	gpuWork([](const void *data) { (*(const F*)data)(); }, &f, sizeof(F), 1);
}
void listTexture1(Texture *tex);
void listBeginUpdate(Camera *cam);
void listEndUpdate(void);
void listClearCamera(Camera *cam, RGBA *col, uint32 mode);
void listRenderFast(Raster *raster, int32 x, int32 y);
void destroyListCameras(void);

// the atomic drawSwaps.materialCB is asked about, nil after it (vkrender.cpp)
void setSwapAtomic(Atomic *atomic);

// buffers
void buildVertexLayout(InstanceDataHeader *header);
// stride is the size of an element, the start is aligned to it
void createBuffer(VkBuf *buf, uint32 size, uint32 stride, VkBufferUsageFlags usage);
void destroyBufferArena(void);
void uploadBuffer(VkBuf *buf, void *data, uint32 size);
void deleteBuffer(VkBuf *buf);	// deferred until the frame retires
// with ray queries, buffers are acceleration structure build inputs
VkDeviceAddress getBufferAddress(VkBuf *buf);
// makes the header's patches if they aren't yet, false if it has none
bool32 getPatches(InstanceDataHeader *header);

#endif

void *destroyNativeData(void *object, int32, int32);

}
}
