#include <atomic>

namespace rw {
namespace vk {

struct LightSet;

// im2d draws this frame, a tracy plot
extern std::atomic<int32> im2dDrawCount;

void openIm2D(void);
void closeIm2D(void);
void im2DRenderLine(void *vertices, int32 numVertices, int32 vert1, int32 vert2);
void im2DRenderTriangle(void *vertices, int32 numVertices, int32 vert1, int32 vert2, int32 vert3);
void im2DRenderPrimitive(PrimitiveType primType, void *vertices, int32 numVertices);
void im2DRenderIndexedPrimitive(PrimitiveType primType, void *vertices, int32 numVertices, void *indices, int32 numIndices);

void openIm3D(void);
void closeIm3D(void);
void im3DTransform(void *vertices, int32 numVertices, Matrix *world, uint32 flags);
// lit by lights, by the last lightingCB's when nil
void im3DTransformLit(void *vertices, int32 numVertices, const Matrix *world, uint32 flags, const LightSet *lights,
	RGBA color, SurfaceProperties surfaceProps);
void im3DRenderPrimitive(PrimitiveType primType);
void im3DRenderIndexedPrimitive(PrimitiveType primType, void *indices, int32 numIndices);
void im3DEnd(void);

}
}
