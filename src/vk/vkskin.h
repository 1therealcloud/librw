namespace rw {
namespace vk {

// palette size, same as gl3
enum { MAXBONES = 64 };

void initSkin(void);
ObjPipeline *makeSkinPipeline(void);
void skinInstanceCB(Geometry *geo, InstanceDataHeader *header, bool32 reinstance);
void skinRenderCB(const DrawItem *item, InstanceDataHeader *header);
void uploadSkinMatrices(const DrawItem *item);
// the palette of an atomic, MAXBONES matrices of room.
// returns how many were written, the vertices index no further
int32 computeSkinMatrices(Atomic *atomic, Matrix *m);

}
}
