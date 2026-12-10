namespace rw {
namespace vk {

// palette size, same as gl3
enum { MAXBONES = 64 };

void initSkin(void);
ObjPipeline *makeSkinPipeline(void);
void skinInstanceCB(Geometry *geo, InstanceDataHeader *header, bool32 reinstance);
void skinRenderCB(Atomic *atomic, InstanceDataHeader *header);
void uploadSkinMatrices(Atomic *atomic);
// the palette uploadSkinMatrices uploads, MAXBONES matrices of room.
// returns how many were written, the vertices index no further
int32 computeSkinMatrices(Atomic *atomic, Matrix *m);

}
}
