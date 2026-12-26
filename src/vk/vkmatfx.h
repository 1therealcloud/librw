namespace rw {
namespace vk {

void initMatFX(void);
ObjPipeline *makeMatFXPipeline(void);
void matfxRenderCB(const DrawItem *item, InstanceDataHeader *header);
// skinned geometry: matfxRenderCB with the skin shaders and bone matrices,
// the skin pipeline can use it as render cb for atomics with matfx materials
void matfxSkinRenderCB(const DrawItem *item, InstanceDataHeader *header);
void uploadEnvMatrix(Frame *frame);

}
}
