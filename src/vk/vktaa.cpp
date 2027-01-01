#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <assert.h>

#include "../rwbase.h"
#include "../rwerror.h"
#include "../rwplg.h"
#include "../rwrender.h"
#include "../rwengine.h"
#include "../rwpipeline.h"
#include "../rwobjects.h"
#ifdef RW_VULKAN
#include "rwvk.h"
#include "rwvkpipe.h"
#include "vkdevice.h"
#include "vkstream.h"
#include "vkraster.h"
#include "vkstate.h"
#include "vkshader.h"
#include "vkcontext.h"
#include "vktarget.h"
#include "vkscene.h"
#include "vkrt.h"
#include "vkmotion.h"
#include "vktaa.h"
#include "vkprofile.h"
#include <tracy/Tracy.hpp>

#define PLUGIN_ID ID_DRIVER

namespace rw {
namespace vk {

#include "shaders/spv/gamma_vert.spv.inc"
#include "shaders/spv/taa_comp.spv.inc"
#include "shaders/spv/taa_frag.spv.inc"

// a compute pass mixes the picture into the last frame's history, the history is then drawn over the picture

// keep in sync with taa.comp and taa.frag
enum {
	TAA_COLOR,
	TAA_DEPTH,
	TAA_HISTORY,
	TAA_OUT,
	TAA_RESULT,
	TAA_MOTION,
	NUM_TAA_BINDINGS
};
#define TAA_GROUP_SIZE 8

struct TaaPush
{
	float32 reproject[16];
	float32 behind[4];
	float32 frame[4];
	int32 rect[4];
};

#define TAA_FORMAT VK_FORMAT_R16G16B16A16_SFLOAT

// by TaaQuality: how many places in the pixel the frames take turns at, the least of a frame that goes in
static const int32 taaPhases[NUM_TAA_QUALITIES] = { 4, 8, 16 };
static const float32 taaBlends[NUM_TAA_QUALITIES] = { 0.2f, 0.1f, 0.06f };
// a camera that jumped further has no history
static const float32 TAA_MAX_MOVE = 20.0f;

struct TaaTarget
{
	VkExtent2D extent;
	VkImage images[2];	// the last frame's and this one's, they take turns
	VmaAllocation allocs[2];
	VkImageView views[2];
};

static TaaTarget taaTarget;
static VkDescriptorSetLayout taaSetLayout;
static VkDescriptorPool taaPool;
static VkDescriptorSet taaSets[VK_MAX_FRAMES];
static VkPipelineLayout taaLayout, taaDrawLayout;
static VkPipeline taaPipeline, taaDrawPipeline;
static VkFormat taaDrawFormat;
static bool32 taaFailed;

static bool32 taaActive;
static int32 taaQuality;
static uint32 taaPhase;
static float32 taaOffset[2];	// pixels, rows down

// the last frame's
static bool32 histValid;
static int32 histCur;
static uint32 histFrame;	// vkGlobals.frameIndex of it
static Rect histRect;
static double histViewProj[16];	// without the jitter and the camera's position
static V3d histCamPos;

bool32
taaSupported(void)
{
	return vkGlobals.device && !taaFailed && vkGlobals.swapchainSampled;
}

static float32
halton(int32 index, int32 base)
{
	float32 f = 1.0f;
	float32 r = 0.0f;
	while(index > 0){
		f /= base;
		r += f*(index % base);
		index /= base;
	}
	return r;
}

void
taaBegin(int32 quality)
{
	assert(quality >= 0 && quality < NUM_TAA_QUALITIES);
	taaActive = taaSupported() && vkGlobals.numSamples <= 1;
	if(!taaActive)
		return;
	taaQuality = quality;
	int32 i = taaPhase++ % taaPhases[quality] + 1;
	taaOffset[0] = halton(i, 2) - 0.5f;
	taaOffset[1] = halton(i, 3) - 0.5f;
	clearMotions();
}

bool32
taaJitter(const Camera *cam, float32 *proj)
{
	if(!taaActive || cam->projection != Camera::PERSPECTIVE || cam->frameBuffer->parent->type != Raster::CAMERA)
		return 0;
	// the world's pixels, the camera has the screen's
	const VkExtent2D screen = getScreenExtent();
	proj[8] += 2.0f*taaOffset[0]*vkGlobals.extent.width/((float32)cam->frameBuffer->width*screen.width);
	proj[9] -= 2.0f*taaOffset[1]*vkGlobals.extent.height/((float32)cam->frameBuffer->height*screen.height);
	return 1;
}

static void
destroyTaaTarget(TaaTarget *t)
{
	for(int32 i = 0; i < 2; i++){
		if(t->views[i])
			vkDestroyImageView(vkGlobals.device, t->views[i], nil);
		if(t->images[i])
			vmaDestroyImage(vkGlobals.allocator, t->images[i], t->allocs[i]);
	}
	memset(t, 0, sizeof(*t));
}

static void
destroyTaaTargetCB(void *arg)
{
	destroyTaaTarget((TaaTarget*)arg);
	rwFree(arg);
}

static void
destroyTaaPipelineCB(void *arg)
{
	vkDestroyPipeline(vkGlobals.device, (VkPipeline)arg, nil);
}

void
closeTaa(void)
{
	VkDevice dev = vkGlobals.device;
	closeMotion();
	destroyTaaTarget(&taaTarget);
	VkPipeline *pipelines[] = { &taaPipeline, &taaDrawPipeline };
	VkPipelineLayout *layouts[] = { &taaLayout, &taaDrawLayout };
	for(int32 i = 0; i < nelem(pipelines); i++){
		if(*pipelines[i])
			vkDestroyPipeline(dev, *pipelines[i], nil);
		if(*layouts[i])
			vkDestroyPipelineLayout(dev, *layouts[i], nil);
		*pipelines[i] = VK_NULL_HANDLE;
		*layouts[i] = VK_NULL_HANDLE;
	}
	if(taaPool)
		vkDestroyDescriptorPool(dev, taaPool, nil);
	if(taaSetLayout)
		vkDestroyDescriptorSetLayout(dev, taaSetLayout, nil);
	taaPool = VK_NULL_HANDLE;
	taaSetLayout = VK_NULL_HANDLE;
	taaFailed = 0;
	taaActive = 0;
	histValid = 0;
}

static VkDescriptorType
bindingType(int32 i)
{
	return i == TAA_OUT ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
}

static bool32
startTaa(void)
{
	VkDevice dev = vkGlobals.device;
	VkDescriptorSetLayoutBinding binds[NUM_TAA_BINDINGS] = {};
	VkDescriptorPoolSize sizes[NUM_TAA_BINDINGS];
	for(int32 i = 0; i < NUM_TAA_BINDINGS; i++){
		binds[i].binding = i;
		binds[i].descriptorType = bindingType(i);
		binds[i].descriptorCount = 1;
		binds[i].stageFlags = i == TAA_RESULT ? VK_SHADER_STAGE_FRAGMENT_BIT : VK_SHADER_STAGE_COMPUTE_BIT;
		sizes[i].type = binds[i].descriptorType;
		sizes[i].descriptorCount = VK_MAX_FRAMES;
	}
	VkDescriptorSetLayoutCreateInfo sinfo = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
	sinfo.bindingCount = NUM_TAA_BINDINGS;
	sinfo.pBindings = binds;
	if(vkCreateDescriptorSetLayout(dev, &sinfo, nil, &taaSetLayout) != VK_SUCCESS){
		taaSetLayout = VK_NULL_HANDLE;
		return 0;
	}
	VkDescriptorPoolCreateInfo pinfo = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
	pinfo.maxSets = VK_MAX_FRAMES;
	pinfo.poolSizeCount = NUM_TAA_BINDINGS;
	pinfo.pPoolSizes = sizes;
	if(vkCreateDescriptorPool(dev, &pinfo, nil, &taaPool) != VK_SUCCESS){
		taaPool = VK_NULL_HANDLE;
		return 0;
	}
	VkDescriptorSetLayout layouts[VK_MAX_FRAMES];
	for(int32 i = 0; i < VK_MAX_FRAMES; i++)
		layouts[i] = taaSetLayout;
	VkDescriptorSetAllocateInfo ainfo = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
	ainfo.descriptorPool = taaPool;
	ainfo.descriptorSetCount = VK_MAX_FRAMES;
	ainfo.pSetLayouts = layouts;
	if(vkAllocateDescriptorSets(dev, &ainfo, taaSets) != VK_SUCCESS)
		return 0;
	VkPushConstantRange push = { VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(TaaPush) };
	VkPipelineLayoutCreateInfo linfo = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
	linfo.setLayoutCount = 1;
	linfo.pSetLayouts = &taaSetLayout;
	linfo.pushConstantRangeCount = 1;
	linfo.pPushConstantRanges = &push;
	if(vkCreatePipelineLayout(dev, &linfo, nil, &taaDrawLayout) != VK_SUCCESS){
		taaDrawLayout = VK_NULL_HANDLE;
		return 0;
	}
	return createComputePipeline(taa_comp_spv, sizeof(taa_comp_spv), sizeof(TaaPush), taaSetLayout, &taaLayout, &taaPipeline);
}

static bool32
makeTaaDrawPipeline(void)
{
	if(taaDrawPipeline && taaDrawFormat == vkGlobals.colorFormat)
		return 1;
	if(taaDrawPipeline)
		deferDestroy(destroyTaaPipelineCB, (void*)taaDrawPipeline);
	taaDrawPipeline = VK_NULL_HANDLE;
	taaDrawFormat = vkGlobals.colorFormat;

	VkShaderModule vs, fs;
	if(!createModule(gamma_vert_spv, sizeof(gamma_vert_spv), &vs))
		return 0;
	if(!createModule(taa_frag_spv, sizeof(taa_frag_spv), &fs)){
		vkDestroyShaderModule(vkGlobals.device, vs, nil);
		return 0;
	}
	VkPipelineShaderStageCreateInfo stages[2] = {};
	stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
	stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
	stages[0].module = vs;
	stages[0].pName = "main";
	stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
	stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
	stages[1].module = fs;
	stages[1].pName = "main";
	VkPipelineVertexInputStateCreateInfo vi = { VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO };
	VkPipelineInputAssemblyStateCreateInfo ia = { VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO };
	ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
	VkPipelineViewportStateCreateInfo vp = { VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO };
	vp.viewportCount = 1;
	vp.scissorCount = 1;
	VkPipelineRasterizationStateCreateInfo rs = { VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO };
	rs.polygonMode = VK_POLYGON_MODE_FILL;
	rs.cullMode = VK_CULL_MODE_NONE;
	rs.lineWidth = 1.0f;
	VkPipelineMultisampleStateCreateInfo ms = { VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO };
	ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
	VkPipelineColorBlendAttachmentState att = {};
	att.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT;
	VkPipelineColorBlendStateCreateInfo cb = { VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO };
	cb.attachmentCount = 1;
	cb.pAttachments = &att;
	VkDynamicState dyn[2] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
	VkPipelineDynamicStateCreateInfo ds = { VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO };
	ds.dynamicStateCount = 2;
	ds.pDynamicStates = dyn;
	VkPipelineRenderingCreateInfo ri = { VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO };
	ri.colorAttachmentCount = 1;
	ri.pColorAttachmentFormats = &vkGlobals.colorFormat;
	VkGraphicsPipelineCreateInfo gpi = { VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO };
	gpi.pNext = &ri;
	gpi.stageCount = 2;
	gpi.pStages = stages;
	gpi.pVertexInputState = &vi;
	gpi.pInputAssemblyState = &ia;
	gpi.pViewportState = &vp;
	gpi.pRasterizationState = &rs;
	gpi.pMultisampleState = &ms;
	gpi.pColorBlendState = &cb;
	gpi.pDynamicState = &ds;
	gpi.layout = taaDrawLayout;
	VkResult res = vkCreateGraphicsPipelines(vkGlobals.device, VK_NULL_HANDLE, 1, &gpi, nil, &taaDrawPipeline);
	vkDestroyShaderModule(vkGlobals.device, vs, nil);
	vkDestroyShaderModule(vkGlobals.device, fs, nil);
	if(res != VK_SUCCESS)
		taaDrawPipeline = VK_NULL_HANDLE;
	return res == VK_SUCCESS;
}

static bool32
createTaaTarget(TaaTarget *t, VkExtent2D extent)
{
	memset(t, 0, sizeof(*t));
	t->extent = extent;
	for(int32 i = 0; i < 2; i++){
		VkImageCreateInfo ici = { VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
		ici.imageType = VK_IMAGE_TYPE_2D;
		ici.format = TAA_FORMAT;
		ici.extent.width = extent.width;
		ici.extent.height = extent.height;
		ici.extent.depth = 1;
		ici.mipLevels = 1;
		ici.arrayLayers = 1;
		ici.samples = VK_SAMPLE_COUNT_1_BIT;
		ici.tiling = VK_IMAGE_TILING_OPTIMAL;
		ici.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
		VmaAllocationCreateInfo aci = {};
		aci.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
		aci.flags = VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT;
		if(vmaCreateImage(vkGlobals.allocator, &ici, &aci, &t->images[i], &t->allocs[i], nil) != VK_SUCCESS){
			t->images[i] = VK_NULL_HANDLE;
			destroyTaaTarget(t);
			return 0;
		}
		VkImageViewCreateInfo vci = { VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
		vci.image = t->images[i];
		vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
		vci.format = ici.format;
		vci.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
		vci.subresourceRange.levelCount = 1;
		vci.subresourceRange.layerCount = 1;
		if(vkCreateImageView(vkGlobals.device, &vci, nil, &t->views[i]) != VK_SUCCESS){
			t->views[i] = VK_NULL_HANDLE;
			destroyTaaTarget(t);
			return 0;
		}
	}
	return 1;
}

static void
writeTaaSet(VkDescriptorSet set, VkImageView depth, VkImageView motion, int32 cur)
{
	VkSampler nearest = getSampler(Texture::NEAREST, Texture::CLAMP, Texture::CLAMP, 1, 0);
	VkDescriptorImageInfo images[NUM_TAA_BINDINGS] = {};
	images[TAA_COLOR] = { nearest, getSwapchainView(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
	images[TAA_DEPTH] = { nearest, depth, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL };
	images[TAA_HISTORY] = { getSampler(Texture::LINEAR, Texture::CLAMP, Texture::CLAMP, 1, 0),
		taaTarget.views[cur^1], VK_IMAGE_LAYOUT_GENERAL };
	images[TAA_OUT] = { VK_NULL_HANDLE, taaTarget.views[cur], VK_IMAGE_LAYOUT_GENERAL };
	images[TAA_RESULT] = { nearest, taaTarget.views[cur], VK_IMAGE_LAYOUT_GENERAL };
	images[TAA_MOTION] = { nearest, motion, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
	VkWriteDescriptorSet w[NUM_TAA_BINDINGS] = {};
	for(int32 i = 0; i < NUM_TAA_BINDINGS; i++){
		w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
		w[i].dstSet = set;
		w[i].dstBinding = i;
		w[i].descriptorCount = 1;
		w[i].descriptorType = bindingType(i);
		w[i].pImageInfo = &images[i];
	}
	vkUpdateDescriptorSets(vkGlobals.device, NUM_TAA_BINDINGS, w, 0, nil);
}

struct TaaRecord
{
	TaaPush push;
	VkImage images[2];
	bool32 fresh;	// the images have no layout yet
	VkImageView colorView;
	VkDescriptorSet set;
	VkPipeline drawPipeline;
	MotionPass motion;
};

static void
recordTaaMix(VkCommandBuffer cmd, const void *data)
{
	const TaaRecord *r = (const TaaRecord*)data;
	const VkPipelineStageFlags2 readers = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
	recordMotion(cmd, &r->motion);
	if(r->fresh)
		for(int32 i = 0; i < 2; i++)
			transitionImage(cmd, r->images[i], VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
	// the last frame wrote one and the one before it drew the other
	memoryBarrier(cmd, readers, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
		VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
	vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, taaPipeline);
	vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, taaLayout, 0, 1, &r->set, 0, nil);
	vkCmdPushConstants(cmd, taaLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(r->push), &r->push);
	vkCmdDispatch(cmd, (r->push.rect[2] + TAA_GROUP_SIZE-1)/TAA_GROUP_SIZE, (r->push.rect[3] + TAA_GROUP_SIZE-1)/TAA_GROUP_SIZE, 1);
	memoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
		VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
}

static void
recordTaaDraw(VkCommandBuffer cmd, const void *data)
{
	const TaaRecord *r = (const TaaRecord*)data;
	const int32 *rect = r->push.rect;
	VkRect2D area = { { rect[0], rect[1] }, { (uint32)rect[2], (uint32)rect[3] } };
	VkRenderingAttachmentInfo color = { VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
	color.imageView = r->colorView;
	color.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
	color.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
	color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
	VkRenderingInfo info = { VK_STRUCTURE_TYPE_RENDERING_INFO };
	info.renderArea = area;
	info.layerCount = 1;
	info.colorAttachmentCount = 1;
	info.pColorAttachments = &color;
	vkCmdBeginRendering(cmd, &info);
	VkViewport vp = { (float)rect[0], (float)rect[1], (float)rect[2], (float)rect[3], 0.0f, 1.0f };
	vkCmdSetViewport(cmd, 0, 1, &vp);
	vkCmdSetScissor(cmd, 0, 1, &area);
	vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, r->drawPipeline);
	vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, taaDrawLayout, 0, 1, &r->set, 0, nil);
	vkCmdPushConstants(cmd, taaDrawLayout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(r->push), &r->push);
	vkCmdDraw(cmd, 3, 1, 0, 0);
	vkCmdEndRendering(cmd);
}

// the camera's matrices for the shader, and for the next frame. false if there's no way back from its clip space
static bool32
setTaaCamera(TaaPush *push, MotionPass *motion, const Camera *cam, bool32 valid)
{
	double view[16], proj[16], plain[16], vp[16], inv[16];
	for(int32 i = 0; i < 16; i++){
		view[i] = ((const float32*)&cam->devView)[i];
		proj[i] = ((const float32*)&cam->devProj)[i];
		plain[i] = currentProjection()[i];
	}
	// relative to the camera, more precise
	view[12] = view[13] = view[14] = 0.0;
	mulMatrix4(vp, proj, view);
	if(!invertMatrix4(vp, inv))
		return 0;
	V3d pos = cam->getFrame()->getLTM()->pos;
	V3d move = sub(pos, histCamPos);
	valid = valid && dot(move, move) < TAA_MAX_MOVE*TAA_MAX_MOVE;
	// from the last camera
	double shift[16] = { 1.0, 0.0, 0.0, 0.0,  0.0, 1.0, 0.0, 0.0,  0.0, 0.0, 1.0, 0.0,  move.x, move.y, move.z, 1.0 };
	double last[16], reproject[16];
	mulMatrix4(last, histViewProj, shift);
	mulMatrix4(reproject, last, inv);
	// the far plane's w before the divide is the same everywhere
	double farW = inv[11] + inv[15];
	for(int32 i = 0; i < 16; i++)
		push->reproject[i] = (float32)reproject[i];
	for(int32 i = 0; i < 4; i++)
		push->behind[i] = (float32)((histViewProj[i]*move.x + histViewProj[4+i]*move.y + histViewProj[8+i]*move.z)*farW);
	push->frame[3] = valid ? 1.0f : 0.0f;
	memcpy(motion->lastViewProj, histViewProj, sizeof(histViewProj));
	motion->lastPos = histCamPos;
	mulMatrix4(histViewProj, plain, view);
	histCamPos = pos;
	memcpy(motion->viewProj, histViewProj, sizeof(histViewProj));
	motion->pos = pos;
	motion->push.depth[0] = (float32)plain[10];
	motion->push.depth[1] = (float32)plain[14];
	return 1;
}

void
taa(void)
{
	if(!taaActive)
		return;
	// what's drawn after stays where it is
	taaActive = 0;
	dc->motion = 0;
	bool32 valid = histValid && histFrame+1 == vkGlobals.frameIndex;
	histValid = 0;
	const Camera *cam = (Camera*)engine->currentCamera;
	if(!vkGlobals.frameStarted || cam == nil || cam->projection != Camera::PERSPECTIVE)
		return;
	ZoneScopedN("taa");
	if(taaSetLayout == VK_NULL_HANDLE && !startTaa() || !makeTaaDrawPipeline()){
		RWERROR((ERR_GENERAL, "taa setup failed"));
		// the frames before are still drawn with it
		deviceWaitIdle();
		closeTaa();
		taaFailed = 1;
		return;
	}
	const VkExtent2D screen = getScreenExtent();
	bool32 fresh = taaTarget.extent.width != screen.width || taaTarget.extent.height != screen.height;
	if(fresh){
		if(taaTarget.images[0]){
			TaaTarget *old = rwNewT(TaaTarget, 1, MEMDUR_EVENT | ID_DRIVER);
			*old = taaTarget;
			deferDestroy(destroyTaaTargetCB, old);
		}
		// no memory for it now, maybe the next frame
		if(!createTaaTarget(&taaTarget, screen))
			return;
	}
	const VkPipelineStageFlags2 readers = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
	TaaRecord rec;
	DepthReadPass pass;
	if(!beginColorReadPass(readers)){
		// they stay without a layout
		if(fresh)
			destroyTaaTarget(&taaTarget);
		return;
	}
	// its raster knows its layout, the next draws take it back
	VkImageView motion = VK_NULL_HANDLE;
	if(!queueDepthReadPass(&pass) || (motion = prepareMotion(&rec.motion, pass.depthView)) == VK_NULL_HANDLE ||
	   !setTaaCamera(&rec.push, &rec.motion, cam, valid && !fresh && memcmp(&histRect, &pass.rect, sizeof(histRect)) == 0)){
		endColorReadPass(readers);
		if(fresh)
			destroyTaaTarget(&taaTarget);
		return;
	}
	int32 cur = histCur^1;
	rec.push.frame[0] = taaOffset[0];
	rec.push.frame[1] = taaOffset[1];
	rec.push.frame[2] = taaBlends[taaQuality];
	rec.push.rect[0] = pass.rect.x;
	rec.push.rect[1] = pass.rect.y;
	rec.push.rect[2] = pass.rect.w;
	rec.push.rect[3] = pass.rect.h;
	MotionPush *mp = &rec.motion.push;
	mp->jitter[0] = 2.0f*taaOffset[0]/pass.rect.w;
	mp->jitter[1] = -2.0f*taaOffset[1]/pass.rect.h;
	mp->jitter[2] = taaOffset[0];
	mp->jitter[3] = taaOffset[1];
	mp->depth[2] = (float32)pass.rect.w;
	mp->depth[3] = (float32)pass.rect.h;
	memcpy(mp->rect, rec.push.rect, sizeof(mp->rect));
	memcpy(rec.images, taaTarget.images, sizeof(rec.images));
	rec.fresh = fresh;
	rec.colorView = getSwapchainView();
	rec.set = taaSets[vkGlobals.frame];
	rec.drawPipeline = taaDrawPipeline;
	writeTaaSet(rec.set, pass.depthView, motion, cur);
#ifdef TRACY_ENABLE
	static const char zoneName[] = "taa";
	streamZoneBegin(zoneName, sizeof(zoneName)-1);
#endif
	streamCall(recordTaaMix, &rec, sizeof(rec));
	endColorReadPass(readers);
	streamCall(recordTaaDraw, &rec, sizeof(rec));
#ifdef TRACY_ENABLE
	streamZoneEnd();
#endif
	dirtyCmdState();
	histCur = cur;
	histFrame = vkGlobals.frameIndex;
	histRect = pass.rect;
	histValid = 1;
}

}
}

#endif
