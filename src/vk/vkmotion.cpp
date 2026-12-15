#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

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
#include "vkshader.h"
#include "vkstate.h"
#include "vktarget.h"
#include "vkskin.h"
#include "vkmotion.h"
#include "vkprofile.h"
#include <tracy/Tracy.hpp>
#endif

#define PLUGIN_ID ID_DRIVER

namespace rw {
namespace vk {

#ifdef RW_VULKAN

#include "shaders/spv/rtshadow_vert.spv.inc"
#include "shaders/spv/motionresolve_frag.spv.inc"
#include "shaders/spv/motionresolve_debug_frag.spv.inc"

static const uint32 ID_MOTION = MAKEPLUGINID(VEND_DRIVER, 0x80 | PLATFORM_VULKAN);
// an atomic drawn more than once a frame keeps a last frame for each, the trucks' double wheels
static const int32 MOTION_SLOTS = 2;
// a move farther than this in a frame is a teleport, it has no motion of its own then
static const float32 MOTION_MAX_MOVE = 30.0f;
// resolve and debug, a few times a frame at most
static const uint32 MOTION_MAX_SETS = 4;

// keep in sync with motionresolve.frag
struct MotionPush
{
	float32 invViewProj[16];
	float32 reproject[16];
	float32 jitter[4];
	int32 rect[4];
};

struct MotionSlot
{
	RawMatrix world;
	float32 params[4];
	bool32 hasParams;
};

// an atomic's frames in the motion camera's pass
struct MotionHistory
{
	uint32 frame;	// motionFrame it was last drawn in
	int32 numSlots;
	int32 numPrevSlots;
	MotionSlot slots[MOTION_SLOTS];
	MotionSlot prevSlots[MOTION_SLOTS];
	// skinned only
	float32 *bones;
	float32 *prevBones;
	int32 numBones;
	int32 numPrevBones;
	uint32 bonesFrame;
};

struct MotionImage
{
	VkImage image;
	VmaAllocation alloc;
	VkImageView view;
	VkImageLayout layout;
	VkExtent2D extent;
};

static int32 motionOffset = -1;
static uint32 motionFrame = 1;

// the camera
static Camera *motionCam;
static Raster *motionFb;
static int32 jitterPhases;
static uint32 jitterIndex;
static float32 jitterPx[2];
static bool32 resetWanted;
static bool32 camReset;
static uint32 camFrame;	// of its last update
static double curViewProj[16];	// unjittered
static double prevViewProj[16];
static V3d camPos;

// the pass
static bool32 targetMotion;
static MotionImage attach;
static uint32 clearedFrame;
static MotionImage resolved;
static uint32 resolvedFrame;

// the atomic being rendered, nil when it has no motion
static MotionHistory *curHist;
static int32 curSlot;
static bool32 curHasPrev;
static bool32 curWorldMoved;
static bool32 curBonesMoved;
static bool32 curUniformsSet;

// the passes, made by the first resolve
static bool32 passesOpen;
static bool32 passesFailed;
static VkDescriptorSetLayout setLayout;
static VkPipelineLayout passLayout;
static VkShaderModule passVert;
static VkShaderModule resolveFrag;
static VkShaderModule debugFrag;
static VkPipeline resolvePipeline;
static VkPipeline debugPipeline;
static VkFormat debugFormat;
static VkDescriptorPool pools[VK_MAX_FRAMES];
static uint32 poolFrames[VK_MAX_FRAMES];

/*
 * history
 */

static void
freeHistory(MotionHistory *h)
{
	rwFree(h->bones);
	rwFree(h->prevBones);
	rwFree(h);
}

static void*
createMotionPlugin(void *object, int32 offset, int32)
{
	*PLUGINOFFSET(MotionHistory*, object, offset) = nil;
	return object;
}

static void*
destroyMotionPlugin(void *object, int32 offset, int32)
{
	MotionHistory **h = PLUGINOFFSET(MotionHistory*, object, offset);
	if(*h)
		freeHistory(*h);
	*h = nil;
	return object;
}

static void*
copyMotionPlugin(void *dst, void *src, int32 offset, int32)
{
	*PLUGINOFFSET(MotionHistory*, dst, offset) = nil;
	return dst;
}

void
registerMotionPlugin(void)
{
	motionOffset = Atomic::registerPlugin(sizeof(MotionHistory*), ID_MOTION,
	                                      createMotionPlugin, destroyMotionPlugin, copyMotionPlugin);
}

void
motionNewFrame(void)
{
	ZoneScopedN("vk motionNewFrame");
	motionFrame++;
}

void
motionBeginAtomic(Atomic *atomic)
{
	curHist = nil;
	if(!targetMotion || motionOffset < 0)
		return;
	MotionHistory **ph = PLUGINOFFSET(MotionHistory*, atomic, motionOffset);
	if(*ph == nil){
		*ph = rwNewT(MotionHistory, 1, MEMDUR_EVENT | ID_DRIVER);
		memset(*ph, 0, sizeof(MotionHistory));
	}
	MotionHistory *h = *ph;
	if(h->frame != motionFrame){
		h->numPrevSlots = h->frame == motionFrame-1 ? h->numSlots : 0;
		memcpy(h->prevSlots, h->slots, sizeof(h->slots));
		h->numSlots = 0;
		h->frame = motionFrame;
	}
	if(h->numSlots >= MOTION_SLOTS)
		return;
	int32 slot = h->numSlots++;
	MotionSlot *s = &h->slots[slot];
	convMatrix(&s->world, atomic->getFrame()->getLTM());
	s->hasParams = 0;
	curHist = h;
	curSlot = slot;
	curHasPrev = 0;
	curWorldMoved = 0;
	curBonesMoved = 0;
	curUniformsSet = 0;
	if(slot < h->numPrevSlots){
		MotionSlot *p = &h->prevSlots[slot];
		V3d d = sub(s->world.pos, p->world.pos);
		curHasPrev = dot(d, d) < MOTION_MAX_MOVE*MOTION_MAX_MOVE;
		curWorldMoved = curHasPrev && memcmp(&s->world, &p->world, sizeof(RawMatrix)) != 0;
	}
}

void
motionEndAtomic(void)
{
	curHist = nil;
}

void
setMotionParams(const float32 *params)
{
	if(curHist == nil)
		return;
	MotionSlot *s = &curHist->slots[curSlot];
	memcpy(s->params, params, sizeof(s->params));
	s->hasParams = 1;
	curUniformsSet = 0;
}

void
motionSkinMatrices(const float32 *bones, int32 num)
{
	if(curHist == nil)
		return;
	MotionHistory *h = curHist;
	if(num > MAXBONES)
		num = MAXBONES;
	if(h->bones == nil){
		h->bones = rwNewT(float32, MAXBONES*16, MEMDUR_EVENT | ID_DRIVER);
		h->prevBones = rwNewT(float32, MAXBONES*16, MEMDUR_EVENT | ID_DRIVER);
		h->bonesFrame = 0;
		h->numBones = 0;
	}
	if(h->bonesFrame != motionFrame){
		float32 *t = h->prevBones;
		h->prevBones = h->bones;
		h->bones = t;
		h->numPrevBones = h->bonesFrame == motionFrame-1 ? h->numBones : 0;
		h->bonesFrame = motionFrame;
	}
	memcpy(h->bones, bones, num*16*sizeof(float32));
	h->numBones = num;
	curBonesMoved = curHasPrev && h->numPrevBones == num &&
		memcmp(h->bones, h->prevBones, num*16*sizeof(float32)) != 0;
	if(curBonesMoved){
		uint32 offset;
		uint8 *dst = allocUniform(sizeof(UniformBones), &offset);
		memcpy(dst, h->prevBones, num*16*sizeof(float32));
		setPrevBoneMatrices(offset);
	}else
		setPrevBoneMatrices(getBoneMatrices());
}

bool32
motionDrawWanted(void)
{
	if(curHist == nil || !curHasPrev)
		return 0;
	if(curWorldMoved || curBonesMoved)
		return 1;
	MotionSlot *s = &curHist->slots[curSlot];
	MotionSlot *p = &curHist->prevSlots[curSlot];
	return s->hasParams && p->hasParams && memcmp(s->params, p->params, sizeof(s->params)) != 0;
}

void
motionPrepareDraw(void)
{
	if(curHist == nil || curUniformsSet)
		return;
	MotionSlot *s = &curHist->slots[curSlot];
	MotionSlot *p = &curHist->prevSlots[curSlot];
	UniformMotion u;
	memcpy(u.prevWorld, &p->world, sizeof(u.prevWorld));
	memcpy(u.params, p->hasParams ? p->params : s->params, sizeof(u.params));
	setMotionUniforms(&u);
	curUniformsSet = 1;
}

/*
 * the camera
 */

bool32
motionSupported(void)
{
	return vkGlobals.device != VK_NULL_HANDLE && vkGlobals.independentBlend;
}

void
setMotionCamera(Camera *cam)
{
	motionCam = cam;
	motionFb = cam ? cam->frameBuffer : nil;
}

void
setMotionJitter(int32 phases)
{
	jitterPhases = phases > 0 ? phases : 0;
}

void
motionReset(void)
{
	resetWanted = 1;
}

bool32
motionEligible(Camera *cam)
{
	if(cam == nil || cam != motionCam || cam->frameBuffer != motionFb || cam->zBuffer == nil || !motionSupported())
		return 0;
	Raster *fb = cam->frameBuffer->parent;
	// what's drawn after the scene's shown isn't in it
	if(fb->type == Raster::CAMERA)
		return vkGlobals.msaaSamples <= 1 && !sceneEnded();
	return fb->type == Raster::CAMERATEXTURE;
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

// a and b column major
static void
mulMatrix4(double *out, const float32 *a, const float32 *b)
{
	for(int32 c = 0; c < 4; c++)
		for(int32 r = 0; r < 4; r++){
			double sum = 0.0;
			for(int32 k = 0; k < 4; k++)
				sum += (double)a[k*4+r]*b[c*4+k];
			out[c*4+r] = sum;
		}
}

void
motionCameraUpdate(Camera *cam, float32 *proj, const float32 *view)
{
	double vp[16];
	mulMatrix4(vp, proj, view);
	if(camFrame != motionFrame){
		bool32 history = camFrame == motionFrame-1 && !resetWanted;
		memcpy(prevViewProj, history ? curViewProj : vp, sizeof(prevViewProj));
		camReset = !history;
		resetWanted = 0;
		camFrame = motionFrame;
		jitterPx[0] = jitterPx[1] = 0.0f;
		if(jitterPhases > 0){
			int32 i = jitterIndex++ % jitterPhases + 1;
			jitterPx[0] = halton(i, 2) - 0.5f;
			jitterPx[1] = halton(i, 3) - 0.5f;
		}
	}
	memcpy(curViewProj, vp, sizeof(curViewProj));
	camPos = cam->getFrame()->getLTM()->pos;
	float32 cur[16], prev[16];
	for(int32 i = 0; i < 16; i++){
		cur[i] = (float32)curViewProj[i];
		prev[i] = (float32)prevViewProj[i];
	}
	setMotionMatrices(cur, prev);

	// a pixel's offset, rows go down
	if(jitterPx[0] != 0.0f || jitterPx[1] != 0.0f){
		int32 w, h;
		getCameraRenderSize(cam, &w, &h);
		float32 jx = 2.0f*jitterPx[0]/w;
		float32 jy = -2.0f*jitterPx[1]/h;
		for(int32 c = 0; c < 4; c++){
			proj[c*4+0] += jx*proj[c*4+3];
			proj[c*4+1] += jy*proj[c*4+3];
		}
	}
}

/*
 * images
 */

static void
destroyImage(MotionImage *m)
{
	if(m->image){
		vkDestroyImageView(vkGlobals.device, m->view, nil);
		vmaDestroyImage(vkGlobals.allocator, m->image, m->alloc);
	}
	memset(m, 0, sizeof(*m));
}

static void
destroyImageCB(void *arg)
{
	MotionImage *m = (MotionImage*)arg;
	destroyImage(m);
	rwFree(m);
}

// the frames in flight may still use it
static void
retireImage(MotionImage *m)
{
	if(m->image){
		MotionImage *old = rwNewT(MotionImage, 1, MEMDUR_EVENT | ID_DRIVER);
		*old = *m;
		deferDestroy(destroyImageCB, old);
	}
	memset(m, 0, sizeof(*m));
}

static bool32
reserveImage(MotionImage *m, VkFormat format, VkExtent2D extent, VkImageUsageFlags usage)
{
	if(m->image && m->extent.width == extent.width && m->extent.height == extent.height)
		return 1;
	retireImage(m);
	VkImageCreateInfo ici = { VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
	ici.imageType = VK_IMAGE_TYPE_2D;
	ici.format = format;
	ici.extent.width = extent.width;
	ici.extent.height = extent.height;
	ici.extent.depth = 1;
	ici.mipLevels = 1;
	ici.arrayLayers = 1;
	ici.samples = VK_SAMPLE_COUNT_1_BIT;
	ici.tiling = VK_IMAGE_TILING_OPTIMAL;
	ici.usage = usage;
	ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
	ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
	VmaAllocationCreateInfo aci = {};
	aci.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
	aci.flags = VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT;
	if(vmaCreateImage(vkGlobals.allocator, &ici, &aci, &m->image, &m->alloc, nil) != VK_SUCCESS){
		memset(m, 0, sizeof(*m));
		return 0;
	}
	VkImageViewCreateInfo vci = { VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
	vci.image = m->image;
	vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
	vci.format = format;
	vci.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
	vci.subresourceRange.levelCount = 1;
	vci.subresourceRange.layerCount = 1;
	if(vkCreateImageView(vkGlobals.device, &vci, nil, &m->view) != VK_SUCCESS){
		vmaDestroyImage(vkGlobals.allocator, m->image, m->alloc);
		memset(m, 0, sizeof(*m));
		return 0;
	}
	m->layout = VK_IMAGE_LAYOUT_UNDEFINED;
	m->extent = extent;
	return 1;
}

static void
setImageLayout(VkCommandBuffer cmd, MotionImage *m, VkImageLayout layout)
{
	transitionImage(cmd, m->image, VK_IMAGE_ASPECT_COLOR_BIT, m->layout, layout);
	m->layout = layout;
}

void
motionSetTarget(bool32 motion)
{
	targetMotion = motion;
}

VkImageView
motionBeginRendering(VkExtent2D extent, VkAttachmentLoadOp *loadOp)
{
	if(!reserveImage(&attach, MOTION_FORMAT, extent,
	                 VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT))
		return VK_NULL_HANDLE;
	queueTransitionImage(attach.image, VK_IMAGE_ASPECT_COLOR_BIT, attach.layout, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
	attach.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
	*loadOp = clearedFrame == motionFrame ? VK_ATTACHMENT_LOAD_OP_LOAD : VK_ATTACHMENT_LOAD_OP_CLEAR;
	clearedFrame = motionFrame;
	return attach.view;
}

/*
 * resolve and debug passes
 */

static bool32
createModule(const uint32 *code, size_t size, VkShaderModule *module)
{
	VkShaderModuleCreateInfo mci = { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
	mci.codeSize = size;
	mci.pCode = code;
	if(vkCreateShaderModule(vkGlobals.device, &mci, nil, module) != VK_SUCCESS){
		*module = VK_NULL_HANDLE;
		return 0;
	}
	return 1;
}

// a full screen triangle without depth
static VkPipeline
createPassPipeline(VkShaderModule frag, VkFormat format)
{
	VkPipelineShaderStageCreateInfo stages[2] = {};
	stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
	stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
	stages[0].module = passVert;
	stages[0].pName = "main";
	stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
	stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
	stages[1].module = frag;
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
	att.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
		VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
	VkPipelineColorBlendStateCreateInfo cb = { VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO };
	cb.attachmentCount = 1;
	cb.pAttachments = &att;
	VkDynamicState dyn[2] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
	VkPipelineDynamicStateCreateInfo ds = { VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO };
	ds.dynamicStateCount = 2;
	ds.pDynamicStates = dyn;
	VkPipelineRenderingCreateInfo ri = { VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO };
	ri.colorAttachmentCount = 1;
	ri.pColorAttachmentFormats = &format;

	VkGraphicsPipelineCreateInfo info = { VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO };
	info.pNext = &ri;
	info.stageCount = 2;
	info.pStages = stages;
	info.pVertexInputState = &vi;
	info.pInputAssemblyState = &ia;
	info.pViewportState = &vp;
	info.pRasterizationState = &rs;
	info.pMultisampleState = &ms;
	info.pColorBlendState = &cb;
	info.pDynamicState = &ds;
	info.layout = passLayout;
	VkPipeline pipeline;
	if(vkCreateGraphicsPipelines(vkGlobals.device, VK_NULL_HANDLE, 1, &info, nil, &pipeline) != VK_SUCCESS)
		return VK_NULL_HANDLE;
	return pipeline;
}

static bool32
openPasses(void)
{
	if(passesOpen)
		return 1;
	if(passesFailed)
		return 0;
	passesFailed = 1;
	VkDescriptorSetLayoutBinding b[2] = {};
	for(int32 i = 0; i < 2; i++){
		b[i].binding = i;
		b[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
		b[i].descriptorCount = 1;
		b[i].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
	}
	VkDescriptorSetLayoutCreateInfo sinfo = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
	sinfo.bindingCount = 2;
	sinfo.pBindings = b;
	if(vkCreateDescriptorSetLayout(vkGlobals.device, &sinfo, nil, &setLayout) != VK_SUCCESS){
		setLayout = VK_NULL_HANDLE;
		return 0;
	}
	VkPushConstantRange range = { VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(MotionPush) };
	VkPipelineLayoutCreateInfo linfo = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
	linfo.setLayoutCount = 1;
	linfo.pSetLayouts = &setLayout;
	linfo.pushConstantRangeCount = 1;
	linfo.pPushConstantRanges = &range;
	if(vkCreatePipelineLayout(vkGlobals.device, &linfo, nil, &passLayout) != VK_SUCCESS){
		passLayout = VK_NULL_HANDLE;
		return 0;
	}
	VkDescriptorPoolSize size = { VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, MOTION_MAX_SETS*2 };
	VkDescriptorPoolCreateInfo pinfo = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
	pinfo.maxSets = MOTION_MAX_SETS;
	pinfo.poolSizeCount = 1;
	pinfo.pPoolSizes = &size;
	for(int32 i = 0; i < VK_MAX_FRAMES; i++){
		if(vkCreateDescriptorPool(vkGlobals.device, &pinfo, nil, &pools[i]) != VK_SUCCESS){
			pools[i] = VK_NULL_HANDLE;
			return 0;
		}
		poolFrames[i] = 0;
	}
	if(!createModule(rtshadow_vert_spv, sizeof(rtshadow_vert_spv), &passVert) ||
	   !createModule(motionresolve_frag_spv, sizeof(motionresolve_frag_spv), &resolveFrag) ||
	   !createModule(motionresolve_debug_frag_spv, sizeof(motionresolve_debug_frag_spv), &debugFrag))
		return 0;
	resolvePipeline = createPassPipeline(resolveFrag, MOTION_RESOLVED_FORMAT);
	if(resolvePipeline == VK_NULL_HANDLE)
		return 0;
	passesFailed = 0;
	passesOpen = 1;
	return 1;
}

static void
destroyPipelineCB(void *arg)
{
	vkDestroyPipeline(vkGlobals.device, (VkPipeline)arg, nil);
}

static VkPipeline
getDebugPipeline(VkFormat format)
{
	if(debugPipeline && debugFormat == format)
		return debugPipeline;
	if(debugPipeline)
		deferDestroy(destroyPipelineCB, (void*)debugPipeline);
	debugPipeline = createPassPipeline(debugFrag, format);
	debugFormat = format;
	return debugPipeline;
}

static VkDescriptorSet
allocPassSet(VkImageView depthView)
{
	int32 f = vkGlobals.frame;
	if(poolFrames[f] != motionFrame){
		vkResetDescriptorPool(vkGlobals.device, pools[f], 0);
		poolFrames[f] = motionFrame;
	}
	VkDescriptorSetAllocateInfo ainfo = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
	ainfo.descriptorPool = pools[f];
	ainfo.descriptorSetCount = 1;
	ainfo.pSetLayouts = &setLayout;
	VkDescriptorSet set;
	if(vkAllocateDescriptorSets(vkGlobals.device, &ainfo, &set) != VK_SUCCESS)
		return VK_NULL_HANDLE;
	VkSampler sampler = getSampler(Texture::NEAREST, Texture::CLAMP, Texture::CLAMP, 1, 0);
	VkDescriptorImageInfo images[2];
	images[0].sampler = sampler;
	images[0].imageView = depthView;
	images[0].imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
	images[1].sampler = sampler;
	images[1].imageView = attach.view;
	images[1].imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	VkWriteDescriptorSet w[2] = {};
	for(int32 i = 0; i < 2; i++){
		w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
		w[i].dstSet = set;
		w[i].dstBinding = i;
		w[i].descriptorCount = 1;
		w[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
		w[i].pImageInfo = &images[i];
	}
	vkUpdateDescriptorSets(vkGlobals.device, 2, w, 0, nil);
	return set;
}

// m and out are column major
static bool32
invertMatrix4(const double *m, double *out)
{
	double inv[16];
	inv[0] = m[5]*m[10]*m[15] - m[5]*m[11]*m[14] - m[9]*m[6]*m[15] + m[9]*m[7]*m[14] + m[13]*m[6]*m[11] - m[13]*m[7]*m[10];
	inv[4] = -m[4]*m[10]*m[15] + m[4]*m[11]*m[14] + m[8]*m[6]*m[15] - m[8]*m[7]*m[14] - m[12]*m[6]*m[11] + m[12]*m[7]*m[10];
	inv[8] = m[4]*m[9]*m[15] - m[4]*m[11]*m[13] - m[8]*m[5]*m[15] + m[8]*m[7]*m[13] + m[12]*m[5]*m[11] - m[12]*m[7]*m[9];
	inv[12] = -m[4]*m[9]*m[14] + m[4]*m[10]*m[13] + m[8]*m[5]*m[14] - m[8]*m[6]*m[13] - m[12]*m[5]*m[10] + m[12]*m[6]*m[9];
	inv[1] = -m[1]*m[10]*m[15] + m[1]*m[11]*m[14] + m[9]*m[2]*m[15] - m[9]*m[3]*m[14] - m[13]*m[2]*m[11] + m[13]*m[3]*m[10];
	inv[5] = m[0]*m[10]*m[15] - m[0]*m[11]*m[14] - m[8]*m[2]*m[15] + m[8]*m[3]*m[14] + m[12]*m[2]*m[11] - m[12]*m[3]*m[10];
	inv[9] = -m[0]*m[9]*m[15] + m[0]*m[11]*m[13] + m[8]*m[1]*m[15] - m[8]*m[3]*m[13] - m[12]*m[1]*m[11] + m[12]*m[3]*m[9];
	inv[13] = m[0]*m[9]*m[14] - m[0]*m[10]*m[13] - m[8]*m[1]*m[14] + m[8]*m[2]*m[13] + m[12]*m[1]*m[10] - m[12]*m[2]*m[9];
	inv[2] = m[1]*m[6]*m[15] - m[1]*m[7]*m[14] - m[5]*m[2]*m[15] + m[5]*m[3]*m[14] + m[13]*m[2]*m[7] - m[13]*m[3]*m[6];
	inv[6] = -m[0]*m[6]*m[15] + m[0]*m[7]*m[14] + m[4]*m[2]*m[15] - m[4]*m[3]*m[14] - m[12]*m[2]*m[7] + m[12]*m[3]*m[6];
	inv[10] = m[0]*m[5]*m[15] - m[0]*m[7]*m[13] - m[4]*m[1]*m[15] + m[4]*m[3]*m[13] + m[12]*m[1]*m[7] - m[12]*m[3]*m[5];
	inv[14] = -m[0]*m[5]*m[14] + m[0]*m[6]*m[13] + m[4]*m[1]*m[14] - m[4]*m[2]*m[13] - m[12]*m[1]*m[6] + m[12]*m[2]*m[5];
	inv[3] = -m[1]*m[6]*m[11] + m[1]*m[7]*m[10] + m[5]*m[2]*m[11] - m[5]*m[3]*m[10] - m[9]*m[2]*m[7] + m[9]*m[3]*m[6];
	inv[7] = m[0]*m[6]*m[11] - m[0]*m[7]*m[10] - m[4]*m[2]*m[11] + m[4]*m[3]*m[10] + m[8]*m[2]*m[7] - m[8]*m[3]*m[6];
	inv[11] = -m[0]*m[5]*m[11] + m[0]*m[7]*m[9] + m[4]*m[1]*m[11] - m[4]*m[3]*m[9] - m[8]*m[1]*m[7] + m[8]*m[3]*m[5];
	inv[15] = m[0]*m[5]*m[10] - m[0]*m[6]*m[9] - m[4]*m[1]*m[10] + m[4]*m[2]*m[9] + m[8]*m[1]*m[6] - m[8]*m[2]*m[5];
	double det = m[0]*inv[0] + m[1]*inv[4] + m[2]*inv[8] + m[3]*inv[12];
	if(det == 0.0)
		return 0;
	for(int32 i = 0; i < 16; i++)
		out[i] = inv[i]/det;
	return 1;
}

// relative to the camera for precision: as drawn back to the world, and from there to the last frame
static bool32
setMotionPush(MotionPush *push, DepthReadPass *pass)
{
	const float32 *proj = (const float32*)&motionCam->devProj;
	float32 view[16];
	memcpy(view, &motionCam->devView, sizeof(view));
	view[12] = view[13] = view[14] = 0.0f;
	double vp[16], inv[16];
	mulMatrix4(vp, proj, view);
	if(!invertMatrix4(vp, inv))
		return 0;
	double pos[3] = { camPos.x, camPos.y, camPos.z };
	for(int32 i = 0; i < 16; i++){
		push->invViewProj[i] = (float32)inv[i];
		double r = prevViewProj[i];
		if(i >= 12)
			r += prevViewProj[i-12]*pos[0] + prevViewProj[i-8]*pos[1] + prevViewProj[i-4]*pos[2];
		push->reproject[i] = (float32)r;
	}
	Rect r = pass->rect;
	push->jitter[0] = 2.0f*jitterPx[0]/r.w;
	push->jitter[1] = -2.0f*jitterPx[1]/r.h;
	push->jitter[2] = (float32)r.w;
	push->jitter[3] = (float32)r.h;
	push->rect[0] = r.x;
	push->rect[1] = pass->bottomUp ? r.y + r.h - 1 : r.y;
	push->rect[2] = pass->bottomUp ? -1 : 1;
	push->rect[3] = 0;
	return 1;
}

// this frame's motion attachment and depth of the motion camera
static bool32
beginMotionPass(DepthReadPass *pass, MotionPush *push, VkDescriptorSet *set)
{
	if(!targetMotion || clearedFrame != motionFrame || camFrame != motionFrame || attach.image == VK_NULL_HANDLE ||
	   !openPasses())
		return 0;
	if(!beginDepthReadPass(pass))
		return 0;
	if(pass->samples != 1 || !setMotionPush(push, pass) ||
	   (*set = allocPassSet(pass->depthView)) == VK_NULL_HANDLE){
		endDepthReadPass(0);
		return 0;
	}
	setImageLayout(recordCmd(), &attach, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
	return 1;
}

static void
drawMotionPass(VkPipeline pipeline, VkDescriptorSet set, MotionPush *push)
{
	VkCommandBuffer cmd = recordCmd();
	vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
	vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, passLayout, 0, 1, &set, 0, nil);
	vkCmdPushConstants(cmd, passLayout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(*push), push);
	vkCmdDraw(cmd, 3, 1, 0, 0);
}

static void
endMotionPass(void)
{
	setImageLayout(recordCmd(), &attach, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
	// the render state's pipeline, sets and push constants are bound again
	dirtyCmdState();
	endDepthReadPass(0);
}

// whatever read it before, a later frame's upscaler too, is waited on
static void
resolvedBarrier(VkCommandBuffer cmd, VkImageLayout oldLayout, VkImageLayout newLayout)
{
	VkImageMemoryBarrier2 b = { VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2 };
	b.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
	b.srcAccessMask = oldLayout == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL ? VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT : 0;
	b.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
	b.dstAccessMask = newLayout == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL ? VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT :
		VK_ACCESS_2_MEMORY_READ_BIT;
	b.oldLayout = oldLayout;
	b.newLayout = newLayout;
	b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	b.image = resolved.image;
	b.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
	b.subresourceRange.levelCount = 1;
	b.subresourceRange.layerCount = 1;
	VkDependencyInfo dep = { VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
	dep.imageMemoryBarrierCount = 1;
	dep.pImageMemoryBarriers = &b;
	vkCmdPipelineBarrier2(cmd, &dep);
}

bool32
motionResolve(void)
{
	if(resolvedFrame == motionFrame && resolved.image)
		return 1;
	DepthReadPass pass;
	MotionPush push;
	VkDescriptorSet set;
	if(!beginMotionPass(&pass, &push, &set))
		return 0;
	VkCommandBuffer cmd = recordCmd();
	TracyVkZone(tracyCtx, cmd, "motion resolve");
	VkExtent2D extent = { (uint32)pass.rect.w, (uint32)pass.rect.h };
	if(!reserveImage(&resolved, MOTION_RESOLVED_FORMAT, extent, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
	                 VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT)){
		endMotionPass();
		return 0;
	}
	// all of it is written
	resolvedBarrier(cmd, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
	VkRenderingAttachmentInfo color = { VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
	color.imageView = resolved.view;
	color.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
	color.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
	color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
	VkRenderingInfo info = { VK_STRUCTURE_TYPE_RENDERING_INFO };
	info.renderArea.extent = extent;
	info.layerCount = 1;
	info.colorAttachmentCount = 1;
	info.pColorAttachments = &color;
	vkCmdBeginRendering(cmd, &info);
	VkViewport vp = { 0.0f, 0.0f, (float)extent.width, (float)extent.height, 0.0f, 1.0f };
	VkRect2D sc = { { 0, 0 }, extent };
	vkCmdSetViewport(cmd, 0, 1, &vp);
	vkCmdSetScissor(cmd, 0, 1, &sc);
	drawMotionPass(resolvePipeline, set, &push);
	vkCmdEndRendering(cmd);
	resolvedBarrier(cmd, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
	resolved.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	endMotionPass();
	resolvedFrame = motionFrame;
	return 1;
}

void
motionRenderDebug(void)
{
	DepthReadPass pass;
	MotionPush push;
	VkDescriptorSet set;
	if(!beginMotionPass(&pass, &push, &set))
		return;
	VkPipeline pipeline = getDebugPipeline(pass.colorFormat);
	if(pipeline){
		beginDepthReadColor(0);
		drawMotionPass(pipeline, set, &push);
		vkCmdEndRendering(recordCmd());
	}
	endMotionPass();
}

bool32
getMotionInfo(MotionInfo *info)
{
	memset(info, 0, sizeof(*info));
	if(resolvedFrame != motionFrame || resolved.image == VK_NULL_HANDLE || motionCam == nil || motionCam->zBuffer == nil)
		return 0;
	info->motion = resolved.image;
	info->motionFormat = MOTION_RESOLVED_FORMAT;
	info->motionLayout = resolved.layout;
	info->width = resolved.extent.width;
	info->height = resolved.extent.height;
	Raster *zb = getCameraZbuffer(motionCam);
	VkRaster *natzb = GETVKRASTEREXT(zb);
	info->depth = natzb->image;
	info->depthFormat = natzb->format;
	info->depthLayout = natzb->layout;
	Raster *fb = motionFb->parent;
	if(fb->type == Raster::CAMERA){
		info->color = getCameraImage();
		info->colorFormat = vkGlobals.colorFormat;
		info->colorLayout = *getCameraLayout();
	}else{
		VkRaster *natfb = GETVKRASTEREXT(fb);
		info->color = natfb->image;
		info->colorFormat = natfb->format;
		info->colorLayout = natfb->layout;
	}
	info->x = motionFb == fb ? 0 : motionFb->offsetX;
	info->y = motionFb == fb ? 0 : motionFb->offsetY;
	info->jitter[0] = jitterPx[0];
	info->jitter[1] = jitterPx[1];
	info->reset = camReset;
	return 1;
}

void
closeMotion(void)
{
	// the device is idle
	for(int32 i = 0; i < VK_MAX_FRAMES; i++){
		if(pools[i])
			vkDestroyDescriptorPool(vkGlobals.device, pools[i], nil);
		pools[i] = VK_NULL_HANDLE;
	}
	if(resolvePipeline) vkDestroyPipeline(vkGlobals.device, resolvePipeline, nil);
	if(debugPipeline) vkDestroyPipeline(vkGlobals.device, debugPipeline, nil);
	if(passVert) vkDestroyShaderModule(vkGlobals.device, passVert, nil);
	if(resolveFrag) vkDestroyShaderModule(vkGlobals.device, resolveFrag, nil);
	if(debugFrag) vkDestroyShaderModule(vkGlobals.device, debugFrag, nil);
	if(passLayout) vkDestroyPipelineLayout(vkGlobals.device, passLayout, nil);
	if(setLayout) vkDestroyDescriptorSetLayout(vkGlobals.device, setLayout, nil);
	resolvePipeline = debugPipeline = VK_NULL_HANDLE;
	passVert = resolveFrag = debugFrag = VK_NULL_HANDLE;
	passLayout = VK_NULL_HANDLE;
	setLayout = VK_NULL_HANDLE;
	passesOpen = 0;
	passesFailed = 0;
	destroyImage(&attach);
	destroyImage(&resolved);
	targetMotion = 0;
	curHist = nil;
	clearedFrame = 0;
	resolvedFrame = 0;
	camFrame = 0;
}

#endif

}
}
