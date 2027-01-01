#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>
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
#include "vkscene.h"
#include "vkshader.h"
#include "vkstate.h"
#include "vkpipe.h"
#include "vkraster.h"
#include "vkrt.h"
#include "vkskin.h"
#include "vkmotion.h"
#include <new>
#include <atomic>
#include <tracy/Tracy.hpp>

#define PLUGIN_ID ID_DRIVER

namespace rw {
namespace vk {

#include "shaders/spv/motion_vert.spv.inc"
#include "shaders/spv/motion_skin_vert.spv.inc"
#include "shaders/spv/motion_frag.spv.inc"

static const uint32 ID_MOTION = MAKEPLUGINID(VEND_DRIVER, 0x80 | PLATFORM_VULKAN);

// an atomic can be drawn in more than one place, the trucks' double wheels
#define MOTION_SLOTS 4
// further in a frame it was put there
static const float32 MOTION_MAX_MOVE = 30.0f;
#define MAX_MOTIONS 8192
// a frame's matrices, what doesn't fit goes without
#define MOTION_BUFFER_SIZE (4*1024*1024)
#define MOTION_FORMAT VK_FORMAT_R16G16_SFLOAT

/*
 * the last frame's matrices
 */

struct MotionHistory
{
	uint32 frame;	// motionFrame it was last taken in
	int32 numSlots, numLast;
	Matrix slots[MOTION_SLOTS], last[MOTION_SLOTS];
	// a skin's
	Matrix *bones, *lastBones;
	int32 numBones, numLastBones;
	int32 maxBones, maxLastBones;
};

struct MotionPlugin
{
	std::atomic<int32> lock;	// it can be drawn by two threads, in the scene and in a mirror
	MotionHistory *history;
};

static int32 motionOffset = -1;
static bool32 motionOn;
static uint32 motionFrame = 1;

void
trackMotion(bool32 on)
{
	motionOn = on;
	motionFrame++;
}

static void*
createMotionPlugin(void *object, int32 offset, int32)
{
	MotionPlugin *p = PLUGINOFFSET(MotionPlugin, object, offset);
	new (&p->lock) std::atomic<int32>(0);
	p->history = nil;
	return object;
}

static void*
destroyMotionPlugin(void *object, int32 offset, int32)
{
	MotionPlugin *p = PLUGINOFFSET(MotionPlugin, object, offset);
	if(p->history){
		rwFree(p->history->bones);
		rwFree(p->history->lastBones);
		rwFree(p->history);
	}
	p->history = nil;
	return object;
}

static void*
copyMotionPlugin(void *dst, void *src, int32 offset, int32)
{
	// the copy has been nowhere yet
	return dst;
}

void
registerMotionPlugin(void)
{
	motionOffset = Atomic::registerPlugin(sizeof(MotionPlugin), ID_MOTION,
	                                      createMotionPlugin, destroyMotionPlugin, copyMotionPlugin);
}

static bool32
sameV3d(const V3d &a, const V3d &b)
{
	return a.x == b.x && a.y == b.y && a.z == b.z;
}

// not the flags
static bool32
sameMatrix(const Matrix *a, const Matrix *b)
{
	return sameV3d(a->pos, b->pos) && sameV3d(a->right, b->right) && sameV3d(a->up, b->up) && sameV3d(a->at, b->at);
}

static bool32
takeHistory(MotionHistory *h, const DrawItem *item, DrawMotion *motion, Matrix *bones)
{
	if(h->frame != motionFrame){
		bool32 follows = h->frame+1 == motionFrame;
		h->numLast = follows ? h->numSlots : 0;
		memcpy(h->last, h->slots, h->numLast*sizeof(Matrix));
		Matrix *b = h->lastBones;
		h->lastBones = h->bones;
		h->bones = b;
		int32 max = h->maxLastBones;
		h->maxLastBones = h->maxBones;
		h->maxBones = max;
		h->numLastBones = follows ? h->numBones : 0;
		h->numSlots = 0;
		h->numBones = 0;
		h->frame = motionFrame;
	}
	// its other passes find the place it already has
	int32 i;
	for(i = 0; i < h->numSlots; i++)
		if(sameMatrix(&h->slots[i], &item->world))
			break;
	if(i == h->numSlots){
		if(i == MOTION_SLOTS)
			return 0;
		h->slots[h->numSlots++] = item->world;
	}
	if(item->bones && h->numBones == 0){
		if(h->maxBones < item->numBones){
			h->bones = rwResizeT(Matrix, h->bones, item->numBones, MEMDUR_EVENT | ID_DRIVER);
			h->maxBones = item->numBones;
		}
		memcpy(h->bones, item->bones, item->numBones*sizeof(Matrix));
		h->numBones = item->numBones;
	}
	if(i >= h->numLast)
		return 0;
	V3d move = sub(item->world.pos, h->last[i].pos);
	if(dot(move, move) > MOTION_MAX_MOVE*MOTION_MAX_MOVE)
		return 0;
	motion->bones = nil;
	if(item->bones){
		if(h->numLastBones != item->numBones)
			return 0;
		memcpy(bones, h->lastBones, item->numBones*sizeof(Matrix));
		motion->bones = bones;
	}else if(sameMatrix(&h->last[i], &item->world))
		return 0;
	motion->world = h->last[i];
	return 1;
}

bool32
takeMotion(Atomic *atomic, const DrawItem *item, DrawMotion *motion, Matrix *bones)
{
	if(!motionOn)
		return 0;
	MotionPlugin *p = PLUGINOFFSET(MotionPlugin, atomic, motionOffset);
	while(p->lock.exchange(1, std::memory_order_acquire))
		;
	if(p->history == nil){
		p->history = rwNewT(MotionHistory, 1, MEMDUR_EVENT | ID_DRIVER);
		memset((void*)p->history, 0, sizeof(MotionHistory));
	}
	bool32 moved = takeHistory(p->history, item, motion, bones);
	p->lock.store(0, std::memory_order_release);
	return moved;
}

/*
 * the items that moved, by the threads that draw them
 */

static const DrawItem *motions[MAX_MOTIONS];
static std::atomic<int32> numMotions;

void
addMotion(const DrawItem *item)
{
	int32 i = numMotions.fetch_add(1);
	if(i < MAX_MOTIONS)
		motions[i] = item;
}

void
clearMotions(void)
{
	numMotions = 0;
}

/*
 * their pass
 */

struct MotionImage
{
	VkExtent2D extent;
	VkImage image;
	VmaAllocation alloc;
	VkImageView view;
};

static MotionImage motionImage;
static VkDescriptorSetLayout motionSetLayout;
static VkDescriptorPool motionPool;
static VkDescriptorSet motionSets[VK_MAX_FRAMES];
static VkPipelineLayout motionLayout;
static VkPipeline motionPipelines[2];	// skinned too
// without the extended dynamic state the topology and the strides are the pipelines'
struct MotionVariant
{
	uint32 key[5];	// skinned, topology, strides
	VkPipeline pipeline;
};
static std::vector<MotionVariant> motionVariants;
static VkBuffer motionBuffer;
static VmaAllocation motionBufferAlloc;
static uint8 *motionData;

static void
destroyMotionImage(MotionImage *m)
{
	if(m->view)
		vkDestroyImageView(vkGlobals.device, m->view, nil);
	if(m->image)
		vmaDestroyImage(vkGlobals.allocator, m->image, m->alloc);
	memset(m, 0, sizeof(*m));
}

static void
destroyMotionImageCB(void *arg)
{
	destroyMotionImage((MotionImage*)arg);
	rwFree(arg);
}

void
closeMotion(void)
{
	VkDevice dev = vkGlobals.device;
	destroyMotionImage(&motionImage);
	for(int32 i = 0; i < 2; i++){
		if(motionPipelines[i])
			vkDestroyPipeline(dev, motionPipelines[i], nil);
		motionPipelines[i] = VK_NULL_HANDLE;
	}
	for(size_t i = 0; i < motionVariants.size(); i++)
		if(motionVariants[i].pipeline)
			vkDestroyPipeline(dev, motionVariants[i].pipeline, nil);
	motionVariants.clear();
	if(motionLayout)
		vkDestroyPipelineLayout(dev, motionLayout, nil);
	if(motionPool)
		vkDestroyDescriptorPool(dev, motionPool, nil);
	if(motionSetLayout)
		vkDestroyDescriptorSetLayout(dev, motionSetLayout, nil);
	if(motionBuffer)
		vmaDestroyBuffer(vkGlobals.allocator, motionBuffer, motionBufferAlloc);
	motionLayout = VK_NULL_HANDLE;
	motionPool = VK_NULL_HANDLE;
	motionSetLayout = VK_NULL_HANDLE;
	motionBuffer = VK_NULL_HANDLE;
	motionData = nil;
}

static bool32
makeMotionPipeline(bool32 skinned, VkPrimitiveTopology topology, const uint32 *strides, VkPipeline *pipeline)
{
	VkShaderModule vs, fs;
	if(!(skinned ? createModule(motion_skin_vert_spv, sizeof(motion_skin_vert_spv), &vs) :
	               createModule(motion_vert_spv, sizeof(motion_vert_spv), &vs)))
		return 0;
	if(!createModule(motion_frag_spv, sizeof(motion_frag_spv), &fs)){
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
	// a binding for each attribute, the same buffer from where it starts
	static const VkFormat formats[3] = { VK_FORMAT_R32G32B32_SFLOAT, VK_FORMAT_R32G32B32A32_SFLOAT, VK_FORMAT_R8G8B8A8_UINT };
	VkVertexInputBindingDescription bindings[3] = {};
	VkVertexInputAttributeDescription attribs[3] = {};
	for(int32 i = 0; i < 3; i++){
		bindings[i].binding = i;
		bindings[i].stride = strides ? strides[i] : 0;
		bindings[i].inputRate = VK_VERTEX_INPUT_RATE_VERTEX;
		attribs[i].location = i;
		attribs[i].binding = i;
		attribs[i].format = formats[i];
	}
	VkPipelineVertexInputStateCreateInfo vi = { VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO };
	vi.vertexBindingDescriptionCount = skinned ? 3 : 1;
	vi.pVertexBindingDescriptions = bindings;
	vi.vertexAttributeDescriptionCount = skinned ? 3 : 1;
	vi.pVertexAttributeDescriptions = attribs;
	VkPipelineInputAssemblyStateCreateInfo ia = { VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO };
	ia.topology = topology;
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
	att.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT;
	VkPipelineColorBlendStateCreateInfo cb = { VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO };
	cb.attachmentCount = 1;
	cb.pAttachments = &att;
	VkDynamicState dyn[4] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR,
		VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY, VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE };
	VkPipelineDynamicStateCreateInfo ds = { VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO };
	ds.dynamicStateCount = vkGlobals.extendedDynamicState ? 4 : 2;
	ds.pDynamicStates = dyn;
	VkFormat format = MOTION_FORMAT;
	VkPipelineRenderingCreateInfo ri = { VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO };
	ri.colorAttachmentCount = 1;
	ri.pColorAttachmentFormats = &format;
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
	gpi.layout = motionLayout;
	VkResult res = vkCreateGraphicsPipelines(vkGlobals.device, VK_NULL_HANDLE, 1, &gpi, nil, pipeline);
	vkDestroyShaderModule(vkGlobals.device, vs, nil);
	vkDestroyShaderModule(vkGlobals.device, fs, nil);
	if(res != VK_SUCCESS)
		*pipeline = VK_NULL_HANDLE;
	return res == VK_SUCCESS;
}

static VkPipeline
getMotionPipeline(bool32 skinned, VkPrimitiveTopology topology, const VkDeviceSize *strides)
{
	if(vkGlobals.extendedDynamicState)
		return motionPipelines[skinned ? 1 : 0];
	MotionVariant v = {};
	v.key[0] = skinned ? 1 : 0;
	v.key[1] = topology;
	for(int32 i = 0; i < (skinned ? 3 : 1); i++)
		v.key[2+i] = (uint32)strides[i];
	for(size_t i = 0; i < motionVariants.size(); i++)
		if(memcmp(motionVariants[i].key, v.key, sizeof(v.key)) == 0)
			return motionVariants[i].pipeline;
	// one that failed isn't tried again
	makeMotionPipeline(skinned, topology, &v.key[2], &v.pipeline);
	motionVariants.push_back(v);
	return v.pipeline;
}

static bool32
startMotion(void)
{
	VkDevice dev = vkGlobals.device;
	VkBufferCreateInfo binfo = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
	binfo.size = (VkDeviceSize)vkGlobals.numFrames*MOTION_BUFFER_SIZE;
	binfo.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
	binfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
	VmaAllocationCreateInfo aci = {};
	aci.usage = VMA_MEMORY_USAGE_AUTO;
	aci.flags = VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT;
	aci.requiredFlags = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
	VmaAllocationInfo ainfo;
	if(vmaCreateBuffer(vkGlobals.allocator, &binfo, &aci, &motionBuffer, &motionBufferAlloc, &ainfo) != VK_SUCCESS){
		motionBuffer = VK_NULL_HANDLE;
		return 0;
	}
	motionData = (uint8*)ainfo.pMappedData;

	VkDescriptorSetLayoutBinding binds[2] = {};
	VkDescriptorPoolSize sizes[2];
	for(int32 i = 0; i < 2; i++){
		binds[i].binding = i;
		binds[i].descriptorType = i == 0 ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER : VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
		binds[i].descriptorCount = 1;
		binds[i].stageFlags = i == 0 ? VK_SHADER_STAGE_VERTEX_BIT : VK_SHADER_STAGE_FRAGMENT_BIT;
		sizes[i].type = binds[i].descriptorType;
		sizes[i].descriptorCount = VK_MAX_FRAMES;
	}
	VkDescriptorSetLayoutCreateInfo sinfo = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
	sinfo.bindingCount = 2;
	sinfo.pBindings = binds;
	if(vkCreateDescriptorSetLayout(dev, &sinfo, nil, &motionSetLayout) != VK_SUCCESS){
		motionSetLayout = VK_NULL_HANDLE;
		return 0;
	}
	VkDescriptorPoolCreateInfo pinfo = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
	pinfo.maxSets = VK_MAX_FRAMES;
	pinfo.poolSizeCount = 2;
	pinfo.pPoolSizes = sizes;
	if(vkCreateDescriptorPool(dev, &pinfo, nil, &motionPool) != VK_SUCCESS){
		motionPool = VK_NULL_HANDLE;
		return 0;
	}
	VkDescriptorSetLayout layouts[VK_MAX_FRAMES];
	for(int32 i = 0; i < VK_MAX_FRAMES; i++)
		layouts[i] = motionSetLayout;
	VkDescriptorSetAllocateInfo dinfo = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
	dinfo.descriptorPool = motionPool;
	dinfo.descriptorSetCount = VK_MAX_FRAMES;
	dinfo.pSetLayouts = layouts;
	if(vkAllocateDescriptorSets(dev, &dinfo, motionSets) != VK_SUCCESS)
		return 0;
	VkPushConstantRange push = { VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(MotionPush) };
	VkPipelineLayoutCreateInfo linfo = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
	linfo.setLayoutCount = 1;
	linfo.pSetLayouts = &motionSetLayout;
	linfo.pushConstantRangeCount = 1;
	linfo.pPushConstantRanges = &push;
	if(vkCreatePipelineLayout(dev, &linfo, nil, &motionLayout) != VK_SUCCESS){
		motionLayout = VK_NULL_HANDLE;
		return 0;
	}
	if(!vkGlobals.extendedDynamicState)
		return 1;
	return makeMotionPipeline(0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, nil, &motionPipelines[0]) &&
		makeMotionPipeline(1, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, nil, &motionPipelines[1]);
}

static bool32
createMotionImage(MotionImage *m, VkExtent2D extent)
{
	memset(m, 0, sizeof(*m));
	VkImageCreateInfo ici = { VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
	ici.imageType = VK_IMAGE_TYPE_2D;
	ici.format = MOTION_FORMAT;
	ici.extent.width = extent.width;
	ici.extent.height = extent.height;
	ici.extent.depth = 1;
	ici.mipLevels = 1;
	ici.arrayLayers = 1;
	ici.samples = VK_SAMPLE_COUNT_1_BIT;
	ici.tiling = VK_IMAGE_TILING_OPTIMAL;
	ici.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
	VmaAllocationCreateInfo aci = {};
	aci.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
	aci.flags = VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT;
	if(vmaCreateImage(vkGlobals.allocator, &ici, &aci, &m->image, &m->alloc, nil) != VK_SUCCESS){
		m->image = VK_NULL_HANDLE;
		return 0;
	}
	VkImageViewCreateInfo vci = { VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
	vci.image = m->image;
	vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
	vci.format = ici.format;
	vci.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
	vci.subresourceRange.levelCount = 1;
	vci.subresourceRange.layerCount = 1;
	if(vkCreateImageView(vkGlobals.device, &vci, nil, &m->view) != VK_SUCCESS){
		m->view = VK_NULL_HANDLE;
		destroyMotionImage(m);
		return 0;
	}
	m->extent = extent;
	return 1;
}

VkImageView
prepareMotion(MotionPass *pass, VkImageView depth)
{
	if(motionBuffer == VK_NULL_HANDLE && !startMotion()){
		// nothing is drawn with them yet
		closeMotion();
		return VK_NULL_HANDLE;
	}
	const VkExtent2D screen = getScreenExtent();
	if(motionImage.extent.width != screen.width || motionImage.extent.height != screen.height){
		if(motionImage.image){
			MotionImage *old = rwNewT(MotionImage, 1, MEMDUR_EVENT | ID_DRIVER);
			*old = motionImage;
			deferDestroy(destroyMotionImageCB, old);
		}
		if(!createMotionImage(&motionImage, screen))
			return VK_NULL_HANDLE;
	}
	pass->image = motionImage.image;
	pass->view = motionImage.view;
	pass->frame = vkGlobals.frame;
	pass->set = motionSets[vkGlobals.frame];
	VkDescriptorBufferInfo buffer = { motionBuffer, 0, VK_WHOLE_SIZE };
	VkDescriptorImageInfo image = { getSampler(Texture::NEAREST, Texture::CLAMP, Texture::CLAMP, 1, 0),
		depth, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL };
	VkWriteDescriptorSet w[2] = {};
	for(int32 i = 0; i < 2; i++){
		w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
		w[i].dstSet = pass->set;
		w[i].dstBinding = i;
		w[i].descriptorCount = 1;
	}
	w[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
	w[0].pBufferInfo = &buffer;
	w[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
	w[1].pImageInfo = &image;
	vkUpdateDescriptorSets(vkGlobals.device, 2, w, 0, nil);
	return pass->view;
}

void
mulMatrix4(double *out, const double *a, const double *b)
{
	for(int32 c = 0; c < 4; c++)
		for(int32 r = 0; r < 4; r++){
			double sum = 0.0;
			for(int32 k = 0; k < 4; k++)
				sum += a[k*4+r]*b[c*4+k];
			out[c*4+r] = sum;
		}
}

static void
putClipMatrix(float32 *out, const double *viewProj, const Matrix *world, const V3d &pos)
{
	const V3d rows[3] = { world->right, world->up, world->at };
	double w[16], clip[16];
	for(int32 i = 0; i < 3; i++){
		w[i*4+0] = rows[i].x;
		w[i*4+1] = rows[i].y;
		w[i*4+2] = rows[i].z;
		w[i*4+3] = 0.0;
	}
	// relative to the camera, more precise
	w[12] = (double)world->pos.x - pos.x;
	w[13] = (double)world->pos.y - pos.y;
	w[14] = (double)world->pos.z - pos.z;
	w[15] = 1.0;
	mulMatrix4(clip, viewProj, w);
	for(int32 i = 0; i < 16; i++)
		out[i] = (float32)clip[i];
}

static const AttribDesc*
findAttrib(const InstanceDataHeader *header, uint32 index, uint32 format)
{
	for(int32 i = 0; i < header->numAttribs; i++)
		if(header->attribDesc[i].index == index)
			return header->attribDesc[i].format == format ? &header->attribDesc[i] : nil;
	return nil;
}

// keep in sync with motion.vert, in the shader's vec4s
struct MotionDraw
{
	float32 clip[16];
	float32 last[16];
	uint32 bones, lastBones;
	uint32 pad[2];
};

static void
drawMotion(VkCommandBuffer cmd, const MotionPass *pass, const DrawItem *item, uint32 *used, VkPipeline *bound)
{
	InstanceDataHeaderVk *header = getVkHeader(item->header);
	const DrawMotion *last = item->last;
	bool32 skinned = last->bones != nil;
	const AttribDesc *attribs[3] = { findAttrib(header, ATTRIB_POS, VK_FORMAT_R32G32B32_SFLOAT), nil, nil };
	if(skinned){
		attribs[1] = findAttrib(header, ATTRIB_WEIGHTS, VK_FORMAT_R32G32B32A32_SFLOAT);
		attribs[2] = findAttrib(header, ATTRIB_INDICES, VK_FORMAT_R8G8B8A8_UINT);
	}
	int32 numAttribs = skinned ? 3 : 1;
	VkBuffer buffers[3];
	VkDeviceSize offsets[3], strides[3];
	for(int32 i = 0; i < numAttribs; i++){
		if(attribs[i] == nil)
			return;
		buffers[i] = header->vbo.buffer;
		offsets[i] = header->vbo.offset + attribs[i]->offset;
		strides[i] = attribs[i]->stride;
	}
	VkPipeline pipeline = getMotionPipeline(skinned, (VkPrimitiveTopology)header->primType, strides);
	if(pipeline == VK_NULL_HANDLE)
		return;
	uint32 bonesSize = skinned ? item->numBones*sizeof(Matrix) : 0;
	uint32 size = sizeof(MotionDraw) + 2*bonesSize;
	if(header->vbo.buffer == VK_NULL_HANDLE || header->ibo.buffer == VK_NULL_HANDLE || *used + size > MOTION_BUFFER_SIZE)
		return;
	uint32 at = pass->frame*MOTION_BUFFER_SIZE + *used;
	*used += size;

	MotionDraw d;
	putClipMatrix(d.clip, pass->viewProj, &item->world, pass->pos);
	putClipMatrix(d.last, pass->lastViewProj, &last->world, pass->lastPos);
	d.bones = (at + sizeof(MotionDraw))/16;
	d.lastBones = d.bones + bonesSize/16;
	d.pad[0] = d.pad[1] = 0;
	memcpy(motionData + at, &d, sizeof(d));
	if(skinned){
		memcpy(motionData + at + sizeof(d), item->bones, bonesSize);
		memcpy(motionData + at + sizeof(d) + bonesSize, last->bones, bonesSize);
	}

	if(*bound != pipeline){
		*bound = pipeline;
		vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
	}
	if(vkGlobals.extendedDynamicState){
		vkCmdSetPrimitiveTopology(cmd, (VkPrimitiveTopology)header->primType);
		vkCmdBindVertexBuffers2(cmd, 0, numAttribs, buffers, offsets, nil, strides);
	}else
		vkCmdBindVertexBuffers(cmd, 0, numAttribs, buffers, offsets);
	vkCmdBindIndexBuffer(cmd, header->ibo.buffer, header->ibo.offset, VK_INDEX_TYPE_UINT16);
	// optimisation: a list's meshes follow each other, they're one draw
	if(header->primType == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST)
		vkCmdDrawIndexed(cmd, header->totalNumIndex, 1, 0, 0, at/16);
	else
		for(uint32 i = 0; i < header->numMeshes; i++)
			vkCmdDrawIndexed(cmd, header->inst[i].numIndex, 1, header->inst[i].offset/2, 0, at/16);
}

static void
motionBarrier(VkCommandBuffer cmd, VkImage image, VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess,
	VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess, VkImageLayout oldLayout, VkImageLayout newLayout)
{
	VkImageMemoryBarrier2 b = { VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2 };
	b.srcStageMask = srcStage;
	b.srcAccessMask = srcAccess;
	b.dstStageMask = dstStage;
	b.dstAccessMask = dstAccess;
	b.oldLayout = oldLayout;
	b.newLayout = newLayout;
	b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	b.image = image;
	b.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
	b.subresourceRange.levelCount = 1;
	b.subresourceRange.layerCount = 1;
	VkDependencyInfo dep = { VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
	dep.imageMemoryBarrierCount = 1;
	dep.pImageMemoryBarriers = &b;
	vkCmdPipelineBarrier2(cmd, &dep);
}

void
recordMotion(VkCommandBuffer cmd, const MotionPass *pass)
{
	ZoneScopedN("vk recordMotion");
	motionBarrier(cmd, pass->image, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, 0,
		VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
		VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
	VkRect2D area = { { 0, 0 }, { (uint32)pass->push.rect[2], (uint32)pass->push.rect[3] } };
	VkRenderingAttachmentInfo color = { VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
	color.imageView = pass->view;
	color.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
	color.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
	color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
	color.clearValue.color.float32[0] = MOTION_NONE;
	VkRenderingInfo info = { VK_STRUCTURE_TYPE_RENDERING_INFO };
	info.renderArea = area;
	info.layerCount = 1;
	info.colorAttachmentCount = 1;
	info.pColorAttachments = &color;
	vkCmdBeginRendering(cmd, &info);
	int32 n = numMotions;
	if(n > MAX_MOTIONS)
		n = MAX_MOTIONS;
	if(n > 0){
		VkViewport vp = { 0.0f, 0.0f, (float)area.extent.width, (float)area.extent.height, 0.0f, 1.0f };
		vkCmdSetViewport(cmd, 0, 1, &vp);
		vkCmdSetScissor(cmd, 0, 1, &area);
		vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, motionLayout, 0, 1, &pass->set, 0, nil);
		vkCmdPushConstants(cmd, motionLayout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0,
			sizeof(pass->push), &pass->push);
		uint32 used = 0;
		VkPipeline bound = VK_NULL_HANDLE;
		for(int32 i = 0; i < n; i++)
			drawMotion(cmd, pass, motions[i], &used, &bound);
	}
	vkCmdEndRendering(cmd);
	motionBarrier(cmd, pass->image, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
		VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
		VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
}

}
}

#endif
