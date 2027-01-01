#include <stdio.h>
#include <stdlib.h>
#include <string.h>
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
#include "vkdevice.h"
#include "vkstream.h"
#include "vkraster.h"
#include "vkstate.h"
#include "vktarget.h"
#include "vkscene.h"
#include "vkrt.h"
#include "vkcmaa.h"
#include "vkprofile.h"
#include <tracy/Tracy.hpp>

#define PLUGIN_ID ID_DRIVER

namespace rw {
namespace vk {

#include "shaders/spv/cmaa2_edges_comp.spv.inc"
#include "shaders/spv/cmaa2_shapes_comp.spv.inc"
#include "shaders/spv/cmaa2_vert.spv.inc"
#include "shaders/spv/cmaa2_frag.spv.inc"

// a compute pass finds the edges, another one the shapes they make, as many groups of it as there are candidates, and
// what they blend is drawn over the picture as points of 2x2 pixels

// keep in sync with cmaa2.glsl
enum {
	CMAA_COLOR,
	CMAA_EDGES,
	CMAA_CONTROL,
	CMAA_CANDIDATES,
	CMAA_QUADS,
	CMAA_ITEMS,
	CMAA_HEADS,
	NUM_CMAA_BINDINGS,

	NUM_CMAA_BUFFERS = 4,	// from CMAA_CONTROL
	NUM_CMAA_IMAGES = 2
};
static const int32 cmaaImageBindings[NUM_CMAA_IMAGES] = { CMAA_EDGES, CMAA_HEADS };

// cmaa2_edges.comp's push constant, by CmaaQuality: the original's medium, high and ultra
static const float32 cmaaThresholds[NUM_CMAA_QUALITIES] = { 0.10f, 0.07f, 0.05f };

struct CmaaControl
{
	VkDispatchIndirectCommand shapes;
	uint32 numCandidates;
	VkDrawIndirectCommand quads;
	uint32 numItems;
};

// pixels of the edges' group without its outer ring, cmaa2_edges.comp's GROUP_SIZE
#define CMAA_GROUP_PIXELS ((16-2)*2)
// an edges' group is 256 invocations
#define CMAA_MAX_INVOCATIONS 256
// the candidates and the quads are packed in 16 bits a coordinate
#define CMAA_MAX_SIZE 65535

// what's as big as the picture
struct CmaaTarget
{
	VkExtent2D extent;
	VkImage images[NUM_CMAA_IMAGES];
	VmaAllocation imageAllocs[NUM_CMAA_IMAGES];
	VkImageView views[NUM_CMAA_IMAGES];
	VkBuffer buffer;	// the CMAA_CONTROL to CMAA_ITEMS ones
	VmaAllocation bufferAlloc;
	VkDeviceSize offsets[NUM_CMAA_BUFFERS];
	VkDeviceSize sizes[NUM_CMAA_BUFFERS];
};

static CmaaTarget cmaaTarget;
static VkDescriptorSetLayout cmaaSetLayout;
static VkDescriptorPool cmaaPool;
static VkDescriptorSet cmaaSets[VK_MAX_FRAMES];
static VkPipelineLayout cmaaEdgesLayout, cmaaShapesLayout, cmaaDrawLayout;
static VkPipeline cmaaEdgesPipeline, cmaaShapesPipeline, cmaaDrawPipeline;
static VkFormat cmaaDrawFormat;
static bool32 cmaaFailed;
static uint32 cmaaFrame;	// vkGlobals.frameIndex+1 of the last one

bool32
cmaaSupported(void)
{
	const VkPhysicalDeviceLimits *l = &vkGlobals.props.limits;
	return vkGlobals.device && !cmaaFailed && vkGlobals.largePoints && vkGlobals.swapchainSampled &&
		l->maxComputeWorkGroupInvocations >= CMAA_MAX_INVOCATIONS;
}

static void
destroyCmaaTarget(CmaaTarget *t)
{
	for(int32 i = 0; i < NUM_CMAA_IMAGES; i++){
		if(t->views[i])
			vkDestroyImageView(vkGlobals.device, t->views[i], nil);
		if(t->images[i])
			vmaDestroyImage(vkGlobals.allocator, t->images[i], t->imageAllocs[i]);
	}
	if(t->buffer)
		vmaDestroyBuffer(vkGlobals.allocator, t->buffer, t->bufferAlloc);
	memset(t, 0, sizeof(*t));
}

static void
destroyCmaaTargetCB(void *arg)
{
	destroyCmaaTarget((CmaaTarget*)arg);
	rwFree(arg);
}

static void
destroyCmaaPipelineCB(void *arg)
{
	vkDestroyPipeline(vkGlobals.device, (VkPipeline)arg, nil);
}

void
closeCmaa(void)
{
	VkDevice dev = vkGlobals.device;
	destroyCmaaTarget(&cmaaTarget);
	VkPipeline *pipelines[] = { &cmaaEdgesPipeline, &cmaaShapesPipeline, &cmaaDrawPipeline };
	VkPipelineLayout *layouts[] = { &cmaaEdgesLayout, &cmaaShapesLayout, &cmaaDrawLayout };
	for(int32 i = 0; i < nelem(pipelines); i++){
		if(*pipelines[i])
			vkDestroyPipeline(dev, *pipelines[i], nil);
		if(*layouts[i])
			vkDestroyPipelineLayout(dev, *layouts[i], nil);
		*pipelines[i] = VK_NULL_HANDLE;
		*layouts[i] = VK_NULL_HANDLE;
	}
	if(cmaaPool)
		vkDestroyDescriptorPool(dev, cmaaPool, nil);
	if(cmaaSetLayout)
		vkDestroyDescriptorSetLayout(dev, cmaaSetLayout, nil);
	cmaaPool = VK_NULL_HANDLE;
	cmaaSetLayout = VK_NULL_HANDLE;
	cmaaFailed = 0;
	cmaaFrame = 0;
}

static VkDescriptorType
bindingType(int32 i)
{
	if(i == CMAA_COLOR)
		return VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
	return i == CMAA_EDGES || i == CMAA_HEADS ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
}

static bool32
startCmaa(void)
{
	VkDevice dev = vkGlobals.device;
	VkDescriptorSetLayoutBinding binds[NUM_CMAA_BINDINGS] = {};
	VkDescriptorPoolSize sizes[NUM_CMAA_BINDINGS];
	for(int32 i = 0; i < NUM_CMAA_BINDINGS; i++){
		binds[i].binding = i;
		binds[i].descriptorType = bindingType(i);
		binds[i].descriptorCount = 1;
		binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
		sizes[i].type = binds[i].descriptorType;
		sizes[i].descriptorCount = VK_MAX_FRAMES;
	}
	binds[CMAA_QUADS].stageFlags |= VK_SHADER_STAGE_VERTEX_BIT;
	binds[CMAA_HEADS].stageFlags |= VK_SHADER_STAGE_VERTEX_BIT;
	binds[CMAA_ITEMS].stageFlags |= VK_SHADER_STAGE_FRAGMENT_BIT;
	VkDescriptorSetLayoutCreateInfo sinfo = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
	sinfo.bindingCount = NUM_CMAA_BINDINGS;
	sinfo.pBindings = binds;
	if(vkCreateDescriptorSetLayout(dev, &sinfo, nil, &cmaaSetLayout) != VK_SUCCESS){
		cmaaSetLayout = VK_NULL_HANDLE;
		return 0;
	}
	VkDescriptorPoolCreateInfo pinfo = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
	pinfo.maxSets = VK_MAX_FRAMES;
	pinfo.poolSizeCount = NUM_CMAA_BINDINGS;
	pinfo.pPoolSizes = sizes;
	if(vkCreateDescriptorPool(dev, &pinfo, nil, &cmaaPool) != VK_SUCCESS){
		cmaaPool = VK_NULL_HANDLE;
		return 0;
	}
	VkDescriptorSetLayout layouts[VK_MAX_FRAMES];
	for(int32 i = 0; i < VK_MAX_FRAMES; i++)
		layouts[i] = cmaaSetLayout;
	VkDescriptorSetAllocateInfo ainfo = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
	ainfo.descriptorPool = cmaaPool;
	ainfo.descriptorSetCount = VK_MAX_FRAMES;
	ainfo.pSetLayouts = layouts;
	if(vkAllocateDescriptorSets(dev, &ainfo, cmaaSets) != VK_SUCCESS)
		return 0;
	VkPushConstantRange push = { VK_SHADER_STAGE_VERTEX_BIT, 0, 2*sizeof(float32) };
	VkPipelineLayoutCreateInfo linfo = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
	linfo.setLayoutCount = 1;
	linfo.pSetLayouts = &cmaaSetLayout;
	linfo.pushConstantRangeCount = 1;
	linfo.pPushConstantRanges = &push;
	if(vkCreatePipelineLayout(dev, &linfo, nil, &cmaaDrawLayout) != VK_SUCCESS){
		cmaaDrawLayout = VK_NULL_HANDLE;
		return 0;
	}
	// the same push constant for both, their layouts share the bound set
	return createComputePipeline(cmaa2_edges_comp_spv, sizeof(cmaa2_edges_comp_spv), sizeof(float32),
	                             cmaaSetLayout, &cmaaEdgesLayout, &cmaaEdgesPipeline) &&
	       createComputePipeline(cmaa2_shapes_comp_spv, sizeof(cmaa2_shapes_comp_spv), sizeof(float32),
	                             cmaaSetLayout, &cmaaShapesLayout, &cmaaShapesPipeline);
}

static bool32
makeDrawPipeline(void)
{
	if(cmaaDrawPipeline && cmaaDrawFormat == vkGlobals.colorFormat)
		return 1;
	if(cmaaDrawPipeline)
		deferDestroy(destroyCmaaPipelineCB, (void*)cmaaDrawPipeline);
	cmaaDrawPipeline = VK_NULL_HANDLE;
	cmaaDrawFormat = vkGlobals.colorFormat;

	VkShaderModule vs, fs;
	if(!createModule(cmaa2_vert_spv, sizeof(cmaa2_vert_spv), &vs))
		return 0;
	if(!createModule(cmaa2_frag_spv, sizeof(cmaa2_frag_spv), &fs)){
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
	ia.topology = VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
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
	gpi.layout = cmaaDrawLayout;
	VkResult res = vkCreateGraphicsPipelines(vkGlobals.device, VK_NULL_HANDLE, 1, &gpi, nil, &cmaaDrawPipeline);
	vkDestroyShaderModule(vkGlobals.device, vs, nil);
	vkDestroyShaderModule(vkGlobals.device, fs, nil);
	if(res != VK_SUCCESS)
		cmaaDrawPipeline = VK_NULL_HANDLE;
	return res == VK_SUCCESS;
}

static bool32
createCmaaTarget(CmaaTarget *t, VkExtent2D extent)
{
	memset(t, 0, sizeof(*t));
	t->extent = extent;
	for(int32 i = 0; i < NUM_CMAA_IMAGES; i++){
		VkImageCreateInfo ici = { VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
		ici.imageType = VK_IMAGE_TYPE_2D;
		ici.format = VK_FORMAT_R32_UINT;
		ici.extent.width = (extent.width+1)/2;
		ici.extent.height = (extent.height+1)/2;
		ici.extent.depth = 1;
		ici.mipLevels = 1;
		ici.arrayLayers = 1;
		ici.samples = VK_SAMPLE_COUNT_1_BIT;
		ici.tiling = VK_IMAGE_TILING_OPTIMAL;
		ici.usage = VK_IMAGE_USAGE_STORAGE_BIT;
		VmaAllocationCreateInfo aci = {};
		aci.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
		aci.flags = VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT;
		if(vmaCreateImage(vkGlobals.allocator, &ici, &aci, &t->images[i], &t->imageAllocs[i], nil) != VK_SUCCESS){
			t->images[i] = VK_NULL_HANDLE;
			destroyCmaaTarget(t);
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
			destroyCmaaTarget(t);
			return 0;
		}
	}
	// the original's sizes, what doesn't fit isn't smoothed
	VkDeviceSize pixels = (VkDeviceSize)extent.width*extent.height;
	t->sizes[CMAA_CONTROL-CMAA_CONTROL] = sizeof(CmaaControl);
	t->sizes[CMAA_CANDIDATES-CMAA_CONTROL] = (pixels/4 + 1)*sizeof(uint32);
	t->sizes[CMAA_QUADS-CMAA_CONTROL] = (pixels/6 + 1)*sizeof(uint32);
	t->sizes[CMAA_ITEMS-CMAA_CONTROL] = (pixels/2 + 1)*2*sizeof(uint32);
	VkDeviceSize align = vkGlobals.props.limits.minStorageBufferOffsetAlignment;
	VkBufferCreateInfo binfo = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
	for(int32 i = 0; i < NUM_CMAA_BUFFERS; i++){
		t->offsets[i] = binfo.size;
		binfo.size = (binfo.size + t->sizes[i] + align-1) & ~(align-1);
	}
	binfo.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
	binfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
	VmaAllocationCreateInfo ainfo = {};
	ainfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
	if(vmaCreateBuffer(vkGlobals.allocator, &binfo, &ainfo, &t->buffer, &t->bufferAlloc, nil) != VK_SUCCESS){
		t->buffer = VK_NULL_HANDLE;
		destroyCmaaTarget(t);
		return 0;
	}
	return 1;
}

static void
writeCmaaSet(VkDescriptorSet set)
{
	const CmaaTarget *t = &cmaaTarget;
	VkDescriptorImageInfo images[1 + NUM_CMAA_IMAGES] = {};
	VkDescriptorBufferInfo buffers[NUM_CMAA_BUFFERS];
	VkWriteDescriptorSet w[NUM_CMAA_BINDINGS] = {};
	for(int32 i = 0; i < NUM_CMAA_BINDINGS; i++){
		w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
		w[i].dstSet = set;
		w[i].dstBinding = i;
		w[i].descriptorCount = 1;
		w[i].descriptorType = bindingType(i);
	}
	images[0].sampler = getSampler(Texture::NEAREST, Texture::CLAMP, Texture::CLAMP, 1, 0);
	images[0].imageView = getSwapchainView();
	images[0].imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	w[CMAA_COLOR].pImageInfo = &images[0];
	for(int32 i = 0; i < NUM_CMAA_IMAGES; i++){
		images[1+i].imageView = t->views[i];
		images[1+i].imageLayout = VK_IMAGE_LAYOUT_GENERAL;
		w[cmaaImageBindings[i]].pImageInfo = &images[1+i];
	}
	for(int32 i = 0; i < NUM_CMAA_BUFFERS; i++){
		buffers[i].buffer = t->buffer;
		buffers[i].offset = t->offsets[i];
		buffers[i].range = t->sizes[i];
		w[CMAA_CONTROL+i].pBufferInfo = &buffers[i];
	}
	vkUpdateDescriptorSets(vkGlobals.device, NUM_CMAA_BINDINGS, w, 0, nil);
}

struct CmaaRecord
{
	CmaaTarget target;
	bool32 fresh;	// the images have no layout yet
	float32 threshold;
	VkImageView colorView;
	VkDescriptorSet set;
	VkPipeline drawPipeline;
};

static void
recordCmaaShapes(VkCommandBuffer cmd, const void *data)
{
	const CmaaRecord *r = (const CmaaRecord*)data;
	const CmaaTarget *t = &r->target;
	const VkPipelineStageFlags2 compute = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
	const VkAccessFlags2 storage = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
	if(r->fresh)
		for(int32 i = 0; i < NUM_CMAA_IMAGES; i++)
			transitionImage(cmd, t->images[i], VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
	// the last frame's are done with them
	memoryBarrier(cmd, compute | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
		VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
		compute | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, storage | VK_ACCESS_2_TRANSFER_WRITE_BIT);
	CmaaControl control = {};
	control.shapes.y = control.shapes.z = 1;
	control.quads.instanceCount = 1;
	vkCmdUpdateBuffer(cmd, t->buffer, t->offsets[0], sizeof(control), &control);
	memoryBarrier(cmd, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, compute, storage);

	vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cmaaEdgesLayout, 0, 1, &r->set, 0, nil);
	vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cmaaEdgesPipeline);
	vkCmdPushConstants(cmd, cmaaEdgesLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(r->threshold), &r->threshold);
	vkCmdDispatch(cmd, (t->extent.width + CMAA_GROUP_PIXELS-1)/CMAA_GROUP_PIXELS,
		(t->extent.height + CMAA_GROUP_PIXELS-1)/CMAA_GROUP_PIXELS, 1);
	memoryBarrier(cmd, compute, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
		compute | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT, storage | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);
	vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cmaaShapesPipeline);
	vkCmdDispatchIndirect(cmd, t->buffer, t->offsets[0] + offsetof(CmaaControl, shapes));
	memoryBarrier(cmd, compute, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
		VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
		VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
}

static void
recordCmaaDraw(VkCommandBuffer cmd, const void *data)
{
	const CmaaRecord *r = (const CmaaRecord*)data;
	const CmaaTarget *t = &r->target;
	VkRenderingAttachmentInfo color = { VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO };
	color.imageView = r->colorView;
	color.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
	color.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
	color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
	VkRenderingInfo info = { VK_STRUCTURE_TYPE_RENDERING_INFO };
	info.renderArea.extent = t->extent;
	info.layerCount = 1;
	info.colorAttachmentCount = 1;
	info.pColorAttachments = &color;
	vkCmdBeginRendering(cmd, &info);
	VkViewport vp = { 0.0f, 0.0f, (float)t->extent.width, (float)t->extent.height, 0.0f, 1.0f };
	VkRect2D scissor = { { 0, 0 }, t->extent };
	vkCmdSetViewport(cmd, 0, 1, &vp);
	vkCmdSetScissor(cmd, 0, 1, &scissor);
	vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, r->drawPipeline);
	vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, cmaaDrawLayout, 0, 1, &r->set, 0, nil);
	float32 size[2] = { vp.width, vp.height };
	vkCmdPushConstants(cmd, cmaaDrawLayout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(size), size);
	vkCmdDrawIndirect(cmd, t->buffer, t->offsets[0] + offsetof(CmaaControl, quads), 1, sizeof(VkDrawIndirectCommand));
	vkCmdEndRendering(cmd);
}

void
cmaa(int32 quality)
{
	assert(quality >= 0 && quality < NUM_CMAA_QUALITIES);
	const VkExtent2D screen = getScreenExtent();
	if(!vkGlobals.frameStarted || !cmaaSupported() || screen.width > CMAA_MAX_SIZE || screen.height > CMAA_MAX_SIZE)
		return;
	// a frame has one set
	if(cmaaFrame == vkGlobals.frameIndex+1)
		return;
	ZoneScopedN("cmaa");
	if(cmaaSetLayout == VK_NULL_HANDLE && !startCmaa() || !makeDrawPipeline()){
		RWERROR((ERR_GENERAL, "cmaa setup failed"));
		// the frames before are still drawn with it
		deviceWaitIdle();
		closeCmaa();
		cmaaFailed = 1;
		return;
	}
	CmaaRecord rec;
	rec.threshold = cmaaThresholds[quality];
	rec.fresh = cmaaTarget.extent.width != screen.width || cmaaTarget.extent.height != screen.height;
	if(rec.fresh){
		if(cmaaTarget.buffer){
			CmaaTarget *old = rwNewT(CmaaTarget, 1, MEMDUR_EVENT | ID_DRIVER);
			*old = cmaaTarget;
			deferDestroy(destroyCmaaTargetCB, old);
		}
		// no memory for it now, maybe the next frame
		if(!createCmaaTarget(&cmaaTarget, screen))
			return;
	}
	const VkPipelineStageFlags2 readers = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
	if(!beginColorReadPass(readers)){
		// they stay without a layout
		if(rec.fresh)
			destroyCmaaTarget(&cmaaTarget);
		return;
	}
	cmaaFrame = vkGlobals.frameIndex+1;
	rec.target = cmaaTarget;
	rec.colorView = getSwapchainView();
	rec.set = cmaaSets[vkGlobals.frame];
	rec.drawPipeline = cmaaDrawPipeline;
	writeCmaaSet(rec.set);
#ifdef TRACY_ENABLE
	static const char zoneName[] = "cmaa";
	streamZoneBegin(zoneName, sizeof(zoneName)-1);
#endif
	streamCall(recordCmaaShapes, &rec, sizeof(rec));
	endColorReadPass(readers);
	streamCall(recordCmaaDraw, &rec, sizeof(rec));
#ifdef TRACY_ENABLE
	streamZoneEnd();
#endif
	dirtyCmdState();
}

}
}

#endif
