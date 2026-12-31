#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
#include <mutex>
#include <vector>
#include <unordered_map>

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
#include "vkcompat.h"

#define PLUGIN_ID 0

namespace rw {
namespace vk {

// volk's, ours call them
static PFN_vkGetDeviceProcAddr realGetDeviceProcAddr;
static PFN_vkCreateShaderModule realCreateShaderModule;
static PFN_vkCreateGraphicsPipelines realCreateGraphicsPipelines;
static PFN_vkCreateImageView realCreateImageView;
static PFN_vkDestroyImageView realDestroyImageView;

/*
 * synchronization2
 */

static VkPipelineStageFlags
oldStages(VkPipelineStageFlags2 s)
{
	VkPipelineStageFlags o = (VkPipelineStageFlags)s;
	if(s & (VK_PIPELINE_STAGE_2_COPY_BIT | VK_PIPELINE_STAGE_2_RESOLVE_BIT |
	        VK_PIPELINE_STAGE_2_BLIT_BIT | VK_PIPELINE_STAGE_2_CLEAR_BIT))
		o |= VK_PIPELINE_STAGE_TRANSFER_BIT;
	if(s & (VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT | VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT))
		o |= VK_PIPELINE_STAGE_VERTEX_INPUT_BIT;
	assert(!(s & VK_PIPELINE_STAGE_2_PRE_RASTERIZATION_SHADERS_BIT));
	return o;
}

static VkAccessFlags
oldAccess(VkAccessFlags2 a)
{
	VkAccessFlags o = (VkAccessFlags)a;
	if(a & (VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT))
		o |= VK_ACCESS_SHADER_READ_BIT;
	if(a & VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT)
		o |= VK_ACCESS_SHADER_WRITE_BIT;
	return o;
}

// all barriers of a call get the stages of all of them
static VKAPI_ATTR void VKAPI_CALL
cmdPipelineBarrier2(VkCommandBuffer cmd, const VkDependencyInfo *dep)
{
	static thread_local std::vector<VkMemoryBarrier> mem;
	static thread_local std::vector<VkBufferMemoryBarrier> buf;
	static thread_local std::vector<VkImageMemoryBarrier> img;
	mem.clear();
	buf.clear();
	img.clear();
	VkPipelineStageFlags src = 0, dst = 0;
	for(uint32 i = 0; i < dep->memoryBarrierCount; i++){
		const VkMemoryBarrier2 *b = &dep->pMemoryBarriers[i];
		src |= oldStages(b->srcStageMask);
		dst |= oldStages(b->dstStageMask);
		VkMemoryBarrier o = { VK_STRUCTURE_TYPE_MEMORY_BARRIER };
		o.srcAccessMask = oldAccess(b->srcAccessMask);
		o.dstAccessMask = oldAccess(b->dstAccessMask);
		mem.push_back(o);
	}
	for(uint32 i = 0; i < dep->bufferMemoryBarrierCount; i++){
		const VkBufferMemoryBarrier2 *b = &dep->pBufferMemoryBarriers[i];
		src |= oldStages(b->srcStageMask);
		dst |= oldStages(b->dstStageMask);
		VkBufferMemoryBarrier o = { VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER };
		o.srcAccessMask = oldAccess(b->srcAccessMask);
		o.dstAccessMask = oldAccess(b->dstAccessMask);
		o.srcQueueFamilyIndex = b->srcQueueFamilyIndex;
		o.dstQueueFamilyIndex = b->dstQueueFamilyIndex;
		o.buffer = b->buffer;
		o.offset = b->offset;
		o.size = b->size;
		buf.push_back(o);
	}
	for(uint32 i = 0; i < dep->imageMemoryBarrierCount; i++){
		const VkImageMemoryBarrier2 *b = &dep->pImageMemoryBarriers[i];
		src |= oldStages(b->srcStageMask);
		dst |= oldStages(b->dstStageMask);
		VkImageMemoryBarrier o = { VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER };
		o.srcAccessMask = oldAccess(b->srcAccessMask);
		o.dstAccessMask = oldAccess(b->dstAccessMask);
		o.oldLayout = b->oldLayout;
		o.newLayout = b->newLayout;
		o.srcQueueFamilyIndex = b->srcQueueFamilyIndex;
		o.dstQueueFamilyIndex = b->dstQueueFamilyIndex;
		o.image = b->image;
		o.subresourceRange = b->subresourceRange;
		img.push_back(o);
	}
	// no stage is new too
	if(src == 0)
		src = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
	if(dst == 0)
		dst = VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT;
	vkCmdPipelineBarrier(cmd, src, dst, dep->dependencyFlags, (uint32)mem.size(), mem.data(),
		(uint32)buf.size(), buf.data(), (uint32)img.size(), img.data());
}

static VKAPI_ATTR void VKAPI_CALL
cmdWriteTimestamp2(VkCommandBuffer cmd, VkPipelineStageFlags2 stage, VkQueryPool pool, uint32 query)
{
	vkCmdWriteTimestamp(cmd, (VkPipelineStageFlagBits)oldStages(stage), pool, query);
}

static VKAPI_ATTR VkResult VKAPI_CALL
queueSubmit2(VkQueue queue, uint32 count, const VkSubmitInfo2 *infos, VkFence fence)
{
	enum { MAX_SUBMIT = 8 };
	if(count == 0)
		return vkQueueSubmit(queue, 0, nil, fence);
	for(uint32 n = 0; n < count; n++){
		const VkSubmitInfo2 *si = &infos[n];
		VkSemaphore waits[MAX_SUBMIT], signals[MAX_SUBMIT];
		VkPipelineStageFlags stages[MAX_SUBMIT];
		VkCommandBuffer cmds[MAX_SUBMIT];
		assert(si->pNext == nil && si->waitSemaphoreInfoCount <= MAX_SUBMIT &&
			si->signalSemaphoreInfoCount <= MAX_SUBMIT && si->commandBufferInfoCount <= MAX_SUBMIT);
		for(uint32 i = 0; i < si->waitSemaphoreInfoCount; i++){
			waits[i] = si->pWaitSemaphoreInfos[i].semaphore;
			stages[i] = oldStages(si->pWaitSemaphoreInfos[i].stageMask);
		}
		for(uint32 i = 0; i < si->signalSemaphoreInfoCount; i++)
			signals[i] = si->pSignalSemaphoreInfos[i].semaphore;
		for(uint32 i = 0; i < si->commandBufferInfoCount; i++)
			cmds[i] = si->pCommandBufferInfos[i].commandBuffer;
		VkSubmitInfo o = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
		o.waitSemaphoreCount = si->waitSemaphoreInfoCount;
		o.pWaitSemaphores = waits;
		o.pWaitDstStageMask = stages;
		o.commandBufferCount = si->commandBufferInfoCount;
		o.pCommandBuffers = cmds;
		o.signalSemaphoreCount = si->signalSemaphoreInfoCount;
		o.pSignalSemaphores = signals;
		VkResult res = vkQueueSubmit(queue, 1, &o, n == count-1 ? fence : VK_NULL_HANDLE);
		if(res != VK_SUCCESS)
			return res;
	}
	return VK_SUCCESS;
}

/*
 * dynamic rendering: render passes and framebuffers, made when first begun
 */

enum { MAX_PASS_COLORS = 2, MAX_PASS_VIEWS = 2*MAX_PASS_COLORS + 1 };

// compared as memory. an attachment that isn't there has no format
struct PassKey
{
	uint32 numColors;
	VkAttachmentDescription colors[MAX_PASS_COLORS];
	VkAttachmentDescription resolves[MAX_PASS_COLORS];
	VkAttachmentDescription depth;
};

struct Pass
{
	PassKey key;
	VkRenderPass pass;
};

struct Framebuffer
{
	VkRenderPass pass;
	uint32 numViews;
	VkImageView views[MAX_PASS_VIEWS];
	uint32 width, height;
	VkFramebuffer fb;
};

struct ViewInfo
{
	VkFormat format;
	VkSampleCountFlagBits samples;
	bool32 inFramebuffer;
};

// the present, the recording and the main thread
static std::mutex passLock;
static std::vector<Pass> passes;
static std::vector<Framebuffer> framebuffers;
static std::unordered_map<uint64, ViewInfo> passViews;

static bool32
hasStencil(VkFormat f)
{
	return f == VK_FORMAT_D16_UNORM_S8_UINT || f == VK_FORMAT_D24_UNORM_S8_UINT || f == VK_FORMAT_D32_SFLOAT_S8_UINT;
}

static void
setAttachment(VkAttachmentDescription *d, VkFormat format, VkSampleCountFlagBits samples, VkImageLayout layout)
{
	d->format = format;
	d->samples = samples;
	d->loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
	d->storeOp = VK_ATTACHMENT_STORE_OP_STORE;
	d->stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
	d->stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
	// the barriers around it do the transitions
	d->initialLayout = layout;
	d->finalLayout = layout;
}

// with the lock
static VkRenderPass
findPass(const PassKey *key)
{
	for(size_t i = 0; i < passes.size(); i++)
		if(memcmp(&passes[i].key, key, sizeof(*key)) == 0)
			return passes[i].pass;

	VkAttachmentDescription descs[MAX_PASS_VIEWS];
	VkAttachmentReference colors[MAX_PASS_COLORS], resolves[MAX_PASS_COLORS], depth;
	uint32 n = 0;
	bool32 resolved = 0;
	auto add = [&](const VkAttachmentDescription *d, VkAttachmentReference *ref){
		ref->attachment = VK_ATTACHMENT_UNUSED;
		ref->layout = VK_IMAGE_LAYOUT_UNDEFINED;
		if(d->format == VK_FORMAT_UNDEFINED)
			return;
		ref->attachment = n;
		ref->layout = d->initialLayout;
		descs[n++] = *d;
	};
	for(uint32 i = 0; i < key->numColors; i++){
		add(&key->colors[i], &colors[i]);
		add(&key->resolves[i], &resolves[i]);
		if(resolves[i].attachment != VK_ATTACHMENT_UNUSED)
			resolved = 1;
	}
	add(&key->depth, &depth);

	VkSubpassDescription sub = {};
	sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
	sub.colorAttachmentCount = key->numColors;
	sub.pColorAttachments = colors;
	sub.pResolveAttachments = resolved ? resolves : nil;
	sub.pDepthStencilAttachment = depth.attachment != VK_ATTACHMENT_UNUSED ? &depth : nil;
	VkRenderPassCreateInfo info = { VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO };
	info.attachmentCount = n;
	info.pAttachments = descs;
	info.subpassCount = 1;
	info.pSubpasses = &sub;
	Pass p;
	p.key = *key;
	if(vkCreateRenderPass(vkGlobals.device, &info, nil, &p.pass) != VK_SUCCESS){
		RWERROR((ERR_GENERAL, "vkCreateRenderPass failed"));
		return VK_NULL_HANDLE;
	}
	passes.push_back(p);
	return p.pass;
}

// with the lock
static VkFramebuffer
findFramebuffer(const Framebuffer *key)
{
	for(size_t i = 0; i < framebuffers.size(); i++){
		const Framebuffer *f = &framebuffers[i];
		if(f->pass == key->pass && f->width == key->width && f->height == key->height &&
		   f->numViews == key->numViews && memcmp(f->views, key->views, key->numViews*sizeof(*key->views)) == 0)
			return f->fb;
	}
	VkFramebufferCreateInfo info = { VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO };
	info.renderPass = key->pass;
	info.attachmentCount = key->numViews;
	info.pAttachments = key->views;
	info.width = key->width;
	info.height = key->height;
	info.layers = 1;
	Framebuffer f = *key;
	if(vkCreateFramebuffer(vkGlobals.device, &info, nil, &f.fb) != VK_SUCCESS){
		RWERROR((ERR_GENERAL, "vkCreateFramebuffer failed"));
		return VK_NULL_HANDLE;
	}
	for(uint32 i = 0; i < f.numViews; i++)
		passViews[(uint64)f.views[i]].inFramebuffer = 1;
	framebuffers.push_back(f);
	return f.fb;
}

// the open pass only reads its depth, a pass is recorded by one thread
static thread_local bool32 depthReadOnly;

// around such a pass: its store counts as a write, the barriers of who began it don't know
static void
depthStoreBarrier(VkCommandBuffer cmd)
{
	const VkPipelineStageFlags tests = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
	VkMemoryBarrier mem = { VK_STRUCTURE_TYPE_MEMORY_BARRIER };
	mem.srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
	mem.dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
		VK_ACCESS_SHADER_READ_BIT;
	vkCmdPipelineBarrier(cmd, tests, tests | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
		0, 1, &mem, 0, nil, 0, nil);
}

static VKAPI_ATTR void VKAPI_CALL
cmdBeginRendering(VkCommandBuffer cmd, const VkRenderingInfo *info)
{
	assert(info->colorAttachmentCount <= MAX_PASS_COLORS && info->layerCount == 1 && info->flags == 0);
	PassKey key;
	memset(&key, 0, sizeof(key));
	Framebuffer fb = {};
	VkClearValue clears[MAX_PASS_VIEWS] = {};
	VkRenderPassBeginInfo begin = { VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO };
	{
		std::lock_guard<std::mutex> l(passLock);
		auto add = [&](VkAttachmentDescription *d, VkImageView view, VkImageLayout layout, const VkClearValue *clear){
			auto v = passViews.find((uint64)view);
			assert(v != passViews.end());
			setAttachment(d, v->second.format, v->second.samples, layout);
			clears[fb.numViews] = *clear;
			fb.views[fb.numViews++] = view;
		};
		key.numColors = info->colorAttachmentCount;
		for(uint32 i = 0; i < info->colorAttachmentCount; i++){
			const VkRenderingAttachmentInfo *a = &info->pColorAttachments[i];
			if(a->imageView == VK_NULL_HANDLE)
				continue;
			add(&key.colors[i], a->imageView, a->imageLayout, &a->clearValue);
			key.colors[i].loadOp = a->loadOp;
			key.colors[i].storeOp = a->storeOp;
			if(a->resolveMode != VK_RESOLVE_MODE_NONE){
				add(&key.resolves[i], a->resolveImageView, a->resolveImageLayout, &a->clearValue);
				key.resolves[i].loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
			}
		}
		const VkRenderingAttachmentInfo *d = info->pDepthAttachment, *s = info->pStencilAttachment;
		const VkRenderingAttachmentInfo *ds = d ? d : s;
		if(ds && ds->imageView != VK_NULL_HANDLE){
			// render passes of 1.1 don't resolve it, depthResolveMax is off
			assert(ds->resolveMode == VK_RESOLVE_MODE_NONE);
			VkClearValue clear = ds->clearValue;
			if(s)
				clear.depthStencil.stencil = s->clearValue.depthStencil.stencil;
			add(&key.depth, ds->imageView, ds->imageLayout, &clear);
			// not storing is new, what's only read stays as it is with a store too
			auto store = [](VkAttachmentStoreOp op){
				return op == VK_ATTACHMENT_STORE_OP_NONE ? VK_ATTACHMENT_STORE_OP_STORE : op;
			};
			if(d){
				key.depth.loadOp = d->loadOp;
				key.depth.storeOp = store(d->storeOp);
			}
			if(hasStencil(key.depth.format)){
				key.depth.stencilLoadOp = s ? s->loadOp : VK_ATTACHMENT_LOAD_OP_LOAD;
				key.depth.stencilStoreOp = s ? store(s->storeOp) : VK_ATTACHMENT_STORE_OP_STORE;
			}
		}
		fb.pass = findPass(&key);
		fb.width = info->renderArea.offset.x + info->renderArea.extent.width;
		fb.height = info->renderArea.offset.y + info->renderArea.extent.height;
		begin.renderPass = fb.pass;
		begin.framebuffer = findFramebuffer(&fb);
	}
	depthReadOnly = key.depth.initialLayout == VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
	if(depthReadOnly)
		depthStoreBarrier(cmd);
	begin.renderArea = info->renderArea;
	begin.clearValueCount = fb.numViews;
	begin.pClearValues = clears;
	vkCmdBeginRenderPass(cmd, &begin, VK_SUBPASS_CONTENTS_INLINE);
}

static VKAPI_ATTR void VKAPI_CALL
cmdEndRendering(VkCommandBuffer cmd)
{
	vkCmdEndRenderPass(cmd);
	if(depthReadOnly)
		depthStoreBarrier(cmd);
}

void
compatAddView(VkImageView view, VkFormat format, VkSampleCountFlagBits samples)
{
	if(vkGlobals.dynamicRendering)
		return;
	std::lock_guard<std::mutex> l(passLock);
	ViewInfo v = { format, samples, 0 };
	passViews[(uint64)view] = v;
}

static VKAPI_ATTR VkResult VKAPI_CALL
createImageView(VkDevice device, const VkImageViewCreateInfo *info, const VkAllocationCallbacks *cb, VkImageView *view)
{
	VkResult res = realCreateImageView(device, info, cb, view);
	// compressed ones aren't drawn to
	if(res != VK_SUCCESS || (info->format >= VK_FORMAT_BC1_RGB_UNORM_BLOCK && info->format <= VK_FORMAT_ETC2_R8G8B8A8_SRGB_BLOCK))
		return res;
	bool32 msaa = info->image == vkGlobals.msaaColor || info->image == vkGlobals.msaaDepth;
	compatAddView(*view, info->format, msaa ? (VkSampleCountFlagBits)vkGlobals.msaaSamples : VK_SAMPLE_COUNT_1_BIT);
	return res;
}

static VKAPI_ATTR void VKAPI_CALL
destroyImageView(VkDevice device, VkImageView view, const VkAllocationCallbacks *cb)
{
	{
		std::lock_guard<std::mutex> l(passLock);
		auto v = passViews.find((uint64)view);
		if(v != passViews.end()){
			// no frame uses it any more, so none uses its framebuffers
			for(size_t i = 0; v->second.inFramebuffer && i < framebuffers.size();){
				Framebuffer *f = &framebuffers[i];
				uint32 j = 0;
				while(j < f->numViews && f->views[j] != view)
					j++;
				if(j == f->numViews){
					i++;
					continue;
				}
				vkDestroyFramebuffer(device, f->fb, nil);
				*f = framebuffers.back();
				framebuffers.pop_back();
			}
			passViews.erase(v);
		}
	}
	realDestroyImageView(device, view, cb);
}

// a pass the pipeline's formats are compatible with, the load and store ops and the layouts don't matter
static VkRenderPass
pipelinePass(const VkPipelineRenderingCreateInfo *r, VkSampleCountFlagBits samples)
{
	assert(r->colorAttachmentCount <= MAX_PASS_COLORS && r->viewMask == 0);
	PassKey key;
	memset(&key, 0, sizeof(key));
	key.numColors = r->colorAttachmentCount;
	for(uint32 i = 0; i < r->colorAttachmentCount; i++)
		if(r->pColorAttachmentFormats[i] != VK_FORMAT_UNDEFINED)
			setAttachment(&key.colors[i], r->pColorAttachmentFormats[i], samples, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
	VkFormat depth = r->depthAttachmentFormat != VK_FORMAT_UNDEFINED ? r->depthAttachmentFormat : r->stencilAttachmentFormat;
	if(depth != VK_FORMAT_UNDEFINED){
		setAttachment(&key.depth, depth, samples, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
		if(hasStencil(depth)){
			key.depth.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
			key.depth.stencilStoreOp = VK_ATTACHMENT_STORE_OP_STORE;
		}
	}
	std::lock_guard<std::mutex> l(passLock);
	return findPass(&key);
}

static VKAPI_ATTR VkResult VKAPI_CALL
createGraphicsPipelines(VkDevice device, VkPipelineCache cache, uint32 count, const VkGraphicsPipelineCreateInfo *infos,
	const VkAllocationCallbacks *cb, VkPipeline *pipelines)
{
	assert(count == 1);
	VkGraphicsPipelineCreateInfo info = infos[0];
	const VkPipelineRenderingCreateInfo *r = (const VkPipelineRenderingCreateInfo*)info.pNext;
	if(r && r->sType == VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO){
		info.pNext = r->pNext;
		info.renderPass = pipelinePass(r, info.pMultisampleState->rasterizationSamples);
		info.subpass = 0;
		if(info.renderPass == VK_NULL_HANDLE)
			return VK_ERROR_INITIALIZATION_FAILED;
	}
	return realCreateGraphicsPipelines(device, cache, 1, &info, cb, pipelines);
}

/*
 * shader demote to helper invocation: the shaders' discards are demotes, a kill does without the extension
 */

static VKAPI_ATTR VkResult VKAPI_CALL
createShaderModule(VkDevice device, const VkShaderModuleCreateInfo *info, const VkAllocationCallbacks *cb, VkShaderModule *module)
{
	enum {
		OP_EXTENSION = 10, OP_CAPABILITY = 17, OP_FUNCTION_END = 56, OP_LABEL = 248, OP_KILL = 252, OP_DEMOTE = 5380,
		CAP_DEMOTE = 5379
	};
	static const char demoteExt[] = "SPV_EXT_demote_to_helper_invocation";
	const uint32 *code = info->pCode;
	size_t size = info->codeSize/4;
	std::vector<uint32> out(code, code + 5);
	bool32 demotes = 0, dead = 0;
	for(size_t i = 5; i < size;){
		uint32 op = code[i] & 0xFFFF, len = code[i]>>16;
		if(len == 0 || i + len > size)
			return VK_ERROR_INITIALIZATION_FAILED;
		// a kill ends its block
		if(op == OP_LABEL || op == OP_FUNCTION_END)
			dead = 0;
		bool32 drop = dead || (op == OP_CAPABILITY && code[i+1] == CAP_DEMOTE) ||
			(op == OP_EXTENSION && len > 1 && strncmp((const char*)&code[i+1], demoteExt, (len-1)*4) == 0);
		if(!dead && op == OP_DEMOTE){
			out.push_back(1<<16 | OP_KILL);
			demotes = dead = 1;
		}else if(!drop)
			out.insert(out.end(), code + i, code + i + len);
		i += len;
	}
	if(!demotes)
		return realCreateShaderModule(device, info, cb, module);
	VkShaderModuleCreateInfo ci = *info;
	ci.pCode = out.data();
	ci.codeSize = out.size()*4;
	return realCreateShaderModule(device, &ci, cb, module);
}

// for who loads the functions itself, imgui
static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
getDeviceProcAddr(VkDevice device, const char *name)
{
	if(strcmp(name, "vkCmdBeginRendering") == 0)
		return (PFN_vkVoidFunction)vkCmdBeginRendering;
	if(strcmp(name, "vkCmdEndRendering") == 0)
		return (PFN_vkVoidFunction)vkCmdEndRendering;
	return realGetDeviceProcAddr(device, name);
}

void
openCompat(void)
{
	// core functions newer than the device aren't there by their own names
	if(vkGlobals.apiVersion < VK_API_VERSION_1_2){
		vkGetBufferDeviceAddress = vkGetBufferDeviceAddressKHR;
		vkCmdDrawIndexedIndirectCount = vkCmdDrawIndexedIndirectCountKHR;
	}
	if(vkGlobals.apiVersion >= VK_API_VERSION_1_3)
		return;
	if(vkGlobals.extendedDynamicState){
		vkCmdSetCullMode = vkCmdSetCullModeEXT;
		vkCmdSetFrontFace = vkCmdSetFrontFaceEXT;
		vkCmdSetPrimitiveTopology = vkCmdSetPrimitiveTopologyEXT;
		vkCmdBindVertexBuffers2 = vkCmdBindVertexBuffers2EXT;
		vkCmdSetDepthTestEnable = vkCmdSetDepthTestEnableEXT;
		vkCmdSetDepthWriteEnable = vkCmdSetDepthWriteEnableEXT;
		vkCmdSetDepthCompareOp = vkCmdSetDepthCompareOpEXT;
		vkCmdSetStencilTestEnable = vkCmdSetStencilTestEnableEXT;
		vkCmdSetStencilOp = vkCmdSetStencilOpEXT;
	}
	if(vkGlobals.synchronization2){
		vkCmdPipelineBarrier2 = vkCmdPipelineBarrier2KHR;
		vkCmdWriteTimestamp2 = vkCmdWriteTimestamp2KHR;
		vkQueueSubmit2 = vkQueueSubmit2KHR;
	}else{
		vkCmdPipelineBarrier2 = cmdPipelineBarrier2;
		vkCmdWriteTimestamp2 = cmdWriteTimestamp2;
		vkQueueSubmit2 = queueSubmit2;
	}
	if(vkGlobals.dynamicRendering){
		vkCmdBeginRendering = vkCmdBeginRenderingKHR;
		vkCmdEndRendering = vkCmdEndRenderingKHR;
	}else{
		vkCmdBeginRendering = cmdBeginRendering;
		vkCmdEndRendering = cmdEndRendering;
		realCreateImageView = vkCreateImageView;
		vkCreateImageView = createImageView;
		realDestroyImageView = vkDestroyImageView;
		vkDestroyImageView = destroyImageView;
		realCreateGraphicsPipelines = vkCreateGraphicsPipelines;
		vkCreateGraphicsPipelines = createGraphicsPipelines;
	}
	if(!vkGlobals.demote){
		realCreateShaderModule = vkCreateShaderModule;
		vkCreateShaderModule = createShaderModule;
	}
	// loaded again with the instance
	realGetDeviceProcAddr = vkGetDeviceProcAddr;
	vkGetDeviceProcAddr = getDeviceProcAddr;
}

void
closeCompat(void)
{
	for(size_t i = 0; i < framebuffers.size(); i++)
		vkDestroyFramebuffer(vkGlobals.device, framebuffers[i].fb, nil);
	framebuffers.clear();
	for(size_t i = 0; i < passes.size(); i++)
		vkDestroyRenderPass(vkGlobals.device, passes[i].pass, nil);
	passes.clear();
	passViews.clear();
	if(realGetDeviceProcAddr)
		vkGetDeviceProcAddr = realGetDeviceProcAddr;
	realGetDeviceProcAddr = nil;
}

}
}

#endif
