#include <stdio.h>
#include <stdlib.h>
#include <assert.h>

#include "rwbase.h"
#include "rwerror.h"
#include "rwplg.h"
#include "rwpipeline.h"
#include "rwobjects.h"
#include "rwengine.h"

#define PLUGIN_ID ID_FRAMELIST

namespace rw {

std::atomic<int32> Frame::numAllocated;

PluginList Frame::s_plglist(sizeof(Frame));
static void *frameOpen(void *object, int32 offset, int32 size) { engine->frameDirtyList.init(); return object; }
static void *frameClose(void *object, int32 offset, int32 size) { return object; }

void
Frame::registerModule(void)
{
	Engine::registerPlugin(0, ID_FRAMEMODULE, frameOpen, frameClose);
}

Frame*
Frame::create(void)
{
	Frame *f = (Frame*)rwMalloc(s_plglist.size, MEMDUR_EVENT | ID_FRAMELIST);
	if(f == nil){
		RWERROR((ERR_ALLOC, s_plglist.size));
		return nil;
	}
	numAllocated++;
	f->object.init(Frame::ID, 0);
	f->objectList.init();
	f->child = nil;
	f->next = nil;
	f->root = f;
	f->matrix.setIdentity();
	f->ltm.setIdentity();
	s_plglist.construct(f);
	return f;
}

Frame*
Frame::cloneHierarchy(void)
{
	Frame *frame = this->cloneAndLink();
	this->purgeClone();
	return frame;
}
void
Frame::destroy(void)
{
	FORLIST(lnk, this->objectList)
		ObjectWithFrame::fromFrame(lnk)->setFrame(nil);
	s_plglist.destruct(this);
	if(this->getParent())
		this->removeChild();
	if(this->object.privateFlags & Frame::HIERARCHYSYNC)
		this->inDirtyList.remove();
	Frame *next;
	for(Frame *f = this->child; f; f = next){
		next = f->next;
		f->object.parent = nil;
		f->next = nil;
		// orphaned children become roots, root must not point at us
		f->setHierarchyRoot(f);
		f->updateObjects();
	}
	rwFree(this);
	numAllocated--;
}

void
Frame::destroyHierarchy(void)
{
	Frame *next;
	for(Frame *child = this->child; child; child = next){
		next = child->next;
		child->destroyHierarchy();
	}
	assert(this->objectList.isEmpty());
	s_plglist.destruct(this);
	if(this->object.privateFlags & Frame::HIERARCHYSYNC)
		this->inDirtyList.remove();
	rwFree(this);
}

Frame*
Frame::addChild(Frame *child, bool32 append)
{
	Frame *c;
	if(child->getParent())
		child->removeChild();
	if(append){
		if(this->child == nil)
			this->child = child;
		else{
			for(c = this->child; c->next; c = c->next);
			c->next = child;
		}
		child->next = nil;
	}else{
		child->next = this->child;
		this->child = child;
	}
	child->object.parent = this;
	// as rw's rwSetHierarchyRoot: the whole subtree gets the parent's root, not the parent
	child->setHierarchyRoot(this->root);
	this->subtreeHasObjects();
	// If the child was a root, remove from dirty list
	if(child->object.privateFlags & Frame::HIERARCHYSYNC){
		child->inDirtyList.remove();
		child->object.privateFlags &= ~Frame::HIERARCHYSYNC;
	}
	// as rw's RwFrameAddChild: the child's subtree is dirtied, not the parent's
	child->updateObjects();
	return this;
}

Frame*
Frame::removeChild(void)
{
	Frame *parent = this->getParent();
	Frame *child = parent->child;
	if(child == this)
		parent->child = this->next;
	else{
		while(child->next != this)
			child = child->next;
		child->next = this->next;
	}
	this->object.parent = this->next = nil;
	// give the hierarchy a new root
	this->setHierarchyRoot(this);
	this->updateObjects();
	return this;
}

Frame*
Frame::forAllChildren(Callback cb, void *data)
{
	Frame *next;
	for(Frame *f = this->child; f; f = next){
		next = f->next;
		if(cb(f, data) == nil)
			return this;
	}
	return this;
}

static Frame*
countCB(Frame *f, void *count)
{
	(*(int32*)count)++;
	f->forAllChildren(countCB, count);
	return f;
}

int32
Frame::count(void)
{
	int32 count = 1;
	this->forAllChildren(countCB, (void*)&count);
	return count;
}

/*
 * Synching is a bit complicated. If anything in the hierarchy is not synched,
 * the root of the hierarchy is marked with the HIERARCHYSYNC flags.
 * Every unsynched frame is marked with the SUBTREESYNC flags.
 * If the LTM is not synched, the LTM flags are set.
 * If attached objects need synching, the OBJ flags are set.
 *
 * optimisation: most of a skinned model's frames, and many of a car's, have no
 * objects on them or below and nobody asks for their LTMs. Synching finds these
 * subtrees, flags all their frames SUBTREENOOBJ and leaves them unsynched, so with
 * the hierarchy's flags clear only such a frame's LTM can still be out of date.
 */

/* Objects may come to this frame or below, synching has to look there again */
void
Frame::subtreeHasObjects(void)
{
	for(Frame *f = this; f; f = f->getParent())
		f->object.privateFlags &= ~Frame::SUBTREENOOBJ;
}

/* Synch objects, and LTMs if they aren't clean, in a hierarchy.
 * Returns whether there are any objects */
static bool32
syncRecurse(Frame *frame, uint8 hierarchyFlags)
{
	bool32 anyObjects = 0;
	for(; frame; frame = frame->next){
		// If frame is dirty or any parent was dirty, update LTM
		uint8 accum = hierarchyFlags | (frame->object.privateFlags & Frame::SUBTREESYNCLTM);
		if(frame->object.privateFlags & Frame::SUBTREENOOBJ){
			frame->object.privateFlags |= accum;
			continue;
		}
		if(accum)
			Matrix::mult(&frame->ltm, &frame->matrix,
			             &frame->getParent()->ltm);
		frame->object.privateFlags &= ~Frame::SUBTREESYNC;
		// Synch attached objects
		FORLIST(lnk, frame->objectList)
			ObjectWithFrame::fromFrame(lnk)->sync();
		// And synch all children
		bool32 hasObjects = syncRecurse(frame->child, accum);
		if(hasObjects || !frame->objectList.isEmpty())
			anyObjects = 1;
		else
			frame->object.privateFlags |= Frame::SUBTREENOOBJ;
	}
	return anyObjects;
}

/* Synch the LTMs from the root down to this frame, the children they
 * leave behind are dirty themselves then */
static void
syncPath(Frame *frame)
{
	Frame *parent = frame->getParent();
	if(parent)
		syncPath(parent);
	if((frame->object.privateFlags & Frame::SUBTREESYNCLTM) == 0)
		return;
	if(parent)
		Matrix::mult(&frame->ltm, &frame->matrix, &parent->ltm);
	else
		frame->ltm = frame->matrix;
	frame->object.privateFlags &= ~Frame::SUBTREESYNCLTM;
	for(Frame *child = frame->child; child; child = child->next)
		child->object.privateFlags |= Frame::SUBTREESYNCLTM;
}

Matrix*
Frame::getLTM(void)
{
	if(this->root->object.privateFlags & Frame::HIERARCHYSYNCLTM ||
	   this->object.privateFlags & Frame::SUBTREENOOBJ)
		syncPath(this);
	return &this->ltm;
}

static thread_local bool32 syncsAtOnce;

void
Frame::syncAtOnce(bool32 on)
{
	syncsAtOnce = on;
}

static void
syncRoot(Frame *frame)
{
	uint8 dirty = frame->object.privateFlags & Frame::SUBTREESYNCLTM;
	// Sync root's LTM
	if(dirty)
		frame->ltm = frame->matrix;
	frame->object.privateFlags &= ~Frame::SUBTREESYNC;
	// Synch attached objects
	FORLIST(lnk, frame->objectList)
		ObjectWithFrame::fromFrame(lnk)->sync();
	// ...and children
	syncRecurse(frame->child, dirty);
	// all clean now
	frame->object.privateFlags &= ~Frame::HIERARCHYSYNC;
}

/* Synch all dirty frames; LTMs and objects */
void
Frame::syncDirty(void)
{
	Frame *frame;
	FORLIST(lnk, engine->frameDirtyList){
		frame = LLLinkGetData(lnk, Frame, inDirtyList);
		syncRoot(frame);
	}
	engine->frameDirtyList.init();
}

/* Synch this frame's hierarchy if it's dirty */
void
Frame::syncHierarchy(void)
{
	if((this->root->object.privateFlags & HIERARCHYSYNC) == 0)
		return;
	this->root->inDirtyList.remove();
	syncRoot(this->root);
}

void
Frame::rotate(const V3d *axis, float32 angle, CombineOp op)
{
	this->matrix.rotate(axis, angle, op);
	updateObjects();
}

void
Frame::rotate(const Quat *q, CombineOp op)
{
	this->matrix.rotate(*q, op);
	updateObjects();
}

void
Frame::translate(const V3d *trans, CombineOp op)
{
	this->matrix.translate(trans, op);
	updateObjects();
}

void
Frame::scale(const V3d *scl, CombineOp op)
{
	this->matrix.scale(scl, op);
	updateObjects();
}

void
Frame::transform(const Matrix *mat, CombineOp op)
{
	this->matrix.transform(mat, op);
	updateObjects();
}

void
Frame::updateObjects(void)
{
	// one the main thread has in its list stays there, getLTM does with that
	if(syncsAtOnce && (this->root->object.privateFlags & HIERARCHYSYNC) == 0){
		this->object.privateFlags |= SUBTREESYNC;
		syncRoot(this->root);
		return;
	}
	// Mark root as dirty and insert into dirty list if necessary
	if((this->root->object.privateFlags & HIERARCHYSYNC) == 0)
		engine->frameDirtyList.add(&this->root->inDirtyList);
	this->root->object.privateFlags |= HIERARCHYSYNC;
	// Mark subtree as dirty as well
	this->object.privateFlags |= SUBTREESYNC;
}

/* As updateObjects, the LTMs stay valid: another thread may be reading them */
void
Frame::updateAttached(void)
{
	if(syncsAtOnce && (this->root->object.privateFlags & HIERARCHYSYNC) == 0){
		this->object.privateFlags |= SUBTREESYNCOBJ;
		syncRoot(this->root);
		return;
	}
	if((this->root->object.privateFlags & HIERARCHYSYNC) == 0)
		engine->frameDirtyList.add(&this->root->inDirtyList);
	this->root->object.privateFlags |= HIERARCHYSYNCOBJ;
	this->object.privateFlags |= SUBTREESYNCOBJ;
}

void
Frame::setHierarchyRoot(Frame *root)
{
	this->root = root;
	for(Frame *child = this->child; child; child = child->next)
		child->setHierarchyRoot(root);
}

static Frame*
cloneRecurse(Frame *old, Frame *newroot)
{
	Frame *frame = Frame::create();
	if(newroot == nil)
		newroot = frame;
	frame->object.copy(&old->object);
	frame->matrix = old->matrix;
	frame->root = newroot;
	old->root = frame;	// Remember cloned frame
	for(Frame *child = old->child; child; child = child->next){
		Frame *clonedchild = cloneRecurse(child, newroot);
		clonedchild->next = frame->child;
		frame->child = clonedchild;
		clonedchild->object.parent = frame;
	}
	Frame::s_plglist.copy(frame, old);
	return frame;
}

// Clone a frame hierarchy. Link cloned frames into Frame::root of the originals.
Frame*
Frame::cloneAndLink(void)
{
	Frame *newhier = cloneRecurse(this, nil);
	if(newhier){
		// frame is not in dirty list so important to get this flag right
		newhier->object.privateFlags &= ~HIERARCHYSYNC;
		newhier->updateObjects();
	}
	return newhier;
}

// Remove links to cloned frames from hierarchy.
void
Frame::purgeClone(void)
{
	Frame *parent = this->getParent();
	this->setHierarchyRoot(parent ? parent->root : this);
}

struct FrameStreamData
{
	V3d right, up, at, pos;
	int32 parent;
	int32 matflag;
};

FrameList_*
FrameList_::streamRead(Stream *stream)
{
	FrameStreamData buf;
	this->numFrames = 0;
	this->frames = nil;
	if(!findChunk(stream, ID_STRUCT, nil, nil)){
		RWERROR((ERR_CHUNK, "STRUCT"));
		return nil;
	}
	this->numFrames = stream->readI32();
	this->frames = (Frame**)rwMalloc(this->numFrames*sizeof(Frame*), MEMDUR_EVENT | ID_FRAMELIST);
	if(this->frames == nil){
		RWERROR((ERR_ALLOC, this->numFrames*sizeof(Frame*)));
		return nil;
	}
	for(int32 i = 0; i < this->numFrames; i++){
		Frame *f;
		stream->read32(&buf, sizeof(buf));
		this->frames[i] = f = Frame::create();
		if(f == nil){
			// TODO: clean up frames?
			rwFree(this->frames);
			this->frames = nil;
			return nil;
		}
		f->matrix.right = buf.right;
		f->matrix.up = buf.up;
		f->matrix.at = buf.at;
		f->matrix.pos = buf.pos;
		f->matrix.optimize();
		// RW always removes identity flag
		f->matrix.flags &= ~Matrix::IDENTITY;
		if(buf.parent >= 0)
			this->frames[buf.parent]->addChild(f, rw::streamAppendFrames);
	}
	for(int32 i = 0; i < this->numFrames; i++)
		Frame::s_plglist.streamRead(stream, this->frames[i]);
	return this;
}

void
FrameList_::streamWrite(Stream *stream)
{
	FrameStreamData buf;

	int size = 0, structsize = 0;
	structsize = 4 + this->numFrames*sizeof(FrameStreamData);
	size += 12 + structsize;
	for(int32 i = 0; i < this->numFrames; i++)
		size += 12 + Frame::s_plglist.streamGetSize(this->frames[i]);

	writeChunkHeader(stream, ID_FRAMELIST, size);
	writeChunkHeader(stream, ID_STRUCT, structsize);
	stream->writeU32(this->numFrames);
	for(int32 i = 0; i < this->numFrames; i++){
		Frame *f = this->frames[i];
		buf.right = f->matrix.right;
		buf.up = f->matrix.up;
		buf.at = f->matrix.at;
		buf.pos = f->matrix.pos;
		buf.parent = findPointer(f->getParent(), (void**)this->frames,
		                         this->numFrames);
		buf.matflag = 0; //f->matflag;
		stream->write32(&buf, sizeof(buf));
	}
	for(int32 i = 0; i < this->numFrames; i++)
		Frame::s_plglist.streamWrite(stream, this->frames[i]);
}

static Frame*
sizeCB(Frame *f, void *size)
{
	*(int32*)size += Frame::s_plglist.streamGetSize(f);
	f->forAllChildren(sizeCB, size);
	return f;
}

uint32
FrameList_::streamGetSize(Frame *f)
{
	int32 numFrames = f->count();
	uint32 size = 12 + 12 + 4 + numFrames*(sizeof(FrameStreamData)+12);
	sizeCB(f, (void*)&size);
	return size;
}

Frame**
makeFrameList(Frame *frame, Frame **flist)
{
	*flist++ = frame;
	if(frame->next)
		flist = makeFrameList(frame->next, flist);
	if(frame->child)
		flist = makeFrameList(frame->child, flist);
	return flist;
}

}
