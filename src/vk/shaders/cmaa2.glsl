///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// Copyright (c) 2018, Intel Corporation
//
// Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with
// the License. You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on
// an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
// specific language governing permissions and limitations under the License.
///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

// Conservative Morphological Anti-Aliasing 2.3 by Filip Strugar and Adam T Lake,
// https://github.com/GameTechDev/CMAA2, the licence is in cmaa2.LICENSE.txt

// changed for librw, see vkcmaa.cpp: glsl, only the single sampled path and its default options. the colours are gamma
// ones and stay it, as the game blends. the edges are packed 2x2 pixels a texel, the counters are the indirect
// arguments themselves, the blended pixels are drawn (cmaa2.vert, cmaa2.frag) in place of written by a compute shader,
// nothing is read or written out of the image or the buffers

// keep in sync with vkcmaa.cpp
#ifndef READER
layout(set = 0, binding = 0) uniform sampler2D u_color;
layout(set = 0, binding = 1, r32ui) uniform uimage2D u_edges;	// 4 bits a pixel, 2x2 pixels a texel
layout(set = 0, binding = 2, std430) buffer Control {
	uint u_groups[3];	// cmaa2_shapes.comp's vkCmdDispatchIndirect
	uint u_numCandidates;
	uint u_numQuads, u_numInstances, u_firstQuad, u_firstInstance;	// cmaa2.vert's vkCmdDrawIndirect
	uint u_numItems;
};
layout(set = 0, binding = 3, std430) buffer Candidates { uint u_candidates[]; };
#define ACCESS
#else
// a graphics stage only reads, and it draws on the colour
#define ACCESS readonly
#endif
layout(set = 0, binding = 4, std430) ACCESS buffer Quads { uint u_quads[]; };	// 2x2 pixels with something to blend
layout(set = 0, binding = 5, std430) ACCESS buffer Items { uvec2 u_items[]; };	// the next one of the quad, a colour
layout(set = 0, binding = 6, r32ui) uniform ACCESS uimage2D u_heads;	// the quads' first items

const uint NO_ITEM = 0xFFFFFFFFu;
const uint ITEM_INDEX_MASK = (1u<<26) - 1u;
const uint SHAPE_GROUP_SIZE = 128;

#ifndef READER
vec3
LoadColor(ivec2 p)
{
	return texelFetch(u_color, clamp(p, ivec2(0), textureSize(u_color, 0) - 1), 0).rgb;
}
#endif

// the blended colours until they're drawn
uint
PackColor(vec3 c)
{
	uvec3 i = uvec3(clamp(c, 0.0, 1.0)*vec3(2047.0, 2047.0, 1023.0) + 0.5);
	return i.r | i.g<<11 | i.b<<22;
}

vec3
UnpackColor(uint c)
{
	return vec3(c & 0x7FFu, c>>11 & 0x7FFu, c>>22)/vec3(2047.0, 2047.0, 1023.0);
}
