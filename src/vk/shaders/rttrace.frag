#version 460
#extension GL_EXT_ray_query : require
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_nonuniform_qualifier : require
#extension GL_GOOGLE_include_directive : require

// the sun's shadow at half resolution, one ray per 2x2 block of the camera's depth: from its nearest pixel or,
// in a checkerboard, its farthest, so both sides of an edge get traced. r is how lit it is, g the distance from
// the camera that rtshadow.frag upsamples by

layout(set = 0, binding = 0) uniform accelerationStructureEXT u_tlas;
#include "rtcommon.glsl"

// the geometries of instances with alpha tested casters, from the instance's custom index on.
// keep in sync with RtAlphaGeometry
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer Words { uint w[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer Floats { float f[]; };
struct AlphaGeometry
{
	Words indices;	// 16 bit triangle list
	Floats vertices;
	uint stride;	// in floats
	uint uvOffset;
	uint texture;	// in u_textures, ~0 for none
	float lod;	// the small mip that's tested
};
layout(set = 0, binding = 2, std430) readonly buffer Geometries { AlphaGeometry u_geometries[]; };
layout(set = 0, binding = 4) uniform sampler u_alphaSampler;
layout(set = 1, binding = 0) uniform texture2D u_textures[];

layout(location = 0) out vec2 fragData;

const float SKY = 60000.0;

bool
Inside(ivec2 p)
{
	return all(greaterThanEqual(p, u_rect.xy)) && all(lessThan(p, u_rect.xy + u_rect.zw));
}

// the surface's tangent along a screen axis, from the neighbour on the same surface: the one closer in depth.
// across an edge the other one belongs to what's behind or in front
vec3
Tangent(ivec2 px, vec3 pos, float depth, ivec2 axis)
{
	float a = Inside(px + axis) ? Depth(px + axis) : 2.0;
	float b = Inside(px - axis) ? Depth(px - axis) : 2.0;
	if(abs(a - depth) <= abs(b - depth))
		return Position(px + axis, a) - pos;
	return pos - Position(px - axis, b);
}

uint
Index(Words b, uint i)
{
	uint w = b.w[i >> 1];
	return (i & 1u) != 0u ? w >> 16 : w & 0xFFFFu;
}

vec2
Uv(AlphaGeometry g, uint v)
{
	uint o = v*g.stride + g.uvOffset;
	return vec2(g.vertices.f[o], g.vertices.f[o + 1u]);
}

// the texel where the ray hit the triangle keeps it
bool
AlphaKeeps(uint geometry, uint tri, vec2 b)
{
	AlphaGeometry g = u_geometries[geometry];
	if(g.texture == 0xFFFFFFFFu)
		return true;
	vec2 uv = Uv(g, Index(g.indices, tri*3u))*(1.0 - b.x - b.y) +
		Uv(g, Index(g.indices, tri*3u + 1u))*b.x +
		Uv(g, Index(g.indices, tri*3u + 2u))*b.y;
	return textureLod(sampler2D(u_textures[nonuniformEXT(g.texture)], u_alphaSampler), uv, g.lod).a >= 0.5;
}

void
main(void)
{
	ivec2 block = ivec2(gl_FragCoord.xy);
	ivec2 base = u_rect.xy + block*2;
	ivec2 last = u_rect.xy + u_rect.zw - 1;
	bool far = ((block.x ^ block.y) & 1) != 0;
	// the sky only when all of it is
	ivec2 px = base;
	float depth = far ? -1.0 : 2.0;
	for(int i = 0; i < 4; i++){
		ivec2 p = min(base + ivec2(i & 1, i >> 1), last);
		float d = Depth(p);
		if(d < 1.0 && (far ? d > depth : d < depth)){
			depth = d;
			px = p;
		}
	}
	if(depth < 0.0 || depth > 1.0){
		fragData = vec2(1.0, SKY);
		return;
	}

	vec3 pos = Position(px, depth);
	float dist = length(pos);
	vec3 n = cross(Tangent(px, pos, depth, ivec2(1, 0)), Tangent(px, pos, depth, ivec2(0, 1)));
	float len = length(n);
	if(len == 0.0){
		fragData = vec2(1.0, dist);
		return;
	}
	n /= len;
	// towards the camera
	if(dot(n, pos) > 0.0)
		n = -n;

	// how much of the traced shadow shows: none on faces turned away from the sun, their lighting has them dark
	// already. it comes in with the light at grazing angles, where the normal is least sure, and goes before
	// the casters' range ends, past which casters are missing
	float amount = smoothstep(0.0, 0.15, dot(n, u_sun.xyz));
	float range = u_camPos.w > 0.0 ? u_camPos.w : 1000.0;
	amount *= 1.0 - smoothstep(0.8*range, range, dist);
	float lit = 1.0;
	if(amount > 0.0){
		// the depth buffer is coarser further away, so is the offset
		float bias = 0.02 + 0.002*dist;
		rayQueryEXT rq;
		rayQueryInitializeEXT(rq, u_tlas, gl_RayFlagsTerminateOnFirstHitEXT, 0xFF,
			u_camPos.xyz + pos + n*bias, 0.0, u_sun.xyz, range);
		// only alpha tested triangles come here, the opaque ones commit by themselves
		while(rayQueryProceedEXT(rq)){
			if(AlphaKeeps(rayQueryGetIntersectionInstanceCustomIndexEXT(rq, false) +
			              rayQueryGetIntersectionGeometryIndexEXT(rq, false),
			              rayQueryGetIntersectionPrimitiveIndexEXT(rq, false),
			              rayQueryGetIntersectionBarycentricsEXT(rq, false)))
				rayQueryConfirmIntersectionEXT(rq);
		}
		if(rayQueryGetIntersectionTypeEXT(rq, true) != gl_RayQueryCommittedIntersectionNoneEXT)
			lit = 1.0 - amount;
	}
	fragData = vec2(lit, dist);
}
