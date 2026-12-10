#version 460
#extension GL_EXT_ray_query : require
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference_uvec2 : require
#extension GL_EXT_nonuniform_qualifier : require
#extension GL_GOOGLE_include_directive : require

// the sun's shadow, the ambient occlusion and the lights at half resolution, for one pixel of each 2x2 block of the
// camera's depth (BlockPixel). r is how lit it is by the sun, g the distance from the camera that rtshadow.frag
// upsamples by, b how unoccluded it is. the second target is the colour of the lights that reach it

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
#include "cloudshape.glsl"

// keep in sync with RtLight
struct Light
{
	vec4 posRange;
	vec4 dirSpotCos;
	vec4 color;
};
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer Lights { Light l[]; };

layout(location = 0) out vec4 fragData;
layout(location = 1) out vec4 lightData;

const float SKY = 60000.0;
// the occlusion's rays of a texel. a 4x4 block of texels takes 16 times as many directions, which
// rtshadow.frag averages
const int AO_RAYS = 2;
const int AO_DIRECTIONS = 16*AO_RAYS;
// the cloud layer's shadow: its samples towards the sun, how dark it gets. lighter than the clouds look, the
// light scatters on through them
const int CLOUD_STEPS = 8;
const float CLOUD_SIGMA = 0.02;	// as clouds.frag's, the shadow's as dense as what's seen
const float CLOUD_MAX_MARCH = 3000.0;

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

// the nearest hit along the ray within tmax, or tmax. only alpha tested triangles come to the loop, the
// the instances' masks, vkrt.cpp's: the rigid ones and the skinned ones, the peds
const uint MASK_RIGID = 0x01u;
const uint MASK_SKINNED = 0x02u;
// how far the peds occlude, less than the rest: their thin legs, a ray each way, streaked a star round their feet
const float PED_AO_RADIUS = 0.6;

// opaque ones commit by themselves. only the instances in mask
float
TraceMask(vec3 origin, vec3 dir, float tmax, uint flags, uint mask)
{
	rayQueryEXT rq;
	rayQueryInitializeEXT(rq, u_tlas, flags, mask, origin, 0.0, dir, tmax);
	while(rayQueryProceedEXT(rq)){
		if(AlphaKeeps(rayQueryGetIntersectionInstanceCustomIndexEXT(rq, false) +
		              rayQueryGetIntersectionGeometryIndexEXT(rq, false),
		              rayQueryGetIntersectionPrimitiveIndexEXT(rq, false),
		              rayQueryGetIntersectionBarycentricsEXT(rq, false)))
			rayQueryConfirmIntersectionEXT(rq);
	}
	if(rayQueryGetIntersectionTypeEXT(rq, true) != gl_RayQueryCommittedIntersectionNoneEXT)
		return rayQueryGetIntersectionTEXT(rq, true);
	return tmax;
}

float
Trace(vec3 origin, vec3 dir, float tmax, uint flags)
{
	return TraceMask(origin, dir, tmax, flags, 0xFFu);
}

// cosine weighted round axis, the index's of count spread evenly over the hemisphere
vec3
HemisphereDirection(int i, int count, vec3 axis)
{
	float u = (float(i) + 0.5)/float(count);
	float phi = 6.2831853*fract(float(i)*0.6180340);
	float r = sqrt(u);
	vec3 t = normalize(abs(axis.z) < 0.9 ? cross(axis, vec3(0.0, 0.0, 1.0)) : cross(axis, vec3(1.0, 0.0, 0.0)));
	vec3 b = cross(axis, t);
	return (t*cos(phi) + b*sin(phi))*r + axis*sqrt(1.0 - u);
}

// cosine weighted around the normal, spread evenly over the hemisphere by the index
vec3
AoDirection(int i, vec3 n)
{
	float u = (float(i) + 0.5)/float(AO_DIRECTIONS);
	float phi = 6.2831853*fract(float(i)*0.6180340);
	float r = sqrt(u);
	vec3 t = normalize(abs(n.z) < 0.9 ? cross(n, vec3(0.0, 0.0, 1.0)) : cross(n, vec3(1.0, 0.0, 0.0)));
	vec3 b = cross(n, t);
	return (t*cos(phi) + b*sin(phi))*r + n*sqrt(1.0 - u);
}

// how much of the sun gets through the cloud layer to p, relative to the camera
float
CloudLight(vec3 p)
{
	float bottom = u_clouds.z;
	float thickness = u_clouds.w;
	vec3 world = u_camPos.xyz + p;
	if(u_sun.z <= 0.01 || world.z >= bottom + thickness)
		return 1.0;
	float t0 = max((bottom - world.z)/u_sun.z, 0.0);
	float t1 = min((bottom + thickness - world.z)/u_sun.z, t0 + CLOUD_MAX_MARCH);
	float dt = (t1 - t0)/float(CLOUD_STEPS);
	vec3 drifted = world + vec3(u_clouds.xy, 0.0);
	float density = 0.0;
	for(int i = 0; i < CLOUD_STEPS; i++){
		vec3 q = drifted + u_sun.xyz*(t0 + dt*(float(i) + 0.5));
		density += CloudShape(q, (q.z - bottom)/thickness, u_cloudCover.x);
	}
	return exp(-density*dt*CLOUD_SIGMA);
}

void
main(void)
{
	ivec2 block = ivec2(gl_FragCoord.xy);
	ivec2 px;
	float depth = BlockPixel(block, px);
	if(depth >= 1.0){
		fragData = vec4(1.0, SKY, 1.0, 0.0);
		lightData = vec4(0.0);
		return;
	}

	vec3 pos = Position(px, depth);
	float dist = length(pos);
	vec3 n = Normal(px, pos, depth);
	if(n == vec3(0.0)){
		fragData = vec4(1.0, dist, 1.0, 0.0);
		lightData = vec4(0.0);
		return;
	}

	// how much of the traced shadow shows: none on faces turned away from the sun, their lighting has them dark
	// already. it comes in with the light at grazing angles, where the normal is least sure, and goes before
	// the casters' range ends, past which casters are missing
	float range = u_camPos.w > 0.0 ? u_camPos.w : 1000.0;
	float amount = u_sun.w > 0.0 ? smoothstep(0.0, 0.15, dot(n, u_sun.xyz)) : 0.0;
	amount *= 1.0 - smoothstep(0.8*range, range, dist);
	// the depth buffer is coarser further away, so is the offset
	float bias = 0.02 + 0.002*dist;
	vec3 origin = u_camPos.xyz + pos + n*bias;
	float lit = 1.0;
	if(amount > 0.0 && Trace(origin, u_sun.xyz, range, gl_RayFlagsTerminateOnFirstHitEXT) < range)
		lit = 1.0 - amount;
	// the clouds' shadow reaches past the casters' range, as strong as the layer says, not the casters'. on
	// every face alike: the far terrain's normals from the depth are a face's, they'd shadow it triangle by triangle
	float clouds = u_cloudCover.y > 0.0 ? CloudLight(pos) : 1.0;

	// the occlusion of short rays, nearer hits occlude more. the texel's place in its 4x4 block picks its
	// directions. optimisation: alpha tested casters, mostly see-through leaves and fences, don't occlude
	float open = 1.0;
	float aoAmount = u_ao.x > 0.0 ? 1.0 - smoothstep(0.75*u_ao.z, u_ao.z, dist) : 0.0;
	if(aoAmount > 0.0){
		int first = (block.x & 3) + (block.y & 3)*4;
		float occlusion = 0.0;
		for(int i = 0; i < AO_RAYS; i++){
			vec3 dir = AoDirection(first + i*16, n);
			float t = TraceMask(origin, dir, u_ao.y,
				gl_RayFlagsTerminateOnFirstHitEXT | gl_RayFlagsCullNoOpaqueEXT, MASK_RIGID)/u_ao.y;
			float r = min(PED_AO_RADIUS, u_ao.y);
			float tp = TraceMask(origin, dir, r,
				gl_RayFlagsTerminateOnFirstHitEXT | gl_RayFlagsCullNoOpaqueEXT, MASK_SKINNED)/r;
			occlusion += max(1.0 - t*t, 1.0 - tp*tp);
		}
		open = 1.0 - occlusion/float(AO_RAYS)*aoAmount;

		// how much of the sky it sees: a longer ray up, between the normal and straight up, a wall's looks out from
		// it. under bridges, in tunnels and alleys it's darker, in the open as it was. it goes with the occlusion,
		// at most as dark as its strength. the peds don't hide it, as they hardly occlude
		if(u_sky.x > 0.0){
			vec3 axis = n + vec3(0.0, 0.0, 1.0);
			axis = dot(axis, axis) > 0.01 ? normalize(axis) : n;
			float t = TraceMask(origin, HemisphereDirection(first, 16, axis), u_sky.y,
				gl_RayFlagsTerminateOnFirstHitEXT | gl_RayFlagsCullNoOpaqueEXT, MASK_RIGID)/u_sky.y;
			float hidden = (1.0 - t*t)*aoAmount;
			float dark = 1.0 - (1.0 - (1.0 - open)*u_ao.x)*(1.0 - hidden*u_sky.x);
			open = max(1.0 - dark/u_ao.x, 0.0);
		}
	}
	fragData = vec4(lit, dist, open, clouds);

	// each light's ray stops short of it, its lamp's own model is round it, further if it says (w). wrapped and a soft falloff with the
	// angle: headlights graze the road, its camber turns it away from them. their rays start further off it
	vec3 lightOrigin = origin + n*(0.1 + 0.004*dist);
	vec3 light = vec3(0.0);
	Lights ls = Lights(u_lights);
	for(uint i = 0; i < u_numLights; i++){
		Light l = ls.l[i];
		vec3 to = l.posRange.xyz - u_camPos.xyz - pos;
		float d = length(to);
		if(d >= l.posRange.w || d < 0.001)
			continue;
		to /= d;
		float f = 1.0 - d/l.posRange.w;
		float amount = sqrt(clamp((dot(n, to) + 0.2)/1.2, 0.0, 1.0))*f*f;
		// a spot's brightest along its axis, none past its cone
		if(l.dirSpotCos.w != 0.0){
			float s = clamp((dot(-to, l.dirSpotCos.xyz) - l.dirSpotCos.w)/(1.0 - l.dirSpotCos.w), 0.0, 1.0);
			amount *= s*s;
		}
		if(amount*max(l.color.r, max(l.color.g, l.color.b)) < 1.0/255.0)
			continue;
		float tmax = d - max(0.5, l.color.w);
		if(tmax > 0.0 && Trace(lightOrigin, to, tmax, gl_RayFlagsTerminateOnFirstHitEXT) < tmax)
			continue;
		light += l.color.rgb*amount;
	}
	lightData = vec4(light, 0.0);
}
