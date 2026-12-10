#version 460
#extension GL_EXT_ray_query : require
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference_uvec2 : require
#extension GL_EXT_nonuniform_qualifier : require
#extension GL_GOOGLE_include_directive : require

// the sun's shadow, the ambient occlusion and the lights at half resolution, for one pixel of each 2x2 block of the
// camera's depth (BlockPixel). r is how lit it is by the sun, g the distance from the camera that rtshadow.frag
// upsamples by, b how unoccluded it is, a how much sun gets through the clouds. the second target is the colour of
// the lights that reach it, a how far along the view the air in the sun was. the rays turn every frame, rtaccum.comp
// gathers the frames: the sun and the lights have a size, their shadows soften away from what casts them

layout(set = 0, binding = 0) uniform accelerationStructureEXT u_tlas;
#include "rtcommon.glsl"

// the alpha tested geometries
#define RT_GEOMETRY_SET 0
#define RT_GEOMETRY_BINDING 2
#define RT_TEXTURE_SET 1
#include "rtgeometry.glsl"
layout(set = 0, binding = 4) uniform sampler u_alphaSampler;
#include "cloudshape.glsl"
#include "cloudshadow.glsl"
// cloudshadow.frag's, below the layer
layout(set = 0, binding = 9) uniform sampler2D u_cloudShadow;

#include "rtlights.glsl"

layout(location = 0) out vec4 fragData;
layout(location = 1) out vec4 lightData;

const float SKY = 60000.0;
// the occlusion's rays of a texel. a 4x4 block of texels takes 16 times as many directions, which
// rtshadow.frag averages. optimisation: one, rtaccum.comp gathers the frames' turned ones
const int AO_RAYS = 1;
const int AO_DIRECTIONS = 16*AO_RAYS;
// the step the places of a block's directions swap by each frame: odd, it goes through all 16 in 16 frames
const int AO_SWAP = 7;
// the air the sun shines through: its samples along the view of a texel, a frame. optimisation: one, the frames
// gather them
const int SCATTER_STEPS = 1;
const float SCATTER_REACH = 120.0;

// the nearest hit along the ray within tmax, or tmax. only alpha tested triangles come to the loop, the
// the instances' masks, vkrt.cpp's: the rigid ones and the skinned ones, the peds
const uint MASK_RIGID = 0x01u;
const uint MASK_SKINNED = 0x02u;
// how far the peds occlude, less than the rest: their thin legs, a ray each way, streaked a star round their feet
const float PED_AO_RADIUS = 0.6;
// their rays a texel, round them only: a ped moves all the time, its occlusion of what's round it never settles
// in the frames' history, with one it was a grainy halo round it
const int PED_AO_RAYS = 4;
// what a light adds at least for its shadow ray to be traced, less it adds unshadowed. optimisation: the rays at
// the end of its range, where its shadow is too faint to see
const float LIGHT_SHADOW_MIN = 4.0/255.0;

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
		              rayQueryGetIntersectionBarycentricsEXT(rq, false), u_alphaSampler))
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

// 0 to 1, a pattern that changes every frame, a different one for each k
float
Noise(ivec2 block, float k)
{
	vec2 p = vec2(block) + (u_frame.x + k*13.0)*5.588238;
	return fract(52.9829189*fract(dot(p, vec2(0.06711056, 0.00583715))));
}

// a point of 0 to 1 squares, the second of the pattern turned: two of the same one fell on a line
vec2
Noise2(ivec2 block, float k)
{
	return vec2(Noise(block, k), Noise(block.yx, k + 1.0));
}

// any two directions square to axis
void
Basis(vec3 axis, out vec3 t, out vec3 b)
{
	t = normalize(abs(axis.z) < 0.9 ? cross(axis, vec3(0.0, 0.0, 1.0)) : cross(axis, vec3(1.0, 0.0, 0.0)));
	b = cross(axis, t);
}

// cosine weighted round axis, the index's of count spread evenly over the hemisphere, r turning them and moving
// them in their band
vec3
HemisphereDirection(int i, int count, vec3 axis, vec2 r)
{
	float u = (float(i) + r.y)/float(count);
	float phi = 6.2831853*fract(float(i)*0.6180340 + r.x);
	vec3 t, b;
	Basis(axis, t, b);
	return (t*cos(phi) + b*sin(phi))*sqrt(u) + axis*sqrt(1.0 - u);
}

// a point of a disc of radius 1 square to axis
vec3
DiscPoint(vec3 axis, vec2 r)
{
	vec3 t, b;
	Basis(axis, t, b);
	float a = 6.2831853*r.y;
	return (t*cos(a) + b*sin(a))*sqrt(r.x);
}

// cosine weighted around the normal, spread evenly over the hemisphere by the index, r as HemisphereDirection's
vec3
AoDirection(int i, vec3 n, vec2 r)
{
	float u = (float(i) + r.y)/float(AO_DIRECTIONS);
	float phi = 6.2831853*fract(float(i)*0.6180340 + r.x);
	vec3 t, b;
	Basis(n, t, b);
	return (t*cos(phi) + b*sin(phi))*sqrt(u) + n*sqrt(1.0 - u);
}

// how much of the sun gets through the cloud layer to p, relative to the camera
float
CloudLight(vec3 p)
{
	float bottom = u_clouds.z;
	float top = bottom + u_clouds.w;
	vec3 world = u_camPos.xyz + p;
	if(u_sun.z <= 0.01 || world.z >= top)
		return 1.0;
	vec3 drifted = world + vec3(u_clouds.xy, 0.0);
	// optimisation: below it the march only depends on where the ray to the sun enters it, cloudshadow.frag
	// marched them all
	if(world.z < bottom){
		vec2 enter = drifted.xy + u_sun.xy*((bottom - world.z)/u_sun.z);
		return textureLod(u_cloudShadow, enter/CLOUD_TILE, 0.0).r;
	}
	return CloudMarch(drifted, min((top - world.z)/u_sun.z, CLOUD_MAX_MARCH));
}

// whether a ray from p no longer than r can reach one of the skinned instances
bool
NearSkin(Lights ls, vec3 p, float r)
{
	for(int i = 0; i <= MAX_SKIN_BOUNDS; i++){
		vec4 s = ls.skins[i];
		if(s.w <= 0.0)
			return false;
		vec3 d = p - s.xyz;
		float reach = s.w + r;
		if(dot(d, d) < reach*reach)
			return true;
	}
	return false;
}

// how far along the view to pos the air's in the sun: samples at random along it, as far as the air's looked at
float
Scatter(ivec2 block, vec3 pos, float dist)
{
	if(u_scatter.w <= 0.0 || u_sun.w <= 0.0)
		return 0.0;
	// optimisation: only the casters near the view, past them the sun's rays seldom meet anything
	float range = min(u_camPos.w > 0.0 ? u_camPos.w : 1000.0, SCATTER_REACH);
	float len = min(dist, u_frame.w);
	vec3 dir = pos/max(dist, 0.001);
	float lit = 0.0;
	for(int i = 0; i < SCATTER_STEPS; i++){
		float t = len*(float(i) + Noise(block, 8.0 + float(i)))/float(SCATTER_STEPS);
		vec2 r = Noise2(block, 10.0 + float(i));
		vec3 sun = normalize(u_sun.xyz + DiscPoint(u_sun.xyz, r)*u_frame.y);
		if(Trace(u_camPos.xyz + dir*t, sun, range, gl_RayFlagsTerminateOnFirstHitEXT) >= range)
			lit += 1.0;
	}
	return lit*len/float(SCATTER_STEPS);
}

void
main(void)
{
	ivec2 block = ivec2(gl_FragCoord.xy);
	ivec2 px;
	float depth = BlockPixel(block, px);
	if(depth >= 1.0){
		// the air in front of the sky, as far as it's looked at
		vec3 far = Position(px, 1.0);
		fragData = vec4(1.0, SKY, 1.0, 0.0);
		lightData = vec4(0.0, 0.0, 0.0, Scatter(block, far, SKY));
		return;
	}

	vec3 pos = Position(px, depth);
	float dist = length(pos);
	float scatter = Scatter(block, pos, dist);
	vec3 n = Normal(px, pos, depth);
	if(n == vec3(0.0)){
		fragData = vec4(1.0, dist, 1.0, 0.0);
		lightData = vec4(0.0, 0.0, 0.0, scatter);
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
	// the clouds' shadow reaches past the casters' range, as strong as the layer says, not the casters'. on
	// every face alike: the far terrain's normals from the depth are a face's, they'd shadow it triangle by triangle
	float clouds = u_cloudCover.y > 0.0 ? CloudLight(pos) : 1.0;
	// towards a point of the sun's disc. optimisation: not where the clouds let no sun through, rtshadow.frag
	// scales the casters' shadow by them
	float lit = 1.0;
	vec3 sun = normalize(u_sun.xyz + DiscPoint(u_sun.xyz, Noise2(block, 0.0))*u_frame.y);
	if(amount > 0.0 && clouds >= 1.0/255.0 && Trace(origin, sun, range, gl_RayFlagsTerminateOnFirstHitEXT) < range)
		lit = 1.0 - amount;

	// the occlusion of short rays, nearer hits occlude more. the texel's place in its 4x4 block picks its
	// directions, turned each frame. the places swap each frame too, all of a block's at once so it keeps them
	// all: a texel kept to its own, nearly flat for some, stayed darker than its block, a grid where rtshadow.frag's
	// weights are uneven. the directions staying put left that grid too. optimisation: alpha tested casters, mostly
	// see-through leaves and fences, don't occlude
	float open = 1.0;
	float aoAmount = u_ao.x > 0.0 ? 1.0 - smoothstep(0.75*u_ao.z, u_ao.z, dist) : 0.0;
	// the sky's hidden much further off than the occlusion's range: faded with it a tunnel was lit past it, as
	// the sun's shadow alone is faint
	float skyAmount = u_ao.x > 0.0 && u_sky.x > 0.0 ? 1.0 - smoothstep(0.8*u_sky.z, u_sky.z, dist) : 0.0;
	Lights ls = Lights(u_lights);
	int first = ((block.x & 3) + (block.y & 3)*4) ^ (int(u_frame.x)*AO_SWAP & 15);
	// the same turn over the block, so its directions stay spread
	vec2 turn = Noise2(block >> 2, 2.0);
	if(aoAmount > 0.0){
		float r = min(PED_AO_RADIUS, u_ao.y);
		// optimisation: the skinned ones' rays only where they can reach one
		bool skins = NearSkin(ls, origin, r);
		float occlusion = 0.0;
		for(int i = 0; i < AO_RAYS; i++){
			vec3 dir = AoDirection(first + i*16, n, turn);
			float t = TraceMask(origin, dir, u_ao.y,
				gl_RayFlagsTerminateOnFirstHitEXT | gl_RayFlagsCullNoOpaqueEXT, MASK_RIGID)/u_ao.y;
			occlusion += 1.0 - t*t;
		}
		occlusion /= float(AO_RAYS);
		if(skins){
			float peds = 0.0;
			for(int i = 0; i < PED_AO_RAYS; i++){
				vec3 dir = HemisphereDirection(first + i*16, 16*PED_AO_RAYS, n, turn);
				float t = TraceMask(origin, dir, r,
					gl_RayFlagsTerminateOnFirstHitEXT | gl_RayFlagsCullNoOpaqueEXT, MASK_SKINNED)/r;
				peds += 1.0 - t*t;
			}
			occlusion = max(occlusion, peds/float(PED_AO_RAYS));
		}
		open = 1.0 - occlusion*aoAmount;
	}
	// how much of the sky it sees: a longer ray up, between the normal and straight up, a wall's looks out from
	// it. under bridges, in tunnels and alleys it's darker, in the open as it was. it goes with the occlusion,
	// at most as dark as its strength. the peds don't hide it, as they hardly occlude
	if(skyAmount > 0.0){
		vec3 axis = n + vec3(0.0, 0.0, 1.0);
		axis = dot(axis, axis) > 0.01 ? normalize(axis) : n;
		float t = TraceMask(origin, HemisphereDirection(first, 16, axis, turn), u_sky.y,
			gl_RayFlagsTerminateOnFirstHitEXT | gl_RayFlagsCullNoOpaqueEXT, MASK_RIGID)/u_sky.y;
		float hidden = (1.0 - t*t)*skyAmount;
		float dark = 1.0 - (1.0 - (1.0 - open)*u_ao.x)*(1.0 - hidden*u_sky.x);
		open = max(1.0 - dark/u_ao.x, 0.0);
	}
	fragData = vec4(lit, dist, open, clouds);

	// each light's ray goes to a point of its disc, the light's size, and stops short of it, its lamp's own model is
	// round it, further if it says (w). wrapped and a soft falloff with the angle: headlights graze the road, its
	// camber turns it away from them. their rays start further off it
	vec3 lightOrigin = origin + n*(0.1 + 0.004*dist);
	vec3 light = vec3(0.0);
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
		float adds = amount*max(l.color.r, max(l.color.g, l.color.b));
		if(adds < 1.0/255.0)
			continue;
		if(adds >= LIGHT_SHADOW_MIN){
			vec3 at = l.posRange.xyz - u_camPos.xyz +
				DiscPoint(to, Noise2(block, 4.0 + float(i)))*u_frame.z - pos;
			float da = length(at);
			float tmax = da - max(0.5, l.color.w);
			if(tmax > 0.0 && Trace(lightOrigin, at/da, tmax, gl_RayFlagsTerminateOnFirstHitEXT) < tmax)
				continue;
		}
		light += l.color.rgb*amount;
	}
	lightData = vec4(light, scatter);
}
