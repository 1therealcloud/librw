#version 460
#extension GL_EXT_ray_query : require
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference_uvec2 : require
#extension GL_EXT_nonuniform_qualifier : require
#extension GL_GOOGLE_include_directive : require

// the wet surfaces' reflection at half resolution, for one pixel of each 2x2 block of the camera's depth (BlockPixel):
// rgb what it mirrors, -1 where it's wet but mirrors nothing (walls, bumps), a its distance from the camera that
// rtwetblend.frag upsamples by, negative where it's dry: it faces down, it's too far or something's over it.
// u_ao is the wetness, where it fades out from and to. one ray each, so there's no noise

#include "rtcommon.glsl"
#define RT_REFLECT_SET 2
#define RT_TEXTURE_SET 1
#include "rtreflect.glsl"
#include "rtwet.glsl"

layout(location = 0) out vec4 fragData;

const float SKY = 60000.0;
// what's this far over it keeps it dry: a roof, a bridge, a tunnel. only the rigid instances, not the peds
const float WET_COVER = 40.0;
const uint MASK_RIGID = 0x01u;
// how far off the surface the rays start, more further away where the depth is less precise
const float WET_OFFSET = 0.03;
const float WET_OFFSET_SCALE = 0.002;

void
main(void)
{
	ivec2 block = ivec2(gl_FragCoord.xy);
	ivec2 px;
	float depth = BlockPixel(block, px);
	if(depth >= 1.0){
		fragData = vec4(0.0, 0.0, 0.0, -SKY);
		return;
	}
	vec3 pos = Position(px, depth);
	float dist = length(pos);
	vec4 depths;
	vec3 npos[4];
	Neighbours(px, depths, npos);
	vec3 n = NeighbourNormal(pos, depth, depths, npos);
	if(dist >= u_ao.z || n == vec3(0.0) || n.z < WET_DOWN){
		fragData = vec4(0.0, 0.0, 0.0, -dist);
		return;
	}
	// off the surface and a little up, so the walls' rays don't graze them
	float offset = WET_OFFSET + dist*WET_OFFSET_SCALE;
	vec3 origin = pos + u_camPos.xyz + n*offset + vec3(0.0, 0.0, offset);
	if(RtOccluded(origin, vec3(0.0, 0.0, 1.0), WET_COVER, MASK_RIGID)){
		fragData = vec4(0.0, 0.0, 0.0, -dist);
		return;
	}
	vec3 V = pos/dist;
	vec3 m = WetMirrorNormal(n);
	// optimisation: no ray for what mirrors nothing, the walls and what's too bumpy
	if(n.z < WET_REFLECT_LOW || dot(V, m) >= 0.0 || WetSmooth(pos, n, depths, npos) <= 0.0){
		fragData = vec4(-1.0, -1.0, -1.0, dist);
		return;
	}
	fragData = vec4(RtReflect(origin, reflect(V, m), dist, 0xFFu), dist);
}
