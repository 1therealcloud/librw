#version 460
#extension GL_EXT_ray_query : require
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference_uvec2 : require
#extension GL_EXT_nonuniform_qualifier : require
#extension GL_GOOGLE_include_directive : require

// the wet ground's reflection at half resolution, for one pixel of each 2x2 block of the camera's depth (BlockPixel):
// rgb what it mirrors, a its distance from the camera that rtwetblend.frag upsamples by, negative where it's dry: it
// doesn't face up, it's too far or something's over it. u_ao is the wetness, where it fades out from and to.
// the ground is a flat mirror, one ray each, so there's no noise

#include "rtcommon.glsl"
#define RT_REFLECT_SET 2
#define RT_TEXTURE_SET 1
#include "rtreflect.glsl"

layout(location = 0) out vec4 fragData;

const float SKY = 60000.0;
// the ground faces up from this, keep in sync with rtwetblend.frag
const float WET_UP_LOW = 0.8;
// what's this far over it keeps it dry: a roof, a bridge, a tunnel. only the rigid instances, not the peds
const float WET_COVER = 40.0;
const uint MASK_RIGID = 0x01u;
// how far off the ground the rays start, more further away where the depth is less precise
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
	vec3 n = Normal(px, pos, depth);
	vec3 V = pos/dist;
	// the camera under it sees no reflection
	if(dist >= u_ao.z || n.z < WET_UP_LOW || V.z >= 0.0){
		fragData = vec4(0.0, 0.0, 0.0, -dist);
		return;
	}
	vec3 origin = pos + u_camPos.xyz + vec3(0.0, 0.0, WET_OFFSET + dist*WET_OFFSET_SCALE);
	if(RtOccluded(origin, vec3(0.0, 0.0, 1.0), WET_COVER, MASK_RIGID)){
		fragData = vec4(0.0, 0.0, 0.0, -dist);
		return;
	}
	// mirrored by the flat ground, not the depth's normal, that's noisy
	fragData = vec4(RtReflect(origin, vec3(V.xy, -V.z), dist, 0xFFu), dist);
}
