#version 450
#extension GL_GOOGLE_include_directive : require

// what moves by itself again, with where it was the last frame

#include "motion.glsl"

layout(location = 0) in vec3 in_pos;
#ifdef SKIN
layout(location = 1) in vec4 in_weights;
layout(location = 2) in vec4 in_indices;
#endif

// each draw's: its clip matrix, the last frame's, where its bones and the last frame's start. then the bones
layout(std430, set = 0, binding = 0) readonly buffer Draws
{
	vec4 u_data[];
};

layout(location = 0) out vec3 v_last;

#ifdef SKIN
vec3
Skin(uint bones)
{
	vec3 p = vec3(0.0);
	for(int i = 0; i < 4; i++){
		uint b = bones + uint(in_indices[i])*4;
		p += (u_data[b].xyz*in_pos.x + u_data[b+1].xyz*in_pos.y + u_data[b+2].xyz*in_pos.z + u_data[b+3].xyz)*in_weights[i];
	}
	return p;
}
#endif

void
main(void)
{
	uint d = gl_InstanceIndex;
	vec3 pos = in_pos, last = in_pos;
#ifdef SKIN
	uvec2 bones = floatBitsToUint(u_data[d+8].xy);
	pos = Skin(bones.x);
	last = Skin(bones.y);
#endif
	vec4 clip = u_data[d]*pos.x + u_data[d+1]*pos.y + u_data[d+2]*pos.z + u_data[d+3];
	v_last = (u_data[d+4]*last.x + u_data[d+5]*last.y + u_data[d+6]*last.z + u_data[d+7]).xyw;
	clip.xy += u_jitter.xy*clip.w;
	gl_Position = vec4(clip.x, -clip.y, 0.5*(clip.z + clip.w), clip.w);
}
