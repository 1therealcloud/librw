#version 450
#extension GL_GOOGLE_include_directive : require

// the screen space ambient occlusion at half resolution, for one pixel of each 2x2 block of the camera's depth
// (BlockPixel), written as rttrace.frag writes it for rtshadow.frag: r lit, g the distance from the camera, b how
// unoccluded it is. the depth's pixels on a spiral around it within the occlusion's radius are the occluders,
// the more above its surface and the nearer, the more they occlude. the texel's place in its 4x4 block turns the
// spiral, rtshadow.frag averages the block

#include "rtcommon.glsl"

layout(location = 0) out vec4 fragData;

const float SKY = 60000.0;
const int SAMPLES = 8;
// in pixels of the camera, the spiral's largest and how many times it goes round
const float MAX_RADIUS = 96.0;
const float TURNS = 2.0;

void
main(void)
{
	ivec2 block = ivec2(gl_FragCoord.xy);
	ivec2 px;
	float depth = BlockPixel(block, px);
	if(depth >= 1.0){
		fragData = vec4(1.0, SKY, 1.0, 0.0);
		return;
	}
	vec3 pos = Position(px, depth);
	float dist = length(pos);
	vec3 n = Normal(px, pos, depth);
	float amount = 1.0 - smoothstep(0.75*u_ao.z, u_ao.z, dist);
	if(n == vec3(0.0) || amount <= 0.0){
		fragData = vec4(1.0, dist, 1.0, 0.0);
		return;
	}

	float radius = min(u_ao.y*u_ao.w/dist, MAX_RADIUS);
	// too small to find anything but its own surface
	if(radius < 2.0){
		fragData = vec4(1.0, dist, 1.0, 0.0);
		return;
	}
	int k = (block.x & 3) + (block.y & 3)*4;
	float turn = float(k)*(6.2831853/16.0);
	// the depth buffer is coarser further away
	float bias = 0.02 + 0.002*dist;
	float occlusion = 0.0;
	for(int i = 0; i < SAMPLES; i++){
		float f = (float(i) + 0.5)/float(SAMPLES);
		float angle = f*TURNS*6.2831853 + turn;
		ivec2 p = px + ivec2(round(vec2(cos(angle), sin(angle))*f*radius));
		if(!Inside(p))
			continue;
		float d = Depth(p);
		if(d >= 1.0)
			continue;
		vec3 v = Position(p, d) - pos;
		float len = length(v);
		if(len < 0.001 || len > u_ao.y)
			continue;
		float falloff = 1.0 - len/u_ao.y;
		occlusion += max(dot(v, n) - bias, 0.0)/len*falloff;
	}
	float open = 1.0 - min(2.5*occlusion/float(SAMPLES), 1.0)*amount;
	fragData = vec4(1.0, dist, open, 0.0);
}
