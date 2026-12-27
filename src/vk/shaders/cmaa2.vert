#version 450
#extension GL_GOOGLE_include_directive : require
#define READER
#include "cmaa2.glsl"

// a point over each 2x2 pixels that have something to blend

layout(push_constant) uniform Push {
	vec2 u_size;	// the picture's
};

layout(location = 0) flat out uint v_item;

void
main()
{
	gl_PointSize = 2.0;
	// more than the buffer has
	if(gl_VertexIndex >= u_quads.length()){
		v_item = NO_ITEM;
		gl_Position = vec4(2.0, 2.0, 0.0, 1.0);
		return;
	}
	uint q = u_quads[gl_VertexIndex];
	ivec2 quad = ivec2(q>>16, q & 0xFFFFu);
	v_item = imageLoad(u_heads, quad).x;
	gl_Position = vec4(vec2(quad*2 + 1)/u_size*2.0 - 1.0, 0.0, 1.0);
}
