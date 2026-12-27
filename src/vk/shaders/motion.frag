#version 450
#extension GL_GOOGLE_include_directive : require

// how many pixels it was away the last frame, where it's what's seen

#include "motion.glsl"

layout(set = 0, binding = 1) uniform sampler2D u_sceneDepth;

layout(location = 0) in vec3 v_last;
layout(location = 0) out vec2 fragMotion;

void
main(void)
{
	float depth = texelFetch(u_sceneDepth, u_rect.xy + ivec2(gl_FragCoord.xy), 0).r;
	float seen = u_depth.y/(depth*2.0 - 1.0 - u_depth.x);
	float w = 1.0/gl_FragCoord.w;
	// curved triangles aren't quite where the flat ones are
	if(depth >= 1.0 || abs(seen - w) > 0.02 + 0.005*w || v_last.z <= 0.0)
		discard;
	vec2 last = (v_last.xy/v_last.z*vec2(0.5, -0.5) + 0.5)*u_depth.zw;
	fragMotion = last - (gl_FragCoord.xy - u_jitter.zw);
}
