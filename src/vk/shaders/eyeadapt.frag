#version 450
#extension GL_GOOGLE_include_directive : require

// the eye adaptation over the frame's copy: each channel through k*x/(1 + (k-1)*x), k = 2^ev. 0 and 1 stay put, the
// darks are scaled by k, so brightening doesn't clip the whites

#include "eye.glsl"

layout(set = 0, binding = 1) readonly buffer Exposure { float u_ev; };

// keep in sync with EyeAdaptPush in vkrt.cpp
layout(push_constant) uniform Push {
	ivec4 u_rect;	// the camera's viewport in the image's rows
	int u_bottomUp;	// the image's row 0 is gl's bottom one, the copy's is flipped
};

layout(location = 0) out vec4 fragColor;

void
main(void)
{
	float ev = u_ev;
	// optimisation: no change, nothing written
	if(ev == 0.0)
		discard;
	ivec2 p = ivec2(gl_FragCoord.xy) - u_rect.xy;
	if(u_bottomUp != 0)
		p.y = u_rect.w - 1 - p.y;
	vec4 c = texelFetch(u_frame, p, 0);
	float k = exp2(ev);
	vec3 x = Decode(c.rgb);
	fragColor = vec4(Encode(k*x/(1.0 + (k - 1.0)*x)), c.a);
}
