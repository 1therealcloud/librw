#version 450
#extension GL_GOOGLE_include_directive : require

// what taa.comp made onto the screen, a little sharper: mixing the frames softens them

#include "taa.glsl"

layout(set = 0, binding = 4) uniform sampler2D u_result;

layout(location = 0) out vec4 fragColor;

const float SHARPNESS = 0.4;

vec3
Fetch(ivec2 p)
{
	return texelFetch(u_result, clamp(p, ivec2(0), u_rect.zw - 1), 0).rgb;
}

void
main(void)
{
	ivec2 p = ivec2(gl_FragCoord.xy) - u_rect.xy;
	vec3 c = Fetch(p);
	vec3 n = Fetch(p + ivec2(0, -1)), s = Fetch(p + ivec2(0, 1));
	vec3 w = Fetch(p + ivec2(-1, 0)), e = Fetch(p + ivec2(1, 0));
	// within what's round it, no halos
	vec3 lo = min(c, min(min(n, s), min(w, e)));
	vec3 hi = max(c, max(max(n, s), max(w, e)));
	fragColor = vec4(clamp(c + (4.0*c - n - s - w - e)*SHARPNESS, lo, hi), 1.0);
}
