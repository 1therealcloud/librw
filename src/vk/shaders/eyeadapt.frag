#version 450
#extension GL_GOOGLE_include_directive : require

// the eye adaptation over the frame's copy: the eye sees a range around the level it's used to, what's brighter past
// it glares out to white, what's darker sinks into black. within it, as it was. nothing's made easier to see

#include "eye.glsl"

layout(set = 0, binding = 1) readonly buffer Exposure { float u_adapted; };

// keep in sync with EyeAdaptPush in vkrt.cpp
layout(push_constant) uniform Push {
	ivec4 u_rect;	// the camera's viewport in the image's rows
	int u_bottomUp;	// the image's row 0 is gl's bottom one, the copy's is flipped
	float u_strength;	// EV more per EV past the range
	float u_shadowRange;	// EV below the level that are seen
	float u_highlightRange;	// and above
	float u_maxBrighten;	// in EV
	float u_maxDarken;
};

layout(location = 0) out vec4 fragColor;

void
main(void)
{
	ivec2 p = ivec2(gl_FragCoord.xy) - u_rect.xy;
	if(u_bottomUp != 0)
		p.y = u_rect.w - 1 - p.y;
	vec4 c = texelFetch(u_frame, p, 0);
	vec3 x = Decode(c.rgb);
	float r = log2(max(dot(x, vec3(0.2126, 0.7152, 0.0722)), 1.0/4096.0)) - u_adapted;
	float ev = (max(r - u_highlightRange, 0.0) + min(r + u_shadowRange, 0.0))*u_strength;
	ev = clamp(ev, -u_maxDarken, u_maxBrighten);
	// optimisation: within the range, nothing written
	if(ev == 0.0)
		discard;
	// the channels clip on their own, a glare's washed out
	fragColor = vec4(Encode(min(x*exp2(ev), 1.0)), c.a);
}
