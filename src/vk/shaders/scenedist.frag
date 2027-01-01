#version 450
#extension GL_GOOGLE_include_directive : require

// sceneDistance's red, see vkrt.cpp: each of its pixels' depth along the camera's view, SKY where there's nothing.
// it has the camera's viewport's pixels, or one of 2x2 of them, top row first

#define VIEW_ONLY
#include "rtcommon.glsl"

layout(location = 0) out vec4 fragData;

// keep in sync with rwvk.h's sceneDistance
const float SKY = 10000.0;

void
main(void)
{
	// the copy's pixel centre to gl's ndc, then to the camera's pixel that Position takes
	vec2 copy = gl_FragCoord.xy*u_copyScale;
	vec2 ndc = vec2(copy.x/float(u_rect.z)*2.0 - 1.0, 1.0 - copy.y/float(u_rect.w)*2.0);
	ivec2 px = ivec2(floor((ndc - u_pixelToNdc.zw)/u_pixelToNdc.xy));
	px = clamp(px, u_rect.xy, u_rect.xy + u_rect.zw - 1);
	float depth = Depth(px);
	vec2 pxNdc = (vec2(px) + 0.5)*u_pixelToNdc.xy + u_pixelToNdc.zw;
	// back from the clip space its w is one over the clip space's own, the depth along the view
	fragData = vec4(depth >= 1.0 ? SKY : 1.0/(u_invViewProj * vec4(pxNdc, depth*2.0 - 1.0, 1.0)).w);
}
