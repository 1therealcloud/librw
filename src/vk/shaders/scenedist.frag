#version 450
#extension GL_GOOGLE_include_directive : require

// sceneDistance's red, see vkrt.cpp: how far each of its pixels is from the camera, SKY where there's nothing.
// VIEW_DEPTH the scene copy's alpha: the depth along the camera's view instead, gl's clip w, its levels are built
// over it (scenelevels.comp). they have the camera's viewport's pixels, top row first

#include "rtcommon.glsl"

layout(location = 0) out vec4 fragData;

// keep in sync with rwvk.h's sceneCopy
const float SKY = 10000.0;

void
main(void)
{
	// the copy's pixel centre to gl's ndc, then to the camera's pixel that Position takes
	vec2 ndc = vec2(gl_FragCoord.x/float(u_rect.z)*2.0 - 1.0, 1.0 - gl_FragCoord.y/float(u_rect.w)*2.0);
	ivec2 px = ivec2(floor((ndc - u_pixelToNdc.zw)/u_pixelToNdc.xy));
	px = clamp(px, u_rect.xy, u_rect.xy + u_rect.zw - 1);
	float depth = Depth(px);
#ifdef VIEW_DEPTH
	// the inverse's w is 1 over the clip w
	vec2 pndc = (vec2(px) + 0.5)*u_pixelToNdc.xy + u_pixelToNdc.zw;
	float w = (u_invViewProj * vec4(pndc, depth*2.0 - 1.0, 1.0)).w;
	fragData = vec4(depth >= 1.0 ? SKY : 1.0/w);
#else
	fragData = vec4(depth >= 1.0 ? SKY : length(Position(px, depth)));
#endif
}
