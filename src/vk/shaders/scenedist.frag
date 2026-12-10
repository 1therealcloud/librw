#version 450
#extension GL_GOOGLE_include_directive : require

// the scene copy's alpha, see sceneCopy in vkrt.cpp: how far each of its pixels is from the camera, SKY where
// there's nothing. the copy has the camera's viewport's pixels, top row first. in every channel, sceneDistance's
// has only red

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
	fragData = vec4(depth >= 1.0 ? SKY : length(Position(px, depth)));
}
