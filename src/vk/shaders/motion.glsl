// keep in sync with vkmotion.cpp
layout(push_constant) uniform Push
{
	vec4 u_jitter;	// xy the same in clip space, zw in pixels, how far the picture is moved
	vec4 u_depth;	// xy the projection's z row, zw the viewport's size
	ivec4 u_rect;	// the viewport on the screen
};
