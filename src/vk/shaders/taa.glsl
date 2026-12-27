// keep in sync with vktaa.cpp
layout(push_constant) uniform Push
{
	mat4 u_reproject;	// gl's clip space of this frame, as drawn, to the last one's without the jitter
	vec4 u_behind;	// taken from what's behind everything, it only turns with the camera
	vec4 u_frame;	// xy how many pixels the picture is moved this frame, z the least of it that goes in, w 0 without a history
	ivec4 u_rect;	// the viewport on the screen
};
