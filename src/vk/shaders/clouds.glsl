// shared by the cloud layer's passes, see cloudsRender in vkrt.cpp

// keep in sync with CloudPush
layout(push_constant) uniform Push
{
	mat4 u_invViewProj;	// gl's clip space to the world, relative to the camera
	vec4 u_camPos;	// xy drifted with the clouds, w the layer's bottom
	vec4 u_sun;	// towards the sun or the moon, w the layer's thickness
	vec4 u_pixelToNdc;	// a pixel's centre to gl's ndc: xy scale, zw offset
	ivec4 u_rect;	// the camera's viewport in the image's rows
	vec4 u_sunColor;	// w how much of the sky they cover
	vec4 u_ambient;
};

// inside the layer: what's this near, the camera's vehicle, stays in front of them
const float INSIDE_NEAR = 30.0;
