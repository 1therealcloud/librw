// the lights of rtSetLights and the skinned instances' bounds before them, see writeLightBlock in vkrt.cpp. the
// includer enables GL_EXT_buffer_reference and GL_EXT_buffer_reference_uvec2

// keep in sync with RtLight
struct Light
{
	vec4 posRange;
	vec4 dirSpotCos;
	vec4 color;
	vec4 haze;	// rgb how bright the air round it glows, w its core's radius
};
// keep in sync with MAX_SKIN_BOUNDS in vkrt.cpp
const int MAX_SKIN_BOUNDS = 32;
// the skinned instances' bounds, spheres in the world, a radius of 0 ends them. then the lights
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer Lights
{
	vec4 skins[MAX_SKIN_BOUNDS + 1];
	Light l[];
};
