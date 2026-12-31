// vulkan port of gl/shaders/header.vert
// layout must match vkshader.h

//#define DIRECTIONALS
//#define POINTLIGHTS
//#define SPOTLIGHTS

#define ATTRIB_POS	0
#define ATTRIB_NORMAL	1
#define ATTRIB_COLOR	2
#define ATTRIB_WEIGHTS	3
#define ATTRIB_INDICES	4
#define ATTRIB_TEXCOORDS0	5
#define ATTRIB_TEXCOORDS1	6

layout(location = ATTRIB_NORMAL)	in vec3 in_normal;
layout(location = ATTRIB_COLOR)	in vec4 in_color;
layout(location = ATTRIB_WEIGHTS)	in vec4 in_weights;
layout(location = ATTRIB_INDICES)	in uvec4 in_indices;
layout(location = ATTRIB_TEXCOORDS0)	in vec2 in_tex0;
layout(location = ATTRIB_TEXCOORDS1)	in vec2 in_tex1;

#include "header_ubo.glsl"

#include "lights.glsl"

float DoFog(float w)
{
	return clamp((w - u_fogEnd)*u_fogRange, u_fogDisable, 1.0);
}

// gl clip space -> vulkan: flip y, z from [-w,w] to [0,w]
vec4 ToVulkanClip(vec4 p)
{
	p.y = -p.y;
	p.z = (p.z + p.w)*0.5;
	return p;
}
