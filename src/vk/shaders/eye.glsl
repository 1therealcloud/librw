// shared by eyemeter.comp and eyeadapt.frag, keep the bindings in sync with EYE_BINDING_ in vkrt.cpp

// the frame as the scene left it, the camera's viewport, top row first
layout(set = 0, binding = 0) uniform sampler2D u_frame;

// the frame's 8-bit colours are about this power of the light
const float GAMMA = 2.2;

vec3
Decode(vec3 c)
{
	return pow(c, vec3(GAMMA));
}

vec3
Encode(vec3 c)
{
	return pow(c, vec3(1.0/GAMMA));
}
