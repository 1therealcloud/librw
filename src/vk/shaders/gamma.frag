#version 450

// the curve of the brightness setting's gamma ramp, indexed by the 8-bit value as d3d's was
layout(set = 0, binding = 0) uniform sampler2D frame;
layout(push_constant) uniform Push { float exponent; };

layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 fragColor;

void
main(void)
{
	vec3 c = textureLod(frame, v_uv, 0.0).rgb;
	fragColor = vec4(pow((c*255.0 + 1.0)/256.0, vec3(exponent)), 1.0);
}
