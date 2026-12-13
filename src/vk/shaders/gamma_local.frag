#version 450

// gamma.frag's curve, the frame read where it's drawn (dynamic rendering local read)
layout(input_attachment_index = 0, set = 0, binding = 0) uniform subpassInput frame;
layout(push_constant) uniform Push { float exponent; };

layout(location = 0) out vec4 fragColor;

void
main(void)
{
	vec3 c = subpassLoad(frame).rgb;
	fragColor = vec4(pow((c*255.0 + 1.0)/256.0, vec3(exponent)), 1.0);
}
