#version 450

// the smaller world over the whole screen
layout(set = 0, binding = 0) uniform sampler2D scene;

layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 fragColor;

void
main(void)
{
	fragColor = vec4(textureLod(scene, v_uv, 0.0).rgb, 1.0);
}
