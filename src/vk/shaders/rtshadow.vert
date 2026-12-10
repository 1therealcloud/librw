#version 450

// full screen triangle of the ray traced shadows' passes, they work in pixels (rtcommon.glsl)

void
main(void)
{
	vec2 p = vec2((gl_VertexIndex << 1) & 2, gl_VertexIndex & 2)*2.0 - 1.0;
	gl_Position = vec4(p, 0.0, 1.0);
}
