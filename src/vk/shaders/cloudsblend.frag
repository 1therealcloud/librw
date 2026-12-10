#version 450
#extension GL_GOOGLE_include_directive : require

// the half resolution cloud layer of clouds.frag over the sky, before the scene is drawn: filtered over 4x4 of its
// texels, which smooths its staggered steps, then blended over what's there

#include "clouds.glsl"

layout(set = 0, binding = 3) uniform sampler2D u_clouds;

layout(location = 0) out vec4 fragColor;

void
main(void)
{
	vec2 size = vec2(textureSize(u_clouds, 0));
	vec2 uv = (vec2(ivec2(gl_FragCoord.xy) - u_rect.xy) + 0.5)*0.5/size;
	// not past the texels written, the image can be bigger
	vec2 lo = 0.5/size;
	vec2 hi = (vec2((u_rect.zw + 1)/2) - 0.5)/size;
	vec2 o = 0.75/size;
	vec4 c = 0.25*(texture(u_clouds, clamp(uv + vec2(-o.x, -o.y), lo, hi)) +
		texture(u_clouds, clamp(uv + vec2(o.x, -o.y), lo, hi)) +
		texture(u_clouds, clamp(uv + vec2(-o.x, o.y), lo, hi)) +
		texture(u_clouds, clamp(uv + vec2(o.x, o.y), lo, hi)));
	if(c.a > 0.998)
		discard;
	fragColor = c;
}
