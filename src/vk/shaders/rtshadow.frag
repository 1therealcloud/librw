#version 450
#extension GL_GOOGLE_include_directive : require

// the half resolution shadow of rttrace.frag on the camera's pixels, blended as the stencil shadows' rectangle
// was: black with the strength as alpha where the sun doesn't reach. the traced blocks around a pixel are
// weighted bilinearly and by how close their distance is to the pixel's, so edges don't bleed

#include "rtcommon.glsl"

layout(set = 0, binding = 3) uniform sampler2D u_trace;

layout(location = 0) out vec4 fragColor;

void
main(void)
{
	ivec2 px = ivec2(gl_FragCoord.xy);
	float depth = Depth(px);
	// the sky
	if(depth >= 1.0)
		discard;
	vec3 pos = Position(px, depth);
	float dist = length(pos);

	vec2 h = (vec2(px - u_rect.xy) + 0.5)*0.5 - 0.5;
	ivec2 h0 = ivec2(floor(h));
	vec2 f = h - vec2(h0);
	ivec2 last = (u_rect.zw + 1)/2 - 1;
	float tolerance = 0.02*dist + 0.05;
	float lit = 0.0;
	float sum = 0.0;
	for(int i = 0; i < 4; i++){
		ivec2 o = ivec2(i & 1, i >> 1);
		vec2 t = texelFetch(u_trace, clamp(h0 + o, ivec2(0), last), 0).rg;
		vec2 b = mix(1.0 - f, f, vec2(o));
		float w = b.x*b.y/(tolerance + abs(t.g - dist));
		lit += t.r*w;
		sum += w;
	}
	lit = sum > 0.0 ? lit/sum : 1.0;
	float a = (1.0 - lit)*u_sun.w;
	if(a < 1.0/255.0)
		discard;
	fragColor = vec4(0.0, 0.0, 0.0, a);
}
