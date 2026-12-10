#version 450
#extension GL_GOOGLE_include_directive : require

// the half resolution shadow, occlusion and lights (LIGHTS) of rttrace.frag on the camera's pixels: what's there
// is scaled by the alpha, less where the sun doesn't reach, by the stencil shadows' strength, and where it's
// occluded, and lit by the colour. the traced blocks around a pixel are weighted by how close their distance is
// to the pixel's, so edges don't bleed: the shadow's and the lights' 2x2 bilinearly, the occlusion's 4x4, a whole
// block of its directions, evenly

#include "rtcommon.glsl"

layout(set = 0, binding = 3) uniform sampler2D u_trace;
#ifdef LIGHTS
layout(set = 0, binding = 5) uniform sampler2D u_light;
#endif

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
	// the sun and the lights bilinearly
	float lit = 0.0;
	float clouds = 0.0;
	vec3 light = vec3(0.0);
	float sum = 0.0;
	// optimisation: the occlusion's 4x4 reads these again
	vec2 mid[4];
	for(int i = 0; i < 4; i++){
		ivec2 o = ivec2(i & 1, i >> 1);
		ivec2 t = clamp(h0 + o, ivec2(0), last);
		vec4 v = texelFetch(u_trace, t, 0);
		mid[i] = v.gb;
		vec2 b = mix(1.0 - f, f, vec2(o));
		float w = b.x*b.y/(tolerance + abs(v.g - dist));
		lit += v.r*w;
		clouds += v.a*w;
#ifdef LIGHTS
		light += texelFetch(u_light, t, 0).rgb*w;
#endif
		sum += w;
	}
	lit = sum > 0.0 ? lit/sum : 1.0;
	clouds = sum > 0.0 ? clouds/sum : 1.0;
	light = sum > 0.0 ? light/sum : vec3(0.0);
	// optimisation: the later stages only where the first's not enough
	if(u_stage > 0u && max(light.r, max(light.g, light.b)) <= 1.0)
		discard;
	// the occlusion over the 4x4 block
	float open = 1.0;
	if(u_ao.x > 0.0){
		open = 0.0;
		float aoSum = 0.0;
		for(int i = 0; i < 16; i++){
			ivec2 o = ivec2(i & 3, i >> 2) - 1;
			bool inMid = all(greaterThanEqual(o, ivec2(0))) && all(lessThanEqual(o, ivec2(1)));
			vec2 v = inMid ? mid[o.x + o.y*2] : texelFetch(u_trace, clamp(h0 + o, ivec2(0), last), 0).gb;
			float d = abs(v.x - dist)/tolerance;
			float w = 1.0/(1.0 + d*d);
			open += v.y*w;
			aoSum += w;
		}
		open = aoSum > 0.0 ? open/aoSum : 1.0;
	}
	// both darken what's under them, the lights add to it
	// under a cloud there's no sun for the casters to shadow
	float shadow = (1.0 - lit)*u_sun.w*clouds;
	float a = 1.0 - (1.0 - shadow)*(1.0 - (1.0 - clouds)*u_cloudCover.y)*(1.0 - (1.0 - open)*u_ao.x);
	// only the sky lights the sun's shadows, they take its colour, less where it's hidden. the blend scales
	// what's there by the alpha and the colour, the alpha's the least of it
	vec3 keep = (1.0 - a)*mix(vec3(1.0), u_skyTint.rgb, shadow*open*u_skyTint.w);
	float least = min(keep.r, min(keep.g, keep.b));
	// the blend's colour is at most 1, what's there at most doubles. brighter lights over more stages, each
	// scaling what the last left by up to 2, 8 times in all
	vec3 l = min(light, 1.0);
	if(u_stage > 0u){
		vec3 scale = keep + l;
		vec3 rest = light - l;
		for(uint i = 1u; i <= u_stage; i++){
			l = min(rest/max(scale, 1.0/255.0), 1.0);
			rest -= l*scale;
			scale *= 1.0 + l;
		}
		if(max(l.r, max(l.g, l.b)) < 1.0/255.0)
			discard;
		fragColor = vec4(l, 1.0);
		return;
	}
	if(a < 1.0/255.0 && max(l.r, max(l.g, l.b)) < 1.0/255.0)
		discard;
	fragColor = vec4(min(l + keep - least, 1.0), least);
}
