#version 450
#extension GL_GOOGLE_include_directive : require

// the half resolution shadow, occlusion and lights (LIGHTS) of rttrace.frag on the camera's pixels: what's there
// is scaled by the alpha, less where the sun doesn't reach, by the stencil shadows' strength, and where it's
// occluded, and lit by the colour. the traced blocks around a pixel are weighted by how close their distance is
// to the pixel's, so edges don't bleed, 4x4 of them: the shadow's and the lights' by a tent twice the bilinear's
// width, 2x2 left their rays' noise as a grid, the occlusion's evenly, a whole block of its directions.
// AO_ONLY for the screen space occlusion's, without the sun, the clouds and the lights

#include "rtcommon.glsl"

layout(set = 0, binding = 3) uniform sampler2D u_trace;
#ifdef LIGHTS
layout(set = 0, binding = 5) uniform sampler2D u_light;
#endif

layout(location = 0) out vec4 fragColor;

#ifdef AO_ONLY
// the sky's left out by the depth's bounds before it's shaded, see aoSkipsSky in vkrt.cpp
layout(early_fragment_tests) in;

// a 2x2 gather's texel at o, 0 or 1 on each axis
float
Texel(vec4 g, ivec2 o)
{
	vec2 row = o.y == 0 ? g.wz : g.xy;
	return o.x == 0 ? row.x : row.y;
}
#endif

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
#ifdef AO_ONLY
	// optimisation: the 4x4 texels in 2x2 gathers, from their first texels clamped to what's traced, each tap picks
	// the texel its clamped place has in its gather, as the single fetches read them
	ivec2 g0 = max(min(h0 - 1, last - 1), 0);
	ivec2 g1 = max(min(h0 + 1, last - 1), 0);
	ivec4 ox = clamp(h0.x + ivec4(-1, 0, 1, 2), 0, last.x) - ivec4(g0.x, g0.x, g1.x, g1.x);
	ivec4 oy = clamp(h0.y + ivec4(-1, 0, 1, 2), 0, last.y) - ivec4(g0.y, g0.y, g1.y, g1.y);
	vec2 scale = 1.0/vec2(textureSize(u_trace, 0));
	vec2 uv[4] = vec2[4](vec2(g0 + 1)*scale, vec2(g1.x + 1, g0.y + 1)*scale, vec2(g0.x + 1, g1.y + 1)*scale,
		vec2(g1 + 1)*scale);
	vec4 opens[4];
	for(int j = 0; j < 4; j++)
		opens[j] = textureGather(u_trace, uv[j], 2);
	// optimisation: nothing occluded leaves it as it is. texels the taps don't read can only keep it going
	vec4 least4 = min(min(opens[0], opens[1]), min(opens[2], opens[3]));
	if(min(min(least4.x, least4.y), min(least4.z, least4.w)) >= 1.0)
		discard;
	vec4 dists[4];
	for(int j = 0; j < 4; j++)
		dists[j] = textureGather(u_trace, uv[j], 1);
	float open = 0.0;
	float aoSum = 0.0;
	for(int i = 0; i < 16; i++){
		ivec2 o = ivec2(i & 3, i >> 2);
		int j = (o.x >> 1) + (o.y >> 1)*2;
		ivec2 t = ivec2(ox[o.x], oy[o.y]);
		float d = abs(Texel(dists[j], t) - dist)/tolerance;
		float near = 1.0/(1.0 + d*d);
		open += Texel(opens[j], t)*near;
		aoSum += near;
	}
	open = u_ao.x > 0.0 && aoSum > 0.0 ? open/aoSum : 1.0;
	float a = 1.0 - (1.0 - (1.0 - open)*u_ao.x);
	if(a < 1.0/255.0)
		discard;
	fragColor = vec4(0.0, 0.0, 0.0, 1.0 - a);
#else
	float lit = 0.0;
	float clouds = 0.0;
	vec3 light = vec3(0.0);
	float sum = 0.0;
	float open = 0.0;
	float aoSum = 0.0;
	// the tent's weights along each axis, for the texels at -1 to 2 from h0
	vec4 tx = vec4(1.0 - f.x, 2.0 - f.x, 1.0 + f.x, f.x)*0.5;
	vec4 ty = vec4(1.0 - f.y, 2.0 - f.y, 1.0 + f.y, f.y)*0.5;
	for(int i = 0; i < 16; i++){
		ivec2 o = ivec2(i & 3, i >> 2);
		ivec2 t = clamp(h0 + o - 1, ivec2(0), last);
		vec4 v = texelFetch(u_trace, t, 0);
		float d = abs(v.g - dist)/tolerance;
		float near = 1.0/(1.0 + d*d);
		float w = tx[o.x]*ty[o.y]*near;
		lit += v.r*w;
		clouds += v.a*w;
#ifdef LIGHTS
		light += texelFetch(u_light, t, 0).rgb*w;
#endif
		sum += w;
		open += v.b*near;
		aoSum += near;
	}
	lit = sum > 0.0 ? lit/sum : 1.0;
	clouds = sum > 0.0 ? clouds/sum : 1.0;
	light = sum > 0.0 ? light/sum : vec3(0.0);
	// optimisation: the later stages only where the first's not enough
	if(u_stage > 0u && max(light.r, max(light.g, light.b)) <= 1.0)
		discard;
	open = u_ao.x > 0.0 && aoSum > 0.0 ? open/aoSum : 1.0;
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
#endif
}
