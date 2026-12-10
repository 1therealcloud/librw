#version 450
#extension GL_GOOGLE_include_directive : require

// the light the air scatters towards the camera, added to what's there. the sun's: how far along the view the air
// was in the sun (rttrace.frag's light a), upsampled as rtshadow.frag does, brightest looking towards the sun. where
// the sun's hidden along the view there's less, its shafts between what casts shadows. the lights' haze:
// rtlightscatter.frag's, upsampled the same way. u_stage says which of them

#include "rtcommon.glsl"

layout(set = 0, binding = 3) uniform sampler2D u_trace;
layout(set = 0, binding = 5) uniform sampler2D u_light;
layout(set = 0, binding = 10) uniform sampler2D u_haze;

layout(location = 0) out vec4 fragColor;

const float SKY = 60000.0;
// how much more of it goes forward, Henyey-Greenstein's g
const float FORWARD = 0.7;
// u_stage's bits, keep in sync with vkrt.cpp's SCATTER_
const uint SCATTER_SUN = 1u;
const uint SCATTER_LIGHTS = 2u;

// the frame's 8-bit, a smooth glow over a dark sky bands in rings without this
float
Dither(ivec2 px)
{
	return fract(52.9829189*fract(dot(vec2(px), vec2(0.06711056, 0.00583715)))) - 0.5;
}

void
main(void)
{
	ivec2 px = ivec2(gl_FragCoord.xy);
	float depth = Depth(px);
	bool sky = depth >= 1.0;
	vec3 pos = Position(px, sky ? 1.0 : depth);
	float dist = sky ? SKY : length(pos);

	vec2 h = (vec2(px - u_rect.xy) + 0.5)*0.5 - 0.5;
	ivec2 h0 = ivec2(floor(h));
	vec2 f = h - vec2(h0);
	ivec2 last = (u_rect.zw + 1)/2 - 1;
	float tolerance = 0.02*dist + 0.05;
	bool sun = (u_stage & SCATTER_SUN) != 0u;
	bool lights = (u_stage & SCATTER_LIGHTS) != 0u;
	float lit = 0.0;
	vec3 haze = vec3(0.0);
	float sum = 0.0;
	for(int i = 0; i < 4; i++){
		ivec2 o = ivec2(i & 1, i >> 1);
		ivec2 t = clamp(h0 + o, ivec2(0), last);
		vec2 b = mix(1.0 - f, f, vec2(o));
		float w = b.x*b.y/(tolerance + abs(texelFetch(u_trace, t, 0).g - dist));
		if(sun)
			lit += texelFetch(u_light, t, 0).a*w;
		if(lights)
			haze += texelFetch(u_haze, t, 0).rgb*w;
		sum += w;
	}
	lit = sum > 0.0 ? lit/sum : 0.0;
	haze = sum > 0.0 ? haze/sum : vec3(0.0);

	vec3 add = vec3(0.0);
	if(sun){
		// 1 looking at the sun
		float c = dot(normalize(pos), u_sun.xyz);
		float g2 = FORWARD*FORWARD;
		float phase = (1.0 - g2)/pow(1.0 + g2 - 2.0*FORWARD*c, 1.5)*(1.0 - FORWARD)*(1.0 - FORWARD)/(1.0 + FORWARD);
		add += u_scatter.rgb*(1.0 - exp(-lit*u_scatter.w))*phase;
	}
	// a lot of the haze saturates softly
	if(lights)
		add += 1.0 - exp(-haze);
	add += Dither(px)/255.0;
	if(max(add.r, max(add.g, add.b)) < 0.5/255.0)
		discard;
	add = max(add, 0.0);
	fragColor = vec4(add, 1.0);
}
