#version 450
#extension GL_GOOGLE_include_directive : require

// the sun's light the air scatters towards the camera, added to what's there: how far along the view the air was
// in the sun (rttrace.frag's light a), upsampled as rtshadow.frag does, brightest looking towards the sun. where
// the sun's hidden along the view there's less, its shafts between what casts shadows

#include "rtcommon.glsl"

layout(set = 0, binding = 3) uniform sampler2D u_trace;
layout(set = 0, binding = 5) uniform sampler2D u_light;

layout(location = 0) out vec4 fragColor;

const float SKY = 60000.0;
// how much more of it goes forward, Henyey-Greenstein's g
const float FORWARD = 0.7;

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
	float lit = 0.0;
	float sum = 0.0;
	for(int i = 0; i < 4; i++){
		ivec2 o = ivec2(i & 1, i >> 1);
		ivec2 t = clamp(h0 + o, ivec2(0), last);
		vec2 b = mix(1.0 - f, f, vec2(o));
		float w = b.x*b.y/(tolerance + abs(texelFetch(u_trace, t, 0).g - dist));
		lit += texelFetch(u_light, t, 0).a*w;
		sum += w;
	}
	lit = sum > 0.0 ? lit/sum : 0.0;

	// 1 looking at the sun
	float c = dot(normalize(pos), u_sun.xyz);
	float g2 = FORWARD*FORWARD;
	float phase = (1.0 - g2)/pow(1.0 + g2 - 2.0*FORWARD*c, 1.5)*(1.0 - FORWARD)*(1.0 - FORWARD)/(1.0 + FORWARD);
	vec3 add = u_scatter.rgb*(1.0 - exp(-lit*u_scatter.w))*phase;
	if(max(add.r, max(add.g, add.b)) < 1.0/255.0)
		discard;
	fragColor = vec4(add, 1.0);
}
