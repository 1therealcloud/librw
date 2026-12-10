#version 450
#extension GL_GOOGLE_include_directive : require

// rtwet.frag's half resolution reflection on the camera's pixels that face up, by the wetness, the fresnel and the
// puddles: what's there is darkened a little and the reflection goes over it. the traced blocks around a pixel are
// weighted bilinearly by how close their distance is to the pixel's, so edges don't bleed, the dry ones count for
// nothing reflected

#include "rtcommon.glsl"

layout(set = 0, binding = 3) uniform sampler2D u_trace;

layout(location = 0) out vec4 fragColor;

// the ground faces up from the first, all of it from the second. keep in sync with rtwet.frag
const float WET_UP_LOW = 0.8;
const float WET_UP_HIGH = 0.9;
// how much it reflects head on, and at most
const float WET_F0 = 0.02;
const float WET_STRENGTH = 0.8;
// how much darker the wet ground is
const float WET_DARKEN = 0.25;
// the puddles: how big the noise is in the world, and how wet between them
const float PUDDLE_SCALE = 0.15;
const float PUDDLE_DAMP = 0.4;

float
Hash(vec2 p)
{
	vec3 p3 = fract(vec3(p.xyx)*0.1031);
	p3 += dot(p3, p3.yzx + 33.33);
	return fract((p3.x + p3.y)*p3.z);
}

// smooth, the same every frame
float
ValueNoise(vec2 x)
{
	vec2 p = floor(x);
	vec2 f = fract(x);
	f = f*f*(3.0 - 2.0*f);
	return mix(mix(Hash(p), Hash(p + vec2(1.0, 0.0)), f.x), mix(Hash(p + vec2(0.0, 1.0)), Hash(p + vec2(1.0, 1.0)), f.x), f.y);
}

void
main(void)
{
	ivec2 px = ivec2(gl_FragCoord.xy);
	float depth = Depth(px);
	if(depth >= 1.0)
		discard;
	vec3 pos = Position(px, depth);
	float dist = length(pos);
	if(dist >= u_ao.z)
		discard;
	float up = smoothstep(WET_UP_LOW, WET_UP_HIGH, Normal(px, pos, depth).z);
	if(up <= 0.0)
		discard;

	vec2 h = (vec2(px - u_rect.xy) + 0.5)*0.5 - 0.5;
	ivec2 h0 = ivec2(floor(h));
	vec2 f = h - vec2(h0);
	ivec2 last = (u_rect.zw + 1)/2 - 1;
	float tolerance = 0.02*dist + 0.05;
	vec3 refl = vec3(0.0);
	float wet = 0.0;
	float sum = 0.0;
	for(int i = 0; i < 4; i++){
		ivec2 o = ivec2(i & 1, i >> 1);
		vec4 v = texelFetch(u_trace, clamp(h0 + o, ivec2(0), last), 0);
		vec2 b = mix(1.0 - f, f, vec2(o));
		float w = b.x*b.y/(tolerance + abs(abs(v.a) - dist));
		if(v.a > 0.0){
			refl += v.rgb*w;
			wet += w;
		}
		sum += w;
	}
	if(wet <= 0.0)
		discard;
	refl /= wet;

	vec2 world = pos.xy + u_camPos.xy;
	float puddle = 0.65*ValueNoise(world*PUDDLE_SCALE) + 0.35*ValueNoise(world*PUDDLE_SCALE*2.7 + 17.0);
	puddle = mix(PUDDLE_DAMP, 1.0, smoothstep(0.4, 0.65, puddle));
	float w = u_ao.x*up*(wet/sum)*puddle*(1.0 - smoothstep(u_ao.y, u_ao.z, dist));
	float cosView = clamp(-pos.z/dist, 0.0, 1.0);
	float k = w*WET_STRENGTH*(WET_F0 + (1.0 - WET_F0)*pow(1.0 - cosView, 5.0));
	if(k < 1.0/255.0 && w*WET_DARKEN < 1.0/255.0)
		discard;
	// premultiplied, what's there scaled by the alpha
	fragColor = vec4(refl*k, (1.0 - k)*(1.0 - w*WET_DARKEN));
}
