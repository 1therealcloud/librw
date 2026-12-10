#version 450
#extension GL_GOOGLE_include_directive : require

// the ray traced half resolution pass gathered over the frames: the history, where this texel was last frame, mixed
// with this frame's. the rays turn every frame, the history averages them. a history that isn't the same surface,
// its distance from the last camera too different, is dropped, and it's kept within what's round the texel this
// frame, so what moves or changes doesn't trail behind

#define ACCUMULATE
#include "rtcommon.glsl"

layout(set = 0, binding = 3) uniform sampler2D u_trace;
layout(set = 0, binding = 5) uniform sampler2D u_light;
layout(set = 0, binding = 7) uniform sampler2D u_histTrace;
layout(set = 0, binding = 8) uniform sampler2D u_histLight;

layout(location = 0) out vec4 fragData;
layout(location = 1) out vec4 lightData;

const float SKY = 60000.0;

void
main(void)
{
	ivec2 block = ivec2(gl_FragCoord.xy);
	ivec2 last = (u_rect.zw + 1)/2 - 1;
	vec4 cur = texelFetch(u_trace, block, 0);
	vec4 curLight = texelFetch(u_light, block, 0);
	fragData = cur;
	lightData = curLight;
	if(u_camDelta.w == 0.0)
		return;

	// what's round it this frame
	vec4 lo = cur, hi = cur;
	vec4 loLight = curLight, hiLight = curLight;
	for(int i = 0; i < 9; i++){
		ivec2 t = clamp(block + ivec2(i % 3, i / 3) - 1, ivec2(0), last);
		vec4 v = texelFetch(u_trace, t, 0);
		vec4 l = texelFetch(u_light, t, 0);
		lo = min(lo, v);
		hi = max(hi, v);
		loLight = min(loLight, l);
		hiLight = max(hiLight, l);
	}

	// where it was, the sky far off
	ivec2 px;
	float depth = BlockPixel(block, px);
	bool sky = cur.g >= SKY;
	vec3 prev = Position(px, sky ? 1.0 : depth) + (sky ? vec3(0.0) : u_camDelta.xyz);
	vec4 clip = u_reproject * vec4(prev, 1.0);
	if(clip.w <= 0.0)
		return;
	vec2 p = (clip.xy/clip.w - u_pixelToNdc.zw)/u_pixelToNdc.xy - 0.5;
	vec2 h = (p - vec2(u_rect.xy) + 0.5)*0.5 - 0.5;
	ivec2 h0 = ivec2(floor(h));
	vec2 f = h - vec2(h0);
	float expect = sky ? SKY : length(prev);
	float tolerance = 0.05*expect + 0.1;
	vec4 hist = vec4(0.0);
	vec4 histLight = vec4(0.0);
	float sum = 0.0;
	for(int i = 0; i < 4; i++){
		ivec2 o = ivec2(i & 1, i >> 1);
		ivec2 t = h0 + o;
		if(any(lessThan(t, ivec2(0))) || any(greaterThan(t, last)))
			continue;
		vec4 v = texelFetch(u_histTrace, t, 0);
		if(abs(v.g - expect) > tolerance)
			continue;
		vec2 b = mix(1.0 - f, f, vec2(o));
		float w = b.x*b.y + 0.0001;
		hist += v*w;
		histLight += texelFetch(u_histLight, t, 0)*w;
		sum += w;
	}
	if(sum <= 0.0)
		return;
	hist = clamp(hist/sum, lo, hi);
	histLight = clamp(histLight/sum, loLight, hiLight);
	fragData = vec4(mix(hist.r, cur.r, u_accum.x), cur.g, mix(hist.ba, cur.ba, u_accum.x));
	lightData = mix(histLight, curLight, u_accum.y);
}
