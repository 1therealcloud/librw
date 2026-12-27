#version 450
#extension GL_GOOGLE_include_directive : require
#define READER
#include "cmaa2.glsl"

// DeferredColorApply2x2CS of cmaa2.glsl's original: the average of the pixel's colours

layout(location = 0) flat in uint v_item;
layout(location = 0) out vec4 fragColor;

const int MAX_ITEMS = 32;
const float SIMPLE_WEIGHT = 0.8;
const float COMPLEX_WEIGHT = 1.8;

void
main()
{
	ivec2 p = ivec2(gl_FragCoord.xy) & 1;
	uint pixel = uint(p.y*2 + p.x);
	vec4 sum = vec4(0.0);
	uint item = v_item;
	for(int i = 0; i < MAX_ITEMS && item != NO_ITEM; i++){
		uvec2 val = u_items[item & ITEM_INDEX_MASK];
		if(item>>30 == pixel)
			sum += vec4(UnpackColor(val.y), 1.0)*((item>>26 & 1u) != 0 ? COMPLEX_WEIGHT : SIMPLE_WEIGHT);
		item = val.x;
	}
	if(sum.a == 0.0)
		discard;
	fragColor = vec4(sum.rgb/sum.a, 1.0);
}
