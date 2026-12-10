#version 450
#extension GL_GOOGLE_include_directive : require

// the half resolution cloud layer from clouds.frag's march of a texel in each 2x2: those as marched, the others
// from the last frame's where it saw them, else from the marched ones round them

#include "clouds.glsl"
#include "cloudhidden.glsl"

layout(set = 0, binding = 3) uniform sampler2D u_marched;
layout(set = 0, binding = 7) uniform sampler2D u_history;

layout(location = 0) out vec4 fragColor;

// filtered over the 2x2 texels round p, those hidden left out. false when they all are
bool
Filtered(sampler2D img, vec2 p, ivec2 size, out vec4 c)
{
	vec2 base = floor(p);
	vec2 f = p - base;
	c = vec4(0.0);
	float sum = 0.0;
	for(int i = 0; i < 4; i++){
		ivec2 o = ivec2(i & 1, i >> 1);
		vec4 v = texelFetch(img, clamp(ivec2(base) + o, ivec2(0), size - 1), 0);
		float w = (o.x == 1 ? f.x : 1.0 - f.x)*(o.y == 1 ? f.y : 1.0 - f.y);
		if(v.a >= 0.0 && w > 0.0){
			c += v*w;
			sum += w;
		}
	}
	if(sum < 1e-3)
		return false;
	c /= sum;
	return true;
}

void
main(void)
{
	ivec2 texel = ivec2(gl_FragCoord.xy);
	ivec2 size = (u_rect.zw + 1)/2;
	if(texel - (texel/2)*2 == u_pattern.xy){
		fragColor = texelFetch(u_marched, texel/2, 0);
		return;
	}
	vec3 dir = TexelRay(vec2(texel) + 0.5);
	vec2 span = LayerSpan(dir);
	if(span.x >= span.y){
		fragColor = vec4(0.0, 0.0, 0.0, 1.0);
		return;
	}

	// where the last frame saw the layer along the ray: where it enters, inside it half way through
	float t = span.x > 0.0 ? span.x : 0.5*span.y;
	vec4 clip = u_reproject*vec4(dir*t + u_camDelta.xyz, 1.0);
	if(clip.w > 0.0){
		vec2 pixel = (clip.xy/clip.w - u_pixelToNdc.zw)/u_pixelToNdc.xy;
		vec2 last = (pixel - vec2(u_rect.xy))*0.5 - 0.5;
		vec4 c;
		if(all(greaterThanEqual(last, vec2(-0.5))) && all(lessThanEqual(last, vec2(size) - 0.5))){
			if(Filtered(u_history, last, size, c)){
				fragColor = c;
				return;
			}
			// hidden then, it may still be
			if(TexelHidden(texel)){
				fragColor = HIDDEN;
				return;
			}
		}
	}
	// off the last frame's screen or hidden there: this frame's marched texels round it
	vec4 c;
	if(!Filtered(u_marched, (vec2(texel - u_pattern.xy))*0.5, (size + 1)/2, c))
		c = vec4(0.0, 0.0, 0.0, 1.0);
	fragColor = c;
}
