#version 450
#extension GL_GOOGLE_include_directive : require

// ssao.frag with the ground truth estimator (Jimenez et al. 2016, as in XeGTAO), written as rttrace.frag writes it
// for rtshadow.frag. per texel a slice of the view, its horizons on both sides within the radius, the cosine weighted
// open part between them. the texel's place in its 4x4 block picks the slice, rtshadow.frag averages the block's 16

#include "rtcommon.glsl"

layout(location = 0) out vec4 fragData;

const float SKY = 60000.0;
// steps on each side. optimisation: 4, as many reads as ssao.frag's 8, the block's 16 slices make up for it
const int STEPS = 4;
// in pixels, further steps are cache misses and close up the radius would cover the screen
const float MAX_RADIUS = 96.0;
// the last part of the radius occluders fade out over, so its edge doesn't show
const float FALLOFF = 0.6;
// how much a horizon sinks towards a lower step, so thin things (poles, fences, legs) don't occlude like a wall
const float THIN = 0.3;
const float PI = 3.14159265;
const float HALF_PI = 1.57079633;

// bayer order, so any 2x2 has slices spread over the half turn, rtshadow.frag weighs only part of the block at edges.
// optimisation: from the bits, not a runtime indexed array
int
Bayer(ivec2 p)
{
	int a = p.x ^ p.y;
	return (a & 1) << 3 | (p.y & 1) << 2 | (a & 2) | (p.y >> 1 & 1);
}

// Position between pixels
vec3
PositionAt(vec2 p, float depth)
{
	vec2 ndc = (p + 0.5)*u_pixelToNdc.xy + u_pixelToNdc.zw;
	vec4 v = u_invViewProj * vec4(ndc, depth*2.0 - 1.0, 1.0);
	return v.xyz/v.w;
}

// optimisation: acos within 0.0007 (XeGTAO's)
float
FastAcos(float x)
{
	float a = abs(x);
	float r = (-0.156583*a + HALF_PI)*sqrt(1.0 - a);
	return x >= 0.0 ? r : PI - r;
}

// the cosine weighted visibility of the slice from the view up to the horizon at angle h, n the normal's
float
Arc(float h, float n, float sinN, float cosN)
{
	return 0.25*(cosN + 2.0*h*sinN - cos(2.0*h - n));
}

void
main(void)
{
	ivec2 block = ivec2(gl_FragCoord.xy);
	ivec2 px;
	float depth = BlockPixel(block, px);
	if(depth >= 1.0){
		fragData = vec4(1.0, SKY, 1.0, 0.0);
		return;
	}
	vec3 pos = Position(px, depth);
	float dist = length(pos);
	vec3 n = Normal(px, pos, depth);
	float amount = 1.0 - smoothstep(0.75*u_ao.z, u_ao.z, dist);
	if(n == vec3(0.0) || amount <= 0.0){
		fragData = vec4(1.0, dist, 1.0, 0.0);
		return;
	}

	float radius = min(u_ao.y*u_ao.w/dist, MAX_RADIUS);
	// too small to find anything but its own surface
	if(radius < 2.0){
		fragData = vec4(1.0, dist, 1.0, 0.0);
		return;
	}
	ivec2 k = block & 3;
	// the slice over half a turn, both sides marched. the steps' jitter from the transposed place, so neighbouring
	// slices differ
	float phi = (float(Bayer(k)) + 0.5)*(PI/16.0);
	float jitter = (float(Bayer(k.yx)) + 0.5)/16.0;
	vec2 dir = vec2(cos(phi), sin(phi));

	// the slice's plane through the view and the screen's direction, its axis square to it
	vec3 view = -pos/dist;
	vec3 side = PositionAt(vec2(px) + dir, depth) - pos;
	side = normalize(side - view*dot(side, view));
	vec3 axis = cross(side, view);
	// the normal in the slice, its angle from the view towards side
	vec3 pn = n - axis*dot(n, axis);
	float pnLen = length(pn);
	if(pnLen < 0.001){
		fragData = vec4(1.0, dist, 1.0, 0.0);
		return;
	}
	float cosN = clamp(dot(pn, view)/pnLen, 0.0, 1.0);
	float sinN = sign(dot(pn, side))*sqrt(1.0 - cosN*cosN);
	float angN = sign(sinN)*FastAcos(cosN);

	// the depth buffer is coarser further away, the origin above the surface so its own neighbours don't occlude
	vec3 origin = pos + n*(0.02 + 0.002*dist);
	// the horizons' cosines from the view on both sides, at least the surface's tangent
	float low0 = -sinN;
	float low1 = sinN;
	float h0 = low0;
	float h1 = low1;
	float falloffScale = 1.0/(FALLOFF*u_ao.y);
	for(int i = 0; i < STEPS; i++){
		// more of the steps close by, where the occlusion changes the most
		float s = (float(i) + jitter)/float(STEPS);
		float t = 1.0 + (radius - 1.0)*s*s;
		ivec2 o = ivec2(round(dir*t));
		for(int j = 0; j < 2; j++){
			ivec2 p = j == 0 ? px + o : px - o;
			if(!Inside(p))
				continue;
			float d = Depth(p);
			if(d >= 1.0)
				continue;
			vec3 v = Position(p, d) - origin;
			float len = length(v);
			if(len < 0.001)
				continue;
			// further than the radius it doesn't occlude, it fades out before
			float w = clamp((u_ao.y - len)*falloffScale, 0.0, 1.0);
			float low = j == 0 ? low0 : low1;
			float c = mix(low, dot(v, view)/len, w);
			float h = j == 0 ? h0 : h1;
			h = c > h ? c : mix(h, c, THIN);
			if(j == 0)
				h0 = h;
			else
				h1 = h;
		}
	}
	// the horizons' angles, within the hemisphere above the surface
	float a0 = angN + min(FastAcos(h0) - angN, HALF_PI);
	float a1 = angN + max(-FastAcos(h1) - angN, -HALF_PI);
	float visible = Arc(a0, angN, sinN, cosN) + Arc(a1, angN, sinN, cosN);
	// over the slice's unoccluded visibility, so open is 1 with nothing in the way and the block's average needs no
	// weights
	float open = clamp(visible/(cosN + angN*sinN), 0.0, 1.0);
	fragData = vec4(1.0, dist, mix(1.0, open, amount), 0.0);
}
