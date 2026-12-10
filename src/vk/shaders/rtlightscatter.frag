#version 450
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference_uvec2 : require
#extension GL_GOOGLE_include_directive : require

// the lights' light the air scatters towards the camera: along the view up to what's drawn, within each light's
// range, none at its end. a point light's in closed form, the integral of its inverse square falloff. a spot light's
// at evenly spaced angles seen from it, over where the view crosses its cone, without noise. how bright is each
// light's haze, the game's by the weather and the time of day. optimisation: at half resolution, for one pixel of
// each 2x2 block of the camera's depth (BlockPixel) as rttrace.frag's, before it saturates. rtscatter.frag
// upsamples it by the trace's distance and adds it

#include "rtcommon.glsl"
#include "rtlights.glsl"

layout(location = 0) out vec4 fragData;

const float SKY = 60000.0;
// how much more of it goes forward, Henyey-Greenstein's g. less than the sun's, the lamps glow all round
const float FORWARD = 0.3;
// a spot light's steps over its cone
const int SPOT_STEPS = 10;

// henyey-greenstein, 1 on average over the sphere. c is the cosine between the light's way and the view's back
float
Phase(float c)
{
	float g2 = FORWARD*FORWARD;
	return (1.0 - g2)/pow(1.0 + g2 - 2.0*FORWARD*c, 1.5);
}

// the integral of 1/(k*k + u*u) - 1/rr from u = a to b: the inverse square falloff with the core in k, less what it
// is at the range, rr, so it ends smoothly there
float
Falloff(float a, float b, float k, float rr)
{
	return (atan(b/k) - atan(a/k))/k - (b - a)/rr;
}

// the part of the view from a to b inside a spot light's cone, l relative to the camera. false where there's none
bool
ClipCone(vec3 v, vec3 l, vec3 dir, float spotCos, inout float a, inout float b)
{
	// a cone wider than a half space isn't narrowed, the steps' falloff makes it
	if(spotCos <= 0.0)
		return true;
	vec3 w = -l;
	float vd = dot(v, dir);
	float wd = dot(w, dir);
	// in front of the light
	if(abs(vd) > 1e-5){
		float t = -wd/vd;
		if(vd > 0.0)
			a = max(a, t);
		else
			b = min(b, t);
	}else if(wd < 0.0)
		return false;
	// the double cone's quadric, the front one's left after the above
	float c2 = spotCos*spotCos;
	float qa = vd*vd - c2;
	float qb = 2.0*(vd*wd - c2*dot(v, w));
	float qc = wd*wd - c2*dot(w, w);
	// almost along its side, not narrowed
	if(abs(qa) < 1e-4)
		return a < b;
	float disc = qb*qb - 4.0*qa*qc;
	if(disc < 0.0)
		return qa > 0.0 && a < b;
	float q = sqrt(disc);
	float r0 = (-qb - q)/(2.0*qa);
	float r1 = (-qb + q)/(2.0*qa);
	float lo = min(r0, r1);
	float hi = max(r0, r1);
	// steeper than the cone it's inside past the roots, on the front one's side, else between them
	if(qa > 0.0){
		if(vd > 0.0)
			a = max(a, hi);
		else
			b = min(b, lo);
	}else{
		a = max(a, lo);
		b = min(b, hi);
	}
	return a < b;
}

void
main(void)
{
	ivec2 px;
	float depth = BlockPixel(ivec2(gl_FragCoord.xy), px);
	bool sky = depth >= 1.0;
	vec3 pos = Position(px, sky ? 1.0 : depth);
	float dist = sky ? SKY : length(pos);
	vec3 v = pos/length(pos);

	Lights ls = Lights(u_lights);
	vec3 sum = vec3(0.0);
	for(uint i = 0; i < u_numLights; i++){
		vec4 haze = ls.l[i].haze;
		if(max(haze.r, max(haze.g, haze.b)) <= 0.0)
			continue;
		vec4 posRange = ls.l[i].posRange;
		vec4 dirSpotCos = ls.l[i].dirSpotCos;
		vec3 l = posRange.xyz - u_camPos.xyz;
		// a point light's haze can be off it
		if(dirSpotCos.w == 0.0)
			l += dirSpotCos.xyz;
		float range = posRange.w;
		// the view's nearest point to the light, u along the view from it
		float t0 = dot(l, v);
		vec3 off = t0*v - l;
		float h2 = dot(off, off);
		if(h2 >= range*range)
			continue;
		float s = sqrt(range*range - h2);
		float a = max(t0 - s, 0.0);
		float b = min(t0 + s, dist);
		if(a >= b)
			continue;
		float k = max(sqrt(h2 + haze.w*haze.w), 0.01);
		float rr = range*range + haze.w*haze.w;
		if(dirSpotCos.w == 0.0){
			// the half towards the camera and the far one, each at the angle where it's brightest but for the
			// core: 45 degrees off the nearest point, or its end if that's nearer
			float m = clamp(t0, a, b);
			float un = max(a, t0 - k) - t0;
			float uf = min(b, t0 + k) - t0;
			float near = Falloff(a - t0, m - t0, k, rr)*Phase(-un*inversesqrt(un*un + h2 + 1e-6));
			float far = Falloff(m - t0, b - t0, k, rr)*Phase(-uf*inversesqrt(uf*uf + h2 + 1e-6));
			sum += haze.rgb*max(near + far, 0.0);
			continue;
		}
		if(!ClipCone(v, l, dirSpotCos.xyz, dirSpotCos.w, a, b))
			continue;
		// evenly spaced angles seen from the light, the inverse square's steps: each one's 1/k of the angle
		float ta = atan((a - t0)/k);
		float tb = atan((b - t0)/k);
		float step = (tb - ta)/float(SPOT_STEPS);
		float spot = 0.0;
		for(int j = 0; j < SPOT_STEPS; j++){
			float u = k*tan(ta + (float(j) + 0.5)*step);
			vec3 x = (t0 + u)*v - l;
			float d = length(x);
			vec3 to = x/max(d, 1e-4);
			// brightest along its axis, none past its cone, as rttrace.frag lights
			float c = clamp((dot(to, dirSpotCos.xyz) - dirSpotCos.w)/(1.0 - dirSpotCos.w), 0.0, 1.0);
			float window = max(1.0 - (k*k + u*u)/rr, 0.0);
			spot += c*c*window*Phase(-dot(to, v));
		}
		sum += haze.rgb*(spot*step/k);
	}
	fragData = vec4(sum, 0.0);
}
