#version 450
#extension GL_GOOGLE_include_directive : require

// the cloud layer at half resolution, a texel per 2x2 pixels: marched through between its bottom and top, the
// density from a tiling noise, the coverage cutting it off, lit by the sun through what's above and by the sky.
// rgb is the colour, premultiplied, a how much of what's behind shows. HIGH marches more, its light through
// more and erodes the edges with the finer noise

#include "clouds.glsl"
#include "cloudshape.glsl"
#include "cloudhidden.glsl"

layout(location = 0) out vec4 fragColor;

#ifdef HIGH
#define STEPS 40
#define LIGHT_STEPS 4
#else
#define STEPS 16
#define LIGHT_STEPS 1
#endif

// keep in sync with CLOUD_TILE in vkrt.cpp, a whole number of tiles in it
const float DETAIL_FREQ = 1.0/1500.0;
const float SIGMA = 0.02;	// extinction per unit at a density of 1
const float LIGHT_STEP = 70.0;
const float LIGHT_SIGMA = 0.008;	// less towards the sun, it scatters on through them
const float KNEE = 0.5;	// brighter than this rolls off
const float WHITE = 0.8;	// towards this, the game's colour filter brightens it on to white

// HIGH erodes the edges with the finer noise, not on the way to the sun
float
Density(vec3 p, float h, bool detail)
{
	float d = CloudShape(p, h, u_sunColor.w);
#ifdef HIGH
	if(detail && d > 0.0)
		d = Remap(d, 0.35*(1.0 - texture(u_noise, p*DETAIL_FREQ).g), 1.0);
#endif
	return d;
}

// henyey-greenstein, 1 on average
float
Phase(float c, float g)
{
	float k = 1.0 + g*g - 2.0*g*c;
	return (1.0 - g*g)/(k*sqrt(k));
}

void
main(void)
{
	// optimisation: a texel of each 2x2 a frame, cloudsresolve.frag fills in the rest
	ivec2 texel = ivec2(gl_FragCoord.xy)*u_pattern.z + u_pattern.xy;
	vec2 at = vec2(texel) + 0.5;
	vec3 dir = TexelRay(at);
	vec2 span = LayerSpan(dir);
	float t0 = span.x;
	float t1 = span.y;
	if(t0 >= t1){
		fragColor = vec4(0.0, 0.0, 0.0, 1.0);
		return;
	}
	// optimisation: nor where what's drawn hides it
	if(TexelHidden(texel)){
		fragColor = HIDDEN;
		return;
	}
	float bottom = u_camPos.w;

	// the steps start staggered by an interleaved gradient noise, the blend's filter smooths it
	float dt = (t1 - t0)/float(STEPS);
	float t = t0 + dt*fract(52.9829189*fract(dot(at, vec2(0.06711056, 0.00583715))));
	float c = dot(dir, u_sun.xyz);
	// brighter round the sun, a little back towards it
	float phase = mix(Phase(c, 0.35), Phase(c, -0.2), 0.3);
	vec3 color = vec3(0.0);
	float through = 1.0;
	for(int i = 0; i < STEPS; i++){
		vec3 p = u_camPos.xyz + dir*t;
		float h = (p.z - bottom)/u_sun.w;
		float d = Density(p, h, true);
		if(d > 0.0){
			// the sun through what's above, darker inside where it's denser
			float ld = 0.0;
			for(int j = 0; j < LIGHT_STEPS; j++){
				vec3 lp = p + u_sun.xyz*(LIGHT_STEP*(float(j) + 0.5));
				ld += Density(lp, (lp.z - bottom)/u_sun.w, false);
			}
			// what's scattered more than once gets deeper in
			float od = ld*LIGHT_STEP*LIGHT_SIGMA*4.0/float(LIGHT_STEPS);
			float sun = max(exp(-od), 0.35*exp(-0.25*od));
			float powder = 1.0 - 0.5*exp(-d*SIGMA*dt*2.0);
			vec3 lit = u_sunColor.rgb*sun*phase*powder + u_ambient.rgb*(0.6 + 0.6*h);
			float tr = exp(-d*SIGMA*dt);
			color += through*lit*(1.0 - tr);
			through *= tr;
			if(through < 0.02)
				break;
		}
		t += dt;
	}
	// what's bright rolls off, round the sun they'd burn out
	float cover = 1.0 - through;
	if(cover > 0.0){
		vec3 col = color/cover;
		vec3 over = max(col - KNEE, 0.0);
		col = min(col, KNEE) + (WHITE - KNEE)*over/(over + WHITE - KNEE);
		color = col*cover;
	}
	// into the haze towards the horizon
	float fade = 1.0 - smoothstep(0.4*FAR, FAR, t0);
	fragColor = vec4(color*fade, mix(1.0, through, fade));
}
