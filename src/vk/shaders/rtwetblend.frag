#version 450
#extension GL_GOOGLE_include_directive : require

// rtwet.frag's half resolution reflection on the camera's pixels, by the wetness, the way they face (rtwet.glsl),
// the fresnel and the puddles: what's there is darkened and the reflection goes over it. the traced blocks around a
// pixel are weighted bilinearly by how close their distance is to the pixel's, so edges don't bleed, the dry ones
// count for nothing, those that mirror nothing for no reflection

#include "rtcommon.glsl"
#include "rtwet.glsl"

layout(set = 0, binding = 3) uniform sampler2D u_trace;

layout(location = 0) out vec4 fragColor;

// how much it reflects head on, and at most
const float WET_F0 = 0.02;
const float WET_STRENGTH = 0.8;
// how much darker what faces up is, and how much of that the walls get
const float WET_DARKEN = 0.25;
const float WET_WALL_DARKEN = 0.4;
// the puddles: how big the noise is in the world, and how wet between them. the slopes have none, they're as wet
// as between them
const float PUDDLE_SCALE = 0.15;
const float PUDDLE_DAMP = 0.4;
// the rain's ripples on the flat ground, u_clouds in this pass: x their strength (the rain), 0 for none, y the time
// in seconds, a whole number of RIPPLE_PERIODs before it wraps. a drop falls in a cell of the grid once a period at
// a spot and time its cell and period hash to, its ring spreads out to RIPPLE_RADIUS and fades. two grids, the
// second offset and slower, so they don't line up
const float RIPPLE_CELL = 0.7;
const float RIPPLE_PERIOD = 1.2;
const float RIPPLE_SECOND_PERIOD = 0.8;	// of the first's
const float RIPPLE_RADIUS = 0.45;
// the ring's waves per metre (radians) and how wide it is, and how many of the cells have a drop at full strength
const float RIPPLE_WAVE = 40.0;
const float RIPPLE_WIDTH = 0.08;
const float RIPPLE_DENSITY = 0.8;
// how far the normal tilts at a crest, and how much they show between the puddles
const float RIPPLE_TILT = 0.25;
const float RIPPLE_DAMP = 0.3;
// they fade out between these distances, further they'd be finer than the pixels
const float RIPPLE_FADE_START = 12.0;
const float RIPPLE_FADE_END = 30.0;
// how far the reflection shifts by the tilt, in the world, and at most in the pixels
const float RIPPLE_SHIFT = 0.15;
const float RIPPLE_MAX_SHIFT = 6.0;

float
Hash(vec2 p)
{
	vec3 p3 = fract(vec3(p.xyx)*0.1031);
	p3 += dot(p3, p3.yzx + 33.33);
	return fract((p3.x + p3.y)*p3.z);
}

float
Hash2(vec2 p, float k)
{
	return Hash(p*1.37 + vec2(k, k*0.61));
}

// one grid's rings: the slope of the water in x and y, time in periods
vec2
RippleGrid(vec2 world, float time, float density)
{
	vec2 cell = floor(world/RIPPLE_CELL);
	vec2 local = world - cell*RIPPLE_CELL;
	vec2 slope = vec2(0.0);
	for(int y = -1; y <= 1; y++)
		for(int x = -1; x <= 1; x++){
			// optimisation: a cell whose drops all fall too far for their rings to reach isn't hashed
			vec2 lo = (vec2(x, y) + 0.15)*RIPPLE_CELL;
			vec2 gap = max(max(lo - local, local - (lo + 0.7*RIPPLE_CELL)), 0.0);
			if(dot(gap, gap) >= (RIPPLE_RADIUS + RIPPLE_WIDTH)*(RIPPLE_RADIUS + RIPPLE_WIDTH))
				continue;
			vec2 c = cell + vec2(x, y);
			float t = time + Hash2(c, 3.1);
			float cycle = floor(t);
			float phase = t - cycle;
			if(Hash2(c, 7.7 + cycle) >= density)
				continue;
			vec2 centre = (c + 0.15 + 0.7*vec2(Hash2(c, 11.3 + cycle), Hash2(c, 19.9 + cycle)))*RIPPLE_CELL;
			vec2 d = world - centre;
			float r = length(d);
			float off = r - phase*RIPPLE_RADIUS;
			if(r < 1e-4 || abs(off) >= RIPPLE_WIDTH)
				continue;
			float fade = (1.0 - phase)*(1.0 - phase);
			float window = 1.0 - smoothstep(0.0, RIPPLE_WIDTH, abs(off));
			slope += d/r*(cos(off*RIPPLE_WAVE)*window*fade);
		}
	return slope;
}

// the rings' slope where the drops fall, by the rain
vec2
Ripples(vec2 world, float strength)
{
	float density = RIPPLE_DENSITY*min(strength, 1.0);
	vec2 slope = RippleGrid(world, u_clouds.y/RIPPLE_PERIOD, density);
	slope += RippleGrid(world + vec2(0.37, 0.61)*RIPPLE_CELL, u_clouds.y/(RIPPLE_PERIOD*RIPPLE_SECOND_PERIOD), density);
	return slope*RIPPLE_TILT*min(strength, 1.0);
}

// where the pixel's ray through the neighbour meets the plane of pos
vec3
PlanePoint(ivec2 p, float depth, vec3 pos, vec3 n)
{
	vec3 d = Position(p, depth);
	float k = dot(n, d);
	return abs(k) > 1e-6 ? d*(dot(n, pos)/k) : pos;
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

// the traced blocks around h (in the blocks), weighted bilinearly and by how close their distance is to dist:
// all of them in sum, the wet ones in wet, those that mirror in mirrored with their reflection in refl
void
Gather(vec2 h, float dist, out vec3 refl, out float mirrored, out float wet, out float sum)
{
	ivec2 h0 = ivec2(floor(h));
	vec2 f = h - vec2(h0);
	ivec2 last = (u_rect.zw + 1)/2 - 1;
	float tolerance = 0.02*dist + 0.05;
	refl = vec3(0.0);
	mirrored = 0.0;
	wet = 0.0;
	sum = 0.0;
	for(int i = 0; i < 4; i++){
		ivec2 o = ivec2(i & 1, i >> 1);
		vec4 v = texelFetch(u_trace, clamp(h0 + o, ivec2(0), last), 0);
		vec2 b = mix(1.0 - f, f, vec2(o));
		float w = b.x*b.y/(tolerance + abs(abs(v.a) - dist));
		if(v.a > 0.0){
			wet += w;
			if(v.r >= 0.0){
				refl += v.rgb*w;
				mirrored += w;
			}
		}
		sum += w;
	}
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
	vec4 depths;
	vec3 npos[4];
	Neighbours(px, depths, npos);
	vec3 n = NeighbourNormal(pos, depth, depths, npos);
	if(n == vec3(0.0) || n.z < WET_DOWN)
		discard;

	// optimisation: the trace where the pixel is first, what's dry is done before the ripples
	vec2 h = (vec2(px - u_rect.xy) + 0.5)*0.5 - 0.5;
	vec3 refl;
	float mirrored, wet, sum;
	Gather(h, dist, refl, mirrored, wet, sum);
	if(wet <= 0.0)
		discard;

	float fade = u_ao.x*(1.0 - smoothstep(u_ao.y, u_ao.z, dist));
	float w = fade*(wet/sum);
	// the walls a little darker, what faces up all of it
	float dark = w*WET_DARKEN*mix(WET_WALL_DARKEN, 1.0, smoothstep(0.0, WET_REFLECT_HIGH, n.z))*smoothstep(WET_DOWN, 0.0, n.z);
	float k = 0.0;
	float shine = smoothstep(WET_REFLECT_LOW, WET_REFLECT_HIGH, n.z);
	// optimisation: the bumps, the puddles and the ripples only where it mirrors
	float smoothness = mirrored > 0.0 && shine > 0.0 ? WetSmooth(pos, n, depths, npos) : 0.0;
	if(smoothness > 0.0){
		float level = smoothstep(WET_FLAT_LOW, WET_FLAT_HIGH, n.z);
		// the ripples on the flat ground, near enough, tilt its mirror and shift what it mirrors
		vec2 ripple = vec2(0.0);
		float rippleFade = u_clouds.x*level*(1.0 - smoothstep(RIPPLE_FADE_START, RIPPLE_FADE_END, dist));
		if(rippleFade > 0.0){
			ripple = Ripples(pos.xy + u_camPos.xy, u_clouds.x)*(rippleFade/u_clouds.x);
			// the world's offset in the pixels, by where the neighbours' rays meet the ground
			vec3 ex = PlanePoint(px + ivec2(1, 0), depth, pos, n) - pos;
			vec3 ey = PlanePoint(px + ivec2(0, 1), depth, pos, n) - pos;
			float det = ex.x*ey.y - ey.x*ex.y;
			if(abs(det) > 1e-8){
				vec2 off = ripple*RIPPLE_SHIFT;
				vec2 shift = vec2(off.x*ey.y - ey.x*off.y, ex.x*off.y - off.x*ex.y)/det;
				float len = length(shift);
				if(len > RIPPLE_MAX_SHIFT)
					shift *= RIPPLE_MAX_SHIFT/len;
				// the trace again where the shift moved it, in the blocks
				if(shift != vec2(0.0)){
					Gather(h + shift*0.5, dist, refl, mirrored, wet, sum);
					w = wet > 0.0 ? fade*(wet/sum) : 0.0;
				}
			}
		}
		if(mirrored > 0.0){
			refl /= mirrored;
			float puddle = PUDDLE_DAMP;
			if(level > 0.0){
				vec2 world = pos.xy + u_camPos.xy;
				float noise = 0.65*ValueNoise(world*PUDDLE_SCALE) + 0.35*ValueNoise(world*PUDDLE_SCALE*2.7 + 17.0);
				puddle = mix(PUDDLE_DAMP, mix(PUDDLE_DAMP, 1.0, smoothstep(0.4, 0.65, noise)), level);
			}
			vec3 m = WetMirrorNormal(n);
			// the ripples show most in the puddles
			if(rippleFade > 0.0)
				m = normalize(m - vec3(ripple*mix(RIPPLE_DAMP, 1.0, (puddle - PUDDLE_DAMP)/(1.0 - PUDDLE_DAMP)), 0.0));
			float cosView = clamp(-dot(pos/dist, m), 0.0, 1.0);
			k = w*shine*puddle*smoothness*WET_STRENGTH*(WET_F0 + (1.0 - WET_F0)*pow(1.0 - cosView, 5.0));
		}
	}
	if(k < 1.0/255.0 && dark < 1.0/255.0)
		discard;
	// premultiplied, what's there scaled by the alpha
	fragColor = vec4(refl*k, (1.0 - k)*(1.0 - dark));
}
