// shared by the passes over the camera's depth, see rtRenderShadows and ssaoRender in vkrt.cpp.
// MSAA when the camera's depth is multisampled, its first sample is used

#ifdef MSAA
layout(set = 0, binding = 1) uniform sampler2DMS u_depth;
#else
layout(set = 0, binding = 1) uniform sampler2D u_depth;
#endif

// keep in sync with RtShadowPush, and RtAccumPush for ACCUMULATE, rtaccum.frag's
layout(push_constant) uniform Push
{
	mat4 u_invViewProj;	// gl's clip space to the world, relative to the camera
	vec4 u_camPos;	// w the casters' range, the shadows fade out before it
	vec4 u_sun;	// towards the sun, w strength
	vec4 u_pixelToNdc;	// a pixel's centre to gl's ndc: xy scale, zw offset
	ivec4 u_rect;	// the camera's viewport in the image's rows
#ifdef ACCUMULATE
	mat4 u_reproject;	// relative to the camera's last position to its gl clip space then
	vec4 u_camDelta;	// the camera's position relative to its last one, w 0 without a history
	vec4 u_accum;	// how much of this frame goes in: x the sun's, the occlusion's and the clouds', y the lights'
#else
	vec4 u_ao;	// the occlusion's strength, its rays' length, the range it fades out to, pixels per unit at a distance of 1
	uvec2 u_lights;	// the RtLights' address
	uint u_numLights;
	uint u_stage;	// the lights' blend's, rtshadow.frag
	vec4 u_clouds;	// the cloud layer's drift, its bottom, its thickness
	vec4 u_cloudCover;	// x its coverage, 0 without it, y how dark its shadow
	vec4 u_sky;	// how dark where the sky's hidden, 0 for none, how far its rays look for what hides it
	vec4 u_skyTint;	// the sky's colour at a brightness of 1, w how much it tints the sun's shadows
	vec4 u_frame;	// x the frame's number, it turns the rays, y the sun's radius (its tangent), z the lights', w how far the air scatters the sun
	vec4 u_scatter;	// the sun's colour the air scatters, w how dense the air is, 0 for none
#endif
};

float
Depth(ivec2 p)
{
	return texelFetch(u_depth, p, 0).r;
}

// relative to the camera
vec3
Position(ivec2 p, float depth)
{
	vec2 ndc = (vec2(p) + 0.5)*u_pixelToNdc.xy + u_pixelToNdc.zw;
	vec4 v = u_invViewProj * vec4(ndc, depth*2.0 - 1.0, 1.0);
	return v.xyz/v.w;
}

bool
Inside(ivec2 p)
{
	return all(greaterThanEqual(p, u_rect.xy)) && all(lessThan(p, u_rect.xy + u_rect.zw));
}

// the surface's tangent along a screen axis, from the neighbour on the same surface: the one closer in depth.
// across an edge the other one belongs to what's behind or in front
vec3
Tangent(ivec2 px, vec3 pos, float depth, ivec2 axis)
{
	float a = Inside(px + axis) ? Depth(px + axis) : 2.0;
	float b = Inside(px - axis) ? Depth(px - axis) : 2.0;
	if(abs(a - depth) <= abs(b - depth))
		return Position(px + axis, a) - pos;
	return pos - Position(px - axis, b);
}

// facing the camera, zero where there's none
vec3
Normal(ivec2 px, vec3 pos, float depth)
{
	vec3 n = cross(Tangent(px, pos, depth, ivec2(1, 0)), Tangent(px, pos, depth, ivec2(0, 1)));
	float len = length(n);
	if(len == 0.0)
		return vec3(0.0);
	n /= len;
	return dot(n, pos) > 0.0 ? -n : n;
}

// the half resolution passes' pixel of a 2x2 block: its nearest or, in a checkerboard, its farthest, so both
// sides of an edge get one. the sky, depth 1, only when all of it is
float
BlockPixel(ivec2 block, out ivec2 px)
{
	ivec2 base = u_rect.xy + block*2;
	ivec2 last = u_rect.xy + u_rect.zw - 1;
	bool far = ((block.x ^ block.y) & 1) != 0;
	px = base;
	float depth = far ? -1.0 : 2.0;
	for(int i = 0; i < 4; i++){
		ivec2 p = min(base + ivec2(i & 1, i >> 1), last);
		float d = Depth(p);
		if(d < 1.0 && (far ? d > depth : d < depth)){
			depth = d;
			px = p;
		}
	}
	return depth < 0.0 || depth > 1.0 ? 1.0 : depth;
}
