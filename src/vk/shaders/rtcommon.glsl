// shared by the ray traced shadows' passes, see rtRenderShadows in vkrt.cpp.
// MSAA when the camera's depth is multisampled, its first sample is used

#ifdef MSAA
layout(set = 0, binding = 1) uniform sampler2DMS u_depth;
#else
layout(set = 0, binding = 1) uniform sampler2D u_depth;
#endif

// keep in sync with RtShadowPush
layout(push_constant) uniform Push
{
	mat4 u_invViewProj;	// gl's clip space to the world, relative to the camera
	vec4 u_camPos;	// w the casters' range, the shadows fade out before it
	vec4 u_sun;	// towards the sun, w strength
	vec4 u_pixelToNdc;	// a pixel's centre to gl's ndc: xy scale, zw offset
	ivec4 u_rect;	// the camera's viewport in the image's rows
	vec4 u_ao;	// the occlusion's strength, its rays' length, the range it fades out to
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
