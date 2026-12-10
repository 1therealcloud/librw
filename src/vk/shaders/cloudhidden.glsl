// whether what's drawn hides the cloud layer, for its march and cloudsresolve.frag. after clouds.glsl

// the camera's, MSAA when it's multisampled
#ifdef MSAA
layout(set = 0, binding = 1) uniform sampler2DMS u_depth;
#else
layout(set = 0, binding = 1) uniform sampler2D u_depth;
#endif

// whether what's drawn hides the layer at the pixel, all its samples: nearer than where cloudsblend.frag puts
// the layer along its ray, the same sums
bool
PixelHidden(ivec2 p)
{
	vec2 ndc = (vec2(p) + 0.5)*u_pixelToNdc.xy + u_pixelToNdc.zw;
	vec4 near = u_invViewProj*vec4(ndc, -1.0, 1.0);
	vec4 far = u_invViewProj*vec4(ndc, 1.0, 1.0);
	vec3 dir = normalize(far.xyz/far.w);
	float bottom = u_camPos.w;
	float top = bottom + u_sun.w;
	float t = INSIDE_NEAR;
	if(u_camPos.z < bottom && dir.z > 0.0)
		t = (bottom - u_camPos.z)/dir.z;
	else if(u_camPos.z > top && dir.z < 0.0)
		t = (top - u_camPos.z)/dir.z;
	// some way in front of it, the depth's precision
	t *= 0.98;
#ifdef MSAA
	int n = textureSamples(u_depth);
#else
	int n = 1;
#endif
	for(int s = 0; s < n; s++){
#ifdef MSAA
		float d = texelFetch(u_depth, p, s).r;
#else
		float d = texelFetch(u_depth, p, 0).r;
#endif
		if(d >= 1.0)
			return false;
		vec4 v = u_invViewProj*vec4(ndc, d*2.0 - 1.0, 1.0);
		if(length(v.xyz/v.w) >= t)
			return false;
	}
	return true;
}

// whether what's drawn hides the layer at every pixel whose blend reads this texel: cloudsblend.frag's taps reach
// the texels round its own, so the pixels from 2 before to 3 past its 2x2
bool
TexelHidden(ivec2 texel)
{
	ivec2 lo = max(u_rect.xy + texel*2 - 2, u_rect.xy);
	ivec2 hi = min(u_rect.xy + texel*2 + 3, u_rect.xy + u_rect.zw - 1);
	for(int y = lo.y; y <= hi.y; y++)
		for(int x = lo.x; x <= hi.x; x++)
			if(!PixelHidden(ivec2(x, y)))
				return false;
	return true;
}
