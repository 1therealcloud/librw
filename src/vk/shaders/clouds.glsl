// shared by the cloud layer's passes, see cloudsRender in vkrt.cpp

// keep in sync with CloudPush
layout(push_constant) uniform Push
{
	mat4 u_invViewProj;	// gl's clip space to the world, relative to the camera
	vec4 u_camPos;	// xy drifted with the clouds, w the layer's bottom
	vec4 u_sun;	// towards the sun or the moon, w the layer's thickness
	vec4 u_pixelToNdc;	// a pixel's centre to gl's ndc: xy scale, zw offset
	ivec4 u_rect;	// the camera's viewport in the image's rows
	vec4 u_sunColor;	// w how much of the sky they cover
	vec4 u_ambient;
	mat4 u_reproject;	// relative to the camera's last position in the clouds to its gl clip space then
	vec4 u_camDelta;	// the camera's move in the clouds since then
	ivec4 u_pattern;	// xy the texel of each 2x2 marched this frame, z 2, or 1 when all are
};

// inside the layer: what's this near, the camera's vehicle, stays in front of them
const float INSIDE_NEAR = 30.0;
const float FAR = 16000.0;	// they fade out to this
const float MAX_MARCH = 3000.0;	// at most this through the layer
// a texel hidden by what's drawn, no blend reads it
const vec4 HIDDEN = vec4(0.0, 0.0, 0.0, -1.0);

// the ray through a point of the half resolution image, in its texels
vec3
TexelRay(vec2 texel)
{
	vec2 ndc = (vec2(u_rect.xy) + 2.0*texel)*u_pixelToNdc.xy + u_pixelToNdc.zw;
	vec4 far = u_invViewProj*vec4(ndc, 1.0, 1.0);
	return normalize(far.xyz/far.w);
}

// where the ray is in the layer, empty when it misses it
vec2
LayerSpan(vec3 dir)
{
	float bottom = u_camPos.w;
	float top = bottom + u_sun.w;
	float z = u_camPos.z;
	float t0 = 0.0;
	float t1 = FAR;
	if(abs(dir.z) > 1e-4){
		float tb = (bottom - z)/dir.z;
		float tt = (top - z)/dir.z;
		t0 = max(min(tb, tt), 0.0);
		t1 = min(max(tb, tt), FAR);
	}else if(z < bottom || z > top)
		t1 = 0.0;
	return vec2(t0, min(t1, t0 + MAX_MARCH));
}
