#version 450
#extension GL_GOOGLE_include_directive : require

// the half resolution cloud layer of clouds.frag over what's drawn: filtered over 4x4 of its texels, which smooths
// its staggered steps, then blended over what's there. at the depth where the pixel's ray enters the layer, what's
// in front of that hides them

#include "clouds.glsl"

layout(set = 0, binding = 3) uniform sampler2D u_clouds;

layout(location = 0) out vec4 fragColor;

// inside the layer: what's this near, the camera's vehicle, stays in front of them
const float INSIDE_NEAR = 30.0;

void
main(void)
{
	vec2 size = vec2(textureSize(u_clouds, 0));
	vec2 uv = (vec2(ivec2(gl_FragCoord.xy) - u_rect.xy) + 0.5)*0.5/size;
	// not past the texels written, the image can be bigger
	vec2 lo = 0.5/size;
	vec2 hi = (vec2((u_rect.zw + 1)/2) - 0.5)/size;
	vec2 o = 0.75/size;
	vec4 c = 0.25*(texture(u_clouds, clamp(uv + vec2(-o.x, -o.y), lo, hi)) +
		texture(u_clouds, clamp(uv + vec2(o.x, -o.y), lo, hi)) +
		texture(u_clouds, clamp(uv + vec2(-o.x, o.y), lo, hi)) +
		texture(u_clouds, clamp(uv + vec2(o.x, o.y), lo, hi)));
	if(c.a > 0.998)
		discard;

	// the ray's points, homogeneous, are linear in the depth from the near plane's to the far one's
	vec2 ndc = gl_FragCoord.xy*u_pixelToNdc.xy + u_pixelToNdc.zw;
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
	float s = (t*near.w - dot(near.xyz, dir))/(dot(far.xyz - near.xyz, dir) - t*(far.w - near.w));
	gl_FragDepth = clamp(s, 0.0, 1.0);
	fragColor = c;
}
