#version 450
#extension GL_GOOGLE_include_directive : require
#include "header.frag"
#ifdef PIXEL_LIGHT
#include "lights.glsl"
#endif

layout(location = 0) in mediump vec4 v_color;
layout(location = 1) in vec2 v_tex0;
layout(location = 2) in mediump float v_fog;
#ifdef PIXEL_LIGHT
// the curved triangles', from skin.tese
layout(location = 5) in vec3 v_worldPos;
layout(location = 6) in vec3 v_worldNormal;
layout(location = 7) in vec4 v_prelight;
#endif

void
main(void)
{
	mediump vec4 color = v_color;
#ifdef PIXEL_LIGHT
	// as skin.vert, fades out to the vertices' light with the curve
	vec3 light = v_prelight.rgb + u_ambLight.rgb*surfAmbient + DoDynamicLight(v_worldPos, v_worldNormal)*surfDiffuse;
	color.rgb = mix(color.rgb, clamp(light, 0.0, 1.0)*u_matColor.rgb, u_tessParams.z);
#endif
	color *= texture(tex0, TEXCOORD(v_tex0));
	color.rgb = mix(u_fogColor.rgb, color.rgb, v_fog);
	DoAlphaTest(color.a);
	fragColor = color;
}
