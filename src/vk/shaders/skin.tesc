#version 450
#extension GL_GOOGLE_include_directive : require
// skin.vert's TESS variant as curved triangles, see pntess.glsl
#include "header_ubo.glsl"
#include "pntess.glsl"

layout(vertices = 3) out;

layout(location = 0) in vec4 v_color[];
layout(location = 1) in vec2 v_tex0[];
layout(location = 5) in vec3 v_worldPos[];
layout(location = 6) in vec3 v_worldNormal[];
layout(location = 7) in vec4 v_prelight[];

layout(location = 0) out vec4 t_color[];
layout(location = 1) out vec2 t_tex0[];
layout(location = 5) out vec3 t_worldPos[];
layout(location = 6) out vec3 t_worldNormal[];
layout(location = 7) out vec4 t_prelight[];
layout(location = PN_LOCATION) patch out vec3 pn_h[3];

void
main(void)
{
	t_color[gl_InvocationID] = v_color[gl_InvocationID];
	t_tex0[gl_InvocationID] = v_tex0[gl_InvocationID];
	t_worldPos[gl_InvocationID] = v_worldPos[gl_InvocationID];
	t_worldNormal[gl_InvocationID] = v_worldNormal[gl_InvocationID];
	t_prelight[gl_InvocationID] = v_prelight[gl_InvocationID];
	if(gl_InvocationID == 0){
		vec3 p[PN_PATCH_SIZE], n[PN_PATCH_SIZE], h[3];
		for(int j = 0; j < PN_PATCH_SIZE; j++){
			p[j] = v_worldPos[j];
			n[j] = v_worldNormal[j];
		}
		PnEdgeBends(p, n, h);
		pn_h = h;
		vec4 f = PnTessLevels(p[0], p[1], p[2], h);
		gl_TessLevelOuter[0] = f.x;
		gl_TessLevelOuter[1] = f.y;
		gl_TessLevelOuter[2] = f.z;
		gl_TessLevelInner[0] = f.w;
	}
}
