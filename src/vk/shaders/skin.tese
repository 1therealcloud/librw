#version 450
#extension GL_GOOGLE_include_directive : require
// skin.tesc's patches for simple.frag
#include "header_ubo.glsl"
#include "pntess.glsl"
#define MOTION_TESE
#include "motion.glsl"

layout(triangles, fractional_odd_spacing, ccw) in;

layout(location = 0) in vec4 t_color[];
layout(location = 1) in vec2 t_tex0[];
layout(location = 5) in vec3 t_worldPos[];
layout(location = PN_LOCATION) patch in vec3 pn_h[3];

layout(location = 0) out vec4 v_color;
layout(location = 1) out vec2 v_tex0;
layout(location = 2) out float v_fog;

void
main(void)
{
	vec3 w = gl_TessCoord;
	v_color = t_color[0]*w.x + t_color[1]*w.y + t_color[2]*w.z;
	v_tex0 = t_tex0[0]*w.x + t_tex0[1]*w.y + t_tex0[2]*w.z;
	vec3 pos = PnPosition(t_worldPos[0], t_worldPos[1], t_worldPos[2], pn_h, w);
	precise vec4 clip = u_proj * u_view * vec4(pos, 1.0);
	DoMotion(w, t_worldPos[0]*w.x + t_worldPos[1]*w.y + t_worldPos[2]*w.z, pos);
	v_fog = PnFog(clip.w);
	gl_Position = PnVulkanClip(clip);
}
