#version 450
#extension GL_GOOGLE_include_directive : require

// the cloud layer's shadow for rttrace.frag: how much of the sun gets through it from each point of its bottom,
// drifted with it. a tile of the noise, it repeats as the noise does

#include "rtcommon.glsl"
#include "cloudshape.glsl"
#include "cloudshadow.glsl"

layout(location = 0) out vec4 fragColor;

void
main(void)
{
	// rttrace.frag doesn't read it without the shadow or with the sun this low
	if(u_cloudCover.y <= 0.0 || u_sun.z <= 0.01){
		fragColor = vec4(1.0);
		return;
	}
	vec2 p = gl_FragCoord.xy/CLOUD_SHADOW_SIZE*CLOUD_TILE;
	fragColor = vec4(CloudMarch(vec3(p, u_clouds.z), min(u_clouds.w/u_sun.z, CLOUD_MAX_MARCH)));
}
