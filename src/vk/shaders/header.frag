// vulkan port of gl/shaders/header.frag

#include "header_ubo.glsl"

// optimisation: the colours and the fog are mediump, half floats on the mobile gpus: twice as many at once. the
// positions and the uvs stay whole. a shader with more than a colour in tex1 defines its precision before
#ifndef TEX1_PRECISION
#define TEX1_PRECISION mediump
#endif

// a merged shader has its own
#ifndef NO_TEXTURES
layout(set = 1, binding = 0) uniform mediump sampler2D tex0;
layout(set = 1, binding = 1) uniform TEX1_PRECISION sampler2D tex1;
#endif

layout(location = 0) out mediump vec4 fragColor;

void DoAlphaTest(mediump float a)
{
#ifndef NO_ALPHATEST
	if(a < u_alphaRef.x || a >= u_alphaRef.y)
		discard;
#endif
}

// same as gl3: rasters are uploaded with row 0 at v = 0 and sampled with v flipped
#define TEXCOORD(uv) vec2((uv).x, 1.0-(uv).y)
