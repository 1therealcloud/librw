#version 450

// the motion camera's motion vectors, motionResolve in vkmotion.cpp: in the image's uv, from this frame's pixel to
// where it was in the last, without the jitter. what moved itself has its own (motion.glsl) where it's still what's
// in front, the rest moved with the camera, reprojected from the depth. DEBUG shows them over the colour instead:
// red and green the motion along x and y, blue where it's the object's own

layout(set = 0, binding = 0) uniform sampler2D u_depth;
layout(set = 0, binding = 1) uniform sampler2D u_motion;

// keep in sync with MotionPush
layout(push_constant) uniform Push
{
	mat4 u_invViewProj;	// gl's clip space as drawn, jittered, to the world relative to the camera
	mat4 u_reproject;	// relative to the camera to the last frame's unjittered gl clip space
	vec4 u_jitter;	// xy the jitter in gl's ndc, zw the viewport's size
	ivec4 u_rect;	// the texel of the viewport's top left, z the step to the next row down
};

layout(location = 0) out vec4 fragData;

// how far the object's clip w may be off the depth's and still be what's in front, relatively
const float DEPTH_TOLERANCE = 0.005;
#ifdef DEBUG
// the pixels of motion the colours saturate at
const float DEBUG_PIXELS = 16.0;
#endif

void
main(void)
{
	// px in the viewport, top row first
#ifdef DEBUG
	ivec2 texel = ivec2(gl_FragCoord.xy);
	ivec2 px = ivec2(texel.x - u_rect.x, (texel.y - u_rect.y)*u_rect.z);
#else
	ivec2 px = ivec2(gl_FragCoord.xy);
	ivec2 texel = ivec2(u_rect.x + px.x, u_rect.y + px.y*u_rect.z);
#endif
	float depth = texelFetch(u_depth, texel, 0).r;
	vec2 ndc = vec2((float(px.x) + 0.5)*2.0/u_jitter.z - 1.0, 1.0 - (float(px.y) + 0.5)*2.0/u_jitter.w);
	// w is 1 over the clip w
	vec4 pos = u_invViewProj * vec4(ndc, depth*2.0 - 1.0, 1.0);
	vec2 cur = ndc - u_jitter.xy;
	vec4 prev = u_reproject * vec4(pos.xyz/pos.w, 1.0);
	vec2 motion = prev.w > 0.0 ? prev.xy/prev.w - cur : vec2(0.0);
	vec4 own = texelFetch(u_motion, texel, 0);
	bool isOwn = own.w > 0.0 && abs(own.z*pos.w - 1.0) < DEPTH_TOLERANCE;
	if(isOwn)
		motion = own.xy;
	// rows go down
	motion *= vec2(0.5, -0.5);
#ifdef DEBUG
	vec2 pixels = motion*u_jitter.zw;
	fragData = vec4(clamp(0.5 + 0.5*pixels/DEBUG_PIXELS, 0.0, 1.0), isOwn ? 1.0 : 0.0, 1.0);
#else
	fragData = vec4(motion, 0.0, 0.0);
#endif
}
