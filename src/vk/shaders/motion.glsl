// the motion vectors of what moves, see vkmotion.cpp. a pipeline that draws a moving atomic into the motion
// camera's pass specializes MOTION to true: the vertices are in this frame's and the last frame's unjittered gl
// clip space, the fragments write the difference in gl's ndc (last minus this) and the clip w to the motion
// attachment. the including stage defines MOTION_VERT, MOTION_TESC, MOTION_TESE or MOTION_FRAG first

// keep in sync with vkshader.h
layout(constant_id = 7) const bool MOTION = false;
#define MOTION_LOCATION 12

#ifdef MOTION_VERT
layout(location = MOTION_LOCATION) out vec4 v_motionCur;
layout(location = MOTION_LOCATION+1) out vec4 v_motionPrev;

// the world positions in this frame and the last
void
DoMotion(vec4 world, vec4 prevWorld)
{
	if(MOTION){
		v_motionCur = u_motionViewProj * world;
		v_motionPrev = u_motionPrevViewProj * prevWorld;
	}
}

// what never draws moving, for the fragment stages it's paired with
void
DoNoMotion(void)
{
	if(MOTION){
		v_motionCur = vec4(0.0, 0.0, 0.0, 1.0);
		v_motionPrev = vec4(0.0, 0.0, 0.0, 1.0);
	}
}
#endif

#ifdef MOTION_TESC
layout(location = MOTION_LOCATION) in vec4 v_motionCur[];
layout(location = MOTION_LOCATION+1) in vec4 v_motionPrev[];
layout(location = MOTION_LOCATION) out vec4 t_motionCur[];
layout(location = MOTION_LOCATION+1) out vec4 t_motionPrev[];

void
DoMotion(void)
{
	if(MOTION){
		t_motionCur[gl_InvocationID] = v_motionCur[gl_InvocationID];
		t_motionPrev[gl_InvocationID] = v_motionPrev[gl_InvocationID];
	}
}
#endif

#ifdef MOTION_TESE
layout(location = MOTION_LOCATION) in vec4 t_motionCur[];
layout(location = MOTION_LOCATION+1) in vec4 t_motionPrev[];
layout(location = MOTION_LOCATION) out vec4 v_motionCur;
layout(location = MOTION_LOCATION+1) out vec4 v_motionPrev;

// the curved point's offset from the flat triangle's is taken to move with it
void
DoMotion(vec3 w, vec3 flatPos, vec3 curvedPos)
{
	if(MOTION){
		v_motionCur = u_motionViewProj * vec4(curvedPos, 1.0);
		v_motionPrev = t_motionPrev[0]*w.x + t_motionPrev[1]*w.y + t_motionPrev[2]*w.z +
			u_motionPrevViewProj * vec4(curvedPos - flatPos, 0.0);
	}
}
#endif

#ifdef MOTION_FRAG
layout(location = MOTION_LOCATION) in vec4 v_motionCur;
layout(location = MOTION_LOCATION+1) in vec4 v_motionPrev;
layout(location = 1) out vec4 fragMotion;

void
DoMotion(void)
{
	if(MOTION){
		vec2 cur = v_motionCur.xy/v_motionCur.w;
		// behind the last frame's camera it has no motion of its own
		vec2 prev = v_motionPrev.w > 0.0 ? v_motionPrev.xy/v_motionPrev.w : cur;
		fragMotion = vec4(prev - cur, v_motionCur.w, 1.0);
	}
}
#endif
