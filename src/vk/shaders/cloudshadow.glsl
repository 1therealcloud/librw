// the cloud layer's shadow, how much of the sun gets through it: marched towards the sun, shared by rttrace.frag
// and cloudshadow.frag. needs rtcommon.glsl and cloudshape.glsl

// its samples towards the sun, how dark it gets. lighter than the clouds look, the light scatters on through them
const int CLOUD_STEPS = 8;
const float CLOUD_SIGMA = 0.02;	// as clouds.frag's, the shadow's as dense as what's seen
const float CLOUD_MAX_MARCH = 3000.0;
// the tile of the noise cloudshadow.frag marches, its texels on a side. keep in sync with CLOUD_TILE and
// CLOUD_SHADOW_SIZE in vkrt.cpp
const float CLOUD_TILE = 6000.0;
const float CLOUD_SHADOW_SIZE = 512.0;

// from p, drifted with the layer, len towards the sun
float
CloudMarch(vec3 p, float len)
{
	float bottom = u_clouds.z;
	float thickness = u_clouds.w;
	float dt = len/float(CLOUD_STEPS);
	float density = 0.0;
	for(int i = 0; i < CLOUD_STEPS; i++){
		vec3 q = p + u_sun.xyz*(dt*(float(i) + 0.5));
		density += CloudShape(q, (q.z - bottom)/thickness, u_cloudCover.x);
	}
	return exp(-density*dt*CLOUD_SIGMA);
}
