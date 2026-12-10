// the cloud layer's shape, shared by its march (clouds.frag) and the shadows it casts (rttrace.frag)

layout(set = 0, binding = 6) uniform sampler3D u_noise;

// keep the frequency in sync with CLOUD_TILE in vkrt.cpp, a whole number of tiles in it, and with
// cloudsTransmittance's
const float SHAPE_FREQ = 1.0/6000.0;

float
Remap(float v, float lo, float hi)
{
	return clamp((v - lo)/(hi - lo), 0.0, 1.0);
}

// the density at p, drifted with the layer. h is the height in the layer, 0 at its bottom, 1 at its top
float
CloudShape(vec3 p, float h, float coverage)
{
	// rounded bottoms, thinning to the tops
	float profile = smoothstep(0.0, 0.1, h)*(1.0 - smoothstep(0.4, 1.0, h));
	if(profile <= 0.0)
		return 0.0;
	float shape = texture(u_noise, p*vec3(SHAPE_FREQ, SHAPE_FREQ, 2.0*SHAPE_FREQ)).r*profile;
	return Remap(shape, 1.0 - coverage, 1.0);
}
