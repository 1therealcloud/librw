// shared by rtwet.frag and rtwetblend.frag, after rtcommon.glsl: how wet a surface is by which way it faces.
// what faces up is wet and mirrors, the flat ground most with its puddles, slopes less, walls are only darker
// and what faces down is dry

// facing down from this it's dry, it's under itself
const float WET_DOWN = -0.3;
// it mirrors from the first, all it can from the second
const float WET_REFLECT_LOW = 0.5;
const float WET_REFLECT_HIGH = 0.8;
// it's flat ground from the first, all of it from the second: the puddles, and the flat mirror
const float WET_FLAT_LOW = 0.85;
const float WET_FLAT_HIGH = 0.95;
// how far the neighbours on both sides of a pixel leave its plane, by how far they are from it: past the first
// it mirrors less, past the second not at all. edges and foliage, their normals are noise
const float WET_BUMPY_LOW = 0.05;
const float WET_BUMPY_HIGH = 0.2;

// how far the neighbours on both sides leave the plane through pos, by how far they are. Neighbours' depth and
// position, 2 outside the viewport
float
WetBump(vec3 pos, vec3 n, float depthA, float depthB, vec3 a, vec3 b)
{
	if(depthA > 1.5 || depthB > 1.5)
		return 0.0;
	a -= pos;
	b -= pos;
	return abs(dot(a + b, n))/max(length(a) + length(b), 1e-6);
}

// 1 where the depth round the pixel is a plane, 0 where it's too bumpy to mirror, from its Neighbours
float
WetSmooth(vec3 pos, vec3 n, vec4 depths, vec3 npos[4])
{
	float bump = max(WetBump(pos, n, depths[0], depths[1], npos[0], npos[1]),
		WetBump(pos, n, depths[2], depths[3], npos[2], npos[3]));
	return 1.0 - smoothstep(WET_BUMPY_LOW, WET_BUMPY_HIGH, bump);
}

// what it mirrors by: the flat ground's up, not the depth's normal, that's noisy, and the slopes' own
vec3
WetMirrorNormal(vec3 n)
{
	return normalize(mix(n, vec3(0.0, 0.0, 1.0), smoothstep(WET_FLAT_LOW, WET_FLAT_HIGH, n.z)));
}
