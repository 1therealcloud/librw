// the geometries of the tlas's instances, from an instance's custom index on: where the rays hit, its triangles,
// vertices, texture and colour. the includer has GL_EXT_buffer_reference, GL_EXT_buffer_reference_uvec2 and
// GL_EXT_nonuniform_qualifier, and defines the set and binding of the table and the set of the textures:
// RT_GEOMETRY_SET, RT_GEOMETRY_BINDING, RT_TEXTURE_SET

layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer Words { uint w[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer Floats { float f[]; };
// keep in sync with RtHitGeometry
struct HitGeometry
{
	Words indices;	// 16 bit triangle list
	Floats vertices;
	uint stride;	// in floats
	uint uvOffset;	// NO_ATTRIB without them
	uint texture;	// in u_textures, NO_TEXTURE for none
	float lod;	// the small mip the shadows' rays test
	uint colorOffset;	// the prelight's
	uint normalOffset;
	uint color;	// the material's, rgba8
	uint flags;	// GEOMETRY_ALPHA
};
const uint NO_TEXTURE = 0xFFFFFFFFu;
const uint NO_ATTRIB = 0xFFFFFFFFu;
// the texture's alpha is tested
const uint GEOMETRY_ALPHA = 1u;
layout(set = RT_GEOMETRY_SET, binding = RT_GEOMETRY_BINDING, std430) readonly buffer Geometries { HitGeometry u_geometries[]; };
layout(set = RT_TEXTURE_SET, binding = 0) uniform texture2D u_textures[];

uint
Index(Words b, uint i)
{
	uint w = b.w[i >> 1];
	return (i & 1u) != 0u ? w >> 16 : w & 0xFFFFu;
}

// the triangle's vertices
uvec3
Triangle(HitGeometry g, uint tri)
{
	return uvec3(Index(g.indices, tri*3u), Index(g.indices, tri*3u + 1u), Index(g.indices, tri*3u + 2u));
}

vec3
Weights(vec2 b)
{
	return vec3(1.0 - b.x - b.y, b.x, b.y);
}

// as the shaders sample them: rasters are uploaded with row 0 at v = 0 and sampled with v flipped
vec2
HitUv(HitGeometry g, uvec3 v, vec3 w)
{
	if(g.uvOffset == NO_ATTRIB)
		return vec2(0.0);
	uvec3 o = v*g.stride + g.uvOffset;
	vec2 uv = vec2(g.vertices.f[o.x], g.vertices.f[o.x + 1u])*w.x +
		vec2(g.vertices.f[o.y], g.vertices.f[o.y + 1u])*w.y +
		vec2(g.vertices.f[o.z], g.vertices.f[o.z + 1u])*w.z;
	return vec2(uv.x, 1.0 - uv.y);
}

// the texel where the ray hit the triangle keeps it
bool
AlphaKeeps(uint geometry, uint tri, vec2 b, sampler s)
{
	HitGeometry g = u_geometries[geometry];
	if((g.flags & GEOMETRY_ALPHA) == 0u || g.texture == NO_TEXTURE)
		return true;
	vec2 uv = HitUv(g, Triangle(g, tri), Weights(b));
	return textureLod(sampler2D(u_textures[nonuniformEXT(g.texture)], s), uv, g.lod).a >= 0.5;
}
