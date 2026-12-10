// the ray traced reflections, rtSetReflections's: what a ray sees, one ray each so there's no noise. what it hits
// has its texture's colour, a mip as big as a pixel there, by its material's colour, lit by its prelight and the
// ambient or, without one, the ambient and the sun, and fogged. a ray that hits nothing sees the sky's colours.
// the includer has GL_EXT_ray_query, GL_EXT_buffer_reference, GL_EXT_buffer_reference_uvec2 and
// GL_EXT_nonuniform_qualifier, and defines the sets: RT_REFLECT_SET and RT_TEXTURE_SET

#define RT_GEOMETRY_SET RT_REFLECT_SET
#define RT_GEOMETRY_BINDING 1
#include "rtgeometry.glsl"
layout(set = RT_REFLECT_SET, binding = 0) uniform accelerationStructureEXT u_reflectTlas;
layout(set = RT_REFLECT_SET, binding = 2) uniform sampler u_reflectSampler;
// keep in sync with RtReflectBlock
layout(set = RT_REFLECT_SET, binding = 3, std430) readonly buffer ReflectParams
{
	vec4 u_reflSkyTop;
	vec4 u_reflSkyBottom;
	vec4 u_reflAmbient;
	vec4 u_reflSun;	// its colour
	vec4 u_reflToSun;
	vec4 u_reflFog;	// its colour, a its start
	vec4 u_reflRange;	// x the fog's end, y how far the rays look
};

// the textures have about this many texels a unit and a pixel is this wide a unit away: their mip a pixel big
// this far along the ray
const float REFLECT_LOD_SCALE = 32.0*0.0013;
// below the horizon the sky's darker, it's the ground
const float REFLECT_GROUND_DARKEN = 0.4;
// how much of the sun lights what has no normals
const float REFLECT_FLAT_SUN = 0.5;

vec3
RtSky(vec3 dir)
{
	vec3 sky = mix(u_reflSkyBottom.rgb, u_reflSkyTop.rgb, smoothstep(0.0, 0.6, dir.z));
	return dir.z < 0.0 ? sky*mix(1.0, REFLECT_GROUND_DARKEN, smoothstep(0.0, 0.3, -dir.z)) : sky;
}

vec3
VertexVec3(HitGeometry g, uvec3 o, vec3 w)
{
	return vec3(g.vertices.f[o.x], g.vertices.f[o.x + 1u], g.vertices.f[o.x + 2u])*w.x +
		vec3(g.vertices.f[o.y], g.vertices.f[o.y + 1u], g.vertices.f[o.y + 2u])*w.y +
		vec3(g.vertices.f[o.z], g.vertices.f[o.z + 1u], g.vertices.f[o.z + 2u])*w.z;
}

vec4
VertexColor(HitGeometry g, uvec3 o, vec3 w)
{
	return unpackUnorm4x8(floatBitsToUint(g.vertices.f[o.x]))*w.x +
		unpackUnorm4x8(floatBitsToUint(g.vertices.f[o.y]))*w.y +
		unpackUnorm4x8(floatBitsToUint(g.vertices.f[o.z]))*w.z;
}

// anything in mask within tmax, the alpha tested ones where their texture keeps it
bool
RtOccluded(vec3 origin, vec3 dir, float tmax, uint mask)
{
	rayQueryEXT rq;
	rayQueryInitializeEXT(rq, u_reflectTlas, gl_RayFlagsTerminateOnFirstHitEXT, mask, origin, 0.0, dir, tmax);
	while(rayQueryProceedEXT(rq)){
		if(AlphaKeeps(rayQueryGetIntersectionInstanceCustomIndexEXT(rq, false) +
		              rayQueryGetIntersectionGeometryIndexEXT(rq, false),
		              rayQueryGetIntersectionPrimitiveIndexEXT(rq, false),
		              rayQueryGetIntersectionBarycentricsEXT(rq, false), u_reflectSampler))
			rayQueryConfirmIntersectionEXT(rq);
	}
	return rayQueryGetIntersectionTypeEXT(rq, true) != gl_RayQueryCommittedIntersectionNoneEXT;
}

// what the ray from origin along dir sees, dist how far origin is from the camera: the texture's mip and the fog
// go by the whole way
vec3
RtReflect(vec3 origin, vec3 dir, float dist, uint mask)
{
	rayQueryEXT rq;
	rayQueryInitializeEXT(rq, u_reflectTlas, gl_RayFlagsNoneEXT, mask, origin, 0.0, dir, u_reflRange.y);
	while(rayQueryProceedEXT(rq)){
		if(AlphaKeeps(rayQueryGetIntersectionInstanceCustomIndexEXT(rq, false) +
		              rayQueryGetIntersectionGeometryIndexEXT(rq, false),
		              rayQueryGetIntersectionPrimitiveIndexEXT(rq, false),
		              rayQueryGetIntersectionBarycentricsEXT(rq, false), u_reflectSampler))
			rayQueryConfirmIntersectionEXT(rq);
	}
	if(rayQueryGetIntersectionTypeEXT(rq, true) == gl_RayQueryCommittedIntersectionNoneEXT)
		return RtSky(dir);

	float t = rayQueryGetIntersectionTEXT(rq, true);
	HitGeometry g = u_geometries[rayQueryGetIntersectionInstanceCustomIndexEXT(rq, true) +
		rayQueryGetIntersectionGeometryIndexEXT(rq, true)];
	uvec3 v = Triangle(g, rayQueryGetIntersectionPrimitiveIndexEXT(rq, true));
	vec3 w = Weights(rayQueryGetIntersectionBarycentricsEXT(rq, true));
	float far = dist + t;
	vec4 color = unpackUnorm4x8(g.color);
	if(g.texture != NO_TEXTURE && g.uvOffset != NO_ATTRIB){
		float lod = log2(max(far*REFLECT_LOD_SCALE, 1.0));
		color *= textureLod(sampler2D(u_textures[nonuniformEXT(g.texture)], u_reflectSampler), HitUv(g, v, w), lod);
	}
	vec3 light;
	if(g.colorOffset != NO_ATTRIB)
		light = VertexColor(g, v*g.stride + g.colorOffset, w).rgb + u_reflAmbient.rgb;
	else{
		float sun = REFLECT_FLAT_SUN;
		if(g.normalOffset != NO_ATTRIB){
			vec3 n = mat3(rayQueryGetIntersectionObjectToWorldEXT(rq, true))*VertexVec3(g, v*g.stride + g.normalOffset, w);
			float len = length(n);
			// the side the ray sees
			if(len > 0.0){
				n /= len;
				sun = max(dot(dot(n, dir) > 0.0 ? -n : n, u_reflToSun.xyz), 0.0);
			}
		}
		light = u_reflAmbient.rgb + u_reflSun.rgb*sun;
	}
	vec3 c = color.rgb*clamp(light, 0.0, 1.0);
	float fog = clamp((u_reflRange.x - far)/(u_reflRange.x - u_reflFog.a), 0.0, 1.0);
	return mix(u_reflFog.rgb, c, fog);
}
