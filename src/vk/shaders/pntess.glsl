// pn triangles with adjacent edge normals (pn-aen, mcdonald and kilgard 2010), the tessellation
// stages of drawInstTess. the positions get a cubic curve from the vertex normals, so smooth
// surfaces get round silhouettes. where the normals are split both sides of the edge average the
// same normals, so the edge stays a crease and the sides meet. all else is interpolated linearly.
// a patch is PN_PATCH_SIZE (TESS_PATCH_SIZE of vkpipe.h) world space points and normals of the
// vertex shader: the triangle's 0 1 2, then for edge i (i to i+1) the neighbour's vertex at i and
// the one at i+1. an edge without exactly one neighbour (the mesh's border, where another atomic
// may go on flat, or one of three triangles and more) has the triangle's own at i+1 and i there,
// and it stays straight like the flat triangles. so does an edge whose neighbour isn't at the
// same points after the vertex shader (other skin weights), on both sides. last for edge i the
// neighbour's third vertex (the triangle's own without one), for the faces both sides of the edge.
// where two patches share an edge they compute its points from the same values in the same order,
// so they meet exactly (no cracks), see PnEdgePosition.
// low poly models have normals that don't follow the surface (a thin tube's, smoothed with its end
// cap, a long edge's): such an edge stays straight as well (PnCrease), and no control point gets
// further from the flat triangle than PN_MAX_OFFSET of its edge, so nothing balloons. a flat cap
// whose normals lean off it to the sides keeps all its edges straight, so it stays flat.
// after header_ubo.glsl. u_tessParams: x the most segments an edge, y an edge's length over its
// distance to its segments, z how much of the curve (0 is the flat triangle)

#define PN_PATCH_SIZE 12
// the curve's seven control points the control shader passes on, a patch vec3[7]
#define PN_LOCATION 8
// an edge is straight where the normals at its ends are further apart than about 60 degrees
#define PN_CREASE_COS 0.5
// or one leans along it more than 30 degrees, as on a corner's or a cap's
#define PN_TILT_SIN 0.5
// or they don't lean like an arc's (about equally, opposite ways): smoothed with something else
#define PN_TILT_ASYM 0.3
// the most a control point gets off the flat triangle, by its edge's length (the longest edge for
// the centre one). the curve's middle is then off by up to 3/4 of it
#define PN_MAX_OFFSET 0.15
// an edge with a normal further than about 45 degrees off either face along it stays straight (a
// sharp edge's smoothed normals, a cap's), and such a triangle gets no bulge in the middle
#define PN_FACE_COS 0.7

vec3
PnNormal(vec3 n)
{
	float l = length(n);
	return l > 0.0 ? n/l : vec3(0.0);
}

// the control point a third along the edge from a: in a's tangent plane by its normal on this
// side, and by the one on the other side, averaged. the other side gets the same one
vec3
PnEdgePoint(vec3 a, vec3 b, vec3 n, vec3 nAdj)
{
	precise vec3 p = 2.0*a + b;
	precise vec3 e = b - a;
	precise vec3 d = (dot(e, n)*n + dot(e, nAdj)*nAdj)/6.0;
	precise float l = length(d);
	precise float lmax = length(e)*PN_MAX_OFFSET;
	if(l > lmax)
		d *= lmax/l;
	precise vec3 r = p/3.0 - d;
	return r;
}

// a before b in a fixed order of the positions
bool
PnBefore(vec3 a, vec3 b)
{
	if(a.x != b.x)
		return a.x < b.x;
	if(a.y != b.y)
		return a.y < b.y;
	return a.z < b.z;
}

// how far the normals at an edge's ends are off the face f, the least abs cosine
float
PnFacing(vec3 f, vec3 na, vec3 nb, vec3 ma, vec3 mb)
{
	precise float c = min(min(abs(dot(f, na)), abs(dot(f, nb))), min(abs(dot(f, ma)), abs(dot(f, mb))));
	return c;
}

// whether the shared edge between a and b stays straight: its normals at a and b on this side (na nb)
// and on the other (ma mb), this side's third vertex c and the other's d. the other side has them
// the other way round, so it goes by the positions' order and both decide the same
bool
PnCrease(vec3 a, vec3 b, vec3 c, vec3 d, vec3 na, vec3 nb, vec3 ma, vec3 mb)
{
	if(PnBefore(b, a)){
		vec3 t = a; a = b; b = t;
		t = na; na = nb; nb = t;
		t = ma; ma = mb; mb = t;
	}
	precise vec3 e = normalize(b - a);
	precise float bend = min(dot(na, nb), dot(ma, mb));
	precise float tilt = max(max(abs(dot(e, na)), abs(dot(e, nb))), max(abs(dot(e, ma)), abs(dot(e, mb))));
	precise float asym = max(abs(dot(e, na) + dot(e, nb)), abs(dot(e, ma) + dot(e, mb)));
	precise vec3 fc = PnNormal(cross(b - a, c - a));
	precise vec3 fd = PnNormal(cross(b - a, d - a));
	precise float facing = min(PnFacing(fc, na, nb, ma, mb), PnFacing(fd, na, nb, ma, mb));
	return bend < PN_CREASE_COS || tilt > PN_TILT_SIN || asym > PN_TILT_ASYM || facing < PN_FACE_COS;
}

// b210 b120 b021 b012 b102 b201 and b111
void
PnControlPoints(vec3 p[PN_PATCH_SIZE], vec3 n[PN_PATCH_SIZE], out vec3 b[7])
{
	for(int i = 0; i < PN_PATCH_SIZE; i++)
		n[i] = PnNormal(n[i]);
	for(int i = 0; i < 3; i++){
		int j = i == 2 ? 0 : i+1;
		vec3 na = n[i], nb = n[j];
		vec3 adjA = n[3+i*2], adjB = n[4+i*2];
		// without the neighbour or on a crease no normals, the thirds of the straight edge
		if(p[3+i*2] != p[i] || p[4+i*2] != p[j] ||
		   PnCrease(p[i], p[j], p[3-i-j], p[9+i], na, nb, adjA, adjB)){
			na = nb = vec3(0.0);
			adjA = adjB = vec3(0.0);
		}
		b[i*2] = PnEdgePoint(p[i], p[j], na, adjA);
		b[i*2+1] = PnEdgePoint(p[j], p[i], nb, adjB);
	}
	vec3 e = (b[0] + b[1] + b[2] + b[3] + b[4] + b[5])/6.0;
	vec3 v = (p[0] + p[1] + p[2])/3.0;
	// only the patch's own, the edges don't need it
	vec3 f = PnNormal(cross(p[1] - p[0], p[2] - p[0]));
	float facing = min(min(abs(dot(f, n[0])), abs(dot(f, n[1]))), abs(dot(f, n[2])));
	vec3 d = facing < PN_FACE_COS ? e - v : (e - v)*1.5;
	float l = length(d);
	float lmax = max(max(distance(p[0], p[1]), distance(p[1], p[2])), distance(p[2], p[0]))*PN_MAX_OFFSET;
	if(l > lmax)
		d *= lmax/l;
	b[6] = v + d;
}

// segments of the edge between a and b by its size on the screen, the same both ways round
float
PnEdgeFactor(vec3 a, vec3 b)
{
	precise vec3 mid = (a + b)*0.5;
	precise float dist = max(length((u_view*vec4(mid, 1.0)).xyz), 0.01);
	precise float f = clamp(distance(a, b)*u_tessParams.y/dist, 1.0, u_tessParams.x);
	return f;
}

// xyz gl_TessLevelOuter, each the edge across from that vertex, w gl_TessLevelInner[0]
vec4
PnTessLevels(vec3 p0, vec3 p1, vec3 p2)
{
	vec3 f = vec3(PnEdgeFactor(p1, p2), PnEdgeFactor(p2, p0), PnEdgeFactor(p0, p1));
	return vec4(f, max(max(f.x, f.y), f.z));
}

// a point on the edge between a and b, wa and wb their weights. the edge's other patch has it the
// other way round, so it goes by the positions' order: the same operations on the same values
vec3
PnEdgePosition(vec3 pa, vec3 pb, vec3 ba, vec3 bb, float wa, float wb)
{
	if(PnBefore(pb, pa)){
		vec3 t = pa; pa = pb; pb = t;
		t = ba; ba = bb; bb = t;
		float f = wa; wa = wb; wb = f;
	}
	precise vec3 pn = pa*(wa*wa*wa) + ba*(wa*wa*(3.0*wb)) + bb*(wb*wb*(3.0*wa)) + pb*(wb*wb*wb);
	precise vec3 lin = pa*wa + pb*wb;
	precise vec3 r = mix(lin, pn, u_tessParams.z);
	return r;
}

// the position at the barycentric w (gl_TessCoord) from the corners and the control points
vec3
PnPosition(vec3 p0, vec3 p1, vec3 p2, vec3 b[7], vec3 w)
{
	// on the edges what their other patches have too
	if(w.z == 0.0)
		return PnEdgePosition(p0, p1, b[0], b[1], w.x, w.y);
	if(w.x == 0.0)
		return PnEdgePosition(p1, p2, b[2], b[3], w.y, w.z);
	if(w.y == 0.0)
		return PnEdgePosition(p2, p0, b[4], b[5], w.z, w.x);
	vec3 w2 = w*w;
	precise vec3 pn = p0*(w2.x*w.x) + p1*(w2.y*w.y) + p2*(w2.z*w.z) +
		b[0]*(3.0*w2.x*w.y) + b[1]*(3.0*w.x*w2.y) +
		b[2]*(3.0*w2.y*w.z) + b[3]*(3.0*w.y*w2.z) +
		b[4]*(3.0*w2.z*w.x) + b[5]*(3.0*w.z*w2.x) +
		b[6]*(6.0*w.x*w.y*w.z);
	vec3 lin = p0*w.x + p1*w.y + p2*w.z;
	precise vec3 r = mix(lin, pn, u_tessParams.z);
	return r;
}

// as header.vert's DoFog and ToVulkanClip
float
PnFog(float w)
{
	return clamp((w - u_fogEnd)*u_fogRange, u_fogDisable, 1.0);
}

vec4
PnVulkanClip(vec4 p)
{
	p.y = -p.y;
	p.z = (p.z + p.w)*0.5;
	return p;
}
