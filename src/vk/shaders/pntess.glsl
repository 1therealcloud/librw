// curved triangles near the camera, the tessellation stages of drawInstTess. a quadratic bezier
// triangle (phong tessellation's kind) whose edges bend by the vertex normals of both their sides
// a patch is PN_PATCH_SIZE (TESS_PATCH_SIZE of vkpipe.h) vertex shader outputs: the triangle's 0 1 2,
// for edge i (i to i+1) the neighbour's vertex at i and at i+1, then for edge i the neighbour's third.
// where the edge stays straight vkpipe.cpp puts the own vertices there the other way round, and on an
// arc of the mesh's border or of a crease its vertices before i and after i+1, with i again as the third
// after header_ubo.glsl. u_tessParams: x the most segments an edge, y the screen scale over the error
// in pixels, z how much of the curve (0 the flat triangle)

#define PN_PATCH_SIZE 12
// the edges' bends, a patch vec3[3]
#define PN_LOCATION 8
// a side's normals bend its edge from these angles off its face on (cos 25), not at all from (cos 40)
#define PN_TRUST_START 0.906
#define PN_TRUST_END 0.766
// the two faces of an edge: their normals further apart than this (cos 100) fade the bend out to (cos 125)
#define PN_FOLD_START -0.174
#define PN_FOLD_END -0.574
// how much of a crease's bend goes along the faces where they're nearly flat (it would swing sideways)
#define PN_CREASE_DAMP 0.1
// the most an edge's middle gets off the straight edge, by its length (an octagon's sides)
#define PN_MAX_SAG 0.1
// and by the narrower of its two triangles' heights over it, a long edge by a thin bevel stays straight
#define PN_MAX_SAG_WIDTH 0.25

vec3
PnNormal(vec3 n)
{
	precise float l = length(n);
	precise vec3 r = l > 0.0 ? n/l : vec3(0.0);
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

// how much one side's normals na nb at the edge's ends bend it along the side's face normal f: half
// the curve the normals' tilts along e (b - a) make, only as far as both ends tilt the same way (an
// arc's do, a corner's and an s's don't), and only as much as the normals follow the face
float
PnSideBend(vec3 e, vec3 f, vec3 na, vec3 nb)
{
	precise float ta = -dot(e, na);
	precise float tb = dot(e, nb);
	precise float s = ta + tb;
	precise float sym = max(abs(s) - abs(ta - tb), 0.0);
	precise float trust = smoothstep(PN_TRUST_END, PN_TRUST_START, min(dot(f, na), dot(f, nb)));
	precise float r = (s < 0.0 ? -sym : sym)*trust/8.0;
	return r;
}

// how far the middle of the edge between a and b gets off its straight line. c is this side's third
// vertex, d the other's, na nb this side's normals at a and b, ma mb the other's. each side's bend
// goes along its face normal, a crease's sides at once. the edge's other patch has it all the other
// way round, so it goes by the positions' order: the same operations on the same values, no cracks
vec3
PnEdgeBend(vec3 a, vec3 b, vec3 c, vec3 d, vec3 na, vec3 nb, vec3 ma, vec3 mb)
{
	if(PnBefore(b, a)){
		vec3 t = a; a = b; b = t;
		t = na; na = nb; nb = t;
		t = ma; ma = mb; mb = t;
	}
	if(PnBefore(d, c)){
		vec3 t = c; c = d; d = t;
		t = na; na = ma; ma = t;
		t = nb; nb = mb; mb = t;
	}
	// two triangles on each other
	if(c == d)
		return vec3(0.0);
	precise vec3 e = b - a;
	precise vec3 cc = cross(e, c - a);
	precise vec3 cd = cross(e, d - a);
	precise float len = length(e);
	precise float lc = length(cc);
	precise float ld = length(cd);
	if(lc <= 0.0 || ld <= 0.0)
		return vec3(0.0);
	// the faces' normals the way their vertex normals point
	precise vec3 fc = cc/lc;
	precise vec3 fd = cd/ld;
	if(dot(fc, na + nb) < 0.0)
		fc = -fc;
	if(dot(fd, ma + mb) < 0.0)
		fd = -fd;
	// a fin's faces back to back
	precise float cosf = dot(fc, fd);
	precise float fold = smoothstep(PN_FOLD_END, PN_FOLD_START, cosf);
	if(fold <= 0.0)
		return vec3(0.0);
	precise float kc = PnSideBend(e, fc, na, nb)*fold;
	precise float kd = PnSideBend(e, fd, ma, mb)*fold;
	// h with dot(h, fc) = kc and dot(h, fd) = kd, split along fc + fd and fc - fd
	precise vec3 h = (fc + fd)*((kc + kd)/(2.0*(1.0 + cosf))) +
		(fc - fd)*((kc - kd)/(2.0*(1.0 - cosf) + PN_CREASE_DAMP));
	precise float l = length(h);
	precise float lmax = min(len*PN_MAX_SAG, min(lc, ld)/len*PN_MAX_SAG_WIDTH);
	if(l > lmax)
		h *= lmax/l;
	return h;
}

// as PnEdgeBend, of an arc's edge between a and b: its tangents at them go by the points before and
// after, p and q
vec3
PnArcBend(vec3 a, vec3 b, vec3 p, vec3 q)
{
	if(PnBefore(b, a)){
		vec3 t = a; a = b; b = t;
		t = p; p = q; q = t;
	}
	precise vec3 ta = PnNormal(b - p);
	precise vec3 tb = PnNormal(q - a);
	precise float len = length(b - a);
	precise vec3 h = (ta - tb)*len/8.0;
	precise float l = length(h);
	precise float lmax = len*PN_MAX_SAG;
	if(l > lmax)
		h *= lmax/l;
	return h;
}

// the bends of the edges 0 to 1, 1 to 2 and 2 to 0, by u_tessParams.z. an edge whose neighbour isn't
// at the same points (other skin weights) stays straight
void
PnEdgeBends(vec3 p[PN_PATCH_SIZE], vec3 n[PN_PATCH_SIZE], out vec3 h[3])
{
	for(int i = 0; i < PN_PATCH_SIZE; i++)
		n[i] = PnNormal(n[i]);
	for(int i = 0; i < 3; i++){
		int j = i == 2 ? 0 : i+1;
		h[i] = vec3(0.0);
		if(p[3+i*2] == p[i] && p[4+i*2] == p[j]){
			precise vec3 r = PnEdgeBend(p[i], p[j], p[3-i-j], p[9+i], n[i], n[j], n[3+i*2], n[4+i*2])*u_tessParams.z;
			h[i] = r;
		}else if(p[9+i] == p[i]){
			precise vec3 r = PnArcBend(p[i], p[j], p[3+i*2], p[4+i*2])*u_tessParams.z;
			h[i] = r;
		}
	}
}

// segments of the edge between a and b bent by h, for an error of the flat segments of about
// u_tessParams.y's pixels (a quadratic's is its bend over the segments squared). the same both ways round
float
PnEdgeFactor(vec3 a, vec3 b, vec3 h)
{
	precise vec3 mid = (a + b)*0.5;
	precise float dist = max(length((u_view*vec4(mid, 1.0)).xyz), 0.01);
	precise float f = clamp(sqrt(length(h)*u_tessParams.y/dist), 1.0, u_tessParams.x);
	return f;
}

// xyz gl_TessLevelOuter, each the edge across from that vertex, w gl_TessLevelInner[0]
vec4
PnTessLevels(vec3 p0, vec3 p1, vec3 p2, vec3 h[3])
{
	vec3 f = vec3(PnEdgeFactor(p1, p2, h[1]), PnEdgeFactor(p2, p0, h[2]), PnEdgeFactor(p0, p1, h[0]));
	return vec4(f, max(max(f.x, f.y), f.z));
}

// the position at the barycentric w (gl_TessCoord). on an edge the third weight is 0 and its terms
// drop out exactly, so both patches of the edge add the same two products
vec3
PnPosition(vec3 p0, vec3 p1, vec3 p2, vec3 h[3], vec3 w)
{
	precise vec3 lin = p0*w.x + p1*w.y + p2*w.z;
	precise vec3 bend = h[0]*(w.x*w.y) + h[1]*(w.y*w.z) + h[2]*(w.z*w.x);
	precise vec3 r = lin + bend*4.0;
	return r;
}

// the camera's space first: far from the origin z and w would round apart from each other, by more
// than a decal is over its panel
vec4
PnClip(vec3 pos)
{
	precise vec4 v = u_view * vec4(pos, 1.0);
	precise vec4 r = u_proj * v;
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
