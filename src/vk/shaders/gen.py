# compiles the vulkan shaders into spir-v C arrays (spv/*.spv.inc)
# usage: python gen.py [path to glslangValidator]
# an application shader (see vkshader.h), with this directory as include path:
#   python gen.py <glslangValidator> -o out.spv.inc -n name src [-DDEFINE ...]
import os, subprocess, sys

GLSLANG = sys.argv[1] if len(sys.argv) > 1 else r"C:\VulkanSDK\1.4.363.1\Bin\glslangValidator.exe"
FULLLIGHT = ["-DDIRECTIONALS", "-DPOINTLIGHTS", "-DSPOTLIGHTS"]

# name, source, defines
variants = [
	("im2d_vert", "im2d.vert", []),
	("im3d_vert", "im3d.vert", []),
	("default_vert", "default.vert", []),
	("default_fullLight_vert", "default.vert", FULLLIGHT),
	("uv_vert", "default.vert", ["-DTEX0_TRANSFORM"]),
	("uv_fullLight_vert", "default.vert", ["-DTEX0_TRANSFORM"] + FULLLIGHT),
	("skin_vert", "skin.vert", []),
	("skin_fullLight_vert", "skin.vert", FULLLIGHT),
	("skin_uv_vert", "skin.vert", ["-DTEX0_TRANSFORM"]),
	("skin_uv_fullLight_vert", "skin.vert", ["-DTEX0_TRANSFORM"] + FULLLIGHT),
	("skin_env_vert", "skin.vert", ["-DENVMAP"]),
	("skin_env_fullLight_vert", "skin.vert", ["-DENVMAP"] + FULLLIGHT),
	# skin as curved triangles
	("skin_tess_vert", "skin.vert", ["-DTESS"]),
	("skin_tess_fullLight_vert", "skin.vert", ["-DTESS"] + FULLLIGHT),
	("skin_tesc", "skin.tesc", []),
	("skin_tese", "skin.tese", []),
	("matfx_env_vert", "matfx_env.vert", []),
	("matfx_env_fullLight_vert", "matfx_env.vert", FULLLIGHT),
	("simple_frag", "simple.frag", []),
	("simple_noAT_frag", "simple.frag", ["-DNO_ALPHATEST"]),
	# lit by pixel, skin_tese's
	("simple_pixel_frag", "simple.frag", ["-DPIXEL_LIGHT"] + FULLLIGHT),
	("simple_pixel_noAT_frag", "simple.frag", ["-DPIXEL_LIGHT", "-DNO_ALPHATEST"] + FULLLIGHT),
	("matfx_env_frag", "matfx_env.frag", []),
	("matfx_env_noAT_frag", "matfx_env.frag", ["-DNO_ALPHATEST"]),
	("gamma_vert", "gamma.vert", []),
	("gamma_frag", "gamma.frag", []),
	("gamma_local_frag", "gamma_local.frag", []),
	("scene_frag", "scene.frag", []),
	# ray traced shadows, with ray queries
	("rtshadow_vert", "rtshadow.vert", []),
	("rttrace_frag", "rttrace.frag", []),
	("rttrace_msaa_frag", "rttrace.frag", ["-DMSAA"]),
	("rtshadow_frag", "rtshadow.frag", []),
	("rtshadow_msaa_frag", "rtshadow.frag", ["-DMSAA"]),
	("rtshadow_lights_frag", "rtshadow.frag", ["-DLIGHTS"]),
	("rtshadow_lights_msaa_frag", "rtshadow.frag", ["-DLIGHTS", "-DMSAA"]),
	# the screen space occlusion's blend alone
	("rtshadow_ao_frag", "rtshadow.frag", ["-DAO_ONLY"]),
	("rtshadow_ao_msaa_frag", "rtshadow.frag", ["-DAO_ONLY", "-DMSAA"]),
	("rtaccum_comp", "rtaccum.comp", []),
	("rtscatter_frag", "rtscatter.frag", []),
	("rtscatter_msaa_frag", "rtscatter.frag", ["-DMSAA"]),
	# the lights' light the air scatters
	("rtlightscatter_frag", "rtlightscatter.frag", []),
	("rtlightscatter_msaa_frag", "rtlightscatter.frag", ["-DMSAA"]),
	# the wet ground's reflections
	("rtwet_frag", "rtwet.frag", []),
	("rtwet_msaa_frag", "rtwet.frag", ["-DMSAA"]),
	("rtwetblend_frag", "rtwetblend.frag", []),
	("rtwetblend_msaa_frag", "rtwetblend.frag", ["-DMSAA"]),
	("rtskin_comp", "rtskin.comp", []),
	("rtwind_comp", "rtwind.comp", []),
	("ssao_frag", "ssao.frag", []),
	("ssao_msaa_frag", "ssao.frag", ["-DMSAA"]),
	# the screen space occlusion's ground truth estimator
	("gtao_frag", "gtao.frag", []),
	("gtao_msaa_frag", "gtao.frag", ["-DMSAA"]),
	# the scene's distance, the scene copy's depth levels
	("scenedist_frag", "scenedist.frag", []),
	("scenedist_msaa_frag", "scenedist.frag", ["-DMSAA"]),
	("scenelevels_comp", "scenelevels.comp", []),
	("scenelevels_msaa_comp", "scenelevels.comp", ["-DMSAA"]),
	# occlusion culling
	("occldepth_comp", "occldepth.comp", []),
	("occldepth_msaa_comp", "occldepth.comp", ["-DMSAA"]),
	# cmaa2
	("cmaa2_edges_comp", "cmaa2_edges.comp", []),
	("cmaa2_shapes_comp", "cmaa2_shapes.comp", []),
	("cmaa2_vert", "cmaa2.vert", []),
	("cmaa2_frag", "cmaa2.frag", []),
	# taa
	("taa_comp", "taa.comp", []),
	("taa_frag", "taa.frag", []),
	# where what moves by itself was the last frame
	("motion_vert", "motion.vert", []),
	("motion_skin_vert", "motion.vert", ["-DSKIN"]),
	("motion_frag", "motion.frag", []),
	# the cloud layer
	("clouds_frag", "clouds.frag", []),
	("clouds_msaa_frag", "clouds.frag", ["-DMSAA"]),
	("clouds_high_frag", "clouds.frag", ["-DHIGH"]),
	("clouds_high_msaa_frag", "clouds.frag", ["-DHIGH", "-DMSAA"]),
	("cloudsresolve_frag", "cloudsresolve.frag", []),
	("cloudsresolve_msaa_frag", "cloudsresolve.frag", ["-DMSAA"]),
	("cloudsblend_frag", "cloudsblend.frag", []),
	("cloudshadow_frag", "cloudshadow.frag", []),
]

here = os.path.dirname(os.path.abspath(__file__))

# for the drivers of vulkan 1.1. a discard is 1.3's demote, vkcompat.cpp makes it a kill where there's none
DEMOTE = ["-P#extension GL_EXT_demote_to_helper_invocation : require", "-Ddiscard=demote"]

def compile(name, src, defs, out):
	spv = out + ".spv"
	cmd = [GLSLANG, "-V", "--target-env", "vulkan1.1", "-I" + here] + defs + ["-o", spv, src]
	if src.endswith(".frag"):
		cmd[1:1] = DEMOTE
	subprocess.run(cmd, check=True)
	data = open(spv, "rb").read()
	os.remove(spv)
	words = [int.from_bytes(data[i:i+4], "little") for i in range(0, len(data), 4)]
	with open(out, "w", newline="\n") as f:
		f.write("// generated by gen.py from %s %s, do not edit\n" % (os.path.basename(src), " ".join(defs)))
		f.write("static const uint32 %s_spv[] = {\n" % name)
		for i in range(0, len(words), 8):
			f.write("\t" + ", ".join("0x%08x" % w for w in words[i:i+8]) + ",\n")
		f.write("};\n")

if len(sys.argv) > 2:
	args = sys.argv[2:]
	out = args[args.index("-o")+1]
	name = args[args.index("-n")+1]
	rest = [a for i, a in enumerate(args) if a not in ("-o", "-n") and (i == 0 or args[i-1] not in ("-o", "-n"))]
	compile(name, rest[0], rest[1:], out)
else:
	for name, src, defs in variants:
		compile(name, os.path.join(here, src), defs, os.path.join(here, "spv", name + ".spv.inc"))
