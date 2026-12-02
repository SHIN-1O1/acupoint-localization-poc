"""
Blender synthetic dataset renderer for hand acupoint localization.

Renders a rigged hand with randomized subject shape, pose, skin tone, lighting
and camera, and writes for every frame:
  images/000123.png          RGB
  depth/000123.exr           depth pass (metres)
  labels/000123.json         21 landmarks + 7 acupoints (2D px, 3D camera frame,
                             visibility), camera intrinsics K, subject id

Run (Blender 3.6 / 4.x, Cycles or EEVEE):
  blender -b hand.blend -P blender/render_dataset.py -- \
      --config blender/config_rigify.json --out data/blender --subjects 50 --frames 20

One-time setup in your .blend (see README):
  1. A rigged hand mesh (e.g. Rigify meta-rig hand, MakeHuman / MB-Lab hand).
  2. In Edit Mode, select the skin vertices at each acupoint and assign them to a
     vertex group named acu_LI4, acu_LI3, acu_SI3, acu_TE3, acu_PC8, acu_HT8, acu_LU10
     (mark these with a practitioner / WHO 2008 reference). Their deformed mean
     position becomes the exact 3D ground truth in every render.
  3. Put the bone names in the config JSON.
Coordinates in labels use the OpenCV camera convention (x right, y down, z forward).
"""
import bpy, bmesh, json, math, os, random, sys
from mathutils import Vector, Matrix, Euler

ACUPOINTS = ["LI4", "LI3", "SI3", "TE3", "PC8", "HT8", "LU10"]
SKIN_TONES = [(0.98, 0.80, 0.69), (0.94, 0.72, 0.58), (0.84, 0.60, 0.45), (0.71, 0.48, 0.34),
              (0.55, 0.36, 0.24), (0.40, 0.26, 0.17), (0.28, 0.18, 0.12)]


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--subjects", type=int, default=20)
    ap.add_argument("--frames", type=int, default=20, help="random-pose frames per subject")
    ap.add_argument("--calib_frames", type=int, default=5, help="open-hand frames per subject")
    ap.add_argument("--res", type=int, default=512)
    ap.add_argument("--samples", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args(argv)


# ----------------------------------------------------------------------------- setup
def setup_render(scene, res, samples, out):
    scene.render.resolution_x = scene.render.resolution_y = res
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    if scene.render.engine == "CYCLES":
        scene.cycles.samples = samples
    scene.view_layers[0].use_pass_z = True
    # compositor: write the depth pass to EXR
    scene.use_nodes = True
    nt = scene.node_tree
    for n in list(nt.nodes):
        if n.bl_idname == "CompositorNodeOutputFile":
            nt.nodes.remove(n)
    rl = next((n for n in nt.nodes if n.bl_idname == "CompositorNodeRLayers"), None) \
        or nt.nodes.new("CompositorNodeRLayers")
    fo = nt.nodes.new("CompositorNodeOutputFile")
    fo.base_path = os.path.join(out, "depth")
    fo.format.file_format = "OPEN_EXR"
    fo.format.color_depth = "32"
    fo.file_slots[0].path = "depth_"
    nt.links.new(rl.outputs["Depth"], fo.inputs[0])
    return fo


def intrinsics(scene, cam):
    r = scene.render
    w, h = r.resolution_x, r.resolution_y
    sw = cam.data.sensor_width if cam.data.sensor_fit != "VERTICAL" else cam.data.sensor_height * w / h
    f = cam.data.lens * w / sw
    return [[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]]


def to_cv(cam, p_world):
    p = cam.matrix_world.inverted() @ p_world
    return Vector((p.x, -p.y, -p.z))            # Blender camera -> OpenCV camera


def project(K, X):
    return [K[0][0] * X.x / X.z + K[0][2], K[1][1] * X.y / X.z + K[1][2]]


def visible(scene, depsgraph, cam, p):
    origin = cam.matrix_world.translation
    d = p - origin
    hit, loc, *_ = scene.ray_cast(depsgraph, origin, d.normalized(), distance=d.length + 0.01)
    return (not hit) or (loc - origin).length >= d.length - 0.003


# ----------------------------------------------------------------------- randomize
def randomize_subject(arm, cfg, rng):
    """Per-person proportions: overall size and per-finger length factors."""
    s = rng.gauss(1.0, 0.08)
    arm.scale = (s, s, s)
    for chain in cfg["finger_chains"].values():
        f = rng.gauss(1.0, 0.06)
        pb = arm.pose.bones[chain[0]]
        pb.scale = (1.0, f, 1.0)                  # bone Y = length; children inherit
    pw = rng.gauss(1.0, 0.07)
    arm.pose.bones[cfg["palm_bone"]].scale = (pw, 1.0, 1.0)
    return dict(size=s, palm_width=pw)


def randomize_pose(arm, cfg, rng, open_hand=False):
    lim = cfg["pose_limits_deg"]
    for name, chain in cfg["finger_chains"].items():
        curl = 0.0 if open_hand else rng.random()
        for i, bn in enumerate(chain):
            pb = arm.pose.bones[bn]
            pb.rotation_mode = "XYZ"
            lo, hi = lim["thumb" if name == "thumb" else "finger"][i]
            bend = math.radians(lo + (hi - lo) * curl * rng.uniform(0.7, 1.0)) if not open_hand \
                else math.radians(rng.gauss(0, 3))
            spread = math.radians(rng.gauss(0, lim["spread_sd"])) if i == 0 else 0.0
            axis = cfg.get("bend_axis", "X")
            e = [0.0, 0.0, 0.0]
            e["XYZ".index(axis)] = bend
            e[2 if axis != "Z" else 0] += spread
            pb.rotation_euler = Euler(e, "XYZ")


def randomize_scene(scene, cam, target, mat, cfg, rng):
    # camera on a sphere around the hand, looking at it, showing palm or dorsum
    dist = rng.uniform(0.35, 0.6)
    az, el = rng.uniform(0, 2 * math.pi), math.radians(rng.uniform(-60, 60))
    if rng.random() < 0.5:
        az += math.pi
    c = target + Vector((dist * math.cos(el) * math.cos(az), dist * math.cos(el) * math.sin(az),
                         dist * math.sin(el)))
    cam.location = c
    direction = target - c
    cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    cam.rotation_euler.rotate_axis("Z", rng.uniform(-math.pi, math.pi))   # in-plane roll
    cam.data.lens = rng.uniform(26, 50)
    # skin tone
    if mat is not None:
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        if bsdf:
            t = rng.choice(SKIN_TONES)
            j = [min(1, max(0, x * rng.uniform(0.92, 1.08))) for x in t]
            bsdf.inputs["Base Color"].default_value = (*j, 1)
    # lights and background
    for ob in scene.objects:
        if ob.type == "LIGHT":
            ob.data.energy = ob.data.energy_base * rng.uniform(0.4, 1.8) \
                if "energy_base" in ob.data else ob.data.energy
            ob.rotation_euler = Euler((rng.uniform(0, 1.2), 0, rng.uniform(0, 2 * math.pi)))
    if scene.world and scene.world.node_tree:
        bg = scene.world.node_tree.nodes.get("Background")
        if bg:
            bg.inputs[0].default_value = (rng.random(), rng.random(), rng.random(), 1)
            bg.inputs[1].default_value = rng.uniform(0.3, 1.5)


# --------------------------------------------------------------------------- labels
def acupoint_groups(mesh, cfg):
    idx = {}
    for k in ACUPOINTS:
        g = mesh.vertex_groups.get(cfg["acupoint_groups"][k])
        if g is None:
            raise RuntimeError(f"vertex group {cfg['acupoint_groups'][k]} missing for {k}")
        idx[k] = [v.index for v in mesh.data.vertices if any(e.group == g.index for e in v.groups)]
        if not idx[k]:
            raise RuntimeError(f"vertex group for {k} is empty")
    return idx


def landmark_world(arm, cfg):
    out = []
    for i in range(21):
        bone, end = cfg["landmark_bones"][str(i)]
        pb = arm.pose.bones[bone]
        out.append(arm.matrix_world @ (pb.head if end == "head" else pb.tail))
    return out


def acupoint_world(mesh, depsgraph, groups):
    ev = mesh.evaluated_get(depsgraph)
    me = ev.to_mesh()
    out = {}
    for k, ids in groups.items():
        p = sum((me.vertices[i].co for i in ids), Vector())
        out[k] = mesh.matrix_world @ (p / len(ids))
    ev.to_mesh_clear()
    return out


def main():
    a = parse_args()
    cfg = json.load(open(a.config))
    rng = random.Random(a.seed)
    scene = bpy.context.scene
    arm, mesh, cam = (bpy.data.objects[cfg[k]] for k in ("armature", "mesh", "camera"))
    scene.camera = cam
    mat = mesh.active_material
    for d in ("images", "depth", "labels"):
        os.makedirs(os.path.join(a.out, d), exist_ok=True)
    fo = setup_render(scene, a.res, a.samples, a.out)
    groups = acupoint_groups(mesh, cfg)
    for ob in scene.objects:
        if ob.type == "LIGHT" and "energy_base" not in ob.data:
            ob.data["energy_base"] = ob.data.energy

    i = 0
    for s in range(a.subjects):
        shape = randomize_subject(arm, cfg, rng)
        for f in range(a.calib_frames + a.frames):
            calib = f < a.calib_frames
            randomize_pose(arm, cfg, rng, open_hand=calib)
            bpy.context.view_layer.update()
            target = arm.matrix_world @ arm.pose.bones[cfg["palm_bone"]].head
            randomize_scene(scene, cam, target, mat, cfg, rng)
            bpy.context.view_layer.update()
            dg = bpy.context.evaluated_depsgraph_get()
            K = intrinsics(scene, cam)
            lm_w, acu_w = landmark_world(arm, cfg), acupoint_world(mesh, dg, groups)
            lab = dict(frame=i, subject=s, calib=calib, left=cfg.get("left_hand", False), K=K,
                       shape=shape, landmarks_3d=[], landmarks_2d=[], acupoints={})
            for p in lm_w:
                X = to_cv(cam, p)
                lab["landmarks_3d"].append(list(X)); lab["landmarks_2d"].append(project(K, X))
            for k, p in acu_w.items():
                X = to_cv(cam, p)
                lab["acupoints"][k] = dict(p3d=list(X), p2d=project(K, X),
                                           visible=visible(scene, dg, cam, p))
            name = f"{i:06d}"
            scene.render.filepath = os.path.join(a.out, "images", name + ".png")
            fo.file_slots[0].path = name + "_"
            scene.frame_set(0)
            bpy.ops.render.render(write_still=True)
            json.dump(lab, open(os.path.join(a.out, "labels", name + ".json"), "w"))
            i += 1
        print(f"subject {s+1}/{a.subjects} done ({i} frames)")


if __name__ == "__main__":
    main()
