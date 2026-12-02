"""
Convert Blender renders (labels/*.json) into the same .npz format the trainer
uses, so `python train.py --data data/blender.npz` runs on rendered hands.

Detector noise is simulated on the landmarks (Blender gives perfect joints);
set --lm_noise_mm 0 if you instead run MediaPipe on the rendered PNGs and
store its output in landmarks_3d.

  python blender/blender_to_npz.py --labels data/blender/labels --out data/blender.npz
"""
import argparse, glob, json, os
import numpy as np

ACUPOINTS = ["LI4", "LI3", "SI3", "TE3", "PC8", "HT8", "LU10"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lm_noise_mm", type=float, default=2.5)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    labs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(a.labels, "*.json")))]
    if not labs:
        raise SystemExit("no label files found")
    by_subj = {}
    for L in labs:
        by_subj.setdefault(L["subject"], {"calib": [], "frames": []})
        by_subj[L["subject"]]["calib" if L["calib"] else "frames"].append(L)
    noise = lambda x: x + rng.normal(0, a.lm_noise_mm / 1000, x.shape)
    out = {k: [] for k in ["lm", "acu", "subj", "left", "palm_len", "calib_lm", "image"]}
    T = min(len(v["calib"]) for v in by_subj.values())
    for s, v in by_subj.items():
        if T == 0:
            raise SystemExit("render with --calib_frames >= 1")
        calib = np.stack([noise(np.array(c["landmarks_3d"])) for c in v["calib"][:T]])
        for L in v["frames"]:
            P = np.array(L["landmarks_3d"])
            out["lm"].append(noise(P))
            out["acu"].append(np.array([L["acupoints"][k]["p3d"] for k in ACUPOINTS]))
            out["subj"].append(s)
            out["left"].append(L["left"])
            out["palm_len"].append(np.linalg.norm(P[9] - P[0]))
            out["calib_lm"].append(calib)
            out["image"].append(f"{L['frame']:06d}.png")
    np.savez(a.out, **{k: np.asarray(v) for k, v in out.items()})
    print(f"wrote {len(out['lm'])} frames from {len(by_subj)} subjects -> {a.out}")


if __name__ == "__main__":
    main()
