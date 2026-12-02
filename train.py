"""
Proof-of-concept training + evaluation on synthetic hands.

Runs the paper's comparison on a subject-independent split (70/15/15):
  B1  fixed proportional rules (no learning)
  P   fitted anatomical prior only (eq. 4, least squares)
  NP  learned model WITHOUT personal frame/profile/prior (absolute coords, in the spirit of B4)
  FULL  personal frame + profile b + prior + residual + L_anat + L_conf
  ablations: -prior, -profile, -L_anat

Usage:  python train.py --subjects 600 --epochs 60 --seeds 3
        python train.py --data data/blender.npz      # Blender-rendered hands
"""
import argparse, json, time
import numpy as np
import torch
from scipy.stats import spearmanr, wilcoxon

from synth_hands import make_dataset, project, ACUPOINTS, BONES
from hand_frame import (hand_frame, to_frame, from_frame, calibration_profile,
                        rule_prior, FittedPrior)
from model import AcupointNet, losses

PARENTS = np.zeros(21, int)
for p, c in BONES:
    PARENTS[c] = p
PAIRS = np.array([[0, 1], [0, 6], [1, 4], [2, 3], [2, 5], [3, 5], [4, 5], [0, 4]])  # acupoint pairs with cun distances


def occlude(lm, rng, p=0.25, sigma=0.012):
    """Synthetic occlusion: corrupt 2-4 finger landmarks (frame anchors 0,5,9,17 kept)."""
    lm = lm.copy()
    occ = rng.random(len(lm)) < p
    cand = [i for i in range(21) if i not in (0, 5, 9, 17)]
    for n in np.where(occ)[0]:
        idx = rng.choice(cand, rng.integers(2, 5), replace=False)
        lm[n, idx] += rng.normal(0, sigma, (len(idx), 3))
    return lm, occ


def prepare(d, rng):
    lm, occ = occlude(d["lm"], rng)
    o, R, s = hand_frame(lm, d["left"])
    Q = to_frame(lm, o, R, s)
    Y = to_frame(d["acu"], o, R, s)
    b = calibration_profile(d["calib_lm"], d["left"])
    nodes = np.concatenate([Q, Q - Q[:, PARENTS]], -1)
    # non-personalized inputs: wrist-centred camera coords in decimetres, no rotation/scale
    Pc = (lm - lm[:, :1]) * 10
    nodes_np = np.concatenate([Pc, Pc - Pc[:, PARENTS]], -1)
    Ync = (d["acu"] - lm[:, :1]) * 10
    return dict(Q=Q, Y=Y, b=b, nodes=nodes, o=o, R=R, s=s, occ=occ, lm=lm,
                nodes_np=nodes_np, Ync=Ync, acu=d["acu"], subj=d["subj"],
                palm=d["palm_len"])


def subset(D, m):
    return {k: v[m] for k, v in D.items()}


def metrics(pred3d, D):
    """pred3d: camera-frame metres (N,K,3)."""
    e3 = np.linalg.norm(pred3d - D["acu"], axis=-1) * 1000          # mm
    e2 = np.linalg.norm(project(pred3d) - project(D["acu"]), axis=-1)  # px
    nme = e3 / (D["s"][:, None] * 1000) * 100
    q = np.quantile(D["palm"], [0.25, 0.75])
    per_subj = np.array([e3[D["subj"] == u].mean() for u in np.unique(D["subj"])])
    return dict(MDE3D_mm=e3.mean(), RMSE3D_mm=np.sqrt((e3 ** 2).mean()), MDE2D_px=e2.mean(),
                NME_pct=nme.mean(), PCK5mm=(e3 < 5).mean() * 100, PCK10mm=(e3 < 10).mean() * 100,
                MDE_small_hands=e3[D["palm"] <= q[0]].mean(), MDE_large_hands=e3[D["palm"] >= q[1]].mean(),
                MDE_occluded=e3[D["occ"]].mean(), MDE_clean=e3[~D["occ"]].mean(),
                per_point_mm=dict(zip(ACUPOINTS, e3.mean(0).round(2).tolist()))), per_subj, e3


def train_model(cfg, Dtr, Dva, prior_fn, d_ref, epochs, seed, log):
    torch.manual_seed(seed)
    personal = cfg.get("personal", True)
    net = AcupointNet(use_profile=cfg.get("profile", True) and personal,
                      use_prior=cfg.get("prior", True) and personal)
    T = lambda a: torch.tensor(a, dtype=torch.float32)

    def tensors(D):
        if personal:
            return T(D["nodes"]), T(D["b"]), T(prior_fn(D["Q"])), T(D["Y"]), T(D["b"][:, 21])
        return T(D["nodes_np"]), T(D["b"]), torch.zeros(len(D["Q"]), 7, 3), T(D["Ync"]), T(D["b"][:, 21])

    tr, va = tensors(Dtr), tensors(Dva)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    steps = epochs * int(np.ceil(len(tr[0]) / 256))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    pairs, dref = torch.tensor(PAIRS), T(d_ref)
    best, best_state = 1e9, None
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(tr[0]))
        for i in range(0, len(perm), 256):
            idx = perm[i:i + 256]
            n, b, pr, y, c = (t[idx] for t in tr)
            yh, ls = net(n, b, pr)
            loss, _ = losses(yh, ls, y, c, pairs, dref,
                             use_anat=cfg.get("anat", True) and personal)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if ep % 5 == 4 or ep == epochs - 1:
            pred, _ = predict(net, va, personal, Dva)
            mde = np.linalg.norm(pred - Dva["acu"], axis=-1).mean() * 1000
            log(f"    ep {ep+1:3d}  val MDE3D {mde:.2f} mm")
            if mde < best:
                best, best_state = mde, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    return net, tensors


@torch.no_grad()
def predict(net, tens, personal, D):
    net.eval()
    yh, ls = net(tens[0], tens[1], tens[2])
    yh, sig = yh.numpy(), ls.exp().numpy()
    if personal:
        return from_frame(yh, D["o"], D["R"], D["s"]), sig
    return yh / 10 + D["lm"][:, :1], sig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", type=int, default=600)
    ap.add_argument("--frames", type=int, default=20)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--out", default="results.json")
    ap.add_argument("--data", default=None, help=".npz from blender/blender_to_npz.py (default: procedural hands)")
    a = ap.parse_args()
    logf = open("train_log.txt", "w")
    def log(m):
        print(m, flush=True); logf.write(m + "\n"); logf.flush()

    t0 = time.time()
    if a.data:
        z = np.load(a.data)
        d = {k: z[k] for k in ["lm", "acu", "subj", "left", "palm_len", "calib_lm"]}
        _, d["subj"] = np.unique(d["subj"], return_inverse=True)
        a.subjects = int(d["subj"].max()) + 1
    else:
        d = make_dataset(a.subjects, a.frames, seed=0)
    D = prepare(d, np.random.default_rng(1))
    rng = np.random.default_rng(2)
    subj = rng.permutation(a.subjects)
    ntr, nva = int(0.7 * a.subjects), int(0.15 * a.subjects)
    split = {"train": subj[:ntr], "val": subj[ntr:ntr + nva], "test": subj[ntr + nva:]}
    Dtr, Dva, Dte = (subset(D, np.isin(D["subj"], split[k])) for k in ["train", "val", "test"])
    log(f"data: {len(Dtr['Q'])} train / {len(Dva['Q'])} val / {len(Dte['Q'])} test frames, "
        f"subject-disjoint, generated in {time.time()-t0:.1f}s")

    fp = FittedPrior().fit(Dtr["Q"], Dtr["Y"])
    # standard inter-point distances in cun, estimated once from training labels
    cun = Dtr["b"][:, 21]
    d_ref = np.array([np.median(np.linalg.norm(Dtr["Y"][:, i] - Dtr["Y"][:, j], axis=-1) / cun)
                      for i, j in PAIRS])

    results, subj_err = {}, {}
    for name, fn in [("B1_fixed_rules", rule_prior), ("Prior_only_fitted", fp)]:
        m, ps, _ = metrics(from_frame(fn(Dte["Q"]), Dte["o"], Dte["R"], Dte["s"]), Dte)
        results[name] = {k: (round(float(v), 3) if not isinstance(v, dict) else v) for k, v in m.items()}
        subj_err[name] = ps
        log(f"{name:24s} MDE3D {m['MDE3D_mm']:.2f} mm  PCK@5 {m['PCK5mm']:.1f}%")

    configs = {
        "NoPersonalization": dict(personal=False),
        "Full": dict(),
        "w/o_prior": dict(prior=False),
        "w/o_profile": dict(profile=False),
        "w/o_L_anat": dict(anat=False),
    }
    calib = {}
    for name, cfg in configs.items():
        runs, ps_all = [], []
        for seed in range(a.seeds):
            log(f"[{name}] seed {seed}")
            net, tens = train_model(cfg, Dtr, Dva, fp, d_ref, a.epochs, seed, log)
            pred, sig = predict(net, tens(Dte), cfg.get("personal", True), Dte)
            m, ps, e3 = metrics(pred, Dte)
            runs.append(m); ps_all.append(ps)
            if name == "Full":
                s_mean = sig.mean(-1)
                calib.setdefault("spearman_sigma_vs_error", []).append(
                    float(spearmanr(sig.reshape(-1), e3.reshape(-1))[0]))
                calib.setdefault("sigma_occluded_over_clean", []).append(
                    float(s_mean[Dte["occ"]].mean() / s_mean[~Dte["occ"]].mean()))
                if seed == 0:
                    np.savez("full_test_predictions.npz", pred=pred, sigma=sig, gt=Dte["acu"],
                             lm=Dte["lm"], occ=Dte["occ"], left=d["left"][np.isin(D["subj"], split["test"])])
                    torch.save(net.state_dict(), "full_model.pt")
            log(f"  -> test MDE3D {m['MDE3D_mm']:.2f} mm  PCK@5 {m['PCK5mm']:.1f}%")
        agg = {}
        for k in runs[0]:
            if k == "per_point_mm":
                agg[k] = {p: round(float(np.mean([r[k][p] for r in runs])), 2) for p in ACUPOINTS}
            else:
                v = np.array([r[k] for r in runs])
                agg[k] = round(float(v.mean()), 3); agg[k + "_std"] = round(float(v.std()), 3)
        results[name] = agg
        subj_err[name] = np.mean(ps_all, 0)

    results["Full"]["calibration"] = {k: round(float(np.mean(v)), 3) for k, v in calib.items()}
    sig_tests = {}
    for name in subj_err:
        if name != "Full":
            p = wilcoxon(subj_err["Full"], subj_err[name]).pvalue
            sig_tests[f"Full_vs_{name}"] = float(f"{p:.2e}")
    results["wilcoxon_per_subject_p"] = sig_tests
    results["setup"] = dict(subjects=a.subjects, frames=a.frames, epochs=a.epochs, seeds=a.seeds,
                            landmark_noise_mm=2.5, annotation_noise_mm=0.7, occlusion_rate=0.25,
                            minutes=round((time.time() - t0) / 60, 1))
    json.dump(results, open(a.out, "w"), indent=2)
    log(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
