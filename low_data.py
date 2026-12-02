"""
Data-efficiency experiment: does the anatomical prior help when few annotated
subjects are available (the realistic case for expert-labelled hands)?

Trains Full vs w/o_prior vs NoPersonalization with N training subjects, testing on the
same held-out subjects as train.py.
  python low_data.py --train_subjects 10 20 40 --seeds 2
"""
import argparse, json
import numpy as np
from synth_hands import make_dataset
from hand_frame import FittedPrior, from_frame
from train import prepare, subset, metrics, train_model, predict, PAIRS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", type=int, default=600)
    ap.add_argument("--train_subjects", type=int, nargs="+", default=[10, 20, 40])
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--out", default="results_low_data.json")
    a = ap.parse_args()
    d = make_dataset(a.subjects, 20, seed=0)
    D = prepare(d, np.random.default_rng(1))
    subj = np.random.default_rng(2).permutation(a.subjects)
    ntr, nva = int(0.7 * a.subjects), int(0.15 * a.subjects)
    Dva = subset(D, np.isin(D["subj"], subj[ntr:ntr + nva]))
    Dte = subset(D, np.isin(D["subj"], subj[ntr + nva:]))
    res = {}
    for n in a.train_subjects:
        Dtr = subset(D, np.isin(D["subj"], subj[:n]))
        fp = FittedPrior().fit(Dtr["Q"], Dtr["Y"])
        cun = Dtr["b"][:, 21]
        d_ref = np.array([np.median(np.linalg.norm(Dtr["Y"][:, i] - Dtr["Y"][:, j], axis=-1) / cun)
                          for i, j in PAIRS])
        r = {"Prior_only_fitted": round(float(metrics(
            from_frame(fp(Dte["Q"]), Dte["o"], Dte["R"], Dte["s"]), Dte)[0]["MDE3D_mm"]), 3)}
        for name, cfg in {"NoPersonalization": dict(personal=False), "w/o_prior": dict(prior=False),
                          "w/o_L_anat": dict(anat=False), "Full": dict()}.items():
            v = []
            for seed in range(a.seeds):
                net, tens = train_model(cfg, Dtr, Dva, fp, d_ref, a.epochs, seed, lambda m: None)
                pred, _ = predict(net, tens(Dte), cfg.get("personal", True), Dte)
                v.append(metrics(pred, Dte)[0]["MDE3D_mm"])
            r[name] = round(float(np.mean(v)), 3)
            r[name + "_std"] = round(float(np.std(v)), 3)
        res[f"{n}_train_subjects"] = r
        print(n, r, flush=True)
    json.dump(res, open(a.out, "w"), indent=2)


if __name__ == "__main__":
    main()
