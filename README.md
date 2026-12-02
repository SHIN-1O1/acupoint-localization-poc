# Anatomy-Aware 3D Hand Acupoint Localization — Proof of Concept

Working skeleton for the paper *"Anatomy-Aware Deep Learning Framework for Personalized 3D Hand
Acupoint Localization"* (A. Sherwin Infano, Rishab P Doshi, Nikhil H, Dr. N. S. Gowri Ganesh).

It implements the paper's core pipeline end to end and trains it on **synthetic hands**, so the
method can be demonstrated before real, expert-annotated data is collected:

| Paper section | Implemented in |
|---|---|
| III-B Personalized hand frame (o, R, s), handedness-invariant | `hand_frame.py` → `hand_frame`, `to_frame`, `from_frame` |
| III-C Calibration profile b (bone ratios, palm width, MF-cun, 15 flexion angles; median over open-hand frames) | `hand_frame.py` → `profile`, `calibration_profile` |
| III-D Anatomical prior ȳ_k = Σ w_kj q_j + t_k (anchors from Table II, LS-fitted) | `hand_frame.py` → `FittedPrior` |
| III-E Anatomical stream (3-layer GCN on the hand skeleton) + profile token + acupoint queries with cross-attention, residual Δ_k and log σ_k heads | `model.py` → `AcupointNet` |
| III-F Loss L_pos + λ₁L_anat (cun distances) + λ₃L_conf (heteroscedastic) | `model.py` → `losses` |
| IV (data efficiency) Fewer annotated subjects | `low_data.py` |
| IV Subject-independent 70/15/15 split, MDE/NME/PCK, palm-size quartiles, ablations, paired Wilcoxon test | `train.py` |
| Synthetic data from Blender (images, depth, exact 3D acupoint labels) | `blender/` |

## Quick start

```bash
pip install -r requirements.txt
python train.py --subjects 600 --frames 20 --epochs 60 --seeds 3   # ~45 min on 2 CPU cores
python visualize.py --run .
```

For a 15-second smoke test, use `python train.py --subjects 60 --frames 10 --epochs 5 --seeds 1`.

Outputs: `results.json`, `train_log.txt`, `full_model.pt`, `full_test_predictions.npz`,
`fig_hand_predictions.png`, `fig_comparison.png`. The results reported below are in `results/`.

## How the synthetic hands work (`synth_hands.py`)

Each simulated **subject** gets their own anatomy: palm length, palm width, finger and thumb length
factors, plus **hidden** parameters the model never sees: metacarpal-base position, soft-tissue
thickness, and the true crease-to-crease cun. Each **frame** re-poses the hand (finger flexion,
thumb abduction), mirrors it for left hands, rotates it randomly (palm or dorsum towards the
camera) and places it 35–60 cm from the camera. Detector-like noise is added to the landmarks
(σ = 2.5 mm), annotation noise to the labels (σ = 0.7 mm), and 25% of frames get synthetic
occlusion (2–4 corrupted finger landmarks).

Ground-truth acupoints (LI4, LI3, SI3, TE3, PC8, HT8, LU10) are placed from that partly hidden
anatomy, following simplified WHO-style definitions: a fraction along a metacarpal, an offset in
cun, and dorsal or palmar skin depth. That recreates the problem the paper describes:
fixed ratios are biased, a fitted prior helps, and a model that sees the individual's
proportions can learn the remainder.

## Results (synthetic test subjects, unseen in training)

**Main run:** 600 synthetic subjects × 20 frames, subject-disjoint 70/15/15 split (8,400 / 1,800 / 1,800 frames), mean ± std over 3 seeds.

| Method | MDE3D (mm) | NME (%) | PCK@5mm (%) | PCK@10mm (%) | MDE2D (px) | small palms (mm) | large palms (mm) | occluded (mm) |
|---|---|---|---|---|---|---|---|---|
| B1_fixed_rules | 12.03 | 11.92 | 10.4 | 42.6 | 14.05 | 10.77 | 13.44 | 12.33 |
| Prior_only_fitted | 3.82 | 3.80 | 77.9 | 99.0 | 3.77 | 3.60 | 3.97 | 4.16 |
| NoPersonalization | 3.52 ± 0.03 | 3.50 | 83.3 | 99.4 | 3.43 | 3.29 | 3.73 | 3.95 |
| **Full** | 3.04 ± 0.02 | 3.02 | 90.8 | 99.9 | 2.94 | 2.87 | 3.12 | 3.33 |
| w/o_prior | 3.03 ± 0.01 | 3.01 | 90.8 | 99.9 | 2.92 | 2.86 | 3.13 | 3.38 |
| w/o_profile | 2.99 ± 0.01 | 2.98 | 91.4 | 99.9 | 2.93 | 2.85 | 3.07 | 3.32 |
| w/o_L_anat | 2.85 ± 0.02 | 2.84 | 93.6 | 100.0 | 2.79 | 2.75 | 2.90 | 3.16 |

Paired Wilcoxon over the 90 test subjects (Full vs …): rules p=2e-16, prior-only p=2e-16, no-personalization p=3e-16, w/o prior p=0.60, w/o profile p=0.33, w/o L_anat p=2e-09.
Uncertainty: Spearman(σ, error) = 0.14; mean σ on occluded frames is 1.03× that on clean frames.

**Low-data run** (`low_data.py`): the same test subjects, but only N annotated training subjects. MDE3D in mm, 3 seeds.

| Train subjects | Prior only | NoPersonalization | w/o prior | w/o L_anat | Full |
|---|---|---|---|---|---|
| 10 | 3.85 | 9.98 | 4.75 | 3.82 | 3.83 |
| 20 | 3.83 | 5.47 | 3.84 | 3.70 | 3.74 |
| 40 | 3.83 | 4.57 | 3.33 | 3.57 | 3.63 |

### What the numbers say

1. **The personalized hand frame is the biggest win.** Every model inside the frame beats the same network on raw camera coordinates (3.0 vs 3.5 mm with 420 subjects). With 10 subjects the gap is 3.8 vs 10.0 mm. Fixed proportional rules are far worse (12 mm), mostly because they cannot adapt depth or individual proportions.
2. **The anatomical prior matters when labelled data is scarce.** With 10 training subjects, removing the prior raises the error from 3.8 to 4.7 mm. With 40 or more subjects the residual network no longer needs it (no significant difference at 420). With 10–20 subjects the full model does little better than the prior alone, so in that regime the prior is doing most of the work.
3. **The calibration profile b shows no measurable gain here**, because the network can already read the proportions from the current frame's landmarks.
4. **L_anat slightly hurts** (2.85 mm without it vs 3.04 mm with it). It uses the image-based MF-cun, which differs from the true cun by a hidden per-subject factor. This is the approximation the paper's limitations section mentions. Consider a smaller λ₁, or applying it only in the low-data regime.
5. **Uncertainty is only weakly calibrated** (Spearman 0.14; σ barely rises on occluded frames). Possible fixes: raise λ₃, train σ on an un-detached NLL, or add stronger occlusion augmentation.

These are honest outcomes, and some of them refine the paper's claims. Update Sec. V and the ablation discussion to match whatever the real data shows.


## Important: what this proves and what it doesn't

* **It does prove** that the pipeline is correct and trainable: the frame is invariant to
  handedness, position, rotation and size; the prior and residual formulation works; the losses
  are stable; uncertainty tracks error; and the evaluation and ablation protocol runs as described.
* **It does not prove clinical accuracy.** The synthetic acupoint positions follow rules written
  in `synth_hands.py`, so the errors here measure how well the model recovers *those* rules from
  noisy landmarks, not real anatomy. Report these numbers as a *synthetic feasibility study*
  in the paper, not as Table III/IV results on real subjects.
* This is the landmark-only configuration (the paper's "w/o visual stream"). The visual stream
  plugs in through `AcupointNet(..., vis=tokens)` once you have images (see below).

## Next step: Blender-rendered hands (`blender/`)

1. Get a rigged hand. The Rigify human meta-rig works out of the box with
   `blender/config_rigify.json`; MakeHuman or MB-Lab hands also work if you edit the bone names.
2. In Edit Mode, select the skin vertices at each acupoint and assign them to vertex groups
   `acu_LI4`, `acu_LI3`, `acu_SI3`, `acu_TE3`, `acu_PC8`, `acu_HT8`, `acu_LU10`. Ideally do this
   with a practitioner, using the WHO 2008 standard. This is the only manual labelling step,
   because the labels then follow the mesh through every pose.
3. Render:
   ```bash
   blender -b hand.blend -P blender/render_dataset.py -- \
       --config blender/config_rigify.json --out data/blender --subjects 50 --frames 20
   ```
   This writes RGB PNGs, an EXR depth pass, and per-frame JSON with 21 landmarks and 7 acupoints
   (3D in OpenCV camera coordinates, 2D pixels, visibility) plus intrinsics K. It randomizes hand
   size, finger and palm proportions, pose, skin tone, lighting, background, lens and viewpoint.
4. Train the same model on it:
   ```bash
   python blender/blender_to_npz.py --labels data/blender/labels --out data/blender.npz
   python train.py --data data/blender.npz --epochs 60 --seeds 3
   ```
5. For the full dual-stream model, run MediaPipe Hands on the rendered PNGs, crop at 256×256, and
   feed CNN tokens (for example HRNet-W18 or MobileNetV3 features with 2D positional encoding) as
   `vis`. Add `L_depth` using the EXR depth at each acupoint pixel.

The Blender script has been syntax-checked but **not yet run inside Blender**. Expect to adjust
bone names, the bend axis (`bend_axis`) and the pose limits for your rig.

## Repository layout

```
synth_hands.py        procedural subject/pose/camera generator + GT acupoints
hand_frame.py         personal frame, calibration profile, rule & fitted priors
model.py              GCN + profile token + acupoint-query cross-attention, losses
train.py              data split, training, baselines, ablations, metrics, Wilcoxon
visualize.py          figures
low_data.py           data-efficiency experiment (10/20/40 training subjects)
blender/              Blender renderer, Rigify config, converter to .npz
results/              results.json, log and figures from the reference run
```

Not a medical device. For education and research visualization only.
