"""
Procedural synthetic hand generator for the acupoint proof-of-concept.

Each *subject* gets its own hand proportions (palm length, palm width, finger
ratios, thumb geometry, tissue thickness, hidden carpal geometry). Each *frame*
re-poses that hand (finger flexion, thumb abduction), places it in front of a
camera with a random rotation, and adds landmark noise like MediaPipe/RGB-D.

Ground-truth acupoints are defined from *hidden* anatomy (metacarpal bases,
skin thickness, the true crease-based cun) that is only partly observable from
the 21 landmarks. That is exactly the situation in the paper: fixed
proportional rules are biased, a fitted anatomical prior is better, and a
model that sees the subject's proportions can learn the remaining residual.

Coordinates: metres. Landmark indices follow MediaPipe Hands (0 = wrist,
1-4 thumb, 5-8 index, 9-12 middle, 13-16 ring, 17-20 pinky).
"""
import numpy as np

ACUPOINTS = ["LI4", "LI3", "SI3", "TE3", "PC8", "HT8", "LU10"]
# Anchor landmarks from Table II of the paper
ANCHORS = {
    "LI4": [0, 1, 2, 5],
    "LI3": [5, 6, 0],
    "SI3": [17, 18, 0],
    "TE3": [13, 17, 0],
    "PC8": [5, 9, 0],
    "HT8": [13, 17, 0],
    "LU10": [1, 2],
}
BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
         (0, 9), (9, 10), (10, 11), (11, 12), (0, 13), (13, 14), (14, 15),
         (15, 16), (0, 17), (17, 18), (18, 19), (19, 20)]
PARENT = {c: p for p, c in BONES}
CAM = dict(fx=600.0, fy=600.0, cx=320.0, cy=240.0)


def _rot(axis, ang):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K


def sample_subject(rng):
    """Per-person anatomy. Some parameters are hidden (never given to the model)
    but correlated with observable proportions, so they are partly learnable."""
    L = rng.normal(0.100, 0.009)                      # palm length (wrist -> middle MCP)
    w = np.clip(rng.normal(0.85, 0.07), 0.65, 1.05)    # palm width / palm length
    finger_f = rng.normal(1.0, 0.07, size=4)           # per-finger length factor
    bone_j = rng.normal(1.0, 0.03, size=(4, 3))        # per-phalanx jitter
    mcp_x = np.array([0.96, 1.0, 0.95, 0.85]) + rng.normal(0, 0.02, 4)
    mcp_x[1] = 1.0
    thumb_f = rng.normal(1.0, 0.07)
    # hidden: carpal / metacarpal-base position, correlated with palm width
    base_x = 0.18 + 0.35 * (w - 0.85) + rng.normal(0, 0.012)
    # hidden: soft-tissue thickness as a fraction of palm width
    thick = 0.11 * rng.normal(1.0, 0.12) * (1 + 0.8 * (w - 0.85))
    # hidden: true crease-to-crease cun vs. joint-to-joint (image) cun
    cun_f = rng.normal(1.05, 0.03)
    return dict(L=L, w=w, finger_f=finger_f, bone_j=bone_j, mcp_x=mcp_x,
                thumb_f=thumb_f, base_x=base_x, thick=thick, cun_f=cun_f,
                left=bool(rng.random() < 0.5))


def build_hand(subj, pose):
    """Return 21 landmarks and 7 acupoints in the *local* hand frame
    (x -> fingers, y -> thumb side, z -> dorsal), right-hand convention."""
    L, W = subj["L"], subj["w"] * subj["L"]
    P = np.zeros((21, 3))
    mcp_y = np.array([0.42, 0.10, -0.22, -0.55]) * W
    ratios = np.array([[0.45, 0.26, 0.19], [0.50, 0.30, 0.20],
                       [0.47, 0.28, 0.20], [0.37, 0.20, 0.18]])
    for f in range(4):
        i0 = 5 + 4 * f
        P[i0] = [subj["mcp_x"][f] * L, mcp_y[f], 0.0]
        d = P[i0] / np.linalg.norm(P[i0])                 # finger points away from wrist
        d = _rot([0, 0, 1], pose["spread"][f]) @ d
        pos = P[i0].copy()
        R = np.eye(3)
        for j in range(3):
            ang = pose["flex"][f, j]
            side = np.cross([0, 0, 1], d)
            R = _rot(side, ang) @ R                       # flex toward palm (-z)
            seg = ratios[f, j] * subj["finger_f"][f] * subj["bone_j"][f, j] * L
            pos = pos + seg * (R @ d)
            P[i0 + 1 + j] = pos
    # thumb
    P[1] = [0.22 * L, 0.33 * W, -0.02 * L]
    a = pose["thumb_abd"]
    d = _rot([1, 0, 0], -0.5) @ np.array([np.cos(a), np.sin(a), 0.0])  # rotated toward palm
    seglen = np.array([0.45, 0.33, 0.27]) * subj["thumb_f"] * L
    pos, R = P[1].copy(), np.eye(3)
    for j in range(3):
        if j > 0:
            R = _rot(np.cross([0, 0, 1], d), pose["thumb_flex"][j - 1]) @ R
        pos = pos + seglen[j] * (R @ d)
        P[2 + j] = pos

    # ---------- ground-truth acupoints from (partly hidden) anatomy ----------
    cun = np.linalg.norm(P[11] - P[10]) * subj["cun_f"]     # true crease cun
    t = subj["thick"] * W                                   # tissue thickness
    base = lambda f: np.array([subj["base_x"] * L, mcp_y[f] * 0.55, 0.0])
    mc = lambda f, u: base(f) + u * (P[5 + 4 * f] - base(f))    # point along metacarpal
    ez = np.array([0, 0, 1.0])
    ey = np.array([0, 1.0, 0])
    A = {}
    A["LI4"] = mc(0, 0.50 + 0.06 * np.sin(a)) + ey * cun * (0.45 + 0.35 * np.sin(a)) + ez * 0.6 * t
    A["LI3"] = mc(0, 0.86) + ey * 0.30 * cun + ez * 0.7 * t
    A["SI3"] = mc(3, 0.84) - ey * 0.45 * cun + ez * 0.2 * t
    A["TE3"] = 0.5 * (mc(2, 0.78) + mc(3, 0.78)) + ez * t
    A["PC8"] = 0.6 * mc(0, 0.72) + 0.4 * mc(1, 0.72) - ez * 1.2 * t
    A["HT8"] = 0.5 * (mc(2, 0.83) + mc(3, 0.83)) - ez * 1.1 * t
    thumb_mid = 0.5 * (P[1] + P[2])
    perp = np.cross(ez, (P[2] - P[1]) / np.linalg.norm(P[2] - P[1]))
    A["LU10"] = thumb_mid + perp * 0.40 * cun - ez * 0.5 * t
    Y = np.stack([A[k] for k in ACUPOINTS])
    return P, Y


def sample_pose(rng, open_hand=False):
    if open_hand:
        flex = np.abs(rng.normal(0, 0.05, (4, 3)))
        abd, tf = 0.75 + rng.normal(0, 0.05), np.abs(rng.normal(0, 0.05, 2))
    else:
        flex = rng.uniform(0, 1, (4, 3)) * np.array([1.0, 1.4, 0.9]) * rng.uniform(0, 1)
        abd, tf = rng.uniform(0.3, 1.1), rng.uniform(0, 0.8, 2)
    return dict(flex=flex, spread=rng.normal(0, 0.06, 4), thumb_abd=abd, thumb_flex=tf)


def place_in_camera(rng, P, Y, left):
    """Mirror for left hands, random rotation, translate in front of the camera."""
    if left:
        P, Y = P * [1, -1, 1], Y * [1, -1, 1]
    R = _rot([0, 0, 1], rng.uniform(-np.pi, np.pi))
    R = _rot([1, 0, 0], rng.uniform(-0.7, 0.7)) @ R
    R = _rot([0, 1, 0], rng.uniform(-0.7, 0.7)) @ R
    if rng.random() < 0.5:                          # show palm or dorsum
        R = _rot([0, 1, 0], np.pi) @ R
    T = np.array([rng.uniform(-0.08, 0.08), rng.uniform(-0.06, 0.06), rng.uniform(0.35, 0.6)])
    c = P.mean(0)
    return (P - c) @ R.T + T, (Y - c) @ R.T + T


def project(X):
    return np.stack([CAM["fx"] * X[..., 0] / X[..., 2] + CAM["cx"],
                     CAM["fy"] * X[..., 1] / X[..., 2] + CAM["cy"]], -1)


def make_dataset(n_subjects=600, frames=20, calib_frames=10, lm_noise=0.0025,
                 ann_noise=0.0007, seed=0):
    """Returns dict of arrays. Landmarks are noisy (as from a detector + depth);
    acupoint labels carry a little annotation noise."""
    rng = np.random.default_rng(seed)
    out = {k: [] for k in ["lm", "acu", "subj", "left", "palm_len", "calib_lm"]}
    for s in range(n_subjects):
        subj = sample_subject(rng)
        calib = []
        for _ in range(calib_frames):               # ~2 s open-hand calibration
            P, Y = build_hand(subj, sample_pose(rng, open_hand=True))
            P, _ = place_in_camera(rng, P, Y, subj["left"])
            calib.append(P + rng.normal(0, lm_noise, P.shape))
        calib = np.stack(calib)
        for _ in range(frames):
            P, Y = build_hand(subj, sample_pose(rng))
            P, Y = place_in_camera(rng, P, Y, subj["left"])
            out["lm"].append(P + rng.normal(0, lm_noise, P.shape))
            out["acu"].append(Y + rng.normal(0, ann_noise, Y.shape))
            out["subj"].append(s)
            out["left"].append(subj["left"])
            out["palm_len"].append(subj["L"])
            out["calib_lm"].append(calib)
    return {k: np.asarray(v) for k, v in out.items()}


if __name__ == "__main__":
    d = make_dataset(n_subjects=5, frames=2)
    print({k: v.shape for k, v in d.items()})
