"""
Personalized hand frame (paper Sec. III-B), calibration profile (III-C) and
anatomical prior (III-D). Works on batches of 3D landmarks (numpy).
"""
import numpy as np
from synth_hands import BONES, ANCHORS, ACUPOINTS

FINGER_JOINTS = [(0, 5, 6), (5, 6, 7), (6, 7, 8), (0, 9, 10), (9, 10, 11), (10, 11, 12),
                 (0, 13, 14), (13, 14, 15), (14, 15, 16), (0, 17, 18), (17, 18, 19),
                 (18, 19, 20), (0, 1, 2), (1, 2, 3), (2, 3, 4)]   # 15 flexion angles


def hand_frame(P, left):
    """P: (N,21,3), left: (N,) bool -> origin o (N,3), rotation R (N,3,3), scale s (N,)
    Rows of R are x_h (to middle MCP), y_h (to thumb), z_h (dorsal)."""
    h = np.where(left, -1.0, 1.0)[:, None]
    o = P[:, 0]
    s = np.linalg.norm(P[:, 9] - o, axis=-1)
    x = (P[:, 9] - o) / s[:, None]
    n = np.cross(P[:, 5] - o, P[:, 17] - o)
    z = -h * n
    z = z - (z * x).sum(-1, keepdims=True) * x
    z /= np.linalg.norm(z, axis=-1, keepdims=True)
    y = h * np.cross(z, x)
    R = np.stack([x, y, z], 1)
    return o, R, s


def to_frame(X, o, R, s):
    return np.einsum("nij,nkj->nki", R, X - o[:, None]) / s[:, None, None]


def from_frame(Y, o, R, s):
    return np.einsum("nji,nkj->nki", R, Y) * s[:, None, None] + o[:, None]


def angles(Q):
    a = []
    for i, j, k in FINGER_JOINTS:
        u, v = Q[:, j] - Q[:, i], Q[:, k] - Q[:, j]
        c = (u * v).sum(-1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1) + 1e-9)
        a.append(np.arccos(np.clip(c, -1, 1)))
    return np.stack(a, -1)


def profile(Q):
    """Q: normalized landmarks (N,21,3) -> profile vector (N,38):
    20 bone lengths/s, palm width/s, image cun/s, 15 flexion angles, thumb abduction."""
    bl = np.stack([np.linalg.norm(Q[:, c] - Q[:, p], axis=-1) for p, c in BONES], -1)
    pw = np.linalg.norm(Q[:, 5] - Q[:, 17], axis=-1)[:, None]
    cmf = np.linalg.norm(Q[:, 11] - Q[:, 10], axis=-1)[:, None]
    th = Q[:, 2] - Q[:, 1]
    abd = np.arctan2(th[:, 1], th[:, 0])[:, None]
    return np.concatenate([bl, pw, cmf, angles(Q), abd], -1)


def calibration_profile(calib_lm, left):
    """calib_lm: (N,T,21,3) open-hand frames -> median profile per sample (N,38)."""
    N, T = calib_lm.shape[:2]
    flat = calib_lm.reshape(N * T, 21, 3)
    o, R, s = hand_frame(flat, np.repeat(left, T))
    b = profile(to_frame(flat, o, R, s)).reshape(N, T, -1)
    return np.median(b, 1)


# ---------------- anatomical prior: y_k = sum_j w_kj q_j + t_k ----------------
# Hand-written "textbook" rule weights (baseline B1, fixed, not fitted).
RULE_W = {
    "LI4": {0: 0.25, 2: 0.25, 5: 0.50},
    "LI3": {5: 0.85, 0: 0.15},
    "SI3": {17: 0.85, 0: 0.15},
    "TE3": {13: 0.40, 17: 0.40, 0: 0.20},
    "PC8": {5: 0.40, 9: 0.40, 0: 0.20},
    "HT8": {13: 0.40, 17: 0.40, 0: 0.20},
    "LU10": {1: 0.5, 2: 0.5},
}


# fixed textbook depth: dorsal points sit above the bone plane, palmar below
RULE_Z = {"LI4": 0.07, "LI3": 0.07, "SI3": 0.03, "TE3": 0.07, "PC8": -0.09, "HT8": -0.09, "LU10": -0.07}


def rule_prior(Q):
    out = []
    for k in ACUPOINTS:
        y = sum(w * Q[:, j] for j, w in RULE_W[k].items())
        out.append(y + np.array([0, 0, RULE_Z[k]]))
    return np.stack(out, 1)


class FittedPrior:
    """Weights constrained to sum to 1 plus an offset, fitted by least squares on
    training annotations (paper eq. 4)."""

    def fit(self, Q, Y):
        self.params = {}
        for i, k in enumerate(ACUPOINTS):
            A = ANCHORS[k]
            ref = A[0]
            # y - q_ref = sum_{j != ref} w_j (q_j - q_ref) + t    (enforces sum w = 1)
            cols = [Q[:, j] - Q[:, ref] for j in A[1:]]
            n = Q.shape[0]
            X = np.zeros((n * 3, len(cols) + 3))
            for c, col in enumerate(cols):
                X[:, c] = col.reshape(-1)
            X[:, len(cols):] = np.tile(np.eye(3), (n, 1))
            tgt = (Y[:, i] - Q[:, ref]).reshape(-1)
            sol, *_ = np.linalg.lstsq(X, tgt, rcond=None)
            self.params[k] = (A, sol)
        return self

    def __call__(self, Q):
        out = []
        for k in ACUPOINTS:
            A, sol = self.params[k]
            ref = A[0]
            y = Q[:, ref] + sol[-3:]
            for c, j in enumerate(A[1:]):
                y = y + sol[c] * (Q[:, j] - Q[:, ref])
            out.append(y)
        return np.stack(out, 1)
