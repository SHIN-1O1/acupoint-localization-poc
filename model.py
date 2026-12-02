"""
Anatomical stream + acupoint-specific cross-attention (paper Sec. III-E/F).

The visual (CNN) stream is a plug-in: pass image tokens `vis` (B, Nv, d) once you
have rendered images (see blender/). In this landmark-only PoC it is None, which
corresponds to the paper's "w/o visual stream" configuration.
"""
import torch
import torch.nn as nn
from synth_hands import BONES

K = 7


def skeleton_adj(n=21):
    A = torch.eye(n)
    for p, c in BONES:
        A[p, c] = A[c, p] = 1
    d = A.sum(1).rsqrt()
    return d[:, None] * A * d[None, :]


class GCNLayer(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.lin = nn.Linear(d, d)
        self.norm = nn.LayerNorm(d)

    def forward(self, x, A):
        return self.norm(x + torch.relu(self.lin(A @ x)))


class AcupointNet(nn.Module):
    def __init__(self, node_in=6, prof_in=38, d=96, use_profile=True, use_prior=True,
                 out_dim=3, layers_gcn=3, layers_dec=2, heads=4):
        super().__init__()
        self.use_profile, self.use_prior = use_profile, use_prior
        self.register_buffer("A", skeleton_adj())
        self.node_emb = nn.Linear(node_in, d)
        self.joint_id = nn.Parameter(torch.randn(21, d) * 0.02)
        self.gcn = nn.ModuleList([GCNLayer(d) for _ in range(layers_gcn)])
        self.prof_emb = nn.Sequential(nn.Linear(prof_in, d), nn.ReLU(), nn.Linear(d, d))
        self.queries = nn.Parameter(torch.randn(K, d) * 0.02)          # e_k
        self.prior_emb = nn.Sequential(nn.Linear(out_dim, d), nn.ReLU(), nn.Linear(d, d))  # phi
        dec = nn.TransformerDecoderLayer(d, heads, 2 * d, dropout=0.0, batch_first=True)
        self.decoder = nn.TransformerDecoder(dec, layers_dec)
        self.delta_head = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, out_dim))
        self.sigma_head = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 1))

    def forward(self, nodes, prof, prior, vis=None):
        x = self.node_emb(nodes) + self.joint_id
        for g in self.gcn:
            x = g(x, self.A)
        mem = [x]
        if self.use_profile:
            mem.append(self.prof_emb(prof)[:, None])
        if vis is not None:
            mem.append(vis)
        mem = torch.cat(mem, 1)                              # [V; L; b]
        q = self.queries.expand(nodes.shape[0], -1, -1)
        if self.use_prior:
            q = q + self.prior_emb(prior)
        h = self.decoder(q, mem)                             # eq. (5)
        delta = self.delta_head(h)
        base = prior if self.use_prior else 0.0
        return base + delta, self.sigma_head(h).squeeze(-1)  # y_hat (eq. 6), log sigma


def losses(y_hat, log_sig, y, cun, pairs, d_ref, lam_anat=0.5, lam_conf=0.05, use_anat=True):
    """Composite loss (eq. 7) without the depth term (depth is given by the 3D input here).
    L_pos: L1 in normalized frame. L_anat: inter-point distances in personal cun (eq. 8).
    L_conf: heteroscedastic NLL (eq. 9)."""
    l_pos = (y_hat - y).abs().sum(-1).mean()
    l = l_pos
    l_anat = torch.zeros((), device=y.device)
    if use_anat:
        i, j = pairs[:, 0], pairs[:, 1]
        dist = (y_hat[:, i] - y_hat[:, j]).norm(dim=-1)            # in units of s
        target = d_ref[None] * cun[:, None]                        # d_kl * c_mf / s
        l_anat = (dist - target).abs().mean()
        l = l + lam_anat * l_anat
    err2 = ((y_hat.detach() - y) ** 2).sum(-1)
    l_conf = (0.5 * err2 * torch.exp(-2 * log_sig) + log_sig).mean()
    l = l + lam_conf * l_conf
    return l, dict(pos=l_pos.item(), anat=l_anat.item(), conf=l_conf.item())
