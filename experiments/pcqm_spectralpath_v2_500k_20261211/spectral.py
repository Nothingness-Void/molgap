"""1-Lipschitz ReLU PSD Gram K_+ with hybrid stock-eigh routing and an exact Daleckii-Krein adjoint, plus the index-free modal-lift initializer X0.

  A = U diag(lam) U^T (lam descending, padding rows/cols of A are zero),  K_+ = U diag(relu(lam)) U^T.
Backward (symmetric grad G of K_+, M = U^T G U):  dA = U (Gamma o M) U^T,
  Gamma_ij = (relu(l_i) - relu(l_j)) / (l_i - l_j)   (tie limit 1[(l_i + l_j) / 2 > 0]),  every entry lies in [0, 1]: no 1/gap blow-up.
No tau, no delta, no taper, no clamp.

modal_lift builds X0 = E_top + E_rest R from E = U relu(lam)^(1/2) with ZERO atom-index dependence: complete spectral clusters stay in the top-3
columns (a cluster straddling the 3|4 boundary moves wholly to E_rest), non-degenerate modes are sign-fixed by skewness, and R (N(0, 1/3))
is indexed by the MODE number and seeded by an order-independent graph hash (topo_prep.lift_matrix).
"""
import torch

GPU_MAX_WIDTH = 32
LIFT = dict(floor_rel=1e-4, floor_abs=1e-6, tie_rel=1e-4, tie_abs=1e-5, skew3=1e-4, skew5=1e-5)


def eigh_desc(A, route="auto", counts=None):
    """Descending eigenpairs. Width <= 32: stock GPU eigh. Wider: molecules with <= 32 atoms stay on the GPU (cropped to
    width 32), the rest run stock CPU eigh and the eigensystem is copied back, so no big molecule slows the others."""
    width = A.shape[-1]
    use_gpu = A.is_cuda and (route == "gpu" or (route == "auto" and width <= GPU_MAX_WIDTH))
    if not A.is_cuda or use_gpu:
        lam, vec = torch.linalg.eigh(A)
        return lam.flip(-1), vec.flip(-1)
    if route == "cpu":
        lam, vec = torch.linalg.eigh(A.cpu())
        return lam.to(A.device).flip(-1), vec.to(A.device).flip(-1)
    counts = (A.diagonal(dim1=1, dim2=2) != 0).sum(1) if counts is None else counts
    big = counts.cpu() > GPU_MAX_WIDTH
    lam = A.new_zeros(A.shape[:2])
    vec = torch.eye(width, dtype=A.dtype, device=A.device).expand_as(A).clone()
    if (~big).any():
        small = (~big).to(A.device)
        ls, vs = torch.linalg.eigh(A[small][:, :GPU_MAX_WIDTH, :GPU_MAX_WIDTH])
        lam[small, :GPU_MAX_WIDTH] = ls
        vec[small, :GPU_MAX_WIDTH, :GPU_MAX_WIDTH] = vs
    if big.any():
        bg = big.to(A.device)
        lb, vb = torch.linalg.eigh(A[bg].cpu())
        lam[bg], vec[bg] = lb.to(A.device), vb.to(A.device)
    lam, idx = lam.sort(-1, descending=True)
    return lam, vec.gather(2, idx[:, None, :].expand_as(vec))


def _tie_eps(lam):
    return torch.finfo(lam.dtype).eps * 64 * (1.0 + lam.abs().amax(-1))


def gamma_matrix(lam, w=None):
    """Divided differences of relu on the eigenvalues, every entry in [0, 1]; tie limit 1[(l_i + l_j) / 2 > 0]."""
    w = lam.clamp_min(0.0) if w is None else w
    diff = lam[:, :, None] - lam[:, None, :]
    tie = diff.abs() <= _tie_eps(lam)[:, None, None]
    divided = (w[:, :, None] - w[:, None, :]) / torch.where(tie, torch.ones_like(diff), diff)
    return torch.where(tie, (0.5 * (lam[:, :, None] + lam[:, None, :]) > 0).to(lam.dtype), divided)


class SpectralKplus(torch.autograd.Function):
    @staticmethod
    def forward(ctx, A, route="auto", counts=None):
        lam, U = eigh_desc(A, route, counts)
        w = lam.clamp_min(0.0)
        K = (U * w[:, None, :]) @ U.transpose(1, 2)
        ctx.save_for_backward(lam, U, w)
        ctx.mark_non_differentiable(lam, U)
        return K, lam, U

    @staticmethod
    def backward(ctx, grad_k, *_):
        lam, U, w = ctx.saved_tensors
        G = 0.5 * (grad_k + grad_k.transpose(1, 2))
        M = U.transpose(1, 2) @ G @ U
        gamma = gamma_matrix(lam, w)
        grad_a = U @ (gamma * M) @ U.transpose(1, 2)
        return 0.5 * (grad_a + grad_a.transpose(1, 2)), None, None


def spectral_kplus(A, route="auto", counts=None):
    """A: (B, W, W) symmetric, padded rows/cols zero. Returns (K_+, lam, U); lam/U are non-differentiable."""
    return SpectralKplus.apply(A, route, counts)


@torch.no_grad()
def modal_lift(lam, U, lift, cfg=LIFT, info=False):
    """X0 (B, W, 3) from the eigensystem (descending lam), `lift` (B, >=W, 3) = per-graph R. Detached; index-free (see module docstring).
    info=True also returns diagnostics: skewness-fallback modes, degenerate clusters left in E_rest, boundary straddles."""
    size, width = lam.shape
    dt = lam.dtype
    lam_p = lam.clamp_min(0.0)
    active = lam_p > torch.clamp(cfg["floor_rel"] * lam_p[:, :1], min=cfg["floor_abs"])
    mode = torch.arange(width, device=lam.device)[None]
    # spectral clusters: consecutive modes closer than tie_abs + tie_rel * |lam|
    same = (lam[:, :-1] - lam[:, 1:]) <= cfg["tie_abs"] + cfg["tie_rel"] * lam[:, :-1].abs()
    cid = torch.cumsum(torch.cat([torch.zeros_like(same[:, :1]), ~same], 1).long(), 1)
    csize = torch.zeros(size, width, dtype=torch.long, device=lam.device).scatter_add_(1, cid, active.long()).gather(1, cid)
    straddle = same[:, 2] & active[:, 3] if width > 3 else torch.zeros(size, dtype=torch.bool, device=lam.device)
    top = (mode < 3) & active & ~(straddle[:, None] & (cid == cid[:, 2:3]))
    # skewness sign for every non-degenerate active mode (top and rest): u -> -u would otherwise change X = E_top + E_rest R
    s3, s5 = U.pow(3).sum(1), U.pow(5).sum(1)
    sign = torch.where(s3.abs() > cfg["skew3"], s3.sign(), torch.where(s5.abs() > cfg["skew5"], s5.sign(), torch.ones_like(s3)))
    single = active & (csize == 1)
    U = U * torch.where(single, sign, torch.ones_like(sign))[:, None, :]
    E = U * (lam_p.sqrt() * active.to(dt))[:, None, :]
    rest = active & ~top
    top_cols = E[:, :, :3] * top[:, None, :3].to(dt) if width >= 3 else E * top[:, None, :].to(dt)
    x0 = torch.zeros(size, width, 3, dtype=dt, device=lam.device)
    x0[:, :, :top_cols.shape[2]] = top_cols
    x0 = x0 + (E * rest[:, None, :].to(dt)) @ lift[:, :width].to(dt)
    if not info:
        return x0
    fallback = (active & (s3.abs() <= cfg["skew3"]) & (csize == 1)).sum(1)
    cluster_in_rest = (rest & (csize > 1)).any(1)
    tied = (active & (csize > 1)).any(1)  # any tied active cluster (top or rest): eigenvector basis inside it is solver-arbitrary => distributional lift
    return x0, dict(skew_fallback_modes=fallback, cluster_in_rest=cluster_in_rest, tied_active=tied, straddle=straddle, active_modes=active.sum(1), top_modes=top.sum(1))
