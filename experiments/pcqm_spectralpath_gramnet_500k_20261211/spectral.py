"""Smooth rank-3 PSD Gram K3 with hybrid stock-eigh routing and an exact Daleckii-Krein adjoint (pure PyTorch).

  lam_1 >= ... >= lam_N (padding rows/cols of A are zero), tau = max(0, lam_4) (0 if N < 4),
  delta = 1e-3 + 1e-4 ||A||_F + 0.05 tau, w_i = lam_i * smoothstep((lam_i - tau) / delta), K3 = U diag(w) U^T.
Backward (symmetric grad G of K3, M = U^T G U):
  dA = U (Gamma o M) U^T            Gamma_ij = (w_i - w_j) / (lam_i - lam_j), limit w'(mid) on ties (fixed tau, delta)
     + (a_tau + 0.05 a_delta) 1[lam_4 > 0] P / m + a_delta 1e-4 A / ||A||_F
  with P / m the projector average over the (possibly tied) cutoff eigenspace of multiplicity m.
rr_stp=True detaches the eigenvectors (Gamma off-diagonal dropped): ablation fallback only.
"""
import torch

STATS = {"exceed": 0, "calls": 0}  # |Gamma| > CLAMP entries seen in backward (diagnostic only, never clamped); "exceed" is a tensor
CLAMP = 40.0
GPU_MAX_WIDTH = 32


def smoothstep(x):
    x = x.clamp(0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def smoothstep_slope(x):
    inside = (x > 0) & (x < 1)
    return torch.where(inside, 6.0 * x * (1.0 - x), torch.zeros_like(x))


def taper(lam, tau, delta):
    return lam * smoothstep((lam - tau[..., None]) / delta[..., None])


def taper_slope(lam, tau, delta):
    """d w / d lam at fixed (tau, delta)."""
    x = (lam - tau[..., None]) / delta[..., None]
    return smoothstep(x) + lam * smoothstep_slope(x) / delta[..., None]


def tau_delta(lam, fro):
    tau = lam[:, 3].clamp_min(0.0) if lam.shape[-1] >= 4 else torch.zeros_like(fro)
    return tau, 1e-3 + 1e-4 * fro + 0.05 * tau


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


class SpectralK3(torch.autograd.Function):
    @staticmethod
    def forward(ctx, A, rr_stp=False, route="auto", counts=None):
        lam, U = eigh_desc(A, route, counts)
        fro = A.flatten(1).norm(dim=1)
        tau, delta = tau_delta(lam, fro)
        w = taper(lam, tau, delta)
        K = (U * w[:, None, :]) @ U.transpose(1, 2)
        ctx.save_for_backward(A, lam, U, w, tau, delta, fro)
        ctx.rr_stp = rr_stp
        ctx.mark_non_differentiable(lam, U)
        return K, lam, U

    @staticmethod
    def backward(ctx, grad_k, *_):
        A, lam, U, w, tau, delta, fro = ctx.saved_tensors
        G = 0.5 * (grad_k + grad_k.transpose(1, 2))
        M = U.transpose(1, 2) @ G @ U
        slope = taper_slope(lam, tau, delta)
        if ctx.rr_stp:
            gamma = torch.diag_embed(slope)
        else:
            diff = lam[:, :, None] - lam[:, None, :]
            tie = diff.abs() <= _tie_eps(lam)[:, None, None]
            divided = (w[:, :, None] - w[:, None, :]) / torch.where(tie, torch.ones_like(diff), diff)
            mid = taper_slope(0.5 * (lam[:, :, None] + lam[:, None, :]).flatten(1), tau, delta).view_as(diff)
            gamma = torch.where(tie, mid, divided)
            STATS["calls"] += 1
            STATS["exceed"] = STATS["exceed"] + (gamma.abs() > CLAMP).sum()
        grad_a = U @ (gamma * M) @ U.transpose(1, 2)
        mdiag = M.diagonal(dim1=1, dim2=2)
        x = (lam - tau[:, None]) / delta[:, None]
        base = lam * smoothstep_slope(x)
        d_tau = (-base / delta[:, None] * mdiag).sum(1)
        d_delta = (-base * x / delta[:, None] * mdiag).sum(1)
        coeff = d_tau + 0.05 * d_delta
        if A.shape[-1] >= 4:
            cluster = ((lam - lam[:, 3:4]).abs() <= _tie_eps(lam)[:, None]).to(lam.dtype)
            active = (lam[:, 3] > 0).to(lam.dtype)
            proj = (U * cluster[:, None, :]) @ U.transpose(1, 2) / cluster.sum(1).clamp_min(1.0)[:, None, None]
            grad_a = grad_a + (coeff * active)[:, None, None] * proj
        safe = fro.clamp_min(torch.finfo(fro.dtype).tiny)
        grad_a = grad_a + (1e-4 * d_delta * (fro > 0) / safe)[:, None, None] * A
        return 0.5 * (grad_a + grad_a.transpose(1, 2)), None, None, None


def spectral_k3(A, rr_stp=False, route="auto", counts=None):
    """A: (B, W, W) symmetric, padded rows/cols zero. Returns (K3, lam, U); lam/U are non-differentiable."""
    return SpectralK3.apply(A, rr_stp, route, counts)


@torch.no_grad()
def served_x(lam, U, A):
    """3D representative X = U[:, :, :3] diag(sqrt(w[:3])), defined up to O(3). Evaluation only."""
    tau, delta = tau_delta(lam, A.flatten(1).norm(dim=1))
    return U[:, :, :3] * taper(lam, tau, delta)[:, None, :3].clamp_min(0.0).sqrt()
