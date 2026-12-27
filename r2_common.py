#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
r2_common.py

Shared pieces for the second-round (R2) re-training of the learned models.

The R1 learned models were trained on raw scales: the spectral branch read the
unscaled sine features of f and emitted unscaled coefficients (standard
deviation 0.04/(p^2+q^2)), the FNO read and emitted raw fields with no padding,
and every loss was a mean-squared error on displacement fields of size ~1e-2.
With gradients that small, Adam's weight decay of 1e-6 dominated the update
and drove most hidden weights towards zero (the subnormal weights of
Section 9.13).  The referee asked for normalization, padding and a budget at
which validation error no longer decreases.  This module provides:

  Standardizer              per-feature z-score fitted on the training split only
  PointwiseNormalizer       Li et al.'s UnitGaussianNormalizer (per grid point)
  NormSpectral              spectral branch on standardized features, predicting
                            standardized coefficients
  NormAnchored              the least-squares-anchored branch, same scaling for
                            its MLP correction; starts exactly at the closed form
  FNO2dRef                  FNO as in Li et al.'s reference code: domain padding,
                            no activation after the last Fourier layer
  NormFNO                   FNO2dRef wrapped in input/output normalizers
  train_plateau             Adam + ReduceLROnPlateau on validation error, epoch 0
                            included as a candidate, stops once validation error
                            has stopped decreasing

Nothing here touches the test set.
"""
import copy, math, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import cmame_extended_study as st


# ------------------------------------------------------------------ scaling
class Standardizer(nn.Module):
    """z = (x - mean) / std, fitted on training data.  scale="feature": mean and
    std per feature; "global": mean per feature, one std (the RMS of the
    per-feature stds) for all; "none": identity, as in R1."""

    def __init__(self, x, floor=1e-8, scale="feature"):
        super().__init__()
        x = x.double()
        mean, std = x.mean(0), x.std(0).clamp_min(floor)
        if scale == "global":
            std = torch.full_like(std, float(std.pow(2).mean().sqrt()))
        elif scale == "none":
            mean, std = torch.zeros_like(mean), torch.ones_like(std)
        self.register_buffer("mean", mean.float())
        self.register_buffer("std", std.float())

    def encode(self, x):
        return (x - self.mean) / self.std

    def decode(self, z):
        return z * self.std + self.mean


class PointwiseNormalizer(nn.Module):
    """Li et al. (2021) UnitGaussianNormalizer: mean and std at every grid point
    and channel over the training samples; eps added to std."""

    def __init__(self, x, eps=1e-5):
        super().__init__()
        self.register_buffer("mean", x.mean(0))
        self.register_buffer("std", x.std(0))
        self.eps = eps

    def encode(self, x):
        return (x - self.mean) / (self.std + self.eps)

    def decode(self, z):
        return z * (self.std + self.eps) + self.mean


class SineProjector(nn.Module):
    """The branch input, 4 * trapezoid( f * phi_k ), with the quadrature weights
    and the sine basis precomputed.  Numerically the same features as
    cmame_extended_study.project_onto_sine, which rebuilds the basis on every
    call; caching it removes that overhead from single-query timings."""

    def __init__(self, modes, grid):
        super().__init__()
        res = grid.shape[0]; h = 1.0 / (res - 1)
        w = torch.ones(res); w[0] = w[-1] = 0.5
        w2 = (w[:, None] * w[None, :]) * h * h
        P = 4.0 * w2[..., None] * st.sine_basis(grid, modes)        # [res,res,M]
        self.register_buffer("P", P.reshape(res * res, -1))

    def forward(self, f):                                            # [B,res,res,2]
        B = f.shape[0]
        return torch.cat([f[..., 0].reshape(B, -1) @ self.P,
                          f[..., 1].reshape(B, -1) @ self.P], 1)


def sine_coefficients(u, modes, grid):
    """[B,res,res,2] displacement -> [B,2M] sine coefficients (same quadrature
    as the branch features), x-component block first."""
    cx = st.project_onto_sine(u[..., 0:1].repeat(1, 1, 1, 2), modes, grid)[:, :len(modes)]
    cy = st.project_onto_sine(u[..., 1:2].repeat(1, 1, 1, 2), modes, grid)[:, :len(modes)]
    return torch.cat([cx, cy], 1)


# ------------------------------------------------------------ spectral models
class NormSpectral(nn.Module):
    """Spectral DeepONet with a sine trunk; the branch MLP sees standardized
    features and outputs standardized coefficients c = mean_c + std_c * z."""

    def __init__(self, modes, phys, train_f, train_u, hidden=192, depth=4, norm="feature"):
        super().__init__()
        self.modes, self.M = modes, len(modes)
        grid = st.make_grid(phys.res)
        self.register_buffer("grid", grid)
        self.register_buffer("phi", st.sine_basis(grid, modes))
        self.proj = SineProjector(modes, grid)
        feats = self.proj(train_f)
        self.fin = Standardizer(feats, scale=norm)
        self.cout = Standardizer(sine_coefficients(train_u, modes, grid), scale=norm)
        self.branch = st.MLP(2 * self.M, 2 * self.M, hidden, depth)

    def coeffs(self, f):
        z = self.branch(self.fin.encode(self.proj(f)))
        return self.cout.decode(z)

    def reconstruct(self, c):
        M = self.M
        ux = torch.einsum("nm,ijm->nij", c[:, :M], self.phi)
        uy = torch.einsum("nm,ijm->nij", c[:, M:], self.phi)
        return torch.stack([ux, uy], dim=-1)

    def forward(self, f):
        return self.reconstruct(self.coeffs(f))


class NormAnchored(NormSpectral):
    """Least-squares-anchored branch: c = W_LS feats + b + std_c * MLP(z(feats)),
    the MLP's output layer zero-initialized, so epoch 0 is the closed form."""

    def __init__(self, modes, phys, train_f, train_u, hidden=192, depth=4, ridge=1e-8, norm="feature"):
        super().__init__(modes, phys, train_f, train_u, hidden, depth, norm)
        last = [m for m in self.branch.modules() if isinstance(m, nn.Linear)][-1]
        nn.init.zeros_(last.weight); nn.init.zeros_(last.bias)
        X = self.proj(train_f).double().numpy()
        Y = sine_coefficients(train_u, modes, self.grid).double().numpy()
        Xb = np.hstack([X, np.ones((X.shape[0], 1))])
        Wb = np.linalg.solve(Xb.T @ Xb + ridge * np.eye(Xb.shape[1]), Xb.T @ Y)
        self.lin = nn.Linear(2 * self.M, 2 * self.M)
        with torch.no_grad():
            self.lin.weight.copy_(torch.tensor(Wb[:-1].T, dtype=torch.float32))
            self.lin.bias.copy_(torch.tensor(Wb[-1], dtype=torch.float32))

    def coeffs(self, f):
        feats = self.proj(f)
        return self.lin(feats) + self.cout.std * self.branch(self.fin.encode(feats))


# ------------------------------------------------------------------- the FNO
class FNO2dRef(nn.Module):
    """FNO following Li et al.'s reference fourier_2d.py: lift (fields + grid),
    pad the domain (non-periodic problems), Fourier layers with GELU between
    them but not after the last, crop, project."""

    def __init__(self, in_ch, out_ch, modes=12, width=32, n_layers=4, padding=9):
        super().__init__()
        self.padding = padding
        self.fc0 = nn.Linear(in_ch + 2, width)
        self.convs = nn.ModuleList([st.SpectralConv2d(width, width, modes, modes)
                                    for _ in range(n_layers)])
        self.ws = nn.ModuleList([nn.Conv2d(width, width, 1) for _ in range(n_layers)])
        self.fc1 = nn.Linear(width, 128)
        self.fc2 = nn.Linear(128, out_ch)

    def forward(self, x):                       # x: [B,H,W,C]
        B, H, W, _ = x.shape
        gx = torch.linspace(0, 1, H, device=x.device)
        gy = torch.linspace(0, 1, W, device=x.device)
        g = torch.stack(torch.meshgrid(gx, gy, indexing="ij"), -1).expand(B, H, W, 2)
        x = self.fc0(torch.cat([x, g], -1)).permute(0, 3, 1, 2)
        if self.padding:
            x = F.pad(x, [0, self.padding, 0, self.padding])
        n = len(self.convs)
        for i, (conv, w) in enumerate(zip(self.convs, self.ws)):
            x = conv(x) + w(x)
            if i < n - 1:
                x = F.gelu(x)
        if self.padding:
            x = x[..., :H, :W]
        x = F.gelu(self.fc1(x.permute(0, 2, 3, 1)))
        return self.fc2(x)


class NormFNO(nn.Module):
    """FNO2dRef between pointwise input and output normalizers (Li et al.)."""

    def __init__(self, train_x, train_y, **kw):
        super().__init__()
        self.xn = PointwiseNormalizer(train_x)
        self.yn = PointwiseNormalizer(train_y)
        self.net = FNO2dRef(train_x.shape[-1], train_y.shape[-1], **kw)

    def forward(self, x):
        return self.yn.decode(self.net(self.xn.encode(x)))


class _StoredLayoutConv(nn.Module):
    """st.SpectralConv2d for inference: the complex weights are kept in the order
    in which the contraction consumes them, (mode, mode, in, out).  The einsum of
    the reference implementation reorders them on every call, which makes a single
    query 2.5 times as expensive at width 32 with 12 modes and up to 10 times at
    width 64 with 19, and is hardly visible in batches."""

    def __init__(self, conv):
        super().__init__()
        self.modes1, self.modes2, self.out = conv.modes1, conv.modes2, conv.w1.shape[1]
        self.register_buffer("p1", conv.w1.detach().permute(2, 3, 0, 1).contiguous())
        self.register_buffer("p2", conv.w2.detach().permute(2, 3, 0, 1).contiguous())

    def forward(self, x):
        B, _, H, W = x.shape
        m1, m2 = self.modes1, self.modes2
        xft = torch.fft.rfft2(x).permute(2, 3, 0, 1)
        out = torch.zeros(B, self.out, H, W // 2 + 1, dtype=torch.cfloat, device=x.device)
        out[:, :, :m1, :m2] = torch.matmul(xft[:m1, :m2], self.p1).permute(2, 3, 0, 1)
        out[:, :, -m1:, :m2] = torch.matmul(xft[-m1:, :m2], self.p2).permute(2, 3, 0, 1)
        return torch.fft.irfft2(out, s=(H, W))


def for_inference(model, *x):
    """The same network with its Fourier layers in the stored layout, and the
    relative difference of the two outputs on the inputs x, which must be
    round-off.  A network without Fourier layers is returned unchanged."""
    if not any(isinstance(m, st.SpectralConv2d) for m in model.modules()):
        return model, 0.0
    fast = copy.deepcopy(model)
    for m in list(fast.modules()):
        for name, child in list(m.named_children()):
            if isinstance(child, st.SpectralConv2d):
                setattr(m, name, _StoredLayoutConv(child))
    fast.eval()
    with torch.no_grad():
        a, b = model(*x), fast(*x)
    diff = float((a - b).norm() / a.norm())
    if not diff < 1e-5:
        raise RuntimeError(f"stored-layout FNO differs from the reference by {diff:.1e}")
    return fast, diff


# -------------------------------------------------------------------- losses
def rel_l2_loss(pred, true):
    """Mean over the batch of per-sample relative L2 error (Li et al.'s LpLoss)."""
    d = (pred - true).flatten(1).norm(dim=1)
    return (d / true.flatten(1).norm(dim=1).clamp_min(1e-12)).mean()


def relative_residual(u_pred, f, phys):
    """Navier-Cauchy residual on interior nodes, scaled by the forcing so the
    weight is dimensionless: mean((Lu + f)^2) / mean(f^2)."""
    Lu = st.fd_elasticity_operator(u_pred, phys)
    fi = f[:, 1:-1, 1:-1, :]
    return torch.mean((Lu + fi) ** 2) / torch.mean(fi ** 2).clamp_min(1e-30)


# ------------------------------------------------------------------- trainer
@torch.no_grad()
def predict(model, f, dev, bs=200):
    model.eval()
    return torch.cat([model(f[i:i + bs].to(dev)).cpu() for i in range(0, f.shape[0], bs)], 0)


def val_error(model, f, u, dev):
    return float(st.relative_l2(predict(model, f, dev), u))


def train_plateau(model, step_loss, n_train, val_fn, *, lr=1e-3, weight_decay=1e-6,
                  batch=32, max_epochs=6000, eval_every=10, patience=10,
                  factor=0.5, n_reductions=6, rel_tol=1e-3, seed=0, dev="cpu",
                  log_every=0, tag=""):
    """Adam with ReduceLROnPlateau driven by validation error.

    Validation is evaluated at epoch 0 (the initial state is a selection
    candidate) and then every `eval_every` epochs.  The learning rate is halved
    after `patience` evaluations without a relative improvement of `rel_tol`;
    training stops after `n_reductions` halvings, i.e. once validation error
    has stopped decreasing at successively smaller step sizes, or at
    `max_epochs`.  Returns the model at its best validation checkpoint and a
    record of the run (history, stop reason, selected epoch)."""
    torch.manual_seed(seed); np.random.seed(seed)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad],
                           lr=lr, weight_decay=weight_decay)
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=factor, patience=patience, threshold=rel_tol,
        threshold_mode="rel")
    e0 = val_fn(model)
    best, best_ep, best_state = e0, 0, copy.deepcopy(model.state_dict())
    hist = [(0, e0, lr)]
    reductions, last_lr, stop = 0, lr, "max_epochs"
    t0 = time.time()
    for ep in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(n_train, device=dev)
        for b in range(0, n_train, batch):
            loss = step_loss(model, perm[b:b + batch])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if ep % eval_every == 0:
            e = val_fn(model)
            hist.append((ep, e, opt.param_groups[0]["lr"]))
            if e < best:
                best, best_ep, best_state = e, ep, copy.deepcopy(model.state_dict())
            sch.step(e)
            cur = opt.param_groups[0]["lr"]
            if cur < last_lr:
                reductions += 1; last_lr = cur
            if log_every and ep % log_every == 0:
                print(f"  [{tag}] ep {ep:5d} val={e:.5f} best={best:.5f}@{best_ep} "
                      f"lr={cur:.2e} ({time.time()-t0:.0f}s)", flush=True)
            if reductions >= n_reductions:
                stop = f"plateau ({n_reductions} lr halvings)"
                break
    model.load_state_dict(best_state)
    return model, dict(val_error=best, selected_epoch=best_ep, epochs_run=ep,
                       stop_reason=stop, history=hist, minutes=(time.time() - t0) / 60)


def subnormal_fraction(model):
    """Fraction of hidden-layer weights below the smallest normal float32."""
    tiny = torch.finfo(torch.float32).tiny
    ws = [m.weight.detach().flatten() for m in model.modules()
          if isinstance(m, nn.Linear)][1:-1]
    if not ws:
        return 0.0
    w = torch.cat(ws)
    return float(((w != 0) & (w.abs() < tiny)).float().mean())
