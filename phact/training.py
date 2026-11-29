"""Training: Adam, batches of 32 in chronological order (no shuffling), masked MSE loss in p.u. and the weights
of the epoch with the lowest validation loss (the last 20% of the data of each case).

schedule='constant': fixed learning rate. schedule='onecycle': OneCycle with a peak of 10x the base rate and, if
`patience` is given, early stopping when the validation loss goes `patience` epochs without improving (counted
after the warm-up).
"""
from __future__ import annotations

import math

import numpy as np
import torch

from .samples import Samples


def _tensors(a: Samples, device):
    return [torch.as_tensor(v, device=device) for v in (a.X, a.Y, a.S, a.M)]


def fit(model, tr: Samples, va: Samples, epochs: int, lr: float, batch_size: int = 32, schedule: str = "constant",
        patience: int | None = None, device=None) -> dict:
    device = device or next(model.parameters()).device
    X, Y, S, M = _tensors(tr, device)
    Xv, Yv, Sv, Mv = _tensors(va, device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=lr)
    nb = math.ceil(len(tr) / batch_size)
    sched = None
    if schedule == "onecycle":
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr * 10, total_steps=epochs * nb, pct_start=0.3)
    best, best_ep, best_state = float("inf"), 0, None
    curve_tr, curve_va = [], []
    # hours with a target in each batch, read once (no GPU synchronization at every batch; same result)
    counts = M.reshape(len(tr), -1).sum(1)
    counts = torch.stack([counts[b * batch_size:(b + 1) * batch_size].sum() for b in range(nb)]).cpu().numpy() if nb else []
    for ep in range(epochs):
        model.train()
        sum_t = torch.zeros((), device=device)
        weight = 0.0
        for b in range(nb):
            sl = slice(b * batch_size, (b + 1) * batch_size)
            out = model(X[sl])          # before the check, as in the original loop (dropout consumes the RNG)
            if counts[b] <= 0:
                continue
            err = (S[sl] * out - Y[sl]) ** 2 * M[sl]
            loss = err.sum() / M[sl].sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            if sched is not None:
                sched.step()
            sum_t += err.sum().detach()
            weight += float(counts[b])
        total = float(sum_t)
        model.eval()
        with torch.no_grad():
            ev = float((((Sv * model(Xv) - Yv) ** 2) * Mv).sum() / Mv.sum().clamp(min=1))
        curve_tr.append(total / max(weight, 1.0))
        curve_va.append(ev)
        if ev < best:
            best, best_ep = ev, ep
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        elif patience and schedule == "onecycle" and ep >= 0.3 * epochs and ep - best_ep >= patience:
            break
        elif patience and schedule != "onecycle" and ep - best_ep >= patience:
            break
    model.load_state_dict(best_state)
    return {"best_epoch": best_ep, "train": curve_tr, "validation": curve_va, "epochs_run": len(curve_tr)}


def predict(model, samples: Samples, clear_sky_norm: bool, cap: float = 1.0, device=None) -> np.ndarray:
    """Forecast in p.u. [n, 24]. With clear-sky normalization: E·A·clip(κ̂', 0, 1.6), capped at the plant limit."""
    device = device or next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        out = model(torch.as_tensor(samples.X, device=device)).cpu().numpy()
    if clear_sky_norm:
        return np.minimum(samples.S * np.clip(out, 0.0, 1.6), cap)
    return samples.S * out
