"""Neural networks of Bianchi, Büchner & Tamoni (2021), trained as a batched seed ensemble.

Faithful to the authors' NNFuncBib.py / ModelComparison_Rolling.py and Internet Appendix E.4/F:

* ``n_members`` = 100 networks with different (fixed) seeds per forecast origin; the forecast
  is the average of the ``n_avg`` = 10 networks with the lowest validation loss.
* Hyperparameter grid Dropout {0.1, 0.3, 0.5} x L1L2 {0.01, 0.001}, searched *per seed*
  (``NNGridSearchWrapper`` is called inside each of the 100 parallel jobs) at the first origin
  and every 48 origins. Between searches each network is re-trained every month starting from
  the weights saved at the last search (the authors reload ``BestModel_<no>.hdf5``).
* Inputs scaled to [-1, 1] (MinMaxScaler fitted on in-sample rows); ReLU; He-normal init;
  dropout before every hidden layer; L1+L2 penalty (Keras ``l1_l2(l)``: l*|w| + l*w^2) on hidden
  kernels; the forward-rate block joins at the last hidden layer -> dropout -> BatchNorm
  (momentum 0.99, eps 1e-3) -> linear multi-output layer (one output per maturity).
* SGD with Nesterov momentum 0.9 and Keras time decay lr_t = lr / (1 + 0.01 * iterations);
  batch 32; at most 500 epochs; early stopping on validation loss (patience 20, min_delta 1e-6)
  restoring the best weights; validation = last 15% of in-sample rows (Keras
  ``validation_split``), taken before shuffling.

Implementation detail: the 100 members live in one model whose weights carry a leading
"member" dimension; every member has its own initialisation, dropout masks, dropout rate,
penalty, BatchNorm statistics and early-stopping state. Because the total loss is the sum of
member losses, gradients never mix across members, so this is equivalent to training them
separately -- but 100x fewer Python round-trips. One shared mini-batch order is used for all
members (the only departure from fully independent training).
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from itertools import product

import numpy as np
import torch
from torch import nn

from brp.models.base import Model
from brp.splits import train_val_split

torch.set_num_threads(1)


# --------------------------------------------------------------------------------------
# Batched building blocks
# --------------------------------------------------------------------------------------
def _he_trunc_(t: torch.Tensor, fan_in: float) -> None:
    std = math.sqrt(2.0 / fan_in)
    nn.init.trunc_normal_(t, std=std, a=-2 * std, b=2 * std)


class BLinear(nn.Module):
    """Linear layer with a leading member dimension: x [S,B,i] -> [S,B,o]."""

    def __init__(self, S: int, i: int, o: int, bias_he: bool = False):
        super().__init__()
        self.W = nn.Parameter(torch.empty(S, i, o))
        self.b = nn.Parameter(torch.zeros(S, 1, o))
        _he_trunc_(self.W, i)
        if bias_he:  # Keras he_normal on a 1-D bias: fan_in = sqrt(o)
            _he_trunc_(self.b, math.sqrt(o))

    def forward(self, x):
        return torch.baddbmm(self.b, x, self.W)


class BBatchNorm(nn.Module):
    """BatchNorm over the batch axis, separately for every member (Keras defaults)."""

    def __init__(self, S: int, d: int, momentum: float = 0.99, eps: float = 1e-3):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(S, 1, d))
        self.beta = nn.Parameter(torch.zeros(S, 1, d))
        self.register_buffer("rm", torch.zeros(S, 1, d))
        self.register_buffer("rv", torch.ones(S, 1, d))
        self.m, self.eps = momentum, eps

    def forward(self, x):
        if self.training:
            mu = x.mean(1, keepdim=True)
            var = x.var(1, unbiased=False, keepdim=True)
            with torch.no_grad():
                self.rm.mul_(self.m).add_((1 - self.m) * mu)
                self.rv.mul_(self.m).add_((1 - self.m) * var)
        else:
            mu, var = self.rm, self.rv
        return self.gamma * (x - mu) / torch.sqrt(var + self.eps) + self.beta


def _dropout(x, rate: torch.Tensor, training: bool):
    """Inverted dropout with a per-member rate tensor of shape [S,1,1]."""
    if not training:
        return x
    keep = 1.0 - rate
    mask = (torch.rand_like(x) < keep).to(x.dtype)
    return x * mask / keep


# --------------------------------------------------------------------------------------
# Architectures
# --------------------------------------------------------------------------------------
@dataclass
class ArchSpec:
    """Network specification.

    kind:
      "mlp"    - yields-only MLP on the forward rates (Table 1).
      "direct" - MLP on macro; raw forward rates concatenated at the last hidden layer
                 ("fwd rates direct", NN3LayerExog in the authors' code).
      "fwdnet" - MLP on macro + separate forward-rate net, merged at the output ("fwd rates net").
      "group"  - one small MLP per macro group (+ forward rates direct or via fwd net),
                 merged at the output ("group ensemble", NN1LayerEnsemExog).
    """

    kind: str
    hidden: tuple[int, ...]
    fwd_net: tuple[int, ...] | None = None  # e.g. (3,) for the "fwd rates net" variants
    fwd_dropout: float = 0.0  # IA Table F.1: dropout 0 in the fwd-rate net
    fwd_l1l2: float = 1e-4  # IA Table F.1: L1/L2 1e-4 in the fwd-rate net
    bias_he: bool = False  # authors use he_normal biases in NNExogGeneric only
    lr: float = 0.01  # 0.01 (NN3LayerExog) / 0.015 (NN1LayerEnsemExog)


class EnsembleNet(nn.Module):
    def __init__(self, spec: ArchSpec, S: int, d_fwd: int, d_macro: int, n_out: int,
                 groups: np.ndarray | None):
        super().__init__()
        self.spec, self.S = spec, S
        bh = spec.bias_he
        self.hidden = nn.ModuleList()  # macro (or fwd for "mlp") trunk, or per-group trunks
        if spec.kind == "mlp":
            dims = (d_fwd,) + spec.hidden
            self.hidden.append(nn.ModuleList(BLinear(S, a, b, bh) for a, b in zip(dims, dims[1:])))
            merge = spec.hidden[-1]
        elif spec.kind in ("direct", "fwdnet"):
            dims = (d_macro,) + spec.hidden
            self.hidden.append(nn.ModuleList(BLinear(S, a, b, bh) for a, b in zip(dims, dims[1:])))
            merge = spec.hidden[-1]
        elif spec.kind == "group":
            self.group_idx = [torch.as_tensor(np.where(groups == g)[0]) for g in np.unique(groups)]
            for idx in self.group_idx:
                dims = (len(idx),) + spec.hidden
                self.hidden.append(
                    nn.ModuleList(BLinear(S, a, b, bh) for a, b in zip(dims, dims[1:])))
            merge = spec.hidden[-1] * len(self.group_idx)
        else:
            raise ValueError(spec.kind)

        self.fwd = None
        if spec.kind != "mlp":
            if spec.fwd_net:
                dims = (d_fwd,) + spec.fwd_net
                self.fwd = nn.ModuleList(BLinear(S, a, b, bh) for a, b in zip(dims, dims[1:]))
                merge += spec.fwd_net[-1]
            else:
                merge += d_fwd
        self.bn = BBatchNorm(S, merge)
        self.out = BLinear(S, merge, n_out, bh)
        # per-member hyperparameters (set via set_hparams)
        self.register_buffer("drop", torch.full((S, 1, 1), 0.1))
        self.register_buffer("l1l2", torch.full((S,), 1e-3))

    def set_hparams(self, drop: np.ndarray, l1l2: np.ndarray) -> None:
        self.drop.copy_(torch.as_tensor(drop, dtype=torch.float32).view(-1, 1, 1))
        self.l1l2.copy_(torch.as_tensor(l1l2, dtype=torch.float32))

    @staticmethod
    def _trunk(layers, x, drop, training):
        for lin in layers:
            x = torch.relu(lin(_dropout(x, drop, training)))
        return x

    def forward(self, xf, xm):
        tr = self.training
        if self.spec.kind == "mlp":
            h = self._trunk(self.hidden[0], xf, self.drop, tr)
        elif self.spec.kind == "group":
            h = torch.cat([self._trunk(layers, xm[:, :, idx], self.drop, tr)
                           for layers, idx in zip(self.hidden, self.group_idx)], dim=2)
        else:
            h = self._trunk(self.hidden[0], xm, self.drop, tr)
        if self.spec.kind != "mlp":
            if self.fwd is not None:
                fd = torch.full_like(self.drop, self.spec.fwd_dropout)
                hf = self._trunk(self.fwd, xf, fd, tr)
            else:
                hf = xf
            h = torch.cat([h, hf], dim=2)
        h = _dropout(h, self.drop, tr)
        return self.out(self.bn(h))

    def penalty(self) -> torch.Tensor:
        """Per-member L1+L2 penalty on hidden kernels, shape [S]."""
        pen = torch.zeros(self.S)
        for layers in self.hidden:
            for lin in layers:
                w = lin.W
                pen = pen + self.l1l2 * (w.abs().sum((1, 2)) + (w * w).sum((1, 2)))
        if self.fwd is not None:
            for lin in self.fwd:
                w = lin.W
                pen = pen + self.spec.fwd_l1l2 * (w.abs().sum((1, 2)) + (w * w).sum((1, 2)))
        return pen


# --------------------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------------------
def _minmax(train: np.ndarray, *others: np.ndarray):
    lo, hi = train.min(0), train.max(0)
    rng = np.where(hi - lo > 0, hi - lo, 1.0)
    f = lambda a: 2.0 * (a - lo) / rng - 1.0  # noqa: E731
    return (f(train),) + tuple(f(o) for o in others)


def train_ensemble(model: EnsembleNet, xf, xm, y, tr, va, *, lr: float, epochs: int = 500,
                   batch: int = 32, patience: int = 20, min_delta: float = 1e-6,
                   decay: float = 0.01, seed: int = 0) -> np.ndarray:
    """Train all members in place; restores each member's best-validation weights.

    Returns the per-member best validation loss (MSE + penalty, as Keras' val_loss).
    """
    S = model.S
    T = lambda a: torch.as_tensor(a, dtype=torch.float32)  # noqa: E731
    xf_t, xm_t, y_t = T(xf), T(xm), T(y)
    rep = lambda a: a.unsqueeze(0).expand(S, *a.shape)  # noqa: E731
    xf_va, xm_va, y_va = rep(xf_t[va]), rep(xm_t[va]), rep(y_t[va])
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, nesterov=True, foreach=True)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda it: 1.0 / (1.0 + decay * it))

    best = torch.full((S,), float("inf"))
    wait = torch.zeros(S, dtype=torch.long)
    best_state = copy.deepcopy(model.state_dict())
    for _ in range(epochs):
        model.train()
        perm = tr[torch.randperm(len(tr), generator=gen).numpy()]
        for k in range(0, len(perm), batch):
            idx = perm[k : k + batch]
            pred = model(rep(xf_t[idx]), rep(xm_t[idx]))
            mse = ((pred - rep(y_t[idx])) ** 2).mean((1, 2))
            loss = (mse + model.penalty()).sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        model.eval()
        with torch.no_grad():
            vl = ((model(xf_va, xm_va) - y_va) ** 2).mean((1, 2)) + model.penalty()
        improved_ckpt = vl < best  # ModelCheckpoint(save_best_only) compares strictly
        improved_es = vl < best - min_delta  # EarlyStopping uses min_delta
        if improved_ckpt.any():
            sd = model.state_dict()
            for key, val in sd.items():
                if val.dim() > 0 and val.shape[0] == S:
                    best_state[key][improved_ckpt] = val[improved_ckpt].clone()
            best = torch.where(improved_ckpt, vl, best)
        wait = torch.where(improved_es, torch.zeros_like(wait), wait + 1)
        if bool((wait >= patience).all()):
            break
    model.load_state_dict(best_state)
    return best.numpy()


@dataclass
class NNConfig:
    spec: ArchSpec
    n_members: int = 100
    n_avg: int = 10
    dropout_grid: tuple[float, ...] = (0.1, 0.3, 0.5)
    l1l2_grid: tuple[float, ...] = (0.01, 0.001)
    epochs: int = 500
    seed: int = 0
    groups: np.ndarray | None = field(default=None, repr=False)
    # target units seen by the network (100 = percent). The L1/L2 penalty is not scale-free,
    # so the units of Y change the effective regularisation strength.
    y_scale: float = 100.0  # authors fit returns in percent (reproduces Table 1; see README)


class NeuralNet(Model):
    """Recursive-forecast wrapper reproducing the authors' search / warm-start schedule."""

    def __init__(self, cfg: NNConfig):
        self.cfg = cfg
        self.inputs = ("fwd", "macro") if cfg.spec.kind != "mlp" else ("fwd",)
        self.base_state = None  # weights saved at the last hyperparameter search
        self.hp = None  # per-member (dropout, l1l2)
        self.calls = 0

    def _new_model(self, d_fwd, d_macro, n_out):
        torch.manual_seed(self.cfg.seed)  # same initial weights for every grid point
        return EnsembleNet(self.cfg.spec, self.cfg.n_members, d_fwd, d_macro, n_out,
                           self.cfg.groups)

    def fit(self, X, Y, *, search, gap):
        cfg = self.cfg
        xf_raw = X["fwd"]
        xm_raw = X.get("macro", np.zeros((len(xf_raw), 1)))
        n = len(xf_raw)
        Y = Y * cfg.y_scale
        # scaler fitted on all in-sample rows (training + validation), as in the authors' code
        self.sc = (xf_raw.min(0), xf_raw.max(0), xm_raw.min(0), xm_raw.max(0))
        xf, = _minmax(xf_raw)
        xm, = _minmax(xm_raw)
        tr, va = train_val_split(n, gap=gap, rounding="keras")
        d_fwd, d_macro, M = xf.shape[1], xm.shape[1], Y.shape[1]
        self.calls += 1
        tseed = cfg.seed * 100_003 + self.calls  # mini-batch order / dropout masks

        if search or self.base_state is None:
            grid = list(product(cfg.dropout_grid, cfg.l1l2_grid))
            losses, states = [], []
            for g, (dr, ll) in enumerate(grid):
                net = self._new_model(d_fwd, d_macro, M)
                net.set_hparams(np.full(cfg.n_members, dr), np.full(cfg.n_members, ll))
                torch.manual_seed(tseed + 7919 * g)
                vl = train_ensemble(net, xf, xm, Y, tr, va, lr=cfg.spec.lr, epochs=cfg.epochs,
                                    seed=tseed + 7919 * g)
                losses.append(vl)
                states.append(net.state_dict())
            losses = np.vstack(losses)  # [G, S]
            pick = losses.argmin(0)  # best grid point per member (per-seed search)
            net = self._new_model(d_fwd, d_macro, M)
            merged = copy.deepcopy(states[0])
            for key in merged:
                if merged[key].dim() > 0 and merged[key].shape[0] == cfg.n_members:
                    for g in range(len(grid)):
                        sel = torch.as_tensor(pick == g)
                        merged[key][sel] = states[g][key][sel]
            net.load_state_dict(merged)
            self.hp = (np.array([grid[g][0] for g in pick]), np.array([grid[g][1] for g in pick]))
            net.set_hparams(*self.hp)
            self.base_state = copy.deepcopy(net.state_dict())
            self.val_loss = losses[pick, np.arange(cfg.n_members)]
        else:
            net = self._new_model(d_fwd, d_macro, M)
            net.load_state_dict(self.base_state)  # warm start from last search
            torch.manual_seed(tseed)
            self.val_loss = train_ensemble(net, xf, xm, Y, tr, va, lr=cfg.spec.lr,
                                           epochs=cfg.epochs, seed=tseed)
        self.net = net

    def _scale(self, X):
        lo_f, hi_f, lo_m, hi_m = self.sc
        f = lambda a, lo, hi: 2.0 * (a - lo) / np.where(hi - lo > 0, hi - lo, 1.0) - 1.0  # noqa
        xf = f(X["fwd"], lo_f, hi_f)
        xm = f(X["macro"], lo_m, hi_m) if "macro" in X else np.zeros((len(xf), 1))
        return xf, xm

    def member_predictions(self, X) -> np.ndarray:
        xf, xm = self._scale(X)
        S = self.cfg.n_members
        T = lambda a: torch.as_tensor(a, dtype=torch.float32).unsqueeze(0).expand(S, *a.shape)  # noqa
        self.net.eval()
        with torch.no_grad():
            return self.net(T(xf), T(xm)).numpy()  # [S, n, M]

    def predict(self, X):
        preds = self.member_predictions(X)
        top = np.argsort(self.val_loss)[: self.cfg.n_avg]
        return preds[top].mean(0) / self.cfg.y_scale

    def importance(self, X_train) -> dict[str, np.ndarray]:
        """|d output / d input| at the in-sample mean of the (scaled) inputs (paper Eq. 7).

        Averaged over the n_avg selected members; returns {"fwd": (d_fwd, M), "macro": ...}.
        """
        xf, xm = self._scale({k: v.mean(0, keepdims=True) for k, v in X_train.items()})
        S = self.cfg.n_members
        top = torch.as_tensor(np.argsort(self.val_loss)[: self.cfg.n_avg])
        tf = torch.as_tensor(xf, dtype=torch.float32).unsqueeze(0).expand(S, 1, -1).clone()
        tm = torch.as_tensor(xm, dtype=torch.float32).unsqueeze(0).expand(S, 1, -1).clone()
        tf.requires_grad_(True)
        tm.requires_grad_(True)
        self.net.eval()
        out = self.net(tf, tm)  # [S, 1, M]
        grads_f, grads_m = [], []
        for m in range(out.shape[2]):
            gf, gm = torch.autograd.grad(out[:, 0, m].sum(), (tf, tm), retain_graph=True,
                                         allow_unused=True)  # yields-only nets ignore tm
            gf = torch.zeros_like(tf) if gf is None else gf
            gm = torch.zeros_like(tm) if gm is None else gm
            grads_f.append(gf[top, 0].abs().mean(0).numpy())
            grads_m.append(gm[top, 0].abs().mean(0).numpy())
        res = {"fwd": np.stack(grads_f, 1)}
        if "macro" in X_train:
            res["macro"] = np.stack(grads_m, 1)
        return res
