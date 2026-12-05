"""Neural networks of Bianchi, Buchner, and Tamoni (2021) in PyTorch.

A port of the Keras models in ``ProvidedReplicationCode/NNFuncBib.py``,
extended to every network row of Tables 1/R1 and 2/R2:

- Yields only (Table 1/R1): a feed-forward ReLU network on the ten forward
  rates with 1-3 hidden layers of 3, 5, or 7 nodes, plus the 5-4-3 pyramid.
- Macro + yields, "fwd rates direct" (``ExogNet``): dense layers on the macro
  variables whose last hidden layer is concatenated with the forward rates,
  then dropout, batch normalization, and a linear output layer
  (``NN3LayerExog`` in the provided code is the 32-16-8 case).
- Macro + yields, "fwd rates net" (``ExogNet`` with ``exog_archi``): the
  forward rates go through their own small network, and the two networks are
  merged at the output layer.
- Group ensembles (``GroupEnsembleNet``): one small network per McCracken-Ng
  macro group, merged with the forward rates (direct) or with a forward-rate
  network (net) at the output layer (``NN1LayerEnsemExog`` in the provided
  code is the 1-layer, direct case).
- Lagged inputs (``NN_EXTRA_SPECS``): the original Table 1's yields-only
  network with 1 layer of 7 nodes whose inputs are the forward rates at
  lags 1 to 11. The corrigendum drops this row, so it is not part of the
  default model list (``NN_SPECS``) and runs only when named, e.g.
  ``python src/forecast_oos.py --models NN1L7lag_fwd --BBT_NO_LOOKAHEAD=False``.

The forward-rate subnetwork differs between the two papers: the original
uses 1 layer of 3 nodes for the hybrids and the 1-layer ensemble, 2 layers
for the 2-layer ensemble, and 3 layers for the 3-layer ensemble; the
corrigendum uses 2 layers of 3 nodes throughout. The architecture follows the
timing setting: corrigendum (default, ``BBT_NO_LOOKAHEAD=True``) or original
(``BBT_NO_LOOKAHEAD=False``), so each run lines up with the table it is
compared to.

Training follows the provided code: inputs scaled to [-1, 1] on the training
window, the last 15% of the window used for validation, SGD with Nesterov
momentum 0.9 and Keras-style learning-rate decay ``lr / (1 + decay * step)``,
batch size 32, up to 500 epochs with early stopping (patience 20) and the
best-validation weights restored. L1+L2 penalties (Keras ``l1_l2(l)``) apply
to the hidden-layer kernels and enter the validation loss, as in Keras.

Hyperparameters (dropout and penalty) are grid-searched at "refit" months.
In other months the network is warm-started from the weights saved at the
last refit month and re-trained on the expanded window, as the provided code
does with ``load_model``. One difference: after the grid search the provided
code trains the winning configuration a second time with the same seed; here
the winning network from the grid search is kept directly, which saves one
training run per refit month.
"""

import copy
import math

import numpy as np
import torch
from sklearn.model_selection import ParameterGrid
from sklearn.preprocessing import MinMaxScaler
from torch import nn

from settings import config

NO_LOOKAHEAD = config(
    "BBT_NO_LOOKAHEAD",
    cast=lambda v: str(v).lower() in ("1", "true", "yes"),
)
# Multiplier applied to the targets before training (predictions are divided
# by it). Our returns are in percent; 0.01 trains on decimal returns. The
# provided code does not show the units the authors used, and with the fixed
# L1/L2 penalty grid the units change the effective regularization. Kept at 1
# (percent) by default; see the README for what 0.01 does to the results.
TARGET_SCALE = config("BBT_NN_TARGET_SCALE", cast=float)
VAL_FRAC = 0.15
NN_PARAM_GRID = {"dropout": [0.1, 0.3, 0.5], "l1l2": [0.01, 0.001]}


def _he_normal_(tensor, fan_in):
    """Keras ``he_normal``: truncated normal, std = sqrt(2 / fan_in)."""
    std = math.sqrt(2.0 / fan_in)
    nn.init.trunc_normal_(tensor, mean=0.0, std=std, a=-2 * std, b=2 * std)


def _dense(n_in, n_out, bias_he=True):
    layer = nn.Linear(n_in, n_out)
    _he_normal_(layer.weight, n_in)
    if bias_he:
        _he_normal_(layer.bias, n_out)
    else:
        nn.init.zeros_(layer.bias)
    return layer


class _Head(nn.Module):
    """Merge block: concat(features, forwards) -> dropout -> BN -> linear."""

    def __init__(self, n_in, n_out, dropout, bias_he):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        # Keras BatchNormalization defaults: momentum 0.99, epsilon 1e-3
        self.bn = nn.BatchNorm1d(n_in, momentum=0.01, eps=1e-3)
        self.out = _dense(n_in, n_out, bias_he=bias_he)

    def forward(self, z):
        return self.out(self.bn(self.dropout(z)))


class _Tower(nn.Module):
    """Stack of dropout -> dense -> ReLU layers."""

    def __init__(self, n_in, archi, dropout, bias_he):
        super().__init__()
        self.dense = nn.ModuleList()
        self.drop = nn.ModuleList()
        for width in archi:
            self.drop.append(nn.Dropout(dropout))
            self.dense.append(_dense(n_in, width, bias_he=bias_he))
            n_in = width
        self.n_out = n_in

    def forward(self, x):
        for drop, dense in zip(self.drop, self.dense):
            x = torch.relu(dense(drop(x)))
        return x

    def penalty_terms(self):
        return sum(d.weight.abs().sum() + d.weight.square().sum() for d in self.dense)


class ExogNet(nn.Module):
    """Dense ReLU layers on ``x_main``, merged with ``x_exog`` at the end.

    ``exog_archi=None`` feeds the forward rates straight into the merge layer
    ("fwd rates direct"); a tuple gives them their own tower ("fwd rates net").
    """

    def __init__(self, n_main, n_exog, n_out, archi, dropout, l1l2, exog_archi=None):
        super().__init__()
        self.l1l2 = l1l2
        self.main = _Tower(n_main, archi, dropout, bias_he=True)
        self.exog = (
            _Tower(n_exog, exog_archi, dropout, bias_he=True) if exog_archi else None
        )
        n_exog_out = self.exog.n_out if self.exog else n_exog
        self.head = _Head(self.main.n_out + n_exog_out, n_out, dropout, bias_he=True)

    def forward(self, x_main, x_exog=None):
        h = self.main(x_main)
        if x_exog is not None:
            e = self.exog(x_exog) if self.exog else x_exog
            h = torch.cat([h, e], dim=1)
        return self.head(h)

    def penalty(self):
        p = self.main.penalty_terms()
        if self.exog:
            p = p + self.exog.penalty_terms()
        return self.l1l2 * p


class GroupEnsembleNet(nn.Module):
    """One dense ReLU sub-network per macro group, merged with the forwards."""

    def __init__(
        self, group_sizes, n_exog, n_out, archi, dropout, l1l2, exog_archi=None
    ):
        super().__init__()
        self.l1l2 = l1l2
        self.group_sizes = list(group_sizes)
        self.branches = nn.ModuleList()
        self.branch_dense = []
        for size in self.group_sizes:
            layers = []
            n_in = size
            for width in archi:
                dense = _dense(n_in, width, bias_he=False)
                layers += [nn.Dropout(dropout), dense, nn.ReLU()]
                self.branch_dense.append(dense)
                n_in = width
            self.branches.append(nn.Sequential(*layers))
        self.exog = (
            _Tower(n_exog, exog_archi, dropout, bias_he=True) if exog_archi else None
        )
        n_exog_out = self.exog.n_out if self.exog else n_exog
        n_merge = archi[-1] * len(self.group_sizes) + n_exog_out
        self.head = _Head(n_merge, n_out, dropout, bias_he=False)

    def forward(self, x_main, x_exog):
        chunks = torch.split(x_main, self.group_sizes, dim=1)
        h = torch.cat([b(c) for b, c in zip(self.branches, chunks)], dim=1)
        e = self.exog(x_exog) if self.exog else x_exog
        return self.head(torch.cat([h, e], dim=1))

    def penalty(self):
        p = sum(
            d.weight.abs().sum() + d.weight.square().sum() for d in self.branch_dense
        )
        if self.exog:
            p = p + self.exog.penalty_terms()
        return self.l1l2 * p


def _batches(n, batch_size, rng):
    """Shuffled mini-batches; a trailing batch of one row joins the previous
    batch because batch normalization needs at least two rows."""
    perm = rng.permutation(n)
    batches = [perm[i : i + batch_size] for i in range(0, n, batch_size)]
    if len(batches) > 1 and len(batches[-1]) < 2:
        batches[-2] = np.concatenate([batches[-2], batches.pop()])
    return batches


def train_network(
    net,
    X_main,
    X_exog,
    Y,
    seed,
    lr,
    decay=0.01,
    momentum=0.9,
    epochs=500,
    patience=20,
    min_delta=1e-6,
    batch_size=32,
    val_frac=VAL_FRAC,
):
    """Train ``net`` in place; restore best-validation weights.

    Returns the minimum validation loss (MSE plus weight penalty).
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    n = len(Y)
    n_tr = int(n * (1 - val_frac))  # Keras validation_split convention
    to_t = lambda a: (
        None if a is None else torch.as_tensor(np.array(a), dtype=torch.float32)
    )
    Xm, Xe, Yt = to_t(X_main), to_t(X_exog), to_t(Y)

    def exog(idx):
        return None if Xe is None else Xe[idx]

    tr_idx = np.arange(n_tr)
    va_idx = np.arange(n_tr, n)

    opt = torch.optim.SGD(net.parameters(), lr=lr, momentum=momentum, nesterov=True)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda step: 1.0 / (1.0 + decay * step)
    )
    loss_fn = nn.MSELoss()

    best_loss, best_state, wait = np.inf, copy.deepcopy(net.state_dict()), 0
    for _ in range(epochs):
        net.train()
        for b in _batches(n_tr, batch_size, rng):
            idx = tr_idx[b]
            opt.zero_grad()
            loss = loss_fn(net(Xm[idx], exog(idx)), Yt[idx]) + net.penalty()
            loss.backward()
            opt.step()
            sched.step()

        net.eval()
        with torch.no_grad():
            val = loss_fn(net(Xm[va_idx], exog(va_idx)), Yt[va_idx]) + net.penalty()
            val = float(val)
        if val < best_loss:
            best_state = copy.deepcopy(net.state_dict())
        if val < best_loss - min_delta:
            wait = 0
        else:
            wait += 1
        best_loss = min(best_loss, val)
        if wait >= patience:
            break

    net.load_state_dict(best_state)
    net.eval()
    return best_loss


class NNSpec:
    """Configuration for one network row of Table 1/R1 or 2/R2.

    ``kind`` is ``"fwd"`` (yields only), ``"exog"`` (hybrid), or
    ``"ensemble"`` (group ensemble). ``exog_archi`` is the forward-rate
    subnetwork for "fwd rates net" models (``None`` for "fwd rates direct"),
    given as ``(original, corrigendum)`` architectures.
    """

    def __init__(
        self,
        name,
        kind,
        archi,
        lr,
        exog_archi=None,
        importance=False,
        label=None,
        lags=None,
    ):
        self.name = name
        self.kind = kind
        self.archi = tuple(archi)
        self.lr = lr
        self.exog_archi_pair = exog_archi
        self.importance = importance
        self.label = label or name
        # Forward-rate lags used as inputs (yields-only networks); None uses
        # the forward rates at the origin only
        self.lags = tuple(lags) if lags else None

    @property
    def uses_macro(self):
        return self.kind != "fwd"

    def exog_archi(self, no_lookahead=NO_LOOKAHEAD):
        if self.exog_archi_pair is None:
            return None
        original, corrigendum = self.exog_archi_pair
        return tuple(corrigendum if no_lookahead else original)

    def build(self, n_macro, n_fwd, n_out, group_sizes, dropout, l1l2):
        exog_archi = self.exog_archi()
        if self.kind == "exog":
            return ExogNet(n_macro, n_fwd, n_out, self.archi, dropout, l1l2, exog_archi)
        if self.kind == "ensemble":
            return GroupEnsembleNet(
                group_sizes, n_fwd, n_out, self.archi, dropout, l1l2, exog_archi
            )
        if self.kind == "fwd":
            n_in = n_fwd * len(self.lags) if self.lags else n_fwd
            return ExogNet(n_in, 0, n_out, self.archi, dropout, l1l2)
        raise ValueError(self.kind)


_CORR_NET = (3, 3)  # corrigendum: "fwd rates net (2 layer: 3, 3 nodes)"


def _make_specs():
    specs = []
    # Table 1 / R1: yields only
    for archi in [
        (3,),
        (5,),
        (7,),
        (3, 3),
        (5, 5),
        (7, 7),
        (3, 3, 3),
        (5, 5, 5),
        (7, 7, 7),
        (5, 4, 3),
    ]:
        tag = "".join(map(str, archi)) if len(set(archi)) > 1 else str(archi[0])
        specs.append(NNSpec(f"NN{len(archi)}L{tag}_fwd", "fwd", archi, lr=0.01))
    # Table 2 / R2: hybrids, fwd rates direct and fwd rates net
    for archi in [(32,), (32, 16), (32, 16, 8)]:
        n = len(archi)
        specs.append(NNSpec(f"NN{n}L_macro_direct", "exog", archi, lr=0.01))
        specs.append(
            NNSpec(
                f"NN{n}L_macro_net",
                "exog",
                archi,
                lr=0.01,
                exog_archi=((3,), _CORR_NET),
            )
        )
    # Group ensembles
    specs += [
        NNSpec("Ensem1L_direct", "ensemble", (1,), lr=0.015),
        NNSpec("Ensem2L_direct", "ensemble", (2, 1), lr=0.015),
        NNSpec(
            "Ensem1L_net",
            "ensemble",
            (1,),
            lr=0.015,
            exog_archi=((3,), _CORR_NET),
            importance=True,
        ),
        NNSpec(
            "Ensem2L_net", "ensemble", (2, 1), lr=0.015, exog_archi=((3, 3), _CORR_NET)
        ),
        NNSpec(
            "Ensem3L_net",
            "ensemble",
            (3, 2, 1),
            lr=0.015,
            exog_archi=((3, 3, 3), _CORR_NET),
        ),
    ]
    return {s.name: s for s in specs}


NN_SPECS = _make_specs()
NN_FWD_MODELS = [n for n, s in NN_SPECS.items() if not s.uses_macro]
NN_MACRO_MODELS = [n for n, s in NN_SPECS.items() if s.uses_macro]

# Networks outside the default model list: not trained by ``doit``, not in the
# forecast combinations, and run only when named on the command line.
# NN1L7lag_fwd is the original Table 1's lagged-input network (1 layer, 7
# nodes, forward rates at lags 1 to 11, as recorded in issues #2 and #7). The
# corrigendum drops it.
NN_EXTRA_SPECS = {
    s.name: s
    for s in [NNSpec("NN1L7lag_fwd", "fwd", (7,), lr=0.01, lags=range(1, 12))]
}
ALL_NN_SPECS = {**NN_SPECS, **NN_EXTRA_SPECS}


def lagged_inputs(X, lags):
    """Stack ``X`` at each lag: row ``t`` holds ``X[t - lag]`` for every lag.

    Rows without enough history are NaN.

    >>> X = np.arange(4.0).reshape(-1, 1)
    >>> lagged_inputs(X, [1, 2])
    array([[nan, nan],
           [ 0., nan],
           [ 1.,  0.],
           [ 2.,  1.]])
    """
    X = np.asarray(X, dtype=float)
    out = np.full((X.shape[0], X.shape[1] * len(lags)), np.nan)
    for k, lag in enumerate(lags):
        cols = slice(k * X.shape[1], (k + 1) * X.shape[1])
        if lag == 0:
            out[:, cols] = X
        else:
            out[lag:, cols] = X[:-lag]
    return out


def _scale(train, test):
    scaler = MinMaxScaler(feature_range=(-1, 1)).fit(train)
    return scaler.transform(train), scaler.transform(test.reshape(1, -1))


def run_seed_path(
    spec_name,
    seed,
    Xm,
    Xf,
    Y,
    origins,
    train_ends,
    refit_flags,
    group_order=None,
    group_sizes=None,
    param_grid=NN_PARAM_GRID,
):
    """Recursive forecasts from one network seed (one of the ``nMC`` members).

    Parameters
    ----------
    origins : forecast-origin row indices.
    train_ends : exclusive end of the training window for each origin.
    refit_flags : whether to grid-search hyperparameters at each origin.
    group_order : column permutation putting macro series in group order
        (ensemble network only).

    Returns
    -------
    preds : array (len(origins), M) of forecasts.
    val_losses : array (len(origins),) of best validation losses.
    grads : array (len(origins), K, M) of absolute input gradients at the
        in-sample mean of the scaled macro inputs (Figure 5), in the original
        column order of ``Xm``; ``None`` unless the spec has
        ``importance=True``.
    """
    torch.set_num_threads(1)
    spec = ALL_NN_SPECS[spec_name]
    if group_order is not None and spec.kind == "ensemble":
        Xm = Xm[:, group_order]
    # Lagged-input networks: replace the forward rates with their lags and
    # start every training window at the first row with full history
    first = 0
    if spec.lags:
        Xf = lagged_inputs(Xf, spec.lags)
        first = max(spec.lags)
    M = Y.shape[1]
    preds = np.full((len(origins), M), np.nan)
    val_losses = np.full(len(origins), np.nan)
    grads = np.full((len(origins), Xm.shape[1], M), np.nan) if spec.importance else None
    base_state, base_params = None, None

    for j, (i, end, refit) in enumerate(zip(origins, train_ends, refit_flags)):
        xf_tr, xf_te = _scale(Xf[first:end], Xf[i])
        if spec.uses_macro:
            xm_tr, xm_te = _scale(Xm[first:end], Xm[i])
            main_tr, main_te, ex_tr, ex_te = xm_tr, xm_te, xf_tr, xf_te
        else:
            main_tr, main_te, ex_tr, ex_te = xf_tr, xf_te, None, None
        y_tr = Y[first:end] * TARGET_SCALE

        def build(params):
            return spec.build(
                Xm.shape[1] if spec.uses_macro else 0,
                Xf.shape[1] // len(spec.lags) if spec.lags else Xf.shape[1],
                M,
                group_sizes,
                params["dropout"],
                params["l1l2"],
            )

        if refit or base_state is None:
            best = (np.inf, None, None)
            for params in ParameterGrid(param_grid):
                torch.manual_seed(seed)
                net = build(params)
                loss = train_network(net, main_tr, ex_tr, y_tr, seed, spec.lr)
                if loss < best[0]:
                    best = (loss, net, params)
            loss, net, base_params = best
            base_state = copy.deepcopy(net.state_dict())
        else:
            net = build(base_params)
            net.load_state_dict(base_state)
            loss = train_network(net, main_tr, ex_tr, y_tr, seed, spec.lr)

        with torch.no_grad():
            x_main = torch.as_tensor(main_te, dtype=torch.float32)
            x_ex = (
                None if ex_te is None else torch.as_tensor(ex_te, dtype=torch.float32)
            )
            preds[j] = net(x_main, x_ex).numpy()[0] / TARGET_SCALE
        val_losses[j] = loss
        if grads is not None:
            grads[j] = input_gradients(net, main_tr, ex_tr)

    if grads is not None and group_order is not None and spec.kind == "ensemble":
        unpermuted = np.empty_like(grads)
        unpermuted[:, group_order, :] = grads
        grads = unpermuted
    return preds, val_losses, grads


def input_gradients(net, X_main, X_exog):
    """|d output_m / d x_i| at the in-sample mean of the inputs (eq. 7).

    Returns an array (K, M): one row per macro input, one column per maturity.
    """
    x = torch.as_tensor(X_main.mean(axis=0, keepdims=True), dtype=torch.float32)
    x.requires_grad_(True)
    e = None
    if X_exog is not None:
        e = torch.as_tensor(X_exog.mean(axis=0, keepdims=True), dtype=torch.float32)
    net.eval()
    out = net(x, e)[0]
    rows = []
    for m in range(out.shape[0]):
        (g,) = torch.autograd.grad(out[m], x, retain_graph=True)
        rows.append(g[0].abs().numpy())
    return np.stack(rows, axis=1)


def aggregate_members(preds, val_losses, n_avg):
    """Average the ``n_avg`` members with the lowest validation loss.

    Parameters
    ----------
    preds : array (n_members, n_origins, M)
    val_losses : array (n_members, n_origins)

    >>> p = np.array([[[1.0]], [[2.0]], [[9.0]]])
    >>> v = np.array([[0.1], [0.2], [0.9]])
    >>> aggregate_members(p, v, 2)
    array([[1.5]])
    """
    order = np.argsort(val_losses, axis=0)[:n_avg]  # (n_avg, n_origins)
    picked = np.take_along_axis(preds, order[:, :, None], axis=0)
    return picked.mean(axis=0)


def selected_members(val_losses, n_avg):
    """Indices (n_avg, n_origins) of the members ``aggregate_members`` keeps."""
    return np.argsort(val_losses, axis=0)[:n_avg]
