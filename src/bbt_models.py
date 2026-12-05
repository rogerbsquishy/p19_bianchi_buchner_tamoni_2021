"""Linear and tree forecasting models for the recursive out-of-sample exercise.

Each model forecasts the vector of excess returns (one entry per maturity) for
a single forecast origin, given a training window. Inputs follow the
nomenclature of the provided replication code:

- ``Xm``: macro predictors (FRED-MD), T x K.
- ``Xf``: forward rates, T x 10 (``Xexog`` in the provided code).
- ``Y``: excess returns, T x M.

Every model corresponds to one row of Table 1 / R1 (forward rates only) or
Table 2 / R2 (macro variables plus forward rates). ``MODEL_ROWS`` in
``paper_tables.py`` maps model names to the paper's row labels.

Predictor sets (the ``inputs`` argument):

- ``"fwd"``: the ten forward rates.
- ``"macro_fwd"``: macro panel plus the ten forward rates ("using fwd rates
  directly" in Table 2).
- ``"macro_cp"``: macro panel plus the Cochrane-Piazzesi factor ("using CP
  factor" in Table 2). The CP factor is the fitted value from regressing the
  average excess return across maturities on the forward rates, estimated on
  the training window only.

Hyperparameters are chosen on a validation block made of the last 15% of the
training window, as in ``ElasticNet_Exog_Plain`` and the Keras
``validation_split=0.15`` in ``NNFuncBib.py``.

Models expose

- ``tune(Xm, Xf, Y) -> params`` (tree ensembles only; re-tuned every
  ``HyperFreq`` months like the neural networks and held fixed in between),
- ``fit_predict(Xm_train, Xf_train, Y_train, xm_test, xf_test, params)``
  returning an array of shape (M,).

The neural networks live in ``bbt_nn.py``.
"""

import warnings

import numpy as np
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNetCV, LassoCV, LinearRegression, RidgeCV
from sklearn.model_selection import ParameterGrid, PredefinedSplit
from sklearn.preprocessing import StandardScaler

VAL_FRAC = 0.15
INPUT_SETS = ("fwd", "macro_fwd", "macro_cp")


def n_train_rows(n, val_frac=VAL_FRAC):
    """Number of estimation rows when the last ``val_frac`` is held out.

    Matches ``ElasticNet_Exog_Plain`` in the provided code.

    >>> n_train_rows(100)
    85
    """
    return int(np.round(n * (1 - val_frac)))


def predefined_split(n, val_frac=VAL_FRAC):
    """Single train/validation split with the validation block at the end."""
    n_tr = n_train_rows(n, val_frac)
    test_fold = np.concatenate([np.full(n_tr, -1), np.full(n - n_tr, 0)])
    return PredefinedSplit(test_fold.tolist())


def _as_2d(x):
    return np.asarray(x, dtype=float).reshape(1, -1)


def cp_factor(Xf_train, Y_train, Xf_apply):
    """Cochrane-Piazzesi factor estimated on the training window.

    Regresses the cross-maturity average excess return on a constant and the
    forward rates, then returns the fitted values for each array in
    ``Xf_apply``.

    >>> rng = np.random.default_rng(0)
    >>> Xf = rng.normal(size=(50, 3))
    >>> Y = np.c_[Xf @ [1.0, 0, 0], Xf @ [1.0, 0, 0]]
    >>> [round(float(v), 6) for v in cp_factor(Xf, Y, [Xf[:2]])[0]] == \
        [round(float(v), 6) for v in Xf[:2, 0]]
    True
    """
    ols = LinearRegression().fit(Xf_train, Y_train.mean(axis=1))
    return [ols.predict(x) for x in Xf_apply]


def build_inputs(inputs, Xm, Xf, Y, xm, xf):
    """Raw (unscaled) training and test design matrices for a predictor set."""
    xf = _as_2d(xf)
    if inputs == "fwd":
        return Xf, xf
    xm = _as_2d(xm)
    if inputs == "macro_fwd":
        return np.c_[Xm, Xf], np.c_[xm, xf]
    if inputs == "macro_cp":
        cp_tr, cp_te = cp_factor(Xf, Y, [Xf, xf])
        return np.c_[Xm, cp_tr], np.c_[xm, cp_te]
    raise ValueError(f"inputs must be one of {INPUT_SETS}")


def _suffix(inputs):
    return {"fwd": "fwd", "macro_fwd": "macro_fwd", "macro_cp": "macro_cp"}[inputs]


def _val_mse(y_true, y_pred):
    return float(np.mean(np.square(y_true - y_pred)))


class HistoricalMean:
    """Benchmark (expectations hypothesis): the training-window mean return."""

    name = "HistoricalMean"
    retune_every = None

    def fit_predict(self, Xm, Xf, Y, xm, xf, params=None):
        return Y.mean(axis=0)


# ---------------------------------------------------------------------------
# Penalized linear regressions (Panel B)
# ---------------------------------------------------------------------------


class _ScaledLinearCV:
    """Standardize predictors, then fit one CV'd linear model per maturity."""

    retune_every = None

    def __init__(self, inputs):
        self.inputs = inputs
        self.name = f"{self.base_name}_{_suffix(inputs)}"

    def _make_model(self, cv):
        raise NotImplementedError

    def fit_predict(self, Xm, Xf, Y, xm, xf, params=None):
        X, x = build_inputs(self.inputs, Xm, Xf, Y, xm, xf)
        scaler = StandardScaler().fit(X)
        X, x = scaler.transform(X), scaler.transform(x)
        ps = predefined_split(len(X))
        pred = np.full(Y.shape[1], np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=ConvergenceWarning)
            for k in range(Y.shape[1]):
                pred[k] = self._make_model(ps).fit(X, Y[:, k]).predict(x)[0]
        return pred


class ElasticNetModel(_ScaledLinearCV):
    """``ElasticNet_Exog_Plain`` from the provided code (default alpha path)."""

    base_name = "ElasticNet"

    def _make_model(self, cv):
        return ElasticNetCV(
            cv=cv,
            max_iter=5000,
            n_jobs=1,
            l1_ratio=[0.1, 0.3, 0.5, 0.7, 0.9],
            random_state=42,
        )


class LassoModel(_ScaledLinearCV):
    """Lasso with scikit-learn's default alpha path, as for the elastic net."""

    base_name = "Lasso"

    def _make_model(self, cv):
        return LassoCV(cv=cv, max_iter=5000, n_jobs=1, random_state=42)


class RidgeModel(_ScaledLinearCV):
    """Ridge with ``RidgeCV``'s default penalty grid (0.1, 1, 10).

    The authors did not publish their ridge code. The provided elastic net uses
    scikit-learn's defaults for the penalty path, so we assume the same for
    ridge, chosen on the same validation block. With forward rates only, this
    matches the published row within 3pp (corrigendum) and 2pp (original) on
    average; a wide grid (``np.logspace(-3, 5, 50)``) shrinks far too much
    (gaps of 16pp and 12pp).

    Known gap: with the macro panel, no grid we tried matches both papers.
    The default grid is closest to the corrigendum (gaps of 24-38pp) but
    overfits badly under the original timing; grids up to 1000 do the
    reverse. Near-OLS ridge on ~120 macro series is very sensitive to the
    exact panel, and ours is rebuilt from FRED (the FRED-MD vintage cannot be
    downloaded by script), which likely explains part of the gap.
    """

    base_name = "Ridge"

    def __init__(self, inputs, alphas=(0.1, 1.0, 10.0)):
        super().__init__(inputs)
        self.alphas = alphas

    def _make_model(self, cv):
        return RidgeCV(alphas=self.alphas, cv=cv)


# ---------------------------------------------------------------------------
# Principal components and partial least squares (Panel A)
# ---------------------------------------------------------------------------


def _pcs(X_fit, X_apply, k):
    scaler = StandardScaler().fit(X_fit)
    pca = PCA(n_components=k).fit(scaler.transform(X_fit))
    return [pca.transform(scaler.transform(x)) for x in X_apply]


class PCAFwd:
    """OLS on the first ``k`` principal components of the forward rates.

    ``squared=True`` adds the squared components ("PCA-squared"). With
    ``k = 10`` this is OLS on all forward rates, the Cochrane-Piazzesi
    regression.
    """

    retune_every = None

    def __init__(self, k, squared=False):
        self.k, self.squared = k, squared
        self.name = f"PCA{'sq' if squared else ''}{k}_fwd"

    def fit_predict(self, Xm, Xf, Y, xm, xf, params=None):
        F, f = _pcs(Xf, [Xf, _as_2d(xf)], self.k)
        if self.squared:
            F, f = np.c_[F, F**2], np.c_[f, f**2]
        return LinearRegression().fit(F, Y).predict(f)[0]


class PCAMacro:
    """Principal component regressions on the macro panel (Table 2, Panel A).

    ``spec="first8"``: OLS on the first eight macro PCs ("PCA - first 8 PCs").
    ``spec="ln"``: ``F1, F1^3, F3, F4, F8`` plus the CP factor, equation (8) of
    Ludvigson and Ng (2009) ("PCA as in LN").

    The paper does not say whether "first 8 PCs" includes the CP factor. We
    tested both: without CP our R2OOS is within 8pp (corrigendum) and 4pp
    (original) of the published row on average; with CP the gaps are 30pp and
    13pp. So the first-8 row uses the macro PCs only.
    """

    retune_every = None

    def __init__(self, spec):
        if spec not in ("first8", "ln"):
            raise ValueError("spec must be 'first8' or 'ln'")
        self.spec = spec
        self.name = "PCA8_macro" if spec == "first8" else "PCALN_macro_cp"

    def fit_predict(self, Xm, Xf, Y, xm, xf, params=None):
        F, f = _pcs(Xm, [Xm, _as_2d(xm)], 8)
        if self.spec == "ln":
            pick = lambda P: np.c_[P[:, [0]], P[:, [0]] ** 3, P[:, [2, 3, 7]]]
            cp_tr, cp_te = cp_factor(Xf, Y, [Xf, _as_2d(xf)])
            F, f = np.c_[pick(F), cp_tr], np.c_[pick(f), cp_te]
        return LinearRegression().fit(F, Y).predict(f)[0]


class PLSModel:
    """Partial least squares with a fixed number of components (PLS1 per
    maturity). Yields-only uses the forward rates; the macro version uses the
    macro panel plus the CP factor, like the PCA rows of Table 2."""

    retune_every = None

    def __init__(self, k, inputs):
        self.k, self.inputs = k, inputs
        self.name = f"PLS{k}_{_suffix(inputs)}"

    def fit_predict(self, Xm, Xf, Y, xm, xf, params=None):
        X, x = build_inputs(self.inputs, Xm, Xf, Y, xm, xf)
        k = min(self.k, X.shape[1])
        pred = np.full(Y.shape[1], np.nan)
        for j in range(Y.shape[1]):
            pls = PLSRegression(n_components=k, scale=True).fit(X, Y[:, j])
            pred[j] = pls.predict(x).ravel()[0]
        return pred


class PCAFwdWithDummies:
    """OLS on the first ``k`` forward-rate PCs plus 0/1 regime dummies (#15).

    The stress-adjusted regression of Crisis Test 2:

        rx(t+12) = a + b'F(t) + g'D(t) + e

    where ``F(t)`` are the PCs of ``PCAFwd(k)`` and ``D(t)`` are dummies from
    the crisis dataset (``DATA_DIR/crisis_measure.parquet``), e.g. the
    credit-stress flag or the NBER recession indicator. With
    ``interact=True`` the model also has ``D(t) * F(t)`` (one dummy only).

    These models do not use the macro panel: ``forecast_oos.py`` passes the
    dummies in the ``Xm`` slot, one column per name in ``dummy_columns``, in
    that order. The dummy at row ``s`` is known at the end of month ``s``, so
    the training rows and the test row use only flags known at the origin.
    """

    retune_every = None

    def __init__(self, k, dummy_columns, name, interact=False):
        if interact and len(dummy_columns) != 1:
            raise ValueError("interact=True needs exactly one dummy")
        self.k, self.interact = k, interact
        self.dummy_columns = list(dummy_columns)
        self.name = name

    def _design(self, Xm, Xf, xm, xf):
        """Regressors for the training rows and the forecast row: PCs, dummies, interactions."""
        F, f = _pcs(Xf, [Xf, _as_2d(xf)], self.k)
        D, d = np.asarray(Xm, dtype=float), _as_2d(xm)
        X, x = np.c_[F, D], np.c_[f, d]
        if self.interact:
            X, x = np.c_[X, D * F], np.c_[x, d * f]
        return X, x

    def fit_predict(self, Xm, Xf, Y, xm, xf, params=None):
        X, x = self._design(Xm, Xf, xm, xf)
        return LinearRegression().fit(X, Y).predict(x)[0]

    def dummy_coefficients(self, Xm, Xf, Y):
        """Fitted coefficient on each dummy, one row per dummy and one column per target.

        Fitted on the same training rows and regressors as ``fit_predict``.
        With ``interact=True`` the dummy's coefficient is its effect when every
        PC is zero, not its average effect.
        """
        X, _ = self._design(Xm, Xf, Xm[-1], Xf[-1])
        coef = np.atleast_2d(LinearRegression().fit(X, Y).coef_)  # targets x regressors
        return coef[:, self.k : self.k + len(self.dummy_columns)].T


# ---------------------------------------------------------------------------
# Regression trees (Panel C)
# ---------------------------------------------------------------------------


class TreeEnsemble:
    """Random forest / extremely randomized trees (multi-output).

    Tree depth and the share of features per split are tuned on the
    validation block every ``retune_every`` months and held fixed in between.
    """

    def __init__(self, kind, inputs, n_estimators=300, retune_every=48, n_jobs=1):
        if kind not in ("RF", "ET"):
            raise ValueError("kind must be 'RF' or 'ET'")
        self.kind, self.inputs = kind, inputs
        self.name = f"{kind}_{_suffix(inputs)}"
        self.n_estimators = n_estimators
        self.retune_every = retune_every
        self.n_jobs = n_jobs
        self.grid = list(
            ParameterGrid(
                {"max_depth": [2, 4, 8, None], "max_features": [0.1, 0.33, 1.0]}
            )
        )

    def _make(self, params):
        cls = RandomForestRegressor if self.kind == "RF" else ExtraTreesRegressor
        return cls(
            n_estimators=self.n_estimators, random_state=0, n_jobs=self.n_jobs, **params
        )

    def tune(self, Xm, Xf, Y):
        X, _ = build_inputs(self.inputs, Xm, Xf, Y, Xm[-1], Xf[-1])
        n_tr = n_train_rows(len(Y))
        losses = [
            _val_mse(Y[n_tr:], self._make(p).fit(X[:n_tr], Y[:n_tr]).predict(X[n_tr:]))
            for p in self.grid
        ]
        return self.grid[int(np.argmin(losses))]

    def fit_predict(self, Xm, Xf, Y, xm, xf, params=None):
        if params is None:
            params = self.tune(Xm, Xf, Y)
        X, x = build_inputs(self.inputs, Xm, Xf, Y, xm, xf)
        return self._make(params).fit(X, Y).predict(x)[0]


class GradientBoosting:
    """Gradient boosted regression trees, one model per maturity.

    Known gap: the corrigendum's yields-only booster has R2OOS around -65%
    (Table R1), far below ours (about -5%). scikit-learn's untuned default
    booster gets close to that row but is 18-27pp worse on the macro row,
    where this tuned version matches within 3-8pp. We keep one consistent,
    validation-tuned implementation for both tables.

    Depth and learning rate are tuned on the validation block every
    ``retune_every`` months (by average validation MSE across maturities); the
    number of boosting rounds is picked at the same time from the staged
    validation predictions.
    """

    def __init__(self, inputs, max_rounds=500, retune_every=48):
        self.inputs = inputs
        self.name = f"GBT_{_suffix(inputs)}"
        self.max_rounds = max_rounds
        self.retune_every = retune_every
        self.grid = list(
            ParameterGrid({"max_depth": [1, 2, 3], "learning_rate": [0.01, 0.1]})
        )

    def _make(self, params, n_estimators):
        return GradientBoostingRegressor(
            n_estimators=n_estimators, subsample=0.8, random_state=0, **params
        )

    def tune(self, Xm, Xf, Y):
        X, _ = build_inputs(self.inputs, Xm, Xf, Y, Xm[-1], Xf[-1])
        n_tr = n_train_rows(len(Y))
        best = (np.inf, None)
        for p in self.grid:
            curves = []
            for k in range(Y.shape[1]):
                m = self._make(p, self.max_rounds).fit(X[:n_tr], Y[:n_tr, k])
                curves.append(
                    [_val_mse(Y[n_tr:, k], yp) for yp in m.staged_predict(X[n_tr:])]
                )
            curve = np.mean(curves, axis=0)
            r = int(np.argmin(curve))
            if curve[r] < best[0]:
                best = (curve[r], {**p, "n_estimators": r + 1})
        return best[1]

    def fit_predict(self, Xm, Xf, Y, xm, xf, params=None):
        if params is None:
            params = self.tune(Xm, Xf, Y)
        params = dict(params)
        n_est = params.pop("n_estimators")
        X, x = build_inputs(self.inputs, Xm, Xf, Y, xm, xf)
        return np.array(
            [
                self._make(params, n_est).fit(X, Y[:, k]).predict(x)[0]
                for k in range(Y.shape[1])
            ]
        )


def sklearn_models():
    """All non-neural-network models, keyed by name, in table order."""
    models = [
        HistoricalMean(),
        # Table 1 / R1, Panel A
        PCAFwd(10),
        PCAFwd(5),
        PCAFwd(3),
        PCAFwd(5, squared=True),
        PCAFwd(3, squared=True),
        PLSModel(5, "fwd"),
        PLSModel(3, "fwd"),
        # Panel B
        RidgeModel("fwd"),
        LassoModel("fwd"),
        ElasticNetModel("fwd"),
        # Panel C
        GradientBoosting("fwd"),
        TreeEnsemble("RF", "fwd"),
        TreeEnsemble("ET", "fwd"),
        # Table 2 / R2, Panel A
        PCAMacro("first8"),
        PCAMacro("ln"),
        PLSModel(8, "macro_cp"),
        # Panel B
        RidgeModel("macro_cp"),
        LassoModel("macro_cp"),
        ElasticNetModel("macro_cp"),
        RidgeModel("macro_fwd"),
        LassoModel("macro_fwd"),
        ElasticNetModel("macro_fwd"),
        # Panel C
        GradientBoosting("macro_fwd"),
        TreeEnsemble("RF", "macro_fwd"),
        TreeEnsemble("ET", "macro_fwd"),
    ]
    return {m.name: m for m in models}


def stress_models(change_months_options=(1, 3, 6), quantile_options=(0.85, 0.90, 0.95)):
    """Crisis Test 2 (#15) models, keyed by name. See ``docs_src/CRISIS_PREREG.md``.

    The null models (``PCA10_fwd``, ``PCA3_fwd``) are in ``sklearn_models()``.

    - Main: PCA(10) forward rates plus the credit-stress flag; PCA(3) as
      robustness.
    - Beyond recessions: the same with the NBER dummy, with and without the
      flag.
    - Robustness: every cell of the sensitivity grid, and the Baa-Aaa flag.
    - Secondary only: flag x factor interactions with PCA(3).
    """
    from calc_crisis_measure import grid_column_name

    stress, nber = "credit_stress_flag", "nber_recession"
    models = []
    for k in (10, 3):
        models += [
            PCAFwdWithDummies(k, [stress], f"PCA{k}_fwd_stress"),
            PCAFwdWithDummies(k, [nber], f"PCA{k}_fwd_nber"),
            PCAFwdWithDummies(k, [nber, stress], f"PCA{k}_fwd_nber_stress"),
        ]
    models.append(PCAFwdWithDummies(3, [stress], "PCA3_fwd_stress_x", interact=True))
    for m in change_months_options:
        for q in quantile_options:
            column = grid_column_name(m, q)
            models.append(
                PCAFwdWithDummies(10, [column], f"PCA10_fwd_{column[len(stress) + 1:]}")
            )
    models.append(PCAFwdWithDummies(10, ["baa_aaa_stress_flag"], "PCA10_fwd_baa_aaa"))
    return {m.name: m for m in models}
