"""BoolODE-style simulator: Boolean GRN rules -> Hill-type SDE -> synthetic scRNA-seq.

This is an independent (clean-room) implementation of the procedure published in

    Pratapa et al., "Benchmarking algorithms for gene regulatory network inference
    from single-cell transcriptomic data", Nature Methods 17, 147-154 (2020)

It only consumes the plain-text Boolean model definitions (``Gene<TAB>Rule``) that
the BEELINE/BoolODE authors released.  For every gene ``i`` there is an mRNA ``x_i``
and a protein ``p_i``::

    dx_i = ( m * f_i(p) - l_x * x_i ) dt + c * sqrt(x_i) dW
    dp_i = ( r * x_i   - l_p * p_i ) dt + c * sqrt(p_i) dW

``f_i`` is the Hill-type regulation function obtained from the Boolean rule:
every non-empty subset ``S`` of the regulators of gene ``i`` contributes the term
``prod_{j in S} (p_j / k)^n``; its weight ``a_S`` is the value of the Boolean rule when
exactly the regulators in ``S`` are ON, and ``alpha`` is the value with all OFF::

    f_i = (alpha + sum_S a_S * T_S) / (1 + sum_S T_S)

Each simulated trajectory yields exactly one cell (one randomly chosen time point),
exactly as in the BEELINE data sets.
"""
from __future__ import annotations

import ast
import itertools
import os
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

MODEL_DIR = os.path.join(os.path.dirname(__file__), "boolean_models")

# default kinetic parameters of BoolODE (parameters.yaml)
M_TRANSCRIPTION = 20.0
L_X = 10.0          # mRNA degradation
R_TRANSLATION = 10.0
L_P = 1.0           # protein degradation
HILL_N = 10.0
Y_MAX = (M_TRANSCRIPTION / L_X) * (R_TRANSLATION / L_P)   # 20
HILL_K = Y_MAX / 2.0                                       # 10

# effective Euler-Maruyama noise amplitude; chosen so that the per-unit-time
# variance matches BoolODE's discretisation (c=10 with ~100 stored time points).
NOISE_C = 2.5

_KEYWORDS = {"not", "and", "or"}
_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\(|\)")


# ----------------------------------------------------------------------------- parsing
def read_rules(path: str) -> dict[str, str]:
    df = pd.read_csv(path, sep="\t")
    return {g: r for g, r in zip(df["Gene"], df["Rule"])}


def rule_regulators(rule: str) -> list[str]:
    toks = _TOKEN_RE.findall(rule)
    seen: list[str] = []
    for t in toks:
        if t in _KEYWORDS or t in "()":
            continue
        if t not in seen:
            seen.append(t)
    return seen


def eval_rule(rule: str, state: dict[str, int]) -> int:
    """Safely evaluate a Boolean rule for a dict of {gene: 0/1}."""
    toks = _TOKEN_RE.findall(rule)
    if "".join(toks).replace(" ", "") != re.sub(r"\s+", "", rule):
        raise ValueError(f"unsupported token in rule: {rule!r}")
    expr = " ".join(str(bool(state.get(t, 0))) if t not in _KEYWORDS and t not in "()" else t for t in toks)
    return int(eval(expr, {"__builtins__": {}}, {}))  # noqa: S307 - only True/False/not/and/or/()


@dataclass
class BooleanModel:
    name: str
    rules: dict[str, str]
    genes: list[str] = field(init=False)
    regulators: dict[str, list[str]] = field(init=False)
    alpha: dict[str, int] = field(init=False)
    subsets: dict[str, np.ndarray] = field(init=False)     # (T, k) 0/1 membership
    weights: dict[str, np.ndarray] = field(init=False)     # (T,) a_S

    def __post_init__(self):
        rules = dict(self.rules)
        # nodes that appear in rules but have no rule of their own get a self-activation
        for g in list(rules):
            for r in rule_regulators(rules[g]):
                if r not in rules:
                    rules[r] = r
        self.rules = rules
        self.genes = sorted(rules)
        self.regulators, self.alpha, self.subsets, self.weights = {}, {}, {}, {}
        for g in self.genes:
            regs = rule_regulators(rules[g])
            self.regulators[g] = regs
            self.alpha[g] = eval_rule(rules[g], {})
            combos = [c for k in range(1, len(regs) + 1) for c in itertools.combinations(regs, k)]
            S = np.zeros((len(combos), len(regs)))
            a = np.zeros(len(combos))
            for t, c in enumerate(combos):
                for r in c:
                    S[t, regs.index(r)] = 1.0
                a[t] = eval_rule(rules[g], {r: 1 for r in c})
            self.subsets[g], self.weights[g] = S, a

    # ground truth ---------------------------------------------------------------
    def reference_network(self) -> pd.DataFrame:
        """Signed TF->target edges implied by the Boolean rules (BEELINE refNetwork.csv)."""
        rows = []
        for g in self.genes:
            regs = self.regulators[g]
            for r in regs:
                others = [o for o in regs if o != r]
                up = down = False
                for bits in itertools.product([0, 1], repeat=len(others)):
                    st = dict(zip(others, bits))
                    lo, hi = eval_rule(self.rules[g], {**st, r: 0}), eval_rule(self.rules[g], {**st, r: 1})
                    up |= hi > lo
                    down |= hi < lo
                if up or down:
                    sign = "+" if up and not down else "-" if down and not up else "+/-"
                else:   # redundant in the truth table, BEELINE still lists it: sign from the syntax
                    toks = [t for t in _TOKEN_RE.findall(self.rules[g]) if t != "(" and t != ")"]
                    first_not = toks.index("not") if "not" in toks else None
                    sign = "-" if first_not is not None and toks.index(r) > first_not else "+"
                rows.append((r, g, sign))
        return pd.DataFrame(rows, columns=["Gene1", "Gene2", "Type"])


def load_model(name: str) -> BooleanModel:
    return BooleanModel(name, read_rules(os.path.join(MODEL_DIR, f"{name}.txt")))


def load_ics(name: str) -> dict[str, float]:
    p = os.path.join(MODEL_DIR, f"{name}_ics.txt")
    if not os.path.exists(p):
        return {}
    df = pd.read_csv(p, sep="\t")
    genes, values = ast.literal_eval(df.loc[0, "Genes"]), ast.literal_eval(df.loc[0, "Values"])
    return dict(zip(genes, values))


# ----------------------------------------------------------------------------- simulation
def _regulation(model: BooleanModel, p: np.ndarray, gidx: dict[str, int]) -> np.ndarray:
    """Hill regulation function f_i(p) for all genes; p has shape (cells, genes)."""
    f = np.empty_like(p)
    logp = np.log(np.clip(p, 1e-12, None) / HILL_K) * HILL_N
    for g in model.genes:
        i = gidx[g]
        regs = model.regulators[g]
        idx = [gidx[r] for r in regs]
        T = np.exp(logp[:, idx] @ model.subsets[g].T)             # (cells, subsets)
        f[:, i] = (model.alpha[g] + T @ model.weights[g]) / (1.0 + T.sum(1))
    return f


def simulate_trajectories(model_name: str, n_cells: int = 1000, tmax: float = 8.0, n_stored: int = 100,
                          dt: float = 0.02, seed: int = 0, noise_c: float = NOISE_C):
    """Simulate ``n_cells`` independent SDE trajectories; returns (genes, times, X[cells, T, genes])."""
    model = load_model(model_name)
    ics = load_ics(model_name)
    genes = model.genes
    gidx = {g: i for i, g in enumerate(genes)}
    G = len(genes)
    rng = np.random.default_rng(seed)

    x0 = np.full(G, 0.01) if ics else np.ones(G)
    for g, v in ics.items():
        x0[gidx[g]] = v
    steps = int(round(tmax / dt))
    store_every = max(1, steps // n_stored)
    out = np.zeros((n_cells, steps // store_every, G))

    def run(n, rs):
        x = np.tile(x0, (n, 1))
        p = (R_TRANSLATION / L_P) * x
        rec = np.zeros((n, steps // store_every, G))
        sq = np.sqrt(dt)
        for s in range(steps):
            f = _regulation(model, p, gidx)
            dx = (M_TRANSCRIPTION * f - L_X * x) * dt + noise_c * np.sqrt(np.abs(x)) * sq * rs.standard_normal(x.shape)
            dp = (R_TRANSLATION * x - L_P * p) * dt + noise_c * np.sqrt(np.abs(p)) * sq * rs.standard_normal(p.shape)
            x, p = np.abs(x + dx), np.abs(p + dp)       # keep concentrations non-negative
            if (s + 1) % store_every == 0 and (s + 1) // store_every <= rec.shape[1]:
                rec[:, (s + 1) // store_every - 1] = x
        return rec

    out = run(n_cells, rng)
    # re-simulate trajectories in which everything died out (as BoolODE does)
    for _ in range(5):
        dead = out[:, -1, :].max(1) < 1e-2
        if not dead.any():
            break
        out[dead] = run(int(dead.sum()), rng)
    times = np.arange(1, out.shape[1] + 1) * store_every * dt
    return genes, times, out


def sample_cells(genes, times, traj: np.ndarray, n_cells: int | None = None, seed: int = 0):
    """One random time point per trajectory (BEELINE GenSamples)."""
    rng = np.random.default_rng(seed)
    n = traj.shape[0]
    sim_ids = rng.permutation(n)[: (n_cells or n)]
    t_idx = rng.integers(1, traj.shape[1], size=len(sim_ids))
    X = traj[sim_ids, t_idx, :]
    names = [f"E{s}_{t}" for s, t in zip(sim_ids, t_idx)]
    pt = (times[t_idx] - times[t_idx].min()) / (times[t_idx].max() - times[t_idx].min())
    return pd.DataFrame(X, index=names, columns=genes), pd.Series(pt, index=names, name="PseudoTime")


def apply_dropout(X: np.ndarray, cutoff_q: float = 0.5, prob: float = 0.5, seed: int = 0) -> np.ndarray:
    """BEELINE-style dropouts: per gene, values below the ``cutoff_q`` quantile are zeroed with prob ``prob``."""
    rng = np.random.default_rng(seed)
    X = X.copy()
    thr = np.quantile(X, cutoff_q, axis=0, keepdims=True)
    mask = (X < thr) & (rng.random(X.shape) < prob)
    X[mask] = 0.0
    return X


# model name -> (BEELINE short name, tmax, number of clusters)
SYNTHETIC = {
    "LI": ("dyn-linear", 5.0), "LL": ("dyn-linear-long", 15.0), "CY": ("dyn-cycle", 8.0),
    "BF": ("dyn-bifurcating", 8.0), "BFC": ("dyn-bifurcating-converging", 8.0), "TF": ("dyn-trifurcating", 8.0),
}
CURATED = {"GSD": ("GSD", 8.0), "HSC": ("HSC", 8.0), "mCAD": ("mCAD", 5.0), "VSC": ("VSC", 5.0)}
