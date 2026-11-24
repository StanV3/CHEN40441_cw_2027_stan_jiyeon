import copy
import math
import os
from dataclasses import dataclass

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import curve_fit
from scipy.special import ndtr


G_MODELS = ("power_law", "birth_and_spread")
G_MODEL_LABELS = {"power_law": "power law (eq. 1)", "birth_and_spread": "birth-and-spread"}

PARAMS = {
    "operating": {
        "c0": 8.0,
        "T": 15.0,
        "T_profile": None,
        "solvent_mass": 1.0,
    },
    "solubility": {"a": 3.37, "b": 0.0359},
    # G_model: "power_law" G = k1 (S-1)^k2 (eq. 1 of the brief)
    #          "birth_and_spread" G = kg (S-1)^(2/3) (ln S)^(1/6) exp(-C_bs/ln S) (matches the data shape)
    # numbers are fallbacks (= fit results on the CSV); overwritten by the fit when the CSV is found
    "kinetics": {
        "G_model": "power_law",
        "k1": 37.1976, "k2": 2.17421,
        "kg": 63.9511, "C_bs": 0.570789,
        "A": 1.4e8, "B": 10.0,
    },
    "seed": {"L_mean": 100.0, "L_std": 10.0, "mass": 1.0},
    "particle": {"rho_c": 1.11e-12, "kv": math.pi / 4.0},
    "numerics": {
        "L_max": 500.0,
        "dL": 1.0,
        "t_max": 86400.0,
        "n_out": 500,
        "t_first": 1.0e-2,
        "limiter": "van_leer",
        "method": "LSODA",
        "rtol": 1.0e-6,
        "atol_n_rel": 1.0e-8,
        "atol_c": 1.0e-10,
    },
    "data": {
        "kinetic_csv": "SoF-Coursework-26-27-KineticData.csv",
        "G_fit_space": "linear",
        "G_fit_S_max": 1.6,
    },
    "analysis": {
        "snapshot_times": None,
        "snapshot_yields": [0.25, 0.5, 0.75, 0.95],
        "t_batch": 3600.0,
        "yield_levels": [0.5, 0.8, 0.9, 0.95],
        "L_fines": 50.0,
        "J_significant": 1.0,
        "sensitivity": True,
    },
    "output": {
        "npz": "reference_results.npz",
        "npz_sensitivity": "reference_results_sensitivity.npz",
        "fig_dir": ".",
        "dpi": 200,
        "show": False,
    },
}


def get_params(base=None, **overrides):
    p = copy.deepcopy(PARAMS if base is None else base)
    for section, values in overrides.items():
        p[section].update(values)
    return p


def other_G_model(G_model):
    return G_MODELS[1] if G_model == G_MODELS[0] else G_MODELS[0]


# ============================================================ STEP 0: kinetic data
def find_file(name):
    if os.path.exists(name):
        return name
    try:
        candidate = os.path.join(os.path.dirname(os.path.abspath(__file__)), name)
    except NameError:
        return None
    return candidate if os.path.exists(candidate) else None


def resolve_output_dir(name):
    if os.path.isabs(name):
        return name
    bases = []
    try:
        bases.append(os.path.dirname(os.path.abspath(__file__)))
    except NameError:
        pass
    bases += [os.getcwd(), os.path.expanduser("~")]
    for base in bases:
        if os.access(base, os.W_OK):
            return os.path.normpath(os.path.join(base, name))
    raise OSError(f"no writable folder found among {bases}")


def load_kinetic_data(path):
    with open(path, encoding="utf-8-sig") as f:
        header = [h.strip() for h in f.readline().split(",")]
    data = np.atleast_2d(np.loadtxt(path, delimiter=",", skiprows=1, encoding="utf-8-sig"))

    def column(keyword):
        for i, h in enumerate(header):
            if keyword in h.lower():
                return i
        raise ValueError(f"no column containing '{keyword}' in {header}")

    S = data[:, column("supersat")]
    G = data[:, column("growth")]
    J = data[:, column("nucleation")]
    has_T = any("temp" in h.lower() for h in header)
    print(f"columns        : {header}")
    print(f"data points    : {len(S)}  (S = {S.min():.3f} ... {S.max():.3f})")
    print(f"temperature col: {'yes' if has_T else 'no -> S is given directly, no c*(T) needed'}")
    print(f"points with G>0: {np.sum(G > 0)}, with J>0: {np.sum(J > 0)}")
    return {"S": S, "G": G, "J": J, "header": header, "has_T": has_T}


# ============================================================ STEP 1: kinetic parameter estimation
def power_law_growth(S, k1, k2):
    return k1 * np.clip(np.asarray(S, dtype=float) - 1.0, 0.0, None) ** k2


def birth_spread_growth(S, kg, C_bs):
    S = np.asarray(S, dtype=float)
    out = np.zeros_like(S)
    m = S > 1.0
    lnS = np.log(S[m])
    out[m] = kg * (S[m] - 1.0) ** (2.0 / 3.0) * lnS ** (1.0 / 6.0) * np.exp(-np.minimum(C_bs / lnS, 700.0))
    return out


def growth_model(S, p_kin, G_model=None):
    G_model = p_kin["G_model"] if G_model is None else G_model
    if G_model == "power_law":
        return power_law_growth(S, p_kin["k1"], p_kin["k2"])
    if G_model == "birth_and_spread":
        return birth_spread_growth(S, p_kin["kg"], p_kin["C_bs"])
    raise ValueError(f"unknown G_model {G_model!r}")


def nucleation_model(S, A, B):
    S = np.asarray(S, dtype=float)
    out = np.zeros_like(S)
    m = S > 1.0
    out[m] = A * np.exp(-np.minimum(B / np.log(S[m]) ** 2, 700.0))
    return out


def r_squared(y, y_fit):
    return 1.0 - np.sum((y - y_fit) ** 2) / np.sum((y - np.mean(y)) ** 2)


def fit_quality(S, y, y_fit, mask):
    pos = mask & (y > 0.0) & (y_fit > 0.0)
    rel = np.abs(y_fit[pos] / y[pos] - 1.0)
    return {
        "R2": r_squared(y[mask], y_fit[mask]),
        "R2_ln": r_squared(np.log(y[pos]), np.log(y_fit[pos])),
        "max_rel_err": rel.max(),
        "S_max_rel_err": S[pos][np.argmax(rel)],
    }


def fit_kinetics(S, G, J, G_fit_space="linear", G_fit_S_max=None):
    sel = S > 1.0
    in_range = sel if G_fit_S_max is None else sel & (S <= G_fit_S_max + 1e-9)

    # power law G = k1 (S-1)^k2: log-linear init, then (optionally) nonlinear fit in G space
    mG = in_range & (G > 0.0)
    k2_0, lnk1_0 = np.polyfit(np.log(S[mG] - 1.0), np.log(G[mG]), 1)
    if G_fit_space == "log":
        k1, k2 = math.exp(lnk1_0), k2_0
    elif G_fit_space == "linear":
        pG, _ = curve_fit(lambda s, lnk1, k2: power_law_growth(s, math.exp(lnk1), k2),
                          S[in_range], G[in_range], p0=[lnk1_0, k2_0], maxfev=20000)
        k1, k2 = math.exp(pG[0]), pG[1]
    else:
        raise ValueError(f"unknown G_fit_space {G_fit_space!r}")

    # birth-and-spread: ln G - (2/3) ln(S-1) - (1/6) ln(ln S) = ln kg - C_bs / ln S  (linear LS, all S)
    mB = sel & (G > 0.0)
    lnS = np.log(S[mB])
    y = np.log(G[mB]) - (2.0 / 3.0) * np.log(S[mB] - 1.0) - (1.0 / 6.0) * np.log(lnS)
    X = np.column_stack([np.ones_like(lnS), -1.0 / lnS])
    (lnkg, C_bs), *_ = np.linalg.lstsq(X, y, rcond=None)
    kg = math.exp(lnkg)

    # nucleation J = A exp(-B/(ln S)^2): linearised init, then nonlinear fit in J space
    mJ = sel & (J > 0.0)
    slope, lnA_0 = np.polyfit(1.0 / np.log(S[mJ]) ** 2, np.log(J[mJ]), 1)
    pJ, _ = curve_fit(lambda s, lnA, B: nucleation_model(s, math.exp(lnA), B),
                      S[sel], J[sel], p0=[lnA_0, -slope], maxfev=20000)
    A, B = math.exp(pJ[0]), pJ[1]

    G_pl = power_law_growth(S, k1, k2)
    G_bs = birth_spread_growth(S, kg, C_bs)
    J_fit = nucleation_model(S, A, B)
    return {
        "k1": k1, "k2": k2, "kg": kg, "C_bs": C_bs, "A": A, "B": B,
        "init": {"k1": math.exp(lnk1_0), "k2": k2_0, "A": math.exp(lnA_0), "B": -slope},
        "G_fit_space": G_fit_space, "G_fit_S_max": G_fit_S_max,
        "power_law_fit_range": fit_quality(S, G, G_pl, in_range),
        "power_law_all": fit_quality(S, G, G_pl, sel),
        "birth_and_spread_all": fit_quality(S, G, G_bs, sel),
        "nucleation_all": fit_quality(S, J, J_fit, sel),
        "resid_G_power_law": G - G_pl,
        "resid_G_birth_and_spread": G - G_bs,
        "resid_J": J - J_fit,
    }


def print_fit(fit):
    def q(d):
        return (f"R2 = {d['R2']:.4f}, R2(ln) = {d['R2_ln']:.4f}, "
                f"max rel. err = {d['max_rel_err']:.3g} at S = {d['S_max_rel_err']:.3f}")
    rng = "all S" if fit["G_fit_S_max"] is None else f"1 < S <= {fit['G_fit_S_max']:g}"
    i = fit["init"]
    print(f"G power law  k1 (S-1)^k2 [{fit['G_fit_space']} fit on {rng}]: "
          f"k1 = {fit['k1']:.5g} um/s, k2 = {fit['k2']:.5g}  (log-linear init: {i['k1']:.4g}, {i['k2']:.4g})")
    print(f"   on fit range: {q(fit['power_law_fit_range'])}")
    print(f"   on all data : {q(fit['power_law_all'])}")
    print(f"G birth-and-spread kg (S-1)^(2/3) (lnS)^(1/6) exp(-C/lnS) [log fit on all S]: "
          f"kg = {fit['kg']:.5g} um/s, C = {fit['C_bs']:.5g}")
    print(f"   on all data : {q(fit['birth_and_spread_all'])}")
    print(f"J A exp(-B/(lnS)^2): A = {fit['A']:.5g} #/(kg s), B = {fit['B']:.5g}"
          f"  (linearised init: {i['A']:.4g}, {i['B']:.4g})")
    print(f"   on all data : {q(fit['nucleation_all'])}")


def nucleation_onset_S(A, B, J_sig):
    return math.exp(math.sqrt(B / math.log(A / J_sig)))


# ============================================================ kinetics used by the solver
def solubility(T, p_sol):
    return p_sol["a"] * np.exp(p_sol["b"] * T)


class Kinetics:
    def __init__(self, p_kin):
        self.G_model = p_kin["G_model"]
        if self.G_model not in G_MODELS:
            raise ValueError(f"unknown G_model {self.G_model!r}; choose from {G_MODELS}")
        self.k1 = p_kin["k1"]
        self.k2 = p_kin["k2"]
        self.kg = p_kin["kg"]
        self.C_bs = p_kin["C_bs"]
        self.A = p_kin["A"]
        self.B = p_kin["B"]

    def G(self, S):
        if S <= 1.0:
            return 0.0
        if self.G_model == "power_law":
            return self.k1 * (S - 1.0) ** self.k2
        lnS = math.log(S)
        x = self.C_bs / lnS
        if x > 700.0:
            return 0.0
        return self.kg * (S - 1.0) ** (2.0 / 3.0) * lnS ** (1.0 / 6.0) * math.exp(-x)

    def J(self, S):
        if S <= 1.0:
            return 0.0
        lnS = np.log(S)
        x = self.B / (lnS * lnS)
        if x > 700.0:
            return 0.0
        return self.A * np.exp(-x)


class ConstantKinetics:
    def __init__(self, G, J=0.0):
        self._G = G
        self._J = J

    def G(self, S):
        return self._G

    def J(self, S):
        return self._J


# ============================================================ STEP 2: initial conditions
def make_grid(L_max, dL):
    N = int(round(L_max / dL))
    edges = np.linspace(0.0, N * dL, N + 1)
    centres = 0.5 * (edges[:-1] + edges[1:])
    return edges, centres


def seed_distribution(edges, centres, p_seed, p_part, solvent_mass=1.0):
    dL = np.diff(edges)
    z = (edges - p_seed["L_mean"]) / p_seed["L_std"]
    shape = np.diff(ndtr(z)) / dL
    mass_unscaled = p_part["rho_c"] * p_part["kv"] * np.sum(centres**3 * shape * dL) * solvent_mass
    return shape * (p_seed["mass"] / mass_unscaled)


# ============================================================ STEP 3: semi-discrete PBE solver
def limited_slope(dm, dp, limiter):
    if limiter == "upwind":
        return np.zeros_like(dp)
    if limiter == "van_leer":
        den = np.abs(dm) + np.abs(dp)
        num = dm * np.abs(dp) + np.abs(dm) * dp
        return np.divide(num, den, out=np.zeros_like(dp), where=den > 0.0)
    if limiter == "koren":
        r = np.divide(dm, dp, out=np.zeros_like(dp), where=dp != 0.0)
        r = np.clip(r, -1e3, 1e3)
        phi = np.maximum(0.0, np.minimum(np.minimum(2.0 * r, (1.0 + 2.0 * r) / 3.0), 2.0))
        return phi * dp
    raise ValueError(f"unknown limiter {limiter!r}")


def face_fluxes(n, G, J, limiter):
    F = np.empty(n.size + 1)
    F[0] = J
    F[1] = G * n[0]
    d = np.diff(n)
    F[2:-1] = G * (n[1:-1] + 0.5 * limited_slope(d[:-1], d[1:], limiter))
    F[-1] = G * n[-1]
    return F


def log_time_grid(t_first, t_max, n_out):
    t = np.logspace(np.log10(t_first), np.log10(t_max), n_out - 1)
    t[-1] = t_max
    return np.concatenate([[0.0], t])


def moments(n, L, dL, k_max=3):
    n = np.atleast_2d(n)
    return np.array([(n * L**k * dL).sum(axis=1) for k in range(k_max + 1)])


@dataclass
class SimulationResult:
    t: np.ndarray
    L: np.ndarray
    edges: np.ndarray
    dL: float
    n: np.ndarray
    c: np.ndarray
    c_star: np.ndarray
    S: np.ndarray
    T: np.ndarray
    G: np.ndarray
    J: np.ndarray
    N_nucleated: np.ndarray
    N_out: np.ndarray
    V_out: np.ndarray
    rho_c: float
    kv: float
    sol: object

    def moments(self, k_max=3):
        return moments(self.n, self.L, self.dL, k_max)

    def total_mass(self):
        return self.c + self.rho_c * self.kv * (self.moments()[3] + self.V_out)


def simulate(params, kinetics=None, mass_balance=True, t_eval=None):
    op = params["operating"]
    num = params["numerics"]
    part = params["particle"]
    rho_kv = part["rho_c"] * part["kv"]
    limiter = num["limiter"]

    if kinetics is None:
        kinetics = Kinetics(params["kinetics"])

    def T_of_t(t):
        if op["T_profile"] is not None:
            return op["T_profile"](t)
        return op["T"]

    def c_star_of_t(t):
        return solubility(T_of_t(t), params["solubility"])

    edges, L = make_grid(num["L_max"], num["dL"])
    dL = num["dL"]
    N = L.size
    L3 = L**3
    n0 = seed_distribution(edges, L, params["seed"], part, op["solvent_mass"])

    ic, inuc, inout, ivout = N, N + 1, N + 2, N + 3
    y0 = np.concatenate([n0, [op["c0"], 0.0, 0.0, 0.0]])

    def rhs(t, y):
        n = y[:N]
        c = y[ic]
        S = c / c_star_of_t(t)
        G = kinetics.G(S)
        J = kinetics.J(S)
        F = face_fluxes(n, G, J, limiter)
        dy = np.empty_like(y)
        dy[:N] = (F[:-1] - F[1:]) / dL
        dV_out = L3[-1] * F[-1]
        if mass_balance:
            dy[ic] = -rho_kv * (dL * (L3 @ dy[:N]) + dV_out)
        else:
            dy[ic] = 0.0
        dy[inuc] = J
        dy[inout] = F[-1]
        dy[ivout] = dV_out
        return dy

    atol = np.concatenate([np.full(N, num["atol_n_rel"] * n0.max()),
                           [num["atol_c"], 1e-6, 1e-6, 1e-6]])
    if t_eval is None:
        t_eval = log_time_grid(num["t_first"], num["t_max"], num["n_out"])

    sol = solve_ivp(rhs, (0.0, num["t_max"]), y0, method=num["method"],
                    t_eval=t_eval, rtol=num["rtol"], atol=atol)
    if not sol.success:
        raise RuntimeError(f"solve_ivp failed: {sol.message}")

    Y = sol.y.T
    c = Y[:, ic]
    T = np.array([T_of_t(t) for t in sol.t], dtype=float)
    c_star = np.array([c_star_of_t(t) for t in sol.t], dtype=float)
    S = c / c_star
    return SimulationResult(
        t=sol.t, L=L, edges=edges, dL=dL, n=Y[:, :N], c=c, c_star=c_star, S=S, T=T,
        G=np.array([kinetics.G(s) for s in S]),
        J=np.array([kinetics.J(s) for s in S]),
        N_nucleated=Y[:, inuc], N_out=Y[:, inout], V_out=Y[:, ivout],
        rho_c=part["rho_c"], kv=part["kv"], sol=sol,
    )


# ============================================================ STEP 3b: method of moments (comparison / check)
# how is this done - we need to elaborate/work out by ourselves
def simulate_mom(params, t_eval, kinetics=None, k_max=4):
    # closed MoM: exact for size-independent G with nuclei born at L0 = 0 (no domain limit, no CSD shape)
    op, part, seed = params["operating"], params["particle"], params["seed"]
    rho_kv = part["rho_c"] * part["kv"]
    M = op["solvent_mass"]
    if kinetics is None:
        kinetics = Kinetics(params["kinetics"])

    def T_of_t(t):
        return op["T"] if op["T_profile"] is None else op["T_profile"](t)

    # analytical moments of the normal seed CSD, scaled to the seed mass (per kg solvent)
    m, s = seed["L_mean"], seed["L_std"]
    raw = [1.0, m, m**2 + s**2, m**3 + 3 * m * s**2, m**4 + 6 * m**2 * s**2 + 3 * s**4]
    N0 = seed["mass"] / (rho_kv * raw[3] * M)
    y0 = [N0 * r for r in raw[:k_max + 1]] + [op["c0"]]

    def rhs(t, y):
        mu, c = y[:-1], y[-1]
        S = c / solubility(T_of_t(t), params["solubility"])
        G, J = kinetics.G(S), kinetics.J(S)
        dmu = [J] + [k * G * mu[k - 1] for k in range(1, k_max + 1)]
        return dmu + [-3.0 * rho_kv * G * mu[2]]

    sol = solve_ivp(rhs, (0.0, t_eval[-1]), y0, method="LSODA", t_eval=t_eval, rtol=1e-10, atol=1e-12)
    if not sol.success:
        raise RuntimeError(f"MoM solve_ivp failed: {sol.message}")
    mu, c = sol.y[:-1], sol.y[-1]
    c_star = np.array([solubility(T_of_t(t), params["solubility"]) for t in sol.t])
    L10 = mu[1] / mu[0]
    return {"t": sol.t, "mu": mu, "c": c, "S": c / c_star, "L10": L10, "L43": mu[4] / mu[3],
            "std_L": np.sqrt(np.maximum(mu[2] / mu[0] - L10**2, 0.0)), "m": rho_kv * mu[3] * M,
            "yield": (c[0] - c) / (c[0] - c_star[-1])}


# ============================================================ STEP 4: post-processing
def postprocess(res, params):
    M = params["operating"]["solvent_mass"]
    mu = res.moments(4)
    mean_L = mu[1] / mu[0]
    std_L = np.sqrt(np.maximum(mu[2] / mu[0] - mean_L**2, 0.0))
    L43 = mu[4] / mu[3]
    m = res.rho_c * res.kv * mu[3] * M
    m_out = res.rho_c * res.kv * res.V_out * M
    yield_ = (res.c[0] - res.c) / (res.c[0] - res.c_star[-1])
    solute_lost = (res.c[0] - res.c) * M
    mass_balance_err = solute_lost - (m - m[0] + m_out)
    return {"mu": mu, "mean_L": mean_L, "std_L": std_L, "L43": L43, "m": m,
            "yield": yield_, "mass_balance_err": mass_balance_err}


def time_to_yield(t, Y, target):
    idx = np.nonzero(Y >= target)[0]
    if idx.size == 0:
        return float("nan")
    i = idx[0]
    if i == 0:
        return float(t[0])
    return float(t[i - 1] + (target - Y[i - 1]) * (t[i] - t[i - 1]) / (Y[i] - Y[i - 1]))


def snapshot_times_from_yield(t, Y, yields):
    times = [0.0]
    for y in yields:
        ty = time_to_yield(t, Y, y)
        if np.isfinite(ty):
            times.append(ty)
    times.append(float(t[-1]))
    return times


def summarize(res, params, pp=None):
    if pp is None:
        pp = postprocess(res, params)
    an = params["analysis"]
    M = params["operating"]["solvent_mass"]
    t_b = min(an["t_batch"], float(res.t[-1]))
    dm_b = float(np.interp(t_b, res.t, pp["m"])) - pp["m"][0]
    fines = res.L < an["L_fines"]
    N_fines = res.n[:, fines].sum(axis=1) * res.dL * M
    mu0 = pp["mu"][0]
    dm_final = pp["m"][-1] - pp["m"][0]
    return {
        "G_model": params["kinetics"]["G_model"],
        "G0": res.G[0], "J0": res.J[0],
        "S0": res.S[0], "S_final": res.S[-1],
        "c0": res.c[0], "c_final": res.c[-1], "c_star_final": res.c_star[-1],
        "yield_final": pp["yield"][-1], "t_final": res.t[-1],
        "t_levels": {y: time_to_yield(res.t, pp["yield"], y) for y in an["yield_levels"]},
        "mean_L0": pp["mean_L"][0], "mean_L_final": pp["mean_L"][-1],
        "L43_0": pp["L43"][0], "L43_final": pp["L43"][-1],
        "std_L0": pp["std_L"][0], "std_L_final": pp["std_L"][-1],
        "m0": pp["m"][0], "m_final": pp["m"][-1], "dm_final": dm_final,
        "t_batch": t_b,
        "yield_batch": float(np.interp(t_b, res.t, pp["yield"])),
        "mean_L_batch": float(np.interp(t_b, res.t, pp["mean_L"])),
        "dm_batch": dm_b,
        "productivity_g_per_h": dm_b / (t_b / 3600.0),
        "N_nucleated": res.N_nucleated[-1] * M,
        "d_mu0": (mu0[-1] - mu0[0] + res.N_out[-1]) * M,
        "L_fines": an["L_fines"], "N_fines0": N_fines[0], "N_fines_final": N_fines[-1],
        "N_crystals_final": mu0[-1] * M,
        "mass_balance_err_max": np.abs(pp["mass_balance_err"]).max(),
        "peak_ratio": res.n[-1].max() / res.n[0].max(),
        "shift_cells": (pp["mean_L"][-1] - pp["mean_L"][0]) / res.dL,
    }


def format_time(t):
    if not np.isfinite(t):
        return "not reached"
    if t < 60.0:
        return f"{t:.3g} s"
    if t < 3600.0:
        return f"{t / 60.0:.3g} min"
    return f"{t / 3600.0:.3g} h"


def print_summary(sm):
    print(f"G model          : {G_MODEL_LABELS[sm['G_model']]}")
    print(f"G(S0), J(S0)     : {sm['G0']:.4g} um/s, {sm['J0']:.3e} #/(kg s)")
    print("-- liquid phase --")
    print(f"S                : {sm['S0']:.4f} -> {sm['S_final']:.4f}")
    print(f"c                : {sm['c0']:.4f} -> {sm['c_final']:.4f} g/kg (c* = {sm['c_star_final']:.4f})")
    print(f"yield at t_max   : {sm['yield_final']:.4f}  [(c0 - c)/(c0 - c*)], t_max = {format_time(sm['t_final'])}")
    print("time to yield    : " + ", ".join(f"{y:.0%}: {format_time(t)}" for y, t in sm["t_levels"].items()))
    print("-- solid phase --")
    print(f"mean length L10  : {sm['mean_L0']:.2f} -> {sm['mean_L_final']:.2f} um")
    print(f"L43              : {sm['L43_0']:.2f} -> {sm['L43_final']:.2f} um")
    print(f"CSD std (number) : {sm['std_L0']:.2f} -> {sm['std_L_final']:.2f} um")
    print(f"crystal mass     : {sm['m0']:.4f} -> {sm['m_final']:.4f} g (gain {sm['dm_final']:.4f} g)")
    print(f"batch t_b = {format_time(sm['t_batch'])}: mass gain {sm['dm_batch']:.4f} g, "
          f"yield {sm['yield_batch']:.1%}, L10 {sm['mean_L_batch']:.2f} um")
    print(f"productivity     : {sm['productivity_g_per_h']:.4g} g/h  [mass gain at t_b / t_b]")
    print(f"nucleated (int J): {sm['N_nucleated']:.4g} #   mu0 increase: {sm['d_mu0']:.4g} #   "
          f"(crystals at end: {sm['N_crystals_final']:.4g} #)")
    print(f"particles < {sm['L_fines']:.0f} um : {sm['N_fines0']:.4g} -> {sm['N_fines_final']:.4g} #")
    print(f"mass balance     : max |solute lost - crystal gain| = {sm['mass_balance_err_max']:.2e} g")
    print(f"peak ratio       : n_max(t_max)/n_max(0) = {sm['peak_ratio']:.4f} after a shift of "
          f"{sm['shift_cells']:.1f} cells (exact = 1: size-independent G is a pure translation)")


def print_comparison(sm_a, sm_b):
    rows = [
        ("G(S0) [um/s]", lambda s: f"{s['G0']:.4g}"),
        ("S at t_max", lambda s: f"{s['S_final']:.4f}"),
        ("yield at t_max", lambda s: f"{s['yield_final']:.1%}"),
    ] + [(f"time to {y:.0%} yield", (lambda y: lambda s: format_time(s["t_levels"][y]))(y))
         for y in sm_a["t_levels"]] + [
        ("crystal mass at t_max [g]", lambda s: f"{s['m_final']:.4f}"),
        ("L10 at t_max [um]", lambda s: f"{s['mean_L_final']:.2f}"),
        ("L43 at t_max [um]", lambda s: f"{s['L43_final']:.2f}"),
        (f"yield at t_b = {format_time(sm_a['t_batch'])}", lambda s: f"{s['yield_batch']:.1%}"),
        ("mass gain at t_b [g]", lambda s: f"{s['dm_batch']:.4f}"),
        ("productivity [g/h]", lambda s: f"{s['productivity_g_per_h']:.4g}"),
        ("nucleated [#]", lambda s: f"{s['N_nucleated']:.3g}"),
    ]
    ha, hb = G_MODEL_LABELS[sm_a["G_model"]], G_MODEL_LABELS[sm_b["G_model"]]
    w = max(len(ha), len(hb), 12)
    print(f"{'':28s}{ha:>{w}s}  {hb:>{w}s}")
    for name, f in rows:
        print(f"{name:28s}{f(sm_a):>{w}s}  {f(sm_b):>{w}s}")
    print(f"{'rel. diff productivity':28s}"
          f"{(sm_a['productivity_g_per_h'] - sm_b['productivity_g_per_h']) / sm_b['productivity_g_per_h']:>+{w}.1%}"
          f"  (main vs sensitivity)")
    print(f"{'rel. diff crystal mass t_max':28s}{(sm_a['m_final'] - sm_b['m_final']) / sm_b['m_final']:>+{w}.1%}"
          f"  (main vs sensitivity)")


# ============================================================ figures
def finish_figure(fig, path, dpi, show):
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    if show:
        plt.show()
    else:
        plt.close(fig)


def draw_kinetics(ax, data, p_kin, fit_S_max, S_ref, S_onset, J_sig):
    S, G, J = data["S"], data["G"], data["J"]
    main = p_kin["G_model"]
    Sf = np.linspace(1.0 + 1e-4, S.max(), 600)
    mG = G > 0
    lines = ax.semilogy(S[mG], G[mG], "o", ms=3, color="black", label="G data")
    rng = "" if fit_S_max is None else f", fit S≤{fit_S_max:g}"
    styles = {"power_law": ("tab:blue", f"G power law{rng}"),
              "birth_and_spread": ("tab:green", "G birth-and-spread")}
    for model in (main, other_G_model(main)):
        color, label = styles[model]
        lines += ax.semilogy(Sf, growth_model(Sf, p_kin, model), "-" if model == main else "--", color=color,
                             label=label + (" (main)" if model == main else " (sens.)"))
    ax.set_ylim(G[mG].min() / 10.0, G.max() * 10.0)
    ax.set_xlabel("Supersaturation S [-]")
    ax.set_ylabel("Growth rate G [µm/s]")
    axJ = ax.twinx()
    mJ = J > 0
    lines += axJ.semilogy(S[mJ], J[mJ], "s", ms=3, mfc="none", color="tab:orange", label="J data")
    lines += axJ.semilogy(Sf, nucleation_model(Sf, p_kin["A"], p_kin["B"]), "-", color="tab:orange",
                          label="J fit")
    axJ.set_ylim(J[mJ].min() / 10.0, J.max() * 10.0)
    axJ.set_ylabel("Nucleation rate J [#/(kg s)]", color="tab:orange")
    axJ.tick_params(axis="y", colors="tab:orange")
    lines.append(ax.axvline(S_ref, ls=":", color="gray", label=f"reference S0 = {S_ref:.2f}"))
    lines.append(ax.axvline(S_onset, ls="-.", color="tab:red", label=f"J = {J_sig:g} at S = {S_onset:.2f}"))
    ax.legend(lines, [ln.get_label() for ln in lines], loc="lower right")


def draw_liquid(ax, res, pp, res_alt=None, pp_alt=None, alt_label=None, mom=None):
    k = res.t > 0
    lines = ax.semilogx(res.t[k], res.c[k], "-", color="tab:blue", label="c")
    lines += ax.semilogx(res.t[k], res.c_star[k], "--", color="gray", label="c*")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Concentration [g/kg solvent]", color="tab:blue")
    axL = ax.twinx()
    lines += axL.semilogx(res.t[k], pp["mean_L"][k], "-", color="tab:purple", label="L10")
    if res_alt is not None:
        ka = res_alt.t > 0
        lines += ax.semilogx(res_alt.t[ka], res_alt.c[ka], ":", color="tab:blue", lw=2, label="c (sens.)")
        lines += axL.semilogx(res_alt.t[ka], pp_alt["mean_L"][ka], ":", color="tab:purple", lw=2,
                              label="L10 (sens.)")
    if mom is not None:
        t_mk = np.geomspace(mom["t"][1], mom["t"][-1], 18)
        km = np.unique([int(np.argmin(np.abs(mom["t"] - tm))) for tm in t_mk])
        lines += ax.semilogx(mom["t"][km], mom["c"][km], "o", mfc="none", color="tab:blue", label="c (MoM)")
        lines += axL.semilogx(mom["t"][km], mom["L10"][km], "s", mfc="none", color="tab:purple",
                              label="L10 (MoM)")
    axL.set_ylabel("Mean length L10 [µm]", color="tab:purple")
    ax.legend(lines, [ln.get_label() for ln in lines], loc="center left")


def draw_solid(ax, res, pp, times):
    cmap = plt.get_cmap("viridis")
    for j, tt in enumerate(times):
        i = int(np.argmin(np.abs(res.t - tt)))
        ax.plot(res.L, res.n[i], color=cmap(j / max(len(times) - 1, 1)),
                label=f"t = {format_time(res.t[i])} (yield {pp['yield'][i]:.0%})")
    occupied = res.L[np.any(res.n > 1e-4 * res.n.max(), axis=0)]
    ax.set_xlim(0.0, min(res.L[-1], occupied.max() + 20.0))
    ax.set_xlabel("Crystal size L [µm]")
    ax.set_ylabel("n [#/(µm kg solvent)]")
    ax.legend(loc="upper left")


def plot_kinetics(path, dpi, show, *args):
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    draw_kinetics(ax, *args)
    ax.set_title("(a) Kinetics")
    finish_figure(fig, path, dpi, show)


def plot_liquid(path, dpi, show, *args):
    fig, ax = plt.subplots(figsize=(6.5, 4))
    draw_liquid(ax, *args)
    res_alt, alt_label = args[2], args[4]
    ax.set_title("(b) Liquid phase" + ("" if res_alt is None else f"  (sens. = {alt_label} G)"))
    finish_figure(fig, path, dpi, show)


def plot_solid(path, dpi, show, *args):
    fig, ax = plt.subplots(figsize=(6.5, 4))
    draw_solid(ax, *args)
    ax.set_title("(c) Solid phase: CSD")
    finish_figure(fig, path, dpi, show)


REPORT_STYLE = {"font.size": 6.5, "axes.titlesize": 7.5, "axes.labelsize": 6.5, "legend.fontsize": 5,
                "xtick.labelsize": 6, "ytick.labelsize": 6, "lines.linewidth": 1.0, "lines.markersize": 2.5}


def plot_report_figure(path, dpi, show, kin_args, liquid_args, solid_args):
    with plt.rc_context(REPORT_STYLE):
        fig, axs = plt.subplots(2, 2, figsize=(7.0, 5.0))
        if kin_args is not None:
            draw_kinetics(axs[0, 0], *kin_args)
        else:
            axs[0, 0].text(0.5, 0.5, "no kinetic data", ha="center", va="center", transform=axs[0, 0].transAxes)
        draw_liquid(axs[0, 1], *liquid_args)
        draw_solid(axs[1, 0], *solid_args)
        axd = axs[1, 1]
        axd.text(0.5, 0.5, "(d) reserved:\nparametric study (T, c0)", ha="center", va="center",
                 color="gray", transform=axd.transAxes)
        axd.set_xticks([])
        axd.set_yticks([])
        for ax, title in zip(axs.flat, ("(a) Kinetics", "(b) Liquid phase", "(c) Solid phase", "(d)")):
            ax.set_title(title)
        finish_figure(fig, path, dpi, show)


# ============================================================ verification
def trapezoid(y, x):
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x)))


G_TEST = 2.0e-3
C0_NUCLEATION_TEST = 16.0


def run_advection(base, limiter):
    p = get_params(base, numerics={"limiter": limiter})
    r = simulate(p, kinetics=ConstantKinetics(G_TEST, 0.0), mass_balance=False)
    return r, p


def check_1_analytical(base, limiter="van_leer"):
    r, p = run_advection(base, limiter)
    s = p["seed"]
    shift = G_TEST * r.t[-1]
    shape0 = np.diff(ndtr((r.edges - s["L_mean"]) / s["L_std"])) / r.dL
    shape_t = np.diff(ndtr((r.edges - shift - s["L_mean"]) / s["L_std"])) / r.dL
    scale = r.n[0].sum() / shape0.sum()
    exact = shape_t * scale
    err = np.sqrt(np.sum((r.n[-1] - exact) ** 2) * r.dL) / np.sqrt(np.sum(exact**2) * r.dL)
    return err


def check_2_mass_no_nucleation(base):
    r = simulate(get_params(base, kinetics={"A": 0.0}))
    M = r.total_mass()
    return np.max(np.abs(M - M[0])) / M[0]


def check_3_reference(base):
    r = simulate(get_params(base))
    M = r.total_mass()
    return {
        "n_min": r.n.min(),
        "n_max": r.n.max(),
        "S_min": r.S.min(),
        "mass_err": np.max(np.abs(M - M[0])) / M[0],
    }


def check_4_peak(base):
    out = {}
    for lim in ("upwind", "van_leer", "koren"):
        r, _ = run_advection(base, lim)
        out[lim] = r.n[-1].max() / r.n[0].max()
    return out


def check_5_grid(base):
    res = {}
    for dL in (2.0, 1.0):
        r = simulate(get_params(base, numerics={"dL": dL}))
        mu = r.moments(4)[:, -1]
        res[dL] = {"L10": mu[1] / mu[0], "L43": mu[4] / mu[3], "c_end": r.c[-1]}
    rel = {k: abs(res[2.0][k] - res[1.0][k]) / res[1.0][k] for k in res[1.0]}
    return res, rel


def check_6_number(base):
    p = get_params(base, operating={"c0": C0_NUCLEATION_TEST})
    t = log_time_grid(1.0e-4, p["numerics"]["t_max"], 5000)
    r = simulate(p, t_eval=t)
    mu0 = r.moments(0)[0]
    d_mu0 = mu0[-1] - mu0[0] + r.N_out[-1]
    int_J_state = r.N_nucleated[-1]
    int_J_trap = trapezoid(r.J, r.t)
    testable = int_J_state > 1e-6 * mu0[0]
    return {
        "c0": C0_NUCLEATION_TEST,
        "S0": r.S[0],
        "testable": testable,
        "d_mu0": d_mu0,
        "int_J": int_J_state,
        "rel_err_state": abs(d_mu0 - int_J_state) / int_J_state if testable else float("nan"),
        "rel_err_trapz": abs(d_mu0 - int_J_trap) / int_J_trap if testable else float("nan"),
    }


def compare_pbe_mom(res, pp, mom):
    pairs = {"c": (res.c, mom["c"]), "mu0": (pp["mu"][0], mom["mu"][0]), "mu3": (pp["mu"][3], mom["mu"][3]),
             "L10": (pp["mean_L"], mom["L10"]), "L43": (pp["L43"], mom["L43"])}
    return {k: float(np.max(np.abs(a - b) / np.abs(b))) for k, (a, b) in pairs.items()}


def check_7_mom(base):
    out = {}
    for c0 in (base["operating"]["c0"], C0_NUCLEATION_TEST):
        p = get_params(base, operating={"c0": c0})
        r = simulate(p)
        out[c0] = compare_pbe_mom(r, postprocess(r, p), simulate_mom(p, r.t))
        out[c0]["N_out"] = float(r.N_out[-1])
    return out


def run_verification(base=None):
    if base is None:
        base = get_params()
    print(f"(G model: {G_MODEL_LABELS[base['kinetics']['G_model']]})")
    num, seed = base["numerics"], base["seed"]
    shift = G_TEST * num["t_max"]
    print(f"(1),(4) test case: pure advection, G = {G_TEST:g} um/s for {format_time(num['t_max'])}, J = 0, c fixed; "
          f"shift = {shift:.1f} um = {shift / num['dL']:.1f} cells, seed std = {seed['L_std'] / num['dL']:.0f} cells")
    for lim in ("van_leer", "koren", "upwind"):
        print(f"(1) rel. L2 error vs analytical [{lim}]: {check_1_analytical(base, lim):.3e}")
    print(f"(2) mass conservation, J = 0: {check_2_mass_no_nucleation(base):.3e}")
    c3 = check_3_reference(base)
    print(f"(3) reference: n_min = {c3['n_min']:.3e} (n_max = {c3['n_max']:.3e}), "
          f"S_min = {c3['S_min']:.4f}, mass error = {c3['mass_err']:.3e}")
    c4 = check_4_peak(base)
    print("(4) peak ratio n_max(t_max)/n_max(0): "
          + ", ".join(f"{k} = {v:.3f}" for k, v in c4.items()))
    res, rel = check_5_grid(base)
    for k in ("L10", "L43", "c_end"):
        print(f"(5) {k}: dL=2 -> {res[2.0][k]:.5f}, dL=1 -> {res[1.0][k]:.5f}, rel. diff = {rel[k]:.2e}")
    c6 = check_6_number(base)
    print(f"(6) c0 = {c6['c0']} g/kg (S0 = {c6['S0']:.3f}): mu0 increase = {c6['d_mu0']:.6e}, "
          f"int J dt = {c6['int_J']:.6e}")
    if c6["testable"]:
        print(f"    rel. err = {c6['rel_err_state']:.2e} (trapezoid check {c6['rel_err_trapz']:.2e})")
    else:
        print("    NOT TESTABLE: nucleation negligible at this c0 -> raise C0_NUCLEATION_TEST")
    c7 = check_7_mom(base)
    for c0, d in c7.items():
        print(f"(7) PBE vs MoM, c0 = {c0:g} g/kg: max rel. diff "
              + ", ".join(f"{k} = {v:.2e}" for k, v in d.items() if k != "N_out")
              + f"  (crystals past L_max: {d['N_out']:.3g})")


# ============================================================ main workflow
def save_results(path, res, pp, params):
    p_kin = params["kinetics"]
    np.savez(path, t=res.t, L=res.L, n=res.n, c=res.c, c_star=res.c_star, S=res.S,
             G=res.G, J=res.J, mu=pp["mu"][:4], N_nucleated=res.N_nucleated,
             mean_L=pp["mean_L"], std_L=pp["std_L"], L43=pp["L43"], m=pp["m"], yield_=pp["yield"],
             G_model=p_kin["G_model"],
             kinetics=np.array([p_kin[k] for k in ("k1", "k2", "kg", "C_bs", "A", "B")]))


def main(params=None):
    if params is None:
        params = get_params()
    out = params["output"]
    an = params["analysis"]
    out_dir = resolve_output_dir(out["fig_dir"])
    os.makedirs(out_dir, exist_ok=True)
    print(f"output folder: {out_dir}\n")

    print("=== STEP 0: kinetic data ===")
    csv = find_file(params["data"]["kinetic_csv"])
    fit = None
    kin_args = None
    if csv is None:
        print(f"WARNING: '{params['data']['kinetic_csv']}' not found -> fallback kinetics in PARAMS, no figure (a)")
    else:
        data = load_kinetic_data(csv)
        print("\n=== STEP 1: kinetic parameter estimation ===")
        fit = fit_kinetics(data["S"], data["G"], data["J"],
                           params["data"]["G_fit_space"], params["data"]["G_fit_S_max"])
        params["kinetics"].update({k: fit[k] for k in ("k1", "k2", "kg", "C_bs", "A", "B")})
        print_fit(fit)
        S_ref = params["operating"]["c0"] / solubility(params["operating"]["T"], params["solubility"])
        S_on = nucleation_onset_S(fit["A"], fit["B"], an["J_significant"])
        G_on = growth_model(np.array([S_on]), params["kinetics"])[0]
        print(f"nucleation becomes significant (J = {an['J_significant']:g} #/(kg s)) at S = {S_on:.3f}; "
              f"G there = {G_on:.3g} um/s ({G_MODEL_LABELS[params['kinetics']['G_model']]}); "
              f"reference S0 = {S_ref:.3f}")
        kin_args = (data, params["kinetics"], params["data"]["G_fit_S_max"], S_ref, S_on, an["J_significant"])
        plot_kinetics(os.path.join(out_dir, "fig_a_kinetics.png"), out["dpi"], out["show"], *kin_args)

    main_model = params["kinetics"]["G_model"]
    print(f"\n=== STEP 2-3: reference simulation (main G model: {G_MODEL_LABELS[main_model]}) ===")
    num = params["numerics"]
    t_eval = log_time_grid(num["t_first"], num["t_max"], num["n_out"])
    extra_times = [an["t_batch"]] + (an["snapshot_times"] or [])
    t_eval = np.union1d(t_eval, [t for t in extra_times if 0.0 <= t <= num["t_max"]])
    res = simulate(params, t_eval=t_eval)
    print(f"solve_ivp: {res.sol.message} (nfev = {res.sol.nfev})")
    pp = postprocess(res, params)
    sm = summarize(res, params, pp)
    mom = simulate_mom(params, res.t)

    res_alt = pp_alt = sm_alt = None
    alt_model = other_G_model(main_model)
    if an["sensitivity"]:
        p_alt = get_params(params, kinetics={"G_model": alt_model})
        res_alt = simulate(p_alt, t_eval=t_eval)
        pp_alt = postprocess(res_alt, p_alt)
        sm_alt = summarize(res_alt, p_alt, pp_alt)
        print(f"sensitivity run ({G_MODEL_LABELS[alt_model]} G): {res_alt.sol.message}")

    print("\n=== STEP 4: post-processing (main) ===")
    print_summary(sm)
    liquid_args = (res, pp, res_alt, pp_alt, G_MODEL_LABELS[alt_model], mom)
    plot_liquid(os.path.join(out_dir, "fig_b_liquid.png"), out["dpi"], out["show"], *liquid_args)
    times = an["snapshot_times"]
    if times is None:
        times = snapshot_times_from_yield(res.t, pp["yield"], an["snapshot_yields"])
    solid_args = (res, pp, times)
    plot_solid(os.path.join(out_dir, "fig_c_solid.png"), out["dpi"], out["show"], *solid_args)
    plot_report_figure(os.path.join(out_dir, "fig_report.png"), max(out["dpi"], 300), out["show"],
                       kin_args, (res, pp, None, None, None, mom), solid_args)
    save_results(os.path.join(out_dir, out["npz"]), res, pp, params)
    saved = [out["npz"], "fig_a_kinetics.png", "fig_b_liquid.png", "fig_c_solid.png", "fig_report.png"]
    if kin_args is None:
        saved.remove("fig_a_kinetics.png")

    if sm_alt is not None:
        print(f"\n=== Sensitivity: main ({G_MODEL_LABELS[main_model]}) vs {G_MODEL_LABELS[alt_model]} G ===")
        print_comparison(sm, sm_alt)
        print(f"sensitivity mass balance: max |solute lost - crystal gain| = {sm_alt['mass_balance_err_max']:.2e} g")
        save_results(os.path.join(out_dir, out["npz_sensitivity"]), res_alt, pp_alt, p_alt)
        saved.append(out["npz_sensitivity"])
    print(f"\nsaved in {out_dir}: {', '.join(saved)}")

    print("\n=== Verification ===")
    run_verification(params)
    return {"params": params, "fit": fit, "result": res, "post": pp, "summary": sm,
            "result_sensitivity": res_alt, "post_sensitivity": pp_alt, "summary_sensitivity": sm_alt}


if __name__ == "__main__":
    main()
