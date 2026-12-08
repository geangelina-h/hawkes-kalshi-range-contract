"""
Black-Scholes + Hawkes jumps for a ladder of range contracts (Kalshi BTC, weekly and year-end).

dS/S = (b - kappa*lam_t) dt + sigma dW + (e^Q - 1) dN          kappa = E[e^Q] - 1
dlam = beta (lam_inf - lam) dt + alpha dN                        alpha/beta < 1

Two independent ways to price the same model:
  ladder_mc    : simulate only the jumps, then use the Black-Scholes range formula on each path (how we explain it)
  ladder_exact : characteristic function + Fourier (COS) inversion, no simulation noise (how we calibrate)
"""
import json, os
from dataclasses import dataclass
import numpy as np, pandas as pd
from scipy.special import ndtr
from scipy.optimize import minimize, minimize_scalar

HERE = os.path.dirname(os.path.abspath(__file__)); DATA = os.path.join(HERE, "data")
KALSHI_APY = 0.035                       # interest Kalshi pays on open positions (Nov 2026)

# ------------------------------------------------------------------ data
@dataclass
class Snapshot:
    date: str; horizon: str; role: str; S0: float; T: float; r: float
    edges: np.ndarray; mid: np.ndarray; bid: np.ndarray; ask: np.ndarray; labels: list
    @property
    def disc(self): return np.exp(-(self.r - KALSHI_APY) * self.T)      # net funding rate r - 3.5%
    @property
    def centre(self):                                                    # bucket midpoint within 25% of spot
        hi = np.where(np.isinf(self.edges[1:]), 1e9, self.edges[1:]); c = (self.edges[:-1] + hi) / 2 / self.S0
        return (c > 0.75) & (c < 1.25)

def load_snapshots():
    meta = json.load(open(os.path.join(DATA, "snapshots.json"))); out = {}
    for d, v in meta.items():
        t = pd.read_csv(os.path.join(DATA, v["file"]))
        lo = [0.0 if k == "less" else round(float(x) + (0.01 if k == "greater" else 0)) for k, x in zip(t["type"], t["lower"])]
        t = t.assign(lo=lo).sort_values("lo"); lo = t["lo"].values.astype(float)
        lab = ["< $20k"] + [f"${int(x/1000)}k–{int(x/1000)+5}k" for x in lo[1:-1]] + ["> $150k"]
        out[d] = Snapshot(d, v["horizon"], v["role"], v["S0"], v["T_years"], v["r"], np.r_[lo, np.inf],
                          t["mid"].values, t["yes_bid"].values, t["yes_ask"].values, lab)
    return out

def _ladder(g, name, normalise):
    g = g.sort_values("lower"); m = (g.bid + g.ask).values/2; e = np.r_[g.lower.values.astype(float), np.inf]
    lab = [f"< ${e[1]/1000:g}k"] + [f"${x/1000:g}k" for x in e[1:-2]] + [f"> ${e[-2]/1000:g}k"]
    f = m.sum() if normalise else 1.0; f0 = g.iloc[0]
    return Snapshot(f0.stand_utc[:10], name, "", float(f0.S0), float(f0.T_years), float(f0.r), e, m/f, g.bid.values/f, g.ask.values/f, lab)

def load_weekly(days=5, normalise=True):
    """One Snapshot per settled weekly contract, `days` days before expiry (6.5, 5, 3 or 1), plus the winning bucket.
    The minimum quote is 1 cent, so 50 mid prices add up to about 1.15; normalise=True scales them to add up to 1."""
    d = pd.read_csv(os.path.join(DATA, "kalshi_weekly.csv")); out = []
    for _, g in d[d.days_left == days].groupby("contract"):
        g = g.sort_values("lower"); s = _ladder(g, "1 week", normalise); s.role = g.contract.iloc[0]
        out.append(dict(s=s, time=pd.Timestamp(g.stand_utc.iloc[0], tz="UTC"), win=int(np.argmax(g.won.values)), settle=float(g.settle.iloc[0]), raw_sum=float((g.bid+g.ask).sum()/2), spread=float((g.ask-g.bid).mean())))
    return sorted(out, key=lambda x: x["time"])

def load_yearend(every_day=False):
    """The year-end contract, once a month from March to November (first good day on or after the 15th), or on every day with 28 quotes."""
    d = pd.read_csv(os.path.join(DATA, "kalshi_yearend_daily.csv" if every_day else "kalshi_yearend_monthly.csv"))
    return [dict(s=_ladder(g, "year-end", False), time=pd.Timestamp(t, tz="UTC")) for t, g in d.groupby("stand_utc")]

def score(p, s):
    e = (p - s.mid) * 100; c = s.centre
    return dict(rmse=np.sqrt((e**2).mean()), centre=np.sqrt((e[c]**2).mean()), tails=np.sqrt((e[~c]**2).mean()),
                inside=int(((p >= s.bid) & (p <= s.ask)).sum()))

# ------------------------------------------------------------------ jump sizes (log jump Q)
@dataclass
class Jumps:
    mean: float; sd: float; kind: str = "uniform"                         # "uniform" = professor's slides
    @property
    def a(self): return self.mean - np.sqrt(3) * self.sd
    @property
    def b(self): return self.mean + np.sqrt(3) * self.sd
    def cf(self, u):                                                      # E[e^{iuQ}]
        u = np.asarray(u, complex)
        if self.kind == "normal" or self.sd == 0: return np.exp(1j*u*self.mean - 0.5*(u*self.sd)**2)
        h = np.sqrt(3) * self.sd * u; return np.exp(1j*u*self.mean) * np.where(np.abs(h) < 1e-12, 1.0, np.sin(h) / np.where(np.abs(h) < 1e-12, 1, h))
    @property
    def kappa(self): return float(self.cf(-1j).real - 1)
    def sample(self, rng, n): return rng.uniform(self.a, self.b, n) if self.kind == "uniform" else rng.normal(self.mean, self.sd, n)

# ------------------------------------------------------------------ Hawkes
@dataclass
class Hawkes:
    lam_inf: float; alpha: float; beta: float; lam0: float
    @classmethod
    def from_rate(cls, rate, n, beta, lam0=None):
        """rate = long-run jumps per year, n = alpha/beta. Starting at the long-run rate makes the
        expected number of jumps rate*T for EVERY n, so changing n changes clustering and nothing else."""
        return cls(rate * (1 - n), n * beta, beta, rate if lam0 is None else lam0)
    def mean_jumps(self, T):
        k = self.beta - self.alpha; bar = self.beta * self.lam_inf / k
        return bar * T + (self.lam0 - bar) * (1 - np.exp(-k * T)) / k

def simulate(h, T, n, rng):
    """Ogata thinning. Returns number of jumps N and integrated intensity Lambda for each path."""
    t = np.zeros(n); ex = np.full(n, float(h.lam0 - h.lam_inf)); N = np.zeros(n, int); acc = np.zeros(n); live = np.arange(n)
    while live.size:
        M = h.lam_inf + np.maximum(ex[live], 0); E = np.where(M > 0, rng.exponential(1, live.size) / np.where(M > 0, M, 1), np.inf)
        keep = t[live] + E <= T; live, E, M = live[keep], E[keep], M[keep]
        t[live] += E; ex[live] *= np.exp(-h.beta * E)
        hit = live[rng.random(live.size) * M < h.lam_inf + ex[live]]
        N[hit] += 1; acc[hit] += 1 - np.exp(-h.beta * (T - t[hit])); ex[hit] += h.alpha
    return N, h.lam_inf*T + (h.lam0 - h.lam_inf)*(1 - np.exp(-h.beta*T))/h.beta + h.alpha/h.beta*acc

# ------------------------------------------------------------------ prices of the whole ladder
def _lnK(s): return np.log(np.where(s.edges > 0, s.edges, 1e-300))

def ladder_bs(s, sigma):
    """Professor's range formula: e^{-rT}[N(d2(K1)) - N(d2(K2))] for every bucket."""
    z = (_lnK(s) - np.log(s.S0) - (s.r - sigma**2/2)*s.T) / (sigma*np.sqrt(s.T))
    return s.disc * np.diff(ndtr(z))

def ladder_mc(s, sigma, h, J, n=200_000, seed=1):
    rng = np.random.default_rng(seed); N, Lam = simulate(h, s.T, n, rng)
    Sq = np.bincount(np.repeat(np.arange(n), N), weights=J.sample(rng, N.sum()), minlength=n)
    mu = np.log(s.S0) + (s.r - sigma**2/2)*s.T - J.kappa*Lam + Sq          # mean of ln S_T given the jumps
    P = np.diff(ndtr((_lnK(s)[None] - mu[:, None]) / (sigma*np.sqrt(s.T))), axis=1)
    return s.disc * P.mean(0), s.disc * P.std(0) / np.sqrt(n)

def ladder_exact(s, sigma, h, J, n_cos=1024):
    """E[e^{iu(sum Q - kappa Lambda)}] = exp(A + B lam0), with B' = -beta B + cf_Q(u) e^{alpha B} - 1 - iu kappa, A' = beta lam_inf B."""
    var = sigma**2*s.T + h.mean_jumps(s.T)*(J.sd**2 + J.mean**2/(1 - h.alpha/h.beta)**2); w = 14*np.sqrt(var)
    a, b = -w, w; u = np.arange(n_cos)*np.pi/(b - a); f = J.cf(u); k = J.kappa
    steps = int(max(80, np.ceil(3*h.beta*s.T))); dt = s.T/steps; A = np.zeros(n_cos, complex); B = np.zeros(n_cos, complex)
    g = lambda B: -h.beta*B + f*np.exp(h.alpha*B) - 1 - 1j*u*k
    for _ in range(steps):
        k1 = g(B); k2 = g(B + dt/2*k1); k3 = g(B + dt/2*k2); k4 = g(B + dt*k3)
        A += h.beta*h.lam_inf*(dt*B + dt**2/6*(k1 + k2 + k3)); B += dt/6*(k1 + 2*k2 + 2*k3 + k4)
    phi = np.exp(1j*u*(s.r - sigma**2/2)*s.T - 0.5*(u*sigma)**2*s.T + A + B*h.lam0)
    c = 2/(b - a)*np.real(phi*np.exp(-1j*u*a)); c[0] /= 2
    x = np.clip(_lnK(s) - np.log(s.S0), a, b)[:, None]
    F = c[0]*(x[:, 0] - a) + (c[1:]*np.sin(u[1:]*(x - a))/u[1:]).sum(1)
    return s.disc * np.diff(F)

def ladder_merton(s, sigma, lam, J, kmax=80):
    """alpha = 0: professor's series sum_k p_k(lam T) E[BS | k jumps], for normal jumps (sum of k jumps is normal)."""
    assert J.kind == "normal"; out = 0; p = np.exp(-lam*s.T)
    for k in range(kmax):
        sd = np.sqrt(sigma**2*s.T + k*J.sd**2); mu = np.log(s.S0) + (s.r - sigma**2/2)*s.T - J.kappa*lam*s.T + k*J.mean
        out = out + p*np.diff(ndtr((_lnK(s) - mu)/sd)); p *= lam*s.T/(k + 1)
    return s.disc*out

# ------------------------------------------------------------------ calibration
def fit_bs(s): return minimize_scalar(lambda v: score(ladder_bs(s, v), s)["rmse"], bounds=(.05, 2), method="bounded").x

def fit_jump_model(s, n, beta, J, sig_min=0.05):
    """Two fitted parameters: diffusion vol sigma and long-run jump rate. n=0 is Poisson. Jump mean, sd, beta are OURS."""
    best = None
    def f(x):
        sg, rate = np.exp(x); pen = 0
        if sg < sig_min: pen = (np.log(sig_min) - x[0])*5; sg = sig_min
        return score(ladder_exact(s, sg, Hawkes.from_rate(rate, n, beta), J, 512), s)["rmse"] + pen
    for x0 in [(.35, 12), (.2, 40), (.45, 5)]:
        r = minimize(f, np.log(x0), method="Nelder-Mead", options=dict(xatol=1e-3, fatol=1e-5, maxiter=200))
        if best is None or r.fun < best.fun: best = r
    sg, rate = np.exp(best.x); return max(sg, sig_min), rate

# ------------------------------------------------------------------ BTC history
def btc_returns(before):
    d = pd.read_csv(os.path.join(DATA, "btc_usd_daily_coinbase.csv"), parse_dates=["time_utc"])
    d = d[d["time_utc"] < pd.Timestamp(before, tz="UTC")].reset_index(drop=True); d["r"] = np.log(d["close"]).diff(); return d.dropna().reset_index(drop=True)

def find_jumps(d, c=3.0, win=30):
    """Jump day: |return| > c x local daily vol (bipower variation of the previous 30 days, not distorted by jumps)."""
    a = d["r"].abs(); d = d.assign(vol=np.sqrt(np.pi/2*(a*a.shift(1)).rolling(win).mean().shift(1))).dropna().reset_index(drop=True)
    d["jump"] = d["r"].abs() > c*d["vol"]; return d

def jump_times(d):
    t = (d["time_utc"] - d["time_utc"].iloc[0]).dt.total_seconds().values/(365*86400); return t[d["jump"].values], t[-1] + 1/365

def extra_rate(d, now, n, beta):
    """How much the jumps so far still raise the jump rate at time `now`: alpha * sum of exp(-beta * age).
    Days end at midnight UTC; a jump is placed at the middle of its day."""
    age = (now - (d.time_utc[d.jump] + pd.Timedelta(hours=12))).dt.total_seconds().values/(365*86400)
    return n*beta*np.exp(-beta*age[age > 0]).sum()

def loglik(lam, n, beta, t, T):
    A, ll, prev = 0.0, 0.0, None
    for x in t:
        if prev is not None: A = np.exp(-beta*(x - prev))*(1 + A)
        ll += np.log(lam + n*beta*A); prev = x
    return ll - lam*T - n*np.sum(1 - np.exp(-beta*(T - t)))

def fit_hawkes(t, T, beta=None, n=None):
    """Maximum likelihood; pass beta or n to hold it fixed (profile likelihood)."""
    if n == 0: lam = len(t)/T; return dict(lam_inf=lam, n=0.0, beta=np.nan, ll=len(t)*np.log(lam) - len(t))
    def unpack(x):
        x = list(x); lam = np.exp(x.pop(0)); nn = n if n is not None else 1/(1 + np.exp(-x.pop(0))); bb = beta if beta is not None else np.exp(x.pop(0)); return lam, nn, bb
    best = None
    for b0 in (30, 100, 200):
        x0 = [np.log(10)] + ([-1.0] if n is None else []) + ([np.log(b0)] if beta is None else [])
        r = minimize(lambda x: -loglik(*unpack(x), t, T), x0, method="Nelder-Mead", options=dict(maxiter=3000, xatol=1e-6, fatol=1e-8))
        if best is None or r.fun < best.fun: best = r
    lam, nn, bb = unpack(best.x); return dict(lam_inf=lam, n=nn, beta=bb, ll=-best.fun)
