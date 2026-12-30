"""One-hour vibration forecasts for IMS test 2, bearing 1."""
import csv
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import cholesky, solve_triangular, toeplitz
from scipy.optimize import minimize_scalar

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
URL = ("https://raw.githubusercontent.com/aadil619261/Predictive-Maintenance-NASA-Bearing/"
       "72a416dc6efdeb7c8123efee73a3e82802041a22/bearing_features.csv")
SHA = "88e1d925a00eba8e5a7c566f4ede1b7b602980f39f587c7dd298f7c282f4408c"
STEPS, DRAWS, SEED = 6, 10000, 20261230


def observations():
    path = ROOT / "data/bearing_features.csv"
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        with urlopen(URL, timeout=45) as response:
            raw = response.read()
        if hashlib.sha256(raw).hexdigest() != SHA:
            raise ValueError("Unexpected source file")
        path.write_bytes(raw)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError("CSV differs from the reference version")
    a = np.genfromtxt(path, delimiter=",", skip_header=1, dtype=str)
    dates = a[:, 0].astype("datetime64[s]")
    rms = a[:, 1:5].astype(float)
    if len(a) != 984 or not np.all(np.diff(dates) == np.timedelta64(10, "m")):
        raise ValueError("Irregular observations")
    if not np.isfinite(rms).all() or (rms <= 0).any():
        raise ValueError("Invalid vibration value")
    # All four channels collapse simultaneously at the last two timestamps.
    low = (rms < .1 * np.median(rms[:144], axis=0)).all(axis=1)
    if not np.array_equal(np.flatnonzero(low), [982, 983]):
        raise ValueError("Check low-signal periods")
    return dates[:-2], rms[:-2, 0]


def factor(n, h):
    """Cholesky factor of fractional Gaussian noise at unit spacing."""
    k = np.arange(n, dtype=float)
    r = ((k + 1)**(2*h) + abs(k - 1)**(2*h) - 2*k**(2*h)) / 2
    return cholesky(toeplitz(r), lower=True)


def fit(x, fixed=None):
    d = np.diff(x)

    def profile(h):
        L = factor(len(d), h)
        y, u = solve_triangular(L, np.column_stack((d, np.ones_like(d))), lower=True).T
        mu = (u @ y) / (u @ u)
        sigma = np.sqrt(np.mean((y - mu*u)**2))
        loss = len(d)*np.log(sigma) + np.log(L.diagonal()).sum()
        return float(loss), float(mu), float(sigma)

    if fixed is None:
        result = minimize_scalar(lambda h: profile(h)[0], bounds=(.001, .999),
                                 method="bounded", options={"xatol": 1e-7})
        if not result.success:
            raise RuntimeError(result.message)
        fixed = float(result.x)
    _, mu, sigma = profile(fixed)
    return dict(H=fixed, mu=mu, sigma=sigma)


def forecast(x, origins, params, z):
    """Triangular whitening uses only increments available at each origin."""
    mu, sigma = params["mu"], params["sigma"]
    L = factor(len(x)-1, params["H"]) * sigma
    innovations = solve_triangular(L, np.diff(x)-mu, lower=True)
    rows = []
    for i in origins:
        block = L[i:i+STEPS]
        mean = x[i] + np.cumsum(mu + block[:, :i] @ innovations[:i])
        root = block[:, i:i+STEPS].cumsum(axis=0)
        paths = mean + z @ root.T
        risk = (paths.max(axis=1) >= 1).mean()
        radius = 1.959964 * np.linalg.norm(root[-1])
        rows.append([mean[-1], mean[-1]-radius, mean[-1]+radius, risk])
    return np.array(rows)


def plot(x, split, origins, pred):
    t = np.arange(len(x))/6
    fig, (ax, zoom) = plt.subplots(2, 1, figsize=(11, 6), layout="constrained")
    for a in (ax, zoom):
        a.spines[["right", "top", "left"]].set_visible(False)
        a.grid(axis="y", color="#dce3eb")
        a.axhline(1, ls="--", color="#b6441e", label="Seuil expérimental")
        a.set_ylabel("Indice X")
        a.set_xlabel("Heures depuis le début de l’essai")
    ax.axvspan(t[split], t[-1], color="#e5f3f3", label="Test")
    ax.plot(t, x, color="#183657", lw=1.3, label="Mesures")
    ax.set_title("Roulement 1   /   Évolution des vibrations", loc="left", weight="bold")
    ax.legend(ncol=3, frameon=False, loc="upper left")
    end = origins + STEPS
    zoom.plot(t[split-1:], x[split-1:], color="#183657", label="Mesures")
    zoom.plot(t[end], pred[:, 0], color="#008478", label="Prévision à 1 h")
    zoom.set(xlim=(t[split-1], t[split-1]+24), ylim=(0, 1.65))
    zoom.set_title("Début du test   /   Le modèle réagit après la première hausse", loc="left", weight="bold")
    zoom.legend(ncol=3, frameon=False, loc="lower left")
    fig.savefig(OUT / "vibrations.png", dpi=145)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    dates, rms = observations()
    split = int(.7 * len(rms))
    threshold = 2 * np.median(rms[:144])
    x = (rms - rms[0]) / (threshold - rms[0])
    origins = np.arange(split-1, len(x)-STEPS)
    target = x[origins+STEPS]
    events = np.array([max(x[i+1:i+1+STEPS]) >= 1 for i in origins])
    below = x[origins] < 1
    z = np.random.default_rng(SEED).standard_normal((DRAWS, STEPS))
    summary = dict(A0=rms[0], threshold=threshold, train=split, test=len(x)-split,
                   first_alert=str(dates[np.flatnonzero(x >= 1)[0]]),
                   forecasts=len(origins), below=int(below.sum()),
                   positive_below=int(events[below].sum()))
    cols = dict(origin=dates[origins], current=x[origins], actual_1h=target,
                hit_1h=events.astype(int))
    for name, h in [("mbf", None), ("brownian", .5), ("persistence", None)]:
        if name == "persistence":
            stats = {}
            point, risk = x[origins], (~below).astype(float)
        else:
            stats = fit(x[:split], h)
            pred = forecast(x, origins, stats, z)
            point, lo, hi, risk = pred.T
            cols[name+"_lo"], cols[name+"_hi"] = lo, hi
            stats["coverage95"] = np.mean((lo <= target) & (target <= hi))
            if name == "mbf":
                plot(x, split, origins, pred)
        cols[name+"_mean"], cols[name+"_risk"] = point, risk
        stats["MAE"] = np.mean(abs(point-target))
        stats["Brier_below"] = np.mean((risk[below]-events[below])**2)
        summary[name] = stats
    with (OUT / "forecasts.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(cols)
        writer.writerows(zip(*cols.values()))
    report = json.dumps(summary, indent=2, allow_nan=False)
    (OUT / "summary.json").write_text(report+"\n")
    print(report)


if __name__ == "__main__":
    main()
