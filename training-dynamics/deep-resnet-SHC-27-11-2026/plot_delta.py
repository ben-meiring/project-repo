"""Area-normalize the late SHC peak and plot all four initialization scales."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
SCALES = [.1, .046415888336, .0215443469, .01]
LR = .00025

def main():
    fig, ax = plt.subplots(figsize=(7.4, 4.02), layout="constrained")
    summary = []
    for sigma, color in zip(SCALES, ["#2474ac", "#d17b26", "#8f5d9f", "#27856e"]):
        with np.load(ROOT / "runs" / f"crescents_s{sigma:g}_lr{LR:g}.npz") as run:
            t, S = run["shc_time"], run["shc"]
        i = np.argmax(np.where(t > 150, S, 0))
        plateau = np.flatnonzero((t > 200) & (t < t[i] - 50))
        j = plateau[np.argmin(S[plateau])]
        # Integrate only the late transition, from the preceding plateau minimum.
        area = np.trapezoid(S[j:], t[j:])
        density = S[j:] / area
        centered = t[j:] - t[i]
        ax.plot(centered, density, lw=2, color=color, label=fr"$\sigma={sigma:.3g}$")
        m = np.abs(centered) <= 60
        summary.append(dict(sigma=sigma, peak=float(t[i]), start=float(t[j]),
                            area=float(area), height=float(S[i]/area),
                            mass60=float(np.trapezoid(density[m], centered[m]))))
    ax.set(xlim=(-60,60), ylim=(0,.16), xlabel=r"Centered training time $\tau-\tau_*(\sigma)$",
           ylabel="Late SHC / integrated late SHC", title="Centered, area-normalized late SHC")
    ax.axvline(0, color=".7", ls="--", lw=1)
    ax.grid(alpha=.2); ax.legend(frameon=False, loc="upper left")
    (ROOT/"figures").mkdir(exist_ok=True)
    fig.savefig(ROOT/"figures"/"conjecture_delta_plot.svg")
    plt.close(fig)
    (ROOT/"results").mkdir(exist_ok=True)
    (ROOT/"results"/"delta_summary.json").write_text(json.dumps(summary, indent=2)+"\n")

if __name__ == "__main__":
    main()
