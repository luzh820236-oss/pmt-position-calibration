"""Fit an axis-aligned ellipse to the PMT coordinates in the paper appendix."""
from pathlib import Path
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[1]


def main():
    data = np.loadtxt(ROOT / "data" / "pmt_coordinates.csv", delimiter=",", skiprows=1, encoding="utf-8-sig")
    x, y = data.T

    def residual(params):
        x0, y0, a, b = params
        return ((x - x0) / a) ** 2 + ((y - y0) / b) ** 2 - 1

    fit = least_squares(residual, [0, 0, 20, 20], bounds=([-50, -50, 1, 1], [50, 50, 50, 50]))
    if not fit.success:
        raise RuntimeError(fit.message)
    x0, y0, a, b = fit.x
    ssr = float(np.sum(fit.fun ** 2))
    output = {"n_points": len(x), "x0": float(x0), "y0": float(y0), "a": float(a), "b": float(b), "ssr_algebraic": ssr, "mse_algebraic": ssr / len(x)}
    result_dir = ROOT / "results"
    result_dir.mkdir(exist_ok=True)
    (result_dir / "ellipse_fit.json").write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    theta = np.linspace(0, 2 * np.pi, 1000)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(x0 + a * np.cos(theta), y0 + b * np.sin(theta), color="#ef6c35", lw=2, label="Fitted ellipse")
    ax.scatter(x, y, s=19, color="#1673aa", zorder=3, label="PMT data (50 points)")
    ax.set(xlabel="x (m)", ylabel="y (m)", title="PMT position calibration: ellipse fit")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(result_dir / "ellipse_fit.png", dpi=180)
    plt.close(fig)
    print(json.dumps(output, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

