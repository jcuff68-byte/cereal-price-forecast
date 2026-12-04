"""Generate a synthetic CSV with the same layout as the Kaggle file, so the
pipeline can be tested before the real data is downloaded.

    python scripts/make_sample_data.py              # -> data/sample/cerial_sample.csv
    CEREAL_SOURCE_PATH=data/sample/cerial_sample.csv python -m cerealcast.pipeline

The numbers are fake. Never use this file for results.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def make(start="1992-01", end="2022-06", seed=7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.period_range(start, end, freq="M")
    n = len(dates)
    t = np.arange(n)
    infl = np.clip(2.5 + rng.normal(0, 0.9, n).cumsum() * 0.05, 0, 9)
    cpi = np.cumprod(1 + infl / 100 / 12)
    out = {"Year": dates.year, "Month": dates.month}
    params = {"wheat": (140, 0.06, 0.6), "rice": (260, 0.045, 0.3), "corn": (110, 0.055, 0.8)}
    for name, (base, vol, season_amp) in params.items():
        shocks = np.zeros(n)
        for centre, size in [(195, 0.6), (230, 0.35), (365, 0.5)]:  # ~2008, ~2011, ~2022
            shocks += size * np.exp(-0.5 * ((t - centre) / 6) ** 2)
        walk = rng.normal(0, vol / 2, n).cumsum() * 0.35
        seas = season_amp * 0.05 * np.sin(2 * np.pi * (dates.month - 3) / 12)
        price = base * np.exp(0.0025 * t + walk + seas + shocks)
        out[f"Price_{name}_ton"] = price.round(2)
        out[f"Price_{name}_ton_infl"] = (price * cpi[-1] / cpi).round(2)
    out["Inflation_rate"] = infl.round(2)
    return pd.DataFrame(out)


if __name__ == "__main__":
    dest = ROOT / "data" / "sample" / "cerial_sample.csv"
    dest.parent.mkdir(parents=True, exist_ok=True)
    make().to_csv(dest, index=False)
    print(f"wrote {dest}")
