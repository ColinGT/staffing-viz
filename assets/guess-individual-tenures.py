"""Make a plausible yearly 'roster' based on 'staffing.csv'

'staffing.csv' contains binned data on experience ranges for a population
of engineers. To generate a better swarm plot, it would help to have
the experience/tenure of each individual engineer.

This script reads the 'staffing' data and uses the "total_years" as
a constraint on how much experience each individual engineer can have.
"""
import numpy as np
import pandas as pd


def sample_constrained_tenures(
    lbs: np.ndarray,
    ubs: np.ndarray,
    target_sum: float,
    rng: np.random.Generator,
    decimals: int = 1,
) -> np.ndarray:
    """Sample values within [lbs, ubs] that sum to target_sum."""
    min_sum, max_sum = lbs.sum(), ubs.sum()
    if not (min_sum <= target_sum <= max_sum):
        raise ValueError(
            f"Target total_years ({target_sum}) is outside feasible bounds "
            f"[{min_sum}, {max_sum}]."
        )

    # 1. Initial uniform draw inside each employee's bin
    vals = rng.uniform(lbs, ubs)

    # 2. Proportionally distribute residual across available slack
    for _ in range(100):
        diff = target_sum - vals.sum()
        if abs(diff) < 1e-9:
            break
        slack = (ubs - vals) if diff > 0 else (vals - lbs)
        total_slack = slack.sum()
        if total_slack <= 0:
            break
        step = min(1.0, abs(diff) / total_slack)
        vals += np.sign(diff) * step * slack

    # 3. Round to target precision while keeping the exact sum inside [lb, ub]
    vals = np.round(vals, decimals)
    tick = 10 ** (-decimals)
    residual_ticks = int(round((target_sum - vals.sum()) / tick))

    if residual_ticks != 0:
        nudge = tick if residual_ticks > 0 else -tick
        for _ in range(abs(residual_ticks)):
            eligible = np.where(
                (vals + nudge <= ubs + 1e-9) & (vals + nudge >= lbs - 1e-9)
            )[0]
            if len(eligible) == 0:
                break
            idx = rng.choice(eligible)
            vals[idx] = np.round(vals[idx] + nudge, decimals)

    return vals


csv = "staffing.csv"
df = pd.read_csv(csv, skipinitialspace=True, comment="#")
mask = df["experience"].apply(lambda s: str(s)[0].isdigit())
ex = df[mask]
ex["lb"] = ex["experience"].apply(
    lambda s: int(str(s).split("-")[0]))
ex["ub"] = ex["experience"].apply(
    lambda s: int(str(s).split("-")[1]))

hc_row = df[df["experience"] == "head_count"].iloc[0]
ty_row = df[df["experience"] == "total_years"].iloc[0]

rng = np.random.default_rng(seed=42)
records = []

for col in df.columns:
    if "-" not in col:
        continue
    hc, ty = int(hc_row[col]), int(ty_row[col])
    counts = ex[col].astype(int).to_numpy()
    assert counts.sum() == hc, \
        f"headcount mismatch for {col}"

    # Expand bin counts into per-employee lower and upper bound arrays
    lbs = np.repeat(ex["lb"].to_numpy(), counts)
    ubs = np.repeat(ex["ub"].to_numpy(), counts)

    tenures = sample_constrained_tenures(lbs, ubs, ty, rng, decimals=1)
    records.extend({"date": col, "tenure": float(t)} for t in tenures)

roster = pd.DataFrame(records)
roster.to_csv("individual-tenures.csv", index=False)

# Quick sanity check against original constraints
summary = roster.groupby("date", sort=False)["tenure"].agg(
    head_count="count", total_years="sum", min="min", max="max"
)
print(summary)
