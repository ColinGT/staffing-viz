"""Load data from the """
from dataclasses import dataclass
from typing import cast
from importlib.resources import as_file, files
import pandas as pd


def _read_csv(filename: str, **kwargs) -> pd.DataFrame:
    resource = files(__package__).joinpath(filename)
    with as_file(resource) as csv_path:
        return pd.read_csv(csv_path, **kwargs)


def load_tenures() -> pd.DataFrame:
    return _read_csv(
        "individual-tenures.csv", skipinitialspace=True, comment="#")


@dataclass(frozen=True, slots=True)
class StaffingData:
    bins: pd.DataFrame        # Columns: experience, lb, ub, Dec-1999, ...
    head_count: pd.Series     # Indexed by date column (int)
    total_years: pd.Series    # Indexed by date column (int)


def load_staffing() -> StaffingData:
    raw = _read_csv("staffing.csv", skipinitialspace=True, comment="#")
    date_cols = [c for c in raw.columns if "-" in c]

    # Separate experience bins from summary rows
    is_bin = raw["experience"].str[0].str.isdigit()
    bins = raw[is_bin].copy()
    bounds = bins["experience"].str.split("-", expand=True).astype(int)
    bins.insert(1, "lb", bounds[0])
    bins.insert(2, "ub", bounds[1])
    bins[date_cols] = bins[date_cols].astype(int)

    summary = raw[~is_bin].set_index("experience")[date_cols].astype(int)

    return StaffingData(
        bins=bins.reset_index(drop=True),
        head_count=cast(pd.Series, summary.loc["head_count"]),
        total_years=cast(pd.Series, summary.loc["total_years"]),
    )
