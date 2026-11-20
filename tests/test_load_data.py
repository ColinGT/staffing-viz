import pandas as pd
import pytest

from visualize.data import load_staffing, load_tenures
from visualize.data.load import StaffingData


@pytest.fixture(scope="module")
def staffing() -> StaffingData:
    return load_staffing()


@pytest.fixture(scope="module")
def tenures() -> pd.DataFrame:
    return load_tenures()


def test_load_staffing_structure(staffing: StaffingData) -> None:
    assert isinstance(staffing, StaffingData)
    assert isinstance(staffing.bins, pd.DataFrame)
    assert isinstance(staffing.head_count, pd.Series)
    assert isinstance(staffing.total_years, pd.Series)

    # Experience bin columns and clean 0-based RangeIndex
    assert {"experience", "lb", "ub"}.issubset(staffing.bins.columns)
    assert list(staffing.bins.index) == list(range(len(staffing.bins)))

    # Lower/upper bounds are integers with strictly positive width
    assert pd.api.types.is_integer_dtype(staffing.bins["lb"])
    assert pd.api.types.is_integer_dtype(staffing.bins["ub"])
    assert (staffing.bins["lb"] >= 0).all()
    assert (staffing.bins["ub"] > staffing.bins["lb"]).all()


def test_staffing_date_columns_align(staffing: StaffingData) -> None:
    date_cols = [c for c in staffing.bins.columns if "-" in c]
    assert len(date_cols) > 0
    assert list(staffing.head_count.index) == date_cols
    assert list(staffing.total_years.index) == date_cols
    assert pd.api.types.is_integer_dtype(staffing.head_count)
    assert pd.api.types.is_integer_dtype(staffing.total_years)


@pytest.mark.parametrize(
    "date_col",
    [c for c in load_staffing().bins.columns if "-" in c],
)
def test_staffing_invariants_per_date(staffing: StaffingData, date_col: str) -> None:
    counts = staffing.bins[date_col]
    hc = staffing.head_count[date_col]
    ty = staffing.total_years[date_col]

    # Non-negative counts summing to reported head_count
    assert (counts >= 0).all()
    assert counts.sum() == hc

    # Reported total_years must lie within theoretical [min, max] bin bounds
    min_possible_years = (staffing.bins["lb"] * counts).sum()
    max_possible_years = (staffing.bins["ub"] * counts).sum()
    assert min_possible_years <= ty <= max_possible_years


def test_load_tenures_matches_staffing_constraints(
    staffing: StaffingData, tenures: pd.DataFrame
) -> None:
    assert list(tenures.columns) == ["date", "tenure"]
    assert not tenures.isna().any().any()
    assert pd.api.types.is_numeric_dtype(tenures["tenure"])

    date_cols = list(staffing.head_count.index)
    assert set(tenures["date"].unique()) == set(date_cols)

    max_ub = staffing.bins["ub"].max()
    min_lb = staffing.bins["lb"].min()
    assert (tenures["tenure"] >= min_lb).all()
    assert (tenures["tenure"] <= max_ub).all()

    # Check per-date headcount and total_years against the synthetic roster
    grouped = tenures.groupby("date")["tenure"].agg(count="count", sum="sum")
    for date_col in date_cols:
        assert grouped.loc[date_col, "count"] == staffing.head_count[date_col]
        assert grouped.loc[date_col, "sum"] == pytest.approx(
            staffing.total_years[date_col], abs=1e-6
        )
