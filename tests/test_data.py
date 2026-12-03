import pandas as pd
import pytest

from churn import config, data


def test_clean_shape_and_target(clean_df):
    assert clean_df.shape == (7043, 21)
    assert set(clean_df[config.TARGET].unique()) == {0, 1}
    assert clean_df[config.TARGET].mean() == pytest.approx(0.2654, abs=1e-3)


def test_total_charges_numeric_and_filled(clean_df):
    assert pd.api.types.is_float_dtype(clean_df["TotalCharges"])
    assert clean_df["TotalCharges"].isna().sum() == 0
    assert (clean_df.loc[clean_df["tenure"] == 0, "TotalCharges"] == 0).all()


def test_no_duplicates(clean_df):
    assert not clean_df.duplicated().any()
    assert clean_df[config.ID_COLUMN].is_unique


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        data.load_raw(tmp_path / "nope.csv")


def test_unknown_category_rejected():
    df = data.load_raw().head(20).copy()
    df.loc[0, "Contract"] = "Five year"
    with pytest.raises(data.DataValidationError):
        data.clean(df)


def test_missing_column_rejected():
    df = data.load_raw().drop(columns=["tenure"])
    with pytest.raises(data.DataValidationError):
        data.clean(df)


def test_blank_total_charges_with_positive_tenure_rejected():
    df = data.load_raw().head(20).copy()
    df["TotalCharges"] = df["TotalCharges"].astype(str)
    df.loc[0, "TotalCharges"] = " "
    df.loc[0, "tenure"] = 5
    with pytest.raises(data.DataValidationError):
        data.clean(df)


def test_split_is_stratified_and_reproducible(clean_df):
    X, y = data.split_xy(clean_df)
    a = data.train_test_split_stratified(X, y)
    b = data.train_test_split_stratified(X, y)
    assert a[0].index.equals(b[0].index)
    assert len(a[1]) == pytest.approx(0.2 * len(X), abs=2)
    assert a[2].mean() == pytest.approx(a[3].mean(), abs=0.002)
    assert set(a[0].index).isdisjoint(a[1].index)
    assert config.TARGET not in a[0].columns and config.ID_COLUMN not in a[0].columns
