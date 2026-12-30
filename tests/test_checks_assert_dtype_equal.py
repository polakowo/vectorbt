import numpy as np
import pandas as pd
import pytest

from vectorbt.utils import checks


def _extension_matching_cases():
    return [
        pytest.param(
            pd.Series(["a", "b"]),
            pd.DataFrame({"x": ["c", "d"], "y": ["e", "f"]}),
            id="default-str-series-vs-df",
        ),
        pytest.param(
            pd.DataFrame({"x": ["c", "d"], "y": ["e", "f"]}),
            pd.Series(["a", "b"]),
            id="default-str-df-vs-series",
        ),
        pytest.param(
            pd.DataFrame({"x": ["a"], "y": ["b"]}),
            pd.DataFrame({"a": ["c"], "b": ["d"], "c": ["e"]}),
            id="default-str-df2-vs-df3",
        ),
        pytest.param(
            pd.Series(["a", pd.NA], dtype="string"),
            pd.DataFrame({"x": pd.Series(["b", "c"], dtype="string"), "y": pd.Series(["d", pd.NA], dtype="string")}),
            id="nullable-string",
        ),
        pytest.param(
            pd.Series([1, pd.NA], dtype="Int64"),
            pd.DataFrame({"x": pd.array([2, 3], dtype="Int64"), "y": pd.array([4, pd.NA], dtype="Int64")}),
            id="nullable-int64",
        ),
        pytest.param(
            pd.Series([1.0, pd.NA], dtype="Float64"),
            pd.DataFrame({"x": pd.array([2.0, 3.0], dtype="Float64"), "y": pd.array([4.0, pd.NA], dtype="Float64")}),
            id="nullable-float64",
        ),
        pytest.param(
            pd.Series([True, pd.NA], dtype="boolean"),
            pd.DataFrame(
                {
                    "x": pd.array([False, True], dtype="boolean"),
                    "y": pd.array([True, pd.NA], dtype="boolean"),
                }
            ),
            id="nullable-boolean",
        ),
        pytest.param(
            pd.Series(pd.date_range("2024-01-01", periods=2, tz="UTC")),
            pd.DataFrame(
                {
                    "x": pd.date_range("2024-01-01", periods=2, tz="UTC"),
                    "y": pd.date_range("2024-01-03", periods=2, tz="UTC"),
                }
            ),
            id="datetime-tz-utc",
        ),
        pytest.param(
            pd.Series(pd.Categorical(["a", "b"], categories=["a", "b"])),
            pd.DataFrame(
                {
                    "x": pd.Categorical(["b", "a"], categories=["a", "b"]),
                    "y": pd.Categorical(["a", "a"], categories=["a", "b"]),
                }
            ),
            id="categorical",
        ),
        pytest.param(
            pd.Series(pd.period_range("2024-01", periods=2, freq="M")),
            pd.DataFrame(
                {
                    "x": pd.period_range("2024-01", periods=2, freq="M"),
                    "y": pd.period_range("2024-03", periods=2, freq="M"),
                }
            ),
            id="period",
        ),
        pytest.param(
            pd.Series(pd.interval_range(0, 2)),
            pd.DataFrame({"x": pd.interval_range(0, 2), "y": pd.interval_range(2, 4)}),
            id="interval",
        ),
        pytest.param(
            pd.Series(pd.arrays.SparseArray([0, 1])),
            pd.DataFrame({"x": pd.arrays.SparseArray([1, 0]), "y": pd.arrays.SparseArray([0, 2])}),
            id="sparse",
        ),
    ]


def _extension_mismatch_cases():
    return [
        pytest.param(
            pd.DataFrame({"x": ["a", "b"], "y": [1, 2]}),
            pd.Series(["c", "d"]),
            id="mixed-str-int-df-vs-str-series",
        ),
        pytest.param(
            pd.Series(["c", "d"]),
            pd.DataFrame({"x": ["a", "b"], "y": [1, 2]}),
            id="str-series-vs-mixed-str-int-df",
        ),
        pytest.param(
            pd.DataFrame({"x": ["a", "b"], "y": ["c", "d"]}),
            pd.Series([1, 2]),
            id="str-df-vs-int-series",
        ),
        pytest.param(
            pd.Series([1, 2]),
            pd.DataFrame({"x": ["a", "b"], "y": ["c", "d"]}),
            id="int-series-vs-str-df",
        ),
        pytest.param(
            pd.Series(["a", "b"]),
            pd.DataFrame({"x": pd.Series(["c", "d"], dtype="string"), "y": pd.Series(["e", "f"], dtype="string")}),
            id="default-str-vs-nullable-string",
        ),
        pytest.param(
            np.array(["a", "b"], dtype=np.dtypes.StringDType()),
            pd.DataFrame({"x": ["c", "d"], "y": ["e", "f"]}),
            id="numpy-stringdtype-vs-pandas-str-df",
        ),
        pytest.param(
            pd.Series(pd.date_range("2024-01-01", periods=2, tz="UTC")),
            pd.DataFrame(
                {
                    "x": pd.date_range("2024-01-01", periods=2, tz="UTC"),
                    "y": pd.date_range("2024-01-01", periods=2, tz="US/Eastern"),
                }
            ),
            id="datetime-tz-mixed-columns",
        ),
        pytest.param(
            pd.Series(pd.date_range("2024-01-01", periods=2, tz="UTC")),
            pd.DataFrame(
                {
                    "x": pd.date_range("2024-01-01", periods=2, tz="US/Eastern"),
                    "y": pd.date_range("2024-01-01", periods=2, tz="US/Eastern"),
                }
            ),
            id="datetime-tz-mismatch",
        ),
        pytest.param(
            pd.Series(pd.Categorical(["a", "b"], categories=["a", "b"])),
            pd.DataFrame(
                {
                    "x": pd.Categorical(["a", "c"], categories=["a", "c"]),
                    "y": pd.Categorical(["c", "a"], categories=["a", "c"]),
                }
            ),
            id="categorical-different-categories",
        ),
        pytest.param(
            pd.Series(pd.Categorical(["a", "b"], categories=["a", "b"], ordered=False)),
            pd.DataFrame(
                {
                    "x": pd.Categorical(["a", "b"], categories=["a", "b"], ordered=True),
                    "y": pd.Categorical(["b", "a"], categories=["a", "b"], ordered=True),
                }
            ),
            id="categorical-different-ordered",
        ),
        pytest.param(
            pd.Series([1, 2], dtype="Int64"),
            pd.DataFrame({"x": [1, 2], "y": [3, 4]}),
            id="nullable-int64-vs-numpy-int64",
        ),
        pytest.param(
            pd.DataFrame({"x": pd.array([1, 2], dtype="Int64"), "y": pd.array([3, 4], dtype="Int64")}),
            pd.Series([1, 2]),
            id="nullable-int64-df-vs-numpy-int64-series",
        ),
    ]


class TestAssertDtypeEqual:
    @pytest.mark.parametrize("arg1,arg2", _extension_matching_cases())
    def test_matching_extension_dtypes(self, arg1, arg2):
        checks.assert_dtype_equal(arg1, arg2)

    @pytest.mark.parametrize("arg1,arg2", _extension_mismatch_cases())
    def test_mismatching_extension_dtypes_raise_assertion_error(self, arg1, arg2):
        with pytest.raises(AssertionError, match="do not match"):
            checks.assert_dtype_equal(arg1, arg2)

    def test_empty_dataframes(self):
        checks.assert_dtype_equal(pd.DataFrame(), pd.DataFrame(index=[0, 1]))

        for non_empty in [
            pd.Series(["a", "b"]),
            pd.Series([1, 2]),
            pd.DataFrame({"x": ["a"], "y": ["b"]}),
            pd.DataFrame({"x": [1], "y": [2]}),
        ]:
            with pytest.raises(AssertionError, match="do not match"):
                checks.assert_dtype_equal(pd.DataFrame(), non_empty)
            with pytest.raises(AssertionError, match="do not match"):
                checks.assert_dtype_equal(non_empty, pd.DataFrame())

    def test_same_length_extension_dtypes(self):
        df1 = pd.DataFrame({"a": ["x", "y"], "b": pd.array([1, 2], dtype="Int64")})
        df2 = pd.DataFrame({"c": ["p", "q"], "d": pd.array([3, 4], dtype="Int64")})
        checks.assert_dtype_equal(df1, df2)

        df3 = pd.DataFrame({"c": ["p", "q"], "d": [3, 4]})
        with pytest.raises(AssertionError, match="do not match"):
            checks.assert_dtype_equal(df1, df3)
