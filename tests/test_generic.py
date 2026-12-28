from datetime import datetime
from itertools import product

import numpy as np
import pandas as pd
import pytest
from numba import njit
from sklearn.model_selection import TimeSeriesSplit

import vectorbt as vbt
from tests.utils import integer_diff
from vectorbt.generic import dispatch, nb

seed = 42


def pandas_applymap(df: pd.DataFrame, func):
    """Pandas' native element-wise map, compatible with pandas 2.0+."""
    if hasattr(pd.DataFrame, "map"):
        return df.map(func)
    return df.applymap(func)


day_dt = np.timedelta64(86400000000000)

df = pd.DataFrame(
    {"a": [1, 2, 3, 4, np.nan], "b": [np.nan, 4, 3, 2, 1], "c": [1, 2, np.nan, 2, 1]},
    index=pd.DatetimeIndex(
        [datetime(2018, 1, 1), datetime(2018, 1, 2), datetime(2018, 1, 3), datetime(2018, 1, 4), datetime(2018, 1, 5)]
    ),
)
group_by = np.array(["g1", "g1", "g2"])


@njit
def i_or_col_pow_nb(i_or_col, x, pow):
    return np.power(x, pow)


@njit
def pow_nb(x, pow):
    return np.power(x, pow)


@njit
def nanmean_nb(x):
    return np.nanmean(x)


@njit
def i_col_nanmean_nb(i, col, x):
    return np.nanmean(x)


@njit
def i_nanmean_nb(i, x):
    return np.nanmean(x)


@njit
def col_nanmean_nb(col, x):
    return np.nanmean(x)


# ############# Global ############# #


def setup_module():
    vbt.settings.numba["check_func_suffix"] = True
    vbt.settings.caching.enabled = False
    vbt.settings.caching.whitelist = []
    vbt.settings.caching.blacklist = []


def teardown_module():
    vbt.settings.reset()


# ############# accessors.py ############# #


class TestAccessors:
    def test_indexing(self):
        assert df.vbt["a"].min() == df["a"].vbt.min()

    def test_set_by_mask(self):
        np.testing.assert_array_equal(
            nb.set_by_mask_1d_nb(np.array([1, 2, 3, 1, 2, 3]), np.array([True, False, False, True, False, False]), 0),
            np.array([0, 2, 3, 0, 2, 3]),
        )
        np.testing.assert_array_equal(
            nb.set_by_mask_1d_nb(np.array([1, 2, 3, 1, 2, 3]), np.array([True, False, False, True, False, False]), 0.0),
            np.array([0.0, 2.0, 3.0, 0.0, 2.0, 3.0]),
        )
        np.testing.assert_array_equal(
            nb.set_by_mask_nb(
                np.array([1, 2, 3, 1, 2, 3])[:, None], np.array([True, False, False, True, False, False])[:, None], 0
            ),
            np.array([0, 2, 3, 0, 2, 3])[:, None],
        )
        np.testing.assert_array_equal(
            nb.set_by_mask_nb(
                np.array([1, 2, 3, 1, 2, 3])[:, None], np.array([True, False, False, True, False, False])[:, None], 0.0
            ),
            np.array([0.0, 2.0, 3.0, 0.0, 2.0, 3.0])[:, None],
        )
        np.testing.assert_array_equal(
            nb.set_by_mask_mult_1d_nb(
                np.array([1, 2, 3, 1, 2, 3]),
                np.array([True, False, False, True, False, False]),
                np.array([0, -1, -1, 0, -1, -1]),
            ),
            np.array([0, 2, 3, 0, 2, 3]),
        )
        np.testing.assert_array_equal(
            nb.set_by_mask_mult_1d_nb(
                np.array([1, 2, 3, 1, 2, 3]),
                np.array([True, False, False, True, False, False]),
                np.array([0.0, -1.0, -1.0, 0.0, -1.0, -1.0]),
            ),
            np.array([0.0, 2.0, 3.0, 0.0, 2.0, 3.0]),
        )
        np.testing.assert_array_equal(
            nb.set_by_mask_mult_nb(
                np.array([1, 2, 3, 1, 2, 3])[:, None],
                np.array([True, False, False, True, False, False])[:, None],
                np.array([0, -1, -1, 0, -1, -1])[:, None],
            ),
            np.array([0, 2, 3, 0, 2, 3])[:, None],
        )
        np.testing.assert_array_equal(
            nb.set_by_mask_mult_nb(
                np.array([1, 2, 3, 1, 2, 3])[:, None],
                np.array([True, False, False, True, False, False])[:, None],
                np.array([0.0, -1.0, -1.0, 0.0, -1.0, -1.0])[:, None],
            ),
            np.array([0.0, 2.0, 3.0, 0.0, 2.0, 3.0])[:, None],
        )

    def test_shuffle(self):
        pd.testing.assert_series_equal(
            df["a"].vbt.shuffle(seed=seed),
            pd.Series(np.array([2.0, np.nan, 3.0, 1.0, 4.0]), index=df["a"].index, name=df["a"].name),
        )
        np.testing.assert_array_equal(
            df["a"].vbt.shuffle(seed=seed).values, nb.shuffle_1d_nb(df["a"].values, seed=seed)
        )
        pd.testing.assert_frame_equal(
            df.vbt.shuffle(seed=seed),
            pd.DataFrame(
                np.array(
                    [[2.0, 2.0, 2.0], [np.nan, 4.0, 1.0], [3.0, 3.0, 2.0], [1.0, np.nan, 1.0], [4.0, 1.0, np.nan]]
                ),
                index=df.index,
                columns=df.columns,
            ),
        )

    @pytest.mark.parametrize(
        "test_value",
        [-1, 0.0, np.nan],
    )
    def test_fillna(self, test_value):
        pd.testing.assert_series_equal(df["a"].vbt.fillna(test_value), df["a"].fillna(test_value))
        pd.testing.assert_frame_equal(df.vbt.fillna(test_value), df.fillna(test_value))
        pd.testing.assert_series_equal(pd.Series([1, 2, 3]).vbt.fillna(-1), pd.Series([1, 2, 3]))
        pd.testing.assert_series_equal(
            pd.Series([False, True, False]).vbt.fillna(False), pd.Series([False, True, False])
        )

    @pytest.mark.parametrize(
        "test_n",
        [-6, -5, -2, -1, 0, 1, 2, 3, 4, 5, 6],
    )
    def test_bshift(self, test_n):
        pd.testing.assert_series_equal(df["a"].vbt.bshift(test_n), df["a"].shift(-test_n))
        np.testing.assert_array_equal(df["a"].vbt.bshift(test_n).values, nb.bshift_1d_nb(df["a"].values, test_n))
        pd.testing.assert_frame_equal(df.vbt.bshift(test_n), df.shift(-test_n))
        pd.testing.assert_series_equal(pd.Series([1, 2, 3]).vbt.bshift(1, fill_value=-1), pd.Series([2, 3, -1]))
        pd.testing.assert_series_equal(
            pd.Series([True, True, True]).vbt.bshift(1, fill_value=False), pd.Series([True, True, False])
        )

    @pytest.mark.parametrize(
        "test_n",
        [-6, -5, -2, -1, 0, 1, 2, 3, 4, 5, 6],
    )
    def test_fshift(self, test_n):
        pd.testing.assert_series_equal(df["a"].vbt.fshift(test_n), df["a"].shift(test_n))
        np.testing.assert_array_equal(df["a"].vbt.fshift(test_n).values, nb.fshift_1d_nb(df["a"].values, test_n))
        pd.testing.assert_frame_equal(df.vbt.fshift(test_n), df.shift(test_n))
        pd.testing.assert_series_equal(pd.Series([1, 2, 3]).vbt.fshift(1, fill_value=-1), pd.Series([-1, 1, 2]))
        pd.testing.assert_series_equal(
            pd.Series([True, True, True]).vbt.fshift(1, fill_value=False), pd.Series([False, True, True])
        )

    @pytest.mark.parametrize("method", ["bshift", "fshift"])
    @pytest.mark.parametrize("dtype,fill_value", [(np.float64, np.nan), (np.int64, -1), (np.bool_, False)])
    def test_shift_bounds(self, method, dtype, fill_value):
        kernel_1d = getattr(nb, f"{method}_1d_nb")
        kernel_2d = getattr(nb, f"{method}_nb")
        py_1d = getattr(kernel_1d, "py_func", kernel_1d)
        py_2d = getattr(kernel_2d, "py_func", kernel_2d)
        checked_1d = njit(boundscheck=True)(py_1d)

        base_2d = np.array([[10, 1], [20, 0], [30, 1], [40, 0]], dtype=dtype)
        for length in (0, 1, 4):
            arr_1d = base_2d[:length, 0]
            for n in (np.iinfo(np.int64).min, -5, -4, -1, 0, 1, 4, 5, np.iinfo(np.int64).max):
                expected = np.full(length, fill_value, dtype=np.promote_types(dtype, np.array(fill_value).dtype))
                for i in range(length):
                    src = i + n if method == "bshift" else i - n
                    if 0 <= src < length:
                        expected[i] = arr_1d[src]
                for res_1d in (
                    kernel_1d(arr_1d, n, fill_value),
                    py_1d(arr_1d, n, fill_value),
                    checked_1d(arr_1d, n, fill_value),
                ):
                    np.testing.assert_array_equal(res_1d, expected)
                    assert res_1d.dtype == expected.dtype

        for shape in ((4, 2), (0, 2), (2, 0), (0, 0)):
            for order in ("C", "F"):
                sub_2d = base_2d[: shape[0], : shape[1]]
                arr_2d = np.asfortranarray(sub_2d) if order == "F" else np.ascontiguousarray(sub_2d)
                for n in (np.iinfo(np.int64).min, -5, -1, 0, 1, 5, np.iinfo(np.int64).max):
                    expected_2d = np.full(
                        shape, fill_value, dtype=np.promote_types(dtype, np.array(fill_value).dtype)
                    )
                    for i in range(shape[0]):
                        src = i + n if method == "bshift" else i - n
                        if 0 <= src < shape[0]:
                            expected_2d[i, :] = arr_2d[src, :]
                    for res_2d in (kernel_2d(arr_2d, n, fill_value), py_2d(arr_2d, n, fill_value)):
                        np.testing.assert_array_equal(res_2d, expected_2d)
                        assert res_2d.dtype == expected_2d.dtype

    def test_diff(self):
        pd.testing.assert_series_equal(df["a"].vbt.diff(), df["a"].diff())
        np.testing.assert_array_equal(df["a"].vbt.diff().values, nb.diff_1d_nb(df["a"].values))
        pd.testing.assert_frame_equal(df.vbt.diff(), df.diff())

    @pytest.mark.parametrize("method", ["diff", "pct_change"])
    @pytest.mark.parametrize("n", [-6, -5, -2, -1, 0, 1, 2, 5, 6])
    def test_difference_periods(self, method, n):
        # Mixed values distinguish zero-lag arithmetic from simply filling with zeros.
        frame = pd.DataFrame(
            [[1.0, np.inf], [2.0, 0.0], [4.0, -2.0], [np.nan, 4.0], [8.0, np.nan]],
            index=pd.date_range("2024-01-01", periods=5, tz="UTC", name="date"),
            columns=pd.Index(["a", "b"], name="asset"),
        )
        before = frame.copy(deep=True)
        values = frame.to_numpy()
        expected_values = np.full(values.shape, np.nan)
        # Derive each pair by its row positions, independently of the kernel's slicing.
        with np.errstate(divide="ignore", invalid="ignore"):
            for row in range(len(frame)):
                previous = row - n
                if 0 <= previous < len(frame):
                    for col in range(values.shape[1]):
                        current, reference = values[row, col], values[previous, col]
                        expected_values[row, col] = current - reference if method == "diff" else current / reference - 1
        expected = pd.DataFrame(expected_values, index=frame.index, columns=frame.columns)
        pandas_kwargs = {"fill_method": None} if method == "pct_change" else {}
        pd.testing.assert_frame_equal(getattr(frame, method)(periods=n, **pandas_kwargs), expected)

        # Both dimensional kernels and labeled accessors must preserve the same pairs and metadata.
        np.testing.assert_array_equal(getattr(nb, method + "_nb")(values, n), expected_values)
        np.testing.assert_array_equal(getattr(nb, method + "_1d_nb")(values[:, 0], n), expected_values[:, 0])
        pd.testing.assert_frame_equal(getattr(frame.vbt, method)(n=n, engine="numba"), expected)
        pd.testing.assert_series_equal(getattr(frame.iloc[:, 0].vbt, method)(n=n, engine="numba"), expected.iloc[:, 0])
        pd.testing.assert_frame_equal(frame, before)

    @pytest.mark.parametrize("method", ["diff", "pct_change"])
    @pytest.mark.parametrize("length", [0, 1])
    @pytest.mark.parametrize("n", [np.iinfo(np.int64).min, -2, -1, 0, 1, 2, np.iinfo(np.int64).max])
    def test_difference_periods_short(self, method, length, n):
        values = np.array([[1.0, 0.0]])[:length]
        expected = np.full(values.shape, np.nan)
        if n == 0:
            expected[:] = 0.0
            if method == "pct_change":
                expected[:, 1] = np.nan
        # Extreme signed lags have no valid pair and must not overflow when direction is reversed.
        np.testing.assert_array_equal(getattr(nb, method + "_nb")(values, n), expected)
        np.testing.assert_array_equal(getattr(nb, method + "_1d_nb")(values[:, 0], n), expected[:, 0])

    @pytest.mark.parametrize("dtype", [np.int8, np.int16])
    @pytest.mark.parametrize("n", [-6, -5, -2, -1, 0, 1, 2, 5, 6])
    def test_diff_narrow_integer(self, dtype, n):
        limits = np.iinfo(dtype)
        # Opposite column directions expose overflow of both signs and accidental column mixing.
        frame = pd.DataFrame(
            np.array(
                [
                    [limits.max, limits.min],
                    [limits.min, limits.max],
                    [0, 1],
                    [limits.max, limits.min],
                    [limits.min, limits.max],
                ],
                dtype=dtype,
            ),
            index=pd.date_range("2024-01-01", periods=5, tz="UTC", name="date"),
            columns=pd.MultiIndex.from_tuples([("a", "x"), ("b", "y")], names=["asset", "field"]),
        )
        before = frame.copy(deep=True)
        values = frame.to_numpy()
        expected_values = integer_diff(values, n)
        expected = pd.DataFrame(expected_values, index=frame.index, columns=frame.columns)

        np.testing.assert_array_equal(nb.diff_nb(values, n), expected_values)
        np.testing.assert_array_equal(nb.diff_1d_nb(values[:, 0], n), expected_values[:, 0])
        pd.testing.assert_frame_equal(frame.vbt.diff(n=n, engine="numba"), expected)
        pd.testing.assert_series_equal(frame.iloc[:, 0].vbt.diff(n=n, engine="numba"), expected.iloc[:, 0])
        pd.testing.assert_frame_equal(frame.diff(n).astype(np.float64), expected)
        pd.testing.assert_frame_equal(frame, before)

    @pytest.mark.parametrize("dtype", [np.int8, np.int16])
    @pytest.mark.parametrize("length", [0, 1])
    def test_diff_narrow_integer_short(self, dtype, length):
        values = np.zeros((length, 2), dtype=dtype)
        np.testing.assert_array_equal(nb.diff_nb(values), np.full(values.shape, np.nan))
        np.testing.assert_array_equal(nb.diff_1d_nb(values[:, 0]), np.full(length, np.nan))

    @pytest.mark.parametrize(
        "values,expected",
        [
            (np.array([2**31 - 1, -(2**31), 2**31 - 1], dtype=np.int32), [np.nan, 1.0, -1.0]),
            (np.array([2**63 - 2, 2**63 - 1, -(2**63)], dtype=np.int64), [np.nan, 1.0, 1.0]),
            (np.array([255, 0, 255], dtype=np.uint8), [np.nan, 1.0, 255.0]),
            (np.array([1e8, 1], dtype=np.float32), [np.nan, -1e8]),
            (np.array([np.nan, 1, np.inf, 3], dtype=np.float64), [np.nan, np.nan, np.inf, -np.inf]),
        ],
    )
    def test_diff_other_dtypes(self, values, expected):
        # Narrow-integer promotion must preserve wider-integer precision and other arithmetic rules.
        np.testing.assert_array_equal(nb.diff_1d_nb(values), expected)

    def test_pct_change(self):
        pd.testing.assert_series_equal(df["a"].vbt.pct_change(), df["a"].pct_change(fill_method=None))
        np.testing.assert_array_equal(df["a"].vbt.pct_change().values, nb.pct_change_1d_nb(df["a"].values))
        pd.testing.assert_frame_equal(df.vbt.pct_change(), df.pct_change(fill_method=None))

    def test_bfill(self):
        pd.testing.assert_series_equal(df["b"].vbt.bfill(), df["b"].bfill())
        pd.testing.assert_frame_equal(df.vbt.bfill(), df.bfill())

    def test_ffill(self):
        pd.testing.assert_series_equal(df["a"].vbt.ffill(), df["a"].ffill())
        pd.testing.assert_frame_equal(df.vbt.ffill(), df.ffill())

    @pytest.mark.parametrize("method", ["bfill", "ffill"])
    @pytest.mark.parametrize("dtype", [np.float64, np.float32, np.int64, np.bool_])
    def test_bfill_ffill_empty(self, method, dtype):
        kernel_1d = getattr(nb, f"{method}_1d_nb")
        kernel_2d = getattr(nb, f"{method}_nb")
        py_1d = getattr(kernel_1d, "py_func", kernel_1d)
        py_2d = getattr(kernel_2d, "py_func", kernel_2d)
        checked_1d = njit(boundscheck=True)(py_1d)

        empty_1d = np.empty(0, dtype=dtype)
        for res_1d in (kernel_1d(empty_1d), py_1d(empty_1d), checked_1d(empty_1d)):
            assert res_1d.shape == (0,)
            assert res_1d.dtype == dtype

        for shape in ((0, 2), (0, 0), (2, 0)):
            for order in ("C", "F"):
                empty_2d = np.empty(shape, dtype=dtype, order=order)
                for res_2d in (kernel_2d(empty_2d), py_2d(empty_2d)):
                    assert res_2d.shape == shape
                    assert res_2d.dtype == dtype

        sr = pd.Series(np.empty(0, dtype=dtype), name="s")
        frame = pd.DataFrame(np.empty((0, 2), dtype=dtype), columns=["a", "b"])
        pd.testing.assert_series_equal(getattr(sr.vbt, method)(engine="numba"), getattr(sr, method)())
        pd.testing.assert_frame_equal(getattr(frame.vbt, method)(engine="numba"), getattr(frame, method)())

    def test_product(self):
        assert df["a"].vbt.product() == df["a"].product()
        np.testing.assert_array_equal(df.vbt.product(), df.product())

    def test_cumsum(self):
        pd.testing.assert_series_equal(df["a"].vbt.cumsum(), df["a"].cumsum().ffill().fillna(0))
        pd.testing.assert_frame_equal(df.vbt.cumsum(), df.cumsum().ffill().fillna(0))

    def test_cumprod(self):
        pd.testing.assert_series_equal(df["a"].vbt.cumprod(), df["a"].cumprod().ffill().fillna(1))
        pd.testing.assert_frame_equal(df.vbt.cumprod(), df.cumprod().ffill().fillna(1))

    @pytest.mark.parametrize("test_window,test_minp", list(product([1, 2, 3, 4, 5], [1, None])))
    def test_rolling_min(self, test_window, test_minp):
        if test_minp is None:
            test_minp = test_window
        pd.testing.assert_series_equal(
            df["a"].vbt.rolling_min(test_window, minp=test_minp),
            df["a"].rolling(test_window, min_periods=test_minp).min(),
        )
        pd.testing.assert_frame_equal(
            df.vbt.rolling_min(test_window, minp=test_minp), df.rolling(test_window, min_periods=test_minp).min()
        )
        pd.testing.assert_frame_equal(df.vbt.rolling_min(test_window), df.rolling(test_window).min())

    @pytest.mark.parametrize("test_window,test_minp", list(product([1, 2, 3, 4, 5], [1, None])))
    def test_rolling_max(self, test_window, test_minp):
        if test_minp is None:
            test_minp = test_window
        pd.testing.assert_series_equal(
            df["a"].vbt.rolling_max(test_window, minp=test_minp),
            df["a"].rolling(test_window, min_periods=test_minp).max(),
        )
        pd.testing.assert_frame_equal(
            df.vbt.rolling_max(test_window, minp=test_minp), df.rolling(test_window, min_periods=test_minp).max()
        )
        pd.testing.assert_frame_equal(df.vbt.rolling_max(test_window), df.rolling(test_window).max())

    @pytest.mark.parametrize("test_window", [3, 10, 11, 25, 120, 250])
    @pytest.mark.parametrize("test_minp", [None, 0, 1, 2])
    def test_rolling_min_max_long(self, test_engine, test_window, test_minp):
        # Long input covering both the direct-scan (small window) and deque (large window) paths,
        # with NaN gaps longer than the window, repeated values, and monotonic runs
        rng = np.random.default_rng(42)
        values = rng.integers(-5, 5, size=(200, 3)).astype(np.float64)
        values[rng.random(values.shape) < 0.2] = np.nan
        values[50:80, 0] = np.nan
        values[100:150, 1] = np.arange(50)
        values[100:150, 2] = -np.arange(50)
        long_df = pd.DataFrame(values, columns=["a", "b", "c"])
        pd_minp = test_window if test_minp is None else test_minp
        pd.testing.assert_frame_equal(
            long_df.vbt.rolling_min(test_window, minp=test_minp, engine=test_engine),
            long_df.rolling(test_window, min_periods=pd_minp).min(),
        )
        pd.testing.assert_frame_equal(
            long_df.vbt.rolling_max(test_window, minp=test_minp, engine=test_engine),
            long_df.rolling(test_window, min_periods=pd_minp).max(),
        )

    def test_rolling_min_max_ties(self, test_engine):
        # Expected values are from the previous naive scan. Not compared against pandas,
        # which resolves signed-zero ties differently and mishandles windows of -inf.
        sr = pd.Series([0.0, -0.0, 0.0, 1.0, -0.0, np.nan, 0.0, -np.inf, -np.inf, 2.0, np.inf, 0.0, -0.0, 0.0])
        inf = np.inf
        expected = {
            # window 3 takes the direct-scan path, window 12 the deque path
            (3, "min"): [0.0, -0.0, 0.0, -0.0, -0.0, -0.0, 0.0, -inf, -inf, -inf, -inf, 0.0, -0.0, 0.0],
            (3, "max"): [0.0, -0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 2.0, inf, inf, inf, 0.0],
            (12, "min"): [0.0, -0.0, 0.0, 0.0, -0.0, 0.0, 0.0, -inf, -inf, -inf, -inf, -inf, -inf, -inf],
            (12, "max"): [0.0, -0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.0, inf, inf, inf, inf],
        }
        for (window, func), exp in expected.items():
            out = getattr(sr.vbt, "rolling_" + func)(window, minp=1, engine=test_engine).values
            exp = np.array(exp)
            np.testing.assert_array_equal(out, exp)
            # assert_array_equal treats 0.0 == -0.0, so check the sign separately
            np.testing.assert_array_equal(np.signbit(out), np.signbit(exp))

    @pytest.mark.parametrize("test_window,test_minp", list(product([1, 2, 3, 4, 5], [0, 1, None])))
    def test_rolling_mean(self, test_window, test_minp):
        if test_minp is None:
            test_minp = test_window
        pd.testing.assert_series_equal(
            df["a"].vbt.rolling_mean(test_window, minp=test_minp),
            df["a"].rolling(test_window, min_periods=test_minp).mean(),
        )
        pd.testing.assert_frame_equal(
            df.vbt.rolling_mean(test_window, minp=test_minp), df.rolling(test_window, min_periods=test_minp).mean()
        )
        pd.testing.assert_frame_equal(df.vbt.rolling_mean(test_window), df.rolling(test_window).mean())

    @pytest.mark.parametrize(
        "test_dtype,test_value",
        [(np.bool_, 1), (np.int8, 100), (np.uint8, 200), (np.int16, 30000), (np.int32, 2**30), (np.float32, 0.1)],
    )
    def test_rolling_mean_narrow_dtype(self, test_dtype, test_value):
        # Each window mean fits the dtype, but the running sum over all rows doesn't
        sr = pd.Series((np.random.default_rng(seed).integers(0, 2, 1000) * test_value).astype(test_dtype))
        expected = sr.astype(np.float64).rolling(10).mean()
        pd.testing.assert_series_equal(sr.vbt.rolling_mean(10, engine="numba"), expected, rtol=1e-12)
        np.testing.assert_allclose(vbt.MA.run(sr, 10, engine="numba").ma.values, expected.values, rtol=1e-12)

    @pytest.mark.parametrize("test_window,test_minp,test_ddof", list(product([1, 2, 3, 4, 5], [1, None], [0, 1])))
    def test_rolling_std(self, test_window, test_minp, test_ddof):
        if test_minp is None:
            test_minp = test_window
        pd.testing.assert_series_equal(
            df["a"].vbt.rolling_std(test_window, minp=test_minp, ddof=test_ddof),
            df["a"].rolling(test_window, min_periods=test_minp).std(ddof=test_ddof),
        )
        pd.testing.assert_frame_equal(
            df.vbt.rolling_std(test_window, minp=test_minp, ddof=test_ddof),
            df.rolling(test_window, min_periods=test_minp).std(ddof=test_ddof),
        )
        pd.testing.assert_frame_equal(df.vbt.rolling_std(test_window), df.rolling(test_window).std())

    @pytest.mark.parametrize("test_ddof", [0, 1])
    def test_rolling_std_numerical_stability(self, test_ddof):
        rng = np.random.default_rng(42)
        window = 4000
        large_offset_series = pd.Series(1e8 + rng.normal(0, 0.01, 5000))
        got = large_offset_series.vbt.rolling_std(window, minp=window, ddof=test_ddof)
        expected = large_offset_series.rolling(window, min_periods=window).std(ddof=test_ddof)
        pd.testing.assert_series_equal(got, expected, atol=1e-6, rtol=0)

        large_offset_nan_series = large_offset_series.copy()
        large_offset_nan_series.iloc[::37] = np.nan
        got_nan = large_offset_nan_series.vbt.rolling_std(window, minp=10, ddof=test_ddof)
        expected_nan = large_offset_nan_series.rolling(window, min_periods=10).std(ddof=test_ddof)
        pd.testing.assert_series_equal(got_nan, expected_nan, atol=1e-6, rtol=0)

    def test_rolling_std_ddof_exceeds_window(self):
        a = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        got = a.vbt.rolling_std(window=2, minp=1, ddof=5)
        expected = a.rolling(window=2, min_periods=1).std(ddof=5)
        pd.testing.assert_series_equal(got, expected)

        got = a.vbt.rolling_std(window=0, minp=0, ddof=0)
        expected = a.rolling(window=0, min_periods=0).std(ddof=0)
        pd.testing.assert_series_equal(got, expected)

    def test_rolling_std_recompute(self):
        rng = np.random.default_rng(7)
        window = 30
        a = 1e14 + rng.normal(0, 1.0, 50000)
        windows = np.lib.stride_tricks.sliding_window_view(a, window)
        expected = np.std(windows - windows.mean(axis=1, keepdims=True), axis=1, ddof=1)
        got = pd.Series(a).vbt.rolling_std(window, minp=window, ddof=1).values[window - 1 :]
        assert not np.any(np.isnan(got) | (got == 0))
        assert np.median(np.abs(got - expected) / expected) < 0.2

    @pytest.mark.parametrize(
        "test_window,test_minp,test_adjust", list(product([1, 2, 3, 4, 5], [1, None], [False, True]))
    )
    def test_ewm_mean(self, test_window, test_minp, test_adjust):
        if test_minp is None:
            test_minp = test_window
        pd.testing.assert_series_equal(
            df["a"].vbt.ewm_mean(test_window, minp=test_minp, adjust=test_adjust),
            df["a"].ewm(span=test_window, min_periods=test_minp, adjust=test_adjust).mean(),
        )
        pd.testing.assert_frame_equal(
            df.vbt.ewm_mean(test_window, minp=test_minp, adjust=test_adjust),
            df.ewm(span=test_window, min_periods=test_minp, adjust=test_adjust).mean(),
        )
        pd.testing.assert_frame_equal(df.vbt.ewm_mean(test_window), df.ewm(span=test_window).mean())

    @pytest.mark.parametrize(
        "test_window,test_minp,test_adjust,test_ddof", list(product([1, 2, 3, 4, 5], [1, None], [False, True], [0, 1]))
    )
    def test_ewm_std(self, test_window, test_minp, test_adjust, test_ddof):
        if test_minp is None:
            test_minp = test_window
        pd.testing.assert_series_equal(
            df["a"].vbt.ewm_std(test_window, minp=test_minp, adjust=test_adjust, ddof=test_ddof),
            df["a"].ewm(span=test_window, min_periods=test_minp, adjust=test_adjust).std(bias=test_ddof == 0),
        )
        pd.testing.assert_frame_equal(
            df.vbt.ewm_std(test_window, minp=test_minp, adjust=test_adjust, ddof=test_ddof),
            df.ewm(span=test_window, min_periods=test_minp, adjust=test_adjust).std(bias=test_ddof == 0),
        )
        pd.testing.assert_frame_equal(df.vbt.ewm_std(test_window), df.ewm(span=test_window).std())

    @pytest.mark.parametrize(
        "values", [[], [np.nan], [2.0], [np.nan, np.nan], [np.nan, 2.0, np.nan, 2.0], [np.inf], [np.nan, np.inf]]
    )
    @pytest.mark.parametrize("ddof", [0, 1])
    @pytest.mark.parametrize("adjust", [False, True])
    def test_ewm_std_edges(self, values, ddof, adjust):
        values = np.array(values, dtype=float)
        expected = pd.Series(values).ewm(span=3, min_periods=0, adjust=adjust).std(bias=ddof == 0).to_numpy()
        np.testing.assert_allclose(nb.ewm_std_1d_nb(values, 3, 0, adjust, ddof), expected, equal_nan=True)

    def test_ewm_std_effective_ddof(self):
        # Weights [1/4, 1/2, 1] give weighted squared deviations 5/2;
        # dividing by sum(w) - 2 * sum(w**2) / sum(w) = 1/4 gives variance 10.
        values = np.array([1.0, 2.0, 4.0])
        np.testing.assert_allclose(nb.ewm_std_1d_nb(values, 3, 0, True, 2), [np.nan, np.nan, np.sqrt(10)])
        assert np.all(np.isnan(nb.ewm_std_1d_nb(values, 3, 0, True, 3)))

    @pytest.mark.parametrize("test_minp", [1, 3])
    def test_expanding_min(self, test_minp):
        pd.testing.assert_series_equal(
            df["a"].vbt.expanding_min(minp=test_minp), df["a"].expanding(min_periods=test_minp).min()
        )
        pd.testing.assert_frame_equal(df.vbt.expanding_min(minp=test_minp), df.expanding(min_periods=test_minp).min())
        pd.testing.assert_frame_equal(df.vbt.expanding_min(), df.expanding().min())

    @pytest.mark.parametrize("test_minp", [1, 3])
    def test_expanding_max(self, test_minp):
        pd.testing.assert_series_equal(
            df["a"].vbt.expanding_max(minp=test_minp), df["a"].expanding(min_periods=test_minp).max()
        )
        pd.testing.assert_frame_equal(df.vbt.expanding_max(minp=test_minp), df.expanding(min_periods=test_minp).max())
        pd.testing.assert_frame_equal(df.vbt.expanding_max(), df.expanding().max())

    @pytest.mark.parametrize("test_minp", [1, 3])
    def test_expanding_mean(self, test_minp):
        pd.testing.assert_series_equal(
            df["a"].vbt.expanding_mean(minp=test_minp), df["a"].expanding(min_periods=test_minp).mean()
        )
        pd.testing.assert_frame_equal(df.vbt.expanding_mean(minp=test_minp), df.expanding(min_periods=test_minp).mean())
        pd.testing.assert_frame_equal(df.vbt.expanding_mean(), df.expanding().mean())

    @pytest.mark.parametrize("test_minp,test_ddof", list(product([1, 3], [0, 1])))
    def test_expanding_std(self, test_minp, test_ddof):
        pd.testing.assert_series_equal(
            df["a"].vbt.expanding_std(minp=test_minp, ddof=test_ddof),
            df["a"].expanding(min_periods=test_minp).std(ddof=test_ddof),
        )
        pd.testing.assert_frame_equal(
            df.vbt.expanding_std(minp=test_minp, ddof=test_ddof),
            df.expanding(min_periods=test_minp).std(ddof=test_ddof),
        )
        pd.testing.assert_frame_equal(df.vbt.expanding_std(), df.expanding().std())

    def test_expanding_minp_above_length(self, test_engine):
        minp = len(df.index) + 1
        pd.testing.assert_frame_equal(
            df.vbt.expanding_mean(minp=minp, engine=test_engine), df.expanding(min_periods=minp).mean()
        )
        pd.testing.assert_frame_equal(
            df.vbt.expanding_std(minp=minp, engine=test_engine), df.expanding(min_periods=minp).std()
        )

    def test_apply_along_axis(self):
        pd.testing.assert_frame_equal(
            df.vbt.apply_along_axis(i_or_col_pow_nb, 2, axis=0), df.apply(pow_nb, args=(2,), axis=0, raw=True)
        )
        pd.testing.assert_frame_equal(
            df.vbt.apply_along_axis(i_or_col_pow_nb, 2, axis=1), df.apply(pow_nb, args=(2,), axis=1, raw=True)
        )

    @pytest.mark.parametrize("test_window,test_minp", list(product([1, 2, 3, 4, 5], [1, None])))
    def test_rolling_apply(self, test_window, test_minp):
        if test_minp is None:
            test_minp = test_window
        pd.testing.assert_series_equal(
            df["a"].vbt.rolling_apply(test_window, i_col_nanmean_nb, minp=test_minp),
            df["a"].rolling(test_window, min_periods=test_minp).apply(nanmean_nb, raw=True),
        )
        pd.testing.assert_frame_equal(
            df.vbt.rolling_apply(test_window, i_col_nanmean_nb, minp=test_minp),
            df.rolling(test_window, min_periods=test_minp).apply(nanmean_nb, raw=True),
        )
        pd.testing.assert_frame_equal(
            df.vbt.rolling_apply(test_window, i_col_nanmean_nb), df.rolling(test_window).apply(nanmean_nb, raw=True)
        )
        # No window has three complete rows. Only the window ending at the fourth row has two.
        assert df.vbt.rolling_apply(3, i_nanmean_nb, on_matrix=True).isna().all().all()
        pd.testing.assert_frame_equal(
            df.vbt.rolling_apply(3, i_nanmean_nb, minp=2, on_matrix=True),
            pd.DataFrame(
                np.array(
                    [
                        [np.nan, np.nan, np.nan],
                        [np.nan, np.nan, np.nan],
                        [np.nan, np.nan, np.nan],
                        [2.75, 2.75, 2.75],
                        [np.nan, np.nan, np.nan],
                    ]
                ),
                index=df.index,
                columns=df.columns,
            ),
        )

    def test_matrix_apply_single_column_minp(self):
        series = pd.Series([np.nan, 1.0, np.nan, 3.0, 4.0, 5.0])
        pd.testing.assert_series_equal(
            series.vbt.rolling_apply(2, i_nanmean_nb, on_matrix=True),
            series.rolling(2).mean(),
        )
        pd.testing.assert_series_equal(
            series.vbt.expanding_apply(i_nanmean_nb, minp=2, on_matrix=True),
            series.expanding(min_periods=2).mean(),
        )

    def test_rolling_matrix_apply_counts_complete_rows(self):
        frame = pd.DataFrame({"a": [1.0, np.nan, 5.0, 9.0, 11.0], "b": [3.0, np.nan, 7.0, np.nan, 13.0]})
        # Two missing cells in one row cost only one period. The callback still sees the entire window.
        expected = [np.nan, np.nan, 4.0, np.nan, 9.0]
        pd.testing.assert_frame_equal(
            frame.vbt.rolling_apply(3, i_nanmean_nb, minp=2, on_matrix=True),
            pd.DataFrame({"a": expected, "b": expected}),
        )
        assert frame.vbt.rolling_apply(3, i_nanmean_nb, on_matrix=True).isna().all().all()

    @pytest.mark.parametrize("test_minp", [1, 3])
    def test_expanding_apply(self, test_minp):
        pd.testing.assert_series_equal(
            df["a"].vbt.expanding_apply(i_col_nanmean_nb, minp=test_minp),
            df["a"].expanding(min_periods=test_minp).apply(nanmean_nb, raw=True),
        )
        pd.testing.assert_frame_equal(
            df.vbt.expanding_apply(i_col_nanmean_nb, minp=test_minp),
            df.expanding(min_periods=test_minp).apply(nanmean_nb, raw=True),
        )
        pd.testing.assert_frame_equal(
            df.vbt.expanding_apply(i_col_nanmean_nb), df.expanding().apply(nanmean_nb, raw=True)
        )
        pd.testing.assert_frame_equal(
            df.vbt.expanding_apply(i_nanmean_nb, on_matrix=True),
            pd.DataFrame(
                np.array(
                    [
                        [np.nan, np.nan, np.nan],
                        [2.0, 2.0, 2.0],
                        [2.2857142857142856, 2.2857142857142856, 2.2857142857142856],
                        [2.4, 2.4, 2.4],
                        [2.1666666666666665, 2.1666666666666665, 2.1666666666666665],
                    ]
                ),
                index=df.index,
                columns=df.columns,
            ),
        )

    def test_groupby_apply(self):
        pd.testing.assert_series_equal(
            df["a"].vbt.groupby_apply(np.asarray([1, 1, 2, 2, 3]), i_col_nanmean_nb),
            df["a"].groupby(np.asarray([1, 1, 2, 2, 3])).apply(lambda x: nanmean_nb(x.values)),
        )
        pd.testing.assert_frame_equal(
            df.vbt.groupby_apply(np.asarray([1, 1, 2, 2, 3]), i_col_nanmean_nb),
            df.groupby(np.asarray([1, 1, 2, 2, 3])).agg(
                {
                    "a": lambda x: nanmean_nb(x.values),
                    "b": lambda x: nanmean_nb(x.values),
                    "c": lambda x: nanmean_nb(x.values),
                }
            ),  # any clean way to do column-wise grouping in pandas?
        )

    def test_groupby_apply_on_matrix(self):
        pd.testing.assert_frame_equal(
            df.vbt.groupby_apply(np.asarray([1, 1, 2, 2, 3]), i_nanmean_nb, on_matrix=True),
            pd.DataFrame(
                np.array([[2.0, 2.0, 2.0], [2.8, 2.8, 2.8], [1.0, 1.0, 1.0]]),
                index=pd.Index([1, 2, 3], dtype="int64"),
                columns=df.columns,
            ),
        )

    @pytest.mark.parametrize(
        "test_freq",
        ["1h", "3d", "1w"],
    )
    def test_resample_apply(self, test_freq):
        pd.testing.assert_series_equal(
            df["a"].vbt.resample_apply(test_freq, i_col_nanmean_nb),
            df["a"].resample(test_freq).apply(lambda x: nanmean_nb(x.values)),
        )
        pd.testing.assert_frame_equal(
            df.vbt.resample_apply(test_freq, i_col_nanmean_nb),
            df.resample(test_freq).apply(lambda x: nanmean_nb(x.values)),
        )
        pd.testing.assert_frame_equal(
            df.vbt.resample_apply("3d", i_nanmean_nb, on_matrix=True),
            pd.DataFrame(
                np.array([[2.28571429, 2.28571429, 2.28571429], [2.0, 2.0, 2.0]]),
                index=pd.DatetimeIndex(["2018-01-01", "2018-01-04"], dtype="datetime64[ns]", freq="3D"),
                columns=df.columns,
            ),
        )

    def test_resample_apply_unsorted_index(self):
        @njit
        def first_nb(i, col, a):
            return a[0]

        obj = pd.DataFrame(
            {"a": [30.0, 12.0, 10.0, 11.0]},
            index=pd.DatetimeIndex(["2020-01-03 09:00", "2020-01-01 15:00", "2020-01-01 09:00", "2020-01-01 09:00"]),
        )
        pd.testing.assert_frame_equal(obj.vbt.resample_apply("1D", first_nb), obj.resample("1D").first())

    def test_resample_apply_edge_cases_and_dtypes(self):
        @njit
        def count_nb(i, col, a):
            return len(a)

        @njit
        def has_multiple_nb(i, col, a):
            return len(a) > 1

        @njit
        def f32_mean_nb(i, col, a):
            return np.float32(np.nanmean(a))

        no_gap_df = pd.DataFrame(
            {"a": [1.0, 2.0, 3.0]},
            index=pd.DatetimeIndex(["2020-01-01", "2020-01-01", "2020-01-02"]),
        )
        assert no_gap_df.vbt.resample_apply("1D", count_nb)["a"].dtype == np.int64
        assert no_gap_df.vbt.resample_apply("1D", has_multiple_nb)["a"].dtype == np.bool_
        assert no_gap_df.vbt.resample_apply("1D", f32_mean_nb)["a"].dtype == np.float32

        gap_df = pd.DataFrame(
            {"a": [1.0, 2.0, 3.0]},
            index=pd.DatetimeIndex(["2020-01-01", "2020-01-01", "2020-01-03"]),
        )
        pd.testing.assert_frame_equal(
            gap_df.vbt.resample_apply("1D", count_nb),
            pd.DataFrame(
                {"a": [2.0, np.nan, 1.0]},
                index=pd.DatetimeIndex(["2020-01-01", "2020-01-02", "2020-01-03"], freq="D"),
            ),
        )
        assert gap_df.vbt.resample_apply("1D", f32_mean_nb)["a"].dtype == np.float32

        empty_sr = pd.Series([], index=pd.DatetimeIndex([]), dtype=float, name="e")
        got_empty = empty_sr.vbt.resample_apply("1D", i_col_nanmean_nb)
        assert len(got_empty) == 0
        assert got_empty.name == "e"
        assert got_empty.index.freq == pd.tseries.frequencies.to_offset("1D")

        zero_col_df = pd.DataFrame(index=pd.DatetimeIndex(["2020-01-01", "2020-01-03"]))
        got_zero_col = zero_col_df.vbt.resample_apply("1D", i_col_nanmean_nb)
        assert got_zero_col.shape == (3, 0)
        assert got_zero_col.index.freq == pd.tseries.frequencies.to_offset("1D")

        df_on = pd.DataFrame({"ts": pd.DatetimeIndex(["2020-01-01", "2020-01-03"])})
        pd.testing.assert_frame_equal(
            df_on.vbt.resample_apply("1D", count_nb, on="ts"),
            pd.DataFrame(
                {"ts": [1.0, np.nan, 1.0]},
                index=pd.DatetimeIndex(["2020-01-01", "2020-01-02", "2020-01-03"], freq="D", name="ts"),
            ),
        )

        idx_mi = pd.MultiIndex.from_arrays(
            [pd.DatetimeIndex(["2020-01-01", "2020-01-03"]), ["x", "y"]],
            names=["dt", "sym"],
        )
        df_mi = pd.DataFrame({"a": [1.0, 3.0]}, index=idx_mi)
        pd.testing.assert_frame_equal(
            df_mi.vbt.resample_apply("1D", i_col_nanmean_nb, level="dt"),
            pd.DataFrame(
                {"a": [1.0, np.nan, 3.0]},
                index=pd.DatetimeIndex(["2020-01-01", "2020-01-02", "2020-01-03"], freq="D", name="dt"),
            ),
        )

    def test_applymap(self):
        @njit
        def mult_nb(i, col, x):
            return x * 2

        pd.testing.assert_series_equal(df["a"].vbt.applymap(mult_nb), df["a"].map(lambda x: x * 2))
        pd.testing.assert_frame_equal(df.vbt.applymap(mult_nb), pandas_applymap(df, lambda x: x * 2))

    def test_filter(self):
        @njit
        def greater_nb(i, col, x):
            return x > 2

        pd.testing.assert_series_equal(df["a"].vbt.filter(greater_nb), df["a"].map(lambda x: x if x > 2 else np.nan))
        pd.testing.assert_frame_equal(df.vbt.filter(greater_nb), pandas_applymap(df, lambda x: x if x > 2 else np.nan))

    def test_apply_and_reduce(self):
        @njit
        def every_nth_nb(col, a, n):
            return a[::n]

        @njit
        def sum_nb(col, a, b):
            return np.nansum(a) + b

        assert (
            df["a"].vbt.apply_and_reduce(every_nth_nb, sum_nb, apply_args=(2,), reduce_args=(3,))
            == df["a"].iloc[::2].sum() + 3
        )
        pd.testing.assert_series_equal(
            df.vbt.apply_and_reduce(every_nth_nb, sum_nb, apply_args=(2,), reduce_args=(3,)),
            df.iloc[::2].sum().rename("apply_and_reduce") + 3,
        )
        pd.testing.assert_series_equal(
            df.vbt.apply_and_reduce(apply_func=every_nth_nb, reduce_func=sum_nb, apply_args=(2,), reduce_args=(3,)),
            df.iloc[::2].sum().rename("apply_and_reduce") + 3,
        )
        pd.testing.assert_series_equal(
            df.vbt.apply_and_reduce(every_nth_nb, dispatch.sum_reduce, apply_args=(2,), engine="numba"),
            df.iloc[::2].sum().rename("apply_and_reduce"),
        )
        pd.testing.assert_series_equal(
            df.vbt.apply_and_reduce(
                every_nth_nb, sum_nb, apply_args=(2,), reduce_args=(3,), wrap_kwargs=dict(to_timedelta=True)
            ),
            (df.iloc[::2].sum().rename("apply_and_reduce") + 3) * day_dt,
        )

    def test_reduce(self):
        @njit
        def sum_nb(col, a):
            return np.nansum(a)

        assert df["a"].vbt.reduce(sum_nb) == df["a"].sum()
        assert df["a"].vbt.reduce(reduce_func=sum_nb) == df["a"].sum()
        pd.testing.assert_series_equal(df.vbt.reduce(sum_nb), df.sum().rename("reduce"))
        pd.testing.assert_series_equal(df.vbt.reduce(dispatch.sum_reduce, engine="numba"), df.sum().rename("reduce"))
        pd.testing.assert_series_equal(
            df.vbt.reduce(sum_nb, wrap_kwargs=dict(to_timedelta=True)), df.sum().rename("reduce") * day_dt
        )
        pd.testing.assert_series_equal(
            df.vbt.reduce(sum_nb, group_by=group_by), pd.Series([20.0, 6.0], index=["g1", "g2"]).rename("reduce")
        )

        @njit
        def argmax_nb(col, a):
            a = a.copy()
            a[np.isnan(a)] = -np.inf
            return np.argmax(a)

        assert df["a"].vbt.reduce(argmax_nb, returns_idx=True) == df["a"].idxmax()
        pd.testing.assert_series_equal(df.vbt.reduce(argmax_nb, returns_idx=True), df.idxmax().rename("reduce"))
        pd.testing.assert_series_equal(
            df.vbt.reduce(argmax_nb, returns_idx=True, flatten=True, group_by=group_by),
            pd.Series(["2018-01-02", "2018-01-02"], dtype="datetime64[ns]", index=["g1", "g2"]).rename("reduce"),
        )

        @njit
        def min_and_max_nb(col, a):
            out = np.empty(2)
            out[0] = np.nanmin(a)
            out[1] = np.nanmax(a)
            return out

        pd.testing.assert_series_equal(
            df["a"].vbt.reduce(min_and_max_nb, returns_array=True, wrap_kwargs=dict(name_or_index=["min", "max"])),
            pd.Series([np.nanmin(df["a"]), np.nanmax(df["a"])], index=["min", "max"], name="a"),
        )
        pd.testing.assert_frame_equal(
            df.vbt.reduce(min_and_max_nb, returns_array=True, wrap_kwargs=dict(name_or_index=["min", "max"])),
            df.apply(lambda x: pd.Series(np.asarray([np.nanmin(x), np.nanmax(x)]), index=["min", "max"]), axis=0),
        )
        pd.testing.assert_frame_equal(
            df.vbt.reduce(
                min_and_max_nb, returns_array=True, group_by=group_by, wrap_kwargs=dict(name_or_index=["min", "max"])
            ),
            pd.DataFrame([[1.0, 1.0], [4.0, 2.0]], index=["min", "max"], columns=["g1", "g2"]),
        )

        @njit
        def argmin_and_argmax_nb(col, a):
            # nanargmin and nanargmax
            out = np.empty(2)
            _a = a.copy()
            _a[np.isnan(_a)] = np.inf
            out[0] = np.argmin(_a)
            _a = a.copy()
            _a[np.isnan(_a)] = -np.inf
            out[1] = np.argmax(_a)
            return out

        pd.testing.assert_series_equal(
            df["a"].vbt.reduce(
                argmin_and_argmax_nb,
                returns_idx=True,
                returns_array=True,
                wrap_kwargs=dict(name_or_index=["idxmin", "idxmax"]),
            ),
            pd.Series([df["a"].idxmin(), df["a"].idxmax()], index=["idxmin", "idxmax"], name="a"),
        )
        pd.testing.assert_frame_equal(
            df.vbt.reduce(
                argmin_and_argmax_nb,
                returns_idx=True,
                returns_array=True,
                wrap_kwargs=dict(name_or_index=["idxmin", "idxmax"]),
            ),
            df.apply(lambda x: pd.Series(np.asarray([x.idxmin(), x.idxmax()]), index=["idxmin", "idxmax"]), axis=0),
        )
        pd.testing.assert_frame_equal(
            df.vbt.reduce(
                argmin_and_argmax_nb,
                returns_idx=True,
                returns_array=True,
                flatten=True,
                order="C",
                group_by=group_by,
                wrap_kwargs=dict(name_or_index=["idxmin", "idxmax"]),
            ),
            pd.DataFrame(
                [["2018-01-01", "2018-01-01"], ["2018-01-02", "2018-01-02"]],
                dtype="datetime64[ns]",
                index=["idxmin", "idxmax"],
                columns=["g1", "g2"],
            ),
        )
        pd.testing.assert_frame_equal(
            df.vbt.reduce(
                argmin_and_argmax_nb,
                returns_idx=True,
                returns_array=True,
                flatten=True,
                order="F",
                group_by=group_by,
                wrap_kwargs=dict(name_or_index=["idxmin", "idxmax"]),
            ),
            pd.DataFrame(
                [["2018-01-01", "2018-01-01"], ["2018-01-04", "2018-01-02"]],
                dtype="datetime64[ns]",
                index=["idxmin", "idxmax"],
                columns=["g1", "g2"],
            ),
        )

    def test_squeeze_grouped(self):
        pd.testing.assert_frame_equal(
            df.vbt.squeeze_grouped(i_col_nanmean_nb, group_by=group_by),
            pd.DataFrame(
                [[1.0, 1.0], [3.0, 2.0], [3.0, np.nan], [3.0, 2.0], [1.0, 1.0]], index=df.index, columns=["g1", "g2"]
            ),
        )
        pd.testing.assert_frame_equal(
            df.vbt.squeeze_grouped(squeeze_func=dispatch.sum_squeeze, group_by=group_by, engine="numba"),
            pd.DataFrame(
                [[1.0, 1.0], [6.0, 2.0], [6.0, 0.0], [6.0, 2.0], [1.0, 1.0]], index=df.index, columns=["g1", "g2"]
            ),
        )
        assert df["a"].vbt.squeeze_grouped(i_col_nanmean_nb, group_by=True) == 2.5

    def test_flatten_grouped(self):
        pd.testing.assert_frame_equal(
            df.vbt.flatten_grouped(group_by=group_by, order="C"),
            pd.DataFrame(
                [
                    [1.0, 1.0],
                    [np.nan, np.nan],
                    [2.0, 2.0],
                    [4.0, np.nan],
                    [3.0, np.nan],
                    [3.0, np.nan],
                    [4.0, 2.0],
                    [2.0, np.nan],
                    [np.nan, 1.0],
                    [1.0, np.nan],
                ],
                index=np.repeat(df.index, 2),
                columns=["g1", "g2"],
            ),
        )
        pd.testing.assert_frame_equal(
            df.vbt.flatten_grouped(group_by=group_by, order="F"),
            pd.DataFrame(
                [
                    [1.0, 1.0],
                    [2.0, 2.0],
                    [3.0, np.nan],
                    [4.0, 2.0],
                    [np.nan, 1.0],
                    [np.nan, np.nan],
                    [4.0, np.nan],
                    [3.0, np.nan],
                    [2.0, np.nan],
                    [1.0, np.nan],
                ],
                index=np.tile(df.index, 2),
                columns=["g1", "g2"],
            ),
        )
        pd.testing.assert_series_equal(
            pd.DataFrame([[False, True], [False, True]]).vbt.flatten_grouped(group_by=True, order="C"),
            pd.Series([False, True, False, True], name="group"),
        )
        pd.testing.assert_series_equal(
            pd.DataFrame([[False, True], [False, True]]).vbt.flatten_grouped(group_by=True, order="F"),
            pd.Series([False, False, True, True], name="group"),
        )
        pd.testing.assert_frame_equal(
            pd.Series([False, True, True, False]).vbt.flatten_grouped(group_by=[0, 0, 0, 1]),
            pd.DataFrame([[0.0, 0.0], [1.0, np.nan], [1.0, np.nan]], columns=pd.Index([0, 1], dtype="int64")),
        )

    @pytest.mark.parametrize(
        "test_name,test_func,test_func_nb",
        [
            ("min", lambda x, **kwargs: x.min(**kwargs), nb.nanmin_nb),
            ("max", lambda x, **kwargs: x.max(**kwargs), nb.nanmax_nb),
            ("mean", lambda x, **kwargs: x.mean(**kwargs), nb.nanmean_nb),
            ("median", lambda x, **kwargs: x.median(**kwargs), nb.nanmedian_nb),
            ("std", lambda x, **kwargs: x.std(**kwargs, ddof=0), nb.nanstd_nb),
            ("count", lambda x, **kwargs: x.count(**kwargs), nb.nancnt_nb),
            ("sum", lambda x, **kwargs: x.sum(**kwargs), nb.nansum_nb),
        ],
    )
    def test_funcs(self, test_name, test_func, test_func_nb):
        # numeric
        assert test_func(df["a"].vbt) == test_func(df["a"])
        pd.testing.assert_series_equal(test_func(df.vbt), test_func(df).rename(test_name))
        pd.testing.assert_series_equal(
            test_func(df.vbt, group_by=group_by),
            pd.Series([test_func(df[["a", "b"]].stack()), test_func(df["c"])], index=["g1", "g2"]).rename(test_name),
        )
        np.testing.assert_array_equal(test_func(df).values, test_func_nb(df.values))
        pd.testing.assert_series_equal(
            test_func(df.vbt, wrap_kwargs=dict(to_timedelta=True)), test_func(df).rename(test_name) * day_dt
        )
        # boolean
        bool_ts = df == df
        assert test_func(bool_ts["a"].vbt) == test_func(bool_ts["a"])
        pd.testing.assert_series_equal(test_func(bool_ts.vbt), test_func(bool_ts).rename(test_name))
        # pandas 3.1 rejects bool * Timedelta; floats also preserve fractional reductions such as mean and std.
        pd.testing.assert_series_equal(
            test_func(bool_ts.vbt, wrap_kwargs=dict(to_timedelta=True)),
            test_func(bool_ts).rename(test_name).astype(float) * day_dt,
        )

    @pytest.mark.parametrize(
        "test_name,test_func",
        [("idxmin", lambda x, **kwargs: x.idxmin(**kwargs)), ("idxmax", lambda x, **kwargs: x.idxmax(**kwargs))],
    )
    def test_arg_funcs(self, test_name, test_func):
        assert test_func(df["a"].vbt) == test_func(df["a"])
        pd.testing.assert_series_equal(test_func(df.vbt), test_func(df).rename(test_name))
        pd.testing.assert_series_equal(
            test_func(df.vbt, group_by=group_by),
            pd.Series(
                [test_func(df[["a", "b"]].stack())[0], test_func(df["c"])], index=["g1", "g2"], dtype="datetime64[ns]"
            ).rename(test_name),
        )

    @pytest.mark.parametrize("method, value", [("idxmin", np.inf), ("idxmax", -np.inf)])
    def test_infinite_extrema(self, method, value):
        """Select the first valid extremum per column and leave all-missing columns empty."""
        frame = pd.DataFrame(
            {
                "infinite": [np.nan, value, value],
                "finite": [np.nan, 1.0, 1.0],
                "first": [value, np.nan, value],
                "missing": [np.nan, np.nan, np.nan],
            },
            index=["start", "middle", "end"],
        )
        assert getattr(frame["infinite"].vbt, method)() == "middle"
        result = getattr(frame.vbt, method)()
        assert result[["infinite", "finite", "first"]].tolist() == ["middle", "middle", "start"]
        assert pd.isna(result["missing"])

    @pytest.mark.parametrize("method, value", [("idxmin", np.inf), ("idxmax", -np.inf)])
    def test_grouped_infinite_extrema(self, method, value):
        """The first valid infinity depends on the group's flattening order."""
        frame = pd.DataFrame([[np.nan, value], [value, np.nan]], index=["first", "second"])
        select = getattr(frame.vbt, method)
        assert select(group_by=True, engine="numba", order="C") == "first"
        assert select(group_by=True, engine="numba", order="F") == "second"

    def test_describe(self):
        pd.testing.assert_series_equal(df["a"].vbt.describe(), df["a"].describe())
        pd.testing.assert_frame_equal(df.vbt.describe(percentiles=None), df.describe(percentiles=None))
        pd.testing.assert_frame_equal(df.vbt.describe(percentiles=[]), df.describe(percentiles=[]))
        test_against = df.describe(percentiles=np.arange(0, 1, 0.1))
        pd.testing.assert_frame_equal(df.vbt.describe(percentiles=np.arange(0, 1, 0.1)), test_against)
        pd.testing.assert_frame_equal(
            df.vbt.describe(percentiles=np.arange(0, 1, 0.1), group_by=group_by),
            pd.DataFrame(
                {
                    "g1": df[["a", "b"]].stack().describe(percentiles=np.arange(0, 1, 0.1)).values,
                    "g2": df["c"].describe(percentiles=np.arange(0, 1, 0.1)).values,
                },
                index=test_against.index,
            ),
        )

    @pytest.mark.parametrize(
        "dtype",
        ["object", "str", "string", "category", pd.CategoricalDtype(["low", "mid", "high"], ordered=True)],
    )
    def test_value_counts_strings(self, dtype):
        sr = pd.Series(["mid", "low", None, "high", "mid"], dtype=dtype)
        expected = sr.value_counts().sort_index()
        value_counts = sr.vbt.value_counts(dropna=True)
        assert value_counts.index.tolist() == expected.index.tolist()
        assert value_counts.tolist() == expected.tolist()
        value_counts = sr.vbt.value_counts()
        assert pd.isnull(value_counts.index[-1])
        assert value_counts.tolist() == [*expected.tolist(), 1]

    @pytest.mark.parametrize("dtype", ["Int64", "category"])
    def test_value_counts_mapping_extension_dtype(self, dtype):
        sr = pd.Series([1, 0, None, 1], dtype=dtype)
        value_counts = sr.vbt.value_counts(mapping={0: "off", 1: "on"})
        assert value_counts.to_dict() == {"off": 1, "on": 2, None: 1}

    def test_value_counts(self):
        pd.testing.assert_series_equal(
            df["a"].vbt.value_counts(),
            pd.Series(
                np.array([1, 1, 1, 1, 1]), index=pd.Index([1.0, 2.0, 3.0, 4.0, np.nan], dtype="float64"), name="a"
            ),
        )
        mapping = {1.0: "one", 2.0: "two", 3.0: "three", 4.0: "four"}
        pd.testing.assert_series_equal(
            df["a"].vbt.value_counts(mapping=mapping),
            pd.Series(
                np.array([1, 1, 1, 1, 1]),
                index=pd.Index(["one", "two", "three", "four", None], dtype="object"),
                name="a",
            ),
        )
        pd.testing.assert_frame_equal(
            df.vbt.value_counts(),
            pd.DataFrame(
                np.array([[1, 1, 2], [1, 1, 2], [1, 1, 0], [1, 1, 0], [1, 1, 1]]),
                index=pd.Index([1.0, 2.0, 3.0, 4.0, np.nan], dtype="float64"),
                columns=df.columns,
            ),
        )
        pd.testing.assert_frame_equal(
            df.vbt.value_counts(group_by=group_by),
            pd.DataFrame(
                np.array([[2, 2], [2, 2], [2, 0], [2, 0], [2, 1]]),
                index=pd.Index([1.0, 2.0, 3.0, 4.0, np.nan], dtype="float64"),
                columns=pd.Index(["g1", "g2"], dtype="object"),
            ),
        )
        pd.testing.assert_frame_equal(
            df.vbt.value_counts(sort=True),
            pd.DataFrame(
                np.array([[1, 1, 2], [1, 1, 2], [1, 1, 1], [1, 1, 0], [1, 1, 0]]),
                index=pd.Index([1.0, 2.0, np.nan, 3.0, 4.0], dtype="float64"),
                columns=df.columns,
            ),
        )
        pd.testing.assert_frame_equal(
            df.vbt.value_counts(sort=True, ascending=True),
            pd.DataFrame(
                np.array([[1, 1, 0], [1, 1, 0], [1, 1, 1], [1, 1, 2], [1, 1, 2]]),
                index=pd.Index([3.0, 4.0, np.nan, 1.0, 2.0], dtype="float64"),
                columns=df.columns,
            ),
        )
        pd.testing.assert_frame_equal(
            df.vbt.value_counts(sort=True, normalize=True),
            pd.DataFrame(
                np.array(
                    [
                        [0.06666666666666667, 0.06666666666666667, 0.13333333333333333],
                        [0.06666666666666667, 0.06666666666666667, 0.13333333333333333],
                        [0.06666666666666667, 0.06666666666666667, 0.06666666666666667],
                        [0.06666666666666667, 0.06666666666666667, 0.0],
                        [0.06666666666666667, 0.06666666666666667, 0.0],
                    ]
                ),
                index=pd.Index([1.0, 2.0, np.nan, 3.0, 4.0], dtype="float64"),
                columns=df.columns,
            ),
        )
        pd.testing.assert_frame_equal(
            df.vbt.value_counts(sort=True, normalize=True, dropna=True),
            pd.DataFrame(
                np.array(
                    [
                        [0.08333333333333333, 0.08333333333333333, 0.16666666666666666],
                        [0.08333333333333333, 0.08333333333333333, 0.16666666666666666],
                        [0.08333333333333333, 0.08333333333333333, 0.0],
                        [0.08333333333333333, 0.08333333333333333, 0.0],
                    ]
                ),
                index=pd.Index([1.0, 2.0, 3.0, 4.0], dtype="float64"),
                columns=df.columns,
            ),
        )

    def test_drawdown(self):
        pd.testing.assert_series_equal(df["a"].vbt.drawdown(), df["a"] / df["a"].expanding().max() - 1)
        pd.testing.assert_frame_equal(df.vbt.drawdown(), df / df.expanding().max() - 1)

    def test_drawdowns(self):
        assert type(df["a"].vbt.drawdowns) is vbt.Drawdowns
        assert df["a"].vbt.drawdowns.wrapper.freq == df["a"].vbt.wrapper.freq
        assert df["a"].vbt.drawdowns.wrapper.ndim == df["a"].ndim
        assert df.vbt.drawdowns.wrapper.ndim == df.ndim

    def test_to_mapped(self):
        np.testing.assert_array_equal(
            df.vbt.to_mapped().values, np.array([1.0, 2.0, 3.0, 4.0, 4.0, 3.0, 2.0, 1.0, 1.0, 2.0, 2.0, 1.0])
        )
        np.testing.assert_array_equal(df.vbt.to_mapped().col_arr, np.array([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2]))
        np.testing.assert_array_equal(df.vbt.to_mapped().idx_arr, np.array([0, 1, 2, 3, 1, 2, 3, 4, 0, 1, 3, 4]))
        np.testing.assert_array_equal(
            df.vbt.to_mapped(dropna=False).values,
            np.array([1.0, 2.0, 3.0, 4.0, np.nan, np.nan, 4.0, 3.0, 2.0, 1.0, 1.0, 2.0, np.nan, 2.0, 1.0]),
        )
        np.testing.assert_array_equal(
            df.vbt.to_mapped(dropna=False).col_arr, np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2])
        )
        np.testing.assert_array_equal(
            df.vbt.to_mapped(dropna=False).idx_arr, np.array([0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0, 1, 2, 3, 4])
        )

    def test_zscore(self):
        pd.testing.assert_series_equal(df["a"].vbt.zscore(), (df["a"] - df["a"].mean()) / df["a"].std(ddof=0))
        pd.testing.assert_frame_equal(df.vbt.zscore(), (df - df.mean()) / df.std(ddof=0))

    def test_split(self):
        splitter = TimeSeriesSplit(n_splits=2)
        (train_df, train_indexes), (test_df, test_indexes) = df["a"].vbt.split(splitter)
        pd.testing.assert_frame_equal(
            train_df,
            pd.DataFrame(
                np.array([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [np.nan, 4.0]]),
                index=pd.RangeIndex(start=0, stop=4, step=1),
                columns=pd.Index([0, 1], dtype="int64", name="split_idx"),
            ),
        )
        target = [
            pd.DatetimeIndex(
                ["2018-01-01", "2018-01-02", "2018-01-03"], dtype="datetime64[ns]", name="split_0", freq=None
            ),
            pd.DatetimeIndex(
                ["2018-01-01", "2018-01-02", "2018-01-03", "2018-01-04"],
                dtype="datetime64[ns]",
                name="split_1",
                freq=None,
            ),
        ]
        for i in range(len(target)):
            pd.testing.assert_index_equal(train_indexes[i], target[i])
        pd.testing.assert_frame_equal(
            test_df,
            pd.DataFrame(
                np.array([[4.0, np.nan]]),
                index=pd.RangeIndex(start=0, stop=1, step=1),
                columns=pd.Index([0, 1], dtype="int64", name="split_idx"),
            ),
        )
        target = [
            pd.DatetimeIndex(["2018-01-04"], dtype="datetime64[ns]", name="split_0", freq=None),
            pd.DatetimeIndex(["2018-01-05"], dtype="datetime64[ns]", name="split_1", freq=None),
        ]
        for i in range(len(target)):
            pd.testing.assert_index_equal(test_indexes[i], target[i])
        (train_df, train_indexes), (test_df, test_indexes) = df.vbt.split(splitter)
        pd.testing.assert_frame_equal(
            train_df,
            pd.DataFrame(
                np.array(
                    [
                        [1.0, np.nan, 1.0, 1.0, np.nan, 1.0],
                        [2.0, 4.0, 2.0, 2.0, 4.0, 2.0],
                        [3.0, 3.0, np.nan, 3.0, 3.0, np.nan],
                        [np.nan, np.nan, np.nan, 4.0, 2.0, 2.0],
                    ]
                ),
                index=pd.RangeIndex(start=0, stop=4, step=1),
                columns=pd.MultiIndex.from_tuples(
                    [(0, "a"), (0, "b"), (0, "c"), (1, "a"), (1, "b"), (1, "c")], names=["split_idx", None]
                ),
            ),
        )
        target = [
            pd.DatetimeIndex(
                ["2018-01-01", "2018-01-02", "2018-01-03"], dtype="datetime64[ns]", name="split_0", freq=None
            ),
            pd.DatetimeIndex(
                ["2018-01-01", "2018-01-02", "2018-01-03", "2018-01-04"],
                dtype="datetime64[ns]",
                name="split_1",
                freq=None,
            ),
        ]
        for i in range(len(target)):
            pd.testing.assert_index_equal(train_indexes[i], target[i])
        pd.testing.assert_frame_equal(
            test_df,
            pd.DataFrame(
                np.array([[4.0, 2.0, 2.0, np.nan, 1.0, 1.0]]),
                index=pd.RangeIndex(start=0, stop=1, step=1),
                columns=pd.MultiIndex.from_tuples(
                    [(0, "a"), (0, "b"), (0, "c"), (1, "a"), (1, "b"), (1, "c")], names=["split_idx", None]
                ),
            ),
        )
        target = [
            pd.DatetimeIndex(["2018-01-04"], dtype="datetime64[ns]", name="split_0", freq=None),
            pd.DatetimeIndex(["2018-01-05"], dtype="datetime64[ns]", name="split_1", freq=None),
        ]
        for i in range(len(target)):
            pd.testing.assert_index_equal(test_indexes[i], target[i])

    def test_range_split(self):
        pd.testing.assert_frame_equal(
            df["a"].vbt.range_split(n=2)[0],
            pd.DataFrame(
                np.array([[1.0, 4.0], [2.0, np.nan]]),
                index=pd.RangeIndex(start=0, stop=2, step=1),
                columns=pd.Index([0, 1], dtype="int64", name="split_idx"),
            ),
        )
        target = [
            pd.DatetimeIndex(["2018-01-01", "2018-01-02"], dtype="datetime64[ns]", name="split_0", freq=None),
            pd.DatetimeIndex(["2018-01-04", "2018-01-05"], dtype="datetime64[ns]", name="split_1", freq=None),
        ]
        for i in range(len(target)):
            pd.testing.assert_index_equal(df["a"].vbt.range_split(n=2)[1][i], target[i])
        pd.testing.assert_frame_equal(
            df["a"].vbt.range_split(range_len=2)[0],
            pd.DataFrame(
                np.array([[1.0, 2.0, 3.0, 4.0], [2.0, 3.0, 4.0, np.nan]]),
                index=pd.RangeIndex(start=0, stop=2, step=1),
                columns=pd.Index([0, 1, 2, 3], dtype="int64", name="split_idx"),
            ),
        )
        target = [
            pd.DatetimeIndex(["2018-01-01", "2018-01-02"], dtype="datetime64[ns]", name="split_0", freq=None),
            pd.DatetimeIndex(["2018-01-02", "2018-01-03"], dtype="datetime64[ns]", name="split_1", freq=None),
            pd.DatetimeIndex(["2018-01-03", "2018-01-04"], dtype="datetime64[ns]", name="split_2", freq=None),
            pd.DatetimeIndex(["2018-01-04", "2018-01-05"], dtype="datetime64[ns]", name="split_3", freq=None),
        ]
        for i in range(len(target)):
            pd.testing.assert_index_equal(df["a"].vbt.range_split(range_len=2)[1][i], target[i])
        pd.testing.assert_frame_equal(
            df["a"].vbt.range_split(range_len=2, n=3)[0],
            pd.DataFrame(
                np.array([[1.0, 3.0, 4.0], [2.0, 4.0, np.nan]]),
                index=pd.RangeIndex(start=0, stop=2, step=1),
                columns=pd.Index([0, 1, 2], dtype="int64", name="split_idx"),
            ),
        )
        target = [
            pd.DatetimeIndex(["2018-01-01", "2018-01-02"], dtype="datetime64[ns]", name="split_0", freq=None),
            pd.DatetimeIndex(["2018-01-03", "2018-01-04"], dtype="datetime64[ns]", name="split_1", freq=None),
            pd.DatetimeIndex(["2018-01-04", "2018-01-05"], dtype="datetime64[ns]", name="split_2", freq=None),
        ]
        for i in range(len(target)):
            pd.testing.assert_index_equal(df["a"].vbt.range_split(range_len=2, n=3)[1][i], target[i])
        pd.testing.assert_frame_equal(
            df["a"].vbt.range_split(range_len=3, n=2)[0],
            pd.DataFrame(
                np.array([[1.0, 3.0], [2.0, 4.0], [3.0, np.nan]]),
                index=pd.RangeIndex(start=0, stop=3, step=1),
                columns=pd.Index([0, 1], dtype="int64", name="split_idx"),
            ),
        )
        target = [
            pd.DatetimeIndex(
                ["2018-01-01", "2018-01-02", "2018-01-03"], dtype="datetime64[ns]", name="split_0", freq=None
            ),
            pd.DatetimeIndex(
                ["2018-01-03", "2018-01-04", "2018-01-05"], dtype="datetime64[ns]", name="split_1", freq=None
            ),
        ]
        for i in range(len(target)):
            pd.testing.assert_index_equal(df["a"].vbt.range_split(range_len=3, n=2)[1][i], target[i])
        pd.testing.assert_frame_equal(
            df.vbt.range_split(n=2)[0],
            pd.DataFrame(
                np.array([[1.0, np.nan, 1.0, 4.0, 2.0, 2.0], [2.0, 4.0, 2.0, np.nan, 1.0, 1.0]]),
                index=pd.RangeIndex(start=0, stop=2, step=1),
                columns=pd.MultiIndex.from_arrays(
                    [
                        pd.Index([0, 0, 0, 1, 1, 1], dtype="int64", name="split_idx"),
                        pd.Index(["a", "b", "c", "a", "b", "c"], dtype="object"),
                    ]
                ),
            ),
        )
        target = [
            pd.DatetimeIndex(["2018-01-01", "2018-01-02"], dtype="datetime64[ns]", name="split_0", freq=None),
            pd.DatetimeIndex(["2018-01-04", "2018-01-05"], dtype="datetime64[ns]", name="split_1", freq=None),
        ]
        for i in range(len(target)):
            pd.testing.assert_index_equal(df.vbt.range_split(n=2)[1][i], target[i])
        pd.testing.assert_frame_equal(
            df.vbt.range_split(start_idxs=[0, 1], end_idxs=[2, 3])[0],
            pd.DataFrame(
                np.array(
                    [
                        [1.0, np.nan, 1.0, 2.0, 4.0, 2.0],
                        [2.0, 4.0, 2.0, 3.0, 3.0, np.nan],
                        [3.0, 3.0, np.nan, 4.0, 2.0, 2.0],
                    ]
                ),
                index=pd.RangeIndex(start=0, stop=3, step=1),
                columns=pd.MultiIndex.from_arrays(
                    [
                        pd.Index([0, 0, 0, 1, 1, 1], dtype="int64", name="split_idx"),
                        pd.Index(["a", "b", "c", "a", "b", "c"], dtype="object"),
                    ]
                ),
            ),
        )
        target = [
            pd.DatetimeIndex(
                ["2018-01-01", "2018-01-02", "2018-01-03"], dtype="datetime64[ns]", name="split_0", freq=None
            ),
            pd.DatetimeIndex(
                ["2018-01-02", "2018-01-03", "2018-01-04"], dtype="datetime64[ns]", name="split_1", freq=None
            ),
        ]
        for i in range(len(target)):
            pd.testing.assert_index_equal(df.vbt.range_split(start_idxs=[0, 1], end_idxs=[2, 3])[1][i], target[i])
        pd.testing.assert_frame_equal(
            df.vbt.range_split(start_idxs=df.index[[0, 1]], end_idxs=df.index[[2, 3]])[0],
            pd.DataFrame(
                np.array(
                    [
                        [1.0, np.nan, 1.0, 2.0, 4.0, 2.0],
                        [2.0, 4.0, 2.0, 3.0, 3.0, np.nan],
                        [3.0, 3.0, np.nan, 4.0, 2.0, 2.0],
                    ]
                ),
                index=pd.RangeIndex(start=0, stop=3, step=1),
                columns=pd.MultiIndex.from_arrays(
                    [
                        pd.Index([0, 0, 0, 1, 1, 1], dtype="int64", name="split_idx"),
                        pd.Index(["a", "b", "c", "a", "b", "c"], dtype="object"),
                    ]
                ),
            ),
        )
        target = [
            pd.DatetimeIndex(
                ["2018-01-01", "2018-01-02", "2018-01-03"], dtype="datetime64[ns]", name="split_0", freq=None
            ),
            pd.DatetimeIndex(
                ["2018-01-02", "2018-01-03", "2018-01-04"], dtype="datetime64[ns]", name="split_1", freq=None
            ),
        ]
        for i in range(len(target)):
            pd.testing.assert_index_equal(
                df.vbt.range_split(start_idxs=df.index[[0, 1]], end_idxs=df.index[[2, 3]])[1][i], target[i]
            )
        pd.testing.assert_frame_equal(
            df.vbt.range_split(start_idxs=df.index[[0]], end_idxs=df.index[[2, 3]])[0],
            pd.DataFrame(
                np.array(
                    [
                        [1.0, np.nan, 1.0, 1.0, np.nan, 1.0],
                        [2.0, 4.0, 2.0, 2.0, 4.0, 2.0],
                        [3.0, 3.0, np.nan, 3.0, 3.0, np.nan],
                        [np.nan, np.nan, np.nan, 4.0, 2.0, 2.0],
                    ]
                ),
                index=pd.RangeIndex(start=0, stop=4, step=1),
                columns=pd.MultiIndex.from_arrays(
                    [
                        pd.Index([0, 0, 0, 1, 1, 1], dtype="int64", name="split_idx"),
                        pd.Index(["a", "b", "c", "a", "b", "c"], dtype="object"),
                    ]
                ),
            ),
        )
        target = [
            pd.DatetimeIndex(
                ["2018-01-01", "2018-01-02", "2018-01-03"], dtype="datetime64[ns]", name="split_0", freq=None
            ),
            pd.DatetimeIndex(
                ["2018-01-01", "2018-01-02", "2018-01-03", "2018-01-04"],
                dtype="datetime64[ns]",
                name="split_1",
                freq=None,
            ),
        ]
        for i in range(len(target)):
            pd.testing.assert_index_equal(
                df.vbt.range_split(start_idxs=df.index[[0]], end_idxs=df.index[[2, 3]])[1][i], target[i]
            )
        with pytest.raises(Exception):
            df.vbt.range_split()
        with pytest.raises(Exception):
            df.vbt.range_split(start_idxs=[0, 1])
        with pytest.raises(Exception):
            df.vbt.range_split(end_idxs=[2, 4])
        with pytest.raises(Exception):
            df.vbt.range_split(min_len=10)
        with pytest.raises(Exception):
            df.vbt.range_split(n=10)

    @pytest.mark.parametrize("set_lens", [((2,), (2, 1)), ((2, 1), (2,))])
    def test_split_rejects_inconsistent_set_counts(self, set_lens):
        with pytest.raises(ValueError, match="same number of sets"):
            df["a"].vbt.rolling_split(window_len=4, set_lens=set_lens)

    def test_split_allows_different_set_lengths(self):
        (_, train_indexes), (_, test_indexes) = df["a"].vbt.rolling_split(window_len=4, set_lens=((2,), (3,)))
        for i, train_len in enumerate((2, 3)):
            assert train_indexes[i].equals(df.index[i : i + train_len])
            assert test_indexes[i].equals(df.index[i + train_len : i + 4])

    def test_rolling_split(self):
        (df1, indexes1), (df2, indexes2), (df3, indexes3) = df["a"].vbt.rolling_split(
            window_len=4, set_lens=(1, 1), left_to_right=False
        )
        pd.testing.assert_frame_equal(
            df1,
            pd.DataFrame(
                np.array([[1.0, 2.0], [2.0, 3.0]]),
                index=pd.RangeIndex(start=0, stop=2, step=1),
                columns=pd.Index([0, 1], dtype="int64", name="split_idx"),
            ),
        )
        target = [
            pd.DatetimeIndex(["2018-01-01", "2018-01-02"], dtype="datetime64[ns]", name="split_0", freq=None),
            pd.DatetimeIndex(["2018-01-02", "2018-01-03"], dtype="datetime64[ns]", name="split_1", freq=None),
        ]
        for i in range(len(target)):
            pd.testing.assert_index_equal(indexes1[i], target[i])
        pd.testing.assert_frame_equal(
            df2,
            pd.DataFrame(
                np.array([[3.0, 4.0]]),
                index=pd.RangeIndex(start=0, stop=1, step=1),
                columns=pd.Index([0, 1], dtype="int64", name="split_idx"),
            ),
        )
        target = [
            pd.DatetimeIndex(["2018-01-03"], dtype="datetime64[ns]", name="split_0", freq=None),
            pd.DatetimeIndex(["2018-01-04"], dtype="datetime64[ns]", name="split_1", freq=None),
        ]
        for i in range(len(target)):
            pd.testing.assert_index_equal(indexes2[i], target[i])
        pd.testing.assert_frame_equal(
            df3,
            pd.DataFrame(
                np.array([[4.0, np.nan]]),
                index=pd.RangeIndex(start=0, stop=1, step=1),
                columns=pd.Index([0, 1], dtype="int64", name="split_idx"),
            ),
        )
        target = [
            pd.DatetimeIndex(["2018-01-04"], dtype="datetime64[ns]", name="split_0", freq=None),
            pd.DatetimeIndex(["2018-01-05"], dtype="datetime64[ns]", name="split_1", freq=None),
        ]
        for i in range(len(target)):
            pd.testing.assert_index_equal(indexes3[i], target[i])
        (df1, indexes1), (df2, indexes2), (df3, indexes3) = df["a"].vbt.rolling_split(
            window_len=4, set_lens=(1, 1), left_to_right=True
        )
        pd.testing.assert_frame_equal(
            df1,
            pd.DataFrame(
                np.array([[1.0, 2.0]]),
                index=pd.RangeIndex(start=0, stop=1, step=1),
                columns=pd.Index([0, 1], dtype="int64", name="split_idx"),
            ),
        )
        target = [
            pd.DatetimeIndex(["2018-01-01"], dtype="datetime64[ns]", name="split_0", freq=None),
            pd.DatetimeIndex(["2018-01-02"], dtype="datetime64[ns]", name="split_1", freq=None),
        ]
        for i in range(len(target)):
            pd.testing.assert_index_equal(indexes1[i], target[i])
        pd.testing.assert_frame_equal(
            df2,
            pd.DataFrame(
                np.array([[2.0, 3.0]]),
                index=pd.RangeIndex(start=0, stop=1, step=1),
                columns=pd.Index([0, 1], dtype="int64", name="split_idx"),
            ),
        )
        target = [
            pd.DatetimeIndex(["2018-01-02"], dtype="datetime64[ns]", name="split_0", freq=None),
            pd.DatetimeIndex(["2018-01-03"], dtype="datetime64[ns]", name="split_1", freq=None),
        ]
        for i in range(len(target)):
            pd.testing.assert_index_equal(indexes2[i], target[i])
        pd.testing.assert_frame_equal(
            df3,
            pd.DataFrame(
                np.array([[3.0, 4.0], [4.0, np.nan]]),
                index=pd.RangeIndex(start=0, stop=2, step=1),
                columns=pd.Index([0, 1], dtype="int64", name="split_idx"),
            ),
        )
        target = [
            pd.DatetimeIndex(["2018-01-03", "2018-01-04"], dtype="datetime64[ns]", name="split_0", freq=None),
            pd.DatetimeIndex(["2018-01-04", "2018-01-05"], dtype="datetime64[ns]", name="split_1", freq=None),
        ]
        for i in range(len(target)):
            pd.testing.assert_index_equal(indexes3[i], target[i])
        (df1, indexes1), (df2, indexes2), (df3, indexes3) = df["a"].vbt.rolling_split(
            window_len=4, set_lens=(0.25, 0.25), left_to_right=[False, True]
        )
        pd.testing.assert_frame_equal(
            df1,
            pd.DataFrame(
                np.array([[1.0, 2.0], [2.0, np.nan]]),
                index=pd.RangeIndex(start=0, stop=2, step=1),
                columns=pd.Index([0, 1], dtype="int64", name="split_idx"),
            ),
        )
        target = [
            pd.DatetimeIndex(["2018-01-01", "2018-01-02"], dtype="datetime64[ns]", name="split_0", freq=None),
            pd.DatetimeIndex(["2018-01-02"], dtype="datetime64[ns]", name="split_1", freq=None),
        ]
        for i in range(len(target)):
            pd.testing.assert_index_equal(indexes1[i], target[i])
        pd.testing.assert_frame_equal(
            df2,
            pd.DataFrame(
                np.array([[3.0, 3.0]]),
                index=pd.RangeIndex(start=0, stop=1, step=1),
                columns=pd.Index([0, 1], dtype="int64", name="split_idx"),
            ),
        )
        target = [
            pd.DatetimeIndex(["2018-01-03"], dtype="datetime64[ns]", name="split_0", freq=None),
            pd.DatetimeIndex(["2018-01-03"], dtype="datetime64[ns]", name="split_1", freq=None),
        ]
        for i in range(len(target)):
            pd.testing.assert_index_equal(indexes2[i], target[i])
        pd.testing.assert_frame_equal(
            df3,
            pd.DataFrame(
                np.array([[4.0, 4.0], [np.nan, np.nan]]),
                index=pd.RangeIndex(start=0, stop=2, step=1),
                columns=pd.Index([0, 1], dtype="int64", name="split_idx"),
            ),
        )
        target = [
            pd.DatetimeIndex(["2018-01-04"], dtype="datetime64[ns]", name="split_0", freq=None),
            pd.DatetimeIndex(["2018-01-04", "2018-01-05"], dtype="datetime64[ns]", name="split_1", freq=None),
        ]
        for i in range(len(target)):
            pd.testing.assert_index_equal(indexes3[i], target[i])
        df1, indexes1 = df["a"].vbt.rolling_split(window_len=2, n=2)
        pd.testing.assert_frame_equal(
            df1,
            pd.DataFrame(
                np.array([[1.0, 4.0], [2.0, np.nan]]),
                index=pd.RangeIndex(start=0, stop=2, step=1),
                columns=pd.Index([0, 1], dtype="int64", name="split_idx"),
            ),
        )
        target = [
            pd.DatetimeIndex(["2018-01-01", "2018-01-02"], dtype="datetime64[ns]", name="split_0", freq=None),
            pd.DatetimeIndex(["2018-01-04", "2018-01-05"], dtype="datetime64[ns]", name="split_1", freq=None),
        ]
        df1, indexes1 = df["a"].vbt.rolling_split(window_len=0.4, n=2)
        pd.testing.assert_frame_equal(
            df1,
            pd.DataFrame(
                np.array([[1.0, 4.0], [2.0, np.nan]]),
                index=pd.RangeIndex(start=0, stop=2, step=1),
                columns=pd.Index([0, 1], dtype="int64", name="split_idx"),
            ),
        )
        target = [
            pd.DatetimeIndex(["2018-01-01", "2018-01-02"], dtype="datetime64[ns]", name="split_0", freq=None),
            pd.DatetimeIndex(["2018-01-04", "2018-01-05"], dtype="datetime64[ns]", name="split_1", freq=None),
        ]
        for i in range(len(target)):
            pd.testing.assert_index_equal(indexes1[i], target[i])
        with pytest.raises(Exception):
            df.vbt.rolling_split()
        with pytest.raises(Exception):
            df.vbt.rolling_split(window_len=3, set_lens=(3, 1))
        with pytest.raises(Exception):
            df.vbt.rolling_split(window_len=1, set_lens=(1, 1))
        with pytest.raises(Exception):
            df.vbt.rolling_split(n=2, min_len=10)
        with pytest.raises(Exception):
            df.vbt.rolling_split(n=10)

    def test_expanding_split(self):
        (df1, indexes1), (df2, indexes2), (df3, indexes3) = df["a"].vbt.expanding_split(
            min_len=4, set_lens=(1, 1), left_to_right=False
        )
        pd.testing.assert_frame_equal(
            df1,
            pd.DataFrame(
                np.array([[1.0, 1.0], [2.0, 2.0], [np.nan, 3.0]]),
                index=pd.RangeIndex(start=0, stop=3, step=1),
                columns=pd.Index([0, 1], dtype="int64", name="split_idx"),
            ),
        )
        target = [
            pd.DatetimeIndex(["2018-01-01", "2018-01-02"], dtype="datetime64[ns]", name="split_0", freq=None),
            pd.DatetimeIndex(
                ["2018-01-01", "2018-01-02", "2018-01-03"], dtype="datetime64[ns]", name="split_1", freq=None
            ),
        ]
        for i in range(len(target)):
            pd.testing.assert_index_equal(indexes1[i], target[i])
        pd.testing.assert_frame_equal(
            df2,
            pd.DataFrame(
                np.array([[3.0, 4.0]]),
                index=pd.RangeIndex(start=0, stop=1, step=1),
                columns=pd.Index([0, 1], dtype="int64", name="split_idx"),
            ),
        )
        target = [
            pd.DatetimeIndex(["2018-01-03"], dtype="datetime64[ns]", name="split_0", freq=None),
            pd.DatetimeIndex(["2018-01-04"], dtype="datetime64[ns]", name="split_1", freq=None),
        ]
        for i in range(len(target)):
            pd.testing.assert_index_equal(indexes2[i], target[i])
        pd.testing.assert_frame_equal(
            df3,
            pd.DataFrame(
                np.array([[4.0, np.nan]]),
                index=pd.RangeIndex(start=0, stop=1, step=1),
                columns=pd.Index([0, 1], dtype="int64", name="split_idx"),
            ),
        )
        target = [
            pd.DatetimeIndex(["2018-01-04"], dtype="datetime64[ns]", name="split_0", freq=None),
            pd.DatetimeIndex(["2018-01-05"], dtype="datetime64[ns]", name="split_1", freq=None),
        ]
        for i in range(len(target)):
            pd.testing.assert_index_equal(indexes3[i], target[i])
        df1, indexes1 = df["a"].vbt.expanding_split(n=2, min_len=2)
        pd.testing.assert_frame_equal(
            df1,
            pd.DataFrame(
                np.array([[1.0, 1.0], [2.0, 2.0], [np.nan, 3.0], [np.nan, 4.0], [np.nan, np.nan]]),
                index=pd.RangeIndex(start=0, stop=5, step=1),
                columns=pd.Index([0, 1], dtype="int64", name="split_idx"),
            ),
        )
        target = [
            pd.DatetimeIndex(["2018-01-01", "2018-01-02"], dtype="datetime64[ns]", name="split_0", freq=None),
            pd.DatetimeIndex(
                ["2018-01-01", "2018-01-02", "2018-01-03", "2018-01-04", "2018-01-05"],
                dtype="datetime64[ns]",
                name="split_1",
                freq=None,
            ),
        ]
        for i in range(len(target)):
            pd.testing.assert_index_equal(indexes1[i], target[i])
        with pytest.raises(Exception):
            df.vbt.expanding_split(n=2, min_len=10)
        with pytest.raises(Exception):
            df.vbt.expanding_split(n=10)

    def test_crossed_above(self):
        sr1 = pd.Series([np.nan, 3, 2, 1, 2, 3, 4])
        sr2 = pd.Series([1, 2, 3, 4, 3, 2, 1])
        pd.testing.assert_series_equal(
            sr1.vbt.crossed_above(sr2), pd.Series([False, False, False, False, False, True, False])
        )
        pd.testing.assert_series_equal(
            sr1.vbt.crossed_above(sr2, wait=1), pd.Series([False, False, False, False, False, False, True])
        )
        sr3 = pd.Series([1, 2, 3, np.nan, 5, 1, 5])
        sr4 = pd.Series([3, 2, 1, 1, 1, 5, 1])
        pd.testing.assert_series_equal(
            sr3.vbt.crossed_above(sr4), pd.Series([False, False, True, False, False, False, True])
        )
        pd.testing.assert_series_equal(
            sr3.vbt.crossed_above(sr4, wait=1), pd.Series([False, False, False, False, False, False, False])
        )

    def test_crossed_below(self):
        sr1 = pd.Series([np.nan, 3, 2, 1, 2, 3, 4])
        sr2 = pd.Series([1, 2, 3, 4, 3, 2, 1])
        pd.testing.assert_series_equal(
            sr1.vbt.crossed_below(sr2), pd.Series([False, False, True, False, False, False, False])
        )
        pd.testing.assert_series_equal(
            sr1.vbt.crossed_below(sr2, wait=1), pd.Series([False, False, False, True, False, False, False])
        )
        sr3 = pd.Series([1, 2, 3, np.nan, 5, 1, 5])
        sr4 = pd.Series([3, 2, 1, 1, 1, 5, 1])
        pd.testing.assert_series_equal(
            sr3.vbt.crossed_above(sr4), pd.Series([False, False, True, False, False, False, True])
        )
        pd.testing.assert_series_equal(
            sr3.vbt.crossed_above(sr4, wait=1), pd.Series([False, False, False, False, False, False, False])
        )

    def test_crossed_touch(self):
        # Touching the other array after a crossover isn't a new crossover
        sr = pd.Series([1.0, 3.0, 2.0, 3.0, 3.0, 1.0, 2.0, 3.0, 3.0])
        above = pd.Series([False, True, False, False, False, False, False, True, False])
        above_wait = pd.Series([False, False, False, False, False, False, False, False, True])
        pd.testing.assert_series_equal(sr.vbt.crossed_above(2), above)
        pd.testing.assert_series_equal(sr.vbt.crossed_above(2, wait=1), above_wait)
        pd.testing.assert_series_equal((-sr).vbt.crossed_below(-2), above)
        pd.testing.assert_series_equal((-sr).vbt.crossed_below(-2, wait=1), above_wait)
        df = pd.DataFrame({"a": sr, "b": -sr})
        pd.testing.assert_frame_equal(
            df.vbt.crossed_above([[2, -2]]),
            pd.DataFrame({"a": above, "b": [False, False, False, False, False, True, False, False, False]}),
        )

    def test_crossed_below_nb(self):
        sr1 = np.array([np.nan, 3, 2, 1, 2, 3, 4])
        sr2 = np.array([1, 2, 3, 4, 3, 2, 1])
        np.testing.assert_array_equal(
            nb.crossed_below_1d_nb(sr1, sr2), np.array([False, False, True, False, False, False, False])
        )
        np.testing.assert_array_equal(
            nb.crossed_below_1d_nb(sr1, sr2, wait=1), np.array([False, False, False, True, False, False, False])
        )
        np.testing.assert_array_equal(nb.crossed_below_1d_nb(sr1, sr2), nb.crossed_above_1d_nb(sr2, sr1))
        sr3 = np.array([1, 2, 3, np.nan, 5, 1, 5])
        sr4 = np.array([3, 2, 1, 1, 1, 5, 1])
        np.testing.assert_array_equal(
            nb.crossed_below_1d_nb(sr3, sr4), np.array([False, False, False, False, False, True, False])
        )
        arr1 = np.vstack([sr1, sr3]).T
        arr2 = np.vstack([sr2, sr4]).T
        np.testing.assert_array_equal(
            nb.crossed_below_nb(arr1, arr2),
            np.vstack([nb.crossed_below_1d_nb(sr1, sr2), nb.crossed_below_1d_nb(sr3, sr4)]).T,
        )
        np.testing.assert_array_equal(
            pd.Series(sr1).vbt.crossed_below(pd.Series(sr2)).values, nb.crossed_below_1d_nb(sr1, sr2)
        )

    def test_stats(self):
        stats_index = pd.Index(
            ["Start", "End", "Period", "Count", "Mean", "Std", "Min", "Median", "Max", "Min Index", "Max Index"],
            dtype="object",
        )
        pd.testing.assert_series_equal(
            df.vbt.stats(),
            pd.Series(
                [
                    pd.Timestamp("2018-01-01 00:00:00"),
                    pd.Timestamp("2018-01-05 00:00:00"),
                    pd.Timedelta("5 days 00:00:00"),
                    4.0,
                    2.1666666666666665,
                    1.0531130555537456,
                    1.0,
                    2.1666666666666665,
                    3.3333333333333335,
                ],
                index=stats_index[:-2],
                name="agg_func_mean",
            ),
        )
        pd.testing.assert_series_equal(
            df.vbt.stats(column="a"),
            pd.Series(
                [
                    pd.Timestamp("2018-01-01 00:00:00"),
                    pd.Timestamp("2018-01-05 00:00:00"),
                    pd.Timedelta("5 days 00:00:00"),
                    4,
                    2.5,
                    1.2909944487358056,
                    1.0,
                    2.5,
                    4.0,
                    pd.Timestamp("2018-01-01 00:00:00"),
                    pd.Timestamp("2018-01-04 00:00:00"),
                ],
                index=stats_index,
                name="a",
            ),
        )
        pd.testing.assert_series_equal(
            df.vbt.stats(column="g1", group_by=group_by),
            pd.Series(
                [
                    pd.Timestamp("2018-01-01 00:00:00"),
                    pd.Timestamp("2018-01-05 00:00:00"),
                    pd.Timedelta("5 days 00:00:00"),
                    8,
                    2.5,
                    1.1952286093343936,
                    1.0,
                    2.5,
                    4.0,
                    pd.Timestamp("2018-01-01 00:00:00"),
                    pd.Timestamp("2018-01-02 00:00:00"),
                ],
                index=stats_index,
                name="g1",
            ),
        )
        pd.testing.assert_series_equal(df["c"].vbt.stats(), df.vbt.stats(column="c"))
        pd.testing.assert_series_equal(df["c"].vbt.stats(), df.vbt.stats(column="c", group_by=False))
        pd.testing.assert_series_equal(
            df.vbt(group_by=group_by)["g2"].stats(), df.vbt(group_by=group_by).stats(column="g2")
        )
        pd.testing.assert_series_equal(
            df.vbt(group_by=group_by)["g2"].stats(), df.vbt.stats(column="g2", group_by=group_by)
        )
        stats_df = df.vbt.stats(agg_func=None)
        assert stats_df.shape == (3, 11)
        pd.testing.assert_index_equal(stats_df.index, df.vbt.wrapper.columns)
        pd.testing.assert_index_equal(stats_df.columns, stats_index)

    def test_stats_mapping(self):
        mapping = {x: "test_" + str(x) for x in pd.unique(df.values.flatten())}
        stats_index = pd.Index(
            [
                "Start",
                "End",
                "Period",
                "Value Counts: test_1.0",
                "Value Counts: test_2.0",
                "Value Counts: test_3.0",
                "Value Counts: test_4.0",
                "Value Counts: test_nan",
            ],
            dtype="object",
        )
        pd.testing.assert_series_equal(
            df.vbt(mapping=mapping).stats(),
            pd.Series(
                [
                    pd.Timestamp("2018-01-01 00:00:00"),
                    pd.Timestamp("2018-01-05 00:00:00"),
                    pd.Timedelta("5 days 00:00:00"),
                    1.3333333333333333,
                    1.3333333333333333,
                    0.6666666666666666,
                    0.6666666666666666,
                    1.0,
                ],
                index=stats_index,
                name="agg_func_mean",
            ),
        )
        pd.testing.assert_series_equal(
            df.vbt(mapping=mapping).stats(column="a"),
            pd.Series(
                [
                    pd.Timestamp("2018-01-01 00:00:00"),
                    pd.Timestamp("2018-01-05 00:00:00"),
                    pd.Timedelta("5 days 00:00:00"),
                    1,
                    1,
                    1,
                    1,
                    1,
                ],
                index=stats_index,
                name="a",
            ),
        )
        pd.testing.assert_series_equal(
            df.vbt(mapping=mapping).stats(column="g1", group_by=group_by),
            pd.Series(
                [
                    pd.Timestamp("2018-01-01 00:00:00"),
                    pd.Timestamp("2018-01-05 00:00:00"),
                    pd.Timedelta("5 days 00:00:00"),
                    2,
                    2,
                    2,
                    2,
                    2,
                ],
                index=stats_index,
                name="g1",
            ),
        )
        pd.testing.assert_series_equal(df.vbt(mapping=mapping).stats(), df.vbt.stats(settings=dict(mapping=mapping)))
        pd.testing.assert_series_equal(
            df["c"].vbt(mapping=mapping).stats(settings=dict(incl_all_keys=True)),
            df.vbt(mapping=mapping).stats(column="c"),
        )
        pd.testing.assert_series_equal(
            df["c"].vbt(mapping=mapping).stats(settings=dict(incl_all_keys=True)),
            df.vbt(mapping=mapping).stats(column="c", group_by=False),
        )
        pd.testing.assert_series_equal(
            df.vbt(mapping=mapping, group_by=group_by)["g2"].stats(settings=dict(incl_all_keys=True)),
            df.vbt(mapping=mapping, group_by=group_by).stats(column="g2"),
        )
        pd.testing.assert_series_equal(
            df.vbt(mapping=mapping, group_by=group_by)["g2"].stats(settings=dict(incl_all_keys=True)),
            df.vbt(mapping=mapping).stats(column="g2", group_by=group_by),
        )
        stats_df = df.vbt(mapping=mapping).stats(agg_func=None)
        assert stats_df.shape == (3, 8)
        pd.testing.assert_index_equal(stats_df.index, df.vbt.wrapper.columns)
        pd.testing.assert_index_equal(stats_df.columns, stats_index)

    def test_ohlcv_stats_nan(self):
        ohlcv = pd.DataFrame(
            {
                "Open": [np.nan, 10.0, 11.0, np.nan],
                "High": [np.nan, 12.0, 13.0, np.nan],
                "Low": [np.nan, 9.0, 10.0, np.nan],
                "Close": [np.nan, 11.0, 12.0, np.nan],
                "Volume": [np.nan, 200.0, 100.0, np.nan],
            }
        )
        metrics = [
            "first_price",
            "lowest_price",
            "highest_price",
            "last_price",
            "first_volume",
            "lowest_volume",
            "highest_volume",
            "last_volume",
        ]
        stats = ohlcv.vbt.ohlcv.stats(metrics=metrics)
        assert stats.tolist() == [10.0, 9.0, 13.0, 12.0, 200.0, 100.0, 200.0, 100.0]

        # Without any valid value there is nothing to report
        assert (ohlcv * np.nan).vbt.ohlcv.stats(metrics=metrics).isnull().all()
