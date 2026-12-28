from datetime import datetime

import numpy as np
import pandas as pd
import pytest

import vectorbt as vbt

close_ts = pd.DataFrame(
    {"a": [1, 2, 1, 2, 3, 2], "b": [3, 2, 3, 2, 1, 2]},
    index=pd.Index(
        [
            datetime(2020, 1, 1),
            datetime(2020, 1, 2),
            datetime(2020, 1, 3),
            datetime(2020, 1, 4),
            datetime(2020, 1, 5),
            datetime(2020, 1, 6),
        ]
    ),
)

pos_ths = [np.array([1, 1 / 2]), np.array([2, 1 / 2]), np.array([3, 1 / 2])]
neg_ths = [np.array([1 / 2, 1 / 3]), np.array([1 / 2, 2 / 3]), np.array([1 / 2, 3 / 4])]


# ############# Global ############# #


def setup_module():
    vbt.settings.numba["check_func_suffix"] = True
    vbt.settings.caching.enabled = False
    vbt.settings.caching.whitelist = []
    vbt.settings.caching.blacklist = []


def teardown_module():
    vbt.settings.reset()


# ############# generators.py ############# #


class TestGenerators:
    def test_FMEAN(self):
        pd.testing.assert_frame_equal(
            vbt.FMEAN.run(close_ts, window=(2, 3), ewm=False).fmean,
            pd.DataFrame(
                np.array(
                    [
                        [1.5, 2.5, 1.6666666666666667, 2.3333333333333335],
                        [1.5, 2.5, 2.0, 2.0],
                        [2.5, 1.5, 2.3333333333333335, 1.6666666666666667],
                        [2.5, 1.5, np.nan, np.nan],
                        [np.nan, np.nan, np.nan, np.nan],
                        [np.nan, np.nan, np.nan, np.nan],
                    ]
                ),
                index=close_ts.index,
                columns=pd.MultiIndex.from_tuples(
                    [
                        (2, False, "a"),
                        (2, False, "b"),
                        (3, False, "a"),
                        (3, False, "b"),
                    ],
                    names=["fmean_window", "fmean_ewm", None],
                ),
            ),
        )
        pd.testing.assert_frame_equal(
            vbt.FMEAN.run(close_ts, window=(2, 3), ewm=True).fmean,
            pd.DataFrame(
                np.array(
                    [
                        [1.8024691358024691, 2.197530864197531, 1.8125, 2.1875],
                        [1.4074074074074074, 2.5925925925925926, 1.625, 2.375],
                        [2.2222222222222223, 1.7777777777777777, 2.25, 1.75],
                        [2.666666666666667, 1.3333333333333335, np.nan, np.nan],
                        [np.nan, np.nan, np.nan, np.nan],
                        [np.nan, np.nan, np.nan, np.nan],
                    ]
                ),
                index=close_ts.index,
                columns=pd.MultiIndex.from_tuples(
                    [
                        (2, True, "a"),
                        (2, True, "b"),
                        (3, True, "a"),
                        (3, True, "b"),
                    ],
                    names=["fmean_window", "fmean_ewm", None],
                ),
            ),
        )

    @pytest.mark.parametrize("ddof", [0, 1])
    @pytest.mark.parametrize("adjust", [False, True])
    @pytest.mark.parametrize("ewm", [False, True])
    def test_FSTD(self, ddof, adjust, ewm):
        expected = {}
        for window in (2, 3):
            reversed_close = close_ts.iloc[::-1]
            if ewm:
                values = reversed_close.ewm(span=window, min_periods=window, adjust=adjust).std(bias=ddof == 0)
            else:
                values = reversed_close.rolling(window).std(ddof=ddof)
            expected[(window, ewm)] = values.iloc[::-1].shift(-1)
        expected = pd.concat(expected, axis=1)
        expected.columns.names = ["fstd_window", "fstd_ewm", None]
        kwargs = {} if ddof == 0 else dict(ddof=ddof)
        actual = vbt.FSTD.run(close_ts, window=(2, 3), ewm=ewm, adjust=adjust, engine="numba", **kwargs).fstd
        pd.testing.assert_frame_equal(actual, expected)

    def test_FMIN(self):
        pd.testing.assert_frame_equal(
            vbt.FMIN.run(close_ts, window=(2, 3)).fmin,
            pd.DataFrame(
                np.array(
                    [
                        [1.0, 2.0, 1.0, 2.0],
                        [1.0, 2.0, 1.0, 1.0],
                        [2.0, 1.0, 2.0, 1.0],
                        [2.0, 1.0, np.nan, np.nan],
                        [np.nan, np.nan, np.nan, np.nan],
                        [np.nan, np.nan, np.nan, np.nan],
                    ]
                ),
                index=close_ts.index,
                columns=pd.MultiIndex.from_tuples(
                    [
                        (2, "a"),
                        (2, "b"),
                        (3, "a"),
                        (3, "b"),
                    ],
                    names=["fmin_window", None],
                ),
            ),
        )

    def test_FMAX(self):
        pd.testing.assert_frame_equal(
            vbt.FMAX.run(close_ts, window=(2, 3)).fmax,
            pd.DataFrame(
                np.array(
                    [
                        [2.0, 3.0, 2.0, 3.0],
                        [2.0, 3.0, 3.0, 3.0],
                        [3.0, 2.0, 3.0, 2.0],
                        [3.0, 2.0, np.nan, np.nan],
                        [np.nan, np.nan, np.nan, np.nan],
                        [np.nan, np.nan, np.nan, np.nan],
                    ]
                ),
                index=close_ts.index,
                columns=pd.MultiIndex.from_tuples(
                    [
                        (2, "a"),
                        (2, "b"),
                        (3, "a"),
                        (3, "b"),
                    ],
                    names=["fmax_window", None],
                ),
            ),
        )

    def test_FIXLB(self):
        pd.testing.assert_frame_equal(
            vbt.FIXLB.run(close_ts, n=(2, 3)).labels,
            pd.DataFrame(
                np.array(
                    [
                        [0.0, 0.0, 1.0, -0.3333333333333333],
                        [0.0, 0.0, 0.5, -0.5],
                        [2.0, -0.6666666666666666, 1.0, -0.3333333333333333],
                        [0.0, 0.0, np.nan, np.nan],
                        [np.nan, np.nan, np.nan, np.nan],
                        [np.nan, np.nan, np.nan, np.nan],
                    ]
                ),
                index=close_ts.index,
                columns=pd.MultiIndex.from_tuples(
                    [
                        (2, "a"),
                        (2, "b"),
                        (3, "a"),
                        (3, "b"),
                    ],
                    names=["fixlb_n", None],
                ),
            ),
        )

    def test_MEANLB(self):
        pd.testing.assert_frame_equal(
            vbt.MEANLB.run(close_ts, window=(2, 3), ewm=False).labels,
            pd.DataFrame(
                np.array(
                    [
                        [0.5, -0.16666666666666666, 0.6666666666666667, -0.22222222222222218],
                        [-0.25, 0.25, 0.0, 0.0],
                        [1.5, -0.5, 1.3333333333333335, -0.4444444444444444],
                        [0.25, -0.25, np.nan, np.nan],
                        [np.nan, np.nan, np.nan, np.nan],
                        [np.nan, np.nan, np.nan, np.nan],
                    ]
                ),
                index=close_ts.index,
                columns=pd.MultiIndex.from_tuples(
                    [
                        (2, False, "a"),
                        (2, False, "b"),
                        (3, False, "a"),
                        (3, False, "b"),
                    ],
                    names=["meanlb_window", "meanlb_ewm", None],
                ),
            ),
        )
        pd.testing.assert_frame_equal(
            vbt.MEANLB.run(close_ts, window=(2, 3), ewm=True).labels,
            pd.DataFrame(
                np.array(
                    [
                        [0.8024691358024691, -0.2674897119341564, 0.8125, -0.2708333333333333],
                        [-0.2962962962962963, 0.2962962962962963, -0.1875, 0.1875],
                        [1.2222222222222223, -0.40740740740740744, 1.25, -0.4166666666666667],
                        [0.3333333333333335, -0.33333333333333326, np.nan, np.nan],
                        [np.nan, np.nan, np.nan, np.nan],
                        [np.nan, np.nan, np.nan, np.nan],
                    ]
                ),
                index=close_ts.index,
                columns=pd.MultiIndex.from_tuples(
                    [
                        (2, True, "a"),
                        (2, True, "b"),
                        (3, True, "a"),
                        (3, True, "b"),
                    ],
                    names=["meanlb_window", "meanlb_ewm", None],
                ),
            ),
        )

    def test_LEXLB(self):
        pd.testing.assert_frame_equal(
            vbt.LEXLB.run(close_ts, pos_th=pos_ths, neg_th=neg_ths).labels,
            pd.DataFrame(
                np.array(
                    [
                        [-1, 1, -1, 1, 0, 0],
                        [1, -1, 0, 0, 0, 0],
                        [-1, 1, 0, 0, 0, 0],
                        [0, 0, 0, 0, 0, 0],
                        [1, -1, 1, -1, 0, 0],
                        [0, 1, 0, 1, 0, 0],
                    ]
                ),
                index=close_ts.index,
                columns=pd.MultiIndex.from_tuples(
                    [
                        ("array_0", "array_0", "a"),
                        ("array_0", "array_0", "b"),
                        ("array_1", "array_1", "a"),
                        ("array_1", "array_1", "b"),
                        ("array_2", "array_2", "a"),
                        ("array_2", "array_2", "b"),
                    ],
                    names=["lexlb_pos_th", "lexlb_neg_th", None],
                ),
            ),
        )

    def test_TRENDLB(self):
        pd.testing.assert_frame_equal(
            vbt.TRENDLB.run(close_ts, pos_th=pos_ths, neg_th=neg_ths, mode="Binary").labels,
            pd.DataFrame(
                np.array(
                    [
                        [1.0, 0.0, 1.0, 0.0, np.nan, np.nan],
                        [0.0, 1.0, 1.0, 0.0, np.nan, np.nan],
                        [1.0, 0.0, 1.0, 0.0, np.nan, np.nan],
                        [1.0, 0.0, 1.0, 0.0, np.nan, np.nan],
                        [np.nan, 1.0, np.nan, 1.0, np.nan, np.nan],
                        [np.nan, np.nan, np.nan, np.nan, np.nan, np.nan],
                    ]
                ),
                index=close_ts.index,
                columns=pd.MultiIndex.from_tuples(
                    [
                        ("array_0", "array_0", 0, "a"),
                        ("array_0", "array_0", 0, "b"),
                        ("array_1", "array_1", 0, "a"),
                        ("array_1", "array_1", 0, "b"),
                        ("array_2", "array_2", 0, "a"),
                        ("array_2", "array_2", 0, "b"),
                    ],
                    names=["trendlb_pos_th", "trendlb_neg_th", "trendlb_mode", None],
                ),
            ),
        )
        pd.testing.assert_frame_equal(
            vbt.TRENDLB.run(close_ts, pos_th=pos_ths, neg_th=neg_ths, mode="BinaryCont").labels,
            pd.DataFrame(
                np.array(
                    [
                        [1.0, 0.0, 1.0, 0.0, np.nan, np.nan],
                        [0.0, 1.0, 0.5, 0.5, np.nan, np.nan],
                        [1.0, 0.0, 1.0, 0.0, np.nan, np.nan],
                        [0.5, 0.5, 0.5, 0.5, np.nan, np.nan],
                        [np.nan, 1.0, np.nan, 1.0, np.nan, np.nan],
                        [np.nan, np.nan, np.nan, np.nan, np.nan, np.nan],
                    ]
                ),
                index=close_ts.index,
                columns=pd.MultiIndex.from_tuples(
                    [
                        ("array_0", "array_0", 1, "a"),
                        ("array_0", "array_0", 1, "b"),
                        ("array_1", "array_1", 1, "a"),
                        ("array_1", "array_1", 1, "b"),
                        ("array_2", "array_2", 1, "a"),
                        ("array_2", "array_2", 1, "b"),
                    ],
                    names=["trendlb_pos_th", "trendlb_neg_th", "trendlb_mode", None],
                ),
            ),
        )
        pd.testing.assert_frame_equal(
            vbt.TRENDLB.run(close_ts, pos_th=pos_ths, neg_th=neg_ths, mode="BinaryContSat").labels,
            pd.DataFrame(
                np.array(
                    [
                        [1.0, 0.0, 1.0, 0.0, np.nan, np.nan],
                        [0.0, 1.0, 0.5, 0.4999999999999999, np.nan, np.nan],
                        [1.0, 0.0, 1.0, 0.0, np.nan, np.nan],
                        [0.6666666666666667, 0.0, 0.5, 0.4999999999999999, np.nan, np.nan],
                        [np.nan, 1.0, np.nan, 1.0, np.nan, np.nan],
                        [np.nan, np.nan, np.nan, np.nan, np.nan, np.nan],
                    ]
                ),
                index=close_ts.index,
                columns=pd.MultiIndex.from_tuples(
                    [
                        ("array_0", "array_0", 2, "a"),
                        ("array_0", "array_0", 2, "b"),
                        ("array_1", "array_1", 2, "a"),
                        ("array_1", "array_1", 2, "b"),
                        ("array_2", "array_2", 2, "a"),
                        ("array_2", "array_2", 2, "b"),
                    ],
                    names=["trendlb_pos_th", "trendlb_neg_th", "trendlb_mode", None],
                ),
            ),
        )
        pd.testing.assert_frame_equal(
            vbt.TRENDLB.run(close_ts, pos_th=pos_ths, neg_th=neg_ths, mode="PctChange").labels,
            pd.DataFrame(
                np.array(
                    [
                        [1.0, -0.3333333333333333, 2.0, -0.6666666666666666, np.nan, np.nan],
                        [-0.5, 0.5, 0.5, -0.5, np.nan, np.nan],
                        [2.0, -0.6666666666666666, 2.0, -0.6666666666666666, np.nan, np.nan],
                        [0.5, -0.5, 0.5, -0.5, np.nan, np.nan],
                        [np.nan, 1.0, np.nan, 1.0, np.nan, np.nan],
                        [np.nan, np.nan, np.nan, np.nan, np.nan, np.nan],
                    ]
                ),
                index=close_ts.index,
                columns=pd.MultiIndex.from_tuples(
                    [
                        ("array_0", "array_0", 3, "a"),
                        ("array_0", "array_0", 3, "b"),
                        ("array_1", "array_1", 3, "a"),
                        ("array_1", "array_1", 3, "b"),
                        ("array_2", "array_2", 3, "a"),
                        ("array_2", "array_2", 3, "b"),
                    ],
                    names=["trendlb_pos_th", "trendlb_neg_th", "trendlb_mode", None],
                ),
            ),
        )
        pd.testing.assert_frame_equal(
            vbt.TRENDLB.run(close_ts, pos_th=pos_ths, neg_th=neg_ths, mode="PctChangeNorm").labels,
            pd.DataFrame(
                np.array(
                    [
                        [0.5, -0.3333333333333333, 0.6666666666666666, -0.6666666666666666, np.nan, np.nan],
                        [-0.5, 0.3333333333333333, 0.3333333333333333, -0.5, np.nan, np.nan],
                        [
                            0.6666666666666666,
                            -0.6666666666666666,
                            0.6666666666666666,
                            -0.6666666666666666,
                            np.nan,
                            np.nan,
                        ],
                        [0.3333333333333333, -0.5, 0.3333333333333333, -0.5, np.nan, np.nan],
                        [np.nan, 0.5, np.nan, 0.5, np.nan, np.nan],
                        [np.nan, np.nan, np.nan, np.nan, np.nan, np.nan],
                    ]
                ),
                index=close_ts.index,
                columns=pd.MultiIndex.from_tuples(
                    [
                        ("array_0", "array_0", 4, "a"),
                        ("array_0", "array_0", 4, "b"),
                        ("array_1", "array_1", 4, "a"),
                        ("array_1", "array_1", 4, "b"),
                        ("array_2", "array_2", 4, "a"),
                        ("array_2", "array_2", 4, "b"),
                    ],
                    names=["trendlb_pos_th", "trendlb_neg_th", "trendlb_mode", None],
                ),
            ),
        )

    @pytest.mark.parametrize("dtype", [np.uint16, np.uint64])
    @pytest.mark.parametrize("mode, rebound", [("PctChange", 1 / 3), ("PctChangeNorm", 0.25)])
    def test_TRENDLB_unsigned_prices(self, dtype, mode, rebound):
        close = pd.Series([100, 90, 75, 100], dtype=dtype)
        labels = vbt.TRENDLB.run(close, pos_th=0.2, neg_th=0.2, mode=mode, engine="numba").labels
        np.testing.assert_allclose(labels, [-0.25, -1 / 6, rebound, np.nan])

    def test_TRENDLB_unsigned_tick_precision(self):
        base = 2**53
        close = np.array([base + 1, base, base + 1], dtype=np.uint64)[:, None]
        extrema = np.array([1, -1, 1])[:, None]
        labels = vbt.labels.nb.pct_trend_labels_nb(close, extrema, False)
        np.testing.assert_allclose(labels[:, 0], [-1 / (base + 1), 1 / base, np.nan])

    @pytest.mark.parametrize(
        "dtype, values",
        [
            (np.int8, [-100, 0, 100]),
            (np.int16, [-20000, 0, 20000]),
            (np.int32, [-(2**30) - 10, 0, 2**30 + 10]),
            (np.int64, [-(2**62) - 10, 0, 2**62 + 10]),
            (np.int64, [np.iinfo(np.int64).min, 0, np.iinfo(np.int64).max]),
        ],
    )
    def test_bn_cont_trend_labels_signed_int_overflow(self, dtype, values):
        extrema = np.array([-1, 0, 1], dtype=np.int64)[:, None]
        up = np.array(values, dtype=dtype)[:, None]
        down = np.array(values[::-1], dtype=dtype)[:, None]
        np.testing.assert_allclose(vbt.labels.nb.bn_cont_trend_labels_nb(up, extrema)[:, 0], [1.0, 0.5, np.nan])
        np.testing.assert_allclose(vbt.labels.nb.bn_cont_trend_labels_nb(down, -extrema)[:, 0], [0.0, 0.5, np.nan])

    @pytest.mark.parametrize("dtype", [np.int64, np.float64])
    def test_bn_cont_trend_labels_constant_range(self, dtype):
        close = np.array([5, 5], dtype=dtype)[:, None]
        extrema = np.array([1, -1], dtype=np.int64)[:, None]
        labels = vbt.labels.nb.bn_cont_trend_labels_nb(close, extrema)[:, 0]
        assert np.all(np.isnan(labels))

    @pytest.mark.parametrize(
        "dtype, low, high",
        [
            (np.int8, -100, 100),
            (np.int16, -20000, 20000),
            (np.int32, -(2**30) - 10, 2**30 + 10),
            (np.int64, -(2**62) - 10, 2**62 + 10),
        ],
    )
    def test_pct_trend_labels_signed_int_overflow(self, dtype, low, high):
        up = np.array([low, high], dtype=dtype)[:, None]
        down = np.array([high, low], dtype=dtype)[:, None]
        extrema = np.array([-1, 1], dtype=np.int64)[:, None]

        np.testing.assert_allclose(vbt.labels.nb.pct_trend_labels_nb(up, extrema, False)[:, 0], [-2.0, np.nan])
        np.testing.assert_allclose(vbt.labels.nb.pct_trend_labels_nb(up, extrema, True)[:, 0], [2.0, np.nan])
        np.testing.assert_allclose(vbt.labels.nb.pct_trend_labels_nb(down, -extrema, False)[:, 0], [-2.0, np.nan])
        np.testing.assert_allclose(vbt.labels.nb.pct_trend_labels_nb(down, -extrema, True)[:, 0], [-2.0, np.nan])

    @pytest.mark.parametrize("base", [2**53, -(2**53) - 2])
    def test_TRENDLB_signed_tick_precision(self, base):
        close = np.array([base, base + 1, base + 2], dtype=np.int64)[:, None]
        extrema = np.array([-1, 0, 1], dtype=np.int64)[:, None]
        np.testing.assert_allclose(vbt.labels.nb.bn_cont_trend_labels_nb(close, extrema)[:, 0], [1.0, 0.5, np.nan])

        close_pct = np.array([base + 1, base, base + 1], dtype=np.int64)[:, None]
        extrema_pct = np.array([1, -1, 1], dtype=np.int64)[:, None]
        np.testing.assert_allclose(
            vbt.labels.nb.pct_trend_labels_nb(close_pct, extrema_pct, False)[:, 0],
            [-1 / (base + 1), 1 / base, np.nan],
        )

    def test_BOLB(self):
        pd.testing.assert_frame_equal(
            vbt.BOLB.run(close_ts, window=1, pos_th=pos_ths, neg_th=neg_ths).labels,
            pd.DataFrame(
                np.array(
                    [
                        [1.0, -1.0, 0.0, 0.0, 0.0, 0.0],
                        [-1.0, 1.0, -1.0, 1.0, -1.0, 1.0],
                        [1.0, -1.0, 0.0, 0.0, 0.0, 0.0],
                        [0.0, -1.0, 0.0, 0.0, 0.0, 0.0],
                        [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
                        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    ]
                ),
                index=close_ts.index,
                columns=pd.MultiIndex.from_tuples(
                    [
                        (1, "array_0", "array_0", "a"),
                        (1, "array_0", "array_0", "b"),
                        (1, "array_1", "array_1", "a"),
                        (1, "array_1", "array_1", "b"),
                        (1, "array_2", "array_2", "a"),
                        (1, "array_2", "array_2", "b"),
                    ],
                    names=["bolb_window", "bolb_pos_th", "bolb_neg_th", None],
                ),
            ),
        )
        pd.testing.assert_frame_equal(
            vbt.BOLB.run(close_ts, window=2, pos_th=pos_ths, neg_th=neg_ths).labels,
            pd.DataFrame(
                np.array(
                    [
                        [1.0, -1.0, 0.0, 0.0, 0.0, 0.0],
                        [-1.0, 1.0, -1.0, 1.0, -1.0, 1.0],
                        [1.0, -1.0, 1.0, -1.0, 0.0, 0.0],
                        [0.0, -1.0, 0.0, 0.0, 0.0, 0.0],
                        [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
                        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    ]
                ),
                index=close_ts.index,
                columns=pd.MultiIndex.from_tuples(
                    [
                        (2, "array_0", "array_0", "a"),
                        (2, "array_0", "array_0", "b"),
                        (2, "array_1", "array_1", "a"),
                        (2, "array_1", "array_1", "b"),
                        (2, "array_2", "array_2", "a"),
                        (2, "array_2", "array_2", "b"),
                    ],
                    names=["bolb_window", "bolb_pos_th", "bolb_neg_th", None],
                ),
            ),
        )
