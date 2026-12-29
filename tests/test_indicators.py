import os
import subprocess
import sys
from collections import namedtuple
from datetime import datetime
from itertools import product

import numpy as np
import pandas as pd
import pytest
from numba import njit

import vectorbt as vbt

ray_available = True
try:
    import ray
except:
    ray_available = False

ta_available = True
try:
    import ta
except:
    ta_available = False

pandas_ta_available = True
try:
    import pandas_ta
except:
    try:
        import pandas_ta_classic as pandas_ta
    except:
        pandas_ta_available = False

talib_available = True
try:
    import talib
except:
    talib_available = False

seed = 42


# ############# Global ############# #


def setup_module():
    global ray_available

    vbt.settings.numba["check_func_suffix"] = True
    vbt.settings.caching.enabled = False
    vbt.settings.caching.whitelist = []
    vbt.settings.caching.blacklist = []
    if ray_available:
        try:
            ray.init(local_mode=True, num_cpus=1)
        except Exception:
            ray_available = False


def teardown_module():
    if ray_available:
        ray.shutdown()
    vbt.settings.reset()


# ############# factory.py ############# #

ts = pd.DataFrame(
    {"a": [1.0, 2.0, 3.0, 4.0, 5.0], "b": [5.0, 4.0, 3.0, 2.0, 1.0], "c": [1.0, 2.0, 3.0, 2.0, 1.0]},
    index=pd.DatetimeIndex(
        [datetime(2018, 1, 1), datetime(2018, 1, 2), datetime(2018, 1, 3), datetime(2018, 1, 4), datetime(2018, 1, 5)]
    ),
)


class TaStyleIndicator:
    """Indicator laid out like those of `ta`: an output without return annotation."""

    def __init__(self, close: pd.Series, window: int = 2):
        pass

    def out(self):
        """Output.

        Returns:
            pandas.Series: New feature generated.
        """


class TestFactory:
    def test_config(self, tmp_path):
        F = vbt.IndicatorFactory(input_names=["ts"], param_names=["p"], output_names=["out"])

        def apply_func(ts, p, a, b=10):
            return ts * p + a + b

        I = F.from_apply_func(apply_func, var_args=True)
        indicator = I.run(ts, [0, 1], 10, b=100)
        assert I.loads(indicator.dumps()) == indicator
        indicator.save(tmp_path / "indicator")
        assert I.load(tmp_path / "indicator") == indicator

    def test_from_custom_func(self):
        F = vbt.IndicatorFactory(input_names=["ts"], param_names=["p"], output_names=["out"])

        def apply_func(i, ts, p, a, b=10):
            return ts * p[i] + a + b

        @njit
        def apply_func_nb(i, ts, p, a, b):
            return ts * p[i] + a + b  # numba doesn't support **kwargs

        def custom_func(ts, p, *args, **kwargs):
            return vbt.base.combine_fns.apply_and_concat_one(len(p), apply_func, ts, p, *args, **kwargs)

        @njit
        def custom_func_nb(ts, p, *args):
            return vbt.base.combine_fns.apply_and_concat_one_nb(len(p), apply_func_nb, ts, p, *args)

        target = pd.DataFrame(
            np.array(
                [
                    [110.0, 110.0, 110.0, 111.0, 115.0, 111.0],
                    [110.0, 110.0, 110.0, 112.0, 114.0, 112.0],
                    [110.0, 110.0, 110.0, 113.0, 113.0, 113.0],
                    [110.0, 110.0, 110.0, 114.0, 112.0, 112.0],
                    [110.0, 110.0, 110.0, 115.0, 111.0, 111.0],
                ]
            ),
            index=ts.index,
            columns=pd.MultiIndex.from_tuples(
                [(0, "a"), (0, "b"), (0, "c"), (1, "a"), (1, "b"), (1, "c")], names=["custom_p", None]
            ),
        )
        pd.testing.assert_frame_equal(
            F.from_custom_func(custom_func, var_args=True).run(ts, [0, 1], 10, b=100).out, target
        )
        pd.testing.assert_frame_equal(
            F.from_custom_func(custom_func_nb, var_args=True).run(ts, [0, 1], 10, 100).out, target
        )
        target = pd.DataFrame(
            np.array(
                [
                    [110.0, 115.0, 112.0],
                    [110.0, 114.0, 114.0],
                    [110.0, 113.0, 116.0],
                    [110.0, 112.0, 114.0],
                    [110.0, 111.0, 112.0],
                ]
            ),
            index=ts.index,
            columns=pd.MultiIndex.from_tuples([(0, "a"), (1, "b"), (2, "c")], names=["custom_p", None]),
        )
        pd.testing.assert_frame_equal(
            F.from_custom_func(custom_func, var_args=True).run(ts, [0, 1, 2], 10, b=100, per_column=True).out, target
        )
        pd.testing.assert_frame_equal(
            F.from_custom_func(custom_func_nb, var_args=True).run(ts, [0, 1, 2], 10, 100, per_column=True).out, target
        )
        target = pd.DataFrame(
            np.array([[110.0, 111.0], [110.0, 112.0], [110.0, 113.0], [110.0, 114.0], [110.0, 115.0]]),
            index=ts.index,
            columns=pd.Index([0, 1], dtype="int64", name="custom_p"),
        )
        pd.testing.assert_frame_equal(
            F.from_custom_func(custom_func, var_args=True).run(ts["a"], [0, 1], 10, b=100).out, target
        )
        pd.testing.assert_frame_equal(
            F.from_custom_func(custom_func_nb, var_args=True).run(ts["a"], [0, 1], 10, 100).out, target
        )
        target = pd.DataFrame(
            np.array([[110.0], [110.0], [110.0], [110.0], [110.0]]),
            index=ts.index,
            columns=pd.MultiIndex.from_tuples([(0, "a")], names=["custom_p", None]),
        )
        pd.testing.assert_frame_equal(
            F.from_custom_func(custom_func, var_args=True).run(ts[["a"]], 0, 10, b=100, per_column=True).out, target
        )
        pd.testing.assert_frame_equal(
            F.from_custom_func(custom_func_nb, var_args=True).run(ts[["a"]], 0, 10, 100, per_column=True).out, target
        )
        target = pd.Series(np.array([110.0, 110.0, 110.0, 110.0, 110.0]), index=ts.index, name=(0, "a"))
        pd.testing.assert_series_equal(
            F.from_custom_func(custom_func, var_args=True).run(ts["a"], 0, 10, b=100).out, target
        )
        pd.testing.assert_series_equal(
            F.from_custom_func(custom_func_nb, var_args=True).run(ts["a"], 0, 10, 100).out, target
        )
        pd.testing.assert_series_equal(
            F.from_custom_func(custom_func, var_args=True).run(ts["a"], 0, 10, b=100, per_column=True).out, target
        )
        pd.testing.assert_series_equal(
            F.from_custom_func(custom_func_nb, var_args=True).run(ts["a"], 0, 10, 100, per_column=True).out, target
        )

    def test_from_apply_func(self):
        F = vbt.IndicatorFactory(input_names=["ts"], param_names=["p"], output_names=["out"])

        def apply_func(ts, p, a, b=10):
            return ts * p + a + b

        @njit
        def apply_func_nb(ts, p, a, b):
            return ts * p + a + b  # numba doesn't support **kwargs

        target = pd.DataFrame(
            np.array(
                [
                    [110.0, 110.0, 110.0, 111.0, 115.0, 111.0],
                    [110.0, 110.0, 110.0, 112.0, 114.0, 112.0],
                    [110.0, 110.0, 110.0, 113.0, 113.0, 113.0],
                    [110.0, 110.0, 110.0, 114.0, 112.0, 112.0],
                    [110.0, 110.0, 110.0, 115.0, 111.0, 111.0],
                ]
            ),
            index=ts.index,
            columns=pd.MultiIndex.from_tuples(
                [(0, "a"), (0, "b"), (0, "c"), (1, "a"), (1, "b"), (1, "c")], names=["custom_p", None]
            ),
        )
        pd.testing.assert_frame_equal(
            F.from_apply_func(apply_func, var_args=True).run(ts, [0, 1], 10, b=100).out, target
        )
        pd.testing.assert_frame_equal(
            F.from_apply_func(apply_func_nb, var_args=True).run(ts, [0, 1], 10, 100).out, target
        )
        target = pd.DataFrame(
            np.array(
                [
                    [110.0, 115.0, 112.0],
                    [110.0, 114.0, 114.0],
                    [110.0, 113.0, 116.0],
                    [110.0, 112.0, 114.0],
                    [110.0, 111.0, 112.0],
                ]
            ),
            index=ts.index,
            columns=pd.MultiIndex.from_tuples([(0, "a"), (1, "b"), (2, "c")], names=["custom_p", None]),
        )
        pd.testing.assert_frame_equal(
            F.from_apply_func(apply_func, var_args=True).run(ts, [0, 1, 2], 10, b=100, per_column=True).out, target
        )
        pd.testing.assert_frame_equal(
            F.from_apply_func(apply_func, var_args=True).run(ts, [0, 1, 2], 10, 100, per_column=True).out, target
        )
        target = pd.DataFrame(
            np.array([[110.0, 111.0], [110.0, 112.0], [110.0, 113.0], [110.0, 114.0], [110.0, 115.0]]),
            index=ts.index,
            columns=pd.Index([0, 1], dtype="int64", name="custom_p"),
        )
        pd.testing.assert_frame_equal(
            F.from_apply_func(apply_func, var_args=True).run(ts["a"], [0, 1], 10, b=100).out, target
        )
        pd.testing.assert_frame_equal(
            F.from_apply_func(apply_func_nb, numba_loop=True, var_args=True).run(ts["a"], [0, 1], 10, 100).out, target
        )
        target = pd.DataFrame(
            np.array([[110.0], [110.0], [110.0], [110.0], [110.0]]),
            index=ts.index,
            columns=pd.MultiIndex.from_tuples([(0, "a")], names=["custom_p", None]),
        )
        pd.testing.assert_frame_equal(
            F.from_apply_func(apply_func, var_args=True).run(ts[["a"]], 0, 10, b=100, per_column=True).out, target
        )
        pd.testing.assert_frame_equal(
            F.from_apply_func(apply_func, var_args=True).run(ts[["a"]], 0, 10, 100, per_column=True).out, target
        )
        target = pd.Series(np.array([110.0, 110.0, 110.0, 110.0, 110.0]), index=ts.index, name=(0, "a"))
        pd.testing.assert_series_equal(
            F.from_apply_func(apply_func, var_args=True).run(ts["a"], 0, 10, b=100).out, target
        )
        pd.testing.assert_series_equal(
            F.from_apply_func(apply_func_nb, numba_loop=True, var_args=True).run(ts["a"], 0, 10, 100).out, target
        )
        pd.testing.assert_series_equal(
            F.from_apply_func(apply_func, var_args=True).run(ts["a"], 0, 10, b=100, per_column=True).out, target
        )
        pd.testing.assert_series_equal(
            F.from_apply_func(apply_func_nb, numba_loop=True, var_args=True)
            .run(ts["a"], 0, 10, 100, per_column=True)
            .out,
            target,
        )

    def test_use_ray(self):
        if ray_available:
            F = vbt.IndicatorFactory(input_names=["ts"], param_names=["p"], output_names=["out"])

            def apply_func(ts, p, a, b=10):
                return ts * p + a + b

            pd.testing.assert_frame_equal(
                F.from_apply_func(apply_func, var_args=True).run(ts, np.arange(10), 10, b=100).out,
                F.from_apply_func(apply_func, var_args=True).run(ts, np.arange(10), 10, b=100, use_ray=True).out,
            )

    def test_no_inputs(self):
        F = vbt.IndicatorFactory(param_names=["p"], output_names=["out"])

        def apply_func(p):
            return np.full((3, 3), p)

        @njit
        def apply_func_nb(p):
            return np.full((3, 3), p)

        target = pd.DataFrame(
            np.array([[0, 0, 0, 1, 1, 1], [0, 0, 0, 1, 1, 1], [0, 0, 0, 1, 1, 1]]),
            index=pd.RangeIndex(start=0, stop=3, step=1),
            columns=pd.MultiIndex.from_tuples(
                [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)], names=["custom_p", None]
            ),
        )
        pd.testing.assert_frame_equal(F.from_apply_func(apply_func).run([0, 1]).out, target)
        pd.testing.assert_frame_equal(F.from_apply_func(apply_func_nb, numba_loop=True).run([0, 1]).out, target)
        with pytest.raises(Exception):
            F.from_apply_func(apply_func).run([0, 1], per_column=True)

    def test_input_shape(self):
        F = vbt.IndicatorFactory(param_names=["p"], output_names=["out"])

        def apply_func(input_shape, p):
            return np.full(input_shape, p)

        @njit
        def apply_func_nb(input_shape, p):
            return np.full(input_shape, p)

        target = pd.Series(np.array([0, 0, 0, 0, 0]), index=pd.RangeIndex(start=0, stop=5, step=1))
        pd.testing.assert_series_equal(F.from_apply_func(apply_func, require_input_shape=True).run(5, 0).out, target)
        pd.testing.assert_series_equal(
            F.from_apply_func(apply_func_nb, numba_loop=True, require_input_shape=True).run(5, 0).out, target
        )
        target = pd.DataFrame(
            np.array([[0, 1], [0, 1], [0, 1], [0, 1], [0, 1]]),
            index=pd.RangeIndex(start=0, stop=5, step=1),
            columns=pd.Index([0, 1], dtype="int64", name="custom_p"),
        )
        pd.testing.assert_frame_equal(
            F.from_apply_func(apply_func, require_input_shape=True).run(5, [0, 1]).out, target
        )
        pd.testing.assert_frame_equal(
            F.from_apply_func(apply_func_nb, numba_loop=True, require_input_shape=True).run(5, [0, 1]).out, target
        )
        target = pd.DataFrame(
            np.array(
                [[0, 0, 0, 1, 1, 1], [0, 0, 0, 1, 1, 1], [0, 0, 0, 1, 1, 1], [0, 0, 0, 1, 1, 1], [0, 0, 0, 1, 1, 1]]
            ),
            index=ts.index,
            columns=pd.MultiIndex.from_tuples(
                [(0, "a"), (0, "b"), (0, "c"), (1, "a"), (1, "b"), (1, "c")], names=["custom_p", None]
            ),
        )
        pd.testing.assert_frame_equal(
            F.from_apply_func(apply_func, require_input_shape=True)
            .run((5, 3), [0, 1], input_index=ts.index, input_columns=ts.columns)
            .out,
            target,
        )
        pd.testing.assert_frame_equal(
            F.from_apply_func(apply_func_nb, numba_loop=True, require_input_shape=True)
            .run((5, 3), [0, 1], input_index=ts.index, input_columns=ts.columns)
            .out,
            target,
        )
        target = pd.DataFrame(
            np.array([[0, 1, 2], [0, 1, 2], [0, 1, 2], [0, 1, 2], [0, 1, 2]]),
            index=ts.index,
            columns=pd.MultiIndex.from_tuples([(0, "a"), (1, "b"), (2, "c")], names=["custom_p", None]),
        )
        pd.testing.assert_frame_equal(
            F.from_apply_func(apply_func, require_input_shape=True)
            .run((5, 3), [0, 1, 2], input_index=ts.index, input_columns=ts.columns, per_column=True)
            .out,
            target,
        )
        pd.testing.assert_frame_equal(
            F.from_apply_func(apply_func_nb, numba_loop=True, require_input_shape=True)
            .run((5, 3), [0, 1, 2], input_index=ts.index, input_columns=ts.columns, per_column=True)
            .out,
            target,
        )

    def test_multiple_inputs(self):
        F = vbt.IndicatorFactory(input_names=["ts1", "ts2"], param_names=["p"], output_names=["out"])

        def apply_func(ts1, ts2, p):
            return ts1 * ts2 * p

        @njit
        def apply_func_nb(ts1, ts2, p):
            return ts1 * ts2 * p

        target = pd.DataFrame(
            np.array(
                [
                    [0.0, 0.0, 0.0, 1.0, 25.0, 1.0],
                    [0.0, 0.0, 0.0, 4.0, 16.0, 4.0],
                    [0.0, 0.0, 0.0, 9.0, 9.0, 9.0],
                    [0.0, 0.0, 0.0, 16.0, 4.0, 4.0],
                    [0.0, 0.0, 0.0, 25.0, 1.0, 1.0],
                ]
            ),
            index=ts.index,
            columns=pd.MultiIndex.from_tuples(
                [(0, "a"), (0, "b"), (0, "c"), (1, "a"), (1, "b"), (1, "c")], names=["custom_p", None]
            ),
        )
        pd.testing.assert_frame_equal(F.from_apply_func(apply_func).run(ts, ts, [0, 1]).out, target)
        pd.testing.assert_frame_equal(F.from_apply_func(apply_func_nb, numba_loop=True).run(ts, ts, [0, 1]).out, target)
        target = pd.DataFrame(
            np.array([[0.0, 25.0, 2.0], [0.0, 16.0, 8.0], [0.0, 9.0, 18.0], [0.0, 4.0, 8.0], [0.0, 1.0, 2.0]]),
            index=ts.index,
            columns=pd.MultiIndex.from_tuples([(0, "a"), (1, "b"), (2, "c")], names=["custom_p", None]),
        )
        pd.testing.assert_frame_equal(F.from_apply_func(apply_func).run(ts, ts, [0, 1, 2], per_column=True).out, target)
        pd.testing.assert_frame_equal(
            F.from_apply_func(apply_func_nb, numba_loop=True).run(ts, ts, [0, 1, 2], per_column=True).out, target
        )

    def test_no_params(self):
        F = vbt.IndicatorFactory(input_names=["ts"], output_names=["out"])

        def apply_func(ts):
            return ts * 2

        @njit
        def apply_func_nb(ts):
            return ts * 2

        pd.testing.assert_frame_equal(F.from_apply_func(apply_func).run(ts).out, ts * 2)
        pd.testing.assert_frame_equal(F.from_apply_func(apply_func_nb, numba_loop=True).run(ts).out, ts * 2)
        pd.testing.assert_frame_equal(F.from_apply_func(apply_func).run(ts, per_column=True).out, ts * 2)
        pd.testing.assert_frame_equal(
            F.from_apply_func(apply_func_nb, numba_loop=True).run(ts, per_column=True).out, ts * 2
        )

    def test_no_inputs_and_params(self):
        F = vbt.IndicatorFactory(output_names=["out"])

        def apply_func():
            return np.full((3, 3), 1)

        @njit
        def apply_func_nb():
            return np.full((3, 3), 1)

        pd.testing.assert_frame_equal(F.from_apply_func(apply_func).run().out, pd.DataFrame(np.full((3, 3), 1)))
        pd.testing.assert_frame_equal(
            F.from_apply_func(apply_func_nb, numba_loop=True).run().out, pd.DataFrame(np.full((3, 3), 1))
        )
        with pytest.raises(Exception):
            F.from_apply_func(apply_func).run(per_column=True)

    def test_multiple_params(self):
        F = vbt.IndicatorFactory(input_names=["ts"], param_names=["p1", "p2"], output_names=["out"])

        def apply_func(ts, p1, p2):
            return ts * (p1 + p2)

        @njit
        def apply_func_nb(ts, p1, p2):
            return ts * (p1 + p2)

        target = pd.DataFrame(
            np.array(
                [
                    [2.0, 10.0, 2.0, 3.0, 15.0, 3.0],
                    [4.0, 8.0, 4.0, 6.0, 12.0, 6.0],
                    [6.0, 6.0, 6.0, 9.0, 9.0, 9.0],
                    [8.0, 4.0, 4.0, 12.0, 6.0, 6.0],
                    [10.0, 2.0, 2.0, 15.0, 3.0, 3.0],
                ]
            ),
            index=ts.index,
            columns=pd.MultiIndex.from_tuples(
                [(0, 2, "a"), (0, 2, "b"), (0, 2, "c"), (1, 2, "a"), (1, 2, "b"), (1, 2, "c")],
                names=["custom_p1", "custom_p2", None],
            ),
        )
        pd.testing.assert_frame_equal(F.from_apply_func(apply_func).run(ts, np.asarray([0, 1]), 2).out, target)
        pd.testing.assert_frame_equal(
            F.from_apply_func(apply_func_nb, numba_loop=True).run(ts, np.asarray([0, 1]), 2).out, target
        )
        target = pd.DataFrame(
            np.array([[2.0, 15.0, 4.0], [4.0, 12.0, 8.0], [6.0, 9.0, 12.0], [8.0, 6.0, 8.0], [10.0, 3.0, 4.0]]),
            index=ts.index,
            columns=pd.MultiIndex.from_tuples(
                [(0, 2, "a"), (1, 2, "b"), (2, 2, "c")], names=["custom_p1", "custom_p2", None]
            ),
        )
        pd.testing.assert_frame_equal(
            F.from_apply_func(apply_func).run(ts, np.asarray([0, 1, 2]), 2, per_column=True).out, target
        )
        pd.testing.assert_frame_equal(
            F.from_apply_func(apply_func_nb, numba_loop=True).run(ts, np.asarray([0, 1, 2]), 2, per_column=True).out,
            target,
        )
        pd.testing.assert_frame_equal(
            F.from_apply_func(apply_func).run(ts, np.asarray([0, 1, 2]), [2], per_column=True).out, target
        )
        pd.testing.assert_frame_equal(
            F.from_apply_func(apply_func).run(ts, np.asarray([0, 1, 2]), np.array([2]), per_column=True).out, target
        )
        with pytest.raises(Exception):
            F.from_apply_func(apply_func).run(ts, np.asarray([0, 1]), 2, per_column=True)
        with pytest.raises(Exception):
            F.from_apply_func(apply_func).run(ts, np.asarray([0, 1, 2, 3]), 2, per_column=True)

    def test_param_settings(self):
        F = vbt.IndicatorFactory(input_names=["ts"], param_names=["p"], output_names=["out"])

        def apply_func(ts, p):
            return ts * p

        @njit
        def apply_func_nb(ts, p):
            return ts * p

        target = pd.DataFrame(
            np.array([[0.0, 5.0, 2.0], [0.0, 4.0, 4.0], [0.0, 3.0, 6.0], [0.0, 2.0, 4.0], [0.0, 1.0, 2.0]]),
            index=ts.index,
            columns=pd.MultiIndex.from_tuples(
                [
                    ("array_0", "a"),
                    ("array_0", "b"),
                    ("array_0", "c"),
                ],
                names=["custom_p", None],
            ),
        )
        pd.testing.assert_frame_equal(
            F.from_apply_func(apply_func)
            .run(ts, np.asarray([0, 1, 2]), param_settings={"p": {"is_array_like": True}})
            .out,
            target,
        )
        pd.testing.assert_frame_equal(
            F.from_apply_func(apply_func_nb, numba_loop=True)
            .run(ts, np.asarray([0, 1, 2]), param_settings={"p": {"is_array_like": True}})
            .out,
            target,
        )
        target = pd.DataFrame(
            np.array([[0.0, 5.0, 2.0], [0.0, 4.0, 4.0], [0.0, 3.0, 6.0], [0.0, 2.0, 4.0], [0.0, 1.0, 2.0]]),
            index=ts.index,
            columns=pd.MultiIndex.from_tuples(
                [
                    (0, "a"),
                    (1, "b"),
                    (2, "c"),
                ],
                names=["custom_p", None],
            ),
        )
        pd.testing.assert_frame_equal(
            F.from_apply_func(apply_func)
            .run(
                ts,
                np.asarray([0, 1, 2]),
                param_settings={"p": {"is_array_like": True, "bc_to_input": 1, "per_column": True}},
            )
            .out,
            target,
        )
        pd.testing.assert_frame_equal(
            F.from_apply_func(apply_func_nb, numba_loop=True)
            .run(
                ts,
                np.asarray([0, 1, 2]),
                param_settings={"p": {"is_array_like": True, "bc_to_input": 1, "per_column": True}},
            )
            .out,
            target,
        )

        def apply_func2(ts, p):
            return ts * np.expand_dims(p, 1)

        @njit
        def apply_func2_nb(ts, p):
            return ts * np.expand_dims(p, 1)

        target = pd.DataFrame(
            np.array([[0.0, 0.0, 0.0], [2.0, 4.0, 2.0], [6.0, 6.0, 6.0], [12.0, 6.0, 6.0], [20.0, 4.0, 4.0]]),
            index=ts.index,
            columns=pd.MultiIndex.from_tuples(
                [
                    ("array_0", "a"),
                    ("array_0", "b"),
                    ("array_0", "c"),
                ],
                names=["custom_p", None],
            ),
        )
        pd.testing.assert_frame_equal(
            F.from_apply_func(apply_func2)
            .run(ts, np.asarray([0, 1, 2, 3, 4]), param_settings={"p": {"is_array_like": True, "bc_to_input": 0}})
            .out,
            target,
        )
        pd.testing.assert_frame_equal(
            F.from_apply_func(apply_func2_nb)
            .run(ts, np.asarray([0, 1, 2, 3, 4]), param_settings={"p": {"is_array_like": True, "bc_to_input": 0}})
            .out,
            target,
        )

        def apply_func3(ts, p):
            return ts * (p[0] + p[1])

        @njit
        def apply_func3_nb(ts, p):
            return ts * (p[0] + p[1])

        target = pd.DataFrame(
            np.array([[1.0, 5.0, 1.0], [2.0, 4.0, 2.0], [3.0, 3.0, 3.0], [4.0, 2.0, 2.0], [5.0, 1.0, 1.0]]),
            index=ts.index,
            columns=pd.MultiIndex.from_tuples(
                [
                    ("tuple_0", "a"),
                    ("tuple_0", "b"),
                    ("tuple_0", "c"),
                ],
                names=["custom_p", None],
            ),
        )
        pd.testing.assert_frame_equal(
            F.from_apply_func(apply_func3).run(ts, (0, 1), param_settings={"p": {"is_tuple": True}}).out, target
        )
        pd.testing.assert_frame_equal(
            F.from_apply_func(apply_func3_nb).run(ts, (0, 1), param_settings={"p": {"is_tuple": True}}).out, target
        )

    def test_param_product(self):
        F = vbt.IndicatorFactory(input_names=["ts"], param_names=["p1", "p2"], output_names=["out"])

        def apply_func(ts, p1, p2):
            return ts * (p1 + p2)

        @njit
        def apply_func_nb(ts, p1, p2):
            return ts * (p1 + p2)

        target = pd.DataFrame(
            np.array(
                [
                    [2.0, 10.0, 2.0, 3.0, 15.0, 3.0, 3.0, 15.0, 3.0, 4.0, 20.0, 4.0],
                    [4.0, 8.0, 4.0, 6.0, 12.0, 6.0, 6.0, 12.0, 6.0, 8.0, 16.0, 8.0],
                    [6.0, 6.0, 6.0, 9.0, 9.0, 9.0, 9.0, 9.0, 9.0, 12.0, 12.0, 12.0],
                    [8.0, 4.0, 4.0, 12.0, 6.0, 6.0, 12.0, 6.0, 6.0, 16.0, 8.0, 8.0],
                    [10.0, 2.0, 2.0, 15.0, 3.0, 3.0, 15.0, 3.0, 3.0, 20.0, 4.0, 4.0],
                ]
            ),
            index=ts.index,
            columns=pd.MultiIndex.from_tuples(
                [
                    (0, 2, "a"),
                    (0, 2, "b"),
                    (0, 2, "c"),
                    (0, 3, "a"),
                    (0, 3, "b"),
                    (0, 3, "c"),
                    (1, 2, "a"),
                    (1, 2, "b"),
                    (1, 2, "c"),
                    (1, 3, "a"),
                    (1, 3, "b"),
                    (1, 3, "c"),
                ],
                names=["custom_p1", "custom_p2", None],
            ),
        )
        pd.testing.assert_frame_equal(
            F.from_apply_func(apply_func).run(ts, [0, 1], [2, 3], param_product=True).out, target
        )
        pd.testing.assert_frame_equal(
            F.from_apply_func(apply_func_nb, numba_loop=True).run(ts, [0, 1], [2, 3], param_product=True).out, target
        )

    def test_default(self):
        F = vbt.IndicatorFactory(
            input_names=["ts1", "ts2"],
            param_names=["p1", "p2"],
            in_output_names=["in_out1", "in_out2"],
            output_names=["out"],
        )

        def apply_func(ts1, ts2, in_out1, in_out2, p1, p2):
            in_out1[::2] = ts1[::2] * ts2[::2] * (p1 + p2)
            in_out2[::2] = ts1[::2] * ts2[::2] * (p1 + p2)
            return ts1 * ts2 * (p1 + p2)

        # default inputs
        pd.testing.assert_frame_equal(
            F.from_apply_func(apply_func, ts2=0).run(ts, [1, 2], 3).out,
            F.from_apply_func(apply_func).run(ts, 0, [1, 2], 3).out,
        )
        pd.testing.assert_frame_equal(
            F.from_apply_func(apply_func, ts2="ts1").run(ts, [1, 2], 3).out,
            F.from_apply_func(apply_func).run(ts, ts, [1, 2], 3).out,
        )
        # default params
        pd.testing.assert_frame_equal(
            F.from_apply_func(apply_func, p2=0, hide_default=False).run(ts, ts, [1, 2]).out,
            F.from_apply_func(apply_func, hide_default=False).run(ts, ts, [1, 2], 0).out,
        )
        pd.testing.assert_frame_equal(
            F.from_apply_func(apply_func, p2="p1", hide_default=False).run(ts, ts, [1, 2]).out,
            F.from_apply_func(apply_func, hide_default=False).run(ts, ts, [1, 2], [1, 2]).out,
        )
        with pytest.raises(Exception):
            pd.testing.assert_frame_equal(
                F.from_apply_func(apply_func, in_out1=1, in_out2=2).run(ts, ts, [1, 2], 3).in_out1,
                F.from_apply_func(apply_func, in_out1=1, in_out2=2).run(ts, ts, [1, 2], 3).in_out2,
            )
        pd.testing.assert_frame_equal(
            F.from_apply_func(apply_func, in_out1=1, in_out2="in_out1").run(ts, ts, [1, 2], 3).in_out2,
            F.from_apply_func(apply_func, in_out1=1, in_out2=1).run(ts, ts, [1, 2], 3).in_out2,
        )
        pd.testing.assert_frame_equal(
            F.from_apply_func(apply_func, in_out1=1, in_out2="ts1").run(ts, ts, [1, 2], 3).in_out2,
            F.from_apply_func(apply_func, in_out1=1, in_out2=ts).run(ts, ts, [1, 2], 3).in_out2,
        )

    def test_hide_params(self):
        F = vbt.IndicatorFactory(input_names=["ts"], param_names=["p1", "p2"], output_names=["out"])

        assert F.from_apply_func(lambda ts, p1, p2: ts * p1 * p2, hide_params=[]).run(
            ts, [0, 1], 2
        ).out.columns.names == ["custom_p1", "custom_p2", None]
        assert F.from_apply_func(lambda ts, p1, p2: ts * p1 * p2, hide_params=["p2"]).run(
            ts, [0, 1], 2
        ).out.columns.names == ["custom_p1", None]

    def test_hide_default(self):
        F = vbt.IndicatorFactory(input_names=["ts"], param_names=["p1", "p2"], output_names=["out"])

        assert F.from_apply_func(lambda ts, p1, p2: ts * p1 * p2, p2=2, hide_default=False).run(
            ts, [0, 1]
        ).out.columns.names == ["custom_p1", "custom_p2", None]
        assert F.from_apply_func(lambda ts, p1, p2: ts * p1 * p2, p2=2, hide_default=True).run(
            ts, [0, 1]
        ).out.columns.names == ["custom_p1", None]

    def test_multiple_outputs(self):
        F = vbt.IndicatorFactory(input_names=["ts"], param_names=["p"], output_names=["o1", "o2"])

        def apply_func(ts, p):
            return (ts * p, (ts * p) ** 2)

        @njit
        def apply_func_nb(ts, p):
            return (ts * p, (ts * p) ** 2)

        target = pd.DataFrame(
            np.array(
                [
                    [0.0, 0.0, 0.0, 1.0, 5.0, 1.0],
                    [0.0, 0.0, 0.0, 2.0, 4.0, 2.0],
                    [0.0, 0.0, 0.0, 3.0, 3.0, 3.0],
                    [0.0, 0.0, 0.0, 4.0, 2.0, 2.0],
                    [0.0, 0.0, 0.0, 5.0, 1.0, 1.0],
                ]
            ),
            index=ts.index,
            columns=pd.MultiIndex.from_tuples(
                [(0, "a"), (0, "b"), (0, "c"), (1, "a"), (1, "b"), (1, "c")], names=["custom_p", None]
            ),
        )
        pd.testing.assert_frame_equal(F.from_apply_func(apply_func).run(ts, [0, 1]).o1, target)
        pd.testing.assert_frame_equal(F.from_apply_func(apply_func_nb, numba_loop=True).run(ts, [0, 1]).o1, target)
        pd.testing.assert_frame_equal(
            F.from_apply_func(apply_func).run(ts.vbt.tile(2), [0, 0, 0, 1, 1, 1], per_column=True).o1, target
        )
        pd.testing.assert_frame_equal(
            F.from_apply_func(apply_func_nb, numba_loop=True)
            .run(ts.vbt.tile(2), [0, 0, 0, 1, 1, 1], per_column=True)
            .o1,
            target,
        )
        target = pd.DataFrame(
            np.array(
                [
                    [0.0, 0.0, 0.0, 1.0, 25.0, 1.0],
                    [0.0, 0.0, 0.0, 4.0, 16.0, 4.0],
                    [0.0, 0.0, 0.0, 9.0, 9.0, 9.0],
                    [0.0, 0.0, 0.0, 16.0, 4.0, 4.0],
                    [0.0, 0.0, 0.0, 25.0, 1.0, 1.0],
                ]
            ),
            index=target.index,
            columns=target.columns,
        )
        pd.testing.assert_frame_equal(F.from_apply_func(apply_func).run(ts, [0, 1]).o2, target)
        pd.testing.assert_frame_equal(F.from_apply_func(apply_func_nb, numba_loop=True).run(ts, [0, 1]).o2, target)
        pd.testing.assert_frame_equal(
            F.from_apply_func(apply_func).run(ts.vbt.tile(2), [0, 0, 0, 1, 1, 1], per_column=True).o2, target
        )
        pd.testing.assert_frame_equal(
            F.from_apply_func(apply_func_nb, numba_loop=True)
            .run(ts.vbt.tile(2), [0, 0, 0, 1, 1, 1], per_column=True)
            .o2,
            target,
        )

    def test_in_outputs(self):
        F = vbt.IndicatorFactory(
            input_names=["ts"], param_names=["p"], output_names=["out"], in_output_names=["in_out"]
        )

        def apply_func(ts, in_out, p):
            in_out[:, 0] = p
            return ts * p

        @njit
        def apply_func_nb(ts, in_out, p):
            in_out[:, 0] = p
            return ts * p

        target = pd.DataFrame(
            np.array(
                [
                    [0, -1, -1, 1, -1, -1],
                    [0, -1, -1, 1, -1, -1],
                    [0, -1, -1, 1, -1, -1],
                    [0, -1, -1, 1, -1, -1],
                    [0, -1, -1, 1, -1, -1],
                ]
            ),
            index=ts.index,
            columns=pd.MultiIndex.from_tuples(
                [(0, "a"), (0, "b"), (0, "c"), (1, "a"), (1, "b"), (1, "c")], names=["custom_p", None]
            ),
        )
        assert F.from_apply_func(apply_func).run(ts, [0, 1])._in_out.dtype == np.float64
        assert (
            F.from_apply_func(apply_func, in_output_settings={"in_out": {"dtype": np.int64}})
            .run(ts, [0, 1])
            ._in_out.dtype
            == np.int64
        )
        pd.testing.assert_frame_equal(F.from_apply_func(apply_func, in_out=-1).run(ts, [0, 1]).in_out, target)
        pd.testing.assert_frame_equal(
            F.from_apply_func(apply_func_nb, numba_loop=True, in_out=-1).run(ts, [0, 1]).in_out, target
        )
        pd.testing.assert_frame_equal(F.from_apply_func(apply_func).run(ts, [0, 1], in_out=-1).in_out, target)
        pd.testing.assert_frame_equal(
            F.from_apply_func(apply_func_nb, numba_loop=True).run(ts, [0, 1], in_out=-1).in_out, target
        )
        pd.testing.assert_frame_equal(
            F.from_apply_func(apply_func).run(ts, [0, 1], in_out=np.full(ts.shape, -1, dtype=int)).in_out, target
        )
        pd.testing.assert_frame_equal(
            F.from_apply_func(apply_func_nb, numba_loop=True)
            .run(ts, [0, 1], in_out=np.full(ts.shape, -1, dtype=int))
            .in_out,
            target,
        )
        target = pd.DataFrame(
            np.array([[0, 1, 2], [0, 1, 2], [0, 1, 2], [0, 1, 2], [0, 1, 2]]),
            index=ts.index,
            columns=pd.MultiIndex.from_tuples([(0, "a"), (1, "b"), (2, "c")], names=["custom_p", None]),
        )
        pd.testing.assert_frame_equal(
            F.from_apply_func(apply_func).run(ts, [0, 1, 2], in_out=-1, per_column=True).in_out, target
        )
        pd.testing.assert_frame_equal(
            F.from_apply_func(apply_func_nb, numba_loop=True).run(ts, [0, 1, 2], in_out=-1, per_column=True).in_out,
            target,
        )
        pd.testing.assert_frame_equal(
            F.from_apply_func(apply_func)
            .run(ts, [0, 1, 2], in_out=np.full(ts.shape, -1, dtype=int), per_column=True)
            .in_out,
            target,
        )
        pd.testing.assert_frame_equal(
            F.from_apply_func(apply_func_nb, numba_loop=True)
            .run(ts, [0, 1, 2], in_out=np.full(ts.shape, -1, dtype=int), per_column=True)
            .in_out,
            target,
        )

    def test_partial_in_outputs(self):
        F = vbt.IndicatorFactory(
            input_names=["ts"],
            param_names=["p"],
            output_names=["out"],
            in_output_names=["in_out1", "in_out2", "in_out3"],
        )
        in_output_settings = {
            "in_out1": {"dtype": np.int64},
            "in_out2": {"dtype": np.float64},
            "in_out3": {"dtype": np.int32},
        }

        def apply_func_mid_none(ts, in_out1, in_out2, in_out3, p):
            in_out1[:, 0] = p
            in_out2[:] = p + 0.5
            in_out3[:, 0] = p * 2
            return ts * p

        @njit
        def apply_func_mid_none_nb(ts, in_out1, in_out2, in_out3, p):
            in_out1[:, 0] = p
            in_out2[:] = p + 0.5
            in_out3[:, 0] = p * 2
            return ts * p

        def apply_func_edges_none(ts, in_out1, in_out2, in_out3, p):
            in_out1[:] = p
            in_out2[:, 0] = p + 0.5
            in_out3[:] = p * 2
            return ts * p

        @njit
        def apply_func_edges_none_nb(ts, in_out1, in_out2, in_out3, p):
            in_out1[:] = p
            in_out2[:, 0] = p + 0.5
            in_out3[:] = p * 2
            return ts * p

        cols = pd.MultiIndex.from_tuples(
            [(0, "a"), (0, "b"), (0, "c"), (1, "a"), (1, "b"), (1, "c")], names=["custom_p", None]
        )
        target_io1_provided = pd.DataFrame(
            np.tile([0, -1, -1, 1, -1, -1], (5, 1)).astype(np.int64), index=ts.index, columns=cols
        )
        target_io2_omitted = pd.DataFrame(
            np.tile([0.5, 0.5, 0.5, 1.5, 1.5, 1.5], (5, 1)).astype(np.float64), index=ts.index, columns=cols
        )
        target_io3_provided = pd.DataFrame(
            np.tile([0, -3, -3, 2, -3, -3], (5, 1)).astype(np.int32), index=ts.index, columns=cols
        )
        for ind in [
            F.from_apply_func(apply_func_mid_none, in_output_settings=in_output_settings),
            F.from_apply_func(apply_func_mid_none_nb, numba_loop=True, in_output_settings=in_output_settings),
        ]:
            res = ind.run(ts, [0, 1], in_out1=np.int64(-1), in_out2=None, in_out3=np.int32(-3))
            pd.testing.assert_frame_equal(res.in_out1, target_io1_provided)
            pd.testing.assert_frame_equal(res.in_out2, target_io2_omitted)
            pd.testing.assert_frame_equal(res.in_out3, target_io3_provided)

        target_io1_omitted = pd.DataFrame(
            np.tile([0, 0, 0, 1, 1, 1], (5, 1)).astype(np.int64), index=ts.index, columns=cols
        )
        target_io2_provided = pd.DataFrame(
            np.tile([0.5, -2.0, -2.0, 1.5, -2.0, -2.0], (5, 1)).astype(np.float64), index=ts.index, columns=cols
        )
        target_io3_omitted = pd.DataFrame(
            np.tile([0, 0, 0, 2, 2, 2], (5, 1)).astype(np.int32), index=ts.index, columns=cols
        )
        for ind in [
            F.from_apply_func(apply_func_edges_none, in_output_settings=in_output_settings),
            F.from_apply_func(apply_func_edges_none_nb, numba_loop=True, in_output_settings=in_output_settings),
        ]:
            res = ind.run(ts, [0, 1], in_out1=None, in_out2=np.full(ts.shape, -2.0, dtype=np.float64), in_out3=None)
            pd.testing.assert_frame_equal(res.in_out1, target_io1_omitted)
            pd.testing.assert_frame_equal(res.in_out2, target_io2_provided)
            pd.testing.assert_frame_equal(res.in_out3, target_io3_omitted)

        per_col_cols = pd.MultiIndex.from_tuples([(0, "a"), (1, "b"), (2, "c")], names=["custom_p", None])
        for ind in [
            F.from_apply_func(apply_func_edges_none, in_output_settings=in_output_settings),
            F.from_apply_func(apply_func_edges_none_nb, numba_loop=True, in_output_settings=in_output_settings),
        ]:
            res = ind.run(ts, [0, 1, 2], in_out1=None, in_out2=-2.0, in_out3=None, per_column=True)
            pd.testing.assert_frame_equal(
                res.in_out1,
                pd.DataFrame(np.tile([0, 1, 2], (5, 1)).astype(np.int64), index=ts.index, columns=per_col_cols),
            )
            pd.testing.assert_frame_equal(
                res.in_out2,
                pd.DataFrame(np.tile([0.5, 1.5, 2.5], (5, 1)).astype(np.float64), index=ts.index, columns=per_col_cols),
            )
            pd.testing.assert_frame_equal(
                res.in_out3,
                pd.DataFrame(np.tile([0, 2, 4], (5, 1)).astype(np.int32), index=ts.index, columns=per_col_cols),
            )

    def test_no_outputs(self):
        F = vbt.IndicatorFactory(param_names=["p"], in_output_names=["in_out"])

        def apply_func(in_out, p):
            in_out[:] = p

        @njit
        def apply_func_nb(in_out, p):
            in_out[:] = p

        target = pd.DataFrame(
            np.array(
                [[0, 0, 0, 1, 1, 1], [0, 0, 0, 1, 1, 1], [0, 0, 0, 1, 1, 1], [0, 0, 0, 1, 1, 1], [0, 0, 0, 1, 1, 1]]
            ),
            index=ts.index,
            columns=pd.MultiIndex.from_tuples(
                [(0, "a"), (0, "b"), (0, "c"), (1, "a"), (1, "b"), (1, "c")], names=["custom_p", None]
            ),
        )
        pd.testing.assert_frame_equal(
            F.from_apply_func(apply_func, in_output_settings=dict(in_out=dict(dtype=np.int64)))
            .run([0, 1], input_shape=ts.shape, input_index=ts.index, input_columns=ts.columns)
            .in_out,
            target,
        )
        pd.testing.assert_frame_equal(
            F.from_apply_func(apply_func_nb, numba_loop=True, in_output_settings=dict(in_out=dict(dtype=np.int64)))
            .run([0, 1], input_shape=ts.shape, input_index=ts.index, input_columns=ts.columns)
            .in_out,
            target,
        )

    def test_kwargs_to_args(self):
        F = vbt.IndicatorFactory(input_names=["ts"], output_names=["out"])

        def apply_func(ts, kw):
            return ts * kw

        @njit
        def apply_func_nb(ts, kw):
            return ts * kw

        pd.testing.assert_frame_equal(F.from_apply_func(apply_func, kwargs_to_args=["kw"]).run(ts, kw=2).out, ts * 2)
        pd.testing.assert_frame_equal(
            F.from_apply_func(apply_func_nb, numba_loop=True, kwargs_to_args=["kw"]).run(ts, kw=2).out, ts * 2
        )

    def test_cache(self):
        F = vbt.IndicatorFactory(input_names=["ts"], param_names=["p"], output_names=["out"])

        def cache_func(ts, ps):
            np.random.seed(seed)
            return np.random.uniform(0, 1)

        @njit
        def cache_func_nb(ts, ps):
            np.random.seed(seed)
            return np.random.uniform(0, 1)

        def apply_func(ts, p, c):
            return ts * p + c

        @njit
        def apply_func_nb(ts, p, c):
            return ts * p + c

        target = pd.DataFrame(
            np.array(
                [
                    [0.37454012, 0.37454012, 0.37454012, 1.37454012, 5.37454012, 1.37454012],
                    [0.37454012, 0.37454012, 0.37454012, 2.37454012, 4.37454012, 2.37454012],
                    [0.37454012, 0.37454012, 0.37454012, 3.37454012, 3.37454012, 3.37454012],
                    [0.37454012, 0.37454012, 0.37454012, 4.37454012, 2.37454012, 2.37454012],
                    [0.37454012, 0.37454012, 0.37454012, 5.37454012, 1.37454012, 1.37454012],
                ]
            ),
            index=ts.index,
            columns=pd.MultiIndex.from_tuples(
                [(0, "a"), (0, "b"), (0, "c"), (1, "a"), (1, "b"), (1, "c")], names=["custom_p", None]
            ),
        )
        pd.testing.assert_frame_equal(F.from_apply_func(apply_func, cache_func=cache_func).run(ts, [0, 1]).out, target)
        pd.testing.assert_frame_equal(
            F.from_apply_func(apply_func_nb, cache_func=cache_func_nb).run(ts, [0, 1]).out, target
        )
        # return_cache
        cache = F.from_apply_func(apply_func, cache_func=cache_func).run(ts, [0, 1], return_cache=True)
        assert cache == 0.3745401188473625
        cache = F.from_apply_func(apply_func_nb, cache_func=cache_func_nb).run(ts, [0, 1], return_cache=True)
        assert cache == 0.3745401188473625
        # use_cache
        pd.testing.assert_frame_equal(F.from_apply_func(apply_func).run(ts, [0, 1], use_cache=cache).out, target)
        pd.testing.assert_frame_equal(F.from_apply_func(apply_func_nb).run(ts, [0, 1], use_cache=cache).out, target)

        # per_column
        def cache_func(col, ts, ps):
            np.random.seed(seed + col)
            return np.random.uniform(0, 1)

        @njit
        def cache_func_nb(col, ts, ps):
            np.random.seed(seed + col)
            return np.random.uniform(0, 1)

        cache = F.from_apply_func(apply_func, cache_func=cache_func, pass_col=True).run(
            ts, [0, 1, 2], return_cache=True, per_column=True
        )
        assert cache == [0.3745401188473625, 0.11505456638977896, 0.8348421486656494]
        cache = F.from_apply_func(apply_func_nb, cache_func=cache_func_nb, pass_col=True).run(
            ts, [0, 1, 2], return_cache=True, per_column=True
        )
        assert cache == [0.3745401188473625, 0.11505456638977896, 0.8348421486656494]
        target = pd.DataFrame(
            np.array(
                [
                    [0.37454012, 5.115054566389779, 2.8348421486656497],
                    [0.37454012, 4.115054566389779, 4.8348421486656497],
                    [0.37454012, 3.115054566389779, 6.8348421486656497],
                    [0.37454012, 2.115054566389779, 4.8348421486656497],
                    [0.37454012, 1.115054566389779, 2.8348421486656497],
                ]
            ),
            index=ts.index,
            columns=pd.MultiIndex.from_tuples([(0, "a"), (1, "b"), (2, "c")], names=["custom_p", None]),
        )
        pd.testing.assert_frame_equal(
            F.from_apply_func(apply_func).run(ts, [0, 1, 2], use_cache=cache, per_column=True).out, target
        )
        pd.testing.assert_frame_equal(
            F.from_apply_func(apply_func_nb).run(ts, [0, 1, 2], use_cache=cache, per_column=True).out, target
        )

    def test_raw(self):
        F = vbt.IndicatorFactory(input_names=["ts"], param_names=["p"], output_names=["out"])

        def apply_func(ts, p, a, b=10):
            return ts * p + a + b

        @njit
        def apply_func_nb(ts, p, a, b):
            return ts * p + a + b

        target = np.array(
            [
                [110.0, 110.0, 110.0, 111.0, 115.0, 111.0],
                [110.0, 110.0, 110.0, 112.0, 114.0, 112.0],
                [110.0, 110.0, 110.0, 113.0, 113.0, 113.0],
                [110.0, 110.0, 110.0, 114.0, 112.0, 112.0],
                [110.0, 110.0, 110.0, 115.0, 111.0, 111.0],
            ]
        )
        np.testing.assert_array_equal(
            F.from_apply_func(apply_func, var_args=True).run(ts, [0, 1], 10, b=100, return_raw=True)[0][0], target
        )
        np.testing.assert_array_equal(
            F.from_apply_func(apply_func_nb, var_args=True).run(ts, [0, 1], 10, 100, return_raw=True)[0][0], target
        )
        np.testing.assert_array_equal(
            F.from_apply_func(apply_func, var_args=True).run(ts, [0, 1], 10, b=100, return_raw=True)[1], [(0,), (1,)]
        )
        np.testing.assert_array_equal(
            F.from_apply_func(apply_func_nb, var_args=True).run(ts, [0, 1], 10, 100, return_raw=True)[1], [(0,), (1,)]
        )
        assert F.from_apply_func(apply_func, var_args=True).run(ts, [0, 1], 10, b=100, return_raw=True)[2] == 3
        assert F.from_apply_func(apply_func_nb, var_args=True).run(ts, [0, 1], 10, 100, return_raw=True)[2] == 3
        assert F.from_apply_func(apply_func, var_args=True).run(ts, [0, 1], 10, b=100, return_raw=True)[3] == []
        assert F.from_apply_func(apply_func_nb, var_args=True).run(ts, [0, 1], 10, 100, return_raw=True)[3] == []
        raw_results = F.from_apply_func(apply_func, var_args=True).run(ts, [0, 1, 2], 10, b=100, return_raw=True)
        pd.testing.assert_frame_equal(
            F.from_apply_func(apply_func, var_args=True).run(ts, [0, 1], 10, b=100, use_raw=raw_results).out,
            F.from_apply_func(apply_func_nb, var_args=True).run(ts, [0, 1], 10, 100).out,
        )

        # per_column
        target = np.array(
            [
                [110.0, 115.0, 112.0],
                [110.0, 114.0, 114.0],
                [110.0, 113.0, 116.0],
                [110.0, 112.0, 114.0],
                [110.0, 111.0, 112.0],
            ]
        )
        np.testing.assert_array_equal(
            F.from_apply_func(apply_func, var_args=True).run(
                ts, [0, 1, 2], 10, b=100, return_raw=True, per_column=True
            )[0][0],
            target,
        )
        np.testing.assert_array_equal(
            F.from_apply_func(apply_func_nb, var_args=True).run(
                ts, [0, 1, 2], 10, 100, return_raw=True, per_column=True
            )[0][0],
            target,
        )
        np.testing.assert_array_equal(
            F.from_apply_func(apply_func, var_args=True).run(
                ts, [0, 1, 2], 10, b=100, return_raw=True, per_column=True
            )[1],
            [(0,), (1,), (2,)],
        )
        np.testing.assert_array_equal(
            F.from_apply_func(apply_func_nb, var_args=True).run(
                ts, [0, 1, 2], 10, 100, return_raw=True, per_column=True
            )[1],
            [(0,), (1,), (2,)],
        )
        assert F.from_apply_func(apply_func, var_args=True).run(ts, [0, 1, 2], 10, b=100, return_raw=True)[2] == 3
        assert F.from_apply_func(apply_func_nb, var_args=True).run(ts, [0, 1, 2], 10, 100, return_raw=True)[2] == 3
        assert F.from_apply_func(apply_func, var_args=True).run(ts, [0, 1, 2], 10, b=100, return_raw=True)[3] == []
        assert F.from_apply_func(apply_func_nb, var_args=True).run(ts, [0, 1, 2], 10, 100, return_raw=True)[3] == []
        raw_results = F.from_apply_func(apply_func, var_args=True).run(ts, [0, 1, 2], 10, b=100, return_raw=True)
        pd.testing.assert_frame_equal(
            F.from_apply_func(apply_func, var_args=True).run(ts, [0, 0, 0], 10, b=100, use_raw=raw_results).out,
            F.from_apply_func(apply_func_nb, var_args=True).run(ts, [0, 0, 0], 10, 100).out,
        )

    @pytest.mark.parametrize("test_to_2d,test_keep_pd", [(False, False), (False, True), (True, False), (True, True)])
    def test_to_2d_and_keep_pd(self, test_to_2d, test_keep_pd):
        F = vbt.IndicatorFactory(input_names=["ts"], in_output_names=["in_out"], output_names=["out"])

        def custom_func(_ts, _in_out):
            if test_to_2d:
                assert _ts.ndim == 2
                for __in_out in _in_out:
                    assert __in_out.ndim == 2
                if test_keep_pd:
                    pd.testing.assert_frame_equal(_ts, ts[["a"]].vbt.wrapper.wrap(_ts.values))
                    for __in_out in _in_out:
                        pd.testing.assert_frame_equal(__in_out, ts[["a"]].vbt.wrapper.wrap(__in_out.values))
            else:
                assert _ts.ndim == 1
                for __in_out in _in_out:
                    assert __in_out.ndim == 1
                if test_keep_pd:
                    pd.testing.assert_series_equal(_ts, ts["a"].vbt.wrapper.wrap(_ts.values))
                    for __in_out in _in_out:
                        pd.testing.assert_series_equal(__in_out, ts["a"].vbt.wrapper.wrap(__in_out.values))
            return _ts

        def apply_func(_ts, _in_out):
            if test_to_2d:
                assert _ts.ndim == 2
                assert _in_out.ndim == 2
                if test_keep_pd:
                    pd.testing.assert_frame_equal(_ts, ts[["a"]].vbt.wrapper.wrap(_ts.values))
                    pd.testing.assert_frame_equal(_in_out, ts[["a"]].vbt.wrapper.wrap(_in_out.values))
            else:
                assert _ts.ndim == 1
                assert _in_out.ndim == 1
                if test_keep_pd:
                    pd.testing.assert_series_equal(_ts, ts["a"].vbt.wrapper.wrap(_ts.values))
                    pd.testing.assert_series_equal(_in_out, ts["a"].vbt.wrapper.wrap(_in_out.values))
            return _ts

        _ = F.from_custom_func(custom_func, to_2d=test_to_2d, keep_pd=test_keep_pd, var_args=True).run(ts["a"])
        _ = F.from_apply_func(apply_func, to_2d=test_to_2d, keep_pd=test_keep_pd, var_args=True).run(ts["a"])

        def custom_func(_ts, _in_out, col=None):
            if test_to_2d:
                assert _ts.ndim == 2
                for __in_out in _in_out:
                    assert __in_out.ndim == 2
                if test_keep_pd:
                    pd.testing.assert_frame_equal(_ts, ts.iloc[:, [col]].vbt.wrapper.wrap(_ts.values))
                    for __in_out in _in_out:
                        pd.testing.assert_frame_equal(__in_out, ts.iloc[:, [col]].vbt.wrapper.wrap(__in_out.values))
            else:
                assert _ts.ndim == 1
                for __in_out in _in_out:
                    assert __in_out.ndim == 1
                if test_keep_pd:
                    pd.testing.assert_series_equal(_ts, ts.iloc[:, col].vbt.wrapper.wrap(_ts.values))
                    for __in_out in _in_out:
                        pd.testing.assert_series_equal(__in_out, ts.iloc[:, col].vbt.wrapper.wrap(__in_out.values))
            return _ts

        def apply_func(col, _ts, _in_out):
            if test_to_2d:
                assert _ts.ndim == 2
                assert _in_out.ndim == 2
                if test_keep_pd:
                    pd.testing.assert_frame_equal(_ts, ts.iloc[:, [col]].vbt.wrapper.wrap(_ts.values))
                    pd.testing.assert_frame_equal(_in_out, ts.iloc[:, [col]].vbt.wrapper.wrap(_in_out.values))
            else:
                assert _ts.ndim == 1
                assert _in_out.ndim == 1
                if test_keep_pd:
                    pd.testing.assert_series_equal(_ts, ts.iloc[:, col].vbt.wrapper.wrap(_ts.values))
                    pd.testing.assert_series_equal(_in_out, ts.iloc[:, col].vbt.wrapper.wrap(_in_out.values))
            return _ts

        _ = F.from_custom_func(custom_func, to_2d=test_to_2d, keep_pd=test_keep_pd, var_args=True).run(
            ts["a"], per_column=True, pass_col=True
        )
        _ = F.from_apply_func(apply_func, to_2d=test_to_2d, keep_pd=test_keep_pd, var_args=True).run(
            ts["a"], per_column=True, pass_col=True
        )

    def test_as_lists(self):
        F = vbt.IndicatorFactory(input_names=["ts"], param_names=["p"], output_names=["out"])

        def custom_func(input_list, in_output_list, param_list):
            return input_list[0] * param_list[0][0]

        @njit
        def custom_func_nb(input_list, in_output_list, param_list):
            return input_list[0] * param_list[0][0]

        target = pd.DataFrame(
            ts.values * 2,
            index=ts.index,
            columns=pd.MultiIndex.from_tuples([(2, "a"), (2, "b"), (2, "c")], names=["custom_p", None]),
        )
        pd.testing.assert_frame_equal(F.from_custom_func(custom_func, as_lists=True).run(ts, 2).out, target)
        pd.testing.assert_frame_equal(F.from_custom_func(custom_func_nb, as_lists=True).run(ts, 2).out, target)
        pd.testing.assert_frame_equal(
            F.from_custom_func(custom_func, as_lists=True).run(ts, 2, per_column=True).out, target
        )
        pd.testing.assert_frame_equal(
            F.from_custom_func(custom_func_nb, as_lists=True).run(ts, 2, per_column=True).out, target
        )

    def test_other(self):
        F = vbt.IndicatorFactory(input_names=["ts"], output_names=["o1", "o2"])

        def custom_func(ts):
            return ts, ts + 1, ts + 2

        @njit
        def custom_func_nb(ts):
            return ts, ts + 1, ts + 2

        obj, other = F.from_custom_func(custom_func).run(ts)
        np.testing.assert_array_equal(other, ts + 2)
        obj, other = F.from_custom_func(custom_func_nb).run(ts)
        np.testing.assert_array_equal(other, ts + 2)
        obj, *others = F.from_custom_func(custom_func).run(ts, per_column=True)
        for i, other in enumerate(others):
            np.testing.assert_array_equal(other[0], ts.iloc[:, [i]] + 2)
        obj, *others = F.from_custom_func(custom_func_nb).run(ts, per_column=True)
        for i, other in enumerate(others):
            np.testing.assert_array_equal(other[0], ts.iloc[:, [i]] + 2)

    def test_run_unique(self):
        F = vbt.IndicatorFactory(input_names=["ts"], param_names=["p1", "p2"], output_names=["out"])

        def apply_func(ts, p1, p2):
            return ts * (p1 + p2)

        pd.testing.assert_series_equal(
            F.from_apply_func(apply_func).run(ts["a"], 2, 3, run_unique=True).out,
            F.from_apply_func(apply_func).run(ts["a"], 2, 3, run_unique=False).out,
        )
        raw = F.from_apply_func(apply_func).run(ts["a"], [2, 2, 2], [3, 3, 3], run_unique=True, return_raw=True)
        np.testing.assert_array_equal(raw[0][0], np.array([[5.0], [10.0], [15.0], [20.0], [25.0]]))
        assert raw[1] == [(2, 3)]
        assert raw[2] == 1
        assert raw[3] == []
        pd.testing.assert_frame_equal(
            F.from_apply_func(apply_func).run(ts["a"], [2, 2, 2], [3, 3, 3], run_unique=True).out,
            F.from_apply_func(apply_func).run(ts["a"], [2, 2, 2], [3, 3, 3], run_unique=False).out,
        )
        pd.testing.assert_frame_equal(
            F.from_apply_func(apply_func).run(ts, 2, 3, run_unique=True).out,
            F.from_apply_func(apply_func).run(ts, 2, 3, run_unique=False).out,
        )
        pd.testing.assert_frame_equal(
            F.from_apply_func(apply_func).run(ts, [2, 2, 2], [3, 3, 3], run_unique=True).out,
            F.from_apply_func(apply_func).run(ts, [2, 2, 2], [3, 3, 3], run_unique=False).out,
        )
        pd.testing.assert_frame_equal(
            F.from_apply_func(apply_func).run(ts, [2, 3, 4], [4, 3, 2], run_unique=True).out,
            F.from_apply_func(apply_func).run(ts, [2, 3, 4], [4, 3, 2], run_unique=False).out,
        )

    def test_run_combs(self):
        # itertools.combinations
        F = vbt.IndicatorFactory(input_names=["ts"], param_names=["p1", "p2"], output_names=["out"])

        ind1 = F.from_apply_func(lambda ts, p1, p2: ts * p1 * p2).run(
            ts, [2, 2, 3], [10, 10, 11], short_name="custom_1"
        )
        ind2 = F.from_apply_func(lambda ts, p1, p2: ts * p1 * p2).run(
            ts, [3, 4, 4], [11, 12, 12], short_name="custom_2"
        )
        ind1_1, ind2_1 = F.from_apply_func(lambda ts, p1, p2: ts * p1 * p2).run_combs(
            ts, [2, 3, 4], [10, 11, 12], r=2, run_unique=False
        )
        ind1_2, ind2_2 = F.from_apply_func(lambda ts, p1, p2: ts * p1 * p2).run_combs(
            ts, [2, 3, 4], [10, 11, 12], r=2, run_unique=True
        )
        pd.testing.assert_frame_equal(ind1.out, ind1_1.out)
        pd.testing.assert_frame_equal(ind2.out, ind2_1.out)
        pd.testing.assert_frame_equal(ind1.out, ind1_2.out)
        pd.testing.assert_frame_equal(ind2.out, ind2_2.out)
        # itertools.product
        ind3 = F.from_apply_func(lambda ts, p1, p2: ts * p1 * p2).run(
            ts, [2, 2, 2, 3, 3, 3, 4, 4, 4], [10, 10, 10, 11, 11, 11, 12, 12, 12], short_name="custom_1"
        )
        ind4 = F.from_apply_func(lambda ts, p1, p2: ts * p1 * p2).run(
            ts, [2, 3, 4, 2, 3, 4, 2, 3, 4], [10, 11, 12, 10, 11, 12, 10, 11, 12], short_name="custom_2"
        )
        ind3_1, ind4_1 = F.from_apply_func(lambda ts, p1, p2: ts * p1 * p2).run_combs(
            ts, [2, 3, 4], [10, 11, 12], r=2, comb_func=product, run_unique=False
        )
        ind3_2, ind4_2 = F.from_apply_func(lambda ts, p1, p2: ts * p1 * p2).run_combs(
            ts, [2, 3, 4], [10, 11, 12], r=2, comb_func=product, run_unique=True
        )
        pd.testing.assert_frame_equal(ind3.out, ind3_1.out)
        pd.testing.assert_frame_equal(ind4.out, ind4_1.out)
        pd.testing.assert_frame_equal(ind3.out, ind3_2.out)
        pd.testing.assert_frame_equal(ind4.out, ind4_2.out)

    def test_run_combs_hide_default(self):
        # Built-in indicator with default param (ewm=False)
        ma1_exp = vbt.MA.run(ts, [2, 2, 3], False, short_name="ma_1", hide_default=False)
        ma2_exp = vbt.MA.run(ts, [3, 4, 4], False, short_name="ma_2", hide_default=False)
        for run_unique in (True, False):
            ma1, ma2 = vbt.MA.run_combs(ts, [2, 3, 4], hide_default=False, run_unique=run_unique)
            assert ma1.ma.columns.names == ["ma_1_window", "ma_1_ewm", None]
            assert ma2.ma.columns.names == ["ma_2_window", "ma_2_ewm", None]
            pd.testing.assert_frame_equal(ma1.ma, ma1_exp.ma)
            pd.testing.assert_frame_equal(ma2.ma, ma2_exp.ma)

        # Custom indicator with default param: call-level and factory-level hide_default
        F = vbt.IndicatorFactory(input_names=["ts"], param_names=["p1", "p2"], output_names=["out"])
        ind_cls_hide = F.from_apply_func(lambda ts, p1, p2: ts * p1 * p2, p2=10)
        ind_cls_show = F.from_apply_func(lambda ts, p1, p2: ts * p1 * p2, p2=10, hide_default=False)
        exp1 = ind_cls_hide.run(ts, [2, 2, 3], 10, short_name="custom_1", hide_default=False)
        exp2 = ind_cls_hide.run(ts, [3, 4, 4], 10, short_name="custom_2", hide_default=False)
        for ind1, ind2 in (
            ind_cls_hide.run_combs(ts, [2, 3, 4], hide_default=False, run_unique=True),
            ind_cls_hide.run_combs(ts, [2, 3, 4], hide_default=False, run_unique=False),
            ind_cls_show.run_combs(ts, [2, 3, 4], run_unique=True),
        ):
            assert ind1.out.columns.names == ["custom_1_p1", "custom_1_p2", None]
            assert ind2.out.columns.names == ["custom_2_p1", "custom_2_p2", None]
            pd.testing.assert_frame_equal(ind1.out, exp1.out)
            pd.testing.assert_frame_equal(ind2.out, exp2.out)

        ind1_hidden, ind2_hidden = ind_cls_hide.run_combs(ts, [2, 3, 4], hide_default=True)
        assert ind1_hidden.out.columns.names == ["custom_1_p1", None]
        assert ind2_hidden.out.columns.names == ["custom_2_p1", None]

        # Caller and factory hide_params sequences must not be mutated
        F3 = vbt.IndicatorFactory(input_names=["ts"], param_names=["p1", "p2", "p3"], output_names=["out"])
        factory_hide = ["p2"]
        ind3_cls = F3.from_apply_func(lambda ts, p1, p2, p3: ts * p1 * p2 * p3, p3=10, hide_params=factory_hide)

        caller_hide = ["p2"]
        i1, i2 = ind3_cls.run_combs(ts, [2, 3, 4], 5, hide_params=caller_hide)
        assert caller_hide == ["p2"]
        assert i1.out.columns.names == ["custom_1_p1", None]
        assert i2.out.columns.names == ["custom_2_p1", None]

        i1_tup, i2_tup = ind3_cls.run_combs(ts, [2, 3, 4], 5, hide_params=("p2",))
        assert i1_tup.out.columns.names == ["custom_1_p1", None]
        assert i2_tup.out.columns.names == ["custom_2_p1", None]

        i1_def, i2_def = ind3_cls.run_combs(ts, [2, 3, 4], 5)
        assert factory_hide == ["p2"]
        assert i1_def.out.columns.names == ["custom_1_p1", None]
        assert i2_def.out.columns.names == ["custom_2_p1", None]
        assert ind3_cls.run(ts, [2, 3], 5, 10).out.columns.names == ["custom_p1", "custom_p3", None]

    def test_wrapper(self):
        F = vbt.IndicatorFactory(input_names=["ts"], param_names=["p1", "p2"], output_names=["out"])

        obj = F.from_apply_func(lambda ts, p1, p2: ts * p1 * p2).run(ts["a"], 0, 1)
        assert obj.wrapper.ndim == 1
        pd.testing.assert_index_equal(obj.wrapper.index, ts.index)
        pd.testing.assert_index_equal(
            obj.wrapper.columns, pd.MultiIndex.from_tuples([(0, 1, "a")], names=["custom_p1", "custom_p2", None])
        )
        obj = F.from_apply_func(lambda ts, p1, p2: ts * p1 * p2).run(ts["a"], [0, 1], 2)
        assert obj.wrapper.ndim == 2
        pd.testing.assert_index_equal(obj.wrapper.index, ts.index)
        pd.testing.assert_index_equal(
            obj.wrapper.columns,
            pd.MultiIndex.from_tuples(
                [
                    (0, 2),
                    (1, 2),
                ],
                names=["custom_p1", "custom_p2"],
            ),
        )
        obj = F.from_apply_func(lambda ts, p1, p2: ts * p1 * p2).run(ts, 0, 1)
        assert obj.wrapper.ndim == 2
        pd.testing.assert_index_equal(obj.wrapper.index, ts.index)
        pd.testing.assert_index_equal(
            obj.wrapper.columns,
            pd.MultiIndex.from_tuples([(0, 1, "a"), (0, 1, "b"), (0, 1, "c")], names=["custom_p1", "custom_p2", None]),
        )
        obj = F.from_apply_func(lambda ts, p1, p2: ts * p1 * p2).run(ts, [1, 2], 3)
        assert obj.wrapper.ndim == 2
        pd.testing.assert_index_equal(obj.wrapper.index, ts.index)
        pd.testing.assert_index_equal(
            obj.wrapper.columns,
            pd.MultiIndex.from_tuples(
                [(1, 3, "a"), (1, 3, "b"), (1, 3, "c"), (2, 3, "a"), (2, 3, "b"), (2, 3, "c")],
                names=["custom_p1", "custom_p2", None],
            ),
        )
        obj = F.from_apply_func(lambda ts, p1, p2: ts * p1 * p2).run(ts["a"], 0, 1, per_column=True)
        assert obj.wrapper.ndim == 1
        pd.testing.assert_index_equal(obj.wrapper.index, ts.index)
        pd.testing.assert_index_equal(
            obj.wrapper.columns, pd.MultiIndex.from_tuples([(0, 1, "a")], names=["custom_p1", "custom_p2", None])
        )
        obj = F.from_apply_func(lambda ts, p1, p2: ts * p1 * p2).run(ts[["a"]], 0, 1, per_column=True)
        assert obj.wrapper.ndim == 2
        pd.testing.assert_index_equal(obj.wrapper.index, ts.index)
        pd.testing.assert_index_equal(
            obj.wrapper.columns, pd.MultiIndex.from_tuples([(0, 1, "a")], names=["custom_p1", "custom_p2", None])
        )
        obj = F.from_apply_func(lambda ts, p1, p2: ts * p1 * p2).run(ts, 0, 1, per_column=True)
        assert obj.wrapper.ndim == 2
        pd.testing.assert_index_equal(obj.wrapper.index, ts.index)
        pd.testing.assert_index_equal(
            obj.wrapper.columns,
            pd.MultiIndex.from_tuples([(0, 1, "a"), (0, 1, "b"), (0, 1, "c")], names=["custom_p1", "custom_p2", None]),
        )

    @pytest.mark.parametrize(
        "test_config",
        [
            lambda F, shape, *args, **kwargs: F.from_apply_func(
                lambda input_shape, p1, p2: np.empty(input_shape) * p1 * p2, require_input_shape=True
            ).run(shape, *args, **kwargs),
            lambda F, shape, *args, **kwargs: F.from_apply_func(lambda p1, p2: np.full(shape, p1 + p2)).run(
                *args, **kwargs
            ),
        ],
    )
    def test_no_inputs_wrapper(self, test_config):
        F = vbt.IndicatorFactory(param_names=["p1", "p2"], output_names=["out"])

        obj = test_config(F, (5,), 0, 1)
        assert obj.wrapper.ndim == 1
        pd.testing.assert_index_equal(obj.wrapper.index, pd.RangeIndex(start=0, stop=5, step=1))
        pd.testing.assert_index_equal(
            obj.wrapper.columns,
            pd.MultiIndex.from_tuples(
                [
                    (0, 1),
                ],
                names=["custom_p1", "custom_p2"],
            ),
        )
        obj = test_config(F, (5,), [0, 1], 2)
        assert obj.wrapper.ndim == 2
        pd.testing.assert_index_equal(obj.wrapper.index, pd.RangeIndex(start=0, stop=5, step=1))
        pd.testing.assert_index_equal(
            obj.wrapper.columns, pd.MultiIndex.from_tuples([(0, 2), (1, 2)], names=["custom_p1", "custom_p2"])
        )
        obj = test_config(F, (5, 3), [0, 1], 2)
        assert obj.wrapper.ndim == 2
        pd.testing.assert_index_equal(obj.wrapper.index, pd.RangeIndex(start=0, stop=5, step=1))
        pd.testing.assert_index_equal(
            obj.wrapper.columns,
            pd.MultiIndex.from_tuples(
                [(0, 2, 0), (0, 2, 1), (0, 2, 2), (1, 2, 0), (1, 2, 1), (1, 2, 2)],
                names=["custom_p1", "custom_p2", None],
            ),
        )
        obj = test_config(F, ts.shape, [0, 1], 2, input_index=ts.index, input_columns=ts.columns)
        assert obj.wrapper.ndim == ts.ndim
        pd.testing.assert_index_equal(obj.wrapper.index, ts.index)
        pd.testing.assert_index_equal(
            obj.wrapper.columns,
            pd.MultiIndex.from_tuples(
                [(0, 2, "a"), (0, 2, "b"), (0, 2, "c"), (1, 2, "a"), (1, 2, "b"), (1, 2, "c")],
                names=["custom_p1", "custom_p2", None],
            ),
        )

    def test_mappers(self):
        F = vbt.IndicatorFactory(input_names=["ts"], param_names=["p1", "p2"], output_names=["out"])

        obj = F.from_apply_func(lambda ts, p1, p2: ts * (p1 + p2)).run(ts, 0, 2)
        np.testing.assert_array_equal(obj._input_mapper, np.array([0, 1, 2]))
        np.testing.assert_array_equal(obj._p1_mapper, np.array([0, 0, 0]))
        np.testing.assert_array_equal(obj._p2_mapper, np.array([2, 2, 2]))
        assert obj._tuple_mapper == [(0, 2), (0, 2), (0, 2)]
        obj = F.from_apply_func(lambda ts, p1, p2: ts * (p1 + p2)).run(ts, [0, 1], [1, 2])
        np.testing.assert_array_equal(obj._input_mapper, np.array([0, 1, 2, 0, 1, 2]))
        np.testing.assert_array_equal(obj._p1_mapper, np.array([0, 0, 0, 1, 1, 1]))
        np.testing.assert_array_equal(obj._p2_mapper, np.array([1, 1, 1, 2, 2, 2]))
        assert obj._tuple_mapper == [(0, 1), (0, 1), (0, 1), (1, 2), (1, 2), (1, 2)]
        obj = F.from_apply_func(lambda ts, p1, p2: ts * (p1 + p2)).run(ts, [0, 1, 2], 3, per_column=True)
        np.testing.assert_array_equal(obj._input_mapper, np.array([0, 1, 2]))
        np.testing.assert_array_equal(obj._p1_mapper, np.array([0, 1, 2]))
        np.testing.assert_array_equal(obj._p2_mapper, np.array([3, 3, 3]))
        assert obj._tuple_mapper == [(0, 3), (1, 3), (2, 3)]

    def test_properties(self):
        I = vbt.IndicatorFactory(
            input_names=["ts1", "ts2"],
            param_names=["p1", "p2"],
            output_names=["o1", "o2"],
            in_output_names=["in_o1", "in_o2"],
            output_flags={"o1": "Hello"},
        ).from_apply_func(lambda ts1, ts2, p1, p2, in_o1, in_o2: (ts1, ts2))
        obj = I.run(ts, ts, [0, 1], 2)

        # Class properties
        assert I.input_names == ("ts1", "ts2")
        assert I.param_names == ("p1", "p2")
        assert I.output_names == ("o1", "o2")
        assert I.in_output_names == ("in_o1", "in_o2")
        assert I.output_flags == {"o1": "Hello"}

        # Instance properties
        assert obj.input_names == ("ts1", "ts2")
        assert obj.param_names == ("p1", "p2")
        assert obj.output_names == ("o1", "o2")
        assert obj.in_output_names == ("in_o1", "in_o2")
        assert obj.output_flags == {"o1": "Hello"}
        assert obj.short_name == "custom"
        assert obj.level_names == ("custom_p1", "custom_p2")
        assert obj.p1_list == [0, 1]
        assert obj.p2_list == [2, 2]

    def test_short_name(self):
        ma_default = vbt.MA.run(ts["a"], window=2)
        assert ma_default.short_name == "ma"
        assert ma_default.level_names == ("ma_window", "ma_ewm")

        ma_fast = vbt.MA.run(ts["a"], window=2, short_name="fast")
        assert ma_fast.short_name == "fast"
        assert ma_fast.level_names == ("fast_window", "fast_ewm")

        for run_unique in (False, True):
            fast, slow = vbt.MA.run_combs(
                ts["a"], window=[2, 3], short_names=["fast", "slow"], run_unique=run_unique
            )
            assert fast.short_name == "fast"
            assert slow.short_name == "slow"
            assert fast.level_names == ("fast_window", "fast_ewm")
            assert slow.level_names == ("slow_window", "slow_ewm")

            ma1, ma2 = vbt.MA.run_combs(ts["a"], window=[2, 3], run_unique=run_unique)
            assert ma1.short_name == "ma_1"
            assert ma2.short_name == "ma_2"
            assert ma1.level_names == ("ma_1_window", "ma_1_ewm")
            assert ma2.level_names == ("ma_2_window", "ma_2_ewm")

    @pytest.mark.parametrize("test_attr", ["ts1", "ts2", "o1", "o2", "in_o1", "in_o2", "co1", "co2"])
    def test_indexing(self, test_attr):
        obj = (
            vbt.IndicatorFactory(
                input_names=["ts1", "ts2"],
                param_names=["p1", "p2"],
                output_names=["o1", "o2"],
                in_output_names=["in_o1", "in_o2"],
                custom_output_props={"co1": lambda self: self.ts1 + self.ts2, "co2": lambda self: self.o1 + self.o2},
            )
            .from_apply_func(lambda ts1, ts2, p1, p2, in_o1, in_o2: (ts1, ts2))
            .run(ts, ts + 1, [1, 2], 3)
        )

        pd.testing.assert_frame_equal(
            getattr(obj.iloc[np.arange(3), np.arange(3)], test_attr),
            getattr(obj, test_attr).iloc[np.arange(3), np.arange(3)],
        )
        pd.testing.assert_series_equal(
            getattr(obj.loc[:, (1, 3, "a")], test_attr), getattr(obj, test_attr).loc[:, (1, 3, "a")]
        )
        pd.testing.assert_frame_equal(getattr(obj.loc[:, (1, 3)], test_attr), getattr(obj, test_attr).loc[:, (1, 3)])
        pd.testing.assert_frame_equal(getattr(obj[(1, 3)], test_attr), getattr(obj, test_attr)[(1, 3)])
        pd.testing.assert_frame_equal(
            getattr(obj.xs(1, axis=1, level=0), test_attr), getattr(obj, test_attr).xs(1, axis=1, level=0)
        )
        pd.testing.assert_frame_equal(
            getattr(obj.p1_loc[2], test_attr), getattr(obj, test_attr).xs(2, level="custom_p1", axis=1)
        )
        pd.testing.assert_frame_equal(
            getattr(obj.p1_loc[1:2], test_attr),
            pd.concat(
                (
                    getattr(obj, test_attr).xs(1, level="custom_p1", drop_level=False, axis=1),
                    getattr(obj, test_attr).xs(2, level="custom_p1", drop_level=False, axis=1),
                ),
                axis=1,
            ),
        )
        pd.testing.assert_frame_equal(
            getattr(obj.p1_loc[[1, 1, 1]], test_attr),
            pd.concat(
                (
                    getattr(obj, test_attr).xs(1, level="custom_p1", drop_level=False, axis=1),
                    getattr(obj, test_attr).xs(1, level="custom_p1", drop_level=False, axis=1),
                    getattr(obj, test_attr).xs(1, level="custom_p1", drop_level=False, axis=1),
                ),
                axis=1,
            ),
        )
        pd.testing.assert_frame_equal(
            getattr(obj.tuple_loc[(1, 3)], test_attr),
            getattr(obj, test_attr).xs((1, 3), level=("custom_p1", "custom_p2"), axis=1),
        )
        pd.testing.assert_frame_equal(
            getattr(obj.tuple_loc[(1, 3):(2, 3)], test_attr),
            pd.concat(
                (
                    getattr(obj, test_attr).xs((1, 3), level=("custom_p1", "custom_p2"), drop_level=False, axis=1),
                    getattr(obj, test_attr).xs((2, 3), level=("custom_p1", "custom_p2"), drop_level=False, axis=1),
                ),
                axis=1,
            ),
        )
        pd.testing.assert_frame_equal(
            getattr(obj.tuple_loc[[(1, 3), (1, 3), (1, 3)]], test_attr),
            pd.concat(
                (
                    getattr(obj, test_attr).xs((1, 3), level=("custom_p1", "custom_p2"), drop_level=False, axis=1),
                    getattr(obj, test_attr).xs((1, 3), level=("custom_p1", "custom_p2"), drop_level=False, axis=1),
                    getattr(obj, test_attr).xs((1, 3), level=("custom_p1", "custom_p2"), drop_level=False, axis=1),
                ),
                axis=1,
            ),
        )

    @pytest.mark.parametrize("multiindex", [False, True])
    @pytest.mark.parametrize("col_idxs", [1, [2, 0], [1, 1, 0], slice(None, None, -1)])
    def test_indexing_no_params(self, multiindex, col_idxs):
        # Unmapped inputs must follow the same mixed row/column selection as every output.
        left = ts.copy()
        left.index = left.index.tz_localize("UTC").rename("time")
        left.columns = pd.Index(["a", "b", "c"], name="asset")
        if multiindex:
            left.columns = pd.MultiIndex.from_tuples(
                [("prices", "a"), ("prices", "b"), ("prices", "c")], names=["kind", "asset"]
            )
        right = left * 2 + 10

        def apply_func(left, right, in_out):
            in_out[:] = left - right
            return left + right

        obj = (
            vbt.IndicatorFactory(
                input_names=["left", "right"],
                in_output_names=["in_out"],
                output_names=["out"],
                custom_output_props={"derived": lambda self: self.left + self.right},
            )
            .from_apply_func(apply_func)
            .run(left, right)
        )
        expected = dict(
            left=left.copy(), right=right.copy(), in_out=left - right, out=left + right, derived=left + right
        )
        selected = obj.iloc[[3, 1], col_idxs]
        for attr, original in expected.items():
            target = original.iloc[[3, 1], col_idxs]
            assert_equal = (
                pd.testing.assert_series_equal if isinstance(target, pd.Series) else pd.testing.assert_frame_equal
            )
            assert_equal(getattr(selected, attr), target)
            # A second selection must use the already selected inputs, including derived properties.
            assert_equal(getattr(selected.iloc[::-1], attr), target.iloc[::-1])

        # Selection must not mutate the original indicator or caller-owned input values.
        pd.testing.assert_frame_equal(left, expected["left"])
        pd.testing.assert_frame_equal(right, expected["right"])
        pd.testing.assert_frame_equal(obj.left, expected["left"])
        pd.testing.assert_frame_equal(obj.right, expected["right"])

    @pytest.mark.parametrize("as_frame", [False, True])
    def test_indexing_no_params_one_column(self, as_frame):
        # Series inputs are stored as 1D arrays; column selection must still preserve their public shape.
        source = ts[["a"]] if as_frame else ts["a"]
        obj = vbt.IndicatorFactory(input_names=["x"], output_names=["out"]).from_apply_func(lambda x: x * 2).run(source)
        selected = obj.iloc[[3, 1]]
        assert_equal = pd.testing.assert_frame_equal if as_frame else pd.testing.assert_series_equal
        assert_equal(selected.x, source.iloc[[3, 1]])
        assert_equal(selected.out, source.iloc[[3, 1]] * 2)
        if as_frame:
            # A materialized single column must still expand when selected more than once.
            pd.testing.assert_frame_equal(obj.iloc[:, [0, 0]].x, pd.concat([source, source], axis=1))

    @pytest.mark.parametrize("as_frame", [False, True])
    @pytest.mark.parametrize("keep_raw", [False, True])
    def test_indexing_no_params_compact_input(self, as_frame, keep_raw):
        # keep_raw may retain one input column while another input determines two output columns.
        x = pd.Series([1.0, 2.0, 3.0], index=ts.index[:3])
        y = pd.DataFrame({"A": [10.0, 11.0, 12.0], "B": [20.0, 21.0, 22.0]}, index=x.index)
        obj = (
            vbt.IndicatorFactory(input_names=["x", "y"], output_names=["out"])
            .from_apply_func(lambda x, y: x + y)
            .run(x.to_frame() if as_frame else x, y, broadcast_kwargs=dict(keep_raw=[keep_raw, False], columns_from=1))
        )
        expected_out = pd.DataFrame({"A": [11.0, 13.0, 15.0], "B": [21.0, 23.0, 25.0]}, index=x.index)
        reordered = obj.iloc[[2, 0], [1, 0, 1]]
        pd.testing.assert_frame_equal(reordered.out, expected_out.iloc[[2, 0], [1, 0, 1]])
        assert reordered._x.shape[1] == (1 if keep_raw else 3)

        # Both direct scalar selection and reselection from a reordered object must preserve B's values.
        expected = dict(x=x.rename("B"), y=y["B"], out=expected_out["B"])
        for selected, rows in [(obj.iloc[:, 1], slice(None)), (reordered.iloc[:, 0], [2, 0])]:
            for attr, original in expected.items():
                pd.testing.assert_series_equal(getattr(selected, attr), original.iloc[rows])

    def test_numeric_attr(self):
        obj = (
            vbt.IndicatorFactory(input_names=["ts"], param_names=["p"], output_names=["out"])
            .from_apply_func(lambda ts, p: ts * p)
            .run(ts, 1)
        )

        pd.testing.assert_frame_equal(obj.out_above(2), obj.out > 2)
        target = pd.DataFrame(
            np.array(
                [
                    [False, True, False, False, True, False],
                    [False, True, False, False, True, False],
                    [True, True, True, False, False, False],
                    [True, False, False, True, False, False],
                    [True, False, False, True, False, False],
                ]
            ),
            index=ts.index,
            columns=pd.MultiIndex.from_tuples(
                [
                    (2, 1, "a"),
                    (2, 1, "b"),
                    (2, 1, "c"),
                    (3, 1, "a"),
                    (3, 1, "b"),
                    (3, 1, "c"),
                ],
                names=["custom_out_above", "custom_p", None],
            ),
        )
        pd.testing.assert_frame_equal(obj.out_above([2, 3]), target)
        columns = target.columns.set_names("my_above", level=0)
        pd.testing.assert_frame_equal(
            obj.out_above([2, 3], level_name="my_above"),
            pd.DataFrame(target.values, index=target.index, columns=columns),
        )
        pd.testing.assert_frame_equal(
            obj.out_crossed_above(2),
            pd.DataFrame(
                np.array(
                    [
                        [False, False, False],
                        [False, False, False],
                        [True, False, True],
                        [False, False, False],
                        [False, False, False],
                    ]
                ),
                index=ts.index,
                columns=pd.MultiIndex.from_tuples(
                    [
                        (1, "a"),
                        (1, "b"),
                        (1, "c"),
                    ],
                    names=["custom_p", None],
                ),
            ),
        )
        pd.testing.assert_series_equal(
            obj.out_stats(),
            pd.Series(
                [
                    pd.Timestamp("2018-01-01 00:00:00"),
                    pd.Timestamp("2018-01-05 00:00:00"),
                    pd.Timedelta("5 days 00:00:00"),
                    5.0,
                    2.6,
                    1.3329792289008184,
                    1.0,
                    2.6666666666666665,
                    4.333333333333333,
                ],
                index=pd.Index(
                    ["Start", "End", "Period", "Count", "Mean", "Std", "Min", "Median", "Max"], dtype="object"
                ),
                name="agg_func_mean",
            ),
        )

    def test_boolean_attr(self):
        obj = (
            vbt.IndicatorFactory(
                input_names=["ts"],
                param_names=["p"],
                output_names=["out"],
                attr_settings=dict(out=dict(dtype=np.bool_)),
            )
            .from_apply_func(lambda ts, p: ts > p)
            .run(ts, 2)
        )

        pd.testing.assert_frame_equal(obj.out_and(True), obj.out)
        target = pd.DataFrame(
            np.array(
                [
                    [False, False, False, False, True, False],
                    [False, False, False, False, True, False],
                    [False, False, False, True, True, True],
                    [False, False, False, True, False, False],
                    [False, False, False, True, False, False],
                ]
            ),
            index=ts.index,
            columns=pd.MultiIndex.from_tuples(
                [
                    (False, 2, "a"),
                    (False, 2, "b"),
                    (False, 2, "c"),
                    (True, 2, "a"),
                    (True, 2, "b"),
                    (True, 2, "c"),
                ],
                names=["custom_out_and", "custom_p", None],
            ),
        )
        pd.testing.assert_frame_equal(obj.out_and([False, True]), target)
        columns = target.columns.set_names("my_and", level=0)
        pd.testing.assert_frame_equal(
            obj.out_and([False, True], level_name="my_and"),
            pd.DataFrame(target.values, index=target.index, columns=columns),
        )
        pd.testing.assert_series_equal(
            obj.out_stats(),
            pd.Series(
                [
                    pd.Timestamp("2018-01-01 00:00:00"),
                    pd.Timestamp("2018-01-05 00:00:00"),
                    pd.Timedelta("5 days 00:00:00"),
                    2.3333333333333335,
                    46.666666666666664,
                    pd.Timestamp("2018-01-02 08:00:00"),
                    pd.Timestamp("2018-01-03 16:00:00"),
                    0.0,
                    pd.Timedelta("1 days 00:00:00"),
                    pd.Timedelta("1 days 00:00:00"),
                    pd.Timedelta("1 days 00:00:00"),
                    pd.Timedelta("0 days 00:00:00"),
                    1.0,
                    55.55555555555555,
                    pd.Timedelta("2 days 08:00:00"),
                    pd.Timedelta("2 days 08:00:00"),
                    pd.Timedelta("2 days 08:00:00"),
                    pd.NaT,
                    pd.NaT,
                    pd.NaT,
                    pd.NaT,
                    pd.NaT,
                ],
                index=pd.Index(
                    [
                        "Start",
                        "End",
                        "Period",
                        "Total",
                        "Rate [%]",
                        "First Index",
                        "Last Index",
                        "Norm Avg Index [-1, 1]",
                        "Distance: Min",
                        "Distance: Max",
                        "Distance: Mean",
                        "Distance: Std",
                        "Total Partitions",
                        "Partition Rate [%]",
                        "Partition Length: Min",
                        "Partition Length: Max",
                        "Partition Length: Mean",
                        "Partition Length: Std",
                        "Partition Distance: Min",
                        "Partition Distance: Max",
                        "Partition Distance: Mean",
                        "Partition Distance: Std",
                    ],
                    dtype="object",
                ),
                name="agg_func_mean",
            ),
        )

    def test_mapping_attr(self):
        TestEnum = namedtuple("TestEnum", ["Hello", "World"])(0, 1)
        obj = (
            vbt.IndicatorFactory(output_names=["out"], attr_settings=dict(out=dict(dtype=TestEnum)))
            .from_apply_func(lambda: np.array([[0, 1], [1, -1]]))
            .run()
        )

        pd.testing.assert_frame_equal(obj.out_readable, pd.DataFrame([["Hello", "World"], ["World", None]]))
        pd.testing.assert_series_equal(
            obj.out_stats(),
            pd.Series(
                [0.0, 1.0, 2.0, 0.5, 0.5, 1.0],
                index=pd.Index(
                    ["Start", "End", "Period", "Value Counts: None", "Value Counts: Hello", "Value Counts: World"],
                    dtype="object",
                ),
                name="agg_func_mean",
            ),
        )

    def test_stats(self):
        @njit
        def apply_func_nb(ts):
            return ts**2, ts**3

        MyInd = vbt.IndicatorFactory(
            input_names=["ts"],
            output_names=["out1", "out2"],
            metrics=dict(sum_diff=dict(calc_func=lambda self, const: self.out2.sum() * self.out1.sum() + const)),
            stats_defaults=dict(settings=dict(const=1000)),
        ).from_apply_func(apply_func_nb)

        myind = MyInd.run(ts)
        pd.testing.assert_series_equal(myind.stats(), pd.Series([9535.0], index=["sum_diff"], name="agg_func_mean"))

    def test_dir(self):
        TestEnum = namedtuple("TestEnum", ["Hello", "World"])(0, 1)
        F = vbt.IndicatorFactory(
            input_names=["ts"],
            output_names=["o1", "o2"],
            in_output_names=["in_out"],
            param_names=["p1", "p2"],
            attr_settings={
                "ts": {"dtype": None},
                "o1": {"dtype": np.float64},
                "o2": {"dtype": np.bool_},
                "in_out": {"dtype": TestEnum},
            },
        )
        ind = F.from_apply_func(lambda ts, in_out, p1, p2: (ts + in_out, ts + in_out)).run(ts, 100, 200)
        test_attr_list = dir(ind)
        if sys.version_info >= (3, 14):
            expected_attrs = ["__annotate_func__"]
        else:
            expected_attrs = ["__annotations__"]
        expected_attrs.extend(
            [
                "__class__",
                "__copy__",
                "__deepcopy__",
                "__delattr__",
                "__dict__",
                "__dir__",
                "__doc__",
                "__eq__",
            ]
        )
        if sys.version_info >= (3, 13):
            expected_attrs.append("__firstlineno__")
        expected_attrs.extend(
            [
                "__format__",
                "__ge__",
                "__getattribute__",
                "__getitem__",
            ]
        )
        expected_attrs.append("__getstate__")
        expected_attrs.extend(
            [
                "__gt__",
                "__hash__",
                "__init__",
                "__init_subclass__",
                "__le__",
                "__lt__",
                "__module__",
                "__ne__",
                "__new__",
                "__reduce__",
                "__reduce_ex__",
                "__repr__",
                "__setattr__",
                "__sizeof__",
            ]
        )
        if sys.version_info >= (3, 13):
            expected_attrs.append("__static_attributes__")
        expected_attrs.extend(
            [
                "__str__",
                "__subclasshook__",
                "__weakref__",
                "_config",
                "_iloc",
                "_in_out",
                "_in_output_names",
                "_indexing_kwargs",
                "_input_mapper",
                "_input_names",
                "_level_names",
                "_loc",
                "_metrics",
                "_o1",
                "_o2",
                "_output_flags",
                "_output_names",
                "_p1_list",
                "_p1_loc",
                "_p1_mapper",
                "_p2_list",
                "_p2_loc",
                "_p2_mapper",
                "_param_names",
                "_run",
                "_run_combs",
                "_short_name",
                "_subplots",
                "_ts",
                "_tuple_loc",
                "_tuple_mapper",
                "_wrapper",
                "apply_func",
                "build_metrics_doc",
                "build_subplots_doc",
                "config",
                "copy",
                "custom_func",
                "deep_getattr",
                "dumps",
                "iloc",
                "in_out",
                "in_out_readable",
                "in_out_stats",
                "in_output_names",
                "indexing_func",
                "indexing_kwargs",
                "input_names",
                "level_names",
                "load",
                "loads",
                "loc",
                "metrics",
                "o1",
                "o1_above",
                "o1_below",
                "o1_crossed_above",
                "o1_crossed_below",
                "o1_equal",
                "o1_stats",
                "o2",
                "o2_and",
                "o2_or",
                "o2_stats",
                "o2_xor",
                "output_flags",
                "output_names",
                "override_metrics_doc",
                "override_subplots_doc",
                "p1_list",
                "p1_loc",
                "p2_list",
                "p2_loc",
                "param_names",
                "plots",
                "plots_defaults",
                "post_resolve_attr",
                "pre_resolve_attr",
                "regroup",
                "replace",
                "resolve_attr",
                "resolve_self",
                "run",
                "run_combs",
                "save",
                "select_one",
                "select_one_from_obj",
                "self_aliases",
                "short_name",
                "stats",
                "stats_defaults",
                "subplots",
                "to_doc",
                "ts",
                "ts_above",
                "ts_below",
                "ts_crossed_above",
                "ts_crossed_below",
                "ts_equal",
                "ts_stats",
                "tuple_loc",
                "update_config",
                "wrapper",
                "writeable_attrs",
                "xs",
            ]
        )
        assert test_attr_list == expected_attrs

    def test_get_talib_indicators(self):
        if talib_available:
            assert len(vbt.IndicatorFactory.get_talib_indicators()) > 0

    def test_from_talib(self):
        if talib_available:
            # with params
            target = pd.DataFrame(
                np.array(
                    [[np.nan, np.nan, np.nan], [2.5, 5.5, 2.5], [3.5, 4.5, 3.5], [4.5, 3.5, 3.5], [5.5, 2.5, 2.5]]
                ),
                index=ts.index,
                columns=pd.MultiIndex.from_tuples(
                    [(2, 2, 2, "a"), (2, 2, 2, "b"), (2, 2, 2, "c")],
                    names=["bbands_timeperiod", "bbands_nbdevup", "bbands_nbdevdn", None],
                ),
            )
            BBANDS = vbt.talib("BBANDS")
            pd.testing.assert_frame_equal(BBANDS.run(ts, timeperiod=2, nbdevup=2, nbdevdn=2).upperband, target)
            pd.testing.assert_frame_equal(BBANDS.run(ts, timeperiod=2, nbdevup=2, nbdevdn=2).middleband, target - 1)
            pd.testing.assert_frame_equal(BBANDS.run(ts, timeperiod=2, nbdevup=2, nbdevdn=2).lowerband, target - 2)
            target = pd.DataFrame(
                np.array(
                    [
                        [np.nan, np.nan, np.nan, np.nan, np.nan, np.nan],
                        [2.5, 5.5, 2.5, 2.5, 5.5, 2.5],
                        [3.5, 4.5, 3.5, 3.5, 4.5, 3.5],
                        [4.5, 3.5, 3.5, 4.5, 3.5, 3.5],
                        [5.5, 2.5, 2.5, 5.5, 2.5, 2.5],
                    ]
                ),
                index=ts.index,
                columns=pd.MultiIndex.from_tuples(
                    [(2, 2, 2, "a"), (2, 2, 2, "b"), (2, 2, 2, "c"), (2, 2, 2, "a"), (2, 2, 2, "b"), (2, 2, 2, "c")],
                    names=["bbands_timeperiod", "bbands_nbdevup", "bbands_nbdevdn", None],
                ),
            )
            BBANDS = vbt.talib("BBANDS")
            pd.testing.assert_frame_equal(BBANDS.run(ts, timeperiod=[2, 2], nbdevup=2, nbdevdn=2).upperband, target)
            pd.testing.assert_frame_equal(
                BBANDS.run(ts, timeperiod=[2, 2], nbdevup=2, nbdevdn=2).middleband, target - 1
            )
            pd.testing.assert_frame_equal(BBANDS.run(ts, timeperiod=[2, 2], nbdevup=2, nbdevdn=2).lowerband, target - 2)
            # without params
            OBV = vbt.talib("OBV")
            pd.testing.assert_frame_equal(
                OBV.run(ts, ts * 2).real,
                pd.DataFrame(
                    np.array(
                        [[2.0, 10.0, 2.0], [6.0, 2.0, 6.0], [12.0, -4.0, 12.0], [20.0, -8.0, 8.0], [30.0, -10.0, 6.0]]
                    ),
                    index=ts.index,
                    columns=ts.columns,
                ),
            )

    def test_get_pandas_ta_indicators(self):
        if pandas_ta_available:
            assert len(vbt.IndicatorFactory.get_pandas_ta_indicators()) > 0

    def test_from_pandas_ta(self):
        if pandas_ta_available:
            pd.testing.assert_frame_equal(
                vbt.pandas_ta("SMA").run(ts, 2).sma,
                pd.DataFrame(
                    ts.rolling(2).mean().values,
                    index=ts.index,
                    columns=pd.MultiIndex.from_tuples([(2, "a"), (2, "b"), (2, "c")], names=["sma_length", None]),
                ),
            )
            pd.testing.assert_frame_equal(
                vbt.pandas_ta("SMA").run(ts["a"], [2, 3, 4]).sma,
                pd.DataFrame(
                    np.column_stack(
                        (
                            ts["a"].rolling(2).mean().values,
                            ts["a"].rolling(3).mean().values,
                            ts["a"].rolling(4).mean().values,
                        )
                    ),
                    index=ts.index,
                    columns=pd.Index([2, 3, 4], dtype="int64", name="sma_length"),
                ),
            )

    @pytest.mark.skipif(not pandas_ta_available, reason="pandas-ta is not installed")
    @pytest.mark.parametrize("multi_columns", [False, True])
    def test_from_pandas_ta_single_output_frame(self, multi_columns):
        close = ts if multi_columns else ts["a"]
        result = vbt.pandas_ta("TTM_TREND").run(close, close, close, length=[2, 3]).ttm_trnd
        columns = ts.columns if multi_columns else ["a"]
        expected = np.column_stack(
            [
                pandas_ta.ttm_trend(ts[col], ts[col], ts[col], length=length).iloc[:, 0]
                for length in [2, 3]
                for col in columns
            ]
        )
        if multi_columns:
            expected_columns = pd.MultiIndex.from_product([[2, 3], columns], names=["ttm_trend_length", None])
        else:
            expected_columns = pd.Index([2, 3], name="ttm_trend_length")
        pd.testing.assert_frame_equal(result, pd.DataFrame(expected, index=ts.index, columns=expected_columns))

    def test_get_ta_indicators(self):
        if ta_available:
            assert len(vbt.IndicatorFactory.get_ta_indicators()) > 0

    def test_parse_ta_config_output_from_docstring(self):
        assert vbt.IndicatorFactory.parse_ta_config(TaStyleIndicator)["output_names"] == ["out"]

    def test_from_ta(self):
        if ta_available:
            pd.testing.assert_frame_equal(
                vbt.ta("SMAIndicator").run(ts, 2).sma_indicator,
                pd.DataFrame(
                    ts.rolling(2).mean().values,
                    index=ts.index,
                    columns=pd.MultiIndex.from_tuples(
                        [(2, "a"), (2, "b"), (2, "c")], names=["smaindicator_window", None]
                    ),
                ),
            )
            pd.testing.assert_frame_equal(
                vbt.ta("SMAIndicator").run(ts["a"], [2, 3, 4]).sma_indicator,
                pd.DataFrame(
                    np.column_stack(
                        (
                            ts["a"].rolling(2).mean().values,
                            ts["a"].rolling(3).mean().values,
                            ts["a"].rolling(4).mean().values,
                        )
                    ),
                    index=ts.index,
                    columns=pd.Index([2, 3, 4], dtype="int64", name="smaindicator_window"),
                ),
            )
            target = pd.DataFrame(
                np.array(
                    [[np.nan, np.nan, np.nan], [2.5, 5.5, 2.5], [3.5, 4.5, 3.5], [4.5, 3.5, 3.5], [5.5, 2.5, 2.5]]
                ),
                index=ts.index,
                columns=pd.MultiIndex.from_tuples(
                    [(2, 2, "a"), (2, 2, "b"), (2, 2, "c")],
                    names=["bollingerbands_window", "bollingerbands_window_dev", None],
                ),
            )
            BollingerBands = vbt.ta("BollingerBands")
            pd.testing.assert_frame_equal(BollingerBands.run(ts, window=2, window_dev=2).bollinger_hband, target)
            pd.testing.assert_frame_equal(BollingerBands.run(ts, window=2, window_dev=2).bollinger_mavg, target - 1)
            pd.testing.assert_frame_equal(BollingerBands.run(ts, window=2, window_dev=2).bollinger_lband, target - 2)

            close = pd.Series([1.0, 3.0, 2.0, 5.0, 4.0, 7.0, 6.0, 9.0, 7.0, 8.0])
            params = dict(window=3, smooth1=2, smooth2=2)
            expected = ta.momentum.StochRSIIndicator(close, **params).stochrsi_k()
            actual = vbt.ta("StochRSIIndicator").run(close, **params).stochrsi_k
            np.testing.assert_allclose(actual.values, expected.values)


# ############# basic.py ############# #

close_ts = pd.Series(
    [1, 2, 3, 4, 3, 2, 1],
    index=pd.DatetimeIndex(
        [
            datetime(2018, 1, 1),
            datetime(2018, 1, 2),
            datetime(2018, 1, 3),
            datetime(2018, 1, 4),
            datetime(2018, 1, 5),
            datetime(2018, 1, 6),
            datetime(2018, 1, 7),
        ]
    ),
)
high_ts = close_ts * 1.1
low_ts = close_ts * 0.9
volume_ts = pd.Series([4, 3, 2, 1, 2, 3, 4], index=close_ts.index)


class TestBasic:
    def test_MA(self):
        pd.testing.assert_frame_equal(
            vbt.MA.run(close_ts, window=(2, 3), ewm=(False, True), param_product=True).ma,
            pd.DataFrame(
                np.array(
                    [
                        [np.nan, np.nan, np.nan, np.nan],
                        [1.5, 1.66666667, np.nan, np.nan],
                        [2.5, 2.55555556, 2.0, 2.25],
                        [3.5, 3.51851852, 3.0, 3.125],
                        [3.5, 3.17283951, 3.33333333, 3.0625],
                        [2.5, 2.3909465, 3.0, 2.53125],
                        [1.5, 1.46364883, 2.0, 1.765625],
                    ]
                ),
                index=close_ts.index,
                columns=pd.MultiIndex.from_tuples(
                    [(2, False), (2, True), (3, False), (3, True)], names=["ma_window", "ma_ewm"]
                ),
            ),
        )

    @pytest.mark.parametrize("ddof", [0, 1])
    @pytest.mark.parametrize("adjust", [False, True])
    def test_MSTD(self, ddof, adjust):
        expected = {}
        for window, ewm in product((2, 3), (False, True)):
            if ewm:
                expected[(window, ewm)] = close_ts.ewm(span=window, min_periods=window, adjust=adjust).std(
                    bias=ddof == 0
                )
            else:
                expected[(window, ewm)] = close_ts.rolling(window).std(ddof=ddof)
        expected = pd.DataFrame(expected)
        expected.columns.names = ["mstd_window", "mstd_ewm"]
        kwargs = {} if ddof == 0 else dict(ddof=ddof)
        actual = vbt.MSTD.run(
            close_ts, window=(2, 3), ewm=(False, True), param_product=True, adjust=adjust, **kwargs
        ).mstd
        pd.testing.assert_frame_equal(actual, expected)

    @pytest.mark.parametrize("ddof", [0, 1])
    @pytest.mark.parametrize("adjust", [False, True])
    def test_BBANDS(self, ddof, adjust):
        expected = {name: {} for name in ("middle", "upper", "lower", "percent_b", "bandwidth")}
        for window, ewm, alpha in product((2, 3), (False, True), (2.0, 3.0)):
            if ewm:
                rolling = close_ts.ewm(span=window, min_periods=window, adjust=adjust)
                middle = rolling.mean()
                std = rolling.std(bias=ddof == 0)
            else:
                rolling = close_ts.rolling(window)
                middle = rolling.mean()
                std = rolling.std(ddof=ddof)
            upper = middle + alpha * std
            lower = middle - alpha * std
            key = (window, ewm, alpha)
            expected["middle"][key] = middle
            expected["upper"][key] = upper
            expected["lower"][key] = lower
            expected["percent_b"][key] = (close_ts - lower) / (upper - lower)
            expected["bandwidth"][key] = (upper - lower) / middle
        kwargs = {} if ddof == 0 else dict(ddof=ddof)
        bands = vbt.BBANDS.run(
            close_ts, window=(2, 3), alpha=(2.0, 3.0), ewm=(False, True), param_product=True, adjust=adjust, **kwargs
        )
        for name, values in expected.items():
            frame = pd.DataFrame(values)
            frame.columns.names = ["bb_window", "bb_ewm", "bb_alpha"]
            pd.testing.assert_frame_equal(getattr(bands, name), frame)

    def test_RSI(self):
        pd.testing.assert_frame_equal(
            vbt.RSI.run(close_ts, window=(2, 3), ewm=(False, True), param_product=True).rsi,
            pd.DataFrame(
                np.array(
                    [
                        [np.nan, np.nan, np.nan, np.nan],
                        [np.nan, np.nan, np.nan, np.nan],
                        [100.0, 100.0, np.nan, np.nan],
                        [100.0, 100.0, 100.0, 100.0],
                        [50.0, 33.33333333, 66.66666667, 50.0],
                        [0.0, 11.11111111, 33.33333333, 25.0],
                        [0.0, 3.7037037, 0.0, 12.5],
                    ]
                ),
                index=close_ts.index,
                columns=pd.MultiIndex.from_tuples(
                    [(2, False), (2, True), (3, False), (3, True)], names=["rsi_window", "rsi_ewm"]
                ),
            ),
        )

    @pytest.mark.parametrize("dtype, offset", [(np.uint8, 0), (np.uint16, 0), (np.uint32, 0), (np.uint64, 2**63 - 1)])
    def test_RSI_unsigned_prices(self, dtype, offset):
        # The uint64 prices cross the signed boundary and differ by less than float64 can resolve.
        close = pd.Series([offset + x for x in (2, 1, 0, 2, 2)], dtype=dtype, index=close_ts.index[:5], name="price")
        before = close.copy()
        rsi = vbt.RSI.run(close, window=2, ewm=False, engine="auto").rsi
        # The two-period gains/losses are 0/2, 2/1, and 2/0 after warmup.
        expected = pd.Series([np.nan, np.nan, 0.0, 200 / 3, 100.0], index=close.index, name=(2, False, "price"))
        pd.testing.assert_series_equal(rsi, expected)
        pd.testing.assert_series_equal(close, before)

    def test_RSI_full_unsigned_distance(self):
        # Each movement spans the entire uint64 range. With adjust=True the later gain has triple weight.
        limit = np.iinfo(np.uint64).max
        close = pd.Series([limit, 0, limit], dtype=np.uint64, name="price")
        actual = vbt.RSI.run(close, window=2, ewm=True, adjust=True).rsi
        expected = pd.Series([np.nan, np.nan, 75.0], name=(2, True, "price"))
        pd.testing.assert_series_equal(actual, expected)

    def test_STOCH(self):
        columns = pd.MultiIndex.from_tuples(
            [
                (2, 2, False),
                (2, 2, True),
                (2, 3, False),
                (2, 3, True),
                (3, 2, False),
                (3, 2, True),
                (3, 3, False),
                (3, 3, True),
            ],
            names=["stoch_k_window", "stoch_d_window", "stoch_d_ewm"],
        )
        pd.testing.assert_frame_equal(
            vbt.STOCH.run(
                high_ts, low_ts, close_ts, k_window=(2, 3), d_window=(2, 3), d_ewm=(False, True), param_product=True
            ).percent_k,
            pd.DataFrame(
                np.array(
                    [
                        [np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan],
                        [84.61538462, 84.61538462, 84.61538462, 84.61538462, np.nan, np.nan, np.nan, np.nan],
                        [80.0, 80.0, 80.0, 80.0, 87.5, 87.5, 87.5, 87.5],
                        [
                            76.47058824,
                            76.47058824,
                            76.47058824,
                            76.47058824,
                            84.61538462,
                            84.61538462,
                            84.61538462,
                            84.61538462,
                        ],
                        [
                            17.64705882,
                            17.64705882,
                            17.64705882,
                            17.64705882,
                            17.64705882,
                            17.64705882,
                            17.64705882,
                            17.64705882,
                        ],
                        [
                            13.33333333,
                            13.33333333,
                            13.33333333,
                            13.33333333,
                            7.69230769,
                            7.69230769,
                            7.69230769,
                            7.69230769,
                        ],
                        [
                            7.69230769,
                            7.69230769,
                            7.69230769,
                            7.69230769,
                            4.16666667,
                            4.16666667,
                            4.16666667,
                            4.16666667,
                        ],
                    ]
                ),
                index=close_ts.index,
                columns=columns,
            ),
        )
        pd.testing.assert_frame_equal(
            vbt.STOCH.run(
                high_ts, low_ts, close_ts, k_window=(2, 3), d_window=(2, 3), d_ewm=(False, True), param_product=True
            ).percent_d,
            pd.DataFrame(
                np.array(
                    [
                        [np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan],
                        [np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan],
                        [82.30769231, 81.53846154, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan],
                        [78.23529412, 78.15987934, 80.36199095, 79.38914027, 86.05769231, 85.57692308, np.nan, np.nan],
                        [
                            47.05882353,
                            37.81799899,
                            58.03921569,
                            48.51809955,
                            51.13122172,
                            40.29034691,
                            63.25414781,
                            51.85237557,
                        ],
                        [
                            15.49019608,
                            21.49488855,
                            35.81699346,
                            30.92571644,
                            12.66968326,
                            18.55832076,
                            36.65158371,
                            29.77234163,
                        ],
                        [
                            10.51282051,
                            12.29316798,
                            12.89089995,
                            19.30901207,
                            5.92948718,
                            8.9638847,
                            9.83534439,
                            16.96950415,
                        ],
                    ]
                ),
                index=close_ts.index,
                columns=columns,
            ),
        )

    def test_MACD(self):
        columns = pd.MultiIndex.from_tuples(
            [
                (2, 3, 2, False, False),
                (2, 3, 2, False, True),
                (2, 3, 2, True, False),
                (2, 3, 2, True, True),
                (2, 3, 3, False, False),
                (2, 3, 3, False, True),
                (2, 3, 3, True, False),
                (2, 3, 3, True, True),
                (2, 4, 2, False, False),
                (2, 4, 2, False, True),
                (2, 4, 2, True, False),
                (2, 4, 2, True, True),
                (2, 4, 3, False, False),
                (2, 4, 3, False, True),
                (2, 4, 3, True, False),
                (2, 4, 3, True, True),
                (3, 3, 2, False, False),
                (3, 3, 2, False, True),
                (3, 3, 2, True, False),
                (3, 3, 2, True, True),
                (3, 3, 3, False, False),
                (3, 3, 3, False, True),
                (3, 3, 3, True, False),
                (3, 3, 3, True, True),
                (3, 4, 2, False, False),
                (3, 4, 2, False, True),
                (3, 4, 2, True, False),
                (3, 4, 2, True, True),
                (3, 4, 3, False, False),
                (3, 4, 3, False, True),
                (3, 4, 3, True, False),
                (3, 4, 3, True, True),
            ],
            names=["macd_fast_window", "macd_slow_window", "macd_signal_window", "macd_macd_ewm", "macd_signal_ewm"],
        )

        pd.testing.assert_frame_equal(
            vbt.MACD.run(
                close_ts,
                fast_window=(2, 3),
                slow_window=(3, 4),
                signal_window=(2, 3),
                macd_ewm=(False, True),
                signal_ewm=(False, True),
                param_product=True,
            ).macd,
            pd.DataFrame(
                np.array(
                    [
                        [
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                        ],
                        [
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                        ],
                        [
                            0.5,
                            0.5,
                            0.30555556,
                            0.30555556,
                            0.5,
                            0.5,
                            0.30555556,
                            0.30555556,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                        ],
                        [
                            0.5,
                            0.5,
                            0.39351852,
                            0.39351852,
                            0.5,
                            0.5,
                            0.39351852,
                            0.39351852,
                            1.0,
                            1.0,
                            0.69451852,
                            0.69451852,
                            1.0,
                            1.0,
                            0.69451852,
                            0.69451852,
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                            0.5,
                            0.5,
                            0.301,
                            0.301,
                            0.5,
                            0.5,
                            0.301,
                            0.301,
                        ],
                        [
                            0.16666667,
                            0.16666667,
                            0.11033951,
                            0.11033951,
                            0.16666667,
                            0.16666667,
                            0.11033951,
                            0.11033951,
                            0.5,
                            0.5,
                            0.27843951,
                            0.27843951,
                            0.5,
                            0.5,
                            0.27843951,
                            0.27843951,
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                            0.33333333,
                            0.33333333,
                            0.1681,
                            0.1681,
                            0.33333333,
                            0.33333333,
                            0.1681,
                            0.1681,
                        ],
                        [
                            -0.5,
                            -0.5,
                            -0.1403035,
                            -0.1403035,
                            -0.5,
                            -0.5,
                            -0.1403035,
                            -0.1403035,
                            -0.5,
                            -0.5,
                            -0.1456935,
                            -0.1456935,
                            -0.5,
                            -0.5,
                            -0.1456935,
                            -0.1456935,
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                            -0.00539,
                            -0.00539,
                            0.0,
                            0.0,
                            -0.00539,
                            -0.00539,
                        ],
                        [
                            -0.5,
                            -0.5,
                            -0.30197617,
                            -0.30197617,
                            -0.5,
                            -0.5,
                            -0.30197617,
                            -0.30197617,
                            -1.0,
                            -1.0,
                            -0.45833517,
                            -0.45833517,
                            -1.0,
                            -1.0,
                            -0.45833517,
                            -0.45833517,
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                            -0.5,
                            -0.5,
                            -0.156359,
                            -0.156359,
                            -0.5,
                            -0.5,
                            -0.156359,
                            -0.156359,
                        ],
                    ]
                ),
                index=close_ts.index,
                columns=columns,
            ),
        )
        pd.testing.assert_frame_equal(
            vbt.MACD.run(
                close_ts,
                fast_window=(2, 3),
                slow_window=(3, 4),
                signal_window=(2, 3),
                macd_ewm=(False, True),
                signal_ewm=(False, True),
                param_product=True,
            ).signal,
            pd.DataFrame(
                np.array(
                    [
                        [
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                        ],
                        [
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                        ],
                        [
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                        ],
                        [
                            0.5,
                            0.5,
                            0.34953704,
                            0.36419753,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                        ],
                        [
                            0.33333333,
                            0.27777778,
                            0.25192901,
                            0.19495885,
                            0.38888889,
                            0.33333333,
                            0.26980453,
                            0.22993827,
                            0.75,
                            0.66666667,
                            0.48647901,
                            0.41713251,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                            0.41666667,
                            0.38888889,
                            0.23455,
                            0.2124,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                        ],
                        [
                            -0.16666667,
                            -0.24074074,
                            -0.014982,
                            -0.02854938,
                            0.05555556,
                            -0.08333333,
                            0.12118484,
                            0.04481739,
                            0.0,
                            -0.11111111,
                            0.066373,
                            0.04191517,
                            0.33333333,
                            0.125,
                            0.27575484,
                            0.17039276,
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                            0.16666667,
                            0.12962963,
                            0.081355,
                            0.06720667,
                            0.27777778,
                            0.20833333,
                            0.15457,
                            0.11458,
                        ],
                        [
                            -0.5,
                            -0.41358025,
                            -0.22113983,
                            -0.2108339,
                            -0.27777778,
                            -0.29166667,
                            -0.11064672,
                            -0.12857939,
                            -0.75,
                            -0.7037037,
                            -0.30201433,
                            -0.29158505,
                            -0.33333333,
                            -0.4375,
                            -0.10852972,
                            -0.1439712,
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                            -0.25,
                            -0.29012346,
                            -0.0808745,
                            -0.08183711,
                            -0.05555556,
                            -0.14583333,
                            0.002117,
                            -0.0208895,
                        ],
                    ]
                ),
                index=close_ts.index,
                columns=columns,
            ),
        )
        pd.testing.assert_frame_equal(
            vbt.MACD.run(
                close_ts,
                fast_window=(2, 3),
                slow_window=(3, 4),
                signal_window=(2, 3),
                macd_ewm=(False, True),
                signal_ewm=(False, True),
                param_product=True,
            ).hist,
            pd.DataFrame(
                np.array(
                    [
                        [
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                        ],
                        [
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                        ],
                        [
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                        ],
                        [
                            0.0,
                            0.0,
                            0.04398148,
                            0.02932099,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                        ],
                        [
                            -0.16666667,
                            -0.11111111,
                            -0.14158951,
                            -0.08461934,
                            -0.22222222,
                            -0.16666667,
                            -0.15946502,
                            -0.11959877,
                            -0.25,
                            -0.16666667,
                            -0.20803951,
                            -0.138693,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                            -0.08333333,
                            -0.05555556,
                            -0.06645,
                            -0.0443,
                            np.nan,
                            np.nan,
                            np.nan,
                            np.nan,
                        ],
                        [
                            -0.33333333,
                            -0.25925926,
                            -0.1253215,
                            -0.11175412,
                            -0.55555556,
                            -0.41666667,
                            -0.26148834,
                            -0.18512088,
                            -0.5,
                            -0.38888889,
                            -0.2120665,
                            -0.18760867,
                            -0.83333333,
                            -0.625,
                            -0.42144834,
                            -0.31608626,
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                            -0.16666667,
                            -0.12962963,
                            -0.086745,
                            -0.07259667,
                            -0.27777778,
                            -0.20833333,
                            -0.15996,
                            -0.11997,
                        ],
                        [
                            0.0,
                            -0.08641975,
                            -0.08083633,
                            -0.09114226,
                            -0.22222222,
                            -0.20833333,
                            -0.19132945,
                            -0.17339678,
                            -0.25,
                            -0.2962963,
                            -0.15632083,
                            -0.16675011,
                            -0.66666667,
                            -0.5625,
                            -0.34980545,
                            -0.31436396,
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                            -0.25,
                            -0.20987654,
                            -0.0754845,
                            -0.07452189,
                            -0.44444444,
                            -0.35416667,
                            -0.158476,
                            -0.1354695,
                        ],
                    ]
                ),
                index=close_ts.index,
                columns=columns,
            ),
        )

    def test_ATR(self):
        columns = pd.MultiIndex.from_tuples(
            [(2, False), (2, True), (3, False), (3, True)], names=["atr_window", "atr_ewm"]
        )
        pd.testing.assert_frame_equal(
            vbt.ATR.run(high_ts, low_ts, close_ts, window=(2, 3), ewm=(False, True), param_product=True).tr,
            pd.DataFrame(
                np.array(
                    [
                        [0.2, 0.2, 0.2, 0.2],
                        [1.2, 1.2, 1.2, 1.2],
                        [1.3, 1.3, 1.3, 1.3],
                        [1.4, 1.4, 1.4, 1.4],
                        [1.3, 1.3, 1.3, 1.3],
                        [1.2, 1.2, 1.2, 1.2],
                        [1.1, 1.1, 1.1, 1.1],
                    ]
                ),
                index=close_ts.index,
                columns=columns,
            ),
        )
        pd.testing.assert_frame_equal(
            vbt.ATR.run(high_ts, low_ts, close_ts, window=(2, 3), ewm=(False, True), param_product=True).atr,
            pd.DataFrame(
                np.array(
                    [
                        [np.nan, np.nan, np.nan, np.nan],
                        [0.7, 0.86666667, np.nan, np.nan],
                        [1.25, 1.15555556, 0.9, 1.0],
                        [1.35, 1.31851852, 1.3, 1.2],
                        [1.35, 1.30617284, 1.33333333, 1.25],
                        [1.25, 1.23539095, 1.3, 1.225],
                        [1.15, 1.14513032, 1.2, 1.1625],
                    ]
                ),
                index=close_ts.index,
                columns=columns,
            ),
        )

    @pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.uint32, np.uint64])
    @pytest.mark.parametrize("order", ["C", "F"])
    def test_ATR_unsigned(self, dtype, order):
        # Distinct columns include falling prices and gaps in both directions.
        high = np.array([[105, 95], [95, 105], [109, 99], [100, 100]], dtype=dtype, order=order)
        low = np.array([[95, 90], [90, 95], [100, 90], [98, 98]], dtype=dtype, order=order)
        close = np.array([[100, 92], [92, 100], [105, 94], [99, 99]], dtype=dtype, order=order)
        before = [a.copy() for a in (high, low, close)]
        # For example, the falling first column has max(5, abs(95-100), abs(90-100)) = 10.
        expected = np.array([[10.0, 5.0], [10.0, 13.0], [17.0, 10.0], [7.0, 6.0]])
        np.testing.assert_array_equal(vbt.indicators.nb.true_range_nb(high, low, close), expected)

        index = pd.date_range("2024-01-01", periods=4, tz="UTC", name="date")
        columns = pd.Index(["A", "B"], name="asset")
        frames = [pd.DataFrame(a, index=index, columns=columns) for a in (high, low, close)]
        result = vbt.ATR.run(*frames, window=1, ewm=False, engine="numba")
        expected_columns = pd.MultiIndex.from_tuples(
            [(1, False, "A"), (1, False, "B")], names=["atr_window", "atr_ewm", "asset"]
        )
        expected_frame = pd.DataFrame(expected, index=index, columns=expected_columns)
        pd.testing.assert_frame_equal(result.tr, expected_frame)
        pd.testing.assert_frame_equal(result.atr, expected_frame)
        for original, snapshot in zip((high, low, close), before):
            np.testing.assert_array_equal(original, snapshot)

    @pytest.mark.parametrize(
        "dtype,prices",
        [
            pytest.param(np.uint64, [2**64 - 4, 2**64 - 3, 2**64 - 4], id="uint64-unit-gap"),
            pytest.param(np.int64, [2**63 - 4, 2**63 - 3, 2**63 - 4], id="int64-unit-gap"),
            pytest.param(np.int64, [-(2**63), 0], id="min-to-zero"),
            pytest.param(np.int64, [0, -(2**63)], id="zero-to-min"),
            pytest.param(np.int64, [-(2**63) + 1, 1], id="negative-to-positive"),
            pytest.param(np.int64, [1, -(2**63) + 1], id="positive-to-negative"),
            pytest.param(np.int64, [-1, 2**63 - 1], id="negative-to-max"),
            pytest.param(np.int64, [2**63 - 1, -1], id="max-to-negative"),
            pytest.param(np.int8, [-(2**7), 2**7 - 1, -(2**7)], id="int8-full-span"),
            pytest.param(np.int16, [-(2**15), 2**15 - 1, -(2**15)], id="int16-full-span"),
            pytest.param(np.int32, [-(2**31), 2**31 - 1, -(2**31)], id="int32-full-span"),
            pytest.param(np.int64, [-(2**63), 2**63 - 1, -(2**63)], id="int64-full-span"),
        ],
    )
    def test_ATR_integer_precision(self, dtype, prices):
        # Python integers preserve unit gaps and distances spanning the signed boundary.
        expected = np.array([0.0] + [float(abs(b - a)) for a, b in zip(prices[:-1], prices[1:])])
        prices = np.array(prices, dtype=dtype)
        arrays = (prices[:, None],) * 3
        np.testing.assert_array_equal(vbt.indicators.nb.true_range_nb(*arrays)[:, 0], expected)
        series = pd.Series(prices, index=pd.date_range("2024-01-01", periods=len(prices)), name="price")
        expected_series = pd.Series(expected, index=series.index, name=(1, False, "price"))
        for engine in ("numba", "auto"):
            np.testing.assert_array_equal(vbt.indicators.dispatch.true_range(*arrays, engine=engine)[:, 0], expected)
            result = vbt.ATR.run(series, series, series, window=1, ewm=False, engine=engine)
            pd.testing.assert_series_equal(result.tr, expected_series)
            pd.testing.assert_series_equal(result.atr, expected_series)

    @pytest.mark.parametrize("dtype", [np.uint8, np.uint32])
    def test_true_range_integer_distance_mixed(self, dtype):
        # These mixed operands still need a signed-int64-sized distance before output conversion.
        a, b = np.int64(np.iinfo(np.int64).min), dtype(np.iinfo(dtype).max)
        expected = float(int(b) - int(a))
        assert vbt.indicators.nb._true_range_distance_nb(a, b) == expected
        assert vbt.indicators.nb._true_range_distance_nb(b, a) == expected

    def test_ATR_integer_precision_unoptimized(self, tmp_path):
        # Reuse the precision cases in a fresh process/cache so optimization cannot mask overflow.
        script = """
import sys
import pytest
from numba import config

assert config.OPT == 0
raise SystemExit(pytest.main(sys.argv[1:]))
"""
        completed = subprocess.run(
            [sys.executable, "-c", script, f"{__file__}::TestBasic::test_ATR_integer_precision", "-q"],
            env={**os.environ, "NUMBA_OPT": "0", "NUMBA_CACHE_DIR": str(tmp_path)},
            capture_output=True,
            text=True,
        )
        assert completed.returncode == 0, completed.stdout + completed.stderr

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    @pytest.mark.parametrize("order", ["C", "F", "strided"])
    def test_true_range_floating_controls(self, dtype, order):
        def as_matrix(values):
            array = np.array(np.column_stack([values, values * 2]), dtype=dtype, order="F" if order == "F" else "C")
            return np.repeat(array, 2, axis=0)[::2] if order == "strided" else array

        # A missing previous close leaves the finite high-low range usable, as before.
        high = as_matrix(np.array([np.nan, 11, 12, 13, np.inf], dtype=dtype))
        low = as_matrix(np.array([0, 9, 10, 11, 11], dtype=dtype))
        close = as_matrix(np.array([5, np.nan, 11, 12, 12], dtype=dtype))
        np.testing.assert_array_equal(
            vbt.indicators.nb.true_range_nb(high, low, close),
            np.array([np.nan, 6.0, 2.0, 2.0, np.inf])[:, None] * [1, 2],
        )
        # Retain subtraction in the input floating dtype, including float32 rounding.
        prices = as_matrix(np.array([1e8, 1.0], dtype=dtype))
        expected = 1e8 if dtype == np.float32 else 99999999.0
        np.testing.assert_array_equal(
            vbt.indicators.nb.true_range_nb(prices, prices, prices), np.array([0.0, expected])[:, None] * [1, 2]
        )

    @pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int64, np.uint64])
    @pytest.mark.parametrize("order", ["F", "strided"])
    @pytest.mark.parametrize("length", [256, 257, 258, 514])
    @pytest.mark.parametrize("width", [4, 16])
    def test_true_range_column_blocks(self, dtype, order, length, width):
        rng = np.random.default_rng(808)
        close = 1000.0 + np.cumsum(rng.integers(-5, 6, size=(length, width)), axis=0)
        close[257:] += 100.0
        close[513:] -= 100.0
        arrays = [np.array(a, dtype=dtype, order="F") for a in (close + 1, close - 1, close)]
        if order == "strided":
            arrays = [np.repeat(a, 2, axis=0)[::2] for a in arrays]
        # These small integer-valued prices have exact float64 distances for every input dtype.
        high, low, close = [a.astype(np.float64) for a in arrays]
        expected = high - low
        expected[1:] = np.maximum(expected[1:], np.maximum(np.abs(high[1:] - close[:-1]), np.abs(low[1:] - close[:-1])))
        # Price gaps at the block boundaries must still use the preceding row's close.
        np.testing.assert_array_equal(vbt.indicators.nb.true_range_nb(*arrays), expected)

    @pytest.mark.parametrize("dtype", [np.uint64, np.float64])
    @pytest.mark.parametrize("length", [0, 1])
    def test_true_range_short(self, dtype, length):
        prices = np.zeros((length, 2), dtype=dtype)
        np.testing.assert_array_equal(vbt.indicators.nb.true_range_nb(prices, prices, prices), np.zeros(prices.shape))

    def test_OBV(self):
        pd.testing.assert_series_equal(
            vbt.OBV.run(close_ts, volume_ts).obv,
            pd.Series(np.array([4, 7, 9, 10, 8, 5, 1]), index=close_ts.index, name=close_ts.name),
        )

    def test_OBV_indexing_inputs(self):
        close = pd.DataFrame({"A": [10.0, 11.0, 12.0], "B": [20.0, 19.0, 21.0]})
        volume = pd.DataFrame({"A": [1.0, 2.0, 3.0], "B": [4.0, 5.0, 6.0]})
        # Add volume on rises and subtract it on falls: A = 1,3,6; B = 4,-1,5.
        expected_obv = pd.DataFrame({"A": [1.0, 3.0, 6.0], "B": [4.0, -1.0, 5.0]})
        obj = vbt.OBV.run(close, volume, engine="numba")
        for attr, expected in dict(close=close, volume=volume, obv=expected_obv).items():
            # Reordering previously relabeled the inputs without moving their values; scalar access raised.
            pd.testing.assert_frame_equal(getattr(obj.iloc[:, [1, 0]], attr), expected.iloc[:, [1, 0]])
            pd.testing.assert_series_equal(getattr(obj["B"], attr), expected["B"])

    @pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int64, np.uint64])
    def test_OBV_flat_close(self, dtype):
        # First volume, then zero/up/zero/down contributions: 100, 0, 300, 0, -500.
        close = pd.Series([10, 10, 11, 11, 10], dtype=dtype, index=close_ts.index[:5], name="price")
        volume = pd.Series([100, 200, 300, 400, 500], index=close.index, name=close.name)
        expected = pd.Series([100, 100, 400, 400, -100], index=close.index, name=close.name)
        np.testing.assert_array_equal(
            vbt.indicators.nb.obv_custom_nb(close.to_numpy()[:, None], volume.to_numpy()[:, None]),
            expected.to_numpy()[:, None],
        )
        obv = vbt.OBV.run(close, volume, engine="numba")
        pd.testing.assert_series_equal(obv.obv, expected)
        # The incorrect added flat-bar volume previously hid this downstream zero crossing.
        pd.testing.assert_series_equal(
            obv.obv_crossed_below(0.0),
            pd.Series([False, False, False, False, True], index=close.index, name=close.name),
        )

    def test_OBV_flat_close_large_integer(self):
        # Float conversion would make the one-unit rise indistinguishable from equality.
        close = np.array([2**63, 2**63, 2**63 + 1, 2**63 + 1], dtype=np.uint64)[:, None]
        volume = np.array([100, 200, 300, 400])[:, None]
        expected = np.array([100, 100, 400, 400])[:, None]
        np.testing.assert_array_equal(vbt.indicators.nb.obv_custom_nb(close, volume), expected)
        # Integers remain on Numba's precision-preserving path under automatic engine selection.
        np.testing.assert_array_equal(vbt.indicators.dispatch.obv_custom(close, volume, engine="auto"), expected)

    @pytest.mark.parametrize(
        "dtype", [np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint16, np.uint32, np.uint64]
    )
    def test_OBV_integer_volume(self, dtype):
        # A decline must subtract unsigned counts, and a flat bar must contribute zero.
        close = pd.Series([100, 90, 90, 110, 90], name="price")
        volume = pd.Series([10, 20, 25, 30, 40], dtype=dtype, name="price")
        expected_dtype = np.promote_types(np.dtype(dtype), np.dtype(int))
        expected = pd.Series([10, -10, -10, 20, -20], dtype=expected_dtype, name="price")
        close_before, volume_before = close.copy(), volume.copy()
        actual = vbt.indicators.nb.obv_custom_nb(close.to_numpy()[:, None], volume.to_numpy()[:, None])
        np.testing.assert_array_equal(actual[:, 0], expected.to_numpy())
        assert actual.dtype == expected_dtype
        obj = vbt.OBV.run(close, volume, engine="numba")
        pd.testing.assert_series_equal(obj.obv, expected)
        # Wrong signed contributions previously hid the first negative crossing.
        pd.testing.assert_series_equal(
            obj.obv_crossed_below(0.0), pd.Series([False, True, False, False, True], name="price")
        )
        pd.testing.assert_series_equal(close, close_before)
        pd.testing.assert_series_equal(volume, volume_before)

    @pytest.mark.parametrize(
        "dtype,offset",
        [
            (np.int64, 2**53 - 1),
            (np.int64, -(2**63)),
            (np.int64, 2**63 - 4),
            (np.uint64, 2**63),
            (np.uint64, 2**64 - 4),
        ],
    )
    def test_OBV_integer_price_direction(self, dtype, offset):
        # Keep adjacent integer prices distinct before the down/flat comparison.
        close = pd.Series([offset + 2, offset + 1, offset + 1, offset + 3], dtype=dtype, name="price")
        volume = pd.Series([10, 20, 30, 40], name="price")
        expected = pd.Series([10, -10, -10, 30], name="price")
        np.testing.assert_array_equal(
            vbt.indicators.nb.obv_custom_nb(close.to_numpy()[:, None], volume.to_numpy()[:, None])[:, 0], expected
        )
        pd.testing.assert_series_equal(vbt.OBV.run(close, volume, engine="numba").obv, expected)

    @pytest.mark.parametrize(
        "dtype", [np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint16, np.uint32, np.uint64]
    )
    def test_OBV_integer_volume_boundaries(self, dtype):
        # Equal large contributions cancel before adding one; flat volume must still be ignored.
        limit = int(np.iinfo(dtype).max)
        close = np.array([2, 1, 2, 2])[:, None]
        volume = np.array([limit, limit, 1, limit], dtype=dtype)[:, None]
        expected_dtype = np.promote_types(np.dtype(dtype), np.dtype(int))
        actual = vbt.indicators.nb.obv_custom_nb(close, volume)
        assert actual.dtype == expected_dtype
        np.testing.assert_array_equal(actual[:, 0], np.array([limit, 0, 1, 1], dtype=expected_dtype))

    def test_OBV_float32_accumulation(self):
        # Promoting integer contributions must not change native float32 accumulation.
        close = np.array([1, 2, 3], dtype=np.float32)[:, None]
        volume = np.array([2**24, 1, 1], dtype=np.float32)[:, None]
        expected = vbt.generic.nb.nancumsum_nb(volume)
        np.testing.assert_array_equal(vbt.indicators.nb.obv_custom_nb(close, volume), expected)

    def test_OBV_boolean_volume(self):
        # Boolean volumes already represent zero/one counts on the native path.
        close = np.array([2, 1, 3])[:, None]
        volume = np.ones(close.shape, dtype=bool)
        actual = vbt.indicators.nb.obv_custom_nb(close, volume)
        np.testing.assert_array_equal(actual[:, 0], [1, 0, 1])
        assert actual.dtype == np.dtype(np.int64)

    def test_dispatch_negative_int_fallback(self):
        close = np.array([[1.0], [2.0], [3.0], [4.0], [5.0]])
        high = close + 1.0
        low = close - 0.5
        ind_dispatch = vbt.indicators.dispatch

        np.testing.assert_allclose(
            ind_dispatch.ma(close, -1, False, engine="auto"),
            ind_dispatch.ma(close, -1, False, engine="numba"),
            equal_nan=True,
        )
        np.testing.assert_allclose(
            ind_dispatch.mstd(close, 2, False, ddof=-1, engine="auto"),
            ind_dispatch.mstd(close, 2, False, ddof=-1, engine="numba"),
            equal_nan=True,
        )
        pd.testing.assert_frame_equal(
            vbt.MA.run(close, [2, -1], engine="auto").ma,
            vbt.MA.run(close, [2, -1], engine="numba").ma,
        )
        pd.testing.assert_frame_equal(
            vbt.MSTD.run(close, [2, 3], ddof=-1, engine="auto").mstd,
            vbt.MSTD.run(close, [2, 3], ddof=-1, engine="numba").mstd,
        )
        pd.testing.assert_frame_equal(
            vbt.BBANDS.run(close, [2, 3], ddof=-1, engine="auto").upper,
            vbt.BBANDS.run(close, [2, 3], ddof=-1, engine="numba").upper,
        )
        pd.testing.assert_frame_equal(
            vbt.RSI.run(close, [2, -1], engine="auto").rsi,
            vbt.RSI.run(close, [2, -1], engine="numba").rsi,
        )
        pd.testing.assert_frame_equal(
            vbt.STOCH.run(high, low, close, k_window=[2, -1], d_window=[2, -1], engine="auto").percent_d,
            vbt.STOCH.run(high, low, close, k_window=[2, -1], d_window=[2, -1], engine="numba").percent_d,
        )
        pd.testing.assert_frame_equal(
            vbt.MACD.run(
                close,
                fast_window=[2, -1],
                slow_window=[3, -1],
                signal_window=[2, -1],
                engine="auto",
            ).signal,
            vbt.MACD.run(
                close,
                fast_window=[2, -1],
                slow_window=[3, -1],
                signal_window=[2, -1],
                engine="numba",
            ).signal,
        )
        pd.testing.assert_frame_equal(
            vbt.ATR.run(high, low, close, [2, -1], ewm=False, engine="auto").atr,
            vbt.ATR.run(high, low, close, [2, -1], ewm=False, engine="numba").atr,
        )

    @pytest.mark.skipif(
        not vbt._engine.is_rust_available(),
        reason="vectorbt-rust is not installed or version-compatible",
    )
    def test_dispatch_negative_int_rust_raises(self):
        close = np.array([[1.0], [2.0], [3.0], [4.0], [5.0]])
        high = close + 1.0
        low = close - 0.5
        ind_dispatch = vbt.indicators.dispatch

        ma_c = ind_dispatch.ma_cache(close, [2], [False], False, engine="numba")
        mstd_c = ind_dispatch.mstd_cache(close, [2], [False], False, 0, engine="numba")
        bb_ma_c, bb_mstd_c = ind_dispatch.bb_cache(close, [2], [False], [2.0], False, 0, engine="numba")
        rsi_c = ind_dispatch.rsi_cache(close, [2], [False], False, engine="numba")
        stoch_c = ind_dispatch.stoch_cache(high, low, close, [2], [2], [False], False, engine="numba")
        macd_c = ind_dispatch.macd_cache(close, [2], [3], [2], [False], [False], False, engine="numba")
        atr_tr, atr_c = ind_dispatch.atr_cache(high, low, close, [2], [False], False, engine="numba")

        cases = [
            lambda: ind_dispatch.ma(close, -1, False, engine="rust"),
            lambda: ind_dispatch.mstd(close, -1, False, engine="rust"),
            lambda: ind_dispatch.mstd(close, 2, False, ddof=-1, engine="rust"),
            lambda: ind_dispatch.ma_cache(close, [-1], [False], False, engine="rust"),
            lambda: ind_dispatch.ma_apply(close, -1, False, False, ma_c, engine="rust"),
            lambda: ind_dispatch.mstd_cache(close, [-1], [False], False, 0, engine="rust"),
            lambda: ind_dispatch.mstd_cache(close, [2], [False], False, -1, engine="rust"),
            lambda: ind_dispatch.mstd_apply(close, -1, False, False, 0, mstd_c, engine="rust"),
            lambda: ind_dispatch.mstd_apply(close, 2, False, False, -1, mstd_c, engine="rust"),
            lambda: ind_dispatch.bb_cache(close, [-1], [False], [2.0], False, 0, engine="rust"),
            lambda: ind_dispatch.bb_cache(close, [2], [False], [2.0], False, -1, engine="rust"),
            lambda: ind_dispatch.bb_apply(close, -1, False, 2.0, False, 0, bb_ma_c, bb_mstd_c, engine="rust"),
            lambda: ind_dispatch.bb_apply(close, 2, False, 2.0, False, -1, bb_ma_c, bb_mstd_c, engine="rust"),
            lambda: ind_dispatch.rsi_cache(close, [-1], [False], False, engine="rust"),
            lambda: ind_dispatch.rsi_apply(close, -1, False, False, rsi_c, engine="rust"),
            lambda: ind_dispatch.stoch_cache(high, low, close, [-1], [2], [False], False, engine="rust"),
            lambda: ind_dispatch.stoch_cache(high, low, close, [2], [-1], [False], False, engine="rust"),
            lambda: ind_dispatch.stoch_apply(high, low, close, -1, 2, False, False, stoch_c, engine="rust"),
            lambda: ind_dispatch.stoch_apply(high, low, close, 2, -1, False, False, stoch_c, engine="rust"),
            lambda: ind_dispatch.macd_cache(close, [-1], [3], [2], [False], [False], False, engine="rust"),
            lambda: ind_dispatch.macd_cache(close, [2], [-1], [2], [False], [False], False, engine="rust"),
            lambda: ind_dispatch.macd_cache(close, [2], [3], [-1], [False], [False], False, engine="rust"),
            lambda: ind_dispatch.macd_apply(close, -1, 3, 2, False, False, False, macd_c, engine="rust"),
            lambda: ind_dispatch.macd_apply(close, 2, -1, 2, False, False, False, macd_c, engine="rust"),
            lambda: ind_dispatch.macd_apply(close, 2, 3, -1, False, False, False, macd_c, engine="rust"),
            lambda: ind_dispatch.atr_cache(high, low, close, [-1], [False], False, engine="rust"),
            lambda: ind_dispatch.atr_apply(high, low, close, -1, False, False, atr_tr, atr_c, engine="rust"),
        ]
        for call in cases:
            with pytest.raises(ValueError, match="non-negative"):
                call()
