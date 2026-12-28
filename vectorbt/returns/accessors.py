# Copyright (c) 2017-2026 Oleg Polakow. All rights reserved.
# This code is licensed under Apache 2.0 with Commons Clause license (see LICENSE.md for details)

"""Custom pandas accessors for returns data.

Methods can be accessed as follows:

* `ReturnsSRAccessor` -> `pd.Series.vbt.returns.*`
* `ReturnsDFAccessor` -> `pd.DataFrame.vbt.returns.*`

!!! note
    The underlying Series/DataFrame must already be a return series.
    To convert price to returns, use `ReturnsAccessor.from_value`.

    Grouping is only supported by the methods that accept the `group_by` argument.

    Accessors do not utilize caching.

There are three options to compute returns and get the accessor:

```pycon
>>> import numpy as np
>>> import pandas as pd
>>> import vectorbt as vbt

>>> price = pd.Series([1.1, 1.2, 1.3, 1.2, 1.1])

>>> # 1. pd.Series.pct_change
>>> rets = price.pct_change()
>>> ret_acc = rets.vbt.returns(freq='d')

>>> # 2. vectorbt.generic.accessors.GenericAccessor.to_returns
>>> rets = price.vbt.to_returns()
>>> ret_acc = rets.vbt.returns(freq='d')

>>> # 3. vectorbt.returns.accessors.ReturnsAccessor.from_value
>>> ret_acc = pd.Series.vbt.returns.from_value(price, freq='d')

>>> # vectorbt.returns.accessors.ReturnsAccessor.total
>>> ret_acc.total()
0.0
```

The accessors extend `vectorbt.generic.accessors`.

```pycon
>>> # inherited from GenericAccessor
>>> ret_acc.max()
0.09090909090909083
```

!!! tip "VectorBT PRO"

    See the [rolling metrics examples](https://vectorbt.pro/features/performance/compute-backends/#hyperfast-rolling-metrics)
    for optimized calculations of rolling Sharpe ratios and other return statistics.

## Defaults

`vectorbt.returns.accessors.ReturnsAccessor` accepts `defaults` dictionary where you can pass
defaults for arguments used throughout the accessor, such as

* `start_value`: The starting value.
* `window`: Window length.
* `minp`: Minimum number of observations in a window required to have a value.
* `ddof`: Delta Degrees of Freedom.
* `risk_free`: Constant risk-free return per observation, rather than an annualized rate.
* `levy_alpha`: Scaling relation (Levy stability exponent).
* `required_return`: Minimum acceptance return of the investor as an annual rate, rather than per observation.
* `cutoff`: Decimal representing the percentage cutoff for the bottom percentile of returns.

## Stats

!!! hint
    See `vectorbt.generic.stats_builder.StatsBuilderMixin.stats` and `ReturnsAccessor.metrics`.

```pycon
>>> ret_acc.stats()
UserWarning: Metric 'benchmark_return' requires benchmark_rets to be set
UserWarning: Metric 'alpha' requires benchmark_rets to be set
UserWarning: Metric 'beta' requires benchmark_rets to be set

Start                                      0
End                                        4
Duration                     5 days 00:00:00
Total Return [%]                           0
Annualized Return [%]                      0
Annualized Volatility [%]            184.643
Sharpe Ratio                        0.691185
Calmar Ratio                               0
Max Drawdown [%]                     15.3846
Omega Ratio                          1.08727
Sortino Ratio                        1.17805
Skew                              0.00151002
Kurtosis                            -5.94737
Tail Ratio                           1.08985
Common Sense Ratio                   1.08985
Value at Risk                     -0.0823718
dtype: object
```

The missing `benchmark_rets` can be either passed to the contrustor of the accessor
or as a setting to `ReturnsAccessor.stats`:

```pycon
>>> benchmark = pd.Series([1.05, 1.1, 1.15, 1.1, 1.05])
>>> benchmark_rets = benchmark.vbt.to_returns()

>>> ret_acc.stats(settings=dict(benchmark_rets=benchmark_rets))
Start                                      0
End                                        4
Duration                     5 days 00:00:00
Total Return [%]                           0
Benchmark Return [%]                       0
Annualized Return [%]                      0
Annualized Volatility [%]            184.643
Sharpe Ratio                        0.691185
Calmar Ratio                               0
Max Drawdown [%]                     15.3846
Omega Ratio                          1.08727
Sortino Ratio                        1.17805
Skew                              0.00151002
Kurtosis                            -5.94737
Tail Ratio                           1.08985
Common Sense Ratio                   1.08985
Value at Risk                     -0.0823718
Alpha                                0.78789
Beta                                 1.83864
dtype: object
```

!!! note
    `ReturnsAccessor.stats` does not support grouping.

## Plots

!!! hint
    See `vectorbt.generic.plots_builder.PlotsBuilderMixin.plots` and `ReturnsAccessor.subplots`.

This class inherits subplots from `vectorbt.generic.accessors.GenericAccessor`.
"""

import re
import warnings

import numpy as np
import pandas as pd
from scipy.stats import skew, kurtosis

from vectorbt import _typing as tp
from vectorbt._engine import array_compatible_with_rust, prepare_array_for_rust, resolve_engine
from vectorbt.base.array_wrapper import ArrayWrapper, Wrapping
from vectorbt.base.reshape_fns import to_1d_array, to_2d_array, broadcast, broadcast_to
from vectorbt.generic.accessors import GenericAccessor, GenericSRAccessor, GenericDFAccessor
from vectorbt.generic.drawdowns import Drawdowns
from vectorbt.returns import dispatch, metrics, nb
from vectorbt.root_accessors import register_dataframe_vbt_accessor, register_series_vbt_accessor
from vectorbt.utils import checks
from vectorbt.utils.config import merge_dicts, Config
from vectorbt.utils.datetime_ import freq_to_timedelta, DatetimeIndexes
from vectorbt.utils.figure import make_figure, get_domain

__pdoc__ = {}

ReturnsAccessorT = tp.TypeVar("ReturnsAccessorT", bound="ReturnsAccessor")


def _is_subday_freq(freq: tp.FrequencyLike) -> bool:
    """Return whether `freq` was explicitly specified in sub-day units."""
    if isinstance(freq, pd.offsets.BaseOffset):
        return isinstance(freq, pd.offsets.Tick) and not isinstance(freq, pd.offsets.Day)
    if isinstance(freq, np.timedelta64):
        return np.datetime_data(freq)[0] not in ("D", "W", "M", "Y")
    if isinstance(freq, str):
        tokens = re.findall(r"[a-z]+", freq.strip().lower())
        if not tokens:
            return ":" in freq
        return any(tok not in {"d", "day", "days", "w", "wk", "wks", "week", "weeks"} for tok in tokens)
    return False


def _broadcast_benchmark_rets(benchmark_rets: tp.ArrayLike, obj: tp.SeriesFrame) -> tp.SeriesFrame:
    """Treat a 1D benchmark with one value per row like a pandas Series."""
    if checks.is_frame(obj) and not checks.is_pandas(benchmark_rets):
        benchmark_rets = np.asarray(benchmark_rets)
        if benchmark_rets.shape == (len(obj),):
            benchmark_rets = benchmark_rets[:, None]
    return broadcast_to(benchmark_rets, obj)


class ReturnsAccessor(GenericAccessor):
    """Accessor on top of return series. For both, Series and DataFrames.

    Accessible through `pd.Series.vbt.returns` and `pd.DataFrame.vbt.returns`.

    Args:
        obj (pd.Series or pd.DataFrame): Pandas object representing returns.
        benchmark_rets (array_like): Benchmark returns. A 1D array with one value per row is
            shared across columns, even for a square DataFrame. Use shape `(1, n_columns)`
            for a constant return per column.
        year_freq (any): Year frequency for annualization purposes.
        defaults (dict): Defaults that override `returns.defaults` in `vectorbt._settings.settings`.
        **kwargs: Keyword arguments that are passed down to `vectorbt.generic.accessors.GenericAccessor`."""

    def __init__(
        self,
        obj: tp.SeriesFrame,
        benchmark_rets: tp.Optional[tp.ArrayLike] = None,
        year_freq: tp.Optional[tp.FrequencyLike] = None,
        defaults: tp.KwargsLike = None,
        **kwargs,
    ) -> None:
        GenericAccessor.__init__(
            self,
            obj,
            benchmark_rets=benchmark_rets,
            year_freq=year_freq,
            defaults=defaults,
            **kwargs,
        )

        if benchmark_rets is not None:
            benchmark_rets = _broadcast_benchmark_rets(benchmark_rets, obj)
        self._benchmark_rets = benchmark_rets
        self._year_freq = year_freq
        self._defaults = defaults

    @property
    def sr_accessor_cls(self) -> tp.Type["ReturnsSRAccessor"]:
        """Accessor class for `pd.Series`."""
        return ReturnsSRAccessor

    @property
    def df_accessor_cls(self) -> tp.Type["ReturnsDFAccessor"]:
        """Accessor class for `pd.DataFrame`."""
        return ReturnsDFAccessor

    def indexing_func(self: ReturnsAccessorT, pd_indexing_func: tp.PandasIndexingFunc, **kwargs) -> ReturnsAccessorT:
        """Perform indexing on `ReturnsAccessor`."""
        new_wrapper, idx_idxs, _, col_idxs = self.wrapper.indexing_func_meta(pd_indexing_func, **kwargs)
        new_obj = new_wrapper.wrap(self.to_2d_array()[idx_idxs, :][:, col_idxs], group_by=False)
        if self.benchmark_rets is not None:
            new_benchmark_rets = new_wrapper.wrap(
                to_2d_array(self.benchmark_rets)[idx_idxs, :][:, col_idxs],
                group_by=False,
            )
        else:
            new_benchmark_rets = None
        if checks.is_series(new_obj):
            return self.replace(
                cls_=self.sr_accessor_cls,
                obj=new_obj,
                benchmark_rets=new_benchmark_rets,
                wrapper=new_wrapper,
            )
        return self.replace(
            cls_=self.df_accessor_cls,
            obj=new_obj,
            benchmark_rets=new_benchmark_rets,
            wrapper=new_wrapper,
        )

    @classmethod
    def from_value(
        cls: tp.Type[ReturnsAccessorT],
        value: tp.SeriesFrame,
        init_value: tp.MaybeSeries = np.nan,
        broadcast_kwargs: tp.KwargsLike = None,
        engine: tp.Optional[str] = None,
        wrap_kwargs: tp.KwargsLike = None,
        **kwargs,
    ) -> ReturnsAccessorT:
        """Returns a new `ReturnsAccessor` instance with returns calculated from `value`."""
        if broadcast_kwargs is None:
            broadcast_kwargs = {}
        if wrap_kwargs is None:
            wrap_kwargs = {}
        if not checks.is_any_array(value):
            value = np.asarray(value)
        value_2d = to_2d_array(value)
        init_value = broadcast(init_value, to_shape=value_2d.shape[1], **broadcast_kwargs)

        returns = dispatch.returns(value_2d, init_value, engine=engine)
        returns = ArrayWrapper.from_obj(value).wrap(returns, **wrap_kwargs)
        return cls(returns, engine=engine, **kwargs)

    @property
    def benchmark_rets(self) -> tp.Optional[tp.SeriesFrame]:
        """Benchmark returns."""
        return self._benchmark_rets

    def _get_raw_year_freq(self) -> tp.Optional[tp.FrequencyLike]:
        if self._year_freq is not None:
            return self._year_freq
        from vectorbt._settings import settings

        return settings["returns"]["year_freq"]

    @property
    def year_freq(self) -> tp.Optional[pd.Timedelta]:
        """Year frequency for annualization purposes."""
        year_freq = self._get_raw_year_freq()
        if year_freq is None:
            return None
        return freq_to_timedelta(year_freq)

    def _require_year_freq(self) -> pd.Timedelta:
        year_freq = self.year_freq
        if year_freq is None:
            raise ValueError(
                "Year frequency is None. " "Pass `year_freq` or define it globally under `settings.returns`."
            )
        return year_freq

    @property
    def ann_factor(self) -> float:
        """Get annualization factor."""
        if self.wrapper.freq is None:
            raise ValueError(
                "Index frequency is None. " "Pass it as `freq` or define it globally under `settings.array_wrapper`."
            )
        return self._require_year_freq() / self.wrapper.freq

    @property
    def defaults(self) -> tp.Kwargs:
        """Defaults for `ReturnsAccessor`.

        Merges `returns.defaults` from `vectorbt._settings.settings` with `defaults`
        from `ReturnsAccessor.__init__`."""
        from vectorbt._settings import settings

        returns_defaults_cfg = settings["returns"]["defaults"]

        return merge_dicts(returns_defaults_cfg, self._defaults)

    def _annual_to_period_rate(self, rate: float) -> float:
        """Convert an annual rate to a rate per period, as `vectorbt.returns.nb.omega_ratio_1d_nb` does."""
        ann_factor = self.ann_factor
        if ann_factor == 1:
            return rate
        return (1 + rate) ** (1.0 / ann_factor) - 1

    def resample_total_return(
        self,
        freq: tp.PandasFrequencyLike,
        engine: tp.Optional[str] = None,
        wrap_kwargs: tp.KwargsLike = None,
        **kwargs,
    ) -> tp.SeriesFrame:
        """Resample returns and calculate total return through engine-neutral dispatch."""
        engine = engine if engine is not None else self.engine
        returns_2d = self.to_2d_array()
        eng = resolve_engine(engine, supports_rust=array_compatible_with_rust(returns_2d))
        if eng == "numba":
            return self.resample_apply(
                freq,
                nb.total_return_apply_nb,
                engine="numba",
                wrap_kwargs=wrap_kwargs,
                **kwargs,
            )
        from vectorbt_rust.returns import cum_returns_final_rs

        resampled_index, group_idxs, positions, returns_2d = self._resample_meta(freq, **kwargs)
        resampled_arr = np.full((len(resampled_index), returns_2d.shape[1]), np.nan, dtype=np.float64)
        if len(group_idxs) > 0 and returns_2d.shape[1] > 0:
            returns_rs = prepare_array_for_rust(returns_2d, dtype=np.float64)
            for idxs_arr, pos in zip(group_idxs, positions):
                resampled_arr[pos] = cum_returns_final_rs(returns_rs[idxs_arr], 0.0)
        return self.wrapper.wrap(
            resampled_arr,
            **merge_dicts(dict(index=resampled_index, group_by=False), wrap_kwargs),
        )

    def daily(self, engine: tp.Optional[str] = None, **kwargs) -> tp.SeriesFrame:
        """Daily returns."""
        checks.assert_instance_of(self.wrapper.index, DatetimeIndexes)

        if self.wrapper.freq == pd.Timedelta("1D"):
            return self.obj
        return self.resample_total_return("1D", engine=engine, **kwargs)

    def annual(self, engine: tp.Optional[str] = None, **kwargs) -> tp.SeriesFrame:
        """Annual returns."""
        checks.assert_instance_of(self.wrapper.index, DatetimeIndexes)

        year_freq = self._require_year_freq()
        if self.wrapper.freq == year_freq:
            return self.obj
        resample_freq: tp.PandasFrequencyLike = year_freq
        raw_year_freq = self._get_raw_year_freq()
        if year_freq.days > 0 and year_freq == pd.Timedelta(days=year_freq.days):
            if raw_year_freq is not None and _is_subday_freq(raw_year_freq):
                resample_freq = (
                    raw_year_freq if isinstance(raw_year_freq, (str, pd.offsets.BaseOffset)) else year_freq
                )
            else:
                resample_freq = f"{year_freq.days}D"
        return self.resample_total_return(resample_freq, engine=engine, **kwargs)

    def cumulative(
        self,
        start_value: tp.Optional[float] = None,
        engine: tp.Optional[str] = None,
        wrap_kwargs: tp.KwargsLike = None,
    ) -> tp.SeriesFrame:
        """See `vectorbt.returns.dispatch.cum_returns`."""
        engine = engine if engine is not None else self.engine
        if start_value is None:
            start_value = self.defaults["start_value"]
        cumulative = dispatch.cum_returns(self.to_2d_array(), start_value, engine=engine)
        wrap_kwargs = merge_dicts({}, wrap_kwargs)
        return self.wrapper.wrap(cumulative, group_by=False, **wrap_kwargs)

    def total(self, engine: tp.Optional[str] = None, wrap_kwargs: tp.KwargsLike = None) -> tp.MaybeSeries:
        """See `vectorbt.returns.dispatch.cum_returns_final`."""
        engine = engine if engine is not None else self.engine
        result = dispatch.cum_returns_final(self.to_2d_array(), 0.0, engine=engine)
        wrap_kwargs = merge_dicts(dict(name_or_index="total_return"), wrap_kwargs)
        return self.wrapper.wrap_reduced(result, group_by=False, **wrap_kwargs)

    def rolling_total(
        self,
        window: tp.Optional[int] = None,
        minp: tp.Optional[int] = None,
        engine: tp.Optional[str] = None,
        wrap_kwargs: tp.KwargsLike = None,
    ) -> tp.SeriesFrame:
        """Rolling version of `ReturnsAccessor.total`."""
        engine = engine if engine is not None else self.engine
        if window is None:
            window = self.defaults["window"]
        if minp is None:
            minp = self.defaults["minp"]
        result = dispatch.rolling_cum_returns_final(self.to_2d_array(), window, minp, 0.0, engine=engine)
        wrap_kwargs = merge_dicts({}, wrap_kwargs)
        return self.wrapper.wrap(result, group_by=False, **wrap_kwargs)

    def annualized(self, engine: tp.Optional[str] = None, wrap_kwargs: tp.KwargsLike = None) -> tp.MaybeSeries:
        """See `vectorbt.returns.dispatch.annualized_return`."""
        engine = engine if engine is not None else self.engine
        result = dispatch.annualized_return(self.to_2d_array(), self.ann_factor, engine=engine)
        wrap_kwargs = merge_dicts(dict(name_or_index="annualized_return"), wrap_kwargs)
        return self.wrapper.wrap_reduced(result, group_by=False, **wrap_kwargs)

    def rolling_annualized(
        self,
        window: tp.Optional[int] = None,
        minp: tp.Optional[int] = None,
        engine: tp.Optional[str] = None,
        wrap_kwargs: tp.KwargsLike = None,
    ) -> tp.SeriesFrame:
        """Rolling version of `ReturnsAccessor.annualized`."""
        engine = engine if engine is not None else self.engine
        if window is None:
            window = self.defaults["window"]
        if minp is None:
            minp = self.defaults["minp"]
        result = dispatch.rolling_annualized_return(self.to_2d_array(), window, minp, self.ann_factor, engine=engine)
        wrap_kwargs = merge_dicts({}, wrap_kwargs)
        return self.wrapper.wrap(result, group_by=False, **wrap_kwargs)

    def annualized_volatility(
        self,
        levy_alpha: tp.Optional[float] = None,
        ddof: tp.Optional[int] = None,
        engine: tp.Optional[str] = None,
        wrap_kwargs: tp.KwargsLike = None,
    ) -> tp.MaybeSeries:
        """See `vectorbt.returns.dispatch.annualized_volatility`."""
        engine = engine if engine is not None else self.engine
        if levy_alpha is None:
            levy_alpha = self.defaults["levy_alpha"]
        if ddof is None:
            ddof = self.defaults["ddof"]
        result = dispatch.annualized_volatility(
            self.to_2d_array(),
            self.ann_factor,
            levy_alpha,
            ddof,
            engine=engine,
        )
        wrap_kwargs = merge_dicts(dict(name_or_index="annualized_volatility"), wrap_kwargs)
        return self.wrapper.wrap_reduced(result, group_by=False, **wrap_kwargs)

    def rolling_annualized_volatility(
        self,
        window: tp.Optional[int] = None,
        minp: tp.Optional[int] = None,
        levy_alpha: tp.Optional[float] = None,
        ddof: tp.Optional[int] = None,
        engine: tp.Optional[str] = None,
        wrap_kwargs: tp.KwargsLike = None,
    ) -> tp.SeriesFrame:
        """Rolling version of `ReturnsAccessor.annualized_volatility`."""
        engine = engine if engine is not None else self.engine
        if window is None:
            window = self.defaults["window"]
        if minp is None:
            minp = self.defaults["minp"]
        if levy_alpha is None:
            levy_alpha = self.defaults["levy_alpha"]
        if ddof is None:
            ddof = self.defaults["ddof"]
        result = dispatch.rolling_annualized_volatility(
            self.to_2d_array(),
            window,
            minp,
            self.ann_factor,
            levy_alpha,
            ddof,
            engine=engine,
        )
        wrap_kwargs = merge_dicts({}, wrap_kwargs)
        return self.wrapper.wrap(result, group_by=False, **wrap_kwargs)

    def calmar_ratio(self, engine: tp.Optional[str] = None, wrap_kwargs: tp.KwargsLike = None) -> tp.MaybeSeries:
        """See `vectorbt.returns.dispatch.calmar_ratio`."""
        engine = engine if engine is not None else self.engine
        result = dispatch.calmar_ratio(self.to_2d_array(), self.ann_factor, engine=engine)
        wrap_kwargs = merge_dicts(dict(name_or_index="calmar_ratio"), wrap_kwargs)
        return self.wrapper.wrap_reduced(result, group_by=False, **wrap_kwargs)

    def rolling_calmar_ratio(
        self,
        window: tp.Optional[int] = None,
        minp: tp.Optional[int] = None,
        engine: tp.Optional[str] = None,
        wrap_kwargs: tp.KwargsLike = None,
    ) -> tp.SeriesFrame:
        """Rolling version of `ReturnsAccessor.calmar_ratio`."""
        engine = engine if engine is not None else self.engine
        if window is None:
            window = self.defaults["window"]
        if minp is None:
            minp = self.defaults["minp"]
        result = dispatch.rolling_calmar_ratio(self.to_2d_array(), window, minp, self.ann_factor, engine=engine)
        wrap_kwargs = merge_dicts({}, wrap_kwargs)
        return self.wrapper.wrap(result, group_by=False, **wrap_kwargs)

    def ulcer_index(self, engine: tp.Optional[str] = None, wrap_kwargs: tp.KwargsLike = None) -> tp.MaybeSeries:
        """Root mean square of drawdowns, expressed as a fraction.

        Uses the same drawdown convention as `ReturnsAccessor.drawdown`.
        NaN returns count as zero-return observations. Empty input returns NaN.

        Uses Numba with `engine='auto'`; `engine='rust'` is not supported.

        See `vectorbt.returns.dispatch.ulcer_index`."""
        engine = engine if engine is not None else self.engine
        result = dispatch.ulcer_index(self.to_2d_array(), engine=engine)
        wrap_kwargs = merge_dicts(dict(name_or_index="ulcer_index"), wrap_kwargs)
        return self.wrapper.wrap_reduced(result, group_by=False, **wrap_kwargs)

    def rolling_ulcer_index(
        self,
        window: tp.Optional[int] = None,
        minp: tp.Optional[int] = None,
        engine: tp.Optional[str] = None,
        wrap_kwargs: tp.KwargsLike = None,
    ) -> tp.SeriesFrame:
        """Rolling version of `ReturnsAccessor.ulcer_index`.

        Recalculate drawdowns within each window. `minp` counts non-NaN returns;
        NaN returns within an eligible window count as zero-return observations."""
        engine = engine if engine is not None else self.engine
        if window is None:
            window = self.defaults["window"]
        if minp is None:
            minp = self.defaults["minp"]
        result = dispatch.rolling_ulcer_index(self.to_2d_array(), window, minp, engine=engine)
        wrap_kwargs = merge_dicts({}, wrap_kwargs)
        return self.wrapper.wrap(result, group_by=False, **wrap_kwargs)

    def martin_ratio(
        self,
        risk_free: tp.Optional[float] = None,
        engine: tp.Optional[str] = None,
        wrap_kwargs: tp.KwargsLike = None,
    ) -> tp.MaybeSeries:
        """Martin ratio (ulcer performance index).

        Subtract the annualized risk-free return from the annualized strategy return,
        then divide by `ReturnsAccessor.ulcer_index`. Return NaN when the ulcer index
        is zero or NaN.

        `risk_free` is a constant per-observation rate, compounded over `ann_factor`
        periods to annualize it. Defaults to the `risk_free` value in `ReturnsAccessor.defaults`.

        Uses Numba with `engine='auto'`; `engine='rust'` is not supported.

        See `vectorbt.returns.dispatch.martin_ratio`."""
        engine = engine if engine is not None else self.engine
        if risk_free is None:
            risk_free = self.defaults["risk_free"]
        result = dispatch.martin_ratio(self.to_2d_array(), self.ann_factor, risk_free, engine=engine)
        wrap_kwargs = merge_dicts(dict(name_or_index="martin_ratio"), wrap_kwargs)
        return self.wrapper.wrap_reduced(result, group_by=False, **wrap_kwargs)

    def rolling_martin_ratio(
        self,
        window: tp.Optional[int] = None,
        minp: tp.Optional[int] = None,
        risk_free: tp.Optional[float] = None,
        engine: tp.Optional[str] = None,
        wrap_kwargs: tp.KwargsLike = None,
    ) -> tp.SeriesFrame:
        """Rolling version of `ReturnsAccessor.martin_ratio`.

        Recalculate the annualized return and ulcer index within each window.
        `minp` counts non-NaN returns; NaN returns within an eligible window count
        as zero-return observations."""
        engine = engine if engine is not None else self.engine
        if window is None:
            window = self.defaults["window"]
        if minp is None:
            minp = self.defaults["minp"]
        if risk_free is None:
            risk_free = self.defaults["risk_free"]
        result = dispatch.rolling_martin_ratio(
            self.to_2d_array(), window, minp, self.ann_factor, risk_free, engine=engine
        )
        wrap_kwargs = merge_dicts({}, wrap_kwargs)
        return self.wrapper.wrap(result, group_by=False, **wrap_kwargs)

    def pain_index(self, engine: tp.Optional[str] = None, wrap_kwargs: tp.KwargsLike = None) -> tp.MaybeSeries:
        """Mean depth of drawdowns over all observations, expressed as a positive fraction.

        Where `ReturnsAccessor.ulcer_index` squares the drawdowns, the pain index averages
        their absolute values. Uses the same drawdown convention as `ReturnsAccessor.drawdown`.
        NaN returns count as zero-return observations. Empty input returns NaN.

        Uses Numba with `engine='auto'`; `engine='rust'` is not supported.

        See `vectorbt.returns.dispatch.pain_index`."""
        engine = engine if engine is not None else self.engine
        result = dispatch.pain_index(self.to_2d_array(), engine=engine)
        wrap_kwargs = merge_dicts(dict(name_or_index="pain_index"), wrap_kwargs)
        return self.wrapper.wrap_reduced(result, group_by=False, **wrap_kwargs)

    def rolling_pain_index(
        self,
        window: tp.Optional[int] = None,
        minp: tp.Optional[int] = None,
        engine: tp.Optional[str] = None,
        wrap_kwargs: tp.KwargsLike = None,
    ) -> tp.SeriesFrame:
        """Rolling version of `ReturnsAccessor.pain_index`.

        Recalculate drawdowns within each window. `minp` counts non-NaN returns;
        NaN returns within an eligible window count as zero-return observations."""
        engine = engine if engine is not None else self.engine
        if window is None:
            window = self.defaults["window"]
        if minp is None:
            minp = self.defaults["minp"]
        result = dispatch.rolling_pain_index(self.to_2d_array(), window, minp, engine=engine)
        wrap_kwargs = merge_dicts({}, wrap_kwargs)
        return self.wrapper.wrap(result, group_by=False, **wrap_kwargs)

    def pain_ratio(
        self,
        risk_free: tp.Optional[float] = None,
        engine: tp.Optional[str] = None,
        wrap_kwargs: tp.KwargsLike = None,
    ) -> tp.MaybeSeries:
        """Pain ratio.

        Subtract the annualized risk-free return from the annualized strategy return,
        then divide by `ReturnsAccessor.pain_index`. Return NaN when the pain index
        is zero or NaN.

        `risk_free` is a constant per-observation rate, compounded over `ann_factor`
        periods to annualize it, as in `ReturnsAccessor.martin_ratio`. Defaults to the
        `risk_free` value in `ReturnsAccessor.defaults`.

        Uses Numba with `engine='auto'`; `engine='rust'` is not supported.

        See `vectorbt.returns.dispatch.pain_ratio`."""
        engine = engine if engine is not None else self.engine
        if risk_free is None:
            risk_free = self.defaults["risk_free"]
        result = dispatch.pain_ratio(self.to_2d_array(), self.ann_factor, risk_free, engine=engine)
        wrap_kwargs = merge_dicts(dict(name_or_index="pain_ratio"), wrap_kwargs)
        return self.wrapper.wrap_reduced(result, group_by=False, **wrap_kwargs)

    def rolling_pain_ratio(
        self,
        window: tp.Optional[int] = None,
        minp: tp.Optional[int] = None,
        risk_free: tp.Optional[float] = None,
        engine: tp.Optional[str] = None,
        wrap_kwargs: tp.KwargsLike = None,
    ) -> tp.SeriesFrame:
        """Rolling version of `ReturnsAccessor.pain_ratio`.

        Recalculate the annualized return and pain index within each window.
        `minp` counts non-NaN returns; NaN returns within an eligible window count
        as zero-return observations."""
        engine = engine if engine is not None else self.engine
        if window is None:
            window = self.defaults["window"]
        if minp is None:
            minp = self.defaults["minp"]
        if risk_free is None:
            risk_free = self.defaults["risk_free"]
        result = dispatch.rolling_pain_ratio(
            self.to_2d_array(), window, minp, self.ann_factor, risk_free, engine=engine
        )
        wrap_kwargs = merge_dicts({}, wrap_kwargs)
        return self.wrapper.wrap(result, group_by=False, **wrap_kwargs)

    def omega_ratio(
        self,
        risk_free: tp.Optional[float] = None,
        required_return: tp.Optional[float] = None,
        engine: tp.Optional[str] = None,
        wrap_kwargs: tp.KwargsLike = None,
    ) -> tp.MaybeSeries:
        """See `vectorbt.returns.dispatch.omega_ratio`.

        `required_return` is an annual rate, converted to a rate per period using `ann_factor`."""
        engine = engine if engine is not None else self.engine
        if risk_free is None:
            risk_free = self.defaults["risk_free"]
        if required_return is None:
            required_return = self.defaults["required_return"]
        result = dispatch.omega_ratio(
            self.to_2d_array(),
            self.ann_factor,
            risk_free,
            required_return,
            engine=engine,
        )
        wrap_kwargs = merge_dicts(dict(name_or_index="omega_ratio"), wrap_kwargs)
        return self.wrapper.wrap_reduced(result, group_by=False, **wrap_kwargs)

    def rolling_omega_ratio(
        self,
        window: tp.Optional[int] = None,
        minp: tp.Optional[int] = None,
        risk_free: tp.Optional[float] = None,
        required_return: tp.Optional[float] = None,
        engine: tp.Optional[str] = None,
        wrap_kwargs: tp.KwargsLike = None,
    ) -> tp.SeriesFrame:
        """Rolling version of `ReturnsAccessor.omega_ratio`."""
        engine = engine if engine is not None else self.engine
        if window is None:
            window = self.defaults["window"]
        if minp is None:
            minp = self.defaults["minp"]
        if risk_free is None:
            risk_free = self.defaults["risk_free"]
        if required_return is None:
            required_return = self.defaults["required_return"]
        result = dispatch.rolling_omega_ratio(
            self.to_2d_array(),
            window,
            minp,
            self.ann_factor,
            risk_free,
            required_return,
            engine=engine,
        )
        wrap_kwargs = merge_dicts({}, wrap_kwargs)
        return self.wrapper.wrap(result, group_by=False, **wrap_kwargs)

    def sharpe_ratio(
        self,
        risk_free: tp.Optional[float] = None,
        ddof: tp.Optional[int] = None,
        engine: tp.Optional[str] = None,
        wrap_kwargs: tp.KwargsLike = None,
    ) -> tp.MaybeSeries:
        """See `vectorbt.returns.dispatch.sharpe_ratio`."""
        engine = engine if engine is not None else self.engine
        if risk_free is None:
            risk_free = self.defaults["risk_free"]
        if ddof is None:
            ddof = self.defaults["ddof"]
        result = dispatch.sharpe_ratio(self.to_2d_array(), self.ann_factor, risk_free, ddof, engine=engine)
        wrap_kwargs = merge_dicts(dict(name_or_index="sharpe_ratio"), wrap_kwargs)
        return self.wrapper.wrap_reduced(result, group_by=False, **wrap_kwargs)

    def rolling_sharpe_ratio(
        self,
        window: tp.Optional[int] = None,
        minp: tp.Optional[int] = None,
        risk_free: tp.Optional[float] = None,
        ddof: tp.Optional[int] = None,
        engine: tp.Optional[str] = None,
        wrap_kwargs: tp.KwargsLike = None,
    ) -> tp.SeriesFrame:
        """Rolling version of `ReturnsAccessor.sharpe_ratio`."""
        engine = engine if engine is not None else self.engine
        if window is None:
            window = self.defaults["window"]
        if minp is None:
            minp = self.defaults["minp"]
        if risk_free is None:
            risk_free = self.defaults["risk_free"]
        if ddof is None:
            ddof = self.defaults["ddof"]
        result = dispatch.rolling_sharpe_ratio(
            self.to_2d_array(), window, minp, self.ann_factor, risk_free, ddof, engine=engine
        )
        wrap_kwargs = merge_dicts({}, wrap_kwargs)
        return self.wrapper.wrap(result, group_by=False, **wrap_kwargs)

    def deflated_sharpe_ratio(
        self,
        risk_free: tp.Optional[float] = None,
        ddof: tp.Optional[int] = None,
        var_sharpe: tp.Optional[float] = None,
        nb_trials: tp.Optional[int] = None,
        bias: bool = True,
        wrap_kwargs: tp.KwargsLike = None,
    ) -> tp.MaybeSeries:
        """Deflated Sharpe Ratio (DSR).

        Expresses the chance that the advertised strategy has a positive Sharpe ratio.

        If `var_sharpe` is None, is calculated based on all columns. Columns whose Sharpe ratio is
        NaN or infinite, such as a variant that never trades, are left out of this variance.
        If `nb_trials` is None, is set to the number of columns, including those."""
        if risk_free is None:
            risk_free = self.defaults["risk_free"]
        if ddof is None:
            ddof = self.defaults["ddof"]
        sharpe_ratio = to_1d_array(self.sharpe_ratio(risk_free=risk_free))
        if nb_trials is None:
            nb_trials = self.wrapper.shape_2d[1]
        if var_sharpe is None:
            # An undefined Sharpe ratio would make the variance, and so every DSR, NaN.
            # One trial needs no variance, and a single column has none to estimate
            finite_sharpe = sharpe_ratio[np.isfinite(sharpe_ratio)]
            var_sharpe = np.var(finite_sharpe, ddof=ddof) if finite_sharpe.shape[0] > 1 else np.nan
        returns = to_2d_array(self.obj)
        result = metrics.deflated_sharpe_ratio(
            est_sharpe=sharpe_ratio / np.sqrt(self.ann_factor),
            var_sharpe=var_sharpe / self.ann_factor,
            nb_trials=nb_trials,
            backtest_horizon=np.sum(~np.isnan(returns), axis=0),
            skew=skew(returns, axis=0, bias=bias, nan_policy="omit"),
            kurtosis=kurtosis(returns, axis=0, bias=bias, fisher=False, nan_policy="omit"),
        )
        wrap_kwargs = merge_dicts(dict(name_or_index="deflated_sharpe_ratio"), wrap_kwargs)
        return self.wrapper.wrap_reduced(result, group_by=False, **wrap_kwargs)

    def downside_risk(
        self,
        required_return: tp.Optional[float] = None,
        engine: tp.Optional[str] = None,
        wrap_kwargs: tp.KwargsLike = None,
    ) -> tp.MaybeSeries:
        """See `vectorbt.returns.dispatch.downside_risk`.

        `required_return` is an annual rate, converted to a rate per period using `ann_factor`,
        as in `ReturnsAccessor.omega_ratio`."""
        engine = engine if engine is not None else self.engine
        if required_return is None:
            required_return = self.defaults["required_return"]
        required_return = self._annual_to_period_rate(required_return)
        result = dispatch.downside_risk(self.to_2d_array(), self.ann_factor, required_return, engine=engine)
        wrap_kwargs = merge_dicts(dict(name_or_index="downside_risk"), wrap_kwargs)
        return self.wrapper.wrap_reduced(result, group_by=False, **wrap_kwargs)

    def rolling_downside_risk(
        self,
        window: tp.Optional[int] = None,
        minp: tp.Optional[int] = None,
        required_return: tp.Optional[float] = None,
        engine: tp.Optional[str] = None,
        wrap_kwargs: tp.KwargsLike = None,
    ) -> tp.SeriesFrame:
        """Rolling version of `ReturnsAccessor.downside_risk`."""
        engine = engine if engine is not None else self.engine
        if window is None:
            window = self.defaults["window"]
        if minp is None:
            minp = self.defaults["minp"]
        if required_return is None:
            required_return = self.defaults["required_return"]
        required_return = self._annual_to_period_rate(required_return)
        result = dispatch.rolling_downside_risk(
            self.to_2d_array(), window, minp, self.ann_factor, required_return, engine=engine
        )
        wrap_kwargs = merge_dicts({}, wrap_kwargs)
        return self.wrapper.wrap(result, group_by=False, **wrap_kwargs)

    def sortino_ratio(
        self,
        required_return: tp.Optional[float] = None,
        engine: tp.Optional[str] = None,
        wrap_kwargs: tp.KwargsLike = None,
    ) -> tp.MaybeSeries:
        """See `vectorbt.returns.dispatch.sortino_ratio`.

        `required_return` is an annual rate, converted to a rate per period using `ann_factor`,
        as in `ReturnsAccessor.omega_ratio`."""
        engine = engine if engine is not None else self.engine
        if required_return is None:
            required_return = self.defaults["required_return"]
        required_return = self._annual_to_period_rate(required_return)
        result = dispatch.sortino_ratio(self.to_2d_array(), self.ann_factor, required_return, engine=engine)
        wrap_kwargs = merge_dicts(dict(name_or_index="sortino_ratio"), wrap_kwargs)
        return self.wrapper.wrap_reduced(result, group_by=False, **wrap_kwargs)

    def rolling_sortino_ratio(
        self,
        window: tp.Optional[int] = None,
        minp: tp.Optional[int] = None,
        required_return: tp.Optional[float] = None,
        engine: tp.Optional[str] = None,
        wrap_kwargs: tp.KwargsLike = None,
    ) -> tp.SeriesFrame:
        """Rolling version of `ReturnsAccessor.sortino_ratio`."""
        engine = engine if engine is not None else self.engine
        if window is None:
            window = self.defaults["window"]
        if minp is None:
            minp = self.defaults["minp"]
        if required_return is None:
            required_return = self.defaults["required_return"]
        required_return = self._annual_to_period_rate(required_return)
        result = dispatch.rolling_sortino_ratio(
            self.to_2d_array(), window, minp, self.ann_factor, required_return, engine=engine
        )
        wrap_kwargs = merge_dicts({}, wrap_kwargs)
        return self.wrapper.wrap(result, group_by=False, **wrap_kwargs)

    def information_ratio(
        self,
        benchmark_rets: tp.Optional[tp.ArrayLike] = None,
        ddof: tp.Optional[int] = None,
        engine: tp.Optional[str] = None,
        wrap_kwargs: tp.KwargsLike = None,
    ) -> tp.MaybeSeries:
        """See `vectorbt.returns.dispatch.information_ratio`."""
        engine = engine if engine is not None else self.engine
        if benchmark_rets is None:
            benchmark_rets = self.benchmark_rets
        if ddof is None:
            ddof = self.defaults["ddof"]
        benchmark_rets = broadcast_to(to_2d_array(benchmark_rets), to_2d_array(self.obj))
        result = dispatch.information_ratio(self.to_2d_array(), benchmark_rets, ddof, engine=engine)
        wrap_kwargs = merge_dicts(dict(name_or_index="information_ratio"), wrap_kwargs)
        return self.wrapper.wrap_reduced(result, group_by=False, **wrap_kwargs)

    def rolling_information_ratio(
        self,
        benchmark_rets: tp.Optional[tp.ArrayLike] = None,
        window: tp.Optional[int] = None,
        minp: tp.Optional[int] = None,
        ddof: tp.Optional[int] = None,
        engine: tp.Optional[str] = None,
        wrap_kwargs: tp.KwargsLike = None,
    ) -> tp.SeriesFrame:
        """Rolling version of `ReturnsAccessor.information_ratio`."""
        engine = engine if engine is not None else self.engine
        if benchmark_rets is None:
            benchmark_rets = self.benchmark_rets
        if window is None:
            window = self.defaults["window"]
        if minp is None:
            minp = self.defaults["minp"]
        if ddof is None:
            ddof = self.defaults["ddof"]
        wrap_kwargs = merge_dicts({}, wrap_kwargs)
        benchmark_rets = broadcast_to(to_2d_array(benchmark_rets), to_2d_array(self.obj))
        result = dispatch.rolling_information_ratio(
            self.to_2d_array(), window, minp, benchmark_rets, ddof, engine=engine
        )
        return self.wrapper.wrap(result, group_by=False, **wrap_kwargs)

    def beta(
        self,
        benchmark_rets: tp.Optional[tp.ArrayLike] = None,
        engine: tp.Optional[str] = None,
        wrap_kwargs: tp.KwargsLike = None,
    ) -> tp.MaybeSeries:
        """See `vectorbt.returns.dispatch.beta`."""
        engine = engine if engine is not None else self.engine
        if benchmark_rets is None:
            benchmark_rets = self.benchmark_rets
        benchmark_rets = broadcast_to(to_2d_array(benchmark_rets), to_2d_array(self.obj))
        result = dispatch.beta(self.to_2d_array(), benchmark_rets, engine=engine)
        wrap_kwargs = merge_dicts(dict(name_or_index="beta"), wrap_kwargs)
        return self.wrapper.wrap_reduced(result, group_by=False, **wrap_kwargs)

    def rolling_beta(
        self,
        benchmark_rets: tp.Optional[tp.ArrayLike] = None,
        window: tp.Optional[int] = None,
        minp: tp.Optional[int] = None,
        engine: tp.Optional[str] = None,
        wrap_kwargs: tp.KwargsLike = None,
    ) -> tp.SeriesFrame:
        """Rolling version of `ReturnsAccessor.beta`."""
        engine = engine if engine is not None else self.engine
        if benchmark_rets is None:
            benchmark_rets = self.benchmark_rets
        if window is None:
            window = self.defaults["window"]
        if minp is None:
            minp = self.defaults["minp"]
        benchmark_rets = broadcast_to(to_2d_array(benchmark_rets), to_2d_array(self.obj))
        result = dispatch.rolling_beta(self.to_2d_array(), window, minp, benchmark_rets, engine=engine)
        wrap_kwargs = merge_dicts({}, wrap_kwargs)
        return self.wrapper.wrap(result, group_by=False, **wrap_kwargs)

    def alpha(
        self,
        benchmark_rets: tp.Optional[tp.ArrayLike] = None,
        risk_free: tp.Optional[float] = None,
        engine: tp.Optional[str] = None,
        wrap_kwargs: tp.KwargsLike = None,
    ) -> tp.MaybeSeries:
        """See `vectorbt.returns.dispatch.alpha`."""
        engine = engine if engine is not None else self.engine
        if benchmark_rets is None:
            benchmark_rets = self.benchmark_rets
        if risk_free is None:
            risk_free = self.defaults["risk_free"]
        benchmark_rets = broadcast_to(to_2d_array(benchmark_rets), to_2d_array(self.obj))
        result = dispatch.alpha(self.to_2d_array(), benchmark_rets, self.ann_factor, risk_free, engine=engine)
        wrap_kwargs = merge_dicts(dict(name_or_index="alpha"), wrap_kwargs)
        return self.wrapper.wrap_reduced(result, group_by=False, **wrap_kwargs)

    def rolling_alpha(
        self,
        benchmark_rets: tp.Optional[tp.ArrayLike] = None,
        window: tp.Optional[int] = None,
        minp: tp.Optional[int] = None,
        risk_free: tp.Optional[float] = None,
        engine: tp.Optional[str] = None,
        wrap_kwargs: tp.KwargsLike = None,
    ) -> tp.SeriesFrame:
        """Rolling version of `ReturnsAccessor.alpha`."""
        engine = engine if engine is not None else self.engine
        if benchmark_rets is None:
            benchmark_rets = self.benchmark_rets
        if window is None:
            window = self.defaults["window"]
        if minp is None:
            minp = self.defaults["minp"]
        if risk_free is None:
            risk_free = self.defaults["risk_free"]
        benchmark_rets = broadcast_to(to_2d_array(benchmark_rets), to_2d_array(self.obj))
        result = dispatch.rolling_alpha(
            self.to_2d_array(), window, minp, benchmark_rets, self.ann_factor, risk_free, engine=engine
        )
        wrap_kwargs = merge_dicts({}, wrap_kwargs)
        return self.wrapper.wrap(result, group_by=False, **wrap_kwargs)

    def tail_ratio(self, engine: tp.Optional[str] = None, wrap_kwargs: tp.KwargsLike = None) -> tp.MaybeSeries:
        """See `vectorbt.returns.dispatch.tail_ratio`."""
        engine = engine if engine is not None else self.engine
        result = dispatch.tail_ratio(self.to_2d_array(), engine=engine)
        wrap_kwargs = merge_dicts(dict(name_or_index="tail_ratio"), wrap_kwargs)
        return self.wrapper.wrap_reduced(result, group_by=False, **wrap_kwargs)

    def rolling_tail_ratio(
        self,
        window: tp.Optional[int] = None,
        minp: tp.Optional[int] = None,
        engine: tp.Optional[str] = None,
        wrap_kwargs: tp.KwargsLike = None,
    ) -> tp.SeriesFrame:
        """Rolling version of `ReturnsAccessor.tail_ratio`."""
        engine = engine if engine is not None else self.engine
        if window is None:
            window = self.defaults["window"]
        if minp is None:
            minp = self.defaults["minp"]
        result = dispatch.rolling_tail_ratio(self.to_2d_array(), window, minp, engine=engine)
        wrap_kwargs = merge_dicts({}, wrap_kwargs)
        return self.wrapper.wrap(result, group_by=False, **wrap_kwargs)

    def common_sense_ratio(
        self,
        engine: tp.Optional[str] = None,
        wrap_kwargs: tp.KwargsLike = None,
    ) -> tp.MaybeSeries:
        """Common Sense Ratio."""
        engine = engine if engine is not None else self.engine
        result = to_1d_array(self.tail_ratio(engine=engine)) * (1 + to_1d_array(self.annualized(engine=engine)))
        wrap_kwargs = merge_dicts(dict(name_or_index="common_sense_ratio"), wrap_kwargs)
        return self.wrapper.wrap_reduced(result, group_by=False, **wrap_kwargs)

    def rolling_common_sense_ratio(
        self,
        window: tp.Optional[int] = None,
        minp: tp.Optional[int] = None,
        engine: tp.Optional[str] = None,
        wrap_kwargs: tp.KwargsLike = None,
    ) -> tp.SeriesFrame:
        """Rolling version of `ReturnsAccessor.common_sense_ratio`."""
        engine = engine if engine is not None else self.engine
        if window is None:
            window = self.defaults["window"]
        if minp is None:
            minp = self.defaults["minp"]
        rolling_tail_ratio = to_2d_array(self.rolling_tail_ratio(window, minp=minp, engine=engine))
        rolling_annualized = to_2d_array(self.rolling_annualized(window, minp=minp, engine=engine))
        result = rolling_tail_ratio * (1 + rolling_annualized)
        wrap_kwargs = merge_dicts({}, wrap_kwargs)
        return self.wrapper.wrap(result, group_by=False, **wrap_kwargs)

    def value_at_risk(
        self,
        cutoff: tp.Optional[float] = None,
        engine: tp.Optional[str] = None,
        wrap_kwargs: tp.KwargsLike = None,
    ) -> tp.MaybeSeries:
        """See `vectorbt.returns.dispatch.value_at_risk`."""
        engine = engine if engine is not None else self.engine
        if cutoff is None:
            cutoff = self.defaults["cutoff"]
        result = dispatch.value_at_risk(self.to_2d_array(), cutoff, engine=engine)
        wrap_kwargs = merge_dicts(dict(name_or_index="value_at_risk"), wrap_kwargs)
        return self.wrapper.wrap_reduced(result, group_by=False, **wrap_kwargs)

    def rolling_value_at_risk(
        self,
        window: tp.Optional[int] = None,
        minp: tp.Optional[int] = None,
        cutoff: tp.Optional[float] = None,
        engine: tp.Optional[str] = None,
        wrap_kwargs: tp.KwargsLike = None,
    ) -> tp.SeriesFrame:
        """Rolling version of `ReturnsAccessor.value_at_risk`."""
        engine = engine if engine is not None else self.engine
        if window is None:
            window = self.defaults["window"]
        if minp is None:
            minp = self.defaults["minp"]
        if cutoff is None:
            cutoff = self.defaults["cutoff"]
        result = dispatch.rolling_value_at_risk(self.to_2d_array(), window, minp, cutoff, engine=engine)
        wrap_kwargs = merge_dicts({}, wrap_kwargs)
        return self.wrapper.wrap(result, group_by=False, **wrap_kwargs)

    def cond_value_at_risk(
        self,
        cutoff: tp.Optional[float] = None,
        engine: tp.Optional[str] = None,
        wrap_kwargs: tp.KwargsLike = None,
    ) -> tp.MaybeSeries:
        """See `vectorbt.returns.dispatch.cond_value_at_risk`."""
        engine = engine if engine is not None else self.engine
        if cutoff is None:
            cutoff = self.defaults["cutoff"]
        result = dispatch.cond_value_at_risk(self.to_2d_array(), cutoff, engine=engine)
        wrap_kwargs = merge_dicts(dict(name_or_index="cond_value_at_risk"), wrap_kwargs)
        return self.wrapper.wrap_reduced(result, group_by=False, **wrap_kwargs)

    def rolling_cond_value_at_risk(
        self,
        window: tp.Optional[int] = None,
        minp: tp.Optional[int] = None,
        cutoff: tp.Optional[float] = None,
        engine: tp.Optional[str] = None,
        wrap_kwargs: tp.KwargsLike = None,
    ) -> tp.SeriesFrame:
        """Rolling version of `ReturnsAccessor.cond_value_at_risk`."""
        engine = engine if engine is not None else self.engine
        if window is None:
            window = self.defaults["window"]
        if minp is None:
            minp = self.defaults["minp"]
        if cutoff is None:
            cutoff = self.defaults["cutoff"]
        result = dispatch.rolling_cond_value_at_risk(self.to_2d_array(), window, minp, cutoff, engine=engine)
        wrap_kwargs = merge_dicts({}, wrap_kwargs)
        return self.wrapper.wrap(result, group_by=False, **wrap_kwargs)

    def capture(
        self,
        benchmark_rets: tp.Optional[tp.ArrayLike] = None,
        engine: tp.Optional[str] = None,
        wrap_kwargs: tp.KwargsLike = None,
    ) -> tp.MaybeSeries:
        """See `vectorbt.returns.dispatch.capture`."""
        engine = engine if engine is not None else self.engine
        if benchmark_rets is None:
            benchmark_rets = self.benchmark_rets
        benchmark_rets = broadcast_to(to_2d_array(benchmark_rets), to_2d_array(self.obj))
        result = dispatch.capture(self.to_2d_array(), benchmark_rets, self.ann_factor, engine=engine)
        wrap_kwargs = merge_dicts(dict(name_or_index="capture"), wrap_kwargs)
        return self.wrapper.wrap_reduced(result, group_by=False, **wrap_kwargs)

    def rolling_capture(
        self,
        benchmark_rets: tp.Optional[tp.ArrayLike] = None,
        window: tp.Optional[int] = None,
        minp: tp.Optional[int] = None,
        engine: tp.Optional[str] = None,
        wrap_kwargs: tp.KwargsLike = None,
    ) -> tp.SeriesFrame:
        """Rolling version of `ReturnsAccessor.capture`."""
        engine = engine if engine is not None else self.engine
        if benchmark_rets is None:
            benchmark_rets = self.benchmark_rets
        if window is None:
            window = self.defaults["window"]
        if minp is None:
            minp = self.defaults["minp"]
        benchmark_rets = broadcast_to(to_2d_array(benchmark_rets), to_2d_array(self.obj))
        result = dispatch.rolling_capture(
            self.to_2d_array(), window, minp, benchmark_rets, self.ann_factor, engine=engine
        )
        wrap_kwargs = merge_dicts({}, wrap_kwargs)
        return self.wrapper.wrap(result, group_by=False, **wrap_kwargs)

    def up_capture(
        self,
        benchmark_rets: tp.Optional[tp.ArrayLike] = None,
        engine: tp.Optional[str] = None,
        wrap_kwargs: tp.KwargsLike = None,
    ) -> tp.MaybeSeries:
        """See `vectorbt.returns.dispatch.up_capture`."""
        engine = engine if engine is not None else self.engine
        if benchmark_rets is None:
            benchmark_rets = self.benchmark_rets
        benchmark_rets = broadcast_to(to_2d_array(benchmark_rets), to_2d_array(self.obj))
        result = dispatch.up_capture(self.to_2d_array(), benchmark_rets, self.ann_factor, engine=engine)
        wrap_kwargs = merge_dicts(dict(name_or_index="up_capture"), wrap_kwargs)
        return self.wrapper.wrap_reduced(result, group_by=False, **wrap_kwargs)

    def rolling_up_capture(
        self,
        benchmark_rets: tp.Optional[tp.ArrayLike] = None,
        window: tp.Optional[int] = None,
        minp: tp.Optional[int] = None,
        engine: tp.Optional[str] = None,
        wrap_kwargs: tp.KwargsLike = None,
    ) -> tp.SeriesFrame:
        """Rolling version of `ReturnsAccessor.up_capture`."""
        engine = engine if engine is not None else self.engine
        if benchmark_rets is None:
            benchmark_rets = self.benchmark_rets
        if window is None:
            window = self.defaults["window"]
        if minp is None:
            minp = self.defaults["minp"]
        benchmark_rets = broadcast_to(to_2d_array(benchmark_rets), to_2d_array(self.obj))
        result = dispatch.rolling_up_capture(
            self.to_2d_array(), window, minp, benchmark_rets, self.ann_factor, engine=engine
        )
        wrap_kwargs = merge_dicts({}, wrap_kwargs)
        return self.wrapper.wrap(result, group_by=False, **wrap_kwargs)

    def down_capture(
        self,
        benchmark_rets: tp.Optional[tp.ArrayLike] = None,
        engine: tp.Optional[str] = None,
        wrap_kwargs: tp.KwargsLike = None,
    ) -> tp.MaybeSeries:
        """See `vectorbt.returns.dispatch.down_capture`."""
        engine = engine if engine is not None else self.engine
        if benchmark_rets is None:
            benchmark_rets = self.benchmark_rets
        benchmark_rets = broadcast_to(to_2d_array(benchmark_rets), to_2d_array(self.obj))
        result = dispatch.down_capture(self.to_2d_array(), benchmark_rets, self.ann_factor, engine=engine)
        wrap_kwargs = merge_dicts(dict(name_or_index="down_capture"), wrap_kwargs)
        return self.wrapper.wrap_reduced(result, group_by=False, **wrap_kwargs)

    def rolling_down_capture(
        self,
        benchmark_rets: tp.Optional[tp.ArrayLike] = None,
        window: tp.Optional[int] = None,
        minp: tp.Optional[int] = None,
        engine: tp.Optional[str] = None,
        wrap_kwargs: tp.KwargsLike = None,
    ) -> tp.SeriesFrame:
        """Rolling version of `ReturnsAccessor.down_capture`."""
        engine = engine if engine is not None else self.engine
        if benchmark_rets is None:
            benchmark_rets = self.benchmark_rets
        if window is None:
            window = self.defaults["window"]
        if minp is None:
            minp = self.defaults["minp"]
        benchmark_rets = broadcast_to(to_2d_array(benchmark_rets), to_2d_array(self.obj))
        result = dispatch.rolling_down_capture(
            self.to_2d_array(), window, minp, benchmark_rets, self.ann_factor, engine=engine
        )
        wrap_kwargs = merge_dicts({}, wrap_kwargs)
        return self.wrapper.wrap(result, group_by=False, **wrap_kwargs)

    def drawdown(self, engine: tp.Optional[str] = None, wrap_kwargs: tp.KwargsLike = None) -> tp.SeriesFrame:
        """Relative decline from a peak."""
        engine = engine if engine is not None else self.engine
        result = dispatch.drawdown(self.to_2d_array(), engine=engine)
        wrap_kwargs = merge_dicts({}, wrap_kwargs)
        return self.wrapper.wrap(result, group_by=False, **wrap_kwargs)

    def max_drawdown(self, engine: tp.Optional[str] = None, wrap_kwargs: tp.KwargsLike = None) -> tp.MaybeSeries:
        """See `vectorbt.returns.dispatch.max_drawdown`.

        Yields the same result as `max_drawdown` of `ReturnsAccessor.drawdowns`."""
        engine = engine if engine is not None else self.engine
        result = dispatch.max_drawdown(self.to_2d_array(), engine=engine)
        wrap_kwargs = merge_dicts(dict(name_or_index="max_drawdown"), wrap_kwargs)
        return self.wrapper.wrap_reduced(result, group_by=False, **wrap_kwargs)

    def rolling_max_drawdown(
        self,
        window: tp.Optional[int] = None,
        minp: tp.Optional[int] = None,
        engine: tp.Optional[str] = None,
        wrap_kwargs: tp.KwargsLike = None,
    ) -> tp.SeriesFrame:
        """Rolling version of `ReturnsAccessor.max_drawdown`."""
        engine = engine if engine is not None else self.engine
        if window is None:
            window = self.defaults["window"]
        if minp is None:
            minp = self.defaults["minp"]
        result = dispatch.rolling_max_drawdown(self.to_2d_array(), window, minp, engine=engine)
        wrap_kwargs = merge_dicts({}, wrap_kwargs)
        return self.wrapper.wrap(result, group_by=False, **wrap_kwargs)

    @property
    def drawdowns(self) -> Drawdowns:
        """`ReturnsAccessor.get_drawdowns` with default arguments."""
        return self.get_drawdowns()

    def get_drawdowns(
        self,
        wrapper_kwargs: tp.KwargsLike = None,
        engine: tp.Optional[str] = None,
        **kwargs,
    ) -> Drawdowns:
        """Generate drawdown records of cumulative returns.

        See `vectorbt.generic.drawdowns.Drawdowns`."""
        engine = engine if engine is not None else self.engine
        wrapper_kwargs = merge_dicts(self.wrapper.config, wrapper_kwargs)
        return Drawdowns.from_ts(
            self.cumulative(start_value=1.0, engine=engine),
            wrapper_kwargs=wrapper_kwargs,
            engine=engine,
            **kwargs,
        )

    @property
    def qs(self):
        """Quantstats adapter."""
        from vectorbt.returns.qs_adapter import QSAdapter

        return QSAdapter(self)

    # ############# Resolution ############# #

    def resolve_self(
        self: ReturnsAccessorT,
        cond_kwargs: tp.KwargsLike = None,
        custom_arg_names: tp.Optional[tp.Set[str]] = None,
        impacts_caching: bool = True,
        silence_warnings: bool = False,
    ) -> ReturnsAccessorT:
        """Resolve self.

        See `vectorbt.base.array_wrapper.Wrapping.resolve_self`.

        Creates a copy of this instance `year_freq` is different in `cond_kwargs`."""
        if cond_kwargs is None:
            cond_kwargs = {}
        if custom_arg_names is None:
            custom_arg_names = set()

        reself = Wrapping.resolve_self(
            self,
            cond_kwargs=cond_kwargs,
            custom_arg_names=custom_arg_names,
            impacts_caching=impacts_caching,
            silence_warnings=silence_warnings,
        )
        if "year_freq" in cond_kwargs:
            self_copy = reself.replace(year_freq=cond_kwargs["year_freq"])

            if self_copy.year_freq != reself.year_freq:
                if not silence_warnings:
                    warnings.warn(
                        "Changing the year frequency will create a copy of this object. "
                        "Consider setting it upon object creation to re-use existing cache.",
                        stacklevel=2,
                    )
                for alias in reself.self_aliases:
                    if alias not in custom_arg_names:
                        cond_kwargs[alias] = self_copy
                cond_kwargs["year_freq"] = self_copy.year_freq
                if impacts_caching:
                    cond_kwargs["use_caching"] = False
                return self_copy
        return reself

    # ############# Stats ############# #

    @property
    def stats_defaults(self) -> tp.Kwargs:
        """Defaults for `ReturnsAccessor.stats`.

        Merges `vectorbt.generic.accessors.GenericAccessor.stats_defaults`,
        defaults from `ReturnsAccessor.defaults` (acting as `settings`), and
        `returns.stats` from `vectorbt._settings.settings`"""
        from vectorbt._settings import settings

        returns_stats_cfg = settings["returns"]["stats"]

        return merge_dicts(
            GenericAccessor.stats_defaults.__get__(self),
            dict(settings=self.defaults),
            dict(settings=dict(year_freq=self.year_freq)),
            returns_stats_cfg,
        )

    _metrics: tp.ClassVar[Config] = Config(
        dict(
            start=dict(
                title="Start",
                calc_func=lambda self: self.wrapper.index[0],
                agg_func=None,
                check_is_not_grouped=False,
                tags="wrapper",
            ),
            end=dict(
                title="End",
                calc_func=lambda self: self.wrapper.index[-1],
                agg_func=None,
                check_is_not_grouped=False,
                tags="wrapper",
            ),
            period=dict(
                title="Period",
                calc_func=lambda self: len(self.wrapper.index),
                apply_to_timedelta=True,
                agg_func=None,
                check_is_not_grouped=False,
                tags="wrapper",
            ),
            total_return=dict(
                title="Total Return [%]",
                calc_func="total",
                post_calc_func=lambda self, out, settings: out * 100,
                tags="returns",
            ),
            benchmark_return=dict(
                title="Benchmark Return [%]",
                calc_func="benchmark_rets.vbt.returns.total",
                post_calc_func=lambda self, out, settings: out * 100,
                check_has_benchmark_rets=True,
                tags="returns",
            ),
            ann_return=dict(
                title="Annualized Return [%]",
                calc_func="annualized",
                post_calc_func=lambda self, out, settings: out * 100,
                check_has_freq=True,
                check_has_year_freq=True,
                tags="returns",
            ),
            ann_volatility=dict(
                title="Annualized Volatility [%]",
                calc_func="annualized_volatility",
                post_calc_func=lambda self, out, settings: out * 100,
                check_has_freq=True,
                check_has_year_freq=True,
                tags="returns",
            ),
            max_dd=dict(
                title="Max Drawdown [%]",
                calc_func="drawdowns.max_drawdown",
                post_calc_func=lambda self, out, settings: -out * 100,
                tags=["returns", "drawdowns"],
            ),
            max_dd_duration=dict(
                title="Max Drawdown Duration",
                calc_func="drawdowns.max_duration",
                fill_wrap_kwargs=True,
                tags=["returns", "drawdowns", "duration"],
            ),
            sharpe_ratio=dict(
                title="Sharpe Ratio",
                calc_func="sharpe_ratio",
                check_has_freq=True,
                check_has_year_freq=True,
                tags="returns",
            ),
            calmar_ratio=dict(
                title="Calmar Ratio",
                calc_func="calmar_ratio",
                check_has_freq=True,
                check_has_year_freq=True,
                tags="returns",
            ),
            omega_ratio=dict(
                title="Omega Ratio",
                calc_func="omega_ratio",
                check_has_freq=True,
                check_has_year_freq=True,
                tags="returns",
            ),
            sortino_ratio=dict(
                title="Sortino Ratio",
                calc_func="sortino_ratio",
                check_has_freq=True,
                check_has_year_freq=True,
                tags="returns",
            ),
            skew=dict(title="Skew", calc_func="obj.skew", tags="returns"),
            kurtosis=dict(title="Kurtosis", calc_func="obj.kurtosis", tags="returns"),
            tail_ratio=dict(title="Tail Ratio", calc_func="tail_ratio", tags="returns"),
            common_sense_ratio=dict(
                title="Common Sense Ratio",
                calc_func="common_sense_ratio",
                check_has_freq=True,
                check_has_year_freq=True,
                tags="returns",
            ),
            value_at_risk=dict(title="Value at Risk", calc_func="value_at_risk", tags="returns"),
            alpha=dict(
                title="Alpha",
                calc_func="alpha",
                check_has_freq=True,
                check_has_year_freq=True,
                check_has_benchmark_rets=True,
                tags="returns",
            ),
            beta=dict(title="Beta", calc_func="beta", check_has_benchmark_rets=True, tags="returns"),
        ),
        copy_kwargs=dict(copy_mode="deep"),
    )

    @property
    def metrics(self) -> Config:
        return self._metrics

    # ############# Plotting ############# #

    @property
    def plots_defaults(self) -> tp.Kwargs:
        """Defaults for `ReturnsAccessor.plots`.

        Merges `vectorbt.generic.accessors.GenericAccessor.plots_defaults`,
        defaults from `ReturnsAccessor.defaults` (acting as `settings`), and
        `returns.plots` from `vectorbt._settings.settings`"""
        from vectorbt._settings import settings

        returns_plots_cfg = settings["returns"]["plots"]

        return merge_dicts(
            GenericAccessor.plots_defaults.__get__(self),
            dict(settings=self.defaults),
            dict(settings=dict(year_freq=self.year_freq)),
            returns_plots_cfg,
        )

    @property
    def subplots(self) -> Config:
        return self._subplots


ReturnsAccessor.override_metrics_doc(__pdoc__)
ReturnsAccessor.override_subplots_doc(__pdoc__)


@register_series_vbt_accessor("returns")
class ReturnsSRAccessor(ReturnsAccessor, GenericSRAccessor):
    """Accessor on top of return series. For Series only.

    Accessible through `pd.Series.vbt.returns`."""

    def __init__(
        self,
        obj: tp.Series,
        benchmark_rets: tp.Optional[tp.ArrayLike] = None,
        year_freq: tp.Optional[tp.FrequencyLike] = None,
        defaults: tp.KwargsLike = None,
        **kwargs,
    ) -> None:
        GenericSRAccessor.__init__(self, obj, **kwargs)
        ReturnsAccessor.__init__(
            self,
            obj,
            benchmark_rets=benchmark_rets,
            year_freq=year_freq,
            defaults=defaults,
            **kwargs,
        )

    def plot_cumulative(
        self,
        benchmark_rets: tp.Optional[tp.ArrayLike] = None,
        start_value: float = 1,
        fill_to_benchmark: bool = False,
        main_kwargs: tp.KwargsLike = None,
        benchmark_kwargs: tp.KwargsLike = None,
        hline_shape_kwargs: tp.KwargsLike = None,
        add_trace_kwargs: tp.KwargsLike = None,
        xref: str = "x",
        yref: str = "y",
        fig: tp.Optional[tp.BaseFigure] = None,
        **layout_kwargs,
    ) -> tp.BaseFigure:  # pragma: no cover
        """Plot cumulative returns.

        Args:
            benchmark_rets (array_like): Benchmark return to compare returns against.
                Will broadcast per element.
            start_value (float): The starting returns.
            fill_to_benchmark (bool): Whether to fill between main and benchmark, or between main and `start_value`.
            main_kwargs (dict): Keyword arguments passed to `vectorbt.generic.accessors.GenericSRAccessor.plot` for main.
            benchmark_kwargs (dict): Keyword arguments passed to `vectorbt.generic.accessors.GenericSRAccessor.plot` for benchmark.
            hline_shape_kwargs (dict): Keyword arguments passed to `plotly.graph_objects.Figure.add_shape` for `start_value` line.
            add_trace_kwargs (dict): Keyword arguments passed to `add_trace`.
            xref (str): X coordinate axis.
            yref (str): Y coordinate axis.
            fig (Figure or FigureWidget): Figure to add traces to.
            **layout_kwargs: Keyword arguments for layout.

        Usage:
            ```pycon
            >>> import pandas as pd
            >>> import numpy as np

            >>> np.random.seed(0)
            >>> rets = pd.Series(np.random.uniform(-0.05, 0.05, size=100))
            >>> benchmark_rets = pd.Series(np.random.uniform(-0.05, 0.05, size=100))
            >>> rets.vbt.returns.plot_cumulative(benchmark_rets=benchmark_rets)
            ```

            ![](/assets/images/plot_cumulative.svg)
        """
        from vectorbt._settings import settings

        plotting_cfg = settings["plotting"]

        if fig is None:
            fig = make_figure()
        fig.update_layout(**layout_kwargs)
        x_domain = get_domain(xref, fig)
        if benchmark_rets is None:
            benchmark_rets = self.benchmark_rets
        fill_to_benchmark = fill_to_benchmark and benchmark_rets is not None

        if benchmark_rets is not None:
            # Plot benchmark
            benchmark_rets = broadcast_to(benchmark_rets, self.obj)
            if benchmark_kwargs is None:
                benchmark_kwargs = {}
            benchmark_kwargs = merge_dicts(
                dict(trace_kwargs=dict(line=dict(color=plotting_cfg["color_schema"]["gray"]), name="Benchmark")),
                benchmark_kwargs,
            )
            benchmark_cumrets = benchmark_rets.vbt.returns.cumulative(start_value=start_value)
            benchmark_cumrets.vbt.plot(**benchmark_kwargs, add_trace_kwargs=add_trace_kwargs, fig=fig)
        else:
            benchmark_cumrets = None

        # Plot main
        if main_kwargs is None:
            main_kwargs = {}
        main_kwargs = merge_dicts(
            dict(
                trace_kwargs=dict(line=dict(color=plotting_cfg["color_schema"]["purple"])),
                other_trace_kwargs="hidden",
            ),
            main_kwargs,
        )
        cumrets = self.cumulative(start_value=start_value)
        if fill_to_benchmark:
            cumrets.vbt.plot_against(benchmark_cumrets, **main_kwargs, add_trace_kwargs=add_trace_kwargs, fig=fig)
        else:
            cumrets.vbt.plot_against(start_value, **main_kwargs, add_trace_kwargs=add_trace_kwargs, fig=fig)

        # Plot hline
        if hline_shape_kwargs is None:
            hline_shape_kwargs = {}
        fig.add_shape(
            **merge_dicts(
                dict(
                    type="line",
                    xref="paper",
                    yref=yref,
                    x0=x_domain[0],
                    y0=start_value,
                    x1=x_domain[1],
                    y1=start_value,
                    line=dict(
                        color="gray",
                        dash="dash",
                    ),
                ),
                hline_shape_kwargs,
            )
        )

        return fig


@register_dataframe_vbt_accessor("returns")
class ReturnsDFAccessor(ReturnsAccessor, GenericDFAccessor):
    """Accessor on top of return series. For DataFrames only.

    Accessible through `pd.DataFrame.vbt.returns`."""

    def __init__(
        self,
        obj: tp.Frame,
        benchmark_rets: tp.Optional[tp.ArrayLike] = None,
        year_freq: tp.Optional[tp.FrequencyLike] = None,
        defaults: tp.KwargsLike = None,
        **kwargs,
    ) -> None:
        GenericDFAccessor.__init__(self, obj, **kwargs)
        ReturnsAccessor.__init__(
            self,
            obj,
            benchmark_rets=benchmark_rets,
            year_freq=year_freq,
            defaults=defaults,
            **kwargs,
        )
