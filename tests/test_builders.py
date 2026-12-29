import pandas as pd
import pytest

import vectorbt as vbt

pf = vbt.Portfolio.from_holding(pd.Series([1.0, 2.0, 3.0, 2.0, 4.0]), freq="1D")


# ############# stats_builder.py ############# #


class TestStatsBuilder:
    @pytest.mark.parametrize("tags", [("trades", "orders"), {"trades", "orders"}])
    def test_tags_iterable(self, tags):
        pd.testing.assert_series_equal(pf.stats(tags=tags), pf.stats(tags=["trades", "orders"]))

    def test_tags_single_tuple(self):
        pd.testing.assert_series_equal(pf.stats(tags=("trades",)), pf.stats(tags="trades"))


# ############# plots_builder.py ############# #


def get_trace_names(fig):
    return [trace.name for trace in fig.data]


class TestPlotsBuilder:
    @pytest.mark.parametrize("tags", [("trades", "orders"), {"trades", "orders"}])
    def test_tags_iterable(self, tags):
        assert get_trace_names(pf.plots(tags=tags)) == get_trace_names(pf.plots(tags=["trades", "orders"]))

    def test_tags_single_tuple(self):
        assert get_trace_names(pf.plots(tags=("trades",))) == get_trace_names(pf.plots(tags="trades"))
