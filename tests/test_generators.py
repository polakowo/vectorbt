import pandas as pd
import plotly.graph_objects as go
import pytest

import vectorbt as vbt

entries = pd.Series([True, False, False, False, False, False])
ohlc = pd.DataFrame(
    {
        "open": [10, 11, 12, 11, 10, 9],
        "high": [11, 12, 13, 12, 11, 10],
        "low": [9, 10, 11, 10, 9, 8],
        "close": [10, 11, 12, 11, 10, 9],
    }
)


@pytest.mark.parametrize("generator", [vbt.OHLCSTX, vbt.OHLCSTCX])
@pytest.mark.parametrize(
    "plot_type,trace_cls,name",
    [
        ("ohlc", go.Ohlc, "OHLC"),
        ("candlestick", go.Candlestick, "Candlestick"),
        (go.Ohlc, go.Ohlc, "Ohlc"),
        (go.Candlestick, go.Candlestick, "Candlestick"),
    ],
)
def test_ohlc_stop_plot_type(generator, plot_type, trace_cls, name):
    out = generator.run(entries, ohlc["open"], ohlc["high"], ohlc["low"], ohlc["close"], sl_stop=0.1)
    trace = out.plot(plot_type=plot_type).data[0]
    assert isinstance(trace, trace_cls)
    assert trace.name == name
    assert list(trace.close) == ohlc["close"].tolist()
    assert out.plot(plot_type=plot_type, ohlc_kwargs=dict(name="Custom")).data[0].name == "Custom"
