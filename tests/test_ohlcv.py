import pandas as pd
import pytest

import vectorbt as vbt


class TestOHLCVGetColumn:
    def test_string_columns_case_insensitive(self):
        df = pd.DataFrame({"OPEN": [1.0, 2.0], "Close": [2.0, 3.0]})
        pd.testing.assert_series_equal(df.vbt.ohlcv.get_column("open"), df["OPEN"])
        pd.testing.assert_series_equal(df.vbt.ohlcv.get_column("close"), df["Close"])
        assert df.vbt.ohlcv.get_column("high") is None

    def test_integer_columns_default_names_return_none(self):
        df = pd.DataFrame({0: [1.0, 2.0], 1: [2.0, 3.0]})
        assert df.vbt.ohlcv.get_column("open") is None
        assert df.vbt.ohlcv.open is None
        assert df.vbt.ohlcv.ohlc is None
        assert df.vbt.ohlcv.volume is None

    def test_integer_columns_with_custom_column_names(self):
        df = pd.DataFrame({0: [1.0, 2.0], 1: [2.0, 3.0]})
        ohlcv = df.vbt.ohlcv(column_names=dict(open=0, close=1))
        pd.testing.assert_series_equal(ohlcv.get_column("open"), df[0])
        pd.testing.assert_series_equal(ohlcv.close, df[1])
        assert ohlcv.get_column("high") is None

    def test_mixed_int_and_str_columns(self):
        df = pd.DataFrame({0: [1.0, 2.0], "Open": [3.0, 4.0]})
        pd.testing.assert_series_equal(df.vbt.ohlcv.get_column("open"), df["Open"])
        assert df.vbt.ohlcv.get_column("close") is None

        ohlcv = df.vbt.ohlcv(column_names=dict(open=0, close="OPEN"))
        pd.testing.assert_series_equal(ohlcv.get_column("open"), df[0])
        pd.testing.assert_series_equal(ohlcv.get_column("close"), df["Open"])

    def test_multiindex_tuple_columns(self):
        df = pd.DataFrame({("BTC", "Open"): [1.0, 2.0], ("BTC", "Close"): [2.0, 3.0]})
        assert df.vbt.ohlcv.get_column("open") is None

        ohlcv = df.vbt.ohlcv(column_names=dict(open=("BTC", "Open"), close=("BTC", "Close")))
        pd.testing.assert_series_equal(ohlcv.get_column("open"), df[("BTC", "Open")])
        pd.testing.assert_series_equal(ohlcv.get_column("close"), df[("BTC", "Close")])

    def test_tuple_object_index_columns(self):
        df = pd.DataFrame(
            [[1.0, 2.0], [3.0, 4.0]],
            columns=pd.Index([("a", 1), ("b", 2)], tupleize_cols=False),
        )
        assert df.vbt.ohlcv.get_column("open") is None

        ohlcv = df.vbt.ohlcv(column_names=dict(open=("a", 1)))
        pd.testing.assert_series_equal(ohlcv.get_column("open"), df.iloc[:, 0])

    def test_none_target_column_name_returns_none(self):
        df = pd.DataFrame({"Open": [1.0, 2.0], None: [3.0, 4.0]})
        ohlcv = df.vbt.ohlcv(column_names=dict(open=None))
        assert ohlcv.get_column("open") is None

    def test_empty_dataframe_returns_none(self):
        df = pd.DataFrame()
        assert df.vbt.ohlcv.get_column("open") is None

    def test_unknown_key_raises_key_error(self):
        df = pd.DataFrame({0: [1.0, 2.0]})
        with pytest.raises(KeyError):
            df.vbt.ohlcv.get_column("unknown")
