from datetime import datetime, timedelta, timezone
from enum import Enum

import numpy as np
import pandas as pd
import pytest
import pytz

import vectorbt as vbt
from vectorbt.utils.config import merge_dicts

seed = 42


# ############# Global ############# #


def setup_module():
    vbt.settings.numba["check_func_suffix"] = True
    vbt.settings.caching.enabled = False
    vbt.settings.caching.whitelist = []
    vbt.settings.caching.blacklist = []


def teardown_module():
    vbt.settings.reset()


# ############# base.py ############# #


class MyData(vbt.Data):
    @classmethod
    def download_symbol(
        cls,
        symbol,
        shape=(5, 3),
        start_date=datetime(2020, 1, 1),
        columns=None,
        index_mask=None,
        column_mask=None,
        return_arr=False,
        tz_localize=None,
        seed=seed,
    ):
        np.random.seed(seed)
        a = np.random.uniform(size=shape) + symbol
        if return_arr:
            return a
        index = [start_date + timedelta(days=i) for i in range(a.shape[0])]
        if a.ndim == 1:
            sr = pd.Series(a, index=index, name=columns)
            if index_mask is not None:
                sr = sr.loc[index_mask]
            if tz_localize is not None:
                sr = sr.tz_localize(tz_localize)
            return sr
        df = pd.DataFrame(a, index=index, columns=columns)
        if index_mask is not None:
            df = df.loc[index_mask]
        if column_mask is not None:
            df = df.loc[:, column_mask]
        if tz_localize is not None:
            df = df.tz_localize(tz_localize)
        return df

    def update_symbol(self, symbol, n=1, **kwargs):
        download_kwargs = self.select_symbol_kwargs(symbol, self.download_kwargs)
        download_kwargs["start_date"] = self.data[symbol].index[-1]
        shape = download_kwargs.pop("shape", (5, 3))
        new_shape = (n, shape[1]) if len(shape) > 1 else (n,)
        new_seed = download_kwargs.pop("seed", seed) + 1
        kwargs = merge_dicts(download_kwargs, kwargs)
        return self.download_symbol(symbol, shape=new_shape, seed=new_seed, **kwargs)


class TestData:
    def test_config(self, tmp_path):
        data = MyData.download([0, 1], shape=(5, 3), columns=["feat0", "feat1", "feat2"])
        assert MyData.loads(data.dumps()) == data
        data.save(tmp_path / "data")
        assert MyData.load(tmp_path / "data") == data

    @pytest.mark.parametrize("as_frame", [False, True])
    def test_from_data(self, as_frame):
        source = pd.Series([1.0, 2.0], index=pd.Index(["x", "y"], name="time"), name="close")
        if as_frame:
            source = source.to_frame()

        # In-memory construction needs no provider request arguments and preserves the public data.
        data = vbt.Data.from_data({"A": source})
        assert data.download_kwargs == {}
        assert data.config["download_kwargs"] == {}
        assert data.symbols == ["A"]
        assert data.wrapper.ndim == source.ndim
        pd.testing.assert_index_equal(data.wrapper.index, source.index)
        if as_frame:
            pd.testing.assert_frame_equal(data.get(), source)
            pd.testing.assert_index_equal(data.wrapper.columns, source.columns)
        else:
            pd.testing.assert_series_equal(data.get(), source)
            pd.testing.assert_index_equal(data.wrapper.columns, pd.Index(["close"]))

    def test_from_data_fresh_download_kwargs(self):
        first = vbt.Data.from_data({"A": pd.Series([1.0])})
        second = vbt.Data.from_data({"A": pd.Series([2.0])})
        # A later edit to one object's request state must not affect another default-constructed object.
        first.download_kwargs["period"] = "1d"
        assert second.download_kwargs == {}

    @pytest.mark.parametrize("download_kwargs", [{}, {"period": "1d"}, None])
    def test_from_data_explicit_download_kwargs(self, download_kwargs):
        source = pd.Series([1.0], name="close")
        data = vbt.Data.from_data({"A": source}, download_kwargs=download_kwargs)
        # Keep explicit values, including None, exactly as the existing constructor forwards them.
        assert data.download_kwargs is download_kwargs
        pd.testing.assert_series_equal(data.get(), source)

    def test_from_data_timezone_dst(self):
        # One winter and one summer bar, so that no single UTC offset fits both
        naive = pd.DatetimeIndex(["2020-01-02 09:30", "2020-07-02 09:30"])
        utc = pd.DatetimeIndex(["2020-01-02 14:30", "2020-07-02 13:30"], tz="UTC")
        data = vbt.Data.from_data({"A": pd.Series([1.0, 2.0], index=naive)}, tz_localize="America/New_York")
        pd.testing.assert_index_equal(data.wrapper.index, utc, exact=False)
        data = vbt.Data.from_data({"A": pd.Series([1.0, 2.0], index=utc)}, tz_convert="America/New_York")
        assert list(data.wrapper.index.hour) == [9, 9]
        assert list(data.wrapper.index.minute) == [30, 30]

    @pytest.mark.parametrize("tz", ["America/New_York", "Europe/Paris"])
    def test_from_data_timezone_freq(self, tz):
        # Evenly spaced in UTC, not on the local clock. The range only has a spring clock change.
        index = pd.date_range("2020-01-01", "2020-06-30", freq="D", tz="UTC")
        sr = pd.Series(np.arange(len(index)), index=index)
        data = vbt.Data.from_data({"A": sr}, tz_convert=tz)
        assert data.wrapper.freq == pd.Timedelta("1D")
        # Aligning symbols must not lose it
        with pytest.warns(UserWarning, match="mismatching"):
            data = vbt.Data.from_data({"A": sr, "B": sr.drop(index[100])}, tz_convert=tz)
        assert data.wrapper.freq == pd.Timedelta("1D")

    @pytest.mark.parametrize("stored_offset", [None, -5])
    def test_update_timezone_dst(self, stored_offset):
        class DSTData(vbt.Data):
            def update_symbol(self, symbol, **kwargs):
                return pd.Series([2.0], index=pd.DatetimeIndex(["2020-07-02 09:30"]))

        index = pd.DatetimeIndex(["2020-01-02 09:30"])
        data = DSTData.from_data(
            {"A": pd.Series([1.0], index=index)},
            tz_localize="America/New_York",
            tz_convert="America/New_York",
        )
        if stored_offset is not None:
            # An instance saved by an earlier version has a fixed offset
            sr = data.data["A"].tz_convert(timezone(timedelta(hours=stored_offset)))
            data = data.replace(data={"A": sr}, wrapper=data.wrapper.replace(index=sr.index))
        new_index = data.update().wrapper.index
        assert isinstance(new_index, pd.DatetimeIndex)
        assert str(new_index.tz) == "America/New_York"
        assert list(new_index.hour) == [9, 9]

    def test_from_data_configured_defaults(self, monkeypatch):
        monkeypatch.setitem(vbt.settings.data, "tz_localize", "UTC")
        monkeypatch.setitem(vbt.settings.data, "tz_convert", "Europe/Berlin")
        monkeypatch.setitem(vbt.settings.data, "missing_index", "drop")
        monkeypatch.setitem(vbt.settings.data, "missing_columns", "drop")
        index = pd.date_range("2020-01-01", periods=3, name="time")
        source = {
            "A": pd.DataFrame({"open": [1.0, 2.0], "close": [10.0, 20.0]}, index=index[:2]),
            "B": pd.DataFrame({"close": [21.0, 31.0], "volume": [200.0, 300.0]}, index=index[1:]),
        }

        # Both axes intersect at one timestamp/column; timezone conversion must still use settings.
        with pytest.warns(UserWarning, match="mismatching"):
            data = vbt.Data.from_data(source)
        expected_index = pd.DatetimeIndex(["2020-01-02"], tz="UTC", name="time").tz_convert(
            pytz.timezone("Europe/Berlin")
        )
        expected = pd.DataFrame(
            {"A": [20.0], "B": [21.0]}, index=expected_index, columns=pd.Index(["A", "B"], name="symbol")
        )
        pd.testing.assert_frame_equal(data.get("close"), expected)
        assert data.get("close").index.tz == expected_index.tz
        assert data.missing_index == data.missing_columns == "drop"
        assert data.tz_localize == "UTC"
        assert data.tz_convert == "Europe/Berlin"
        assert data.download_kwargs == {}

    @pytest.mark.parametrize("name", ["foo", None])
    @pytest.mark.parametrize("missing", ["nan", "drop", "raise"])
    @pytest.mark.parametrize("from_data", [False, True])
    def test_align_columns_named_series(self, name, missing, from_data):
        index = pd.Index(["x", "y"], name="time")
        source = {
            "A": pd.Series([10.0, 20.0], index=index, name=name),
            "B": pd.Series([30.0, 40.0], index=index, name="bar"),
        }
        # An unnamed Series has column 0 in its native frame representation.
        a_column = 0 if name is None else name
        columns = pd.Index(["bar", "foo"]) if name == "foo" else pd.Index([0, "bar"])
        expected = {
            "A": pd.DataFrame({a_column: [10.0, 20.0]}, index=index).reindex(columns=columns),
            "B": pd.DataFrame({"bar": [30.0, 40.0]}, index=index).reindex(columns=columns),
        }
        if missing == "drop":
            expected = {symbol: frame.iloc[:, :0] for symbol, frame in expected.items()}

        # Exercise both the alignment owner and construction's subsequent metadata handling.
        if missing == "raise":
            with pytest.raises(ValueError, match="Symbols have mismatching columns"):
                if from_data:
                    vbt.Data.from_data(source, missing_columns=missing)
                else:
                    vbt.Data.align_columns(source, missing=missing)
        else:
            with pytest.warns(UserWarning, match="Symbols have mismatching columns"):
                if from_data:
                    data = vbt.Data.from_data(source, missing_columns=missing)
                    aligned = data.data
                else:
                    aligned = vbt.Data.align_columns(source, missing=missing)
            assert list(aligned) == ["A", "B"]
            for symbol in source:
                pd.testing.assert_frame_equal(aligned[symbol], expected[symbol])
            if from_data:
                assert data.wrapper.ndim == 2
                pd.testing.assert_index_equal(data.wrapper.columns, expected["A"].columns)
                if missing == "nan":
                    # Literal public results prevent a correct shape from hiding lost values.
                    pd.testing.assert_frame_equal(
                        data.get(a_column),
                        pd.DataFrame(
                            {"A": [10.0, 20.0], "B": [np.nan, np.nan]},
                            index=index,
                            columns=pd.Index(["A", "B"], name="symbol"),
                        ),
                    )
                else:
                    assert data.get() == ()

        # Reconstruct expectations independently of the source's values and index object.
        for symbol, values, original_name in [("A", [10.0, 20.0], name), ("B", [30.0, 40.0], "bar")]:
            pd.testing.assert_series_equal(
                source[symbol], pd.Series(values, index=pd.Index(["x", "y"], name="time"), name=original_name)
            )

    @pytest.mark.parametrize("name", ["foo", None, 0])
    def test_align_columns_series_shape_controls(self, name):
        source = {"A": pd.Series([1.0, 2.0], name=name), "B": pd.Series([3.0, 4.0], name=name)}
        # One common feature remains a Series, and the single-symbol shortcut retains identity.
        for missing in ["nan", "drop", "raise"]:
            aligned = vbt.Data.align_columns(source, missing=missing)
            for symbol in source:
                pd.testing.assert_series_equal(aligned[symbol], source[symbol])
            assert vbt.Data.align_columns({"A": source["A"]}, missing=missing)["A"] is source["A"]

    @pytest.mark.parametrize("missing", ["nan", "drop"])
    def test_align_columns_mixed_series_frame(self, missing):
        source = {
            "A": pd.Series([10.0, 20.0], name="foo"),
            "B": pd.DataFrame({"bar": [30.0, 40.0], "foo": [50.0, 60.0]}),
        }
        with pytest.warns(UserWarning, match="Symbols have mismatching columns"):
            data = vbt.Data.from_data(source, missing_columns=missing)
        columns = ["bar", "foo"] if missing == "nan" else ["foo"]
        # A DataFrame input keeps both symbols two-dimensional, even after a one-column intersection.
        assert data.wrapper.ndim == 2
        pd.testing.assert_frame_equal(
            data.data["A"], pd.DataFrame({"bar": [np.nan, np.nan], "foo": [10.0, 20.0]})[columns]
        )
        pd.testing.assert_frame_equal(data.data["B"], pd.DataFrame({"bar": [30.0, 40.0], "foo": [50.0, 60.0]})[columns])

    def test_download(self):
        pd.testing.assert_series_equal(
            MyData.download(0, shape=(5,), return_arr=True).data[0],
            pd.Series(
                [0.3745401188473625, 0.9507143064099162, 0.7319939418114051, 0.5986584841970366, 0.15601864044243652]
            ),
        )
        pd.testing.assert_frame_equal(
            MyData.download(0, shape=(5, 3), return_arr=True).data[0],
            pd.DataFrame(
                [
                    [0.3745401188473625, 0.9507143064099162, 0.7319939418114051],
                    [0.5986584841970366, 0.15601864044243652, 0.15599452033620265],
                    [0.05808361216819946, 0.8661761457749352, 0.6011150117432088],
                    [0.7080725777960455, 0.020584494295802447, 0.9699098521619943],
                    [0.8324426408004217, 0.21233911067827616, 0.18182496720710062],
                ]
            ),
        )
        index = pd.DatetimeIndex(
            [
                "2020-01-01 00:00:00",
                "2020-01-02 00:00:00",
                "2020-01-03 00:00:00",
                "2020-01-04 00:00:00",
                "2020-01-05 00:00:00",
            ],
            freq="D",
            tz=timezone.utc,
        )
        pd.testing.assert_series_equal(
            MyData.download(0, shape=(5,)).data[0],
            pd.Series(
                [0.3745401188473625, 0.9507143064099162, 0.7319939418114051, 0.5986584841970366, 0.15601864044243652],
                index=index,
            ),
        )
        pd.testing.assert_series_equal(
            MyData.download(0, shape=(5,), columns="feat0").data[0],
            pd.Series(
                [0.3745401188473625, 0.9507143064099162, 0.7319939418114051, 0.5986584841970366, 0.15601864044243652],
                index=index,
                name="feat0",
            ),
        )
        pd.testing.assert_frame_equal(
            MyData.download(0, shape=(5, 3)).data[0],
            pd.DataFrame(
                [
                    [0.3745401188473625, 0.9507143064099162, 0.7319939418114051],
                    [0.5986584841970366, 0.15601864044243652, 0.15599452033620265],
                    [0.05808361216819946, 0.8661761457749352, 0.6011150117432088],
                    [0.7080725777960455, 0.020584494295802447, 0.9699098521619943],
                    [0.8324426408004217, 0.21233911067827616, 0.18182496720710062],
                ],
                index=index,
            ),
        )
        pd.testing.assert_frame_equal(
            MyData.download(0, shape=(5, 3), columns=["feat0", "feat1", "feat2"]).data[0],
            pd.DataFrame(
                [
                    [0.3745401188473625, 0.9507143064099162, 0.7319939418114051],
                    [0.5986584841970366, 0.15601864044243652, 0.15599452033620265],
                    [0.05808361216819946, 0.8661761457749352, 0.6011150117432088],
                    [0.7080725777960455, 0.020584494295802447, 0.9699098521619943],
                    [0.8324426408004217, 0.21233911067827616, 0.18182496720710062],
                ],
                index=index,
                columns=pd.Index(["feat0", "feat1", "feat2"], dtype="object"),
            ),
        )
        pd.testing.assert_series_equal(
            MyData.download([0, 1], shape=(5,)).data[0],
            pd.Series(
                [0.3745401188473625, 0.9507143064099162, 0.7319939418114051, 0.5986584841970366, 0.15601864044243652],
                index=index,
            ),
        )
        pd.testing.assert_series_equal(
            MyData.download([0, 1], shape=(5,)).data[1],
            pd.Series(
                [1.3745401188473625, 1.9507143064099162, 1.7319939418114051, 1.5986584841970366, 1.15601864044243652],
                index=index,
            ),
        )
        pd.testing.assert_frame_equal(
            MyData.download([0, 1], shape=(5, 3)).data[0],
            pd.DataFrame(
                [
                    [0.3745401188473625, 0.9507143064099162, 0.7319939418114051],
                    [0.5986584841970366, 0.15601864044243652, 0.15599452033620265],
                    [0.05808361216819946, 0.8661761457749352, 0.6011150117432088],
                    [0.7080725777960455, 0.020584494295802447, 0.9699098521619943],
                    [0.8324426408004217, 0.21233911067827616, 0.18182496720710062],
                ],
                index=index,
            ),
        )
        pd.testing.assert_frame_equal(
            MyData.download([0, 1], shape=(5, 3)).data[1],
            pd.DataFrame(
                [
                    [1.3745401188473625, 1.9507143064099162, 1.7319939418114051],
                    [1.5986584841970366, 1.15601864044243652, 1.15599452033620265],
                    [1.05808361216819946, 1.8661761457749352, 1.6011150117432088],
                    [1.7080725777960455, 1.020584494295802447, 1.9699098521619943],
                    [1.8324426408004217, 1.21233911067827616, 1.18182496720710062],
                ],
                index=index,
            ),
        )
        index2 = pd.DatetimeIndex(
            [
                "2020-01-01 00:00:00",
                "2020-01-02 00:00:00",
                "2020-01-03 00:00:00",
                "2020-01-04 00:00:00",
                "2020-01-05 00:00:00",
            ],
            freq="D",
            tz=pytz.utc,
        ).tz_convert(pytz.timezone("Europe/Berlin"))
        pd.testing.assert_series_equal(
            MyData.download(0, shape=(5,), tz_localize="UTC", tz_convert="Europe/Berlin").data[0],
            pd.Series(
                [0.3745401188473625, 0.9507143064099162, 0.7319939418114051, 0.5986584841970366, 0.15601864044243652],
                index=index2,
            ),
        )
        index_mask = vbt.symbol_dict({0: [False, True, True, True, True], 1: [True, True, True, True, False]})
        pd.testing.assert_series_equal(
            MyData.download([0, 1], shape=(5,), index_mask=index_mask, missing_index="nan").data[0],
            pd.Series(
                [np.nan, 0.9507143064099162, 0.7319939418114051, 0.5986584841970366, 0.15601864044243652], index=index
            ),
        )
        pd.testing.assert_series_equal(
            MyData.download([0, 1], shape=(5,), index_mask=index_mask, missing_index="nan").data[1],
            pd.Series(
                [1.3745401188473625, 1.9507143064099162, 1.7319939418114051, 1.5986584841970366, np.nan], index=index
            ),
        )
        pd.testing.assert_series_equal(
            MyData.download([0, 1], shape=(5,), index_mask=index_mask, missing_index="drop").data[0],
            pd.Series([0.9507143064099162, 0.7319939418114051, 0.5986584841970366], index=index[1:4]),
        )
        pd.testing.assert_series_equal(
            MyData.download([0, 1], shape=(5,), index_mask=index_mask, missing_index="drop").data[1],
            pd.Series([1.9507143064099162, 1.7319939418114051, 1.5986584841970366], index=index[1:4]),
        )
        column_mask = vbt.symbol_dict({0: [False, True, True], 1: [True, True, False]})
        pd.testing.assert_frame_equal(
            MyData.download(
                [0, 1],
                shape=(5, 3),
                index_mask=index_mask,
                column_mask=column_mask,
                missing_index="nan",
                missing_columns="nan",
            ).data[0],
            pd.DataFrame(
                [
                    [np.nan, np.nan, np.nan],
                    [np.nan, 0.15601864044243652, 0.15599452033620265],
                    [np.nan, 0.8661761457749352, 0.6011150117432088],
                    [np.nan, 0.020584494295802447, 0.9699098521619943],
                    [np.nan, 0.21233911067827616, 0.18182496720710062],
                ],
                index=index,
            ),
        )
        pd.testing.assert_frame_equal(
            MyData.download(
                [0, 1],
                shape=(5, 3),
                index_mask=index_mask,
                column_mask=column_mask,
                missing_index="nan",
                missing_columns="nan",
            ).data[1],
            pd.DataFrame(
                [
                    [1.3745401188473625, 1.9507143064099162, np.nan],
                    [1.5986584841970366, 1.15601864044243652, np.nan],
                    [1.05808361216819946, 1.8661761457749352, np.nan],
                    [1.7080725777960455, 1.020584494295802447, np.nan],
                    [np.nan, np.nan, np.nan],
                ],
                index=index,
            ),
        )
        pd.testing.assert_frame_equal(
            MyData.download(
                [0, 1],
                shape=(5, 3),
                index_mask=index_mask,
                column_mask=column_mask,
                missing_index="drop",
                missing_columns="drop",
            ).data[0],
            pd.DataFrame(
                [[0.15601864044243652], [0.8661761457749352], [0.020584494295802447]],
                index=index[1:4],
                columns=pd.Index([1], dtype="int64"),
            ),
        )
        pd.testing.assert_frame_equal(
            MyData.download(
                [0, 1],
                shape=(5, 3),
                index_mask=index_mask,
                column_mask=column_mask,
                missing_index="drop",
                missing_columns="drop",
            ).data[1],
            pd.DataFrame(
                [[1.15601864044243652], [1.8661761457749352], [1.020584494295802447]],
                index=index[1:4],
                columns=pd.Index([1], dtype="int64"),
            ),
        )
        with pytest.raises(Exception):
            MyData.download(
                [0, 1],
                shape=(5, 3),
                index_mask=index_mask,
                column_mask=column_mask,
                missing_index="raise",
                missing_columns="nan",
            )
        with pytest.raises(Exception):
            MyData.download(
                [0, 1],
                shape=(5, 3),
                index_mask=index_mask,
                column_mask=column_mask,
                missing_index="nan",
                missing_columns="raise",
            )
        with pytest.raises(Exception):
            MyData.download(
                [0, 1],
                shape=(5, 3),
                index_mask=index_mask,
                column_mask=column_mask,
                missing_index="test",
                missing_columns="nan",
            )
        with pytest.raises(Exception):
            MyData.download(
                [0, 1],
                shape=(5, 3),
                index_mask=index_mask,
                column_mask=column_mask,
                missing_index="nan",
                missing_columns="test",
            )

    @pytest.mark.parametrize("name", ["foo", None])
    @pytest.mark.parametrize("as_frame", [False, True])
    def test_update_named_series_column_alignment(self, name, as_frame):
        updates = {
            "A": pd.Series([10.0, 20.0], index=[1, 2], name=name),
            "B": pd.Series([30.0, 40.0], index=[1, 2], name="bar"),
        }
        if as_frame:
            # An explicit None frame column differs from the native unnamed-Series column 0.
            updates = {symbol: pd.DataFrame({v.name: v.to_numpy()}, index=v.index) for symbol, v in updates.items()}

        class UpdatingData(vbt.Data):
            def update_symbol(self, symbol, **kwargs):
                return updates[symbol]

        data = UpdatingData.from_data(
            {"A": pd.Series([1.0, 2.0], name=name), "B": pd.Series([3.0, 4.0], name=name)},
            missing_columns="nan",
        )
        with pytest.warns(UserWarning, match="Symbols have mismatching columns"):
            updated = data.update()
        # Updates retain the original feature schema: A's feature survives and B's absent feature becomes NaN.
        pd.testing.assert_series_equal(updated.data["A"], pd.Series([1.0, 10.0, 20.0], name=name))
        pd.testing.assert_series_equal(updated.data["B"], pd.Series([3.0, np.nan, np.nan], name=name))
        assert updated.wrapper.ndim == 1

    @pytest.mark.parametrize(
        "new_b, expected_b",
        [
            # B has nothing new
            (pd.Series([], index=pd.DatetimeIndex([]), dtype=float), [10.0, 20.0, 30.0, np.nan]),
            # B starts later than A
            (pd.Series([31.0, 41.0], index=pd.date_range("2020-01-03", periods=2)), [10.0, 20.0, 31.0, 41.0]),
            # B returns NaN itself
            (pd.Series([np.nan], index=pd.date_range("2020-01-03", periods=1)), [10.0, 20.0, np.nan, np.nan]),
        ],
    )
    def test_update_keeps_stored_values(self, new_b, expected_b):
        index = pd.date_range("2020-01-01", periods=4)
        updates = {"A": pd.Series([2.0, 3.0, 4.0], index=index[1:]), "B": new_b}

        class UpdatingData(vbt.Data):
            def update_symbol(self, symbol, **kwargs):
                return updates[symbol]

        data = UpdatingData.from_data(
            {"A": pd.Series([1.0, 2.0, 3.0], index=index[:3]), "B": pd.Series([10.0, 20.0, 30.0], index=index[:3])}
        )
        with pytest.warns(UserWarning, match="Symbols have mismatching index"):
            updated = data.update()
        pd.testing.assert_series_equal(updated.data["A"], pd.Series([1.0, 2.0, 3.0, 4.0], index=index))
        pd.testing.assert_series_equal(updated.data["B"], pd.Series(expected_b, index=index))

    @pytest.mark.parametrize(
        "columns, expected",
        [
            (pd.Index([None, 0], dtype=object), 10.0),
            (pd.Index([0]), 99.0),
            (pd.MultiIndex.from_tuples([(0, "feature")]), None),
        ],
    )
    def test_update_unnamed_series_frame_columns(self, columns, expected):
        class UpdatingData(vbt.Data):
            def update_symbol(self, symbol, **kwargs):
                values = [[10.0, 99.0]] if len(columns) == 2 else [[99.0]]
                return pd.DataFrame(values, index=[1], columns=columns)

        data = UpdatingData.from_data({"A": pd.Series([1.0, 2.0])})
        # Prefer an actual None label, otherwise use exact column 0 rather than a MultiIndex prefix.
        if expected is None:
            with pytest.raises(KeyError):
                data.update()
        else:
            pd.testing.assert_series_equal(data.update().data["A"], pd.Series([1.0, expected]))

    @pytest.mark.parametrize("as_series_update", [False, True])
    def test_update_missing_columns_nan(self, as_series_update):
        init_idx = pd.date_range("2020-01-01", periods=2, tz="UTC")
        upd_idx = pd.date_range("2020-01-03", periods=1, tz="UTC")
        full_idx = pd.date_range("2020-01-01", periods=3, tz="UTC")

        class UpdatingData(vbt.Data):
            @classmethod
            def download_symbol(cls, symbol, **kwargs):
                if symbol == "A":
                    return pd.DataFrame({"Open": [1.0, 2.0], "Close": [1.5, 2.5]}, index=init_idx)
                return pd.DataFrame({"Close": [10.0, 20.0]}, index=init_idx)

            def update_symbol(self, symbol, **kwargs):
                val = 3.5 if symbol == "A" else 30.0
                if as_series_update:
                    return pd.Series([val], index=upd_idx, name="Close")
                return pd.DataFrame({"Close": [val]}, index=upd_idx)

        with pytest.warns(UserWarning, match="Symbols have mismatching columns"):
            data = UpdatingData.download(["A", "B"], missing_columns="nan")

        updated = data.update()
        pd.testing.assert_frame_equal(
            updated.data["A"],
            pd.DataFrame({"Close": [1.5, 2.5, 3.5], "Open": [1.0, 2.0, np.nan]}, index=full_idx),
        )
        pd.testing.assert_frame_equal(
            updated.data["B"],
            pd.DataFrame({"Close": [10.0, 20.0, 30.0], "Open": [np.nan, np.nan, np.nan]}, index=full_idx),
        )
        pd.testing.assert_index_equal(updated.wrapper.columns, pd.Index(["Close", "Open"]))

    def test_update_missing_columns_nan_series_and_single_symbol(self):
        class SingleFrameData(vbt.Data):
            def update_symbol(self, symbol, **kwargs):
                return pd.DataFrame({"Close": [3.5]}, index=[2])

        frame_data = SingleFrameData.from_data(
            {"A": pd.DataFrame({"Open": [1.0, 2.0], "Close": [1.5, 2.5]}, index=[0, 1])},
            missing_columns="nan",
        )
        updated_frame = frame_data.update()
        pd.testing.assert_frame_equal(
            updated_frame.data["A"],
            pd.DataFrame({"Open": [1.0, 2.0, np.nan], "Close": [1.5, 2.5, 3.5]}, index=[0, 1, 2]),
        )

        class MissingSeriesColData(vbt.Data):
            def update_symbol(self, symbol, **kwargs):
                return pd.DataFrame({"Other": [3.5]}, index=[2])

        sr_data = MissingSeriesColData.from_data(
            {"A": pd.Series([1.0, 2.0], index=[0, 1], name="Close")},
            missing_columns="nan",
        )
        updated_sr = sr_data.update()
        pd.testing.assert_series_equal(
            updated_sr.data["A"],
            pd.Series([1.0, 2.0, np.nan], index=[0, 1, 2], name="Close"),
        )

    def test_update_missing_columns_drop_and_raise(self):
        init_idx = pd.date_range("2020-01-01", periods=2, tz="UTC")
        upd_idx = pd.date_range("2020-01-03", periods=1, tz="UTC")
        full_idx = pd.date_range("2020-01-01", periods=3, tz="UTC")

        class DropData(vbt.Data):
            @classmethod
            def download_symbol(cls, symbol, **kwargs):
                if symbol == "A":
                    return pd.DataFrame({"Open": [1.0, 2.0], "Close": [1.5, 2.5]}, index=init_idx)
                return pd.DataFrame({"Close": [10.0, 20.0]}, index=init_idx)

            def update_symbol(self, symbol, **kwargs):
                return pd.DataFrame({"Close": [3.5 if symbol == "A" else 30.0]}, index=upd_idx)

        with pytest.warns(UserWarning, match="Symbols have mismatching columns"):
            drop_data = DropData.download(["A", "B"], missing_columns="drop")
        updated_drop = drop_data.update()
        pd.testing.assert_frame_equal(
            updated_drop.data["A"], pd.DataFrame({"Close": [1.5, 2.5, 3.5]}, index=full_idx)
        )
        pd.testing.assert_frame_equal(
            updated_drop.data["B"], pd.DataFrame({"Close": [10.0, 20.0, 30.0]}, index=full_idx)
        )

        class MissingInUpdateData(vbt.Data):
            def update_symbol(self, symbol, **kwargs):
                return pd.DataFrame({"Close": [3.5 if symbol == "A" else 30.0]}, index=upd_idx)

        base_frames = {
            "A": pd.DataFrame({"Open": [1.0, 2.0], "Close": [1.5, 2.5]}, index=init_idx),
            "B": pd.DataFrame({"Open": [9.0, 19.0], "Close": [10.0, 20.0]}, index=init_idx),
        }
        for missing in ["drop", "raise"]:
            data = MissingInUpdateData.from_data(base_frames, missing_columns=missing)
            with pytest.raises(KeyError):
                data.update()

        class MismatchInUpdateData(vbt.Data):
            def update_symbol(self, symbol, **kwargs):
                if symbol == "A":
                    return pd.DataFrame({"Open": [3.0], "Close": [3.5]}, index=upd_idx)
                return pd.DataFrame({"Close": [30.0]}, index=upd_idx)

        raise_data = MismatchInUpdateData.from_data(base_frames, missing_columns="raise")
        with pytest.raises(ValueError, match="Symbols have mismatching columns"):
            raise_data.update()

    def test_update(self):
        pd.testing.assert_series_equal(
            MyData.download(0, shape=(5,), return_arr=True).update().data[0],
            pd.Series(
                [0.3745401188473625, 0.9507143064099162, 0.7319939418114051, 0.5986584841970366, 0.11505456638977896]
            ),
        )
        pd.testing.assert_series_equal(
            MyData.download(0, shape=(5,), return_arr=True).update(n=2).data[0],
            pd.Series(
                [
                    0.3745401188473625,
                    0.9507143064099162,
                    0.7319939418114051,
                    0.5986584841970366,
                    0.11505456638977896,
                    0.6090665392794814,
                ]
            ),
        )
        pd.testing.assert_frame_equal(
            MyData.download(0, shape=(5, 3), return_arr=True).update().data[0],
            pd.DataFrame(
                [
                    [0.3745401188473625, 0.9507143064099162, 0.7319939418114051],
                    [0.5986584841970366, 0.15601864044243652, 0.15599452033620265],
                    [0.05808361216819946, 0.8661761457749352, 0.6011150117432088],
                    [0.7080725777960455, 0.020584494295802447, 0.9699098521619943],
                    [0.11505456638977896, 0.6090665392794814, 0.13339096418598828],
                ]
            ),
        )
        pd.testing.assert_frame_equal(
            MyData.download(0, shape=(5, 3), return_arr=True).update(n=2).data[0],
            pd.DataFrame(
                [
                    [0.3745401188473625, 0.9507143064099162, 0.7319939418114051],
                    [0.5986584841970366, 0.15601864044243652, 0.15599452033620265],
                    [0.05808361216819946, 0.8661761457749352, 0.6011150117432088],
                    [0.7080725777960455, 0.020584494295802447, 0.9699098521619943],
                    [0.11505456638977896, 0.6090665392794814, 0.13339096418598828],
                    [0.24058961996534878, 0.3271390558111398, 0.8591374909485977],
                ]
            ),
        )
        index = pd.DatetimeIndex(
            [
                "2020-01-01 00:00:00",
                "2020-01-02 00:00:00",
                "2020-01-03 00:00:00",
                "2020-01-04 00:00:00",
                "2020-01-05 00:00:00",
            ],
            freq="D",
            tz=timezone.utc,
        )
        pd.testing.assert_series_equal(
            MyData.download(0, shape=(5,)).update().data[0],
            pd.Series(
                [0.3745401188473625, 0.9507143064099162, 0.7319939418114051, 0.5986584841970366, 0.11505456638977896],
                index=index,
            ),
        )
        updated_index = pd.DatetimeIndex(
            [
                "2020-01-01 00:00:00",
                "2020-01-02 00:00:00",
                "2020-01-03 00:00:00",
                "2020-01-04 00:00:00",
                "2020-01-05 00:00:00",
                "2020-01-06 00:00:00",
            ],
            freq="D",
            tz=timezone.utc,
        )
        pd.testing.assert_series_equal(
            MyData.download(0, shape=(5,)).update(n=2).data[0],
            pd.Series(
                [
                    0.3745401188473625,
                    0.9507143064099162,
                    0.7319939418114051,
                    0.5986584841970366,
                    0.11505456638977896,
                    0.6090665392794814,
                ],
                index=updated_index,
            ),
        )
        index2 = pd.DatetimeIndex(
            [
                "2020-01-01 00:00:00",
                "2020-01-02 00:00:00",
                "2020-01-03 00:00:00",
                "2020-01-04 00:00:00",
                "2020-01-05 00:00:00",
            ],
            freq="D",
            tz=pytz.utc,
        ).tz_convert(pytz.timezone("Europe/Berlin"))
        pd.testing.assert_series_equal(
            MyData.download(0, shape=(5,), tz_localize="UTC", tz_convert="Europe/Berlin")
            .update(tz_localize=None)
            .data[0],
            pd.Series(
                [0.3745401188473625, 0.9507143064099162, 0.7319939418114051, 0.5986584841970366, 0.11505456638977896],
                index=index2,
            ),
        )
        index_mask = vbt.symbol_dict({0: [False, True, True, True, True], 1: [True, True, True, True, False]})
        update_index_mask = vbt.symbol_dict({0: [True], 1: [False]})
        pd.testing.assert_series_equal(
            MyData.download([0, 1], shape=(5,), index_mask=index_mask, missing_index="nan")
            .update(index_mask=update_index_mask)
            .data[0],
            pd.Series(
                [np.nan, 0.9507143064099162, 0.7319939418114051, 0.5986584841970366, 0.11505456638977896], index=index
            ),
        )
        pd.testing.assert_series_equal(
            MyData.download([0, 1], shape=(5,), index_mask=index_mask, missing_index="nan")
            .update(index_mask=update_index_mask)
            .data[1],
            pd.Series(
                [1.3745401188473625, 1.9507143064099162, 1.7319939418114051, 1.5986584841970366, np.nan], index=index
            ),
        )
        update_index_mask2 = vbt.symbol_dict({0: [True, False], 1: [False, True]})
        pd.testing.assert_series_equal(
            MyData.download([0, 1], shape=(5,), index_mask=index_mask, missing_index="nan")
            .update(n=2, index_mask=update_index_mask2)
            .data[0],
            pd.Series(
                [np.nan, 0.9507143064099162, 0.7319939418114051, 0.5986584841970366, 0.11505456638977896, np.nan],
                index=updated_index,
            ),
        )
        pd.testing.assert_series_equal(
            MyData.download([0, 1], shape=(5,), index_mask=index_mask, missing_index="nan")
            .update(n=2, index_mask=update_index_mask2)
            .data[1],
            pd.Series(
                [
                    1.3745401188473625,
                    1.9507143064099162,
                    1.7319939418114051,
                    1.5986584841970366,
                    np.nan,
                    1.6090665392794814,
                ],
                index=updated_index,
            ),
        )
        pd.testing.assert_series_equal(
            MyData.download([0, 1], shape=(5,), index_mask=index_mask, missing_index="drop")
            .update(index_mask=update_index_mask)
            .data[0],
            pd.Series([0.9507143064099162, 0.7319939418114051, 0.5986584841970366], index=index[1:4]),
        )
        pd.testing.assert_series_equal(
            MyData.download([0, 1], shape=(5,), index_mask=index_mask, missing_index="drop")
            .update(index_mask=update_index_mask)
            .data[1],
            pd.Series([1.9507143064099162, 1.7319939418114051, 1.5986584841970366], index=index[1:4]),
        )
        pd.testing.assert_series_equal(
            MyData.download([0, 1], shape=(5,), index_mask=index_mask, missing_index="drop")
            .update(n=2, index_mask=update_index_mask2)
            .data[0],
            pd.Series([0.9507143064099162, 0.7319939418114051, 0.5986584841970366], index=index[1:4]),
        )
        pd.testing.assert_series_equal(
            MyData.download([0, 1], shape=(5,), index_mask=index_mask, missing_index="drop")
            .update(n=2, index_mask=update_index_mask2)
            .data[1],
            pd.Series([1.9507143064099162, 1.7319939418114051, 1.5986584841970366], index=index[1:4]),
        )
        column_mask = vbt.symbol_dict({0: [False, True, True], 1: [True, True, False]})
        pd.testing.assert_frame_equal(
            MyData.download(
                [0, 1],
                shape=(5, 3),
                index_mask=index_mask,
                column_mask=column_mask,
                missing_index="nan",
                missing_columns="nan",
            )
            .update(index_mask=update_index_mask)
            .data[0],
            pd.DataFrame(
                [
                    [np.nan, np.nan, np.nan],
                    [np.nan, 0.15601864044243652, 0.15599452033620265],
                    [np.nan, 0.8661761457749352, 0.6011150117432088],
                    [np.nan, 0.020584494295802447, 0.9699098521619943],
                    [np.nan, 0.6090665392794814, 0.13339096418598828],
                ],
                index=index,
            ),
        )
        pd.testing.assert_frame_equal(
            MyData.download(
                [0, 1],
                shape=(5, 3),
                index_mask=index_mask,
                column_mask=column_mask,
                missing_index="nan",
                missing_columns="nan",
            )
            .update(index_mask=update_index_mask)
            .data[1],
            pd.DataFrame(
                [
                    [1.3745401188473625, 1.9507143064099162, np.nan],
                    [1.5986584841970366, 1.15601864044243652, np.nan],
                    [1.05808361216819946, 1.8661761457749352, np.nan],
                    [1.7080725777960455, 1.020584494295802447, np.nan],
                    [np.nan, np.nan, np.nan],
                ],
                index=index,
            ),
        )
        pd.testing.assert_frame_equal(
            MyData.download(
                [0, 1],
                shape=(5, 3),
                index_mask=index_mask,
                column_mask=column_mask,
                missing_index="nan",
                missing_columns="nan",
            )
            .update(n=2, index_mask=update_index_mask2)
            .data[0],
            pd.DataFrame(
                [
                    [np.nan, np.nan, np.nan],
                    [np.nan, 0.15601864044243652, 0.15599452033620265],
                    [np.nan, 0.8661761457749352, 0.6011150117432088],
                    [np.nan, 0.020584494295802447, 0.9699098521619943],
                    [np.nan, 0.6090665392794814, 0.13339096418598828],
                    [np.nan, np.nan, np.nan],
                ],
                index=updated_index,
            ),
        )
        pd.testing.assert_frame_equal(
            MyData.download(
                [0, 1],
                shape=(5, 3),
                index_mask=index_mask,
                column_mask=column_mask,
                missing_index="nan",
                missing_columns="nan",
            )
            .update(n=2, index_mask=update_index_mask2)
            .data[1],
            pd.DataFrame(
                [
                    [1.3745401188473625, 1.9507143064099162, np.nan],
                    [1.5986584841970366, 1.15601864044243652, np.nan],
                    [1.05808361216819946, 1.8661761457749352, np.nan],
                    [1.7080725777960455, 1.020584494295802447, np.nan],
                    [np.nan, np.nan, np.nan],
                    [1.2405896199653488, 1.3271390558111398, np.nan],
                ],
                index=updated_index,
            ),
        )
        pd.testing.assert_frame_equal(
            MyData.download(
                [0, 1],
                shape=(5, 3),
                index_mask=index_mask,
                column_mask=column_mask,
                missing_index="drop",
                missing_columns="drop",
            )
            .update(index_mask=update_index_mask)
            .data[0],
            pd.DataFrame(
                [[0.15601864044243652], [0.8661761457749352], [0.020584494295802447]],
                index=index[1:4],
                columns=pd.Index([1], dtype="int64"),
            ),
        )
        pd.testing.assert_frame_equal(
            MyData.download(
                [0, 1],
                shape=(5, 3),
                index_mask=index_mask,
                column_mask=column_mask,
                missing_index="drop",
                missing_columns="drop",
            )
            .update(index_mask=update_index_mask)
            .data[1],
            pd.DataFrame(
                [[1.15601864044243652], [1.8661761457749352], [1.020584494295802447]],
                index=index[1:4],
                columns=pd.Index([1], dtype="int64"),
            ),
        )
        pd.testing.assert_frame_equal(
            MyData.download(
                [0, 1],
                shape=(5, 3),
                index_mask=index_mask,
                column_mask=column_mask,
                missing_index="drop",
                missing_columns="drop",
            )
            .update(n=2, index_mask=update_index_mask2)
            .data[0],
            pd.DataFrame(
                [[0.15601864044243652], [0.8661761457749352], [0.020584494295802447]],
                index=index[1:4],
                columns=pd.Index([1], dtype="int64"),
            ),
        )
        pd.testing.assert_frame_equal(
            MyData.download(
                [0, 1],
                shape=(5, 3),
                index_mask=index_mask,
                column_mask=column_mask,
                missing_index="drop",
                missing_columns="drop",
            )
            .update(n=2, index_mask=update_index_mask2)
            .data[1],
            pd.DataFrame(
                [[1.15601864044243652], [1.8661761457749352], [1.020584494295802447]],
                index=index[1:4],
                columns=pd.Index([1], dtype="int64"),
            ),
        )

    @pytest.mark.parametrize("as_frame", [False, True])
    @pytest.mark.parametrize(
        "values,dtype,expected_dtype",
        [
            ([1704067200000000001, 1704067200000000003], "int64", "int64"),
            ([2**64 - 3, 2**64 - 1], "uint64", "uint64"),
            ([1, 2], "int16", "int16"),
            ([1.5, np.nan], "float32", "float32"),
            ([1.5, np.nan], "float64", "float64"),
            ([np.nan, np.nan], "float64", "float64"),
            ([True, False], "bool", "bool"),
            ([2**53 + 1, 2**53 + 3], object, "int64"),
            (["a", pd.NA], "string", "string"),
            ([2**53 + 1, pd.NA], "Int64", "Int64"),
            ([True, pd.NA], "boolean", "boolean"),
            ([pd.Timestamp("2024-01-01"), pd.NaT], "datetime64[ns]", "datetime64[ns]"),
            ([pd.Timestamp("2024-01-01", tz="UTC"), pd.NaT], "datetime64[ns, UTC]", "datetime64[ns, UTC]"),
            ([pd.Timedelta(1, "ns"), pd.NaT], "timedelta64[ns]", "timedelta64[ns]"),
            (["a", "b"], "category", "category"),
            ([], "int64", "int64"),
        ],
    )
    def test_concat_single_symbol_values(self, values, dtype, expected_dtype, as_frame):
        # Derive the expected values independently, including the retained object inference.
        index = pd.Index(["tick1", "tick2"][: len(values)], name="tick")
        source = pd.Series(values, index=index, name="feature", dtype=dtype)
        data = vbt.Data.from_data({"A": source.to_frame() if as_frame else source})
        result = data.concat()["feature"]
        expected = pd.Series(values, index=index, name="A", dtype=expected_dtype)
        assert result.dtype == expected.dtype
        pd.testing.assert_series_equal(result, expected, check_exact=True)
        pd.testing.assert_series_equal(source, pd.Series(values, index=index, name="feature", dtype=dtype))

    @pytest.mark.parametrize("as_frame", [False, True])
    @pytest.mark.parametrize("infer_string", [False, True])
    def test_concat_single_symbol_inference(self, as_frame, infer_string):
        # Preserve pandas' final object inference under either supported string-inference setting.
        with pd.option_context("future.infer_string", infer_string):
            source = pd.Series(["a", None], name="feature", dtype=object)
            data = vbt.Data.from_data({"A": source.to_frame() if as_frame else source})
            result = data.concat()["feature"]
            expected = pd.Series(["a", None], name="A", dtype="str" if infer_string else object)
            assert result.dtype == expected.dtype
            pd.testing.assert_series_equal(result, expected)

    @pytest.mark.parametrize("as_frame", [False, True])
    @pytest.mark.parametrize("symbol,feature", [(None, "id"), (("venue", "A"), ("feed", "id")), ("A", None)])
    def test_concat_single_symbol_labels(self, symbol, feature, as_frame):
        # An explicit None symbol must replace the feature name, rather than inherit it.
        index = pd.MultiIndex.from_tuples([("day1", 1), ("day1", 2)], names=["day", "tick"])
        source = pd.Series([3, 4], index=index, name=feature)
        data = vbt.Data.from_data({symbol: source.to_frame(name=feature) if as_frame else source})
        result = data.concat(level_name="instrument")
        assert list(result) == [feature]
        pd.testing.assert_series_equal(result[feature], pd.Series([3, 4], index=index, name=symbol))

    @pytest.mark.parametrize("as_frame", [False, True])
    @pytest.mark.parametrize("dtype", ["int64", "Int64"])
    def test_concat_single_symbol_ownership(self, as_frame, dtype):
        source = pd.Series([2**53 + 1, 2**53 + 3], name="id", dtype=dtype)
        data = vbt.Data.from_data({"A": source.to_frame() if as_frame else source})
        result = data.concat()["id"]
        stored = data.data["A"]["id"] if as_frame else data.data["A"]

        # Array-level writes also detect shared buffers that pandas copy-on-write could hide.
        result.array[0] = 7
        pd.testing.assert_series_equal(stored, pd.Series([2**53 + 1, 2**53 + 3], name="id", dtype=dtype))
        stored.array[1] = 9
        pd.testing.assert_series_equal(result, pd.Series([7, 2**53 + 3], name="A", dtype=dtype))

    @pytest.mark.parametrize("as_frame", [False, True])
    def test_concat_single_symbol_export(self, as_frame):
        # Neighboring nanosecond timestamps must remain distinct in an actual CSV export.
        index = pd.Index(["tick1", "tick2"], name="tick")
        source = pd.Series([1704067200000000001, 1704067200000000003], index=index, name="EventTime")
        payload = source.to_frame() if as_frame else source
        data = vbt.Data.from_data({"A": payload})
        result = data.concat()["EventTime"]
        assert [int(value) for value in result] == [1704067200000000001, 1704067200000000003]
        assert result.nunique() == 2
        # Keep the exact CSV oracle independent of the platform's default line ending.
        assert result.to_csv(lineterminator="\n") == "tick,A\ntick1,1704067200000000001\ntick2,1704067200000000003\n"
        if as_frame:
            pd.testing.assert_frame_equal(data.get(), payload)
        else:
            pd.testing.assert_series_equal(data.get(), payload)

    @pytest.mark.parametrize("series_name", [None, "close"])
    @pytest.mark.parametrize(
        "symbols",
        [
            [("BTC", "USDT"), ("ETH", "USDT")],
            [("BTC", "USDT"), ("ETH", "USDT", "PERP")],
            [("BTC", "USDT"), "ETH"],
        ],
    )
    def test_concat_and_get_tuple_symbols_series(self, series_name, symbols):
        index = pd.date_range("2021-01-01", periods=3, tz="UTC")
        s1 = pd.Series([1.0, 2.0, 3.0], index=index, name=series_name)
        s2 = pd.Series([4.0, 5.0, 6.0], index=index, name=series_name)
        data = vbt.Data.from_data({symbols[0]: s1, symbols[1]: s2})

        expected_columns = pd.Index(symbols, name="symbol", tupleize_cols=False)
        expected = pd.DataFrame([[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]], index=index, columns=expected_columns)

        concat_data = data.concat()
        assert list(concat_data) == [series_name]
        assert not isinstance(concat_data[series_name].columns, pd.MultiIndex)
        pd.testing.assert_frame_equal(concat_data[series_name], expected)
        pd.testing.assert_frame_equal(data.get(), expected)
        pd.testing.assert_series_equal(
            data.get(symbols[0]),
            pd.Series([1.0, 2.0, 3.0], index=index, name=symbols[0]),
        )
        pd.testing.assert_frame_equal(data.get(symbols), expected)

        custom = data.concat(level_name="pair")[series_name]
        assert custom.columns.name == "pair"
        pd.testing.assert_frame_equal(
            custom,
            pd.DataFrame(
                [[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]],
                index=index,
                columns=pd.Index(symbols, name="pair", tupleize_cols=False),
            ),
        )

    def test_concat_and_get_tuple_symbols_frame(self):
        index = pd.date_range("2021-01-01", periods=3, tz="UTC")
        symbols = [("BTC", "USDT"), ("ETH", "USDT")]
        df1 = pd.DataFrame({"Open": [1.0, 2.0, 3.0], "Close": [1.5, 2.5, 3.5]}, index=index)
        df2 = pd.DataFrame({"Open": [4.0, 5.0, 6.0], "Close": [4.5, 5.5, 6.5]}, index=index)
        data = vbt.Data.from_data({symbols[0]: df1, symbols[1]: df2})

        expected_columns = pd.Index(symbols, name="symbol", tupleize_cols=False)
        expected_open = pd.DataFrame([[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]], index=index, columns=expected_columns)
        expected_close = pd.DataFrame([[1.5, 4.5], [2.5, 5.5], [3.5, 6.5]], index=index, columns=expected_columns)

        concat_data = data.concat()
        assert list(concat_data) == ["Open", "Close"]
        for frame in concat_data.values():
            assert not isinstance(frame.columns, pd.MultiIndex)
        pd.testing.assert_frame_equal(concat_data["Open"], expected_open)
        pd.testing.assert_frame_equal(concat_data["Close"], expected_close)

        got_open, got_close = data.get()
        pd.testing.assert_frame_equal(got_open, expected_open)
        pd.testing.assert_frame_equal(got_close, expected_close)
        pd.testing.assert_frame_equal(data.get("Close"), expected_close)
        got_list_open, got_list_close = data.get(["Open", "Close"])
        pd.testing.assert_frame_equal(got_list_open, expected_open)
        pd.testing.assert_frame_equal(got_list_close, expected_close)

    def test_concat(self):
        index = pd.DatetimeIndex(
            [
                "2020-01-01 00:00:00",
                "2020-01-02 00:00:00",
                "2020-01-03 00:00:00",
                "2020-01-04 00:00:00",
                "2020-01-05 00:00:00",
            ],
            freq="D",
            tz=timezone.utc,
        )
        pd.testing.assert_series_equal(
            MyData.download(0, shape=(5,), columns="feat0").concat()["feat0"],
            pd.Series(
                [0.3745401188473625, 0.9507143064099162, 0.7319939418114051, 0.5986584841970366, 0.15601864044243652],
                index=index,
                name=0,
            ),
        )
        pd.testing.assert_frame_equal(
            MyData.download([0, 1], shape=(5,), columns="feat0").concat()["feat0"],
            pd.DataFrame(
                [
                    [0.3745401188473625, 1.3745401188473625],
                    [0.9507143064099162, 1.9507143064099162],
                    [0.7319939418114051, 1.7319939418114051],
                    [0.5986584841970366, 1.5986584841970366],
                    [0.15601864044243652, 1.15601864044243652],
                ],
                index=index,
                columns=pd.Index([0, 1], dtype="int64", name="symbol"),
            ),
        )
        pd.testing.assert_series_equal(
            MyData.download(0, shape=(5, 3), columns=["feat0", "feat1", "feat2"]).concat()["feat0"],
            pd.Series(
                [0.3745401188473625, 0.5986584841970366, 0.05808361216819946, 0.7080725777960455, 0.8324426408004217],
                index=index,
                name=0,
            ),
        )
        pd.testing.assert_series_equal(
            MyData.download(0, shape=(5, 3), columns=["feat0", "feat1", "feat2"]).concat()["feat1"],
            pd.Series(
                [
                    0.9507143064099162,
                    0.15601864044243652,
                    0.8661761457749352,
                    0.020584494295802447,
                    0.21233911067827616,
                ],
                index=index,
                name=0,
            ),
        )
        pd.testing.assert_series_equal(
            MyData.download(0, shape=(5, 3), columns=["feat0", "feat1", "feat2"]).concat()["feat2"],
            pd.Series(
                [0.7319939418114051, 0.15599452033620265, 0.6011150117432088, 0.9699098521619943, 0.18182496720710062],
                index=index,
                name=0,
            ),
        )
        pd.testing.assert_frame_equal(
            MyData.download([0, 1], shape=(5, 3), columns=["feat0", "feat1", "feat2"]).concat()["feat0"],
            pd.DataFrame(
                [
                    [0.3745401188473625, 1.3745401188473625],
                    [0.5986584841970366, 1.5986584841970366],
                    [0.05808361216819946, 1.05808361216819946],
                    [0.7080725777960455, 1.7080725777960455],
                    [0.8324426408004217, 1.8324426408004217],
                ],
                index=index,
                columns=pd.Index([0, 1], dtype="int64", name="symbol"),
            ),
        )
        pd.testing.assert_frame_equal(
            MyData.download([0, 1], shape=(5, 3), columns=["feat0", "feat1", "feat2"]).concat()["feat1"],
            pd.DataFrame(
                [
                    [0.9507143064099162, 1.9507143064099162],
                    [0.15601864044243652, 1.15601864044243652],
                    [0.8661761457749352, 1.8661761457749352],
                    [0.020584494295802447, 1.020584494295802447],
                    [0.21233911067827616, 1.21233911067827616],
                ],
                index=index,
                columns=pd.Index([0, 1], dtype="int64", name="symbol"),
            ),
        )
        pd.testing.assert_frame_equal(
            MyData.download([0, 1], shape=(5, 3), columns=["feat0", "feat1", "feat2"]).concat()["feat2"],
            pd.DataFrame(
                [
                    [0.7319939418114051, 1.7319939418114051],
                    [0.15599452033620265, 1.15599452033620265],
                    [0.6011150117432088, 1.6011150117432088],
                    [0.9699098521619943, 1.9699098521619943],
                    [0.18182496720710062, 1.18182496720710062],
                ],
                index=index,
                columns=pd.Index([0, 1], dtype="int64", name="symbol"),
            ),
        )

    def test_get(self):
        index = pd.DatetimeIndex(
            [
                "2020-01-01 00:00:00",
                "2020-01-02 00:00:00",
                "2020-01-03 00:00:00",
                "2020-01-04 00:00:00",
                "2020-01-05 00:00:00",
            ],
            freq="D",
            tz=timezone.utc,
        )
        pd.testing.assert_series_equal(
            MyData.download(0, shape=(5,), columns="feat0").get(),
            pd.Series(
                [0.3745401188473625, 0.9507143064099162, 0.7319939418114051, 0.5986584841970366, 0.15601864044243652],
                index=index,
                name="feat0",
            ),
        )
        pd.testing.assert_frame_equal(
            MyData.download(0, shape=(5, 3), columns=["feat0", "feat1", "feat2"]).get(),
            pd.DataFrame(
                [
                    [0.3745401188473625, 0.9507143064099162, 0.7319939418114051],
                    [0.5986584841970366, 0.15601864044243652, 0.15599452033620265],
                    [0.05808361216819946, 0.8661761457749352, 0.6011150117432088],
                    [0.7080725777960455, 0.020584494295802447, 0.9699098521619943],
                    [0.8324426408004217, 0.21233911067827616, 0.18182496720710062],
                ],
                index=index,
                columns=pd.Index(["feat0", "feat1", "feat2"], dtype="object"),
            ),
        )
        pd.testing.assert_series_equal(
            MyData.download(0, shape=(5, 3), columns=["feat0", "feat1", "feat2"]).get("feat0"),
            pd.Series(
                [0.3745401188473625, 0.5986584841970366, 0.05808361216819946, 0.7080725777960455, 0.8324426408004217],
                index=index,
                name="feat0",
            ),
        )
        pd.testing.assert_frame_equal(
            MyData.download([0, 1], shape=(5,), columns="feat0").get(),
            pd.DataFrame(
                [
                    [0.3745401188473625, 1.3745401188473625],
                    [0.9507143064099162, 1.9507143064099162],
                    [0.7319939418114051, 1.7319939418114051],
                    [0.5986584841970366, 1.5986584841970366],
                    [0.15601864044243652, 1.15601864044243652],
                ],
                index=index,
                columns=pd.Index([0, 1], dtype="int64", name="symbol"),
            ),
        )

        class UnnamedSeriesData(vbt.Data):
            @classmethod
            def download_symbol(cls, symbol):
                return pd.Series(
                    [1.0, 2.0, 3.0],
                    index=pd.date_range("2021-01-01", "2021-01-03"),
                )

        pd.testing.assert_series_equal(
            UnnamedSeriesData.download(["RANDNX1", "RANDNX2"]).get(column="RANDNX1"),
            pd.Series(
                [1.0, 2.0, 3.0],
                index=pd.DatetimeIndex(
                    ["2021-01-01 00:00:00", "2021-01-02 00:00:00", "2021-01-03 00:00:00"],
                    freq="D",
                    tz=timezone.utc,
                ),
                name="RANDNX1",
            ),
        )
        pd.testing.assert_frame_equal(
            MyData.download([0, 1], shape=(5, 3), columns=["feat0", "feat1", "feat2"]).get("feat0"),
            pd.DataFrame(
                [
                    [0.3745401188473625, 1.3745401188473625],
                    [0.5986584841970366, 1.5986584841970366],
                    [0.05808361216819946, 1.05808361216819946],
                    [0.7080725777960455, 1.7080725777960455],
                    [0.8324426408004217, 1.8324426408004217],
                ],
                index=index,
                columns=pd.Index([0, 1], dtype="int64", name="symbol"),
            ),
        )
        pd.testing.assert_frame_equal(
            MyData.download([0, 1], shape=(5, 3), columns=["feat0", "feat1", "feat2"]).get(["feat0", "feat1"])[0],
            pd.DataFrame(
                [
                    [0.3745401188473625, 1.3745401188473625],
                    [0.5986584841970366, 1.5986584841970366],
                    [0.05808361216819946, 1.05808361216819946],
                    [0.7080725777960455, 1.7080725777960455],
                    [0.8324426408004217, 1.8324426408004217],
                ],
                index=index,
                columns=pd.Index([0, 1], dtype="int64", name="symbol"),
            ),
        )
        pd.testing.assert_frame_equal(
            MyData.download([0, 1], shape=(5, 3), columns=["feat0", "feat1", "feat2"]).get()[0],
            pd.DataFrame(
                [
                    [0.3745401188473625, 1.3745401188473625],
                    [0.5986584841970366, 1.5986584841970366],
                    [0.05808361216819946, 1.05808361216819946],
                    [0.7080725777960455, 1.7080725777960455],
                    [0.8324426408004217, 1.8324426408004217],
                ],
                index=index,
                columns=pd.Index([0, 1], dtype="int64", name="symbol"),
            ),
        )

    def test_indexing(self):
        assert (
            MyData.download([0, 1], shape=(5,), columns="feat0").iloc[:3].wrapper
            == MyData.download([0, 1], shape=(3,), columns="feat0").wrapper
        )
        assert (
            MyData.download([0, 1], shape=(5, 3), columns=["feat0", "feat1", "feat2"]).iloc[:3].wrapper
            == MyData.download([0, 1], shape=(3, 3), columns=["feat0", "feat1", "feat2"]).wrapper
        )
        assert (
            MyData.download([0, 1], shape=(5, 3), columns=["feat0", "feat1", "feat2"])["feat0"].wrapper
            == MyData.download([0, 1], shape=(5,), columns="feat0").wrapper
        )
        assert (
            MyData.download([0, 1], shape=(5, 3), columns=["feat0", "feat1", "feat2"])[["feat0"]].wrapper
            == MyData.download([0, 1], shape=(5, 1), columns=["feat0"]).wrapper
        )

    def test_stats(self):
        index_mask = vbt.symbol_dict({0: [False, True, True, True, True], 1: [True, True, True, True, False]})
        column_mask = vbt.symbol_dict({0: [False, True, True], 1: [True, True, False]})
        data = MyData.download(
            [0, 1],
            shape=(5, 3),
            index_mask=index_mask,
            column_mask=column_mask,
            missing_index="nan",
            missing_columns="nan",
            columns=["feat0", "feat1", "feat2"],
        )

        stats_index = pd.Index(
            ["Start", "End", "Period", "Total Symbols", "Null Counts: 0", "Null Counts: 1"], dtype="object"
        )
        pd.testing.assert_series_equal(
            data.stats(),
            pd.Series(
                [
                    pd.Timestamp("2020-01-01 00:00:00+0000", tz="UTC"),
                    pd.Timestamp("2020-01-05 00:00:00+0000", tz="UTC"),
                    pd.Timedelta("5 days 00:00:00"),
                    2,
                    2.3333333333333335,
                    2.3333333333333335,
                ],
                index=stats_index,
                name="agg_func_mean",
            ),
        )
        pd.testing.assert_series_equal(
            data.stats(column="feat0"),
            pd.Series(
                [
                    pd.Timestamp("2020-01-01 00:00:00+0000", tz="UTC"),
                    pd.Timestamp("2020-01-05 00:00:00+0000", tz="UTC"),
                    pd.Timedelta("5 days 00:00:00"),
                    2,
                    5,
                    1,
                ],
                index=stats_index,
                name="feat0",
            ),
        )
        pd.testing.assert_series_equal(
            data.stats(group_by=True),
            pd.Series(
                [
                    pd.Timestamp("2020-01-01 00:00:00+0000", tz="UTC"),
                    pd.Timestamp("2020-01-05 00:00:00+0000", tz="UTC"),
                    pd.Timedelta("5 days 00:00:00"),
                    2,
                    7,
                    7,
                ],
                index=stats_index,
                name="group",
            ),
        )
        pd.testing.assert_series_equal(data["feat0"].stats(), data.stats(column="feat0"))
        pd.testing.assert_series_equal(
            data.replace(wrapper=data.wrapper.replace(group_by=True)).stats(), data.stats(group_by=True)
        )
        stats_df = data.stats(agg_func=None)
        assert stats_df.shape == (3, 6)
        pd.testing.assert_index_equal(stats_df.index, data.wrapper.columns)
        pd.testing.assert_index_equal(stats_df.columns, stats_index)


# ############# custom.py ############# #


class TestGBMData:
    @pytest.mark.parametrize("I", [1, 3])
    def test_update_continues_from_second_to_last(self, I):
        data = vbt.GBMData.download(
            "GBM",
            start="2021-01-01 UTC",
            end="2021-01-05 UTC",
            freq="1D",
            S0=50.0,
            I=I,
            seed=42,
        )
        updated = data.update(end="2021-01-07 UTC", seed=7)
        expected_tail = vbt.GBMData.download_symbol(
            "GBM",
            start="2021-01-05 UTC",
            end="2021-01-07 UTC",
            freq="1D",
            S0=data.get().iloc[-2],
            I=I,
            seed=7,
        )
        expected = pd.concat((data.get().iloc[:-1], expected_tail))
        expected.index.freq = "D"
        if I == 1:
            pd.testing.assert_series_equal(updated.get(), expected)
        else:
            pd.testing.assert_frame_equal(updated.get(), expected)

    def test_update_s0_override(self):
        data = vbt.GBMData.download(
            "GBM",
            start="2021-01-01 UTC",
            end="2021-01-05 UTC",
            freq="1D",
            seed=42,
        )
        updated = data.update(end="2021-01-07 UTC", S0=200.0, seed=7)
        expected_tail = vbt.GBMData.download_symbol(
            "GBM",
            start="2021-01-05 UTC",
            end="2021-01-07 UTC",
            freq="1D",
            S0=200.0,
            seed=7,
        )
        expected = pd.concat((data.get().iloc[:-1], expected_tail))
        expected.index.freq = "D"
        pd.testing.assert_series_equal(updated.get(), expected)
        assert "S0" not in data.download_kwargs

    def test_update_s0_override_symbol_dict(self):
        data = vbt.GBMData.download(
            ["A", "B"],
            start="2021-01-01 UTC",
            end="2021-01-05 UTC",
            freq="1D",
            seed=42,
        )
        updated = data.update(end="2021-01-07 UTC", S0=vbt.symbol_dict({"A": 200.0}), seed=7)
        expected_a_tail = vbt.GBMData.download_symbol(
            "A",
            start="2021-01-05 UTC",
            end="2021-01-07 UTC",
            freq="1D",
            S0=200.0,
            seed=7,
        )
        expected_b_tail = vbt.GBMData.download_symbol(
            "B",
            start="2021-01-05 UTC",
            end="2021-01-07 UTC",
            freq="1D",
            S0=data.data["B"].iloc[-2],
            seed=7,
        )
        expected_a = pd.concat((data.data["A"].iloc[:-1], expected_a_tail))
        expected_a.index.freq = "D"
        expected_b = pd.concat((data.data["B"].iloc[:-1], expected_b_tail))
        expected_b.index.freq = "D"
        pd.testing.assert_series_equal(updated.data["A"], expected_a)
        pd.testing.assert_series_equal(updated.data["B"], expected_b)

    @pytest.mark.parametrize("download_kwargs", [{}, {"S0": 50.0}])
    def test_update_single_row(self, download_kwargs):
        data = vbt.GBMData.download(
            "GBM",
            start="2021-01-01 UTC",
            end="2021-01-01 UTC",
            freq="1D",
            seed=42,
            **download_kwargs,
        )
        updated = data.update(end="2021-01-03 UTC", seed=42)
        expected = vbt.GBMData.download(
            "GBM",
            start="2021-01-01 UTC",
            end="2021-01-03 UTC",
            freq="1D",
            seed=42,
            **download_kwargs,
        )
        pd.testing.assert_series_equal(updated.get(), expected.get())

        overridden = data.update(end="2021-01-03 UTC", S0=200.0, seed=7)
        expected_overridden = vbt.GBMData.download(
            "GBM",
            start="2021-01-01 UTC",
            end="2021-01-03 UTC",
            freq="1D",
            S0=200.0,
            seed=7,
        )
        pd.testing.assert_series_equal(overridden.get(), expected_overridden.get())

    def test_update_empty(self):
        data = vbt.GBMData.download(
            "GBM",
            start="2021-01-01 UTC",
            end="2021-01-05 UTC",
            freq="1D",
            S0=50.0,
            seed=42,
        ).iloc[:0]
        updated = data.update(end="2021-01-03 UTC", seed=42)
        expected = vbt.GBMData.download(
            "GBM",
            start="2021-01-01 UTC",
            end="2021-01-03 UTC",
            freq="1D",
            S0=50.0,
            seed=42,
        )
        pd.testing.assert_series_equal(updated.get(), expected.get())


binance_end = pd.Timestamp("2021-01-02", tz="UTC")
binance_start_ms = 1609459200000  # 2021-01-01 00:00 UTC


def binance_klines(n, start_ms=binance_start_ms, price=100.0):
    """Build 1-minute kline rows shaped like python-binance responses."""
    rows = []
    for i in range(n):
        open_time = start_ms + i * 60_000
        p = price + i
        rows.append(
            [
                open_time,
                str(p),
                str(p + 2),
                str(p - 1),
                str(p + 1),
                "1.5",
                open_time + 59_999,
                str(p * 1.5),
                10 + i,
                "0.75",
                str(p * 0.75),
                "0",
            ]
        )
    return rows


class FakeBinanceClient:
    """Serve in-memory klines per client method and record each request."""

    def __init__(self, **rows_by_method):
        self.rows_by_method = rows_by_method
        self.calls = []

    def _serve(self, method, symbol, interval, limit, startTime, endTime=None):
        self.calls.append((method, dict(interval=interval, limit=limit, startTime=startTime, endTime=endTime)))
        rows = [
            row for row in self.rows_by_method[method] if row[0] >= startTime and (endTime is None or row[0] <= endTime)
        ]
        return [list(row) for row in rows[:limit]]

    def get_klines(self, **params):
        return self._serve("get_klines", **params)

    def futures_klines(self, **params):
        return self._serve("futures_klines", **params)


class KlinesTypeStandIn(Enum):
    """Same member names as `binance.enums.HistoricalKlinesType`, which is not a test dependency."""

    SPOT = 1
    FUTURES = 2
    FUTURES_COIN = 3


def download_binance_symbol(client, **kwargs):
    kwargs = merge_dicts(dict(interval="1m", end=binance_end, limit=2, delay=None, show_progress=False), kwargs)
    return vbt.BinanceData.download_symbol("BTCUSDT", client=client, **kwargs)


class TestBinanceData:
    @pytest.mark.parametrize("klines_type", ["spot", "futures"])
    def test_single_kline_pages(self, klines_type):
        rows = binance_klines(5)
        client = FakeBinanceClient(get_klines=rows, futures_klines=rows)
        df = download_binance_symbol(
            client,
            klines_type=klines_type,
            start=pd.Timestamp(rows[1][0], unit="ms", tz="UTC"),
            end=pd.Timestamp(rows[4][0], unit="ms", tz="UTC"),
            limit=1,
        )
        # The start candle is included and the candle opening at end is excluded.
        np.testing.assert_array_equal(df["Open"].values, [101.0, 102.0, 103.0])

    def test_download_symbol_spot_default(self):
        client = FakeBinanceClient(get_klines=binance_klines(3))
        df = download_binance_symbol(client)
        end_ms = int(binance_end.timestamp() * 1000)
        # After the probe, each page starts one millisecond past the last open time.
        assert client.calls == [
            ("get_klines", dict(interval="1m", limit=1, startTime=0, endTime=None)),
            ("get_klines", dict(interval="1m", limit=2, startTime=binance_start_ms, endTime=end_ms)),
            ("get_klines", dict(interval="1m", limit=2, startTime=binance_start_ms + 60_001, endTime=end_ms)),
            ("get_klines", dict(interval="1m", limit=2, startTime=binance_start_ms + 120_001, endTime=end_ms)),
        ]
        assert list(df.columns) == [
            "Open",
            "High",
            "Low",
            "Close",
            "Volume",
            "Close time",
            "Quote volume",
            "Number of trades",
            "Taker base volume",
            "Taker quote volume",
        ]
        pd.testing.assert_index_equal(
            df.index,
            pd.to_datetime([binance_start_ms + i * 60_000 for i in range(3)], unit="ms", utc=True).rename("Open time"),
        )
        np.testing.assert_array_equal(df["Open"].values, np.array([100.0, 101.0, 102.0]))
        np.testing.assert_array_equal(df["Number of trades"].values, np.array([10, 11, 12]))

    @pytest.mark.parametrize(
        "klines_type,method",
        [
            ("spot", "get_klines"),
            ("futures", "futures_klines"),
            ("FUTURES", "futures_klines"),
            (KlinesTypeStandIn.SPOT, "get_klines"),
            (KlinesTypeStandIn.FUTURES, "futures_klines"),
        ],
    )
    def test_download_symbol_klines_type(self, klines_type, method):
        rows = binance_klines(3)
        spot_client = FakeBinanceClient(get_klines=rows)
        spot_df = download_binance_symbol(spot_client)
        client = FakeBinanceClient(get_klines=rows, futures_klines=rows)
        df = download_binance_symbol(client, klines_type=klines_type)
        # Every request, including the first-timestamp probe, goes to the selected market's endpoint.
        assert [m for m, _ in client.calls] == [method] * len(spot_client.calls)
        # Pagination and parsing are shared with the spot path.
        assert [params for _, params in client.calls] == [params for _, params in spot_client.calls]
        pd.testing.assert_frame_equal(df, spot_df)

    def test_download_symbol_klines_type_probe(self):
        # Futures history starting before the spot listing must not be cut at the spot listing date.
        futures_rows = binance_klines(4, start_ms=binance_start_ms - 2 * 60_000, price=50.0)
        client = FakeBinanceClient(get_klines=binance_klines(2), futures_klines=futures_rows)
        df = download_binance_symbol(client, klines_type="futures")
        assert df.index[0] == pd.Timestamp(futures_rows[0][0], unit="ms", tz="UTC")
        np.testing.assert_array_equal(df["Open"].values, np.array([50.0, 51.0, 52.0, 53.0]))
        assert {m for m, _ in client.calls} == {"futures_klines"}

    @pytest.mark.parametrize("klines_type", ["margin", "futures_coin", KlinesTypeStandIn.FUTURES_COIN, 2])
    def test_download_symbol_invalid_klines_type(self, klines_type):
        client = FakeBinanceClient(get_klines=binance_klines(3))
        with pytest.raises(ValueError, match="klines_type"):
            download_binance_symbol(client, klines_type=klines_type)
        assert client.calls == []

    def test_update_keeps_klines_type(self):
        rows = binance_klines(4)
        client = FakeBinanceClient(futures_klines=rows[:3])
        download_kwargs = dict(
            client=client,
            klines_type="futures",
            interval="1m",
            end=binance_end,
            limit=2,
            delay=None,
            show_progress=False,
        )
        df = vbt.BinanceData.download_symbol("BTCUSDT", **download_kwargs)
        data = vbt.BinanceData.from_data({"BTCUSDT": df}, download_kwargs=download_kwargs)
        client.rows_by_method["futures_klines"] = rows
        new_data = data.update()
        # Updates reuse the stored klines_type instead of falling back to spot.
        assert {m for m, _ in client.calls} == {"futures_klines"}
        np.testing.assert_array_equal(new_data.get("Open").values, np.array([100.0, 101.0, 102.0, 103.0]))

    def test_download_historical_klines_type(self):
        enums = pytest.importorskip("binance.enums")
        rows = binance_klines(4)
        client = FakeBinanceClient(futures_klines=rows[:3])
        data = vbt.BinanceData.download(
            "BTCUSDT",
            client=client,
            klines_type=enums.HistoricalKlinesType.FUTURES,
            interval="1m",
            end=binance_end,
            limit=2,
            delay=None,
            show_progress=False,
        )
        client.rows_by_method["futures_klines"] = rows
        new_data = data.update()
        assert {m for m, _ in client.calls} == {"futures_klines"}
        np.testing.assert_array_equal(new_data.get("Open").values, np.array([100.0, 101.0, 102.0, 103.0]))


class TestAlpacaData:
    @pytest.mark.parametrize(
        "symbols, client_name, method_name",
        [
            (["AAPL", "MSFT"], "StockHistoricalDataClient", "get_stock_bars"),
            (["BTC/USD", "ETH/USD"], "CryptoHistoricalDataClient", "get_crypto_bars"),
        ],
    )
    def test_download_and_update_timestamp_index(self, monkeypatch, symbols, client_name, method_name):
        pytest.importorskip("alpaca.data")
        from alpaca.data import historical
        from alpaca.data.models import BarSet

        days = [2, 3]

        def get_bars(client, request):
            bars = [dict(t=f"2024-01-0{d}T05:00:00Z", o=d, h=d, l=d, c=d, v=d, n=1, vw=d) for d in days]
            return BarSet({request.symbol_or_symbols: bars})

        monkeypatch.setattr(getattr(historical, client_name), method_name, get_bars)
        data = vbt.AlpacaData.download(symbols, start="2024-01-01", end="2024-01-10", api_key="test", secret_key="test")
        index = pd.DatetimeIndex(["2024-01-02 05:00", "2024-01-03 05:00"], tz="UTC", name="timestamp")
        expected = pd.DataFrame([[2.0, 2.0], [3.0, 3.0]], index=index, columns=pd.Index(symbols, name="symbol"))
        pd.testing.assert_frame_equal(data.get("Close"), expected, check_freq=False, check_index_type=False)

        days.append(4)
        close = data.update().get("Close")
        assert close.index[-1] == pd.Timestamp("2024-01-04 05:00", tz="UTC")
        np.testing.assert_array_equal(close.values, [[2.0, 2.0], [3.0, 3.0], [4.0, 4.0]])

    @pytest.mark.parametrize(
        "symbol, client_name, method_name",
        [
            ("AAPL", "StockHistoricalDataClient", "get_stock_bars"),
            ("BTC/USD", "CryptoHistoricalDataClient", "get_crypto_bars"),
        ],
    )
    def test_download_limit(self, monkeypatch, symbol, client_name, method_name):
        pytest.importorskip("alpaca.data")
        from alpaca.data import historical
        from alpaca.data.models import BarSet

        index = pd.date_range("2024-01-01", periods=501, tz="UTC")

        def get_bars(client, request):
            # alpaca-py fetches page after page, but stops after `limit` bars in total
            bars = [dict(t=t.isoformat(), o=1, h=1, l=1, c=1, v=1, n=1, vw=1) for t in index[: request.limit]]
            return BarSet({request.symbol_or_symbols: bars})

        monkeypatch.setattr(getattr(historical, client_name), method_name, get_bars)
        kwargs = dict(start="2024-01-01", end="2026-01-01", api_key="test", secret_key="test")
        assert len(vbt.AlpacaData.download(symbol, **kwargs).get()) == 501
        assert len(vbt.AlpacaData.download(symbol, limit=10, **kwargs).get()) == 10


# ############# updater.py ############# #


class TestDataUpdater:
    def test_update(self):
        data = MyData.download(0, shape=(5,), return_arr=True)
        updater = vbt.DataUpdater(data)
        updater.update()
        assert updater.data == data.update()
        assert updater.config["data"] == data.update()

    def test_update_every(self):
        data = MyData.download(0, shape=(5,), return_arr=True)
        kwargs = dict(call_count=0)

        class DataUpdater(vbt.DataUpdater):
            def update(self, kwargs):
                super().update()
                kwargs["call_count"] += 1
                if kwargs["call_count"] == 5:
                    raise vbt.CancelledError

        updater = DataUpdater(data)
        updater.update_every(kwargs=kwargs)
        for i in range(5):
            data = data.update()
        assert updater.data == data
        assert updater.config["data"] == data
