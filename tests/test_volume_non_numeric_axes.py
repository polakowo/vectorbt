import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest

import vectorbt as vbt
from vectorbt.generic.plotting import Volume
from vectorbt.utils.figure import make_figure


class TestVolumeNonNumericAxes:
    def test_volume_all_non_numeric_labels(self):
        data = np.arange(27).reshape(3, 3, 3)
        volume = vbt.plotting.Volume(
            data=data,
            x_labels=["a", "b", "c"],
            y_labels=["d", "e", "f"],
            z_labels=["g", "h", "i"],
        )

        scene = volume.fig.layout.scene
        assert scene.xaxis.tickmode == "array"
        assert list(scene.xaxis.ticktext) == ["a", "b", "c"]
        np.testing.assert_array_equal(scene.xaxis.tickvals, [0, 1, 2])

        assert scene.yaxis.tickmode == "array"
        assert list(scene.yaxis.ticktext) == ["d", "e", "f"]
        np.testing.assert_array_equal(scene.yaxis.tickvals, [0, 1, 2])

        assert scene.zaxis.tickmode == "array"
        assert list(scene.zaxis.ticktext) == ["g", "h", "i"]
        np.testing.assert_array_equal(scene.zaxis.tickvals, [0, 1, 2])

        trace = volume.traces[0]
        assert isinstance(trace, go.Volume)
        np.testing.assert_array_equal(trace.value, data.flatten())
        np.testing.assert_array_equal(np.unique(trace.x), [0, 1, 2])
        np.testing.assert_array_equal(np.unique(trace.y), [0, 1, 2])
        np.testing.assert_array_equal(np.unique(trace.z), [0, 1, 2])

    @pytest.mark.parametrize(
        "x_labels,y_labels,z_labels,expected_non_numeric",
        [
            (["x0", "x1"], ["y0", "y1"], [10, 20], {"xaxis": ["x0", "x1"], "yaxis": ["y0", "y1"]}),
            (["x0", "x1"], [10, 20], ["z0", "z1"], {"xaxis": ["x0", "x1"], "zaxis": ["z0", "z1"]}),
            ([10, 20], ["y0", "y1"], ["z0", "z1"], {"yaxis": ["y0", "y1"], "zaxis": ["z0", "z1"]}),
        ],
    )
    def test_volume_two_non_numeric_axes_combinations(
        self,
        x_labels,
        y_labels,
        z_labels,
        expected_non_numeric,
    ):
        data = np.arange(8).reshape(2, 2, 2)
        volume = Volume(
            data=data,
            x_labels=x_labels,
            y_labels=y_labels,
            z_labels=z_labels,
        )

        scene = volume.fig.layout.scene
        for axis_name in ("xaxis", "yaxis", "zaxis"):
            axis = getattr(scene, axis_name)
            if axis_name in expected_non_numeric:
                assert axis.tickmode == "array"
                assert list(axis.ticktext) == expected_non_numeric[axis_name]
                np.testing.assert_array_equal(axis.tickvals, [0, 1])
            else:
                assert axis.tickmode is None
                assert axis.ticktext is None
                assert axis.tickvals is None

    def test_volume_custom_scene_name(self):
        data = np.arange(8).reshape(2, 2, 2)
        volume = Volume(
            data=data,
            x_labels=["a", "b"],
            y_labels=["c", "d"],
            z_labels=["e", "f"],
            scene_name="scene2",
        )

        scene2 = volume.fig.layout.scene2
        assert list(scene2.xaxis.ticktext) == ["a", "b"]
        assert list(scene2.yaxis.ticktext) == ["c", "d"]
        assert list(scene2.zaxis.ticktext) == ["e", "f"]
        assert volume.fig.layout.scene.xaxis.ticktext is None
        assert volume.fig.layout.scene.yaxis.ticktext is None
        assert volume.fig.layout.scene.zaxis.ticktext is None

    def test_volume_preserves_ticks_with_layout_kwargs_and_existing_fig(self):
        existing_fig = make_figure()
        existing_fig.update_layout(scene=dict(bgcolor="white"))

        volume = Volume(
            data=np.arange(8).reshape(2, 2, 2),
            x_labels=["a", "b"],
            y_labels=["c", "d"],
            z_labels=["e", "f"],
            fig=existing_fig,
            scene=dict(
                xaxis_title="X Title",
                yaxis_title="Y Title",
                zaxis=dict(title="Z Title", ticktext=["Z0", "Z1"]),
            ),
        )

        scene = volume.fig.layout.scene
        assert scene.bgcolor == "white"
        assert scene.xaxis.title.text == "X Title"
        assert list(scene.xaxis.ticktext) == ["a", "b"]
        assert scene.yaxis.title.text == "Y Title"
        assert list(scene.yaxis.ticktext) == ["c", "d"]
        assert scene.zaxis.title.text == "Z Title"
        assert list(scene.zaxis.ticktext) == ["Z0", "Z1"]

    def test_volume_labels_only_without_data(self):
        volume = Volume(
            x_labels=["a", "b"],
            y_labels=["c", "d"],
            z_labels=["e", "f"],
        )

        scene = volume.fig.layout.scene
        assert list(scene.xaxis.ticktext) == ["a", "b"]
        assert list(scene.yaxis.ticktext) == ["c", "d"]
        assert list(scene.zaxis.ticktext) == ["e", "f"]

        data = np.arange(8).reshape(2, 2, 2)
        volume.update(data)
        np.testing.assert_array_equal(volume.traces[0].value, data.flatten())

    def test_volume_multiindex_and_boolean_labels(self):
        mi = pd.MultiIndex.from_tuples([("a", 1), ("b", 2)])
        volume = Volume(
            data=np.arange(8).reshape(2, 2, 2),
            x_labels=mi,
            y_labels=[False, True],
            z_labels=["low", "high"],
        )

        scene = volume.fig.layout.scene
        assert list(scene.xaxis.ticktext) == ["('a', 1)", "('b', 2)"]
        assert list(scene.yaxis.ticktext) == [False, True]
        assert list(scene.zaxis.ticktext) == ["low", "high"]

    def test_series_vbt_volume_non_numeric_multiindex(self):
        mi = pd.MultiIndex.from_product(
            [["BTC", "ETH"], [False, True], ["fast", "slow"]],
            names=["asset", "ewm", "speed"],
        )
        sr = pd.Series(np.arange(len(mi), dtype=float), index=mi)
        fig = sr.vbt.volume()

        scene = fig.layout.scene
        assert scene.xaxis.title.text == "asset"
        assert scene.xaxis.tickmode == "array"
        assert list(scene.xaxis.ticktext) == ["BTC", "ETH"]
        np.testing.assert_array_equal(scene.xaxis.tickvals, [0, 1])

        assert scene.yaxis.title.text == "ewm"
        assert scene.yaxis.tickmode == "array"
        assert list(scene.yaxis.ticktext) == [False, True]
        np.testing.assert_array_equal(scene.yaxis.tickvals, [0, 1])

        assert scene.zaxis.title.text == "speed"
        assert scene.zaxis.tickmode == "array"
        assert list(scene.zaxis.ticktext) == ["fast", "slow"]
        np.testing.assert_array_equal(scene.zaxis.tickvals, [0, 1])

    def test_volume_all_numeric_labels_unchanged(self):
        volume = Volume(
            data=np.arange(8).reshape(2, 2, 2),
            x_labels=[10, 20],
            y_labels=[30, 40],
            z_labels=[50, 60],
        )

        scene = volume.fig.layout.scene
        for axis_name in ("xaxis", "yaxis", "zaxis"):
            axis = getattr(scene, axis_name)
            assert axis.tickmode is None
            assert axis.ticktext is None
            assert axis.tickvals is None

        trace = volume.traces[0]
        np.testing.assert_array_equal(np.unique(trace.x), [10, 20])
        np.testing.assert_array_equal(np.unique(trace.y), [30, 40])
        np.testing.assert_array_equal(np.unique(trace.z), [50, 60])
