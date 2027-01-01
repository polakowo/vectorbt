from datetime import datetime

import numpy as np
import pandas as pd
import pytest
from numba import njit

import vectorbt as vbt
from tests.utils import make_index_representations
from vectorbt.base import array_wrapper, column_grouper, combine_fns, index_fns, indexing, reshape_fns

ray_available = True
try:
    import ray
except:
    ray_available = False

day_dt = np.timedelta64(86400000000000)

# Initialize global variables
a1 = np.array([1])
a2 = np.array([1, 2, 3])
a3 = np.array([[1, 2, 3]])
a4 = np.array([[1], [2], [3]])
a5 = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
sr_none = pd.Series([1])
sr1 = pd.Series([1], index=pd.Index(["x1"], name="i1"), name="a1")
sr2 = pd.Series([1, 2, 3], index=pd.Index(["x2", "y2", "z2"], name="i2"), name="a2")
df_none = pd.DataFrame([[1]])
df1 = pd.DataFrame([[1]], index=pd.Index(["x3"], name="i3"), columns=pd.Index(["a3"], name="c3"))
df2 = pd.DataFrame([[1], [2], [3]], index=pd.Index(["x4", "y4", "z4"], name="i4"), columns=pd.Index(["a4"], name="c4"))
df3 = pd.DataFrame([[1, 2, 3]], index=pd.Index(["x5"], name="i5"), columns=pd.Index(["a5", "b5", "c5"], name="c5"))
df4 = pd.DataFrame(
    [[1, 2, 3], [4, 5, 6], [7, 8, 9]],
    index=pd.Index(["x6", "y6", "z6"], name="i6"),
    columns=pd.Index(["a6", "b6", "c6"], name="c6"),
)
multi_i = pd.MultiIndex.from_arrays([["x7", "y7", "z7"], ["x8", "y8", "z8"]], names=["i7", "i8"])
multi_c = pd.MultiIndex.from_arrays([["a7", "b7", "c7"], ["a8", "b8", "c8"]], names=["c7", "c8"])
df5 = pd.DataFrame([[1, 2, 3], [4, 5, 6], [7, 8, 9]], index=multi_i, columns=multi_c)


# ############# Global ############# #


def setup_module():
    global ray_available

    vbt.settings.numba["check_func_suffix"] = True
    vbt.settings.broadcasting["index_from"] = "stack"
    vbt.settings.broadcasting["columns_from"] = "stack"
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


# ############# column_grouper.py ############# #


grouped_columns = pd.MultiIndex.from_arrays(
    [[1, 1, 1, 1, 0, 0, 0, 0], [3, 3, 2, 2, 1, 1, 0, 0], [7, 6, 5, 4, 3, 2, 1, 0]], names=["first", "second", "third"]
)


class TestColumnGrouper:
    def test_group_by_to_index(self):
        assert not column_grouper.group_by_to_index(grouped_columns, group_by=False)
        assert column_grouper.group_by_to_index(grouped_columns, group_by=None) is None
        pd.testing.assert_index_equal(
            column_grouper.group_by_to_index(grouped_columns, group_by=True), pd.Index(["group"] * len(grouped_columns))
        )
        pd.testing.assert_index_equal(
            column_grouper.group_by_to_index(grouped_columns, group_by=0),
            pd.Index([1, 1, 1, 1, 0, 0, 0, 0], dtype="int64", name="first"),
        )
        pd.testing.assert_index_equal(
            column_grouper.group_by_to_index(grouped_columns, group_by="first"),
            pd.Index([1, 1, 1, 1, 0, 0, 0, 0], dtype="int64", name="first"),
        )
        pd.testing.assert_index_equal(
            column_grouper.group_by_to_index(grouped_columns, group_by=[0, 1]),
            pd.MultiIndex.from_tuples(
                [(1, 3), (1, 3), (1, 2), (1, 2), (0, 1), (0, 1), (0, 0), (0, 0)], names=["first", "second"]
            ),
        )
        pd.testing.assert_index_equal(
            column_grouper.group_by_to_index(grouped_columns, group_by=["first", "second"]),
            pd.MultiIndex.from_tuples(
                [(1, 3), (1, 3), (1, 2), (1, 2), (0, 1), (0, 1), (0, 0), (0, 0)], names=["first", "second"]
            ),
        )
        pd.testing.assert_index_equal(
            column_grouper.group_by_to_index(grouped_columns, group_by=np.array([3, 2, 1, 1, 1, 0, 0, 0])),
            pd.Index([3, 2, 1, 1, 1, 0, 0, 0], dtype="int64"),
        )
        pd.testing.assert_index_equal(
            column_grouper.group_by_to_index(
                grouped_columns, group_by=pd.Index([3, 2, 1, 1, 1, 0, 0, 0], name="fourth")
            ),
            pd.Index([3, 2, 1, 1, 1, 0, 0, 0], dtype="int64", name="fourth"),
        )

    def test_get_groups_and_index(self):
        a, b = column_grouper.get_groups_and_index(grouped_columns, group_by=None)
        np.testing.assert_array_equal(a, np.array([0, 1, 2, 3, 4, 5, 6, 7]))
        pd.testing.assert_index_equal(b, grouped_columns)
        a, b = column_grouper.get_groups_and_index(grouped_columns, group_by=0)
        np.testing.assert_array_equal(a, np.array([0, 0, 0, 0, 1, 1, 1, 1]))
        pd.testing.assert_index_equal(b, pd.Index([1, 0], dtype="int64", name="first"))
        a, b = column_grouper.get_groups_and_index(grouped_columns, group_by=[0, 1])
        np.testing.assert_array_equal(a, np.array([0, 0, 1, 1, 2, 2, 3, 3]))
        pd.testing.assert_index_equal(
            b, pd.MultiIndex.from_tuples([(1, 3), (1, 2), (0, 1), (0, 0)], names=["first", "second"])
        )

    def test_get_group_lens_nb(self):
        np.testing.assert_array_equal(
            column_grouper.get_group_lens_nb(np.array([0, 0, 0, 0, 1, 1, 1, 1])), np.array([4, 4])
        )
        np.testing.assert_array_equal(column_grouper.get_group_lens_nb(np.array([0, 1])), np.array([1, 1]))
        np.testing.assert_array_equal(column_grouper.get_group_lens_nb(np.array([0, 0])), np.array([2]))
        np.testing.assert_array_equal(column_grouper.get_group_lens_nb(np.array([0])), np.array([1]))
        np.testing.assert_array_equal(column_grouper.get_group_lens_nb(np.array([])), np.array([]))
        with pytest.raises(Exception):
            column_grouper.get_group_lens_nb(np.array([1, 1, 0, 0]))
        with pytest.raises(Exception):
            column_grouper.get_group_lens_nb(np.array([0, 1, 0, 1]))

    def test_is_grouped(self):
        assert column_grouper.ColumnGrouper(grouped_columns, group_by=0).is_grouped()
        assert column_grouper.ColumnGrouper(grouped_columns, group_by=0).is_grouped(group_by=True)
        assert column_grouper.ColumnGrouper(grouped_columns, group_by=0).is_grouped(group_by=1)
        assert not column_grouper.ColumnGrouper(grouped_columns, group_by=0).is_grouped(group_by=False)
        assert not column_grouper.ColumnGrouper(grouped_columns).is_grouped()
        assert column_grouper.ColumnGrouper(grouped_columns).is_grouped(group_by=0)
        assert column_grouper.ColumnGrouper(grouped_columns).is_grouped(group_by=True)
        assert not column_grouper.ColumnGrouper(grouped_columns).is_grouped(group_by=False)
        assert column_grouper.ColumnGrouper(grouped_columns, group_by=0).is_grouped(
            group_by=grouped_columns.get_level_values(0) + 1
        )  # only labels

    def test_is_grouping_enabled(self):
        assert not column_grouper.ColumnGrouper(grouped_columns, group_by=0).is_grouping_enabled()
        assert not column_grouper.ColumnGrouper(grouped_columns, group_by=0).is_grouping_enabled(group_by=True)
        assert not column_grouper.ColumnGrouper(grouped_columns, group_by=0).is_grouping_enabled(group_by=1)
        assert not column_grouper.ColumnGrouper(grouped_columns, group_by=0).is_grouping_enabled(group_by=False)
        assert not column_grouper.ColumnGrouper(grouped_columns).is_grouping_enabled()
        assert column_grouper.ColumnGrouper(grouped_columns).is_grouping_enabled(group_by=0)
        assert column_grouper.ColumnGrouper(grouped_columns).is_grouping_enabled(group_by=True)
        assert not column_grouper.ColumnGrouper(grouped_columns).is_grouping_enabled(group_by=False)
        assert not column_grouper.ColumnGrouper(grouped_columns, group_by=0).is_grouping_enabled(
            group_by=grouped_columns.get_level_values(0) + 1
        )  # only labels

    def test_is_grouping_disabled(self):
        assert not column_grouper.ColumnGrouper(grouped_columns, group_by=0).is_grouping_disabled()
        assert not column_grouper.ColumnGrouper(grouped_columns, group_by=0).is_grouping_disabled(group_by=True)
        assert not column_grouper.ColumnGrouper(grouped_columns, group_by=0).is_grouping_disabled(group_by=1)
        assert column_grouper.ColumnGrouper(grouped_columns, group_by=0).is_grouping_disabled(group_by=False)
        assert not column_grouper.ColumnGrouper(grouped_columns).is_grouping_disabled()
        assert not column_grouper.ColumnGrouper(grouped_columns).is_grouping_disabled(group_by=0)
        assert not column_grouper.ColumnGrouper(grouped_columns).is_grouping_disabled(group_by=True)
        assert not column_grouper.ColumnGrouper(grouped_columns).is_grouping_disabled(group_by=False)
        assert not column_grouper.ColumnGrouper(grouped_columns, group_by=0).is_grouping_disabled(
            group_by=grouped_columns.get_level_values(0) + 1
        )  # only labels

    def test_is_grouping_modified(self):
        assert not column_grouper.ColumnGrouper(grouped_columns, group_by=0).is_grouping_modified()
        assert column_grouper.ColumnGrouper(grouped_columns, group_by=0).is_grouping_modified(group_by=True)
        assert column_grouper.ColumnGrouper(grouped_columns, group_by=0).is_grouping_modified(group_by=1)
        assert column_grouper.ColumnGrouper(grouped_columns, group_by=0).is_grouping_modified(group_by=False)
        assert not column_grouper.ColumnGrouper(grouped_columns).is_grouping_modified()
        assert column_grouper.ColumnGrouper(grouped_columns).is_grouping_modified(group_by=0)
        assert column_grouper.ColumnGrouper(grouped_columns).is_grouping_modified(group_by=True)
        assert not column_grouper.ColumnGrouper(grouped_columns).is_grouping_modified(group_by=False)
        assert not column_grouper.ColumnGrouper(grouped_columns, group_by=0).is_grouping_modified(
            group_by=grouped_columns.get_level_values(0) + 1
        )  # only labels

    def test_is_grouping_changed(self):
        assert not column_grouper.ColumnGrouper(grouped_columns, group_by=0).is_grouping_changed()
        assert column_grouper.ColumnGrouper(grouped_columns, group_by=0).is_grouping_changed(group_by=True)
        assert column_grouper.ColumnGrouper(grouped_columns, group_by=0).is_grouping_changed(group_by=1)
        assert column_grouper.ColumnGrouper(grouped_columns, group_by=0).is_grouping_changed(group_by=False)
        assert not column_grouper.ColumnGrouper(grouped_columns).is_grouping_changed()
        assert column_grouper.ColumnGrouper(grouped_columns).is_grouping_changed(group_by=0)
        assert column_grouper.ColumnGrouper(grouped_columns).is_grouping_changed(group_by=True)
        assert not column_grouper.ColumnGrouper(grouped_columns).is_grouping_changed(group_by=False)
        assert column_grouper.ColumnGrouper(grouped_columns, group_by=0).is_grouping_changed(
            group_by=grouped_columns.get_level_values(0) + 1
        )  # only labels

    def test_is_group_count_changed(self):
        assert not column_grouper.ColumnGrouper(grouped_columns, group_by=0).is_group_count_changed()
        assert column_grouper.ColumnGrouper(grouped_columns, group_by=0).is_group_count_changed(group_by=True)
        assert column_grouper.ColumnGrouper(grouped_columns, group_by=0).is_group_count_changed(group_by=1)
        assert column_grouper.ColumnGrouper(grouped_columns, group_by=0).is_group_count_changed(group_by=False)
        assert not column_grouper.ColumnGrouper(grouped_columns).is_group_count_changed()
        assert column_grouper.ColumnGrouper(grouped_columns).is_group_count_changed(group_by=0)
        assert column_grouper.ColumnGrouper(grouped_columns).is_group_count_changed(group_by=True)
        assert not column_grouper.ColumnGrouper(grouped_columns).is_group_count_changed(group_by=False)
        assert not column_grouper.ColumnGrouper(grouped_columns, group_by=0).is_group_count_changed(
            group_by=grouped_columns.get_level_values(0) + 1
        )  # only labels
        assert column_grouper.ColumnGrouper(grouped_columns, group_by=0).is_group_count_changed(
            group_by=grouped_columns.get_level_values(1)
        )
        assert not column_grouper.ColumnGrouper(grouped_columns, group_by=0).is_group_count_changed(
            group_by=pd.Index([0, 0, 1, 1, 1, 1, 1, 1])
        )  # same number of groups

    def test_check_group_by(self):
        column_grouper.ColumnGrouper(grouped_columns, group_by=None, allow_enable=True).check_group_by(group_by=0)
        with pytest.raises(Exception):
            column_grouper.ColumnGrouper(grouped_columns, group_by=None, allow_enable=False).check_group_by(group_by=0)
        column_grouper.ColumnGrouper(grouped_columns, group_by=0, allow_disable=True).check_group_by(group_by=False)
        with pytest.raises(Exception):
            column_grouper.ColumnGrouper(grouped_columns, group_by=0, allow_disable=False).check_group_by(
                group_by=False
            )
        column_grouper.ColumnGrouper(grouped_columns, group_by=0, allow_modify=True).check_group_by(group_by=1)
        column_grouper.ColumnGrouper(grouped_columns, group_by=0, allow_modify=False).check_group_by(
            group_by=np.array([2, 2, 2, 2, 3, 3, 3, 3])
        )
        with pytest.raises(Exception):
            column_grouper.ColumnGrouper(grouped_columns, group_by=0, allow_modify=False).check_group_by(group_by=1)

    def test_resolve_group_by(self):
        assert column_grouper.ColumnGrouper(grouped_columns, group_by=None).resolve_group_by() is None  # default
        pd.testing.assert_index_equal(
            column_grouper.ColumnGrouper(grouped_columns, group_by=None).resolve_group_by(group_by=0),  # overrides
            pd.Index([1, 1, 1, 1, 0, 0, 0, 0], dtype="int64", name="first"),
        )
        pd.testing.assert_index_equal(
            column_grouper.ColumnGrouper(grouped_columns, group_by=0).resolve_group_by(),  # default
            pd.Index([1, 1, 1, 1, 0, 0, 0, 0], dtype="int64", name="first"),
        )
        pd.testing.assert_index_equal(
            column_grouper.ColumnGrouper(grouped_columns, group_by=0).resolve_group_by(group_by=1),  # overrides
            pd.Index([3, 3, 2, 2, 1, 1, 0, 0], dtype="int64", name="second"),
        )

    def test_get_groups(self):
        np.testing.assert_array_equal(
            column_grouper.ColumnGrouper(grouped_columns).get_groups(), np.array([0, 1, 2, 3, 4, 5, 6, 7])
        )
        np.testing.assert_array_equal(
            column_grouper.ColumnGrouper(grouped_columns).get_groups(group_by=0), np.array([0, 0, 0, 0, 1, 1, 1, 1])
        )

    def test_get_columns(self):
        pd.testing.assert_index_equal(
            column_grouper.ColumnGrouper(grouped_columns).get_columns(),
            column_grouper.ColumnGrouper(grouped_columns).columns,
        )
        pd.testing.assert_index_equal(
            column_grouper.ColumnGrouper(grouped_columns).get_columns(group_by=0),
            pd.Index([1, 0], dtype="int64", name="first"),
        )

    def test_get_group_lens(self):
        np.testing.assert_array_equal(
            column_grouper.ColumnGrouper(grouped_columns).get_group_lens(), np.array([1, 1, 1, 1, 1, 1, 1, 1])
        )
        np.testing.assert_array_equal(
            column_grouper.ColumnGrouper(grouped_columns).get_group_lens(group_by=0), np.array([4, 4])
        )

    def test_get_group_start_idxs(self):
        np.testing.assert_array_equal(
            column_grouper.ColumnGrouper(grouped_columns).get_group_start_idxs(), np.array([0, 1, 2, 3, 4, 5, 6, 7])
        )
        np.testing.assert_array_equal(
            column_grouper.ColumnGrouper(grouped_columns).get_group_start_idxs(group_by=0), np.array([0, 4])
        )

    def test_get_group_end_idxs(self):
        np.testing.assert_array_equal(
            column_grouper.ColumnGrouper(grouped_columns).get_group_end_idxs(), np.array([1, 2, 3, 4, 5, 6, 7, 8])
        )
        np.testing.assert_array_equal(
            column_grouper.ColumnGrouper(grouped_columns).get_group_end_idxs(group_by=0), np.array([4, 8])
        )

    def test_eq(self):
        assert column_grouper.ColumnGrouper(grouped_columns) == column_grouper.ColumnGrouper(grouped_columns)
        assert column_grouper.ColumnGrouper(grouped_columns, group_by=0) == column_grouper.ColumnGrouper(
            grouped_columns, group_by=0
        )
        assert column_grouper.ColumnGrouper(grouped_columns) != 0
        assert column_grouper.ColumnGrouper(grouped_columns) != column_grouper.ColumnGrouper(
            grouped_columns, group_by=0
        )
        assert column_grouper.ColumnGrouper(grouped_columns) != column_grouper.ColumnGrouper(pd.Index([0]))
        assert column_grouper.ColumnGrouper(grouped_columns) != column_grouper.ColumnGrouper(
            grouped_columns, allow_enable=False
        )
        assert column_grouper.ColumnGrouper(grouped_columns) != column_grouper.ColumnGrouper(
            grouped_columns, allow_disable=False
        )
        assert column_grouper.ColumnGrouper(grouped_columns) != column_grouper.ColumnGrouper(
            grouped_columns, allow_modify=False
        )


# ############# array_wrapper.py ############# #


sr2_wrapper = array_wrapper.ArrayWrapper.from_obj(sr2)
df2_wrapper = array_wrapper.ArrayWrapper.from_obj(df2)
df4_wrapper = array_wrapper.ArrayWrapper.from_obj(df4)

sr2_wrapper_co = sr2_wrapper.replace(column_only_select=True)
df4_wrapper_co = df4_wrapper.replace(column_only_select=True)

sr2_grouped_wrapper = sr2_wrapper.replace(group_by=np.array(["g1"]), group_select=True)
df4_grouped_wrapper = df4_wrapper.replace(group_by=np.array(["g1", "g1", "g2"]), group_select=True)

sr2_grouped_wrapper_co = sr2_grouped_wrapper.replace(column_only_select=True, group_select=True)
df4_grouped_wrapper_co = df4_grouped_wrapper.replace(column_only_select=True, group_select=True)


class TestArrayWrapper:
    def test_config(self, tmp_path):
        assert array_wrapper.ArrayWrapper.loads(sr2_wrapper.dumps()) == sr2_wrapper
        assert array_wrapper.ArrayWrapper.loads(sr2_wrapper_co.dumps()) == sr2_wrapper_co
        assert array_wrapper.ArrayWrapper.loads(sr2_grouped_wrapper.dumps()) == sr2_grouped_wrapper
        assert array_wrapper.ArrayWrapper.loads(sr2_grouped_wrapper_co.dumps()) == sr2_grouped_wrapper_co
        sr2_grouped_wrapper_co.save(tmp_path / "sr2_grouped_wrapper_co")
        assert array_wrapper.ArrayWrapper.load(tmp_path / "sr2_grouped_wrapper_co") == sr2_grouped_wrapper_co

    def test_indexing_func_meta(self):
        # not grouped
        a, b, c = sr2_wrapper.indexing_func_meta(lambda x: x.iloc[:2])[1:]
        np.testing.assert_array_equal(a, np.array([0, 1]))
        assert b == 0
        assert c == 0
        a, b, c = df4_wrapper.indexing_func_meta(lambda x: x.iloc[0, :2])[1:]
        assert a == 0
        np.testing.assert_array_equal(b, np.array([0, 1]))
        np.testing.assert_array_equal(c, np.array([0, 1]))
        a, b, c = df4_wrapper.indexing_func_meta(lambda x: x.iloc[:2, 0])[1:]
        np.testing.assert_array_equal(a, np.array([0, 1]))
        assert b == 0
        assert c == 0
        a, b, c = df4_wrapper.indexing_func_meta(lambda x: x.iloc[:2, [0]])[1:]
        np.testing.assert_array_equal(a, np.array([0, 1]))
        np.testing.assert_array_equal(b, np.array([0]))
        np.testing.assert_array_equal(c, np.array([0]))
        a, b, c = df4_wrapper.indexing_func_meta(lambda x: x.iloc[:2, :2])[1:]
        np.testing.assert_array_equal(a, np.array([0, 1]))
        np.testing.assert_array_equal(b, np.array([0, 1]))
        np.testing.assert_array_equal(c, np.array([0, 1]))
        with pytest.raises(Exception):
            _ = df4_wrapper.indexing_func_meta(lambda x: x.iloc[0, 0])[1:]
        with pytest.raises(Exception):
            _ = df4_wrapper.indexing_func_meta(lambda x: x.iloc[[0], 0])[1:]

        # not grouped, column only
        a, b, c = df4_wrapper_co.indexing_func_meta(lambda x: x.iloc[0])[1:]
        np.testing.assert_array_equal(a, np.array([0, 1, 2]))
        assert b == 0
        assert c == 0
        a, b, c = df4_wrapper_co.indexing_func_meta(lambda x: x.iloc[[0]])[1:]
        np.testing.assert_array_equal(a, np.array([0, 1, 2]))
        np.testing.assert_array_equal(b, np.array([0]))
        np.testing.assert_array_equal(c, np.array([0]))
        a, b, c = df4_wrapper_co.indexing_func_meta(lambda x: x.iloc[:2])[1:]
        np.testing.assert_array_equal(a, np.array([0, 1, 2]))
        np.testing.assert_array_equal(b, np.array([0, 1]))
        np.testing.assert_array_equal(c, np.array([0, 1]))
        with pytest.raises(Exception):
            _ = sr2_wrapper_co.indexing_func_meta(lambda x: x.iloc[:2])[1:]
        with pytest.raises(Exception):
            _ = df4_wrapper_co.indexing_func_meta(lambda x: x.iloc[:, :2])[1:]

        # grouped
        a, b, c = sr2_grouped_wrapper.indexing_func_meta(lambda x: x.iloc[:2])[1:]
        np.testing.assert_array_equal(a, np.array([0, 1]))
        assert b == 0
        assert c == 0
        a, b, c = df4_grouped_wrapper.indexing_func_meta(lambda x: x.iloc[:2, 0])[1:]
        np.testing.assert_array_equal(a, np.array([0, 1]))
        assert b == 0
        np.testing.assert_array_equal(c, np.array([0, 1]))
        a, b, c = df4_grouped_wrapper.indexing_func_meta(lambda x: x.iloc[:2, 1])[1:]
        np.testing.assert_array_equal(a, np.array([0, 1]))
        assert b == 1
        assert c == 2
        a, b, c = df4_grouped_wrapper.indexing_func_meta(lambda x: x.iloc[:2, [1]])[1:]
        np.testing.assert_array_equal(a, np.array([0, 1]))
        np.testing.assert_array_equal(b, np.array([1]))
        np.testing.assert_array_equal(c, np.array([2]))
        a, b, c = df4_grouped_wrapper.indexing_func_meta(lambda x: x.iloc[:2, :2])[1:]
        np.testing.assert_array_equal(a, np.array([0, 1]))
        np.testing.assert_array_equal(b, np.array([0, 1]))
        np.testing.assert_array_equal(c, np.array([0, 1, 2]))
        with pytest.raises(Exception):
            _ = df4_grouped_wrapper.indexing_func_meta(lambda x: x.iloc[0, :2])[1:]

        # grouped, column only
        a, b, c = df4_grouped_wrapper_co.indexing_func_meta(lambda x: x.iloc[0])[1:]
        np.testing.assert_array_equal(a, np.array([0, 1, 2]))
        assert b == 0
        np.testing.assert_array_equal(c, np.array([0, 1]))
        a, b, c = df4_grouped_wrapper_co.indexing_func_meta(lambda x: x.iloc[1])[1:]
        np.testing.assert_array_equal(a, np.array([0, 1, 2]))
        assert b == 1
        assert c == 2
        a, b, c = df4_grouped_wrapper_co.indexing_func_meta(lambda x: x.iloc[[1]])[1:]
        np.testing.assert_array_equal(a, np.array([0, 1, 2]))
        np.testing.assert_array_equal(b, np.array([1]))
        np.testing.assert_array_equal(c, np.array([2]))
        a, b, c = df4_grouped_wrapper_co.indexing_func_meta(lambda x: x.iloc[:2])[1:]
        np.testing.assert_array_equal(a, np.array([0, 1, 2]))
        np.testing.assert_array_equal(b, np.array([0, 1]))
        np.testing.assert_array_equal(c, np.array([0, 1, 2]))

    @pytest.mark.parametrize("column_only", [False, True])
    @pytest.mark.parametrize(
        "groups,selection,col_idxs,expected_groups",
        [
            (["a", "a", "b", "b", "c", "c"], [0, 1, 2], [0, 1, 2, 3, 4, 5], ["a", "a", "b", "b", "c", "c"]),
            (["a", "a", "b", "b", "c", "c"], [2, 0, 1], [4, 5, 0, 1, 2, 3], ["c", "c", "a", "a", "b", "b"]),
            (["a", "b", "b", "c", "c", "c"], [0, 1, 2], [0, 1, 2, 3, 4, 5], ["a", "b", "b", "c", "c", "c"]),
            (["a", "b", "b", "c", "c", "c"], [2, 0, 1], [3, 4, 5, 0, 1, 2], ["c", "c", "c", "a", "b", "b"]),
            (["a", "a", "b", "b", "c", "c"], [1, 1, 0], [2, 3, 2, 3, 0, 1], ["b", "b", "b", "b", "a", "a"]),
        ],
    )
    def test_group_selection_membership(self, column_only, groups, selection, col_idxs, expected_groups):
        # Each selected physical block must keep its own label, including repeated adjacent selections.
        wrapper = array_wrapper.ArrayWrapper(
            index=pd.Index(["x", "y", "z"], name="row"),
            columns=pd.Index(list("abcdef"), name="asset"),
            ndim=2,
            group_by=pd.Index(groups, name="strategy"),
            group_select=True,
            column_only_select=column_only,
        )
        selected, row_idxs, group_idxs, physical_idxs = wrapper.indexing_func_meta(
            lambda obj: obj.iloc[selection] if column_only else obj.iloc[[2, 0], selection]
        )
        pd.testing.assert_index_equal(selected.grouper.group_by, pd.Index(expected_groups, name="strategy"))
        pd.testing.assert_index_equal(selected.columns, wrapper.columns[col_idxs])
        pd.testing.assert_index_equal(selected.index, wrapper.index if column_only else wrapper.index[[2, 0]])
        np.testing.assert_array_equal(row_idxs, [0, 1, 2] if column_only else [2, 0])
        np.testing.assert_array_equal(group_idxs, selection)
        np.testing.assert_array_equal(physical_idxs, col_idxs)
        assert selected.ndim == selected.grouped_ndim == 2
        pd.testing.assert_index_equal(wrapper.grouper.group_by, pd.Index(groups, name="strategy"))

    @pytest.mark.parametrize("column_only", [False, True])
    def test_group_selection_renamed_labels(self, column_only):
        groups = pd.MultiIndex.from_tuples(
            [("s", 1), ("s", 2), ("s", 2), ("t", 3), ("t", 3), ("t", 3)], names=["strategy", "number"]
        )
        wrapper = array_wrapper.ArrayWrapper(
            index=[0, 1],
            columns=list("abcdef"),
            ndim=2,
            group_by=groups,
            group_select=True,
            column_only_select=column_only,
        )
        renamed = pd.MultiIndex.from_tuples([("new", 30), ("new", 10), ("new", 20)], names=["model", "bucket"])

        def select(obj):
            # Indexing callbacks may rename groups; copying labels from the source would lose that change.
            selected = (
                obj.loc[[("t", 3), ("s", 1), ("s", 2)]] if column_only else obj.loc[:, [("t", 3), ("s", 1), ("s", 2)]]
            )
            return selected.set_axis(renamed, axis=0 if column_only else 1)

        selected = wrapper.indexing_func(select)
        expected = pd.MultiIndex.from_tuples(
            [("new", 30), ("new", 30), ("new", 30), ("new", 10), ("new", 20), ("new", 20)],
            names=["model", "bucket"],
        )
        pd.testing.assert_index_equal(selected.grouper.group_by, expected)
        pd.testing.assert_index_equal(selected.grouper.get_columns(), renamed)
        pd.testing.assert_index_equal(selected.columns, pd.Index(list("defabc")))
        pd.testing.assert_index_equal(wrapper.grouper.group_by, groups)

    def test_indexing(self):
        # not grouped
        pd.testing.assert_index_equal(sr2_wrapper.iloc[:2].index, pd.Index(["x2", "y2"], dtype="object", name="i2"))
        pd.testing.assert_index_equal(sr2_wrapper.iloc[:2].columns, pd.Index(["a2"], dtype="object"))
        assert sr2_wrapper.iloc[:2].ndim == 1
        pd.testing.assert_index_equal(df4_wrapper.iloc[0, :2].index, pd.Index(["a6", "b6"], dtype="object", name="c6"))
        pd.testing.assert_index_equal(df4_wrapper.iloc[0, :2].columns, pd.Index(["x6"], dtype="object", name="i6"))
        assert df4_wrapper.iloc[0, :2].ndim == 1
        pd.testing.assert_index_equal(df4_wrapper.iloc[:2, 0].index, pd.Index(["x6", "y6"], dtype="object", name="i6"))
        pd.testing.assert_index_equal(df4_wrapper.iloc[:2, 0].columns, pd.Index(["a6"], dtype="object", name="c6"))
        assert df4_wrapper.iloc[:2, 0].ndim == 1
        pd.testing.assert_index_equal(
            df4_wrapper.iloc[:2, [0]].index, pd.Index(["x6", "y6"], dtype="object", name="i6")
        )
        pd.testing.assert_index_equal(df4_wrapper.iloc[:2, [0]].columns, pd.Index(["a6"], dtype="object", name="c6"))
        assert df4_wrapper.iloc[:2, [0]].ndim == 2
        pd.testing.assert_index_equal(df4_wrapper.iloc[:2, :2].index, pd.Index(["x6", "y6"], dtype="object", name="i6"))
        pd.testing.assert_index_equal(
            df4_wrapper.iloc[:2, :2].columns, pd.Index(["a6", "b6"], dtype="object", name="c6")
        )
        assert df4_wrapper.iloc[:2, :2].ndim == 2

        # not grouped, column only
        pd.testing.assert_index_equal(
            df4_wrapper_co.iloc[0].index, pd.Index(["x6", "y6", "z6"], dtype="object", name="i6")
        )
        pd.testing.assert_index_equal(df4_wrapper_co.iloc[0].columns, pd.Index(["a6"], dtype="object", name="c6"))
        assert df4_wrapper_co.iloc[0].ndim == 1
        pd.testing.assert_index_equal(
            df4_wrapper_co.iloc[[0]].index, pd.Index(["x6", "y6", "z6"], dtype="object", name="i6")
        )
        pd.testing.assert_index_equal(df4_wrapper_co.iloc[[0]].columns, pd.Index(["a6"], dtype="object", name="c6"))
        assert df4_wrapper_co.iloc[[0]].ndim == 2
        pd.testing.assert_index_equal(
            df4_wrapper_co.iloc[:2].index, pd.Index(["x6", "y6", "z6"], dtype="object", name="i6")
        )
        pd.testing.assert_index_equal(
            df4_wrapper_co.iloc[:2].columns, pd.Index(["a6", "b6"], dtype="object", name="c6")
        )
        assert df4_wrapper_co.iloc[:2].ndim == 2

        # grouped
        pd.testing.assert_index_equal(
            sr2_grouped_wrapper.iloc[:2].index, pd.Index(["x2", "y2"], dtype="object", name="i2")
        )
        pd.testing.assert_index_equal(sr2_grouped_wrapper.iloc[:2].columns, pd.Index(["a2"], dtype="object"))
        assert sr2_grouped_wrapper.iloc[:2].ndim == 1
        assert sr2_grouped_wrapper.iloc[:2].grouped_ndim == 1
        pd.testing.assert_index_equal(sr2_grouped_wrapper.iloc[:2].grouper.group_by, pd.Index(["g1"], dtype="object"))
        pd.testing.assert_index_equal(
            df4_grouped_wrapper.iloc[:2, 0].index, pd.Index(["x6", "y6"], dtype="object", name="i6")
        )
        pd.testing.assert_index_equal(
            df4_grouped_wrapper.iloc[:2, 0].columns, pd.Index(["a6", "b6"], dtype="object", name="c6")
        )
        assert df4_grouped_wrapper.iloc[:2, 0].ndim == 2
        assert df4_grouped_wrapper.iloc[:2, 0].grouped_ndim == 1
        pd.testing.assert_index_equal(
            df4_grouped_wrapper.iloc[:2, 0].grouper.group_by, pd.Index(["g1", "g1"], dtype="object")
        )
        pd.testing.assert_index_equal(
            df4_grouped_wrapper.iloc[:2, 1].index, pd.Index(["x6", "y6"], dtype="object", name="i6")
        )
        pd.testing.assert_index_equal(
            df4_grouped_wrapper.iloc[:2, 1].columns, pd.Index(["c6"], dtype="object", name="c6")
        )
        assert df4_grouped_wrapper.iloc[:2, 1].ndim == 1
        assert df4_grouped_wrapper.iloc[:2, 1].grouped_ndim == 1
        pd.testing.assert_index_equal(
            df4_grouped_wrapper.iloc[:2, 1].grouper.group_by, pd.Index(["g2"], dtype="object")
        )
        pd.testing.assert_index_equal(
            df4_grouped_wrapper.iloc[:2, [1]].index, pd.Index(["x6", "y6"], dtype="object", name="i6")
        )
        pd.testing.assert_index_equal(
            df4_grouped_wrapper.iloc[:2, [1]].columns, pd.Index(["c6"], dtype="object", name="c6")
        )
        assert df4_grouped_wrapper.iloc[:2, [1]].ndim == 2
        assert df4_grouped_wrapper.iloc[:2, [1]].grouped_ndim == 2
        pd.testing.assert_index_equal(
            df4_grouped_wrapper.iloc[:2, [1]].grouper.group_by, pd.Index(["g2"], dtype="object")
        )
        pd.testing.assert_index_equal(
            df4_grouped_wrapper.iloc[:2, :2].index, pd.Index(["x6", "y6"], dtype="object", name="i6")
        )
        pd.testing.assert_index_equal(
            df4_grouped_wrapper.iloc[:2, :2].columns, pd.Index(["a6", "b6", "c6"], dtype="object", name="c6")
        )
        assert df4_grouped_wrapper.iloc[:2, :2].ndim == 2
        assert df4_grouped_wrapper.iloc[:2, :2].grouped_ndim == 2
        pd.testing.assert_index_equal(
            df4_grouped_wrapper.iloc[:2, :2].grouper.group_by, pd.Index(["g1", "g1", "g2"], dtype="object")
        )

        # grouped, column only
        pd.testing.assert_index_equal(
            df4_grouped_wrapper_co.iloc[0].index, pd.Index(["x6", "y6", "z6"], dtype="object", name="i6")
        )
        pd.testing.assert_index_equal(
            df4_grouped_wrapper_co.iloc[0].columns, pd.Index(["a6", "b6"], dtype="object", name="c6")
        )
        assert df4_grouped_wrapper_co.iloc[0].ndim == 2
        assert df4_grouped_wrapper_co.iloc[0].grouped_ndim == 1
        pd.testing.assert_index_equal(
            df4_grouped_wrapper_co.iloc[0].grouper.group_by, pd.Index(["g1", "g1"], dtype="object")
        )
        pd.testing.assert_index_equal(
            df4_grouped_wrapper_co.iloc[1].index, pd.Index(["x6", "y6", "z6"], dtype="object", name="i6")
        )
        pd.testing.assert_index_equal(
            df4_grouped_wrapper_co.iloc[1].columns, pd.Index(["c6"], dtype="object", name="c6")
        )
        assert df4_grouped_wrapper_co.iloc[1].ndim == 1
        assert df4_grouped_wrapper_co.iloc[1].grouped_ndim == 1
        pd.testing.assert_index_equal(df4_grouped_wrapper_co.iloc[1].grouper.group_by, pd.Index(["g2"], dtype="object"))
        pd.testing.assert_index_equal(
            df4_grouped_wrapper_co.iloc[[1]].index, pd.Index(["x6", "y6", "z6"], dtype="object", name="i6")
        )
        pd.testing.assert_index_equal(
            df4_grouped_wrapper_co.iloc[[1]].columns, pd.Index(["c6"], dtype="object", name="c6")
        )
        assert df4_grouped_wrapper_co.iloc[[1]].ndim == 2
        assert df4_grouped_wrapper_co.iloc[[1]].grouped_ndim == 2
        pd.testing.assert_index_equal(
            df4_grouped_wrapper_co.iloc[[1]].grouper.group_by, pd.Index(["g2"], dtype="object")
        )
        pd.testing.assert_index_equal(
            df4_grouped_wrapper_co.iloc[:2].index, pd.Index(["x6", "y6", "z6"], dtype="object", name="i6")
        )
        pd.testing.assert_index_equal(
            df4_grouped_wrapper_co.iloc[:2].columns, pd.Index(["a6", "b6", "c6"], dtype="object", name="c6")
        )
        assert df4_grouped_wrapper_co.iloc[:2].ndim == 2
        assert df4_grouped_wrapper_co.iloc[:2].grouped_ndim == 2
        pd.testing.assert_index_equal(
            df4_grouped_wrapper_co.iloc[:2].grouper.group_by, pd.Index(["g1", "g1", "g2"], dtype="object")
        )

    def test_from_obj(self):
        assert array_wrapper.ArrayWrapper.from_obj(sr2) == sr2_wrapper
        assert array_wrapper.ArrayWrapper.from_obj(df4) == df4_wrapper
        assert array_wrapper.ArrayWrapper.from_obj(sr2, column_only_select=True) == sr2_wrapper_co
        assert array_wrapper.ArrayWrapper.from_obj(df4, column_only_select=True) == df4_wrapper_co

    def test_from_shape(self):
        assert array_wrapper.ArrayWrapper.from_shape((3,)) == array_wrapper.ArrayWrapper(
            pd.RangeIndex(start=0, stop=3, step=1), pd.RangeIndex(start=0, stop=1, step=1), 1
        )
        assert array_wrapper.ArrayWrapper.from_shape((3, 3)) == array_wrapper.ArrayWrapper.from_obj(
            pd.DataFrame(np.empty((3, 3)))
        )

    def test_columns(self):
        pd.testing.assert_index_equal(df4_wrapper.columns, df4.columns)
        pd.testing.assert_index_equal(df4_grouped_wrapper.columns, df4.columns)
        pd.testing.assert_index_equal(df4_grouped_wrapper.get_columns(), pd.Index(["g1", "g2"], dtype="object"))

    def test_name(self):
        assert sr2_wrapper.name == "a2"
        assert df4_wrapper.name is None
        assert array_wrapper.ArrayWrapper.from_obj(pd.Series([0])).name is None
        assert sr2_grouped_wrapper.name == "a2"
        assert sr2_grouped_wrapper.get_name() == "g1"
        assert df4_grouped_wrapper.name is None
        assert df4_grouped_wrapper.get_name() is None

    def test_ndim(self):
        assert sr2_wrapper.ndim == 1
        assert df4_wrapper.ndim == 2
        assert sr2_grouped_wrapper.ndim == 1
        assert sr2_grouped_wrapper.get_ndim() == 1
        assert df4_grouped_wrapper.ndim == 2
        assert df4_grouped_wrapper.get_ndim() == 2
        assert df4_grouped_wrapper["g1"].ndim == 2
        assert df4_grouped_wrapper["g1"].get_ndim() == 1
        assert df4_grouped_wrapper["g2"].ndim == 1
        assert df4_grouped_wrapper["g2"].get_ndim() == 1

    def test_shape(self):
        assert sr2_wrapper.shape == (3,)
        assert df4_wrapper.shape == (3, 3)
        assert sr2_grouped_wrapper.shape == (3,)
        assert sr2_grouped_wrapper.get_shape() == (3,)
        assert df4_grouped_wrapper.shape == (3, 3)
        assert df4_grouped_wrapper.get_shape() == (3, 2)

    def test_shape_2d(self):
        assert sr2_wrapper.shape_2d == (3, 1)
        assert df4_wrapper.shape_2d == (3, 3)
        assert sr2_grouped_wrapper.shape_2d == (3, 1)
        assert sr2_grouped_wrapper.get_shape_2d() == (3, 1)
        assert df4_grouped_wrapper.shape_2d == (3, 3)
        assert df4_grouped_wrapper.get_shape_2d() == (3, 2)

    def test_freq(self):
        assert sr2_wrapper.freq is None
        assert sr2_wrapper.replace(freq="1D").freq == day_dt
        assert (
            sr2_wrapper.replace(
                index=pd.DatetimeIndex([datetime(2020, 1, 1), datetime(2020, 1, 2), datetime(2020, 1, 3)], freq="1D")
            ).freq
            == day_dt
        )
        assert (
            sr2_wrapper.replace(index=pd.Index([datetime(2020, 1, 1), datetime(2020, 1, 2), datetime(2020, 1, 3)])).freq
            == day_dt
        )
        non_fixed_indexes = [
            pd.bdate_range("2020-01-01", periods=5, freq="B"),
            pd.DatetimeIndex(["2020-01-02", "2020-01-03", "2020-01-06"], tz="UTC"),
            pd.date_range("2020-01-01", periods=5, freq="W"),
            pd.DatetimeIndex(["2020-01-05", "2020-01-12", "2020-01-19"]),
            pd.date_range("2020-01-01", periods=5, freq="ME"),
            pd.DatetimeIndex(["2020-01-31", "2020-02-29", "2020-03-31"]),
            pd.period_range("2020-01-01", periods=5, freq="M"),
        ]
        for idx in non_fixed_indexes:
            assert sr2_wrapper.replace(index=idx).freq is None
            assert sr2_wrapper.replace(index=idx, freq="1D").freq == day_dt
        for bad_freq in ["", "bad", "B", "W-SUN", "ME", pd.offsets.BusinessDay(), pd.offsets.MonthEnd()]:
            with pytest.raises(ValueError):
                _ = sr2_wrapper.replace(freq=bad_freq).freq

    def test_to_timedelta(self):
        sr = pd.Series([1, 2, np.nan], index=["x", "y", "z"], name="name")
        pd.testing.assert_series_equal(
            array_wrapper.ArrayWrapper.from_obj(sr, freq="1 days").to_timedelta(sr),
            pd.Series(
                np.array([86400000000000, 172800000000000, "NaT"], dtype="timedelta64[ns]"),
                index=sr.index,
                name=sr.name,
            ),
        )
        df = sr.to_frame()
        pd.testing.assert_frame_equal(
            array_wrapper.ArrayWrapper.from_obj(df, freq="1 days").to_timedelta(df),
            pd.DataFrame(
                np.array([86400000000000, 172800000000000, "NaT"], dtype="timedelta64[ns]"),
                index=df.index,
                columns=df.columns,
            ),
        )
        bday_sr = pd.Series([1, 2, 3], index=pd.bdate_range("2020-01-01", periods=3, freq="B"))
        with pytest.warns(UserWarning, match="Couldn't parse the frequency"):
            out = array_wrapper.ArrayWrapper.from_obj(bday_sr).to_timedelta(bday_sr)
        pd.testing.assert_series_equal(out, bday_sr)

    def test_wrap(self):
        pd.testing.assert_series_equal(
            array_wrapper.ArrayWrapper(index=sr1.index, columns=[0], ndim=1).wrap(a1),  # empty
            pd.Series(a1, index=sr1.index, name=None),
        )
        pd.testing.assert_series_equal(
            array_wrapper.ArrayWrapper(index=sr1.index, columns=[sr1.name], ndim=1).wrap(a1),
            pd.Series(a1, index=sr1.index, name=sr1.name),
        )
        pd.testing.assert_frame_equal(
            array_wrapper.ArrayWrapper(index=sr1.index, columns=[sr1.name], ndim=2).wrap(a1),
            pd.DataFrame(a1, index=sr1.index, columns=[sr1.name]),
        )
        pd.testing.assert_series_equal(
            array_wrapper.ArrayWrapper(index=sr2.index, columns=[sr2.name], ndim=1).wrap(a2),
            pd.Series(a2, index=sr2.index, name=sr2.name),
        )
        pd.testing.assert_frame_equal(
            array_wrapper.ArrayWrapper(index=sr2.index, columns=[sr2.name], ndim=2).wrap(a2),
            pd.DataFrame(a2, index=sr2.index, columns=[sr2.name]),
        )
        pd.testing.assert_series_equal(
            array_wrapper.ArrayWrapper(index=df2.index, columns=df2.columns, ndim=1).wrap(a2),
            pd.Series(a2, index=df2.index, name=df2.columns[0]),
        )
        pd.testing.assert_frame_equal(
            array_wrapper.ArrayWrapper(index=df2.index, columns=df2.columns, ndim=2).wrap(a2),
            pd.DataFrame(a2, index=df2.index, columns=df2.columns),
        )
        pd.testing.assert_frame_equal(
            array_wrapper.ArrayWrapper.from_obj(df2).wrap(a2, index=df4.index),
            pd.DataFrame(a2, index=df4.index, columns=df2.columns),
        )
        pd.testing.assert_frame_equal(
            array_wrapper.ArrayWrapper(index=df4.index, columns=df4.columns, ndim=2).wrap(
                np.array([[0, 0, np.nan], [1, np.nan, 1], [2, 2, np.nan]]), fillna=-1
            ),
            pd.DataFrame([[0.0, 0.0, -1.0], [1.0, -1.0, 1.0], [2.0, 2.0, -1.0]], index=df4.index, columns=df4.columns),
        )
        pd.testing.assert_frame_equal(
            array_wrapper.ArrayWrapper(index=df4.index, columns=df4.columns, ndim=2).wrap(
                np.array([[0, 0, 0], [1, 1, 1], [2, 2, 2]]), to_index=True
            ),
            pd.DataFrame(
                [["x6", "x6", "x6"], ["y6", "y6", "y6"], ["z6", "z6", "z6"]], index=df4.index, columns=df4.columns
            ),
        )
        pd.testing.assert_frame_equal(
            array_wrapper.ArrayWrapper(index=df4.index, columns=df4.columns, ndim=2, freq="d").wrap(
                np.array([[0, 0, 0], [1, 1, 1], [2, 2, 2]]), to_timedelta=True
            ),
            pd.DataFrame(
                [
                    [pd.Timedelta(days=0), pd.Timedelta(days=0), pd.Timedelta(days=0)],
                    [pd.Timedelta(days=1), pd.Timedelta(days=1), pd.Timedelta(days=1)],
                    [pd.Timedelta(days=2), pd.Timedelta(days=2), pd.Timedelta(days=2)],
                ],
                index=df4.index,
                columns=df4.columns,
            ),
        )

    def test_wrap_reduced(self):
        # sr to value
        assert sr2_wrapper.wrap_reduced(0) == 0
        assert sr2_wrapper.wrap_reduced(np.array([0])) == 0  # result of computation on 2d
        assert np.isscalar(sr2_wrapper.wrap_reduced(0.5))
        # sr to array
        pd.testing.assert_series_equal(
            sr2_wrapper.wrap_reduced(np.array([0, 1])), pd.Series(np.array([0, 1]), name=sr2.name)
        )
        pd.testing.assert_series_equal(
            sr2_wrapper.wrap_reduced(np.array([0, 1]), name_or_index=["x", "y"]),
            pd.Series(np.array([0, 1]), index=["x", "y"], name=sr2.name),
        )
        pd.testing.assert_series_equal(
            sr2_wrapper.wrap_reduced(np.array([0, 1]), name_or_index=["x", "y"], columns=[0]),
            pd.Series(np.array([0, 1]), index=["x", "y"], name=None),
        )
        # df to value
        assert df2_wrapper.wrap_reduced(0) == 0
        assert df4_wrapper.wrap_reduced(0) == 0
        # df to value per column
        pd.testing.assert_series_equal(
            df4_wrapper.wrap_reduced(np.array([0, 1, 2]), name_or_index="test"),
            pd.Series(np.array([0, 1, 2]), index=df4.columns, name="test"),
        )
        pd.testing.assert_series_equal(
            df4_wrapper.wrap_reduced(np.array([0, 1, 2]), columns=["m", "n", "l"], name_or_index="test"),
            pd.Series(np.array([0, 1, 2]), index=["m", "n", "l"], name="test"),
        )
        # df to array per column
        pd.testing.assert_frame_equal(
            df4_wrapper.wrap_reduced(np.array([[0, 1, 2], [3, 4, 5]]), name_or_index=["x", "y"]),
            pd.DataFrame(np.array([[0, 1, 2], [3, 4, 5]]), index=["x", "y"], columns=df4.columns),
        )
        pd.testing.assert_frame_equal(
            df4_wrapper.wrap_reduced(
                np.array([[0, 1, 2], [3, 4, 5]]), name_or_index=["x", "y"], columns=["m", "n", "l"]
            ),
            pd.DataFrame(np.array([[0, 1, 2], [3, 4, 5]]), index=["x", "y"], columns=["m", "n", "l"]),
        )

    def test_wrap_fillna_no_mutation_and_readonly(self):
        # wrap: does not mutate caller array in-place and preserves dtype
        src_1d = np.array([1.0, np.nan, 3.0], dtype=np.float32)
        out_1d = sr2_wrapper.wrap(src_1d, fillna=0.0)
        assert np.isnan(src_1d[1])
        pd.testing.assert_series_equal(
            out_1d,
            pd.Series(np.array([1.0, 0.0, 3.0], dtype=np.float32), index=sr2.index, name=sr2.name),
        )

        # wrap: handles read-only broadcast arrays with and without NaNs
        ro_2d_nan = np.broadcast_to(np.array([1.0, np.nan, 3.0])[:, None], (3, 3))
        pd.testing.assert_frame_equal(
            df4_wrapper.wrap(ro_2d_nan, fillna=0.0),
            pd.DataFrame([[1.0, 1.0, 1.0], [0.0, 0.0, 0.0], [3.0, 3.0, 3.0]], index=df4.index, columns=df4.columns),
        )
        ro_2d_clean = np.broadcast_to(np.array([1.0, 2.0, 3.0])[:, None], (3, 3))
        pd.testing.assert_frame_equal(
            df4_wrapper.wrap(ro_2d_clean, fillna=0.0),
            pd.DataFrame([[1.0, 1.0, 1.0], [2.0, 2.0, 2.0], [3.0, 3.0, 3.0]], index=df4.index, columns=df4.columns),
        )

        # wrap_reduced: 1d writable array is not mutated and preserves dtype
        red_1d = np.array([1.0, np.nan, 3.0], dtype=np.float32)
        out_red_1d = df4_wrapper.wrap_reduced(red_1d, fillna=0.0)
        assert np.isnan(red_1d[1])
        pd.testing.assert_series_equal(
            out_red_1d,
            pd.Series(np.array([1.0, 0.0, 3.0], dtype=np.float32), index=df4.columns),
        )

        # wrap_reduced: read-only 1d and 2d broadcast arrays (with and without NaNs)
        ro_red_1d_nan = np.broadcast_to(np.array([np.nan]), (3,))
        pd.testing.assert_series_equal(
            df4_wrapper.wrap_reduced(ro_red_1d_nan, fillna=0.0),
            pd.Series([0.0, 0.0, 0.0], index=df4.columns),
        )
        ro_red_1d_clean = np.broadcast_to(np.array([2.0]), (3,))
        pd.testing.assert_series_equal(
            df4_wrapper.wrap_reduced(ro_red_1d_clean, fillna=0.0),
            pd.Series([2.0, 2.0, 2.0], index=df4.columns),
        )
        ro_red_2d_nan = np.broadcast_to(np.array([1.0, np.nan])[:, None], (2, 3))
        pd.testing.assert_frame_equal(
            df4_wrapper.wrap_reduced(ro_red_2d_nan, name_or_index=["r1", "r2"], fillna=-1.0),
            pd.DataFrame([[1.0, 1.0, 1.0], [-1.0, -1.0, -1.0]], index=["r1", "r2"], columns=df4.columns),
        )

        # wrap_reduced: 0d writable and read-only arrays
        src_0d = np.array(np.nan)
        assert sr2_wrapper.wrap_reduced(src_0d, fillna=0.0) == 0.0
        assert np.isnan(src_0d)
        ro_0d = np.array(np.nan)
        ro_0d.setflags(write=False)
        assert sr2_wrapper.wrap_reduced(ro_0d, fillna=0.0) == 0.0

        # wrap_reduced: to_index=True default fillna=-1 on read-only array
        ro_idx = np.array([0.0, np.nan, 2.0])
        ro_idx.setflags(write=False)
        pd.testing.assert_series_equal(
            df4_wrapper.wrap_reduced(ro_idx, to_index=True),
            pd.Series(["x6", np.nan, "z6"], index=df4.columns),
        )

    def test_grouped_wrapping(self):
        pd.testing.assert_frame_equal(
            df4_grouped_wrapper_co.wrap(np.array([[1, 2], [3, 4], [5, 6]])),
            pd.DataFrame(
                np.array([[1, 2], [3, 4], [5, 6]]), index=df4.index, columns=pd.Index(["g1", "g2"], dtype="object")
            ),
        )
        pd.testing.assert_series_equal(
            df4_grouped_wrapper_co.wrap_reduced(np.array([1, 2])),
            pd.Series(np.array([1, 2]), index=pd.Index(["g1", "g2"], dtype="object")),
        )
        pd.testing.assert_frame_equal(
            df4_grouped_wrapper_co.wrap(np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]]), group_by=False),
            pd.DataFrame(np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]]), index=df4.index, columns=df4.columns),
        )
        pd.testing.assert_series_equal(
            df4_grouped_wrapper_co.wrap_reduced(np.array([1, 2, 3]), group_by=False),
            pd.Series(np.array([1, 2, 3]), index=df4.columns),
        )
        pd.testing.assert_series_equal(
            df4_grouped_wrapper_co.iloc[0].wrap(np.array([1, 2, 3])),
            pd.Series(np.array([1, 2, 3]), index=df4.index, name="g1"),
        )
        assert df4_grouped_wrapper_co.iloc[0].wrap_reduced(np.array([1])) == 1
        pd.testing.assert_series_equal(
            df4_grouped_wrapper_co.iloc[0].wrap(np.array([[1], [2], [3]])),
            pd.Series(np.array([1, 2, 3]), index=df4.index, name="g1"),
        )
        pd.testing.assert_frame_equal(
            df4_grouped_wrapper_co.iloc[0].wrap(np.array([[1, 2], [3, 4], [5, 6]]), group_by=False),
            pd.DataFrame(np.array([[1, 2], [3, 4], [5, 6]]), index=df4.index, columns=df4.columns[:2]),
        )
        pd.testing.assert_series_equal(
            df4_grouped_wrapper_co.iloc[0].wrap_reduced(np.array([1, 2]), group_by=False),
            pd.Series(np.array([1, 2]), index=df4.columns[:2]),
        )
        pd.testing.assert_frame_equal(
            df4_grouped_wrapper_co.iloc[[0]].wrap(np.array([1, 2, 3])),
            pd.DataFrame(np.array([[1], [2], [3]]), index=df4.index, columns=pd.Index(["g1"], dtype="object")),
        )
        pd.testing.assert_series_equal(
            df4_grouped_wrapper_co.iloc[[0]].wrap_reduced(np.array([1])),
            pd.Series(np.array([1]), index=pd.Index(["g1"], dtype="object")),
        )
        pd.testing.assert_frame_equal(
            df4_grouped_wrapper_co.iloc[[0]].wrap(np.array([[1, 2], [3, 4], [5, 6]]), group_by=False),
            pd.DataFrame(np.array([[1, 2], [3, 4], [5, 6]]), index=df4.index, columns=df4.columns[:2]),
        )
        pd.testing.assert_series_equal(
            df4_grouped_wrapper_co.iloc[[0]].wrap_reduced(np.array([1, 2]), group_by=False),
            pd.Series(np.array([1, 2]), index=df4.columns[:2]),
        )
        pd.testing.assert_series_equal(
            df4_grouped_wrapper_co.iloc[1].wrap(np.array([1, 2, 3])),
            pd.Series(np.array([1, 2, 3]), index=df4.index, name="g2"),
        )
        assert df4_grouped_wrapper_co.iloc[1].wrap_reduced(np.array([1])) == 1
        pd.testing.assert_series_equal(
            df4_grouped_wrapper_co.iloc[1].wrap(np.array([1, 2, 3]), group_by=False),
            pd.Series(np.array([1, 2, 3]), index=df4.index, name=df4.columns[2]),
        )
        assert df4_grouped_wrapper_co.iloc[1].wrap_reduced(np.array([1]), group_by=False) == 1
        pd.testing.assert_frame_equal(
            df4_grouped_wrapper_co.iloc[[1]].wrap(np.array([1, 2, 3])),
            pd.DataFrame(np.array([[1], [2], [3]]), index=df4.index, columns=pd.Index(["g2"], dtype="object")),
        )
        pd.testing.assert_series_equal(
            df4_grouped_wrapper_co.iloc[[1]].wrap_reduced(np.array([1])),
            pd.Series(np.array([1]), index=pd.Index(["g2"], dtype="object")),
        )
        pd.testing.assert_frame_equal(
            df4_grouped_wrapper_co.iloc[[1]].wrap(np.array([1, 2, 3]), group_by=False),
            pd.DataFrame(np.array([[1], [2], [3]]), index=df4.index, columns=df4.columns[2:]),
        )
        pd.testing.assert_series_equal(
            df4_grouped_wrapper_co.iloc[[1]].wrap_reduced(np.array([1]), group_by=False),
            pd.Series(np.array([1]), index=df4.columns[2:]),
        )

    def test_dummy(self):
        pd.testing.assert_index_equal(sr2_wrapper.dummy().index, sr2_wrapper.index)
        pd.testing.assert_index_equal(sr2_wrapper.dummy().to_frame().columns, sr2_wrapper.columns)
        pd.testing.assert_index_equal(df4_wrapper.dummy().index, df4_wrapper.index)
        pd.testing.assert_index_equal(df4_wrapper.dummy().columns, df4_wrapper.columns)
        pd.testing.assert_index_equal(sr2_grouped_wrapper.dummy().index, sr2_grouped_wrapper.index)
        pd.testing.assert_index_equal(sr2_grouped_wrapper.dummy().to_frame().columns, sr2_grouped_wrapper.get_columns())
        pd.testing.assert_index_equal(df4_grouped_wrapper.dummy().index, df4_grouped_wrapper.index)
        pd.testing.assert_index_equal(df4_grouped_wrapper.dummy().columns, df4_grouped_wrapper.get_columns())

    def test_fill_reduced(self):
        assert sr2_wrapper.fill_reduced(0.0) == 0.0
        assert array_wrapper.ArrayWrapper.from_obj(sr1).fill_reduced(0.0) == 0.0
        pd.testing.assert_series_equal(
            df2_wrapper.fill_reduced(0.0),
            pd.Series([0.0], index=df2_wrapper.columns),
        )
        pd.testing.assert_series_equal(
            df4_wrapper.fill_reduced(0.0),
            pd.Series([0.0, 0.0, 0.0], index=df4_wrapper.columns),
        )
        df3_wrapper = array_wrapper.ArrayWrapper.from_obj(df3)
        pd.testing.assert_series_equal(
            df3_wrapper.fill_reduced(0.0),
            pd.Series([0.0, 0.0, 0.0], index=df3_wrapper.columns),
        )
        assert sr2_grouped_wrapper.fill_reduced(0.0) == 0.0
        pd.testing.assert_series_equal(
            df4_grouped_wrapper.fill_reduced(0.0),
            pd.Series([0.0, 0.0], index=df4_grouped_wrapper.get_columns()),
        )
        pd.testing.assert_series_equal(
            df4_grouped_wrapper.fill_reduced(0.0, group_by=False),
            pd.Series([0.0, 0.0, 0.0], index=df4_wrapper.columns),
        )
        assert df4_wrapper.fill_reduced(0.0, group_by=True) == 0.0
        pd.testing.assert_series_equal(
            df4_wrapper.fill_reduced(0, name_or_index="test", dtype=np.float64),
            pd.Series([0.0, 0.0, 0.0], index=df4_wrapper.columns, name="test", dtype=np.float64),
        )
        pd.testing.assert_series_equal(
            df4_wrapper.fill_reduced(np.nan, fillna=-1.0),
            pd.Series([-1.0, -1.0, -1.0], index=df4_wrapper.columns),
        )
        assert sr2_wrapper.fill_reduced(1, to_index=True) == "y2"
        pd.testing.assert_series_equal(
            df4_wrapper.fill_reduced(1, to_index=True),
            pd.Series(["y6", "y6", "y6"], index=df4_wrapper.columns),
        )
        pd.testing.assert_series_equal(
            df4_wrapper.replace(freq="D").fill_reduced(2, to_timedelta=True),
            pd.Series([pd.Timedelta(days=2)] * 3, index=df4_wrapper.columns),
        )


sr2_wrapping = array_wrapper.Wrapping(sr2_wrapper)
df4_wrapping = array_wrapper.Wrapping(df4_wrapper)

sr2_grouped_wrapping = array_wrapper.Wrapping(sr2_grouped_wrapper)
df4_grouped_wrapping = array_wrapper.Wrapping(df4_grouped_wrapper)


class TestWrapping:
    def test_regroup(self):
        assert df4_wrapping.regroup(None) == df4_wrapping
        assert df4_wrapping.regroup(False) == df4_wrapping
        assert df4_grouped_wrapping.regroup(None) == df4_grouped_wrapping
        assert df4_grouped_wrapping.regroup(df4_grouped_wrapper.grouper.group_by) == df4_grouped_wrapping
        pd.testing.assert_index_equal(
            df4_wrapping.regroup(df4_grouped_wrapper.grouper.group_by).wrapper.grouper.group_by,
            df4_grouped_wrapper.grouper.group_by,
        )
        assert df4_grouped_wrapping.regroup(False).wrapper.grouper.group_by is None

    @pytest.mark.parametrize("index_cls", [list, pd.Index])
    def test_regroup_group_count(self, index_cls):
        one_group, two_groups = index_cls(["g1", "g1", "g1"]), index_cls(["g1", "g1", "g2"])
        wrapper = array_wrapper.ArrayWrapper.from_obj(df4)
        assert wrapper.regroup(one_group).regroup(two_groups).grouped_ndim == 2
        assert wrapper.regroup(two_groups).regroup(one_group).grouped_ndim == 1
        pd.testing.assert_series_equal(
            wrapper.regroup(one_group).wrap_reduced(np.array([1, 2]), group_by=two_groups),
            pd.Series([1, 2], index=["g1", "g2"]),
        )
        assert wrapper.regroup(two_groups).wrap_reduced(np.array([1]), group_by=one_group) == 1

    def test_select_one(self):
        assert sr2_wrapping.select_one() == sr2_wrapping
        assert sr2_grouped_wrapping.select_one() == sr2_grouped_wrapping
        pd.testing.assert_index_equal(
            df4_wrapping.select_one(column="a6").wrapper.get_columns(), pd.Index(["a6"], dtype="object", name="c6")
        )
        pd.testing.assert_index_equal(
            df4_grouped_wrapping.select_one(column="g1").wrapper.get_columns(), pd.Index(["g1"], dtype="object")
        )
        with pytest.raises(Exception):
            df4_wrapping.select_one()
        with pytest.raises(Exception):
            df4_grouped_wrapping.select_one()

    def test_select_one_from_obj(self):
        pd.testing.assert_series_equal(array_wrapper.Wrapping.select_one_from_obj(sr2, sr2_wrapper), sr2)
        with pytest.raises(TypeError, match="already contains one column"):
            array_wrapper.Wrapping.select_one_from_obj(sr2, sr2_wrapper, column=0)

        with pytest.raises(TypeError, match="Only one column is allowed"):
            array_wrapper.Wrapping.select_one_from_obj(df4, df4_wrapper)
        pd.testing.assert_series_equal(
            array_wrapper.Wrapping.select_one_from_obj(df4, df4_wrapper, column="a6"), df4["a6"]
        )
        pd.testing.assert_series_equal(
            array_wrapper.Wrapping.select_one_from_obj(df4, df4_wrapper, column=0), df4.iloc[:, 0]
        )

        df4_grouped_obj = df4_grouped_wrapper.wrap(np.array([[1, 2], [3, 4], [5, 6]]))
        with pytest.raises(TypeError, match="Only one group is allowed"):
            array_wrapper.Wrapping.select_one_from_obj(df4_grouped_obj, df4_grouped_wrapper)
        pd.testing.assert_series_equal(
            array_wrapper.Wrapping.select_one_from_obj(df4_grouped_obj, df4_grouped_wrapper, column="g1"),
            df4_grouped_obj["g1"],
        )
        pd.testing.assert_series_equal(
            array_wrapper.Wrapping.select_one_from_obj(df4_grouped_obj, df4_grouped_wrapper, column=0),
            df4_grouped_obj.iloc[:, 0],
        )

        # 2D wrapper grouped into 1 group (ndim=2, grouped_ndim=1)
        single_group_wrapper = df4_wrapper.regroup(True)
        single_group_obj = single_group_wrapper.wrap(np.array([10, 20, 30]))
        pd.testing.assert_series_equal(
            array_wrapper.Wrapping.select_one_from_obj(single_group_obj, single_group_wrapper), single_group_obj
        )
        with pytest.raises(TypeError, match="already contains one group"):
            array_wrapper.Wrapping.select_one_from_obj(single_group_obj, single_group_wrapper, column=0)
        with pytest.raises(TypeError, match="already contains one group"):
            array_wrapper.Wrapping.select_one_from_obj(single_group_obj, single_group_wrapper, column="group")

        # 1D wrapper grouped into 1 group (ndim=1, grouped_ndim=1)
        sr2_grouped_obj = sr2_grouped_wrapper.wrap(np.array([1, 2, 3]))
        pd.testing.assert_series_equal(
            array_wrapper.Wrapping.select_one_from_obj(sr2_grouped_obj, sr2_grouped_wrapper), sr2_grouped_obj
        )
        with pytest.raises(TypeError, match="already contains one group"):
            array_wrapper.Wrapping.select_one_from_obj(sr2_grouped_obj, sr2_grouped_wrapper, column=0)

        # 1D wrapper with 2D grouped_ndim (ndim=1, grouped_ndim=2)
        sr2_grouped_2d_wrapper = array_wrapper.ArrayWrapper.from_obj(sr2, group_by=True, grouped_ndim=2)
        sr2_grouped_2d_obj = pd.DataFrame([[1], [2], [3]], index=sr2.index, columns=["group"])
        pd.testing.assert_series_equal(
            array_wrapper.Wrapping.select_one_from_obj(sr2_grouped_2d_obj, sr2_grouped_2d_wrapper, column="group"),
            sr2_grouped_2d_obj["group"],
        )
        pd.testing.assert_series_equal(
            array_wrapper.Wrapping.select_one_from_obj(sr2_grouped_2d_obj, sr2_grouped_2d_wrapper, column=0),
            sr2_grouped_2d_obj.iloc[:, 0],
        )


# ############# index_fns.py ############# #


class TestIndexFns:
    def test_get_index(self):
        pd.testing.assert_index_equal(index_fns.get_index(sr1, 0), sr1.index)
        pd.testing.assert_index_equal(index_fns.get_index(sr1, 1), pd.Index([sr1.name]))
        pd.testing.assert_index_equal(index_fns.get_index(pd.Series([1, 2, 3]), 1), pd.Index([0]))  # empty
        pd.testing.assert_index_equal(index_fns.get_index(df1, 0), df1.index)
        pd.testing.assert_index_equal(index_fns.get_index(df1, 1), df1.columns)

    def test_index_from_values(self):
        pd.testing.assert_index_equal(
            index_fns.index_from_values([0.1, 0.2], name="a"), pd.Index([0.1, 0.2], dtype="float64", name="a")
        )
        pd.testing.assert_index_equal(
            index_fns.index_from_values(np.tile(np.arange(1, 4)[:, None][:, None], (1, 3, 3)), name="b"),
            pd.Index([1, 2, 3], dtype="int64", name="b"),
        )
        pd.testing.assert_index_equal(
            index_fns.index_from_values(np.random.uniform(size=(3, 3, 3)), name="c"),
            pd.Index(["array_0", "array_1", "array_2"], dtype="object", name="c"),
        )
        pd.testing.assert_index_equal(
            index_fns.index_from_values([(1, 2), (3, 4), (5, 6)], name="c"),
            pd.Index(["tuple_0", "tuple_1", "tuple_2"], dtype="object", name="c"),
        )

        class A:
            pass

        class B:
            pass

        class C:
            pass

        pd.testing.assert_index_equal(
            index_fns.index_from_values([A(), B(), C()], name="c"),
            pd.Index(["A_0", "B_1", "C_2"], dtype="object", name="c"),
        )

    def test_repeat_index(self):
        i = pd.Index([1, 2, 3], name="i")
        pd.testing.assert_index_equal(
            index_fns.repeat_index(i, 3), pd.Index([1, 1, 1, 2, 2, 2, 3, 3, 3], dtype="int64", name="i")
        )
        pd.testing.assert_index_equal(
            index_fns.repeat_index(multi_i, 3),
            pd.MultiIndex.from_tuples(
                [
                    ("x7", "x8"),
                    ("x7", "x8"),
                    ("x7", "x8"),
                    ("y7", "y8"),
                    ("y7", "y8"),
                    ("y7", "y8"),
                    ("z7", "z8"),
                    ("z7", "z8"),
                    ("z7", "z8"),
                ],
                names=["i7", "i8"],
            ),
        )
        pd.testing.assert_index_equal(index_fns.repeat_index([0], 3), pd.Index([0, 1, 2], dtype="int64"))  # empty
        pd.testing.assert_index_equal(
            index_fns.repeat_index(sr_none.index, 3), pd.RangeIndex(start=0, stop=3, step=1)  # simple range
        )

    def test_tile_index(self):
        i = pd.Index([1, 2, 3], name="i")
        pd.testing.assert_index_equal(
            index_fns.tile_index(i, 3), pd.Index([1, 2, 3, 1, 2, 3, 1, 2, 3], dtype="int64", name="i")
        )
        pd.testing.assert_index_equal(
            index_fns.tile_index(multi_i, 3),
            pd.MultiIndex.from_tuples(
                [
                    ("x7", "x8"),
                    ("y7", "y8"),
                    ("z7", "z8"),
                    ("x7", "x8"),
                    ("y7", "y8"),
                    ("z7", "z8"),
                    ("x7", "x8"),
                    ("y7", "y8"),
                    ("z7", "z8"),
                ],
                names=["i7", "i8"],
            ),
        )
        pd.testing.assert_index_equal(index_fns.tile_index([0], 3), pd.Index([0, 1, 2], dtype="int64"))  # empty
        pd.testing.assert_index_equal(
            index_fns.tile_index(sr_none.index, 3), pd.RangeIndex(start=0, stop=3, step=1)  # simple range
        )

    def test_stack_indexes(self):
        pd.testing.assert_index_equal(
            index_fns.stack_indexes([sr2.index, df2.index, df5.index]),
            pd.MultiIndex.from_tuples(
                [("x2", "x4", "x7", "x8"), ("y2", "y4", "y7", "y8"), ("z2", "z4", "z7", "z8")],
                names=["i2", "i4", "i7", "i8"],
            ),
        )
        pd.testing.assert_index_equal(
            index_fns.stack_indexes([sr2.index, df2.index, sr2.index], drop_duplicates=False),
            pd.MultiIndex.from_tuples(
                [("x2", "x4", "x2"), ("y2", "y4", "y2"), ("z2", "z4", "z2")], names=["i2", "i4", "i2"]
            ),
        )
        pd.testing.assert_index_equal(
            index_fns.stack_indexes([sr2.index, df2.index, sr2.index], drop_duplicates=True),
            pd.MultiIndex.from_tuples([("x4", "x2"), ("y4", "y2"), ("z4", "z2")], names=["i4", "i2"]),
        )
        pd.testing.assert_index_equal(
            index_fns.stack_indexes([pd.Index([1, 1]), pd.Index([2, 3])], drop_redundant=True), pd.Index([2, 3])
        )

    def test_combine_indexes(self):
        pd.testing.assert_index_equal(
            index_fns.combine_indexes([pd.Index([1]), pd.Index([2, 3])], drop_redundant=False),
            pd.MultiIndex.from_tuples([(1, 2), (1, 3)]),
        )
        pd.testing.assert_index_equal(
            index_fns.combine_indexes([pd.Index([1]), pd.Index([2, 3])], drop_redundant=True),
            pd.Index([2, 3], dtype="int64"),
        )
        pd.testing.assert_index_equal(
            index_fns.combine_indexes([pd.Index([1], name="i"), pd.Index([2, 3])], drop_redundant=True),
            pd.MultiIndex.from_tuples([(1, 2), (1, 3)], names=["i", None]),
        )
        pd.testing.assert_index_equal(
            index_fns.combine_indexes([pd.Index([1, 2]), pd.Index([3])], drop_redundant=False),
            pd.MultiIndex.from_tuples([(1, 3), (2, 3)]),
        )
        pd.testing.assert_index_equal(
            index_fns.combine_indexes([pd.Index([1, 2]), pd.Index([3])], drop_redundant=True),
            pd.Index([1, 2], dtype="int64"),
        )
        pd.testing.assert_index_equal(
            index_fns.combine_indexes([pd.Index([1]), pd.Index([2, 3])], drop_redundant=(False, True)),
            pd.Index([2, 3], dtype="int64"),
        )
        pd.testing.assert_index_equal(
            index_fns.combine_indexes([df2.index, df5.index]),
            pd.MultiIndex.from_tuples(
                [
                    ("x4", "x7", "x8"),
                    ("x4", "y7", "y8"),
                    ("x4", "z7", "z8"),
                    ("y4", "x7", "x8"),
                    ("y4", "y7", "y8"),
                    ("y4", "z7", "z8"),
                    ("z4", "x7", "x8"),
                    ("z4", "y7", "y8"),
                    ("z4", "z7", "z8"),
                ],
                names=["i4", "i7", "i8"],
            ),
        )

    def test_drop_levels(self):
        pd.testing.assert_index_equal(
            index_fns.drop_levels(multi_i, "i7"), pd.Index(["x8", "y8", "z8"], dtype="object", name="i8")
        )
        pd.testing.assert_index_equal(
            index_fns.drop_levels(multi_i, "i8"), pd.Index(["x7", "y7", "z7"], dtype="object", name="i7")
        )
        pd.testing.assert_index_equal(index_fns.drop_levels(multi_i, "i9", strict=False), multi_i)
        with pytest.raises(KeyError):
            _ = index_fns.drop_levels(multi_i, "i9")
        pd.testing.assert_index_equal(
            index_fns.drop_levels(multi_i, ["i7", "i8"], strict=False),  # won't do anything
            pd.MultiIndex.from_tuples([("x7", "x8"), ("y7", "y8"), ("z7", "z8")], names=["i7", "i8"]),
        )
        with pytest.raises(ValueError):
            _ = index_fns.drop_levels(multi_i, ["i7", "i8"])

        # Negative level indices
        pd.testing.assert_index_equal(
            index_fns.drop_levels(multi_i, -2, strict=False),
            pd.Index(["x8", "y8", "z8"], dtype="object", name="i8"),
        )
        pd.testing.assert_index_equal(
            index_fns.drop_levels(multi_i, -2, strict=True),
            pd.Index(["x8", "y8", "z8"], dtype="object", name="i8"),
        )
        pd.testing.assert_index_equal(index_fns.drop_levels(multi_i, -3, strict=False), multi_i)
        with pytest.raises(IndexError):
            _ = index_fns.drop_levels(multi_i, -3, strict=True)
        multi_i3 = pd.MultiIndex.from_tuples([(1, 2, 3), (4, 5, 6)], names=["a", "b", "c"])
        pd.testing.assert_index_equal(
            index_fns.drop_levels(multi_i3, -2, strict=False),
            pd.MultiIndex.from_tuples([(1, 3), (4, 6)], names=["a", "c"]),
        )

        # Aliased integer position and level name referring to the same level
        pd.testing.assert_index_equal(
            index_fns.drop_levels(multi_i, [0, "i7"], strict=False),
            pd.Index(["x8", "y8", "z8"], dtype="object", name="i8"),
        )
        pd.testing.assert_index_equal(
            index_fns.drop_levels(multi_i, [-2, "i7"], strict=False),
            pd.Index(["x8", "y8", "z8"], dtype="object", name="i8"),
        )
        pd.testing.assert_index_equal(index_fns.drop_levels(multi_i, [-1, "i7"], strict=False), multi_i)
        with pytest.raises(ValueError):
            _ = index_fns.drop_levels(multi_i, [0, "i7"], strict=True)

        # Duplicate level names
        dup_i3 = pd.MultiIndex.from_tuples([(1, 2, 3), (4, 5, 6)], names=["a", "a", "b"])
        pd.testing.assert_index_equal(
            index_fns.drop_levels(dup_i3, "a", strict=False),
            pd.Index([3, 6], name="b"),
        )
        pd.testing.assert_index_equal(index_fns.drop_levels(dup_i3, ["a", "b"], strict=False), dup_i3)
        with pytest.raises(ValueError):
            _ = index_fns.drop_levels(dup_i3, "a", strict=True)
        dup_i2 = pd.MultiIndex.from_tuples([(1, 2), (3, 4)], names=["a", "a"])
        pd.testing.assert_index_equal(index_fns.drop_levels(dup_i2, "a", strict=False), dup_i2)

    def test_rename_levels(self):
        i = pd.Index([1, 2, 3], name="i")
        pd.testing.assert_index_equal(
            index_fns.rename_levels(i, {"i": "f"}), pd.Index([1, 2, 3], dtype="int64", name="f")
        )
        assert i.name == "i"
        pd.testing.assert_index_equal(index_fns.rename_levels(i, {"a": "b"}, strict=False), i)
        with pytest.raises(Exception):
            _ = index_fns.rename_levels(i, {"a": "b"}, strict=True)
        pd.testing.assert_index_equal(
            index_fns.rename_levels(multi_i, {"i7": "f7", "i8": "f8"}),
            pd.MultiIndex.from_tuples([("x7", "x8"), ("y7", "y8"), ("z7", "z8")], names=["f7", "f8"]),
        )

    def test_select_levels(self):
        pd.testing.assert_index_equal(
            index_fns.select_levels(multi_i, "i7"), pd.Index(["x7", "y7", "z7"], dtype="object", name="i7")
        )
        pd.testing.assert_index_equal(
            index_fns.select_levels(multi_i, ["i7"]),
            pd.MultiIndex.from_tuples([("x7",), ("y7",), ("z7",)], names=["i7"]),
        )
        pd.testing.assert_index_equal(
            index_fns.select_levels(multi_i, ["i7", "i8"]),
            pd.MultiIndex.from_tuples([("x7", "x8"), ("y7", "y8"), ("z7", "z8")], names=["i7", "i8"]),
        )

    def test_drop_redundant_levels(self):
        pd.testing.assert_index_equal(
            index_fns.drop_redundant_levels(pd.Index(["a", "a"])), pd.Index(["a", "a"], dtype="object")
        )  # if one unnamed, leaves as-is
        pd.testing.assert_index_equal(
            index_fns.drop_redundant_levels(pd.MultiIndex.from_arrays([["a", "a"], ["b", "b"]])),
            pd.MultiIndex.from_tuples([("a", "b"), ("a", "b")]),  # if all unnamed, leaves as-is
        )
        pd.testing.assert_index_equal(
            index_fns.drop_redundant_levels(pd.MultiIndex.from_arrays([["a", "a"], ["b", "b"]], names=["hi", None])),
            pd.Index(["a", "a"], dtype="object", name="hi"),  # removes level with single unnamed value
        )
        pd.testing.assert_index_equal(
            index_fns.drop_redundant_levels(pd.MultiIndex.from_arrays([["a", "b"], ["a", "b"]], names=["hi", "hi2"])),
            pd.MultiIndex.from_tuples([("a", "a"), ("b", "b")], names=["hi", "hi2"]),  # legit
        )
        pd.testing.assert_index_equal(  # ignores 0-to-n
            index_fns.drop_redundant_levels(pd.MultiIndex.from_arrays([[0, 1], ["a", "b"]], names=[None, "hi2"])),
            pd.Index(["a", "b"], dtype="object", name="hi2"),
        )
        pd.testing.assert_index_equal(  # legit
            index_fns.drop_redundant_levels(pd.MultiIndex.from_arrays([[0, 2], ["a", "b"]], names=[None, "hi2"])),
            pd.MultiIndex.from_tuples([(0, "a"), (2, "b")], names=[None, "hi2"]),
        )
        pd.testing.assert_index_equal(  # legit (w/ name)
            index_fns.drop_redundant_levels(pd.MultiIndex.from_arrays([[0, 1], ["a", "b"]], names=["hi", "hi2"])),
            pd.MultiIndex.from_tuples([(0, "a"), (1, "b")], names=["hi", "hi2"]),
        )

    def test_drop_duplicate_levels(self):
        pd.testing.assert_index_equal(
            index_fns.drop_duplicate_levels(pd.MultiIndex.from_arrays([[1, 2, 3], [1, 2, 3]], names=["a", "a"])),
            pd.Index([1, 2, 3], dtype="int64", name="a"),
        )
        pd.testing.assert_index_equal(
            index_fns.drop_duplicate_levels(
                pd.MultiIndex.from_tuples([(0, 1, 2, 1), ("a", "b", "c", "b")], names=["x", "y", "z", "y"]), keep="last"
            ),
            pd.MultiIndex.from_tuples([(0, 2, 1), ("a", "c", "b")], names=["x", "z", "y"]),
        )
        pd.testing.assert_index_equal(
            index_fns.drop_duplicate_levels(
                pd.MultiIndex.from_tuples([(0, 1, 2, 1), ("a", "b", "c", "b")], names=["x", "y", "z", "y"]),
                keep="first",
            ),
            pd.MultiIndex.from_tuples([(0, 1, 2), ("a", "b", "c")], names=["x", "y", "z"]),
        )
        pd.testing.assert_index_equal(
            index_fns.drop_duplicate_levels(
                pd.MultiIndex.from_tuples([(0, 1, 2, 1), ("a", "b", "c", "b")], names=["x", "y", "z", "y"]),
                keep="FIRST",
            ),
            pd.MultiIndex.from_tuples([(0, 1, 2), ("a", "b", "c")], names=["x", "y", "z"]),
        )
        pd.testing.assert_index_equal(
            index_fns.drop_duplicate_levels(
                pd.MultiIndex.from_tuples([(0, 1, 2, 1), ("a", "b", "c", "b")], names=["x", "y", "z", "y"]),
                keep="Last",
            ),
            pd.MultiIndex.from_tuples([(0, 2, 1), ("a", "c", "b")], names=["x", "z", "y"]),
        )
        with pytest.raises(AssertionError):
            index_fns.drop_duplicate_levels(
                pd.MultiIndex.from_arrays([[1, 2], [1, 2]], names=["a", "a"]), keep="invalid"
            )
        pd.testing.assert_index_equal(
            index_fns.drop_duplicate_levels(
                pd.MultiIndex.from_arrays([[1.0, np.nan], [1.0, np.nan]], names=["a", "a"])
            ),
            pd.Index([1.0, np.nan], dtype="float64", name="a"),
        )
        pd.testing.assert_index_equal(
            index_fns.drop_duplicate_levels(
                pd.MultiIndex.from_arrays(
                    [pd.DatetimeIndex(["2020-01-01", pd.NaT]), pd.DatetimeIndex(["2020-01-01", pd.NaT])],
                    names=["dt", "dt"],
                )
            ),
            pd.DatetimeIndex(["2020-01-01", pd.NaT], name="dt"),
        )
        pd.testing.assert_index_equal(
            index_fns.drop_duplicate_levels(
                pd.MultiIndex.from_arrays([["x", None], ["x", None]], names=[None, None])
            ),
            pd.Index(["x", None]),
        )
        mi_diff_names = pd.MultiIndex.from_arrays([[1.0, np.nan], [1.0, np.nan]], names=["a", "b"])
        pd.testing.assert_index_equal(index_fns.drop_duplicate_levels(mi_diff_names), mi_diff_names)
        mi_diff_nan_pos = pd.MultiIndex.from_arrays([[1.0, np.nan], [np.nan, 1.0]], names=["a", "a"])
        pd.testing.assert_index_equal(index_fns.drop_duplicate_levels(mi_diff_nan_pos), mi_diff_nan_pos)
        mi_int_float = pd.MultiIndex.from_arrays([[1, 2], [1.0, 2.0]], names=["a", "a"])
        pd.testing.assert_index_equal(
            index_fns.drop_duplicate_levels(mi_int_float, keep="FIRST"),
            pd.Index([1, 2], dtype="int64", name="a"),
        )
        pd.testing.assert_index_equal(
            index_fns.drop_duplicate_levels(mi_int_float, keep="LAST"),
            pd.Index([1.0, 2.0], dtype="float64", name="a"),
        )
        mi_int_float_nan = pd.MultiIndex.from_arrays([[1, 2], [1.0, np.nan]], names=["a", "a"])
        pd.testing.assert_index_equal(index_fns.drop_duplicate_levels(mi_int_float_nan), mi_int_float_nan)

    @pytest.mark.parametrize(
        "source,target,expected",
        [
            ([3, 1, 2], [2, 3, 2, 1], [2, 0, 2, 1]),
            ([7, 7, 2**62], [2**62, 7], [2, 0]),
            ([], [], []),
        ],
    )
    def test_align_factorized_codes(self, source, target, expected):
        np.testing.assert_array_equal(
            index_fns._align_index_to(np.array(source, dtype=np.int64), np.array(target, dtype=np.int64)),
            expected,
        )

    def test_align_index_to_missing_combination(self):
        source = pd.MultiIndex.from_tuples([("a", 0), ("b", 1)], names=["asset", "window"])
        target = pd.MultiIndex.from_tuples([("a", 1), ("b", 0)], names=source.names)
        # Individual levels overlap, but neither complete key has a source position.
        with pytest.raises(ValueError, match="Values in second index"):
            index_fns.align_index_to(source, target)

    @pytest.mark.parametrize("categorical", [False, True])
    @pytest.mark.parametrize("missing", [False, True])
    @pytest.mark.parametrize("permuted", [False, True])
    def test_align_index_to_unused_levels(self, categorical, missing, permuted):
        assets = ["A", "B", None] if missing else ["A", "B"]
        source = pd.Index(assets, name="asset")
        labels = assets + ["C"]
        if categorical:
            labels = pd.CategoricalIndex(labels, categories=["C", "B", "A"], ordered=True)
        full = pd.MultiIndex.from_product([[1, 2], labels], names=["parameter", "asset"])
        target = full[full.get_level_values("asset") != "C"]
        expected = [0, 1, 2, 0, 1, 2] if missing else [0, 1, 0, 1]
        if permuted:
            target = target[::-1]
            expected = expected[::-1]

        # Filtering keeps C in the level pool, but only observed A/B/missing keys need alignment.
        levels_before = [level.copy(deep=True) for level in target.levels]
        codes_before = [code.copy() for code in target.codes]
        np.testing.assert_array_equal(index_fns.align_index_to(source, target), expected)
        for level, before in zip(target.levels, levels_before):
            pd.testing.assert_index_equal(level, before)
        for code, before in zip(target.codes, codes_before):
            np.testing.assert_array_equal(code, before)

    def test_align_index_to_observed_source_keys(self):
        # Unused source labels cannot provide a position for an observed target key.
        source = pd.MultiIndex(levels=[["A", "B", "C"], [1, 2, 3]], codes=[[0, 1], [0, 1]], names=["asset", "window"])
        valid = pd.MultiIndex.from_tuples([("B", 2), ("A", 1), ("B", 2)], names=source.names)
        np.testing.assert_array_equal(index_fns.align_index_to(source, valid), [1, 0, 1])
        for target in [
            pd.MultiIndex.from_tuples([("C", 3)], names=source.names),
            pd.MultiIndex.from_tuples([("A", 2), ("B", 2)], names=source.names),
        ]:
            with pytest.raises(ValueError):
                index_fns.align_index_to(source, target)

    @pytest.mark.parametrize("compact", [False, True])
    @pytest.mark.parametrize("missing", [False, True])
    def test_align_index_to_empty_source(self, compact, missing):
        source = pd.MultiIndex(levels=[["A"]], codes=[[]], names=["asset"])
        target = pd.MultiIndex(levels=[["B"]], codes=[[-1] if missing else [0]], names=["asset"])
        if compact:
            source, target = source.remove_unused_levels(), target.remove_unused_levels()
        # Neither an ordinary nor a missing target key has a position in an empty source.
        with pytest.raises(ValueError):
            index_fns.align_index_to(source, target)

    def test_align_index_to_empty_target(self):
        source = pd.Index(["A", "B"], name="asset")
        target = pd.MultiIndex.from_product([[1, 2], ["A", "B", "C"]], names=["parameter", "asset"])[:0]
        # An empty filtered target requests no keys, even though its level pools remain populated.
        indexer = index_fns.align_index_to(source, target)
        np.testing.assert_array_equal(np.arange(len(source))[indexer], [])

    def test_align_index_to(self):
        index1 = pd.Index(["c", "b", "a"], name="name1")
        assert index_fns.align_index_to(index1, index1) == pd.IndexSlice[:]
        index2 = pd.Index(["a", "b", "c", "a", "b", "c"], name="name1")
        np.testing.assert_array_equal(index_fns.align_index_to(index1, index2), np.array([2, 1, 0, 2, 1, 0]))
        with pytest.raises(Exception):
            index_fns.align_index_to(pd.Index(["a"]), pd.Index(["a", "b", "c"]))
        index3 = pd.MultiIndex.from_tuples(
            [(0, "c"), (0, "b"), (0, "a"), (1, "c"), (1, "b"), (1, "a")], names=["name2", "name1"]
        )
        np.testing.assert_array_equal(index_fns.align_index_to(index1, index3), np.array([0, 1, 2, 0, 1, 2]))
        with pytest.raises(Exception):
            index_fns.align_index_to(pd.Index(["b", "a"], name="name1"), index3)
        with pytest.raises(Exception):
            index_fns.align_index_to(pd.Index(["c", "b", "a", "a"], name="name1"), index3)
        index4 = pd.MultiIndex.from_tuples(
            [(0, "a"), (0, "b"), (0, "c"), (1, "a"), (1, "b"), (1, "c")], names=["name2", "name1"]
        )
        np.testing.assert_array_equal(index_fns.align_index_to(index1, index4), np.array([2, 1, 0, 2, 1, 0]))

    def test_align_indexes(self):
        index1 = pd.Index(["a", "b", "c"])
        index2 = pd.MultiIndex.from_tuples([(0, "a"), (0, "b"), (0, "c"), (1, "a"), (1, "b"), (1, "c")])
        index3 = pd.MultiIndex.from_tuples(
            [
                (2, 0, "a"),
                (2, 0, "b"),
                (2, 0, "c"),
                (2, 1, "a"),
                (2, 1, "b"),
                (2, 1, "c"),
                (3, 0, "a"),
                (3, 0, "b"),
                (3, 0, "c"),
                (3, 1, "a"),
                (3, 1, "b"),
                (3, 1, "c"),
            ]
        )
        indices1, indices2, indices3 = index_fns.align_indexes([index1, index2, index3])
        np.testing.assert_array_equal(indices1, np.array([0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2]))
        np.testing.assert_array_equal(indices2, np.array([0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5]))
        assert indices3 == pd.IndexSlice[:]

    @pytest.mark.parametrize("multi_index", [False, True])
    def test_align_indexes_equal_length(self, multi_index):
        index = pd.Index(["a", "b", "c"], name="asset")
        if multi_index:
            index = pd.MultiIndex.from_arrays([[0, 0, 1], index], names=["window", "asset"])
        reordered = index.take([2, 0, 1])

        first, second = index_fns.align_indexes([index, reordered])
        assert first == pd.IndexSlice[:]
        np.testing.assert_array_equal(second, [1, 2, 0])

    @pytest.mark.parametrize("kind", ["string", "datetime", "timedelta"])
    @pytest.mark.parametrize("wrapped_first", [False, True])
    @pytest.mark.parametrize("representation", ["categorical", "one_level"])
    def test_align_indexes_equal_length_representations(self, kind, wrapped_first, representation):
        keys, wrapped = make_index_representations(kind, representation)
        first, second = (wrapped, keys) if wrapped_first else (keys, wrapped)
        # Equivalent full keys must align in both caller orders without converting either axis.
        first_slice, second_slice = index_fns.align_indexes([first, second.take([2, 0, 1])])
        assert first_slice == pd.IndexSlice[:]
        np.testing.assert_array_equal(second_slice, [1, 2, 0])

    def test_align_indexes_equal_length_with_tiling(self):
        # Reorder both longest groups before expanding shorter inputs into their chosen group.
        short = pd.Index(["a", "b", "c"], name="asset")
        long = pd.MultiIndex.from_product([[0, 1], short], names=["window", "asset"])
        other = pd.Index(np.arange(6), name="parameter")
        indices = index_fns.align_indexes([short, long, long[::-1], other, other[::-1]])

        np.testing.assert_array_equal(indices[0], [0, 1, 2, 0, 1, 2])
        assert indices[1] == pd.IndexSlice[:]
        np.testing.assert_array_equal(indices[2], [5, 4, 3, 2, 1, 0])
        assert indices[3] == pd.IndexSlice[:]
        np.testing.assert_array_equal(indices[4], [5, 4, 3, 2, 1, 0])

    @pytest.mark.parametrize("closed", ["left", "right", "both", "neither"])
    @pytest.mark.parametrize("overlapping", [False, True])
    def test_align_indexes_equal_length_intervals(self, closed, overlapping):
        pairs = [(0, 2), (1, 3), (3, 5)] if overlapping else [(0, 1), (2, 3), (4, 5)]
        first = pd.IntervalIndex.from_tuples(pairs, closed=closed, name="asset")
        first_slice, second_slice = index_fns.align_indexes([first, first.take([2, 0, 1])])
        assert first_slice == pd.IndexSlice[:]
        # Interval indexers use containment rules; alignment must match complete interval keys.
        np.testing.assert_array_equal(second_slice, [1, 2, 0])

    def test_align_indexes_equal_length_missing_values(self):
        first = pd.Index([None, "a", "b"], dtype=object, name="asset")
        second = pd.Index(["b", np.nan, "a"], dtype=object, name="asset")
        first_slice, second_slice = index_fns.align_indexes([first, second])
        assert first_slice == pd.IndexSlice[:]
        np.testing.assert_array_equal(second_slice, [1, 2, 0])

        # Native normalization treats None and NaN as one key, making this source ambiguous.
        first = pd.Index([None, np.nan, "a"], dtype=object, name="asset")
        first_slice, second_slice = index_fns.align_indexes([first, first.take([2, 0, 1])])
        assert first_slice == pd.IndexSlice[:]
        assert second_slice == pd.IndexSlice[:]

    def test_align_indexes_equal_length_mixed_dtypes(self):
        first = pd.Index([0.0, 1.0, 2.0], name="asset")
        second = pd.Index([2, 0, 1], name="asset")
        first_slice, second_slice = index_fns.align_indexes([first, second])
        assert first_slice == pd.IndexSlice[:]
        np.testing.assert_array_equal(second_slice, [1, 2, 0])

    def test_pick_levels(self):
        index = index_fns.stack_indexes([multi_i, multi_c])
        assert index_fns.pick_levels(index, required_levels=[], optional_levels=[]) == ([], [])
        assert index_fns.pick_levels(index, required_levels=["c8", "c7", "i8", "i7"], optional_levels=[]) == (
            [3, 2, 1, 0],
            [],
        )
        assert index_fns.pick_levels(index, required_levels=["c8", None, "i8", "i7"], optional_levels=[]) == (
            [3, 2, 1, 0],
            [],
        )
        assert index_fns.pick_levels(index, required_levels=[None, "c7", "i8", "i7"], optional_levels=[]) == (
            [3, 2, 1, 0],
            [],
        )
        assert index_fns.pick_levels(index, required_levels=[None, None, None, None], optional_levels=[]) == (
            [0, 1, 2, 3],
            [],
        )
        assert index_fns.pick_levels(index, required_levels=["c8", "c7", "i8"], optional_levels=["i7"]) == (
            [3, 2, 1],
            [0],
        )
        assert index_fns.pick_levels(index, required_levels=["c8", None, "i8"], optional_levels=["i7"]) == (
            [3, 2, 1],
            [0],
        )
        assert index_fns.pick_levels(index, required_levels=[None, "c7", "i8"], optional_levels=["i7"]) == (
            [3, 2, 1],
            [0],
        )
        assert index_fns.pick_levels(index, required_levels=[None, None, None, None], optional_levels=[None]) == (
            [0, 1, 2, 3],
            [None],
        )
        with pytest.raises(Exception):
            index_fns.pick_levels(index, required_levels=["i8", "i8", "i8", "i8"], optional_levels=[])
        with pytest.raises(Exception):
            index_fns.pick_levels(index, required_levels=["c8", "c7", "i8", "i7"], optional_levels=["i7"])


# ############# reshape_fns.py ############# #


class TestReshapeFns:
    def test_soft_to_ndim(self):
        np.testing.assert_array_equal(reshape_fns.soft_to_ndim(a2, 1), a2)
        pd.testing.assert_series_equal(reshape_fns.soft_to_ndim(sr2, 1), sr2)
        pd.testing.assert_series_equal(reshape_fns.soft_to_ndim(df2, 1), df2.iloc[:, 0])
        pd.testing.assert_frame_equal(reshape_fns.soft_to_ndim(df4, 1), df4)  # cannot -> do nothing
        np.testing.assert_array_equal(reshape_fns.soft_to_ndim(a2, 2), a2[:, None])
        pd.testing.assert_frame_equal(reshape_fns.soft_to_ndim(sr2, 2), sr2.to_frame())
        pd.testing.assert_frame_equal(reshape_fns.soft_to_ndim(df2, 2), df2)

    def test_to_1d(self):
        np.testing.assert_array_equal(reshape_fns.to_1d(None), np.asarray([None]))
        np.testing.assert_array_equal(reshape_fns.to_1d(0), np.asarray([0]))
        np.testing.assert_array_equal(reshape_fns.to_1d(a2), a2)
        pd.testing.assert_series_equal(reshape_fns.to_1d(sr2), sr2)
        pd.testing.assert_series_equal(reshape_fns.to_1d(df2), df2.iloc[:, 0])
        np.testing.assert_array_equal(reshape_fns.to_1d(df2, raw=True), df2.iloc[:, 0].values)

    def test_to_2d(self):
        np.testing.assert_array_equal(reshape_fns.to_2d(None), np.asarray([[None]]))
        np.testing.assert_array_equal(reshape_fns.to_2d(0), np.asarray([[0]]))
        np.testing.assert_array_equal(reshape_fns.to_2d(a2), a2[:, None])
        pd.testing.assert_frame_equal(reshape_fns.to_2d(sr2), sr2.to_frame())
        pd.testing.assert_frame_equal(reshape_fns.to_2d(df2), df2)
        np.testing.assert_array_equal(reshape_fns.to_2d(df2, raw=True), df2.values)

    def test_to_dict(self):
        assert reshape_fns.to_dict(a2) == {0: 1, 1: 2, 2: 3}
        assert reshape_fns.to_dict(sr2) == {"x2": 1, "y2": 2, "z2": 3}
        assert sr2.vbt.to_dict() == {"x2": 1, "y2": 2, "z2": 3}
        assert reshape_fns.to_dict(sr2, orient="index_series") == {"x2": 1, "y2": 2, "z2": 3}
        assert reshape_fns.to_dict(pd.Series([], dtype=float)) == {}
        assert reshape_fns.to_dict(a5) == pd.DataFrame(a5).to_dict(orient="dict")
        assert reshape_fns.to_dict(df4) == df4.to_dict(orient="dict")
        assert df4.vbt.to_dict() == df4.to_dict(orient="dict")
        assert reshape_fns.to_dict(df4, orient="list") == df4.to_dict(orient="list")
        assert df4.vbt.to_dict(orient="index") == df4.to_dict(orient="index")
        index_series_dict = reshape_fns.to_dict(df4, orient="index_series")
        assert list(index_series_dict.keys()) == list(df4.index)
        for k, v in index_series_dict.items():
            pd.testing.assert_series_equal(v, df4.loc[k])

    def test_repeat_axis0(self):
        target = np.array([1, 1, 1, 2, 2, 2, 3, 3, 3])
        np.testing.assert_array_equal(reshape_fns.repeat(0, 3, axis=0), np.full(3, 0))
        np.testing.assert_array_equal(reshape_fns.repeat(a2, 3, axis=0), target)
        pd.testing.assert_series_equal(
            reshape_fns.repeat(sr2, 3, axis=0),
            pd.Series(target, index=index_fns.repeat_index(sr2.index, 3), name=sr2.name),
        )
        pd.testing.assert_frame_equal(
            reshape_fns.repeat(df2, 3, axis=0),
            pd.DataFrame(target, index=index_fns.repeat_index(df2.index, 3), columns=df2.columns),
        )

    def test_repeat_axis1(self):
        target = np.array([[1, 1, 1], [2, 2, 2], [3, 3, 3]])
        np.testing.assert_array_equal(reshape_fns.repeat(0, 3, axis=1), np.full((1, 3), 0))
        np.testing.assert_array_equal(reshape_fns.repeat(a2, 3, axis=1), target)
        pd.testing.assert_frame_equal(
            reshape_fns.repeat(sr2, 3, axis=1),
            pd.DataFrame(target, index=sr2.index, columns=index_fns.repeat_index([sr2.name], 3)),
        )
        pd.testing.assert_frame_equal(
            reshape_fns.repeat(df2, 3, axis=1),
            pd.DataFrame(target, index=df2.index, columns=index_fns.repeat_index(df2.columns, 3)),
        )

    def test_tile_axis0(self):
        target = np.array([1, 2, 3, 1, 2, 3, 1, 2, 3])
        np.testing.assert_array_equal(reshape_fns.tile(0, 3, axis=0), np.full(3, 0))
        np.testing.assert_array_equal(reshape_fns.tile(a2, 3, axis=0), target)
        pd.testing.assert_series_equal(
            reshape_fns.tile(sr2, 3, axis=0), pd.Series(target, index=index_fns.tile_index(sr2.index, 3), name=sr2.name)
        )
        pd.testing.assert_frame_equal(
            reshape_fns.tile(df2, 3, axis=0),
            pd.DataFrame(target, index=index_fns.tile_index(df2.index, 3), columns=df2.columns),
        )

    def test_tile_axis1(self):
        target = np.array([[1, 1, 1], [2, 2, 2], [3, 3, 3]])
        np.testing.assert_array_equal(reshape_fns.tile(0, 3, axis=1), np.full((1, 3), 0))
        np.testing.assert_array_equal(reshape_fns.tile(a2, 3, axis=1), target)
        pd.testing.assert_frame_equal(
            reshape_fns.tile(sr2, 3, axis=1),
            pd.DataFrame(target, index=sr2.index, columns=index_fns.tile_index([sr2.name], 3)),
        )
        pd.testing.assert_frame_equal(
            reshape_fns.tile(df2, 3, axis=1),
            pd.DataFrame(target, index=df2.index, columns=index_fns.tile_index(df2.columns, 3)),
        )

    def test_broadcast_numpy(self):
        # 1d
        to_broadcast = 0, a1, a2
        broadcasted_arrs = list(np.broadcast_arrays(*to_broadcast))
        broadcasted = reshape_fns.broadcast(*to_broadcast)
        for i in range(len(broadcasted)):
            np.testing.assert_array_equal(broadcasted[i], broadcasted_arrs[i])
        # 2d
        to_broadcast = 0, a1, a2, a3, a4, a5
        broadcasted_arrs = list(np.broadcast_arrays(*to_broadcast))
        broadcasted = reshape_fns.broadcast(*to_broadcast)
        for i in range(len(broadcasted)):
            np.testing.assert_array_equal(broadcasted[i], broadcasted_arrs[i])

    def test_broadcast_stack(self):
        # 1d
        to_broadcast = 0, a1, a2, sr_none, sr1, sr2
        broadcasted_arrs = list(np.broadcast_arrays(*to_broadcast))
        broadcasted = reshape_fns.broadcast(
            *to_broadcast,
            index_from="stack",
            columns_from="stack",
            drop_duplicates=True,
            drop_redundant=True,
            ignore_sr_names=True,
        )
        for i in range(len(broadcasted)):
            pd.testing.assert_series_equal(
                broadcasted[i],
                pd.Series(
                    broadcasted_arrs[i],
                    index=pd.MultiIndex.from_tuples([("x1", "x2"), ("x1", "y2"), ("x1", "z2")], names=["i1", "i2"]),
                    name=None,
                ),
            )
        # 2d
        to_broadcast_a = 0, a1, a2, a3, a4, a5
        to_broadcast_sr = sr_none, sr1, sr2
        to_broadcast_df = df_none, df1, df2, df3, df4
        broadcasted_arrs = list(
            np.broadcast_arrays(
                *to_broadcast_a, *[x.to_frame() for x in to_broadcast_sr], *to_broadcast_df  # here is the difference
            )
        )
        broadcasted = reshape_fns.broadcast(
            *to_broadcast_a,
            *to_broadcast_sr,
            *to_broadcast_df,
            index_from="stack",
            columns_from="stack",
            drop_duplicates=True,
            drop_redundant=True,
            ignore_sr_names=True,
        )
        for i in range(len(broadcasted)):
            pd.testing.assert_frame_equal(
                broadcasted[i],
                pd.DataFrame(
                    broadcasted_arrs[i],
                    index=pd.MultiIndex.from_tuples(
                        [
                            ("x1", "x2", "x3", "x4", "x5", "x6"),
                            ("x1", "y2", "x3", "y4", "x5", "y6"),
                            ("x1", "z2", "x3", "z4", "x5", "z6"),
                        ],
                        names=["i1", "i2", "i3", "i4", "i5", "i6"],
                    ),
                    columns=pd.MultiIndex.from_tuples(
                        [("a3", "a4", "a5", "a6"), ("a3", "a4", "b5", "b6"), ("a3", "a4", "c5", "c6")],
                        names=["c3", "c4", "c5", "c6"],
                    ),
                ),
            )

        broadcasted = reshape_fns.broadcast(
            pd.DataFrame([[1, 2, 3]], columns=pd.Index(["a", "b", "c"], name="i1")),
            pd.DataFrame([[4, 5, 6]], columns=pd.Index(["a", "b", "c"], name="i2")),
            index_from="stack",
            columns_from="stack",
            drop_duplicates=True,
            drop_redundant=True,
            ignore_sr_names=True,
        )
        pd.testing.assert_frame_equal(
            broadcasted[0],
            pd.DataFrame(
                [[1, 2, 3]], columns=pd.MultiIndex.from_tuples([("a", "a"), ("b", "b"), ("c", "c")], names=["i1", "i2"])
            ),
        )
        pd.testing.assert_frame_equal(
            broadcasted[1],
            pd.DataFrame(
                [[4, 5, 6]], columns=pd.MultiIndex.from_tuples([("a", "a"), ("b", "b"), ("c", "c")], names=["i1", "i2"])
            ),
        )

    def test_broadcast_keep(self):
        # 1d
        to_broadcast = 0, a1, a2, sr_none, sr1, sr2
        broadcasted_arrs = list(np.broadcast_arrays(*to_broadcast))
        broadcasted = reshape_fns.broadcast(
            *to_broadcast,
            index_from="keep",
            columns_from="keep",
            drop_duplicates=True,
            drop_redundant=True,
            ignore_sr_names=True,
        )
        for i in range(4):
            pd.testing.assert_series_equal(
                broadcasted[i], pd.Series(broadcasted_arrs[i], index=pd.RangeIndex(start=0, stop=3, step=1))
            )
        pd.testing.assert_series_equal(
            broadcasted[4], pd.Series(broadcasted_arrs[4], index=pd.Index(["x1", "x1", "x1"], name="i1"), name=sr1.name)
        )
        pd.testing.assert_series_equal(broadcasted[5], pd.Series(broadcasted_arrs[5], index=sr2.index, name=sr2.name))
        # 2d
        to_broadcast_a = 0, a1, a2, a3, a4, a5
        to_broadcast_sr = sr_none, sr1, sr2
        to_broadcast_df = df_none, df1, df2, df3, df4
        broadcasted_arrs = list(
            np.broadcast_arrays(
                *to_broadcast_a, *[x.to_frame() for x in to_broadcast_sr], *to_broadcast_df  # here is the difference
            )
        )
        broadcasted = reshape_fns.broadcast(
            *to_broadcast_a,
            *to_broadcast_sr,
            *to_broadcast_df,
            index_from="keep",
            columns_from="keep",
            drop_duplicates=True,
            drop_redundant=True,
            ignore_sr_names=True,
        )
        for i in range(7):
            pd.testing.assert_frame_equal(
                broadcasted[i],
                pd.DataFrame(
                    broadcasted_arrs[i],
                    index=pd.RangeIndex(start=0, stop=3, step=1),
                    columns=pd.RangeIndex(start=0, stop=3, step=1),
                ),
            )
        pd.testing.assert_frame_equal(
            broadcasted[7],
            pd.DataFrame(
                broadcasted_arrs[7],
                index=pd.Index(["x1", "x1", "x1"], dtype="object", name="i1"),
                columns=pd.Index(["a1", "a1", "a1"], dtype="object"),
            ),
        )
        pd.testing.assert_frame_equal(
            broadcasted[8],
            pd.DataFrame(broadcasted_arrs[8], index=sr2.index, columns=pd.Index(["a2", "a2", "a2"], dtype="object")),
        )
        pd.testing.assert_frame_equal(
            broadcasted[9],
            pd.DataFrame(
                broadcasted_arrs[9],
                index=pd.RangeIndex(start=0, stop=3, step=1),
                columns=pd.RangeIndex(start=0, stop=3, step=1),
            ),
        )
        pd.testing.assert_frame_equal(
            broadcasted[10],
            pd.DataFrame(
                broadcasted_arrs[10],
                index=pd.Index(["x3", "x3", "x3"], dtype="object", name="i3"),
                columns=pd.Index(["a3", "a3", "a3"], dtype="object", name="c3"),
            ),
        )
        pd.testing.assert_frame_equal(
            broadcasted[11],
            pd.DataFrame(
                broadcasted_arrs[11], index=df2.index, columns=pd.Index(["a4", "a4", "a4"], dtype="object", name="c4")
            ),
        )
        pd.testing.assert_frame_equal(
            broadcasted[12],
            pd.DataFrame(
                broadcasted_arrs[12], index=pd.Index(["x5", "x5", "x5"], dtype="object", name="i5"), columns=df3.columns
            ),
        )
        pd.testing.assert_frame_equal(
            broadcasted[13], pd.DataFrame(broadcasted_arrs[13], index=df4.index, columns=df4.columns)
        )

    def test_broadcast_specify(self):
        # 1d
        to_broadcast = 0, a1, a2, sr_none, sr1, sr2
        broadcasted_arrs = list(np.broadcast_arrays(*to_broadcast))
        broadcasted = reshape_fns.broadcast(
            *to_broadcast,
            index_from=multi_i,
            columns_from=["name"],  # should translate to Series name
            drop_duplicates=True,
            drop_redundant=True,
            ignore_sr_names=True,
        )
        for i in range(len(broadcasted)):
            pd.testing.assert_series_equal(broadcasted[i], pd.Series(broadcasted_arrs[i], index=multi_i, name="name"))
        broadcasted = reshape_fns.broadcast(
            *to_broadcast,
            index_from=multi_i,
            columns_from=[0],  # should translate to None
            drop_duplicates=True,
            drop_redundant=True,
            ignore_sr_names=True,
        )
        for i in range(len(broadcasted)):
            pd.testing.assert_series_equal(broadcasted[i], pd.Series(broadcasted_arrs[i], index=multi_i, name=None))
        # 2d
        to_broadcast_a = 0, a1, a2, a3, a4, a5
        to_broadcast_sr = sr_none, sr1, sr2
        to_broadcast_df = df_none, df1, df2, df3, df4
        broadcasted_arrs = list(
            np.broadcast_arrays(
                *to_broadcast_a, *[x.to_frame() for x in to_broadcast_sr], *to_broadcast_df  # here is the difference
            )
        )
        broadcasted = reshape_fns.broadcast(
            *to_broadcast_a,
            *to_broadcast_sr,
            *to_broadcast_df,
            index_from=multi_i,
            columns_from=multi_c,
            drop_duplicates=True,
            drop_redundant=True,
            ignore_sr_names=True,
        )
        for i in range(len(broadcasted)):
            pd.testing.assert_frame_equal(
                broadcasted[i], pd.DataFrame(broadcasted_arrs[i], index=multi_i, columns=multi_c)
            )

    def test_broadcast_idx(self):
        # 1d
        to_broadcast = 0, a1, a2, sr_none, sr1, sr2
        broadcasted_arrs = list(np.broadcast_arrays(*to_broadcast))
        broadcasted = reshape_fns.broadcast(
            *to_broadcast,
            index_from=-1,
            columns_from=-1,  # should translate to Series name
            drop_duplicates=True,
            drop_redundant=True,
            ignore_sr_names=True,
        )
        for i in range(len(broadcasted)):
            pd.testing.assert_series_equal(
                broadcasted[i], pd.Series(broadcasted_arrs[i], index=sr2.index, name=sr2.name)
            )
        with pytest.raises(Exception):
            _ = reshape_fns.broadcast(
                *to_broadcast,
                index_from=0,
                columns_from=0,
                drop_duplicates=True,
                drop_redundant=True,
                ignore_sr_names=True,
            )
        # 2d
        to_broadcast_a = 0, a1, a2, a3, a4, a5
        to_broadcast_sr = sr_none, sr1, sr2
        to_broadcast_df = df_none, df1, df2, df3, df4
        broadcasted_arrs = list(
            np.broadcast_arrays(
                *to_broadcast_a, *[x.to_frame() for x in to_broadcast_sr], *to_broadcast_df  # here is the difference
            )
        )
        broadcasted = reshape_fns.broadcast(
            *to_broadcast_a,
            *to_broadcast_sr,
            *to_broadcast_df,
            index_from=-1,
            columns_from=-1,
            drop_duplicates=True,
            drop_redundant=True,
            ignore_sr_names=True,
        )
        for i in range(len(broadcasted)):
            pd.testing.assert_frame_equal(
                broadcasted[i], pd.DataFrame(broadcasted_arrs[i], index=df4.index, columns=df4.columns)
            )

    def test_broadcast_strict(self):
        # 1d
        to_broadcast = sr1, sr2
        with pytest.raises(Exception):
            _ = reshape_fns.broadcast(
                *to_broadcast,
                index_from="strict",  # changing index not allowed
                columns_from="stack",
                drop_duplicates=True,
                drop_redundant=True,
                ignore_sr_names=True,
            )
        # 2d
        to_broadcast = df1, df2
        with pytest.raises(Exception):
            _ = reshape_fns.broadcast(
                *to_broadcast,
                index_from="stack",
                columns_from="strict",  # changing columns not allowed
                drop_duplicates=True,
                drop_redundant=True,
                ignore_sr_names=True,
            )

    def test_broadcast_dirty(self):
        # 1d
        to_broadcast = sr2, 0, a1, a2, sr_none, sr1, sr2
        broadcasted_arrs = list(np.broadcast_arrays(*to_broadcast))
        broadcasted = reshape_fns.broadcast(
            *to_broadcast,
            index_from="stack",
            columns_from="stack",
            drop_duplicates=False,
            drop_redundant=False,
            ignore_sr_names=False,
        )
        for i in range(len(broadcasted)):
            pd.testing.assert_series_equal(
                broadcasted[i],
                pd.Series(
                    broadcasted_arrs[i],
                    index=pd.MultiIndex.from_tuples(
                        [("x2", "x1", "x2"), ("y2", "x1", "y2"), ("z2", "x1", "z2")], names=["i2", "i1", "i2"]
                    ),
                    name=("a2", "a1", "a2"),
                ),
            )

    def test_broadcast_to_shape(self):
        to_broadcast = 0, a1, a2, sr_none, sr1, sr2
        broadcasted_arrs = [
            np.broadcast_to(x.to_frame() if isinstance(x, pd.Series) else x, (3, 3)) for x in to_broadcast
        ]
        broadcasted = reshape_fns.broadcast(
            *to_broadcast,
            to_shape=(3, 3),
            index_from="stack",
            columns_from="stack",
            drop_duplicates=True,
            drop_redundant=True,
            ignore_sr_names=True,
        )
        for i in range(len(broadcasted)):
            pd.testing.assert_frame_equal(
                broadcasted[i],
                pd.DataFrame(
                    broadcasted_arrs[i],
                    index=pd.MultiIndex.from_tuples([("x1", "x2"), ("x1", "y2"), ("x1", "z2")], names=["i1", "i2"]),
                    columns=None,
                ),
            )

    @pytest.mark.parametrize(
        "test_to_pd",
        [False, [False, False, False, False, False, False]],
    )
    def test_broadcast_to_pd(self, test_to_pd):
        to_broadcast = 0, a1, a2, sr_none, sr1, sr2
        broadcasted_arrs = list(np.broadcast_arrays(*to_broadcast))
        broadcasted = reshape_fns.broadcast(
            *to_broadcast,
            to_pd=test_to_pd,  # to NumPy
            index_from="stack",
            columns_from="stack",
            drop_duplicates=True,
            drop_redundant=True,
            ignore_sr_names=True,
        )
        for i in range(len(broadcasted)):
            np.testing.assert_array_equal(broadcasted[i], broadcasted_arrs[i])

    def test_broadcast_require_kwargs(self):
        a, b = reshape_fns.broadcast(np.empty((1,)), np.empty((1,)))  # readonly
        assert not a.flags.writeable
        assert not b.flags.writeable
        a, b = reshape_fns.broadcast(
            np.empty((1,)), np.empty((1,)), require_kwargs=[{"requirements": "W"}, {}]
        )  # writeable
        assert a.flags.writeable
        assert not b.flags.writeable
        a, b = reshape_fns.broadcast(
            np.empty((1,)), np.empty((1,)), require_kwargs=[{"requirements": ("W", "C")}, {}]
        )  # writeable, C order
        assert a.flags.writeable  # writeable since it was copied to make C order
        assert not b.flags.writeable
        assert not np.isfortran(a)
        assert not np.isfortran(b)

    def test_broadcast_meta(self):
        _0, _a2, _sr2, _df2 = reshape_fns.broadcast(0, a2, sr2, df2, keep_raw=True)
        assert _0 == 0
        np.testing.assert_array_equal(_a2, a2)
        np.testing.assert_array_equal(_sr2, sr2.values[:, None])
        np.testing.assert_array_equal(_df2, df2.values)
        _0, _a2, _sr2, _df2 = reshape_fns.broadcast(0, a2, sr2, df2, keep_raw=[False, True, True, True])
        test_shape = (3, 3)
        test_index = pd.MultiIndex.from_tuples([("x2", "x4"), ("y2", "y4"), ("z2", "z4")], names=["i2", "i4"])
        test_columns = pd.Index(["a4", "a4", "a4"], name="c4", dtype="object")
        pd.testing.assert_frame_equal(
            _0, pd.DataFrame(np.zeros(test_shape, dtype=int), index=test_index, columns=test_columns)
        )
        np.testing.assert_array_equal(_a2, a2)
        np.testing.assert_array_equal(_sr2, sr2.values[:, None])
        np.testing.assert_array_equal(_df2, df2.values)
        _, new_shape, new_index, new_columns = reshape_fns.broadcast(0, a2, sr2, df2, return_meta=True)
        assert new_shape == test_shape
        pd.testing.assert_index_equal(new_index, test_index)
        pd.testing.assert_index_equal(new_columns, test_columns)

    @pytest.mark.parametrize("axis", [0, 1])
    @pytest.mark.parametrize("multi_index", [False, True])
    @pytest.mark.parametrize("axis_from", ["strict", "stack", "keep", 0])
    def test_broadcast_align_equal_length(self, axis, multi_index, axis_from):
        labels = pd.Index(["a", "b", "c"], name="asset")
        if multi_index:
            labels = pd.MultiIndex.from_arrays([[0, 0, 1], labels], names=["window", "asset"])
        first = pd.DataFrame(np.arange(9).reshape(3, 3)).set_axis(labels, axis=axis)
        expected = first * 10 + 100
        second = expected.take([2, 0, 1], axis=axis)
        before = second.copy(deep=True)
        kwargs = dict(align_index=axis == 0, align_columns=axis == 1)
        kwargs["index_from" if axis == 0 else "columns_from"] = axis_from

        result = reshape_fns.broadcast(first, second, **kwargs)
        pd.testing.assert_frame_equal(result[0], first)
        pd.testing.assert_frame_equal(result[1], expected)
        pd.testing.assert_frame_equal(second, before)

    @pytest.mark.parametrize("axis", [0, 1])
    @pytest.mark.parametrize("kind", ["string", "datetime", "timedelta"])
    @pytest.mark.parametrize("wrapped_first", [False, True])
    @pytest.mark.parametrize("representation", ["categorical", "one_level"])
    @pytest.mark.parametrize("axis_from", ["keep", "stack", 0])
    def test_broadcast_align_equal_length_representations(self, axis, kind, wrapped_first, representation, axis_from):
        keys, wrapped = make_index_representations(kind, representation)
        left, right = (wrapped, keys) if wrapped_first else (keys, wrapped)
        first = pd.DataFrame(np.arange(9).reshape(3, 3)).set_axis(left, axis=axis)
        second = pd.DataFrame(np.arange(9, 18).reshape(3, 3)).set_axis(right, axis=axis).take([2, 0, 1], axis=axis)
        # Reorder explicitly for the oracle, then apply only unchanged native output-metadata rules.
        expected = [first, second.take([1, 2, 0], axis=axis)]
        new_axis = reshape_fns.broadcast_index(expected, first.shape, index_from=axis_from, axis=axis)
        if new_axis is not None:
            expected = [arg.set_axis(new_axis, axis=axis) for arg in expected]
        before = (first.copy(deep=True), second.copy(deep=True))
        kwargs = dict(align_index=axis == 0, align_columns=axis == 1, index_from="keep", columns_from="keep")
        kwargs["index_from" if axis == 0 else "columns_from"] = axis_from
        actual = reshape_fns.broadcast(first, second, **kwargs)
        for result, frame in zip(actual, expected):
            pd.testing.assert_frame_equal(result, frame)
        pd.testing.assert_frame_equal(first, before[0])
        pd.testing.assert_frame_equal(second, before[1])

    @pytest.mark.parametrize("axis", [0, 1])
    def test_broadcast_align_equal_length_disabled(self, axis):
        labels = pd.Index(["a", "b", "c"], name="asset")
        first = pd.DataFrame(np.arange(9).reshape(3, 3)).set_axis(labels, axis=axis)
        second = (first + 100).take([2, 0, 1], axis=axis)
        result = reshape_fns.broadcast(
            first, second, align_index=False, align_columns=False, index_from="keep", columns_from="keep"
        )
        pd.testing.assert_frame_equal(result[0], first)
        pd.testing.assert_frame_equal(result[1], second)

    @pytest.mark.parametrize("axis", [0, 1])
    @pytest.mark.parametrize(
        "left,right",
        [
            (["a", "b", "c"], ["a", "a", "c"]),
            (["a", "a", "c"], ["a", "b", "c"]),
            (["a", "b", "c"], ["d", "e", "f"]),
        ],
    )
    def test_broadcast_align_equal_length_unmatched(self, axis, left, right):
        # A repeated or unrelated longest axis is not a one-to-one reordering.
        first = pd.DataFrame(np.arange(9).reshape(3, 3)).set_axis(pd.Index(left, name="asset"), axis=axis)
        second = pd.DataFrame(np.arange(9, 18).reshape(3, 3)).set_axis(pd.Index(right, name="asset"), axis=axis)
        kwargs = dict(align_index=axis == 0, align_columns=axis == 1, index_from="keep", columns_from="keep")
        result = reshape_fns.broadcast(first, second, **kwargs)
        pd.testing.assert_frame_equal(result[0], first)
        pd.testing.assert_frame_equal(result[1], second)

        # Strict output metadata must continue to reject axes that were not aligned.
        kwargs["index_from" if axis == 0 else "columns_from"] = "strict"
        with pytest.raises(ValueError):
            reshape_fns.broadcast(first, second, **kwargs)

    @pytest.mark.parametrize("axis", [0, 1])
    @pytest.mark.parametrize("different_levels", [False, True])
    def test_broadcast_align_equal_length_independent_multiindex(self, axis, different_levels):
        left = pd.MultiIndex.from_tuples([("a", 0), ("b", 1)], names=["asset", "window"])
        right = pd.MultiIndex.from_tuples([("a", 1), ("b", 0)], names=["asset", "window"])
        if different_levels:
            right = right.swaplevel()
        first = pd.DataFrame([[1, 2], [3, 4]]).set_axis(left, axis=axis)
        second = pd.DataFrame([[10, 20], [30, 40]]).set_axis(right, axis=axis)
        # Shared individual level values do not establish a permutation of complete keys.
        actual = reshape_fns.broadcast(
            first, second, align_index=axis == 0, align_columns=axis == 1, index_from="keep", columns_from="keep"
        )
        pd.testing.assert_frame_equal(actual[0], first)
        pd.testing.assert_frame_equal(actual[1], second)

    @pytest.mark.parametrize("axis", [0, 1])
    @pytest.mark.parametrize("level_name", [None, "key"])
    def test_broadcast_align_equal_length_ambiguous_levels(self, axis, level_name):
        labels = pd.MultiIndex.from_tuples([(0, 1), (1, 0)], names=[level_name, level_name])
        first = pd.DataFrame([[1, 2], [3, 4]]).set_axis(labels, axis=axis)
        second = (first + 100).take([1, 0], axis=axis)
        # Complete tuple keys do not remove ambiguity in the native level-name mapping.
        with pytest.raises(ValueError, match="multiple candidate levels"):
            index_fns.align_index_to(index_fns.get_index(second, axis), labels)
        kwargs = dict(align_index=axis == 0, align_columns=axis == 1, index_from="keep", columns_from="keep")
        actual = reshape_fns.broadcast(first, second, **kwargs)
        pd.testing.assert_frame_equal(actual[0], first)
        pd.testing.assert_frame_equal(actual[1], second)
        kwargs["index_from" if axis == 0 else "columns_from"] = "strict"
        with pytest.raises(ValueError):
            reshape_fns.broadcast(first, second, **kwargs)

    @pytest.mark.parametrize("axis", [0, 1])
    @pytest.mark.parametrize("kind", ["datetime", "timedelta"])
    @pytest.mark.parametrize("reference_freq", [False, True])
    @pytest.mark.parametrize("axis_from", ["keep", "strict", "stack", 0, 2])
    @pytest.mark.parametrize("reordered_position", [1, 2])
    def test_broadcast_align_equal_length_frequency(self, axis, kind, reference_freq, axis_from, reordered_position):
        if kind == "datetime":
            labels = pd.date_range("2020-01-01", periods=3, freq="D", tz="UTC", name="time")
        else:
            labels = pd.timedelta_range("0D", periods=3, freq="D", name="time")
        reference = labels.copy(deep=True)
        if not reference_freq:
            reference.freq = None
        first = pd.DataFrame(np.arange(9.0).reshape(3, 3)).set_axis(reference, axis=axis)
        middle = (first + 50).set_axis(labels, axis=axis)
        last = (first + 100).set_axis(labels, axis=axis)
        assert index_fns.get_index(middle, axis).freq == labels.freq
        args = [first, middle, last]
        args[reordered_position] = args[reordered_position].take([2, 0, 1], axis=axis)
        input_freqs = [index_fns.get_index(arg, axis).freq for arg in args]
        # The first matching axis owns the metadata, even when a later one has a known frequency.
        kwargs = dict(align_index=axis == 0, align_columns=axis == 1, index_from="strict", columns_from="strict")
        kwargs["index_from" if axis == 0 else "columns_from"] = axis_from
        actual = reshape_fns.broadcast(*args, **kwargs)
        for result, expected in zip(actual, (first, first + 50, first + 100)):
            pd.testing.assert_frame_equal(result, expected)
            assert index_fns.get_index(result, axis).freq == reference.freq
        # Changing the returned frequency must not mutate any caller-owned axis.
        for result in actual:
            index_fns.get_index(result, axis).freq = None if reference_freq else labels.freq
            assert [index_fns.get_index(arg, axis).freq for arg in args] == input_freqs

    @pytest.mark.parametrize("axis_from", ["strict", 0])
    def test_broadcast_align_equal_length_frequency_both_axes(self, axis_from):
        rows = pd.date_range("2020-01-01", periods=3, freq="D", tz="UTC", name="time")
        columns = pd.timedelta_range("0D", periods=3, freq="D", name="tenor")
        first = pd.DataFrame(np.arange(9.0).reshape(3, 3), index=rows.copy(deep=True), columns=columns.copy(deep=True))
        first.index.freq = None
        middle = (first + 50).iloc[[2, 0, 1], [1, 2, 0]]
        last = pd.DataFrame(first.to_numpy() + 100, index=rows.copy(deep=True), columns=columns.copy(deep=True))
        last.columns.freq = None
        args = (first, middle, last)
        input_freqs = [(arg.index.freq, arg.columns.freq) for arg in args]
        # Later metadata selection must preserve both reference frequencies and caller axes.
        actual = reshape_fns.broadcast(
            *args, align_index=True, align_columns=True, index_from=axis_from, columns_from=axis_from
        )
        for result, expected in zip(actual, (first, first + 50, first + 100)):
            pd.testing.assert_frame_equal(result, expected)
            assert result.index.freq is None
            assert result.columns.freq == columns.freq
        for result in actual:
            result.index.freq = rows.freq
            result.columns.freq = None
            assert [(arg.index.freq, arg.columns.freq) for arg in args] == input_freqs

    def test_broadcast_align_equal_length_accessor(self):
        first = pd.Series([10.0, np.nan, 30.0], index=pd.date_range("2020-01-01", periods=3, freq="D"))
        second = (first + 100).iloc[::-1]
        actual = first.vbt.broadcast(second, align_index=True, index_from="strict")
        pd.testing.assert_series_equal(actual[0], first)
        pd.testing.assert_series_equal(actual[1], second.reindex(first.index))

    def test_broadcast_align(self):
        index1 = pd.Index(["a", "b", "c"])
        index2 = pd.MultiIndex.from_tuples([(0, "a"), (0, "b"), (0, "c"), (1, "a"), (1, "b"), (1, "c")])
        index3 = pd.MultiIndex.from_tuples(
            [
                (2, 0, "a"),
                (2, 0, "b"),
                (2, 0, "c"),
                (2, 1, "a"),
                (2, 1, "b"),
                (2, 1, "c"),
                (3, 0, "a"),
                (3, 0, "b"),
                (3, 0, "c"),
                (3, 1, "a"),
                (3, 1, "b"),
                (3, 1, "c"),
            ]
        )
        sr1 = pd.Series(np.arange(len(index1)), index=index1)
        df2 = pd.DataFrame(
            np.reshape(np.arange(len(index2) * len(index2)), (len(index2), len(index2))), index=index2, columns=index2
        )
        df3 = pd.DataFrame(
            np.reshape(np.arange(len(index3) * len(index3)), (len(index3), len(index3))), index=index3, columns=index3
        )
        _df1, _df2, _df3 = reshape_fns.broadcast(sr1, df2, df3, align_index=True, align_columns=True)
        pd.testing.assert_frame_equal(
            _df1,
            pd.DataFrame(
                np.array(
                    [
                        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                        [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
                        [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2],
                        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                        [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
                        [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2],
                        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                        [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
                        [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2],
                        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                        [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
                        [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2],
                    ]
                ),
                index=index3,
                columns=index3,
            ),
        )
        pd.testing.assert_frame_equal(
            _df2,
            pd.DataFrame(
                np.array(
                    [
                        [0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5],
                        [6, 7, 8, 9, 10, 11, 6, 7, 8, 9, 10, 11],
                        [12, 13, 14, 15, 16, 17, 12, 13, 14, 15, 16, 17],
                        [18, 19, 20, 21, 22, 23, 18, 19, 20, 21, 22, 23],
                        [24, 25, 26, 27, 28, 29, 24, 25, 26, 27, 28, 29],
                        [30, 31, 32, 33, 34, 35, 30, 31, 32, 33, 34, 35],
                        [0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5],
                        [6, 7, 8, 9, 10, 11, 6, 7, 8, 9, 10, 11],
                        [12, 13, 14, 15, 16, 17, 12, 13, 14, 15, 16, 17],
                        [18, 19, 20, 21, 22, 23, 18, 19, 20, 21, 22, 23],
                        [24, 25, 26, 27, 28, 29, 24, 25, 26, 27, 28, 29],
                        [30, 31, 32, 33, 34, 35, 30, 31, 32, 33, 34, 35],
                    ]
                ),
                index=index3,
                columns=index3,
            ),
        )
        pd.testing.assert_frame_equal(_df3, df3)

    def test_broadcast_to(self):
        np.testing.assert_array_equal(reshape_fns.broadcast_to(0, a5), np.broadcast_to(0, a5.shape))
        pd.testing.assert_series_equal(
            reshape_fns.broadcast_to(0, sr2), pd.Series(np.broadcast_to(0, sr2.shape), index=sr2.index, name=sr2.name)
        )
        pd.testing.assert_frame_equal(
            reshape_fns.broadcast_to(0, df5),
            pd.DataFrame(np.broadcast_to(0, df5.shape), index=df5.index, columns=df5.columns),
        )
        pd.testing.assert_frame_equal(
            reshape_fns.broadcast_to(sr2, df5),
            pd.DataFrame(np.broadcast_to(sr2.to_frame(), df5.shape), index=df5.index, columns=df5.columns),
        )
        pd.testing.assert_frame_equal(
            reshape_fns.broadcast_to(sr2, df5, index_from=0, columns_from=0),
            pd.DataFrame(
                np.broadcast_to(sr2.to_frame(), df5.shape),
                index=sr2.index,
                columns=pd.Index(["a2", "a2", "a2"], dtype="object"),
            ),
        )

    @pytest.mark.parametrize(
        "test_input",
        [0, a2, a5, sr2, df5, np.zeros((2, 2, 2))],
    )
    def test_broadcast_to_array_of(self, test_input):
        # broadcasting first element to be an array out of the second argument
        np.testing.assert_array_equal(
            reshape_fns.broadcast_to_array_of(0.1, test_input), np.full((1, *np.asarray(test_input).shape), 0.1)
        )
        np.testing.assert_array_equal(
            reshape_fns.broadcast_to_array_of([0.1], test_input), np.full((1, *np.asarray(test_input).shape), 0.1)
        )
        np.testing.assert_array_equal(
            reshape_fns.broadcast_to_array_of([0.1, 0.2], test_input),
            np.concatenate(
                (np.full((1, *np.asarray(test_input).shape), 0.1), np.full((1, *np.asarray(test_input).shape), 0.2))
            ),
        )
        np.testing.assert_array_equal(
            reshape_fns.broadcast_to_array_of(np.expand_dims(np.asarray(test_input), 0), test_input),  # do nothing
            np.expand_dims(np.asarray(test_input), 0),
        )

    def test_broadcast_to_axis_of(self):
        np.testing.assert_array_equal(reshape_fns.broadcast_to_axis_of(10, np.empty((2,)), 0), np.full(2, 10))
        assert reshape_fns.broadcast_to_axis_of(10, np.empty((2,)), 1) == 10
        np.testing.assert_array_equal(reshape_fns.broadcast_to_axis_of(10, np.empty((2, 3)), 0), np.full(2, 10))
        np.testing.assert_array_equal(reshape_fns.broadcast_to_axis_of(10, np.empty((2, 3)), 1), np.full(3, 10))
        assert reshape_fns.broadcast_to_axis_of(10, np.empty((2, 3)), 2) == 10

    def test_unstack_to_array(self):
        i = pd.MultiIndex.from_arrays([[1, 1, 2, 2], [3, 4, 3, 4], ["a", "b", "c", "d"]])
        sr = pd.Series([1, 2, 3, 4], index=i)
        np.testing.assert_array_equal(
            reshape_fns.unstack_to_array(sr),
            np.asarray(
                [
                    [[1.0, np.nan, np.nan, np.nan], [np.nan, 2.0, np.nan, np.nan]],
                    [[np.nan, np.nan, 3.0, np.nan], [np.nan, np.nan, np.nan, 4.0]],
                ]
            ),
        )
        np.testing.assert_array_equal(reshape_fns.unstack_to_array(sr, levels=(0,)), np.asarray([2.0, 4.0]))
        np.testing.assert_array_equal(
            reshape_fns.unstack_to_array(sr, levels=(2, 0)),
            np.asarray(
                [
                    [1.0, np.nan],
                    [2.0, np.nan],
                    [np.nan, 3.0],
                    [np.nan, 4.0],
                ]
            ),
        )

    def test_unstack_to_array_nan_levels(self):
        # Distinct NaN values in numeric, string/object, and datetime levels map to a single trailing slot.
        idx_float_nan = pd.MultiIndex.from_arrays([[2.0, float("nan"), 1.0, float("nan")], ["b", "a", "a", "b"]])
        sr_float_nan = pd.Series([10, 20, 30, 40], index=idx_float_nan)
        np.testing.assert_array_equal(
            reshape_fns.unstack_to_array(sr_float_nan),
            np.asarray(
                [
                    [30.0, np.nan],
                    [np.nan, 10.0],
                    [20.0, 40.0],
                ]
            ),
        )

        idx_str_nan = pd.MultiIndex.from_arrays([["b", np.nan, "a", np.nan], [1, 1, 2, 2]])
        sr_str_nan = pd.Series([1, 2, 3, 4], index=idx_str_nan)
        np.testing.assert_array_equal(
            reshape_fns.unstack_to_array(sr_str_nan),
            np.asarray(
                [
                    [np.nan, 3.0],
                    [1.0, np.nan],
                    [2.0, 4.0],
                ]
            ),
        )

        idx_obj_float_nan = pd.MultiIndex.from_arrays(
            [pd.Index([2.0, float("nan"), 1.0, float("nan")], dtype=object), ["a", "a", "b", "b"]]
        )
        sr_obj_float_nan = pd.Series([1, 2, 3, 4], index=idx_obj_float_nan)
        np.testing.assert_array_equal(
            reshape_fns.unstack_to_array(sr_obj_float_nan),
            np.asarray(
                [
                    [np.nan, 3.0],
                    [1.0, np.nan],
                    [2.0, 4.0],
                ]
            ),
        )

        idx_dt_nat = pd.MultiIndex.from_arrays(
            [pd.DatetimeIndex(["2026-01-02", "NaT", "2026-01-01"]), ["a", "b", "a"]]
        )
        sr_dt_nat = pd.Series([1, 2, 3], index=idx_dt_nat)
        np.testing.assert_array_equal(
            reshape_fns.unstack_to_array(sr_dt_nat),
            np.asarray(
                [
                    [3.0, np.nan],
                    [1.0, np.nan],
                    [np.nan, 2.0],
                ]
            ),
        )

        idx_all_nan = pd.MultiIndex.from_arrays([[np.nan, np.nan], ["b", "a"]])
        sr_all_nan = pd.Series([1, 2], index=idx_all_nan)
        np.testing.assert_array_equal(reshape_fns.unstack_to_array(sr_all_nan), np.asarray([[2.0, 1.0]]))

    def test_unstack_to_array_dtypes(self):
        idx = pd.MultiIndex.from_arrays([[1, 1, 2], ["a", "b", "a"]])

        # Default string dtype and explicit object dtype.
        for sr_str in (
            pd.Series(["x", "y", "z"], index=idx),
            pd.Series(["x", "y", "z"], index=idx, dtype=object),
        ):
            res = reshape_fns.unstack_to_array(sr_str)
            assert res.dtype == object
            assert res.shape == (2, 2)
            assert res[0, 0] == "x"
            assert res[0, 1] == "y"
            assert res[1, 0] == "z"
            assert pd.isna(res[1, 1])

        # Combined: object values with NaN in a MultiIndex level.
        idx_nan = pd.MultiIndex.from_arrays([[1.0, np.nan, 2.0], ["a", "b", "a"]])
        sr_combo = pd.Series(["first", ("nested", 2), "third"], index=idx_nan, dtype=object)
        res_combo = reshape_fns.unstack_to_array(sr_combo)
        assert res_combo.dtype == object
        assert res_combo.shape == (3, 2)
        assert res_combo[0, 0] == "first"
        assert pd.isna(res_combo[0, 1])
        assert res_combo[1, 0] == "third"
        assert pd.isna(res_combo[1, 1])
        assert pd.isna(res_combo[2, 0])
        assert res_combo[2, 1] == ("nested", 2)

        # Numeric and bool inputs remain float64.
        for sr_num, expected in (
            (pd.Series([1, 2, 3], index=idx, dtype="int32"), np.array([[1.0, 2.0], [3.0, np.nan]])),
            (pd.Series([1.5, 2.5, 3.5], index=idx, dtype="float32"), np.array([[1.5, 2.5], [3.5, np.nan]])),
            (pd.Series([True, False, True], index=idx, dtype="bool"), np.array([[1.0, 0.0], [1.0, np.nan]])),
        ):
            res_num = reshape_fns.unstack_to_array(sr_num)
            assert res_num.dtype == np.float64
            np.testing.assert_array_equal(res_num, expected)

        # Complex inputs preserve imaginary part.
        sr_complex = pd.Series([1 + 2j, 3 + 4j, 5 + 6j], index=idx, dtype="complex128")
        res_complex = reshape_fns.unstack_to_array(sr_complex)
        assert res_complex.dtype == np.complex128
        np.testing.assert_array_equal(res_complex, np.array([[1 + 2j, 3 + 4j], [5 + 6j, np.nan + 0j]]))

        # Datetime and timedelta inputs preserve native dtypes with NaT fill.
        dt_vals = pd.date_range("2020-01-01", periods=3)
        sr_dt = pd.Series(dt_vals, index=idx)
        res_dt = reshape_fns.unstack_to_array(sr_dt)
        assert res_dt.dtype == sr_dt.to_numpy().dtype
        np.testing.assert_array_equal(
            res_dt,
            np.array([[dt_vals[0], dt_vals[1]], [dt_vals[2], "NaT"]], dtype=sr_dt.to_numpy().dtype),
        )

        td_vals = pd.to_timedelta(["1D", "2D", "3D"])
        sr_td = pd.Series(td_vals, index=idx)
        res_td = reshape_fns.unstack_to_array(sr_td)
        assert res_td.dtype == sr_td.to_numpy().dtype
        np.testing.assert_array_equal(
            res_td,
            np.array([[td_vals[0], td_vals[1]], [td_vals[2], "NaT"]], dtype=sr_td.to_numpy().dtype),
        )

        # Empty MultiIndex Series.
        empty_idx = pd.MultiIndex.from_arrays([pd.Index([], dtype=float), pd.Index([], dtype=str)])
        res_empty = reshape_fns.unstack_to_array(pd.Series([], index=empty_idx, dtype=float))
        assert res_empty.shape == (0, 0)
        assert res_empty.dtype == np.float64

    def test_make_symmetric(self):
        pd.testing.assert_frame_equal(
            reshape_fns.make_symmetric(sr2),
            pd.DataFrame(
                np.array(
                    [
                        [np.nan, 1.0, 2.0, 3.0],
                        [1.0, np.nan, np.nan, np.nan],
                        [2.0, np.nan, np.nan, np.nan],
                        [3.0, np.nan, np.nan, np.nan],
                    ]
                ),
                index=pd.Index(["a2", "x2", "y2", "z2"], dtype="object", name=("i2", None)),
                columns=pd.Index(["a2", "x2", "y2", "z2"], dtype="object", name=("i2", None)),
            ),
        )
        pd.testing.assert_frame_equal(
            reshape_fns.make_symmetric(df2),
            pd.DataFrame(
                np.array(
                    [
                        [np.nan, 1.0, 2.0, 3.0],
                        [1.0, np.nan, np.nan, np.nan],
                        [2.0, np.nan, np.nan, np.nan],
                        [3.0, np.nan, np.nan, np.nan],
                    ]
                ),
                index=pd.Index(["a4", "x4", "y4", "z4"], dtype="object", name=("i4", "c4")),
                columns=pd.Index(["a4", "x4", "y4", "z4"], dtype="object", name=("i4", "c4")),
            ),
        )
        pd.testing.assert_frame_equal(
            reshape_fns.make_symmetric(df5),
            pd.DataFrame(
                np.array(
                    [
                        [np.nan, np.nan, np.nan, 1.0, 4.0, 7.0],
                        [np.nan, np.nan, np.nan, 2.0, 5.0, 8.0],
                        [np.nan, np.nan, np.nan, 3.0, 6.0, 9.0],
                        [1.0, 2.0, 3.0, np.nan, np.nan, np.nan],
                        [4.0, 5.0, 6.0, np.nan, np.nan, np.nan],
                        [7.0, 8.0, 9.0, np.nan, np.nan, np.nan],
                    ]
                ),
                index=pd.MultiIndex.from_tuples(
                    [("a7", "a8"), ("b7", "b8"), ("c7", "c8"), ("x7", "x8"), ("y7", "y8"), ("z7", "z8")],
                    names=[("i7", "c7"), ("i8", "c8")],
                ),
                columns=pd.MultiIndex.from_tuples(
                    [("a7", "a8"), ("b7", "b8"), ("c7", "c8"), ("x7", "x8"), ("y7", "y8"), ("z7", "z8")],
                    names=[("i7", "c7"), ("i8", "c8")],
                ),
            ),
        )
        pd.testing.assert_frame_equal(
            reshape_fns.make_symmetric(pd.Series([1, 2, 3], name="yo"), sort=False),
            pd.DataFrame(
                np.array(
                    [
                        [np.nan, np.nan, np.nan, 1.0],
                        [np.nan, np.nan, np.nan, 2.0],
                        [np.nan, np.nan, np.nan, 3.0],
                        [1.0, 2.0, 3.0, np.nan],
                    ]
                ),
                index=pd.Index([0, 1, 2, "yo"], dtype="object"),
                columns=pd.Index([0, 1, 2, "yo"], dtype="object"),
            ),
        )

    @pytest.mark.parametrize(
        "rows, columns",
        [(["row1", "row2"], ["b", "a"]), (["row2", "row1"], ["a", "b"]), (["row2", "row1"], ["b", "a"])],
    )
    def test_unstack_to_df_unsorted(self, rows, columns):
        # Each row of values follows encounter order, independently of lexical label order.
        sr = pd.Series(
            [10.0, 20.0, 30.0, 40.0], index=pd.MultiIndex.from_product([rows, columns], names=["row", "column"])
        )
        before = sr.copy(deep=True)
        expected = pd.DataFrame(
            [[10.0, 20.0], [30.0, 40.0]], index=pd.Index(rows, name="row"), columns=pd.Index(columns, name="column")
        )

        # Direct and accessor paths accept Series and one-column DataFrames.
        for obj in (sr, sr.to_frame()):
            pd.testing.assert_frame_equal(reshape_fns.unstack_to_df(obj), expected)
            pd.testing.assert_frame_equal(obj.vbt.unstack_to_df(sort=False), expected)
        # Raw arrays retain sorted coordinates, as required by the volume consumer.
        np.testing.assert_array_equal(sr.vbt.unstack_to_array(), expected.sort_index().sort_index(axis=1).values)
        pd.testing.assert_series_equal(sr, before)

    def test_unstack_to_df_unsorted_metadata(self):
        # Category order differs from NumPy's lexical order; sparse cells retain NaN.
        dates = pd.DatetimeIndex(["2026-10-02", "2026-10-02", "2026-10-01"], tz="UTC", name="date")
        labels = pd.CategoricalIndex(["b", "a", "b"], categories=["b", "unused", "a"], ordered=True, name="column")
        sr = pd.Series([10.0, 20.0, 30.0], index=pd.MultiIndex.from_arrays([dates, labels]))
        expected = pd.DataFrame(
            [[10.0, 20.0], [30.0, np.nan]],
            index=pd.DatetimeIndex(["2026-10-02", "2026-10-01"], tz="UTC", name="date"),
            columns=pd.CategoricalIndex(["b", "a"], categories=labels.categories, ordered=True, name="column"),
        )
        pd.testing.assert_frame_equal(reshape_fns.unstack_to_df(sr), expected)

    def test_unstack_to_df_unsorted_levels(self):
        # Explicit composite levels retain their requested hierarchy and encounter order.
        index = pd.MultiIndex.from_tuples(
            [(2, "b", 20), (1, "a", 10), (2, "a", 10), (1, "b", 20)], names=["row", "kind", "column"]
        )
        sr = pd.Series([10.0, 20.0, 30.0, 40.0], index=index)
        expected = pd.DataFrame(
            [[10.0, np.nan], [np.nan, 20.0], [np.nan, 30.0], [40.0, np.nan]],
            index=pd.MultiIndex.from_tuples([("b", 2), ("a", 1), ("a", 2), ("b", 1)], names=["kind", "row"]),
            columns=pd.Index([20, 10], name="column"),
        )
        pd.testing.assert_frame_equal(
            sr.vbt.unstack_to_df(index_levels=("kind", "row"), column_levels="column"), expected
        )

    @pytest.mark.parametrize("sort", [False, True])
    def test_unstack_to_df_unsorted_symmetric(self, sort):
        # Mirroring must use each source label/value pair before sorting the combined axes.
        sr = pd.Series(
            [10.0, 20.0, 30.0, 40.0], index=pd.MultiIndex.from_product([[3, 1], [4, 2]], names=["row", "column"])
        )
        labels = pd.Index([3, 1, 4, 2], name=("row", "column"))
        expected = pd.DataFrame(
            [
                [np.nan, np.nan, 10.0, 20.0],
                [np.nan, np.nan, 30.0, 40.0],
                [10.0, 30.0, np.nan, np.nan],
                [20.0, 40.0, np.nan, np.nan],
            ],
            index=labels,
            columns=labels,
        )
        if sort:
            expected = expected.sort_index().sort_index(axis=1)
        pd.testing.assert_frame_equal(sr.vbt.unstack_to_df(symmetric=True, sort=sort), expected)

    @pytest.mark.parametrize("slider", [False, True])
    def test_unstack_to_df_unsorted_heatmap(self, slider):
        # Assert the displayed label/value pairing, including each slider trace.
        sr = pd.Series(
            [10.0, 20.0, 30.0, 40.0],
            index=pd.MultiIndex.from_product([["row2", "row1"], ["b", "a"]], names=["row", "column"]),
        )
        if slider:
            sr = pd.concat([sr, sr + 100.0], keys=["first", "second"], names=["batch"])
        fig = sr.vbt.heatmap(x_level="column", y_level="row", slider_level="batch" if slider else None)
        assert len(fig.data) == (2 if slider else 1)
        for i, trace in enumerate(fig.data):
            np.testing.assert_array_equal(trace.x, ["b", "a"])
            np.testing.assert_array_equal(trace.y, ["row2", "row1"])
            np.testing.assert_array_equal(trace.z, np.array([[10.0, 20.0], [30.0, 40.0]]) + 100.0 * i)
        assert fig.layout.xaxis.title.text == "column"
        assert fig.layout.yaxis.title.text == "row"
        assert fig.to_json()

    @pytest.mark.parametrize("second_order", [[2, 3, 0, 1], [1, 0, 3, 2], [3, 2, 1, 0]])
    def test_unstack_to_df_unsorted_heatmap_frame_order(self, second_order):
        # A slider frame's automatic axes must describe that frame, even if only
        # its row order, column order, or both differ from the first frame.
        first = pd.Series(
            [10.0, 20.0, 30.0, 40.0],
            index=pd.MultiIndex.from_product([["row1", "row2"], ["a", "b"]], names=["row", "column"]),
        )
        second = (first + 100.0).iloc[second_order]
        sr = pd.concat([first, second], keys=["first", "second"], names=["batch"])
        before = sr.copy(deep=True)
        fig = sr.vbt.heatmap(x_level="column", y_level="row", slider_level="batch", active=1)
        assert len(fig.data) == 2
        for trace, source in zip(fig.data, (first, second)):
            np.testing.assert_array_equal(trace.x, source.index.get_level_values("column").unique())
            np.testing.assert_array_equal(trace.y, source.index.get_level_values("row").unique())
            # Look up each displayed coordinate in the original source, without
            # reproducing the reshape implementation's ordering rule.
            expected = [[source.loc[(y, x)] for x in trace.x] for y in trace.y]
            np.testing.assert_array_equal(trace.z, expected)
        assert fig.data[1].visible
        assert len(fig.layout.sliders[0].steps) == 2
        assert fig.to_json()
        pd.testing.assert_series_equal(sr, before)

    @pytest.mark.parametrize("override_x, override_y", [(True, False), (False, True), (True, True)])
    def test_unstack_to_df_unsorted_heatmap_label_overrides(self, override_x, override_y):
        # Explicit labels remain positional replacements; omitted labels follow
        # each frame independently. User-owned label lists remain unchanged.
        first = pd.Series(
            [10.0, 20.0, 30.0, 40.0],
            index=pd.MultiIndex.from_product([["row1", "row2"], ["a", "b"]], names=["row", "column"]),
        )
        sr = pd.concat([first, (first + 100.0).iloc[::-1]], keys=["first", "second"], names=["batch"])
        x_labels = ["X1", "X2"] if override_x else None
        y_labels = ["Y1", "Y2"] if override_y else None
        fig = sr.vbt.heatmap(
            x_level="column", y_level="row", slider_level="batch", x_labels=x_labels, y_labels=y_labels
        )
        for i, trace in enumerate(fig.data):
            np.testing.assert_array_equal(trace.x, x_labels if override_x else (["a", "b"] if i == 0 else ["b", "a"]))
            np.testing.assert_array_equal(
                trace.y, y_labels if override_y else (["row1", "row2"] if i == 0 else ["row2", "row1"])
            )
            np.testing.assert_array_equal(
                trace.z, [[10.0, 20.0], [30.0, 40.0]] if i == 0 else [[140.0, 130.0], [120.0, 110.0]]
            )
        assert x_labels == (["X1", "X2"] if override_x else None)
        assert y_labels == (["Y1", "Y2"] if override_y else None)
        assert fig.to_json()

    def test_unstack_to_df(self):
        pd.testing.assert_frame_equal(
            reshape_fns.unstack_to_df(df5.iloc[0]),
            pd.DataFrame(
                np.array([[1.0, np.nan, np.nan], [np.nan, 2.0, np.nan], [np.nan, np.nan, 3.0]]),
                index=pd.Index(["a7", "b7", "c7"], dtype="object", name="c7"),
                columns=pd.Index(["a8", "b8", "c8"], dtype="object", name="c8"),
            ),
        )
        i = pd.MultiIndex.from_arrays([[1, 1, 2, 2], [3, 4, 3, 4], ["a", "b", "c", "d"]])
        sr = pd.Series([1, 2, 3, 4], index=i)
        pd.testing.assert_frame_equal(
            reshape_fns.unstack_to_df(sr, index_levels=0, column_levels=1),
            pd.DataFrame(
                np.array([[1.0, 2.0], [3.0, 4.0]]),
                index=pd.Index([1, 2], dtype="int64"),
                columns=pd.Index([3, 4], dtype="int64"),
            ),
        )
        pd.testing.assert_frame_equal(
            reshape_fns.unstack_to_df(sr, index_levels=(0, 1), column_levels=2),
            pd.DataFrame(
                np.array(
                    [
                        [1.0, np.nan, np.nan, np.nan],
                        [np.nan, 2.0, np.nan, np.nan],
                        [np.nan, np.nan, 3.0, np.nan],
                        [np.nan, np.nan, np.nan, 4.0],
                    ]
                ),
                index=pd.MultiIndex.from_tuples([(1, 3), (1, 4), (2, 3), (2, 4)]),
                columns=pd.Index(["a", "b", "c", "d"], dtype="object"),
            ),
        )
        pd.testing.assert_frame_equal(
            reshape_fns.unstack_to_df(sr, index_levels=0, column_levels=1, symmetric=True),
            pd.DataFrame(
                np.array(
                    [
                        [np.nan, np.nan, 1.0, 2.0],
                        [np.nan, np.nan, 3.0, 4.0],
                        [1.0, 3.0, np.nan, np.nan],
                        [2.0, 4.0, np.nan, np.nan],
                    ]
                ),
                index=pd.Index([1, 2, 3, 4], dtype="int64"),
                columns=pd.Index([1, 2, 3, 4], dtype="int64"),
            ),
        )

    def test_unstack_to_df_single_row(self):
        # Single-row DataFrame with single-level row index and unsorted MultiIndex columns
        cols = pd.MultiIndex.from_product([["row2", "row1"], ["b", "a"]], names=["row", "column"])
        df_single_row = pd.DataFrame([[10.0, 20.0, 30.0, 40.0]], index=pd.Index(["t0"], name="time"), columns=cols)
        expected = pd.DataFrame(
            [[10.0, 20.0], [30.0, 40.0]],
            index=pd.Index(["row2", "row1"], name="row"),
            columns=pd.Index(["b", "a"], name="column"),
        )
        pd.testing.assert_frame_equal(reshape_fns.unstack_to_df(df_single_row), expected)
        pd.testing.assert_frame_equal(df_single_row.vbt.unstack_to_df(), expected)

        # Single-row DataFrame with MultiIndex row index must still unstack its MultiIndex columns
        pd.testing.assert_frame_equal(
            reshape_fns.unstack_to_df(df5.iloc[[0]]),
            reshape_fns.unstack_to_df(df5.iloc[0]),
        )

        # 1x1 DataFrame with MultiIndex on both axes uses columns (matching get_multiindex_series)
        df_1x1 = pd.DataFrame(
            [[42.0]],
            index=pd.MultiIndex.from_tuples([("r1", "r2")], names=["i1", "i2"]),
            columns=pd.MultiIndex.from_tuples([("c1", "c2")], names=["l1", "l2"]),
        )
        pd.testing.assert_frame_equal(
            reshape_fns.unstack_to_df(df_1x1),
            pd.DataFrame(
                [[42.0]],
                index=pd.Index(["c1"], name="l1"),
                columns=pd.Index(["c2"], name="l2"),
            ),
        )

        # Single-row DataFrame with 3-level MultiIndex columns and explicit levels
        cols_3 = pd.MultiIndex.from_arrays(
            [[1, 1, 2, 2], [3, 4, 3, 4], ["a", "b", "c", "d"]], names=["x", "y", "z"]
        )
        df_3 = pd.DataFrame([[1.0, 2.0, 3.0, 4.0]], index=["row0"], columns=cols_3)
        pd.testing.assert_frame_equal(
            reshape_fns.unstack_to_df(df_3, index_levels=(0, 1), column_levels=2),
            reshape_fns.unstack_to_df(df_3.iloc[0], index_levels=(0, 1), column_levels=2),
        )

    def test_unstack_to_df_tz_aware_nat(self):
        # Timezone-aware DatetimeIndex levels with NaT must keep every value aligned to its true label.
        for tz in ("UTC", "US/Eastern"):
            dates = pd.DatetimeIndex(["2026-01-02", "NaT", "2026-01-01", "NaT"], tz=tz, name="date")
            assets = pd.Index(["AAPL", "MSFT", "AAPL", "BTC"], name="asset")
            sr = pd.Series([10.0, 20.0, 30.0, 40.0], index=pd.MultiIndex.from_arrays([dates, assets]))
            expected = pd.DataFrame(
                [[10.0, np.nan, np.nan], [np.nan, 20.0, 40.0], [30.0, np.nan, np.nan]],
                index=pd.DatetimeIndex(["2026-01-02", "NaT", "2026-01-01"], tz=tz, name="date"),
                columns=pd.Index(["AAPL", "MSFT", "BTC"], name="asset"),
            )
            pd.testing.assert_frame_equal(reshape_fns.unstack_to_df(sr), expected)
            pd.testing.assert_frame_equal(sr.vbt.unstack_to_df(), expected)

    def test_unstack_to_df_mixed_column_labels(self):
        idx_mixed = pd.MultiIndex.from_arrays(
            [
                pd.Index(["AAPL", "AAPL", "MSFT", "BTC"], name="asset"),
                pd.Index([10, "ewm", np.nan, 20], dtype=object, name="mode"),
            ],
        )
        sr_mixed = pd.Series([1.0, 2.0, 3.0, 4.0], index=idx_mixed)
        expected_mixed = pd.DataFrame(
            [[1.0, 2.0, np.nan, np.nan], [np.nan, np.nan, 3.0, np.nan], [np.nan, np.nan, np.nan, 4.0]],
            index=pd.Index(["AAPL", "MSFT", "BTC"], name="asset"),
            columns=pd.Index([10, "ewm", np.nan, 20], dtype=object, name="mode"),
        )
        pd.testing.assert_frame_equal(reshape_fns.unstack_to_df(sr_mixed), expected_mixed)

    @pytest.mark.parametrize(
        "test_inputs",
        [(0, a1, a2, sr_none, sr1, sr2), (0, a1, a2, a3, a4, a5, sr_none, sr1, sr2, df_none, df1, df2, df3, df4)],
    )
    def test_flex(self, test_inputs):
        raw_args = reshape_fns.broadcast(*test_inputs, keep_raw=True)
        bc_args = reshape_fns.broadcast(*test_inputs, keep_raw=False)
        for r in range(len(test_inputs)):
            raw_arg = raw_args[r]
            bc_arg = np.array(bc_args[r])
            bc_arg_2d = reshape_fns.to_2d(bc_arg)
            def_i, def_col = reshape_fns.flex_choose_i_and_col_nb(raw_arg, flex_2d=bc_arg.ndim == 2)
            for col in range(bc_arg_2d.shape[1]):
                for i in range(bc_arg_2d.shape[0]):
                    assert bc_arg_2d[i, col] == reshape_fns.flex_select_nb(
                        raw_arg, i, col, def_i, def_col, bc_arg.ndim == 2
                    )


# ############# indexing.py ############# #


called_dict = {}

PandasIndexer = indexing.PandasIndexer
ParamIndexer = indexing.build_param_indexer(["param1", "param2", "tuple"])


class H(PandasIndexer, ParamIndexer):
    def __init__(self, a, param1_mapper, param2_mapper, tuple_mapper, level_names):
        self.a = a

        self._param1_mapper = param1_mapper
        self._param2_mapper = param2_mapper
        self._tuple_mapper = tuple_mapper
        self._level_names = level_names

        PandasIndexer.__init__(self, calling="PandasIndexer")
        ParamIndexer.__init__(
            self,
            [param1_mapper, param2_mapper, tuple_mapper],
            level_names=[level_names[0], level_names[1], level_names],
            calling="ParamIndexer",
        )

    def indexing_func(self, pd_indexing_func, calling=None):
        # As soon as you call iloc etc., performs it on each dataframe and mapper and returns a new class instance
        called_dict[calling] = True
        param1_mapper = indexing.indexing_on_mapper(self._param1_mapper, self.a, pd_indexing_func)
        param2_mapper = indexing.indexing_on_mapper(self._param2_mapper, self.a, pd_indexing_func)
        tuple_mapper = indexing.indexing_on_mapper(self._tuple_mapper, self.a, pd_indexing_func)
        return H(pd_indexing_func(self.a), param1_mapper, param2_mapper, tuple_mapper, self._level_names)

    @classmethod
    def run(cls, a, params1, params2, level_names=("p1", "p2")):
        a = reshape_fns.to_2d(a)
        # Build column hierarchy
        params1_idx = pd.Index(params1, name=level_names[0])
        params2_idx = pd.Index(params2, name=level_names[1])
        params_idx = index_fns.stack_indexes([params1_idx, params2_idx])
        new_columns = index_fns.combine_indexes([params_idx, a.columns])

        # Build mappers
        param1_mapper = np.repeat(params1, len(a.columns))
        param1_mapper = pd.Series(param1_mapper, index=new_columns)

        param2_mapper = np.repeat(params2, len(a.columns))
        param2_mapper = pd.Series(param2_mapper, index=new_columns)

        tuple_mapper = list(zip(*list(map(lambda x: x.values, [param1_mapper, param2_mapper]))))
        tuple_mapper = pd.Series(tuple_mapper, index=new_columns)

        # Tile a to match the length of new_columns
        a = array_wrapper.ArrayWrapper(a.index, new_columns, 2).wrap(reshape_fns.tile(a.values, 4, axis=1))
        return cls(a, param1_mapper, param2_mapper, tuple_mapper, level_names)


# Similate an indicator with two params
h = H.run(df4, [0.1, 0.1, 0.2, 0.2], [0.3, 0.4, 0.5, 0.6])


class TestIndexing:
    def test_kwargs(self):
        _ = h[(0.1, 0.3, "a6")]
        assert called_dict["PandasIndexer"]
        _ = h.param1_loc[0.1]
        assert called_dict["ParamIndexer"]

    def test_pandas_indexing(self):
        # __getitem__
        pd.testing.assert_series_equal(
            h[(0.1, 0.3, "a6")].a,
            pd.Series(
                np.array([1, 4, 7]),
                index=pd.Index(["x6", "y6", "z6"], dtype="object", name="i6"),
                name=(0.1, 0.3, "a6"),
            ),
        )
        # loc
        pd.testing.assert_frame_equal(
            h.loc[:, (0.1, 0.3, "a6"):(0.1, 0.3, "c6")].a,
            pd.DataFrame(
                np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]]),
                index=pd.Index(["x6", "y6", "z6"], dtype="object", name="i6"),
                columns=pd.MultiIndex.from_tuples(
                    [(0.1, 0.3, "a6"), (0.1, 0.3, "b6"), (0.1, 0.3, "c6")], names=["p1", "p2", "c6"]
                ),
            ),
        )
        # iloc
        pd.testing.assert_frame_equal(
            h.iloc[-2:, -2:].a,
            pd.DataFrame(
                np.array([[5, 6], [8, 9]]),
                index=pd.Index(["y6", "z6"], dtype="object", name="i6"),
                columns=pd.MultiIndex.from_tuples([(0.2, 0.6, "b6"), (0.2, 0.6, "c6")], names=["p1", "p2", "c6"]),
            ),
        )
        # xs
        pd.testing.assert_frame_equal(
            h.xs((0.1, 0.3), level=("p1", "p2"), axis=1).a,
            pd.DataFrame(
                np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]]),
                index=pd.Index(["x6", "y6", "z6"], dtype="object", name="i6"),
                columns=pd.Index(["a6", "b6", "c6"], dtype="object", name="c6"),
            ),
        )

    def test_param_indexing(self):
        # param1
        pd.testing.assert_frame_equal(
            h.param1_loc[0.1].a,
            pd.DataFrame(
                np.array([[1, 2, 3, 1, 2, 3], [4, 5, 6, 4, 5, 6], [7, 8, 9, 7, 8, 9]]),
                index=pd.Index(["x6", "y6", "z6"], dtype="object", name="i6"),
                columns=pd.MultiIndex.from_tuples(
                    [(0.3, "a6"), (0.3, "b6"), (0.3, "c6"), (0.4, "a6"), (0.4, "b6"), (0.4, "c6")], names=["p2", "c6"]
                ),
            ),
        )
        # param2
        pd.testing.assert_frame_equal(
            h.param2_loc[0.3].a,
            pd.DataFrame(
                np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]]),
                index=pd.Index(["x6", "y6", "z6"], dtype="object", name="i6"),
                columns=pd.MultiIndex.from_tuples([(0.1, "a6"), (0.1, "b6"), (0.1, "c6")], names=["p1", "c6"]),
            ),
        )
        # tuple
        pd.testing.assert_frame_equal(
            h.tuple_loc[(0.1, 0.3)].a,
            pd.DataFrame(
                np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]]),
                index=pd.Index(["x6", "y6", "z6"], dtype="object", name="i6"),
                columns=pd.Index(["a6", "b6", "c6"], dtype="object", name="c6"),
            ),
        )
        pd.testing.assert_frame_equal(
            h.tuple_loc[(0.1, 0.3):(0.1, 0.3)].a,
            pd.DataFrame(
                np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]]),
                index=pd.Index(["x6", "y6", "z6"], dtype="object", name="i6"),
                columns=pd.MultiIndex.from_tuples(
                    [(0.1, 0.3, "a6"), (0.1, 0.3, "b6"), (0.1, 0.3, "c6")], names=["p1", "p2", "c6"]
                ),
            ),
        )
        pd.testing.assert_frame_equal(
            h.tuple_loc[[(0.1, 0.3), (0.1, 0.3)]].a,
            pd.DataFrame(
                np.array([[1, 2, 3, 1, 2, 3], [4, 5, 6, 4, 5, 6], [7, 8, 9, 7, 8, 9]]),
                index=pd.Index(["x6", "y6", "z6"], dtype="object", name="i6"),
                columns=pd.MultiIndex.from_tuples(
                    [
                        (0.1, 0.3, "a6"),
                        (0.1, 0.3, "b6"),
                        (0.1, 0.3, "c6"),
                        (0.1, 0.3, "a6"),
                        (0.1, 0.3, "b6"),
                        (0.1, 0.3, "c6"),
                    ],
                    names=["p1", "p2", "c6"],
                ),
            ),
        )


# ############# combine_fns.py ############# #


class TestCombineFns:
    def test_apply_and_concat_one(self):
        def apply_func(i, x, a):
            return x + a[i]

        @njit
        def apply_func_nb(i, x, a):
            return x + a[i]

        # 1d
        target = np.array([[11, 21, 31], [12, 22, 32], [13, 23, 33]])
        np.testing.assert_array_equal(combine_fns.apply_and_concat_one(3, apply_func, sr2.values, [10, 20, 30]), target)
        np.testing.assert_array_equal(
            combine_fns.apply_and_concat_one_nb(3, apply_func_nb, sr2.values, (10, 20, 30)), target
        )
        # 2d
        target2 = np.array(
            [
                [11, 12, 13, 21, 22, 23, 31, 32, 33],
                [14, 15, 16, 24, 25, 26, 34, 35, 36],
                [17, 18, 19, 27, 28, 29, 37, 38, 39],
            ]
        )
        np.testing.assert_array_equal(
            combine_fns.apply_and_concat_one(3, apply_func, df4.values, [10, 20, 30]), target2
        )
        np.testing.assert_array_equal(
            combine_fns.apply_and_concat_one_nb(3, apply_func_nb, df4.values, (10, 20, 30)), target2
        )

    def test_apply_and_concat_multiple(self):
        def apply_func(i, x, a):
            return (x, x + a[i])

        @njit
        def apply_func_nb(i, x, a):
            return (x, x + a[i])

        # 1d
        target_a = np.array([[1, 1, 1], [2, 2, 2], [3, 3, 3]])
        target_b = np.array([[11, 21, 31], [12, 22, 32], [13, 23, 33]])
        a, b = combine_fns.apply_and_concat_multiple(3, apply_func, sr2.values, [10, 20, 30])
        np.testing.assert_array_equal(a, target_a)
        np.testing.assert_array_equal(b, target_b)
        a, b = combine_fns.apply_and_concat_multiple_nb(3, apply_func_nb, sr2.values, (10, 20, 30))
        np.testing.assert_array_equal(a, target_a)
        np.testing.assert_array_equal(b, target_b)
        # 2d
        target_a = np.array([[1, 2, 3, 1, 2, 3, 1, 2, 3], [4, 5, 6, 4, 5, 6, 4, 5, 6], [7, 8, 9, 7, 8, 9, 7, 8, 9]])
        target_b = np.array(
            [
                [11, 12, 13, 21, 22, 23, 31, 32, 33],
                [14, 15, 16, 24, 25, 26, 34, 35, 36],
                [17, 18, 19, 27, 28, 29, 37, 38, 39],
            ]
        )
        a, b = combine_fns.apply_and_concat_multiple(3, apply_func, df4.values, [10, 20, 30])
        np.testing.assert_array_equal(a, target_a)
        np.testing.assert_array_equal(b, target_b)
        a, b = combine_fns.apply_and_concat_multiple_nb(3, apply_func_nb, df4.values, (10, 20, 30))
        np.testing.assert_array_equal(a, target_a)
        np.testing.assert_array_equal(b, target_b)

    def test_combine_and_concat(self):
        def combine_func(x, y, a):
            return x + y + a

        @njit
        def combine_func_nb(x, y, a):
            return x + y + a

        # 1d
        target = np.array([[103, 104], [106, 108], [109, 112]])
        np.testing.assert_array_equal(
            combine_fns.combine_and_concat(sr2.values, (sr2.values * 2, sr2.values * 3), combine_func, 100), target
        )
        np.testing.assert_array_equal(
            combine_fns.combine_and_concat_nb(sr2.values, (sr2.values * 2, sr2.values * 3), combine_func_nb, 100),
            target,
        )
        # 2d
        target2 = np.array(
            [[103, 106, 109, 104, 108, 112], [112, 115, 118, 116, 120, 124], [121, 124, 127, 128, 132, 136]]
        )
        np.testing.assert_array_equal(
            combine_fns.combine_and_concat(df4.values, (df4.values * 2, df4.values * 3), combine_func, 100), target2
        )
        np.testing.assert_array_equal(
            combine_fns.combine_and_concat_nb(df4.values, (df4.values * 2, df4.values * 3), combine_func_nb, 100),
            target2,
        )

    @pytest.mark.parametrize("n", [0, -1])
    def test_apply_and_concat_one_nb_non_positive_n(self, n):
        @njit
        def apply_func_nb(i, x, a):
            return x + a[i]

        @njit
        def counting_func_nb(i, x, calls):
            calls[0] += 1
            return x + i

        x = np.array([1.0, 2.0])
        empty_a = np.empty(0, dtype=np.float64)
        with pytest.raises(ValueError, match="n must be greater than 0"):
            combine_fns.apply_and_concat_one_nb(n, apply_func_nb, x, empty_a)

        calls = np.zeros(1, dtype=np.int64)
        with pytest.raises(ValueError, match="n must be greater than 0"):
            combine_fns.apply_and_concat_one_nb(n, counting_func_nb, x, calls)
        assert calls[0] == 0

    @pytest.mark.parametrize("n", [0, -1])
    def test_apply_and_concat_multiple_nb_non_positive_n(self, n):
        @njit
        def apply_func_nb(i, x, a):
            return (x, x + a[i])

        @njit
        def counting_func_nb(i, x, calls):
            calls[0] += 1
            return (x, x + i)

        x = np.array([1.0, 2.0])
        empty_a = np.empty(0, dtype=np.float64)
        with pytest.raises(ValueError, match="n must be greater than 0"):
            combine_fns.apply_and_concat_multiple_nb(n, apply_func_nb, x, empty_a)

        calls = np.zeros(1, dtype=np.int64)
        with pytest.raises(ValueError, match="n must be greater than 0"):
            combine_fns.apply_and_concat_multiple_nb(n, counting_func_nb, x, calls)
        assert calls[0] == 0

    def test_combine_and_concat_nb_empty_others(self):
        @njit
        def combine_func_nb(a, b):
            return a + b

        with pytest.raises(ValueError, match="n must be greater than 0"):
            combine_fns.combine_and_concat_nb(np.array([1.0, 2.0]), np.empty((0, 2)), combine_func_nb)

    def test_combine_multiple(self):
        def combine_func(x, y, a):
            return x + y + a

        @njit
        def combine_func_nb(x, y, a):
            return x + y + a

        # 1d
        target = np.array([206, 212, 218])
        np.testing.assert_array_equal(
            combine_fns.combine_multiple((sr2.values, sr2.values * 2, sr2.values * 3), combine_func, 100), target
        )
        np.testing.assert_array_equal(
            combine_fns.combine_multiple_nb((sr2.values, sr2.values * 2, sr2.values * 3), combine_func_nb, 100), target
        )
        # 2d
        target2 = np.array([[206, 212, 218], [224, 230, 236], [242, 248, 254]])
        np.testing.assert_array_equal(
            combine_fns.combine_multiple((df4.values, df4.values * 2, df4.values * 3), combine_func, 100), target2
        )
        np.testing.assert_array_equal(
            combine_fns.combine_multiple_nb((df4.values, df4.values * 2, df4.values * 3), combine_func_nb, 100), target2
        )


# ############# accessors.py ############# #


class TestAccessors:
    def test_indexing(self):
        pd.testing.assert_series_equal(df4.vbt["a6"].obj, df4["a6"].vbt.obj)
        assert df4.vbt["a6"].is_series()
        pd.testing.assert_series_equal(df4.vbt.iloc[:, 0].obj, df4.iloc[:, 0])
        assert df4.vbt.iloc[:, 0].is_series()

        # Single-row selection collapses 2D frame to 1D series accessor
        for selected, expected in [
            (df4.vbt.iloc[0], df4.iloc[0]),
            (df4.vbt.iloc[0, :2], df4.iloc[0, :2]),
            (df4.vbt.iloc[0, [2, 0]], df4.iloc[0, [2, 0]]),
            (df4.vbt.loc["y6"], df4.loc["y6"]),
            (df4.vbt.xs("z6"), df4.xs("z6")),
            (df3.vbt.iloc[0], df3.iloc[0]),
            (df5.vbt.iloc[0], df5.iloc[0]),
            (df5.vbt.loc[("y7", "y8")], df5.loc[("y7", "y8")]),
        ]:
            assert selected.is_series()
            pd.testing.assert_series_equal(selected.obj, expected)

        df_int = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
        assert df_int.vbt.iloc[0].is_series()
        pd.testing.assert_series_equal(df_int.vbt.iloc[0].obj, pd.Series([1, 3], index=["a", "b"]))
        pd.testing.assert_series_equal(df_int.vbt.iloc[1].obj, df_int.iloc[1])

        # 2D selections and Series slicing
        assert df4.vbt.iloc[[0]].is_frame()
        pd.testing.assert_frame_equal(df4.vbt.iloc[[0]].obj, df4.iloc[[0]])
        assert df4.vbt.iloc[[2, 0], [1, 0]].is_frame()
        pd.testing.assert_frame_equal(df4.vbt.iloc[[2, 0], [1, 0]].obj, df4.iloc[[2, 0], [1, 0]])
        assert sr2.vbt.iloc[:2].is_series()
        pd.testing.assert_series_equal(sr2.vbt.iloc[:2].obj, sr2.iloc[:2])

        # Child accessors inheriting BaseAccessor.indexing_func
        sig_df = pd.DataFrame({"a": [True, False], "b": [False, True]}, index=["r0", "r1"])
        sig_row = sig_df.vbt.signals.iloc[0]
        assert sig_row.is_series()
        pd.testing.assert_series_equal(sig_row.obj, sig_df.iloc[0])

        ohlcv_df = pd.DataFrame(
            {"Open": [1.0, 2.0], "High": [1.5, 2.5], "Low": [0.5, 1.5], "Close": [1.2, 2.2]},
            index=["t0", "t1"],
        )
        ohlcv_row = ohlcv_df.vbt.ohlcv.iloc[0]
        assert ohlcv_row.is_series()
        pd.testing.assert_series_equal(ohlcv_row.obj, ohlcv_df.iloc[0])

    def test_freq(self):
        ts = pd.Series(
            [1, 2, 3], index=pd.DatetimeIndex([datetime(2018, 1, 1), datetime(2018, 1, 2), datetime(2018, 1, 3)])
        )
        assert ts.vbt.wrapper.freq == day_dt
        assert ts.vbt(freq="2D").wrapper.freq == day_dt * 2
        assert pd.Series([1, 2, 3]).vbt.wrapper.freq is None
        assert pd.Series([1, 2, 3]).vbt(freq="3D").wrapper.freq == day_dt * 3
        assert pd.Series([1, 2, 3]).vbt(freq=np.timedelta64(4, "D")).wrapper.freq == day_dt * 4

    def test_props(self):
        assert sr1.vbt.is_series()
        assert not sr1.vbt.is_frame()
        assert not df1.vbt.is_series()
        assert df2.vbt.is_frame()

    def test_wrapper(self):
        pd.testing.assert_index_equal(sr2.vbt.wrapper.index, sr2.index)
        pd.testing.assert_index_equal(sr2.vbt.wrapper.columns, sr2.to_frame().columns)
        assert sr2.vbt.wrapper.ndim == sr2.ndim
        assert sr2.vbt.wrapper.name == sr2.name
        assert pd.Series([1, 2, 3]).vbt.wrapper.name is None
        assert sr2.vbt.wrapper.shape == sr2.shape
        assert sr2.vbt.wrapper.shape_2d == (sr2.shape[0], 1)
        pd.testing.assert_index_equal(df4.vbt.wrapper.index, df4.index)
        pd.testing.assert_index_equal(df4.vbt.wrapper.columns, df4.columns)
        assert df4.vbt.wrapper.ndim == df4.ndim
        assert df4.vbt.wrapper.name is None
        assert df4.vbt.wrapper.shape == df4.shape
        assert df4.vbt.wrapper.shape_2d == df4.shape
        pd.testing.assert_series_equal(sr2.vbt.wrapper.wrap(a2), sr2)
        pd.testing.assert_series_equal(sr2.vbt.wrapper.wrap(df2), sr2)
        pd.testing.assert_series_equal(
            sr2.vbt.wrapper.wrap(df2.values, index=df2.index, columns=df2.columns),
            pd.Series(df2.values[:, 0], index=df2.index, name=df2.columns[0]),
        )
        pd.testing.assert_frame_equal(
            sr2.vbt.wrapper.wrap(df4.values, columns=df4.columns),
            pd.DataFrame(df4.values, index=sr2.index, columns=df4.columns),
        )
        pd.testing.assert_frame_equal(df2.vbt.wrapper.wrap(a2), df2)
        pd.testing.assert_frame_equal(df2.vbt.wrapper.wrap(sr2), df2)
        pd.testing.assert_frame_equal(
            df2.vbt.wrapper.wrap(df4.values, columns=df4.columns),
            pd.DataFrame(df4.values, index=df2.index, columns=df4.columns),
        )

    def test_empty(self):
        pd.testing.assert_series_equal(
            pd.Series.vbt.empty(5, index=np.arange(10, 15), name="a", fill_value=5),
            pd.Series(np.full(5, 5), index=np.arange(10, 15), name="a"),
        )
        pd.testing.assert_frame_equal(
            pd.DataFrame.vbt.empty((5, 3), index=np.arange(10, 15), columns=["a", "b", "c"], fill_value=5),
            pd.DataFrame(np.full((5, 3), 5), index=np.arange(10, 15), columns=["a", "b", "c"]),
        )
        pd.testing.assert_series_equal(
            pd.Series.vbt.empty_like(sr2, fill_value=5),
            pd.Series(np.full(sr2.shape, 5), index=sr2.index, name=sr2.name),
        )
        pd.testing.assert_frame_equal(
            pd.DataFrame.vbt.empty_like(df4, fill_value=5),
            pd.DataFrame(np.full(df4.shape, 5), index=df4.index, columns=df4.columns),
        )

    def test_apply_func_on_index(self):
        pd.testing.assert_frame_equal(
            df1.vbt.apply_on_index(lambda idx: idx + "_yo", axis=0),
            pd.DataFrame(
                np.asarray([1]),
                index=pd.Index(["x3_yo"], dtype="object", name="i3"),
                columns=pd.Index(["a3"], dtype="object", name="c3"),
            ),
        )
        pd.testing.assert_frame_equal(
            df1.vbt.apply_on_index(lambda idx: idx + "_yo", axis=1),
            pd.DataFrame(
                np.asarray([1]),
                index=pd.Index(["x3"], dtype="object", name="i3"),
                columns=pd.Index(["a3_yo"], dtype="object", name="c3"),
            ),
        )
        df1_copy = df1.copy()
        df1_copy.vbt.apply_on_index(lambda idx: idx + "_yo", axis=0, inplace=True)
        pd.testing.assert_frame_equal(
            df1_copy,
            pd.DataFrame(
                np.asarray([1]),
                index=pd.Index(["x3_yo"], dtype="object", name="i3"),
                columns=pd.Index(["a3"], dtype="object", name="c3"),
            ),
        )
        df1_copy2 = df1.copy()
        df1_copy2.vbt.apply_on_index(lambda idx: idx + "_yo", axis=1, inplace=True)
        pd.testing.assert_frame_equal(
            df1_copy2,
            pd.DataFrame(
                np.asarray([1]),
                index=pd.Index(["x3"], dtype="object", name="i3"),
                columns=pd.Index(["a3_yo"], dtype="object", name="c3"),
            ),
        )

    def test_stack_index(self):
        pd.testing.assert_frame_equal(
            df5.vbt.stack_index([1, 2, 3], on_top=True),
            pd.DataFrame(
                df5.values,
                index=df5.index,
                columns=pd.MultiIndex.from_tuples(
                    [(1, "a7", "a8"), (2, "b7", "b8"), (3, "c7", "c8")], names=[None, "c7", "c8"]
                ),
            ),
        )
        pd.testing.assert_frame_equal(
            df5.vbt.stack_index([1, 2, 3], on_top=False),
            pd.DataFrame(
                df5.values,
                index=df5.index,
                columns=pd.MultiIndex.from_tuples(
                    [("a7", "a8", 1), ("b7", "b8", 2), ("c7", "c8", 3)], names=["c7", "c8", None]
                ),
            ),
        )

    def test_drop_levels(self):
        pd.testing.assert_frame_equal(
            df5.vbt.drop_levels("c7"),
            pd.DataFrame(df5.values, index=df5.index, columns=pd.Index(["a8", "b8", "c8"], dtype="object", name="c8")),
        )

    def test_rename_levels(self):
        pd.testing.assert_frame_equal(
            df5.vbt.rename_levels({"c8": "c9"}),
            pd.DataFrame(
                df5.values,
                index=df5.index,
                columns=pd.MultiIndex.from_tuples([("a7", "a8"), ("b7", "b8"), ("c7", "c8")], names=["c7", "c9"]),
            ),
        )
        df = pd.DataFrame([[1, 2], [3, 4]], columns=pd.Index(["x", "y"], name="c"))
        pd.testing.assert_frame_equal(
            df.vbt.rename_levels({"c": "d"}),
            pd.DataFrame([[1, 2], [3, 4]], columns=pd.Index(["x", "y"], name="d")),
        )
        assert df.columns.name == "c"

    def test_select_levels(self):
        pd.testing.assert_frame_equal(
            df5.vbt.select_levels("c8"),
            pd.DataFrame(df5.values, index=df5.index, columns=pd.Index(["a8", "b8", "c8"], dtype="object", name="c8")),
        )

    def test_drop_redundant_levels(self):
        pd.testing.assert_frame_equal(
            df5.vbt.stack_index(pd.RangeIndex(start=0, step=1, stop=3)).vbt.drop_redundant_levels(), df5
        )

    def test_drop_duplicate_levels(self):
        pd.testing.assert_frame_equal(
            df5.vbt.stack_index(df5.columns.get_level_values(0)).vbt.drop_duplicate_levels(), df5
        )

    def test_to_array(self):
        np.testing.assert_array_equal(sr2.vbt.to_1d_array(), sr2.values)
        np.testing.assert_array_equal(sr2.vbt.to_2d_array(), sr2.to_frame().values)
        np.testing.assert_array_equal(df2.vbt.to_1d_array(), df2.iloc[:, 0].values)
        np.testing.assert_array_equal(df2.vbt.to_2d_array(), df2.values)

    def test_tile(self):
        pd.testing.assert_frame_equal(
            df4.vbt.tile(2, keys=["a", "b"], axis=0),
            pd.DataFrame(
                np.asarray([[1, 2, 3], [4, 5, 6], [7, 8, 9], [1, 2, 3], [4, 5, 6], [7, 8, 9]]),
                index=pd.MultiIndex.from_tuples(
                    [("a", "x6"), ("a", "y6"), ("a", "z6"), ("b", "x6"), ("b", "y6"), ("b", "z6")], names=[None, "i6"]
                ),
                columns=df4.columns,
            ),
        )
        pd.testing.assert_frame_equal(
            df4.vbt.tile(2, keys=["a", "b"], axis=1),
            pd.DataFrame(
                np.asarray([[1, 2, 3, 1, 2, 3], [4, 5, 6, 4, 5, 6], [7, 8, 9, 7, 8, 9]]),
                index=df4.index,
                columns=pd.MultiIndex.from_tuples(
                    [("a", "a6"), ("a", "b6"), ("a", "c6"), ("b", "a6"), ("b", "b6"), ("b", "c6")], names=[None, "c6"]
                ),
            ),
        )

    def test_repeat(self):
        pd.testing.assert_frame_equal(
            df4.vbt.repeat(2, keys=["a", "b"], axis=0),
            pd.DataFrame(
                np.asarray([[1, 2, 3], [1, 2, 3], [4, 5, 6], [4, 5, 6], [7, 8, 9], [7, 8, 9]]),
                index=pd.MultiIndex.from_tuples(
                    [("x6", "a"), ("x6", "b"), ("y6", "a"), ("y6", "b"), ("z6", "a"), ("z6", "b")], names=["i6", None]
                ),
                columns=df4.columns,
            ),
        )
        pd.testing.assert_frame_equal(
            df4.vbt.repeat(2, keys=["a", "b"], axis=1),
            pd.DataFrame(
                np.asarray([[1, 1, 2, 2, 3, 3], [4, 4, 5, 5, 6, 6], [7, 7, 8, 8, 9, 9]]),
                index=df4.index,
                columns=pd.MultiIndex.from_tuples(
                    [("a6", "a"), ("a6", "b"), ("b6", "a"), ("b6", "b"), ("c6", "a"), ("c6", "b")], names=["c6", None]
                ),
            ),
        )

    @pytest.mark.parametrize("axis", [0, 1])
    @pytest.mark.parametrize("broadcast", [False, True])
    @pytest.mark.parametrize("categorical_missing", [False, True])
    def test_align_to_filtered_grid(self, axis, broadcast, categorical_missing):
        source = pd.Index(["A", "B"], name="asset")
        labels = ["A", "B", "C"]
        if categorical_missing:
            source = pd.Index(["A", "B", None], name="asset")
            labels = pd.CategoricalIndex(["A", "B", None, "C"], categories=["C", "B", "A"], ordered=True)
        full = pd.MultiIndex.from_product([[1, 2], labels], names=["parameter", "asset"])
        target = full[[5, 2, 4, 1]] if categorical_missing else full[[4, 0, 3, 1]]
        # Requests are B,missing,A,B or B,A,A,B, with unused C left behind by filtering.
        values = [[10, 20, 30], [11, 22, 33]] if categorical_missing else [[10, 20], [11, 22]]
        prices = pd.DataFrame(values, columns=source)
        other = pd.DataFrame(np.zeros((2, 4), dtype=int), columns=target)
        expected_values = (
            [[20, 30, 10, 20], [22, 33, 11, 22]] if categorical_missing else [[20, 10, 10, 20], [22, 11, 11, 22]]
        )
        expected = pd.DataFrame(expected_values, columns=target)
        if axis == 0:
            prices, other, expected = prices.T, other.T, expected.T
        prices_before, other_before = prices.copy(deep=True), other.copy(deep=True)

        # Both public preparation paths must preserve the values and the complete target axes.
        if broadcast:
            kwargs = dict(align_index=axis == 0, align_columns=axis == 1)
            kwargs["index_from" if axis == 0 else "columns_from"] = 1
            result, aligned_other = reshape_fns.broadcast(prices, other, **kwargs)
            pd.testing.assert_frame_equal(aligned_other, other_before)
        else:
            result = prices.vbt.align_to(other)
        pd.testing.assert_frame_equal(result, expected)
        pd.testing.assert_frame_equal(prices, prices_before)
        pd.testing.assert_frame_equal(other, other_before)

    @pytest.mark.parametrize("axis", [0, 1])
    @pytest.mark.parametrize("empty", [False, True])
    def test_align_to_missing_keys_from_empty_source(self, axis, empty):
        source_axis = pd.MultiIndex(levels=[["A"]], codes=[[] if empty else [-1]], names=["asset"])
        target_axis = pd.MultiIndex(levels=[["B"]], codes=[[-1, -1]], names=["asset"])
        source = pd.DataFrame(np.empty((2, 0)) if empty else [[10], [20]], columns=source_axis)
        target = pd.DataFrame([[7, 8], [9, 10]], columns=target_axis)
        expected = pd.DataFrame([[10, 10], [20, 20]], columns=target_axis)
        if axis == 0:
            source, target, expected = source.T, target.T, expected.T
        source_before, target_before = source.copy(deep=True), target.copy(deep=True)

        # Missing keys can repeat a real source position; an empty source must reject them.
        if empty:
            with pytest.raises(ValueError):
                source.vbt.align_to(target)
        else:
            pd.testing.assert_frame_equal(source.vbt.align_to(target), expected)
        pd.testing.assert_frame_equal(source, source_before)
        pd.testing.assert_frame_equal(target, target_before)

    def test_align_to(self):
        multi_c1 = pd.MultiIndex.from_arrays([["a8", "b8"]], names=["c8"])
        multi_c2 = pd.MultiIndex.from_arrays([["a7", "a7", "c7", "c7"], ["a8", "b8", "a8", "b8"]], names=["c7", "c8"])
        df10 = pd.DataFrame([[1, 2], [4, 5], [7, 8]], columns=multi_c1)
        df20 = pd.DataFrame([[1, 2, 3, 4], [4, 5, 6, 7], [7, 8, 9, 10]], columns=multi_c2)
        pd.testing.assert_frame_equal(
            df10.vbt.align_to(df20),
            pd.DataFrame(
                np.asarray([[1, 2, 1, 2], [4, 5, 4, 5], [7, 8, 7, 8]]),
                index=pd.RangeIndex(start=0, stop=3, step=1),
                columns=multi_c2,
            ),
        )

    def test_broadcast(self):
        a, b = pd.Series.vbt.broadcast(sr2, 10)
        b_target = pd.Series(np.full(sr2.shape, 10), index=sr2.index, name=sr2.name)
        pd.testing.assert_series_equal(a, sr2)
        pd.testing.assert_series_equal(b, b_target)
        a, b = sr2.vbt.broadcast(10)
        pd.testing.assert_series_equal(a, sr2)
        pd.testing.assert_series_equal(b, b_target)

    def test_broadcast_to(self):
        pd.testing.assert_frame_equal(sr2.vbt.broadcast_to(df2), df2)
        pd.testing.assert_frame_equal(sr2.vbt.broadcast_to(df2.vbt), df2)

    def test_apply(self):
        pd.testing.assert_series_equal(sr2.vbt.apply(apply_func=lambda x: x**2), sr2**2)
        pd.testing.assert_series_equal(sr2.vbt.apply(apply_func=lambda x: x**2, to_2d=True), sr2**2)
        pd.testing.assert_frame_equal(df4.vbt.apply(apply_func=lambda x: x**2), df4**2)

    def test_concat(self):
        pd.testing.assert_frame_equal(
            pd.DataFrame.vbt.concat(pd.Series([1, 2, 3]), pd.Series([1, 2, 3])),
            pd.DataFrame({0: pd.Series([1, 2, 3]), 1: pd.Series([1, 2, 3])}),
        )
        target = pd.DataFrame(
            np.array([[1, 1, 1, 10, 10, 10, 1, 2, 3], [2, 2, 2, 10, 10, 10, 4, 5, 6], [3, 3, 3, 10, 10, 10, 7, 8, 9]]),
            index=pd.MultiIndex.from_tuples([("x2", "x6"), ("y2", "y6"), ("z2", "z6")], names=["i2", "i6"]),
            columns=pd.MultiIndex.from_tuples(
                [
                    ("a", "a6"),
                    ("a", "b6"),
                    ("a", "c6"),
                    ("b", "a6"),
                    ("b", "b6"),
                    ("b", "c6"),
                    ("c", "a6"),
                    ("c", "b6"),
                    ("c", "c6"),
                ],
                names=[None, "c6"],
            ),
        )
        pd.testing.assert_frame_equal(pd.DataFrame.vbt.concat(sr2, 10, df4, keys=["a", "b", "c"]), target)
        pd.testing.assert_frame_equal(sr2.vbt.concat(10, df4, keys=["a", "b", "c"]), target)
        # Single object
        pd.testing.assert_frame_equal(df4.vbt.concat(), df4)
        pd.testing.assert_frame_equal(pd.DataFrame.vbt.concat(df4), df4)
        df4_keyed = pd.concat([df4], axis=1, keys=["k"])
        pd.testing.assert_frame_equal(df4.vbt.concat(keys=["k"]), df4_keyed)
        pd.testing.assert_frame_equal(pd.DataFrame.vbt.concat(df4, keys=["k"]), df4_keyed)
        pd.testing.assert_frame_equal(sr2.vbt.concat(), sr2.to_frame())
        pd.testing.assert_frame_equal(pd.DataFrame.vbt.concat(sr2), sr2.to_frame())
        pd.testing.assert_frame_equal(
            pd.Series([1, 2, 3]).vbt.concat(),
            pd.DataFrame({0: pd.Series([1, 2, 3])}),
        )
        sr2_keyed = pd.concat([sr2.to_frame()], axis=1, keys=["k"])
        pd.testing.assert_frame_equal(sr2.vbt.concat(keys=["k"]), sr2_keyed)
        pd.testing.assert_frame_equal(pd.DataFrame.vbt.concat(sr2, keys=["k"]), sr2_keyed)

    def test_apply_and_concat(self):
        def apply_func(i, x, y, c, d=1):
            return x + y[i] + c + d

        @njit
        def apply_func_nb(i, x, y, c, d):
            return x + y[i] + c + d

        target = pd.DataFrame(
            np.array([[112, 113, 114], [113, 114, 115], [114, 115, 116]]),
            index=pd.Index(["x2", "y2", "z2"], dtype="object", name="i2"),
            columns=pd.Index(["a", "b", "c"], dtype="object"),
        )
        pd.testing.assert_frame_equal(
            sr2.vbt.apply_and_concat(3, np.array([1, 2, 3]), 10, apply_func=apply_func, d=100, keys=["a", "b", "c"]),
            target,
        )
        pd.testing.assert_frame_equal(
            sr2.vbt.apply_and_concat(
                3, np.array([1, 2, 3]), 10, 100, apply_func=apply_func_nb, numba_loop=True, keys=["a", "b", "c"]
            ),
            target,
        )
        if ray_available:
            with pytest.raises(Exception):
                sr2.vbt.apply_and_concat(
                    3,
                    np.array([1, 2, 3]),
                    10,
                    100,
                    apply_func=apply_func_nb,
                    numba_loop=True,
                    use_ray=True,
                    keys=["a", "b", "c"],
                )
            pd.testing.assert_frame_equal(
                sr2.vbt.apply_and_concat(
                    3, np.array([1, 2, 3]), 10, apply_func=apply_func, d=100, keys=["a", "b", "c"], use_ray=True
                ),
                target,
            )
        pd.testing.assert_frame_equal(
            sr2.vbt.apply_and_concat(3, np.array([1, 2, 3]), 10, apply_func=apply_func, d=100),
            pd.DataFrame(
                target.values, index=target.index, columns=pd.Index([0, 1, 2], dtype="int64", name="apply_idx")
            ),
        )

        def apply_func2(i, x, y, c, d=1):
            return x + y + c + d

        pd.testing.assert_frame_equal(
            sr2.vbt.apply_and_concat(
                3,
                np.array([[1], [2], [3]]),
                10,
                apply_func=apply_func2,
                d=100,
                keys=["a", "b", "c"],
                to_2d=True,  # otherwise (3, 1) + (1, 3) = (3, 3) != (3, 1) -> error
            ),
            pd.DataFrame(
                np.array([[112, 112, 112], [114, 114, 114], [116, 116, 116]]),
                index=target.index,
                columns=target.columns,
            ),
        )
        target2 = pd.DataFrame(
            np.array([[112, 113, 114], [113, 114, 115], [114, 115, 116]]),
            index=pd.Index(["x4", "y4", "z4"], dtype="object", name="i4"),
            columns=pd.MultiIndex.from_tuples([("a", "a4"), ("b", "a4"), ("c", "a4")], names=[None, "c4"]),
        )
        pd.testing.assert_frame_equal(
            df2.vbt.apply_and_concat(3, np.array([1, 2, 3]), 10, apply_func=apply_func, d=100, keys=["a", "b", "c"]),
            target2,
        )
        pd.testing.assert_frame_equal(
            df2.vbt.apply_and_concat(
                3, np.array([1, 2, 3]), 10, 100, apply_func=apply_func_nb, numba_loop=True, keys=["a", "b", "c"]
            ),
            target2,
        )
        if ray_available:
            pd.testing.assert_frame_equal(
                df2.vbt.apply_and_concat(
                    3, np.array([1, 2, 3]), 10, apply_func=apply_func, d=100, keys=["a", "b", "c"], use_ray=True
                ),
                target2,
            )

    def test_combine(self):
        def combine_func(x, y, a, b=1):
            return x + y + a + b

        @njit
        def combine_func_nb(x, y, a, b):
            return x + y + a + b

        pd.testing.assert_series_equal(
            sr2.vbt.combine(10, 100, b=1000, combine_func=combine_func),
            pd.Series(
                np.array([1111, 1112, 1113]),
                index=pd.Index(["x2", "y2", "z2"], dtype="object", name="i2"),
                name=sr2.name,
            ),
        )
        pd.testing.assert_series_equal(
            sr2.vbt.combine(10, 100, 1000, combine_func=combine_func_nb),
            pd.Series(
                np.array([1111, 1112, 1113]),
                index=pd.Index(["x2", "y2", "z2"], dtype="object", name="i2"),
                name=sr2.name,
            ),
        )

        @njit
        def combine_func2_nb(x, y):
            return x + y + np.array([[1], [2], [3]])

        pd.testing.assert_series_equal(
            sr2.vbt.combine(10, combine_func=combine_func2_nb, to_2d=True),
            pd.Series(np.array([12, 14, 16]), index=pd.Index(["x2", "y2", "z2"], dtype="object", name="i2"), name="a2"),
        )

        @njit
        def combine_func3_nb(x, y):
            return x + y

        pd.testing.assert_frame_equal(
            df4.vbt.combine(sr2, combine_func=combine_func3_nb),
            pd.DataFrame(
                np.array([[2, 3, 4], [6, 7, 8], [10, 11, 12]]),
                index=pd.MultiIndex.from_tuples([("x6", "x2"), ("y6", "y2"), ("z6", "z2")], names=["i6", "i2"]),
                columns=pd.Index(["a6", "b6", "c6"], dtype="object", name="c6"),
            ),
        )

        target = pd.DataFrame(
            np.array([[232, 233, 234], [236, 237, 238], [240, 241, 242]]),
            index=pd.MultiIndex.from_tuples([("x2", "x6"), ("y2", "y6"), ("z2", "z6")], names=["i2", "i6"]),
            columns=pd.Index(["a6", "b6", "c6"], dtype="object", name="c6"),
        )
        pd.testing.assert_frame_equal(sr2.vbt.combine([10, df4], 10, b=100, combine_func=combine_func), target)
        pd.testing.assert_frame_equal(
            sr2.vbt.combine([10, df4], 10, 100, combine_func=combine_func_nb, numba_loop=True), target
        )
        if ray_available:
            with pytest.raises(Exception):
                sr2.vbt.combine([10, df4], 10, 100, combine_func=combine_func_nb, numba_loop=True, use_ray=True)
        pd.testing.assert_frame_equal(
            df4.vbt.combine([10, sr2], 10, b=100, combine_func=combine_func),
            pd.DataFrame(
                target.values,
                index=pd.MultiIndex.from_tuples([("x6", "x2"), ("y6", "y2"), ("z6", "z2")], names=["i6", "i2"]),
                columns=target.columns,
            ),
        )
        target2 = pd.DataFrame(
            np.array([[121, 121, 121, 112, 113, 114], [122, 122, 122, 116, 117, 118], [123, 123, 123, 120, 121, 122]]),
            index=pd.MultiIndex.from_tuples([("x2", "x6"), ("y2", "y6"), ("z2", "z6")], names=["i2", "i6"]),
            columns=pd.MultiIndex.from_tuples(
                [(0, "a6"), (0, "b6"), (0, "c6"), (1, "a6"), (1, "b6"), (1, "c6")], names=["combine_idx", "c6"]
            ),
        )
        pd.testing.assert_frame_equal(
            sr2.vbt.combine([10, df4], 10, b=100, combine_func=combine_func, concat=True), target2
        )
        pd.testing.assert_frame_equal(
            sr2.vbt.combine([10, df4], 10, 100, combine_func=combine_func_nb, numba_loop=True, concat=True), target2
        )
        if ray_available:
            pd.testing.assert_frame_equal(
                sr2.vbt.combine([10, df4], 10, b=100, combine_func=combine_func, concat=True, use_ray=True), target2
            )
        pd.testing.assert_frame_equal(
            sr2.vbt.combine(
                [10, df4], 10, b=100, combine_func=lambda x, y, a, b=1: x + y + a + b, concat=True, keys=["a", "b"]
            ),
            pd.DataFrame(
                target2.values,
                index=target2.index,
                columns=pd.MultiIndex.from_tuples(
                    [("a", "a6"), ("a", "b6"), ("a", "c6"), ("b", "a6"), ("b", "b6"), ("b", "c6")], names=[None, "c6"]
                ),
            ),
        )
