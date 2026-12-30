import numpy as np
import pandas as pd

from vectorbt.base import reshape_fns


def test_unstack_single_cell_with_multiindex_rows():
    index = pd.MultiIndex.from_tuples([("A", "open")], names=["symbol", "field"])
    df = pd.DataFrame({"value": ["buy"]}, index=index)

    expected = pd.DataFrame(
        [["buy"]],
        index=pd.Index(["A"], name="symbol"),
        columns=pd.Index(["open"], name="field"),
    )
    pd.testing.assert_frame_equal(reshape_fns.unstack_to_df(df), expected)
    np.testing.assert_array_equal(reshape_fns.unstack_to_array(df), [["buy"]])
