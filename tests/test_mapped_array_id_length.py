import pytest

import vectorbt as vbt


@pytest.mark.parametrize("id_arr", [[0], [0, 1, 2]])
def test_mapped_array_rejects_mismatched_id_length(id_arr):
    wrapper = vbt.ArrayWrapper(index=["x", "y"], columns=["a"], ndim=1)

    with pytest.raises(AssertionError, match="Axis 0"):
        vbt.MappedArray(wrapper, [10, 20], [0, 0], id_arr=id_arr)
