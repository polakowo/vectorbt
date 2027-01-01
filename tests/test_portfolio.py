import pickle
import warnings
from copy import copy, deepcopy
from datetime import datetime, timedelta
from multiprocessing.reduction import ForkingPickler

import dill
import numpy as np
import pandas as pd
import pytest
from numba import njit, typeof
from numba.typed import List

import vectorbt as vbt
from tests.utils import SIZE_GRANULARITY_CASES, make_index_representations, record_arrays_close
from vectorbt.base import reshape_fns
from vectorbt.generic.enums import drawdown_dt
from vectorbt.portfolio import dispatch, nb
from vectorbt.portfolio.enums import *
from vectorbt.utils.random_ import set_seed

seed = 42

day_dt = np.timedelta64(86400000000000)

price = pd.Series(
    [1.0, 2.0, 3.0, 4.0, 5.0],
    index=pd.Index(
        [datetime(2020, 1, 1), datetime(2020, 1, 2), datetime(2020, 1, 3), datetime(2020, 1, 4), datetime(2020, 1, 5)]
    ),
)
price_wide = price.vbt.tile(3, keys=["a", "b", "c"])
big_price = pd.DataFrame(np.random.uniform(size=(1000,)))
big_price.index = [datetime(2018, 1, 1) + timedelta(days=i) for i in range(1000)]
big_price_wide = big_price.vbt.tile(1000)


# ############# Global ############# #


def setup_module():
    vbt.settings.numba["check_func_suffix"] = True
    vbt.settings.portfolio["attach_call_seq"] = True
    vbt.settings.caching.enabled = False
    vbt.settings.caching.whitelist = []
    vbt.settings.caching.blacklist = []


def teardown_module():
    vbt.settings.reset()


# ############# nb ############# #


def assert_same_tuple(tup1, tup2):
    for i in range(len(tup1)):
        assert tup1[i] == tup2[i] or np.isnan(tup1[i]) and np.isnan(tup2[i])


@pytest.mark.parametrize("test_row_wise", [False, True])
@pytest.mark.parametrize("test_flexible", [False, True])
def test_order_func_init_records(test_row_wise, test_flexible):
    close = pd.Series([1.0])
    seen = {}

    def order_func(c):
        seen["order_records"] = c.order_records.copy()
        seen["log_records"] = c.log_records.copy()
        seen["last_pos_record"] = c.last_pos_record.copy()
        seen["pos_record_now"] = c.pos_record_now.copy()
        return nb.NoOrder

    def flex_order_func(c):
        seen["order_records"] = c.order_records.copy()
        seen["log_records"] = c.log_records.copy()
        seen["last_pos_record"] = c.last_pos_record.copy()
        return -1, nb.NoOrder

    pf = vbt.Portfolio.from_order_func(
        close,
        flex_order_func if test_flexible else order_func,
        use_numba=False,
        row_wise=test_row_wise,
        flexible=test_flexible,
        init_temp_records=True,
    )

    assert pf.orders.count() == 0
    record_arrays_close(
        seen["order_records"],
        np.array([(-1, -1, -1, np.nan, np.nan, np.nan, -1)], dtype=order_dt),
    )
    record_arrays_close(
        seen["log_records"],
        np.array(
            [
                (
                    -1,
                    -1,
                    -1,
                    -1,
                    np.nan,
                    np.nan,
                    np.nan,
                    np.nan,
                    np.nan,
                    np.nan,
                    np.nan,
                    np.nan,
                    -1,
                    -1,
                    np.nan,
                    np.nan,
                    np.nan,
                    np.nan,
                    np.nan,
                    np.nan,
                    np.nan,
                    False,
                    False,
                    False,
                    False,
                    np.nan,
                    np.nan,
                    np.nan,
                    np.nan,
                    np.nan,
                    np.nan,
                    np.nan,
                    np.nan,
                    np.nan,
                    -1,
                    -1,
                    -1,
                    -1,
                )
            ],
            dtype=log_dt,
        ),
    )
    record_arrays_close(
        seen["last_pos_record"],
        np.array(
            [(-1, -1, np.nan, -1, np.nan, np.nan, -1, np.nan, np.nan, np.nan, np.nan, -1, -1, -1)], dtype=trade_dt
        ),
    )
    if not test_flexible:
        record_arrays_close(
            seen["pos_record_now"],
            np.array(
                (-1, -1, np.nan, -1, np.nan, np.nan, -1, np.nan, np.nan, np.nan, np.nan, -1, -1, -1), dtype=trade_dt
            ),
        )


def test_sim_orders_init_temp_records():
    order_records, log_records = nb.simulate_from_orders_nb(
        (1, 1),
        np.array([1]),
        np.array([100.0]),
        np.array([[0]]),
        close=np.array([[1.0]]),
        max_orders=1,
        max_logs=1,
        init_temp_records=False,
    )

    record_arrays_close(
        order_records,
        np.array([(0, 0, 0, 100.0, 1.0, 0.0, 0)], dtype=order_dt),
    )
    assert len(log_records) == 0


def test_execute_order_nb():
    # Errors, ignored and rejected orders
    with pytest.raises(Exception):
        _ = nb.execute_order_nb(ProcessOrderState(-100.0, 100.0, 0.0, 100.0, 10.0, 1100.0, 0, 0), nb.order_nb(10, 10))
    with pytest.raises(Exception):
        _ = nb.execute_order_nb(ProcessOrderState(np.nan, 100.0, 0.0, 100.0, 10.0, 1100.0, 0, 0), nb.order_nb(10, 10))
    with pytest.raises(Exception):
        _ = nb.execute_order_nb(ProcessOrderState(100.0, np.inf, 0.0, 100.0, 10.0, 1100.0, 0, 0), nb.order_nb(10, 10))
    with pytest.raises(Exception):
        _ = nb.execute_order_nb(ProcessOrderState(100.0, np.nan, 0.0, 100.0, 10.0, 1100.0, 0, 0), nb.order_nb(10, 10))
    with pytest.raises(Exception):
        _ = nb.execute_order_nb(ProcessOrderState(100.0, 100.0, np.nan, 100.0, 10.0, 1100.0, 0, 0), nb.order_nb(10, 10))
    with pytest.raises(Exception):
        _ = nb.execute_order_nb(ProcessOrderState(100.0, 100.0, -10.0, 100.0, 10.0, 1100.0, 0, 0), nb.order_nb(10, 10))
    with pytest.raises(Exception):
        _ = nb.execute_order_nb(ProcessOrderState(100.0, 100.0, 0.0, np.nan, 10.0, 1100.0, 0, 0), nb.order_nb(10, 10))
    with pytest.raises(Exception):
        _ = nb.execute_order_nb(
            ProcessOrderState(100.0, 100.0, 0.0, 100.0, 10.0, 1100.0, 0, 0), nb.order_nb(10, 10, size_type=-2)
        )
    with pytest.raises(Exception):
        _ = nb.execute_order_nb(
            ProcessOrderState(100.0, 100.0, 0.0, 100.0, 10.0, 1100.0, 0, 0), nb.order_nb(10, 10, size_type=20)
        )
    with pytest.raises(Exception):
        _ = nb.execute_order_nb(
            ProcessOrderState(100.0, 100.0, 0.0, 100.0, 10.0, 1100.0, 0, 0), nb.order_nb(10, 10, direction=-2)
        )
    with pytest.raises(Exception):
        _ = nb.execute_order_nb(
            ProcessOrderState(100.0, 100.0, 0.0, 100.0, 10.0, 1100.0, 0, 0), nb.order_nb(10, 10, direction=20)
        )
    with pytest.raises(Exception):
        _ = nb.execute_order_nb(
            ProcessOrderState(100.0, -100.0, 0.0, 100.0, 10.0, 1100.0, 0, 0),
            nb.order_nb(10, 10, direction=Direction.LongOnly),
        )
    with pytest.raises(Exception):
        _ = nb.execute_order_nb(
            ProcessOrderState(100.0, 100.0, 0.0, 100.0, 10.0, 1100.0, 0, 0),
            nb.order_nb(10, 10, direction=Direction.ShortOnly),
        )
    with pytest.raises(Exception):
        _ = nb.execute_order_nb(
            ProcessOrderState(100.0, 100.0, 0.0, 100.0, 10.0, 1100.0, 0, 0), nb.order_nb(10, np.inf)
        )
    with pytest.raises(Exception):
        _ = nb.execute_order_nb(ProcessOrderState(100.0, 100.0, 0.0, 100.0, 10.0, 1100.0, 0, 0), nb.order_nb(10, -10))
    with pytest.raises(Exception):
        _ = nb.execute_order_nb(
            ProcessOrderState(100.0, 100.0, 0.0, 100.0, 10.0, 1100.0, 0, 0), nb.order_nb(10, 10, fees=np.inf)
        )
    with pytest.raises(Exception):
        _ = nb.execute_order_nb(
            ProcessOrderState(100.0, 100.0, 0.0, 100.0, 10.0, 1100.0, 0, 0), nb.order_nb(10, 10, fees=np.nan)
        )
    with pytest.raises(Exception):
        _ = nb.execute_order_nb(
            ProcessOrderState(100.0, 100.0, 0.0, 100.0, 10.0, 1100.0, 0, 0), nb.order_nb(10, 10, fixed_fees=np.inf)
        )
    with pytest.raises(Exception):
        _ = nb.execute_order_nb(
            ProcessOrderState(100.0, 100.0, 0.0, 100.0, 10.0, 1100.0, 0, 0), nb.order_nb(10, 10, fixed_fees=np.nan)
        )
    with pytest.raises(Exception):
        _ = nb.execute_order_nb(
            ProcessOrderState(100.0, 100.0, 0.0, 100.0, 10.0, 1100.0, 0, 0), nb.order_nb(10, 10, slippage=np.inf)
        )
    with pytest.raises(Exception):
        _ = nb.execute_order_nb(
            ProcessOrderState(100.0, 100.0, 0.0, 100.0, 10.0, 1100.0, 0, 0), nb.order_nb(10, 10, slippage=-1)
        )
    with pytest.raises(Exception):
        _ = nb.execute_order_nb(
            ProcessOrderState(100.0, 100.0, 0.0, 100.0, 10.0, 1100.0, 0, 0), nb.order_nb(10, 10, min_size=np.inf)
        )
    with pytest.raises(Exception):
        _ = nb.execute_order_nb(
            ProcessOrderState(100.0, 100.0, 0.0, 100.0, 10.0, 1100.0, 0, 0), nb.order_nb(10, 10, min_size=-1)
        )
    with pytest.raises(Exception):
        _ = nb.execute_order_nb(
            ProcessOrderState(100.0, 100.0, 0.0, 100.0, 10.0, 1100.0, 0, 0), nb.order_nb(10, 10, max_size=0)
        )
    with pytest.raises(Exception):
        _ = nb.execute_order_nb(
            ProcessOrderState(100.0, 100.0, 0.0, 100.0, 10.0, 1100.0, 0, 0), nb.order_nb(10, 10, max_size=-10)
        )
    with pytest.raises(Exception):
        _ = nb.execute_order_nb(
            ProcessOrderState(100.0, 100.0, 0.0, 100.0, 10.0, 1100.0, 0, 0), nb.order_nb(10, 10, reject_prob=np.nan)
        )
    with pytest.raises(Exception):
        _ = nb.execute_order_nb(
            ProcessOrderState(100.0, 100.0, 0.0, 100.0, 10.0, 1100.0, 0, 0), nb.order_nb(10, 10, reject_prob=-1)
        )
    with pytest.raises(Exception):
        _ = nb.execute_order_nb(
            ProcessOrderState(100.0, 100.0, 0.0, 100.0, 10.0, 1100.0, 0, 0), nb.order_nb(10, 10, reject_prob=2)
        )
    with pytest.raises(Exception):
        _ = nb.execute_order_nb(
            ProcessOrderState(100.0, 100.0, 0.0, 100.0, 10.0, 1100.0), nb.order_nb(10, 10, size_granularity=-10)
        )

    exec_state, order_result = nb.execute_order_nb(
        ProcessOrderState(100.0, 100.0, 0.0, 100.0, 10.0, np.nan, 0, 0),
        nb.order_nb(1, 10, size_type=SizeType.TargetPercent),
    )
    assert exec_state == ExecuteOrderState(cash=100.0, position=100.0, debt=0.0, free_cash=100.0)
    assert_same_tuple(
        order_result, OrderResult(size=np.nan, price=np.nan, fees=np.nan, side=-1, status=1, status_info=3)
    )
    exec_state, order_result = nb.execute_order_nb(
        ProcessOrderState(100.0, 100.0, 0.0, 100.0, 10.0, -10.0, 0, 0),
        nb.order_nb(1, 10, size_type=SizeType.TargetPercent),
    )
    assert exec_state == ExecuteOrderState(cash=100.0, position=100.0, debt=0.0, free_cash=100.0)
    assert_same_tuple(
        order_result, OrderResult(size=np.nan, price=np.nan, fees=np.nan, side=-1, status=2, status_info=4)
    )
    with pytest.raises(Exception):
        _ = nb.execute_order_nb(
            ProcessOrderState(100.0, 100.0, 0.0, 100.0, np.inf, 1100.0, 0, 0),
            nb.order_nb(10, 10, size_type=SizeType.Value),
        )
    with pytest.raises(Exception):
        _ = nb.execute_order_nb(
            ProcessOrderState(100.0, 100.0, 0.0, 100.0, -10.0, 1100, 0, 0),
            nb.order_nb(10, 10, size_type=SizeType.Value),
        )
    exec_state, order_result = nb.execute_order_nb(
        ProcessOrderState(100.0, 100.0, 0.0, 100.0, np.nan, 1100.0, 0, 0), nb.order_nb(10, 10, size_type=SizeType.Value)
    )
    assert exec_state == ExecuteOrderState(cash=100.0, position=100.0, debt=0.0, free_cash=100.0)
    with pytest.raises(Exception):
        _ = nb.execute_order_nb(
            ProcessOrderState(100.0, 100.0, 0.0, 100.0, np.inf, 1100.0, 0, 0),
            nb.order_nb(10, 10, size_type=SizeType.TargetValue),
        )
    with pytest.raises(Exception):
        _ = nb.execute_order_nb(
            ProcessOrderState(100.0, 100.0, 0.0, 100.0, -10.0, 1100, 0, 0),
            nb.order_nb(10, 10, size_type=SizeType.TargetValue),
        )
    exec_state, order_result = nb.execute_order_nb(
        ProcessOrderState(100.0, 100.0, 0.0, 100.0, np.nan, 1100.0, 0, 0),
        nb.order_nb(10, 10, size_type=SizeType.TargetValue),
    )
    assert exec_state == ExecuteOrderState(cash=100.0, position=100.0, debt=0.0, free_cash=100.0)
    assert_same_tuple(
        order_result, OrderResult(size=np.nan, price=np.nan, fees=np.nan, side=-1, status=1, status_info=2)
    )
    exec_state, order_result = nb.execute_order_nb(
        ProcessOrderState(100.0, -10.0, 0.0, 100.0, 10.0, 1100.0, 0, 0),
        nb.order_nb(np.inf, 10, direction=Direction.ShortOnly),
    )
    assert exec_state == ExecuteOrderState(cash=200.0, position=-20.0, debt=100.0, free_cash=0.0)
    assert_same_tuple(order_result, OrderResult(size=10.0, price=10.0, fees=0.0, side=1, status=0, status_info=-1))
    exec_state, order_result = nb.execute_order_nb(
        ProcessOrderState(100.0, -10.0, 0.0, 100.0, 10.0, 1100.0, 0, 0),
        nb.order_nb(-np.inf, 10, direction=Direction.Both),
    )
    assert exec_state == ExecuteOrderState(cash=200.0, position=-20.0, debt=100.0, free_cash=0.0)
    assert_same_tuple(order_result, OrderResult(size=10.0, price=10.0, fees=0.0, side=1, status=0, status_info=-1))
    exec_state, order_result = nb.execute_order_nb(
        ProcessOrderState(100.0, 10.0, 0.0, 100.0, 10.0, 1100.0, 0, 0), nb.order_nb(0, 10)
    )
    assert exec_state == ExecuteOrderState(cash=100.0, position=10.0, debt=0.0, free_cash=100.0)
    assert_same_tuple(
        order_result, OrderResult(size=np.nan, price=np.nan, fees=np.nan, side=-1, status=1, status_info=5)
    )
    exec_state, order_result = nb.execute_order_nb(
        ProcessOrderState(100.0, 100.0, 0.0, 100.0, 10.0, 1100.0, 0, 0),
        nb.order_nb(15, 10, max_size=10, allow_partial=False),
    )
    assert exec_state == ExecuteOrderState(cash=100.0, position=100.0, debt=0.0, free_cash=100.0)
    assert_same_tuple(
        order_result, OrderResult(size=np.nan, price=np.nan, fees=np.nan, side=-1, status=2, status_info=9)
    )
    exec_state, order_result = nb.execute_order_nb(
        ProcessOrderState(100.0, 100.0, 0.0, 100.0, 10.0, 1100.0, 0, 0), nb.order_nb(10, 10, reject_prob=1.0)
    )
    assert exec_state == ExecuteOrderState(cash=100.0, position=100.0, debt=0.0, free_cash=100.0)
    assert_same_tuple(
        order_result, OrderResult(size=np.nan, price=np.nan, fees=np.nan, side=-1, status=2, status_info=10)
    )
    exec_state, order_result = nb.execute_order_nb(
        ProcessOrderState(0.0, 100.0, 0.0, 0.0, 10.0, 1100.0, 0, 0), nb.order_nb(10, 10, direction=Direction.LongOnly)
    )
    assert exec_state == ExecuteOrderState(cash=0.0, position=100.0, debt=0.0, free_cash=0.0)
    assert_same_tuple(
        order_result, OrderResult(size=np.nan, price=np.nan, fees=np.nan, side=-1, status=2, status_info=7)
    )
    exec_state, order_result = nb.execute_order_nb(
        ProcessOrderState(0.0, 100.0, 0.0, 0.0, 10.0, 1100.0, 0, 0), nb.order_nb(10, 10, direction=Direction.Both)
    )
    assert exec_state == ExecuteOrderState(cash=0.0, position=100.0, debt=0.0, free_cash=0.0)
    assert_same_tuple(
        order_result, OrderResult(size=np.nan, price=np.nan, fees=np.nan, side=-1, status=2, status_info=7)
    )
    with pytest.raises(Exception):
        _ = nb.execute_order_nb(
            ProcessOrderState(np.inf, 100, 0.0, np.inf, np.nan, 1100.0, 0, 0),
            nb.order_nb(np.inf, 10, direction=Direction.LongOnly),
        )
    with pytest.raises(Exception):
        _ = nb.execute_order_nb(
            ProcessOrderState(np.inf, 100.0, 0.0, np.inf, 10.0, 1100.0, 0, 0),
            nb.order_nb(np.inf, 10, direction=Direction.Both),
        )
    exec_state, order_result = nb.execute_order_nb(
        ProcessOrderState(100.0, 0.0, 0.0, 100.0, 10.0, 1100.0, 0, 0),
        nb.order_nb(-10, 10, direction=Direction.ShortOnly),
    )
    assert exec_state == ExecuteOrderState(cash=100.0, position=0.0, debt=0.0, free_cash=100.0)
    assert_same_tuple(
        order_result, OrderResult(size=np.nan, price=np.nan, fees=np.nan, side=-1, status=2, status_info=8)
    )
    with pytest.raises(Exception):
        _ = nb.execute_order_nb(
            ProcessOrderState(np.inf, 100.0, 0.0, np.inf, 10.0, 1100.0, 0, 0),
            nb.order_nb(-np.inf, 10, direction=Direction.ShortOnly),
        )
    with pytest.raises(Exception):
        _ = nb.execute_order_nb(
            ProcessOrderState(np.inf, 100.0, 0.0, np.inf, 10.0, 1100.0, 0, 0),
            nb.order_nb(-np.inf, 10, direction=Direction.Both),
        )
    exec_state, order_result = nb.execute_order_nb(
        ProcessOrderState(100.0, 0.0, 0.0, 100.0, 10.0, 1100.0, 0, 0),
        nb.order_nb(-10, 10, direction=Direction.LongOnly),
    )
    assert exec_state == ExecuteOrderState(cash=100.0, position=0.0, debt=0.0, free_cash=100.0)
    assert_same_tuple(
        order_result, OrderResult(size=np.nan, price=np.nan, fees=np.nan, side=-1, status=2, status_info=8)
    )
    exec_state, order_result = nb.execute_order_nb(
        ProcessOrderState(100.0, 100.0, 0.0, 100.0, 10.0, 1100.0, 0, 0), nb.order_nb(10, 10, fixed_fees=100)
    )
    assert exec_state == ExecuteOrderState(cash=100.0, position=100.0, debt=0.0, free_cash=100.0)
    assert_same_tuple(
        order_result, OrderResult(size=np.nan, price=np.nan, fees=np.nan, side=-1, status=2, status_info=11)
    )
    exec_state, order_result = nb.execute_order_nb(
        ProcessOrderState(100.0, 100.0, 0.0, 100.0, 10.0, 1100.0, 0, 0), nb.order_nb(10, 10, min_size=100)
    )
    assert exec_state == ExecuteOrderState(cash=100.0, position=100.0, debt=0.0, free_cash=100.0)
    assert_same_tuple(
        order_result, OrderResult(size=np.nan, price=np.nan, fees=np.nan, side=-1, status=2, status_info=12)
    )
    exec_state, order_result = nb.execute_order_nb(
        ProcessOrderState(100.0, 100.0, 0.0, 100.0, 10.0, 1100.0, 0, 0), nb.order_nb(100, 10, allow_partial=False)
    )
    assert exec_state == ExecuteOrderState(cash=100.0, position=100.0, debt=0.0, free_cash=100.0)
    assert_same_tuple(
        order_result, OrderResult(size=np.nan, price=np.nan, fees=np.nan, side=-1, status=2, status_info=13)
    )
    exec_state, order_result = nb.execute_order_nb(
        ProcessOrderState(100.0, 100.0, 0.0, 100.0, 10.0, 1100.0, 0, 0), nb.order_nb(-10, 10, min_size=100)
    )
    assert exec_state == ExecuteOrderState(cash=100.0, position=100.0, debt=0.0, free_cash=100.0)
    assert_same_tuple(
        order_result, OrderResult(size=np.nan, price=np.nan, fees=np.nan, side=-1, status=2, status_info=12)
    )
    exec_state, order_result = nb.execute_order_nb(
        ProcessOrderState(100.0, 100.0, 0.0, 100.0, 10.0, 1100.0, 0, 0),
        nb.order_nb(-200, 10, direction=Direction.LongOnly, allow_partial=False),
    )
    assert exec_state == ExecuteOrderState(cash=100.0, position=100.0, debt=0.0, free_cash=100.0)
    assert_same_tuple(
        order_result, OrderResult(size=np.nan, price=np.nan, fees=np.nan, side=-1, status=2, status_info=13)
    )
    exec_state, order_result = nb.execute_order_nb(
        ProcessOrderState(100.0, 100.0, 0.0, 100.0, 10.0, 1100.0, 0, 0), nb.order_nb(-10, 10, fixed_fees=1000)
    )
    assert exec_state == ExecuteOrderState(cash=100.0, position=100.0, debt=0.0, free_cash=100.0)
    assert_same_tuple(
        order_result, OrderResult(size=np.nan, price=np.nan, fees=np.nan, side=-1, status=2, status_info=11)
    )
    # Cash doesn't cover a single unit of size_granularity: no zero-size fill (min_size defaults to 0)
    exec_state, order_result = nb.execute_order_nb(
        ProcessOrderState(9.0, 0.0, 0.0, 9.0, 30.0, 9.0, 0, 0),
        nb.order_nb(np.inf, 30, fixed_fees=1, size_granularity=1),
    )
    assert exec_state == ExecuteOrderState(cash=9.0, position=0.0, debt=0.0, free_cash=9.0)
    assert_same_tuple(
        order_result, OrderResult(size=np.nan, price=np.nan, fees=np.nan, side=-1, status=2, status_info=7)
    )
    exec_state, order_result = nb.execute_order_nb(
        ProcessOrderState(40.0, -1.0, 30.0, -20.0, 50.0, -10.0, 0, 0), nb.order_nb(1, 50, size_granularity=1)
    )
    assert exec_state == ExecuteOrderState(cash=40.0, position=-1.0, debt=30.0, free_cash=-20.0)
    assert_same_tuple(
        order_result, OrderResult(size=np.nan, price=np.nan, fees=np.nan, side=-1, status=2, status_info=7)
    )

    # Calculations
    exec_state, order_result = nb.execute_order_nb(
        ProcessOrderState(100.0, 0.0, 0.0, 100.0, 10.0, 100.0, 0, 0),
        nb.order_nb(10, 10, fees=0.1, fixed_fees=1, slippage=0.1),
    )
    assert exec_state == ExecuteOrderState(cash=0.0, position=8.18181818181818, debt=0.0, free_cash=0.0)
    assert_same_tuple(
        order_result,
        OrderResult(size=8.18181818181818, price=11.0, fees=10.000000000000014, side=0, status=0, status_info=-1),
    )
    exec_state, order_result = nb.execute_order_nb(
        ProcessOrderState(100.0, 0.0, 0.0, 100.0, 10.0, 100.0, 0, 0),
        nb.order_nb(100, 10, fees=0.1, fixed_fees=1, slippage=0.1),
    )
    assert exec_state == ExecuteOrderState(cash=0.0, position=8.18181818181818, debt=0.0, free_cash=0.0)
    assert_same_tuple(
        order_result,
        OrderResult(size=8.18181818181818, price=11.0, fees=10.000000000000014, side=0, status=0, status_info=-1),
    )
    exec_state, order_result = nb.execute_order_nb(
        ProcessOrderState(100.0, 0.0, 0.0, 100.0, 10.0, 100.0, 0, 0),
        nb.order_nb(-10, 10, fees=0.1, fixed_fees=1, slippage=0.1),
    )
    assert exec_state == ExecuteOrderState(cash=180.0, position=-10.0, debt=90.0, free_cash=0.0)
    assert_same_tuple(order_result, OrderResult(size=10.0, price=9.0, fees=10.0, side=1, status=0, status_info=-1))
    exec_state, order_result = nb.execute_order_nb(
        ProcessOrderState(100.0, 0.0, 0.0, 100.0, 10.0, 100.0, 0, 0),
        nb.order_nb(-100, 10, fees=0.1, fixed_fees=1, slippage=0.1),
    )
    assert exec_state == ExecuteOrderState(cash=909.0, position=-100.0, debt=900.0, free_cash=-891.0)
    assert_same_tuple(order_result, OrderResult(size=100.0, price=9.0, fees=91.0, side=1, status=0, status_info=-1))
    exec_state, order_result = nb.execute_order_nb(
        ProcessOrderState(100.0, 0.0, 0.0, 100.0, 10.0, 100.0, 0, 0),
        nb.order_nb(10, 10, fees=-0.1, fixed_fees=-1, slippage=0.1),
    )
    assert exec_state == ExecuteOrderState(cash=2.0, position=10.0, debt=0.0, free_cash=2.0)
    assert_same_tuple(order_result, OrderResult(size=10.0, price=11.0, fees=-12.0, side=0, status=0, status_info=-1))

    exec_state, order_result = nb.execute_order_nb(
        ProcessOrderState(100.0, 0.0, 0.0, 100.0, 10.0, 100.0, 0, 0),
        nb.order_nb(10, 10, size_type=SizeType.TargetAmount),
    )
    assert exec_state == ExecuteOrderState(cash=0.0, position=10.0, debt=0.0, free_cash=0.0)
    assert_same_tuple(order_result, OrderResult(size=10.0, price=10.0, fees=0.0, side=0, status=0, status_info=-1))
    exec_state, order_result = nb.execute_order_nb(
        ProcessOrderState(100.0, 0.0, 0.0, 100.0, 10.0, 100.0, 0, 0),
        nb.order_nb(-10, 10, size_type=SizeType.TargetAmount),
    )
    assert exec_state == ExecuteOrderState(cash=200.0, position=-10.0, debt=100.0, free_cash=0.0)
    assert_same_tuple(order_result, OrderResult(size=10.0, price=10.0, fees=0.0, side=1, status=0, status_info=-1))

    exec_state, order_result = nb.execute_order_nb(
        ProcessOrderState(100.0, 0.0, 0.0, 100.0, 10.0, 100.0, 0, 0), nb.order_nb(100, 10, size_type=SizeType.Value)
    )
    assert exec_state == ExecuteOrderState(cash=0.0, position=10.0, debt=0.0, free_cash=0.0)
    assert_same_tuple(order_result, OrderResult(size=10.0, price=10.0, fees=0.0, side=0, status=0, status_info=-1))
    exec_state, order_result = nb.execute_order_nb(
        ProcessOrderState(100.0, 0.0, 0.0, 100.0, 10.0, 100.0, 0, 0), nb.order_nb(-100, 10, size_type=SizeType.Value)
    )
    assert exec_state == ExecuteOrderState(cash=200.0, position=-10.0, debt=100.0, free_cash=0.0)
    assert_same_tuple(order_result, OrderResult(size=10.0, price=10.0, fees=0.0, side=1, status=0, status_info=-1))

    exec_state, order_result = nb.execute_order_nb(
        ProcessOrderState(100.0, 0.0, 0.0, 100.0, 10.0, 100.0, 0, 0),
        nb.order_nb(100, 10, size_type=SizeType.TargetValue),
    )
    assert exec_state == ExecuteOrderState(cash=0.0, position=10.0, debt=0.0, free_cash=0.0)
    assert_same_tuple(order_result, OrderResult(size=10.0, price=10.0, fees=0.0, side=0, status=0, status_info=-1))
    exec_state, order_result = nb.execute_order_nb(
        ProcessOrderState(100.0, 0.0, 0.0, 100.0, 10.0, 100.0, 0, 0),
        nb.order_nb(-100, 10, size_type=SizeType.TargetValue),
    )
    assert exec_state == ExecuteOrderState(cash=200.0, position=-10.0, debt=100.0, free_cash=0.0)
    assert_same_tuple(order_result, OrderResult(size=10.0, price=10.0, fees=0.0, side=1, status=0, status_info=-1))

    exec_state, order_result = nb.execute_order_nb(
        ProcessOrderState(100.0, 0.0, 0.0, 100.0, 10.0, 100.0, 0, 0),
        nb.order_nb(1, 10, size_type=SizeType.TargetPercent),
    )
    assert exec_state == ExecuteOrderState(cash=0.0, position=10.0, debt=0.0, free_cash=0.0)
    assert_same_tuple(order_result, OrderResult(size=10.0, price=10.0, fees=0.0, side=0, status=0, status_info=-1))
    exec_state, order_result = nb.execute_order_nb(
        ProcessOrderState(100.0, 0.0, 0.0, 100.0, 10.0, 100.0, 0, 0),
        nb.order_nb(-1, 10, size_type=SizeType.TargetPercent),
    )
    assert exec_state == ExecuteOrderState(cash=200.0, position=-10.0, debt=100.0, free_cash=0.0)
    assert_same_tuple(order_result, OrderResult(size=10.0, price=10.0, fees=0.0, side=1, status=0, status_info=-1))

    # Target percent with fees and slippage (#665): a net sell must land the
    # position exactly at the target percentage of the post-trade value, so
    # the short side is sized smaller than target * value / val_price.
    exec_state, order_result = nb.execute_order_nb(
        ProcessOrderState(100.0, 0.0, 0.0, 100.0, 10.0, 100.0, 0, 0),
        nb.order_nb(-1, 10, size_type=SizeType.TargetPercent, fees=0.002, slippage=0.05),
    )
    assert exec_state == ExecuteOrderState(
        cash=190.1321418385778, position=-9.50660709192889, debt=90.31276737332446, free_cash=9.506607091928885
    )
    assert_same_tuple(
        order_result, OrderResult(size=9.50660709192889, price=9.5, fees=0.18062553474664894, side=1, status=0, status_info=-1)
    )
    # Reversing a long position into a short one: the sell also pays the cost
    # of closing the long leg, so the new short is smaller still.
    exec_state, order_result = nb.execute_order_nb(
        ProcessOrderState(0.0, 9.5048, 0.0, 0.0, 10.0, 95.048, 0, 0),
        nb.order_nb(-1, 10, size_type=SizeType.TargetPercent, fees=0.002, slippage=0.05),
    )
    assert exec_state == ExecuteOrderState(
        cash=171.33759634946287, position=-8.566879817473144, debt=81.38535826599487, free_cash=8.566879817473136
    )
    assert_same_tuple(
        order_result, OrderResult(size=18.071679817473143, price=9.5, fees=0.3433619165319897, side=1, status=0, status_info=-1)
    )
    # Partially reducing a long position to 50% of value.
    exec_state, order_result = nb.execute_order_nb(
        ProcessOrderState(0.0, 9.5048, 0.0, 0.0, 10.0, 95.048, 0, 0),
        nb.order_nb(0.5, 10, size_type=SizeType.TargetPercent, fees=0.002, slippage=0.05),
    )
    assert exec_state == ExecuteOrderState(
        cash=46.25789682254504, position=4.625789682254505, debt=0.0, free_cash=46.25789682254504
    )
    assert_same_tuple(
        order_result, OrderResult(size=4.879010317745495, price=9.5, fees=0.09270119603716441, side=1, status=0, status_info=-1)
    )
    # Fixed fees only.
    exec_state, order_result = nb.execute_order_nb(
        ProcessOrderState(100.0, 0.0, 0.0, 100.0, 10.0, 100.0, 0, 0),
        nb.order_nb(-1, 10, size_type=SizeType.TargetPercent, fixed_fees=1.0),
    )
    assert exec_state == ExecuteOrderState(cash=198.0, position=-9.9, debt=99.0, free_cash=0.0)
    assert_same_tuple(order_result, OrderResult(size=9.9, price=10.0, fees=1.0, side=1, status=0, status_info=-1))

    exec_state, order_result = nb.execute_order_nb(
        ProcessOrderState(50.0, 5.0, 0.0, 50.0, 10.0, 100.0, 0, 0), nb.order_nb(1, 10, size_type=SizeType.Percent)
    )
    assert exec_state == ExecuteOrderState(cash=0.0, position=10.0, debt=0.0, free_cash=0.0)
    assert_same_tuple(order_result, OrderResult(size=5.0, price=10.0, fees=0.0, side=0, status=0, status_info=-1))
    exec_state, order_result = nb.execute_order_nb(
        ProcessOrderState(50.0, 5.0, 0.0, 50.0, 10.0, 100.0, 0, 0), nb.order_nb(0.5, 10, size_type=SizeType.Percent)
    )
    assert exec_state == ExecuteOrderState(cash=25.0, position=7.5, debt=0.0, free_cash=25.0)
    assert_same_tuple(order_result, OrderResult(size=2.5, price=10.0, fees=0.0, side=0, status=0, status_info=-1))
    exec_state, order_result = nb.execute_order_nb(
        ProcessOrderState(50.0, 5.0, 0.0, 50.0, 10.0, 100.0, 0, 0), nb.order_nb(-0.5, 10, size_type=SizeType.Percent)
    )
    assert exec_state == ExecuteOrderState(cash=125.0, position=-2.5, debt=25.0, free_cash=75.0)
    assert_same_tuple(order_result, OrderResult(size=7.5, price=10.0, fees=0.0, side=1, status=0, status_info=-1))
    exec_state, order_result = nb.execute_order_nb(
        ProcessOrderState(50.0, 5.0, 0.0, 50.0, 10.0, 100.0, 0, 0), nb.order_nb(-1, 10, size_type=SizeType.Percent)
    )
    assert exec_state == ExecuteOrderState(cash=200.0, position=-10.0, debt=100.0, free_cash=0.0)
    assert_same_tuple(order_result, OrderResult(size=15.0, price=10.0, fees=0.0, side=1, status=0, status_info=-1))
    exec_state, order_result = nb.execute_order_nb(
        ProcessOrderState(50.0, 0.0, 0.0, 50.0, 10.0, 100.0, 0, 0), nb.order_nb(1, 10, size_type=SizeType.Percent)
    )
    assert exec_state == ExecuteOrderState(cash=0.0, position=5.0, debt=0.0, free_cash=0.0)
    assert_same_tuple(order_result, OrderResult(size=5.0, price=10.0, fees=0.0, side=0, status=0, status_info=-1))
    exec_state, order_result = nb.execute_order_nb(
        ProcessOrderState(50.0, 0.0, 0.0, 50.0, 10.0, 100.0, 0, 0), nb.order_nb(0.5, 10, size_type=SizeType.Percent)
    )
    assert exec_state == ExecuteOrderState(cash=25.0, position=2.5, debt=0.0, free_cash=25.0)
    assert_same_tuple(order_result, OrderResult(size=2.5, price=10.0, fees=0.0, side=0, status=0, status_info=-1))
    exec_state, order_result = nb.execute_order_nb(
        ProcessOrderState(50.0, 0.0, 0.0, 50.0, 10.0, 100.0, 0, 0), nb.order_nb(-0.5, 10, size_type=SizeType.Percent)
    )
    assert exec_state == ExecuteOrderState(cash=75.0, position=-2.5, debt=25.0, free_cash=25.0)
    assert_same_tuple(order_result, OrderResult(size=2.5, price=10.0, fees=0.0, side=1, status=0, status_info=-1))
    exec_state, order_result = nb.execute_order_nb(
        ProcessOrderState(50.0, 0.0, 0.0, 50.0, 10.0, 100.0, 0, 0), nb.order_nb(-1, 10, size_type=SizeType.Percent)
    )
    assert exec_state == ExecuteOrderState(cash=100.0, position=-5.0, debt=50.0, free_cash=0.0)
    assert_same_tuple(order_result, OrderResult(size=5.0, price=10.0, fees=0.0, side=1, status=0, status_info=-1))
    exec_state, order_result = nb.execute_order_nb(
        ProcessOrderState(50.0, -5.0, 0.0, 50.0, 10.0, 100.0, 0, 0), nb.order_nb(1, 10, size_type=SizeType.Percent)
    )
    assert exec_state == ExecuteOrderState(cash=0.0, position=0.0, debt=0.0, free_cash=0.0)
    assert_same_tuple(order_result, OrderResult(size=5.0, price=10.0, fees=0.0, side=0, status=0, status_info=-1))
    exec_state, order_result = nb.execute_order_nb(
        ProcessOrderState(50.0, -5.0, 0.0, 50.0, 10.0, 100.0, 0, 0), nb.order_nb(0.5, 10, size_type=SizeType.Percent)
    )
    assert exec_state == ExecuteOrderState(cash=25.0, position=-2.5, debt=0.0, free_cash=25.0)
    assert_same_tuple(order_result, OrderResult(size=2.5, price=10.0, fees=0.0, side=0, status=0, status_info=-1))
    exec_state, order_result = nb.execute_order_nb(
        ProcessOrderState(50.0, -5.0, 0.0, 50.0, 10.0, 100.0, 0, 0), nb.order_nb(-0.5, 10, size_type=SizeType.Percent)
    )
    assert exec_state == ExecuteOrderState(cash=75.0, position=-7.5, debt=25.0, free_cash=25.0)
    assert_same_tuple(order_result, OrderResult(size=2.5, price=10.0, fees=0.0, side=1, status=0, status_info=-1))
    exec_state, order_result = nb.execute_order_nb(
        ProcessOrderState(50.0, -5.0, 0.0, 50.0, 10.0, 100.0, 0, 0), nb.order_nb(-1, 10, size_type=SizeType.Percent)
    )
    assert exec_state == ExecuteOrderState(cash=100.0, position=-10.0, debt=50.0, free_cash=0.0)
    assert_same_tuple(order_result, OrderResult(size=5.0, price=10.0, fees=0.0, side=1, status=0, status_info=-1))

    exec_state, order_result = nb.execute_order_nb(
        ProcessOrderState(100.0, 0.0, 0.0, 100.0, 10.0, 100.0, 0, 0), nb.order_nb(np.inf, 10)
    )
    assert exec_state == ExecuteOrderState(cash=0.0, position=10.0, debt=0.0, free_cash=0.0)
    assert_same_tuple(order_result, OrderResult(size=10.0, price=10.0, fees=0.0, side=0, status=0, status_info=-1))
    exec_state, order_result = nb.execute_order_nb(
        ProcessOrderState(100.0, -5.0, 0.0, 100.0, 10.0, 100.0, 0, 0), nb.order_nb(np.inf, 10)
    )
    assert exec_state == ExecuteOrderState(cash=0.0, position=5.0, debt=0.0, free_cash=0.0)
    assert_same_tuple(order_result, OrderResult(size=10.0, price=10.0, fees=0.0, side=0, status=0, status_info=-1))
    exec_state, order_result = nb.execute_order_nb(
        ProcessOrderState(100.0, 0.0, 0.0, 100.0, 10.0, 100.0, 0, 0), nb.order_nb(-np.inf, 10)
    )
    assert exec_state == ExecuteOrderState(cash=200.0, position=-10.0, debt=100.0, free_cash=0.0)
    assert_same_tuple(order_result, OrderResult(size=10.0, price=10.0, fees=0.0, side=1, status=0, status_info=-1))
    exec_state, order_result = nb.execute_order_nb(
        ProcessOrderState(150.0, -5.0, 0.0, 150.0, 10.0, 100.0, 0, 0), nb.order_nb(-np.inf, 10)
    )
    assert exec_state == ExecuteOrderState(cash=300.0, position=-20.0, debt=150.0, free_cash=0.0)
    assert_same_tuple(order_result, OrderResult(size=15.0, price=10.0, fees=0.0, side=1, status=0, status_info=-1))

    exec_state, order_result = nb.execute_order_nb(
        ProcessOrderState(100.0, 0.0, 0.0, 50.0, 10.0, 100.0, 0, 0), nb.order_nb(10, 10, lock_cash=True)
    )
    assert exec_state == ExecuteOrderState(cash=50.0, position=5.0, debt=0.0, free_cash=0.0)
    assert_same_tuple(order_result, OrderResult(size=5.0, price=10.0, fees=0.0, side=0, status=0, status_info=-1))
    exec_state, order_result = nb.execute_order_nb(
        ProcessOrderState(1000.0, -5.0, 50.0, 50.0, 10.0, 100.0, 0, 0), nb.order_nb(10, 17.5, lock_cash=True)
    )
    assert exec_state == ExecuteOrderState(cash=850.0, position=3.571428571428571, debt=0.0, free_cash=0.0)
    assert_same_tuple(
        order_result, OrderResult(size=8.571428571428571, price=17.5, fees=0.0, side=0, status=0, status_info=-1)
    )
    exec_state, order_result = nb.execute_order_nb(
        ProcessOrderState(100.0, -5.0, 50.0, 50.0, 10.0, 100.0, 0, 0), nb.order_nb(10, 100, lock_cash=True)
    )
    assert exec_state == ExecuteOrderState(cash=37.5, position=-4.375, debt=43.75, free_cash=0.0)
    assert_same_tuple(order_result, OrderResult(size=0.625, price=100.0, fees=0.0, side=0, status=0, status_info=-1))

    exec_state, order_result = nb.execute_order_nb(
        ProcessOrderState(0.0, 10.0, 0.0, -50.0, 10.0, 100.0, 0, 0), nb.order_nb(-20, 10, lock_cash=True)
    )
    assert exec_state == ExecuteOrderState(cash=150.0, position=-5.0, debt=50.0, free_cash=0.0)
    assert_same_tuple(order_result, OrderResult(size=15.0, price=10.0, fees=0.0, side=1, status=0, status_info=-1))
    exec_state, order_result = nb.execute_order_nb(
        ProcessOrderState(0.0, 1.0, 0.0, -50.0, 10.0, 100.0, 0, 0), nb.order_nb(-10, 10, lock_cash=True)
    )
    assert exec_state == ExecuteOrderState(cash=10.0, position=0.0, debt=0.0, free_cash=-40.0)
    assert_same_tuple(order_result, OrderResult(size=1.0, price=10.0, fees=0.0, side=1, status=0, status_info=-1))
    exec_state, order_result = nb.execute_order_nb(
        ProcessOrderState(0.0, 0.0, 0.0, -100.0, 10.0, 100.0, 0, 0), nb.order_nb(-10, 10, lock_cash=True)
    )
    assert exec_state == ExecuteOrderState(cash=0.0, position=0.0, debt=0.0, free_cash=-100.0)
    assert_same_tuple(
        order_result, OrderResult(size=np.nan, price=np.nan, fees=np.nan, side=-1, status=2, status_info=6)
    )
    exec_state, order_result = nb.execute_order_nb(
        ProcessOrderState(0.0, 0.0, 0.0, 100.0, 10.0, 100.0, 0, 0),
        nb.order_nb(-20, 10, fees=0.1, slippage=0.1, fixed_fees=1.0, lock_cash=True),
    )
    assert exec_state == ExecuteOrderState(cash=80.0, position=-10.0, debt=90.0, free_cash=0.0)
    assert_same_tuple(order_result, OrderResult(size=10.0, price=9.0, fees=10.0, side=1, status=0, status_info=-1))


def test_build_call_seq_nb():
    group_lens = np.array([1, 2, 3, 4])
    np.testing.assert_array_equal(
        nb.build_call_seq_nb((10, 10), group_lens, CallSeqType.Default),
        nb.build_call_seq((10, 10), group_lens, CallSeqType.Default),
    )
    np.testing.assert_array_equal(
        nb.build_call_seq_nb((10, 10), group_lens, CallSeqType.Reversed),
        nb.build_call_seq((10, 10), group_lens, CallSeqType.Reversed),
    )
    set_seed(seed)
    out1 = nb.build_call_seq_nb((10, 10), group_lens, CallSeqType.Random)
    set_seed(seed)
    out2 = nb.build_call_seq((10, 10), group_lens, CallSeqType.Random)
    np.testing.assert_array_equal(out1, out2)


@njit
def count_pre_segment_func_nb(c, pre_counts):
    pre_counts[c.i, c.group] += 1
    return ()


@njit
def count_post_segment_func_nb(c, post_counts):
    post_counts[c.i, c.group] += 1


@njit
def count_order_func_nb(c, order_counts):
    order_counts[c.i, c.group] += 1
    return nb.order_nb(1.0, 1.0)


@njit
def count_flex_order_func_nb(c, order_counts):
    if c.call_idx < c.group_len:
        order_counts[c.i, c.group] += 1
        return c.from_col + c.call_idx, nb.order_nb(1.0, 1.0)
    return -1, nb.order_nothing_nb()


@njit
def toggle_even_row_pre_segment_func_nb(c):
    if c.i % 2 == 0:
        c.segment_mask[c.i, c.group] = True
    return ()


@pytest.mark.parametrize(
    "kernel_name",
    ["simulate_nb", "simulate_row_wise_nb", "flex_simulate_nb", "flex_simulate_row_wise_nb"],
)
@pytest.mark.parametrize(
    "segment_mask,flex_2d,call_pre_segment,call_post_segment,expected_mask",
    [
        (
            None,  # exercise default np.asarray(True)
            True,
            False,
            False,
            np.ones((5, 2), dtype=np.bool_),
        ),
        (
            np.asarray(False),
            True,
            False,
            False,
            np.zeros((5, 2), dtype=np.bool_),
        ),
        (
            np.asarray(False),
            True,
            True,
            True,
            np.zeros((5, 2), dtype=np.bool_),
        ),
        (
            np.array([True, False]),
            True,
            False,
            False,
            np.broadcast_to(np.array([True, False]), (5, 2)),
        ),
        (
            np.array([True]),
            True,
            False,
            False,
            np.ones((5, 2), dtype=np.bool_),
        ),
        (
            np.array([True, False, True, False, True]),
            False,
            False,
            False,
            np.broadcast_to(np.array([True, False, True, False, True])[:, None], (5, 2)),
        ),
        (
            np.array([[True], [False], [True], [False], [True]]),
            True,
            False,
            False,
            np.broadcast_to(np.array([[True], [False], [True], [False], [True]]), (5, 2)),
        ),
        (
            np.array([[False, True]]),
            True,
            False,
            False,
            np.broadcast_to(np.array([[False, True]]), (5, 2)),
        ),
        (
            np.array(
                [
                    [False, False],
                    [False, True],
                    [True, False],
                    [True, True],
                    [False, False],
                ]
            ),
            True,
            False,
            False,
            np.array(
                [
                    [False, False],
                    [False, True],
                    [True, False],
                    [True, True],
                    [False, False],
                ]
            ),
        ),
    ],
)
def test_simulate_kernels_flex_segment_mask(
    kernel_name, segment_mask, flex_2d, call_pre_segment, call_post_segment, expected_mask
):
    target_shape = (5, 3)
    group_lens = np.array([2, 1])
    init_cash = np.array([100.0, 100.0])
    close = np.ones(target_shape)
    pre_counts = np.zeros((5, 2), dtype=np.int64)
    order_counts = np.zeros((5, 2), dtype=np.int64)
    post_counts = np.zeros((5, 2), dtype=np.int64)

    kwargs = dict(
        target_shape=target_shape,
        group_lens=group_lens,
        init_cash=init_cash,
        cash_sharing=True,
        call_pre_segment=call_pre_segment,
        call_post_segment=call_post_segment,
        pre_segment_func_nb=count_pre_segment_func_nb,
        pre_segment_args=(pre_counts,),
        post_segment_func_nb=count_post_segment_func_nb,
        post_segment_args=(post_counts,),
        close=close,
        flex_2d=flex_2d,
    )
    if segment_mask is not None:
        kwargs["segment_mask"] = segment_mask
    if kernel_name.startswith("flex_"):
        kwargs["flex_order_func_nb"] = count_flex_order_func_nb
        kwargs["flex_order_args"] = (order_counts,)
    else:
        kwargs["call_seq"] = nb.build_call_seq(target_shape, group_lens)
        kwargs["order_func_nb"] = count_order_func_nb
        kwargs["order_args"] = (order_counts,)

    order_records, _ = getattr(nb, kernel_name)(**kwargs)

    expected_pre = np.ones((5, 2), dtype=np.int64) if call_pre_segment else expected_mask.astype(np.int64)
    expected_post = np.ones((5, 2), dtype=np.int64) if call_post_segment else expected_mask.astype(np.int64)
    expected_orders = expected_mask.astype(np.int64) * group_lens[None, :]
    np.testing.assert_array_equal(pre_counts, expected_pre)
    np.testing.assert_array_equal(post_counts, expected_post)
    np.testing.assert_array_equal(order_counts, expected_orders)
    assert len(order_records) == int(expected_orders.sum())


@pytest.mark.parametrize(
    "kernel_name",
    ["simulate_nb", "simulate_row_wise_nb", "flex_simulate_nb", "flex_simulate_row_wise_nb"],
)
def test_simulate_kernels_inplace_segment_mask(kernel_name):
    target_shape = (5, 3)
    group_lens = np.array([2, 1])
    init_cash = np.array([100.0, 100.0])
    close = np.ones(target_shape)
    segment_mask = np.zeros((5, 2), dtype=np.bool_)
    order_counts = np.zeros((5, 2), dtype=np.int64)
    post_counts = np.zeros((5, 2), dtype=np.int64)

    kwargs = dict(
        target_shape=target_shape,
        group_lens=group_lens,
        init_cash=init_cash,
        cash_sharing=True,
        segment_mask=segment_mask,
        call_pre_segment=True,
        call_post_segment=False,
        pre_segment_func_nb=toggle_even_row_pre_segment_func_nb,
        post_segment_func_nb=count_post_segment_func_nb,
        post_segment_args=(post_counts,),
        close=close,
    )
    if kernel_name.startswith("flex_"):
        kwargs["flex_order_func_nb"] = count_flex_order_func_nb
        kwargs["flex_order_args"] = (order_counts,)
    else:
        kwargs["call_seq"] = nb.build_call_seq(target_shape, group_lens)
        kwargs["order_func_nb"] = count_order_func_nb
        kwargs["order_args"] = (order_counts,)

    order_records, _ = getattr(nb, kernel_name)(**kwargs)

    expected_mask = np.array(
        [
            [True, True],
            [False, False],
            [True, True],
            [False, False],
            [True, True],
        ]
    )
    expected_orders = expected_mask.astype(np.int64) * group_lens[None, :]
    np.testing.assert_array_equal(post_counts, expected_mask.astype(np.int64))
    np.testing.assert_array_equal(order_counts, expected_orders)
    assert len(order_records) == int(expected_orders.sum())


# ############# from_orders ############# #

order_size = pd.Series([np.inf, -np.inf, np.nan, np.inf, -np.inf], index=price.index)
order_size_wide = order_size.vbt.tile(3, keys=["a", "b", "c"])
order_size_one = pd.Series([1, -1, np.nan, 1, -1], index=price.index)


def from_orders_both(close=price, size=order_size, **kwargs):
    return vbt.Portfolio.from_orders(close, size, direction="both", **kwargs)


def from_orders_longonly(close=price, size=order_size, **kwargs):
    return vbt.Portfolio.from_orders(close, size, direction="longonly", **kwargs)


def from_orders_shortonly(close=price, size=order_size, **kwargs):
    return vbt.Portfolio.from_orders(close, size, direction="shortonly", **kwargs)


class TestFromOrders:
    @pytest.mark.parametrize("kind", ["string", "datetime", "timedelta"])
    @pytest.mark.parametrize("wrapped_first", [False, True])
    @pytest.mark.parametrize("representation", ["categorical", "one_level"])
    @pytest.mark.parametrize("cash_sharing", [False, True])
    def test_equal_length_representation_column_alignment(self, kind, wrapped_first, representation, cash_sharing):
        keys, wrapped = make_index_representations(kind, representation, name="asset")
        size_columns, price_columns = (wrapped, keys) if wrapped_first else (keys, wrapped)
        size = pd.DataFrame([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], columns=size_columns)
        close = pd.DataFrame(
            [[10.0, 100.0, 1000.0], [20.0, 120.0, 1100.0], [30.0, 140.0, 1200.0]], columns=price_columns
        ).iloc[:, [2, 0, 1]]
        # Native metadata is selected only after an independent explicit reorder; accounting is hand-derived.
        expected_columns = reshape_fns.broadcast_index(
            [size, close.iloc[:, [1, 2, 0]]], close.shape, index_from="stack", axis=1
        )
        pf = vbt.Portfolio.from_orders(
            close, size=size, init_cash=1000.0, cash_sharing=cash_sharing, freq="1D", engine="numba"
        )
        pd.testing.assert_index_equal(pf.wrapper.columns, expected_columns)
        # One unit of the first timestamp/tenor buys at 10, leaving cash 990 and assets 10/20/30.
        record_arrays_close(pf.order_records, np.array([(0, 0, 0, 1.0, 10.0, 0.0, 0)], dtype=order_dt))
        pd.testing.assert_frame_equal(
            pf.asset_value(group_by=False),
            pd.DataFrame([[10.0, 0.0, 0.0], [20.0, 0.0, 0.0], [30.0, 0.0, 0.0]], columns=expected_columns),
        )
        if cash_sharing:
            pd.testing.assert_series_equal(pf.value(), pd.Series([1000.0, 1010.0, 1020.0], name="group"))
        else:
            pd.testing.assert_frame_equal(
                pf.value(),
                pd.DataFrame(
                    [[1000.0, 1000.0, 1000.0], [1010.0, 1000.0, 1000.0], [1020.0, 1000.0, 1000.0]],
                    columns=expected_columns,
                ),
            )

    @pytest.mark.parametrize("cash_sharing", [False, True])
    def test_equal_length_column_alignment(self, cash_sharing):
        close = pd.DataFrame([[10.0, 100.0], [20.0, 120.0], [30.0, 140.0]], columns=pd.Index(["A", "B"], name="asset"))
        size = pd.DataFrame([[0.0, 1.0], [0.0, 0.0], [0.0, 0.0]], columns=pd.Index(["B", "A"], name="asset"))
        pf = vbt.Portfolio.from_orders(
            close, size=size, init_cash=1000.0, cash_sharing=cash_sharing, freq="1D", engine="numba"
        )

        # Size is the first labeled input: preserve its column order, but buy A at A's price.
        pd.testing.assert_index_equal(pf.wrapper.columns, size.columns)
        record_arrays_close(pf.order_records, np.array([(0, 1, 0, 1.0, 10.0, 0.0, 0)], dtype=order_dt))
        pd.testing.assert_frame_equal(
            pf.asset_value(group_by=False),
            pd.DataFrame([[0.0, 10.0], [0.0, 20.0], [0.0, 30.0]], columns=size.columns),
        )
        # One unit of A earns 20; B never trades, with individual or shared cash.
        if cash_sharing:
            expected = pd.Series([1000.0, 1010.0, 1020.0], name="group")
            pd.testing.assert_series_equal(pf.value(), expected)
        else:
            expected = pd.DataFrame([[1000.0, 1000.0], [1000.0, 1010.0], [1000.0, 1020.0]], columns=size.columns)
            pd.testing.assert_frame_equal(pf.value(), expected)

    def test_one_column(self):
        record_arrays_close(
            from_orders_both().order_records,
            np.array(
                [(0, 0, 0, 100.0, 1.0, 0.0, 0), (1, 0, 1, 200.0, 2.0, 0.0, 1), (2, 0, 3, 100.0, 4.0, 0.0, 0)],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_orders_longonly().order_records,
            np.array(
                [
                    (0, 0, 0, 100.0, 1.0, 0.0, 0),
                    (1, 0, 1, 100.0, 2.0, 0.0, 1),
                    (2, 0, 3, 50.0, 4.0, 0.0, 0),
                    (3, 0, 4, 50.0, 5.0, 0.0, 1),
                ],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_orders_shortonly().order_records,
            np.array([(0, 0, 0, 100.0, 1.0, 0.0, 1), (1, 0, 1, 100.0, 2.0, 0.0, 0)], dtype=order_dt),
        )
        pf = from_orders_both()
        pd.testing.assert_index_equal(
            pf.wrapper.index, pd.DatetimeIndex(["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04", "2020-01-05"])
        )
        pd.testing.assert_index_equal(pf.wrapper.columns, pd.Index([0], dtype="int64"))
        assert pf.wrapper.ndim == 1
        assert pf.wrapper.freq == day_dt
        assert pf.wrapper.grouper.group_by is None

    def test_multiple_columns(self):
        record_arrays_close(
            from_orders_both(close=price_wide).order_records,
            np.array(
                [
                    (0, 0, 0, 100.0, 1.0, 0.0, 0),
                    (1, 0, 1, 200.0, 2.0, 0.0, 1),
                    (2, 0, 3, 100.0, 4.0, 0.0, 0),
                    (3, 1, 0, 100.0, 1.0, 0.0, 0),
                    (4, 1, 1, 200.0, 2.0, 0.0, 1),
                    (5, 1, 3, 100.0, 4.0, 0.0, 0),
                    (6, 2, 0, 100.0, 1.0, 0.0, 0),
                    (7, 2, 1, 200.0, 2.0, 0.0, 1),
                    (8, 2, 3, 100.0, 4.0, 0.0, 0),
                ],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_orders_longonly(close=price_wide).order_records,
            np.array(
                [
                    (0, 0, 0, 100.0, 1.0, 0.0, 0),
                    (1, 0, 1, 100.0, 2.0, 0.0, 1),
                    (2, 0, 3, 50.0, 4.0, 0.0, 0),
                    (3, 0, 4, 50.0, 5.0, 0.0, 1),
                    (4, 1, 0, 100.0, 1.0, 0.0, 0),
                    (5, 1, 1, 100.0, 2.0, 0.0, 1),
                    (6, 1, 3, 50.0, 4.0, 0.0, 0),
                    (7, 1, 4, 50.0, 5.0, 0.0, 1),
                    (8, 2, 0, 100.0, 1.0, 0.0, 0),
                    (9, 2, 1, 100.0, 2.0, 0.0, 1),
                    (10, 2, 3, 50.0, 4.0, 0.0, 0),
                    (11, 2, 4, 50.0, 5.0, 0.0, 1),
                ],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_orders_shortonly(close=price_wide).order_records,
            np.array(
                [
                    (0, 0, 0, 100.0, 1.0, 0.0, 1),
                    (1, 0, 1, 100.0, 2.0, 0.0, 0),
                    (2, 1, 0, 100.0, 1.0, 0.0, 1),
                    (3, 1, 1, 100.0, 2.0, 0.0, 0),
                    (4, 2, 0, 100.0, 1.0, 0.0, 1),
                    (5, 2, 1, 100.0, 2.0, 0.0, 0),
                ],
                dtype=order_dt,
            ),
        )
        pf = from_orders_both(close=price_wide)
        pd.testing.assert_index_equal(
            pf.wrapper.index, pd.DatetimeIndex(["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04", "2020-01-05"])
        )
        pd.testing.assert_index_equal(pf.wrapper.columns, pd.Index(["a", "b", "c"], dtype="object"))
        assert pf.wrapper.ndim == 2
        assert pf.wrapper.freq == day_dt
        assert pf.wrapper.grouper.group_by is None

    def test_size_inf(self):
        record_arrays_close(
            from_orders_both(size=[[np.inf, -np.inf]]).order_records,
            np.array([(0, 0, 0, 100.0, 1.0, 0.0, 0), (1, 1, 0, 100.0, 1.0, 0.0, 1)], dtype=order_dt),
        )
        record_arrays_close(
            from_orders_longonly(size=[[np.inf, -np.inf]]).order_records,
            np.array([(0, 0, 0, 100.0, 1.0, 0.0, 0)], dtype=order_dt),
        )
        record_arrays_close(
            from_orders_shortonly(size=[[np.inf, -np.inf]]).order_records,
            np.array([(0, 0, 0, 100.0, 1.0, 0.0, 1)], dtype=order_dt),
        )

    def test_size_granularity(self):
        record_arrays_close(
            from_orders_both(fees=0.1, fixed_fees=0.1, size_granularity=1).order_records,
            np.array(
                [(0, 0, 0, 90.0, 1.0, 9.1, 0), (1, 0, 1, 164.0, 2.0, 32.9, 1), (2, 0, 3, 67.0, 4.0, 26.9, 0)],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_orders_longonly(fees=0.1, fixed_fees=0.1, size_granularity=1).order_records,
            np.array(
                [
                    (0, 0, 0, 90.0, 1.0, 9.1, 0),
                    (1, 0, 1, 90.0, 2.0, 18.1, 1),
                    (2, 0, 3, 36.0, 4.0, 14.5, 0),
                    (3, 0, 4, 36.0, 5.0, 18.1, 1),
                ],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_orders_shortonly(fees=0.1, fixed_fees=0.1, size_granularity=1).order_records,
            np.array([(0, 0, 0, 90.0, 1.0, 9.1, 1), (1, 0, 1, 82.0, 2.0, 16.5, 0)], dtype=order_dt),
        )

    def test_size_granularity_fractional(self):
        close = pd.Series([10.0, 10.0])
        record_arrays_close(
            vbt.Portfolio.from_orders(close, pd.Series([1.0, -1.0]), size_granularity=0.1).order_records,
            np.array([(0, 0, 0, 1.0, 10.0, 0.0, 0), (1, 0, 1, 1.0, 10.0, 0.0, 1)], dtype=order_dt),
        )
        record_arrays_close(
            vbt.Portfolio.from_orders(close, pd.Series([0.9, -0.9]), size_granularity=0.1).order_records,
            np.array([(0, 0, 0, 0.9, 10.0, 0.0, 0), (1, 0, 1, 0.9, 10.0, 0.0, 1)], dtype=order_dt),
        )
        record_arrays_close(
            vbt.Portfolio.from_orders(close, pd.Series([np.inf, np.nan]), size_granularity=0.1).order_records,
            np.array([(0, 0, 0, 10.0, 10.0, 0.0, 0)], dtype=order_dt),
        )
        record_arrays_close(
            vbt.Portfolio.from_orders(
                close, pd.Series([1.0, np.nan]), size_granularity=0.001, allow_partial=False
            ).order_records,
            np.array([(0, 0, 0, 1.0, 10.0, 0.0, 0)], dtype=order_dt),
        )

    def test_size_granularity_lot_boundary(self):
        close = pd.Series([10.0, 10.0])
        for size, size_granularity in ((4.3, 0.1), (8.1, 0.1), (0.29, 0.01), (0.58, 0.01)):
            record_arrays_close(
                vbt.Portfolio.from_orders(
                    close, pd.Series([size, np.nan]), size_granularity=size_granularity
                ).order_records,
                np.array([(0, 0, 0, size, 10.0, 0.0, 0)], dtype=order_dt),
            )
        pf = vbt.Portfolio.from_orders(close, pd.Series([4.3, -4.3]), size_granularity=pd.Series([np.nan, 0.1]))
        record_arrays_close(
            pf.order_records,
            np.array([(0, 0, 0, 4.3, 10.0, 0.0, 0), (1, 0, 1, 4.3, 10.0, 0.0, 1)], dtype=order_dt),
        )
        assert pf.assets().iloc[-1] == 0
        pf = vbt.Portfolio.from_orders(
            close, pd.Series([4.3, -np.inf]), size_granularity=pd.Series([np.nan, 0.1]), direction="longonly"
        )
        record_arrays_close(
            pf.order_records,
            np.array([(0, 0, 0, 4.3, 10.0, 0.0, 0), (1, 0, 1, 4.3, 10.0, 0.0, 1)], dtype=order_dt),
        )
        assert pf.assets().iloc[-1] == 0
        record_arrays_close(
            vbt.Portfolio.from_orders(
                close, pd.Series([4.3, -4.3]), size_granularity=0.1, allow_partial=False
            ).order_records,
            np.array([(0, 0, 0, 4.3, 10.0, 0.0, 0), (1, 0, 1, 4.3, 10.0, 0.0, 1)], dtype=order_dt),
        )
        record_arrays_close(
            vbt.Portfolio.from_orders(
                close, pd.Series([np.inf, np.nan]), size_granularity=0.1, init_cash=43.0
            ).order_records,
            np.array([(0, 0, 0, 4.3, 10.0, 0.0, 0)], dtype=order_dt),
        )
        record_arrays_close(
            vbt.Portfolio.from_orders(close, pd.Series([4.35, np.nan]), size_granularity=0.1).order_records,
            np.array([(0, 0, 0, 4.3, 10.0, 0.0, 0)], dtype=order_dt),
        )

    @pytest.mark.parametrize("size,size_granularity,expected", SIZE_GRANULARITY_CASES)
    def test_size_granularity_rounding_bound(self, size, size_granularity, expected, test_engine):
        pf = vbt.Portfolio.from_orders(
            pd.Series([10.0, 10.0]),
            pd.Series([size, np.nan]),
            size_granularity=size_granularity,
            init_cash=1e6,
            engine=test_engine,
        )
        assert pf.order_records["size"].tolist() == ([] if np.isnan(expected) else [expected])

    @pytest.mark.parametrize("size_granularity", [0.1, 0.01, 0.001])
    def test_size_granularity_accumulated_close(self, size_granularity, test_engine):
        # A position summed from a few fills of one lot closes flat
        pf = vbt.Portfolio.from_orders(
            pd.Series(np.full(11, 10.0)),
            pd.Series([size_granularity] * 10 + [-np.inf]),
            size_granularity=size_granularity,
            direction="longonly",
            engine=test_engine,
        )
        assert pf.assets().iloc[-1] == 0

    def test_size_granularity_insufficient_cash(self, test_engine):
        # 3 shares for 91 leave 9 cash, which buys no whole share: no zero-size orders, no fixed fees
        pf = vbt.Portfolio.from_orders(
            pd.Series([30.0, 30.0, 30.0]),
            np.inf,
            init_cash=100.0,
            fixed_fees=1.0,
            size_granularity=1.0,
            min_size=0.0,
            engine=test_engine,
        )
        record_arrays_close(pf.order_records, np.array([(0, 0, 0, 3.0, 30.0, 1.0, 0)], dtype=order_dt))
        np.testing.assert_array_equal(pf.cash().values, np.array([9.0, 9.0, 9.0]))

    def test_price(self):
        record_arrays_close(
            from_orders_both(price=price * 1.01).order_records,
            np.array(
                [
                    (0, 0, 0, 99.00990099009901, 1.01, 0.0, 0),
                    (1, 0, 1, 198.01980198019803, 2.02, 0.0, 1),
                    (2, 0, 3, 99.00990099009901, 4.04, 0.0, 0),
                ],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_orders_longonly(price=price * 1.01).order_records,
            np.array(
                [
                    (0, 0, 0, 99.00990099009901, 1.01, 0.0, 0),
                    (1, 0, 1, 99.00990099009901, 2.02, 0.0, 1),
                    (2, 0, 3, 49.504950495049506, 4.04, 0.0, 0),
                    (3, 0, 4, 49.504950495049506, 5.05, 0.0, 1),
                ],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_orders_shortonly(price=price * 1.01).order_records,
            np.array(
                [(0, 0, 0, 99.00990099009901, 1.01, 0.0, 1), (1, 0, 1, 99.00990099009901, 2.02, 0.0, 0)], dtype=order_dt
            ),
        )
        record_arrays_close(
            from_orders_both(price=np.inf).order_records,
            np.array(
                [(0, 0, 0, 100.0, 1.0, 0.0, 0), (1, 0, 1, 200.0, 2.0, 0.0, 1), (2, 0, 3, 100.0, 4.0, 0.0, 0)],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_orders_longonly(price=np.inf).order_records,
            np.array(
                [
                    (0, 0, 0, 100.0, 1.0, 0.0, 0),
                    (1, 0, 1, 100.0, 2.0, 0.0, 1),
                    (2, 0, 3, 50.0, 4.0, 0.0, 0),
                    (3, 0, 4, 50.0, 5.0, 0.0, 1),
                ],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_orders_shortonly(price=np.inf).order_records,
            np.array([(0, 0, 0, 100.0, 1.0, 0.0, 1), (1, 0, 1, 100.0, 2.0, 0.0, 0)], dtype=order_dt),
        )
        record_arrays_close(
            from_orders_both(price=-np.inf).order_records,
            np.array([(0, 0, 1, 100.0, 1.0, 0.0, 1), (1, 0, 3, 66.66666666666667, 3.0, 0.0, 0)], dtype=order_dt),
        )
        record_arrays_close(
            from_orders_longonly(price=-np.inf).order_records,
            np.array(
                [(0, 0, 3, 33.333333333333336, 3.0, 0.0, 0), (1, 0, 4, 33.333333333333336, 4.0, 0.0, 1)], dtype=order_dt
            ),
        )
        record_arrays_close(
            from_orders_shortonly(price=-np.inf).order_records,
            np.array(
                [(0, 0, 3, 33.333333333333336, 3.0, 0.0, 1), (1, 0, 4, 33.333333333333336, 4.0, 0.0, 0)], dtype=order_dt
            ),
        )

    def test_val_price(self):
        price_nan = pd.Series([1, 2, np.nan, 4, 5], index=price.index)
        record_arrays_close(
            from_orders_both(close=price_nan, size=order_size_one, val_price=np.inf, size_type="value").order_records,
            from_orders_both(close=price_nan, size=order_size_one, val_price=price, size_type="value").order_records,
        )
        record_arrays_close(
            from_orders_longonly(
                close=price_nan, size=order_size_one, val_price=np.inf, size_type="value"
            ).order_records,
            from_orders_longonly(
                close=price_nan, size=order_size_one, val_price=price, size_type="value"
            ).order_records,
        )
        record_arrays_close(
            from_orders_shortonly(
                close=price_nan, size=order_size_one, val_price=np.inf, size_type="value"
            ).order_records,
            from_orders_shortonly(
                close=price_nan, size=order_size_one, val_price=price, size_type="value"
            ).order_records,
        )
        shift_price = price_nan.ffill().shift(1)
        record_arrays_close(
            from_orders_both(close=price_nan, size=order_size_one, val_price=-np.inf, size_type="value").order_records,
            from_orders_both(
                close=price_nan, size=order_size_one, val_price=shift_price, size_type="value"
            ).order_records,
        )
        record_arrays_close(
            from_orders_longonly(
                close=price_nan, size=order_size_one, val_price=-np.inf, size_type="value"
            ).order_records,
            from_orders_longonly(
                close=price_nan, size=order_size_one, val_price=shift_price, size_type="value"
            ).order_records,
        )
        record_arrays_close(
            from_orders_shortonly(
                close=price_nan, size=order_size_one, val_price=-np.inf, size_type="value"
            ).order_records,
            from_orders_shortonly(
                close=price_nan, size=order_size_one, val_price=shift_price, size_type="value"
            ).order_records,
        )
        record_arrays_close(
            from_orders_both(
                close=price_nan, size=order_size_one, val_price=np.inf, size_type="value", ffill_val_price=False
            ).order_records,
            from_orders_both(
                close=price_nan, size=order_size_one, val_price=price_nan, size_type="value", ffill_val_price=False
            ).order_records,
        )
        record_arrays_close(
            from_orders_longonly(
                close=price_nan, size=order_size_one, val_price=np.inf, size_type="value", ffill_val_price=False
            ).order_records,
            from_orders_longonly(
                close=price_nan, size=order_size_one, val_price=price_nan, size_type="value", ffill_val_price=False
            ).order_records,
        )
        record_arrays_close(
            from_orders_shortonly(
                close=price_nan, size=order_size_one, val_price=np.inf, size_type="value", ffill_val_price=False
            ).order_records,
            from_orders_shortonly(
                close=price_nan, size=order_size_one, val_price=price_nan, size_type="value", ffill_val_price=False
            ).order_records,
        )
        shift_price_nan = price_nan.shift(1)
        record_arrays_close(
            from_orders_both(
                close=price_nan, size=order_size_one, val_price=-np.inf, size_type="value", ffill_val_price=False
            ).order_records,
            from_orders_both(
                close=price_nan,
                size=order_size_one,
                val_price=shift_price_nan,
                size_type="value",
                ffill_val_price=False,
            ).order_records,
        )
        record_arrays_close(
            from_orders_longonly(
                close=price_nan, size=order_size_one, val_price=-np.inf, size_type="value", ffill_val_price=False
            ).order_records,
            from_orders_longonly(
                close=price_nan,
                size=order_size_one,
                val_price=shift_price_nan,
                size_type="value",
                ffill_val_price=False,
            ).order_records,
        )
        record_arrays_close(
            from_orders_shortonly(
                close=price_nan, size=order_size_one, val_price=-np.inf, size_type="value", ffill_val_price=False
            ).order_records,
            from_orders_shortonly(
                close=price_nan,
                size=order_size_one,
                val_price=shift_price_nan,
                size_type="value",
                ffill_val_price=False,
            ).order_records,
        )

    def test_fees(self):
        record_arrays_close(
            from_orders_both(size=order_size_one, fees=[[-0.1, 0.0, 0.1, 1.0]]).order_records,
            np.array(
                [
                    (0, 0, 0, 1.0, 1.0, -0.1, 0),
                    (1, 0, 1, 1.0, 2.0, -0.2, 1),
                    (2, 0, 3, 1.0, 4.0, -0.4, 0),
                    (3, 0, 4, 1.0, 5.0, -0.5, 1),
                    (4, 1, 0, 1.0, 1.0, 0.0, 0),
                    (5, 1, 1, 1.0, 2.0, 0.0, 1),
                    (6, 1, 3, 1.0, 4.0, 0.0, 0),
                    (7, 1, 4, 1.0, 5.0, 0.0, 1),
                    (8, 2, 0, 1.0, 1.0, 0.1, 0),
                    (9, 2, 1, 1.0, 2.0, 0.2, 1),
                    (10, 2, 3, 1.0, 4.0, 0.4, 0),
                    (11, 2, 4, 1.0, 5.0, 0.5, 1),
                    (12, 3, 0, 1.0, 1.0, 1.0, 0),
                    (13, 3, 1, 1.0, 2.0, 2.0, 1),
                    (14, 3, 3, 1.0, 4.0, 4.0, 0),
                    (15, 3, 4, 1.0, 5.0, 5.0, 1),
                ],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_orders_longonly(size=order_size_one, fees=[[-0.1, 0.0, 0.1, 1.0]]).order_records,
            np.array(
                [
                    (0, 0, 0, 1.0, 1.0, -0.1, 0),
                    (1, 0, 1, 1.0, 2.0, -0.2, 1),
                    (2, 0, 3, 1.0, 4.0, -0.4, 0),
                    (3, 0, 4, 1.0, 5.0, -0.5, 1),
                    (4, 1, 0, 1.0, 1.0, 0.0, 0),
                    (5, 1, 1, 1.0, 2.0, 0.0, 1),
                    (6, 1, 3, 1.0, 4.0, 0.0, 0),
                    (7, 1, 4, 1.0, 5.0, 0.0, 1),
                    (8, 2, 0, 1.0, 1.0, 0.1, 0),
                    (9, 2, 1, 1.0, 2.0, 0.2, 1),
                    (10, 2, 3, 1.0, 4.0, 0.4, 0),
                    (11, 2, 4, 1.0, 5.0, 0.5, 1),
                    (12, 3, 0, 1.0, 1.0, 1.0, 0),
                    (13, 3, 1, 1.0, 2.0, 2.0, 1),
                    (14, 3, 3, 1.0, 4.0, 4.0, 0),
                    (15, 3, 4, 1.0, 5.0, 5.0, 1),
                ],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_orders_shortonly(size=order_size_one, fees=[[-0.1, 0.0, 0.1, 1.0]]).order_records,
            np.array(
                [
                    (0, 0, 0, 1.0, 1.0, -0.1, 1),
                    (1, 0, 1, 1.0, 2.0, -0.2, 0),
                    (2, 0, 3, 1.0, 4.0, -0.4, 1),
                    (3, 0, 4, 1.0, 5.0, -0.5, 0),
                    (4, 1, 0, 1.0, 1.0, 0.0, 1),
                    (5, 1, 1, 1.0, 2.0, 0.0, 0),
                    (6, 1, 3, 1.0, 4.0, 0.0, 1),
                    (7, 1, 4, 1.0, 5.0, 0.0, 0),
                    (8, 2, 0, 1.0, 1.0, 0.1, 1),
                    (9, 2, 1, 1.0, 2.0, 0.2, 0),
                    (10, 2, 3, 1.0, 4.0, 0.4, 1),
                    (11, 2, 4, 1.0, 5.0, 0.5, 0),
                    (12, 3, 0, 1.0, 1.0, 1.0, 1),
                    (13, 3, 1, 1.0, 2.0, 2.0, 0),
                    (14, 3, 3, 1.0, 4.0, 4.0, 1),
                    (15, 3, 4, 1.0, 5.0, 5.0, 0),
                ],
                dtype=order_dt,
            ),
        )

    def test_fixed_fees(self):
        record_arrays_close(
            from_orders_both(size=order_size_one, fixed_fees=[[-0.1, 0.0, 0.1, 1.0]]).order_records,
            np.array(
                [
                    (0, 0, 0, 1.0, 1.0, -0.1, 0),
                    (1, 0, 1, 1.0, 2.0, -0.1, 1),
                    (2, 0, 3, 1.0, 4.0, -0.1, 0),
                    (3, 0, 4, 1.0, 5.0, -0.1, 1),
                    (4, 1, 0, 1.0, 1.0, 0.0, 0),
                    (5, 1, 1, 1.0, 2.0, 0.0, 1),
                    (6, 1, 3, 1.0, 4.0, 0.0, 0),
                    (7, 1, 4, 1.0, 5.0, 0.0, 1),
                    (8, 2, 0, 1.0, 1.0, 0.1, 0),
                    (9, 2, 1, 1.0, 2.0, 0.1, 1),
                    (10, 2, 3, 1.0, 4.0, 0.1, 0),
                    (11, 2, 4, 1.0, 5.0, 0.1, 1),
                    (12, 3, 0, 1.0, 1.0, 1.0, 0),
                    (13, 3, 1, 1.0, 2.0, 1.0, 1),
                    (14, 3, 3, 1.0, 4.0, 1.0, 0),
                    (15, 3, 4, 1.0, 5.0, 1.0, 1),
                ],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_orders_longonly(size=order_size_one, fixed_fees=[[-0.1, 0.0, 0.1, 1.0]]).order_records,
            np.array(
                [
                    (0, 0, 0, 1.0, 1.0, -0.1, 0),
                    (1, 0, 1, 1.0, 2.0, -0.1, 1),
                    (2, 0, 3, 1.0, 4.0, -0.1, 0),
                    (3, 0, 4, 1.0, 5.0, -0.1, 1),
                    (4, 1, 0, 1.0, 1.0, 0.0, 0),
                    (5, 1, 1, 1.0, 2.0, 0.0, 1),
                    (6, 1, 3, 1.0, 4.0, 0.0, 0),
                    (7, 1, 4, 1.0, 5.0, 0.0, 1),
                    (8, 2, 0, 1.0, 1.0, 0.1, 0),
                    (9, 2, 1, 1.0, 2.0, 0.1, 1),
                    (10, 2, 3, 1.0, 4.0, 0.1, 0),
                    (11, 2, 4, 1.0, 5.0, 0.1, 1),
                    (12, 3, 0, 1.0, 1.0, 1.0, 0),
                    (13, 3, 1, 1.0, 2.0, 1.0, 1),
                    (14, 3, 3, 1.0, 4.0, 1.0, 0),
                    (15, 3, 4, 1.0, 5.0, 1.0, 1),
                ],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_orders_shortonly(size=order_size_one, fixed_fees=[[-0.1, 0.0, 0.1, 1.0]]).order_records,
            np.array(
                [
                    (0, 0, 0, 1.0, 1.0, -0.1, 1),
                    (1, 0, 1, 1.0, 2.0, -0.1, 0),
                    (2, 0, 3, 1.0, 4.0, -0.1, 1),
                    (3, 0, 4, 1.0, 5.0, -0.1, 0),
                    (4, 1, 0, 1.0, 1.0, 0.0, 1),
                    (5, 1, 1, 1.0, 2.0, 0.0, 0),
                    (6, 1, 3, 1.0, 4.0, 0.0, 1),
                    (7, 1, 4, 1.0, 5.0, 0.0, 0),
                    (8, 2, 0, 1.0, 1.0, 0.1, 1),
                    (9, 2, 1, 1.0, 2.0, 0.1, 0),
                    (10, 2, 3, 1.0, 4.0, 0.1, 1),
                    (11, 2, 4, 1.0, 5.0, 0.1, 0),
                    (12, 3, 0, 1.0, 1.0, 1.0, 1),
                    (13, 3, 1, 1.0, 2.0, 1.0, 0),
                    (14, 3, 3, 1.0, 4.0, 1.0, 1),
                    (15, 3, 4, 1.0, 5.0, 1.0, 0),
                ],
                dtype=order_dt,
            ),
        )

    def test_slippage(self):
        record_arrays_close(
            from_orders_both(size=order_size_one, slippage=[[0.0, 0.1, 1.0]]).order_records,
            np.array(
                [
                    (0, 0, 0, 1.0, 1.0, 0.0, 0),
                    (1, 0, 1, 1.0, 2.0, 0.0, 1),
                    (2, 0, 3, 1.0, 4.0, 0.0, 0),
                    (3, 0, 4, 1.0, 5.0, 0.0, 1),
                    (4, 1, 0, 1.0, 1.1, 0.0, 0),
                    (5, 1, 1, 1.0, 1.8, 0.0, 1),
                    (6, 1, 3, 1.0, 4.4, 0.0, 0),
                    (7, 1, 4, 1.0, 4.5, 0.0, 1),
                    (8, 2, 0, 1.0, 2.0, 0.0, 0),
                    (9, 2, 1, 1.0, 0.0, 0.0, 1),
                    (10, 2, 3, 1.0, 8.0, 0.0, 0),
                    (11, 2, 4, 1.0, 0.0, 0.0, 1),
                ],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_orders_longonly(size=order_size_one, slippage=[[0.0, 0.1, 1.0]]).order_records,
            np.array(
                [
                    (0, 0, 0, 1.0, 1.0, 0.0, 0),
                    (1, 0, 1, 1.0, 2.0, 0.0, 1),
                    (2, 0, 3, 1.0, 4.0, 0.0, 0),
                    (3, 0, 4, 1.0, 5.0, 0.0, 1),
                    (4, 1, 0, 1.0, 1.1, 0.0, 0),
                    (5, 1, 1, 1.0, 1.8, 0.0, 1),
                    (6, 1, 3, 1.0, 4.4, 0.0, 0),
                    (7, 1, 4, 1.0, 4.5, 0.0, 1),
                    (8, 2, 0, 1.0, 2.0, 0.0, 0),
                    (9, 2, 1, 1.0, 0.0, 0.0, 1),
                    (10, 2, 3, 1.0, 8.0, 0.0, 0),
                    (11, 2, 4, 1.0, 0.0, 0.0, 1),
                ],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_orders_shortonly(size=order_size_one, slippage=[[0.0, 0.1, 1.0]]).order_records,
            np.array(
                [
                    (0, 0, 0, 1.0, 1.0, 0.0, 1),
                    (1, 0, 1, 1.0, 2.0, 0.0, 0),
                    (2, 0, 3, 1.0, 4.0, 0.0, 1),
                    (3, 0, 4, 1.0, 5.0, 0.0, 0),
                    (4, 1, 0, 1.0, 0.9, 0.0, 1),
                    (5, 1, 1, 1.0, 2.2, 0.0, 0),
                    (6, 1, 3, 1.0, 3.6, 0.0, 1),
                    (7, 1, 4, 1.0, 5.5, 0.0, 0),
                    (8, 2, 0, 1.0, 0.0, 0.0, 1),
                    (9, 2, 1, 1.0, 4.0, 0.0, 0),
                    (10, 2, 3, 1.0, 0.0, 0.0, 1),
                    (11, 2, 4, 1.0, 10.0, 0.0, 0),
                ],
                dtype=order_dt,
            ),
        )

    def test_min_size(self):
        record_arrays_close(
            from_orders_both(size=order_size_one, min_size=[[0.0, 1.0, 2.0]]).order_records,
            np.array(
                [
                    (0, 0, 0, 1.0, 1.0, 0.0, 0),
                    (1, 0, 1, 1.0, 2.0, 0.0, 1),
                    (2, 0, 3, 1.0, 4.0, 0.0, 0),
                    (3, 0, 4, 1.0, 5.0, 0.0, 1),
                    (4, 1, 0, 1.0, 1.0, 0.0, 0),
                    (5, 1, 1, 1.0, 2.0, 0.0, 1),
                    (6, 1, 3, 1.0, 4.0, 0.0, 0),
                    (7, 1, 4, 1.0, 5.0, 0.0, 1),
                ],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_orders_longonly(size=order_size_one, min_size=[[0.0, 1.0, 2.0]]).order_records,
            np.array(
                [
                    (0, 0, 0, 1.0, 1.0, 0.0, 0),
                    (1, 0, 1, 1.0, 2.0, 0.0, 1),
                    (2, 0, 3, 1.0, 4.0, 0.0, 0),
                    (3, 0, 4, 1.0, 5.0, 0.0, 1),
                    (4, 1, 0, 1.0, 1.0, 0.0, 0),
                    (5, 1, 1, 1.0, 2.0, 0.0, 1),
                    (6, 1, 3, 1.0, 4.0, 0.0, 0),
                    (7, 1, 4, 1.0, 5.0, 0.0, 1),
                ],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_orders_shortonly(size=order_size_one, min_size=[[0.0, 1.0, 2.0]]).order_records,
            np.array(
                [
                    (0, 0, 0, 1.0, 1.0, 0.0, 1),
                    (1, 0, 1, 1.0, 2.0, 0.0, 0),
                    (2, 0, 3, 1.0, 4.0, 0.0, 1),
                    (3, 0, 4, 1.0, 5.0, 0.0, 0),
                    (4, 1, 0, 1.0, 1.0, 0.0, 1),
                    (5, 1, 1, 1.0, 2.0, 0.0, 0),
                    (6, 1, 3, 1.0, 4.0, 0.0, 1),
                    (7, 1, 4, 1.0, 5.0, 0.0, 0),
                ],
                dtype=order_dt,
            ),
        )

    def test_max_size(self):
        record_arrays_close(
            from_orders_both(size=order_size_one, max_size=[[0.5, 1.0, np.inf]]).order_records,
            np.array(
                [
                    (0, 0, 0, 0.5, 1.0, 0.0, 0),
                    (1, 0, 1, 0.5, 2.0, 0.0, 1),
                    (2, 0, 3, 0.5, 4.0, 0.0, 0),
                    (3, 0, 4, 0.5, 5.0, 0.0, 1),
                    (4, 1, 0, 1.0, 1.0, 0.0, 0),
                    (5, 1, 1, 1.0, 2.0, 0.0, 1),
                    (6, 1, 3, 1.0, 4.0, 0.0, 0),
                    (7, 1, 4, 1.0, 5.0, 0.0, 1),
                    (8, 2, 0, 1.0, 1.0, 0.0, 0),
                    (9, 2, 1, 1.0, 2.0, 0.0, 1),
                    (10, 2, 3, 1.0, 4.0, 0.0, 0),
                    (11, 2, 4, 1.0, 5.0, 0.0, 1),
                ],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_orders_longonly(size=order_size_one, max_size=[[0.5, 1.0, np.inf]]).order_records,
            np.array(
                [
                    (0, 0, 0, 0.5, 1.0, 0.0, 0),
                    (1, 0, 1, 0.5, 2.0, 0.0, 1),
                    (2, 0, 3, 0.5, 4.0, 0.0, 0),
                    (3, 0, 4, 0.5, 5.0, 0.0, 1),
                    (4, 1, 0, 1.0, 1.0, 0.0, 0),
                    (5, 1, 1, 1.0, 2.0, 0.0, 1),
                    (6, 1, 3, 1.0, 4.0, 0.0, 0),
                    (7, 1, 4, 1.0, 5.0, 0.0, 1),
                    (8, 2, 0, 1.0, 1.0, 0.0, 0),
                    (9, 2, 1, 1.0, 2.0, 0.0, 1),
                    (10, 2, 3, 1.0, 4.0, 0.0, 0),
                    (11, 2, 4, 1.0, 5.0, 0.0, 1),
                ],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_orders_shortonly(size=order_size_one, max_size=[[0.5, 1.0, np.inf]]).order_records,
            np.array(
                [
                    (0, 0, 0, 0.5, 1.0, 0.0, 1),
                    (1, 0, 1, 0.5, 2.0, 0.0, 0),
                    (2, 0, 3, 0.5, 4.0, 0.0, 1),
                    (3, 0, 4, 0.5, 5.0, 0.0, 0),
                    (4, 1, 0, 1.0, 1.0, 0.0, 1),
                    (5, 1, 1, 1.0, 2.0, 0.0, 0),
                    (6, 1, 3, 1.0, 4.0, 0.0, 1),
                    (7, 1, 4, 1.0, 5.0, 0.0, 0),
                    (8, 2, 0, 1.0, 1.0, 0.0, 1),
                    (9, 2, 1, 1.0, 2.0, 0.0, 0),
                    (10, 2, 3, 1.0, 4.0, 0.0, 1),
                    (11, 2, 4, 1.0, 5.0, 0.0, 0),
                ],
                dtype=order_dt,
            ),
        )

    @pytest.mark.parametrize("seed, expected", [(0, 0), (None, 42)])
    def test_from_orders_forwards_seed(self, monkeypatch, seed, expected):
        # Check the dispatch boundary even without Rust. An explicit zero must override the setting.
        monkeypatch.setitem(vbt.settings.portfolio, "seed", 42)
        simulate = dispatch.simulate_from_orders
        received = []

        def capture(*args, **kwargs):
            received.append(kwargs.get("seed"))
            return simulate(*args, **kwargs)

        monkeypatch.setattr(dispatch, "simulate_from_orders", capture)
        vbt.Portfolio.from_orders(price, size=1.0, reject_prob=0.5, seed=seed, engine="numba")
        assert received == [expected]

    def test_reject_prob(self):
        record_arrays_close(
            from_orders_both(size=order_size_one, reject_prob=[[0.0, 0.5, 1.0]], seed=42).order_records,
            np.array(
                [
                    (0, 0, 0, 1.0, 1.0, 0.0, 0),
                    (1, 0, 1, 1.0, 2.0, 0.0, 1),
                    (2, 0, 3, 1.0, 4.0, 0.0, 0),
                    (3, 0, 4, 1.0, 5.0, 0.0, 1),
                    (4, 1, 1, 1.0, 2.0, 0.0, 1),
                    (5, 1, 3, 1.0, 4.0, 0.0, 0),
                    (6, 1, 4, 1.0, 5.0, 0.0, 1),
                ],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_orders_longonly(size=order_size_one, reject_prob=[[0.0, 0.5, 1.0]], seed=42).order_records,
            np.array(
                [
                    (0, 0, 0, 1.0, 1.0, 0.0, 0),
                    (1, 0, 1, 1.0, 2.0, 0.0, 1),
                    (2, 0, 3, 1.0, 4.0, 0.0, 0),
                    (3, 0, 4, 1.0, 5.0, 0.0, 1),
                    (4, 1, 3, 1.0, 4.0, 0.0, 0),
                    (5, 1, 4, 1.0, 5.0, 0.0, 1),
                ],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_orders_shortonly(size=order_size_one, reject_prob=[[0.0, 0.5, 1.0]], seed=42).order_records,
            np.array(
                [
                    (0, 0, 0, 1.0, 1.0, 0.0, 1),
                    (1, 0, 1, 1.0, 2.0, 0.0, 0),
                    (2, 0, 3, 1.0, 4.0, 0.0, 1),
                    (3, 0, 4, 1.0, 5.0, 0.0, 0),
                    (4, 1, 3, 1.0, 4.0, 0.0, 1),
                    (5, 1, 4, 1.0, 5.0, 0.0, 0),
                ],
                dtype=order_dt,
            ),
        )

    def test_lock_cash(self):
        pf = vbt.Portfolio.from_orders(
            pd.Series([1, 1]),
            pd.DataFrame([[-25, -25], [np.inf, np.inf]]),
            group_by=True,
            cash_sharing=True,
            lock_cash=False,
            fees=0.01,
            fixed_fees=1.0,
            slippage=0.01,
        )
        np.testing.assert_array_equal(pf.asset_flow().values, np.array([[-25.0, -25.0], [143.12812469365747, 0.0]]))
        np.testing.assert_array_equal(
            pf.cash(group_by=False, in_sim_order=True).values, np.array([[123.5025, 147.005], [0.0, 0.0]])
        )
        np.testing.assert_array_equal(
            pf.cash(group_by=False, in_sim_order=True, free=True).values,
            np.array([[74.0025, 48.004999999999995], [-49.5, -49.5]]),
        )
        pf = vbt.Portfolio.from_orders(
            pd.Series([1, 1]),
            pd.DataFrame([[-25, -25], [np.inf, np.inf]]),
            group_by=True,
            cash_sharing=True,
            lock_cash=True,
            fees=0.01,
            fixed_fees=1.0,
            slippage=0.01,
        )
        np.testing.assert_array_equal(
            pf.asset_flow().values, np.array([[-25.0, -25.0], [94.6034702480149, 47.54435839623566]])
        )
        np.testing.assert_array_equal(
            pf.cash(group_by=False, in_sim_order=True).values, np.array([[123.5025, 147.005], [49.5, 0.0]])
        )
        np.testing.assert_array_equal(
            pf.cash(group_by=False, in_sim_order=True, free=True).values,
            np.array([[74.0025, 48.004999999999995], [0.0, 0.0]]),
        )
        pf = vbt.Portfolio.from_orders(
            pd.Series([1, 100]),
            pd.DataFrame([[-25, -25], [np.inf, np.inf]]),
            group_by=True,
            cash_sharing=True,
            lock_cash=False,
            fees=0.01,
            fixed_fees=1.0,
            slippage=0.01,
        )
        np.testing.assert_array_equal(pf.asset_flow().values, np.array([[-25.0, -25.0], [1.4312812469365748, 0.0]]))
        np.testing.assert_array_equal(
            pf.cash(group_by=False, in_sim_order=True).values, np.array([[123.5025, 147.005], [0.0, 0.0]])
        )
        np.testing.assert_array_equal(
            pf.cash(group_by=False, in_sim_order=True, free=True).values,
            np.array([[74.0025, 48.004999999999995], [-96.16606313106556, -96.16606313106556]]),
        )
        pf = vbt.Portfolio.from_orders(
            pd.Series([1, 100]),
            pd.DataFrame([[-25, -25], [np.inf, np.inf]]),
            group_by=True,
            cash_sharing=True,
            lock_cash=True,
            fees=0.01,
            fixed_fees=1.0,
            slippage=0.01,
        )
        np.testing.assert_array_equal(pf.asset_flow().values, np.array([[-25.0, -25.0], [0.4699090272918124, 0.0]]))
        np.testing.assert_array_equal(
            pf.cash(group_by=False, in_sim_order=True).values,
            np.array([[123.5025, 147.005], [98.06958012596222, 98.06958012596222]]),
        )
        np.testing.assert_array_equal(
            pf.cash(group_by=False, in_sim_order=True, free=True).values,
            np.array([[74.0025, 48.004999999999995], [0.0, 0.0]]),
        )
        pf = from_orders_both(size=order_size_one * 1000, lock_cash=[[False, True]])
        record_arrays_close(
            pf.order_records,
            np.array(
                [
                    (0, 0, 0, 100.0, 1.0, 0.0, 0),
                    (1, 0, 1, 1000.0, 2.0, 0.0, 1),
                    (2, 0, 3, 500.0, 4.0, 0.0, 0),
                    (3, 0, 4, 1000.0, 5.0, 0.0, 1),
                    (4, 1, 0, 100.0, 1.0, 0.0, 0),
                    (5, 1, 1, 200.0, 2.0, 0.0, 1),
                    (6, 1, 3, 100.0, 4.0, 0.0, 0),
                ],
                dtype=order_dt,
            ),
        )
        np.testing.assert_array_equal(
            pf.cash(free=True).values,
            np.array([[0.0, 0.0], [-1600.0, 0.0], [-1600.0, 0.0], [-1600.0, 0.0], [-6600.0, 0.0]]),
        )
        pf = from_orders_longonly(size=order_size_one * 1000, lock_cash=[[False, True]])
        record_arrays_close(
            pf.order_records,
            np.array(
                [
                    (0, 0, 0, 100.0, 1.0, 0.0, 0),
                    (1, 0, 1, 100.0, 2.0, 0.0, 1),
                    (2, 0, 3, 50.0, 4.0, 0.0, 0),
                    (3, 0, 4, 50.0, 5.0, 0.0, 1),
                    (4, 1, 0, 100.0, 1.0, 0.0, 0),
                    (5, 1, 1, 100.0, 2.0, 0.0, 1),
                    (6, 1, 3, 50.0, 4.0, 0.0, 0),
                    (7, 1, 4, 50.0, 5.0, 0.0, 1),
                ],
                dtype=order_dt,
            ),
        )
        np.testing.assert_array_equal(
            pf.cash(free=True).values,
            np.array([[0.0, 0.0], [200.0, 200.0], [200.0, 200.0], [0.0, 0.0], [250.0, 250.0]]),
        )
        pf = from_orders_shortonly(size=order_size_one * 1000, lock_cash=[[False, True]])
        record_arrays_close(
            pf.order_records,
            np.array(
                [
                    (0, 0, 0, 1000.0, 1.0, 0.0, 1),
                    (1, 0, 1, 550.0, 2.0, 0.0, 0),
                    (2, 0, 3, 1000.0, 4.0, 0.0, 1),
                    (3, 0, 4, 800.0, 5.0, 0.0, 0),
                    (4, 1, 0, 100.0, 1.0, 0.0, 1),
                    (5, 1, 1, 100.0, 2.0, 0.0, 0),
                ],
                dtype=order_dt,
            ),
        )
        np.testing.assert_array_equal(
            pf.cash(free=True).values,
            np.array([[-900.0, 0.0], [-900.0, 0.0], [-900.0, 0.0], [-4900.0, 0.0], [-3989.6551724137926, 0.0]]),
        )

    def test_allow_partial(self):
        record_arrays_close(
            from_orders_both(size=order_size_one * 1000, allow_partial=[[True, False]]).order_records,
            np.array(
                [
                    (0, 0, 0, 100.0, 1.0, 0.0, 0),
                    (1, 0, 1, 1000.0, 2.0, 0.0, 1),
                    (2, 0, 3, 500.0, 4.0, 0.0, 0),
                    (3, 0, 4, 1000.0, 5.0, 0.0, 1),
                    (4, 1, 1, 1000.0, 2.0, 0.0, 1),
                    (5, 1, 4, 1000.0, 5.0, 0.0, 1),
                ],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_orders_longonly(size=order_size_one * 1000, allow_partial=[[True, False]]).order_records,
            np.array(
                [
                    (0, 0, 0, 100.0, 1.0, 0.0, 0),
                    (1, 0, 1, 100.0, 2.0, 0.0, 1),
                    (2, 0, 3, 50.0, 4.0, 0.0, 0),
                    (3, 0, 4, 50.0, 5.0, 0.0, 1),
                ],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_orders_shortonly(size=order_size_one * 1000, allow_partial=[[True, False]]).order_records,
            np.array(
                [
                    (0, 0, 0, 1000.0, 1.0, 0.0, 1),
                    (1, 0, 1, 550.0, 2.0, 0.0, 0),
                    (2, 0, 3, 1000.0, 4.0, 0.0, 1),
                    (3, 0, 4, 800.0, 5.0, 0.0, 0),
                    (4, 1, 0, 1000.0, 1.0, 0.0, 1),
                    (5, 1, 3, 1000.0, 4.0, 0.0, 1),
                    (6, 1, 4, 1000.0, 5.0, 0.0, 0),
                ],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_orders_both(size=order_size, allow_partial=[[True, False]]).order_records,
            np.array(
                [
                    (0, 0, 0, 100.0, 1.0, 0.0, 0),
                    (1, 0, 1, 200.0, 2.0, 0.0, 1),
                    (2, 0, 3, 100.0, 4.0, 0.0, 0),
                    (3, 1, 0, 100.0, 1.0, 0.0, 0),
                    (4, 1, 1, 200.0, 2.0, 0.0, 1),
                    (5, 1, 3, 100.0, 4.0, 0.0, 0),
                ],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_orders_longonly(size=order_size, allow_partial=[[True, False]]).order_records,
            np.array(
                [
                    (0, 0, 0, 100.0, 1.0, 0.0, 0),
                    (1, 0, 1, 100.0, 2.0, 0.0, 1),
                    (2, 0, 3, 50.0, 4.0, 0.0, 0),
                    (3, 0, 4, 50.0, 5.0, 0.0, 1),
                    (4, 1, 0, 100.0, 1.0, 0.0, 0),
                    (5, 1, 1, 100.0, 2.0, 0.0, 1),
                    (6, 1, 3, 50.0, 4.0, 0.0, 0),
                    (7, 1, 4, 50.0, 5.0, 0.0, 1),
                ],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_orders_shortonly(size=order_size, allow_partial=[[True, False]]).order_records,
            np.array(
                [
                    (0, 0, 0, 100.0, 1.0, 0.0, 1),
                    (1, 0, 1, 100.0, 2.0, 0.0, 0),
                    (2, 1, 0, 100.0, 1.0, 0.0, 1),
                    (3, 1, 1, 100.0, 2.0, 0.0, 0),
                ],
                dtype=order_dt,
            ),
        )

    def test_raise_reject(self):
        record_arrays_close(
            from_orders_both(size=order_size_one * 1000, allow_partial=True, raise_reject=True).order_records,
            np.array(
                [
                    (0, 0, 0, 100.0, 1.0, 0.0, 0),
                    (1, 0, 1, 1000.0, 2.0, 0.0, 1),
                    (2, 0, 3, 500.0, 4.0, 0.0, 0),
                    (3, 0, 4, 1000.0, 5.0, 0.0, 1),
                ],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_orders_longonly(size=order_size_one * 1000, allow_partial=True, raise_reject=True).order_records,
            np.array(
                [
                    (0, 0, 0, 100.0, 1.0, 0.0, 0),
                    (1, 0, 1, 100.0, 2.0, 0.0, 1),
                    (2, 0, 3, 50.0, 4.0, 0.0, 0),
                    (3, 0, 4, 50.0, 5.0, 0.0, 1),
                ],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_orders_shortonly(size=order_size_one * 1000, allow_partial=True, raise_reject=True).order_records,
            np.array(
                [
                    (0, 0, 0, 1000.0, 1.0, 0.0, 1),
                    (1, 0, 1, 550.0, 2.0, 0.0, 0),
                    (2, 0, 3, 1000.0, 4.0, 0.0, 1),
                    (3, 0, 4, 800.0, 5.0, 0.0, 0),
                ],
                dtype=order_dt,
            ),
        )
        with pytest.raises(Exception):
            _ = from_orders_both(size=order_size_one * 1000, allow_partial=False, raise_reject=True).order_records
        with pytest.raises(Exception):
            _ = from_orders_longonly(size=order_size_one * 1000, allow_partial=False, raise_reject=True).order_records
        with pytest.raises(Exception):
            _ = from_orders_shortonly(size=order_size_one * 1000, allow_partial=False, raise_reject=True).order_records

    def test_log(self):
        record_arrays_close(
            from_orders_both(log=True).log_records,
            np.array(
                [
                    (
                        0,
                        0,
                        0,
                        0,
                        100.0,
                        0.0,
                        0.0,
                        100.0,
                        1.0,
                        100.0,
                        np.inf,
                        1.0,
                        0,
                        2,
                        0.0,
                        0.0,
                        0.0,
                        1e-08,
                        np.inf,
                        np.nan,
                        0.0,
                        False,
                        True,
                        False,
                        True,
                        0.0,
                        100.0,
                        0.0,
                        0.0,
                        1.0,
                        100.0,
                        100.0,
                        1.0,
                        0.0,
                        0,
                        0,
                        -1,
                        0,
                    ),
                    (
                        1,
                        0,
                        0,
                        1,
                        0.0,
                        100.0,
                        0.0,
                        0.0,
                        2.0,
                        200.0,
                        -np.inf,
                        2.0,
                        0,
                        2,
                        0.0,
                        0.0,
                        0.0,
                        1e-08,
                        np.inf,
                        np.nan,
                        0.0,
                        False,
                        True,
                        False,
                        True,
                        400.0,
                        -100.0,
                        200.0,
                        0.0,
                        2.0,
                        200.0,
                        200.0,
                        2.0,
                        0.0,
                        1,
                        0,
                        -1,
                        1,
                    ),
                    (
                        2,
                        0,
                        0,
                        2,
                        400.0,
                        -100.0,
                        200.0,
                        0.0,
                        3.0,
                        100.0,
                        np.nan,
                        3.0,
                        0,
                        2,
                        0.0,
                        0.0,
                        0.0,
                        1e-08,
                        np.inf,
                        np.nan,
                        0.0,
                        False,
                        True,
                        False,
                        True,
                        400.0,
                        -100.0,
                        200.0,
                        0.0,
                        3.0,
                        100.0,
                        np.nan,
                        np.nan,
                        np.nan,
                        -1,
                        1,
                        0,
                        -1,
                    ),
                    (
                        3,
                        0,
                        0,
                        3,
                        400.0,
                        -100.0,
                        200.0,
                        0.0,
                        4.0,
                        0.0,
                        np.inf,
                        4.0,
                        0,
                        2,
                        0.0,
                        0.0,
                        0.0,
                        1e-08,
                        np.inf,
                        np.nan,
                        0.0,
                        False,
                        True,
                        False,
                        True,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        4.0,
                        0.0,
                        100.0,
                        4.0,
                        0.0,
                        0,
                        0,
                        -1,
                        2,
                    ),
                    (
                        4,
                        0,
                        0,
                        4,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        5.0,
                        0.0,
                        -np.inf,
                        5.0,
                        0,
                        2,
                        0.0,
                        0.0,
                        0.0,
                        1e-08,
                        np.inf,
                        np.nan,
                        0.0,
                        False,
                        True,
                        False,
                        True,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        5.0,
                        0.0,
                        np.nan,
                        np.nan,
                        np.nan,
                        -1,
                        2,
                        6,
                        -1,
                    ),
                ],
                dtype=log_dt,
            ),
        )

    def test_group_by(self):
        pf = from_orders_both(close=price_wide, group_by=np.array([0, 0, 1]))
        record_arrays_close(
            pf.order_records,
            np.array(
                [
                    (0, 0, 0, 100.0, 1.0, 0.0, 0),
                    (1, 0, 1, 200.0, 2.0, 0.0, 1),
                    (2, 0, 3, 100.0, 4.0, 0.0, 0),
                    (3, 1, 0, 100.0, 1.0, 0.0, 0),
                    (4, 1, 1, 200.0, 2.0, 0.0, 1),
                    (5, 1, 3, 100.0, 4.0, 0.0, 0),
                    (6, 2, 0, 100.0, 1.0, 0.0, 0),
                    (7, 2, 1, 200.0, 2.0, 0.0, 1),
                    (8, 2, 3, 100.0, 4.0, 0.0, 0),
                ],
                dtype=order_dt,
            ),
        )
        pd.testing.assert_index_equal(pf.wrapper.grouper.group_by, pd.Index([0, 0, 1], dtype="int64"))
        pd.testing.assert_series_equal(
            pf.init_cash, pd.Series([200.0, 100.0], index=pd.Index([0, 1], dtype="int64")).rename("init_cash")
        )
        assert not pf.cash_sharing

    def test_cash_sharing(self):
        pf = from_orders_both(close=price_wide, group_by=np.array([0, 0, 1]), cash_sharing=True)
        record_arrays_close(
            pf.order_records,
            np.array(
                [
                    (0, 0, 0, 100.0, 1.0, 0.0, 0),
                    (1, 0, 1, 200.0, 2.0, 0.0, 1),
                    (2, 0, 3, 100.0, 4.0, 0.0, 0),
                    (3, 2, 0, 100.0, 1.0, 0.0, 0),
                    (4, 2, 1, 200.0, 2.0, 0.0, 1),
                    (5, 2, 3, 100.0, 4.0, 0.0, 0),
                ],
                dtype=order_dt,
            ),
        )
        pd.testing.assert_index_equal(pf.wrapper.grouper.group_by, pd.Index([0, 0, 1], dtype="int64"))
        pd.testing.assert_series_equal(
            pf.init_cash, pd.Series([100.0, 100.0], index=pd.Index([0, 1], dtype="int64")).rename("init_cash")
        )
        assert pf.cash_sharing
        with pytest.raises(Exception):
            _ = pf.regroup(group_by=False)

    def test_call_seq(self):
        pf = from_orders_both(close=price_wide, group_by=np.array([0, 0, 1]), cash_sharing=True)
        record_arrays_close(
            pf.order_records,
            np.array(
                [
                    (0, 0, 0, 100.0, 1.0, 0.0, 0),
                    (1, 0, 1, 200.0, 2.0, 0.0, 1),
                    (2, 0, 3, 100.0, 4.0, 0.0, 0),
                    (3, 2, 0, 100.0, 1.0, 0.0, 0),
                    (4, 2, 1, 200.0, 2.0, 0.0, 1),
                    (5, 2, 3, 100.0, 4.0, 0.0, 0),
                ],
                dtype=order_dt,
            ),
        )
        np.testing.assert_array_equal(
            pf.call_seq.values, np.array([[0, 1, 0], [0, 1, 0], [0, 1, 0], [0, 1, 0], [0, 1, 0]])
        )
        pf = from_orders_both(close=price_wide, group_by=np.array([0, 0, 1]), cash_sharing=True, call_seq="reversed")
        record_arrays_close(
            pf.order_records,
            np.array(
                [
                    (0, 1, 0, 100.0, 1.0, 0.0, 0),
                    (1, 1, 1, 200.0, 2.0, 0.0, 1),
                    (2, 1, 3, 100.0, 4.0, 0.0, 0),
                    (3, 2, 0, 100.0, 1.0, 0.0, 0),
                    (4, 2, 1, 200.0, 2.0, 0.0, 1),
                    (5, 2, 3, 100.0, 4.0, 0.0, 0),
                ],
                dtype=order_dt,
            ),
        )
        np.testing.assert_array_equal(
            pf.call_seq.values, np.array([[1, 0, 0], [1, 0, 0], [1, 0, 0], [1, 0, 0], [1, 0, 0]])
        )
        pf = from_orders_both(
            close=price_wide, group_by=np.array([0, 0, 1]), cash_sharing=True, call_seq="random", seed=seed
        )
        record_arrays_close(
            pf.order_records,
            np.array(
                [
                    (0, 1, 0, 100.0, 1.0, 0.0, 0),
                    (1, 1, 1, 200.0, 2.0, 0.0, 1),
                    (2, 1, 3, 100.0, 4.0, 0.0, 0),
                    (3, 2, 0, 100.0, 1.0, 0.0, 0),
                    (4, 2, 1, 200.0, 2.0, 0.0, 1),
                    (5, 2, 3, 100.0, 4.0, 0.0, 0),
                ],
                dtype=order_dt,
            ),
        )
        np.testing.assert_array_equal(
            pf.call_seq.values, np.array([[1, 0, 0], [0, 1, 0], [1, 0, 0], [1, 0, 0], [1, 0, 0]])
        )
        kwargs = dict(
            close=1.0,
            size=pd.DataFrame(
                [
                    [0.0, 0.0, np.inf],
                    [0.0, np.inf, -np.inf],
                    [np.inf, -np.inf, 0.0],
                    [-np.inf, 0.0, np.inf],
                    [0.0, np.inf, -np.inf],
                ]
            ),
            group_by=np.array([0, 0, 0]),
            cash_sharing=True,
            call_seq="auto",
        )
        pf = from_orders_both(**kwargs)
        record_arrays_close(
            pf.order_records,
            np.array(
                [
                    (0, 2, 0, 100.0, 1.0, 0.0, 0),
                    (1, 2, 1, 200.0, 1.0, 0.0, 1),
                    (2, 1, 1, 200.0, 1.0, 0.0, 0),
                    (3, 1, 2, 200.0, 1.0, 0.0, 1),
                    (4, 0, 2, 200.0, 1.0, 0.0, 0),
                    (5, 0, 3, 200.0, 1.0, 0.0, 1),
                    (6, 2, 3, 200.0, 1.0, 0.0, 0),
                    (7, 2, 4, 200.0, 1.0, 0.0, 1),
                    (8, 1, 4, 200.0, 1.0, 0.0, 0),
                ],
                dtype=order_dt,
            ),
        )
        np.testing.assert_array_equal(
            pf.call_seq.values, np.array([[0, 1, 2], [2, 0, 1], [1, 2, 0], [0, 1, 2], [2, 0, 1]])
        )
        pf = from_orders_longonly(**kwargs)
        record_arrays_close(
            pf.order_records,
            np.array(
                [
                    (0, 2, 0, 100.0, 1.0, 0.0, 0),
                    (1, 2, 1, 100.0, 1.0, 0.0, 1),
                    (2, 1, 1, 100.0, 1.0, 0.0, 0),
                    (3, 1, 2, 100.0, 1.0, 0.0, 1),
                    (4, 0, 2, 100.0, 1.0, 0.0, 0),
                    (5, 0, 3, 100.0, 1.0, 0.0, 1),
                    (6, 2, 3, 100.0, 1.0, 0.0, 0),
                    (7, 2, 4, 100.0, 1.0, 0.0, 1),
                    (8, 1, 4, 100.0, 1.0, 0.0, 0),
                ],
                dtype=order_dt,
            ),
        )
        np.testing.assert_array_equal(
            pf.call_seq.values, np.array([[0, 1, 2], [2, 0, 1], [1, 2, 0], [0, 1, 2], [2, 0, 1]])
        )
        pf = from_orders_shortonly(**kwargs)
        record_arrays_close(
            pf.order_records,
            np.array(
                [
                    (0, 2, 0, 100.0, 1.0, 0.0, 1),
                    (1, 2, 1, 100.0, 1.0, 0.0, 0),
                    (2, 0, 2, 100.0, 1.0, 0.0, 1),
                    (3, 0, 3, 100.0, 1.0, 0.0, 0),
                    (4, 1, 4, 100.0, 1.0, 0.0, 1),
                ],
                dtype=order_dt,
            ),
        )
        np.testing.assert_array_equal(
            pf.call_seq.values, np.array([[2, 0, 1], [1, 0, 2], [0, 2, 1], [2, 1, 0], [1, 0, 2]])
        )

    def test_value(self):
        record_arrays_close(
            from_orders_both(size=order_size_one, size_type="value").order_records,
            np.array(
                [
                    (0, 0, 0, 1.0, 1.0, 0.0, 0),
                    (1, 0, 1, 0.5, 2.0, 0.0, 1),
                    (2, 0, 3, 0.25, 4.0, 0.0, 0),
                    (3, 0, 4, 0.2, 5.0, 0.0, 1),
                ],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_orders_longonly(size=order_size_one, size_type="value").order_records,
            np.array(
                [
                    (0, 0, 0, 1.0, 1.0, 0.0, 0),
                    (1, 0, 1, 0.5, 2.0, 0.0, 1),
                    (2, 0, 3, 0.25, 4.0, 0.0, 0),
                    (3, 0, 4, 0.2, 5.0, 0.0, 1),
                ],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_orders_shortonly(size=order_size_one, size_type="value").order_records,
            np.array(
                [
                    (0, 0, 0, 1.0, 1.0, 0.0, 1),
                    (1, 0, 1, 0.5, 2.0, 0.0, 0),
                    (2, 0, 3, 0.25, 4.0, 0.0, 1),
                    (3, 0, 4, 0.2, 5.0, 0.0, 0),
                ],
                dtype=order_dt,
            ),
        )

    def test_target_amount(self):
        record_arrays_close(
            from_orders_both(size=[[75.0, -75.0]], size_type="targetamount").order_records,
            np.array([(0, 0, 0, 75.0, 1.0, 0.0, 0), (1, 1, 0, 75.0, 1.0, 0.0, 1)], dtype=order_dt),
        )
        record_arrays_close(
            from_orders_longonly(size=[[75.0, -75.0]], size_type="targetamount").order_records,
            np.array([(0, 0, 0, 75.0, 1.0, 0.0, 0)], dtype=order_dt),
        )
        record_arrays_close(
            from_orders_shortonly(size=[[75.0, -75.0]], size_type="targetamount").order_records,
            np.array([(0, 0, 0, 75.0, 1.0, 0.0, 1)], dtype=order_dt),
        )
        record_arrays_close(
            from_orders_both(
                close=price_wide, size=75.0, size_type="targetamount", group_by=np.array([0, 0, 0]), cash_sharing=True
            ).order_records,
            np.array([(0, 0, 0, 75.0, 1.0, 0.0, 0), (1, 1, 0, 25.0, 1.0, 0.0, 0)], dtype=order_dt),
        )

    def test_target_value(self):
        record_arrays_close(
            from_orders_both(size=[[50.0, -50.0]], size_type="targetvalue").order_records,
            np.array(
                [
                    (0, 0, 0, 50.0, 1.0, 0.0, 0),
                    (1, 0, 1, 25.0, 2.0, 0.0, 1),
                    (2, 0, 2, 8.333333333333332, 3.0, 0.0, 1),
                    (3, 0, 3, 4.166666666666668, 4.0, 0.0, 1),
                    (4, 0, 4, 2.5, 5.0, 0.0, 1),
                    (5, 1, 0, 50.0, 1.0, 0.0, 1),
                    (6, 1, 1, 25.0, 2.0, 0.0, 0),
                    (7, 1, 2, 8.333333333333332, 3.0, 0.0, 0),
                    (8, 1, 3, 4.166666666666668, 4.0, 0.0, 0),
                    (9, 1, 4, 2.5, 5.0, 0.0, 0),
                ],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_orders_longonly(size=[[50.0, -50.0]], size_type="targetvalue").order_records,
            np.array(
                [
                    (0, 0, 0, 50.0, 1.0, 0.0, 0),
                    (1, 0, 1, 25.0, 2.0, 0.0, 1),
                    (2, 0, 2, 8.333333333333332, 3.0, 0.0, 1),
                    (3, 0, 3, 4.166666666666668, 4.0, 0.0, 1),
                    (4, 0, 4, 2.5, 5.0, 0.0, 1),
                ],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_orders_shortonly(size=[[50.0, -50.0]], size_type="targetvalue").order_records,
            np.array(
                [
                    (0, 0, 0, 50.0, 1.0, 0.0, 1),
                    (1, 0, 1, 25.0, 2.0, 0.0, 0),
                    (2, 0, 2, 8.333333333333332, 3.0, 0.0, 0),
                    (3, 0, 3, 4.166666666666668, 4.0, 0.0, 0),
                    (4, 0, 4, 2.5, 5.0, 0.0, 0),
                ],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_orders_both(
                close=price_wide, size=50.0, size_type="targetvalue", group_by=np.array([0, 0, 0]), cash_sharing=True
            ).order_records,
            np.array(
                [
                    (0, 0, 0, 50.0, 1.0, 0.0, 0),
                    (1, 1, 0, 50.0, 1.0, 0.0, 0),
                    (2, 0, 1, 25.0, 2.0, 0.0, 1),
                    (3, 1, 1, 25.0, 2.0, 0.0, 1),
                    (4, 2, 1, 25.0, 2.0, 0.0, 0),
                    (5, 0, 2, 8.333333333333332, 3.0, 0.0, 1),
                    (6, 1, 2, 8.333333333333332, 3.0, 0.0, 1),
                    (7, 2, 2, 8.333333333333332, 3.0, 0.0, 1),
                    (8, 0, 3, 4.166666666666668, 4.0, 0.0, 1),
                    (9, 1, 3, 4.166666666666668, 4.0, 0.0, 1),
                    (10, 2, 3, 4.166666666666668, 4.0, 0.0, 1),
                    (11, 0, 4, 2.5, 5.0, 0.0, 1),
                    (12, 1, 4, 2.5, 5.0, 0.0, 1),
                    (13, 2, 4, 2.5, 5.0, 0.0, 1),
                ],
                dtype=order_dt,
            ),
        )

    def test_target_percent(self):
        record_arrays_close(
            from_orders_both(size=[[0.5, -0.5]], size_type="targetpercent").order_records,
            np.array(
                [
                    (0, 0, 0, 50.0, 1.0, 0.0, 0),
                    (1, 0, 1, 12.5, 2.0, 0.0, 1),
                    (2, 0, 2, 6.25, 3.0, 0.0, 1),
                    (3, 0, 3, 3.90625, 4.0, 0.0, 1),
                    (4, 0, 4, 2.734375, 5.0, 0.0, 1),
                    (5, 1, 0, 50.0, 1.0, 0.0, 1),
                    (6, 1, 1, 37.5, 2.0, 0.0, 0),
                    (7, 1, 2, 6.25, 3.0, 0.0, 0),
                    (8, 1, 3, 2.34375, 4.0, 0.0, 0),
                    (9, 1, 4, 1.171875, 5.0, 0.0, 0),
                ],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_orders_longonly(size=[[0.5, -0.5]], size_type="targetpercent").order_records,
            np.array(
                [
                    (0, 0, 0, 50.0, 1.0, 0.0, 0),
                    (1, 0, 1, 12.5, 2.0, 0.0, 1),
                    (2, 0, 2, 6.25, 3.0, 0.0, 1),
                    (3, 0, 3, 3.90625, 4.0, 0.0, 1),
                    (4, 0, 4, 2.734375, 5.0, 0.0, 1),
                ],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_orders_shortonly(size=[[0.5, -0.5]], size_type="targetpercent").order_records,
            np.array(
                [
                    (0, 0, 0, 50.0, 1.0, 0.0, 1),
                    (1, 0, 1, 37.5, 2.0, 0.0, 0),
                    (2, 0, 2, 6.25, 3.0, 0.0, 0),
                    (3, 0, 3, 2.34375, 4.0, 0.0, 0),
                    (4, 0, 4, 1.171875, 5.0, 0.0, 0),
                ],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_orders_both(
                close=price_wide, size=0.5, size_type="targetpercent", group_by=np.array([0, 0, 0]), cash_sharing=True
            ).order_records,
            np.array([(0, 0, 0, 50.0, 1.0, 0.0, 0), (1, 1, 0, 50.0, 1.0, 0.0, 0)], dtype=order_dt),
        )

    def test_target_percent_fees_slippage(self):
        # https://github.com/polakowo/vectorbt/issues/665
        # A long-only, a short-only and a combined portfolio running the same
        # SMA crossover with target_percent sizing: the combined portfolio must
        # behave as the sum of the two legs. With fees/slippage, translating a
        # target percent into shares off the pre-trade value over-allocated the
        # short side (the trade itself shrinks the portfolio value), so the
        # legs no longer summed up to the combined portfolio. The fix sizes a
        # net sell so the post-trade position equals the target percentage of
        # the post-trade value. Synthetic prices are used instead of the
        # Yahoo Finance download from the issue.
        rng = np.random.default_rng(42)
        close = pd.Series(
            100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, size=300))),
            index=pd.date_range("2020-12-30", periods=300, freq="D"),
        )
        directions = ["long_only", "short_only", "both"]
        _close = close.vbt.tile(3)
        _close.columns = directions
        sma = close.rolling(10).mean()
        signals_long = ((close > sma) & (close.shift(1) <= sma.shift(1))) * 1
        signals_short = ((close < sma) & (close.shift(1) >= sma.shift(1))) * 1
        size = np.full(shape=(len(close), 3), fill_value=np.nan)
        size[signals_long == 1, 0] = 1
        size[signals_short == 1, 0] = 0
        size[signals_long == 1, 1] = 0
        size[signals_short == 1, 1] = 1
        size[:, 2] = size[:, 0] - size[:, 1]

        for fee, slippage in [(0.0, 0.0), (0.0, 0.05), (0.002, 0.0), (0.002, 0.05)]:
            pf = vbt.Portfolio.from_orders(
                close=_close,
                size=size,
                size_type="target_percent",
                price=_close,
                direction=directions,
                call_seq="auto",
                cash_sharing=False,
                fees=fee,
                slippage=slippage,
            )
            # The combined allocation must equal the sum of the leg allocations
            # on every bar (this is what the sizing fix establishes).
            alloc = pf.asset_value() / pf.value()
            np.testing.assert_allclose(
                alloc["long_only"] + alloc["short_only"], alloc["both"], rtol=0, atol=1e-9
            )
            # ... and so must the periodic returns on every bar without a trade.
            rets = pf.returns()
            diff = (rets["long_only"] + rets["short_only"]) - rets["both"]
            trade_bars = pd.Index(pf.orders.records_readable["Timestamp"].unique())
            no_trade = diff.index.difference(trade_bars)
            np.testing.assert_allclose(diff.loc[no_trade], 0.0, rtol=0, atol=1e-9)
            # On trade bars the two constraints cannot both hold: the
            # allocation-sum and the return-sum are two linear equations in
            # the single unknown (the combined column's trade size) and are
            # generically inconsistent — a sizing can satisfy either one on a
            # trade bar, not both. Satisfying the return-sum there would force
            # the allocation off target, which would then break every
            # following non-trade bar. The combined portfolio pays the cost of
            # closing one leg in the same order in which it opens the other,
            # while each leg pays only its own cost, so the difference is a
            # one-off cost drag, bounded here.
            np.testing.assert_allclose(diff.loc[trade_bars], 0.0, rtol=0, atol=0.01)

    def test_update_value(self):
        record_arrays_close(
            from_orders_both(
                size=0.5, size_type="targetpercent", fees=0.01, slippage=0.01, update_value=False
            ).order_records,
            from_orders_both(
                size=0.5, size_type="targetpercent", fees=0.01, slippage=0.01, update_value=True
            ).order_records,
        )
        record_arrays_close(
            from_orders_both(
                close=price_wide,
                size=0.5,
                size_type="targetpercent",
                fees=0.01,
                slippage=0.01,
                group_by=np.array([0, 0, 0]),
                cash_sharing=True,
                update_value=False,
            ).order_records,
            np.array(
                [
                    (0, 0, 0, 50.0, 1.01, 0.505, 0),
                    (1, 1, 0, 48.02960494069208, 1.01, 0.485099009900992, 0),
                    (2, 0, 1, 0.9950987623392393, 1.98, 0.01970295549431694, 1),
                    (3, 1, 1, 0.9560791069196044, 2.02, 0.01931279795977603, 0),
                    (4, 0, 2, 0.009705161380274774, 2.9699999999999998, 0.00028824329299416076, 1),
                    (5, 1, 2, 0.009324604125877172, 3.0300000000000002, 0.0002825355050140796, 0),
                    (6, 0, 3, 9.46540795467854e-05, 3.96, 3.7483015500527016e-06, 1),
                    (7, 1, 3, 9.094251873718691e-05, 4.04, 3.6740777569823366e-06, 0),
                    (8, 0, 4, 9.231577422497139e-07, 4.95, 4.569630824136084e-08, 1),
                    (9, 1, 4, 8.869590267414416e-07, 5.05, 4.47914308504427e-08, 0),
                ],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_orders_both(
                close=price_wide,
                size=0.5,
                size_type="targetpercent",
                fees=0.01,
                slippage=0.01,
                group_by=np.array([0, 0, 0]),
                cash_sharing=True,
                update_value=True,
            ).order_records,
            np.array(
                [
                    (0, 0, 0, 50.0, 1.01, 0.505, 0),
                    (1, 1, 0, 48.02960494069208, 1.01, 0.485099009900992, 0),
                    (2, 0, 1, 0.9950987623392393, 1.98, 0.01970295549431694, 1),
                    (3, 1, 1, 0.7302717907803782, 2.02, 0.01475149017376364, 0),
                    (4, 2, 1, 0.22580731613922628, 2.02, 0.004561307786012381, 0),
                    (5, 0, 2, 0.009705161380274774, 2.9699999999999998, 0.00028824329299416076, 1),
                    (6, 1, 2, 0.009753684736502066, 2.9699999999999998, 0.0002896844366741113, 1),
                    (7, 2, 2, 0.018695828917805093, 3.0300000000000002, 0.0005664836162094927, 0),
                    (8, 0, 3, 0.00028780591257770993, 3.96, 1.1397114138077314e-05, 1),
                    (9, 1, 3, 0.00019122036250251995, 3.96, 7.57232635509979e-06, 1),
                    (10, 2, 3, 0.0004602427724792994, 4.04, 1.8593808008163758e-05, 0),
                    (11, 0, 4, 6.593689690248539e-06, 4.95, 3.263876396673027e-07, 1),
                    (12, 1, 4, 4.704892305085195e-06, 4.95, 2.328921691017172e-07, 1),
                    (13, 2, 4, 1.08555437835767e-05, 5.05, 5.482049610706262e-07, 0),
                ],
                dtype=order_dt,
            ),
        )

    @pytest.mark.parametrize("direction", ["longonly", "shortonly", "both"])
    def test_percent_zero_size(self, direction, test_engine):
        pf = vbt.Portfolio.from_orders(
            pd.Series([1.0, 2.0, 3.0]),
            size=[0.5, 0.0, -0.0],
            size_type="percent",
            direction=direction,
            init_cash=100.0,
            raise_reject=True,
            engine=test_engine,
        )
        assert pf.orders.count() == 1
        cash = 150.0 if direction == "shortonly" else 50.0
        np.testing.assert_allclose(pf.cash().values, [cash, cash, cash])

    def test_percent(self):
        record_arrays_close(
            from_orders_both(size=[[0.5, -0.5]], size_type="percent").order_records,
            np.array(
                [
                    (0, 0, 0, 50.0, 1.0, 0.0, 0),
                    (1, 0, 1, 12.5, 2.0, 0.0, 0),
                    (2, 0, 2, 4.16666667, 3.0, 0.0, 0),
                    (3, 0, 3, 1.5625, 4.0, 0.0, 0),
                    (4, 0, 4, 0.625, 5.0, 0.0, 0),
                    (5, 1, 0, 50.0, 1.0, 0.0, 1),
                    (6, 1, 1, 12.5, 2.0, 0.0, 1),
                    (7, 1, 2, 4.16666667, 3.0, 0.0, 1),
                    (8, 1, 3, 1.5625, 4.0, 0.0, 1),
                    (9, 1, 4, 0.625, 5.0, 0.0, 1),
                ],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_orders_longonly(size=[[0.5, -0.5]], size_type="percent").order_records,
            np.array(
                [
                    (0, 0, 0, 50.0, 1.0, 0.0, 0),
                    (1, 0, 1, 12.5, 2.0, 0.0, 0),
                    (2, 0, 2, 4.16666667, 3.0, 0.0, 0),
                    (3, 0, 3, 1.5625, 4.0, 0.0, 0),
                    (4, 0, 4, 0.625, 5.0, 0.0, 0),
                ],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_orders_shortonly(size=[[0.5, -0.5]], size_type="percent").order_records,
            np.array(
                [
                    (0, 0, 0, 50.0, 1.0, 0.0, 1),
                    (1, 0, 1, 12.5, 2.0, 0.0, 1),
                    (2, 0, 2, 4.16666667, 3.0, 0.0, 1),
                    (3, 0, 3, 1.5625, 4.0, 0.0, 1),
                    (4, 0, 4, 0.625, 5.0, 0.0, 1),
                ],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_orders_both(
                close=price_wide, size=0.5, size_type="percent", group_by=np.array([0, 0, 0]), cash_sharing=True
            ).order_records,
            np.array(
                [
                    (0, 0, 0, 5.00000000e01, 1.0, 0.0, 0),
                    (1, 1, 0, 2.50000000e01, 1.0, 0.0, 0),
                    (2, 2, 0, 1.25000000e01, 1.0, 0.0, 0),
                    (3, 0, 1, 3.12500000e00, 2.0, 0.0, 0),
                    (4, 1, 1, 1.56250000e00, 2.0, 0.0, 0),
                    (5, 2, 1, 7.81250000e-01, 2.0, 0.0, 0),
                    (6, 0, 2, 2.60416667e-01, 3.0, 0.0, 0),
                    (7, 1, 2, 1.30208333e-01, 3.0, 0.0, 0),
                    (8, 2, 2, 6.51041667e-02, 3.0, 0.0, 0),
                    (9, 0, 3, 2.44140625e-02, 4.0, 0.0, 0),
                    (10, 1, 3, 1.22070312e-02, 4.0, 0.0, 0),
                    (11, 2, 3, 6.10351562e-03, 4.0, 0.0, 0),
                    (12, 0, 4, 2.44140625e-03, 5.0, 0.0, 0),
                    (13, 1, 4, 1.22070312e-03, 5.0, 0.0, 0),
                    (14, 2, 4, 6.10351562e-04, 5.0, 0.0, 0),
                ],
                dtype=order_dt,
            ),
        )

    def test_auto_seq(self):
        target_hold_value = pd.DataFrame(
            {"a": [0.0, 70.0, 30.0, 0.0, 70.0], "b": [30.0, 0.0, 70.0, 30.0, 30.0], "c": [70.0, 30.0, 0.0, 70.0, 0.0]},
            index=price.index,
        )
        pd.testing.assert_frame_equal(
            from_orders_both(
                close=1.0,
                size=target_hold_value,
                size_type="targetvalue",
                group_by=np.array([0, 0, 0]),
                cash_sharing=True,
                call_seq="auto",
            ).asset_value(group_by=False),
            target_hold_value,
        )
        pd.testing.assert_frame_equal(
            from_orders_both(
                close=1.0,
                size=target_hold_value / 100,
                size_type="targetpercent",
                group_by=np.array([0, 0, 0]),
                cash_sharing=True,
                call_seq="auto",
            ).asset_value(group_by=False),
            target_hold_value,
        )

    def test_max_orders(self):
        _ = from_orders_both(close=price_wide)
        _ = from_orders_both(close=price_wide, max_orders=9)
        with pytest.raises(Exception):
            _ = from_orders_both(close=price_wide, max_orders=8)

    def test_max_logs(self):
        _ = from_orders_both(close=price_wide, log=True)
        _ = from_orders_both(close=price_wide, log=True, max_logs=15)
        with pytest.raises(Exception):
            _ = from_orders_both(close=price_wide, log=True, max_logs=14)


# ############# from_signals ############# #

entries = pd.Series([True, True, True, False, False], index=price.index)
entries_wide = entries.vbt.tile(3, keys=["a", "b", "c"])

exits = pd.Series([False, False, True, True, True], index=price.index)
exits_wide = exits.vbt.tile(3, keys=["a", "b", "c"])


def from_signals_both(close=price, entries=entries, exits=exits, **kwargs):
    return vbt.Portfolio.from_signals(close, entries, exits, direction="both", **kwargs)


def from_signals_longonly(close=price, entries=entries, exits=exits, **kwargs):
    return vbt.Portfolio.from_signals(close, entries, exits, direction="longonly", **kwargs)


def from_signals_shortonly(close=price, entries=entries, exits=exits, **kwargs):
    return vbt.Portfolio.from_signals(close, entries, exits, direction="shortonly", **kwargs)


def from_ls_signals_both(close=price, entries=entries, exits=exits, **kwargs):
    return vbt.Portfolio.from_signals(close, entries, False, exits, False, **kwargs)


def from_ls_signals_longonly(close=price, entries=entries, exits=exits, **kwargs):
    return vbt.Portfolio.from_signals(close, entries, exits, False, False, **kwargs)


def from_ls_signals_shortonly(close=price, entries=entries, exits=exits, **kwargs):
    return vbt.Portfolio.from_signals(close, False, False, entries, exits, **kwargs)


class TestFromSignals:
    @pytest.mark.parametrize(
        "test_ls",
        [False, True],
    )
    def test_one_column(self, test_ls):
        _from_signals_both = from_ls_signals_both if test_ls else from_signals_both
        _from_signals_longonly = from_ls_signals_longonly if test_ls else from_signals_longonly
        _from_signals_shortonly = from_ls_signals_shortonly if test_ls else from_signals_shortonly
        record_arrays_close(
            _from_signals_both().order_records,
            np.array([(0, 0, 0, 100.0, 1.0, 0.0, 0), (1, 0, 3, 200.0, 4.0, 0.0, 1)], dtype=order_dt),
        )
        record_arrays_close(
            _from_signals_longonly().order_records,
            np.array([(0, 0, 0, 100.0, 1.0, 0.0, 0), (1, 0, 3, 100.0, 4.0, 0.0, 1)], dtype=order_dt),
        )
        record_arrays_close(
            _from_signals_shortonly().order_records,
            np.array([(0, 0, 0, 100.0, 1.0, 0.0, 1), (1, 0, 3, 50.0, 4.0, 0.0, 0)], dtype=order_dt),
        )
        pf = _from_signals_both()
        pd.testing.assert_index_equal(
            pf.wrapper.index, pd.DatetimeIndex(["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04", "2020-01-05"])
        )
        pd.testing.assert_index_equal(pf.wrapper.columns, pd.Index([0], dtype="int64"))
        assert pf.wrapper.ndim == 1
        assert pf.wrapper.freq == day_dt
        assert pf.wrapper.grouper.group_by is None

    @pytest.mark.parametrize(
        "test_ls",
        [False, True],
    )
    def test_multiple_columns(self, test_ls):
        _from_signals_both = from_ls_signals_both if test_ls else from_signals_both
        _from_signals_longonly = from_ls_signals_longonly if test_ls else from_signals_longonly
        _from_signals_shortonly = from_ls_signals_shortonly if test_ls else from_signals_shortonly
        record_arrays_close(
            _from_signals_both(close=price_wide).order_records,
            np.array(
                [
                    (0, 0, 0, 100.0, 1.0, 0.0, 0),
                    (1, 0, 3, 200.0, 4.0, 0.0, 1),
                    (2, 1, 0, 100.0, 1.0, 0.0, 0),
                    (3, 1, 3, 200.0, 4.0, 0.0, 1),
                    (4, 2, 0, 100.0, 1.0, 0.0, 0),
                    (5, 2, 3, 200.0, 4.0, 0.0, 1),
                ],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            _from_signals_longonly(close=price_wide).order_records,
            np.array(
                [
                    (0, 0, 0, 100.0, 1.0, 0.0, 0),
                    (1, 0, 3, 100.0, 4.0, 0.0, 1),
                    (2, 1, 0, 100.0, 1.0, 0.0, 0),
                    (3, 1, 3, 100.0, 4.0, 0.0, 1),
                    (4, 2, 0, 100.0, 1.0, 0.0, 0),
                    (5, 2, 3, 100.0, 4.0, 0.0, 1),
                ],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            _from_signals_shortonly(close=price_wide).order_records,
            np.array(
                [
                    (0, 0, 0, 100.0, 1.0, 0.0, 1),
                    (1, 0, 3, 50.0, 4.0, 0.0, 0),
                    (2, 1, 0, 100.0, 1.0, 0.0, 1),
                    (3, 1, 3, 50.0, 4.0, 0.0, 0),
                    (4, 2, 0, 100.0, 1.0, 0.0, 1),
                    (5, 2, 3, 50.0, 4.0, 0.0, 0),
                ],
                dtype=order_dt,
            ),
        )
        pf = _from_signals_both(close=price_wide)
        pd.testing.assert_index_equal(
            pf.wrapper.index, pd.DatetimeIndex(["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04", "2020-01-05"])
        )
        pd.testing.assert_index_equal(pf.wrapper.columns, pd.Index(["a", "b", "c"], dtype="object"))
        assert pf.wrapper.ndim == 2
        assert pf.wrapper.freq == day_dt
        assert pf.wrapper.grouper.group_by is None

    def test_custom_signal_func(self):
        @njit
        def signal_func_nb(c, long_num_arr, short_num_arr):
            long_num = nb.get_elem_nb(c, long_num_arr)
            short_num = nb.get_elem_nb(c, short_num_arr)
            is_long_entry = long_num > 0
            is_long_exit = long_num < 0
            is_short_entry = short_num > 0
            is_short_exit = short_num < 0
            return is_long_entry, is_long_exit, is_short_entry, is_short_exit

        pf_base = vbt.Portfolio.from_signals(
            pd.Series([1, 2, 3, 4, 5]),
            entries=pd.Series([True, False, False, False, False]),
            exits=pd.Series([False, False, True, False, False]),
            short_entries=pd.Series([False, True, False, True, False]),
            short_exits=pd.Series([False, False, False, False, True]),
            size=1,
            upon_opposite_entry="ignore",
        )
        pf = vbt.Portfolio.from_signals(
            pd.Series([1, 2, 3, 4, 5]),
            signal_func_nb=signal_func_nb,
            signal_args=(vbt.Rep("long_num_arr"), vbt.Rep("short_num_arr")),
            broadcast_named_args=dict(
                long_num_arr=pd.Series([1, 0, -1, 0, 0]), short_num_arr=pd.Series([0, 1, 0, 1, -1])
            ),
            size=1,
            upon_opposite_entry="ignore",
        )
        record_arrays_close(pf_base.order_records, pf.order_records)

    def test_ls_mode_routes_long_signals(self):
        pf = vbt.Portfolio.from_signals(
            pd.Series([1.0, 2.0, 3.0]),
            entries=pd.Series([True, False, False]),
            exits=pd.Series([False, True, False]),
            short_entries=pd.Series([False, False, False]),
            size=1,
        )
        record_arrays_close(
            pf.order_records,
            np.array(
                [(0, 0, 0, 1.0, 1.0, 0.0, 0), (1, 0, 1, 1.0, 2.0, 0.0, 1)],
                dtype=order_dt,
            ),
        )

    @pytest.mark.parametrize("simulate_func", [dispatch.simulate_from_signals, nb.simulate_from_signals_nb])
    def test_static_signal_defaults_longonly(self, simulate_func):
        kwargs = dict(
            entries=np.array([[True], [False], [False]]),
            exits=np.array([[False], [True], [False]]),
            size=np.asarray(1.0),
            price=np.array([[1.0], [2.0], [3.0]]),
            max_orders=3,
        )
        if simulate_func is dispatch.simulate_from_signals:
            kwargs["engine"] = "numba"
        order_records, _ = simulate_func(
            (3, 1),
            np.array([1]),
            np.array([100.0]),
            np.array([[0], [0], [0]]),
            **kwargs,
        )
        record_arrays_close(
            order_records,
            np.array(
                [(0, 0, 0, 1.0, 1.0, 0.0, 0), (1, 0, 1, 1.0, 2.0, 0.0, 1)],
                dtype=order_dt,
            ),
        )

    def test_amount(self):
        record_arrays_close(
            from_signals_both(size=[[0, 1, np.inf]], size_type="amount").order_records,
            np.array(
                [
                    (0, 1, 0, 1.0, 1.0, 0.0, 0),
                    (1, 1, 3, 2.0, 4.0, 0.0, 1),
                    (2, 2, 0, 100.0, 1.0, 0.0, 0),
                    (3, 2, 3, 200.0, 4.0, 0.0, 1),
                ],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_signals_longonly(size=[[0, 1, np.inf]], size_type="amount").order_records,
            np.array(
                [
                    (0, 1, 0, 1.0, 1.0, 0.0, 0),
                    (1, 1, 3, 1.0, 4.0, 0.0, 1),
                    (2, 2, 0, 100.0, 1.0, 0.0, 0),
                    (3, 2, 3, 100.0, 4.0, 0.0, 1),
                ],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_signals_shortonly(size=[[0, 1, np.inf]], size_type="amount").order_records,
            np.array(
                [
                    (0, 1, 0, 1.0, 1.0, 0.0, 1),
                    (1, 1, 3, 1.0, 4.0, 0.0, 0),
                    (2, 2, 0, 100.0, 1.0, 0.0, 1),
                    (3, 2, 3, 50.0, 4.0, 0.0, 0),
                ],
                dtype=order_dt,
            ),
        )

    def test_value(self):
        record_arrays_close(
            from_signals_both(size=[[0, 1, np.inf]], size_type="value").order_records,
            np.array(
                [
                    (0, 1, 0, 1.0, 1.0, 0.0, 0),
                    (1, 1, 3, 1.25, 4.0, 0.0, 1),
                    (2, 2, 0, 100.0, 1.0, 0.0, 0),
                    (3, 2, 3, 200.0, 4.0, 0.0, 1),
                ],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_signals_longonly(size=[[0, 1, np.inf]], size_type="value").order_records,
            np.array(
                [
                    (0, 1, 0, 1.0, 1.0, 0.0, 0),
                    (1, 1, 3, 1.0, 4.0, 0.0, 1),
                    (2, 2, 0, 100.0, 1.0, 0.0, 0),
                    (3, 2, 3, 100.0, 4.0, 0.0, 1),
                ],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_signals_shortonly(size=[[0, 1, np.inf]], size_type="value").order_records,
            np.array(
                [
                    (0, 1, 0, 1.0, 1.0, 0.0, 1),
                    (1, 1, 3, 1.0, 4.0, 0.0, 0),
                    (2, 2, 0, 100.0, 1.0, 0.0, 1),
                    (3, 2, 3, 50.0, 4.0, 0.0, 0),
                ],
                dtype=order_dt,
            ),
        )

    def test_percent(self):
        with pytest.raises(Exception):
            _ = from_signals_both(size=0.5, size_type="percent")
        record_arrays_close(
            from_signals_both(size=0.5, size_type="percent", upon_opposite_entry="close").order_records,
            np.array(
                [(0, 0, 0, 50.0, 1.0, 0.0, 0), (1, 0, 3, 50.0, 4.0, 0.0, 1), (2, 0, 4, 25.0, 5.0, 0.0, 1)],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_signals_both(
                size=0.5, size_type="percent", upon_opposite_entry="close", accumulate=True
            ).order_records,
            np.array(
                [
                    (0, 0, 0, 50.0, 1.0, 0.0, 0),
                    (1, 0, 1, 12.5, 2.0, 0.0, 0),
                    (2, 0, 3, 62.5, 4.0, 0.0, 1),
                    (3, 0, 4, 27.5, 5.0, 0.0, 1),
                ],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_signals_longonly(size=0.5, size_type="percent").order_records,
            np.array([(0, 0, 0, 50.0, 1.0, 0.0, 0), (1, 0, 3, 50.0, 4.0, 0.0, 1)], dtype=order_dt),
        )
        record_arrays_close(
            from_signals_shortonly(size=0.5, size_type="percent").order_records,
            np.array([(0, 0, 0, 50.0, 1.0, 0.0, 1), (1, 0, 3, 37.5, 4.0, 0.0, 0)], dtype=order_dt),
        )
        record_arrays_close(
            from_signals_longonly(
                close=price_wide, size=0.5, size_type="percent", group_by=np.array([0, 0, 0]), cash_sharing=True
            ).order_records,
            np.array(
                [
                    (0, 0, 0, 50.0, 1.0, 0.0, 0),
                    (1, 1, 0, 25.0, 1.0, 0.0, 0),
                    (2, 2, 0, 12.5, 1.0, 0.0, 0),
                    (3, 0, 3, 50.0, 4.0, 0.0, 1),
                    (4, 1, 3, 25.0, 4.0, 0.0, 1),
                    (5, 2, 3, 12.5, 4.0, 0.0, 1),
                ],
                dtype=order_dt,
            ),
        )

    def test_price(self):
        record_arrays_close(
            from_signals_both(price=price * 1.01).order_records,
            np.array(
                [(0, 0, 0, 99.00990099009901, 1.01, 0.0, 0), (1, 0, 3, 198.01980198019803, 4.04, 0.0, 1)],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_signals_longonly(price=price * 1.01).order_records,
            np.array([(0, 0, 0, 99.00990099, 1.01, 0.0, 0), (1, 0, 3, 99.00990099, 4.04, 0.0, 1)], dtype=order_dt),
        )
        record_arrays_close(
            from_signals_shortonly(price=price * 1.01).order_records,
            np.array(
                [(0, 0, 0, 99.00990099009901, 1.01, 0.0, 1), (1, 0, 3, 49.504950495049506, 4.04, 0.0, 0)],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_signals_both(price=np.inf).order_records,
            np.array([(0, 0, 0, 100.0, 1.0, 0.0, 0), (1, 0, 3, 200.0, 4.0, 0.0, 1)], dtype=order_dt),
        )
        record_arrays_close(
            from_signals_longonly(price=np.inf).order_records,
            np.array([(0, 0, 0, 100.0, 1.0, 0.0, 0), (1, 0, 3, 100.0, 4.0, 0.0, 1)], dtype=order_dt),
        )
        record_arrays_close(
            from_signals_shortonly(price=np.inf).order_records,
            np.array([(0, 0, 0, 100.0, 1.0, 0.0, 1), (1, 0, 3, 50.0, 4.0, 0.0, 0)], dtype=order_dt),
        )
        record_arrays_close(
            from_signals_both(price=-np.inf).order_records,
            np.array([(0, 0, 1, 100.0, 1.0, 0.0, 0), (1, 0, 3, 200.0, 3.0, 0.0, 1)], dtype=order_dt),
        )
        record_arrays_close(
            from_signals_longonly(price=-np.inf).order_records,
            np.array([(0, 0, 1, 100.0, 1.0, 0.0, 0), (1, 0, 3, 100.0, 3.0, 0.0, 1)], dtype=order_dt),
        )
        record_arrays_close(
            from_signals_shortonly(price=-np.inf).order_records,
            np.array([(0, 0, 1, 100.0, 1.0, 0.0, 1), (1, 0, 3, 66.66666666666667, 3.0, 0.0, 0)], dtype=order_dt),
        )

    def test_val_price(self):
        price_nan = pd.Series([1, 2, np.nan, 4, 5], index=price.index)
        record_arrays_close(
            from_signals_both(close=price_nan, size=1, val_price=np.inf, size_type="value").order_records,
            from_signals_both(close=price_nan, size=1, val_price=price, size_type="value").order_records,
        )
        record_arrays_close(
            from_signals_longonly(close=price_nan, size=1, val_price=np.inf, size_type="value").order_records,
            from_signals_longonly(close=price_nan, size=1, val_price=price, size_type="value").order_records,
        )
        record_arrays_close(
            from_signals_shortonly(close=price_nan, size=1, val_price=np.inf, size_type="value").order_records,
            from_signals_shortonly(close=price_nan, size=1, val_price=price, size_type="value").order_records,
        )
        shift_price = price_nan.ffill().shift(1)
        record_arrays_close(
            from_signals_both(close=price_nan, size=1, val_price=-np.inf, size_type="value").order_records,
            from_signals_both(close=price_nan, size=1, val_price=shift_price, size_type="value").order_records,
        )
        record_arrays_close(
            from_signals_longonly(close=price_nan, size=1, val_price=-np.inf, size_type="value").order_records,
            from_signals_longonly(close=price_nan, size=1, val_price=shift_price, size_type="value").order_records,
        )
        record_arrays_close(
            from_signals_shortonly(close=price_nan, size=1, val_price=-np.inf, size_type="value").order_records,
            from_signals_shortonly(close=price_nan, size=1, val_price=shift_price, size_type="value").order_records,
        )
        record_arrays_close(
            from_signals_both(
                close=price_nan, size=1, val_price=np.inf, size_type="value", ffill_val_price=False
            ).order_records,
            from_signals_both(
                close=price_nan, size=1, val_price=price_nan, size_type="value", ffill_val_price=False
            ).order_records,
        )
        record_arrays_close(
            from_signals_longonly(
                close=price_nan, size=1, val_price=np.inf, size_type="value", ffill_val_price=False
            ).order_records,
            from_signals_longonly(
                close=price_nan, size=1, val_price=price_nan, size_type="value", ffill_val_price=False
            ).order_records,
        )
        record_arrays_close(
            from_signals_shortonly(
                close=price_nan, size=1, val_price=np.inf, size_type="value", ffill_val_price=False
            ).order_records,
            from_signals_shortonly(
                close=price_nan, size=1, val_price=price_nan, size_type="value", ffill_val_price=False
            ).order_records,
        )
        shift_price_nan = price_nan.shift(1)
        record_arrays_close(
            from_signals_both(
                close=price_nan, size=1, val_price=-np.inf, size_type="value", ffill_val_price=False
            ).order_records,
            from_signals_both(
                close=price_nan, size=1, val_price=shift_price_nan, size_type="value", ffill_val_price=False
            ).order_records,
        )
        record_arrays_close(
            from_signals_longonly(
                close=price_nan, size=1, val_price=-np.inf, size_type="value", ffill_val_price=False
            ).order_records,
            from_signals_longonly(
                close=price_nan, size=1, val_price=shift_price_nan, size_type="value", ffill_val_price=False
            ).order_records,
        )
        record_arrays_close(
            from_signals_shortonly(
                close=price_nan, size=1, val_price=-np.inf, size_type="value", ffill_val_price=False
            ).order_records,
            from_signals_shortonly(
                close=price_nan, size=1, val_price=shift_price_nan, size_type="value", ffill_val_price=False
            ).order_records,
        )

    def test_fees(self):
        record_arrays_close(
            from_signals_both(size=1, fees=[[-0.1, 0.0, 0.1, 1.0]]).order_records,
            np.array(
                [
                    (0, 0, 0, 1.0, 1.0, -0.1, 0),
                    (1, 0, 3, 2.0, 4.0, -0.8, 1),
                    (2, 1, 0, 1.0, 1.0, 0.0, 0),
                    (3, 1, 3, 2.0, 4.0, 0.0, 1),
                    (4, 2, 0, 1.0, 1.0, 0.1, 0),
                    (5, 2, 3, 2.0, 4.0, 0.8, 1),
                    (6, 3, 0, 1.0, 1.0, 1.0, 0),
                    (7, 3, 3, 2.0, 4.0, 8.0, 1),
                ],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_signals_longonly(size=1, fees=[[-0.1, 0.0, 0.1, 1.0]]).order_records,
            np.array(
                [
                    (0, 0, 0, 1.0, 1.0, -0.1, 0),
                    (1, 0, 3, 1.0, 4.0, -0.4, 1),
                    (2, 1, 0, 1.0, 1.0, 0.0, 0),
                    (3, 1, 3, 1.0, 4.0, 0.0, 1),
                    (4, 2, 0, 1.0, 1.0, 0.1, 0),
                    (5, 2, 3, 1.0, 4.0, 0.4, 1),
                    (6, 3, 0, 1.0, 1.0, 1.0, 0),
                    (7, 3, 3, 1.0, 4.0, 4.0, 1),
                ],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_signals_shortonly(size=1, fees=[[-0.1, 0.0, 0.1, 1.0]]).order_records,
            np.array(
                [
                    (0, 0, 0, 1.0, 1.0, -0.1, 1),
                    (1, 0, 3, 1.0, 4.0, -0.4, 0),
                    (2, 1, 0, 1.0, 1.0, 0.0, 1),
                    (3, 1, 3, 1.0, 4.0, 0.0, 0),
                    (4, 2, 0, 1.0, 1.0, 0.1, 1),
                    (5, 2, 3, 1.0, 4.0, 0.4, 0),
                    (6, 3, 0, 1.0, 1.0, 1.0, 1),
                    (7, 3, 3, 1.0, 4.0, 4.0, 0),
                ],
                dtype=order_dt,
            ),
        )

    def test_fixed_fees(self):
        record_arrays_close(
            from_signals_both(size=1, fixed_fees=[[-0.1, 0.0, 0.1, 1.0]]).order_records,
            np.array(
                [
                    (0, 0, 0, 1.0, 1.0, -0.1, 0),
                    (1, 0, 3, 2.0, 4.0, -0.1, 1),
                    (2, 1, 0, 1.0, 1.0, 0.0, 0),
                    (3, 1, 3, 2.0, 4.0, 0.0, 1),
                    (4, 2, 0, 1.0, 1.0, 0.1, 0),
                    (5, 2, 3, 2.0, 4.0, 0.1, 1),
                    (6, 3, 0, 1.0, 1.0, 1.0, 0),
                    (7, 3, 3, 2.0, 4.0, 1.0, 1),
                ],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_signals_longonly(size=1, fixed_fees=[[-0.1, 0.0, 0.1, 1.0]]).order_records,
            np.array(
                [
                    (0, 0, 0, 1.0, 1.0, -0.1, 0),
                    (1, 0, 3, 1.0, 4.0, -0.1, 1),
                    (2, 1, 0, 1.0, 1.0, 0.0, 0),
                    (3, 1, 3, 1.0, 4.0, 0.0, 1),
                    (4, 2, 0, 1.0, 1.0, 0.1, 0),
                    (5, 2, 3, 1.0, 4.0, 0.1, 1),
                    (6, 3, 0, 1.0, 1.0, 1.0, 0),
                    (7, 3, 3, 1.0, 4.0, 1.0, 1),
                ],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_signals_shortonly(size=1, fixed_fees=[[-0.1, 0.0, 0.1, 1.0]]).order_records,
            np.array(
                [
                    (0, 0, 0, 1.0, 1.0, -0.1, 1),
                    (1, 0, 3, 1.0, 4.0, -0.1, 0),
                    (2, 1, 0, 1.0, 1.0, 0.0, 1),
                    (3, 1, 3, 1.0, 4.0, 0.0, 0),
                    (4, 2, 0, 1.0, 1.0, 0.1, 1),
                    (5, 2, 3, 1.0, 4.0, 0.1, 0),
                    (6, 3, 0, 1.0, 1.0, 1.0, 1),
                    (7, 3, 3, 1.0, 4.0, 1.0, 0),
                ],
                dtype=order_dt,
            ),
        )

    def test_slippage(self):
        record_arrays_close(
            from_signals_both(size=1, slippage=[[0.0, 0.1, 1.0]]).order_records,
            np.array(
                [
                    (0, 0, 0, 1.0, 1.0, 0.0, 0),
                    (1, 0, 3, 2.0, 4.0, 0.0, 1),
                    (2, 1, 0, 1.0, 1.1, 0.0, 0),
                    (3, 1, 3, 2.0, 3.6, 0.0, 1),
                    (4, 2, 0, 1.0, 2.0, 0.0, 0),
                    (5, 2, 3, 2.0, 0.0, 0.0, 1),
                ],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_signals_longonly(size=1, slippage=[[0.0, 0.1, 1.0]]).order_records,
            np.array(
                [
                    (0, 0, 0, 1.0, 1.0, 0.0, 0),
                    (1, 0, 3, 1.0, 4.0, 0.0, 1),
                    (2, 1, 0, 1.0, 1.1, 0.0, 0),
                    (3, 1, 3, 1.0, 3.6, 0.0, 1),
                    (4, 2, 0, 1.0, 2.0, 0.0, 0),
                    (5, 2, 3, 1.0, 0.0, 0.0, 1),
                ],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_signals_shortonly(size=1, slippage=[[0.0, 0.1, 1.0]]).order_records,
            np.array(
                [
                    (0, 0, 0, 1.0, 1.0, 0.0, 1),
                    (1, 0, 3, 1.0, 4.0, 0.0, 0),
                    (2, 1, 0, 1.0, 0.9, 0.0, 1),
                    (3, 1, 3, 1.0, 4.4, 0.0, 0),
                    (4, 2, 0, 1.0, 0.0, 0.0, 1),
                    (5, 2, 3, 1.0, 8.0, 0.0, 0),
                ],
                dtype=order_dt,
            ),
        )

    def test_min_size(self):
        record_arrays_close(
            from_signals_both(size=1, min_size=[[0.0, 1.0, 2.0]]).order_records,
            np.array(
                [
                    (0, 0, 0, 1.0, 1.0, 0.0, 0),
                    (1, 0, 3, 2.0, 4.0, 0.0, 1),
                    (2, 1, 0, 1.0, 1.0, 0.0, 0),
                    (3, 1, 3, 2.0, 4.0, 0.0, 1),
                ],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_signals_longonly(size=1, min_size=[[0.0, 1.0, 2.0]]).order_records,
            np.array(
                [
                    (0, 0, 0, 1.0, 1.0, 0.0, 0),
                    (1, 0, 3, 1.0, 4.0, 0.0, 1),
                    (2, 1, 0, 1.0, 1.0, 0.0, 0),
                    (3, 1, 3, 1.0, 4.0, 0.0, 1),
                ],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_signals_shortonly(size=1, min_size=[[0.0, 1.0, 2.0]]).order_records,
            np.array(
                [
                    (0, 0, 0, 1.0, 1.0, 0.0, 1),
                    (1, 0, 3, 1.0, 4.0, 0.0, 0),
                    (2, 1, 0, 1.0, 1.0, 0.0, 1),
                    (3, 1, 3, 1.0, 4.0, 0.0, 0),
                ],
                dtype=order_dt,
            ),
        )

    def test_max_size(self):
        record_arrays_close(
            from_signals_both(size=1, max_size=[[0.5, 1.0, np.inf]]).order_records,
            np.array(
                [
                    (0, 0, 0, 0.5, 1.0, 0.0, 0),
                    (1, 0, 3, 0.5, 4.0, 0.0, 1),
                    (2, 0, 4, 0.5, 5.0, 0.0, 1),
                    (3, 1, 0, 1.0, 1.0, 0.0, 0),
                    (4, 1, 3, 1.0, 4.0, 0.0, 1),
                    (5, 1, 4, 1.0, 5.0, 0.0, 1),
                    (6, 2, 0, 1.0, 1.0, 0.0, 0),
                    (7, 2, 3, 2.0, 4.0, 0.0, 1),
                ],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_signals_longonly(size=1, max_size=[[0.5, 1.0, np.inf]]).order_records,
            np.array(
                [
                    (0, 0, 0, 0.5, 1.0, 0.0, 0),
                    (1, 0, 3, 0.5, 4.0, 0.0, 1),
                    (2, 1, 0, 1.0, 1.0, 0.0, 0),
                    (3, 1, 3, 1.0, 4.0, 0.0, 1),
                    (4, 2, 0, 1.0, 1.0, 0.0, 0),
                    (5, 2, 3, 1.0, 4.0, 0.0, 1),
                ],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_signals_shortonly(size=1, max_size=[[0.5, 1.0, np.inf]]).order_records,
            np.array(
                [
                    (0, 0, 0, 0.5, 1.0, 0.0, 1),
                    (1, 0, 3, 0.5, 4.0, 0.0, 0),
                    (2, 1, 0, 1.0, 1.0, 0.0, 1),
                    (3, 1, 3, 1.0, 4.0, 0.0, 0),
                    (4, 2, 0, 1.0, 1.0, 0.0, 1),
                    (5, 2, 3, 1.0, 4.0, 0.0, 0),
                ],
                dtype=order_dt,
            ),
        )

    def test_reject_prob(self):
        record_arrays_close(
            from_signals_both(size=1.0, reject_prob=[[0.0, 0.5, 1.0]], seed=42).order_records,
            np.array(
                [
                    (0, 0, 0, 1.0, 1.0, 0.0, 0),
                    (1, 0, 3, 2.0, 4.0, 0.0, 1),
                    (2, 1, 1, 1.0, 2.0, 0.0, 0),
                    (3, 1, 3, 2.0, 4.0, 0.0, 1),
                ],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_signals_longonly(size=1.0, reject_prob=[[0.0, 0.5, 1.0]], seed=42).order_records,
            np.array(
                [
                    (0, 0, 0, 1.0, 1.0, 0.0, 0),
                    (1, 0, 3, 1.0, 4.0, 0.0, 1),
                    (2, 1, 1, 1.0, 2.0, 0.0, 0),
                    (3, 1, 3, 1.0, 4.0, 0.0, 1),
                ],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_signals_shortonly(size=1.0, reject_prob=[[0.0, 0.5, 1.0]], seed=42).order_records,
            np.array(
                [
                    (0, 0, 0, 1.0, 1.0, 0.0, 1),
                    (1, 0, 3, 1.0, 4.0, 0.0, 0),
                    (2, 1, 1, 1.0, 2.0, 0.0, 1),
                    (3, 1, 3, 1.0, 4.0, 0.0, 0),
                ],
                dtype=order_dt,
            ),
        )

    def test_allow_partial(self):
        record_arrays_close(
            from_signals_both(size=1000, allow_partial=[[True, False]]).order_records,
            np.array(
                [(0, 0, 0, 100.0, 1.0, 0.0, 0), (1, 0, 3, 1100.0, 4.0, 0.0, 1), (2, 1, 3, 1000.0, 4.0, 0.0, 1)],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_signals_longonly(size=1000, allow_partial=[[True, False]]).order_records,
            np.array([(0, 0, 0, 100.0, 1.0, 0.0, 0), (1, 0, 3, 100.0, 4.0, 0.0, 1)], dtype=order_dt),
        )
        record_arrays_close(
            from_signals_shortonly(size=1000, allow_partial=[[True, False]]).order_records,
            np.array(
                [(0, 0, 0, 1000.0, 1.0, 0.0, 1), (1, 0, 3, 275.0, 4.0, 0.0, 0), (2, 1, 0, 1000.0, 1.0, 0.0, 1)],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_signals_both(size=np.inf, allow_partial=[[True, False]]).order_records,
            np.array(
                [
                    (0, 0, 0, 100.0, 1.0, 0.0, 0),
                    (1, 0, 3, 200.0, 4.0, 0.0, 1),
                    (2, 1, 0, 100.0, 1.0, 0.0, 0),
                    (3, 1, 3, 200.0, 4.0, 0.0, 1),
                ],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_signals_longonly(size=np.inf, allow_partial=[[True, False]]).order_records,
            np.array(
                [
                    (0, 0, 0, 100.0, 1.0, 0.0, 0),
                    (1, 0, 3, 100.0, 4.0, 0.0, 1),
                    (2, 1, 0, 100.0, 1.0, 0.0, 0),
                    (3, 1, 3, 100.0, 4.0, 0.0, 1),
                ],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_signals_shortonly(size=np.inf, allow_partial=[[True, False]]).order_records,
            np.array(
                [(0, 0, 0, 100.0, 1.0, 0.0, 1), (1, 0, 3, 50.0, 4.0, 0.0, 0), (2, 1, 0, 100.0, 1.0, 0.0, 1)],
                dtype=order_dt,
            ),
        )

    def test_raise_reject(self):
        record_arrays_close(
            from_signals_both(size=1000, allow_partial=True, raise_reject=True).order_records,
            np.array([(0, 0, 0, 100.0, 1.0, 0.0, 0), (1, 0, 3, 1100.0, 4.0, 0.0, 1)], dtype=order_dt),
        )
        record_arrays_close(
            from_signals_longonly(size=1000, allow_partial=True, raise_reject=True).order_records,
            np.array([(0, 0, 0, 100.0, 1.0, 0.0, 0), (1, 0, 3, 100.0, 4.0, 0.0, 1)], dtype=order_dt),
        )
        with pytest.raises(Exception):
            _ = from_signals_shortonly(size=1000, allow_partial=True, raise_reject=True).order_records
        with pytest.raises(Exception):
            _ = from_signals_both(size=1000, allow_partial=False, raise_reject=True).order_records
        with pytest.raises(Exception):
            _ = from_signals_longonly(size=1000, allow_partial=False, raise_reject=True).order_records
        with pytest.raises(Exception):
            _ = from_signals_shortonly(size=1000, allow_partial=False, raise_reject=True).order_records

    def test_log(self):
        record_arrays_close(
            from_signals_both(log=True).log_records,
            np.array(
                [
                    (
                        0,
                        0,
                        0,
                        0,
                        100.0,
                        0.0,
                        0.0,
                        100.0,
                        1.0,
                        100.0,
                        np.inf,
                        1.0,
                        0,
                        2,
                        0.0,
                        0.0,
                        0.0,
                        1e-08,
                        np.inf,
                        np.nan,
                        0.0,
                        False,
                        True,
                        False,
                        True,
                        0.0,
                        100.0,
                        0.0,
                        0.0,
                        1.0,
                        100.0,
                        100.0,
                        1.0,
                        0.0,
                        0,
                        0,
                        -1,
                        0,
                    ),
                    (
                        1,
                        0,
                        0,
                        3,
                        0.0,
                        100.0,
                        0.0,
                        0.0,
                        4.0,
                        400.0,
                        -np.inf,
                        4.0,
                        0,
                        2,
                        0.0,
                        0.0,
                        0.0,
                        1e-08,
                        np.inf,
                        np.nan,
                        0.0,
                        False,
                        True,
                        False,
                        True,
                        800.0,
                        -100.0,
                        400.0,
                        0.0,
                        4.0,
                        400.0,
                        200.0,
                        4.0,
                        0.0,
                        1,
                        0,
                        -1,
                        1,
                    ),
                ],
                dtype=log_dt,
            ),
        )

    def test_accumulate(self):
        record_arrays_close(
            from_signals_both(size=1, accumulate=[["disabled", "addonly", "removeonly", "both"]]).order_records,
            np.array(
                [
                    (0, 0, 0, 1.0, 1.0, 0.0, 0),
                    (1, 0, 3, 2.0, 4.0, 0.0, 1),
                    (2, 1, 0, 1.0, 1.0, 0.0, 0),
                    (3, 1, 1, 1.0, 2.0, 0.0, 0),
                    (4, 1, 3, 3.0, 4.0, 0.0, 1),
                    (5, 1, 4, 1.0, 5.0, 0.0, 1),
                    (6, 2, 0, 1.0, 1.0, 0.0, 0),
                    (7, 2, 3, 1.0, 4.0, 0.0, 1),
                    (8, 2, 4, 1.0, 5.0, 0.0, 1),
                    (9, 3, 0, 1.0, 1.0, 0.0, 0),
                    (10, 3, 1, 1.0, 2.0, 0.0, 0),
                    (11, 3, 3, 1.0, 4.0, 0.0, 1),
                    (12, 3, 4, 1.0, 5.0, 0.0, 1),
                ],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_signals_longonly(size=1, accumulate=[["disabled", "addonly", "removeonly", "both"]]).order_records,
            np.array(
                [
                    (0, 0, 0, 1.0, 1.0, 0.0, 0),
                    (1, 0, 3, 1.0, 4.0, 0.0, 1),
                    (2, 1, 0, 1.0, 1.0, 0.0, 0),
                    (3, 1, 1, 1.0, 2.0, 0.0, 0),
                    (4, 1, 3, 2.0, 4.0, 0.0, 1),
                    (5, 2, 0, 1.0, 1.0, 0.0, 0),
                    (6, 2, 3, 1.0, 4.0, 0.0, 1),
                    (7, 3, 0, 1.0, 1.0, 0.0, 0),
                    (8, 3, 1, 1.0, 2.0, 0.0, 0),
                    (9, 3, 3, 1.0, 4.0, 0.0, 1),
                    (10, 3, 4, 1.0, 5.0, 0.0, 1),
                ],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_signals_shortonly(size=1, accumulate=[["disabled", "addonly", "removeonly", "both"]]).order_records,
            np.array(
                [
                    (0, 0, 0, 1.0, 1.0, 0.0, 1),
                    (1, 0, 3, 1.0, 4.0, 0.0, 0),
                    (2, 1, 0, 1.0, 1.0, 0.0, 1),
                    (3, 1, 1, 1.0, 2.0, 0.0, 1),
                    (4, 1, 3, 2.0, 4.0, 0.0, 0),
                    (5, 2, 0, 1.0, 1.0, 0.0, 1),
                    (6, 2, 3, 1.0, 4.0, 0.0, 0),
                    (7, 3, 0, 1.0, 1.0, 0.0, 1),
                    (8, 3, 1, 1.0, 2.0, 0.0, 1),
                    (9, 3, 3, 1.0, 4.0, 0.0, 0),
                    (10, 3, 4, 1.0, 5.0, 0.0, 0),
                ],
                dtype=order_dt,
            ),
        )

    def test_upon_long_conflict(self):
        kwargs = dict(
            close=price[:3],
            entries=pd.DataFrame(
                [
                    [True, True, True, True, True, True, True],
                    [True, True, True, True, False, True, False],
                    [True, True, True, True, True, True, True],
                ]
            ),
            exits=pd.DataFrame(
                [
                    [True, True, True, True, True, True, True],
                    [False, False, False, False, True, False, True],
                    [True, True, True, True, True, True, True],
                ]
            ),
            size=1.0,
            accumulate=True,
            upon_long_conflict=[["ignore", "entry", "exit", "adjacent", "adjacent", "opposite", "opposite"]],
        )
        record_arrays_close(
            from_signals_longonly(**kwargs).order_records,
            np.array(
                [
                    (0, 0, 1, 1.0, 2.0, 0.0, 0),
                    (1, 1, 0, 1.0, 1.0, 0.0, 0),
                    (2, 1, 1, 1.0, 2.0, 0.0, 0),
                    (3, 1, 2, 1.0, 3.0, 0.0, 0),
                    (4, 2, 1, 1.0, 2.0, 0.0, 0),
                    (5, 2, 2, 1.0, 3.0, 0.0, 1),
                    (6, 3, 1, 1.0, 2.0, 0.0, 0),
                    (7, 3, 2, 1.0, 3.0, 0.0, 0),
                    (8, 5, 1, 1.0, 2.0, 0.0, 0),
                    (9, 5, 2, 1.0, 3.0, 0.0, 1),
                ],
                dtype=order_dt,
            ),
        )

    def test_upon_short_conflict(self):
        kwargs = dict(
            close=price[:3],
            entries=pd.DataFrame(
                [
                    [True, True, True, True, True, True, True],
                    [True, True, True, True, False, True, False],
                    [True, True, True, True, True, True, True],
                ]
            ),
            exits=pd.DataFrame(
                [
                    [True, True, True, True, True, True, True],
                    [False, False, False, False, True, False, True],
                    [True, True, True, True, True, True, True],
                ]
            ),
            size=1.0,
            accumulate=True,
            upon_short_conflict=[["ignore", "entry", "exit", "adjacent", "adjacent", "opposite", "opposite"]],
        )
        record_arrays_close(
            from_signals_shortonly(**kwargs).order_records,
            np.array(
                [
                    (0, 0, 1, 1.0, 2.0, 0.0, 1),
                    (1, 1, 0, 1.0, 1.0, 0.0, 1),
                    (2, 1, 1, 1.0, 2.0, 0.0, 1),
                    (3, 1, 2, 1.0, 3.0, 0.0, 1),
                    (4, 2, 1, 1.0, 2.0, 0.0, 1),
                    (5, 2, 2, 1.0, 3.0, 0.0, 0),
                    (6, 3, 1, 1.0, 2.0, 0.0, 1),
                    (7, 3, 2, 1.0, 3.0, 0.0, 1),
                    (8, 5, 1, 1.0, 2.0, 0.0, 1),
                    (9, 5, 2, 1.0, 3.0, 0.0, 0),
                ],
                dtype=order_dt,
            ),
        )

    def test_upon_dir_conflict(self):
        kwargs = dict(
            close=price[:3],
            entries=pd.DataFrame(
                [
                    [True, True, True, True, True, True, True],
                    [True, True, True, True, False, True, False],
                    [True, True, True, True, True, True, True],
                ]
            ),
            exits=pd.DataFrame(
                [
                    [True, True, True, True, True, True, True],
                    [False, False, False, False, True, False, True],
                    [True, True, True, True, True, True, True],
                ]
            ),
            size=1.0,
            accumulate=True,
            upon_dir_conflict=[["ignore", "long", "short", "adjacent", "adjacent", "opposite", "opposite"]],
        )
        record_arrays_close(
            from_signals_both(**kwargs).order_records,
            np.array(
                [
                    (0, 0, 1, 1.0, 2.0, 0.0, 0),
                    (1, 1, 0, 1.0, 1.0, 0.0, 0),
                    (2, 1, 1, 1.0, 2.0, 0.0, 0),
                    (3, 1, 2, 1.0, 3.0, 0.0, 0),
                    (4, 2, 0, 1.0, 1.0, 0.0, 1),
                    (5, 2, 1, 1.0, 2.0, 0.0, 0),
                    (6, 2, 2, 1.0, 3.0, 0.0, 1),
                    (7, 3, 1, 1.0, 2.0, 0.0, 0),
                    (8, 3, 2, 1.0, 3.0, 0.0, 0),
                    (9, 4, 1, 1.0, 2.0, 0.0, 1),
                    (10, 4, 2, 1.0, 3.0, 0.0, 1),
                    (11, 5, 1, 1.0, 2.0, 0.0, 0),
                    (12, 5, 2, 1.0, 3.0, 0.0, 1),
                    (13, 6, 1, 1.0, 2.0, 0.0, 1),
                    (14, 6, 2, 1.0, 3.0, 0.0, 0),
                ],
                dtype=order_dt,
            ),
        )

    def test_upon_opposite_entry(self):
        kwargs = dict(
            close=price[:3],
            entries=pd.DataFrame(
                [
                    [True, False, True, False, True, False, True, False, True, False],
                    [False, True, False, True, False, True, False, True, False, True],
                    [True, False, True, False, True, False, True, False, True, False],
                ]
            ),
            exits=pd.DataFrame(
                [
                    [False, True, False, True, False, True, False, True, False, True],
                    [True, False, True, False, True, False, True, False, True, False],
                    [False, True, False, True, False, True, False, True, False, True],
                ]
            ),
            size=1.0,
            upon_opposite_entry=[
                [
                    "ignore",
                    "ignore",
                    "close",
                    "close",
                    "closereduce",
                    "closereduce",
                    "reverse",
                    "reverse",
                    "reversereduce",
                    "reversereduce",
                ]
            ],
        )
        record_arrays_close(
            from_signals_both(**kwargs).order_records,
            np.array(
                [
                    (0, 0, 0, 1.0, 1.0, 0.0, 0),
                    (1, 1, 0, 1.0, 1.0, 0.0, 1),
                    (2, 2, 0, 1.0, 1.0, 0.0, 0),
                    (3, 2, 1, 1.0, 2.0, 0.0, 1),
                    (4, 2, 2, 1.0, 3.0, 0.0, 0),
                    (5, 3, 0, 1.0, 1.0, 0.0, 1),
                    (6, 3, 1, 1.0, 2.0, 0.0, 0),
                    (7, 3, 2, 1.0, 3.0, 0.0, 1),
                    (8, 4, 0, 1.0, 1.0, 0.0, 0),
                    (9, 4, 1, 1.0, 2.0, 0.0, 1),
                    (10, 4, 2, 1.0, 3.0, 0.0, 0),
                    (11, 5, 0, 1.0, 1.0, 0.0, 1),
                    (12, 5, 1, 1.0, 2.0, 0.0, 0),
                    (13, 5, 2, 1.0, 3.0, 0.0, 1),
                    (14, 6, 0, 1.0, 1.0, 0.0, 0),
                    (15, 6, 1, 2.0, 2.0, 0.0, 1),
                    (16, 6, 2, 2.0, 3.0, 0.0, 0),
                    (17, 7, 0, 1.0, 1.0, 0.0, 1),
                    (18, 7, 1, 2.0, 2.0, 0.0, 0),
                    (19, 7, 2, 2.0, 3.0, 0.0, 1),
                    (20, 8, 0, 1.0, 1.0, 0.0, 0),
                    (21, 8, 1, 2.0, 2.0, 0.0, 1),
                    (22, 8, 2, 2.0, 3.0, 0.0, 0),
                    (23, 9, 0, 1.0, 1.0, 0.0, 1),
                    (24, 9, 1, 2.0, 2.0, 0.0, 0),
                    (25, 9, 2, 2.0, 3.0, 0.0, 1),
                ],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_signals_both(**kwargs, accumulate=True).order_records,
            np.array(
                [
                    (0, 0, 0, 1.0, 1.0, 0.0, 0),
                    (1, 0, 2, 1.0, 3.0, 0.0, 0),
                    (2, 1, 0, 1.0, 1.0, 0.0, 1),
                    (3, 1, 2, 1.0, 3.0, 0.0, 1),
                    (4, 2, 0, 1.0, 1.0, 0.0, 0),
                    (5, 2, 1, 1.0, 2.0, 0.0, 1),
                    (6, 2, 2, 1.0, 3.0, 0.0, 0),
                    (7, 3, 0, 1.0, 1.0, 0.0, 1),
                    (8, 3, 1, 1.0, 2.0, 0.0, 0),
                    (9, 3, 2, 1.0, 3.0, 0.0, 1),
                    (10, 4, 0, 1.0, 1.0, 0.0, 0),
                    (11, 4, 1, 1.0, 2.0, 0.0, 1),
                    (12, 4, 2, 1.0, 3.0, 0.0, 0),
                    (13, 5, 0, 1.0, 1.0, 0.0, 1),
                    (14, 5, 1, 1.0, 2.0, 0.0, 0),
                    (15, 5, 2, 1.0, 3.0, 0.0, 1),
                    (16, 6, 0, 1.0, 1.0, 0.0, 0),
                    (17, 6, 1, 2.0, 2.0, 0.0, 1),
                    (18, 6, 2, 2.0, 3.0, 0.0, 0),
                    (19, 7, 0, 1.0, 1.0, 0.0, 1),
                    (20, 7, 1, 2.0, 2.0, 0.0, 0),
                    (21, 7, 2, 2.0, 3.0, 0.0, 1),
                    (22, 8, 0, 1.0, 1.0, 0.0, 0),
                    (23, 8, 1, 1.0, 2.0, 0.0, 1),
                    (24, 8, 2, 1.0, 3.0, 0.0, 0),
                    (25, 9, 0, 1.0, 1.0, 0.0, 1),
                    (26, 9, 1, 1.0, 2.0, 0.0, 0),
                    (27, 9, 2, 1.0, 3.0, 0.0, 1),
                ],
                dtype=order_dt,
            ),
        )

    def test_init_cash(self):
        record_arrays_close(
            from_signals_both(close=price_wide, size=1.0, init_cash=[0.0, 1.0, 100.0]).order_records,
            np.array(
                [
                    (0, 0, 3, 1.0, 4.0, 0.0, 1),
                    (1, 1, 0, 1.0, 1.0, 0.0, 0),
                    (2, 1, 3, 2.0, 4.0, 0.0, 1),
                    (3, 2, 0, 1.0, 1.0, 0.0, 0),
                    (4, 2, 3, 2.0, 4.0, 0.0, 1),
                ],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_signals_longonly(close=price_wide, size=1.0, init_cash=[0.0, 1.0, 100.0]).order_records,
            np.array(
                [
                    (0, 1, 0, 1.0, 1.0, 0.0, 0),
                    (1, 1, 3, 1.0, 4.0, 0.0, 1),
                    (2, 2, 0, 1.0, 1.0, 0.0, 0),
                    (3, 2, 3, 1.0, 4.0, 0.0, 1),
                ],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_signals_shortonly(close=price_wide, size=1.0, init_cash=[0.0, 1.0, 100.0]).order_records,
            np.array(
                [
                    (0, 0, 0, 1.0, 1.0, 0.0, 1),
                    (1, 0, 3, 0.25, 4.0, 0.0, 0),
                    (2, 1, 0, 1.0, 1.0, 0.0, 1),
                    (3, 1, 3, 0.5, 4.0, 0.0, 0),
                    (4, 2, 0, 1.0, 1.0, 0.0, 1),
                    (5, 2, 3, 1.0, 4.0, 0.0, 0),
                ],
                dtype=order_dt,
            ),
        )
        with pytest.raises(Exception):
            _ = from_signals_both(init_cash=np.inf).order_records
        with pytest.raises(Exception):
            _ = from_signals_longonly(init_cash=np.inf).order_records
        with pytest.raises(Exception):
            _ = from_signals_shortonly(init_cash=np.inf).order_records

    def test_group_by(self):
        pf = from_signals_both(close=price_wide, group_by=np.array([0, 0, 1]))
        record_arrays_close(
            pf.order_records,
            np.array(
                [
                    (0, 0, 0, 100.0, 1.0, 0.0, 0),
                    (1, 0, 3, 200.0, 4.0, 0.0, 1),
                    (2, 1, 0, 100.0, 1.0, 0.0, 0),
                    (3, 1, 3, 200.0, 4.0, 0.0, 1),
                    (4, 2, 0, 100.0, 1.0, 0.0, 0),
                    (5, 2, 3, 200.0, 4.0, 0.0, 1),
                ],
                dtype=order_dt,
            ),
        )
        pd.testing.assert_index_equal(pf.wrapper.grouper.group_by, pd.Index([0, 0, 1], dtype="int64"))
        pd.testing.assert_series_equal(
            pf.init_cash, pd.Series([200.0, 100.0], index=pd.Index([0, 1], dtype="int64")).rename("init_cash")
        )
        assert not pf.cash_sharing

    def test_cash_sharing(self):
        pf = from_signals_both(close=price_wide, group_by=np.array([0, 0, 1]), cash_sharing=True)
        record_arrays_close(
            pf.order_records,
            np.array(
                [
                    (0, 0, 0, 100.0, 1.0, 0.0, 0),
                    (1, 0, 3, 200.0, 4.0, 0.0, 1),
                    (2, 2, 0, 100.0, 1.0, 0.0, 0),
                    (3, 2, 3, 200.0, 4.0, 0.0, 1),
                ],
                dtype=order_dt,
            ),
        )
        pd.testing.assert_index_equal(pf.wrapper.grouper.group_by, pd.Index([0, 0, 1], dtype="int64"))
        pd.testing.assert_series_equal(
            pf.init_cash, pd.Series([100.0, 100.0], index=pd.Index([0, 1], dtype="int64")).rename("init_cash")
        )
        assert pf.cash_sharing
        with pytest.raises(Exception):
            _ = pf.regroup(group_by=False)

    def test_call_seq(self):
        pf = from_signals_both(close=price_wide, group_by=np.array([0, 0, 1]), cash_sharing=True)
        record_arrays_close(
            pf.order_records,
            np.array(
                [
                    (0, 0, 0, 100.0, 1.0, 0.0, 0),
                    (1, 0, 3, 200.0, 4.0, 0.0, 1),
                    (2, 2, 0, 100.0, 1.0, 0.0, 0),
                    (3, 2, 3, 200.0, 4.0, 0.0, 1),
                ],
                dtype=order_dt,
            ),
        )
        np.testing.assert_array_equal(
            pf.call_seq.values, np.array([[0, 1, 0], [0, 1, 0], [0, 1, 0], [0, 1, 0], [0, 1, 0]])
        )
        pf = from_signals_both(close=price_wide, group_by=np.array([0, 0, 1]), cash_sharing=True, call_seq="reversed")
        record_arrays_close(
            pf.order_records,
            np.array(
                [
                    (0, 1, 0, 100.0, 1.0, 0.0, 0),
                    (1, 1, 3, 200.0, 4.0, 0.0, 1),
                    (2, 2, 0, 100.0, 1.0, 0.0, 0),
                    (3, 2, 3, 200.0, 4.0, 0.0, 1),
                ],
                dtype=order_dt,
            ),
        )
        np.testing.assert_array_equal(
            pf.call_seq.values, np.array([[1, 0, 0], [1, 0, 0], [1, 0, 0], [1, 0, 0], [1, 0, 0]])
        )
        pf = from_signals_both(
            close=price_wide, group_by=np.array([0, 0, 1]), cash_sharing=True, call_seq="random", seed=seed
        )
        record_arrays_close(
            pf.order_records,
            np.array(
                [
                    (0, 1, 0, 100.0, 1.0, 0.0, 0),
                    (1, 1, 3, 200.0, 4.0, 0.0, 1),
                    (2, 2, 0, 100.0, 1.0, 0.0, 0),
                    (3, 2, 3, 200.0, 4.0, 0.0, 1),
                ],
                dtype=order_dt,
            ),
        )
        np.testing.assert_array_equal(
            pf.call_seq.values, np.array([[1, 0, 0], [0, 1, 0], [1, 0, 0], [1, 0, 0], [1, 0, 0]])
        )
        kwargs = dict(
            close=1.0,
            entries=pd.DataFrame(
                [
                    [False, False, True],
                    [False, True, False],
                    [True, False, False],
                    [False, False, True],
                    [False, True, False],
                ]
            ),
            exits=pd.DataFrame(
                [
                    [False, False, False],
                    [False, False, True],
                    [False, True, False],
                    [True, False, False],
                    [False, False, True],
                ]
            ),
            group_by=np.array([0, 0, 0]),
            cash_sharing=True,
            call_seq="auto",
        )
        pf = from_signals_both(**kwargs)
        record_arrays_close(
            pf.order_records,
            np.array(
                [
                    (0, 2, 0, 100.0, 1.0, 0.0, 0),
                    (1, 2, 1, 200.0, 1.0, 0.0, 1),
                    (2, 1, 1, 200.0, 1.0, 0.0, 0),
                    (3, 1, 2, 200.0, 1.0, 0.0, 1),
                    (4, 0, 2, 200.0, 1.0, 0.0, 0),
                    (5, 0, 3, 200.0, 1.0, 0.0, 1),
                    (6, 2, 3, 200.0, 1.0, 0.0, 0),
                    (7, 2, 4, 200.0, 1.0, 0.0, 1),
                    (8, 1, 4, 200.0, 1.0, 0.0, 0),
                ],
                dtype=order_dt,
            ),
        )
        np.testing.assert_array_equal(
            pf.call_seq.values, np.array([[0, 1, 2], [2, 0, 1], [1, 2, 0], [0, 1, 2], [2, 0, 1]])
        )
        pf = from_signals_longonly(**kwargs)
        record_arrays_close(
            pf.order_records,
            np.array(
                [
                    (0, 2, 0, 100.0, 1.0, 0.0, 0),
                    (1, 2, 1, 100.0, 1.0, 0.0, 1),
                    (2, 1, 1, 100.0, 1.0, 0.0, 0),
                    (3, 1, 2, 100.0, 1.0, 0.0, 1),
                    (4, 0, 2, 100.0, 1.0, 0.0, 0),
                    (5, 0, 3, 100.0, 1.0, 0.0, 1),
                    (6, 2, 3, 100.0, 1.0, 0.0, 0),
                    (7, 2, 4, 100.0, 1.0, 0.0, 1),
                    (8, 1, 4, 100.0, 1.0, 0.0, 0),
                ],
                dtype=order_dt,
            ),
        )
        np.testing.assert_array_equal(
            pf.call_seq.values, np.array([[0, 1, 2], [2, 0, 1], [1, 2, 0], [0, 1, 2], [2, 0, 1]])
        )
        pf = from_signals_shortonly(**kwargs)
        record_arrays_close(
            pf.order_records,
            np.array(
                [
                    (0, 2, 0, 100.0, 1.0, 0.0, 1),
                    (1, 2, 1, 100.0, 1.0, 0.0, 0),
                    (2, 0, 2, 100.0, 1.0, 0.0, 1),
                    (3, 0, 3, 100.0, 1.0, 0.0, 0),
                    (4, 1, 4, 100.0, 1.0, 0.0, 1),
                ],
                dtype=order_dt,
            ),
        )
        np.testing.assert_array_equal(
            pf.call_seq.values, np.array([[2, 0, 1], [1, 0, 2], [0, 1, 2], [2, 1, 0], [1, 0, 2]])
        )
        pf = from_signals_longonly(**kwargs, size=1.0, size_type="percent")
        record_arrays_close(
            pf.order_records,
            np.array(
                [
                    (0, 2, 0, 100.0, 1.0, 0.0, 0),
                    (1, 2, 1, 100.0, 1.0, 0.0, 1),
                    (2, 1, 1, 100.0, 1.0, 0.0, 0),
                    (3, 1, 2, 100.0, 1.0, 0.0, 1),
                    (4, 0, 2, 100.0, 1.0, 0.0, 0),
                    (5, 0, 3, 100.0, 1.0, 0.0, 1),
                    (6, 2, 3, 100.0, 1.0, 0.0, 0),
                    (7, 2, 4, 100.0, 1.0, 0.0, 1),
                    (8, 1, 4, 100.0, 1.0, 0.0, 0),
                ],
                dtype=order_dt,
            ),
        )
        np.testing.assert_array_equal(
            pf.call_seq.values, np.array([[0, 1, 2], [2, 0, 1], [1, 0, 2], [0, 1, 2], [2, 0, 1]])
        )

    def test_sl_stop(self):
        entries = pd.Series([True, False, False, False, False], index=price.index)
        exits = pd.Series([False, False, False, False, False], index=price.index)

        with pytest.raises(Exception):
            _ = from_signals_both(sl_stop=-0.1)

        close = pd.Series([5.0, 4.0, 3.0, 2.0, 1.0], index=price.index)
        open = close + 0.25
        high = close + 0.5
        low = close - 0.5
        record_arrays_close(
            from_signals_longonly(
                close=close, entries=entries, exits=exits, sl_stop=[[np.nan, 0.1, 0.5, np.inf]]
            ).order_records,
            np.array(
                [
                    (0, 0, 0, 20.0, 5.0, 0.0, 0),
                    (1, 1, 0, 20.0, 5.0, 0.0, 0),
                    (2, 1, 1, 20.0, 4.0, 0.0, 1),
                    (3, 2, 0, 20.0, 5.0, 0.0, 0),
                    (4, 2, 3, 20.0, 2.0, 0.0, 1),
                    (5, 3, 0, 20.0, 5.0, 0.0, 0),
                ],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_signals_shortonly(
                close=close, entries=entries, exits=exits, sl_stop=[[np.nan, 0.1, 0.5, np.inf]]
            ).order_records,
            np.array(
                [
                    (0, 0, 0, 20.0, 5.0, 0.0, 1),
                    (1, 1, 0, 20.0, 5.0, 0.0, 1),
                    (2, 2, 0, 20.0, 5.0, 0.0, 1),
                    (3, 3, 0, 20.0, 5.0, 0.0, 1),
                ],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_signals_both(
                close=close, entries=entries, exits=exits, sl_stop=[[np.nan, 0.1, 0.5, np.inf]]
            ).order_records,
            from_signals_longonly(
                close=close, entries=entries, exits=exits, sl_stop=[[np.nan, 0.1, 0.5, np.inf]]
            ).order_records,
        )
        record_arrays_close(
            from_signals_both(
                close=close, entries=exits, exits=entries, sl_stop=[[np.nan, 0.1, 0.5, np.inf]]
            ).order_records,
            from_signals_shortonly(
                close=close, entries=entries, exits=exits, sl_stop=[[np.nan, 0.1, 0.5, np.inf]]
            ).order_records,
        )
        record_arrays_close(
            from_signals_longonly(
                close=close,
                entries=entries,
                exits=exits,
                open=open,
                high=high,
                low=low,
                sl_stop=[[np.nan, 0.1, 0.15, 0.2, np.inf]],
            ).order_records,
            np.array(
                [
                    (0, 0, 0, 20.0, 5.0, 0.0, 0),
                    (1, 1, 0, 20.0, 5.0, 0.0, 0),
                    (2, 1, 1, 20.0, 4.25, 0.0, 1),
                    (3, 2, 0, 20.0, 5.0, 0.0, 0),
                    (4, 2, 1, 20.0, 4.25, 0.0, 1),
                    (5, 3, 0, 20.0, 5.0, 0.0, 0),
                    (6, 3, 1, 20.0, 4.0, 0.0, 1),
                    (7, 4, 0, 20.0, 5.0, 0.0, 0),
                ],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_signals_shortonly(
                close=close,
                entries=entries,
                exits=exits,
                open=open,
                high=high,
                low=low,
                sl_stop=[[np.nan, 0.1, 0.15, 0.2, np.inf]],
            ).order_records,
            np.array(
                [
                    (0, 0, 0, 20.0, 5.0, 0.0, 1),
                    (1, 1, 0, 20.0, 5.0, 0.0, 1),
                    (2, 2, 0, 20.0, 5.0, 0.0, 1),
                    (3, 3, 0, 20.0, 5.0, 0.0, 1),
                    (4, 4, 0, 20.0, 5.0, 0.0, 1),
                ],
                dtype=order_dt,
            ),
        )

        close = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0], index=price.index)
        open = close - 0.25
        high = close + 0.5
        low = close - 0.5
        record_arrays_close(
            from_signals_longonly(
                close=close, entries=entries, exits=exits, sl_stop=[[np.nan, 0.5, 3.0, np.inf]]
            ).order_records,
            np.array(
                [
                    (0, 0, 0, 100.0, 1.0, 0.0, 0),
                    (1, 1, 0, 100.0, 1.0, 0.0, 0),
                    (2, 2, 0, 100.0, 1.0, 0.0, 0),
                    (3, 3, 0, 100.0, 1.0, 0.0, 0),
                ],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_signals_shortonly(
                close=close, entries=entries, exits=exits, sl_stop=[[np.nan, 0.5, 3.0, np.inf]]
            ).order_records,
            np.array(
                [
                    (0, 0, 0, 100.0, 1.0, 0.0, 1),
                    (1, 1, 0, 100.0, 1.0, 0.0, 1),
                    (2, 1, 1, 100.0, 2.0, 0.0, 0),
                    (3, 2, 0, 100.0, 1.0, 0.0, 1),
                    (4, 2, 3, 50.0, 4.0, 0.0, 0),
                    (5, 3, 0, 100.0, 1.0, 0.0, 1),
                ],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_signals_both(
                close=close, entries=entries, exits=exits, sl_stop=[[np.nan, 0.5, 3.0, np.inf]]
            ).order_records,
            from_signals_longonly(
                close=close, entries=entries, exits=exits, sl_stop=[[np.nan, 0.5, 3.0, np.inf]]
            ).order_records,
        )
        record_arrays_close(
            from_signals_both(
                close=close, entries=exits, exits=entries, sl_stop=[[np.nan, 0.5, 3.0, np.inf]]
            ).order_records,
            from_signals_shortonly(
                close=close, entries=entries, exits=exits, sl_stop=[[np.nan, 0.5, 3.0, np.inf]]
            ).order_records,
        )
        record_arrays_close(
            from_signals_longonly(
                close=close,
                entries=entries,
                exits=exits,
                open=open,
                high=high,
                low=low,
                sl_stop=[[np.nan, 0.5, 0.75, 1.0, np.inf]],
            ).order_records,
            np.array(
                [
                    (0, 0, 0, 100.0, 1.0, 0.0, 0),
                    (1, 1, 0, 100.0, 1.0, 0.0, 0),
                    (2, 2, 0, 100.0, 1.0, 0.0, 0),
                    (3, 3, 0, 100.0, 1.0, 0.0, 0),
                    (4, 4, 0, 100.0, 1.0, 0.0, 0),
                ],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_signals_shortonly(
                close=close,
                entries=entries,
                exits=exits,
                open=open,
                high=high,
                low=low,
                sl_stop=[[np.nan, 0.5, 0.75, 1.0, np.inf]],
            ).order_records,
            np.array(
                [
                    (0, 0, 0, 100.0, 1.0, 0.0, 1),
                    (1, 1, 0, 100.0, 1.0, 0.0, 1),
                    (2, 1, 1, 100.0, 1.75, 0.0, 0),
                    (3, 2, 0, 100.0, 1.0, 0.0, 1),
                    (4, 2, 1, 100.0, 1.75, 0.0, 0),
                    (5, 3, 0, 100.0, 1.0, 0.0, 1),
                    (6, 3, 1, 100.0, 2.0, 0.0, 0),
                    (7, 4, 0, 100.0, 1.0, 0.0, 1),
                ],
                dtype=order_dt,
            ),
        )

    def test_ts_stop(self):
        entries = pd.Series([True, False, False, False, False], index=price.index)
        exits = pd.Series([False, False, False, False, False], index=price.index)

        with pytest.raises(Exception):
            _ = from_signals_both(ts_stop=-0.1)

        close = pd.Series([4.0, 5.0, 4.0, 3.0, 2.0], index=price.index)
        open = close + 0.25
        high = close + 0.5
        low = close - 0.5
        record_arrays_close(
            from_signals_longonly(
                close=close, entries=entries, exits=exits, sl_stop=[[np.nan, 0.1, 0.5, np.inf]], sl_trail=True
            ).order_records,
            np.array(
                [
                    (0, 0, 0, 25.0, 4.0, 0.0, 0),
                    (1, 1, 0, 25.0, 4.0, 0.0, 0),
                    (2, 1, 2, 25.0, 4.0, 0.0, 1),
                    (3, 2, 0, 25.0, 4.0, 0.0, 0),
                    (4, 2, 4, 25.0, 2.0, 0.0, 1),
                    (5, 3, 0, 25.0, 4.0, 0.0, 0),
                ],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_signals_shortonly(
                close=close, entries=entries, exits=exits, sl_stop=[[np.nan, 0.1, 0.5, np.inf]], sl_trail=True
            ).order_records,
            np.array(
                [
                    (0, 0, 0, 25.0, 4.0, 0.0, 1),
                    (1, 1, 0, 25.0, 4.0, 0.0, 1),
                    (2, 1, 1, 25.0, 5.0, 0.0, 0),
                    (3, 2, 0, 25.0, 4.0, 0.0, 1),
                    (4, 3, 0, 25.0, 4.0, 0.0, 1),
                ],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_signals_both(
                close=close, entries=entries, exits=exits, sl_stop=[[np.nan, 0.1, 0.5, np.inf]], sl_trail=True
            ).order_records,
            from_signals_longonly(
                close=close, entries=entries, exits=exits, sl_stop=[[np.nan, 0.1, 0.5, np.inf]], sl_trail=True
            ).order_records,
        )
        print("here")
        record_arrays_close(
            from_signals_both(
                close=close, entries=exits, exits=entries, sl_stop=[[np.nan, 0.1, 0.5, np.inf]], sl_trail=True
            ).order_records,
            from_signals_shortonly(
                close=close, entries=entries, exits=exits, sl_stop=[[np.nan, 0.1, 0.5, np.inf]], sl_trail=True
            ).order_records,
        )
        record_arrays_close(
            from_signals_longonly(
                close=close,
                entries=entries,
                exits=exits,
                open=open,
                high=high,
                low=low,
                sl_stop=[[np.nan, 0.15, 0.2, 0.25, np.inf]],
                sl_trail=True,
            ).order_records,
            np.array(
                [
                    (0, 0, 0, 25.0, 4.0, 0.0, 0),
                    (1, 1, 0, 25.0, 4.0, 0.0, 0),
                    (2, 1, 2, 25.0, 4.25, 0.0, 1),
                    (3, 2, 0, 25.0, 4.0, 0.0, 0),
                    (4, 2, 2, 25.0, 4.25, 0.0, 1),
                    (5, 3, 0, 25.0, 4.0, 0.0, 0),
                    (6, 3, 2, 25.0, 4.125, 0.0, 1),
                    (7, 4, 0, 25.0, 4.0, 0.0, 0),
                ],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_signals_shortonly(
                close=close,
                entries=entries,
                exits=exits,
                open=open,
                high=high,
                low=low,
                sl_stop=[[np.nan, 0.15, 0.2, 0.25, np.inf]],
                sl_trail=True,
            ).order_records,
            np.array(
                [
                    (0, 0, 0, 25.0, 4.0, 0.0, 1),
                    (1, 1, 0, 25.0, 4.0, 0.0, 1),
                    (2, 1, 1, 25.0, 5.25, 0.0, 0),
                    (3, 2, 0, 25.0, 4.0, 0.0, 1),
                    (4, 2, 1, 25.0, 5.25, 0.0, 0),
                    (5, 3, 0, 25.0, 4.0, 0.0, 1),
                    (6, 3, 1, 25.0, 5.25, 0.0, 0),
                    (7, 4, 0, 25.0, 4.0, 0.0, 1),
                ],
                dtype=order_dt,
            ),
        )

        close = pd.Series([2.0, 1.0, 2.0, 3.0, 4.0], index=price.index)
        open = close - 0.25
        high = close + 0.5
        low = close - 0.5
        record_arrays_close(
            from_signals_longonly(
                close=close, entries=entries, exits=exits, sl_stop=[[np.nan, 0.5, 3.0, np.inf]], sl_trail=True
            ).order_records,
            np.array(
                [
                    (0, 0, 0, 50.0, 2.0, 0.0, 0),
                    (1, 1, 0, 50.0, 2.0, 0.0, 0),
                    (2, 1, 1, 50.0, 1.0, 0.0, 1),
                    (3, 2, 0, 50.0, 2.0, 0.0, 0),
                    (4, 3, 0, 50.0, 2.0, 0.0, 0),
                ],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_signals_shortonly(
                close=close, entries=entries, exits=exits, sl_stop=[[np.nan, 0.5, 3.0, np.inf]], sl_trail=True
            ).order_records,
            np.array(
                [
                    (0, 0, 0, 50.0, 2.0, 0.0, 1),
                    (1, 1, 0, 50.0, 2.0, 0.0, 1),
                    (2, 1, 2, 50.0, 2.0, 0.0, 0),
                    (3, 2, 0, 50.0, 2.0, 0.0, 1),
                    (4, 2, 4, 50.0, 4.0, 0.0, 0),
                    (5, 3, 0, 50.0, 2.0, 0.0, 1),
                ],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_signals_both(
                close=close, entries=entries, exits=exits, sl_stop=[[np.nan, 0.5, 3.0, np.inf]], sl_trail=True
            ).order_records,
            from_signals_longonly(
                close=close, entries=entries, exits=exits, sl_stop=[[np.nan, 0.5, 3.0, np.inf]], sl_trail=True
            ).order_records,
        )
        record_arrays_close(
            from_signals_both(
                close=close, entries=exits, exits=entries, sl_stop=[[np.nan, 0.5, 3.0, np.inf]], sl_trail=True
            ).order_records,
            from_signals_shortonly(
                close=close, entries=entries, exits=exits, sl_stop=[[np.nan, 0.5, 3.0, np.inf]], sl_trail=True
            ).order_records,
        )
        record_arrays_close(
            from_signals_longonly(
                close=close,
                entries=entries,
                exits=exits,
                open=open,
                high=high,
                low=low,
                sl_stop=[[np.nan, 0.5, 0.75, 1.0, np.inf]],
                sl_trail=True,
            ).order_records,
            np.array(
                [
                    (0, 0, 0, 50.0, 2.0, 0.0, 0),
                    (1, 1, 0, 50.0, 2.0, 0.0, 0),
                    (2, 1, 1, 50.0, 0.75, 0.0, 1),
                    (3, 2, 0, 50.0, 2.0, 0.0, 0),
                    (4, 2, 1, 50.0, 0.5, 0.0, 1),
                    (5, 3, 0, 50.0, 2.0, 0.0, 0),
                    (6, 4, 0, 50.0, 2.0, 0.0, 0),
                ],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_signals_shortonly(
                close=close,
                entries=entries,
                exits=exits,
                open=open,
                high=high,
                low=low,
                sl_stop=[[np.nan, 0.5, 0.75, 1.0, np.inf]],
                sl_trail=True,
            ).order_records,
            np.array(
                [
                    (0, 0, 0, 50.0, 2.0, 0.0, 1),
                    (1, 1, 0, 50.0, 2.0, 0.0, 1),
                    (2, 1, 2, 50.0, 1.75, 0.0, 0),
                    (3, 2, 0, 50.0, 2.0, 0.0, 1),
                    (4, 2, 2, 50.0, 1.75, 0.0, 0),
                    (5, 3, 0, 50.0, 2.0, 0.0, 1),
                    (6, 3, 2, 50.0, 1.75, 0.0, 0),
                    (7, 4, 0, 50.0, 2.0, 0.0, 1),
                ],
                dtype=order_dt,
            ),
        )

    def test_tp_stop(self):
        entries = pd.Series([True, False, False, False, False], index=price.index)
        exits = pd.Series([False, False, False, False, False], index=price.index)

        with pytest.raises(Exception):
            _ = from_signals_both(sl_stop=-0.1)

        close = pd.Series([5.0, 4.0, 3.0, 2.0, 1.0], index=price.index)
        open = close + 0.25
        high = close + 0.5
        low = close - 0.5
        record_arrays_close(
            from_signals_longonly(
                close=close, entries=entries, exits=exits, tp_stop=[[np.nan, 0.1, 0.5, np.inf]]
            ).order_records,
            np.array(
                [
                    (0, 0, 0, 20.0, 5.0, 0.0, 0),
                    (1, 1, 0, 20.0, 5.0, 0.0, 0),
                    (2, 2, 0, 20.0, 5.0, 0.0, 0),
                    (3, 3, 0, 20.0, 5.0, 0.0, 0),
                ],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_signals_shortonly(
                close=close, entries=entries, exits=exits, tp_stop=[[np.nan, 0.1, 0.5, np.inf]]
            ).order_records,
            np.array(
                [
                    (0, 0, 0, 20.0, 5.0, 0.0, 1),
                    (1, 1, 0, 20.0, 5.0, 0.0, 1),
                    (2, 1, 1, 20.0, 4.0, 0.0, 0),
                    (3, 2, 0, 20.0, 5.0, 0.0, 1),
                    (4, 2, 3, 20.0, 2.0, 0.0, 0),
                    (5, 3, 0, 20.0, 5.0, 0.0, 1),
                ],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_signals_both(
                close=close, entries=entries, exits=exits, tp_stop=[[np.nan, 0.1, 0.5, np.inf]]
            ).order_records,
            from_signals_longonly(
                close=close, entries=entries, exits=exits, tp_stop=[[np.nan, 0.1, 0.5, np.inf]]
            ).order_records,
        )
        record_arrays_close(
            from_signals_both(
                close=close, entries=exits, exits=entries, tp_stop=[[np.nan, 0.1, 0.5, np.inf]]
            ).order_records,
            from_signals_shortonly(
                close=close, entries=entries, exits=exits, tp_stop=[[np.nan, 0.1, 0.5, np.inf]]
            ).order_records,
        )
        record_arrays_close(
            from_signals_longonly(
                close=close,
                entries=entries,
                exits=exits,
                open=open,
                high=high,
                low=low,
                tp_stop=[[np.nan, 0.1, 0.15, 0.2, np.inf]],
            ).order_records,
            np.array(
                [
                    (0, 0, 0, 20.0, 5.0, 0.0, 0),
                    (1, 1, 0, 20.0, 5.0, 0.0, 0),
                    (2, 2, 0, 20.0, 5.0, 0.0, 0),
                    (3, 3, 0, 20.0, 5.0, 0.0, 0),
                    (4, 4, 0, 20.0, 5.0, 0.0, 0),
                ],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_signals_shortonly(
                close=close,
                entries=entries,
                exits=exits,
                open=open,
                high=high,
                low=low,
                tp_stop=[[np.nan, 0.1, 0.15, 0.2, np.inf]],
            ).order_records,
            np.array(
                [
                    (0, 0, 0, 20.0, 5.0, 0.0, 1),
                    (1, 1, 0, 20.0, 5.0, 0.0, 1),
                    (2, 1, 1, 20.0, 4.25, 0.0, 0),
                    (3, 2, 0, 20.0, 5.0, 0.0, 1),
                    (4, 2, 1, 20.0, 4.25, 0.0, 0),
                    (5, 3, 0, 20.0, 5.0, 0.0, 1),
                    (6, 3, 1, 20.0, 4.0, 0.0, 0),
                    (7, 4, 0, 20.0, 5.0, 0.0, 1),
                ],
                dtype=order_dt,
            ),
        )

        close = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0], index=price.index)
        open = close - 0.25
        high = close + 0.5
        low = close - 0.5
        record_arrays_close(
            from_signals_longonly(
                close=close, entries=entries, exits=exits, tp_stop=[[np.nan, 0.5, 3.0, np.inf]]
            ).order_records,
            np.array(
                [
                    (0, 0, 0, 100.0, 1.0, 0.0, 0),
                    (1, 1, 0, 100.0, 1.0, 0.0, 0),
                    (2, 1, 1, 100.0, 2.0, 0.0, 1),
                    (3, 2, 0, 100.0, 1.0, 0.0, 0),
                    (4, 2, 3, 100.0, 4.0, 0.0, 1),
                    (5, 3, 0, 100.0, 1.0, 0.0, 0),
                ],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_signals_shortonly(
                close=close, entries=entries, exits=exits, tp_stop=[[np.nan, 0.5, 3.0, np.inf]]
            ).order_records,
            np.array(
                [
                    (0, 0, 0, 100.0, 1.0, 0.0, 1),
                    (1, 1, 0, 100.0, 1.0, 0.0, 1),
                    (2, 2, 0, 100.0, 1.0, 0.0, 1),
                    (3, 3, 0, 100.0, 1.0, 0.0, 1),
                ],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_signals_both(
                close=close, entries=entries, exits=exits, tp_stop=[[np.nan, 0.5, 3.0, np.inf]]
            ).order_records,
            from_signals_longonly(
                close=close, entries=entries, exits=exits, tp_stop=[[np.nan, 0.5, 3.0, np.inf]]
            ).order_records,
        )
        record_arrays_close(
            from_signals_both(
                close=close, entries=exits, exits=entries, tp_stop=[[np.nan, 0.5, 3.0, np.inf]]
            ).order_records,
            from_signals_shortonly(
                close=close, entries=entries, exits=exits, tp_stop=[[np.nan, 0.5, 3.0, np.inf]]
            ).order_records,
        )
        record_arrays_close(
            from_signals_longonly(
                close=close,
                entries=entries,
                exits=exits,
                open=open,
                high=high,
                low=low,
                tp_stop=[[np.nan, 0.5, 0.75, 1.0, np.inf]],
            ).order_records,
            np.array(
                [
                    (0, 0, 0, 100.0, 1.0, 0.0, 0),
                    (1, 1, 0, 100.0, 1.0, 0.0, 0),
                    (2, 1, 1, 100.0, 1.75, 0.0, 1),
                    (3, 2, 0, 100.0, 1.0, 0.0, 0),
                    (4, 2, 1, 100.0, 1.75, 0.0, 1),
                    (5, 3, 0, 100.0, 1.0, 0.0, 0),
                    (6, 3, 1, 100.0, 2.0, 0.0, 1),
                    (7, 4, 0, 100.0, 1.0, 0.0, 0),
                ],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_signals_shortonly(
                close=close,
                entries=entries,
                exits=exits,
                open=open,
                high=high,
                low=low,
                tp_stop=[[np.nan, 0.5, 0.75, 1.0, np.inf]],
            ).order_records,
            np.array(
                [
                    (0, 0, 0, 100.0, 1.0, 0.0, 1),
                    (1, 1, 0, 100.0, 1.0, 0.0, 1),
                    (2, 2, 0, 100.0, 1.0, 0.0, 1),
                    (3, 3, 0, 100.0, 1.0, 0.0, 1),
                    (4, 4, 0, 100.0, 1.0, 0.0, 1),
                ],
                dtype=order_dt,
            ),
        )

    def test_stop_entry_price(self):
        entries = pd.Series([True, False, False, False, False], index=price.index)
        exits = pd.Series([False, False, False, False, False], index=price.index)
        close = pd.Series([5.0, 4.0, 3.0, 2.0, 1.0], index=price.index)
        open = close + 0.25
        high = close + 0.5
        low = close - 0.5

        record_arrays_close(
            from_signals_longonly(
                close=close,
                entries=entries,
                exits=exits,
                open=open,
                high=high,
                low=low,
                sl_stop=[[0.05, 0.5, 0.75]],
                price=1.1 * close,
                val_price=1.05 * close,
                stop_entry_price="val_price",
                stop_exit_price="stoplimit",
                slippage=0.1,
            ).order_records,
            np.array(
                [
                    (0, 0, 0, 16.52892561983471, 6.050000000000001, 0.0, 0),
                    (1, 0, 1, 16.52892561983471, 4.25, 0.0, 1),
                    (2, 1, 0, 16.52892561983471, 6.050000000000001, 0.0, 0),
                    (3, 1, 2, 16.52892561983471, 2.625, 0.0, 1),
                    (4, 2, 0, 16.52892561983471, 6.050000000000001, 0.0, 0),
                    (5, 2, 4, 16.52892561983471, 1.25, 0.0, 1),
                ],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_signals_longonly(
                close=close,
                entries=entries,
                exits=exits,
                open=open,
                high=high,
                low=low,
                sl_stop=[[0.05, 0.5, 0.75]],
                price=1.1 * close,
                val_price=1.05 * close,
                stop_entry_price="price",
                stop_exit_price="stoplimit",
                slippage=0.1,
            ).order_records,
            np.array(
                [
                    (0, 0, 0, 16.52892561983471, 6.050000000000001, 0.0, 0),
                    (1, 0, 1, 16.52892561983471, 4.25, 0.0, 1),
                    (2, 1, 0, 16.52892561983471, 6.050000000000001, 0.0, 0),
                    (3, 1, 2, 16.52892561983471, 2.75, 0.0, 1),
                    (4, 2, 0, 16.52892561983471, 6.050000000000001, 0.0, 0),
                    (5, 2, 4, 16.52892561983471, 1.25, 0.0, 1),
                ],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_signals_longonly(
                close=close,
                entries=entries,
                exits=exits,
                open=open,
                high=high,
                low=low,
                sl_stop=[[0.05, 0.5, 0.75]],
                price=1.1 * close,
                val_price=1.05 * close,
                stop_entry_price="fillprice",
                stop_exit_price="stoplimit",
                slippage=0.1,
            ).order_records,
            np.array(
                [
                    (0, 0, 0, 16.52892561983471, 6.050000000000001, 0.0, 0),
                    (1, 0, 1, 16.52892561983471, 4.25, 0.0, 1),
                    (2, 1, 0, 16.52892561983471, 6.050000000000001, 0.0, 0),
                    (3, 1, 2, 16.52892561983471, 3.0250000000000004, 0.0, 1),
                    (4, 2, 0, 16.52892561983471, 6.050000000000001, 0.0, 0),
                    (5, 2, 3, 16.52892561983471, 1.5125000000000002, 0.0, 1),
                ],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_signals_longonly(
                close=close,
                entries=entries,
                exits=exits,
                open=open,
                high=high,
                low=low,
                sl_stop=[[0.05, 0.5, 0.75]],
                price=1.1 * close,
                val_price=1.05 * close,
                stop_entry_price="close",
                stop_exit_price="stoplimit",
                slippage=0.1,
            ).order_records,
            np.array(
                [
                    (0, 0, 0, 16.52892561983471, 6.050000000000001, 0.0, 0),
                    (1, 0, 1, 16.52892561983471, 4.25, 0.0, 1),
                    (2, 1, 0, 16.52892561983471, 6.050000000000001, 0.0, 0),
                    (3, 1, 2, 16.52892561983471, 2.5, 0.0, 1),
                    (4, 2, 0, 16.52892561983471, 6.050000000000001, 0.0, 0),
                    (5, 2, 4, 16.52892561983471, 1.25, 0.0, 1),
                ],
                dtype=order_dt,
            ),
        )

    @pytest.mark.parametrize("use_callback", [False, True])
    @pytest.mark.parametrize(
        "direction,close,entries,exits,size,kwargs,expected",
        [
            # Bought at 100 and 50 -> average 75, take profit at 82.5
            (
                "longonly",
                [100.0, 50.0, 80.0, 90.0],
                [True, True, False, False],
                False,
                1.0,
                dict(tp_stop=0.1),
                [(0, 1.0, 100.0, 0), (1, 1.0, 50.0, 0), (3, 2.0, 90.0, 1)],
            ),
            # Bought at 100 and 95 -> average 97.5, stop loss at 87.75
            (
                "longonly",
                [100.0, 95.0, 88.0, 87.0],
                [True, True, False, False],
                False,
                1.0,
                dict(sl_stop=0.1),
                [(0, 1.0, 100.0, 0), (1, 1.0, 95.0, 0), (3, 2.0, 87.0, 1)],
            ),
            # Sold short at 100 and 150 -> average 125, take profit at 112.5
            (
                "shortonly",
                [100.0, 150.0, 130.0, 110.0],
                [True, True, False, False],
                False,
                1.0,
                dict(tp_stop=0.1),
                [(0, 1.0, 100.0, 1), (1, 1.0, 150.0, 1), (3, 2.0, 110.0, 0)],
            ),
            # Keep the stop of the first entry -> take profit at 110
            (
                "longonly",
                [100.0, 50.0, 90.0, 111.0],
                [True, True, False, False],
                False,
                1.0,
                dict(tp_stop=0.1, upon_stop_update="keep"),
                [(0, 1.0, 100.0, 0), (1, 1.0, 50.0, 0), (3, 2.0, 111.0, 1)],
            ),
            # Partial close: 3 at 100 and 1 at 60 -> average 90, which selling 2 doesn't change.
            # Buying 2 more at 80 -> average 85, take profit at 93.5
            (
                "longonly",
                [100.0, 60.0, 95.0, 80.0, 93.0, 94.0],
                [True, True, False, True, False, False],
                [False, False, True, False, False, False],
                [3.0, 1.0, 2.0, 2.0, 0.0, 0.0],
                dict(tp_stop=0.1),
                [(0, 3.0, 100.0, 0), (1, 1.0, 60.0, 0), (2, 2.0, 95.0, 1), (3, 2.0, 80.0, 0), (5, 4.0, 94.0, 1)],
            ),
            # Reversal: bought at 100 and 80, reversed to short at 85, sold 1 more at 95 -> average 90,
            # take profit at 81
            (
                "both",
                [100.0, 80.0, 85.0, 95.0, 82.0, 80.0],
                [True, True, False, False, False, False],
                [False, False, True, True, False, False],
                1.0,
                dict(tp_stop=0.1, upon_opposite_entry="reverse"),
                [(0, 1.0, 100.0, 0), (1, 1.0, 80.0, 0), (2, 3.0, 85.0, 1), (3, 1.0, 95.0, 1), (5, 2.0, 80.0, 0)],
            ),
            # Closed by the stop at 90, then bought again at 50 -> the old average is gone, take profit at 55
            (
                "longonly",
                [100.0, 50.0, 90.0, 50.0, 54.0, 56.0],
                [True, True, False, True, False, False],
                False,
                1.0,
                dict(tp_stop=0.1),
                [(0, 1.0, 100.0, 0), (1, 1.0, 50.0, 0), (2, 2.0, 90.0, 1), (3, 1.0, 50.0, 0), (5, 1.0, 56.0, 1)],
            ),
        ],
        ids=["long_tp", "long_sl", "short_tp", "keep", "partial_close", "reversal", "reopen"],
    )
    def test_stop_entry_price_avg_entry(
        self, direction, close, entries, exits, size, kwargs, expected, use_callback, test_engine
    ):
        if use_callback:
            if test_engine == "rust":
                pytest.skip("Rust engine doesn't support callbacks")
            kwargs = dict(adjust_tp_func_nb=njit(lambda c: c.curr_stop), **kwargs)
        order_records = vbt.Portfolio.from_signals(
            pd.Series(close),
            entries,
            exits,
            direction=direction,
            size=size,
            accumulate=True,
            init_cash=10000.0,
            stop_entry_price="avgentryprice",
            engine=test_engine,
            **kwargs,
        ).order_records
        record_arrays_close(
            order_records,
            np.array(
                [(i, 0, idx, sz, px, 0.0, side) for i, (idx, sz, px, side) in enumerate(expected)], dtype=order_dt
            ),
        )

    @pytest.mark.parametrize("call_seq", ["default", "auto"])
    def test_stop_entry_price_avg_entry_cash_sharing(self, call_seq, test_engine):
        # Averages of 75 and 30 plus slippage of 10% -> 82.5 and 33, take profit at 90.75 and 36.3
        close = pd.DataFrame({"a": [100.0, 50.0, 90.0, 91.0, 91.0], "b": [40.0, 20.0, 36.0, 36.0, 37.0]})
        pf = vbt.Portfolio.from_signals(
            close,
            [[True], [True], [False], [False], [False]],
            False,
            size=1.0,
            accumulate=True,
            slippage=0.1,
            tp_stop=0.1,
            stop_entry_price="avgentryprice",
            init_cash=300.0,
            group_by=True,
            cash_sharing=True,
            call_seq=call_seq,
            engine=test_engine,
        )
        records = pf.orders.records.sort_values(["col", "idx"])
        assert records["idx"].tolist() == [0, 1, 3, 0, 1, 4]
        assert records["side"].tolist() == [0, 0, 1, 0, 0, 1]
        np.testing.assert_allclose(records["size"], [1.0, 1.0, 2.0, 1.0, 1.0, 2.0])
        np.testing.assert_allclose(records["price"], [110.0, 55.0, 91.0, 44.0, 22.0, 37.0])

    def test_stop_exit_price(self):
        entries = pd.Series([True, False, False, False, False], index=price.index)
        exits = pd.Series([False, False, False, False, False], index=price.index)
        close = pd.Series([5.0, 4.0, 3.0, 2.0, 1.0], index=price.index)
        open = close + 0.25
        high = close + 0.5
        low = close - 0.5

        record_arrays_close(
            from_signals_longonly(
                close=close,
                entries=entries,
                exits=exits,
                open=open,
                high=high,
                low=low,
                sl_stop=[[0.05, 0.5, 0.75]],
                price=1.1 * close,
                stop_exit_price="stoplimit",
                slippage=0.1,
            ).order_records,
            np.array(
                [
                    (0, 0, 0, 16.528926, 6.05, 0.0, 0),
                    (1, 0, 1, 16.528926, 4.25, 0.0, 1),
                    (2, 1, 0, 16.528926, 6.05, 0.0, 0),
                    (3, 1, 2, 16.528926, 2.5, 0.0, 1),
                    (4, 2, 0, 16.528926, 6.05, 0.0, 0),
                    (5, 2, 4, 16.528926, 1.25, 0.0, 1),
                ],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_signals_longonly(
                close=close,
                entries=entries,
                exits=exits,
                open=open,
                high=high,
                low=low,
                sl_stop=[[0.05, 0.5, 0.75]],
                price=1.1 * close,
                stop_exit_price="stopmarket",
                slippage=0.1,
            ).order_records,
            np.array(
                [
                    (0, 0, 0, 16.528926, 6.05, 0.0, 0),
                    (1, 0, 1, 16.528926, 3.825, 0.0, 1),
                    (2, 1, 0, 16.528926, 6.05, 0.0, 0),
                    (3, 1, 2, 16.528926, 2.25, 0.0, 1),
                    (4, 2, 0, 16.528926, 6.05, 0.0, 0),
                    (5, 2, 4, 16.528926, 1.125, 0.0, 1),
                ],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_signals_longonly(
                close=close,
                entries=entries,
                exits=exits,
                open=open,
                high=high,
                low=low,
                sl_stop=[[0.05, 0.5, 0.75]],
                price=1.1 * close,
                stop_exit_price="close",
                slippage=0.1,
            ).order_records,
            np.array(
                [
                    (0, 0, 0, 16.528926, 6.05, 0.0, 0),
                    (1, 0, 1, 16.528926, 3.6, 0.0, 1),
                    (2, 1, 0, 16.528926, 6.05, 0.0, 0),
                    (3, 1, 2, 16.528926, 2.7, 0.0, 1),
                    (4, 2, 0, 16.528926, 6.05, 0.0, 0),
                    (5, 2, 4, 16.528926, 0.9, 0.0, 1),
                ],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_signals_longonly(
                close=close,
                entries=entries,
                exits=exits,
                open=open,
                high=high,
                low=low,
                sl_stop=[[0.05, 0.5, 0.75]],
                price=1.1 * close,
                stop_exit_price="price",
                slippage=0.1,
            ).order_records,
            np.array(
                [
                    (0, 0, 0, 16.528926, 6.05, 0.0, 0),
                    (1, 0, 1, 16.528926, 3.9600000000000004, 0.0, 1),
                    (2, 1, 0, 16.528926, 6.05, 0.0, 0),
                    (3, 1, 2, 16.528926, 2.97, 0.0, 1),
                    (4, 2, 0, 16.528926, 6.05, 0.0, 0),
                    (5, 2, 4, 16.528926, 0.9900000000000001, 0.0, 1),
                ],
                dtype=order_dt,
            ),
        )

    def test_upon_stop_exit(self):
        entries = pd.Series([True, False, False, False, False], index=price.index)
        exits = pd.Series([False, False, False, False, False], index=price.index)
        close = pd.Series([5.0, 4.0, 3.0, 2.0, 1.0], index=price.index)
        record_arrays_close(
            from_signals_both(
                close=close,
                entries=entries,
                exits=exits,
                size=1,
                sl_stop=0.1,
                upon_stop_exit=[["close", "closereduce", "reverse", "reversereduce"]],
                accumulate=True,
            ).order_records,
            np.array(
                [
                    (0, 0, 0, 1.0, 5.0, 0.0, 0),
                    (1, 0, 1, 1.0, 4.0, 0.0, 1),
                    (2, 1, 0, 1.0, 5.0, 0.0, 0),
                    (3, 1, 1, 1.0, 4.0, 0.0, 1),
                    (4, 2, 0, 1.0, 5.0, 0.0, 0),
                    (5, 2, 1, 2.0, 4.0, 0.0, 1),
                    (6, 3, 0, 1.0, 5.0, 0.0, 0),
                    (7, 3, 1, 1.0, 4.0, 0.0, 1),
                ],
                dtype=order_dt,
            ),
        )
        record_arrays_close(
            from_signals_both(
                close=close,
                entries=entries,
                exits=exits,
                size=1,
                sl_stop=0.1,
                upon_stop_exit=[["close", "closereduce", "reverse", "reversereduce"]],
            ).order_records,
            np.array(
                [
                    (0, 0, 0, 1.0, 5.0, 0.0, 0),
                    (1, 0, 1, 1.0, 4.0, 0.0, 1),
                    (2, 1, 0, 1.0, 5.0, 0.0, 0),
                    (3, 1, 1, 1.0, 4.0, 0.0, 1),
                    (4, 2, 0, 1.0, 5.0, 0.0, 0),
                    (5, 2, 1, 2.0, 4.0, 0.0, 1),
                    (6, 3, 0, 1.0, 5.0, 0.0, 0),
                    (7, 3, 1, 2.0, 4.0, 0.0, 1),
                ],
                dtype=order_dt,
            ),
        )

    def test_upon_stop_update(self):
        entries = pd.Series([True, True, False, False, False], index=price.index)
        exits = pd.Series([False, False, False, False, False], index=price.index)
        close = pd.Series([5.0, 4.0, 3.0, 2.0, 1.0], index=price.index)
        sl_stop = pd.Series([0.4, np.nan, np.nan, np.nan, np.nan])
        record_arrays_close(
            from_signals_longonly(
                close=close,
                entries=entries,
                exits=exits,
                accumulate=True,
                size=1.0,
                sl_stop=sl_stop,
                upon_stop_update=[["keep", "override", "overridenan"]],
            ).order_records,
            np.array(
                [
                    (0, 0, 0, 1.0, 5.0, 0.0, 0),
                    (1, 0, 1, 1.0, 4.0, 0.0, 0),
                    (2, 0, 2, 2.0, 3.0, 0.0, 1),
                    (3, 1, 0, 1.0, 5.0, 0.0, 0),
                    (4, 1, 1, 1.0, 4.0, 0.0, 0),
                    (5, 1, 2, 2.0, 3.0, 0.0, 1),
                    (6, 2, 0, 1.0, 5.0, 0.0, 0),
                    (7, 2, 1, 1.0, 4.0, 0.0, 0),
                ],
                dtype=order_dt,
            ),
        )
        sl_stop = pd.Series([0.4, 0.4, np.nan, np.nan, np.nan])
        record_arrays_close(
            from_signals_longonly(
                close=close,
                entries=entries,
                exits=exits,
                accumulate=True,
                size=1.0,
                sl_stop=sl_stop,
                upon_stop_update=[["keep", "override"]],
            ).order_records,
            np.array(
                [
                    (0, 0, 0, 1.0, 5.0, 0.0, 0),
                    (1, 0, 1, 1.0, 4.0, 0.0, 0),
                    (2, 0, 2, 2.0, 3.0, 0.0, 1),
                    (3, 1, 0, 1.0, 5.0, 0.0, 0),
                    (4, 1, 1, 1.0, 4.0, 0.0, 0),
                    (5, 1, 3, 2.0, 2.0, 0.0, 1),
                ],
                dtype=order_dt,
            ),
        )

    def test_adjust_sl_func(self):
        entries = pd.Series([True, False, False, False, False], index=price.index)
        exits = pd.Series([False, False, False, False, False], index=price.index)
        close = pd.Series([5.0, 4.0, 3.0, 2.0, 1.0], index=price.index)

        @njit
        def adjust_sl_func_nb(c, dur):
            return 0.0 if c.i - c.init_i >= dur else c.curr_stop, c.curr_trail

        record_arrays_close(
            from_signals_longonly(
                close=close,
                entries=entries,
                exits=exits,
                sl_stop=np.inf,
                adjust_sl_func_nb=adjust_sl_func_nb,
                adjust_sl_args=(2,),
            ).order_records,
            np.array([(0, 0, 0, 20.0, 5.0, 0.0, 0), (1, 0, 2, 20.0, 3.0, 0.0, 1)], dtype=order_dt),
        )

    def test_adjust_ts_func(self):
        entries = pd.Series([True, False, False, False, False], index=price.index)
        exits = pd.Series([False, False, False, False, False], index=price.index)
        close = pd.Series([10.0, 11.0, 12.0, 11.0, 10.0], index=price.index)

        @njit
        def adjust_sl_func_nb(c, dur):
            return 0.0 if c.i - c.curr_i >= dur else c.curr_stop, c.curr_trail

        record_arrays_close(
            from_signals_longonly(
                close=close,
                entries=entries,
                exits=exits,
                sl_stop=np.inf,
                adjust_sl_func_nb=adjust_sl_func_nb,
                adjust_sl_args=(2,),
            ).order_records,
            np.array([(0, 0, 0, 10.0, 10.0, 0.0, 0), (1, 0, 4, 10.0, 10.0, 0.0, 1)], dtype=order_dt),
        )

    def test_adjust_tp_func(self):
        entries = pd.Series([True, False, False, False, False], index=price.index)
        exits = pd.Series([False, False, False, False, False], index=price.index)
        close = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0], index=price.index)

        @njit
        def adjust_tp_func_nb(c, dur):
            return 0.0 if c.i - c.init_i >= dur else c.curr_stop

        record_arrays_close(
            from_signals_longonly(
                close=close,
                entries=entries,
                exits=exits,
                tp_stop=np.inf,
                adjust_tp_func_nb=adjust_tp_func_nb,
                adjust_tp_args=(2,),
            ).order_records,
            np.array([(0, 0, 0, 100.0, 1.0, 0.0, 0), (1, 0, 2, 100.0, 3.0, 0.0, 1)], dtype=order_dt),
        )

    def test_max_orders(self):
        _ = from_signals_both(close=price_wide)
        _ = from_signals_both(close=price_wide, max_orders=6)
        with pytest.raises(Exception):
            _ = from_signals_both(close=price_wide, max_orders=5)

    def test_max_logs(self):
        _ = from_signals_both(close=price_wide, log=True)
        _ = from_signals_both(close=price_wide, log=True, max_logs=6)
        with pytest.raises(Exception):
            _ = from_signals_both(close=price_wide, log=True, max_logs=5)


# ############# from_holding ############# #


class TestFromHolding:
    def test_from_holding(self):
        record_arrays_close(
            vbt.Portfolio.from_holding(price).order_records,
            vbt.Portfolio.from_signals(price, True, False, accumulate=False).order_records,
        )


# ############# from_random_signals ############# #


class TestFromRandomSignals:
    def test_from_random_n(self):
        result = vbt.Portfolio.from_random_signals(price, n=2, seed=seed)
        record_arrays_close(
            result.order_records,
            vbt.Portfolio.from_signals(
                price, [True, False, True, False, False], [False, True, False, False, True]
            ).order_records,
        )
        pd.testing.assert_index_equal(result.wrapper.index, price.vbt.wrapper.index)
        pd.testing.assert_index_equal(result.wrapper.columns, price.vbt.wrapper.columns)
        result = vbt.Portfolio.from_random_signals(price, n=[1, 2], seed=seed)
        record_arrays_close(
            result.order_records,
            vbt.Portfolio.from_signals(
                price,
                [[False, True], [True, False], [False, True], [False, False], [False, False]],
                [[False, False], [False, True], [False, False], [False, True], [True, False]],
            ).order_records,
        )
        pd.testing.assert_index_equal(
            result.wrapper.index,
            pd.DatetimeIndex(
                ["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04", "2020-01-05"],
                dtype="datetime64[ns]",
                freq=None,
            ),
        )
        pd.testing.assert_index_equal(result.wrapper.columns, pd.Index([1, 2], dtype="int64", name="randnx_n"))

    def test_from_random_prob(self):
        result = vbt.Portfolio.from_random_signals(price, prob=0.5, seed=seed)
        record_arrays_close(
            result.order_records,
            vbt.Portfolio.from_signals(
                price, [True, False, False, False, False], [False, False, False, False, True]
            ).order_records,
        )
        pd.testing.assert_index_equal(result.wrapper.index, price.vbt.wrapper.index)
        pd.testing.assert_index_equal(result.wrapper.columns, price.vbt.wrapper.columns)
        result = vbt.Portfolio.from_random_signals(price, prob=[0.25, 0.5], seed=seed)
        record_arrays_close(
            result.order_records,
            vbt.Portfolio.from_signals(
                price,
                [[False, True], [False, False], [False, False], [False, False], [True, False]],
                [[False, False], [False, True], [False, False], [False, False], [False, False]],
            ).order_records,
        )
        pd.testing.assert_index_equal(
            result.wrapper.index,
            pd.DatetimeIndex(
                ["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04", "2020-01-05"],
                dtype="datetime64[ns]",
                freq=None,
            ),
        )
        pd.testing.assert_index_equal(
            result.wrapper.columns,
            pd.MultiIndex.from_tuples([(0.25, 0.25), (0.5, 0.5)], names=["rprobnx_entry_prob", "rprobnx_exit_prob"]),
        )


# ############# from_order_func ############# #


@njit
def order_func_nb(c, size):
    _size = nb.get_elem_nb(c, size)
    return nb.order_nb(_size if c.i % 2 == 0 else -_size)


@njit
def log_order_func_nb(c, size):
    _size = nb.get_elem_nb(c, size)
    return nb.order_nb(_size if c.i % 2 == 0 else -_size, log=True)


@njit
def flex_order_func_nb(c, size):
    if c.call_idx < c.group_len:
        _size = nb.get_col_elem_nb(c, c.from_col + c.call_idx, size)
        return c.from_col + c.call_idx, nb.order_nb(_size if c.i % 2 == 0 else -_size)
    return -1, nb.order_nothing_nb()


@njit
def log_flex_order_func_nb(c, size):
    if c.call_idx < c.group_len:
        _size = nb.get_col_elem_nb(c, c.from_col + c.call_idx, size)
        return c.from_col + c.call_idx, nb.order_nb(_size if c.i % 2 == 0 else -_size, log=True)
    return -1, nb.order_nothing_nb()


@njit
def lot_order_func_nb(c):
    return nb.order_nb(np.inf, fixed_fees=1.0, size_granularity=1.0)


class TestFromOrderFunc:
    @pytest.mark.parametrize("test_row_wise", [False, True])
    def test_size_granularity_insufficient_cash(self, test_row_wise):
        # order_nb defaults to min_size=0: cash below one lot must not produce zero-size orders or fees
        pf = vbt.Portfolio.from_order_func(
            pd.Series([30.0, 30.0, 30.0]), lot_order_func_nb, init_cash=100.0, row_wise=test_row_wise
        )
        record_arrays_close(pf.order_records, np.array([(0, 0, 0, 3.0, 30.0, 1.0, 0)], dtype=order_dt))
        np.testing.assert_array_equal(pf.cash().values, np.array([9.0, 9.0, 9.0]))
        assert pf.trades.count() == 1

    @pytest.mark.parametrize("test_row_wise", [False, True])
    @pytest.mark.parametrize("test_flexible", [False, True])
    def test_one_column(self, test_row_wise, test_flexible):
        order_func = flex_order_func_nb if test_flexible else order_func_nb
        pf = vbt.Portfolio.from_order_func(
            price.tolist(), order_func, np.asarray(np.inf), row_wise=test_row_wise, flexible=test_flexible
        )
        record_arrays_close(
            pf.order_records,
            np.array(
                [
                    (0, 0, 0, 100.0, 1.0, 0.0, 0),
                    (1, 0, 1, 200.0, 2.0, 0.0, 1),
                    (2, 0, 2, 133.33333333333334, 3.0, 0.0, 0),
                    (3, 0, 3, 66.66666666666669, 4.0, 0.0, 1),
                    (4, 0, 4, 53.33333333333335, 5.0, 0.0, 0),
                ],
                dtype=order_dt,
            ),
        )
        pf = vbt.Portfolio.from_order_func(
            price, order_func, np.asarray(np.inf), row_wise=test_row_wise, flexible=test_flexible
        )
        record_arrays_close(
            pf.order_records,
            np.array(
                [
                    (0, 0, 0, 100.0, 1.0, 0.0, 0),
                    (1, 0, 1, 200.0, 2.0, 0.0, 1),
                    (2, 0, 2, 133.33333333333334, 3.0, 0.0, 0),
                    (3, 0, 3, 66.66666666666669, 4.0, 0.0, 1),
                    (4, 0, 4, 53.33333333333335, 5.0, 0.0, 0),
                ],
                dtype=order_dt,
            ),
        )
        pd.testing.assert_index_equal(
            pf.wrapper.index, pd.DatetimeIndex(["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04", "2020-01-05"])
        )
        pd.testing.assert_index_equal(pf.wrapper.columns, pd.Index([0], dtype="int64"))
        assert pf.wrapper.ndim == 1
        assert pf.wrapper.freq == day_dt
        assert pf.wrapper.grouper.group_by is None

    @pytest.mark.parametrize("test_row_wise", [False, True])
    @pytest.mark.parametrize("test_flexible", [False, True])
    @pytest.mark.parametrize("test_use_numba", [False, True])
    def test_multiple_columns(self, test_row_wise, test_flexible, test_use_numba):
        order_func = flex_order_func_nb if test_flexible else order_func_nb
        pf = vbt.Portfolio.from_order_func(
            price_wide,
            order_func,
            vbt.Rep("size"),
            broadcast_named_args=dict(size=[0, 1, np.inf]),
            row_wise=test_row_wise,
            flexible=test_flexible,
            use_numba=test_use_numba,
        )
        if test_row_wise:
            record_arrays_close(
                pf.order_records,
                np.array(
                    [
                        (0, 1, 0, 1.0, 1.0, 0.0, 0),
                        (1, 2, 0, 100.0, 1.0, 0.0, 0),
                        (2, 1, 1, 1.0, 2.0, 0.0, 1),
                        (3, 2, 1, 200.0, 2.0, 0.0, 1),
                        (4, 1, 2, 1.0, 3.0, 0.0, 0),
                        (5, 2, 2, 133.33333333333334, 3.0, 0.0, 0),
                        (6, 1, 3, 1.0, 4.0, 0.0, 1),
                        (7, 2, 3, 66.66666666666669, 4.0, 0.0, 1),
                        (8, 1, 4, 1.0, 5.0, 0.0, 0),
                        (9, 2, 4, 53.33333333333335, 5.0, 0.0, 0),
                    ],
                    dtype=order_dt,
                ),
            )
        else:
            record_arrays_close(
                pf.order_records,
                np.array(
                    [
                        (0, 1, 0, 1.0, 1.0, 0.0, 0),
                        (1, 1, 1, 1.0, 2.0, 0.0, 1),
                        (2, 1, 2, 1.0, 3.0, 0.0, 0),
                        (3, 1, 3, 1.0, 4.0, 0.0, 1),
                        (4, 1, 4, 1.0, 5.0, 0.0, 0),
                        (5, 2, 0, 100.0, 1.0, 0.0, 0),
                        (6, 2, 1, 200.0, 2.0, 0.0, 1),
                        (7, 2, 2, 133.33333333333334, 3.0, 0.0, 0),
                        (8, 2, 3, 66.66666666666669, 4.0, 0.0, 1),
                        (9, 2, 4, 53.33333333333335, 5.0, 0.0, 0),
                    ],
                    dtype=order_dt,
                ),
            )
        pd.testing.assert_index_equal(
            pf.wrapper.index, pd.DatetimeIndex(["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04", "2020-01-05"])
        )
        pd.testing.assert_index_equal(pf.wrapper.columns, pd.Index(["a", "b", "c"], dtype="object"))
        assert pf.wrapper.ndim == 2
        assert pf.wrapper.freq == day_dt
        assert pf.wrapper.grouper.group_by is None

    @pytest.mark.parametrize("test_row_wise", [False, True])
    @pytest.mark.parametrize("test_flexible", [False, True])
    def test_group_by(self, test_row_wise, test_flexible):
        order_func = flex_order_func_nb if test_flexible else order_func_nb
        pf = vbt.Portfolio.from_order_func(
            price_wide,
            order_func,
            np.asarray(np.inf),
            group_by=np.array([0, 0, 1]),
            row_wise=test_row_wise,
            flexible=test_flexible,
        )
        if test_row_wise:
            record_arrays_close(
                pf.order_records,
                np.array(
                    [
                        (0, 0, 0, 100.0, 1.0, 0.0, 0),
                        (1, 1, 0, 100.0, 1.0, 0.0, 0),
                        (2, 2, 0, 100.0, 1.0, 0.0, 0),
                        (3, 0, 1, 200.0, 2.0, 0.0, 1),
                        (4, 1, 1, 200.0, 2.0, 0.0, 1),
                        (5, 2, 1, 200.0, 2.0, 0.0, 1),
                        (6, 0, 2, 133.33333333333334, 3.0, 0.0, 0),
                        (7, 1, 2, 133.33333333333334, 3.0, 0.0, 0),
                        (8, 2, 2, 133.33333333333334, 3.0, 0.0, 0),
                        (9, 0, 3, 66.66666666666669, 4.0, 0.0, 1),
                        (10, 1, 3, 66.66666666666669, 4.0, 0.0, 1),
                        (11, 2, 3, 66.66666666666669, 4.0, 0.0, 1),
                        (12, 0, 4, 53.33333333333335, 5.0, 0.0, 0),
                        (13, 1, 4, 53.33333333333335, 5.0, 0.0, 0),
                        (14, 2, 4, 53.33333333333335, 5.0, 0.0, 0),
                    ],
                    dtype=order_dt,
                ),
            )
        else:
            record_arrays_close(
                pf.order_records,
                np.array(
                    [
                        (0, 0, 0, 100.0, 1.0, 0.0, 0),
                        (1, 1, 0, 100.0, 1.0, 0.0, 0),
                        (2, 0, 1, 200.0, 2.0, 0.0, 1),
                        (3, 1, 1, 200.0, 2.0, 0.0, 1),
                        (4, 0, 2, 133.33333333333334, 3.0, 0.0, 0),
                        (5, 1, 2, 133.33333333333334, 3.0, 0.0, 0),
                        (6, 0, 3, 66.66666666666669, 4.0, 0.0, 1),
                        (7, 1, 3, 66.66666666666669, 4.0, 0.0, 1),
                        (8, 0, 4, 53.33333333333335, 5.0, 0.0, 0),
                        (9, 1, 4, 53.33333333333335, 5.0, 0.0, 0),
                        (10, 2, 0, 100.0, 1.0, 0.0, 0),
                        (11, 2, 1, 200.0, 2.0, 0.0, 1),
                        (12, 2, 2, 133.33333333333334, 3.0, 0.0, 0),
                        (13, 2, 3, 66.66666666666669, 4.0, 0.0, 1),
                        (14, 2, 4, 53.33333333333335, 5.0, 0.0, 0),
                    ],
                    dtype=order_dt,
                ),
            )
        pd.testing.assert_index_equal(pf.wrapper.grouper.group_by, pd.Index([0, 0, 1], dtype="int64"))
        pd.testing.assert_series_equal(
            pf.init_cash, pd.Series([200.0, 100.0], index=pd.Index([0, 1], dtype="int64")).rename("init_cash")
        )
        assert not pf.cash_sharing

    @pytest.mark.parametrize("test_row_wise", [False, True])
    @pytest.mark.parametrize("test_flexible", [False, True])
    def test_cash_sharing(self, test_row_wise, test_flexible):
        order_func = flex_order_func_nb if test_flexible else order_func_nb
        pf = vbt.Portfolio.from_order_func(
            price_wide,
            order_func,
            np.asarray(np.inf),
            group_by=np.array([0, 0, 1]),
            cash_sharing=True,
            row_wise=test_row_wise,
            flexible=test_flexible,
        )
        if test_row_wise:
            record_arrays_close(
                pf.order_records,
                np.array(
                    [
                        (0, 0, 0, 100.0, 1.0, 0.0, 0),
                        (1, 2, 0, 100.0, 1.0, 0.0, 0),
                        (2, 0, 1, 200.0, 2.0, 0.0, 1),
                        (3, 2, 1, 200.0, 2.0, 0.0, 1),
                        (4, 0, 2, 133.33333333, 3.0, 0.0, 0),
                        (5, 2, 2, 133.33333333, 3.0, 0.0, 0),
                        (6, 0, 3, 66.66666667, 4.0, 0.0, 1),
                        (7, 2, 3, 66.66666667, 4.0, 0.0, 1),
                        (8, 0, 4, 53.33333333, 5.0, 0.0, 0),
                        (9, 2, 4, 53.33333333, 5.0, 0.0, 0),
                    ],
                    dtype=order_dt,
                ),
            )
        else:
            record_arrays_close(
                pf.order_records,
                np.array(
                    [
                        (0, 0, 0, 100.0, 1.0, 0.0, 0),
                        (1, 0, 1, 200.0, 2.0, 0.0, 1),
                        (2, 0, 2, 133.33333333, 3.0, 0.0, 0),
                        (3, 0, 3, 66.66666667, 4.0, 0.0, 1),
                        (4, 0, 4, 53.33333333, 5.0, 0.0, 0),
                        (5, 2, 0, 100.0, 1.0, 0.0, 0),
                        (6, 2, 1, 200.0, 2.0, 0.0, 1),
                        (7, 2, 2, 133.33333333, 3.0, 0.0, 0),
                        (8, 2, 3, 66.66666667, 4.0, 0.0, 1),
                        (9, 2, 4, 53.33333333, 5.0, 0.0, 0),
                    ],
                    dtype=order_dt,
                ),
            )
        pd.testing.assert_index_equal(pf.wrapper.grouper.group_by, pd.Index([0, 0, 1], dtype="int64"))
        pd.testing.assert_series_equal(
            pf.init_cash, pd.Series([100.0, 100.0], index=pd.Index([0, 1], dtype="int64")).rename("init_cash")
        )
        assert pf.cash_sharing

    @pytest.mark.parametrize(
        "test_row_wise",
        [False, True],
    )
    def test_call_seq(self, test_row_wise):
        pf = vbt.Portfolio.from_order_func(
            price_wide,
            order_func_nb,
            np.asarray(np.inf),
            group_by=np.array([0, 0, 1]),
            cash_sharing=True,
            row_wise=test_row_wise,
        )
        if test_row_wise:
            record_arrays_close(
                pf.order_records,
                np.array(
                    [
                        (0, 0, 0, 100.0, 1.0, 0.0, 0),
                        (1, 2, 0, 100.0, 1.0, 0.0, 0),
                        (2, 0, 1, 200.0, 2.0, 0.0, 1),
                        (3, 2, 1, 200.0, 2.0, 0.0, 1),
                        (4, 0, 2, 133.33333333, 3.0, 0.0, 0),
                        (5, 2, 2, 133.33333333, 3.0, 0.0, 0),
                        (6, 0, 3, 66.66666667, 4.0, 0.0, 1),
                        (7, 2, 3, 66.66666667, 4.0, 0.0, 1),
                        (8, 0, 4, 53.33333333, 5.0, 0.0, 0),
                        (9, 2, 4, 53.33333333, 5.0, 0.0, 0),
                    ],
                    dtype=order_dt,
                ),
            )
        else:
            record_arrays_close(
                pf.order_records,
                np.array(
                    [
                        (0, 0, 0, 100.0, 1.0, 0.0, 0),
                        (1, 0, 1, 200.0, 2.0, 0.0, 1),
                        (2, 0, 2, 133.33333333, 3.0, 0.0, 0),
                        (3, 0, 3, 66.66666667, 4.0, 0.0, 1),
                        (4, 0, 4, 53.33333333, 5.0, 0.0, 0),
                        (5, 2, 0, 100.0, 1.0, 0.0, 0),
                        (6, 2, 1, 200.0, 2.0, 0.0, 1),
                        (7, 2, 2, 133.33333333, 3.0, 0.0, 0),
                        (8, 2, 3, 66.66666667, 4.0, 0.0, 1),
                        (9, 2, 4, 53.33333333, 5.0, 0.0, 0),
                    ],
                    dtype=order_dt,
                ),
            )
        np.testing.assert_array_equal(
            pf.call_seq.values, np.array([[0, 1, 0], [0, 1, 0], [0, 1, 0], [0, 1, 0], [0, 1, 0]])
        )
        pf = vbt.Portfolio.from_order_func(
            price_wide,
            order_func_nb,
            np.asarray(np.inf),
            group_by=np.array([0, 0, 1]),
            cash_sharing=True,
            call_seq="reversed",
            row_wise=test_row_wise,
        )
        if test_row_wise:
            record_arrays_close(
                pf.order_records,
                np.array(
                    [
                        (0, 1, 0, 100.0, 1.0, 0.0, 0),
                        (1, 2, 0, 100.0, 1.0, 0.0, 0),
                        (2, 1, 1, 200.0, 2.0, 0.0, 1),
                        (3, 2, 1, 200.0, 2.0, 0.0, 1),
                        (4, 1, 2, 133.33333333, 3.0, 0.0, 0),
                        (5, 2, 2, 133.33333333, 3.0, 0.0, 0),
                        (6, 1, 3, 66.66666667, 4.0, 0.0, 1),
                        (7, 2, 3, 66.66666667, 4.0, 0.0, 1),
                        (8, 1, 4, 53.33333333, 5.0, 0.0, 0),
                        (9, 2, 4, 53.33333333, 5.0, 0.0, 0),
                    ],
                    dtype=order_dt,
                ),
            )
        else:
            record_arrays_close(
                pf.order_records,
                np.array(
                    [
                        (0, 1, 0, 100.0, 1.0, 0.0, 0),
                        (1, 1, 1, 200.0, 2.0, 0.0, 1),
                        (2, 1, 2, 133.33333333, 3.0, 0.0, 0),
                        (3, 1, 3, 66.66666667, 4.0, 0.0, 1),
                        (4, 1, 4, 53.33333333, 5.0, 0.0, 0),
                        (5, 2, 0, 100.0, 1.0, 0.0, 0),
                        (6, 2, 1, 200.0, 2.0, 0.0, 1),
                        (7, 2, 2, 133.33333333, 3.0, 0.0, 0),
                        (8, 2, 3, 66.66666667, 4.0, 0.0, 1),
                        (9, 2, 4, 53.33333333, 5.0, 0.0, 0),
                    ],
                    dtype=order_dt,
                ),
            )
        np.testing.assert_array_equal(
            pf.call_seq.values, np.array([[1, 0, 0], [1, 0, 0], [1, 0, 0], [1, 0, 0], [1, 0, 0]])
        )
        pf = vbt.Portfolio.from_order_func(
            price_wide,
            order_func_nb,
            np.asarray(np.inf),
            group_by=np.array([0, 0, 1]),
            cash_sharing=True,
            call_seq="random",
            seed=seed,
            row_wise=test_row_wise,
        )
        if test_row_wise:
            record_arrays_close(
                pf.order_records,
                np.array(
                    [
                        (0, 1, 0, 100.0, 1.0, 0.0, 0),
                        (1, 2, 0, 100.0, 1.0, 0.0, 0),
                        (2, 1, 1, 200.0, 2.0, 0.0, 1),
                        (3, 2, 1, 200.0, 2.0, 0.0, 1),
                        (4, 1, 2, 133.33333333, 3.0, 0.0, 0),
                        (5, 2, 2, 133.33333333, 3.0, 0.0, 0),
                        (6, 1, 3, 66.66666667, 4.0, 0.0, 1),
                        (7, 2, 3, 66.66666667, 4.0, 0.0, 1),
                        (8, 1, 4, 53.33333333, 5.0, 0.0, 0),
                        (9, 2, 4, 53.33333333, 5.0, 0.0, 0),
                    ],
                    dtype=order_dt,
                ),
            )
        else:
            record_arrays_close(
                pf.order_records,
                np.array(
                    [
                        (0, 1, 0, 100.0, 1.0, 0.0, 0),
                        (1, 1, 1, 200.0, 2.0, 0.0, 1),
                        (2, 1, 2, 133.33333333, 3.0, 0.0, 0),
                        (3, 1, 3, 66.66666667, 4.0, 0.0, 1),
                        (4, 1, 4, 53.33333333, 5.0, 0.0, 0),
                        (5, 2, 0, 100.0, 1.0, 0.0, 0),
                        (6, 2, 1, 200.0, 2.0, 0.0, 1),
                        (7, 2, 2, 133.33333333, 3.0, 0.0, 0),
                        (8, 2, 3, 66.66666667, 4.0, 0.0, 1),
                        (9, 2, 4, 53.33333333, 5.0, 0.0, 0),
                    ],
                    dtype=order_dt,
                ),
            )
        np.testing.assert_array_equal(
            pf.call_seq.values, np.array([[1, 0, 0], [0, 1, 0], [1, 0, 0], [1, 0, 0], [1, 0, 0]])
        )
        with pytest.raises(Exception):
            _ = vbt.Portfolio.from_order_func(
                price_wide,
                order_func_nb,
                np.asarray(np.inf),
                group_by=np.array([0, 0, 1]),
                cash_sharing=True,
                call_seq="auto",
                row_wise=test_row_wise,
            )

        target_hold_value = pd.DataFrame(
            {"a": [0.0, 70.0, 30.0, 0.0, 70.0], "b": [30.0, 0.0, 70.0, 30.0, 30.0], "c": [70.0, 30.0, 0.0, 70.0, 0.0]},
            index=price.index,
        )

        @njit
        def pre_segment_func_nb(c, target_hold_value):
            order_size = np.copy(target_hold_value[c.i, c.from_col : c.to_col])
            order_size_type = np.full(c.group_len, SizeType.TargetValue)
            direction = np.full(c.group_len, Direction.Both)
            order_value_out = np.empty(c.group_len, dtype=np.float64)
            c.last_val_price[c.from_col : c.to_col] = c.close[c.i, c.from_col : c.to_col]
            nb.sort_call_seq_nb(c, order_size, order_size_type, direction, order_value_out)
            return order_size, order_size_type, direction

        @njit
        def pct_order_func_nb(c, order_size, order_size_type, direction):
            col_i = c.call_seq_now[c.call_idx]
            return nb.order_nb(
                order_size[col_i], c.close[c.i, col_i], size_type=order_size_type[col_i], direction=direction[col_i]
            )

        pf = vbt.Portfolio.from_order_func(
            price_wide * 0 + 1,
            pct_order_func_nb,
            group_by=np.array([0, 0, 0]),
            cash_sharing=True,
            pre_segment_func_nb=pre_segment_func_nb,
            pre_segment_args=(target_hold_value.values,),
            row_wise=test_row_wise,
        )
        np.testing.assert_array_equal(
            pf.call_seq.values, np.array([[0, 1, 2], [2, 1, 0], [0, 2, 1], [1, 0, 2], [2, 1, 0]])
        )
        pd.testing.assert_frame_equal(pf.asset_value(group_by=False), target_hold_value)

    @pytest.mark.parametrize("test_row_wise", [False, True])
    @pytest.mark.parametrize("test_flexible", [False, True])
    def test_target_value(self, test_row_wise, test_flexible):
        @njit
        def target_val_pre_segment_func_nb(c, val_price):
            c.last_val_price[c.from_col : c.to_col] = val_price[c.i]
            return ()

        if test_flexible:

            @njit
            def target_val_order_func_nb(c):
                col = c.from_col + c.call_idx
                if c.call_idx < c.group_len:
                    return col, nb.order_nb(50.0, nb.get_col_elem_nb(c, col, c.close), size_type=SizeType.TargetValue)
                return -1, nb.order_nothing_nb()

        else:

            @njit
            def target_val_order_func_nb(c):
                return nb.order_nb(50.0, nb.get_elem_nb(c, c.close), size_type=SizeType.TargetValue)

        pf = vbt.Portfolio.from_order_func(
            price.iloc[1:], target_val_order_func_nb, row_wise=test_row_wise, flexible=test_flexible
        )
        if test_row_wise:
            record_arrays_close(
                pf.order_records,
                np.array(
                    [
                        (0, 0, 1, 25.0, 3.0, 0.0, 0),
                        (1, 0, 2, 8.333333333333332, 4.0, 0.0, 1),
                        (2, 0, 3, 4.166666666666668, 5.0, 0.0, 1),
                    ],
                    dtype=order_dt,
                ),
            )
        else:
            record_arrays_close(
                pf.order_records,
                np.array(
                    [
                        (0, 0, 1, 25.0, 3.0, 0.0, 0),
                        (1, 0, 2, 8.333333333333332, 4.0, 0.0, 1),
                        (2, 0, 3, 4.166666666666668, 5.0, 0.0, 1),
                    ],
                    dtype=order_dt,
                ),
            )
        pf = vbt.Portfolio.from_order_func(
            price.iloc[1:],
            target_val_order_func_nb,
            pre_segment_func_nb=target_val_pre_segment_func_nb,
            pre_segment_args=(price.iloc[:-1].values,),
            row_wise=test_row_wise,
            flexible=test_flexible,
        )
        if test_row_wise:
            record_arrays_close(
                pf.order_records,
                np.array(
                    [
                        (0, 0, 0, 50.0, 2.0, 0.0, 0),
                        (1, 0, 1, 25.0, 3.0, 0.0, 1),
                        (2, 0, 2, 8.333333333333332, 4.0, 0.0, 1),
                        (3, 0, 3, 4.166666666666668, 5.0, 0.0, 1),
                    ],
                    dtype=order_dt,
                ),
            )
        else:
            record_arrays_close(
                pf.order_records,
                np.array(
                    [
                        (0, 0, 0, 50.0, 2.0, 0.0, 0),
                        (1, 0, 1, 25.0, 3.0, 0.0, 1),
                        (2, 0, 2, 8.333333333333332, 4.0, 0.0, 1),
                        (3, 0, 3, 4.166666666666668, 5.0, 0.0, 1),
                    ],
                    dtype=order_dt,
                ),
            )

    @pytest.mark.parametrize("test_row_wise", [False, True])
    @pytest.mark.parametrize("test_flexible", [False, True])
    def test_target_percent(self, test_row_wise, test_flexible):
        @njit
        def target_pct_pre_segment_func_nb(c, val_price):
            c.last_val_price[c.from_col : c.to_col] = val_price[c.i]
            return ()

        if test_flexible:

            @njit
            def target_pct_order_func_nb(c):
                col = c.from_col + c.call_idx
                if c.call_idx < c.group_len:
                    return col, nb.order_nb(0.5, nb.get_col_elem_nb(c, col, c.close), size_type=SizeType.TargetPercent)
                return -1, nb.order_nothing_nb()

        else:

            @njit
            def target_pct_order_func_nb(c):
                return nb.order_nb(0.5, nb.get_elem_nb(c, c.close), size_type=SizeType.TargetPercent)

        pf = vbt.Portfolio.from_order_func(
            price.iloc[1:], target_pct_order_func_nb, row_wise=test_row_wise, flexible=test_flexible
        )
        if test_row_wise:
            record_arrays_close(
                pf.order_records,
                np.array(
                    [
                        (0, 0, 1, 25.0, 3.0, 0.0, 0),
                        (1, 0, 2, 8.333333333333332, 4.0, 0.0, 1),
                        (2, 0, 3, 1.0416666666666679, 5.0, 0.0, 1),
                    ],
                    dtype=order_dt,
                ),
            )
        else:
            record_arrays_close(
                pf.order_records,
                np.array(
                    [
                        (0, 0, 1, 25.0, 3.0, 0.0, 0),
                        (1, 0, 2, 8.333333333333332, 4.0, 0.0, 1),
                        (2, 0, 3, 1.0416666666666679, 5.0, 0.0, 1),
                    ],
                    dtype=order_dt,
                ),
            )
        pf = vbt.Portfolio.from_order_func(
            price.iloc[1:],
            target_pct_order_func_nb,
            pre_segment_func_nb=target_pct_pre_segment_func_nb,
            pre_segment_args=(price.iloc[:-1].values,),
            row_wise=test_row_wise,
            flexible=test_flexible,
        )
        if test_row_wise:
            record_arrays_close(
                pf.order_records,
                np.array(
                    [(0, 0, 0, 50.0, 2.0, 0.0, 0), (1, 0, 1, 25.0, 3.0, 0.0, 1), (2, 0, 3, 3.125, 5.0, 0.0, 1)],
                    dtype=order_dt,
                ),
            )
        else:
            record_arrays_close(
                pf.order_records,
                np.array(
                    [(0, 0, 0, 50.0, 2.0, 0.0, 0), (1, 0, 1, 25.0, 3.0, 0.0, 1), (2, 0, 3, 3.125, 5.0, 0.0, 1)],
                    dtype=order_dt,
                ),
            )

    @pytest.mark.parametrize("test_row_wise", [False, True])
    @pytest.mark.parametrize("test_flexible", [False, True])
    def test_update_value(self, test_row_wise, test_flexible):
        if test_flexible:

            @njit
            def order_func_nb(c):
                col = c.from_col + c.call_idx
                if c.call_idx < c.group_len:
                    return col, nb.order_nb(
                        np.inf if c.i % 2 == 0 else -np.inf,
                        nb.get_col_elem_nb(c, col, c.close),
                        fees=0.01,
                        fixed_fees=1.0,
                        slippage=0.01,
                    )
                return -1, nb.order_nothing_nb()

        else:

            @njit
            def order_func_nb(c):
                return nb.order_nb(
                    np.inf if c.i % 2 == 0 else -np.inf,
                    nb.get_elem_nb(c, c.close),
                    fees=0.01,
                    fixed_fees=1.0,
                    slippage=0.01,
                )

        @njit
        def post_order_func_nb(c, value_before, value_now):
            value_before[c.i, c.col] = c.value_before
            value_now[c.i, c.col] = c.value_now

        value_before = np.empty_like(price.values[:, None])
        value_now = np.empty_like(price.values[:, None])

        _ = vbt.Portfolio.from_order_func(
            price,
            order_func_nb,
            post_order_func_nb=post_order_func_nb,
            post_order_args=(value_before, value_now),
            row_wise=test_row_wise,
            update_value=False,
            flexible=test_flexible,
        )

        np.testing.assert_array_equal(value_before, value_now)

        _ = vbt.Portfolio.from_order_func(
            price,
            order_func_nb,
            post_order_func_nb=post_order_func_nb,
            post_order_args=(value_before, value_now),
            row_wise=test_row_wise,
            update_value=True,
            flexible=test_flexible,
        )

        np.testing.assert_array_equal(
            value_before,
            np.array([[100.0], [97.04930889128518], [185.46988117104038], [82.47853456223025], [104.65775576218027]]),
        )
        np.testing.assert_array_equal(
            value_now,
            np.array(
                [
                    [98.01980198019803],
                    [187.36243097890815],
                    [83.30331990785257],
                    [105.72569204546781],
                    [73.54075125567473],
                ]
            ),
        )

    @pytest.mark.parametrize("test_row_wise", [False, True])
    @pytest.mark.parametrize("test_flexible", [False, True])
    def test_states(self, test_row_wise, test_flexible):
        close = np.array([[1, 1, 1], [np.nan, 2, 2], [3, np.nan, 3], [4, 4, np.nan], [5, 5, 5]])
        size = np.array([[1, 1, 1], [-1, -1, -1], [1, 1, 1], [-1, -1, -1], [1, 1, 1]])
        value_arr1 = np.empty((size.shape[0], 2), dtype=np.float64)
        value_arr2 = np.empty(size.shape, dtype=np.float64)
        value_arr3 = np.empty(size.shape, dtype=np.float64)
        return_arr1 = np.empty((size.shape[0], 2), dtype=np.float64)
        return_arr2 = np.empty(size.shape, dtype=np.float64)
        return_arr3 = np.empty(size.shape, dtype=np.float64)
        pos_record_arr1 = np.empty(size.shape, dtype=trade_dt)
        pos_record_arr2 = np.empty(size.shape, dtype=trade_dt)
        pos_record_arr3 = np.empty(size.shape, dtype=trade_dt)

        def pre_segment_func_nb(c):
            value_arr1[c.i, c.group] = c.last_value[c.group]
            return_arr1[c.i, c.group] = c.last_return[c.group]
            for col in range(c.from_col, c.to_col):
                pos_record_arr1[c.i, col] = c.last_pos_record[col]
            if c.i > 0:
                c.last_val_price[c.from_col : c.to_col] = c.last_val_price[c.from_col : c.to_col] + 0.5
            return ()

        if test_flexible:

            def order_func_nb(c):
                col = c.from_col + c.call_idx
                if c.call_idx < c.group_len:
                    value_arr2[c.i, col] = c.last_value[c.group]
                    return_arr2[c.i, col] = c.last_return[c.group]
                    pos_record_arr2[c.i, col] = c.last_pos_record[col]
                    return col, nb.order_nb(size[c.i, col], fixed_fees=1.0)
                return -1, nb.order_nothing_nb()

        else:

            def order_func_nb(c):
                value_arr2[c.i, c.col] = c.value_now
                return_arr2[c.i, c.col] = c.return_now
                pos_record_arr2[c.i, c.col] = c.pos_record_now
                return nb.order_nb(size[c.i, c.col], fixed_fees=1.0)

        def post_order_func_nb(c):
            value_arr3[c.i, c.col] = c.value_now
            return_arr3[c.i, c.col] = c.return_now
            pos_record_arr3[c.i, c.col] = c.pos_record_now

        _ = vbt.Portfolio.from_order_func(
            close,
            order_func_nb,
            pre_segment_func_nb=pre_segment_func_nb,
            post_order_func_nb=post_order_func_nb,
            use_numba=False,
            row_wise=test_row_wise,
            update_value=True,
            ffill_val_price=True,
            group_by=[0, 0, 1],
            cash_sharing=True,
            flexible=test_flexible,
        )

        np.testing.assert_array_equal(
            value_arr1, np.array([[100.0, 100.0], [98.0, 99.0], [98.5, 99.0], [99.0, 98.0], [99.0, 98.5]])
        )
        np.testing.assert_array_equal(
            value_arr2,
            np.array(
                [[100.0, 99.0, 100.0], [99.0, 99.0, 99.5], [99.0, 99.0, 99.0], [100.0, 100.0, 98.5], [99.0, 98.5, 99.0]]
            ),
        )
        np.testing.assert_array_equal(
            value_arr3,
            np.array(
                [[99.0, 98.0, 99.0], [99.0, 98.5, 99.0], [99.0, 99.0, 98.0], [100.0, 99.0, 98.5], [98.5, 97.0, 99.0]]
            ),
        )
        np.testing.assert_array_equal(
            return_arr1,
            np.array(
                [
                    [np.nan, np.nan],
                    [-0.02, -0.01],
                    [0.00510204081632653, 0.0],
                    [0.005076142131979695, -0.010101010101010102],
                    [0.0, 0.00510204081632653],
                ]
            ),
        )
        np.testing.assert_array_equal(
            return_arr2,
            np.array(
                [
                    [0.0, -0.01, 0.0],
                    [-0.01, -0.01, -0.005],
                    [0.01020408163265306, 0.01020408163265306, 0.0],
                    [0.015228426395939087, 0.015228426395939087, -0.005050505050505051],
                    [0.0, -0.005050505050505051, 0.01020408163265306],
                ]
            ),
        )
        np.testing.assert_array_equal(
            return_arr3,
            np.array(
                [
                    [-0.01, -0.02, -0.01],
                    [-0.01, -0.015, -0.01],
                    [0.01020408163265306, 0.01020408163265306, -0.010101010101010102],
                    [0.015228426395939087, 0.005076142131979695, -0.005050505050505051],
                    [-0.005050505050505051, -0.020202020202020204, 0.01020408163265306],
                ]
            ),
        )
        record_arrays_close(
            pos_record_arr1.flatten()[3:],
            np.array(
                [
                    (0, 0, 1.0, 0, 1.0, 1.0, -1, np.nan, 0.0, -1.0, -1.0, 0, 0, 0),
                    (0, 1, 1.0, 0, 1.0, 1.0, -1, np.nan, 0.0, -1.0, -1.0, 0, 0, 0),
                    (0, 2, 1.0, 0, 1.0, 1.0, -1, np.nan, 0.0, -1.0, -1.0, 0, 0, 0),
                    (0, 0, 1.0, 0, 1.0, 1.0, -1, np.nan, 0.0, -0.5, -0.5, 0, 0, 0),
                    (0, 1, 1.0, 0, 1.0, 1.0, 1, 2.0, 1.0, -1.0, -1.0, 0, 1, 0),
                    (0, 2, 1.0, 0, 1.0, 1.0, 1, 2.0, 1.0, -1.0, -1.0, 0, 1, 0),
                    (0, 0, 2.0, 0, 2.0, 2.0, -1, np.nan, 0.0, 0.0, 0.0, 0, 0, 0),
                    (0, 1, 1.0, 0, 1.0, 1.0, 1, 2.0, 1.0, -1.0, -1.0, 0, 1, 0),
                    (1, 2, 1.0, 2, 3.0, 1.0, -1, np.nan, 0.0, -1.0, -0.3333333333333333, 0, 0, 1),
                    (0, 0, 2.0, 0, 2.0, 2.0, -1, 4.0, 1.0, 1.0, 0.25, 0, 0, 0),
                    (1, 1, 1.0, 3, 4.0, 1.0, -1, np.nan, 0.0, -1.0, -0.25, 1, 0, 1),
                    (1, 2, 1.0, 2, 3.0, 1.0, -1, np.nan, 0.0, -0.5, -0.16666666666666666, 0, 0, 1),
                ],
                dtype=trade_dt,
            ),
        )
        record_arrays_close(
            pos_record_arr2.flatten()[3:],
            np.array(
                [
                    (0, 0, 1.0, 0, 1.0, 1.0, -1, np.nan, 0.0, -0.5, -0.5, 0, 0, 0),
                    (0, 1, 1.0, 0, 1.0, 1.0, -1, np.nan, 0.0, -0.5, -0.5, 0, 0, 0),
                    (0, 2, 1.0, 0, 1.0, 1.0, -1, np.nan, 0.0, -0.5, -0.5, 0, 0, 0),
                    (0, 0, 1.0, 0, 1.0, 1.0, -1, np.nan, 0.0, 0.0, 0.0, 0, 0, 0),
                    (0, 1, 1.0, 0, 1.0, 1.0, 1, 2.0, 1.0, -1.0, -1.0, 0, 1, 0),
                    (0, 2, 1.0, 0, 1.0, 1.0, 1, 2.0, 1.0, -1.0, -1.0, 0, 1, 0),
                    (0, 0, 2.0, 0, 2.0, 2.0, -1, np.nan, 0.0, 1.0, 0.25, 0, 0, 0),
                    (0, 1, 1.0, 0, 1.0, 1.0, 1, 2.0, 1.0, -1.0, -1.0, 0, 1, 0),
                    (1, 2, 1.0, 2, 3.0, 1.0, -1, np.nan, 0.0, -0.5, -0.16666666666666666, 0, 0, 1),
                    (0, 0, 2.0, 0, 2.0, 2.0, -1, 4.0, 1.0, 1.5, 0.375, 0, 0, 0),
                    (1, 1, 1.0, 3, 4.0, 1.0, -1, np.nan, 0.0, -1.5, -0.375, 1, 0, 1),
                    (1, 2, 1.0, 2, 3.0, 1.0, -1, np.nan, 0.0, 0.0, 0.0, 0, 0, 1),
                ],
                dtype=trade_dt,
            ),
        )
        record_arrays_close(
            pos_record_arr3.flatten(),
            np.array(
                [
                    (0, 0, 1.0, 0, 1.0, 1.0, -1, np.nan, 0.0, -1.0, -1.0, 0, 0, 0),
                    (0, 1, 1.0, 0, 1.0, 1.0, -1, np.nan, 0.0, -1.0, -1.0, 0, 0, 0),
                    (0, 2, 1.0, 0, 1.0, 1.0, -1, np.nan, 0.0, -1.0, -1.0, 0, 0, 0),
                    (0, 0, 1.0, 0, 1.0, 1.0, -1, np.nan, 0.0, -0.5, -0.5, 0, 0, 0),
                    (0, 1, 1.0, 0, 1.0, 1.0, 1, 2.0, 1.0, -1.0, -1.0, 0, 1, 0),
                    (0, 2, 1.0, 0, 1.0, 1.0, 1, 2.0, 1.0, -1.0, -1.0, 0, 1, 0),
                    (0, 0, 2.0, 0, 2.0, 2.0, -1, np.nan, 0.0, 0.0, 0.0, 0, 0, 0),
                    (0, 1, 1.0, 0, 1.0, 1.0, 1, 2.0, 1.0, -1.0, -1.0, 0, 1, 0),
                    (1, 2, 1.0, 2, 3.0, 1.0, -1, np.nan, 0.0, -1.0, -0.3333333333333333, 0, 0, 1),
                    (0, 0, 2.0, 0, 2.0, 2.0, -1, 4.0, 1.0, 1.0, 0.25, 0, 0, 0),
                    (1, 1, 1.0, 3, 4.0, 1.0, -1, np.nan, 0.0, -1.0, -0.25, 1, 0, 1),
                    (1, 2, 1.0, 2, 3.0, 1.0, -1, np.nan, 0.0, -0.5, -0.16666666666666666, 0, 0, 1),
                    (0, 0, 3.0, 0, 3.0, 3.0, -1, 4.0, 1.0, 1.0, 0.1111111111111111, 0, 0, 0),
                    (1, 1, 1.0, 3, 4.0, 1.0, 4, 5.0, 1.0, -3.0, -0.75, 1, 1, 1),
                    (1, 2, 2.0, 2, 4.0, 2.0, -1, np.nan, 0.0, 0.0, 0.0, 0, 0, 1),
                ],
                dtype=trade_dt,
            ),
        )

        cash_arr = np.empty((size.shape[0], 2), dtype=np.float64)
        position_arr = np.empty(size.shape, dtype=np.float64)
        val_price_arr = np.empty(size.shape, dtype=np.float64)
        value_arr = np.empty((size.shape[0], 2), dtype=np.float64)
        return_arr = np.empty((size.shape[0], 2), dtype=np.float64)
        sim_order_cash_arr = np.empty(size.shape, dtype=np.float64)
        sim_order_value_arr = np.empty(size.shape, dtype=np.float64)
        sim_order_return_arr = np.empty(size.shape, dtype=np.float64)

        def post_order_func_nb(c):
            sim_order_cash_arr[c.i, c.col] = c.cash_now
            sim_order_value_arr[c.i, c.col] = c.value_now
            sim_order_return_arr[c.i, c.col] = c.value_now
            if c.i == 0 and c.call_idx == 0:
                sim_order_return_arr[c.i, c.col] -= c.init_cash[c.group]
                sim_order_return_arr[c.i, c.col] /= c.init_cash[c.group]
            else:
                if c.call_idx == 0:
                    prev_i = c.i - 1
                    prev_col = c.to_col - 1
                else:
                    prev_i = c.i
                    prev_col = c.from_col + c.call_idx - 1
                sim_order_return_arr[c.i, c.col] -= sim_order_value_arr[prev_i, prev_col]
                sim_order_return_arr[c.i, c.col] /= sim_order_value_arr[prev_i, prev_col]

        def post_segment_func_nb(c):
            cash_arr[c.i, c.group] = c.last_cash[c.group]
            for col in range(c.from_col, c.to_col):
                position_arr[c.i, col] = c.last_position[col]
                val_price_arr[c.i, col] = c.last_val_price[col]
            value_arr[c.i, c.group] = c.last_value[c.group]
            return_arr[c.i, c.group] = c.last_return[c.group]

        pf = vbt.Portfolio.from_order_func(
            close,
            order_func_nb,
            post_order_func_nb=post_order_func_nb,
            post_segment_func_nb=post_segment_func_nb,
            use_numba=False,
            row_wise=test_row_wise,
            update_value=True,
            ffill_val_price=True,
            group_by=[0, 0, 1],
            cash_sharing=True,
            flexible=test_flexible,
        )

        np.testing.assert_array_equal(cash_arr, pf.cash().values)
        np.testing.assert_array_equal(position_arr, pf.assets().values)
        np.testing.assert_array_equal(val_price_arr, pf.get_filled_close().values)
        np.testing.assert_array_equal(value_arr, pf.value().values)
        np.testing.assert_array_equal(return_arr, pf.returns().values)
        if test_flexible:
            with pytest.raises(Exception):
                pf.cash(in_sim_order=True, group_by=False)
            with pytest.raises(Exception):
                pf.value(in_sim_order=True, group_by=False)
            with pytest.raises(Exception):
                pf.returns(in_sim_order=True, group_by=False)
        else:
            np.testing.assert_array_equal(sim_order_cash_arr, pf.cash(in_sim_order=True, group_by=False).values)
            np.testing.assert_array_equal(sim_order_value_arr, pf.value(in_sim_order=True, group_by=False).values)
            np.testing.assert_array_equal(sim_order_return_arr, pf.returns(in_sim_order=True, group_by=False).values)

    @pytest.mark.parametrize("test_row_wise", [False, True])
    @pytest.mark.parametrize("test_flexible", [False, True])
    def test_post_sim_ctx(self, test_row_wise, test_flexible):
        if test_flexible:

            def order_func(c):
                col = c.from_col + c.call_idx
                if c.call_idx < c.group_len:
                    return col, nb.order_nb(
                        1.0, nb.get_col_elem_nb(c, col, c.close), fees=0.01, fixed_fees=1.0, slippage=0.01, log=True
                    )
                return -1, nb.order_nothing_nb()

        else:

            def order_func(c):
                return nb.order_nb(1.0, nb.get_elem_nb(c, c.close), fees=0.01, fixed_fees=1.0, slippage=0.01, log=True)

        def post_sim_func(c, lst):
            lst.append(deepcopy(c))

        lst = []

        _ = vbt.Portfolio.from_order_func(
            price_wide,
            order_func,
            post_sim_func_nb=post_sim_func,
            post_sim_args=(lst,),
            row_wise=test_row_wise,
            update_value=True,
            max_logs=price_wide.shape[0] * price_wide.shape[1],
            use_numba=False,
            group_by=[0, 0, 1],
            cash_sharing=True,
            flexible=test_flexible,
        )

        c = lst[-1]

        assert c.target_shape == price_wide.shape
        np.testing.assert_array_equal(c.close, price_wide.values)
        np.testing.assert_array_equal(c.group_lens, np.array([2, 1]))
        np.testing.assert_array_equal(c.init_cash, np.array([100.0, 100.0]))
        assert c.cash_sharing
        if test_flexible:
            assert c.call_seq is None
        else:
            np.testing.assert_array_equal(c.call_seq, np.array([[0, 1, 0], [0, 1, 0], [0, 1, 0], [0, 1, 0], [0, 1, 0]]))
        np.testing.assert_array_equal(
            c.segment_mask, np.array([[True, True], [True, True], [True, True], [True, True], [True, True]])
        )
        assert c.ffill_val_price
        assert c.update_value
        if test_row_wise:
            record_arrays_close(
                c.order_records,
                np.array(
                    [
                        (0, 0, 0, 1.0, 1.01, 1.0101, 0),
                        (1, 1, 0, 1.0, 1.01, 1.0101, 0),
                        (2, 2, 0, 1.0, 1.01, 1.0101, 0),
                        (3, 0, 1, 1.0, 2.02, 1.0202, 0),
                        (4, 1, 1, 1.0, 2.02, 1.0202, 0),
                        (5, 2, 1, 1.0, 2.02, 1.0202, 0),
                        (6, 0, 2, 1.0, 3.0300000000000002, 1.0303, 0),
                        (7, 1, 2, 1.0, 3.0300000000000002, 1.0303, 0),
                        (8, 2, 2, 1.0, 3.0300000000000002, 1.0303, 0),
                        (9, 0, 3, 1.0, 4.04, 1.0404, 0),
                        (10, 1, 3, 1.0, 4.04, 1.0404, 0),
                        (11, 2, 3, 1.0, 4.04, 1.0404, 0),
                        (12, 0, 4, 1.0, 5.05, 1.0505, 0),
                        (13, 1, 4, 1.0, 5.05, 1.0505, 0),
                        (14, 2, 4, 1.0, 5.05, 1.0505, 0),
                    ],
                    dtype=order_dt,
                ),
            )
        else:
            record_arrays_close(
                c.order_records,
                np.array(
                    [
                        (0, 0, 0, 1.0, 1.01, 1.0101, 0),
                        (1, 1, 0, 1.0, 1.01, 1.0101, 0),
                        (2, 0, 1, 1.0, 2.02, 1.0202, 0),
                        (3, 1, 1, 1.0, 2.02, 1.0202, 0),
                        (4, 0, 2, 1.0, 3.0300000000000002, 1.0303, 0),
                        (5, 1, 2, 1.0, 3.0300000000000002, 1.0303, 0),
                        (6, 0, 3, 1.0, 4.04, 1.0404, 0),
                        (7, 1, 3, 1.0, 4.04, 1.0404, 0),
                        (8, 0, 4, 1.0, 5.05, 1.0505, 0),
                        (9, 1, 4, 1.0, 5.05, 1.0505, 0),
                        (10, 2, 0, 1.0, 1.01, 1.0101, 0),
                        (11, 2, 1, 1.0, 2.02, 1.0202, 0),
                        (12, 2, 2, 1.0, 3.0300000000000002, 1.0303, 0),
                        (13, 2, 3, 1.0, 4.04, 1.0404, 0),
                        (14, 2, 4, 1.0, 5.05, 1.0505, 0),
                    ],
                    dtype=order_dt,
                ),
            )
        if test_row_wise:
            record_arrays_close(
                c.log_records,
                np.array(
                    [
                        (
                            0,
                            0,
                            0,
                            0,
                            100.0,
                            0.0,
                            0.0,
                            100.0,
                            np.nan,
                            100.0,
                            1.0,
                            1.0,
                            0,
                            2,
                            0.01,
                            1.0,
                            0.01,
                            0.0,
                            np.inf,
                            np.nan,
                            0.0,
                            False,
                            True,
                            False,
                            True,
                            97.9799,
                            1.0,
                            0.0,
                            97.9799,
                            1.01,
                            98.9899,
                            1.0,
                            1.01,
                            1.0101,
                            0,
                            0,
                            -1,
                            0,
                        ),
                        (
                            1,
                            0,
                            1,
                            0,
                            97.9799,
                            0.0,
                            0.0,
                            97.9799,
                            np.nan,
                            98.9899,
                            1.0,
                            1.0,
                            0,
                            2,
                            0.01,
                            1.0,
                            0.01,
                            0.0,
                            np.inf,
                            np.nan,
                            0.0,
                            False,
                            True,
                            False,
                            True,
                            95.9598,
                            1.0,
                            0.0,
                            95.9598,
                            1.01,
                            97.97980000000001,
                            1.0,
                            1.01,
                            1.0101,
                            0,
                            0,
                            -1,
                            1,
                        ),
                        (
                            2,
                            1,
                            2,
                            0,
                            100.0,
                            0.0,
                            0.0,
                            100.0,
                            np.nan,
                            100.0,
                            1.0,
                            1.0,
                            0,
                            2,
                            0.01,
                            1.0,
                            0.01,
                            0.0,
                            np.inf,
                            np.nan,
                            0.0,
                            False,
                            True,
                            False,
                            True,
                            97.9799,
                            1.0,
                            0.0,
                            97.9799,
                            1.01,
                            98.9899,
                            1.0,
                            1.01,
                            1.0101,
                            0,
                            0,
                            -1,
                            2,
                        ),
                        (
                            3,
                            0,
                            0,
                            1,
                            95.9598,
                            1.0,
                            0.0,
                            95.9598,
                            1.0,
                            97.9598,
                            1.0,
                            2.0,
                            0,
                            2,
                            0.01,
                            1.0,
                            0.01,
                            0.0,
                            np.inf,
                            np.nan,
                            0.0,
                            False,
                            True,
                            False,
                            True,
                            92.9196,
                            2.0,
                            0.0,
                            92.9196,
                            2.02,
                            97.95960000000001,
                            1.0,
                            2.02,
                            1.0202,
                            0,
                            0,
                            -1,
                            3,
                        ),
                        (
                            4,
                            0,
                            1,
                            1,
                            92.9196,
                            1.0,
                            0.0,
                            92.9196,
                            1.0,
                            97.95960000000001,
                            1.0,
                            2.0,
                            0,
                            2,
                            0.01,
                            1.0,
                            0.01,
                            0.0,
                            np.inf,
                            np.nan,
                            0.0,
                            False,
                            True,
                            False,
                            True,
                            89.8794,
                            2.0,
                            0.0,
                            89.8794,
                            2.02,
                            97.95940000000002,
                            1.0,
                            2.02,
                            1.0202,
                            0,
                            0,
                            -1,
                            4,
                        ),
                        (
                            5,
                            1,
                            2,
                            1,
                            97.9799,
                            1.0,
                            0.0,
                            97.9799,
                            1.0,
                            98.9799,
                            1.0,
                            2.0,
                            0,
                            2,
                            0.01,
                            1.0,
                            0.01,
                            0.0,
                            np.inf,
                            np.nan,
                            0.0,
                            False,
                            True,
                            False,
                            True,
                            94.9397,
                            2.0,
                            0.0,
                            94.9397,
                            2.02,
                            98.97970000000001,
                            1.0,
                            2.02,
                            1.0202,
                            0,
                            0,
                            -1,
                            5,
                        ),
                        (
                            6,
                            0,
                            0,
                            2,
                            89.8794,
                            2.0,
                            0.0,
                            89.8794,
                            2.0,
                            97.8794,
                            1.0,
                            3.0,
                            0,
                            2,
                            0.01,
                            1.0,
                            0.01,
                            0.0,
                            np.inf,
                            np.nan,
                            0.0,
                            False,
                            True,
                            False,
                            True,
                            85.8191,
                            3.0,
                            0.0,
                            85.8191,
                            3.0300000000000002,
                            98.90910000000001,
                            1.0,
                            3.0300000000000002,
                            1.0303,
                            0,
                            0,
                            -1,
                            6,
                        ),
                        (
                            7,
                            0,
                            1,
                            2,
                            85.8191,
                            2.0,
                            0.0,
                            85.8191,
                            2.0,
                            98.90910000000001,
                            1.0,
                            3.0,
                            0,
                            2,
                            0.01,
                            1.0,
                            0.01,
                            0.0,
                            np.inf,
                            np.nan,
                            0.0,
                            False,
                            True,
                            False,
                            True,
                            81.75880000000001,
                            3.0,
                            0.0,
                            81.75880000000001,
                            3.0300000000000002,
                            99.93880000000001,
                            1.0,
                            3.0300000000000002,
                            1.0303,
                            0,
                            0,
                            -1,
                            7,
                        ),
                        (
                            8,
                            1,
                            2,
                            2,
                            94.9397,
                            2.0,
                            0.0,
                            94.9397,
                            2.0,
                            98.9397,
                            1.0,
                            3.0,
                            0,
                            2,
                            0.01,
                            1.0,
                            0.01,
                            0.0,
                            np.inf,
                            np.nan,
                            0.0,
                            False,
                            True,
                            False,
                            True,
                            90.8794,
                            3.0,
                            0.0,
                            90.8794,
                            3.0300000000000002,
                            99.96940000000001,
                            1.0,
                            3.0300000000000002,
                            1.0303,
                            0,
                            0,
                            -1,
                            8,
                        ),
                        (
                            9,
                            0,
                            0,
                            3,
                            81.75880000000001,
                            3.0,
                            0.0,
                            81.75880000000001,
                            3.0,
                            99.75880000000001,
                            1.0,
                            4.0,
                            0,
                            2,
                            0.01,
                            1.0,
                            0.01,
                            0.0,
                            np.inf,
                            np.nan,
                            0.0,
                            False,
                            True,
                            False,
                            True,
                            76.67840000000001,
                            4.0,
                            0.0,
                            76.67840000000001,
                            4.04,
                            101.83840000000001,
                            1.0,
                            4.04,
                            1.0404,
                            0,
                            0,
                            -1,
                            9,
                        ),
                        (
                            10,
                            0,
                            1,
                            3,
                            76.67840000000001,
                            3.0,
                            0.0,
                            76.67840000000001,
                            3.0,
                            101.83840000000001,
                            1.0,
                            4.0,
                            0,
                            2,
                            0.01,
                            1.0,
                            0.01,
                            0.0,
                            np.inf,
                            np.nan,
                            0.0,
                            False,
                            True,
                            False,
                            True,
                            71.59800000000001,
                            4.0,
                            0.0,
                            71.59800000000001,
                            4.04,
                            103.918,
                            1.0,
                            4.04,
                            1.0404,
                            0,
                            0,
                            -1,
                            10,
                        ),
                        (
                            11,
                            1,
                            2,
                            3,
                            90.8794,
                            3.0,
                            0.0,
                            90.8794,
                            3.0,
                            99.8794,
                            1.0,
                            4.0,
                            0,
                            2,
                            0.01,
                            1.0,
                            0.01,
                            0.0,
                            np.inf,
                            np.nan,
                            0.0,
                            False,
                            True,
                            False,
                            True,
                            85.799,
                            4.0,
                            0.0,
                            85.799,
                            4.04,
                            101.959,
                            1.0,
                            4.04,
                            1.0404,
                            0,
                            0,
                            -1,
                            11,
                        ),
                        (
                            12,
                            0,
                            0,
                            4,
                            71.59800000000001,
                            4.0,
                            0.0,
                            71.59800000000001,
                            4.0,
                            103.59800000000001,
                            1.0,
                            5.0,
                            0,
                            2,
                            0.01,
                            1.0,
                            0.01,
                            0.0,
                            np.inf,
                            np.nan,
                            0.0,
                            False,
                            True,
                            False,
                            True,
                            65.49750000000002,
                            5.0,
                            0.0,
                            65.49750000000002,
                            5.05,
                            106.74750000000002,
                            1.0,
                            5.05,
                            1.0505,
                            0,
                            0,
                            -1,
                            12,
                        ),
                        (
                            13,
                            0,
                            1,
                            4,
                            65.49750000000002,
                            4.0,
                            0.0,
                            65.49750000000002,
                            4.0,
                            106.74750000000002,
                            1.0,
                            5.0,
                            0,
                            2,
                            0.01,
                            1.0,
                            0.01,
                            0.0,
                            np.inf,
                            np.nan,
                            0.0,
                            False,
                            True,
                            False,
                            True,
                            59.39700000000002,
                            5.0,
                            0.0,
                            59.39700000000002,
                            5.05,
                            109.89700000000002,
                            1.0,
                            5.05,
                            1.0505,
                            0,
                            0,
                            -1,
                            13,
                        ),
                        (
                            14,
                            1,
                            2,
                            4,
                            85.799,
                            4.0,
                            0.0,
                            85.799,
                            4.0,
                            101.799,
                            1.0,
                            5.0,
                            0,
                            2,
                            0.01,
                            1.0,
                            0.01,
                            0.0,
                            np.inf,
                            np.nan,
                            0.0,
                            False,
                            True,
                            False,
                            True,
                            79.69850000000001,
                            5.0,
                            0.0,
                            79.69850000000001,
                            5.05,
                            104.94850000000001,
                            1.0,
                            5.05,
                            1.0505,
                            0,
                            0,
                            -1,
                            14,
                        ),
                    ],
                    dtype=log_dt,
                ),
            )
        else:
            record_arrays_close(
                c.log_records,
                np.array(
                    [
                        (
                            0,
                            0,
                            0,
                            0,
                            100.0,
                            0.0,
                            0.0,
                            100.0,
                            np.nan,
                            100.0,
                            1.0,
                            1.0,
                            0,
                            2,
                            0.01,
                            1.0,
                            0.01,
                            0.0,
                            np.inf,
                            np.nan,
                            0.0,
                            False,
                            True,
                            False,
                            True,
                            97.9799,
                            1.0,
                            0.0,
                            97.9799,
                            1.01,
                            98.9899,
                            1.0,
                            1.01,
                            1.0101,
                            0,
                            0,
                            -1,
                            0,
                        ),
                        (
                            1,
                            0,
                            1,
                            0,
                            97.9799,
                            0.0,
                            0.0,
                            97.9799,
                            np.nan,
                            98.9899,
                            1.0,
                            1.0,
                            0,
                            2,
                            0.01,
                            1.0,
                            0.01,
                            0.0,
                            np.inf,
                            np.nan,
                            0.0,
                            False,
                            True,
                            False,
                            True,
                            95.9598,
                            1.0,
                            0.0,
                            95.9598,
                            1.01,
                            97.97980000000001,
                            1.0,
                            1.01,
                            1.0101,
                            0,
                            0,
                            -1,
                            1,
                        ),
                        (
                            2,
                            0,
                            0,
                            1,
                            95.9598,
                            1.0,
                            0.0,
                            95.9598,
                            1.0,
                            97.9598,
                            1.0,
                            2.0,
                            0,
                            2,
                            0.01,
                            1.0,
                            0.01,
                            0.0,
                            np.inf,
                            np.nan,
                            0.0,
                            False,
                            True,
                            False,
                            True,
                            92.9196,
                            2.0,
                            0.0,
                            92.9196,
                            2.02,
                            97.95960000000001,
                            1.0,
                            2.02,
                            1.0202,
                            0,
                            0,
                            -1,
                            2,
                        ),
                        (
                            3,
                            0,
                            1,
                            1,
                            92.9196,
                            1.0,
                            0.0,
                            92.9196,
                            1.0,
                            97.95960000000001,
                            1.0,
                            2.0,
                            0,
                            2,
                            0.01,
                            1.0,
                            0.01,
                            0.0,
                            np.inf,
                            np.nan,
                            0.0,
                            False,
                            True,
                            False,
                            True,
                            89.8794,
                            2.0,
                            0.0,
                            89.8794,
                            2.02,
                            97.95940000000002,
                            1.0,
                            2.02,
                            1.0202,
                            0,
                            0,
                            -1,
                            3,
                        ),
                        (
                            4,
                            0,
                            0,
                            2,
                            89.8794,
                            2.0,
                            0.0,
                            89.8794,
                            2.0,
                            97.8794,
                            1.0,
                            3.0,
                            0,
                            2,
                            0.01,
                            1.0,
                            0.01,
                            0.0,
                            np.inf,
                            np.nan,
                            0.0,
                            False,
                            True,
                            False,
                            True,
                            85.8191,
                            3.0,
                            0.0,
                            85.8191,
                            3.0300000000000002,
                            98.90910000000001,
                            1.0,
                            3.0300000000000002,
                            1.0303,
                            0,
                            0,
                            -1,
                            4,
                        ),
                        (
                            5,
                            0,
                            1,
                            2,
                            85.8191,
                            2.0,
                            0.0,
                            85.8191,
                            2.0,
                            98.90910000000001,
                            1.0,
                            3.0,
                            0,
                            2,
                            0.01,
                            1.0,
                            0.01,
                            0.0,
                            np.inf,
                            np.nan,
                            0.0,
                            False,
                            True,
                            False,
                            True,
                            81.75880000000001,
                            3.0,
                            0.0,
                            81.75880000000001,
                            3.0300000000000002,
                            99.93880000000001,
                            1.0,
                            3.0300000000000002,
                            1.0303,
                            0,
                            0,
                            -1,
                            5,
                        ),
                        (
                            6,
                            0,
                            0,
                            3,
                            81.75880000000001,
                            3.0,
                            0.0,
                            81.75880000000001,
                            3.0,
                            99.75880000000001,
                            1.0,
                            4.0,
                            0,
                            2,
                            0.01,
                            1.0,
                            0.01,
                            0.0,
                            np.inf,
                            np.nan,
                            0.0,
                            False,
                            True,
                            False,
                            True,
                            76.67840000000001,
                            4.0,
                            0.0,
                            76.67840000000001,
                            4.04,
                            101.83840000000001,
                            1.0,
                            4.04,
                            1.0404,
                            0,
                            0,
                            -1,
                            6,
                        ),
                        (
                            7,
                            0,
                            1,
                            3,
                            76.67840000000001,
                            3.0,
                            0.0,
                            76.67840000000001,
                            3.0,
                            101.83840000000001,
                            1.0,
                            4.0,
                            0,
                            2,
                            0.01,
                            1.0,
                            0.01,
                            0.0,
                            np.inf,
                            np.nan,
                            0.0,
                            False,
                            True,
                            False,
                            True,
                            71.59800000000001,
                            4.0,
                            0.0,
                            71.59800000000001,
                            4.04,
                            103.918,
                            1.0,
                            4.04,
                            1.0404,
                            0,
                            0,
                            -1,
                            7,
                        ),
                        (
                            8,
                            0,
                            0,
                            4,
                            71.59800000000001,
                            4.0,
                            0.0,
                            71.59800000000001,
                            4.0,
                            103.59800000000001,
                            1.0,
                            5.0,
                            0,
                            2,
                            0.01,
                            1.0,
                            0.01,
                            0.0,
                            np.inf,
                            np.nan,
                            0.0,
                            False,
                            True,
                            False,
                            True,
                            65.49750000000002,
                            5.0,
                            0.0,
                            65.49750000000002,
                            5.05,
                            106.74750000000002,
                            1.0,
                            5.05,
                            1.0505,
                            0,
                            0,
                            -1,
                            8,
                        ),
                        (
                            9,
                            0,
                            1,
                            4,
                            65.49750000000002,
                            4.0,
                            0.0,
                            65.49750000000002,
                            4.0,
                            106.74750000000002,
                            1.0,
                            5.0,
                            0,
                            2,
                            0.01,
                            1.0,
                            0.01,
                            0.0,
                            np.inf,
                            np.nan,
                            0.0,
                            False,
                            True,
                            False,
                            True,
                            59.39700000000002,
                            5.0,
                            0.0,
                            59.39700000000002,
                            5.05,
                            109.89700000000002,
                            1.0,
                            5.05,
                            1.0505,
                            0,
                            0,
                            -1,
                            9,
                        ),
                        (
                            10,
                            1,
                            2,
                            0,
                            100.0,
                            0.0,
                            0.0,
                            100.0,
                            np.nan,
                            100.0,
                            1.0,
                            1.0,
                            0,
                            2,
                            0.01,
                            1.0,
                            0.01,
                            0.0,
                            np.inf,
                            np.nan,
                            0.0,
                            False,
                            True,
                            False,
                            True,
                            97.9799,
                            1.0,
                            0.0,
                            97.9799,
                            1.01,
                            98.9899,
                            1.0,
                            1.01,
                            1.0101,
                            0,
                            0,
                            -1,
                            10,
                        ),
                        (
                            11,
                            1,
                            2,
                            1,
                            97.9799,
                            1.0,
                            0.0,
                            97.9799,
                            1.0,
                            98.9799,
                            1.0,
                            2.0,
                            0,
                            2,
                            0.01,
                            1.0,
                            0.01,
                            0.0,
                            np.inf,
                            np.nan,
                            0.0,
                            False,
                            True,
                            False,
                            True,
                            94.9397,
                            2.0,
                            0.0,
                            94.9397,
                            2.02,
                            98.97970000000001,
                            1.0,
                            2.02,
                            1.0202,
                            0,
                            0,
                            -1,
                            11,
                        ),
                        (
                            12,
                            1,
                            2,
                            2,
                            94.9397,
                            2.0,
                            0.0,
                            94.9397,
                            2.0,
                            98.9397,
                            1.0,
                            3.0,
                            0,
                            2,
                            0.01,
                            1.0,
                            0.01,
                            0.0,
                            np.inf,
                            np.nan,
                            0.0,
                            False,
                            True,
                            False,
                            True,
                            90.8794,
                            3.0,
                            0.0,
                            90.8794,
                            3.0300000000000002,
                            99.96940000000001,
                            1.0,
                            3.0300000000000002,
                            1.0303,
                            0,
                            0,
                            -1,
                            12,
                        ),
                        (
                            13,
                            1,
                            2,
                            3,
                            90.8794,
                            3.0,
                            0.0,
                            90.8794,
                            3.0,
                            99.8794,
                            1.0,
                            4.0,
                            0,
                            2,
                            0.01,
                            1.0,
                            0.01,
                            0.0,
                            np.inf,
                            np.nan,
                            0.0,
                            False,
                            True,
                            False,
                            True,
                            85.799,
                            4.0,
                            0.0,
                            85.799,
                            4.04,
                            101.959,
                            1.0,
                            4.04,
                            1.0404,
                            0,
                            0,
                            -1,
                            13,
                        ),
                        (
                            14,
                            1,
                            2,
                            4,
                            85.799,
                            4.0,
                            0.0,
                            85.799,
                            4.0,
                            101.799,
                            1.0,
                            5.0,
                            0,
                            2,
                            0.01,
                            1.0,
                            0.01,
                            0.0,
                            np.inf,
                            np.nan,
                            0.0,
                            False,
                            True,
                            False,
                            True,
                            79.69850000000001,
                            5.0,
                            0.0,
                            79.69850000000001,
                            5.05,
                            104.94850000000001,
                            1.0,
                            5.05,
                            1.0505,
                            0,
                            0,
                            -1,
                            14,
                        ),
                    ],
                    dtype=log_dt,
                ),
            )
        np.testing.assert_array_equal(c.last_cash, np.array([59.39700000000002, 79.69850000000001]))
        np.testing.assert_array_equal(c.last_position, np.array([5.0, 5.0, 5.0]))
        np.testing.assert_array_equal(c.last_val_price, np.array([5.0, 5.0, 5.0]))
        np.testing.assert_array_equal(c.last_value, np.array([109.39700000000002, 104.69850000000001]))
        np.testing.assert_array_equal(c.second_last_value, np.array([103.59800000000001, 101.799]))
        np.testing.assert_array_equal(c.last_return, np.array([0.05597598409235705, 0.028482598060884715]))
        np.testing.assert_array_equal(c.last_debt, np.array([0.0, 0.0, 0.0]))
        np.testing.assert_array_equal(c.last_free_cash, np.array([59.39700000000002, 79.69850000000001]))
        if test_row_wise:
            np.testing.assert_array_equal(c.last_oidx, np.array([12, 13, 14]))
            np.testing.assert_array_equal(c.last_lidx, np.array([12, 13, 14]))
        else:
            np.testing.assert_array_equal(c.last_oidx, np.array([8, 9, 14]))
            np.testing.assert_array_equal(c.last_lidx, np.array([8, 9, 14]))
        assert c.order_records[c.last_oidx[0]]["col"] == 0
        assert c.order_records[c.last_oidx[1]]["col"] == 1
        assert c.order_records[c.last_oidx[2]]["col"] == 2
        assert c.log_records[c.last_lidx[0]]["col"] == 0
        assert c.log_records[c.last_lidx[1]]["col"] == 1
        assert c.log_records[c.last_lidx[2]]["col"] == 2

    @pytest.mark.parametrize("test_row_wise", [False, True])
    @pytest.mark.parametrize("test_flexible", [False, True])
    def test_free_cash(self, test_row_wise, test_flexible):
        if test_flexible:

            def order_func(c, size):
                col = c.from_col + c.call_idx
                if c.call_idx < c.group_len:
                    return col, nb.order_nb(
                        size[c.i, col], nb.get_col_elem_nb(c, col, c.close), fees=0.01, fixed_fees=1.0, slippage=0.01
                    )
                return -1, nb.order_nothing_nb()

        else:

            def order_func(c, size):
                return nb.order_nb(
                    size[c.i, c.col], nb.get_elem_nb(c, c.close), fees=0.01, fixed_fees=1.0, slippage=0.01
                )

        def post_order_func(c, debt, free_cash):
            debt[c.i, c.col] = c.debt_now
            if c.cash_sharing:
                free_cash[c.i, c.group] = c.free_cash_now
            else:
                free_cash[c.i, c.col] = c.free_cash_now

        size = np.array([[5, -5, 5], [5, -5, -10], [-5, 5, 10], [-5, 5, -10], [-5, 5, 10]])
        debt = np.empty(price_wide.shape, dtype=np.float64)
        free_cash = np.empty(price_wide.shape, dtype=np.float64)
        pf = vbt.Portfolio.from_order_func(
            price_wide,
            order_func,
            size,
            post_order_func_nb=post_order_func,
            post_order_args=(
                debt,
                free_cash,
            ),
            row_wise=test_row_wise,
            use_numba=False,
            flexible=test_flexible,
        )
        np.testing.assert_array_equal(
            debt,
            np.array(
                [
                    [0.0, 4.95, 0.0],
                    [0.0, 14.850000000000001, 9.9],
                    [0.0, 7.425000000000001, 0.0],
                    [0.0, 0.0, 19.8],
                    [24.75, 0.0, 0.0],
                ]
            ),
        )
        np.testing.assert_array_equal(
            free_cash,
            np.array(
                [
                    [93.8995, 94.0005, 93.8995],
                    [82.6985, 83.00150000000001, 92.70150000000001],
                    [96.39999999999999, 81.55000000000001, 80.8985],
                    [115.002, 74.998, 79.5025],
                    [89.0045, 48.49550000000001, 67.0975],
                ]
            ),
        )
        np.testing.assert_almost_equal(free_cash, pf.cash(free=True).values)

        debt = np.empty(price_wide.shape, dtype=np.float64)
        free_cash = np.empty(price_wide.shape, dtype=np.float64)
        pf = vbt.Portfolio.from_order_func(
            price_wide.vbt.wrapper.wrap(price_wide.values[::-1]),
            order_func,
            size,
            post_order_func_nb=post_order_func,
            post_order_args=(
                debt,
                free_cash,
            ),
            row_wise=test_row_wise,
            use_numba=False,
            flexible=test_flexible,
        )
        np.testing.assert_array_equal(
            debt,
            np.array([[0.0, 24.75, 0.0], [0.0, 44.55, 19.8], [0.0, 22.275, 0.0], [0.0, 0.0, 9.9], [4.95, 0.0, 0.0]]),
        )
        np.testing.assert_array_equal(
            free_cash,
            np.array(
                [
                    [73.4975, 74.0025, 73.4975],
                    [52.0955, 53.00449999999999, 72.1015],
                    [65.797, 81.25299999999999, 80.0985],
                    [74.598, 114.60199999999998, 78.9005],
                    [68.5985, 108.50149999999998, 87.49949999999998],
                ]
            ),
        )
        np.testing.assert_almost_equal(free_cash, pf.cash(free=True).values)

        debt = np.empty(price_wide.shape, dtype=np.float64)
        free_cash = np.empty((price_wide.shape[0], 2), dtype=np.float64)
        pf = vbt.Portfolio.from_order_func(
            price_wide,
            order_func,
            size,
            post_order_func_nb=post_order_func,
            post_order_args=(
                debt,
                free_cash,
            ),
            row_wise=test_row_wise,
            use_numba=False,
            group_by=[0, 0, 1],
            cash_sharing=True,
            flexible=test_flexible,
        )
        np.testing.assert_array_equal(
            debt,
            np.array(
                [
                    [0.0, 4.95, 0.0],
                    [0.0, 14.850000000000001, 9.9],
                    [0.0, 7.425000000000001, 0.0],
                    [0.0, 0.0, 19.8],
                    [24.75, 0.0, 0.0],
                ]
            ),
        )
        np.testing.assert_array_equal(
            free_cash,
            np.array(
                [
                    [87.9, 93.8995],
                    [65.70000000000002, 92.70150000000001],
                    [77.95000000000002, 80.8985],
                    [90.00000000000001, 79.5025],
                    [37.500000000000014, 67.0975],
                ]
            ),
        )
        np.testing.assert_almost_equal(free_cash, pf.cash(free=True).values)

    @pytest.mark.parametrize("test_row_wise", [False, True])
    @pytest.mark.parametrize("test_flexible", [False, True])
    def test_init_cash(self, test_row_wise, test_flexible):
        order_func = flex_order_func_nb if test_flexible else order_func_nb
        pf = vbt.Portfolio.from_order_func(
            price_wide,
            order_func,
            np.asarray(10.0),
            row_wise=test_row_wise,
            init_cash=[1.0, 10.0, np.inf],
            flexible=test_flexible,
        )
        if test_row_wise:
            record_arrays_close(
                pf.order_records,
                np.array(
                    [
                        (0, 0, 0, 1.0, 1.0, 0.0, 0),
                        (1, 1, 0, 10.0, 1.0, 0.0, 0),
                        (2, 2, 0, 10.0, 1.0, 0.0, 0),
                        (3, 0, 1, 10.0, 2.0, 0.0, 1),
                        (4, 1, 1, 10.0, 2.0, 0.0, 1),
                        (5, 2, 1, 10.0, 2.0, 0.0, 1),
                        (6, 0, 2, 6.666666666666667, 3.0, 0.0, 0),
                        (7, 1, 2, 6.666666666666667, 3.0, 0.0, 0),
                        (8, 2, 2, 10.0, 3.0, 0.0, 0),
                        (9, 0, 3, 10.0, 4.0, 0.0, 1),
                        (10, 1, 3, 10.0, 4.0, 0.0, 1),
                        (11, 2, 3, 10.0, 4.0, 0.0, 1),
                        (12, 0, 4, 8.0, 5.0, 0.0, 0),
                        (13, 1, 4, 8.0, 5.0, 0.0, 0),
                        (14, 2, 4, 10.0, 5.0, 0.0, 0),
                    ],
                    dtype=order_dt,
                ),
            )
        else:
            record_arrays_close(
                pf.order_records,
                np.array(
                    [
                        (0, 0, 0, 1.0, 1.0, 0.0, 0),
                        (1, 0, 1, 10.0, 2.0, 0.0, 1),
                        (2, 0, 2, 6.666666666666667, 3.0, 0.0, 0),
                        (3, 0, 3, 10.0, 4.0, 0.0, 1),
                        (4, 0, 4, 8.0, 5.0, 0.0, 0),
                        (5, 1, 0, 10.0, 1.0, 0.0, 0),
                        (6, 1, 1, 10.0, 2.0, 0.0, 1),
                        (7, 1, 2, 6.666666666666667, 3.0, 0.0, 0),
                        (8, 1, 3, 10.0, 4.0, 0.0, 1),
                        (9, 1, 4, 8.0, 5.0, 0.0, 0),
                        (10, 2, 0, 10.0, 1.0, 0.0, 0),
                        (11, 2, 1, 10.0, 2.0, 0.0, 1),
                        (12, 2, 2, 10.0, 3.0, 0.0, 0),
                        (13, 2, 3, 10.0, 4.0, 0.0, 1),
                        (14, 2, 4, 10.0, 5.0, 0.0, 0),
                    ],
                    dtype=order_dt,
                ),
            )
        assert type(pf._init_cash) == np.ndarray
        base_pf = vbt.Portfolio.from_order_func(
            price_wide, order_func, np.asarray(10.0), row_wise=test_row_wise, init_cash=np.inf, flexible=test_flexible
        )
        pf = vbt.Portfolio.from_order_func(
            price_wide,
            order_func,
            np.asarray(10.0),
            row_wise=test_row_wise,
            init_cash=InitCashMode.Auto,
            flexible=test_flexible,
        )
        record_arrays_close(pf.order_records, base_pf.orders.values)
        assert pf._init_cash == InitCashMode.Auto
        pf = vbt.Portfolio.from_order_func(
            price_wide,
            order_func,
            np.asarray(10.0),
            row_wise=test_row_wise,
            init_cash=InitCashMode.AutoAlign,
            flexible=test_flexible,
        )
        record_arrays_close(pf.order_records, base_pf.orders.values)
        assert pf._init_cash == InitCashMode.AutoAlign

    def test_func_calls(self):
        @njit
        def pre_sim_func_nb(c, call_i, pre_sim_lst, sub_arg):
            if sub_arg != 15:
                raise ValueError
            call_i[0] += 1
            pre_sim_lst.append(call_i[0])
            return (call_i,)

        @njit
        def post_sim_func_nb(c, call_i, post_sim_lst, sub_arg):
            if sub_arg != 15:
                raise ValueError
            call_i[0] += 1
            post_sim_lst.append(call_i[0])
            return (call_i,)

        @njit
        def pre_group_func_nb(c, call_i, pre_group_lst, sub_arg):
            if sub_arg != 15:
                raise ValueError
            call_i[0] += 1
            pre_group_lst.append(call_i[0])
            return (call_i,)

        @njit
        def post_group_func_nb(c, call_i, post_group_lst, sub_arg):
            if sub_arg != 15:
                raise ValueError
            call_i[0] += 1
            post_group_lst.append(call_i[0])
            return (call_i,)

        @njit
        def pre_segment_func_nb(c, call_i, pre_segment_lst, sub_arg):
            if sub_arg != 15:
                raise ValueError
            call_i[0] += 1
            pre_segment_lst.append(call_i[0])
            return (call_i,)

        @njit
        def post_segment_func_nb(c, call_i, post_segment_lst, sub_arg):
            if sub_arg != 15:
                raise ValueError
            call_i[0] += 1
            post_segment_lst.append(call_i[0])
            return (call_i,)

        @njit
        def order_func_nb(c, call_i, order_lst, sub_arg):
            if sub_arg != 15:
                raise ValueError
            call_i[0] += 1
            order_lst.append(call_i[0])
            return NoOrder

        @njit
        def post_order_func_nb(c, call_i, post_order_lst, sub_arg):
            if sub_arg != 15:
                raise ValueError
            call_i[0] += 1
            post_order_lst.append(call_i[0])

        sub_arg = vbt.RepEval("np.prod([target_shape[0], target_shape[1]])")

        call_i = np.array([0])
        pre_sim_lst = List.empty_list(typeof(0))
        post_sim_lst = List.empty_list(typeof(0))
        pre_group_lst = List.empty_list(typeof(0))
        post_group_lst = List.empty_list(typeof(0))
        pre_segment_lst = List.empty_list(typeof(0))
        post_segment_lst = List.empty_list(typeof(0))
        order_lst = List.empty_list(typeof(0))
        post_order_lst = List.empty_list(typeof(0))
        _ = vbt.Portfolio.from_order_func(
            price_wide,
            order_func_nb,
            order_lst,
            sub_arg,
            group_by=np.array([0, 0, 1]),
            pre_sim_func_nb=pre_sim_func_nb,
            pre_sim_args=(call_i, pre_sim_lst, sub_arg),
            post_sim_func_nb=post_sim_func_nb,
            post_sim_args=(call_i, post_sim_lst, sub_arg),
            pre_group_func_nb=pre_group_func_nb,
            pre_group_args=(pre_group_lst, sub_arg),
            post_group_func_nb=post_group_func_nb,
            post_group_args=(post_group_lst, sub_arg),
            pre_segment_func_nb=pre_segment_func_nb,
            pre_segment_args=(pre_segment_lst, sub_arg),
            post_segment_func_nb=post_segment_func_nb,
            post_segment_args=(post_segment_lst, sub_arg),
            post_order_func_nb=post_order_func_nb,
            post_order_args=(post_order_lst, sub_arg),
            row_wise=False,
            template_mapping=dict(np=np),
        )
        assert call_i[0] == 56
        assert list(pre_sim_lst) == [1]
        assert list(post_sim_lst) == [56]
        assert list(pre_group_lst) == [2, 34]
        assert list(post_group_lst) == [33, 55]
        assert list(pre_segment_lst) == [3, 9, 15, 21, 27, 35, 39, 43, 47, 51]
        assert list(post_segment_lst) == [8, 14, 20, 26, 32, 38, 42, 46, 50, 54]
        assert list(order_lst) == [4, 6, 10, 12, 16, 18, 22, 24, 28, 30, 36, 40, 44, 48, 52]
        assert list(post_order_lst) == [5, 7, 11, 13, 17, 19, 23, 25, 29, 31, 37, 41, 45, 49, 53]

        segment_mask = np.array(
            [
                [False, False],
                [False, True],
                [True, False],
                [True, True],
                [False, False],
            ]
        )
        call_i = np.array([0])
        pre_sim_lst = List.empty_list(typeof(0))
        post_sim_lst = List.empty_list(typeof(0))
        pre_group_lst = List.empty_list(typeof(0))
        post_group_lst = List.empty_list(typeof(0))
        pre_segment_lst = List.empty_list(typeof(0))
        post_segment_lst = List.empty_list(typeof(0))
        order_lst = List.empty_list(typeof(0))
        post_order_lst = List.empty_list(typeof(0))
        _ = vbt.Portfolio.from_order_func(
            price_wide,
            order_func_nb,
            order_lst,
            sub_arg,
            group_by=np.array([0, 0, 1]),
            pre_sim_func_nb=pre_sim_func_nb,
            pre_sim_args=(call_i, pre_sim_lst, sub_arg),
            post_sim_func_nb=post_sim_func_nb,
            post_sim_args=(call_i, post_sim_lst, sub_arg),
            pre_group_func_nb=pre_group_func_nb,
            pre_group_args=(pre_group_lst, sub_arg),
            post_group_func_nb=post_group_func_nb,
            post_group_args=(post_group_lst, sub_arg),
            pre_segment_func_nb=pre_segment_func_nb,
            pre_segment_args=(pre_segment_lst, sub_arg),
            post_segment_func_nb=post_segment_func_nb,
            post_segment_args=(post_segment_lst, sub_arg),
            post_order_func_nb=post_order_func_nb,
            post_order_args=(post_order_lst, sub_arg),
            segment_mask=segment_mask,
            call_pre_segment=True,
            call_post_segment=True,
            row_wise=False,
            template_mapping=dict(np=np),
        )
        assert call_i[0] == 38
        assert list(pre_sim_lst) == [1]
        assert list(post_sim_lst) == [38]
        assert list(pre_group_lst) == [2, 22]
        assert list(post_group_lst) == [21, 37]
        assert list(pre_segment_lst) == [3, 5, 7, 13, 19, 23, 25, 29, 31, 35]
        assert list(post_segment_lst) == [4, 6, 12, 18, 20, 24, 28, 30, 34, 36]
        assert list(order_lst) == [8, 10, 14, 16, 26, 32]
        assert list(post_order_lst) == [9, 11, 15, 17, 27, 33]

        call_i = np.array([0])
        pre_sim_lst = List.empty_list(typeof(0))
        post_sim_lst = List.empty_list(typeof(0))
        pre_group_lst = List.empty_list(typeof(0))
        post_group_lst = List.empty_list(typeof(0))
        pre_segment_lst = List.empty_list(typeof(0))
        post_segment_lst = List.empty_list(typeof(0))
        order_lst = List.empty_list(typeof(0))
        post_order_lst = List.empty_list(typeof(0))
        _ = vbt.Portfolio.from_order_func(
            price_wide,
            order_func_nb,
            order_lst,
            sub_arg,
            group_by=np.array([0, 0, 1]),
            pre_sim_func_nb=pre_sim_func_nb,
            pre_sim_args=(call_i, pre_sim_lst, sub_arg),
            post_sim_func_nb=post_sim_func_nb,
            post_sim_args=(call_i, post_sim_lst, sub_arg),
            pre_group_func_nb=pre_group_func_nb,
            pre_group_args=(pre_group_lst, sub_arg),
            post_group_func_nb=post_group_func_nb,
            post_group_args=(post_group_lst, sub_arg),
            pre_segment_func_nb=pre_segment_func_nb,
            pre_segment_args=(pre_segment_lst, sub_arg),
            post_segment_func_nb=post_segment_func_nb,
            post_segment_args=(post_segment_lst, sub_arg),
            post_order_func_nb=post_order_func_nb,
            post_order_args=(post_order_lst, sub_arg),
            segment_mask=segment_mask,
            call_pre_segment=False,
            call_post_segment=False,
            row_wise=False,
            template_mapping=dict(np=np),
        )
        assert call_i[0] == 26
        assert list(pre_sim_lst) == [1]
        assert list(post_sim_lst) == [26]
        assert list(pre_group_lst) == [2, 16]
        assert list(post_group_lst) == [15, 25]
        assert list(pre_segment_lst) == [3, 9, 17, 21]
        assert list(post_segment_lst) == [8, 14, 20, 24]
        assert list(order_lst) == [4, 6, 10, 12, 18, 22]
        assert list(post_order_lst) == [5, 7, 11, 13, 19, 23]

    def test_func_calls_flexible(self):
        @njit
        def pre_sim_func_nb(c, call_i, pre_sim_lst, sub_arg):
            if sub_arg != 15:
                raise ValueError
            call_i[0] += 1
            pre_sim_lst.append(call_i[0])
            return (call_i,)

        @njit
        def post_sim_func_nb(c, call_i, post_sim_lst, sub_arg):
            if sub_arg != 15:
                raise ValueError
            call_i[0] += 1
            post_sim_lst.append(call_i[0])
            return (call_i,)

        @njit
        def pre_group_func_nb(c, call_i, pre_group_lst, sub_arg):
            if sub_arg != 15:
                raise ValueError
            call_i[0] += 1
            pre_group_lst.append(call_i[0])
            return (call_i,)

        @njit
        def post_group_func_nb(c, call_i, post_group_lst, sub_arg):
            if sub_arg != 15:
                raise ValueError
            call_i[0] += 1
            post_group_lst.append(call_i[0])
            return (call_i,)

        @njit
        def pre_segment_func_nb(c, call_i, pre_segment_lst, sub_arg):
            if sub_arg != 15:
                raise ValueError
            call_i[0] += 1
            pre_segment_lst.append(call_i[0])
            return (call_i,)

        @njit
        def post_segment_func_nb(c, call_i, post_segment_lst, sub_arg):
            if sub_arg != 15:
                raise ValueError
            call_i[0] += 1
            post_segment_lst.append(call_i[0])
            return (call_i,)

        @njit
        def flex_order_func_nb(c, call_i, order_lst, sub_arg):
            if sub_arg != 15:
                raise ValueError
            call_i[0] += 1
            order_lst.append(call_i[0])
            col = c.from_col + c.call_idx
            if c.call_idx < c.group_len:
                return col, NoOrder
            return -1, NoOrder

        @njit
        def post_order_func_nb(c, call_i, post_order_lst, sub_arg):
            if sub_arg != 15:
                raise ValueError
            call_i[0] += 1
            post_order_lst.append(call_i[0])

        sub_arg = vbt.RepEval("np.prod([target_shape[0], target_shape[1]])")

        call_i = np.array([0])
        pre_sim_lst = List.empty_list(typeof(0))
        post_sim_lst = List.empty_list(typeof(0))
        pre_group_lst = List.empty_list(typeof(0))
        post_group_lst = List.empty_list(typeof(0))
        pre_segment_lst = List.empty_list(typeof(0))
        post_segment_lst = List.empty_list(typeof(0))
        order_lst = List.empty_list(typeof(0))
        post_order_lst = List.empty_list(typeof(0))
        _ = vbt.Portfolio.from_order_func(
            price_wide,
            flex_order_func_nb,
            order_lst,
            sub_arg,
            group_by=np.array([0, 0, 1]),
            pre_sim_func_nb=pre_sim_func_nb,
            pre_sim_args=(call_i, pre_sim_lst, sub_arg),
            post_sim_func_nb=post_sim_func_nb,
            post_sim_args=(call_i, post_sim_lst, sub_arg),
            pre_group_func_nb=pre_group_func_nb,
            pre_group_args=(pre_group_lst, sub_arg),
            post_group_func_nb=post_group_func_nb,
            post_group_args=(post_group_lst, sub_arg),
            pre_segment_func_nb=pre_segment_func_nb,
            pre_segment_args=(pre_segment_lst, sub_arg),
            post_segment_func_nb=post_segment_func_nb,
            post_segment_args=(post_segment_lst, sub_arg),
            post_order_func_nb=post_order_func_nb,
            post_order_args=(post_order_lst, sub_arg),
            row_wise=False,
            flexible=True,
            template_mapping=dict(np=np),
        )
        assert call_i[0] == 66
        assert list(pre_sim_lst) == [1]
        assert list(post_sim_lst) == [66]
        assert list(pre_group_lst) == [2, 39]
        assert list(post_group_lst) == [38, 65]
        assert list(pre_segment_lst) == [3, 10, 17, 24, 31, 40, 45, 50, 55, 60]
        assert list(post_segment_lst) == [9, 16, 23, 30, 37, 44, 49, 54, 59, 64]
        assert list(order_lst) == [
            4,
            6,
            8,
            11,
            13,
            15,
            18,
            20,
            22,
            25,
            27,
            29,
            32,
            34,
            36,
            41,
            43,
            46,
            48,
            51,
            53,
            56,
            58,
            61,
            63,
        ]
        assert list(post_order_lst) == [5, 7, 12, 14, 19, 21, 26, 28, 33, 35, 42, 47, 52, 57, 62]

        segment_mask = np.array(
            [
                [False, False],
                [False, True],
                [True, False],
                [True, True],
                [False, False],
            ]
        )
        call_i = np.array([0])
        pre_sim_lst = List.empty_list(typeof(0))
        post_sim_lst = List.empty_list(typeof(0))
        pre_group_lst = List.empty_list(typeof(0))
        post_group_lst = List.empty_list(typeof(0))
        pre_segment_lst = List.empty_list(typeof(0))
        post_segment_lst = List.empty_list(typeof(0))
        order_lst = List.empty_list(typeof(0))
        post_order_lst = List.empty_list(typeof(0))
        _ = vbt.Portfolio.from_order_func(
            price_wide,
            flex_order_func_nb,
            order_lst,
            sub_arg,
            group_by=np.array([0, 0, 1]),
            pre_sim_func_nb=pre_sim_func_nb,
            pre_sim_args=(call_i, pre_sim_lst, sub_arg),
            post_sim_func_nb=post_sim_func_nb,
            post_sim_args=(call_i, post_sim_lst, sub_arg),
            pre_group_func_nb=pre_group_func_nb,
            pre_group_args=(pre_group_lst, sub_arg),
            post_group_func_nb=post_group_func_nb,
            post_group_args=(post_group_lst, sub_arg),
            pre_segment_func_nb=pre_segment_func_nb,
            pre_segment_args=(pre_segment_lst, sub_arg),
            post_segment_func_nb=post_segment_func_nb,
            post_segment_args=(post_segment_lst, sub_arg),
            post_order_func_nb=post_order_func_nb,
            post_order_args=(post_order_lst, sub_arg),
            segment_mask=segment_mask,
            call_pre_segment=True,
            call_post_segment=True,
            row_wise=False,
            flexible=True,
            template_mapping=dict(np=np),
        )
        assert call_i[0] == 42
        assert list(pre_sim_lst) == [1]
        assert list(post_sim_lst) == [42]
        assert list(pre_group_lst) == [2, 24]
        assert list(post_group_lst) == [23, 41]
        assert list(pre_segment_lst) == [3, 5, 7, 14, 21, 25, 27, 32, 34, 39]
        assert list(post_segment_lst) == [4, 6, 13, 20, 22, 26, 31, 33, 38, 40]
        assert list(order_lst) == [8, 10, 12, 15, 17, 19, 28, 30, 35, 37]
        assert list(post_order_lst) == [9, 11, 16, 18, 29, 36]

        call_i = np.array([0])
        pre_sim_lst = List.empty_list(typeof(0))
        post_sim_lst = List.empty_list(typeof(0))
        pre_group_lst = List.empty_list(typeof(0))
        post_group_lst = List.empty_list(typeof(0))
        pre_segment_lst = List.empty_list(typeof(0))
        post_segment_lst = List.empty_list(typeof(0))
        order_lst = List.empty_list(typeof(0))
        post_order_lst = List.empty_list(typeof(0))
        _ = vbt.Portfolio.from_order_func(
            price_wide,
            flex_order_func_nb,
            order_lst,
            sub_arg,
            group_by=np.array([0, 0, 1]),
            pre_sim_func_nb=pre_sim_func_nb,
            pre_sim_args=(call_i, pre_sim_lst, sub_arg),
            post_sim_func_nb=post_sim_func_nb,
            post_sim_args=(call_i, post_sim_lst, sub_arg),
            pre_group_func_nb=pre_group_func_nb,
            pre_group_args=(pre_group_lst, sub_arg),
            post_group_func_nb=post_group_func_nb,
            post_group_args=(post_group_lst, sub_arg),
            pre_segment_func_nb=pre_segment_func_nb,
            pre_segment_args=(pre_segment_lst, sub_arg),
            post_segment_func_nb=post_segment_func_nb,
            post_segment_args=(post_segment_lst, sub_arg),
            post_order_func_nb=post_order_func_nb,
            post_order_args=(post_order_lst, sub_arg),
            segment_mask=segment_mask,
            call_pre_segment=False,
            call_post_segment=False,
            row_wise=False,
            flexible=True,
            template_mapping=dict(np=np),
        )
        assert call_i[0] == 30
        assert list(pre_sim_lst) == [1]
        assert list(post_sim_lst) == [30]
        assert list(pre_group_lst) == [2, 18]
        assert list(post_group_lst) == [17, 29]
        assert list(pre_segment_lst) == [3, 10, 19, 24]
        assert list(post_segment_lst) == [9, 16, 23, 28]
        assert list(order_lst) == [4, 6, 8, 11, 13, 15, 20, 22, 25, 27]
        assert list(post_order_lst) == [5, 7, 12, 14, 21, 26]

    def test_func_calls_row_wise(self):
        @njit
        def pre_sim_func_nb(c, call_i, pre_sim_lst):
            call_i[0] += 1
            pre_sim_lst.append(call_i[0])
            return (call_i,)

        @njit
        def post_sim_func_nb(c, call_i, post_sim_lst):
            call_i[0] += 1
            post_sim_lst.append(call_i[0])
            return (call_i,)

        @njit
        def pre_row_func_nb(c, call_i, pre_row_lst):
            call_i[0] += 1
            pre_row_lst.append(call_i[0])
            return (call_i,)

        @njit
        def post_row_func_nb(c, call_i, post_row_lst):
            call_i[0] += 1
            post_row_lst.append(call_i[0])
            return (call_i,)

        @njit
        def pre_segment_func_nb(c, call_i, pre_segment_lst):
            call_i[0] += 1
            pre_segment_lst.append(call_i[0])
            return (call_i,)

        @njit
        def post_segment_func_nb(c, call_i, post_segment_lst):
            call_i[0] += 1
            post_segment_lst.append(call_i[0])
            return (call_i,)

        @njit
        def order_func_nb(c, call_i, order_lst):
            call_i[0] += 1
            order_lst.append(call_i[0])
            return NoOrder

        @njit
        def post_order_func_nb(c, call_i, post_order_lst):
            call_i[0] += 1
            post_order_lst.append(call_i[0])

        sub_arg = vbt.RepEval("np.prod([target_shape[0], target_shape[1]])")

        call_i = np.array([0])
        pre_sim_lst = List.empty_list(typeof(0))
        post_sim_lst = List.empty_list(typeof(0))
        pre_row_lst = List.empty_list(typeof(0))
        post_row_lst = List.empty_list(typeof(0))
        pre_segment_lst = List.empty_list(typeof(0))
        post_segment_lst = List.empty_list(typeof(0))
        order_lst = List.empty_list(typeof(0))
        post_order_lst = List.empty_list(typeof(0))
        _ = vbt.Portfolio.from_order_func(
            price_wide,
            order_func_nb,
            order_lst,
            group_by=np.array([0, 0, 1]),
            pre_sim_func_nb=pre_sim_func_nb,
            pre_sim_args=(call_i, pre_sim_lst),
            post_sim_func_nb=post_sim_func_nb,
            post_sim_args=(call_i, post_sim_lst),
            pre_row_func_nb=pre_row_func_nb,
            pre_row_args=(pre_row_lst,),
            post_row_func_nb=post_row_func_nb,
            post_row_args=(post_row_lst,),
            pre_segment_func_nb=pre_segment_func_nb,
            pre_segment_args=(pre_segment_lst,),
            post_segment_func_nb=post_segment_func_nb,
            post_segment_args=(post_segment_lst,),
            post_order_func_nb=post_order_func_nb,
            post_order_args=(post_order_lst,),
            row_wise=True,
            template_mapping=dict(np=np),
        )
        assert call_i[0] == 62
        assert list(pre_sim_lst) == [1]
        assert list(post_sim_lst) == [62]
        assert list(pre_row_lst) == [2, 14, 26, 38, 50]
        assert list(post_row_lst) == [13, 25, 37, 49, 61]
        assert list(pre_segment_lst) == [3, 9, 15, 21, 27, 33, 39, 45, 51, 57]
        assert list(post_segment_lst) == [8, 12, 20, 24, 32, 36, 44, 48, 56, 60]
        assert list(order_lst) == [4, 6, 10, 16, 18, 22, 28, 30, 34, 40, 42, 46, 52, 54, 58]
        assert list(post_order_lst) == [5, 7, 11, 17, 19, 23, 29, 31, 35, 41, 43, 47, 53, 55, 59]

        segment_mask = np.array(
            [
                [False, False],
                [False, True],
                [True, False],
                [True, True],
                [False, False],
            ]
        )
        call_i = np.array([0])
        pre_sim_lst = List.empty_list(typeof(0))
        post_sim_lst = List.empty_list(typeof(0))
        pre_row_lst = List.empty_list(typeof(0))
        post_row_lst = List.empty_list(typeof(0))
        pre_segment_lst = List.empty_list(typeof(0))
        post_segment_lst = List.empty_list(typeof(0))
        order_lst = List.empty_list(typeof(0))
        post_order_lst = List.empty_list(typeof(0))
        _ = vbt.Portfolio.from_order_func(
            price_wide,
            order_func_nb,
            order_lst,
            group_by=np.array([0, 0, 1]),
            pre_sim_func_nb=pre_sim_func_nb,
            pre_sim_args=(call_i, pre_sim_lst),
            post_sim_func_nb=post_sim_func_nb,
            post_sim_args=(call_i, post_sim_lst),
            pre_row_func_nb=pre_row_func_nb,
            pre_row_args=(pre_row_lst,),
            post_row_func_nb=post_row_func_nb,
            post_row_args=(post_row_lst,),
            pre_segment_func_nb=pre_segment_func_nb,
            pre_segment_args=(pre_segment_lst,),
            post_segment_func_nb=post_segment_func_nb,
            post_segment_args=(post_segment_lst,),
            post_order_func_nb=post_order_func_nb,
            post_order_args=(post_order_lst,),
            segment_mask=segment_mask,
            call_pre_segment=True,
            call_post_segment=True,
            row_wise=True,
            template_mapping=dict(np=np),
        )
        assert call_i[0] == 44
        assert list(pre_sim_lst) == [1]
        assert list(post_sim_lst) == [44]
        assert list(pre_row_lst) == [2, 8, 16, 26, 38]
        assert list(post_row_lst) == [7, 15, 25, 37, 43]
        assert list(pre_segment_lst) == [3, 5, 9, 11, 17, 23, 27, 33, 39, 41]
        assert list(post_segment_lst) == [4, 6, 10, 14, 22, 24, 32, 36, 40, 42]
        assert list(order_lst) == [12, 18, 20, 28, 30, 34]
        assert list(post_order_lst) == [13, 19, 21, 29, 31, 35]

        call_i = np.array([0])
        pre_sim_lst = List.empty_list(typeof(0))
        post_sim_lst = List.empty_list(typeof(0))
        pre_row_lst = List.empty_list(typeof(0))
        post_row_lst = List.empty_list(typeof(0))
        pre_segment_lst = List.empty_list(typeof(0))
        post_segment_lst = List.empty_list(typeof(0))
        order_lst = List.empty_list(typeof(0))
        post_order_lst = List.empty_list(typeof(0))
        _ = vbt.Portfolio.from_order_func(
            price_wide,
            order_func_nb,
            order_lst,
            group_by=np.array([0, 0, 1]),
            pre_sim_func_nb=pre_sim_func_nb,
            pre_sim_args=(call_i, pre_sim_lst),
            post_sim_func_nb=post_sim_func_nb,
            post_sim_args=(call_i, post_sim_lst),
            pre_row_func_nb=pre_row_func_nb,
            pre_row_args=(pre_row_lst,),
            post_row_func_nb=post_row_func_nb,
            post_row_args=(post_row_lst,),
            pre_segment_func_nb=pre_segment_func_nb,
            pre_segment_args=(pre_segment_lst,),
            post_segment_func_nb=post_segment_func_nb,
            post_segment_args=(post_segment_lst,),
            post_order_func_nb=post_order_func_nb,
            post_order_args=(post_order_lst,),
            segment_mask=segment_mask,
            call_pre_segment=False,
            call_post_segment=False,
            row_wise=True,
            template_mapping=dict(np=np),
        )
        assert call_i[0] == 32
        assert list(pre_sim_lst) == [1]
        assert list(post_sim_lst) == [32]
        assert list(pre_row_lst) == [2, 4, 10, 18, 30]
        assert list(post_row_lst) == [3, 9, 17, 29, 31]
        assert list(pre_segment_lst) == [5, 11, 19, 25]
        assert list(post_segment_lst) == [8, 16, 24, 28]
        assert list(order_lst) == [6, 12, 14, 20, 22, 26]
        assert list(post_order_lst) == [7, 13, 15, 21, 23, 27]

    def test_func_calls_row_wise_flexible(self):
        @njit
        def pre_sim_func_nb(c, call_i, pre_sim_lst, sub_arg):
            if sub_arg != 15:
                raise ValueError
            call_i[0] += 1
            pre_sim_lst.append(call_i[0])
            return (call_i,)

        @njit
        def post_sim_func_nb(c, call_i, post_sim_lst, sub_arg):
            if sub_arg != 15:
                raise ValueError
            call_i[0] += 1
            post_sim_lst.append(call_i[0])
            return (call_i,)

        @njit
        def pre_row_func_nb(c, call_i, pre_row_lst, sub_arg):
            if sub_arg != 15:
                raise ValueError
            call_i[0] += 1
            pre_row_lst.append(call_i[0])
            return (call_i,)

        @njit
        def post_row_func_nb(c, call_i, post_row_lst, sub_arg):
            if sub_arg != 15:
                raise ValueError
            call_i[0] += 1
            post_row_lst.append(call_i[0])
            return (call_i,)

        @njit
        def pre_segment_func_nb(c, call_i, pre_segment_lst, sub_arg):
            if sub_arg != 15:
                raise ValueError
            call_i[0] += 1
            pre_segment_lst.append(call_i[0])
            return (call_i,)

        @njit
        def post_segment_func_nb(c, call_i, post_segment_lst, sub_arg):
            if sub_arg != 15:
                raise ValueError
            call_i[0] += 1
            post_segment_lst.append(call_i[0])
            return (call_i,)

        @njit
        def flex_order_func_nb(c, call_i, order_lst, sub_arg):
            if sub_arg != 15:
                raise ValueError
            call_i[0] += 1
            order_lst.append(call_i[0])
            col = c.from_col + c.call_idx
            if c.call_idx < c.group_len:
                return col, NoOrder
            return -1, NoOrder

        @njit
        def post_order_func_nb(c, call_i, post_order_lst, sub_arg):
            if sub_arg != 15:
                raise ValueError
            call_i[0] += 1
            post_order_lst.append(call_i[0])

        sub_arg = vbt.RepEval("np.prod([target_shape[0], target_shape[1]])")

        call_i = np.array([0])
        pre_sim_lst = List.empty_list(typeof(0))
        post_sim_lst = List.empty_list(typeof(0))
        pre_row_lst = List.empty_list(typeof(0))
        post_row_lst = List.empty_list(typeof(0))
        pre_segment_lst = List.empty_list(typeof(0))
        post_segment_lst = List.empty_list(typeof(0))
        order_lst = List.empty_list(typeof(0))
        post_order_lst = List.empty_list(typeof(0))
        _ = vbt.Portfolio.from_order_func(
            price_wide,
            flex_order_func_nb,
            order_lst,
            sub_arg,
            group_by=np.array([0, 0, 1]),
            pre_sim_func_nb=pre_sim_func_nb,
            pre_sim_args=(call_i, pre_sim_lst, sub_arg),
            post_sim_func_nb=post_sim_func_nb,
            post_sim_args=(call_i, post_sim_lst, sub_arg),
            pre_row_func_nb=pre_row_func_nb,
            pre_row_args=(pre_row_lst, sub_arg),
            post_row_func_nb=post_row_func_nb,
            post_row_args=(post_row_lst, sub_arg),
            pre_segment_func_nb=pre_segment_func_nb,
            pre_segment_args=(pre_segment_lst, sub_arg),
            post_segment_func_nb=post_segment_func_nb,
            post_segment_args=(post_segment_lst, sub_arg),
            post_order_func_nb=post_order_func_nb,
            post_order_args=(post_order_lst, sub_arg),
            row_wise=True,
            flexible=True,
            template_mapping=dict(np=np),
        )
        assert call_i[0] == 72
        assert list(pre_sim_lst) == [1]
        assert list(post_sim_lst) == [72]
        assert list(pre_row_lst) == [2, 16, 30, 44, 58]
        assert list(post_row_lst) == [15, 29, 43, 57, 71]
        assert list(pre_segment_lst) == [3, 10, 17, 24, 31, 38, 45, 52, 59, 66]
        assert list(post_segment_lst) == [9, 14, 23, 28, 37, 42, 51, 56, 65, 70]
        assert list(order_lst) == [
            4,
            6,
            8,
            11,
            13,
            18,
            20,
            22,
            25,
            27,
            32,
            34,
            36,
            39,
            41,
            46,
            48,
            50,
            53,
            55,
            60,
            62,
            64,
            67,
            69,
        ]
        assert list(post_order_lst) == [5, 7, 12, 19, 21, 26, 33, 35, 40, 47, 49, 54, 61, 63, 68]

        segment_mask = np.array(
            [
                [False, False],
                [False, True],
                [True, False],
                [True, True],
                [False, False],
            ]
        )
        call_i = np.array([0])
        pre_sim_lst = List.empty_list(typeof(0))
        post_sim_lst = List.empty_list(typeof(0))
        pre_row_lst = List.empty_list(typeof(0))
        post_row_lst = List.empty_list(typeof(0))
        pre_segment_lst = List.empty_list(typeof(0))
        post_segment_lst = List.empty_list(typeof(0))
        order_lst = List.empty_list(typeof(0))
        post_order_lst = List.empty_list(typeof(0))
        _ = vbt.Portfolio.from_order_func(
            price_wide,
            flex_order_func_nb,
            order_lst,
            sub_arg,
            group_by=np.array([0, 0, 1]),
            pre_sim_func_nb=pre_sim_func_nb,
            pre_sim_args=(call_i, pre_sim_lst, sub_arg),
            post_sim_func_nb=post_sim_func_nb,
            post_sim_args=(call_i, post_sim_lst, sub_arg),
            pre_row_func_nb=pre_row_func_nb,
            pre_row_args=(pre_row_lst, sub_arg),
            post_row_func_nb=post_row_func_nb,
            post_row_args=(post_row_lst, sub_arg),
            pre_segment_func_nb=pre_segment_func_nb,
            pre_segment_args=(pre_segment_lst, sub_arg),
            post_segment_func_nb=post_segment_func_nb,
            post_segment_args=(post_segment_lst, sub_arg),
            post_order_func_nb=post_order_func_nb,
            post_order_args=(post_order_lst, sub_arg),
            segment_mask=segment_mask,
            call_pre_segment=True,
            call_post_segment=True,
            row_wise=True,
            flexible=True,
            template_mapping=dict(np=np),
        )
        assert call_i[0] == 48
        assert list(pre_sim_lst) == [1]
        assert list(post_sim_lst) == [48]
        assert list(pre_row_lst) == [2, 8, 17, 28, 42]
        assert list(post_row_lst) == [7, 16, 27, 41, 47]
        assert list(pre_segment_lst) == [3, 5, 9, 11, 18, 25, 29, 36, 43, 45]
        assert list(post_segment_lst) == [4, 6, 10, 15, 24, 26, 35, 40, 44, 46]
        assert list(order_lst) == [12, 14, 19, 21, 23, 30, 32, 34, 37, 39]
        assert list(post_order_lst) == [13, 20, 22, 31, 33, 38]

        call_i = np.array([0])
        pre_sim_lst = List.empty_list(typeof(0))
        post_sim_lst = List.empty_list(typeof(0))
        pre_row_lst = List.empty_list(typeof(0))
        post_row_lst = List.empty_list(typeof(0))
        pre_segment_lst = List.empty_list(typeof(0))
        post_segment_lst = List.empty_list(typeof(0))
        order_lst = List.empty_list(typeof(0))
        post_order_lst = List.empty_list(typeof(0))
        _ = vbt.Portfolio.from_order_func(
            price_wide,
            flex_order_func_nb,
            order_lst,
            sub_arg,
            group_by=np.array([0, 0, 1]),
            pre_sim_func_nb=pre_sim_func_nb,
            pre_sim_args=(call_i, pre_sim_lst, sub_arg),
            post_sim_func_nb=post_sim_func_nb,
            post_sim_args=(call_i, post_sim_lst, sub_arg),
            pre_row_func_nb=pre_row_func_nb,
            pre_row_args=(pre_row_lst, sub_arg),
            post_row_func_nb=post_row_func_nb,
            post_row_args=(post_row_lst, sub_arg),
            pre_segment_func_nb=pre_segment_func_nb,
            pre_segment_args=(pre_segment_lst, sub_arg),
            post_segment_func_nb=post_segment_func_nb,
            post_segment_args=(post_segment_lst, sub_arg),
            post_order_func_nb=post_order_func_nb,
            post_order_args=(post_order_lst, sub_arg),
            segment_mask=segment_mask,
            call_pre_segment=False,
            call_post_segment=False,
            row_wise=True,
            flexible=True,
            template_mapping=dict(np=np),
        )
        assert call_i[0] == 36
        assert list(pre_sim_lst) == [1]
        assert list(post_sim_lst) == [36]
        assert list(pre_row_lst) == [2, 4, 11, 20, 34]
        assert list(post_row_lst) == [3, 10, 19, 33, 35]
        assert list(pre_segment_lst) == [5, 12, 21, 28]
        assert list(post_segment_lst) == [9, 18, 27, 32]
        assert list(order_lst) == [6, 8, 13, 15, 17, 22, 24, 26, 29, 31]
        assert list(post_order_lst) == [7, 14, 16, 23, 25, 30]

    @pytest.mark.parametrize("test_row_wise", [False, True])
    @pytest.mark.parametrize("test_flexible", [False, True])
    def test_max_orders(self, test_row_wise, test_flexible):
        order_func = flex_order_func_nb if test_flexible else order_func_nb
        _ = vbt.Portfolio.from_order_func(
            price_wide, order_func, np.asarray(np.inf), row_wise=test_row_wise, flexible=test_flexible
        )
        _ = vbt.Portfolio.from_order_func(
            price_wide, order_func, np.asarray(np.inf), row_wise=test_row_wise, max_orders=15, flexible=test_flexible
        )
        with pytest.raises(Exception):
            _ = vbt.Portfolio.from_order_func(
                price_wide,
                order_func,
                np.asarray(np.inf),
                row_wise=test_row_wise,
                max_orders=14,
                flexible=test_flexible,
            )

    @pytest.mark.parametrize("test_row_wise", [False, True])
    @pytest.mark.parametrize("test_flexible", [False, True])
    def test_max_logs(self, test_row_wise, test_flexible):
        log_order_func = log_flex_order_func_nb if test_flexible else log_order_func_nb
        _ = vbt.Portfolio.from_order_func(
            price_wide, log_order_func, np.asarray(np.inf), row_wise=test_row_wise, flexible=test_flexible
        )
        _ = vbt.Portfolio.from_order_func(
            price_wide, log_order_func, np.asarray(np.inf), row_wise=test_row_wise, max_logs=15, flexible=test_flexible
        )
        with pytest.raises(Exception):
            _ = vbt.Portfolio.from_order_func(
                price_wide,
                log_order_func,
                np.asarray(np.inf),
                row_wise=test_row_wise,
                max_logs=14,
                flexible=test_flexible,
            )

    @pytest.mark.parametrize("test_row_wise", [False, True])
    @pytest.mark.parametrize("test_flexible", [False, True])
    def test_segment_mask_bool_and_int(self, test_row_wise, test_flexible):
        order_func = flex_order_func_nb if test_flexible else order_func_nb

        pf_false = vbt.Portfolio.from_order_func(
            price,
            order_func,
            np.asarray(1.0),
            segment_mask=False,
            row_wise=test_row_wise,
            flexible=test_flexible,
        )
        pf_np_false = vbt.Portfolio.from_order_func(
            price,
            order_func,
            np.asarray(1.0),
            segment_mask=np.bool_(False),
            row_wise=test_row_wise,
            flexible=test_flexible,
        )
        assert pf_false.orders.count() == 0
        record_arrays_close(pf_false.order_records, pf_np_false.order_records)

        pf_true = vbt.Portfolio.from_order_func(
            price,
            order_func,
            np.asarray(1.0),
            segment_mask=True,
            row_wise=test_row_wise,
            flexible=test_flexible,
        )
        pf_default = vbt.Portfolio.from_order_func(
            price,
            order_func,
            np.asarray(1.0),
            segment_mask=None,
            row_wise=test_row_wise,
            flexible=test_flexible,
        )
        record_arrays_close(pf_true.order_records, pf_default.order_records)

        pf_step = vbt.Portfolio.from_order_func(
            price,
            order_func,
            np.asarray(1.0),
            segment_mask=2,
            row_wise=test_row_wise,
            flexible=test_flexible,
        )
        np.testing.assert_array_equal(pf_step.order_records["idx"], np.array([0, 2, 4]))

        # Verify broadcasted mask shape and values for grouped multi-column input
        captured = []

        def post_sim_func(c, lst):
            lst.append(c.segment_mask)

        pf_grouped_false = vbt.Portfolio.from_order_func(
            price_wide,
            order_func.py_func,
            np.asarray(1.0),
            group_by=np.array([0, 0, 1]),
            segment_mask=False,
            post_sim_func_nb=post_sim_func,
            post_sim_args=(captured,),
            row_wise=test_row_wise,
            flexible=test_flexible,
            use_numba=False,
        )
        assert len(pf_grouped_false.order_records) == 0
        np.testing.assert_array_equal(pf_grouped_false.orders.count().values, np.array([0, 0]))
        assert captured[0].dtype == np.bool_
        np.testing.assert_array_equal(captured[0], np.full((price_wide.shape[0], 2), False))


# ############# Portfolio ############# #

price_na = pd.DataFrame(
    {"a": [np.nan, 2.0, 3.0, 4.0, 5.0], "b": [1.0, 2.0, np.nan, 4.0, 5.0], "c": [1.0, 2.0, 3.0, 4.0, np.nan]},
    index=price.index,
)
order_size_new = pd.Series([1.0, 0.1, -1.0, -0.1, 1.0])
directions = ["longonly", "shortonly", "both"]
group_by = pd.Index(["first", "first", "second"], name="group")

pf = vbt.Portfolio.from_orders(
    price_na,
    order_size_new,
    size_type="amount",
    direction=directions,
    fees=0.01,
    fixed_fees=0.1,
    slippage=0.01,
    log=True,
    call_seq="reversed",
    group_by=None,
    init_cash=[100.0, 100.0, 100.0],
    freq="1D",
    attach_call_seq=True,
)  # independent

pf_grouped = vbt.Portfolio.from_orders(
    price_na,
    order_size_new,
    size_type="amount",
    direction=directions,
    fees=0.01,
    fixed_fees=0.1,
    slippage=0.01,
    log=True,
    call_seq="reversed",
    group_by=group_by,
    cash_sharing=False,
    init_cash=[100.0, 100.0, 100.0],
    freq="1D",
    attach_call_seq=True,
)  # grouped

pf_shared = vbt.Portfolio.from_orders(
    price_na,
    order_size_new,
    size_type="amount",
    direction=directions,
    fees=0.01,
    fixed_fees=0.1,
    slippage=0.01,
    log=True,
    call_seq="reversed",
    group_by=group_by,
    cash_sharing=True,
    init_cash=[200.0, 100.0],
    freq="1D",
    attach_call_seq=True,
)  # shared


class TestPortfolio:
    def test_config(self, tmp_path):
        pf2 = pf.copy()
        pf2._metrics = pf2._metrics.copy()
        pf2.metrics["hello"] = "world"
        pf2._subplots = pf2.subplots.copy()
        pf2.subplots["hello"] = "world"
        assert vbt.Portfolio.loads(pf2["a"].dumps()) == pf2["a"]
        assert vbt.Portfolio.loads(pf2.dumps()) == pf2
        pf2.save(tmp_path / "pf")
        assert vbt.Portfolio.load(tmp_path / "pf") == pf2

    def test_pickle(self):
        prev_caching = dict(vbt.settings.caching)
        vbt.settings.caching.reset()
        try:
            assert copy(pf).close is pf.close
            pf_cached = pf.copy()
            expected_stats = pf_cached.stats(column="a", group_by=False)
            for serializer in (pickle, ForkingPickler, dill):
                unpickled = serializer.loads(serializer.dumps(pf_cached))
                assert unpickled == pf_cached
                pd.testing.assert_series_equal(unpickled.stats(column="a", group_by=False), expected_stats)
        finally:
            vbt.settings.caching.update(prev_caching, force=True)

    def test_wrapper(self):
        pd.testing.assert_index_equal(pf.wrapper.index, price_na.index)
        pd.testing.assert_index_equal(pf.wrapper.columns, price_na.columns)
        assert pf.wrapper.ndim == 2
        assert pf.wrapper.grouper.group_by is None
        assert pf.wrapper.grouper.allow_enable
        assert pf.wrapper.grouper.allow_disable
        assert pf.wrapper.grouper.allow_modify
        pd.testing.assert_index_equal(pf_grouped.wrapper.index, price_na.index)
        pd.testing.assert_index_equal(pf_grouped.wrapper.columns, price_na.columns)
        assert pf_grouped.wrapper.ndim == 2
        pd.testing.assert_index_equal(pf_grouped.wrapper.grouper.group_by, group_by)
        assert pf_grouped.wrapper.grouper.allow_enable
        assert pf_grouped.wrapper.grouper.allow_disable
        assert pf_grouped.wrapper.grouper.allow_modify
        pd.testing.assert_index_equal(pf_shared.wrapper.index, price_na.index)
        pd.testing.assert_index_equal(pf_shared.wrapper.columns, price_na.columns)
        assert pf_shared.wrapper.ndim == 2
        pd.testing.assert_index_equal(pf_shared.wrapper.grouper.group_by, group_by)
        assert not pf_shared.wrapper.grouper.allow_enable
        assert pf_shared.wrapper.grouper.allow_disable
        assert not pf_shared.wrapper.grouper.allow_modify

    def test_indexing(self):
        assert pf["a"].wrapper == pf.wrapper["a"]
        assert pf["a"].orders == pf.orders["a"]
        assert pf["a"].logs == pf.logs["a"]
        assert pf["a"].init_cash == pf.init_cash["a"]
        pd.testing.assert_series_equal(pf["a"].call_seq, pf.call_seq["a"])

        assert pf["c"].wrapper == pf.wrapper["c"]
        assert pf["c"].orders == pf.orders["c"]
        assert pf["c"].logs == pf.logs["c"]
        assert pf["c"].init_cash == pf.init_cash["c"]
        pd.testing.assert_series_equal(pf["c"].call_seq, pf.call_seq["c"])

        assert pf[["c"]].wrapper == pf.wrapper[["c"]]
        assert pf[["c"]].orders == pf.orders[["c"]]
        assert pf[["c"]].logs == pf.logs[["c"]]
        pd.testing.assert_series_equal(pf[["c"]].init_cash, pf.init_cash[["c"]])
        pd.testing.assert_frame_equal(pf[["c"]].call_seq, pf.call_seq[["c"]])

        assert pf_grouped["first"].wrapper == pf_grouped.wrapper["first"]
        assert pf_grouped["first"].orders == pf_grouped.orders["first"]
        assert pf_grouped["first"].logs == pf_grouped.logs["first"]
        assert pf_grouped["first"].init_cash == pf_grouped.init_cash["first"]
        pd.testing.assert_frame_equal(pf_grouped["first"].call_seq, pf_grouped.call_seq[["a", "b"]])

        assert pf_grouped[["first"]].wrapper == pf_grouped.wrapper[["first"]]
        assert pf_grouped[["first"]].orders == pf_grouped.orders[["first"]]
        assert pf_grouped[["first"]].logs == pf_grouped.logs[["first"]]
        pd.testing.assert_series_equal(pf_grouped[["first"]].init_cash, pf_grouped.init_cash[["first"]])
        pd.testing.assert_frame_equal(pf_grouped[["first"]].call_seq, pf_grouped.call_seq[["a", "b"]])

        assert pf_grouped["second"].wrapper == pf_grouped.wrapper["second"]
        assert pf_grouped["second"].orders == pf_grouped.orders["second"]
        assert pf_grouped["second"].logs == pf_grouped.logs["second"]
        assert pf_grouped["second"].init_cash == pf_grouped.init_cash["second"]
        pd.testing.assert_series_equal(pf_grouped["second"].call_seq, pf_grouped.call_seq["c"])

        assert pf_grouped[["second"]].orders == pf_grouped.orders[["second"]]
        assert pf_grouped[["second"]].wrapper == pf_grouped.wrapper[["second"]]
        assert pf_grouped[["second"]].orders == pf_grouped.orders[["second"]]
        assert pf_grouped[["second"]].logs == pf_grouped.logs[["second"]]
        pd.testing.assert_series_equal(pf_grouped[["second"]].init_cash, pf_grouped.init_cash[["second"]])
        pd.testing.assert_frame_equal(pf_grouped[["second"]].call_seq, pf_grouped.call_seq[["c"]])

        assert pf_shared["first"].wrapper == pf_shared.wrapper["first"]
        assert pf_shared["first"].orders == pf_shared.orders["first"]
        assert pf_shared["first"].logs == pf_shared.logs["first"]
        assert pf_shared["first"].init_cash == pf_shared.init_cash["first"]
        pd.testing.assert_frame_equal(pf_shared["first"].call_seq, pf_shared.call_seq[["a", "b"]])

        assert pf_shared[["first"]].orders == pf_shared.orders[["first"]]
        assert pf_shared[["first"]].wrapper == pf_shared.wrapper[["first"]]
        assert pf_shared[["first"]].orders == pf_shared.orders[["first"]]
        assert pf_shared[["first"]].logs == pf_shared.logs[["first"]]
        pd.testing.assert_series_equal(pf_shared[["first"]].init_cash, pf_shared.init_cash[["first"]])
        pd.testing.assert_frame_equal(pf_shared[["first"]].call_seq, pf_shared.call_seq[["a", "b"]])

        assert pf_shared["second"].wrapper == pf_shared.wrapper["second"]
        assert pf_shared["second"].orders == pf_shared.orders["second"]
        assert pf_shared["second"].logs == pf_shared.logs["second"]
        assert pf_shared["second"].init_cash == pf_shared.init_cash["second"]
        pd.testing.assert_series_equal(pf_shared["second"].call_seq, pf_shared.call_seq["c"])

        assert pf_shared[["second"]].wrapper == pf_shared.wrapper[["second"]]
        assert pf_shared[["second"]].orders == pf_shared.orders[["second"]]
        assert pf_shared[["second"]].logs == pf_shared.logs[["second"]]
        pd.testing.assert_series_equal(pf_shared[["second"]].init_cash, pf_shared.init_cash[["second"]])
        pd.testing.assert_frame_equal(pf_shared[["second"]].call_seq, pf_shared.call_seq[["c"]])

    @pytest.mark.parametrize("cash_sharing", [False, True])
    @pytest.mark.parametrize(
        "groups,col_idxs,asset_values,unshared_init_cash",
        [
            (
                ["G1", "G1", "G2", "G2", "G3", "G3"],
                [4, 5, 0, 1, 2, 3],
                [[60.0, 20.0, 40.0], [66.0, 22.0, 36.0], [68.0, 24.0, 38.0]],
                [200.0, 200.0, 200.0],
            ),
            (
                ["G1", "G2", "G2", "G3", "G3", "G3"],
                [3, 4, 5, 0, 1, 2],
                [[80.0, 10.0, 30.0], [84.0, 11.0, 29.0], [87.0, 12.0, 31.0]],
                [300.0, 100.0, 200.0],
            ),
        ],
    )
    def test_group_selection_membership(self, cash_sharing, groups, col_idxs, asset_values, unshared_init_cash):
        # Buy one unit of each asset at row zero, then hold. Prices independently determine group assets.
        close = pd.DataFrame(
            [
                [10.0, 10.0, 20.0, 20.0, 30.0, 30.0],
                [11.0, 11.0, 18.0, 18.0, 33.0, 33.0],
                [12.0, 12.0, 19.0, 19.0, 34.0, 34.0],
            ],
            columns=pd.Index(list("abcdef"), name="asset"),
        )
        size = np.zeros((3, 6))
        size[0] = 1.0
        pf = vbt.Portfolio.from_orders(
            close,
            size,
            init_cash=[150.0, 250.0, 400.0] if cash_sharing else 100.0,
            fees=0.0,
            group_by=pd.Index(groups, name="strategy"),
            cash_sharing=cash_sharing,
            call_seq="reversed",
            attach_call_seq=True,
        )
        before = pf.orders.values.tobytes()
        selected = pf.iloc[[2, 0, 1]]
        columns = pd.Index(["G3", "G1", "G2"], name="strategy")
        initial = np.array([400.0, 150.0, 250.0] if cash_sharing else unshared_init_cash)
        assets = np.array(asset_values)
        # Cash is initial capital less row-zero purchase costs; no later order changes those holdings.
        cash = np.broadcast_to(initial - assets[0], (3, 3))
        pd.testing.assert_frame_equal(selected.cash(), pd.DataFrame(cash, columns=columns))
        pd.testing.assert_frame_equal(selected.asset_value(), pd.DataFrame(assets, columns=columns))
        expected_value = pd.DataFrame(cash + assets, columns=columns)
        pd.testing.assert_frame_equal(selected.value(), expected_value)
        pd.testing.assert_frame_equal(pf.iloc[:].value(), expected_value[["G1", "G2", "G3"]])
        pd.testing.assert_series_equal(selected.init_cash, pd.Series(initial, index=columns, name="init_cash"))
        pd.testing.assert_frame_equal(selected.close, close.iloc[:, col_idxs])
        pd.testing.assert_frame_equal(selected.call_seq, pf.call_seq.iloc[:, col_idxs])
        # Selection must preserve record identity and row/column association, including reversed execution.
        source = pf.orders.values
        expected_records = np.concatenate([source[source["col"] == col] for col in col_idxs])
        expected_records["col"] = np.arange(6)
        record_arrays_close(selected.orders.values, expected_records)
        assert pf.orders.values.tobytes() == before
        pd.testing.assert_index_equal(pf.wrapper.grouper.group_by, pd.Index(groups, name="strategy"))

    def test_regroup(self):
        assert pf.regroup(None) == pf
        assert pf.regroup(False) == pf
        assert pf.regroup(group_by) != pf
        pd.testing.assert_index_equal(pf.regroup(group_by).wrapper.grouper.group_by, group_by)
        assert pf_grouped.regroup(None) == pf_grouped
        assert pf_grouped.regroup(False) != pf_grouped
        assert pf_grouped.regroup(False).wrapper.grouper.group_by is None
        assert pf_grouped.regroup(group_by) == pf_grouped
        assert pf_shared.regroup(None) == pf_shared
        with pytest.raises(Exception):
            _ = pf_shared.regroup(False)
        assert pf_shared.regroup(group_by) == pf_shared

    def test_cash_sharing(self):
        assert not pf.cash_sharing
        assert not pf_grouped.cash_sharing
        assert pf_shared.cash_sharing

    def test_call_seq(self):
        pd.testing.assert_frame_equal(
            pf.call_seq,
            pd.DataFrame(
                np.array([[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]]),
                index=price_na.index,
                columns=price_na.columns,
            ),
        )
        pd.testing.assert_frame_equal(
            pf_grouped.call_seq,
            pd.DataFrame(
                np.array([[1, 0, 0], [1, 0, 0], [1, 0, 0], [1, 0, 0], [1, 0, 0]]),
                index=price_na.index,
                columns=price_na.columns,
            ),
        )
        pd.testing.assert_frame_equal(
            pf_shared.call_seq,
            pd.DataFrame(
                np.array([[1, 0, 0], [1, 0, 0], [1, 0, 0], [1, 0, 0], [1, 0, 0]]),
                index=price_na.index,
                columns=price_na.columns,
            ),
        )

    def test_orders(self):
        record_arrays_close(
            pf.orders.values,
            np.array(
                [
                    (0, 0, 1, 0.1, 2.02, 0.10202, 0),
                    (1, 0, 2, 0.1, 2.9699999999999998, 0.10297, 1),
                    (2, 0, 4, 1.0, 5.05, 0.1505, 0),
                    (3, 1, 0, 1.0, 0.99, 0.10990000000000001, 1),
                    (4, 1, 1, 0.1, 1.98, 0.10198, 1),
                    (5, 1, 3, 0.1, 4.04, 0.10404000000000001, 0),
                    (6, 1, 4, 1.0, 4.95, 0.14950000000000002, 1),
                    (7, 2, 0, 1.0, 1.01, 0.1101, 0),
                    (8, 2, 1, 0.1, 2.02, 0.10202, 0),
                    (9, 2, 2, 1.0, 2.9699999999999998, 0.1297, 1),
                    (10, 2, 3, 0.1, 3.96, 0.10396000000000001, 1),
                ],
                dtype=order_dt,
            ),
        )
        result = pd.Series(np.array([3, 4, 4]), index=price_na.columns).rename("count")
        pd.testing.assert_series_equal(pf.orders.count(), result)
        pd.testing.assert_series_equal(pf_grouped.get_orders(group_by=False).count(), result)
        pd.testing.assert_series_equal(pf_shared.get_orders(group_by=False).count(), result)
        result = pd.Series(np.array([7, 4]), index=pd.Index(["first", "second"], dtype="object", name="group")).rename(
            "count"
        )
        pd.testing.assert_series_equal(pf.get_orders(group_by=group_by).count(), result)
        pd.testing.assert_series_equal(pf_grouped.orders.count(), result)
        pd.testing.assert_series_equal(pf_shared.orders.count(), result)

    def test_logs(self):
        record_arrays_close(
            pf.logs.values,
            np.array(
                [
                    (
                        0,
                        0,
                        0,
                        0,
                        100.0,
                        0.0,
                        0.0,
                        100.0,
                        np.nan,
                        100.0,
                        1.0,
                        np.nan,
                        0,
                        0,
                        0.01,
                        0.1,
                        0.01,
                        1e-08,
                        np.inf,
                        np.nan,
                        0.0,
                        False,
                        True,
                        False,
                        True,
                        100.0,
                        0.0,
                        0.0,
                        100.0,
                        np.nan,
                        100.0,
                        np.nan,
                        np.nan,
                        np.nan,
                        -1,
                        1,
                        1,
                        -1,
                    ),
                    (
                        1,
                        0,
                        0,
                        1,
                        100.0,
                        0.0,
                        0.0,
                        100.0,
                        2.0,
                        100.0,
                        0.1,
                        2.0,
                        0,
                        0,
                        0.01,
                        0.1,
                        0.01,
                        1e-08,
                        np.inf,
                        np.nan,
                        0.0,
                        False,
                        True,
                        False,
                        True,
                        99.69598,
                        0.1,
                        0.0,
                        99.69598,
                        2.0,
                        100.0,
                        0.1,
                        2.02,
                        0.10202,
                        0,
                        0,
                        -1,
                        0,
                    ),
                    (
                        2,
                        0,
                        0,
                        2,
                        99.69598,
                        0.1,
                        0.0,
                        99.69598,
                        3.0,
                        99.99598,
                        -1.0,
                        3.0,
                        0,
                        0,
                        0.01,
                        0.1,
                        0.01,
                        1e-08,
                        np.inf,
                        np.nan,
                        0.0,
                        False,
                        True,
                        False,
                        True,
                        99.89001,
                        0.0,
                        0.0,
                        99.89001,
                        3.0,
                        99.99598,
                        0.1,
                        2.9699999999999998,
                        0.10297,
                        1,
                        0,
                        -1,
                        1,
                    ),
                    (
                        3,
                        0,
                        0,
                        3,
                        99.89001,
                        0.0,
                        0.0,
                        99.89001,
                        4.0,
                        99.89001,
                        -0.1,
                        4.0,
                        0,
                        0,
                        0.01,
                        0.1,
                        0.01,
                        1e-08,
                        np.inf,
                        np.nan,
                        0.0,
                        False,
                        True,
                        False,
                        True,
                        99.89001,
                        0.0,
                        0.0,
                        99.89001,
                        4.0,
                        99.89001,
                        np.nan,
                        np.nan,
                        np.nan,
                        -1,
                        2,
                        8,
                        -1,
                    ),
                    (
                        4,
                        0,
                        0,
                        4,
                        99.89001,
                        0.0,
                        0.0,
                        99.89001,
                        5.0,
                        99.89001,
                        1.0,
                        5.0,
                        0,
                        0,
                        0.01,
                        0.1,
                        0.01,
                        1e-08,
                        np.inf,
                        np.nan,
                        0.0,
                        False,
                        True,
                        False,
                        True,
                        94.68951,
                        1.0,
                        0.0,
                        94.68951,
                        5.0,
                        99.89001,
                        1.0,
                        5.05,
                        0.1505,
                        0,
                        0,
                        -1,
                        2,
                    ),
                    (
                        5,
                        1,
                        1,
                        0,
                        100.0,
                        0.0,
                        0.0,
                        100.0,
                        1.0,
                        100.0,
                        1.0,
                        1.0,
                        0,
                        1,
                        0.01,
                        0.1,
                        0.01,
                        1e-08,
                        np.inf,
                        np.nan,
                        0.0,
                        False,
                        True,
                        False,
                        True,
                        100.8801,
                        -1.0,
                        0.99,
                        98.9001,
                        1.0,
                        100.0,
                        1.0,
                        0.99,
                        0.10990000000000001,
                        1,
                        0,
                        -1,
                        3,
                    ),
                    (
                        6,
                        1,
                        1,
                        1,
                        100.8801,
                        -1.0,
                        0.99,
                        98.9001,
                        2.0,
                        98.8801,
                        0.1,
                        2.0,
                        0,
                        1,
                        0.01,
                        0.1,
                        0.01,
                        1e-08,
                        np.inf,
                        np.nan,
                        0.0,
                        False,
                        True,
                        False,
                        True,
                        100.97612,
                        -1.1,
                        1.188,
                        98.60011999999999,
                        2.0,
                        98.8801,
                        0.1,
                        1.98,
                        0.10198,
                        1,
                        0,
                        -1,
                        4,
                    ),
                    (
                        7,
                        1,
                        1,
                        2,
                        100.97612,
                        -1.1,
                        1.188,
                        98.60011999999999,
                        2.0,
                        98.77611999999999,
                        -1.0,
                        np.nan,
                        0,
                        1,
                        0.01,
                        0.1,
                        0.01,
                        1e-08,
                        np.inf,
                        np.nan,
                        0.0,
                        False,
                        True,
                        False,
                        True,
                        100.97612,
                        -1.1,
                        1.188,
                        98.60011999999999,
                        2.0,
                        98.77611999999999,
                        np.nan,
                        np.nan,
                        np.nan,
                        -1,
                        1,
                        1,
                        -1,
                    ),
                    (
                        8,
                        1,
                        1,
                        3,
                        100.97612,
                        -1.1,
                        1.188,
                        98.60011999999999,
                        4.0,
                        96.57611999999999,
                        -0.1,
                        4.0,
                        0,
                        1,
                        0.01,
                        0.1,
                        0.01,
                        1e-08,
                        np.inf,
                        np.nan,
                        0.0,
                        False,
                        True,
                        False,
                        True,
                        100.46808,
                        -1.0,
                        1.08,
                        98.30807999999999,
                        4.0,
                        96.57611999999999,
                        0.1,
                        4.04,
                        0.10404000000000001,
                        0,
                        0,
                        -1,
                        5,
                    ),
                    (
                        9,
                        1,
                        1,
                        4,
                        100.46808,
                        -1.0,
                        1.08,
                        98.30807999999999,
                        5.0,
                        95.46808,
                        1.0,
                        5.0,
                        0,
                        1,
                        0.01,
                        0.1,
                        0.01,
                        1e-08,
                        np.inf,
                        np.nan,
                        0.0,
                        False,
                        True,
                        False,
                        True,
                        105.26858,
                        -2.0,
                        6.03,
                        93.20857999999998,
                        5.0,
                        95.46808,
                        1.0,
                        4.95,
                        0.14950000000000002,
                        1,
                        0,
                        -1,
                        6,
                    ),
                    (
                        10,
                        2,
                        2,
                        0,
                        100.0,
                        0.0,
                        0.0,
                        100.0,
                        1.0,
                        100.0,
                        1.0,
                        1.0,
                        0,
                        2,
                        0.01,
                        0.1,
                        0.01,
                        1e-08,
                        np.inf,
                        np.nan,
                        0.0,
                        False,
                        True,
                        False,
                        True,
                        98.8799,
                        1.0,
                        0.0,
                        98.8799,
                        1.0,
                        100.0,
                        1.0,
                        1.01,
                        0.1101,
                        0,
                        0,
                        -1,
                        7,
                    ),
                    (
                        11,
                        2,
                        2,
                        1,
                        98.8799,
                        1.0,
                        0.0,
                        98.8799,
                        2.0,
                        100.8799,
                        0.1,
                        2.0,
                        0,
                        2,
                        0.01,
                        0.1,
                        0.01,
                        1e-08,
                        np.inf,
                        np.nan,
                        0.0,
                        False,
                        True,
                        False,
                        True,
                        98.57588000000001,
                        1.1,
                        0.0,
                        98.57588000000001,
                        2.0,
                        100.8799,
                        0.1,
                        2.02,
                        0.10202,
                        0,
                        0,
                        -1,
                        8,
                    ),
                    (
                        12,
                        2,
                        2,
                        2,
                        98.57588000000001,
                        1.1,
                        0.0,
                        98.57588000000001,
                        3.0,
                        101.87588000000001,
                        -1.0,
                        3.0,
                        0,
                        2,
                        0.01,
                        0.1,
                        0.01,
                        1e-08,
                        np.inf,
                        np.nan,
                        0.0,
                        False,
                        True,
                        False,
                        True,
                        101.41618000000001,
                        0.10000000000000009,
                        0.0,
                        101.41618000000001,
                        3.0,
                        101.87588000000001,
                        1.0,
                        2.9699999999999998,
                        0.1297,
                        1,
                        0,
                        -1,
                        9,
                    ),
                    (
                        13,
                        2,
                        2,
                        3,
                        101.41618000000001,
                        0.10000000000000009,
                        0.0,
                        101.41618000000001,
                        4.0,
                        101.81618000000002,
                        -0.1,
                        4.0,
                        0,
                        2,
                        0.01,
                        0.1,
                        0.01,
                        1e-08,
                        np.inf,
                        np.nan,
                        0.0,
                        False,
                        True,
                        False,
                        True,
                        101.70822000000001,
                        0.0,
                        0.0,
                        101.70822000000001,
                        4.0,
                        101.81618000000002,
                        0.1,
                        3.96,
                        0.10396000000000001,
                        1,
                        0,
                        -1,
                        10,
                    ),
                    (
                        14,
                        2,
                        2,
                        4,
                        101.70822000000001,
                        0.0,
                        0.0,
                        101.70822000000001,
                        4.0,
                        101.70822000000001,
                        1.0,
                        np.nan,
                        0,
                        2,
                        0.01,
                        0.1,
                        0.01,
                        1e-08,
                        np.inf,
                        np.nan,
                        0.0,
                        False,
                        True,
                        False,
                        True,
                        101.70822000000001,
                        0.0,
                        0.0,
                        101.70822000000001,
                        4.0,
                        101.70822000000001,
                        np.nan,
                        np.nan,
                        np.nan,
                        -1,
                        1,
                        1,
                        -1,
                    ),
                ],
                dtype=log_dt,
            ),
        )
        result = pd.Series(np.array([5, 5, 5]), index=price_na.columns).rename("count")
        pd.testing.assert_series_equal(pf.logs.count(), result)
        pd.testing.assert_series_equal(pf_grouped.get_logs(group_by=False).count(), result)
        pd.testing.assert_series_equal(pf_shared.get_logs(group_by=False).count(), result)
        result = pd.Series(np.array([10, 5]), index=pd.Index(["first", "second"], dtype="object", name="group")).rename(
            "count"
        )
        pd.testing.assert_series_equal(pf.get_logs(group_by=group_by).count(), result)
        pd.testing.assert_series_equal(pf_grouped.logs.count(), result)
        pd.testing.assert_series_equal(pf_shared.logs.count(), result)

    def test_entry_trades(self):
        record_arrays_close(
            pf.entry_trades.values,
            np.array(
                [
                    (
                        0,
                        0,
                        0.1,
                        1,
                        2.02,
                        0.10202,
                        2,
                        2.9699999999999998,
                        0.10297,
                        -0.10999000000000003,
                        -0.5445049504950497,
                        0,
                        1,
                        0,
                    ),
                    (1, 0, 1.0, 4, 5.05, 0.1505, 4, 5.0, 0.0, -0.20049999999999982, -0.03970297029702967, 0, 0, 1),
                    (
                        2,
                        1,
                        1.0,
                        0,
                        0.99,
                        0.10990000000000001,
                        4,
                        4.954285714285714,
                        0.049542857142857145,
                        -4.12372857142857,
                        -4.165382395382394,
                        1,
                        0,
                        2,
                    ),
                    (
                        3,
                        1,
                        0.1,
                        1,
                        1.98,
                        0.10198,
                        4,
                        4.954285714285714,
                        0.004954285714285714,
                        -0.4043628571428571,
                        -2.0422366522366517,
                        1,
                        0,
                        2,
                    ),
                    (
                        4,
                        1,
                        1.0,
                        4,
                        4.95,
                        0.14950000000000002,
                        4,
                        4.954285714285714,
                        0.049542857142857145,
                        -0.20332857142857072,
                        -0.04107647907647893,
                        1,
                        0,
                        2,
                    ),
                    (
                        5,
                        2,
                        1.0,
                        0,
                        1.01,
                        0.1101,
                        3,
                        3.0599999999999996,
                        0.21241818181818184,
                        1.727481818181818,
                        1.71037803780378,
                        0,
                        1,
                        3,
                    ),
                    (
                        6,
                        2,
                        0.1,
                        1,
                        2.02,
                        0.10202,
                        3,
                        3.0599999999999996,
                        0.021241818181818185,
                        -0.019261818181818203,
                        -0.09535553555355546,
                        0,
                        1,
                        3,
                    ),
                ],
                dtype=trade_dt,
            ),
        )
        result = pd.Series(np.array([2, 3, 2]), index=price_na.columns).rename("count")
        pd.testing.assert_series_equal(pf.entry_trades.count(), result)
        pd.testing.assert_series_equal(pf_grouped.get_entry_trades(group_by=False).count(), result)
        pd.testing.assert_series_equal(pf_shared.get_entry_trades(group_by=False).count(), result)
        result = pd.Series(np.array([5, 2]), index=pd.Index(["first", "second"], dtype="object", name="group")).rename(
            "count"
        )
        pd.testing.assert_series_equal(pf.get_entry_trades(group_by=group_by).count(), result)
        pd.testing.assert_series_equal(pf_grouped.entry_trades.count(), result)
        pd.testing.assert_series_equal(pf_shared.entry_trades.count(), result)

    def test_exit_trades(self):
        record_arrays_close(
            pf.exit_trades.values,
            np.array(
                [
                    (
                        0,
                        0,
                        0.1,
                        1,
                        2.02,
                        0.10202,
                        2,
                        2.9699999999999998,
                        0.10297,
                        -0.10999000000000003,
                        -0.5445049504950497,
                        0,
                        1,
                        0,
                    ),
                    (1, 0, 1.0, 4, 5.05, 0.1505, 4, 5.0, 0.0, -0.20049999999999982, -0.03970297029702967, 0, 0, 1),
                    (
                        2,
                        1,
                        0.1,
                        0,
                        1.0799999999999998,
                        0.019261818181818182,
                        3,
                        4.04,
                        0.10404000000000001,
                        -0.4193018181818182,
                        -3.882424242424243,
                        1,
                        1,
                        2,
                    ),
                    (
                        3,
                        1,
                        2.0,
                        0,
                        3.015,
                        0.3421181818181819,
                        4,
                        5.0,
                        0.0,
                        -4.312118181818182,
                        -0.7151108095884214,
                        1,
                        0,
                        2,
                    ),
                    (
                        4,
                        2,
                        1.0,
                        0,
                        1.1018181818181818,
                        0.19283636363636364,
                        2,
                        2.9699999999999998,
                        0.1297,
                        1.5456454545454543,
                        1.4028135313531351,
                        0,
                        1,
                        3,
                    ),
                    (
                        5,
                        2,
                        0.10000000000000009,
                        0,
                        1.1018181818181818,
                        0.019283636363636378,
                        3,
                        3.96,
                        0.10396000000000001,
                        0.1625745454545457,
                        1.4755115511551162,
                        0,
                        1,
                        3,
                    ),
                ],
                dtype=trade_dt,
            ),
        )
        result = pd.Series(np.array([2, 2, 2]), index=price_na.columns).rename("count")
        pd.testing.assert_series_equal(pf.exit_trades.count(), result)
        pd.testing.assert_series_equal(pf_grouped.get_exit_trades(group_by=False).count(), result)
        pd.testing.assert_series_equal(pf_shared.get_exit_trades(group_by=False).count(), result)
        result = pd.Series(np.array([4, 2]), index=pd.Index(["first", "second"], dtype="object", name="group")).rename(
            "count"
        )
        pd.testing.assert_series_equal(pf.get_exit_trades(group_by=group_by).count(), result)
        pd.testing.assert_series_equal(pf_grouped.exit_trades.count(), result)
        pd.testing.assert_series_equal(pf_shared.exit_trades.count(), result)

    def test_positions(self):
        record_arrays_close(
            pf.positions.values,
            np.array(
                [
                    (
                        0,
                        0,
                        0.1,
                        1,
                        2.02,
                        0.10202,
                        2,
                        2.9699999999999998,
                        0.10297,
                        -0.10999000000000003,
                        -0.5445049504950497,
                        0,
                        1,
                        0,
                    ),
                    (1, 0, 1.0, 4, 5.05, 0.1505, 4, 5.0, 0.0, -0.20049999999999982, -0.03970297029702967, 0, 0, 1),
                    (
                        2,
                        1,
                        2.1,
                        0,
                        2.9228571428571426,
                        0.36138000000000003,
                        4,
                        4.954285714285714,
                        0.10404000000000001,
                        -4.731420000000001,
                        -0.7708406647116326,
                        1,
                        0,
                        2,
                    ),
                    (
                        3,
                        2,
                        1.1,
                        0,
                        1.1018181818181818,
                        0.21212000000000003,
                        3,
                        3.06,
                        0.23366000000000003,
                        1.7082200000000003,
                        1.4094224422442245,
                        0,
                        1,
                        3,
                    ),
                ],
                dtype=trade_dt,
            ),
        )
        result = pd.Series(np.array([2, 1, 1]), index=price_na.columns).rename("count")
        pd.testing.assert_series_equal(pf.positions.count(), result)
        pd.testing.assert_series_equal(pf_grouped.get_positions(group_by=False).count(), result)
        pd.testing.assert_series_equal(pf_shared.get_positions(group_by=False).count(), result)
        result = pd.Series(np.array([3, 1]), index=pd.Index(["first", "second"], dtype="object", name="group")).rename(
            "count"
        )
        pd.testing.assert_series_equal(pf.get_positions(group_by=group_by).count(), result)
        pd.testing.assert_series_equal(pf_grouped.positions.count(), result)
        pd.testing.assert_series_equal(pf_shared.positions.count(), result)

    @pytest.mark.parametrize("direction", ["longonly", "shortonly"])
    @pytest.mark.parametrize("trades_type", ["entrytrades", "exittrades", "positions"])
    def test_open_trade_pnl_trailing_nan_close(self, trades_type, direction):
        close = pd.Series([100.0, 110.0, 120.0, np.nan])
        # Half of the position is closed at 110, the other half is still open and last priced at 120
        size = pd.Series([2.0, -1.0, np.nan, np.nan])
        pf = vbt.Portfolio.from_orders(
            close, size, direction=direction, fees=0.01, init_cash=1000, trades_type=trades_type
        )
        total_profit = 30.0 - 3.1 if direction == "longonly" else -30.0 - 3.1
        np.testing.assert_allclose(pf.total_profit(), total_profit)
        np.testing.assert_allclose(pf.trades.pnl.sum(), total_profit)
        np.testing.assert_allclose(pf.get_trades(close=None).pnl.sum(), total_profit)

        # The last price is unknown if close should not be filled
        pf = pf.replace(fillna_close=False)
        assert np.isnan(pf.trades.open.pnl.values).all()

    @pytest.mark.parametrize("fillna_close", [False, True])
    def test_trades_keep_missing_close(self, fillna_close):
        close = pd.Series([100.0, np.nan, 120.0, 130.0])
        size = pd.Series([np.nan, 1.0, np.nan, -1.0])
        pf = vbt.Portfolio.from_orders(close, size, price=[100.0, 110.0, 120.0, 130.0], fillna_close=fillna_close)
        pd.testing.assert_series_equal(pf.trades.close, close)
        # Without a close on the entry bar, the trade is marked at its entry price of 110 and never loses
        assert pf.trades.barwise_profit_factor() == np.inf

    def test_drawdowns(self):
        record_arrays_close(
            pf.drawdowns.values,
            np.array(
                [
                    (0, 0, 0, 1, 4, 4, 100.0, 99.68951, 99.68951, 0),
                    (1, 1, 0, 1, 4, 4, 99.8801, 95.26858, 95.26858, 0),
                    (2, 2, 2, 3, 3, 4, 101.71618000000001, 101.70822000000001, 101.70822000000001, 0),
                ],
                dtype=drawdown_dt,
            ),
        )
        result = pd.Series(np.array([1, 1, 1]), index=price_na.columns).rename("count")
        pd.testing.assert_series_equal(pf.drawdowns.count(), result)
        pd.testing.assert_series_equal(pf_grouped.get_drawdowns(group_by=False).count(), result)
        pd.testing.assert_series_equal(pf_shared.get_drawdowns(group_by=False).count(), result)
        result = pd.Series(np.array([1, 1]), index=pd.Index(["first", "second"], dtype="object", name="group")).rename(
            "count"
        )
        pd.testing.assert_series_equal(pf.get_drawdowns(group_by=group_by).count(), result)
        pd.testing.assert_series_equal(pf_grouped.drawdowns.count(), result)
        pd.testing.assert_series_equal(pf_shared.drawdowns.count(), result)

    def test_close(self):
        pd.testing.assert_frame_equal(pf.close, price_na)
        pd.testing.assert_frame_equal(pf_grouped.close, price_na)
        pd.testing.assert_frame_equal(pf_shared.close, price_na)

    def test_get_filled_close(self):
        pd.testing.assert_frame_equal(pf.get_filled_close(), price_na.ffill().bfill())

    def test_asset_flow(self):
        pd.testing.assert_frame_equal(
            pf.asset_flow(direction="longonly"),
            pd.DataFrame(
                np.array([[0.0, 0.0, 1.0], [0.1, 0.0, 0.1], [-0.1, 0.0, -1.0], [0.0, 0.0, -0.1], [1.0, 0.0, 0.0]]),
                index=price_na.index,
                columns=price_na.columns,
            ),
        )
        pd.testing.assert_frame_equal(
            pf.asset_flow(direction="shortonly"),
            pd.DataFrame(
                np.array([[0.0, 1.0, 0.0], [0.0, 0.1, 0.0], [0.0, 0.0, 0.0], [0.0, -0.1, 0.0], [0.0, 1.0, 0.0]]),
                index=price_na.index,
                columns=price_na.columns,
            ),
        )
        result = pd.DataFrame(
            np.array([[0.0, -1.0, 1.0], [0.1, -0.1, 0.1], [-0.1, 0.0, -1.0], [0.0, 0.1, -0.1], [1.0, -1.0, 0.0]]),
            index=price_na.index,
            columns=price_na.columns,
        )
        pd.testing.assert_frame_equal(pf.asset_flow(), result)
        pd.testing.assert_frame_equal(pf_grouped.asset_flow(), result)
        pd.testing.assert_frame_equal(pf_shared.asset_flow(), result)

    def test_assets(self):
        pd.testing.assert_frame_equal(
            pf.assets(direction="longonly"),
            pd.DataFrame(
                np.array([[0.0, 0.0, 1.0], [0.1, 0.0, 1.1], [0.0, 0.0, 0.1], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
                index=price_na.index,
                columns=price_na.columns,
            ),
        )
        pd.testing.assert_frame_equal(
            pf.assets(direction="shortonly"),
            pd.DataFrame(
                np.array([[0.0, 1.0, 0.0], [0.0, 1.1, 0.0], [0.0, 1.1, 0.0], [0.0, 1.0, 0.0], [0.0, 2.0, 0.0]]),
                index=price_na.index,
                columns=price_na.columns,
            ),
        )
        result = pd.DataFrame(
            np.array([[0.0, -1.0, 1.0], [0.1, -1.1, 1.1], [0.0, -1.1, 0.1], [0.0, -1.0, 0.0], [1.0, -2.0, 0.0]]),
            index=price_na.index,
            columns=price_na.columns,
        )
        pd.testing.assert_frame_equal(pf.assets(), result)
        pd.testing.assert_frame_equal(pf_grouped.assets(), result)
        pd.testing.assert_frame_equal(pf_shared.assets(), result)

    def test_position_mask(self):
        pd.testing.assert_frame_equal(
            pf.position_mask(direction="longonly"),
            pd.DataFrame(
                np.array(
                    [
                        [False, False, True],
                        [True, False, True],
                        [False, False, True],
                        [False, False, False],
                        [True, False, False],
                    ]
                ),
                index=price_na.index,
                columns=price_na.columns,
            ),
        )
        pd.testing.assert_frame_equal(
            pf.position_mask(direction="shortonly"),
            pd.DataFrame(
                np.array(
                    [
                        [False, True, False],
                        [False, True, False],
                        [False, True, False],
                        [False, True, False],
                        [False, True, False],
                    ]
                ),
                index=price_na.index,
                columns=price_na.columns,
            ),
        )
        result = pd.DataFrame(
            np.array(
                [
                    [False, True, True],
                    [True, True, True],
                    [False, True, True],
                    [False, True, False],
                    [True, True, False],
                ]
            ),
            index=price_na.index,
            columns=price_na.columns,
        )
        pd.testing.assert_frame_equal(pf.position_mask(), result)
        pd.testing.assert_frame_equal(pf_grouped.position_mask(group_by=False), result)
        pd.testing.assert_frame_equal(pf_shared.position_mask(group_by=False), result)
        result = pd.DataFrame(
            np.array([[True, True], [True, True], [True, True], [True, False], [True, False]]),
            index=price_na.index,
            columns=pd.Index(["first", "second"], dtype="object", name="group"),
        )
        pd.testing.assert_frame_equal(pf.position_mask(group_by=group_by), result)
        pd.testing.assert_frame_equal(pf_grouped.position_mask(), result)
        pd.testing.assert_frame_equal(pf_shared.position_mask(), result)

    def test_position_coverage(self):
        pd.testing.assert_series_equal(
            pf.position_coverage(direction="longonly"),
            pd.Series(np.array([0.4, 0.0, 0.6]), index=price_na.columns).rename("position_coverage"),
        )
        pd.testing.assert_series_equal(
            pf.position_coverage(direction="shortonly"),
            pd.Series(np.array([0.0, 1.0, 0.0]), index=price_na.columns).rename("position_coverage"),
        )
        result = pd.Series(np.array([0.4, 1.0, 0.6]), index=price_na.columns).rename("position_coverage")
        pd.testing.assert_series_equal(pf.position_coverage(), result)
        pd.testing.assert_series_equal(pf_grouped.position_coverage(group_by=False), result)
        pd.testing.assert_series_equal(pf_shared.position_coverage(group_by=False), result)
        result = pd.Series(np.array([0.7, 0.6]), pd.Index(["first", "second"], dtype="object", name="group")).rename(
            "position_coverage"
        )
        pd.testing.assert_series_equal(pf.position_coverage(group_by=group_by), result)
        pd.testing.assert_series_equal(pf_grouped.position_coverage(), result)
        pd.testing.assert_series_equal(pf_shared.position_coverage(), result)

    def test_cash_flow(self):
        pd.testing.assert_frame_equal(
            pf.cash_flow(free=True),
            pd.DataFrame(
                np.array(
                    [
                        [0.0, -1.0998999999999999, -1.1201],
                        [-0.30402, -0.2999800000000002, -0.3040200000000002],
                        [0.19402999999999998, 0.0, 2.8402999999999996],
                        [0.0, -0.2920400000000002, 0.29204000000000035],
                        [-5.2005, -5.0995, 0.0],
                    ]
                ),
                index=price_na.index,
                columns=price_na.columns,
            ),
        )
        result = pd.DataFrame(
            np.array(
                [
                    [0.0, 0.8801, -1.1201],
                    [-0.30402, 0.09602, -0.30402],
                    [0.19403, 0.0, 2.8403],
                    [0.0, -0.50804, 0.29204],
                    [-5.2005, 4.8005, 0.0],
                ]
            ),
            index=price_na.index,
            columns=price_na.columns,
        )
        pd.testing.assert_frame_equal(pf.cash_flow(), result)
        pd.testing.assert_frame_equal(pf_grouped.cash_flow(group_by=False), result)
        pd.testing.assert_frame_equal(pf_shared.cash_flow(group_by=False), result)
        result = pd.DataFrame(
            np.array([[0.8801, -1.1201], [-0.208, -0.30402], [0.19403, 2.8403], [-0.50804, 0.29204], [-0.4, 0.0]]),
            index=price_na.index,
            columns=pd.Index(["first", "second"], dtype="object", name="group"),
        )
        pd.testing.assert_frame_equal(pf.cash_flow(group_by=group_by), result)
        pd.testing.assert_frame_equal(pf_grouped.cash_flow(), result)
        pd.testing.assert_frame_equal(pf_shared.cash_flow(), result)

    def test_init_cash(self):
        pd.testing.assert_series_equal(
            pf.init_cash, pd.Series(np.array([100.0, 100.0, 100.0]), index=price_na.columns).rename("init_cash")
        )
        pd.testing.assert_series_equal(
            pf_grouped.get_init_cash(group_by=False),
            pd.Series(np.array([100.0, 100.0, 100.0]), index=price_na.columns).rename("init_cash"),
        )
        pd.testing.assert_series_equal(
            pf_shared.get_init_cash(group_by=False),
            pd.Series(np.array([200.0, 200.0, 100.0]), index=price_na.columns).rename("init_cash"),
        )
        result = pd.Series(
            np.array([200.0, 100.0]), pd.Index(["first", "second"], dtype="object", name="group")
        ).rename("init_cash")
        pd.testing.assert_series_equal(pf.get_init_cash(group_by=group_by), result)
        pd.testing.assert_series_equal(pf_grouped.init_cash, result)
        pd.testing.assert_series_equal(pf_shared.init_cash, result)
        pd.testing.assert_series_equal(
            vbt.Portfolio.from_orders(price_na, 1000.0, init_cash=InitCashMode.Auto, group_by=None).init_cash,
            pd.Series(np.array([14000.0, 12000.0, 10000.0]), index=price_na.columns).rename("init_cash"),
        )
        pd.testing.assert_series_equal(
            vbt.Portfolio.from_orders(price_na, 1000.0, init_cash=InitCashMode.Auto, group_by=group_by).init_cash,
            pd.Series(
                np.array([26000.0, 10000.0]), index=pd.Index(["first", "second"], dtype="object", name="group")
            ).rename("init_cash"),
        )
        pd.testing.assert_series_equal(
            vbt.Portfolio.from_orders(
                price_na, 1000.0, init_cash=InitCashMode.Auto, group_by=group_by, cash_sharing=True
            ).init_cash,
            pd.Series(
                np.array([26000.0, 10000.0]), index=pd.Index(["first", "second"], dtype="object", name="group")
            ).rename("init_cash"),
        )
        pd.testing.assert_series_equal(
            vbt.Portfolio.from_orders(price_na, 1000.0, init_cash=InitCashMode.AutoAlign, group_by=None).init_cash,
            pd.Series(np.array([14000.0, 14000.0, 14000.0]), index=price_na.columns).rename("init_cash"),
        )
        pd.testing.assert_series_equal(
            vbt.Portfolio.from_orders(price_na, 1000.0, init_cash=InitCashMode.AutoAlign, group_by=group_by).init_cash,
            pd.Series(
                np.array([26000.0, 26000.0]), index=pd.Index(["first", "second"], dtype="object", name="group")
            ).rename("init_cash"),
        )
        pd.testing.assert_series_equal(
            vbt.Portfolio.from_orders(
                price_na, 1000.0, init_cash=InitCashMode.AutoAlign, group_by=group_by, cash_sharing=True
            ).init_cash,
            pd.Series(
                np.array([26000.0, 26000.0]), index=pd.Index(["first", "second"], dtype="object", name="group")
            ).rename("init_cash"),
        )

    def test_cash(self):
        pd.testing.assert_frame_equal(
            pf.cash(free=True),
            pd.DataFrame(
                np.array(
                    [
                        [100.0, 98.9001, 98.8799],
                        [99.69598, 98.60011999999999, 98.57588000000001],
                        [99.89001, 98.60011999999999, 101.41618000000001],
                        [99.89001, 98.30807999999999, 101.70822000000001],
                        [94.68951, 93.20857999999998, 101.70822000000001],
                    ]
                ),
                index=price_na.index,
                columns=price_na.columns,
            ),
        )
        result = pd.DataFrame(
            np.array(
                [
                    [100.0, 100.8801, 98.8799],
                    [99.69598, 100.97612, 98.57588],
                    [99.89001, 100.97612, 101.41618],
                    [99.89001, 100.46808, 101.70822],
                    [94.68951, 105.26858, 101.70822],
                ]
            ),
            index=price_na.index,
            columns=price_na.columns,
        )
        pd.testing.assert_frame_equal(pf.cash(), result)
        pd.testing.assert_frame_equal(pf_grouped.cash(group_by=False), result)
        pd.testing.assert_frame_equal(
            pf_shared.cash(group_by=False),
            pd.DataFrame(
                np.array(
                    [
                        [200.0, 200.8801, 98.8799],
                        [199.69598, 200.97612, 98.57588],
                        [199.89001, 200.97612, 101.41618],
                        [199.89001, 200.46808, 101.70822],
                        [194.68951, 205.26858, 101.70822],
                    ]
                ),
                index=price_na.index,
                columns=price_na.columns,
            ),
        )
        pd.testing.assert_frame_equal(
            pf_shared.cash(group_by=False, in_sim_order=True),
            pd.DataFrame(
                np.array(
                    [
                        [200.8801, 200.8801, 98.8799],
                        [200.6721, 200.97612, 98.57588000000001],
                        [200.86613, 200.6721, 101.41618000000001],
                        [200.35809, 200.35809, 101.70822000000001],
                        [199.95809, 205.15859, 101.70822000000001],
                    ]
                ),
                index=price_na.index,
                columns=price_na.columns,
            ),
        )
        result = pd.DataFrame(
            np.array(
                [
                    [200.8801, 98.8799],
                    [200.6721, 98.57588],
                    [200.86613, 101.41618],
                    [200.35809, 101.70822],
                    [199.95809, 101.70822],
                ]
            ),
            index=price_na.index,
            columns=pd.Index(["first", "second"], dtype="object", name="group"),
        )
        pd.testing.assert_frame_equal(pf.cash(group_by=group_by), result)
        pd.testing.assert_frame_equal(pf_grouped.cash(), result)
        pd.testing.assert_frame_equal(pf_shared.cash(), result)

    def test_asset_value(self):
        pd.testing.assert_frame_equal(
            pf.asset_value(direction="longonly"),
            pd.DataFrame(
                np.array([[0.0, 0.0, 1.0], [0.2, 0.0, 2.2], [0.0, 0.0, 0.3], [0.0, 0.0, 0.0], [5.0, 0.0, 0.0]]),
                index=price_na.index,
                columns=price_na.columns,
            ),
        )
        pd.testing.assert_frame_equal(
            pf.asset_value(direction="shortonly"),
            pd.DataFrame(
                np.array([[0.0, 1.0, 0.0], [0.0, 2.2, 0.0], [0.0, 2.2, 0.0], [0.0, 4.0, 0.0], [0.0, 10.0, 0.0]]),
                index=price_na.index,
                columns=price_na.columns,
            ),
        )
        result = pd.DataFrame(
            np.array([[0.0, -1.0, 1.0], [0.2, -2.2, 2.2], [0.0, -2.2, 0.3], [0.0, -4.0, 0.0], [5.0, -10.0, 0.0]]),
            index=price_na.index,
            columns=price_na.columns,
        )
        pd.testing.assert_frame_equal(pf.asset_value(), result)
        pd.testing.assert_frame_equal(pf_grouped.asset_value(group_by=False), result)
        pd.testing.assert_frame_equal(pf_shared.asset_value(group_by=False), result)
        result = pd.DataFrame(
            np.array([[-1.0, 1.0], [-2.0, 2.2], [-2.2, 0.3], [-4.0, 0.0], [-5.0, 0.0]]),
            index=price_na.index,
            columns=pd.Index(["first", "second"], dtype="object", name="group"),
        )
        pd.testing.assert_frame_equal(pf.asset_value(group_by=group_by), result)
        pd.testing.assert_frame_equal(pf_grouped.asset_value(), result)
        pd.testing.assert_frame_equal(pf_shared.asset_value(), result)

    def test_gross_exposure(self):
        pd.testing.assert_frame_equal(
            pf.gross_exposure(direction="longonly"),
            pd.DataFrame(
                np.array(
                    [
                        [0.0, 0.0, 0.01001202],
                        [0.00200208, 0.0, 0.02183062],
                        [0.0, 0.0, 0.00294938],
                        [0.0, 0.0, 0.0],
                        [0.05015573, 0.0, 0.0],
                    ]
                ),
                index=price_na.index,
                columns=price_na.columns,
            ),
        )
        pd.testing.assert_frame_equal(
            pf.gross_exposure(direction="shortonly"),
            pd.DataFrame(
                np.array(
                    [
                        [0.0, 0.010012004393267528, 0.0],
                        [0.0, 0.02227258977169786, 0.0],
                        [0.0, 0.02227258977169786, 0.0],
                        [0.0, 0.04146449271095683, 0.0],
                        [0.0, 0.10496640130460641, 0.0],
                    ]
                ),
                index=price_na.index,
                columns=price_na.columns,
            ),
        )
        result = pd.DataFrame(
            np.array(
                [
                    [0.0, 0.010012004393267528, 0.010012024441354066],
                    [0.00200208256628545, 0.02227258977169786, 0.021830620581035857],
                    [0.0, 0.02227258977169786, 0.002949383274126105],
                    [0.0, 0.04146449271095683, 0.0],
                    [0.050155728521486365, 0.10496640130460641, 0.0],
                ]
            ),
            index=price_na.index,
            columns=price_na.columns,
        )
        pd.testing.assert_frame_equal(pf.gross_exposure(), result)
        pd.testing.assert_frame_equal(pf_grouped.gross_exposure(group_by=False), result)
        pd.testing.assert_frame_equal(
            pf_shared.gross_exposure(group_by=False),
            pd.DataFrame(
                np.array(
                    [
                        [0.0, 0.005002999298079199, 0.010012024441354066],
                        [0.0010005203706447724, 0.011067727853828719, 0.021830620581035857],
                        [0.0, 0.011067727853828719, 0.002949383274126105],
                        [0.0, 0.020359541356539952, 0.0],
                        [0.025038871596209537, 0.0512115159540772, 0.0],
                    ]
                ),
                index=price_na.index,
                columns=price_na.columns,
            ),
        )
        result = pd.DataFrame(
            np.array(
                [
                    [0.005002999298079199, 0.010012024441354066],
                    [0.01208020653126433, 0.021830620581035857],
                    [0.011073855417629569, 0.002949383274126105],
                    [0.020370945755278022, 0.0],
                    [0.07693961302144477, 0.0],
                ]
            ),
            index=price_na.index,
            columns=pd.Index(["first", "second"], dtype="object", name="group"),
        )
        pd.testing.assert_frame_equal(pf.gross_exposure(group_by=group_by), result)
        pd.testing.assert_frame_equal(pf_grouped.gross_exposure(), result)
        pd.testing.assert_frame_equal(pf_shared.gross_exposure(), result)

    def test_gross_exposure_long_short_and_mixed_group(self, test_engine):
        close = pd.Series([100.0, 50.0, 150.0, 100.0])
        size = pd.Series([-1.0, np.nan, np.nan, np.nan])
        close_mixed = pd.DataFrame({"a": [100.0, 120.0, 80.0], "b": [100.0, 50.0, 150.0]})
        size_mixed = pd.DataFrame({"a": [1.0, np.nan, np.nan], "b": [-1.0, np.nan, np.nan]})
        # Long only: 100 in assets with a portfolio value of 200 is 0.5
        pf_long = vbt.Portfolio.from_orders(close, -size, init_cash=200, freq="1D", engine=test_engine)
        np.testing.assert_allclose(pf_long.value().values, [200.0, 150.0, 250.0, 200.0])
        np.testing.assert_allclose(pf_long.gross_exposure().values, [0.5, 50 / 150, 150 / 250, 0.5])
        # Short only: abs(asset value) over portfolio value, which moves against the price
        pf_short = vbt.Portfolio.from_orders(close, size, init_cash=100, freq="1D", engine=test_engine)
        np.testing.assert_allclose(pf_short.gross_exposure().values, [1.0, 50 / 150, 3.0, 1.0])
        np.testing.assert_allclose(pf_short.net_exposure().values, [-1.0, -50 / 150, -3.0, -1.0])
        assert pf_short.stats()["Max Gross Exposure [%]"] == 300.0
        # Long a and short b in one group: sum of abs(asset value) over the group value
        for cash_sharing, init_cash in ((True, 200.0), (False, [100.0, 100.0])):
            pf_mixed = vbt.Portfolio.from_orders(
                close_mixed,
                size_mixed,
                group_by=True,
                cash_sharing=cash_sharing,
                init_cash=init_cash,
                engine=test_engine,
            )
            np.testing.assert_allclose(pf_mixed.value().values, [200.0, 270.0, 130.0])
            np.testing.assert_allclose(pf_mixed.gross_exposure().values, [1.0, 170 / 270, 230 / 130])
            np.testing.assert_allclose(pf_mixed.net_exposure().values, [0.0, 70 / 270, -70 / 130])

    def test_net_exposure(self):
        result = pd.DataFrame(
            np.array(
                [
                    [0.0, -0.010012004393267528, 0.010012024441354066],
                    [0.00200208256628545, -0.02227258977169786, 0.021830620581035857],
                    [0.0, -0.02227258977169786, 0.002949383274126105],
                    [0.0, -0.04146449271095683, 0.0],
                    [0.050155728521486365, -0.10496640130460641, 0.0],
                ]
            ),
            index=price_na.index,
            columns=price_na.columns,
        )
        pd.testing.assert_frame_equal(pf.net_exposure(), result)
        pd.testing.assert_frame_equal(pf_grouped.net_exposure(group_by=False), result)
        pd.testing.assert_frame_equal(
            pf_shared.net_exposure(group_by=False),
            pd.DataFrame(
                np.array(
                    [
                        [0.0, -0.005002999298079199, 0.010012024441354066],
                        [0.0010005203706447724, -0.011067727853828719, 0.021830620581035857],
                        [0.0, -0.011067727853828719, 0.002949383274126105],
                        [0.0, -0.020359541356539952, 0.0],
                        [0.025038871596209537, -0.0512115159540772, 0.0],
                    ]
                ),
                index=price_na.index,
                columns=price_na.columns,
            ),
        )
        result = pd.DataFrame(
            np.array(
                [
                    [-0.005002999298079199, 0.010012024441354066],
                    [-0.010066838776053608, 0.021830620581035857],
                    [-0.011073855417629569, 0.002949383274126105],
                    [-0.020370945755278022, 0.0],
                    [-0.02564653767381492, 0.0],
                ]
            ),
            index=price_na.index,
            columns=pd.Index(["first", "second"], dtype="object", name="group"),
        )
        pd.testing.assert_frame_equal(pf.net_exposure(group_by=group_by), result)
        pd.testing.assert_frame_equal(pf_grouped.net_exposure(), result)
        pd.testing.assert_frame_equal(pf_shared.net_exposure(), result)

    def test_value(self):
        result = pd.DataFrame(
            np.array(
                [
                    [100.0, 99.8801, 99.8799],
                    [99.89598, 98.77612, 100.77588],
                    [99.89001, 98.77612, 101.71618],
                    [99.89001, 96.46808, 101.70822],
                    [99.68951, 95.26858, 101.70822],
                ]
            ),
            index=price_na.index,
            columns=price_na.columns,
        )
        pd.testing.assert_frame_equal(pf.value(), result)
        pd.testing.assert_frame_equal(pf_grouped.value(group_by=False), result)
        pd.testing.assert_frame_equal(
            pf_shared.value(group_by=False),
            pd.DataFrame(
                np.array(
                    [
                        [200.0, 199.8801, 99.8799],
                        [199.89598, 198.77612, 100.77588],
                        [199.89001, 198.77612, 101.71618],
                        [199.89001, 196.46808, 101.70822],
                        [199.68951, 195.26858, 101.70822],
                    ]
                ),
                index=price_na.index,
                columns=price_na.columns,
            ),
        )
        pd.testing.assert_frame_equal(
            pf_shared.value(group_by=False, in_sim_order=True),
            pd.DataFrame(
                np.array(
                    [
                        [199.8801, 199.8801, 99.8799],
                        [198.6721, 198.77612000000002, 100.77588000000002],
                        [198.66613, 198.6721, 101.71618000000001],
                        [196.35809, 196.35809, 101.70822000000001],
                        [194.95809, 195.15859, 101.70822000000001],
                    ]
                ),
                index=price_na.index,
                columns=price_na.columns,
            ),
        )
        result = pd.DataFrame(
            np.array(
                [
                    [199.8801, 99.8799],
                    [198.6721, 100.77588],
                    [198.66613, 101.71618],
                    [196.35809, 101.70822],
                    [194.95809, 101.70822],
                ]
            ),
            index=price_na.index,
            columns=pd.Index(["first", "second"], dtype="object", name="group"),
        )
        pd.testing.assert_frame_equal(pf.value(group_by=group_by), result)
        pd.testing.assert_frame_equal(pf_grouped.value(), result)
        pd.testing.assert_frame_equal(pf_shared.value(), result)

    def test_total_profit(self):
        result = pd.Series(np.array([-0.31049, -4.73142, 1.70822]), index=price_na.columns).rename("total_profit")
        pd.testing.assert_series_equal(pf.total_profit(), result)
        pd.testing.assert_series_equal(pf_grouped.total_profit(group_by=False), result)
        pd.testing.assert_series_equal(pf_shared.total_profit(group_by=False), result)
        result = pd.Series(
            np.array([-5.04191, 1.70822]), index=pd.Index(["first", "second"], dtype="object", name="group")
        ).rename("total_profit")
        pd.testing.assert_series_equal(pf.total_profit(group_by=group_by), result)
        pd.testing.assert_series_equal(pf_grouped.total_profit(), result)
        pd.testing.assert_series_equal(pf_shared.total_profit(), result)

    @pytest.mark.parametrize(
        "size,price,fees,expected_pnl,expected_factor",
        [
            ([1, -1], [9, 11], [0, 0], [1, 1], np.inf),
            ([1, -1], [10, 10], [0.25, 0.5], [-0.25, -0.5], 0.0),
            ([-1, 1], [12, 11], [0.5, 0.25], [1.5, -1.25], 1.2),
            ([1, 0], [9, 10], [0.5, 0], [0.5, 0], np.inf),
        ],
    )
    def test_barwise_execution(self, size, price, fees, expected_pnl, expected_factor):
        close = pd.Series([10.0, 10.0])
        pf = vbt.Portfolio.from_orders(close, size=size, price=price, fixed_fees=fees)
        pnl = nb.barwise_trade_pnl_nb(pf.trades.values, close.to_numpy()[:, None])
        np.testing.assert_allclose(pnl[:, 0], expected_pnl)
        np.testing.assert_allclose(pnl.sum(), pf.trades.values["pnl"].sum())
        np.testing.assert_allclose(pf.trades.barwise_profit_factor(), expected_factor)

    @pytest.mark.parametrize(
        "close,expected_pnl",
        [
            ([10.0, np.nan, 12.0, 11.0], [0.0, 0.0, 2.0, -1.0]),
            ([10.0, 12.0, np.nan, 11.0], [0.0, 2.0, 0.0, -1.0]),
        ],
    )
    def test_barwise_missing_close(self, close, expected_pnl):
        close = pd.Series(close)
        pf = vbt.Portfolio.from_orders(close, size=[1, 0, 0, -1])
        pnl = nb.barwise_trade_pnl_nb(pf.trades.values, close.to_numpy()[:, None])
        np.testing.assert_allclose(pnl[:, 0], expected_pnl)
        np.testing.assert_allclose(pnl.sum(), pf.trades.values["pnl"].sum())
        np.testing.assert_allclose(pf.trades.barwise_profit_factor(), 2.0)

    def test_barwise_profit_factor(self):
        # Long 10 units entered at bar 0 and exited at bar 3: bar-wise PnL
        # is [20, -10, 20], so gross profit is 40 and gross loss is 10,
        # while the discrete trade itself only wins
        close = pd.Series([10.0, 12.0, 11.0, 13.0])
        pf = vbt.Portfolio.from_signals(
            close,
            pd.Series([True, False, False, False]),
            pd.Series([False, False, False, True]),
            init_cash=100,
            freq="1D",
        )
        np.testing.assert_allclose(pf.trades.barwise_profit_factor(), 4.0)
        np.testing.assert_allclose(pf.trades.profit_factor(), np.inf)

        # Open trade accrues until the last bar
        pf = vbt.Portfolio.from_signals(
            close,
            pd.Series([True, False, False, False]),
            init_cash=100,
            freq="1D",
        )
        np.testing.assert_allclose(pf.trades.barwise_profit_factor(), 4.0)

        # Short 10 units: bar-wise PnL is [-20, 10, -20]
        pf = vbt.Portfolio.from_signals(
            close,
            short_entries=pd.Series([True, False, False, False]),
            short_exits=pd.Series([False, False, False, True]),
            init_cash=100,
            freq="1D",
        )
        np.testing.assert_allclose(pf.trades.barwise_profit_factor(), 0.25)

        # Grouping offsets column-level PnL within a bar before splitting
        # into gains and losses, unlike per-column aggregation
        close2 = pd.DataFrame({"a": [10.0, 12.0, 11.0, 13.0], "b": [10.0, 9.0, 10.5, 9.0]})
        entries2 = pd.DataFrame(True, index=close2.index, columns=close2.columns)
        pf2 = vbt.Portfolio.from_signals(close2, entries2, init_cash=100, freq="1D")
        result = pd.Series(np.array([4.0, 0.6]), index=close2.columns).rename("barwise_profit_factor")
        pd.testing.assert_series_equal(pf2.trades.barwise_profit_factor(), result)
        np.testing.assert_allclose(pf2.trades.barwise_profit_factor(group_by=np.array(["g", "g"])), np.inf)

    def test_final_value(self):
        result = pd.Series(np.array([99.68951, 95.26858, 101.70822]), index=price_na.columns).rename("final_value")
        pd.testing.assert_series_equal(pf.final_value(), result)
        pd.testing.assert_series_equal(pf_grouped.final_value(group_by=False), result)
        pd.testing.assert_series_equal(
            pf_shared.final_value(group_by=False),
            pd.Series(np.array([199.68951, 195.26858, 101.70822]), index=price_na.columns).rename("final_value"),
        )
        result = pd.Series(
            np.array([194.95809, 101.70822]), index=pd.Index(["first", "second"], dtype="object", name="group")
        ).rename("final_value")
        pd.testing.assert_series_equal(pf.final_value(group_by=group_by), result)
        pd.testing.assert_series_equal(pf_grouped.final_value(), result)
        pd.testing.assert_series_equal(pf_shared.final_value(), result)

    def test_total_return(self):
        result = pd.Series(np.array([-0.0031049, -0.0473142, 0.0170822]), index=price_na.columns).rename("total_return")
        pd.testing.assert_series_equal(pf.total_return(), result)
        pd.testing.assert_series_equal(pf_grouped.total_return(group_by=False), result)
        pd.testing.assert_series_equal(
            pf_shared.total_return(group_by=False),
            pd.Series(np.array([-0.00155245, -0.0236571, 0.0170822]), index=price_na.columns).rename("total_return"),
        )
        result = pd.Series(
            np.array([-0.02520955, 0.0170822]), index=pd.Index(["first", "second"], dtype="object", name="group")
        ).rename("total_return")
        pd.testing.assert_series_equal(pf.total_return(group_by=group_by), result)
        pd.testing.assert_series_equal(pf_grouped.total_return(), result)
        pd.testing.assert_series_equal(pf_shared.total_return(), result)

    def test_returns(self):
        result = pd.DataFrame(
            np.array(
                [
                    [0.00000000e00, -1.19900000e-03, -1.20100000e-03],
                    [-1.04020000e-03, -1.10530526e-02, 8.97057366e-03],
                    [-5.97621646e-05, 0.0, 9.33060570e-03],
                    [0.00000000e00, -0.023366376407576966, -7.82569695e-05],
                    [-2.00720773e-03, -1.24341648e-02, 0.00000000e00],
                ]
            ),
            index=price_na.index,
            columns=price_na.columns,
        )
        pd.testing.assert_frame_equal(pf.returns(), result)
        pd.testing.assert_frame_equal(pf_grouped.returns(group_by=False), result)
        pd.testing.assert_frame_equal(
            pf_shared.returns(group_by=False),
            pd.DataFrame(
                np.array(
                    [
                        [0.00000000e00, -5.99500000e-04, -1.20100000e-03],
                        [-5.20100000e-04, -5.52321117e-03, 8.97057366e-03],
                        [-2.98655331e-05, 0.0, 9.33060570e-03],
                        [0.00000000e00, -0.011611253907159497, -7.82569695e-05],
                        [-1.00305163e-03, -6.10531746e-03, 0.00000000e00],
                    ]
                ),
                index=price_na.index,
                columns=price_na.columns,
            ),
        )
        pd.testing.assert_frame_equal(
            pf_shared.returns(group_by=False, in_sim_order=True),
            pd.DataFrame(
                np.array(
                    [
                        [0.0, -0.0005995000000000062, -1.20100000e-03],
                        [-0.0005233022960706736, -0.005523211165093367, 8.97057366e-03],
                        [-3.0049513746473233e-05, 0.0, 9.33060570e-03],
                        [0.0, -0.011617682390048093, -7.82569695e-05],
                        [-0.0010273695869600474, -0.0061087373583639994, 0.00000000e00],
                    ]
                ),
                index=price_na.index,
                columns=price_na.columns,
            ),
        )
        result = pd.DataFrame(
            np.array(
                [
                    [-5.99500000e-04, -1.20100000e-03],
                    [-6.04362315e-03, 8.97057366e-03],
                    [-3.0049513746473233e-05, 9.33060570e-03],
                    [-0.011617682390048093, -7.82569695e-05],
                    [-7.12983101e-03, 0.00000000e00],
                ]
            ),
            index=price_na.index,
            columns=pd.Index(["first", "second"], dtype="object", name="group"),
        )
        pd.testing.assert_frame_equal(pf.returns(group_by=group_by), result)
        pd.testing.assert_frame_equal(pf_grouped.returns(), result)
        pd.testing.assert_frame_equal(pf_shared.returns(), result)

    def test_asset_returns(self):
        result = pd.DataFrame(
            np.array(
                [
                    [0.0, -np.inf, -np.inf],
                    [-np.inf, -1.10398, 0.89598],
                    [-0.02985, 0.0, 0.42740909],
                    [0.0, -1.0491090909090908, -0.02653333],
                    [-np.inf, -0.299875, 0.0],
                ]
            ),
            index=price_na.index,
            columns=price_na.columns,
        )
        pd.testing.assert_frame_equal(pf.asset_returns(), result)
        pd.testing.assert_frame_equal(pf_grouped.asset_returns(group_by=False), result)
        pd.testing.assert_frame_equal(pf_shared.asset_returns(group_by=False), result)
        result = pd.DataFrame(
            np.array(
                [
                    [-np.inf, -np.inf],
                    [-1.208, 0.89598],
                    [-0.0029850000000000154, 0.42740909],
                    [-1.0491090909090908, -0.02653333],
                    [-0.35, 0.0],
                ]
            ),
            index=price_na.index,
            columns=pd.Index(["first", "second"], dtype="object", name="group"),
        )
        pd.testing.assert_frame_equal(pf.asset_returns(group_by=group_by), result)
        pd.testing.assert_frame_equal(pf_grouped.asset_returns(), result)
        pd.testing.assert_frame_equal(pf_shared.asset_returns(), result)

    def test_daily_and_annual_returns_non_uniform_and_bday(self, test_engine):
        idx_dst = pd.DatetimeIndex(
            [
                "2020-02-24 05:00:00+00:00",
                "2020-02-25 05:00:00+00:00",
                "2020-02-26 05:00:00+00:00",
                "2020-03-02 05:00:00+00:00",
                "2020-03-09 04:00:00+00:00",
            ]
        )
        close = pd.DataFrame(
            {"GS": [100.0, 101.0, 99.0, 102.0, 103.0], "MSFT": [200.0, 204.0, 202.0, 204.0, 203.0]},
            index=idx_dst,
        )
        entries = pd.DataFrame(
            {"GS": [True, False, False, False, False], "MSFT": [True, False, False, False, False]},
            index=idx_dst,
        )
        exits = pd.DataFrame({"GS": [False] * 5, "MSFT": [False] * 5}, index=idx_dst)
        pf_dst = vbt.Portfolio.from_signals(close, entries, exits)
        pd.testing.assert_frame_equal(
            pf_dst.daily_returns(engine=test_engine),
            pf_dst.returns().vbt.resample_apply("1D", vbt.returns.nb.total_return_apply_nb),
        )
        pd.testing.assert_frame_equal(
            pf_dst.annual_returns(engine=test_engine),
            pf_dst.returns().vbt.resample_apply("365D", vbt.returns.nb.total_return_apply_nb),
        )

        idx_bday = pd.bdate_range("2020-01-01", periods=10, freq="B")
        close_bday = pd.DataFrame(
            {"A": np.linspace(100.0, 109.0, 10), "B": np.linspace(200.0, 191.0, 10)},
            index=idx_bday,
        )
        entries_bday = pd.DataFrame(
            {"A": [True] + [False] * 9, "B": [True] + [False] * 9},
            index=idx_bday,
        )
        exits_bday = pd.DataFrame({"A": [False] * 10, "B": [False] * 10}, index=idx_bday)
        pf_bday = vbt.Portfolio.from_signals(close_bday, entries_bday, exits_bday)
        assert pf_bday.wrapper.freq is None
        pd.testing.assert_frame_equal(
            pf_bday.daily_returns(engine=test_engine),
            pf_bday.returns().vbt.resample_apply("1D", vbt.returns.nb.total_return_apply_nb),
        )
        pd.testing.assert_frame_equal(
            pf_bday.annual_returns(engine=test_engine),
            pf_bday.returns().vbt.resample_apply("365D", vbt.returns.nb.total_return_apply_nb),
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            stats = pf_bday.stats()
        messages = [str(w.message) for w in caught]
        for metric_name in ("sharpe_ratio", "calmar_ratio", "omega_ratio", "sortino_ratio"):
            assert any(f"Metric '{metric_name}' requires frequency to be set" in msg for msg in messages)
        assert stats["Period"] == 10
        assert isinstance(stats["Period"], (int, np.integer))
        for title in ("Sharpe Ratio", "Calmar Ratio", "Omega Ratio", "Sortino Ratio"):
            assert title not in stats.index

    def test_benchmark_value(self):
        result = pd.DataFrame(
            np.array(
                [
                    [100.0, 100.0, 100.0],
                    [100.0, 200.0, 200.0],
                    [150.0, 200.0, 300.0],
                    [200.0, 400.0, 400.0],
                    [250.0, 500.0, 400.0],
                ]
            ),
            index=price_na.index,
            columns=price_na.columns,
        )
        pd.testing.assert_frame_equal(pf.benchmark_value(), result)
        pd.testing.assert_frame_equal(pf_grouped.benchmark_value(group_by=False), result)
        pd.testing.assert_frame_equal(
            pf_shared.benchmark_value(group_by=False),
            pd.DataFrame(
                np.array(
                    [
                        [200.0, 200.0, 100.0],
                        [200.0, 400.0, 200.0],
                        [300.0, 400.0, 300.0],
                        [400.0, 800.0, 400.0],
                        [500.0, 1000.0, 400.0],
                    ]
                ),
                index=price_na.index,
                columns=price_na.columns,
            ),
        )
        result = pd.DataFrame(
            np.array([[200.0, 100.0], [300.0, 200.0], [350.0, 300.0], [600.0, 400.0], [750.0, 400.0]]),
            index=price_na.index,
            columns=pd.Index(["first", "second"], dtype="object", name="group"),
        )
        pd.testing.assert_frame_equal(pf.benchmark_value(group_by=group_by), result)
        pd.testing.assert_frame_equal(pf_grouped.benchmark_value(), result)
        pd.testing.assert_frame_equal(pf_shared.benchmark_value(), result)

    def test_benchmark_returns(self):
        result = pd.DataFrame(
            np.array(
                [[0.0, 0.0, 0.0], [0.0, 1.0, 1.0], [0.5, 0.0, 0.5], [0.33333333, 1.0, 0.33333333], [0.25, 0.25, 0.0]]
            ),
            index=price_na.index,
            columns=price_na.columns,
        )
        pd.testing.assert_frame_equal(pf.benchmark_returns(), result)
        pd.testing.assert_frame_equal(pf_grouped.benchmark_returns(group_by=False), result)
        pd.testing.assert_frame_equal(pf_shared.benchmark_returns(group_by=False), result)
        result = pd.DataFrame(
            np.array([[0.0, 0.0], [0.5, 1.0], [0.16666667, 0.5], [0.71428571, 0.33333333], [0.25, 0.0]]),
            index=price_na.index,
            columns=pd.Index(["first", "second"], dtype="object", name="group"),
        )
        pd.testing.assert_frame_equal(pf.benchmark_returns(group_by=group_by), result)
        pd.testing.assert_frame_equal(pf_grouped.benchmark_returns(), result)
        pd.testing.assert_frame_equal(pf_shared.benchmark_returns(), result)

    def test_total_benchmark_return(self):
        result = pd.Series(np.array([1.5, 4.0, 3.0]), index=price_na.columns).rename("total_benchmark_return")
        pd.testing.assert_series_equal(pf.total_benchmark_return(), result)
        pd.testing.assert_series_equal(pf_grouped.total_benchmark_return(group_by=False), result)
        pd.testing.assert_series_equal(pf_shared.total_benchmark_return(group_by=False), result)
        result = pd.Series(
            np.array([2.75, 3.0]), index=pd.Index(["first", "second"], dtype="object", name="group")
        ).rename("total_benchmark_return")
        pd.testing.assert_series_equal(pf.total_benchmark_return(group_by=group_by), result)
        pd.testing.assert_series_equal(pf_grouped.total_benchmark_return(), result)
        pd.testing.assert_series_equal(pf_shared.total_benchmark_return(), result)

    def test_return_method(self):
        pd.testing.assert_frame_equal(
            pf_shared.cumulative_returns(),
            pd.DataFrame(
                np.array(
                    [
                        [-0.000599499999999975, -0.0012009999999998966],
                        [-0.006639499999999909, 0.007758800000000177],
                        [-0.006669349999999907, 0.017161800000000005],
                        [-0.01820955000000002, 0.017082199999999936],
                        [-0.025209550000000136, 0.017082199999999936],
                    ]
                ),
                index=price_na.index,
                columns=pd.Index(["first", "second"], dtype="object", name="group"),
            ),
        )
        pd.testing.assert_frame_equal(
            pf_shared.cumulative_returns(group_by=False),
            pd.DataFrame(
                np.array(
                    [
                        [0.0, -0.000599499999999975, -0.0012009999999998966],
                        [-0.0005201000000001343, -0.006119399999999886, 0.007758800000000177],
                        [-0.0005499500000001323, -0.006119399999999886, 0.017161800000000005],
                        [-0.0005499500000001323, -0.017659599999999886, 0.017082199999999936],
                        [-0.0015524500000001495, -0.023657099999999875, 0.017082199999999936],
                    ]
                ),
                index=price_na.index,
                columns=price_na.columns,
            ),
        )
        pd.testing.assert_series_equal(
            pf_shared.sharpe_ratio(),
            pd.Series(
                np.array([-20.095906945591288, 12.345065267401496]),
                index=pd.Index(["first", "second"], dtype="object", name="group"),
            ).rename("sharpe_ratio"),
        )
        pd.testing.assert_series_equal(
            pf_shared.sharpe_ratio(risk_free=0.01),
            pd.Series(
                np.array([-59.62258787402645, -23.91718815937344]),
                index=pd.Index(["first", "second"], dtype="object", name="group"),
            ).rename("sharpe_ratio"),
        )
        pd.testing.assert_series_equal(
            pf_shared.sharpe_ratio(year_freq="365D"),
            pd.Series(
                np.array([-20.095906945591288, 12.345065267401496]),
                index=pd.Index(["first", "second"], dtype="object", name="group"),
            ).rename("sharpe_ratio"),
        )
        pd.testing.assert_series_equal(
            pf_shared.sharpe_ratio(group_by=False),
            pd.Series(
                np.array([-13.30950646054953, -19.278625117344564, 12.345065267401496]), index=price_na.columns
            ).rename("sharpe_ratio"),
        )
        pd.testing.assert_series_equal(
            pf_shared.information_ratio(group_by=False),
            pd.Series(
                np.array([-0.9988561334618041, -0.8809478746008806, -0.884780642352239]), index=price_na.columns
            ).rename("information_ratio"),
        )
        with pytest.raises(Exception):
            _ = pf_shared.information_ratio(pf_shared.benchmark_returns(group_by=False) * 2)

    def test_stats(self):
        stats_index = pd.Index(
            [
                "Start",
                "End",
                "Period",
                "Start Value",
                "End Value",
                "Total Return [%]",
                "Benchmark Return [%]",
                "Max Gross Exposure [%]",
                "Total Fees Paid",
                "Max Drawdown [%]",
                "Max Drawdown Duration",
                "Total Trades",
                "Total Closed Trades",
                "Total Open Trades",
                "Open Trade PnL",
                "Win Rate [%]",
                "Best Trade [%]",
                "Worst Trade [%]",
                "Avg Winning Trade [%]",
                "Avg Losing Trade [%]",
                "Avg Winning Trade Duration",
                "Avg Losing Trade Duration",
                "Profit Factor",
                "Expectancy",
                "Sharpe Ratio",
                "Calmar Ratio",
                "Omega Ratio",
                "Sortino Ratio",
            ],
            dtype="object",
        )
        pd.testing.assert_series_equal(
            pf.stats(),
            pd.Series(
                np.array(
                    [
                        pd.Timestamp("2020-01-01 00:00:00"),
                        pd.Timestamp("2020-01-05 00:00:00"),
                        pd.Timedelta("5 days 00:00:00"),
                        100.0,
                        98.88877000000001,
                        -1.11123,
                        283.3333333333333,
                        5.898425013570955,
                        0.42223000000000005,
                        1.6451238489727062,
                        pd.Timedelta("3 days 08:00:00"),
                        2.0,
                        1.3333333333333333,
                        0.6666666666666666,
                        -1.5042060606060605,
                        33.333333333333336,
                        -98.38058805880588,
                        -100.8038553855386,
                        143.91625412541256,
                        -221.34645964596464,
                        pd.Timedelta("2 days 12:00:00"),
                        pd.Timedelta("2 days 00:00:00"),
                        np.inf,
                        0.10827272727272726,
                        -6.751008013903537,
                        10378.930331014584,
                        4.768700318817701,
                        31.599760994679134,
                    ]
                ),
                index=stats_index,
                name="agg_func_mean",
            ),
        )
        pd.testing.assert_series_equal(
            pf.stats(column="a"),
            pd.Series(
                np.array(
                    [
                        pd.Timestamp("2020-01-01 00:00:00"),
                        pd.Timestamp("2020-01-05 00:00:00"),
                        pd.Timedelta("5 days 00:00:00"),
                        100.0,
                        99.68951,
                        -0.3104899999999997,
                        150.0,
                        5.015572852148637,
                        0.35549,
                        0.3104900000000015,
                        pd.Timedelta("4 days 00:00:00"),
                        2,
                        1,
                        1,
                        -0.20049999999999982,
                        0.0,
                        -54.450495049504966,
                        -54.450495049504966,
                        np.nan,
                        -54.450495049504966,
                        pd.NaT,
                        pd.Timedelta("1 days 00:00:00"),
                        0.0,
                        -0.10999000000000003,
                        -13.30804491478906,
                        -65.40868619923044,
                        0.0,
                        -11.738864633265454,
                    ]
                ),
                index=stats_index,
                name="a",
            ),
        )
        pd.testing.assert_series_equal(
            pf.stats(column="a", settings=dict(freq="10 days", year_freq="200 days")),
            pd.Series(
                np.array(
                    [
                        pd.Timestamp("2020-01-01 00:00:00"),
                        pd.Timestamp("2020-01-05 00:00:00"),
                        pd.Timedelta("50 days 00:00:00"),
                        100.0,
                        99.68951,
                        -0.3104899999999997,
                        150.0,
                        5.015572852148637,
                        0.35549,
                        0.3104900000000015,
                        pd.Timedelta("40 days 00:00:00"),
                        2,
                        1,
                        1,
                        -0.20049999999999982,
                        0.0,
                        -54.450495049504966,
                        -54.450495049504966,
                        np.nan,
                        -54.450495049504966,
                        pd.NaT,
                        pd.Timedelta("10 days 00:00:00"),
                        0.0,
                        -0.10999000000000003,
                        -3.1151776875290866,
                        -3.981409131683691,
                        0.0,
                        -2.7478603669149457,
                    ]
                ),
                index=stats_index,
                name="a",
            ),
        )
        pd.testing.assert_series_equal(
            pf.stats(column="a", settings=dict(trade_type="positions")),
            pd.Series(
                np.array(
                    [
                        pd.Timestamp("2020-01-01 00:00:00"),
                        pd.Timestamp("2020-01-05 00:00:00"),
                        pd.Timedelta("5 days 00:00:00"),
                        100.0,
                        99.68951,
                        -0.3104899999999997,
                        150.0,
                        5.015572852148637,
                        0.35549,
                        0.3104900000000015,
                        pd.Timedelta("4 days 00:00:00"),
                        2,
                        1,
                        1,
                        -0.20049999999999982,
                        0.0,
                        -54.450495049504966,
                        -54.450495049504966,
                        np.nan,
                        -54.450495049504966,
                        pd.NaT,
                        pd.Timedelta("1 days 00:00:00"),
                        0.0,
                        -0.10999000000000003,
                        -13.30804491478906,
                        -65.40868619923044,
                        0.0,
                        -11.738864633265454,
                    ]
                ),
                index=pd.Index(
                    [
                        "Start",
                        "End",
                        "Period",
                        "Start Value",
                        "End Value",
                        "Total Return [%]",
                        "Benchmark Return [%]",
                        "Max Gross Exposure [%]",
                        "Total Fees Paid",
                        "Max Drawdown [%]",
                        "Max Drawdown Duration",
                        "Total Trades",
                        "Total Closed Trades",
                        "Total Open Trades",
                        "Open Trade PnL",
                        "Win Rate [%]",
                        "Best Trade [%]",
                        "Worst Trade [%]",
                        "Avg Winning Trade [%]",
                        "Avg Losing Trade [%]",
                        "Avg Winning Trade Duration",
                        "Avg Losing Trade Duration",
                        "Profit Factor",
                        "Expectancy",
                        "Sharpe Ratio",
                        "Calmar Ratio",
                        "Omega Ratio",
                        "Sortino Ratio",
                    ],
                    dtype="object",
                ),
                name="a",
            ),
        )
        pd.testing.assert_series_equal(
            pf.stats(column="a", settings=dict(required_return=0.1, risk_free=0.01)),
            pd.Series(
                np.array(
                    [
                        pd.Timestamp("2020-01-01 00:00:00"),
                        pd.Timestamp("2020-01-05 00:00:00"),
                        pd.Timedelta("5 days 00:00:00"),
                        100.0,
                        99.68951,
                        -0.3104899999999997,
                        150.0,
                        5.015572852148637,
                        0.35549,
                        0.3104900000000015,
                        pd.Timedelta("4 days 00:00:00"),
                        2,
                        1,
                        1,
                        -0.20049999999999982,
                        0.0,
                        -54.450495049504966,
                        -54.450495049504966,
                        np.nan,
                        -54.450495049504966,
                        pd.NaT,
                        pd.Timedelta("1 days 00:00:00"),
                        0.0,
                        -0.10999000000000003,
                        -227.45862849586334,
                        -65.40868619923044,
                        0.0,
                        -19.104372472268942,
                    ]
                ),
                index=stats_index,
                name="a",
            ),
        )
        pd.testing.assert_series_equal(
            pf.stats(column="a", settings=dict(use_asset_returns=True)),
            pd.Series(
                np.array(
                    [
                        pd.Timestamp("2020-01-01 00:00:00"),
                        pd.Timestamp("2020-01-05 00:00:00"),
                        pd.Timedelta("5 days 00:00:00"),
                        100.0,
                        99.68951,
                        -0.3104899999999997,
                        150.0,
                        5.015572852148637,
                        0.35549,
                        0.3104900000000015,
                        pd.Timedelta("4 days 00:00:00"),
                        2,
                        1,
                        1,
                        -0.20049999999999982,
                        0.0,
                        -54.450495049504966,
                        -54.450495049504966,
                        np.nan,
                        -54.450495049504966,
                        pd.NaT,
                        pd.Timedelta("1 days 00:00:00"),
                        0.0,
                        -0.10999000000000003,
                        np.nan,
                        np.nan,
                        0.0,
                        np.nan,
                    ]
                ),
                index=stats_index,
                name="a",
            ),
        )
        pd.testing.assert_series_equal(
            pf.stats(column="a", settings=dict(incl_open=True)),
            pd.Series(
                np.array(
                    [
                        pd.Timestamp("2020-01-01 00:00:00"),
                        pd.Timestamp("2020-01-05 00:00:00"),
                        pd.Timedelta("5 days 00:00:00"),
                        100.0,
                        99.68951,
                        -0.3104899999999997,
                        150.0,
                        5.015572852148637,
                        0.35549,
                        0.3104900000000015,
                        pd.Timedelta("4 days 00:00:00"),
                        2,
                        1,
                        1,
                        -0.20049999999999982,
                        0.0,
                        -3.9702970297029667,
                        -54.450495049504966,
                        np.nan,
                        -29.210396039603964,
                        pd.NaT,
                        pd.Timedelta("1 days 00:00:00"),
                        0.0,
                        -0.1552449999999999,
                        -13.30804491478906,
                        -65.40868619923044,
                        0.0,
                        -11.738864633265454,
                    ]
                ),
                index=stats_index,
                name="a",
            ),
        )
        pd.testing.assert_series_equal(
            pf_grouped.stats(column="first"),
            pd.Series(
                np.array(
                    [
                        pd.Timestamp("2020-01-01 00:00:00"),
                        pd.Timestamp("2020-01-05 00:00:00"),
                        pd.Timedelta("5 days 00:00:00"),
                        200.0,
                        194.95809,
                        -2.520955,
                        275.0,
                        7.693961302144476,
                        0.82091,
                        2.46248125751388,
                        pd.Timedelta("4 days 00:00:00"),
                        4,
                        2,
                        2,
                        -4.512618181818182,
                        0.0,
                        -54.450495049504966,
                        -388.2424242424243,
                        np.nan,
                        -221.34645964596461,
                        pd.NaT,
                        pd.Timedelta("2 days 00:00:00"),
                        0.0,
                        -0.2646459090909091,
                        -20.095906945591288,
                        -34.312217430388344,
                        0.0,
                        -14.554511690523578,
                    ]
                ),
                index=stats_index,
                name="first",
            ),
        )
        pd.testing.assert_series_equal(
            pf.stats(column="a", tags="trades and open and not closed", settings=dict(incl_open=True)),
            pd.Series(
                np.array([1, -0.20049999999999982]),
                index=pd.Index(["Total Open Trades", "Open Trade PnL"], dtype="object"),
                name="a",
            ),
        )
        max_winning_streak = (
            "max_winning_streak",
            dict(title="Max Winning Streak", calc_func=lambda trades: trades.winning_streak.max(), resolve_trades=True),
        )
        pd.testing.assert_series_equal(
            pf.stats(column="a", metrics=max_winning_streak), pd.Series([0.0], index=["Max Winning Streak"], name="a")
        )
        max_winning_streak = (
            "max_winning_streak",
            dict(
                title="Max Winning Streak",
                calc_func=lambda self, group_by: self.get_trades(group_by=group_by).winning_streak.max(),
            ),
        )
        pd.testing.assert_series_equal(
            pf.stats(column="a", metrics=max_winning_streak), pd.Series([0.0], index=["Max Winning Streak"], name="a")
        )
        max_winning_streak = (
            "max_winning_streak",
            dict(
                title="Max Winning Streak",
                calc_func=lambda self, settings: self.get_trades(group_by=settings["group_by"]).winning_streak.max(),
                resolve_calc_func=False,
            ),
        )
        pd.testing.assert_series_equal(
            pf.stats(column="a", metrics=max_winning_streak), pd.Series([0.0], index=["Max Winning Streak"], name="a")
        )
        vbt.settings.portfolio.stats["settings"]["my_arg"] = 100
        my_arg_metric = ("my_arg_metric", dict(title="My Arg", calc_func=lambda my_arg: my_arg))
        pd.testing.assert_series_equal(
            pf.stats(my_arg_metric, column="a"), pd.Series([100], index=["My Arg"], name="a")
        )
        vbt.settings.portfolio.stats.reset()
        pd.testing.assert_series_equal(
            pf.stats(my_arg_metric, column="a", settings=dict(my_arg=200)), pd.Series([200], index=["My Arg"], name="a")
        )
        my_arg_metric = ("my_arg_metric", dict(title="My Arg", my_arg=300, calc_func=lambda my_arg: my_arg))
        pd.testing.assert_series_equal(
            pf.stats(my_arg_metric, column="a", settings=dict(my_arg=200)), pd.Series([300], index=["My Arg"], name="a")
        )
        pd.testing.assert_series_equal(
            pf.stats(
                my_arg_metric,
                column="a",
                settings=dict(my_arg=200),
                metric_settings=dict(my_arg_metric=dict(my_arg=400)),
            ),
            pd.Series([400], index=["My Arg"], name="a"),
        )
        trade_min_pnl_cnt = (
            "trade_min_pnl_cnt",
            dict(
                title=vbt.Sub("Trades with PnL over $$${min_pnl}"),
                calc_func=lambda trades, min_pnl: trades.apply_mask(trades.pnl.values >= min_pnl).count(),
                resolve_trades=True,
            ),
        )
        pd.testing.assert_series_equal(
            pf.stats(metrics=trade_min_pnl_cnt, column="a", metric_settings=dict(trade_min_pnl_cnt=dict(min_pnl=0))),
            pd.Series([0], index=["Trades with PnL over $0"], name="a"),
        )
        pd.testing.assert_series_equal(
            pf.stats(
                metrics=[trade_min_pnl_cnt, trade_min_pnl_cnt, trade_min_pnl_cnt],
                column="a",
                metric_settings=dict(
                    trade_min_pnl_cnt_0=dict(min_pnl=0),
                    trade_min_pnl_cnt_1=dict(min_pnl=10),
                    trade_min_pnl_cnt_2=dict(min_pnl=20),
                ),
            ),
            pd.Series(
                [0, 0, 0],
                index=["Trades with PnL over $0", "Trades with PnL over $10", "Trades with PnL over $20"],
                name="a",
            ),
        )
        pd.testing.assert_frame_equal(
            pf.stats(metrics="total_trades", agg_func=None, settings=dict(trades_type="entry_trades")),
            pd.DataFrame([2, 3, 2], index=price_na.columns, columns=["Total Trades"]),
        )
        pd.testing.assert_frame_equal(
            pf.stats(metrics="total_trades", agg_func=None, settings=dict(trades_type="exit_trades")),
            pd.DataFrame([2, 2, 2], index=price_na.columns, columns=["Total Trades"]),
        )
        pd.testing.assert_frame_equal(
            pf.stats(metrics="total_trades", agg_func=None, settings=dict(trades_type="positions")),
            pd.DataFrame([2, 1, 1], index=price_na.columns, columns=["Total Trades"]),
        )
        pd.testing.assert_series_equal(pf["c"].stats(), pf.stats(column="c"))
        pd.testing.assert_series_equal(pf["c"].stats(), pf_grouped.stats(column="c", group_by=False))
        pd.testing.assert_series_equal(pf_grouped["second"].stats(), pf_grouped.stats(column="second"))
        pd.testing.assert_series_equal(pf_grouped["second"].stats(), pf.stats(column="second", group_by=group_by))
        pd.testing.assert_series_equal(
            pf.replace(wrapper=pf.wrapper.replace(freq="10d")).stats(), pf.stats(settings=dict(freq="10d"))
        )
        stats_df = pf.stats(agg_func=None)
        assert stats_df.shape == (3, 28)
        pd.testing.assert_index_equal(stats_df.index, pf.wrapper.columns)
        pd.testing.assert_index_equal(stats_df.columns, stats_index)

    def test_stats_trades_type(self):
        pf = vbt.Portfolio.from_orders(
            pd.Series([10, 12, 14, 11, 13, 15]), size=[1, 1, -1, -1, 1, np.nan], init_cash=100, freq="1D"
        )
        # The two closed exits (PnL 3 and 0) belong to one winning position. The final buy is still open.
        stats = pf.stats(
            metrics=["total_trades", "win_rate", "total_trades", "win_rate"],
            metric_settings=dict(
                total_trades_1=dict(trades_type="positions", title="Positions"),
                win_rate_1=dict(trades_type="positions", title="Position Win Rate"),
            ),
        )
        assert stats.to_dict() == {"Total Trades": 3, "Win Rate [%]": 50, "Positions": 2, "Position Win Rate": 100}

    @pytest.mark.parametrize("positional", [False, True])
    def test_stats_explicit_group_by(self, positional):
        pf = vbt.Portfolio.from_orders(
            pd.DataFrame({"A": [10, 12], "B": [10, 8]}), size=[[1, 1], [0, 0]], init_cash=[100, 200], freq="1D"
        )
        # Equal and opposite profits cancel when pooled. Their returns on different initial cash balances do not.
        metrics = [("Default", dict(title="Default", calc_func=["total_return", "mean"]))]
        for title, group_by in [("Separate", False), ("Pooled", True)]:
            call = ("total_return", (group_by,)) if positional else ("total_return", (), dict(group_by=group_by))
            metrics.append((title, dict(title=title, calc_func=[call, "mean"])))
        expected = {"Default": 0.005, "Separate": 0.005, "Pooled": 0}
        for order in [metrics, metrics[::-1]]:
            assert pf.stats(metrics=order).to_dict() == pytest.approx(expected)

    def test_returns_stats(self):
        pd.testing.assert_series_equal(
            pf.returns_stats(column="a"),
            pd.Series(
                np.array(
                    [
                        pd.Timestamp("2020-01-01 00:00:00"),
                        pd.Timestamp("2020-01-05 00:00:00"),
                        pd.Timedelta("5 days 00:00:00"),
                        -0.3104900000000077,
                        150.0,
                        -20.30874297799884,
                        1.7044081500801351,
                        0.3104900000000077,
                        pd.Timedelta("4 days 00:00:00"),
                        -13.30804491478906,
                        -65.40868619923044,
                        0.0,
                        -11.738864633265454,
                        -1.2191070234483876,
                        0.12297560887596681,
                        0.0,
                        0.0,
                        -0.0018138061822238526,
                        -0.24888299449497553,
                        0.0007493142128979539,
                    ]
                ),
                index=pd.Index(
                    [
                        "Start",
                        "End",
                        "Period",
                        "Total Return [%]",
                        "Benchmark Return [%]",
                        "Annualized Return [%]",
                        "Annualized Volatility [%]",
                        "Max Drawdown [%]",
                        "Max Drawdown Duration",
                        "Sharpe Ratio",
                        "Calmar Ratio",
                        "Omega Ratio",
                        "Sortino Ratio",
                        "Skew",
                        "Kurtosis",
                        "Tail Ratio",
                        "Common Sense Ratio",
                        "Value at Risk",
                        "Alpha",
                        "Beta",
                    ],
                    dtype="object",
                ),
                name="a",
            ),
        )

    def test_plots(self):
        _ = pf.plot(column="a", subplots="all")
        _ = pf_grouped.plot(column="first", subplots="all")
        _ = pf_grouped.plot(column="a", subplots="all", group_by=False)
        _ = pf_shared.plot(column="a", subplots="all", group_by=False)
        with pytest.raises(Exception):
            _ = pf.plot(subplots="all")
        with pytest.raises(Exception):
            _ = pf_grouped.plot(subplots="all")


# ############# Issue #810: Best Trade [%] definition ############# #


def test_best_trade_pct_definition():
    """Regression test for issue #810.

    Best Trade [%] is the maximum individual trade return, net of fees, relative
    to gross entry notional (NOT portfolio initial cash). By default, only closed
    trades are included; incl_open=True also includes open trades.
    """
    # Two short trades: B has larger PnL, A has higher return
    # Trade A: entry=100, exit=90, size=10  -> PnL=100,  Return=10%
    # Trade B: entry=200, exit=190, size=100 -> PnL=1000, Return=5%
    price = pd.Series(
        [100.0, 90.0, 200.0, 190.0],
        index=pd.date_range("2020-01-01", periods=4, freq="D"),
    )
    # Entries at 0 and 2, exits at 1 and 3
    entries = pd.Series([True, False, True, False], index=price.index)
    exits = pd.Series([False, True, False, True], index=price.index)
    size = pd.Series([10.0, np.nan, 100.0, np.nan], index=price.index)

    pf = vbt.Portfolio.from_signals(price, entries, exits, size=size, direction="shortonly", init_cash=1000000)

    # B has the larger PnL
    assert pf.trades.pnl.max() == 1000.0
    # But A has the higher return -> Best Trade [%] must be 10.0, not 5.0
    np.testing.assert_allclose(pf.trades.returns.max(), 0.10)
    np.testing.assert_allclose(pf.stats()["Best Trade [%]"], 10.0)

    # Definition consistency: stats value == max trade return * 100
    expected = pf.trades.closed.returns.max() * 100
    np.testing.assert_allclose(pf.stats()["Best Trade [%]"], expected)


@pytest.mark.parametrize("fees", [0.0, 0.001])
def test_short_trade_return_math(fees):
    """Short trade return is net of fees, relative to gross entry notional."""
    price = pd.Series(
        [100.0, 90.0],
        index=pd.date_range("2020-01-01", periods=2, freq="D"),
    )
    entries = pd.Series([True, False], index=price.index)
    exits = pd.Series([False, True], index=price.index)

    pf = vbt.Portfolio.from_signals(price, entries, exits, size=10.0, direction="shortonly", fees=fees)
    trade = pf.trades.records_readable.iloc[0]
    # Short: profit when price falls. entry=100, exit=90, size=10
    # Both entry and exit fees reduce PnL; the denominator excludes fees.
    expected_pnl = 10.0 * (100.0 - 90.0) - fees * 10.0 * (100.0 + 90.0)
    np.testing.assert_allclose(trade["PnL"], expected_pnl)
    np.testing.assert_allclose(trade["Return"], trade["PnL"] / (trade["Size"] * trade["Avg Entry Price"]))
    np.testing.assert_allclose(trade["Return"], expected_pnl / 1000.0)


@pytest.mark.parametrize("incl_open", [False, True])
def test_best_worst_trade_pct_incl_open(incl_open):
    """Best/Worst Trade [%] use closed trades unless incl_open=True."""
    price = pd.DataFrame(
        {"best": [100.0, 90.0, 100.0, 80.0, 80.0, 80.0], "worst": [100.0, 90.0, 100.0, 80.0, 100.0, 110.0]},
        index=pd.date_range("2020-01-01", periods=6, freq="D"),
    )
    entries = pd.DataFrame(
        {
            "best": [True, False, True, False, False, False],
            "worst": [True, False, False, False, True, False],
        },
        index=price.index,
    )
    exits = pd.Series([False, True, False, False, False, False], index=price.index)
    pf = vbt.Portfolio.from_signals(price, entries, exits, size=10.0, direction="shortonly", fees=0.001)
    for column, metric, reducer in [
        ("best", "Best Trade [%]", "max"),
        ("worst", "Worst Trade [%]", "min"),
    ]:
        trades = pf[column].trades
        assert trades.closed.count() == 1
        assert trades.open.count() == 1
        selected = trades if incl_open else trades.closed
        expected = getattr(selected.returns, reducer)() * 100
        actual = pf.stats(column=column, settings=dict(incl_open=incl_open))[metric]
        np.testing.assert_allclose(actual, expected)
        if incl_open:
            assert not np.isclose(actual, getattr(trades.closed.returns, reducer)() * 100)


def test_get_positions_unsorted_columns():
    """get_positions_nb must aggregate via col_map indices rather than raw array slices."""
    close = pd.DataFrame(
        {
            "a": [10.0, 11.0, 12.0, 10.0, 15.0],
            "b": [100.0, 90.0, 80.0, 70.0, 60.0],
            "empty": [1.0, 1.0, 1.0, 1.0, 1.0],
            "c": [50.0, 45.0, 40.0, 35.0, 30.0],
        },
        index=pd.date_range("2020-01-01", periods=5, freq="D"),
    )
    # Column "a": one 2-trade long position (bars 0..2), then one 1-trade long position (bars 3..4).
    # Column "b": one 1-trade short position (bars 0..1), then one 2-trade long position (bars 2..4).
    # Column "empty": no trades.
    # Column "c": two 1-trade short positions (bars 0..1, bars 2..4).
    size = pd.DataFrame(
        {
            "a": [1.0, 1.0, -2.0, 1.0, -1.0],
            "b": [-2.0, 2.0, 1.0, 1.0, -2.0],
            "empty": [0.0, 0.0, 0.0, 0.0, 0.0],
            "c": [-1.0, 1.0, -3.0, 0.0, 3.0],
        },
        index=close.index,
    )
    pf = vbt.Portfolio.from_orders(close, size, fees=0.001, fixed_fees=0.5, init_cash=1000.0)
    entry_trades = pf.entry_trades
    expected_positions = vbt.Positions.from_trades(entry_trades)

    # Interleave trades chronologically by entry_idx so trades of the same column and
    # same position are separated by records from other columns.
    order = np.argsort(entry_trades.records_arr["entry_idx"], kind="stable")
    interleaved_records = entry_trades.records_arr[order].copy()
    assert not vbt.records.nb.is_col_sorted_nb(interleaved_records["col"])
    before = interleaved_records.copy()

    col_map = vbt.records.nb.col_map_nb(interleaved_records["col"], close.shape[1])
    actual_nb = nb.get_positions_nb(interleaved_records, col_map)
    record_arrays_close(actual_nb, expected_positions.records_arr)

    actual_dispatch = dispatch.get_positions(interleaved_records, col_map, engine="auto")
    record_arrays_close(actual_dispatch, expected_positions.records_arr)

    interleaved_trades = vbt.EntryTrades(entry_trades.wrapper, interleaved_records, close=close)
    actual_positions = vbt.Positions.from_trades(interleaved_trades)
    record_arrays_close(actual_positions.records_arr, expected_positions.records_arr)
    pd.testing.assert_frame_equal(actual_positions.records_readable, expected_positions.records_readable)
    np.testing.assert_array_equal(interleaved_records, before)


def test_get_positions_single_trade_interleaved():
    """Single-trade positions separated by another column must not absorb foreign trades."""
    close = pd.DataFrame(
        {"a": [10.0, 12.0, 10.0, 15.0], "b": [100.0, 50.0, 50.0, 50.0]},
        index=pd.date_range("2020-01-01", periods=4, freq="D"),
    )
    size = pd.DataFrame(
        {"a": [1.0, -1.0, 1.0, -1.0], "b": [-2.0, 2.0, 0.0, 0.0]},
        index=close.index,
    )
    pf = vbt.Portfolio.from_orders(close, size, init_cash=1000.0)
    exit_trades = pf.exit_trades
    expected_positions = vbt.Positions.from_trades(exit_trades)

    # Put column "b"'s short trade strictly between column "a"'s two single-trade long positions.
    interleaved_records = exit_trades.records_arr[[0, 2, 1]].copy()
    interleaved_trades = vbt.ExitTrades(exit_trades.wrapper, interleaved_records, close=close)
    actual_positions = vbt.Positions.from_trades(interleaved_trades)
    record_arrays_close(actual_positions.records_arr, expected_positions.records_arr)


def test_get_positions_non_monotonic_col_idxs():
    """get_positions_nb must follow col_map order even when raw indices are non-monotonic."""
    close = pd.DataFrame(
        {"a": [10.0, 11.0, 12.0], "b": [20.0, 18.0, 16.0]},
        index=pd.date_range("2020-01-01", periods=3, freq="D"),
    )
    size = pd.DataFrame(
        {"a": [1.0, 2.0, -3.0], "b": [-1.0, -2.0, 3.0]},
        index=close.index,
    )
    pf = vbt.Portfolio.from_orders(close, size, fees=0.002, init_cash=1000.0)
    entry_trades = pf.entry_trades
    expected = vbt.Positions.from_trades(entry_trades).records_arr

    # Reverse the trade order inside each column in the raw array, while col_map points
    # to them in ascending-id order (non-monotonic raw indices: [1, 0] and [3, 2]).
    reordered = entry_trades.records_arr[[1, 0, 3, 2]].copy()
    col_map = (np.array([1, 0, 3, 2], dtype=np.int64), np.array([2, 2], dtype=np.int64))
    actual = nb.get_positions_nb(reordered, col_map)
    record_arrays_close(actual, expected)


def test_fill_position_record_from_idxs_matches_fill_position_record():
    """fill_position_record_from_idxs_nb must match fill_position_record_nb across all fields."""
    close = pd.DataFrame(
        {"a": [10.0, 11.0, 12.0, 15.0], "b": [50.0, 45.0, 40.0, 35.0]},
        index=pd.date_range("2020-01-01", periods=4, freq="D"),
    )
    size = pd.DataFrame(
        {"a": [1.0, 2.0, 1.5, -4.5], "b": [-1.0, -2.0, 3.0, 0.0]},
        index=close.index,
    )
    pf = vbt.Portfolio.from_orders(close, size, fees=0.002, fixed_fees=0.5, init_cash=1000.0)
    trades = pf.entry_trades.records_arr

    # Interleave so column "a"'s 3 trades sit at non-contiguous indices.
    order = np.argsort(trades["entry_idx"], kind="stable")
    interleaved = trades[order].copy()
    tidxs_a = np.flatnonzero(interleaved["col"] == 0).astype(np.int64)
    assert len(tidxs_a) == 3

    expected = np.empty(1, dtype=vbt.portfolio.enums.trade_dt)
    actual = np.empty(1, dtype=vbt.portfolio.enums.trade_dt)
    nb.fill_position_record_nb(expected[0], 7, interleaved[tidxs_a])
    nb.fill_position_record_from_idxs_nb(actual[0], 7, interleaved, tidxs_a)
    record_arrays_close(actual, expected)


def test_fill_entry_trades_in_position_from_col_idxs_matches_wrapper():
    """fill_entry_trades_in_position_from_col_idxs_nb must match fill_entry_trades_in_position_nb."""
    close = pd.DataFrame(
        {
            "a": [10.0, 11.0, 12.0, 15.0, 14.0],
            "empty": [20.0, 20.0, 20.0, 20.0, 20.0],
            "b": [50.0, 45.0, 40.0, 35.0, 30.0],
        },
        index=pd.date_range("2020-01-01", periods=5, freq="D"),
    )
    size = pd.DataFrame(
        {
            "a": [1.0, 2.0, -1.0, -2.0, 1.5],
            "empty": [0.0, 0.0, 0.0, 0.0, 0.0],
            "b": [-1.0, -2.0, 1.5, 2.5, -1.0],
        },
        index=close.index,
    )
    pf = vbt.Portfolio.from_orders(close, size, fees=0.002, fixed_fees=0.5, init_cash=1000.0)
    orders = pf.orders.records_arr

    # Interleave orders across columns so col_idxs is non-contiguous.
    order = np.argsort(orders["idx"], kind="stable")
    interleaved = orders[order].copy()
    col_map = vbt.records.nb.col_map_nb(interleaved["col"], close.shape[1])
    col_idxs, col_lens = col_map
    col_start_idxs = np.cumsum(col_lens) - col_lens

    # Exercise both col=0 (empty col_lens[:0] slice) and col=2 (after an empty column).
    for col, direction in [(0, vbt.portfolio.enums.TradeDirection.Long), (2, vbt.portfolio.enums.TradeDirection.Short)]:
        first_c = 0
        last_c = int(col_lens[col]) - 1
        first_order = interleaved[col_idxs[col_start_idxs[col] + first_c]]
        expected = np.empty(len(interleaved), dtype=vbt.portfolio.enums.trade_dt)
        actual = np.empty(len(interleaved), dtype=vbt.portfolio.enums.trade_dt)

        expected_tidx = nb.fill_entry_trades_in_position_nb(
            interleaved,
            col_map,
            col,
            first_c,
            last_c,
            first_order["size"],
            first_order["fees"],
            close.shape[0] - 1,
            3.0,
            45.0,
            1.2,
            direction,
            vbt.portfolio.enums.TradeStatus.Closed,
            col + 5,
            expected,
            0,
        )
        actual_tidx = nb.fill_entry_trades_in_position_from_col_idxs_nb(
            interleaved,
            col_idxs,
            int(col_start_idxs[col]),
            col,
            first_c,
            last_c,
            first_order["size"],
            first_order["fees"],
            close.shape[0] - 1,
            3.0,
            45.0,
            1.2,
            direction,
            vbt.portfolio.enums.TradeStatus.Closed,
            col + 5,
            actual,
            0,
        )
        assert actual_tidx == expected_tidx > 0
        record_arrays_close(actual[:actual_tidx], expected[:expected_tidx])

    # Also check get_entry_trades_nb produces identical results on interleaved vs column-major orders.
    expected_trades = nb.get_entry_trades_nb(orders, close.values, vbt.records.nb.col_map_nb(orders["col"], close.shape[1]))
    actual_trades = nb.get_entry_trades_nb(interleaved, close.values, col_map)
    assert np.array_equal(actual_trades, expected_trades)
