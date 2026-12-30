import pytest

import vectorbt as vbt


@pytest.mark.parametrize("trade_cls", [vbt.EntryTrades, vbt.ExitTrades])
def test_from_orders_requires_close(trade_cls):
    orders = vbt.Portfolio.from_orders([1.0, 2.0], [1.0, 0.0]).orders.replace(close=None)

    with pytest.raises(ValueError, match="close"):
        trade_cls.from_orders(orders)


@pytest.mark.parametrize("trade_cls", [vbt.EntryTrades, vbt.ExitTrades])
def test_from_orders_accepts_explicit_close(trade_cls):
    orders = vbt.Portfolio.from_orders([1.0, 2.0], [1.0, 0.0]).orders.replace(close=None)

    trades = trade_cls.from_orders(orders, close=[1.0, 3.0], attach_close=False)
    assert trades.exit_price.values.tolist() == [3.0]
    assert trades.close is None
