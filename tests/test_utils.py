import asyncio
import os
import pickle
from collections import defaultdict, namedtuple
from copy import copy, deepcopy
from datetime import datetime as _datetime, timedelta as _timedelta, time as _time, timezone as _timezone
from itertools import product, combinations

import dill
import numpy as np
import pandas as pd
import pytest
import pytz
from numba import njit

import vectorbt as vbt
from vectorbt.generic import dispatch
from vectorbt.utils import (
    checks,
    config,
    decorators,
    docs,
    math_,
    array_,
    random_,
    mapping,
    enum_,
    params,
    attr_,
    datetime_,
    schedule_,
    tags,
    template,
)

seed = 42


# ############# Global ############# #


def setup_module():
    vbt.settings.numba["check_func_suffix"] = True
    vbt.settings.caching.enabled = False
    vbt.settings.caching.whitelist = []
    vbt.settings.caching.blacklist = []


def teardown_module():
    vbt.settings.reset()


# ############# config.py ############# #


class TestConfig:
    def test_copy_dict(self):
        assert config.copy_dict(None) == {}

        def _init_dict():
            return dict(const=0, lst=[1, 2, 3], dct=dict(const=1, lst=[4, 5, 6]))

        dct = _init_dict()
        _dct = config.copy_dict(dct, "shallow", nested=False)
        _dct["const"] = 2
        _dct["dct"]["const"] = 3
        _dct["lst"][0] = 0
        _dct["dct"]["lst"][0] = 0
        assert dct == dict(const=0, lst=[0, 2, 3], dct=dict(const=3, lst=[0, 5, 6]))

        dct = _init_dict()
        _dct = config.copy_dict(dct, "shallow", nested=True)
        _dct["const"] = 2
        _dct["dct"]["const"] = 3
        _dct["lst"][0] = 0
        _dct["dct"]["lst"][0] = 0
        assert dct == dict(const=0, lst=[0, 2, 3], dct=dict(const=1, lst=[0, 5, 6]))

        dct = _init_dict()
        _dct = config.copy_dict(dct, "hybrid", nested=False)
        _dct["const"] = 2
        _dct["dct"]["const"] = 3
        _dct["lst"][0] = 0
        _dct["dct"]["lst"][0] = 0
        assert dct == dict(const=0, lst=[1, 2, 3], dct=dict(const=1, lst=[0, 5, 6]))

        dct = _init_dict()
        _dct = config.copy_dict(dct, "hybrid", nested=True)
        _dct["const"] = 2
        _dct["dct"]["const"] = 3
        _dct["lst"][0] = 0
        _dct["dct"]["lst"][0] = 0
        assert dct == dict(const=0, lst=[1, 2, 3], dct=dict(const=1, lst=[4, 5, 6]))

        def init_config_(**kwargs):
            return config.Config(dict(lst=[1, 2, 3], dct=config.Config(dict(lst=[4, 5, 6]), **kwargs)), **kwargs)

        cfg = init_config_(readonly=True)
        _cfg = config.copy_dict(cfg, "shallow", nested=False)
        assert isinstance(_cfg, config.Config)
        assert _cfg.readonly_
        assert isinstance(_cfg["dct"], config.Config)
        assert _cfg["dct"].readonly_
        _cfg["lst"][0] = 0
        _cfg["dct"]["lst"][0] = 0
        assert cfg["lst"] == [0, 2, 3]
        assert cfg["dct"]["lst"] == [0, 5, 6]

        cfg = init_config_(readonly=True)
        _cfg = config.copy_dict(cfg, "shallow", nested=True)
        assert isinstance(_cfg, config.Config)
        assert _cfg.readonly_
        assert isinstance(_cfg["dct"], config.Config)
        assert _cfg["dct"].readonly_
        _cfg["lst"][0] = 0
        _cfg["dct"]["lst"][0] = 0
        assert cfg["lst"] == [0, 2, 3]
        assert cfg["dct"]["lst"] == [0, 5, 6]

        cfg = init_config_(readonly=True)
        _cfg = config.copy_dict(cfg, "hybrid", nested=False)
        assert isinstance(_cfg, config.Config)
        assert _cfg.readonly_
        assert isinstance(_cfg["dct"], config.Config)
        assert _cfg["dct"].readonly_
        _cfg["lst"][0] = 0
        _cfg["dct"]["lst"][0] = 0
        assert cfg["lst"] == [1, 2, 3]
        assert cfg["dct"]["lst"] == [0, 5, 6]

        cfg = init_config_(readonly=True)
        _cfg = config.copy_dict(cfg, "hybrid", nested=True)
        assert isinstance(_cfg, config.Config)
        assert _cfg.readonly_
        assert isinstance(_cfg["dct"], config.Config)
        assert _cfg["dct"].readonly_
        _cfg["lst"][0] = 0
        _cfg["dct"]["lst"][0] = 0
        assert cfg["lst"] == [1, 2, 3]
        assert cfg["dct"]["lst"] == [4, 5, 6]

        cfg = init_config_(readonly=True)
        _cfg = config.copy_dict(cfg, "deep")
        assert isinstance(_cfg, config.Config)
        assert _cfg.readonly_
        assert isinstance(_cfg["dct"], config.Config)
        assert _cfg["dct"].readonly_
        _cfg["lst"][0] = 0
        _cfg["dct"]["lst"][0] = 0
        assert cfg["lst"] == [1, 2, 3]
        assert cfg["dct"]["lst"] == [4, 5, 6]

    def test_update_dict(self):
        dct = dict(a=1)
        config.update_dict(dct, None)
        assert dct == dct
        config.update_dict(None, dct)
        assert dct == dct

        def init_config_(**kwargs):
            return config.Config(dict(a=0, b=config.Config(dict(c=1), **kwargs)), **kwargs)

        cfg = init_config_()
        config.update_dict(cfg, dict(a=1), nested=False)
        assert cfg == config.Config(dict(a=1, b=config.Config(dict(c=1))))

        cfg = init_config_()
        config.update_dict(cfg, dict(b=dict(c=2)), nested=False)
        assert cfg == config.Config(dict(a=0, b=dict(c=2)))

        cfg = init_config_()
        config.update_dict(cfg, dict(b=dict(c=2)), nested=True)
        assert cfg == config.Config(dict(a=0, b=config.Config(dict(c=2))))

        cfg = init_config_(readonly=True)
        with pytest.raises(Exception):
            config.update_dict(cfg, dict(b=dict(c=2)), nested=True)

        cfg = init_config_(readonly=True)
        config.update_dict(cfg, dict(b=dict(c=2)), nested=True, force=True)
        assert cfg == config.Config(dict(a=0, b=config.Config(dict(c=2))))
        assert cfg.readonly_
        assert cfg["b"].readonly_

        cfg = init_config_(readonly=True)
        config.update_dict(
            cfg,
            config.Config(dict(b=config.Config(dict(c=2), readonly=False)), readonly=False),
            nested=True,
            force=True,
        )
        assert cfg == config.Config(dict(a=0, b=config.Config(dict(c=2))))
        assert cfg.readonly_
        assert cfg["b"].readonly_

        dct = {"sub": {"a": 1}}
        config.update_dict(dct, {"sub": {"a": 2, "extra": 99}, "other": 3}, nested=True, same_keys=True)
        assert dct == {"sub": {"a": 2}}

        dct = {"a": {"b": {"c": 1}}}
        config.update_dict(dct, {"a": {"b": {"c": 2, "d": 3}, "e": 4}, "f": 5}, nested=True, same_keys=True)
        assert dct == {"a": {"b": {"c": 2}}}

        dct = {"sub": {"a": 1}}
        config.update_dict(dct, {"sub": {"a": 2, "extra": 99}, "other": 3}, nested=False, same_keys=True)
        assert dct == {"sub": {"a": 2, "extra": 99}}

    def test_merge_dicts(self):
        assert config.merge_dicts({"a": 1}, {"b": 2}) == {"a": 1, "b": 2}
        assert config.merge_dicts({"a": 1}, {"a": 2}) == {"a": 2}
        assert config.merge_dicts({"a": {"b": 2}}, {"a": {"c": 3}}) == {"a": {"b": 2, "c": 3}}
        assert config.merge_dicts({"a": {"b": 2}}, {"a": {"b": 3}}) == {"a": {"b": 3}}
        assert config.merge_dicts({}, {"a": 1}, same_keys=True) == {}
        assert config.merge_dicts({}, {"a": 1}, {"b": 2}, same_keys=True) == {}
        assert config.merge_dicts(None, {"a": 1}, same_keys=True) == {}
        assert config.merge_dicts(
            {"sub": {"a": 1}},
            {"sub": {"a": 2, "extra": 99}, "other": 3},
            nested=True,
            same_keys=True,
        ) == {"sub": {"a": 2}}
        assert config.merge_dicts({"a": 1}, {"a": 2, "b": 3}, {"a": 4, "c": 5}, same_keys=True) == {"a": 4}

        def init_configs(**kwargs):
            lists = [[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]]
            return (
                lists,
                config.Config(dict(lst=lists[0], dct=dict(a=1, lst=lists[1])), **kwargs),
                dict(lst=lists[2], dct=config.Config(dict(b=2, lst=lists[3]), **kwargs)),
            )

        lists, cfg1, cfg2 = init_configs(readonly=True)
        _cfg = config.merge_dicts(cfg1, cfg2, to_dict=True, copy_mode="shallow", nested=False)
        assert _cfg == dict(lst=lists[2], dct=config.Config(dict(b=2, lst=lists[3])))
        lists[2][0] = 0
        lists[3][0] = 0
        assert _cfg["lst"] == [0, 8, 9]
        assert _cfg["dct"]["lst"] == [0, 11, 12]

        lists, cfg1, cfg2 = init_configs(readonly=True)
        _cfg = config.merge_dicts(cfg1, cfg2, to_dict=True, copy_mode="shallow", nested=True)
        assert _cfg == dict(lst=lists[2], dct=dict(a=1, b=2, lst=lists[3]))
        lists[2][0] = 0
        lists[3][0] = 0
        assert _cfg["lst"] == [0, 8, 9]
        assert _cfg["dct"]["lst"] == [0, 11, 12]

        lists, cfg1, cfg2 = init_configs(readonly=True)
        cfg2["dct"] = config.atomic_dict(cfg2["dct"])
        _cfg = config.merge_dicts(cfg1, cfg2, to_dict=True, copy_mode="shallow", nested=True)
        assert _cfg == dict(lst=lists[2], dct=dict(b=2, lst=lists[3]))
        lists[2][0] = 0
        lists[3][0] = 0
        assert _cfg["lst"] == [0, 8, 9]
        assert _cfg["dct"]["lst"] == [0, 11, 12]

        lists, cfg1, cfg2 = init_configs(readonly=True)
        _cfg = config.merge_dicts(cfg1, config.atomic_dict(cfg2), to_dict=True, copy_mode="shallow", nested=True)
        assert _cfg == config.atomic_dict(lst=lists[2], dct=dict(b=2, lst=lists[3]))
        lists[2][0] = 0
        lists[3][0] = 0
        assert _cfg["lst"] == [0, 8, 9]
        assert _cfg["dct"]["lst"] == [0, 11, 12]

        lists, cfg1, cfg2 = init_configs(readonly=True)
        _cfg = config.merge_dicts(cfg1, cfg2, to_dict=False, copy_mode="shallow", nested=False)
        assert _cfg == config.Config(dict(lst=lists[2], dct=config.Config(dict(b=2, lst=lists[3]))))
        assert _cfg.readonly_
        lists[2][0] = 0
        lists[3][0] = 0
        assert _cfg["lst"] == [0, 8, 9]
        assert _cfg["dct"]["lst"] == [0, 11, 12]

        lists, cfg1, cfg2 = init_configs(readonly=True)
        _cfg = config.merge_dicts(cfg1, cfg2, to_dict=False, copy_mode="hybrid", nested=False)
        assert _cfg == config.Config(dict(lst=lists[2], dct=config.Config(dict(b=2, lst=lists[3]))))
        assert _cfg.readonly_
        lists[2][0] = 0
        lists[3][0] = 0
        assert _cfg["lst"] == [7, 8, 9]
        assert _cfg["dct"]["lst"] == [0, 11, 12]

        lists, cfg1, cfg2 = init_configs(readonly=True)
        _cfg = config.merge_dicts(cfg1, cfg2, to_dict=False, copy_mode="hybrid", nested=True)
        assert _cfg == config.Config(dict(lst=lists[2], dct=dict(a=1, b=2, lst=lists[3])))
        assert _cfg.readonly_
        lists[2][0] = 0
        lists[3][0] = 0
        assert _cfg["lst"] == [7, 8, 9]
        assert _cfg["dct"]["lst"] == [10, 11, 12]

        lists, cfg1, cfg2 = init_configs(readonly=True)
        _cfg = config.merge_dicts(cfg1, cfg2, to_dict=False, copy_mode="deep", nested=False)
        assert _cfg == config.Config(dict(lst=lists[2], dct=config.Config(dict(b=2, lst=lists[3]))))
        assert _cfg.readonly_
        lists[2][0] = 0
        lists[3][0] = 0
        assert _cfg["lst"] == [7, 8, 9]
        assert _cfg["dct"]["lst"] == [10, 11, 12]

    def test_config_copy(self):
        def init_config(**kwargs):
            dct = dict(const=0, lst=[1, 2, 3], dct=config.Config(dict(const=1, lst=[4, 5, 6])))
            return dct, config.Config(dct, **kwargs)

        dct, cfg = init_config(copy_kwargs=dict(copy_mode="shallow"))
        assert isinstance(cfg["dct"], config.Config)
        assert isinstance(cfg.reset_dct_["dct"], config.Config)
        dct["const"] = 2
        dct["dct"]["const"] = 3
        dct["lst"][0] = 0
        dct["dct"]["lst"][0] = 0
        assert cfg == config.Config(dict(const=0, lst=[0, 2, 3], dct=config.Config(dict(const=3, lst=[0, 5, 6]))))
        assert cfg.reset_dct_ == dict(const=0, lst=[0, 2, 3], dct=config.Config(dict(const=3, lst=[0, 5, 6])))

        dct, cfg = init_config(copy_kwargs=dict(copy_mode="shallow"), nested=True)
        assert isinstance(cfg["dct"], config.Config)
        assert isinstance(cfg.reset_dct_["dct"], config.Config)
        dct["const"] = 2
        dct["dct"]["const"] = 3
        dct["lst"][0] = 0
        dct["dct"]["lst"][0] = 0
        assert cfg == config.Config(dict(const=0, lst=[0, 2, 3], dct=config.Config(dict(const=1, lst=[0, 5, 6]))))
        assert cfg.reset_dct_ == dict(const=0, lst=[0, 2, 3], dct=config.Config(dict(const=1, lst=[0, 5, 6])))

        dct, cfg = init_config(copy_kwargs=dict(copy_mode="hybrid"), nested=True)
        assert isinstance(cfg["dct"], config.Config)
        assert isinstance(cfg.reset_dct_["dct"], config.Config)
        dct["const"] = 2
        dct["dct"]["const"] = 3
        dct["lst"][0] = 0
        dct["dct"]["lst"][0] = 0
        assert cfg == config.Config(dict(const=0, lst=[1, 2, 3], dct=config.Config(dict(const=1, lst=[4, 5, 6]))))
        assert cfg.reset_dct_ == dict(const=0, lst=[1, 2, 3], dct=config.Config(dict(const=1, lst=[4, 5, 6])))

        dct, cfg = init_config(
            copy_kwargs=dict(copy_mode="shallow"), reset_dct_copy_kwargs=dict(copy_mode="hybrid"), nested=True
        )
        assert isinstance(cfg["dct"], config.Config)
        assert isinstance(cfg.reset_dct_["dct"], config.Config)
        dct["const"] = 2
        dct["dct"]["const"] = 3
        dct["lst"][0] = 0
        dct["dct"]["lst"][0] = 0
        assert cfg == config.Config(dict(const=0, lst=[0, 2, 3], dct=config.Config(dict(const=1, lst=[0, 5, 6]))))
        assert cfg.reset_dct_ == dict(const=0, lst=[1, 2, 3], dct=config.Config(dict(const=1, lst=[4, 5, 6])))

        dct, cfg = init_config(copy_kwargs=dict(copy_mode="deep"), nested=True)
        assert isinstance(cfg["dct"], config.Config)
        assert isinstance(cfg.reset_dct_["dct"], config.Config)
        dct["const"] = 2
        dct["dct"]["const"] = 3
        dct["lst"][0] = 0
        dct["dct"]["lst"][0] = 0
        assert cfg == config.Config(dict(const=0, lst=[1, 2, 3], dct=config.Config(dict(const=1, lst=[4, 5, 6]))))
        assert cfg.reset_dct_ == dict(const=0, lst=[1, 2, 3], dct=config.Config(dict(const=1, lst=[4, 5, 6])))

        init_d, _ = init_config()
        init_d = config.copy_dict(init_d, "deep")
        dct, cfg = init_config(copy_kwargs=dict(copy_mode="hybrid"), reset_dct=init_d, nested=True)
        assert isinstance(cfg["dct"], config.Config)
        assert isinstance(cfg.reset_dct_["dct"], config.Config)
        dct["const"] = 2
        dct["dct"]["const"] = 3
        assert cfg == config.Config(dict(const=0, lst=[1, 2, 3], dct=config.Config(dict(const=1, lst=[4, 5, 6]))))
        init_d["lst"][0] = 0
        init_d["dct"]["lst"][0] = 0
        assert cfg == config.Config(dict(const=0, lst=[1, 2, 3], dct=config.Config(dict(const=1, lst=[4, 5, 6]))))
        assert cfg.reset_dct_ == dict(const=0, lst=[1, 2, 3], dct=config.Config(dict(const=1, lst=[4, 5, 6])))

        init_d, _ = init_config()
        init_d = config.copy_dict(init_d, "deep")
        dct, cfg = init_config(
            copy_kwargs=dict(copy_mode="hybrid"),
            reset_dct=init_d,
            reset_dct_copy_kwargs=dict(copy_mode="shallow"),
            nested=True,
        )
        assert isinstance(cfg["dct"], config.Config)
        assert isinstance(cfg.reset_dct_["dct"], config.Config)
        dct["const"] = 2
        dct["dct"]["const"] = 3
        dct["lst"][0] = 0
        dct["dct"]["lst"][0] = 0
        init_d["const"] = 2
        init_d["dct"]["const"] = 3
        init_d["lst"][0] = 0
        init_d["dct"]["lst"][0] = 0
        assert cfg == config.Config(dict(const=0, lst=[1, 2, 3], dct=config.Config(dict(const=1, lst=[4, 5, 6]))))
        assert cfg.reset_dct_ == dict(const=0, lst=[0, 2, 3], dct=config.Config(dict(const=1, lst=[0, 5, 6])))

        _, cfg = init_config(nested=True)
        _cfg = copy(cfg)
        _cfg["const"] = 2
        _cfg["dct"]["const"] = 3
        _cfg["lst"][0] = 0
        _cfg["dct"]["lst"][0] = 0
        _cfg.reset_dct_["const"] = 2
        _cfg.reset_dct_["dct"]["const"] = 3
        _cfg.reset_dct_["lst"][0] = 0
        _cfg.reset_dct_["dct"]["lst"][0] = 0
        assert cfg == config.Config(dict(const=0, lst=[0, 2, 3], dct=config.Config(dict(const=3, lst=[0, 5, 6]))))
        assert cfg.reset_dct_ == dict(const=2, lst=[0, 2, 3], dct=config.Config(dict(const=3, lst=[0, 5, 6])))

        _, cfg = init_config(nested=True)
        _cfg = deepcopy(cfg)
        _cfg["const"] = 2
        _cfg["dct"]["const"] = 3
        _cfg["lst"][0] = 0
        _cfg["dct"]["lst"][0] = 0
        _cfg.reset_dct_["const"] = 2
        _cfg.reset_dct_["dct"]["const"] = 3
        _cfg.reset_dct_["lst"][0] = 0
        _cfg.reset_dct_["dct"]["lst"][0] = 0
        assert cfg == config.Config(dict(const=0, lst=[1, 2, 3], dct=config.Config(dict(const=1, lst=[4, 5, 6]))))
        assert cfg.reset_dct_ == dict(const=0, lst=[1, 2, 3], dct=config.Config(dict(const=1, lst=[4, 5, 6])))

        _, cfg = init_config(copy_kwargs=dict(copy_mode="hybrid"), nested=True)
        _cfg = cfg.copy()
        _cfg["const"] = 2
        _cfg["dct"]["const"] = 3
        _cfg["lst"][0] = 0
        _cfg["dct"]["lst"][0] = 0
        _cfg.reset_dct_["const"] = 2
        _cfg.reset_dct_["dct"]["const"] = 3
        _cfg.reset_dct_["lst"][0] = 0
        _cfg.reset_dct_["dct"]["lst"][0] = 0
        assert cfg == config.Config(dict(const=0, lst=[1, 2, 3], dct=config.Config(dict(const=1, lst=[4, 5, 6]))))
        assert cfg.reset_dct_ == dict(const=0, lst=[1, 2, 3], dct=config.Config(dict(const=1, lst=[4, 5, 6])))

        _, cfg = init_config(copy_kwargs=dict(copy_mode="hybrid"), nested=True)
        _cfg = cfg.copy(reset_dct_copy_kwargs=dict(copy_mode="shallow"))
        _cfg["const"] = 2
        _cfg["dct"]["const"] = 3
        _cfg["lst"][0] = 0
        _cfg["dct"]["lst"][0] = 0
        _cfg.reset_dct_["const"] = 2
        _cfg.reset_dct_["dct"]["const"] = 3
        _cfg.reset_dct_["lst"][0] = 0
        _cfg.reset_dct_["dct"]["lst"][0] = 0
        assert cfg == config.Config(dict(const=0, lst=[1, 2, 3], dct=config.Config(dict(const=1, lst=[4, 5, 6]))))
        assert cfg.reset_dct_ == dict(const=0, lst=[0, 2, 3], dct=config.Config(dict(const=1, lst=[0, 5, 6])))

        _, cfg = init_config(nested=True)
        _cfg = cfg.copy(copy_mode="deep")
        _cfg["const"] = 2
        _cfg["dct"]["const"] = 3
        _cfg["lst"][0] = 0
        _cfg["dct"]["lst"][0] = 0
        _cfg.reset_dct_["const"] = 2
        _cfg.reset_dct_["dct"]["const"] = 3
        _cfg.reset_dct_["lst"][0] = 0
        _cfg.reset_dct_["dct"]["lst"][0] = 0
        assert cfg == config.Config(dict(const=0, lst=[1, 2, 3], dct=config.Config(dict(const=1, lst=[4, 5, 6]))))
        assert cfg.reset_dct_ == dict(const=0, lst=[1, 2, 3], dct=config.Config(dict(const=1, lst=[4, 5, 6])))

    @pytest.mark.parametrize("reset_kwargs", [{}, {"copy_mode": "deep"}])
    def test_config_copy_reset_checkpoint(self, reset_kwargs):
        source = config.Config(dict(weights=[[0.4, 0.6]]))
        # Request deep reset state either with the current values or as a reset-only override.
        copy_mode = "shallow" if reset_kwargs else "deep"
        copied = source.copy(copy_mode=copy_mode, reset_dct_copy_kwargs=reset_kwargs)
        source["weights"][0][0] = 0.9

        # The source keeps its original hybrid checkpoint, which shares the inner list.
        source.reset()
        copied.reset()
        assert source["weights"] == [[0.9, 0.6]]
        assert copied["weights"] == [[0.4, 0.6]]

    def test_config_convert_dicts(self):
        cfg = config.Config(dict(dct=dict(dct=config.Config(dict()))), nested=True, convert_dicts=True)
        assert cfg.nested_
        assert cfg.convert_dicts_
        assert isinstance(cfg["dct"], config.Config)
        assert cfg["dct"].nested_
        assert cfg["dct"].convert_dicts_
        assert isinstance(cfg["dct"]["dct"], config.Config)
        assert not cfg["dct"]["dct"].nested_
        assert not cfg["dct"]["dct"].convert_dicts_

    def test_config_from_config(self):
        cfg = config.Config(
            config.Config(
                dct=dict(a=0),
                copy_kwargs=dict(copy_mode="deep", nested=True),
                reset_dct=dict(b=0),
                reset_dct_copy_kwargs=dict(copy_mode="deep", nested=True),
                frozen_keys=True,
                readonly=True,
                nested=True,
                convert_dicts=True,
                as_attrs=True,
            )
        )
        assert dict(cfg) == dict(a=0)
        assert cfg.copy_kwargs_ == dict(copy_mode="deep", nested=True)
        assert cfg.reset_dct_ == dict(b=0)
        assert cfg.reset_dct_copy_kwargs_ == dict(copy_mode="deep", nested=True)
        assert cfg.frozen_keys_
        assert cfg.readonly_
        assert cfg.nested_
        assert cfg.convert_dicts_
        assert cfg.as_attrs_

        c2 = config.Config(
            dct=cfg,
            copy_kwargs=dict(copy_mode="hybrid"),
            reset_dct=dict(b=0),
            reset_dct_copy_kwargs=dict(nested=False),
            frozen_keys=False,
            readonly=False,
            nested=False,
            convert_dicts=False,
            as_attrs=False,
        )
        assert dict(c2) == dict(a=0)
        assert c2.copy_kwargs_ == dict(copy_mode="hybrid", nested=True)
        assert c2.reset_dct_ == dict(b=0)
        assert c2.reset_dct_copy_kwargs_ == dict(copy_mode="hybrid", nested=False)
        assert not c2.frozen_keys_
        assert not c2.readonly_
        assert not c2.nested_
        assert not c2.convert_dicts_
        assert not c2.as_attrs_

    def test_config_defaults(self):
        cfg = config.Config(dict(a=0))
        assert dict(cfg) == dict(a=0)
        assert cfg.copy_kwargs_ == dict(copy_mode="hybrid", nested=False)
        assert cfg.reset_dct_ == dict(a=0)
        assert cfg.reset_dct_copy_kwargs_ == dict(copy_mode="hybrid", nested=False)
        assert not cfg.frozen_keys_
        assert not cfg.readonly_
        assert not cfg.nested_
        assert not cfg.convert_dicts_
        assert not cfg.as_attrs_

        vbt.settings.config.reset()
        vbt.settings.config["copy_kwargs"] = dict(copy_mode="deep")
        vbt.settings.config["reset_dct_copy_kwargs"] = dict(copy_mode="deep")
        vbt.settings.config["frozen_keys"] = True
        vbt.settings.config["readonly"] = True
        vbt.settings.config["nested"] = True
        vbt.settings.config["convert_dicts"] = True
        vbt.settings.config["as_attrs"] = True

        cfg = config.Config(dict(a=0))
        assert dict(cfg) == dict(a=0)
        assert cfg.copy_kwargs_ == dict(copy_mode="deep", nested=True)
        assert cfg.reset_dct_ == dict(a=0)
        assert cfg.reset_dct_copy_kwargs_ == dict(copy_mode="deep", nested=True)
        assert cfg.frozen_keys_
        assert cfg.readonly_
        assert cfg.nested_
        assert cfg.convert_dicts_
        assert cfg.as_attrs_

        vbt.settings.config.reset()

    def test_config_as_attrs(self):
        cfg = config.Config(dict(a=0, b=0, dct=dict(d=0)), as_attrs=True)
        assert cfg.a == 0
        assert cfg.b == 0
        with pytest.raises(Exception):
            assert cfg.dct.d == 0

        cfg.e = 0
        assert cfg["e"] == 0
        cfg["f"] = 0
        assert cfg.f == 0
        with pytest.raises(Exception):
            assert cfg.g == 0
        del cfg["f"]
        with pytest.raises(Exception):
            assert cfg.f == 0
        del cfg.e
        with pytest.raises(Exception):
            assert cfg["e"] == 0
        cfg.clear()
        assert dict(cfg) == dict()
        assert not hasattr(cfg, "a")
        assert not hasattr(cfg, "b")
        cfg.a = 0
        cfg.b = 0
        cfg.pop("a")
        assert not hasattr(cfg, "a")
        cfg.popitem()
        assert not hasattr(cfg, "b")

        cfg = config.Config(dict(a=0, b=0, dct=dict(d=0)), as_attrs=True, nested=True, convert_dicts=True)
        assert cfg.a == 0
        assert cfg.b == 0
        assert cfg.dct.d == 0

        with pytest.raises(Exception):
            _ = config.Config(dict(readonly_=True), as_attrs=True)
        with pytest.raises(Exception):
            _ = config.Config(dict(values=True), as_attrs=True)
        with pytest.raises(Exception):
            _ = config.Config(dict(update=True), as_attrs=True)

    def test_config_frozen_keys(self):
        cfg = config.Config(dict(a=0), frozen_keys=False)
        cfg.pop("a")
        assert dict(cfg) == dict()

        cfg = config.Config(dict(a=0), frozen_keys=False)
        cfg.popitem()
        assert dict(cfg) == dict()

        cfg = config.Config(dict(a=0), frozen_keys=False)
        cfg.clear()
        assert dict(cfg) == dict()

        cfg = config.Config(dict(a=0), frozen_keys=False)
        cfg.update(dict(a=1))
        assert dict(cfg) == dict(a=1)

        cfg = config.Config(dict(a=0), frozen_keys=False)
        cfg.update(dict(b=0))
        assert dict(cfg) == dict(a=0, b=0)

        cfg = config.Config(dict(a=0), frozen_keys=False)
        del cfg["a"]
        assert dict(cfg) == dict()

        cfg = config.Config(dict(a=0), frozen_keys=False)
        cfg["a"] = 1
        assert dict(cfg) == dict(a=1)

        cfg = config.Config(dict(a=0), frozen_keys=False)
        cfg["b"] = 0
        assert dict(cfg) == dict(a=0, b=0)

        cfg = config.Config(dict(a=0), frozen_keys=True)
        with pytest.raises(Exception):
            cfg.pop("a")
        cfg.pop("a", force=True)
        assert dict(cfg) == dict()

        cfg = config.Config(dict(a=0), frozen_keys=True)
        with pytest.raises(Exception):
            cfg.popitem()
        cfg.popitem(force=True)
        assert dict(cfg) == dict()

        cfg = config.Config(dict(a=0), frozen_keys=True)
        with pytest.raises(Exception):
            cfg.clear()
        cfg.clear(force=True)
        assert dict(cfg) == dict()

        cfg = config.Config(dict(a=0), frozen_keys=True)
        cfg.update(dict(a=1))
        assert dict(cfg) == dict(a=1)

        cfg = config.Config(dict(a=0), frozen_keys=True)
        with pytest.raises(Exception):
            cfg.update(dict(b=0))
        cfg.update(dict(b=0), force=True)
        assert dict(cfg) == dict(a=0, b=0)

        cfg = config.Config(dict(a=0), frozen_keys=True)
        with pytest.raises(Exception):
            del cfg["a"]
        cfg.__delitem__("a", force=True)
        assert dict(cfg) == dict()

        cfg = config.Config(dict(a=0), frozen_keys=True)
        cfg["a"] = 1
        assert dict(cfg) == dict(a=1)

        cfg = config.Config(dict(a=0), frozen_keys=True)
        with pytest.raises(Exception):
            cfg["b"] = 0
        cfg.__setitem__("b", 0, force=True)
        assert dict(cfg) == dict(a=0, b=0)

    def test_config_readonly(self):
        cfg = config.Config(dict(a=0), readonly=False)
        cfg.pop("a")
        assert dict(cfg) == dict()

        cfg = config.Config(dict(a=0), readonly=False)
        cfg.popitem()
        assert dict(cfg) == dict()

        cfg = config.Config(dict(a=0), readonly=False)
        cfg.clear()
        assert dict(cfg) == dict()

        cfg = config.Config(dict(a=0), readonly=False)
        cfg.update(dict(a=1))
        assert dict(cfg) == dict(a=1)

        cfg = config.Config(dict(a=0), readonly=False)
        cfg.update(dict(b=0))
        assert dict(cfg) == dict(a=0, b=0)

        cfg = config.Config(dict(a=0), readonly=False)
        del cfg["a"]
        assert dict(cfg) == dict()

        cfg = config.Config(dict(a=0), readonly=False)
        cfg["a"] = 1
        assert dict(cfg) == dict(a=1)

        cfg = config.Config(dict(a=0), readonly=False)
        cfg["b"] = 0
        assert dict(cfg) == dict(a=0, b=0)

        cfg = config.Config(dict(a=0), readonly=True)
        with pytest.raises(Exception):
            cfg.pop("a")
        cfg.pop("a", force=True)
        assert dict(cfg) == dict()

        cfg = config.Config(dict(a=0), readonly=True)
        with pytest.raises(Exception):
            cfg.popitem()
        cfg.popitem(force=True)
        assert dict(cfg) == dict()

        cfg = config.Config(dict(a=0), readonly=True)
        with pytest.raises(Exception):
            cfg.clear()
        cfg.clear(force=True)
        assert dict(cfg) == dict()

        cfg = config.Config(dict(a=0), readonly=True)
        with pytest.raises(Exception):
            cfg.update(dict(a=1))
        cfg.update(dict(a=1), force=True)
        assert dict(cfg) == dict(a=1)

        cfg = config.Config(dict(a=0), readonly=True)
        with pytest.raises(Exception):
            cfg.update(dict(b=0))
        cfg.update(dict(b=0), force=True)
        assert dict(cfg) == dict(a=0, b=0)

        cfg = config.Config(dict(a=0), readonly=True)
        with pytest.raises(Exception):
            del cfg["a"]
        cfg.__delitem__("a", force=True)
        assert dict(cfg) == dict()

        cfg = config.Config(dict(a=0), readonly=True)
        with pytest.raises(Exception):
            cfg["a"] = 1
        cfg.__setitem__("a", 1, force=True)
        assert dict(cfg) == dict(a=1)

        cfg = config.Config(dict(a=0), readonly=True)
        with pytest.raises(Exception):
            cfg["b"] = 0
        cfg.__setitem__("b", 0, force=True)
        assert dict(cfg) == dict(a=0, b=0)

    @pytest.mark.parametrize("flags,error", [(dict(readonly=True), TypeError), (dict(frozen_keys=True), KeyError)])
    def test_config_setdefault_guarded(self, flags, error):
        """A lookup is allowed on protected configs, but inserting a new key is blocked."""
        cfg = config.Config(dict(a=1), **flags)
        assert cfg.setdefault("a", 2) == 1
        with pytest.raises(error):
            cfg.setdefault("b", 2)
        assert dict(cfg) == dict(a=1)
        assert cfg.a == 1 and not hasattr(cfg, "b")
        assert cfg.reset_dct_ == dict(a=1)

    def test_config_setdefault_attrs(self):
        """Inserted defaults share identity with their attributes and disappear on reset."""
        cfg = config.Config(dict(a=1), as_attrs=True)
        assert cfg.setdefault("empty") is None
        assert cfg.setdefault("empty", 2) is None
        assert cfg["empty"] is cfg.empty is None
        value = []
        assert cfg.setdefault("values_list", value) is value
        assert cfg["values_list"] is cfg.values_list is value
        cfg.reset()
        assert dict(cfg) == dict(a=1)
        assert not hasattr(cfg, "empty") and not hasattr(cfg, "values_list")

    def test_config_merge_with(self):
        cfg1 = config.Config(dict(a=0, dct=dict(b=1, dct=config.Config(dict(c=2), readonly=False))), readonly=False)
        cfg2 = config.Config(dict(d=3, dct=config.Config(dict(e=4, dct=dict(f=5)), readonly=True)), readonly=True)
        _cfg = cfg1.merge_with(cfg2)
        assert _cfg == dict(a=0, d=3, dct=cfg2["dct"])
        assert not isinstance(_cfg, config.Config)
        assert isinstance(_cfg["dct"], config.Config)
        assert not isinstance(_cfg["dct"]["dct"], config.Config)

        _cfg = cfg1.merge_with(cfg2, to_dict=False, nested=False)
        assert _cfg == config.Config(dict(a=0, d=3, dct=cfg2["dct"]))
        assert not _cfg.readonly_
        assert isinstance(_cfg["dct"], config.Config)
        assert _cfg["dct"].readonly_
        assert not isinstance(_cfg["dct"]["dct"], config.Config)

        _cfg = cfg1.merge_with(cfg2, to_dict=False, nested=True)
        assert _cfg == config.Config(dict(a=0, d=3, dct=dict(b=1, e=4, dct=config.Config(dict(c=2, f=5)))))
        assert not _cfg.readonly_
        assert not isinstance(_cfg["dct"], config.Config)
        assert isinstance(_cfg["dct"]["dct"], config.Config)
        assert not _cfg["dct"]["dct"].readonly_

    def test_config_to_dict(self):
        cfg = config.Config(
            dict(a=config.Config(dict(b=config.Config(dict(c=1))))),
            nested=True,
        )
        dct = cfg.to_dict()
        assert type(dct) is dict
        assert type(dct["a"]) is dict
        assert type(dct["a"]["b"]) is dict
        assert dct == dict(a=dict(b=dict(c=1)))

        dct_shallow = cfg.to_dict(nested=False)
        assert type(dct_shallow) is dict
        assert isinstance(dct_shallow["a"], config.Config)
        assert isinstance(dct_shallow["a"]["b"], config.Config)
        assert dct_shallow == dict(a=config.Config(dict(b=config.Config(dict(c=1)))))

        flat_cfg = config.Config(
            dict(a=config.Config(dict(b=1))),
            nested=False,
        )
        flat_dct = flat_cfg.to_dict()
        assert type(flat_dct) is dict
        assert isinstance(flat_dct["a"], config.Config)
        assert flat_dct == dict(a=config.Config(dict(b=1)))

        nested_dct = flat_cfg.to_dict(nested=True)
        assert type(nested_dct) is dict
        assert type(nested_dct["a"]) is dict
        assert nested_dct == dict(a=dict(b=1))

    def test_config_reset(self):
        cfg = config.Config(dict(a=0, dct=dict(b=0)), copy_kwargs=dict(copy_mode="shallow"))
        cfg["a"] = 1
        cfg["dct"]["b"] = 1
        cfg.reset()
        assert cfg == config.Config(dict(a=0, dct=dict(b=1)))

        cfg = config.Config(dict(a=0, dct=dict(b=0)), copy_kwargs=dict(copy_mode="hybrid"))
        cfg["a"] = 1
        cfg["dct"]["b"] = 1
        cfg.reset()
        assert cfg == config.Config(dict(a=0, dct=dict(b=0)))

        cfg = config.Config(dict(a=0, dct=dict(b=0)), copy_kwargs=dict(copy_mode="deep"))
        cfg["a"] = 1
        cfg["dct"]["b"] = 1
        cfg.reset()
        assert cfg == config.Config(dict(a=0, dct=dict(b=0)))

    @pytest.mark.parametrize("failure", ["missing", "unreadable", "corrupt", "nonmapping", "nested", "constructor"])
    def test_pickleable_dict_load_update_rejected(self, tmp_path, failure):
        path = tmp_path / "replacement"
        payloads = {
            "corrupt": b"!",
            "nonmapping": pickle.dumps([1, 2]),
            "nested": pickle.dumps({"child": config.DumpTuple(config.Pickleable, b"!")}),
            "constructor": pickle.dumps({0: "non-string key"}),
        }
        errors = {
            "missing": FileNotFoundError,
            "unreadable": OSError,
            "corrupt": pickle.UnpicklingError,
            "nonmapping": AttributeError,
            "nested": pickle.UnpicklingError,
            "constructor": TypeError,
        }
        if failure == "unreadable":
            path.mkdir()
        elif failure in payloads:
            path.write_bytes(payloads[failure])

        # Rejection at any load/reconstruction stage must retain the original values and references.
        units = [2]
        positions = {"A": units}
        target = config.PickleableDict({"positions": positions, "cash": 100})
        with pytest.raises(errors[failure]):
            target.load_update(path)
        assert target == {"positions": {"A": [2]}, "cash": 100}
        assert target["positions"] is positions
        assert target["positions"]["A"] is units

    @pytest.mark.parametrize("empty", [False, True])
    def test_pickleable_dict_load_update(self, tmp_path, empty):
        replacement = config.PickleableDict()
        if not empty:
            replacement.update(positions={"A": [3]}, config=config.Config({"limit": 5}, readonly=True))
        path = tmp_path / "replacement"
        replacement.save(path)
        target = config.PickleableDict({"obsolete": [1]})
        alias = target

        # Successful loading still replaces all keys in place, including with an empty mapping.
        assert target.load_update(path, ignore=True) is None
        assert target is alias
        assert target == replacement
        if not empty:
            assert isinstance(target["config"], config.Config)
            assert target["config"].readonly_

    def test_config_save_and_load(self, tmp_path):
        cfg = config.Config(
            dct=dict(a=0, dct=dict(b=[1, 2, 3], dct=config.Config(readonly=False))),
            copy_kwargs=dict(copy_mode="deep", nested=True),
            reset_dct=dict(b=0),
            reset_dct_copy_kwargs=dict(copy_mode="deep", nested=True),
            frozen_keys=True,
            readonly=True,
            nested=True,
            convert_dicts=True,
            as_attrs=True,
        )
        cfg.save(tmp_path / "config")
        new_cfg = config.Config.load(tmp_path / "config")
        assert new_cfg == deepcopy(cfg)
        assert new_cfg.__dict__ == deepcopy(cfg).__dict__

    def test_config_load_update(self, tmp_path):
        cfg1 = config.Config(
            dct=dict(a=0, dct=dict(b=[1, 2, 3], dct=config.Config(readonly=False))),
            copy_kwargs=dict(copy_mode="deep", nested=True),
            reset_dct=dict(b=0),
            reset_dct_copy_kwargs=dict(copy_mode="deep", nested=True),
            frozen_keys=True,
            readonly=True,
            nested=True,
            convert_dicts=True,
            as_attrs=True,
        )
        cfg2 = config.Config(
            dct=dict(a=1, dct=dict(b=[4, 5, 6], dct=config.Config(readonly=True))),
            copy_kwargs=dict(copy_mode="shallow", nested=False),
            reset_dct=dict(b=1),
            reset_dct_copy_kwargs=dict(copy_mode="shallow", nested=False),
            frozen_keys=False,
            readonly=False,
            nested=False,
            convert_dicts=False,
            as_attrs=False,
        )
        cfg1.save(tmp_path / "config")
        cfg2.load_update(tmp_path / "config")
        assert cfg2 == deepcopy(cfg1)
        assert cfg2.__dict__ == cfg1.__dict__

    def test_config_pickle(self):
        cfg = config.Config(
            dct=dict(a=0, dct=dict(b=[1, 2, 3], dct=config.Config(dict(c=4), readonly=True))),
            copy_kwargs=dict(copy_mode="deep", nested=True),
            reset_dct=dict(b=0),
            reset_dct_copy_kwargs=dict(copy_mode="deep", nested=True),
            frozen_keys=True,
            readonly=True,
            nested=True,
            convert_dicts=True,
            as_attrs=True,
        )
        for serializer in (pickle, dill):
            new_cfg = serializer.loads(serializer.dumps(cfg))
            assert new_cfg == cfg
            assert new_cfg.__dict__ == cfg.__dict__
            assert new_cfg.readonly_
            assert new_cfg.frozen_keys_
            assert new_cfg.as_attrs_
            assert new_cfg.dct.readonly_

    def test_get_func_kwargs(self):
        def f(a, *args, b=2, **kwargs):
            pass

        assert config.get_func_kwargs(f) == {"b": 2}

    def test_get_func_arg_names(self):
        def f(a, *args, b=2, **kwargs):
            pass

        assert config.get_func_arg_names(f) == ["a", "b"]

    def test_configured(self, tmp_path):
        class H(config.Configured):
            @property
            def writeable_attrs(self):
                return {"my_attr", "my_cfg"}

            def __init__(self, a, b=2, **kwargs):
                super().__init__(a=a, b=b, **kwargs)
                self.my_attr = 100
                self.my_cfg = config.Config(dict(sr=pd.Series([1, 2, 3])))

        assert H(1).config == {"a": 1, "b": 2}
        assert H(1).replace(b=3).config == {"a": 1, "b": 3}
        assert H(1).replace(c=4).config == {"a": 1, "b": 2, "c": 4}
        assert H(pd.Series([1, 2, 3])) == H(pd.Series([1, 2, 3]))
        assert H(pd.Series([1, 2, 3])) != H(pd.Series([1, 2, 4]))
        assert H(pd.DataFrame([1, 2, 3])) == H(pd.DataFrame([1, 2, 3]))
        assert H(pd.DataFrame([1, 2, 3])) != H(pd.DataFrame([1, 2, 4]))
        assert H(pd.Index([1, 2, 3])) == H(pd.Index([1, 2, 3]))
        assert H(pd.Index([1, 2, 3])) != H(pd.Index([1, 2, 4]))
        assert H(np.array([1, 2, 3])) == H(np.array([1, 2, 3]))
        assert H(np.array([1, 2, 3])) != H(np.array([1, 2, 4]))
        assert H(None) == H(None)
        assert H(None) != H(10.0)

        h = H(1)
        h.my_attr = 200
        h.my_cfg["df"] = pd.DataFrame([1, 2, 3])
        h2 = H(1)
        h2.my_attr = 200
        h2.my_cfg["df"] = pd.DataFrame([1, 2, 3])
        h.save(tmp_path / "configured")
        new_h = H.load(tmp_path / "configured")
        assert new_h == h2
        assert new_h != H(1)
        assert new_h.__dict__ == h2.__dict__
        assert new_h.__dict__ != H(1).__dict__
        assert new_h.my_attr == h.my_attr
        assert new_h.my_cfg == h.my_cfg

    def test_configured_pickle(self):
        h = _ConfiguredPickleTarget(1)
        h.my_attr = 200
        h.my_cfg["df"] = pd.DataFrame([1, 2, 3])
        for serializer in (pickle, dill):
            new_h = serializer.loads(serializer.dumps(h))
            assert new_h == h
            assert new_h.my_attr == h.my_attr
            assert new_h.my_cfg == h.my_cfg

    def test_configured_pickle_shared_data(self):
        a = np.arange(1000.0)
        h1, h2 = _ConfiguredPickleTarget(a), _ConfiguredPickleTarget(a, b=3)
        new_h1, new_h2 = pickle.loads(pickle.dumps((h1, h2)))
        assert new_h1.config["a"] is new_h2.config["a"]

        buffers = []
        dumps = pickle.dumps(h1, protocol=5, buffer_callback=buffers.append)
        assert a.nbytes in [buffer.raw().nbytes for buffer in buffers]
        assert len(dumps) < a.nbytes
        assert pickle.loads(dumps, buffers=buffers) == h1

    def test_configured_copy(self):
        h = _ConfiguredPickleTarget((i for i in range(3)))  # generators can't be pickled
        h.not_writeable = [1, 2, 3]
        new_h = copy(h)
        assert type(new_h) is type(h)
        assert new_h.config is h.config
        assert new_h.my_cfg is h.my_cfg
        assert new_h.not_writeable is h.not_writeable

        h = _ConfiguredPickleTarget([1, 2, 3])
        h.not_writeable = h.config["a"]
        new_h = deepcopy(h)
        assert new_h == h
        assert new_h.config["a"] is not h.config["a"]
        assert new_h.not_writeable is new_h.config["a"]


class _ConfiguredPickleTarget(config.Configured):
    @property
    def writeable_attrs(self):
        return {"my_attr", "my_cfg"}

    def __init__(self, a, b=2, **kwargs):
        super().__init__(a=a, b=b, **kwargs)
        self.my_attr = 100
        self.my_cfg = config.Config(dict(sr=pd.Series([1, 2, 3])))


# ############# decorators.py ############# #


class _CachedMethodPickleTarget:
    def __init__(self, base):
        self.base = base
        self.calls = 0

    @decorators.cached_method
    def compute(self, x):
        self.calls += 1
        return self.base + x


class TestDecorators:
    def test_class_or_instancemethod(self):
        class G:
            @decorators.class_or_instancemethod
            def g(cls_or_self):
                if isinstance(cls_or_self, type):
                    return True  # class
                return False  # instance

        assert G.g()
        assert not G().g()

    def test_class_or_instanceproperty(self):
        class G:
            @decorators.class_or_instanceproperty
            def g(cls_or_self):
                if isinstance(cls_or_self, type):
                    return True  # class
                return False  # instance

        assert G.g
        assert not G().g

    def test_custom_property(self):
        class G:
            @decorators.custom_property(some="key")
            def cache_me(self):
                return np.random.uniform()

        assert "some" in G.cache_me.flags
        assert G.cache_me.flags["some"] == "key"

    def test_custom_method(self):
        class G:
            @decorators.custom_method(some="key")
            def cache_me(self):
                return np.random.uniform()

        assert "some" in G.cache_me.flags
        assert G.cache_me.flags["some"] == "key"

    @pytest.mark.parametrize(
        "test_property,test_blacklist", [(True, True), (True, False), (False, True), (False, False)]
    )
    def test_caching(self, test_property, test_blacklist):
        vbt.settings.caching.enabled = True

        np.random.seed(seed)

        if test_property:
            call = lambda x: x
        else:
            call = lambda x: x()

        if test_property:

            class G:
                @decorators.cached_property
                def cache_me(self):
                    return np.random.uniform()

            g = G()
            cached_number = g.cache_me
            assert g.cache_me == cached_number

            class G:
                @decorators.cached_property(a=0, b=0)
                def cache_me(self):
                    return np.random.uniform()

            assert G.cache_me.flags == dict(a=0, b=0)

            g = G()
            g2 = G()

            class G3(G):
                @decorators.cached_property(b=0, c=0)
                def cache_me(self):
                    return np.random.uniform()

            g3 = G3()

        else:

            class G:
                @decorators.cached_method
                def cache_me(self):
                    return np.random.uniform()

            g = G()
            cached_number = g.cache_me()
            assert g.cache_me() == cached_number

            class G:
                @decorators.cached_method(a=0, b=0)
                def cache_me(self):
                    return np.random.uniform()

            assert G.cache_me.flags == dict(a=0, b=0)
            g = G()
            assert g.cache_me.flags == dict(a=0, b=0)
            g2 = G()

            class G3(G):
                @decorators.cached_method(b=0, c=0)
                def cache_me(self):
                    return np.random.uniform()

            g3 = G3()

        cached_number = call(g.cache_me)
        cached_number2 = call(g2.cache_me)
        cached_number3 = call(g3.cache_me)
        assert call(g.cache_me) == cached_number
        assert call(g2.cache_me) == cached_number2
        assert call(g3.cache_me) == cached_number3

        # clear_cache method
        cached_number = call(g.cache_me)
        cached_number2 = call(g2.cache_me)
        cached_number3 = call(g3.cache_me)
        G.cache_me.clear_cache(g)
        assert call(g.cache_me) != cached_number
        assert call(g2.cache_me) == cached_number2
        assert call(g3.cache_me) == cached_number3

        # ranks
        G.cache_me.clear_cache(g)
        G.cache_me.clear_cache(g2)
        G3.cache_me.clear_cache(g3)
        vbt.settings.caching["enabled"] = True
        vbt.settings.caching["blacklist"].append(decorators.CacheCondition(instance=g))
        vbt.settings.caching["blacklist"].append(decorators.CacheCondition(cls=G))
        vbt.settings.caching["whitelist"].append(decorators.CacheCondition(cls=G))
        cached_number = call(g.cache_me)
        cached_number2 = call(g2.cache_me)
        cached_number3 = call(g3.cache_me)
        assert call(g.cache_me) != cached_number
        assert call(g2.cache_me) == cached_number2
        assert call(g3.cache_me) == cached_number3
        vbt.settings.caching.reset()

        G.cache_me.clear_cache(g)
        G.cache_me.clear_cache(g2)
        G3.cache_me.clear_cache(g3)
        vbt.settings.caching["enabled"] = True
        vbt.settings.caching["blacklist"].append(decorators.CacheCondition(cls=G))
        vbt.settings.caching["whitelist"].append(decorators.CacheCondition(cls=G))
        cached_number = call(g.cache_me)
        cached_number2 = call(g2.cache_me)
        cached_number3 = call(g3.cache_me)
        assert call(g.cache_me) == cached_number
        assert call(g2.cache_me) == cached_number2
        assert call(g3.cache_me) == cached_number3
        vbt.settings.caching.reset()

        G.cache_me.clear_cache(g)
        G.cache_me.clear_cache(g2)
        G3.cache_me.clear_cache(g3)
        vbt.settings.caching["enabled"] = True
        vbt.settings.caching["blacklist"].append(decorators.CacheCondition(cls=G, rank=0))
        vbt.settings.caching["whitelist"].append(decorators.CacheCondition(cls=G))
        cached_number = call(g.cache_me)
        cached_number2 = call(g2.cache_me)
        cached_number3 = call(g3.cache_me)
        assert call(g.cache_me) != cached_number
        assert call(g2.cache_me) != cached_number2
        assert call(g3.cache_me) == cached_number3
        vbt.settings.caching.reset()

        # test list

        if test_blacklist:
            lst = "blacklist"
        else:
            lst = "whitelist"

        def compare(a, b):
            if test_blacklist:
                return a != b
            return a == b

        def not_compare(a, b):
            if test_blacklist:
                return a == b
            return a != b

        # condition health
        G.cache_me.clear_cache(g)
        vbt.settings.caching[lst].append(decorators.CacheCondition(func=True))
        with pytest.raises(Exception):
            _ = call(g.cache_me)
        vbt.settings.caching.reset()

        G.cache_me.clear_cache(g)
        vbt.settings.caching[lst].append(decorators.CacheCondition(cls=True))
        with pytest.raises(Exception):
            _ = call(g.cache_me)
        vbt.settings.caching.reset()

        G.cache_me.clear_cache(g)
        vbt.settings.caching[lst].append(decorators.CacheCondition(base_cls=True))
        with pytest.raises(Exception):
            _ = call(g.cache_me)
        vbt.settings.caching.reset()

        G.cache_me.clear_cache(g)
        vbt.settings.caching[lst].append(decorators.CacheCondition(flags=True))
        with pytest.raises(Exception):
            _ = call(g.cache_me)
        vbt.settings.caching.reset()

        G.cache_me.clear_cache(g)
        vbt.settings.caching[lst].append(decorators.CacheCondition(rank="test"))
        with pytest.raises(Exception):
            _ = call(g.cache_me)
        vbt.settings.caching.reset()

        # instance + func
        G.cache_me.clear_cache(g)
        G.cache_me.clear_cache(g2)
        G3.cache_me.clear_cache(g3)
        vbt.settings.caching["enabled"] = test_blacklist
        vbt.settings.caching[lst].append(decorators.CacheCondition(instance=g, func=G.cache_me))
        cached_number = call(g.cache_me)
        cached_number2 = call(g2.cache_me)
        cached_number3 = call(g3.cache_me)
        assert compare(call(g.cache_me), cached_number)
        assert not_compare(call(g2.cache_me), cached_number2)
        assert not_compare(call(g3.cache_me), cached_number3)
        vbt.settings.caching.reset()

        if not test_property:
            G.cache_me.clear_cache(g)
            G.cache_me.clear_cache(g2)
            G3.cache_me.clear_cache(g3)
            vbt.settings.caching["enabled"] = test_blacklist
            vbt.settings.caching[lst].append(decorators.CacheCondition(instance=g, func=g.cache_me))
            cached_number = call(g.cache_me)
            cached_number2 = call(g2.cache_me)
            cached_number3 = call(g3.cache_me)
            assert compare(call(g.cache_me), cached_number)
            assert not_compare(call(g2.cache_me), cached_number2)
            assert not_compare(call(g3.cache_me), cached_number3)
            vbt.settings.caching.reset()

        # instance + func_name
        G.cache_me.clear_cache(g)
        G.cache_me.clear_cache(g2)
        G3.cache_me.clear_cache(g3)
        vbt.settings.caching["enabled"] = test_blacklist
        vbt.settings.caching[lst].append(decorators.CacheCondition(instance=g, func="cache_me"))
        cached_number = call(g.cache_me)
        cached_number2 = call(g2.cache_me)
        cached_number3 = call(g3.cache_me)
        assert compare(call(g.cache_me), cached_number)
        assert not_compare(call(g2.cache_me), cached_number2)
        assert not_compare(call(g3.cache_me), cached_number3)
        vbt.settings.caching.reset()

        # instance + flags
        G.cache_me.clear_cache(g)
        G.cache_me.clear_cache(g2)
        G3.cache_me.clear_cache(g3)
        vbt.settings.caching["enabled"] = test_blacklist
        vbt.settings.caching[lst].append(decorators.CacheCondition(instance=g, flags=dict(a=0)))
        cached_number = call(g.cache_me)
        cached_number2 = call(g2.cache_me)
        cached_number3 = call(g3.cache_me)
        assert compare(call(g.cache_me), cached_number)
        assert not_compare(call(g2.cache_me), cached_number2)
        assert not_compare(call(g3.cache_me), cached_number3)
        vbt.settings.caching.reset()

        G.cache_me.clear_cache(g)
        G.cache_me.clear_cache(g2)
        G3.cache_me.clear_cache(g3)
        vbt.settings.caching["enabled"] = test_blacklist
        vbt.settings.caching[lst].append(decorators.CacheCondition(instance=g, flags=dict(c=0)))
        cached_number = call(g.cache_me)
        cached_number2 = call(g2.cache_me)
        cached_number3 = call(g3.cache_me)
        assert not_compare(call(g.cache_me), cached_number)
        assert not_compare(call(g2.cache_me), cached_number2)
        assert not_compare(call(g3.cache_me), cached_number3)
        vbt.settings.caching.reset()

        # instance
        G.cache_me.clear_cache(g)
        G.cache_me.clear_cache(g2)
        G3.cache_me.clear_cache(g3)
        vbt.settings.caching["enabled"] = test_blacklist
        vbt.settings.caching[lst].append(decorators.CacheCondition(instance=g))
        cached_number = call(g.cache_me)
        cached_number2 = call(g2.cache_me)
        cached_number3 = call(g3.cache_me)
        assert compare(call(g.cache_me), cached_number)
        assert not_compare(call(g2.cache_me), cached_number2)
        assert not_compare(call(g3.cache_me), cached_number3)
        vbt.settings.caching.reset()

        # class + func_name
        G.cache_me.clear_cache(g)
        G.cache_me.clear_cache(g2)
        G3.cache_me.clear_cache(g3)
        vbt.settings.caching["enabled"] = test_blacklist
        vbt.settings.caching[lst].append(decorators.CacheCondition(cls=G, func="cache_me"))
        cached_number = call(g.cache_me)
        cached_number2 = call(g2.cache_me)
        cached_number3 = call(g3.cache_me)
        assert compare(call(g.cache_me), cached_number)
        assert compare(call(g2.cache_me), cached_number2)
        assert not_compare(call(g3.cache_me), cached_number3)
        vbt.settings.caching.reset()

        # class + flags
        G.cache_me.clear_cache(g)
        G.cache_me.clear_cache(g2)
        G3.cache_me.clear_cache(g3)
        vbt.settings.caching["enabled"] = test_blacklist
        vbt.settings.caching[lst].append(decorators.CacheCondition(cls=G, flags=dict(a=0)))
        cached_number = call(g.cache_me)
        cached_number2 = call(g2.cache_me)
        cached_number3 = call(g3.cache_me)
        assert compare(call(g.cache_me), cached_number)
        assert compare(call(g2.cache_me), cached_number2)
        assert not_compare(call(g3.cache_me), cached_number3)
        vbt.settings.caching.reset()

        # class
        G.cache_me.clear_cache(g)
        G.cache_me.clear_cache(g2)
        G3.cache_me.clear_cache(g3)
        vbt.settings.caching["enabled"] = test_blacklist
        vbt.settings.caching[lst].append(decorators.CacheCondition(cls=G))
        cached_number = call(g.cache_me)
        cached_number2 = call(g2.cache_me)
        cached_number3 = call(g3.cache_me)
        assert compare(call(g.cache_me), cached_number)
        assert compare(call(g2.cache_me), cached_number2)
        assert not_compare(call(g3.cache_me), cached_number3)
        vbt.settings.caching.reset()

        G.cache_me.clear_cache(g)
        G.cache_me.clear_cache(g2)
        G3.cache_me.clear_cache(g3)
        vbt.settings.caching["enabled"] = test_blacklist
        vbt.settings.caching[lst].append(decorators.CacheCondition(cls="G"))
        cached_number = call(g.cache_me)
        cached_number2 = call(g2.cache_me)
        cached_number3 = call(g3.cache_me)
        assert compare(call(g.cache_me), cached_number)
        assert compare(call(g2.cache_me), cached_number2)
        assert not_compare(call(g3.cache_me), cached_number3)
        vbt.settings.caching.reset()

        # base class + func_name
        G.cache_me.clear_cache(g)
        G.cache_me.clear_cache(g2)
        G3.cache_me.clear_cache(g3)
        vbt.settings.caching["enabled"] = test_blacklist
        vbt.settings.caching[lst].append(decorators.CacheCondition(base_cls=G, func="cache_me"))
        cached_number = call(g.cache_me)
        cached_number2 = call(g2.cache_me)
        cached_number3 = call(g3.cache_me)
        assert compare(call(g.cache_me), cached_number)
        assert compare(call(g2.cache_me), cached_number2)
        assert compare(call(g3.cache_me), cached_number3)
        vbt.settings.caching.reset()

        # base class + flags
        G.cache_me.clear_cache(g)
        G.cache_me.clear_cache(g2)
        G3.cache_me.clear_cache(g3)
        vbt.settings.caching["enabled"] = test_blacklist
        vbt.settings.caching[lst].append(decorators.CacheCondition(base_cls=G, flags=dict(a=0)))
        cached_number = call(g.cache_me)
        cached_number2 = call(g2.cache_me)
        cached_number3 = call(g3.cache_me)
        assert compare(call(g.cache_me), cached_number)
        assert compare(call(g2.cache_me), cached_number2)
        assert not_compare(call(g3.cache_me), cached_number3)
        vbt.settings.caching.reset()

        G.cache_me.clear_cache(g)
        G.cache_me.clear_cache(g2)
        G3.cache_me.clear_cache(g3)
        vbt.settings.caching["enabled"] = test_blacklist
        vbt.settings.caching[lst].append(decorators.CacheCondition(base_cls=G, flags=dict(c=0)))
        cached_number = call(g.cache_me)
        cached_number2 = call(g2.cache_me)
        cached_number3 = call(g3.cache_me)
        assert not_compare(call(g.cache_me), cached_number)
        assert not_compare(call(g2.cache_me), cached_number2)
        assert compare(call(g3.cache_me), cached_number3)
        vbt.settings.caching.reset()

        # base class
        G.cache_me.clear_cache(g)
        G.cache_me.clear_cache(g2)
        G3.cache_me.clear_cache(g3)
        vbt.settings.caching["enabled"] = test_blacklist
        vbt.settings.caching[lst].append(decorators.CacheCondition(base_cls=G))
        cached_number = call(g.cache_me)
        cached_number2 = call(g2.cache_me)
        cached_number3 = call(g3.cache_me)
        assert compare(call(g.cache_me), cached_number)
        assert compare(call(g2.cache_me), cached_number2)
        assert compare(call(g3.cache_me), cached_number3)
        vbt.settings.caching.reset()

        G.cache_me.clear_cache(g)
        G.cache_me.clear_cache(g2)
        G3.cache_me.clear_cache(g3)
        vbt.settings.caching["enabled"] = test_blacklist
        vbt.settings.caching[lst].append(decorators.CacheCondition(base_cls="G"))
        cached_number = call(g.cache_me)
        cached_number2 = call(g2.cache_me)
        cached_number3 = call(g3.cache_me)
        assert compare(call(g.cache_me), cached_number)
        assert compare(call(g2.cache_me), cached_number2)
        assert compare(call(g3.cache_me), cached_number3)
        vbt.settings.caching.reset()

        G.cache_me.clear_cache(g)
        G.cache_me.clear_cache(g2)
        G3.cache_me.clear_cache(g3)
        vbt.settings.caching["enabled"] = test_blacklist
        vbt.settings.caching[lst].append(decorators.CacheCondition(base_cls=G3))
        cached_number = call(g.cache_me)
        cached_number2 = call(g2.cache_me)
        cached_number3 = call(g3.cache_me)
        assert not_compare(call(g.cache_me), cached_number)
        assert not_compare(call(g2.cache_me), cached_number2)
        assert compare(call(g3.cache_me), cached_number3)
        vbt.settings.caching.reset()

        # func_name and flags
        G.cache_me.clear_cache(g)
        G.cache_me.clear_cache(g2)
        G3.cache_me.clear_cache(g3)
        vbt.settings.caching["enabled"] = test_blacklist
        vbt.settings.caching[lst].append(decorators.CacheCondition(func="cache_me", flags=dict(a=0)))
        cached_number = call(g.cache_me)
        cached_number2 = call(g2.cache_me)
        cached_number3 = call(g3.cache_me)
        assert compare(call(g.cache_me), cached_number)
        assert compare(call(g2.cache_me), cached_number2)
        assert not_compare(call(g3.cache_me), cached_number3)
        vbt.settings.caching.reset()

        G.cache_me.clear_cache(g)
        G.cache_me.clear_cache(g2)
        G3.cache_me.clear_cache(g3)
        vbt.settings.caching["enabled"] = test_blacklist
        vbt.settings.caching[lst].append(decorators.CacheCondition(func="cache_me", flags=dict(c=0)))
        cached_number = call(g.cache_me)
        cached_number2 = call(g2.cache_me)
        cached_number3 = call(g3.cache_me)
        assert not_compare(call(g.cache_me), cached_number)
        assert not_compare(call(g2.cache_me), cached_number2)
        assert compare(call(g3.cache_me), cached_number3)
        vbt.settings.caching.reset()

        # func_name
        G.cache_me.clear_cache(g)
        G.cache_me.clear_cache(g2)
        G3.cache_me.clear_cache(g3)
        vbt.settings.caching["enabled"] = test_blacklist
        vbt.settings.caching[lst].append(decorators.CacheCondition(func="cache_me"))
        cached_number = call(g.cache_me)
        cached_number2 = call(g2.cache_me)
        cached_number3 = call(g3.cache_me)
        assert compare(call(g.cache_me), cached_number)
        assert compare(call(g2.cache_me), cached_number2)
        assert compare(call(g3.cache_me), cached_number3)
        vbt.settings.caching.reset()

        # flags
        G.cache_me.clear_cache(g)
        G.cache_me.clear_cache(g2)
        G3.cache_me.clear_cache(g3)
        vbt.settings.caching["enabled"] = test_blacklist
        vbt.settings.caching[lst].append(decorators.CacheCondition(flags=dict(a=0)))
        cached_number = call(g.cache_me)
        cached_number2 = call(g2.cache_me)
        cached_number3 = call(g3.cache_me)
        assert compare(call(g.cache_me), cached_number)
        assert compare(call(g2.cache_me), cached_number2)
        assert not_compare(call(g3.cache_me), cached_number3)
        vbt.settings.caching.reset()

        G.cache_me.clear_cache(g)
        G.cache_me.clear_cache(g2)
        G3.cache_me.clear_cache(g3)
        vbt.settings.caching["enabled"] = test_blacklist
        vbt.settings.caching[lst].append(decorators.CacheCondition(flags=dict(c=0)))
        cached_number = call(g.cache_me)
        cached_number2 = call(g2.cache_me)
        cached_number3 = call(g3.cache_me)
        assert not_compare(call(g.cache_me), cached_number)
        assert not_compare(call(g2.cache_me), cached_number2)
        assert compare(call(g3.cache_me), cached_number3)
        vbt.settings.caching.reset()

        G.cache_me.clear_cache(g)
        G.cache_me.clear_cache(g2)
        G3.cache_me.clear_cache(g3)
        vbt.settings.caching["enabled"] = test_blacklist
        vbt.settings.caching[lst].append(decorators.CacheCondition(flags=dict(d=0)))
        cached_number = call(g.cache_me)
        cached_number2 = call(g2.cache_me)
        cached_number3 = call(g3.cache_me)
        assert not_compare(call(g.cache_me), cached_number)
        assert not_compare(call(g2.cache_me), cached_number2)
        assert not_compare(call(g3.cache_me), cached_number3)
        vbt.settings.caching.reset()

        # disabled globally
        G.cache_me.clear_cache(g)
        G.cache_me.clear_cache(g2)
        G3.cache_me.clear_cache(g3)
        vbt.settings.caching["enabled"] = not test_blacklist
        cached_number = call(g.cache_me)
        cached_number2 = call(g2.cache_me)
        cached_number3 = call(g3.cache_me)
        assert compare(call(g.cache_me), cached_number)
        assert compare(call(g2.cache_me), cached_number2)
        assert compare(call(g3.cache_me), cached_number3)
        vbt.settings.caching.reset()

    def test_cached_method_pickle(self):
        prev_enabled = vbt.settings.caching["enabled"]
        vbt.settings.caching["enabled"] = True
        try:
            obj = _CachedMethodPickleTarget(10)
            assert obj.compute(5) == 15
            assert obj.compute(5) == 15
            assert obj.calls == 1

            for serializer in (pickle, dill):
                restored = serializer.loads(serializer.dumps(obj))
                restored_again = serializer.loads(serializer.dumps(restored))
                assert restored_again.compute(5) == 15
                assert restored_again.compute(5) == 15
                assert restored_again.calls == 2

            copied = deepcopy(obj)
            assert copied.compute(5) == 15
            assert copied.compute(5) == 15
            assert copied.calls == 2
        finally:
            vbt.settings.caching["enabled"] = prev_enabled


# ############# attr_.py ############# #


class TestAttr:
    def test_resolve_attr_arguments(self):
        class Resolver(attr_.AttrResolver):
            calls = 0

            def get_value(self, value=None):
                self.calls += 1
                return value

        resolver = Resolver()
        cache = {}
        # Explicit calls before and after the default must neither populate nor read its cache entry.
        passed = {}
        assert resolver.resolve_attr(
            "value", args=(1,), cond_kwargs=dict(value=0), cache_dct=cache, passed_kwargs_out=passed
        ) == 1
        assert passed == {"value": 1}
        assert resolver.resolve_attr("value", cache_dct=cache) is None
        assert resolver.resolve_attr("value", kwargs=dict(value=[2]), cache_dct=cache) == [2]
        assert resolver.resolve_attr("value", cache_dct=cache) is None
        assert resolver.calls == 3
        with pytest.raises(TypeError, match="multiple values"):
            resolver.resolve_attr("value", args=(1,), kwargs=dict(value=2), cache_dct=cache)

    def test_resolve_attr_redirected_property(self):
        class Resolver(attr_.AttrResolver):
            left = 1

            @property
            def right(self):
                return 2

            def pre_resolve_attr(self, attr, final_kwargs):
                return final_kwargs["side"]

            def post_resolve_attr(self, attr, out, final_kwargs):
                return attr, out

        resolver = Resolver()
        cache = {}
        for side, value in [("left", 1), ("right", 2), ("left", 1)]:
            assert resolver.resolve_attr("value", cond_kwargs=dict(side=side), cache_dct=cache) == ("value", value)

    def test_deep_getattr(self):
        class A:
            def a(self, x, y=None):
                return x + y

        class B:
            def a(self):
                return A()

            def b(self, x):
                return x

            @property
            def b_prop(self):
                return 1

        class C:
            @property
            def b(self):
                return B()

            @property
            def c(self):
                return 0

        with pytest.raises(Exception):
            _ = attr_.deep_getattr(A(), "a")
        with pytest.raises(Exception):
            _ = attr_.deep_getattr(A(), ("a",))
        with pytest.raises(Exception):
            _ = attr_.deep_getattr(A(), ("a", 1))
        with pytest.raises(Exception):
            _ = attr_.deep_getattr(A(), ("a", (1,)))
        assert attr_.deep_getattr(A(), ("a", (1,), {"y": 1})) == 2
        assert attr_.deep_getattr(C(), "c") == 0
        assert attr_.deep_getattr(C(), ["c"]) == 0
        assert attr_.deep_getattr(C(), ["b", ("b", (1,))]) == 1
        assert attr_.deep_getattr(C(), ["b", ("a",), ("a", (1,), {"y": 1})]) == 2
        assert attr_.deep_getattr(C(), "b.b_prop") == 1
        assert callable(attr_.deep_getattr(C(), "b.a.a", call_last_attr=False))


# ############# checks.py ############# #


class TestChecks:
    def test_is_np_array(self):
        assert not checks.is_np_array(0)
        assert checks.is_np_array(np.array([0]))
        assert not checks.is_np_array(pd.Series([1, 2, 3]))
        assert not checks.is_np_array(pd.DataFrame([1, 2, 3]))

    def test_is_pandas(self):
        assert not checks.is_pandas(0)
        assert not checks.is_pandas(np.array([0]))
        assert checks.is_pandas(pd.Series([1, 2, 3]))
        assert checks.is_pandas(pd.DataFrame([1, 2, 3]))

    def test_is_series(self):
        assert not checks.is_series(0)
        assert not checks.is_series(np.array([0]))
        assert checks.is_series(pd.Series([1, 2, 3]))
        assert not checks.is_series(pd.DataFrame([1, 2, 3]))

    def test_is_frame(self):
        assert not checks.is_frame(0)
        assert not checks.is_frame(np.array([0]))
        assert not checks.is_frame(pd.Series([1, 2, 3]))
        assert checks.is_frame(pd.DataFrame([1, 2, 3]))

    def test_is_array(self):
        assert not checks.is_any_array(0)
        assert checks.is_any_array(np.array([0]))
        assert checks.is_any_array(pd.Series([1, 2, 3]))
        assert checks.is_any_array(pd.DataFrame([1, 2, 3]))

    def test_is_sequence(self):
        assert checks.is_sequence([1, 2, 3])
        assert checks.is_sequence("123")
        assert not checks.is_sequence(0)
        assert not checks.is_sequence(dict(a=2).items())

    def test_is_iterable(self):
        assert checks.is_iterable([1, 2, 3])
        assert checks.is_iterable("123")
        assert not checks.is_iterable(0)
        assert checks.is_iterable(dict(a=2).items())

    def test_is_numba_func(self):
        def test_func(x):
            return x

        @njit
        def test_func_nb(x):
            return x

        assert not checks.is_numba_func(test_func)
        assert checks.is_numba_func(test_func_nb)

    def test_is_hashable(self):
        assert checks.is_hashable(2)
        assert not checks.is_hashable(np.asarray(2))

    def test_is_index_equal(self):
        assert checks.is_index_equal(pd.Index([0]), pd.Index([0]))
        assert not checks.is_index_equal(pd.Index([0]), pd.Index([1]))
        assert not checks.is_index_equal(pd.Index([0], name="name"), pd.Index([0]))
        assert checks.is_index_equal(pd.Index([0], name="name"), pd.Index([0]), strict=False)
        assert not checks.is_index_equal(pd.MultiIndex.from_arrays([[0], [1]]), pd.Index([0]))
        assert checks.is_index_equal(pd.MultiIndex.from_arrays([[0], [1]]), pd.MultiIndex.from_arrays([[0], [1]]))
        assert checks.is_index_equal(
            pd.MultiIndex.from_arrays([[0], [1]], names=["name1", "name2"]),
            pd.MultiIndex.from_arrays([[0], [1]], names=["name1", "name2"]),
        )
        assert not checks.is_index_equal(
            pd.MultiIndex.from_arrays([[0], [1]], names=["name1", "name2"]),
            pd.MultiIndex.from_arrays([[0], [1]], names=["name3", "name4"]),
        )

    def test_is_default_index(self):
        assert checks.is_default_index(pd.DataFrame([[1, 2, 3]]).columns)
        assert checks.is_default_index(pd.Series([1, 2, 3]).to_frame().columns)
        assert checks.is_default_index(pd.Index([0, 1, 2]))
        assert not checks.is_default_index(pd.Index([0, 1, 2], name="name"))

    def test_is_equal(self):
        assert checks.is_equal(np.arange(3), np.arange(3), np.array_equal)
        assert not checks.is_equal(np.arange(3), None, np.array_equal)
        assert not checks.is_equal(None, np.arange(3), np.array_equal)
        assert checks.is_equal(None, None, np.array_equal)

    def test_is_namedtuple(self):
        assert checks.is_namedtuple(namedtuple("Hello", ["world"])(*range(1)))
        assert not checks.is_namedtuple((0,))

    def test_func_accepts_arg(self):
        def test(a, *args, b=2, **kwargs):
            pass

        assert checks.func_accepts_arg(test, "a")
        assert not checks.func_accepts_arg(test, "args")
        assert checks.func_accepts_arg(test, "*args")
        assert checks.func_accepts_arg(test, "b")
        assert not checks.func_accepts_arg(test, "kwargs")
        assert checks.func_accepts_arg(test, "**kwargs")
        assert not checks.func_accepts_arg(test, "c")

    def test_is_deep_equal(self):
        sr = pd.Series([1, 2, 3], index=pd.Index(["a", "b", "c"], name="index"), name="name")
        sr2 = pd.Series([1.0, 2.0, 3.0], index=sr.index, name=sr.name)
        sr3 = pd.Series([np.nan, 2.0, 3.0], index=sr.index, name=sr.name)
        sr4 = pd.Series([np.nan, 2.0, 3.0 + 1e-15], index=sr.index, name=sr.name)
        assert checks.is_deep_equal(sr, sr.copy())
        assert checks.is_deep_equal(sr2, sr2.copy())
        assert checks.is_deep_equal(sr3, sr3.copy())
        assert checks.is_deep_equal(sr4, sr4.copy())
        assert not checks.is_deep_equal(sr, sr2)
        assert checks.is_deep_equal(sr3, sr4)
        assert not checks.is_deep_equal(sr3, sr4, rtol=0, atol=1e-16)
        assert not checks.is_deep_equal(sr3, sr4, check_exact=True)
        assert not checks.is_deep_equal(sr, sr.rename("name2"))
        assert checks.is_deep_equal(sr.index, sr.copy().index)
        assert not checks.is_deep_equal(sr.index, sr.copy().index[:-1])
        assert not checks.is_deep_equal(sr.index, sr.copy().rename("indx2"))
        assert checks.is_deep_equal(sr.to_frame(), sr.to_frame().copy())
        assert not checks.is_deep_equal(sr, sr.to_frame().copy())
        assert not checks.is_deep_equal(sr.to_frame(), sr.copy())

        arr = np.array([1, 2, 3])
        arr2 = np.array([1.0, 2.0, 3.0])
        arr3 = np.array([np.nan, 2.0, 3.0])
        arr4 = np.array([np.nan, 2.0, 3 + 1e-15])
        assert checks.is_deep_equal(arr, arr.copy())
        assert checks.is_deep_equal(arr2, arr2.copy())
        assert checks.is_deep_equal(arr3, arr3.copy())
        assert checks.is_deep_equal(arr4, arr4.copy())
        assert not checks.is_deep_equal(arr, arr2)
        assert checks.is_deep_equal(arr3, arr4)
        assert not checks.is_deep_equal(arr3, arr4, rtol=0, atol=1e-16)
        assert not checks.is_deep_equal(arr3, arr4, check_exact=True)

        records_arr = np.asarray(
            [
                (1, 1.0),
                (2, 2.0),
                (3, 3.0),
            ],
            dtype=np.dtype([("a", np.int32), ("b", np.float64)]),
        )
        records_arr2 = np.asarray(
            [
                (1.0, 1.0),
                (2.0, 2.0),
                (3.0, 3.0),
            ],
            dtype=np.dtype([("a", np.float64), ("b", np.float64)]),
        )
        records_arr3 = np.asarray(
            [
                (np.nan, 1.0),
                (2.0, 2.0),
                (3.0, 3.0),
            ],
            dtype=np.dtype([("a", np.float64), ("b", np.float64)]),
        )
        records_arr4 = np.asarray(
            [
                (np.nan, 1.0),
                (2.0, 2.0),
                (3.0 + 1e-15, 3.0),
            ],
            dtype=np.dtype([("a", np.float64), ("b", np.float64)]),
        )
        assert checks.is_deep_equal(records_arr, records_arr.copy())
        assert checks.is_deep_equal(records_arr2, records_arr2.copy())
        assert checks.is_deep_equal(records_arr3, records_arr3.copy())
        assert checks.is_deep_equal(records_arr4, records_arr4.copy())
        assert not checks.is_deep_equal(records_arr, records_arr2)
        assert checks.is_deep_equal(records_arr3, records_arr4)
        assert not checks.is_deep_equal(records_arr3, records_arr4, rtol=0, atol=1e-16)
        assert not checks.is_deep_equal(records_arr3, records_arr4, check_exact=True)

        assert checks.is_deep_equal([sr, arr, records_arr], [sr, arr, records_arr])
        assert not checks.is_deep_equal([sr, arr, records_arr], [sr, arr, records_arr2])
        assert not checks.is_deep_equal([sr, arr, records_arr], [sr, records_arr, arr])
        assert checks.is_deep_equal(
            {"sr": sr, "arr": arr, "records_arr": records_arr}, {"sr": sr, "arr": arr, "records_arr": records_arr}
        )
        assert not checks.is_deep_equal(
            {"sr": sr, "arr": arr, "records_arr": records_arr}, {"sr": sr, "arr": arr, "records_arr2": records_arr}
        )
        assert not checks.is_deep_equal(
            {"sr": sr, "arr": arr, "records_arr": records_arr}, {"sr": sr, "arr": arr, "records_arr": records_arr2}
        )
        assert checks.is_deep_equal([], [])
        assert not checks.is_deep_equal([1, 2], [1, 2, 3])
        assert not checks.is_deep_equal([1, 2, 3], [1, 2])
        assert not checks.is_deep_equal([], [1])
        assert not checks.is_deep_equal([1], [])
        assert checks.is_deep_equal((), ())
        assert not checks.is_deep_equal((1, 2), (1, 2, 3))
        assert not checks.is_deep_equal((1, 2, 3), (1, 2))
        assert not checks.is_deep_equal((), (1,))
        assert checks.is_deep_equal({}, {})
        assert not checks.is_deep_equal({"a": 1}, {"a": 1, "b": 2})
        assert not checks.is_deep_equal({"a": 1, "b": 2}, {"a": 1})
        assert not checks.is_deep_equal({}, {"a": 1})
        assert not checks.is_deep_equal({"a": 1}, {})
        dd1 = defaultdict(int, {"a": 0})
        dd2 = defaultdict(int, {"b": 0})
        assert not checks.is_deep_equal(dd1, dd2)
        assert "a" not in dd2
        assert not (config.Config({"a": 1}) == config.Config({"a": 1, "b": 2}))
        assert not (config.Config({"a": 1, "b": 2}) == config.Config({"a": 1}))
        assert config.Configured(a=1, b=[1, 2]) == config.Configured(a=1, b=[1, 2])
        assert not (config.Configured(a=1) == config.Configured(a=1, b=2))
        assert not (config.Configured(a=1, b=2) == config.Configured(a=1))
        assert not (config.Configured(a=1, b=[1, 2]) == config.Configured(a=1, b=[1, 2, 3]))
        assert checks.is_deep_equal([arr3], [arr4])
        assert not checks.is_deep_equal([arr3], [arr4], check_exact=True)
        assert checks.is_deep_equal((arr3,), (arr4,))
        assert not checks.is_deep_equal((arr3,), (arr4,), check_exact=True)
        assert checks.is_deep_equal({"arr": arr3}, {"arr": arr4})
        assert not checks.is_deep_equal({"arr": arr3}, {"arr": arr4}, check_exact=True)
        assert checks.is_deep_equal({"nested": [sr3, (records_arr3,)]}, {"nested": [sr4, (records_arr4,)]})
        assert not checks.is_deep_equal(
            {"nested": [sr3, (records_arr3,)]}, {"nested": [sr4, (records_arr4,)]}, check_exact=True
        )

        assert checks.is_deep_equal(0, 0)
        assert not checks.is_deep_equal(0, False)
        assert not checks.is_deep_equal(0, 1)
        # Function comparison - same instance
        f = lambda x: x
        assert checks.is_deep_equal(f, f)
        # Function comparison - separately defined but semantically identical
        f1 = lambda x: x
        f2 = lambda x: x
        assert checks.is_deep_equal(f1, f2)
        # Function comparison - different behavior
        assert not checks.is_deep_equal(lambda x: x, lambda x: 2 * x)
        # Function in nested structure - shared reference
        shared_func = lambda x: x
        assert checks.is_deep_equal({"f": shared_func}, {"f": shared_func})
        # Function with closure - same captured value
        y = 10
        f3 = lambda x: x + y
        f4 = lambda x: x + y
        assert checks.is_deep_equal(f3, f4)
        # Function with different default values
        f5 = lambda x, d=1: x + d
        f6 = lambda x, d=2: x + d
        assert not checks.is_deep_equal(f5, f6)

    def test_is_instance_of(self):
        class _A:
            pass

        class A:
            pass

        class B:
            pass

        class C(B):
            pass

        class D(A, C):
            pass

        d = D()

        assert not checks.is_instance_of(d, _A)
        assert checks.is_instance_of(d, A)
        assert checks.is_instance_of(d, B)
        assert checks.is_instance_of(d, C)
        assert checks.is_instance_of(d, D)
        assert checks.is_instance_of(d, object)

        assert not checks.is_instance_of(d, "_A")
        assert checks.is_instance_of(d, "A")
        assert checks.is_instance_of(d, "B")
        assert checks.is_instance_of(d, "C")
        assert checks.is_instance_of(d, "D")
        assert checks.is_instance_of(d, "object")

    def test_is_subclass_of(self):
        class _A:
            pass

        class A:
            pass

        class B:
            pass

        class C(B):
            pass

        class D(A, C):
            pass

        assert not checks.is_subclass_of(D, _A)
        assert checks.is_subclass_of(D, A)
        assert checks.is_subclass_of(D, B)
        assert checks.is_subclass_of(D, C)
        assert checks.is_subclass_of(D, D)
        assert checks.is_subclass_of(D, object)

        assert not checks.is_subclass_of(D, "_A")
        assert checks.is_subclass_of(D, "A")
        assert checks.is_subclass_of(D, "B")
        assert checks.is_subclass_of(D, "C")
        assert checks.is_subclass_of(D, "D")
        assert checks.is_subclass_of(D, "object")

    def test_assert_in(self):
        checks.assert_in(0, (0, 1))
        with pytest.raises(Exception):
            checks.assert_in(2, (0, 1))

    def test_assert_numba_func(self):
        def test_func(x):
            return x

        @njit
        def test_func_nb(x):
            return x

        checks.assert_numba_func(test_func_nb)
        with pytest.raises(Exception):
            checks.assert_numba_func(test_func)

    def test_assert_engine_func(self):
        def test_func(x):
            return x

        @njit
        def test_func_nb(x):
            return x

        assert checks.is_engine_dispatch_func(dispatch.nansum)
        assert checks.is_engine_dispatch_func(dispatch.min_reduce, func_suffix="_reduce")
        assert not checks.is_engine_dispatch_func(dispatch.nansum, func_suffix="_reduce")

        checks.assert_engine_func(test_func_nb, engine="numba")
        checks.assert_engine_func(test_func_nb, engine="auto")
        checks.assert_engine_func(dispatch.nansum, engine="numba")
        checks.assert_engine_func(dispatch.nansum, engine="rust")
        checks.assert_engine_func(dispatch.nansum, engine="auto")
        checks.assert_engine_func(dispatch.min_reduce, engine="rust", func_suffix="_reduce")

        try:
            from vectorbt_rust.generic import nansum_rs
        except ImportError:
            nansum_rs = None
        if nansum_rs is not None:
            checks.assert_rust_func(nansum_rs)
            checks.assert_engine_func(nansum_rs, engine="rust")

        with pytest.raises(Exception, match="Numba compiled"):
            checks.assert_numba_func(dispatch.nansum)
        with pytest.raises(Exception, match="Rust backed"):
            checks.assert_rust_func(dispatch.nansum)
        with pytest.raises(Exception, match="compatible"):
            checks.assert_engine_func(dispatch.nansum, engine="rust", func_suffix="_reduce")
        with pytest.raises(Exception, match="compatible"):
            checks.assert_engine_func(test_func, engine="auto")
        with pytest.raises(ValueError, match="Invalid engine"):
            checks.assert_engine_func(test_func_nb, engine="bad")

    def test_assert_not_none(self):
        checks.assert_not_none(0)
        with pytest.raises(Exception):
            checks.assert_not_none(None)

    def test_assert_type(self):
        checks.assert_instance_of(0, int)
        checks.assert_instance_of(np.zeros(1), (np.ndarray, pd.Series))
        checks.assert_instance_of(pd.Series([1, 2, 3]), (np.ndarray, pd.Series))
        with pytest.raises(Exception):
            checks.assert_instance_of(pd.DataFrame([1, 2, 3]), (np.ndarray, pd.Series))

    def test_assert_subclass_of(self):
        class A:
            pass

        class B(A):
            pass

        class C(B):
            pass

        checks.assert_subclass_of(B, A)
        checks.assert_subclass_of(C, B)
        checks.assert_subclass_of(C, A)
        with pytest.raises(Exception):
            checks.assert_subclass_of(A, B)

    def test_assert_type_equal(self):
        checks.assert_type_equal(0, 1)
        checks.assert_type_equal(np.zeros(1), np.empty(1))
        with pytest.raises(Exception):
            checks.assert_instance_of(0, np.zeros(1))

    def test_assert_dtype(self):
        checks.assert_dtype(np.zeros(1), np.float64)
        checks.assert_dtype(pd.Series([1, 2, 3]), np.int64)
        checks.assert_dtype(pd.DataFrame({"a": [1, 2], "b": [3, 4]}), np.int64)
        with pytest.raises(Exception):
            checks.assert_dtype(pd.DataFrame({"a": [1, 2], "b": [3.0, 4.0]}), np.int64)

    def test_assert_subdtype(self):
        checks.assert_subdtype([0], np.number)
        checks.assert_subdtype(np.array([1, 2, 3]), np.number)
        checks.assert_subdtype(pd.DataFrame({"a": [1, 2], "b": [3.0, 4.0]}), np.number)
        with pytest.raises(Exception):
            checks.assert_subdtype(np.array([1, 2, 3]), np.floating)
        with pytest.raises(Exception):
            checks.assert_subdtype(pd.DataFrame({"a": [1, 2], "b": [3.0, 4.0]}), np.floating)

    def test_assert_dtype_equal(self):
        checks.assert_dtype_equal([1], [1, 1, 1])
        checks.assert_dtype_equal(pd.Series([1, 2, 3]), pd.DataFrame([[1, 2, 3]]))
        checks.assert_dtype_equal(pd.DataFrame([[1, 2, 3.0]]), pd.DataFrame([[1, 2, 3.0]]))
        with pytest.raises(Exception):
            checks.assert_dtype_equal(pd.DataFrame([[1, 2, 3]]), pd.DataFrame([[1, 2, 3.0]]))

    def test_assert_ndim(self):
        checks.assert_ndim(0, 0)
        checks.assert_ndim(np.zeros(1), 1)
        checks.assert_ndim(pd.Series([1, 2, 3]), (1, 2))
        checks.assert_ndim(pd.DataFrame([1, 2, 3]), (1, 2))
        with pytest.raises(Exception):
            checks.assert_ndim(np.zeros((3, 3, 3)), (1, 2))

    def test_assert_len_equal(self):
        checks.assert_len_equal([[1]], [[2]])
        checks.assert_len_equal([[1]], [[2, 3]])
        with pytest.raises(Exception):
            checks.assert_len_equal([[1]], [[2], [3]])

    def test_assert_shape_equal(self):
        checks.assert_shape_equal(0, 1)
        checks.assert_shape_equal([1, 2, 3], np.asarray([1, 2, 3]))
        checks.assert_shape_equal([1, 2, 3], pd.Series([1, 2, 3]))
        checks.assert_shape_equal(np.zeros((3, 3)), pd.Series([1, 2, 3]), axis=0)
        checks.assert_shape_equal(np.zeros((2, 3)), pd.Series([1, 2, 3]), axis=(1, 0))
        with pytest.raises(Exception):
            checks.assert_shape_equal(np.zeros((2, 3)), pd.Series([1, 2, 3]), axis=(0, 1))

    def test_assert_index_equal(self):
        checks.assert_index_equal(pd.Index([1, 2, 3]), pd.Index([1, 2, 3]))
        with pytest.raises(Exception):
            checks.assert_index_equal(pd.Index([1, 2, 3]), pd.Index([2, 3, 4]))

    def test_assert_meta_equal(self):
        index = ["x", "y", "z"]
        columns = ["a", "b", "c"]
        checks.assert_meta_equal(np.array([1, 2, 3]), np.array([1, 2, 3]))
        checks.assert_meta_equal(pd.Series([1, 2, 3], index=index), pd.Series([1, 2, 3], index=index))
        checks.assert_meta_equal(pd.DataFrame([[1, 2, 3]], columns=columns), pd.DataFrame([[1, 2, 3]], columns=columns))
        with pytest.raises(Exception):
            checks.assert_meta_equal(pd.Series([1, 2]), pd.DataFrame([1, 2]))

        with pytest.raises(Exception):
            checks.assert_meta_equal(pd.DataFrame([1, 2]), pd.DataFrame([1, 2, 3]))

        with pytest.raises(Exception):
            checks.assert_meta_equal(pd.DataFrame([1, 2, 3]), pd.DataFrame([1, 2, 3], index=index))

        with pytest.raises(Exception):
            checks.assert_meta_equal(pd.DataFrame([[1, 2, 3]]), pd.DataFrame([[1, 2, 3]], columns=columns))

    def test_assert_array_equal(self):
        index = ["x", "y", "z"]
        columns = ["a", "b", "c"]
        checks.assert_array_equal(np.array([1, 2, 3]), np.array([1, 2, 3]))
        checks.assert_array_equal(pd.Series([1, 2, 3], index=index), pd.Series([1, 2, 3], index=index))
        checks.assert_array_equal(
            pd.DataFrame([[1, 2, 3]], columns=columns), pd.DataFrame([[1, 2, 3]], columns=columns)
        )
        with pytest.raises(Exception):
            checks.assert_array_equal(np.array([1, 2]), np.array([1, 2, 3]))

    def test_assert_level_not_exists(self):
        i = pd.Index(["x", "y", "z"], name="i")
        multi_i = pd.MultiIndex.from_arrays([["x", "y", "z"], ["x2", "y2", "z2"]], names=["i", "i2"])
        checks.assert_level_not_exists(i, "i2")
        checks.assert_level_not_exists(multi_i, "i3")
        with pytest.raises(Exception):
            checks.assert_level_not_exists(i, "i")
            checks.assert_level_not_exists(multi_i, "i")

    def test_assert_equal(self):
        checks.assert_equal(0, 0)
        checks.assert_equal(False, False)
        with pytest.raises(Exception):
            checks.assert_equal(0, 1)

    def test_assert_dict_valid(self):
        checks.assert_dict_valid(dict(a=2, b=3), [["a", "b", "c"]])
        with pytest.raises(Exception):
            checks.assert_dict_valid(dict(a=2, b=3, d=4), [["a", "b", "c"]])
        checks.assert_dict_valid(dict(a=2, b=3, c=dict(d=4, e=5)), [["a", "b", "c"], ["d", "e"]])
        with pytest.raises(Exception):
            checks.assert_dict_valid(dict(a=2, b=3, c=dict(d=4, f=5)), [["a", "b", "c"], ["d", "e"]])


# ############# math_.py ############# #


class TestMath:
    def test_is_close(self):
        a = 0.3
        b = 0.1 + 0.2

        # test scalar
        assert math_.is_close_nb(a, a)
        assert math_.is_close_nb(a, b)
        assert math_.is_close_nb(-a, -b)
        assert not math_.is_close_nb(-a, b)
        assert not math_.is_close_nb(a, -b)
        assert math_.is_close_nb(1e10 + a, 1e10 + b)

        # test np.nan
        assert not math_.is_close_nb(np.nan, b)
        assert not math_.is_close_nb(a, np.nan)

        # test np.inf
        assert not math_.is_close_nb(np.inf, b)
        assert not math_.is_close_nb(a, np.inf)
        assert not math_.is_close_nb(-np.inf, b)
        assert not math_.is_close_nb(a, -np.inf)
        assert not math_.is_close_nb(-np.inf, -np.inf)
        assert not math_.is_close_nb(np.inf, np.inf)
        assert not math_.is_close_nb(-np.inf, np.inf)

    def test_is_close_or_less(self):
        a = 0.3
        b = 0.1 + 0.2

        # test scalar
        assert math_.is_close_or_less_nb(a, a)
        assert math_.is_close_or_less_nb(a, b)
        assert math_.is_close_or_less_nb(-a, -b)
        assert math_.is_close_or_less_nb(-a, b)
        assert not math_.is_close_or_less_nb(a, -b)
        assert math_.is_close_or_less_nb(1e10 + a, 1e10 + b)

        # test np.nan
        assert not math_.is_close_or_less_nb(np.nan, b)
        assert not math_.is_close_or_less_nb(a, np.nan)

        # test np.inf
        assert not math_.is_close_or_less_nb(np.inf, b)
        assert math_.is_close_or_less_nb(a, np.inf)
        assert math_.is_close_or_less_nb(-np.inf, b)
        assert not math_.is_close_or_less_nb(a, -np.inf)
        assert not math_.is_close_or_less_nb(-np.inf, -np.inf)
        assert not math_.is_close_or_less_nb(np.inf, np.inf)
        assert math_.is_close_or_less_nb(-np.inf, np.inf)

    def test_is_less(self):
        a = 0.3
        b = 0.1 + 0.2

        # test scalar
        assert not math_.is_less_nb(a, a)
        assert not math_.is_less_nb(a, b)
        assert not math_.is_less_nb(-a, -b)
        assert math_.is_less_nb(-a, b)
        assert not math_.is_less_nb(a, -b)
        assert not math_.is_less_nb(1e10 + a, 1e10 + b)

        # test np.nan
        assert not math_.is_less_nb(np.nan, b)
        assert not math_.is_less_nb(a, np.nan)

        # test np.inf
        assert not math_.is_less_nb(np.inf, b)
        assert math_.is_less_nb(a, np.inf)
        assert math_.is_less_nb(-np.inf, b)
        assert not math_.is_less_nb(a, -np.inf)
        assert not math_.is_less_nb(-np.inf, -np.inf)
        assert not math_.is_less_nb(np.inf, np.inf)
        assert math_.is_less_nb(-np.inf, np.inf)

    def test_is_addition_zero(self):
        a = 0.3
        b = 0.1 + 0.2

        assert not math_.is_addition_zero_nb(a, b)
        assert math_.is_addition_zero_nb(-a, b)
        assert math_.is_addition_zero_nb(a, -b)
        assert not math_.is_addition_zero_nb(-a, -b)

    def test_add_nb(self):
        a = 0.3
        b = 0.1 + 0.2

        assert math_.add_nb(a, b) == a + b
        assert math_.add_nb(-a, b) == 0
        assert math_.add_nb(a, -b) == 0
        assert math_.add_nb(-a, -b) == -(a + b)


# ############# array_.py ############# #


class TestArray:
    def test_is_sorted(self):
        assert array_.is_sorted(np.array([0, 1, 2, 3, 4]))
        assert array_.is_sorted(np.array([0, 1]))
        assert array_.is_sorted(np.array([0]))
        assert not array_.is_sorted(np.array([1, 0]))
        assert not array_.is_sorted(np.array([0, 1, 2, 4, 3]))
        assert not array_.is_sorted(np.array([0.0, np.nan, 1.0]))
        # nb
        assert array_.is_sorted_nb(np.array([0, 1, 2, 3, 4]))
        assert array_.is_sorted_nb(np.array([0, 1]))
        assert array_.is_sorted_nb(np.array([0]))
        assert not array_.is_sorted_nb(np.array([1, 0]))
        assert not array_.is_sorted_nb(np.array([0, 1, 2, 4, 3]))
        assert not array_.is_sorted_nb(np.array([0.0, np.nan, 1.0]))

    def test_insert_argsort_nb(self):
        a = np.random.uniform(size=1000)
        A = a.copy()
        I = np.arange(len(A))
        array_.insert_argsort_nb(A, I)
        np.testing.assert_array_equal(np.sort(a), A)
        np.testing.assert_array_equal(a[I], A)

    def test_get_ranges_arr(self):
        np.testing.assert_array_equal(array_.get_ranges_arr(0, 3), np.array([0, 1, 2]))
        np.testing.assert_array_equal(array_.get_ranges_arr(0, [1, 2, 3]), np.array([0, 0, 1, 0, 1, 2]))
        np.testing.assert_array_equal(array_.get_ranges_arr([0, 1, 2], 3), np.array([0, 1, 2, 1, 2, 2]))
        np.testing.assert_array_equal(array_.get_ranges_arr([0, 3], [3, 6]), np.array([0, 1, 2, 3, 4, 5]))
        # Empty ranges at start, middle, end, or broadcasted
        np.testing.assert_array_equal(array_.get_ranges_arr([0, 10, 5], [2, 10, 7]), np.array([0, 1, 5, 6]))
        np.testing.assert_array_equal(array_.get_ranges_arr([10, 5], [10, 7]), np.array([5, 6]))
        np.testing.assert_array_equal(array_.get_ranges_arr([0, 5], [2, 5]), np.array([0, 1]))
        np.testing.assert_array_equal(
            array_.get_ranges_arr([10, 0, 10, 20, 5, 8], [10, 2, 10, 20, 7, 8]),
            np.array([0, 1, 5, 6]),
        )
        np.testing.assert_array_equal(array_.get_ranges_arr(0, [0, 1, 2]), np.array([0, 0, 1]))
        np.testing.assert_array_equal(array_.get_ranges_arr([0, 1, 2], 2), np.array([0, 1, 1]))
        np.testing.assert_array_equal(array_.get_ranges_arr([-5, 0, -2], [-3, 0, 0]), np.array([-5, -4, -2, -1]))
        # Non-positive (reversed) ranges
        np.testing.assert_array_equal(array_.get_ranges_arr([5, 0, 7], [3, 2, 4]), np.array([0, 1]))
        # All-empty or zero-length inputs
        for starts, ends in [
            (5, 5),
            (5, 2),
            ([5, 5], [5, 5]),
            ([5, 4], [2, 1]),
            ([], []),
            ([], 3),
            (0, []),
        ]:
            res = array_.get_ranges_arr(starts, ends)
            np.testing.assert_array_equal(res, np.empty(0, dtype=int))
            assert res.dtype == np.dtype(int)

    def test_uniform_summing_to_one_nb(self):
        @njit
        def set_seed():
            np.random.seed(seed)

        set_seed()
        np.testing.assert_array_almost_equal(
            array_.uniform_summing_to_one_nb(10),
            np.array(
                [
                    5.808361e-02,
                    9.791091e-02,
                    2.412011e-05,
                    2.185215e-01,
                    2.241184e-01,
                    2.456528e-03,
                    1.308789e-01,
                    1.341822e-01,
                    8.453816e-02,
                    4.928569e-02,
                ]
            ),
        )
        assert np.sum(array_.uniform_summing_to_one_nb(10)) == 1
        res_empty = array_.uniform_summing_to_one_nb(0)
        assert res_empty.dtype == np.float64
        np.testing.assert_array_equal(res_empty, np.empty(0, dtype=np.float64))
        res_one = array_.uniform_summing_to_one_nb(1)
        assert res_one.dtype == np.float64
        np.testing.assert_array_equal(res_one, np.array([1.0], dtype=np.float64))
        with pytest.raises(ValueError, match="n must be non-negative"):
            array_.uniform_summing_to_one_nb(-1)
        with pytest.raises(ValueError, match="n must be non-negative"):
            array_.uniform_summing_to_one_nb(-5)

    def test_renormalize(self):
        assert array_.renormalize(0, (0, 10), (0, 1)) == 0
        assert array_.renormalize(10, (0, 10), (0, 1)) == 1
        np.testing.assert_array_equal(
            array_.renormalize(np.array([0, 2, 4, 6, 8, 10]), (0, 10), (0, 1)), np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        )
        np.testing.assert_array_equal(
            array_.renormalize_nb(np.array([0, 2, 4, 6, 8, 10]), (0, 10), (0, 1)),
            np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0]),
        )

    def test_min_rel_rescale(self):
        np.testing.assert_array_equal(
            array_.min_rel_rescale(np.array([2, 4, 6]), (10, 20)), np.array([10.0, 15.0, 20.0])
        )
        np.testing.assert_array_equal(
            array_.min_rel_rescale(np.array([5, 6, 7]), (10, 20)), np.array([10.0, 12.0, 14.0])
        )
        np.testing.assert_array_equal(
            array_.min_rel_rescale(np.array([5, 5, 5]), (10, 20)), np.array([10.0, 10.0, 10.0])
        )

    def test_max_rel_rescale(self):
        np.testing.assert_array_equal(
            array_.max_rel_rescale(np.array([2, 4, 6]), (10, 20)), np.array([10.0, 15.0, 20.0])
        )
        np.testing.assert_array_equal(
            array_.max_rel_rescale(np.array([5, 6, 7]), (10, 20)),
            np.array([14.285714285714286, 17.142857142857142, 20.0]),
        )
        np.testing.assert_array_equal(
            array_.max_rel_rescale(np.array([5, 5, 5]), (10, 20)), np.array([20.0, 20.0, 20.0])
        )

    def test_rescale_float_to_int_nb(self):
        @njit
        def set_seed():
            np.random.seed(seed)

        set_seed()
        np.testing.assert_array_equal(
            array_.rescale_float_to_int_nb(np.array([0.3, 0.3, 0.3, 0.1]), (10, 20), 70), np.array([17, 14, 22, 17])
        )
        assert np.sum(array_.rescale_float_to_int_nb(np.array([0.3, 0.3, 0.3, 0.1]), (10, 20), 70)) == 70


# ############# random_.py ############# #


class TestRandom:
    def test_set_seed(self):
        random_.set_seed(seed)

        def test_seed():
            return np.random.uniform(0, 1)

        assert test_seed() == 0.3745401188473625

        if "NUMBA_DISABLE_JIT" not in os.environ or os.environ["NUMBA_DISABLE_JIT"] != "1":

            @njit
            def test_seed_nb():
                return np.random.uniform(0, 1)

            assert test_seed_nb() == 0.3745401188473625


# ############# mapping.py ############# #

Enum = namedtuple("Enum", ["Attr1", "Attr2"])(*range(2))


class TestMapping:
    def test_to_mapping(self):
        assert mapping.to_mapping(Enum) == {0: "Attr1", 1: "Attr2", -1: None}
        assert mapping.to_mapping(Enum, reverse=True) == {"Attr1": 0, "Attr2": 1, None: -1}
        assert mapping.to_mapping({0: "Attr1", 1: "Attr2", -1: None}) == {0: "Attr1", 1: "Attr2", -1: None}
        assert mapping.to_mapping(["Attr1", "Attr2"]) == {0: "Attr1", 1: "Attr2"}
        assert mapping.to_mapping(pd.Index(["Attr1", "Attr2"])) == {0: "Attr1", 1: "Attr2"}
        assert mapping.to_mapping(pd.Series(["Attr1", "Attr2"])) == {0: "Attr1", 1: "Attr2"}

    def test_apply_mapping_ignore_missing_keeps_original(self):
        m = {"Attr1": 0}
        assert mapping.apply_mapping("Attr_3", mapping_like=m, ignore_missing=True) == "Attr_3"
        assert mapping.apply_mapping(["attr_1", "Attr_3"], mapping_like=m, ignore_missing=True) == [0, "Attr_3"]
        assert list(mapping.apply_mapping(np.array(["attr_1", "Attr_3"]), mapping_like=m, ignore_missing=True)) == [
            0,
            "Attr_3",
        ]
        assert list(mapping.apply_mapping(pd.Series(["attr_1", "Attr_3"]), mapping_like=m, ignore_missing=True)) == [
            0,
            "Attr_3",
        ]
        assert list(mapping.apply_mapping(pd.Index(["attr_1", "Attr_3"]), mapping_like=m, ignore_missing=True)) == [
            0,
            "Attr_3",
        ]

    def test_apply_mapping(self):
        assert mapping.apply_mapping("Attr1", mapping_like=Enum, reverse=True) == 0
        with pytest.raises(Exception):
            _ = mapping.apply_mapping("Attr3", mapping_like=Enum, reverse=True)
        assert mapping.apply_mapping("attr1", mapping_like=Enum, reverse=True, ignore_case=True) == 0
        with pytest.raises(Exception):
            _ = mapping.apply_mapping("attr1", mapping_like=Enum, reverse=True, ignore_case=False)
        assert mapping.apply_mapping("Attr_1", mapping_like=Enum, reverse=True, ignore_underscores=True) == 0
        with pytest.raises(Exception):
            _ = mapping.apply_mapping("Attr_1", mapping_like=Enum, reverse=True, ignore_underscores=False)
        assert (
            mapping.apply_mapping("attr_1", mapping_like=Enum, reverse=True, ignore_case=True, ignore_underscores=True)
            == 0
        )
        with pytest.raises(Exception):
            _ = mapping.apply_mapping(
                "attr_1", mapping_like=Enum, reverse=True, ignore_case=True, ignore_underscores=False
            )
        assert mapping.apply_mapping(np.array([1]), mapping_like={1: "hello"})[0] == "hello"
        assert mapping.apply_mapping(np.array([1]), mapping_like={1.0: "hello"})[0] == "hello"
        assert mapping.apply_mapping(np.array([1.0]), mapping_like={1: "hello"})[0] == "hello"
        assert mapping.apply_mapping(np.array([True]), mapping_like={1: "hello"})[0] == "hello"
        assert mapping.apply_mapping(np.array([True]), mapping_like={True: "hello"})[0] == "hello"
        with pytest.raises(Exception):
            _ = mapping.apply_mapping(np.array([True]), mapping_like={"world": "hello"})
        with pytest.raises(Exception):
            _ = mapping.apply_mapping(np.array([1]), mapping_like={"world": "hello"})
        assert mapping.apply_mapping(np.array(["world"]), mapping_like={"world": "hello"})[0] == "hello"


# ############# enum_.py ############# #


class TestEnum:
    def test_map_enum_fields(self):
        assert enum_.map_enum_fields(0, Enum) == 0
        assert enum_.map_enum_fields(10, Enum) == 10
        with pytest.raises(Exception):
            _ = enum_.map_enum_fields(10.0, Enum)
        assert enum_.map_enum_fields("Attr1", Enum) == 0
        assert enum_.map_enum_fields("attr1", Enum) == 0
        with pytest.raises(Exception):
            _ = enum_.map_enum_fields("hello", Enum)
        assert enum_.map_enum_fields("attr1", Enum) == 0
        assert enum_.map_enum_fields(("attr1", "attr2"), Enum) == (0, 1)
        assert enum_.map_enum_fields([["attr1", "attr2"]], Enum) == [[0, 1]]
        np.testing.assert_array_equal(enum_.map_enum_fields(np.array([]), Enum), np.array([]))
        with pytest.raises(Exception):
            _ = enum_.map_enum_fields(np.array([[0.0, 1.0]]), Enum)
        with pytest.raises(Exception):
            _ = enum_.map_enum_fields(np.array([[False, True]]), Enum)
        np.testing.assert_array_equal(enum_.map_enum_fields(np.array([[0, 1]]), Enum), np.array([[0, 1]]))
        np.testing.assert_array_equal(enum_.map_enum_fields(np.array([["attr1", "attr2"]]), Enum), np.array([[0, 1]]))
        with pytest.raises(Exception):
            _ = enum_.map_enum_fields(np.array([["attr1", 1]]), Enum)
        pd.testing.assert_series_equal(enum_.map_enum_fields(pd.Series([]), Enum), pd.Series([]))
        with pytest.raises(Exception):
            _ = enum_.map_enum_fields(pd.Series([0.0, 1.0]), Enum)
        with pytest.raises(Exception):
            _ = enum_.map_enum_fields(pd.Series([False, True]), Enum)
        pd.testing.assert_series_equal(enum_.map_enum_fields(pd.Series([0, 1]), Enum), pd.Series([0, 1]))
        pd.testing.assert_series_equal(enum_.map_enum_fields(pd.Series(["attr1", "attr2"]), Enum), pd.Series([0, 1]))
        with pytest.raises(Exception):
            _ = enum_.map_enum_fields(pd.Series(["attr1", 0]), Enum)
        pd.testing.assert_frame_equal(enum_.map_enum_fields(pd.DataFrame([]), Enum), pd.DataFrame([]))
        with pytest.raises(Exception):
            _ = enum_.map_enum_fields(pd.DataFrame([[0.0, 1.0]]), Enum)
        pd.testing.assert_frame_equal(enum_.map_enum_fields(pd.DataFrame([[0, 1]]), Enum), pd.DataFrame([[0, 1]]))
        pd.testing.assert_frame_equal(
            enum_.map_enum_fields(pd.DataFrame([["attr1", "attr2"]]), Enum), pd.DataFrame([[0, 1]])
        )
        pd.testing.assert_frame_equal(enum_.map_enum_fields(pd.DataFrame([[0, "attr2"]]), Enum), pd.DataFrame([[0, 1]]))

    def test_map_enum_values(self):
        assert enum_.map_enum_values(0, Enum) == "Attr1"
        assert enum_.map_enum_values(-1, Enum) is None
        with pytest.raises(Exception):
            _ = enum_.map_enum_values(-2, Enum)
        assert enum_.map_enum_values((0, 1, "Attr3"), Enum) == ("Attr1", "Attr2", "Attr3")
        assert enum_.map_enum_values([[0, 1, "Attr3"]], Enum) == [["Attr1", "Attr2", "Attr3"]]
        assert enum_.map_enum_values("hello", Enum) == "hello"
        np.testing.assert_array_equal(enum_.map_enum_values(np.array([]), Enum), np.array([]))
        np.testing.assert_array_equal(
            enum_.map_enum_values(np.array([[0.0, 1.0]]), Enum), np.array([["Attr1", "Attr2"]])
        )
        np.testing.assert_array_equal(
            enum_.map_enum_values(np.array([["Attr1", "Attr2"]]), Enum), np.array([["Attr1", "Attr2"]])
        )
        np.testing.assert_array_equal(enum_.map_enum_values(np.array([[0, "Attr2"]]), Enum), np.array([["0", "Attr2"]]))
        pd.testing.assert_series_equal(enum_.map_enum_values(pd.Series([]), Enum), pd.Series([]))
        pd.testing.assert_series_equal(
            enum_.map_enum_values(pd.Series([0.0, 1.0]), Enum), pd.Series(["Attr1", "Attr2"])
        )
        pd.testing.assert_series_equal(enum_.map_enum_values(pd.Series([0, 1]), Enum), pd.Series(["Attr1", "Attr2"]))
        pd.testing.assert_series_equal(
            enum_.map_enum_values(pd.Series(["Attr1", "Attr2"]), Enum), pd.Series(["Attr1", "Attr2"])
        )
        with pytest.raises(Exception):
            _ = enum_.map_enum_values(pd.Series([0, "Attr2"]), Enum)
        pd.testing.assert_frame_equal(enum_.map_enum_values(pd.DataFrame([]), Enum), pd.DataFrame([]))
        pd.testing.assert_frame_equal(
            enum_.map_enum_values(pd.DataFrame([[0.0, 1.0]]), Enum), pd.DataFrame([["Attr1", "Attr2"]])
        )
        pd.testing.assert_frame_equal(
            enum_.map_enum_values(pd.DataFrame([[0, 1]]), Enum), pd.DataFrame([["Attr1", "Attr2"]])
        )
        pd.testing.assert_frame_equal(
            enum_.map_enum_values(pd.DataFrame([["Attr1", "Attr2"]]), Enum), pd.DataFrame([["Attr1", "Attr2"]])
        )
        pd.testing.assert_frame_equal(
            enum_.map_enum_values(pd.DataFrame([[0, "Attr2"]]), Enum), pd.DataFrame([["Attr1", "Attr2"]])
        )


# ############# params.py ############# #


class TestParams:
    def test_create_param_combs(self):
        assert params.create_param_combs((combinations, [0, 1, 2, 3], 2)) == [[0, 0, 0, 1, 1, 2], [1, 2, 3, 2, 3, 3]]
        assert params.create_param_combs((product, (combinations, [0, 1, 2, 3], 2), [4, 5])) == [
            [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2],
            [1, 1, 2, 2, 3, 3, 2, 2, 3, 3, 3, 3],
            [4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5],
        ]
        assert params.create_param_combs((product, (combinations, [0, 1, 2], 2), (combinations, [3, 4, 5], 2))) == [
            [0, 0, 0, 0, 0, 0, 1, 1, 1],
            [1, 1, 1, 2, 2, 2, 2, 2, 2],
            [3, 3, 4, 3, 3, 4, 3, 3, 4],
            [4, 5, 5, 4, 5, 5, 4, 5, 5],
        ]

    @pytest.mark.parametrize(
        "rows,expected",
        [
            pytest.param([((0, 1), 2), ((3, 4), 5)], [[0, 3], [1, 4], [2, 5]], id="nested-list"),
            pytest.param((((0, (1, 2)), 3), ((4, (5, 6)), 7)), [[0, 4], [1, 5], [2, 6], [3, 7]], id="nested-tuple"),
            pytest.param([(0, 1, 2), (3, 4)], [[0, 3], [1, 4]], id="ragged-last"),
            pytest.param([(0, 1), (2, 3, 4), (5,)], [[0, 2, 5]], id="ragged-first"),
            pytest.param([((0, 1, 2), 3), ((4, 5), 6)], [[0, 4], [1, 5], [3, 6]], id="ragged-nested"),
            pytest.param([], [], id="empty-list"),
            pytest.param((), [], id="empty-tuple"),
            pytest.param([(), ()], [], id="empty-rows"),
            pytest.param([(0, 1), ()], [], id="empty-row"),
            pytest.param([[0, 1], [2, 3]], [[0, 2], [1, 3]], id="list-rows"),
            pytest.param([(0, 1), [2, 3]], [[0, 2], [1, 3]], id="mixed-rows"),
        ],
    )
    def test_flatten_param_tuples(self, rows, expected):
        assert params.flatten_param_tuples(rows) == expected

    @pytest.mark.parametrize(
        "make_rows,expected",
        [
            pytest.param(lambda: iter([(0, 1), (2, 3)]), [[0, 2], [1, 3]], id="iterator"),
            pytest.param(lambda: iter([((0, 1), 2), ((3, 4), 5)]), [[0, 3], [1, 4], [2, 5]], id="nested-iterator"),
            pytest.param(lambda: ((i, i + 1) for i in range(2)), [[0, 1], [1, 2]], id="generator"),
            pytest.param(lambda: [iter((0, 1, 2)), iter((3, 4))], [[0, 3], [1, 4]], id="iterator-rows"),
            pytest.param(lambda: iter([]), [], id="empty-iterator"),
        ],
    )
    def test_flatten_param_iterators(self, make_rows, expected):
        assert params.flatten_param_tuples(make_rows()) == expected


# ############# datetime_.py ############# #


class TestDatetime:
    def test_to_timedelta(self):
        assert datetime_.freq_to_timedelta("d") == pd.to_timedelta("1d")
        assert datetime_.freq_to_timedelta("2D") == pd.Timedelta("2D")
        assert datetime_.freq_to_timedelta(pd.offsets.Day(2)) == pd.Timedelta("2D")
        assert datetime_.freq_to_timedelta(pd.offsets.Hour(3)) == pd.Timedelta("3h")
        for bad_freq in [
            "",
            "bad",
            "B",
            "W-SUN",
            "ME",
            pd.offsets.BusinessDay(),
            pd.offsets.Week(),
            pd.offsets.MonthEnd(),
        ]:
            with pytest.raises(ValueError):
                datetime_.freq_to_timedelta(bad_freq)

    def test_get_utc_tz(self):
        assert datetime_.get_utc_tz().utcoffset(_datetime.now()) == _timedelta(0)

    def test_get_local_tz(self):
        assert datetime_.get_local_tz().utcoffset(_datetime.now()) == _datetime.now().astimezone(None).utcoffset()

    def test_convert_tzaware_time(self):
        assert datetime_.convert_tzaware_time(
            _time(12, 0, 0, tzinfo=datetime_.get_utc_tz()), _timezone(_timedelta(hours=2))
        ) == _time(14, 0, 0, tzinfo=_timezone(_timedelta(hours=2)))

    def test_tzaware_to_naive_time(self):
        assert datetime_.tzaware_to_naive_time(
            _time(12, 0, 0, tzinfo=datetime_.get_utc_tz()), _timezone(_timedelta(hours=2))
        ) == _time(14, 0, 0)

    def test_naive_to_tzaware_time(self):
        assert datetime_.naive_to_tzaware_time(
            _time(12, 0, 0), _timezone(_timedelta(hours=2))
        ) == datetime_.convert_tzaware_time(
            _time(12, 0, 0, tzinfo=datetime_.get_local_tz()), _timezone(_timedelta(hours=2))
        )

        ny_tz = pytz.timezone("America/New_York")
        res_ny = datetime_.naive_to_tzaware_time(_time(12, 0, 0), ny_tz)
        expected_ny = datetime_.convert_tzaware_time(_time(12, 0, 0, tzinfo=datetime_.get_local_tz()), ny_tz)
        assert res_ny == expected_ny
        assert res_ny.tzinfo == expected_ny.tzinfo
        assert res_ny.tzinfo != ny_tz
        today = _datetime.today()
        assert _datetime.combine(today, res_ny).utcoffset() == _datetime.combine(today, expected_ny).utcoffset()
        assert _datetime.combine(today, res_ny).tzname() in ("EST", "EDT")

        res_none = datetime_.naive_to_tzaware_time(_time(12, 0, 0), None)
        expected_none = datetime_.convert_tzaware_time(_time(12, 0, 0, tzinfo=datetime_.get_local_tz()), None)
        assert res_none.tzinfo is not None
        assert res_none == expected_none
        assert res_none.tzinfo == datetime_.get_local_tz()

    def test_convert_naive_time(self):
        assert datetime_.convert_naive_time(
            _time(12, 0, 0), _timezone(_timedelta(hours=2))
        ) == datetime_.tzaware_to_naive_time(
            _time(12, 0, 0, tzinfo=datetime_.get_local_tz()), _timezone(_timedelta(hours=2))
        )

    def test_is_tz_aware(self):
        assert not datetime_.is_tz_aware(pd.Timestamp("2020-01-01"))
        assert datetime_.is_tz_aware(pd.Timestamp("2020-01-01", tz=datetime_.get_utc_tz()))

    def test_to_timezone(self):
        assert datetime_.to_timezone("UTC") == _timezone.utc
        assert isinstance(datetime_.to_timezone("Europe/Berlin"), _timezone)
        assert datetime_.to_timezone("Europe/Berlin", to_py_timezone=False) == pytz.timezone("Europe/Berlin")
        assert datetime_.to_timezone("+0500") == _timezone(_timedelta(hours=5))
        assert datetime_.to_timezone(_timezone(_timedelta(hours=1))) == _timezone(_timedelta(hours=1))
        assert isinstance(datetime_.to_timezone(pytz.timezone("Europe/Berlin")), _timezone)
        assert datetime_.to_timezone(1) == _timezone(_timedelta(hours=1))
        assert datetime_.to_timezone(0.5) == _timezone(_timedelta(hours=0.5))
        # Bare offsets such as "+05" are valid in dateparser 1.5 and later.
        with pytest.raises(Exception):
            datetime_.to_timezone("not-a-timezone")

    def test_to_tzaware_datetime(self):
        assert datetime_.to_tzaware_datetime(0.5) == _datetime(
            1970, 1, 1, 0, 0, 0, 500000, tzinfo=datetime_.get_utc_tz()
        )
        assert datetime_.to_tzaware_datetime(0) == _datetime(1970, 1, 1, 0, 0, 0, 0, tzinfo=datetime_.get_utc_tz())
        assert datetime_.to_tzaware_datetime(-86400) == _datetime(
            1969, 12, 31, 0, 0, 0, 0, tzinfo=datetime_.get_utc_tz()
        )
        assert datetime_.to_tzaware_datetime(-0.5) == _datetime(
            1969, 12, 31, 23, 59, 59, 500000, tzinfo=datetime_.get_utc_tz()
        )
        assert datetime_.to_tzaware_datetime(-1500000000) == _datetime(
            1922, 6, 20, 21, 20, 0, 0, tzinfo=datetime_.get_utc_tz()
        )
        assert datetime_.to_tzaware_datetime(-1500000000123) == _datetime(
            1922, 6, 20, 21, 19, 59, 877000, tzinfo=datetime_.get_utc_tz()
        )
        assert datetime_.to_tzaware_datetime(pd.Timestamp("1922-06-20 21:20").value) == _datetime(
            1922, 6, 20, 21, 20, 0, 0, tzinfo=datetime_.get_utc_tz()
        )
        assert datetime_.to_tzaware_datetime(pd.Timestamp("2020-01-01").value) == _datetime(2020, 1, 1).replace(
            tzinfo=datetime_.get_utc_tz()
        )
        assert datetime_.to_tzaware_datetime("2020-01-01") == _datetime(2020, 1, 1).replace(
            tzinfo=datetime_.get_local_tz()
        )
        assert datetime_.to_tzaware_datetime(pd.Timestamp("2020-01-01")) == _datetime(2020, 1, 1).replace(
            tzinfo=datetime_.get_local_tz()
        )
        assert datetime_.to_tzaware_datetime(pd.Timestamp("2020-01-01", tz=datetime_.get_utc_tz())) == _datetime(
            2020, 1, 1
        ).replace(tzinfo=datetime_.get_utc_tz())
        assert datetime_.to_tzaware_datetime(_datetime(2020, 1, 1)) == _datetime(2020, 1, 1).replace(
            tzinfo=datetime_.get_local_tz()
        )
        assert datetime_.to_tzaware_datetime(_datetime(2020, 1, 1, tzinfo=datetime_.get_utc_tz())) == _datetime(
            2020, 1, 1
        ).replace(tzinfo=datetime_.get_utc_tz())
        assert datetime_.to_tzaware_datetime(
            _datetime(2020, 1, 1, 12, 0, 0, tzinfo=datetime_.get_utc_tz()), tz=datetime_.get_local_tz()
        ) == _datetime(2020, 1, 1, 12, 0, 0, tzinfo=datetime_.get_utc_tz()).astimezone(datetime_.get_local_tz())
        with pytest.raises(Exception):
            _ = datetime_.to_tzaware_datetime("2020-01-001")

    @pytest.mark.parametrize(
        "value, expected",
        [
            (np.datetime64("2020", "Y"), _datetime(2020, 1, 1)),
            (np.datetime64("2020-02", "M"), _datetime(2020, 2, 1)),
            (np.datetime64("2020-01-02", "W"), _datetime(2020, 1, 2)),
            (np.datetime64("2020-01-02", "D"), _datetime(2020, 1, 2)),
            (np.datetime64("2020-01-02T13", "h"), _datetime(2020, 1, 2, 13)),
            (np.datetime64("2020-01-02T13:14", "m"), _datetime(2020, 1, 2, 13, 14)),
            (np.datetime64("2020-01-02T13:14:15", "s"), _datetime(2020, 1, 2, 13, 14, 15)),
            (np.datetime64("2020-01-02T13:14:15.123", "ms"), _datetime(2020, 1, 2, 13, 14, 15, 123000)),
            (np.datetime64("2020-01-02T13:14:15.123456", "us"), _datetime(2020, 1, 2, 13, 14, 15, 123456)),
            (np.datetime64("2020-01-02T13:14:15.123456789", "ns"), _datetime(2020, 1, 2, 13, 14, 15, 123456)),
            (np.datetime64("1969-12-31T23:59:59.999999999", "ns"), _datetime(1969, 12, 31, 23, 59, 59, 999999)),
            (np.datetime64("1970-01-01T00:00:00.123456789012", "ps"), _datetime(1970, 1, 1, 0, 0, 0, 123456)),
            (np.datetime64("1970-01-01T00:00:00.123456789012345", "fs"), _datetime(1970, 1, 1, 0, 0, 0, 123456)),
            (np.datetime64("1970-01-01T00:00:00.123456789012345678", "as"), _datetime(1970, 1, 1, 0, 0, 0, 123456)),
            (np.datetime64(2**63 - 1, "2ns"), _datetime(2554, 7, 21, 23, 34, 33, 709551)),
            (np.datetime64(-(2**63) + 1, "ns"), _datetime(1677, 9, 21, 0, 12, 43, 145224)),
            (np.datetime64(-(2**63) + 1, "ps"), _datetime(1969, 9, 16, 5, 57, 7, 963145)),
            (np.datetime64(-(2**63) + 1, "fs"), _datetime(1969, 12, 31, 21, 26, 16, 627963)),
            (np.datetime64(-(2**63) + 1, "as"), _datetime(1969, 12, 31, 23, 59, 50, 776627)),
            (np.datetime64(-(2**63) + 1, "2ns"), _datetime(1385, 6, 12, 0, 25, 26, 290448)),
        ],
    )
    @pytest.mark.parametrize("tz", [None, "UTC"])
    def test_to_tzaware_datetime_numpy(self, value, expected, tz):
        source_tz = _timezone(_timedelta(hours=2))
        expected = expected.replace(tzinfo=source_tz)
        if tz is not None:
            expected = expected.astimezone(_timezone.utc)
        assert datetime_.to_tzaware_datetime(value, naive_tz=source_tz, tz=tz) == expected

    @pytest.mark.parametrize(
        "value, expected",
        [
            (np.datetime64("0001-01-01", "us"), _datetime.min),
            (np.datetime64("9999-12-31T23:59:59.999999", "us"), _datetime.max),
            (np.datetime64(-6213559680000000, "10000ns"), _datetime.min),
            (np.datetime64(25340230079999999, "10000ns"), _datetime(9999, 12, 31, 23, 59, 59, 999990)),
        ],
    )
    def test_to_tzaware_datetime_numpy_boundaries(self, value, expected):
        assert datetime_.to_tzaware_datetime(value, naive_tz="UTC") == expected.replace(tzinfo=_timezone.utc)

    @pytest.mark.parametrize(
        "value",
        [
            np.datetime64("NaT"),
            np.datetime64("NaT", "us"),
            np.datetime64("NaT", "ns"),
            np.datetime64("0000-12-31", "D"),
            np.datetime64("10000-01-01", "D"),
            np.datetime64("12000-01-01", "us"),
            np.datetime64("586554-01-18", "D"),
            np.datetime64("-582556-12-14", "D"),
            np.datetime64("586554", "Y"),
            np.datetime64("-582556", "Y"),
            np.datetime64("586554-01", "M"),
            np.datetime64("-582556-12", "M"),
            np.datetime64(2**63 - 1, "2Y"),
            np.datetime64(-(2**63) + 1, "2Y"),
            np.datetime64(2**63 - 1, "10000ns"),
            np.datetime64(-(2**63) + 1, "10000ns"),
        ],
    )
    def test_to_tzaware_datetime_numpy_invalid(self, value):
        with pytest.raises(ValueError, match="Couldn't parse the datetime"):
            datetime_.to_tzaware_datetime(value, naive_tz="UTC")

    @pytest.mark.parametrize(
        "value, utc_offset",
        [
            ("2024-01-15 12:00", -5),
            ("2024-07-15 12:00", -4),
        ],
    )
    def test_to_tzaware_datetime_dst(self, value, utc_offset):
        # One of the two dates is always in the other half of the year than today
        tz_name = "America/New_York"
        expected = _datetime.fromisoformat(value).replace(tzinfo=_timezone(_timedelta(hours=utc_offset)))
        aware = pd.Timestamp(value, tz=tz_name)
        results = [
            datetime_.to_tzaware_datetime(aware),
            datetime_.to_tzaware_datetime(pytz.timezone(tz_name).localize(_datetime.fromisoformat(value))),
            datetime_.to_tzaware_datetime(value, naive_tz=tz_name),
            datetime_.to_tzaware_datetime(pd.Timestamp(value), naive_tz=pytz.timezone(tz_name)),
            datetime_.to_tzaware_datetime(aware.tz_convert("UTC"), tz=tz_name),
        ]
        for result in results:
            assert result == expected
            assert result.utcoffset() == expected.utcoffset()
            assert isinstance(result.tzinfo, _timezone)

        vbt.settings.datetime["to_py_timezone"] = False
        try:
            result = datetime_.to_tzaware_datetime(value, naive_tz=tz_name)
        finally:
            vbt.settings.datetime["to_py_timezone"] = True
        assert result == expected
        assert result.utcoffset() == expected.utcoffset()

    def test_datetime_to_ms(self):
        assert (
            datetime_.datetime_to_ms(_datetime(2020, 1, 1))
            == 1577836800000 - _datetime(2020, 1, 1).astimezone(None).utcoffset().total_seconds() * 1000
        )
        assert datetime_.datetime_to_ms(_datetime(2020, 1, 1, tzinfo=datetime_.get_utc_tz())) == 1577836800000


# ############# schedule_.py ############# #


class TestScheduleManager:
    def test_every(self):
        manager = schedule_.ScheduleManager()
        job = manager.every()
        assert job.interval == 1
        assert job.unit == "seconds"
        assert job.at_time is None
        assert job.start_day is None

        job = manager.every(10, "minutes")
        assert job.interval == 10
        assert job.unit == "minutes"
        assert job.at_time is None
        assert job.start_day is None

        job = manager.every("hour")
        assert job.interval == 1
        assert job.unit == "hours"
        assert job.at_time is None
        assert job.start_day is None

        job = manager.every("10:30")
        assert job.interval == 1
        assert job.unit == "days"
        assert job.at_time == _time(10, 30)
        assert job.start_day is None

        job = manager.every("day", "10:30")
        assert job.interval == 1
        assert job.unit == "days"
        assert job.at_time == _time(10, 30)
        assert job.start_day is None

        job = manager.every("day", _time(9, 30, tzinfo=datetime_.get_utc_tz()))
        assert job.interval == 1
        assert job.unit == "days"
        assert job.at_time == datetime_.tzaware_to_naive_time(
            _time(9, 30, tzinfo=datetime_.get_utc_tz()), datetime_.get_local_tz()
        )
        assert job.start_day is None

        job = manager.every("monday")
        assert job.interval == 1
        assert job.unit == "weeks"
        assert job.at_time is None
        assert job.start_day == "monday"

        job = manager.every("wednesday", "13:15")
        assert job.interval == 1
        assert job.unit == "weeks"
        assert job.at_time == _time(13, 15)
        assert job.start_day == "wednesday"

        job = manager.every("minute", ":17")
        assert job.interval == 1
        assert job.unit == "minutes"
        assert job.at_time == _time(0, 0, 17)
        assert job.start_day is None

    def test_every_timedelta(self):
        manager = schedule_.ScheduleManager()

        job = manager.every(_timedelta(seconds=5)).do(lambda: None)
        assert job.interval == 5
        assert isinstance(job.interval, int)
        assert job.unit == "seconds"
        assert job.next_run is not None

        job = manager.every(_timedelta(milliseconds=500)).do(lambda: None)
        assert job.interval == pytest.approx(0.5)
        assert job.unit == "seconds"
        assert job.next_run is not None

        job = manager.every(_timedelta(minutes=2)).do(lambda: None)
        assert job.interval == 120
        assert isinstance(job.interval, int)
        assert job.unit == "seconds"
        assert job.next_run is not None

        job = manager.every(_timedelta(minutes=2), "minutes").do(lambda: None)
        assert job.interval == 2
        assert isinstance(job.interval, int)
        assert job.unit == "minutes"
        assert job.next_run is not None

        job = manager.every(_timedelta(seconds=90), "minutes").do(lambda: None)
        assert job.interval == pytest.approx(1.5)
        assert job.unit == "minutes"
        assert job.next_run is not None

        job = manager.every(_timedelta(days=2), "10:30").do(lambda: None)
        assert job.interval == 2
        assert isinstance(job.interval, int)
        assert job.unit == "days"
        assert job.at_time == _time(10, 30)
        assert job.next_run is not None

        job = manager.every(_timedelta(weeks=1), "monday").do(lambda: None)
        assert job.interval == 1
        assert isinstance(job.interval, int)
        assert job.unit == "weeks"
        assert job.start_day == "monday"
        assert job.next_run is not None

        job = manager.every(_timedelta(seconds=5), to=10).do(lambda: None)
        assert job.interval == 5
        assert job.latest == 10
        assert job.next_run is not None

        with pytest.raises(ValueError, match="positive"):
            manager.every(_timedelta(0))
        with pytest.raises(ValueError, match="positive"):
            manager.every(_timedelta(seconds=-5))

    def test_every_tags(self):
        manager = schedule_.ScheduleManager()

        assert manager.every(1, "second", tags=["t1", "t2"]).do(lambda: None).tags == {"t1", "t2"}
        assert manager.every(1, "second", tags=("t1", "t2")).do(lambda: None).tags == {"t1", "t2"}
        assert manager.every(1, "second", tags={"t1", "t2"}).do(lambda: None).tags == {"t1", "t2"}
        assert manager.every(1, "second", tags=(t for t in ["t1", "t2"])).do(lambda: None).tags == {"t1", "t2"}
        assert manager.every(1, "second", tags="t1").do(lambda: None).tags == {"t1"}
        assert manager.every(1, "second", tags=b"t1").do(lambda: None).tags == {b"t1"}
        assert manager.every(1, "second", tags=42).do(lambda: None).tags == {42}
        assert manager.every(1, "second", tags=[]).do(lambda: None).tags == set()

    def test_start(self):
        kwargs = dict(call_count=0)

        def job_func(kwargs):
            kwargs["call_count"] += 1
            if kwargs["call_count"] == 5:
                raise KeyboardInterrupt

        manager = schedule_.ScheduleManager()
        manager.every().do(job_func, kwargs)
        manager.start()
        assert kwargs["call_count"] == 5

    def test_async_start(self):
        kwargs = dict(call_count=0)

        def job_func(kwargs):
            kwargs["call_count"] += 1
            if kwargs["call_count"] == 5:
                raise schedule_.CancelledError

        manager = schedule_.ScheduleManager()
        manager.every().do(job_func, kwargs)
        asyncio.run(manager.async_start())
        assert kwargs["call_count"] == 5


# ############# tags.py ############# #


class TestTags:
    def test_match_tags(self):
        assert tags.match_tags("hello", "hello")
        assert not tags.match_tags("hello", "world")
        assert tags.match_tags(["hello", "world"], "world")
        assert tags.match_tags("hello", ["hello", "world"])
        assert tags.match_tags("hello and world", ["hello", "world"])
        assert not tags.match_tags("hello and not world", ["hello", "world"])


# ############# template.py ############# #


class TestTemplate:
    def test_sub(self):
        assert template.Sub("$hello$world", {"hello": 100}).substitute({"world": 300}) == "100300"
        assert template.Sub("$hello$world", {"hello": 100}).substitute({"hello": 200, "world": 300}) == "200300"

    def test_rep(self):
        assert template.Rep("hello", {"hello": 100}).replace() == 100
        assert template.Rep("hello", {"hello": 100}).replace({"hello": 200}) == 200

    def test_repeval(self):
        assert template.RepEval("hello == 100", {"hello": 100}).eval()
        assert not template.RepEval("hello == 100", {"hello": 100}).eval({"hello": 200})

    def test_repfunc(self):
        assert template.RepFunc(lambda hello: hello == 100, {"hello": 100}).call()
        assert not template.RepFunc(lambda hello: hello == 100, {"hello": 100}).call({"hello": 200})

    def test_deep_substitute(self):
        assert template.deep_substitute(template.Rep("hello"), {"hello": 100}) == 100
        with pytest.raises(Exception):
            _ = template.deep_substitute(template.Rep("hello2"), {"hello": 100})
        assert template.deep_substitute(template.Sub("$hello"), {"hello": 100}) == "100"
        with pytest.raises(Exception):
            _ = template.deep_substitute(template.Sub("$hello2"), {"hello": 100})
        assert template.deep_substitute([template.Rep("hello")], {"hello": 100}) == [100]
        assert template.deep_substitute((template.Rep("hello"),), {"hello": 100}) == (100,)
        assert template.deep_substitute({"test": template.Rep("hello")}, {"hello": 100}) == {"test": 100}
        Tup = namedtuple("Tup", ["a"])
        tup = Tup(template.Rep("hello"))
        assert template.deep_substitute(tup, {"hello": 100}) == Tup(100)


# ############# docs.py ############# #


class TestDocs:
    def test_prepare_for_doc_dtype(self):
        assert docs.prepare_for_doc(np.dtype("float64")) == "float64"
        assert docs.prepare_for_doc(np.dtype("int64")) == "int64"
        subarray_dt = np.dtype("(2,3)float64")
        assert docs.prepare_for_doc(subarray_dt) == str(subarray_dt)
        assert docs.prepare_for_doc({"dtype": np.dtype("float64")}) == {"dtype": "float64"}
        assert docs.to_doc(np.dtype("float64")) == '"float64"'

        structured_dt = np.dtype([("a", np.int64), ("b", np.float64)])
        assert docs.prepare_for_doc(structured_dt) == {"a": "int64", "b": "float64"}
        assert docs.to_doc(structured_dt) == '{\n    "a": "int64",\n    "b": "float64"\n}'
        assert docs.prepare_for_doc(np.dtype([])) == {}
