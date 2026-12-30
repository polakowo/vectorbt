# Copyright (c) 2017-2026 Oleg Polakow. All rights reserved.
# This code is licensed under Apache 2.0 with Commons Clause license (see LICENSE.md for details)

"""Utilities for working with class/instance attributes."""

import inspect
from collections.abc import Iterable

from vectorbt import _typing as tp
from vectorbt.utils import checks
from vectorbt.utils.config import merge_dicts, get_func_arg_names


def get_dict_attr(obj, attr):
    """Get attribute without invoking the attribute lookup machinery."""
    if inspect.isclass(obj):
        cls = obj
    else:
        cls = obj.__class__
    for obj in [obj] + cls.mro():
        if attr in obj.__dict__:
            return obj.__dict__[attr]
    raise AttributeError


def default_getattr_func(
    obj: tp.Any,
    attr: str,
    args: tp.Optional[tp.Args] = None,
    kwargs: tp.Optional[tp.Kwargs] = None,
    call_attr: bool = True,
) -> tp.Any:
    """Default `getattr_func`."""
    if args is None:
        args = ()
    if kwargs is None:
        kwargs = {}
    out = getattr(obj, attr)
    if callable(out) and call_attr:
        return out(*args, **kwargs)
    return out


def deep_getattr(
    obj: tp.Any,
    attr_chain: tp.Union[str, tuple, Iterable],
    getattr_func: tp.Callable = default_getattr_func,
    call_last_attr: bool = True,
) -> tp.Any:
    """Retrieve attribute consecutively.

    The attribute chain `attr_chain` can be:

    * string -> get variable/property or method without arguments
    * tuple of string -> call method without arguments
    * tuple of string and tuple -> call method and pass positional arguments (unpacked)
    * tuple of string, tuple, and dict -> call method and pass positional and keyword arguments (unpacked)
    * iterable of any of the above

    Use `getattr_func` to overwrite the default behavior of accessing an attribute (see `default_getattr_func`).

    !!! hint
        If your chain includes only attributes and functions without arguments,
        you can represent this chain as a single (but probably long) string.
    """
    checks.assert_instance_of(attr_chain, (str, tuple, Iterable))

    if isinstance(attr_chain, str):
        if "." in attr_chain:
            return deep_getattr(obj, attr_chain.split("."), getattr_func=getattr_func, call_last_attr=call_last_attr)
        return getattr_func(obj, attr_chain, call_attr=call_last_attr)
    if isinstance(attr_chain, tuple):
        if len(attr_chain) == 1 and isinstance(attr_chain[0], str):
            return getattr_func(obj, attr_chain[0], call_attr=call_last_attr)
        if len(attr_chain) == 2 and isinstance(attr_chain[0], str) and isinstance(attr_chain[1], tuple):
            return getattr_func(obj, attr_chain[0], args=attr_chain[1], call_attr=call_last_attr)
        if (
            len(attr_chain) == 3
            and isinstance(attr_chain[0], str)
            and isinstance(attr_chain[1], tuple)
            and isinstance(attr_chain[2], dict)
        ):
            return getattr_func(obj, attr_chain[0], args=attr_chain[1], kwargs=attr_chain[2], call_attr=call_last_attr)
    result = obj
    for i, attr in enumerate(attr_chain):
        if i < len(attr_chain) - 1:
            result = deep_getattr(result, attr, getattr_func=getattr_func, call_last_attr=True)
        else:
            result = deep_getattr(result, attr, getattr_func=getattr_func, call_last_attr=call_last_attr)
    return result


AttrResolverT = tp.TypeVar("AttrResolverT", bound="AttrResolver")


class AttrResolver:
    """Class that implements resolution of self and its attributes.

    Resolution is `getattr` that works for self, properties, and methods. It also utilizes built-in caching."""

    @property
    def self_aliases(self) -> tp.Set[str]:
        """Names to associate with this object."""
        return {"self"}

    def resolve_self(
        self: AttrResolverT,
        cond_kwargs: tp.KwargsLike = None,
        custom_arg_names: tp.Optional[tp.Set[str]] = None,
        impacts_caching: bool = True,
        silence_warnings: bool = False,
    ) -> AttrResolverT:
        """Resolve self.

        !!! note
            `cond_kwargs` can be modified in-place."""
        return self

    def pre_resolve_attr(self, attr: str, final_kwargs: tp.KwargsLike = None) -> str:
        """Pre-process an attribute before resolution.

        Should return an attribute."""
        return attr

    def post_resolve_attr(self, attr: str, out: tp.Any, final_kwargs: tp.KwargsLike = None) -> str:
        """Post-process an object after resolution.

        Should return an object."""
        return out

    def resolve_attr(
        self,
        attr: str,
        args: tp.ArgsLike = None,
        cond_kwargs: tp.KwargsLike = None,
        kwargs: tp.KwargsLike = None,
        custom_arg_names: tp.Optional[tp.Container[str]] = None,
        cache_dct: tp.KwargsLike = None,
        use_caching: bool = True,
        passed_kwargs_out: tp.KwargsLike = None,
    ) -> tp.Any:
        """Resolve an attribute using keyword arguments and built-in caching.

        * If `attr` is a property, returns its value.
        * If `attr` is a method, passes `*args`, `**kwargs`, and `**cond_kwargs` with keys found in the signature.
        * If the pre-resolved attribute has a corresponding `get_` method, calls that method.

        Caches by pre-resolved attribute name when `use_caching` is True. Method calls with explicit
        `args` or `kwargs`, or with a passed argument in `custom_arg_names`, bypass this cache.

        Use `passed_kwargs_out` to get the effective values of keyword arguments handled by the method,
        including conditional arguments supplied positionally instead."""
        # Resolve defaults
        if custom_arg_names is None:
            custom_arg_names = list()
        if cache_dct is None:
            cache_dct = {}
        if args is None:
            args = ()
        if kwargs is None:
            kwargs = {}
        if passed_kwargs_out is None:
            passed_kwargs_out = {}
        final_kwargs = merge_dicts(cond_kwargs, kwargs)

        # Resolve attribute
        cls = type(self)
        resolved_attr = self.pre_resolve_attr(attr, final_kwargs=final_kwargs)
        _attr = "get_" + resolved_attr if "get_" + resolved_attr in dir(cls) else resolved_attr
        if inspect.ismethod(getattr(cls, _attr)) or inspect.isfunction(getattr(cls, _attr)):
            attr_func = getattr(self, _attr)
            attr_func_kwargs = dict()
            attr_func_arg_names = get_func_arg_names(attr_func)
            positional_args = inspect.signature(attr_func).bind_partial(*args).arguments if args and cond_kwargs else {}
            use_caching = use_caching and not args and not kwargs
            for k, v in final_kwargs.items():
                if k in attr_func_arg_names or k in kwargs:
                    # A path can supply a report setting positionally. Mark it as used for subsequent path steps.
                    if k in positional_args and k not in kwargs:
                        passed_kwargs_out[k] = positional_args[k]
                        continue
                    if k in custom_arg_names:
                        use_caching = False
                    attr_func_kwargs[k] = v
                    passed_kwargs_out[k] = v
            if use_caching and resolved_attr in cache_dct:
                out = cache_dct[resolved_attr]
            else:
                out = attr_func(*args, **attr_func_kwargs)
                if use_caching:
                    cache_dct[resolved_attr] = out
        else:
            if use_caching and resolved_attr in cache_dct:
                out = cache_dct[resolved_attr]
            else:
                out = getattr(self, _attr)
                if use_caching:
                    cache_dct[resolved_attr] = out
        out = self.post_resolve_attr(attr, out, final_kwargs=final_kwargs)
        return out

    def deep_getattr(self, *args, **kwargs) -> tp.Any:
        """See `vectorbt.utils.attr_.deep_getattr`."""
        return deep_getattr(self, *args, **kwargs)
