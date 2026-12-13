"""Autograd-safe math operations backed by :mod:`substrax.math`.

Delegates ``sqrt``, ``arcsin``, ``arccos``, ``div``, and ``norm`` directly to
:mod:`substrax.math` so domain boundaries carry finite zero gradients while
out-of-domain and ``NaN`` inputs propagate ``NaN`` instead of collapsing to
``0.0``. Provides ``log`` with the same degenerate-branch ``x == 0`` guard.
"""

import jax.numpy as jnp
from jax import Array
from substrax.math import (
    safe_arccos,
    safe_arcsin,
    safe_divide,
    safe_norm,
    safe_sqrt,
)

__all__ = ["arccos", "arcsin", "div", "log", "norm", "sqrt"]


def sqrt(x: Array) -> Array:
    """Autograd-safe square root delegating to :func:`substrax.math.safe_sqrt`.

    Args:
        x: Input array.

    Returns:
        Elementwise square root with finite zero derivative at ``0``.
    """
    return safe_sqrt(x)


def arcsin(x: Array) -> Array:
    """Autograd-safe arcsine delegating to :func:`substrax.math.safe_arcsin`.

    Args:
        x: Input array.

    Returns:
        Elementwise arcsine with finite zero derivative at ``+/-1``.
    """
    return safe_arcsin(x)


def arccos(x: Array) -> Array:
    """Autograd-safe arccosine delegating to :func:`substrax.math.safe_arccos`.

    Args:
        x: Input array.

    Returns:
        Elementwise arccosine with finite zero derivative at ``+/-1``.
    """
    return safe_arccos(x)


def div(x: Array, y: Array) -> Array:
    """Autograd-safe division delegating to :func:`substrax.math.safe_divide`.

    Args:
        x: Numerator array.
        y: Denominator array.

    Returns:
        Elementwise ``x / y`` with finite zero derivative where ``y == 0``.
    """
    return safe_divide(x, y)


def log(x: Array) -> Array:
    """Autograd-safe natural logarithm with ``NaN`` preservation.

    Returns ``log(x)`` for ``x > 0``, ``0`` with zero derivative at ``x == 0``,
    and ``NaN`` for negative or ``NaN`` inputs.

    Args:
        x: Input array.

    Returns:
        Elementwise natural logarithm, safe for autodiff at ``0``.
    """
    at_zero = x == 0.0
    safe_x = jnp.where(at_zero, 1.0, x)
    return jnp.where(at_zero, 0.0, jnp.log(safe_x))


def norm(x: Array, axis: int | tuple[int, ...] | None = None, keepdims: bool = False) -> Array:
    """Autograd-safe L2 norm delegating to :func:`substrax.math.safe_norm`.

    Args:
        x: Input array.
        axis: Axis or axes along which to compute the norm.
        keepdims: If True, retains reduced axes with size 1.

    Returns:
        L2 norm along the given axis, safe for autodiff at zero vectors.
    """
    return safe_norm(x, axis=axis, keepdims=keepdims)
