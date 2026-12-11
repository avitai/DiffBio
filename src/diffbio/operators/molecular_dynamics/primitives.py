"""Shared JAX-MD primitives for molecular dynamics operators.

This module provides common functions for creating JAX-MD primitives,
following the DRY principle by centralizing displacement, energy, and
force function creation.
"""

import logging
import math
from enum import StrEnum
from typing import Callable

import jax.numpy as jnp
from jax_md import energy, quantity, smap, space

logger = logging.getLogger(__name__)

DEFAULT_R_ONSET = 2.0
DEFAULT_R_CUTOFF = 2.5


class PotentialType(StrEnum):
    """Enumeration of supported potential types."""

    LENNARD_JONES = "lennard_jones"
    SOFT_SPHERE = "soft_sphere"
    MORSE = "morse"


def create_displacement_fn(
    box_size: float | None = None,
) -> tuple[Callable, Callable]:
    """Create displacement and shift functions based on boundary conditions.

    Args:
        box_size: Size of periodic box. None for non-periodic (free) boundaries.

    Returns:
        Tuple of (displacement_fn, shift_fn) where:
            - displacement_fn: computes displacement vector between two points
            - shift_fn: applies displacement to a position respecting boundaries
    """
    if box_size is not None:
        return space.periodic(box_size)  # pyright: ignore[reportArgumentType]
    else:
        return space.free()


def create_energy_fn(
    displacement_fn: Callable,
    potential_type: PotentialType | str = PotentialType.LENNARD_JONES,
    sigma: float = 1.0,
    epsilon: float = 1.0,
    *,
    r_onset: float = DEFAULT_R_ONSET,
    r_cutoff: float | None = DEFAULT_R_CUTOFF,
    alpha: float = 5.0,
) -> Callable:
    """Create energy function for the specified potential.

    Args:
        displacement_fn: Displacement function from create_displacement_fn.
        potential_type: Type of potential to use.
        sigma: Length scale parameter (particle diameter).
        epsilon: Energy scale parameter (well depth).
        r_onset: Start of the smooth switch. In sigma units for Lennard-Jones
            and position units for Morse. Unused when r_cutoff is None.
        r_cutoff: End of the switch, in the same units as r_onset. None disables
            switching and is required for the intrinsically compact soft sphere.
        alpha: Morse potential width parameter (only for morse).

    Returns:
        Energy function that takes positions and returns total energy.

    Raises:
        ValueError: If the potential type or switch bounds are invalid.
    """
    try:
        potential = PotentialType(potential_type)
    except ValueError as err:
        raise ValueError(f"Unknown potential type: {potential_type}") from err
    if potential == PotentialType.SOFT_SPHERE:
        if r_cutoff is not None:
            raise ValueError("soft_sphere has intrinsic finite support and requires r_cutoff=None")
        return energy.soft_sphere_pair(
            displacement_fn,  # pyright: ignore[reportArgumentType]
            sigma=sigma,  # pyright: ignore[reportArgumentType]
            epsilon=epsilon,  # pyright: ignore[reportArgumentType]
        )

    if r_cutoff is not None and not (
        math.isfinite(r_onset) and math.isfinite(r_cutoff) and 0 <= r_onset < r_cutoff
    ):
        raise ValueError("Switch bounds must be finite and satisfy 0 <= r_onset < r_cutoff")

    if potential == PotentialType.LENNARD_JONES:
        # Strong arrays keep JAX-MD's float32 constants from rounding weak float64 values.
        dtype = jnp.result_type(sigma, epsilon, 0.0)
        sigma_array = jnp.asarray(sigma, dtype=dtype)
        epsilon_array = jnp.asarray(epsilon, dtype=dtype)
        if r_cutoff is None:
            return smap.pair(
                energy.lennard_jones,
                space.canonicalize_displacement_or_metric(displacement_fn),
                ignore_unused_parameters=True,
                sigma=sigma_array,
                epsilon=epsilon_array,
            )
        return energy.lennard_jones_pair(
            displacement_fn,  # pyright: ignore[reportArgumentType]
            sigma=sigma_array,
            epsilon=epsilon_array,
            r_onset=jnp.asarray(r_onset, dtype=dtype),
            r_cutoff=jnp.asarray(r_cutoff, dtype=dtype),
        )

    if r_cutoff is None:
        return smap.pair(
            energy.morse,
            space.canonicalize_displacement_or_metric(displacement_fn),
            ignore_unused_parameters=True,
            sigma=sigma,
            epsilon=epsilon,
            alpha=alpha,
        )
    return energy.morse_pair(
        displacement_fn,  # pyright: ignore[reportArgumentType]
        sigma=sigma,  # pyright: ignore[reportArgumentType]
        epsilon=epsilon,  # pyright: ignore[reportArgumentType]
        alpha=alpha,  # pyright: ignore[reportArgumentType]
        r_onset=r_onset,
        r_cutoff=r_cutoff,
    )


def create_force_fn(energy_fn: Callable) -> Callable:
    """Create force function from energy function.

    Forces are computed as the negative gradient of the energy.

    Args:
        energy_fn: Energy function that takes positions and returns energy.

    Returns:
        Force function that takes positions and returns forces.
    """
    return quantity.force(energy_fn)
