"""Check molecular-dynamics radii at the public energy and operator boundaries."""

import jax
import jax.numpy as jnp
import pytest
from jax_md import energy

from diffbio.operators.molecular_dynamics import (
    create_force_field,
    create_verlet_integrator,
)
from diffbio.operators.molecular_dynamics.primitives import (
    create_displacement_fn,
    create_energy_fn,
)


def _pair(distance: float) -> jax.Array:
    return jnp.array([[0.0, 0.0, 0.0], [distance, 0.0, 0.0]], dtype=jnp.float64)


@pytest.mark.parametrize(
    ("sigma", "r_onset", "r_cutoff", "distance", "expected"),
    [
        (2.0, 2.0, 2.5, 6.0, 0.0),
        (1.0, 2.0, None, 3.0, 4 * ((1 / 3) ** 12 - (1 / 3) ** 6)),
        (1.0, 1.0, 1.5, 1.8, 0.0),
        (1.0, 1.0, 1.5, 1.5, 0.0),
    ],
)
def test_lennard_jones_radii(
    sigma: float, r_onset: float, r_cutoff: float | None, distance: float, expected: float
) -> None:
    """Apply stretching once and allow the untruncated pair potential."""
    with jax.enable_x64():
        displacement, _ = create_displacement_fn()
        evaluate = create_energy_fn(displacement, sigma=sigma, r_onset=r_onset, r_cutoff=r_cutoff)
        actual = evaluate(_pair(distance))
        assert actual.dtype == jnp.float64
        assert float(actual) == pytest.approx(expected, rel=1e-12, abs=1e-15)


def test_lennard_jones_switch_agrees_with_upstream() -> None:
    """Match the upstream energy inside the switch region through the factory."""
    with jax.enable_x64():
        displacement, _ = create_displacement_fn()
        direct = energy.lennard_jones_pair(
            displacement, sigma=2.0, epsilon=1.0, r_onset=1.0, r_cutoff=1.5
        )
        positions = _pair(2.5)
        operator = create_force_field(sigma=2.0, r_onset=1.0, r_cutoff=1.5)
        result, _, _ = operator.apply({"positions": positions}, {}, None)
        assert float(result["energy"]) == pytest.approx(float(direct(positions)), rel=1e-12)
        assert jnp.allclose(result["forces"], -jax.grad(direct)(positions), rtol=1e-12, atol=0.0)


def test_morse_radii_are_absolute() -> None:
    """A Morse cutoff at 2.5 stays at 2.5 when sigma is 2."""
    with jax.enable_x64():
        displacement, _ = create_displacement_fn()
        evaluate = create_energy_fn(
            displacement, potential_type="morse", sigma=2.0, r_onset=2.0, r_cutoff=2.5
        )
        direct = energy.morse_pair(displacement, sigma=2.0, epsilon=1.0, alpha=5.0)
        assert float(evaluate(_pair(2.25))) == pytest.approx(float(direct(_pair(2.25))))
        assert float(evaluate(_pair(3.0))) == 0.0


def test_morse_without_cutoff_agrees_with_bare_pair() -> None:
    """The Morse wrapper also allows disabling the switch entirely."""
    with jax.enable_x64():
        displacement, _ = create_displacement_fn()
        evaluate = create_energy_fn(displacement, potential_type="morse", sigma=2.0, r_cutoff=None)
        distance = jnp.asarray(3.0, dtype=jnp.float64)
        expected = energy.morse(distance, sigma=2.0, epsilon=1.0, alpha=5.0)
        actual = evaluate(_pair(3.0))
        assert actual.dtype == expected.dtype == jnp.float64
        assert float(actual) == pytest.approx(float(expected), rel=1e-12, abs=1e-15)


@pytest.mark.parametrize("r_onset", [1.5, 2.0, -0.5, float("nan")])
def test_invalid_switch_bounds_are_rejected(r_onset: float) -> None:
    """Reject unordered and nonphysical switch radii before tracing."""
    displacement, _ = create_displacement_fn()
    with pytest.raises(ValueError, match="r_onset"):
        create_energy_fn(displacement, r_onset=r_onset, r_cutoff=1.5)


def test_soft_sphere_rejects_a_separate_cutoff() -> None:
    """A caller cannot silently request an extra cutoff for soft spheres."""
    displacement, _ = create_displacement_fn()
    with pytest.raises(ValueError, match="soft_sphere"):
        create_energy_fn(displacement, potential_type="soft_sphere", r_cutoff=3.0)


def test_verlet_factory_uses_the_requested_cutoff() -> None:
    """Particles beyond the requested cutoff stay still when started at rest."""
    with jax.enable_x64():
        positions = _pair(1.8)
        integrator = create_verlet_integrator(
            n_steps=1, dt=0.01, box_size=None, r_onset=1.0, r_cutoff=1.5
        )
        result, _, _ = integrator.apply(
            {"positions": positions, "velocities": jnp.zeros_like(positions)}, {}, None
        )
        assert jnp.array_equal(result["positions"], positions)
        assert jnp.array_equal(result["velocities"], jnp.zeros_like(positions))
