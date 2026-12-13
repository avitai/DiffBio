"""Check molecular-dynamics radii at the public energy and operator boundaries."""

import jax
import jax.numpy as jnp
import pytest
from jax_md import energy

from diffbio.operators.molecular_dynamics import (
    create_force_field,
    create_integrator,
    create_verlet_integrator,
)
from diffbio.operators.molecular_dynamics.primitives import (
    create_displacement_fn,
    create_energy_fn,
)
from datarax.core.element_batch import Element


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
            displacement,
            sigma=jnp.asarray(2.0),
            epsilon=jnp.asarray(1.0),
            r_onset=jnp.asarray(1.0),
            r_cutoff=jnp.asarray(1.5),
        )
        positions = _pair(2.5)
        operator = create_force_field(sigma=2.0, r_onset=1.0, r_cutoff=1.5)
        result = operator.apply(Element({"positions": positions})).data
        assert float(result["energy"]) == pytest.approx(float(direct(positions)), rel=1e-12)
        assert jnp.allclose(result["forces"], -jax.grad(direct)(positions), rtol=1e-12, atol=0.0)


def test_morse_radii_are_absolute() -> None:
    """A Morse cutoff at 2.5 stays at 2.5 when sigma is 2."""
    with jax.enable_x64():
        displacement, _ = create_displacement_fn()
        evaluate = create_energy_fn(
            displacement, potential_type="morse", sigma=2.0, r_onset=2.0, r_cutoff=2.5
        )
        direct = energy.morse_pair(
            displacement, sigma=jnp.asarray(2.0), epsilon=jnp.asarray(1.0), alpha=jnp.asarray(5.0)
        )
        assert float(evaluate(_pair(2.25))) == pytest.approx(float(direct(_pair(2.25))))
        assert float(evaluate(_pair(3.0))) == 0.0


def test_morse_without_cutoff_agrees_with_bare_pair() -> None:
    """The Morse wrapper also allows disabling the switch entirely."""
    with jax.enable_x64():
        displacement, _ = create_displacement_fn()
        evaluate = create_energy_fn(displacement, potential_type="morse", sigma=2.0, r_cutoff=None)
        distance = jnp.asarray(3.0, dtype=jnp.float64)
        expected = energy.morse(
            distance, sigma=jnp.asarray(2.0), epsilon=jnp.asarray(1.0), alpha=jnp.asarray(5.0)
        )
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
        result = integrator.apply(
            Element({"positions": positions, "velocities": jnp.zeros_like(positions)})
        ).data
        assert jnp.array_equal(result["positions"], positions)
        assert jnp.array_equal(result["velocities"], jnp.zeros_like(positions))


def test_lennard_jones_preserves_nonbinary_radii_in_float64() -> None:
    """Keep the configured length scale and switch endpoint at working precision."""
    with jax.enable_x64():
        displacement, _ = create_displacement_fn()
        evaluate = create_energy_fn(displacement, sigma=1.1, r_onset=1.0, r_cutoff=1.5)
        assert float(evaluate(_pair(1.5 * 1.1))) == 0.0


@pytest.mark.parametrize("r_cutoff", [1.5, None])
def test_lennard_jones_preserves_nonbinary_well_depth_in_float64(r_cutoff: float | None) -> None:
    """Check nonzero energy where both pair routes use the raw potential."""
    with jax.enable_x64():
        sigma, epsilon, distance = 1.1, 0.9, 0.95
        displacement, _ = create_displacement_fn()
        evaluate = create_energy_fn(
            displacement, sigma=sigma, epsilon=epsilon, r_onset=1.0, r_cutoff=r_cutoff
        )
        ratio = sigma / distance
        expected = 4.0 * epsilon * (ratio**12 - ratio**6)
        assert float(evaluate(_pair(distance))) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("r_cutoff", [1.5, None])
@pytest.mark.parametrize("use_x64", [False, True], ids=["float32", "float64"])
def test_lennard_jones_parameter_gradients(r_cutoff: float | None, use_x64: bool) -> None:
    """Differentiate both potential parameters through the assembled pair energy."""
    with jax.enable_x64(use_x64):
        sigma, epsilon = 1.1, 0.9
        dtype = jnp.float64 if use_x64 else jnp.float32
        locations = (0.0, 0.95, 2.40)
        positions = jnp.asarray([[x, 0.0, 0.0] for x in locations], dtype=dtype)
        displacement, _ = create_displacement_fn()

        def pair_energy(length: jax.Array, depth: jax.Array) -> jax.Array:
            return create_energy_fn(
                displacement, sigma=length, epsilon=depth, r_onset=1.0, r_cutoff=r_cutoff
            )(positions)

        actual_sigma, actual_epsilon = jax.grad(pair_energy, argnums=(0, 1))(
            jnp.asarray(sigma, dtype=dtype), jnp.asarray(epsilon, dtype=dtype)
        )
        assert jnp.isfinite(actual_sigma) & jnp.isfinite(actual_epsilon)
        if not use_x64:
            return

        # Evaluate each unique physical pair, excluding self interactions.
        expected_sigma = expected_epsilon = 0.0
        for distance in (locations[1], locations[2], locations[2] - locations[1]):
            ratio = sigma / distance
            raw_per_depth = 4.0 * (ratio**12 - ratio**6)
            raw_sigma_gradient = 4.0 * epsilon * (12.0 * ratio**12 - 6.0 * ratio**6) / sigma
            switch, switch_sigma_gradient = 1.0, 0.0
            if r_cutoff is not None:
                width = r_cutoff**2 - 1.0
                u = ((distance / sigma) ** 2 - 1.0) / width
                if u >= 1.0:
                    continue
                if u > 0.0:
                    switch = (1.0 - u) ** 2 * (1.0 + 2.0 * u)
                    switch_sigma_gradient = 12.0 * u * (1.0 - u) * distance**2 / (width * sigma**3)
            expected_sigma += switch * raw_sigma_gradient + switch_sigma_gradient * (
                epsilon * raw_per_depth
            )
            expected_epsilon += switch * raw_per_depth

        assert float(actual_sigma) == pytest.approx(expected_sigma, rel=1e-12)
        assert float(actual_epsilon) == pytest.approx(expected_epsilon, rel=1e-12)


@pytest.mark.parametrize("r_cutoff", [float("inf"), float("nan")])
def test_nonfinite_cutoff_is_rejected(r_cutoff: float) -> None:
    """Reject a nonfinite endpoint even with an otherwise valid onset."""
    displacement, _ = create_displacement_fn()
    with pytest.raises(ValueError, match="r_cutoff"):
        create_energy_fn(displacement, r_onset=1.0, r_cutoff=r_cutoff)


def test_morse_integrator_uses_configured_width() -> None:
    """One velocity Verlet step uses the force field's configured Morse width."""
    with jax.enable_x64():
        positions = _pair(1.5)
        dt = 0.015625
        force_field = create_force_field(potential_type="morse", alpha=2.0)
        integrator = create_integrator(
            potential_type="morse", alpha=2.0, n_steps=1, box_size=None, dt=dt
        )
        forces = force_field.apply(Element({"positions": positions})).data
        expected = positions + 0.5 * dt**2 * forces["forces"]
        evolved = integrator.apply(
            Element({"positions": positions, "velocities": jnp.zeros_like(positions)})
        ).data
        assert jnp.allclose(evolved["positions"], expected, rtol=1e-12, atol=1e-15)
