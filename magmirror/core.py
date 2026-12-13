"""Physics engine: arbitrary circular coils + exact off-axis Biot-Savart field.

Units throughout: SI (m, s, kg, A, C, T, V/m).
The coils are modeled as infinitely thin circular current loops (with an optional
exclusion region around the wire). Multiply current by turns for a multi-turn coil.

Particle dynamics: non-relativistic Lorentz force in a static B field,
    m dv/dt = q (E + v x B).
Electric fields are optional; all default demonstrations use E = 0.
No collisions, self-fields, radiation, or relativistic dynamics are included.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, Sequence
import numpy as np
from scipy.constants import mu_0 as MU0, e as E_CHARGE, m_e, m_p
from scipy.integrate import solve_ivp
from scipy.special import ellipk, ellipe


def _vector3(values, name):
    x = np.asarray(values, dtype=float)
    if x.shape != (3,) or not np.isfinite(x).all():
        raise ValueError(f'{name} must be a finite three-vector.')
    return x


@dataclass(frozen=True)
class CircularCoil:
    radius_m: float
    current_a: float
    turns: int = 1
    center_m: tuple[float, float, float] = (0., 0., 0.)
    normal: tuple[float, float, float] = (0., 0., 1.)
    wire_clearance_m: float = 0.001  # exclusion radius around filament, not a wire model

    def __post_init__(self):
        if not np.isfinite(self.radius_m) or self.radius_m <= 0:
            raise ValueError('Coil radius must be positive.')
        if not np.isfinite(self.current_a):
            raise ValueError('Current must be finite.')
        if not isinstance(self.turns, int) or self.turns < 1:
            raise ValueError('Turns must be a positive integer.')
        if self.wire_clearance_m < 0 or self.wire_clearance_m >= self.radius_m:
            raise ValueError('Wire clearance must be between 0 and coil radius.')
        _vector3(self.center_m, 'Coil center')
        n = _vector3(self.normal, 'Coil normal')
        if np.linalg.norm(n) == 0:
            raise ValueError('Coil normal cannot be zero.')

    @property
    def axis(self) -> np.ndarray:
        n = _vector3(self.normal, 'Coil normal')
        return n / np.linalg.norm(n)

    def closest_wire_distance(self, points: np.ndarray) -> np.ndarray:
        """Distance to the ideal circular filament in 3D (m)."""
        p = np.asarray(points, dtype=float)
        delta = p - np.asarray(self.center_m)
        h = np.sum(delta * self.axis, axis=-1)
        radial = np.linalg.norm(delta - h[..., None] * self.axis, axis=-1)
        return np.hypot(radial - self.radius_m, h)

    def field(self, points: np.ndarray, check_clearance: bool = True) -> np.ndarray:
        """Return B in tesla at points shaped (3,) or (...,3).

        Off-axis loop field is expressed using complete elliptic integrals K(m), E(m)
        where SciPy takes parameter m = k^2, *not* modulus k. The expression is
        exact for an ideal filament, away from its singular wire location.
        """
        p = np.asarray(points, dtype=float)
        if p.shape[-1] != 3:
            raise ValueError('Points must have last dimension of size 3.')
        scalar = p.ndim == 1
        flat = p.reshape(-1, 3)
        a = self.radius_m
        d = flat - np.asarray(self.center_m)
        axis = self.axis
        z = d @ axis
        perp = d - z[:, None] * axis
        rho = np.linalg.norm(perp, axis=1)
        dist2 = (a-rho)**2 + z**2
        if check_clearance and np.any(np.sqrt(dist2) <= self.wire_clearance_m):
            raise ValueError('Evaluation point reached coil wire exclusion zone.')
        if np.any(dist2 < (a * 1e-13)**2):
            raise ValueError('Magnetic field singular on idealized coil wire.')
        result = np.zeros_like(flat)
        near_axis = rho < max(1e-7*a, 1e-12)
        amp = MU0 * self.turns * self.current_a
        if np.any(near_axis):
            zz = z[near_axis]
            bz = amp*a*a/(2*(a*a + zz*zz)**1.5)
            dbz_dz = -3*amp*a*a*zz/(2*(a*a + zz*zz)**2.5)
            # First nonvanishing term off the symmetry axis obeys div B = 0.
            result[near_axis] = bz[:, None]*axis - (0.5*dbz_dz)[:, None]*perp[near_axis]
        if np.any(~near_axis):
            mask = ~near_axis
            rr, zz = rho[mask], z[mask]
            alpha2 = (a+rr)**2+zz**2
            beta2 = (a-rr)**2+zz**2
            m = 4*a*rr/alpha2
            m = np.clip(m, 0, np.nextafter(1.0, 0.0))
            K, E = ellipk(m), ellipe(m)
            factor = amp/(2*np.pi*np.sqrt(alpha2))
            bz = factor*(K + (a*a-rr*rr-zz*zz)*E/beta2)
            br = factor*zz/rr*(-K + (a*a+rr*rr+zz*zz)*E/beta2)
            result[mask] = bz[:, None]*axis + (br/rr)[:, None]*perp[mask]
        return result[0] if scalar else result.reshape(p.shape)

    def wire_curve(self, samples: int = 120) -> np.ndarray:
        """3D coordinates of the circular wire, for visualization."""
        n = self.axis
        helper = np.array([0., 0., 1.]) if abs(n[2]) < 0.9 else np.array([0., 1., 0.])
        u = np.cross(n, helper)
        u = u/np.linalg.norm(u)
        v = np.cross(n, u)
        theta = np.linspace(0, 2*np.pi, samples)
        return np.asarray(self.center_m) + self.radius_m*(np.cos(theta)[:, None]*u + np.sin(theta)[:, None]*v)


@dataclass(frozen=True)
class Particle:
    name: str
    mass_kg: float
    charge_c: float

    def __post_init__(self):
        if self.mass_kg <= 0 or not np.isfinite(self.mass_kg):
            raise ValueError('Particle mass must be positive and finite.')
        if not np.isfinite(self.charge_c):
            raise ValueError('Particle charge must be finite.')


ELECTRON = Particle('electron', m_e, -E_CHARGE)
PROTON = Particle('proton', m_p, E_CHARGE)
DEUTERON = Particle('deuteron', 3.3435837724e-27, E_CHARGE)
ALPHA = Particle('alpha', 6.6446573357e-27, 2*E_CHARGE)


@dataclass(frozen=True)
class MagneticSystem:
    coils: tuple[CircularCoil, ...]

    def __post_init__(self):
        if not self.coils:
            raise ValueError('At least one coil is required.')

    def field(self, points: np.ndarray, check_clearance: bool = True) -> np.ndarray:
        return sum((c.field(points, check_clearance) for c in self.coils))

    def closest_wire_distance(self, points: np.ndarray) -> float:
        return min(float(np.min(c.closest_wire_distance(points))) for c in self.coils)

    def axial_profile(self, z_m: np.ndarray, x_m: float = 0, y_m: float = 0):
        z = np.asarray(z_m, dtype=float)
        p = np.stack([np.full_like(z,x_m), np.full_like(z,y_m), z], axis=-1)
        return self.field(p)


@dataclass
class ParticleTrajectory:
    t_s: np.ndarray
    position_m: np.ndarray
    velocity_m_s: np.ndarray
    magnetic_b_t: np.ndarray
    kinetic_energy_j: np.ndarray
    status: str
    integrator_message: str

    @property
    def fractional_energy_drift(self) -> float:
        if self.kinetic_energy_j[0] == 0:
            return 0.
        return float(np.max(np.abs(self.kinetic_energy_j/self.kinetic_energy_j[0]-1)))


def initial_velocity(particle: Particle, energy_ev: float, pitch_deg: float,
                     field_t: np.ndarray, gyro_phase_deg: float = 0) -> np.ndarray:
    """Construct velocity using energy (eV), pitch to local +B, and gyro-phase.

    Positive v_parallel is along local +B. A negative parallel velocity can be
    supplied directly when calling simulate(...).
    """
    if energy_ev < 0 or not np.isfinite(energy_ev):
        raise ValueError('Energy must be non-negative and finite.')
    B = _vector3(field_t, 'Magnetic field')
    Bmag = np.linalg.norm(B)
    if Bmag <= 0:
        raise ValueError('Pitch angle undefined where magnetic field vanishes.')
    if not 0 <= pitch_deg <= 180:
        raise ValueError('Pitch angle must be 0..180 degrees.')
    if energy_ev*E_CHARGE >= 0.01*particle.mass_kg*299792458.**2:
        raise ValueError('Relativistic energy: use a relativistic solver instead.')
    direction = B/Bmag
    helper = np.array([0., 0., 1.]) if abs(direction[2]) < 0.9 else np.array([0., 1., 0.])
    e1 = np.cross(direction, helper)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(direction, e1)
    pitch, phase = np.deg2rad(pitch_deg), np.deg2rad(gyro_phase_deg)
    v = np.sqrt(2*energy_ev*E_CHARGE/particle.mass_kg)
    return v*(np.cos(pitch)*direction + np.sin(pitch)*(np.cos(phase)*e1 + np.sin(phase)*e2))


def simulate(system: MagneticSystem, particle: Particle, position_m: Sequence[float],
             velocity_m_s: Sequence[float], duration_s: float, samples: int = 900,
             electric_field: Callable[[np.ndarray, float], np.ndarray] | None = None,
             rtol: float = 1e-8, max_step_s: float | None = None) -> ParticleTrajectory:
    """Solve full 3D non-relativistic Lorentz ODE for one test particle.

    Optional electric_field(position, t) -> (3,) V/m. Set None for magnetic only.
    Automatically chooses a step from the *strongest coil center field* / launch
    field, to reasonably resolve gyro-orbits, unless max_step_s is provided.
    When velocity is highly relativistic, raises instead of silently giving bad physics.
    """
    pos = _vector3(position_m, 'Initial position')
    vel = _vector3(velocity_m_s, 'Initial velocity')
    if duration_s <= 0 or samples < 10:
        raise ValueError('duration_s must be positive; samples must be >=10.')
    if np.linalg.norm(vel) > 0.14*299792458:
        raise ValueError('Speed too high for this nonrelativistic model.')
    if electric_field is not None and not callable(electric_field):
        raise TypeError('electric_field must be callable or None.')
    if max_step_s is None:
        b_candidates = [np.linalg.norm(system.field(pos))]
        for c in system.coils:
            b_candidates.append(np.linalg.norm(system.field(np.asarray(c.center_m))))
        Bscale = max(b_candidates)
        omega = abs(particle.charge_c)*Bscale/particle.mass_kg
        max_step_s = min(duration_s/100, 2*np.pi/omega/15) if omega > 0 else duration_s/300
    if max_step_s <= 0:
        raise ValueError('Integration max step must be positive.')
    predicted_steps = duration_s/max_step_s
    if predicted_steps > 150_000:
        raise ValueError(f'Simulation needs ~{predicted_steps:,.0f} minimum steps; reduce duration, field, or choose a faster setting.')

    def rhs(t, y):
        x, v = y[:3], y[3:]
        B = system.field(x, check_clearance=False)
        E = np.zeros(3) if electric_field is None else _vector3(electric_field(x, t), 'Electric field')
        return np.concatenate([v, (particle.charge_c/particle.mass_kg)*(E + np.cross(v, B))])

    def wire_event(t, y):
        # Leave a 0.5 mm numerical buffer if user asks for zero clearance.
        return min(float(c.closest_wire_distance(y[:3])) - max(c.wire_clearance_m, 0.0005*c.radius_m)
                   for c in system.coils)
    wire_event.terminal = True
    wire_event.direction = -1
    if wire_event(0, np.r_[pos, vel]) <= 0:
        raise ValueError('Particle starts inside a coil-wire exclusion zone.')

    time_grid = np.linspace(0, duration_s, samples)
    sol = solve_ivp(rhs, (0, duration_s), np.r_[pos, vel], method='DOP853',
                    rtol=rtol, atol=np.array([1e-10]*3+[1e-3]*3),
                    events=[wire_event], t_eval=time_grid, max_step=max_step_s)
    if sol.y.shape[1] == 0:
        raise ValueError('Integrator returned no trajectory samples.')
    xyz = sol.y[:3].T
    v = sol.y[3:].T
    fields = system.field(xyz, check_clearance=False)
    energy = 0.5*particle.mass_kg*np.sum(v*v, axis=1)
    status = 'wire proximity' if len(sol.t_events[0]) else ('completed' if sol.success else 'integration failed')
    return ParticleTrajectory(sol.t, xyz, v, fields, energy, status, sol.message)
