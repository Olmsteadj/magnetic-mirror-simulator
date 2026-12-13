"""Reusable non-relativistic charged-particle and magnetic-coil simulator."""
from .core import (CircularCoil, Particle, MagneticSystem, ParticleTrajectory,
                   initial_velocity, simulate, MU0, ELECTRON, PROTON, DEUTERON, ALPHA)

__all__ = ['CircularCoil', 'Particle', 'MagneticSystem', 'ParticleTrajectory',
           'initial_velocity', 'simulate', 'MU0', 'ELECTRON', 'PROTON', 'DEUTERON', 'ALPHA']
