# EnM — Configurable Magnetic-Field & Particle Simulator

A **reusable physics framework**, not a one-off hard-coded result. Change coil
positions, radius, orientation, current, turns, particle mass/charge, launch
conditions, and integration time. The same engine works with one coil, a
magnetic-mirror pair, or an array of circular coils.

## Quick start (Windows 10/11)

1. Unzip this folder to your computer and open a terminal **inside this folder**.
2. Install [Python 3.11+](https://www.python.org/downloads/) if necessary.
3. Run:

   ```powershell
   py -m pip install -r requirements.txt
   py -m streamlit run app.py
   ```

4. A browser tab opens with sliders, field plots, a full 3D trajectory, and CSV
   and JSON export. Press **Run / update Lorentz simulation** after editing any
   particle or coil parameter.

Or double-click `install_windows.bat` once and then `start_windows.bat` each time.

## No-install interactive field explorer

Double-click `interactive_field_explorer.html` in a browser to explore the two-coil
field and **adiabatic** reflection-angle prediction. It needs no Python, installs,
or internet. It is **not** a full orbit solver; use the dashboard for that.

## Run from the command line (without Streamlit)

```powershell
py examples/run_demo.py examples/mirror_case.json
```

This produces `results/trajectory.csv`, `results/trajectory_3d.html`, and
`results/axial_field.html`. Open the HTML plots in a browser; they are
interactive and self-contained. Edit the JSON to explore new arrangements.

For reproducible report-ready graphs, run:

```powershell
py examples/make_report_figures.py examples/mirror_case.json
```

This generates three PNGs under `results/` from the JSON scene.

## Python API

```python
from magmirror import CircularCoil, MagneticSystem, ELECTRON, initial_velocity, simulate

system = MagneticSystem((
    CircularCoil(radius_m=.12, current_a=15, turns=150, center_m=(0,0,-.18)),
    CircularCoil(radius_m=.12, current_a=15, turns=150, center_m=(0,0,+.18)),
))
position = (0.002, 0., 0.)
velocity = initial_velocity(ELECTRON, 10.0, 55.0, system.field(position))
trajectory = simulate(system, ELECTRON, position, velocity, duration_s=8e-7)
print(trajectory.fractional_energy_drift)
```

Each `CircularCoil` also accepts `normal=(nx,ny,nz)` so you can tilt coils.
Use negative `current_a` to reverse their magnetic-field direction. Multi-turn
coils are represented as coincident ideal turns (not finite-length solenoids).
`simulate` can also accept an optional callable `electric_field(position,t)`.

## File map

- `magmirror/core.py` — magnetic field and trajectory *engine*.
- `app.py` — interactive Streamlit dashboard; no physics formulas duplicated.
- `examples/mirror_case.json` — editable example inputs.
- `examples/run_demo.py` — scriptable simulation and standalone HTML plots.
- `examples/make_report_figures.py` — make paper-ready PNG graphs from any scene.
- `interactive_field_explorer.html` — standalone no-install field/pitch-angle controls.
- `tests/test_core.py` — verification checks against the on-axis Biot–Savart
  formula, symmetry, superposition, and conservation of kinetic energy.

Run tests from the top-level folder:

```powershell
py -m unittest discover -s tests -v
```

## Physics / limitations

- SI units internally; UI uses centimeters, millimeters, microseconds and eV
  for convenience.
- Full 3D magnetic field of an **ideal infinitesimally thin circular coil** at
  arbitrary positions, computed using complete elliptic integrals. No axis-only
  approximations in the actual orbit integrator.
- A multi-turn coil is idealized as all turns at the same radius/position.
- One nonrelativistic test particle: no plasma interactions, collisions,
  radiation, self-fields, material boundaries, or time-dependent coil currents.
- For E = 0 the Lorentz force should conserve kinetic energy; check the displayed
  numerical energy drift as a basic diagnostic.
- The analytical mirror angle only applies approximately in a slowly varying
  field (Larmor radius much smaller than the field-gradient length). The full
  numerical orbit can differ and can also escape radially.
- The circular-wire field is mathematically singular on the filament. A wire
  exclusion zone is used to terminate a trajectory near it.
- The algorithm automatically chooses short integration steps to resolve gyro
  motion; extremely strong fields or long durations may be computationally costly.

## Model references

- https://tiggerntatie.github.io/emagnet-py/offaxis/off_axis_loop.html
- https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.ellipk.html
- https://farside.ph.utexas.edu/teaching/plasma/Plasmahtml/node23.html
