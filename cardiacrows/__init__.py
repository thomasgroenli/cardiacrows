"""cardiacrows — cardiac colour-flow reconstruction as ROWS for the vkjet solver.

Everything domain-specific lives here and nothing solver-specific does: a clip
(the scanner's autocorrelation estimates, B-mode, ECG) becomes a row system —
Doppler rows in the acquisition frame with their modulus and power weights,
Itoh pair rows for unwrapping, polar continuity / momentum / optical-flow rows,
B-mode image rows — and vkjet solves exactly that system.

    from cardiacrows import Clip, Recipe, fit
    clip = Clip.load("path/to/JA9EJG9O")          # data.npz (+ bmode.npz)
    res = fit(clip, Recipe(), out="runs/JA9EJG9O")

Provenance: the design (physics are rows, unwrapping are rows, the wall is a
field, no privileged preprocessing, no implicit regulariser in the solver) is
Thomas Grønli's; see README.md.
"""
from .clip import Clip                                         # noqa: F401
from .recipe import Recipe, fit                                 # noqa: F401
from .rows import doppler_rows, itoh_rows, physics_ops, physics_rows, bmode_rows  # noqa: F401
from .frame import (frame_payload, sector_colloc, sector_quadrature, Quadrature,   # noqa: F401
                    polar_residuals, to_cartesian)
from .system import CardiacField, CardiacSystem, CardiacResult, Solve              # noqa: F401
from .wall import Wall, wall_image_rows, no_penetration_rows, no_slip_rows, noslip_irls_weights  # noqa: F401

__version__ = "0.1.0"
