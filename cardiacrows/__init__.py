"""cardiacrows: cardiac colour flow as a row system (rowsolve docs/ROWSYSTEM.md §4).

    clip   = Clip.load('~/data/invivo/J9HBLGOS')
    domain = Domain.from_annotation('~/J9HBLGOS_ann.h5', clip)
    space  = polar_space(t_range, r_range, theta_range, cells)
    colloc = from_boundary(domain, n)
    system = System(space)
    system.add_doppler(scale, clip, within=ranges)
    system.add_physics(colloc, continuity=..., momentum=...)
    system.add_no_penetration(scale, domain)
    system.add_roughness(scale, wavelength, gauss_points(domain, ranges, cells))
    solution = rowsolve.solve(system.row_system(), device)

Recipe.build does the above from its settings (defaults, or given); cardiacrows.echolab reads
the clip and the domain from a live ECHO LAB workspace and writes the fit
back to it.

cardiacrows prepares the rows; rowsolve solves them; gsvk drives the
splines.
"""

from .clip import Clip
from .domain import Domain
from .grid import Polar, polar_space
from .programs import L, U
from .recipe import Recipe
from .system import Collocation, System, from_boundary, gauss_points

__version__ = '0.2.0'

__all__ = ['Clip', 'Collocation', 'Domain', 'L', 'Polar', 'Recipe', 'System', 'U',
           'from_boundary', 'gauss_points', 'polar_space']
