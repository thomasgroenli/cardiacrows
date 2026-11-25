"""cardiacrows: cardiac colour flow as a row system (rowsolve docs/ROWSYSTEM.md §4).

    clip   = Clip.load('~/data/invivo/J9HBLGOS')
    domain = Domain.from_annotation('~/J9HBLGOS_ann.h5', clip)
    space  = polar_space(t_range, r_range, theta_range, cells)
    colloc = from_boundary(domain, n)
    system = System(space)
    system.add_doppler(scale, clip)
    system.add_physics(colloc, continuity=..., momentum=..., nu=...)
    system.add_no_penetration(scale, domain)
    solution = rowsolve.solve(system.row_system(), device)

cardiacrows prepares the rows; rowsolve solves them; gsvk drives the
splines.
"""

from .clip import Clip
from .domain import Domain
from .grid import Polar, polar_space
from .programs import L, U
from .system import Collocation, System, from_boundary

__version__ = '0.2.0'

__all__ = ['Clip', 'Collocation', 'Domain', 'L', 'Polar', 'System', 'U', 'from_boundary',
           'polar_space']
