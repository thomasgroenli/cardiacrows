"""The rows' programs (rowsolve docs/ROWSYSTEM.md §4.2): every residual
unitless, in the fixed reference scales U and L, written in gsvk's program
language and kept as gsvk.Programs.

Channels: v_x, v_z (m/s) and the kinematic pressure p (m²/s²), all SI.

| Program            | Residual                                              | Payload            |
|--------------------|-------------------------------------------------------|--------------------|
| DOPPLER            | (b·v − s) / U                                          | s, b_x, b_z        |
| CONTINUITY         | (L/U) ∇·v                                              | the grid's factors |
| MOMENTUM_X / _Z    | (L/U²)(∂t v_i + (v·∇)v_i + ∂_i p)                     | the grid's factors |
| PHYSICS            | the three above, one term                              | the grid's factors |
| NO_PENETRATION     | (n·v − n·v_wall) / U                                   | n_x, n_z, n·v_wall |
| CENSORED           | (b·v) / U                                              | b_x, b_z           |
| ROUGHNESS          | (ℓ³/U) ∂³v_i over arc lengths, i = x, z (8 residuals) | 1/h₁, 1/h₂         |
| WRAPPED (loss)     | rowsolve.losses.wrapped(r, m, τ), m = 2 vNyq / U       |                    |
| STOPBAND (loss)    | ½ max(|wrap(r, m)| − cut·m/2, 0)², m = 2 vNyq / U      |                    |

The momentum is Euler's: it has no viscous term and no viscosity. The walls
carry only no-penetration, which is the inviscid boundary condition (a
viscous term would need no-slip). At the cells' scale blood's viscosity is
unresolved: the cell Reynolds number |v|h/ν is about 170. On J9HBLGOS at the
recipe's defaults, ν∇²v at blood's ν changed neither the fit nor the
pressure (2026-12-04).

The physics reads four slots (PHYSICS_SLOTS: the value, ∂t, ∂₁ and ∂₂ over
the grid's (t, ξ₁, ξ₂)) and the grid's inverse Jacobian A = ∂ξ/∂x
(cardiacrows.grid), so one program serves every grid.

ROUGHNESS penalises the velocity's third derivatives in space, along the
grid's arc lengths s_i (ds_i = h_i dξ_i): for each of v_x and v_z, ∂s₁³,
√3 ∂s₁²∂s₂, √3 ∂s₁∂s₂² and ∂s₂³, so that a plane wave of wavenumber k costs
(ℓ³k³)² whatever its direction. It reads four slots (ROUGHNESS_SLOTS) and
the payload (1/h₁, 1/h₂) (Polar.inverse_scales); ℓ³/U is the constant f. A
field that is constant, linear or quadratic in space costs nothing, so the
term has no pull toward zero flow: it only damps short scales. The h_i are
taken as constant within a point's derivatives (their own derivatives,
O(ℓ/r) for polar, are left out: this is a penalty, not an equation).

STOPBAND is the censored rows' loss: a sample the clutter filter removed
says only that the aliased velocity along the beam lies in the filter's
stopband, |wrap(v_r, 2 vNyq)| ≤ cut·vNyq, with ``cut`` a fraction of vNyq.
The dead zone repeats every 2 vNyq, as the Doppler phase does: a velocity
near ±2 vNyq reads as zero, is filtered the same, and costs nothing. Above
vNyq the loss pulls toward the next dead zone up, not toward zero. ρ'' is 0
in a dead zone and 1 outside, so rowsolve's default Gauss–Newton weight
W = 1 bounds it.
"""

from __future__ import annotations

import math

import gsvk
import rowsolve
from gsvk import ops

__all__ = ['CENSORED', 'CONTINUITY', 'DOPPLER', 'L', 'MOMENTUM_X', 'MOMENTUM_Z',
           'NO_PENETRATION', 'PHYSICS', 'PHYSICS_SLOTS', 'ROUGHNESS', 'ROUGHNESS_SLOTS',
           'STOPBAND', 'U', 'VX', 'VZ', 'P', 'WRAPPED', 'stopband']

#: The reference velocity (m/s) and length (m): fixed constants of the
#: recipe, not of a clip (owner, 2026-11-24). Provisional values.
U, L = 1.0, 0.1
#: The channels.
VX, VZ, P = 0, 1, 2
#: The physics' slots: value, ∂t, ∂₁, ∂₂ (axes t, ξ₁, ξ₂).
PHYSICS_SLOTS = ((), (0,), (1,), (2,))
#: The roughness' slots: ∂₁³, ∂₁²∂₂, ∂₁∂₂², ∂₂³.
ROUGHNESS_SLOTS = ((1, 1, 1), (1, 1, 2), (1, 2, 2), (2, 2, 2))
_SQRT3 = math.sqrt(3.0)


def _operators(E, p):
    """∂x and ∂z of a channel from the grid's slots and the payload's
    factors (A_1x, A_1z, A_2x, A_2z)."""
    a1x, a1z, a2x, a2z = (p[i] for i in range(4))

    def dx(c):
        return a1x * E[2][c] + a2x * E[3][c]

    def dz(c):
        return a1z * E[2][c] + a2z * E[3][c]
    return dx, dz


def _continuity(E, p, k):
    dx, dz = _operators(E, p)
    return (k.L / k.U) * (dx(VX) + dz(VZ))


def _momentum(E, p, k, c, d):
    dx, dz = _operators(E, p)
    vx, vz = E[0][VX], E[0][VZ]
    return (k.L / (k.U * k.U)) * (E[1][c] + vx * dx(c) + vz * dz(c) + d(P))


def _momentum_x(E, p, k):
    return _momentum(E, p, k, VX, _operators(E, p)[0])


def _momentum_z(E, p, k):
    return _momentum(E, p, k, VZ, _operators(E, p)[1])


def _roughness(E, p, k):
    a, b = p[0], p[1]
    out = []
    for c in (VX, VZ):
        out += [k.f * a * a * a * E[0][c], k.f * _SQRT3 * a * a * b * E[1][c],
                k.f * _SQRT3 * a * b * b * E[2][c], k.f * b * b * b * E[3][c]]
    return out


def stopband(r, m, cut):
    """½ max(|wrap(r, m)| − cut·m/2, 0)²: zero where r is within cut·m/2
    of a multiple of m, the period. ``cut`` is a fraction of the half
    period (of vNyq, for a Doppler velocity)."""
    d = ops.max(ops.abs(ops.wrap(r, m)) - 0.5 * cut * m, 0.0 * r)
    return 0.5 * d * d


def _program(fn):
    return gsvk.Program(fn, ('basis', 'row'))


DOPPLER = _program(lambda E, p, k: [(p[1] * E[0][VX] + p[2] * E[0][VZ] - p[0]) / k.U])
CONTINUITY = _program(lambda E, p, k: [_continuity(E, p, k)])
MOMENTUM_X = _program(lambda E, p, k: [_momentum_x(E, p, k)])
MOMENTUM_Z = _program(lambda E, p, k: [_momentum_z(E, p, k)])
PHYSICS = _program(lambda E, p, k: [_continuity(E, p, k), _momentum_x(E, p, k),
                                    _momentum_z(E, p, k)])
NO_PENETRATION = _program(lambda E, p, k: [(p[0] * E[0][VX] + p[1] * E[0][VZ] - p[2]) / k.U])
CENSORED = _program(lambda E, p, k: [(p[0] * E[0][VX] + p[1] * E[0][VZ]) / k.U])
ROUGHNESS = _program(_roughness)
WRAPPED = gsvk.Program(lambda r, p, k: rowsolve.losses.wrapped(r, k.m, k.tau), ('value', 'row'))
STOPBAND = gsvk.Program(lambda r, p, k: stopband(r, k.m, k.cut), ('value', 'row'))
