"""The rows' programs (rowsolve docs/ROWSYSTEM.md §4.2): every residual
unitless, in the fixed reference scales U and L, written in gsvk's program
language and kept as gsvk.Programs.

Channels: v_x, v_z (m/s) and the kinematic pressure p (m²/s²), all SI.

| Program            | Residual                                              | Payload            |
|--------------------|-------------------------------------------------------|--------------------|
| DOPPLER            | (b·v − s) / U                                          | s, b_x, b_z        |
| CONTINUITY         | (L/U) ∇·v                                              | the grid's factors |
| MOMENTUM_X / _Z    | (L/U²)(∂t v_i + (v·∇)v_i + ∂_i p − ν ∇²v_i)           | the grid's factors |
| PHYSICS            | the three above, one term                              | the grid's factors |
| NO_PENETRATION     | (n·v − n·v_wall) / U                                   | n_x, n_z, n·v_wall |
| CENSORED           | (b·v) / U                                              | b_x, b_z           |
| WRAPPED (loss)     | rowsolve.losses.wrapped(r, m, τ), m = 2 vNyq / U       |                    |
| STOPBAND (loss)    | ½ max(|wrap(r, m)| − cut·m/2, 0)², m = 2 vNyq / U      |                    |

The physics reads seven slots (PHYSICS_SLOTS: the value, ∂t, ∂₁, ∂₂, ∂₁₁,
∂₁₂, ∂₂₂ over the grid's (t, ξ₁, ξ₂)) and the grid's Jacobian factors
(cardiacrows.grid), so one program serves every grid.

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

import gsvk
import rowsolve
from gsvk import ops

__all__ = ['CENSORED', 'CONTINUITY', 'DOPPLER', 'L', 'MOMENTUM_X', 'MOMENTUM_Z',
           'NO_PENETRATION', 'PHYSICS', 'PHYSICS_SLOTS', 'STOPBAND', 'U', 'VX', 'VZ', 'P',
           'WRAPPED', 'stopband']

#: The reference velocity (m/s) and length (m): fixed constants of the
#: recipe, not of a clip (owner, 2026-11-24). Provisional values.
U, L = 1.0, 0.1
#: The channels.
VX, VZ, P = 0, 1, 2
#: The physics' slots: value, ∂t, ∂₁, ∂₂, ∂₁₁, ∂₁₂, ∂₂₂ (axes t, ξ₁, ξ₂).
PHYSICS_SLOTS = ((), (0,), (1,), (2,), (1, 1), (1, 2), (2, 2))


def _operators(E, p):
    """∂x, ∂z and ∇² of a channel from the grid's slots and the payload's
    factors (A_1x, A_1z, A_2x, A_2z, ∇²ξ₁, ∇²ξ₂)."""
    a1x, a1z, a2x, a2z, l1, l2 = (p[i] for i in range(6))
    g11 = a1x * a1x + a1z * a1z
    g12 = a1x * a2x + a1z * a2z
    g22 = a2x * a2x + a2z * a2z

    def dx(c):
        return a1x * E[2][c] + a2x * E[3][c]

    def dz(c):
        return a1z * E[2][c] + a2z * E[3][c]

    def lap(c):
        return (g11 * E[4][c] + 2.0 * g12 * E[5][c] + g22 * E[6][c]
                + l1 * E[2][c] + l2 * E[3][c])
    return dx, dz, lap


def _continuity(E, p, k):
    dx, dz, _ = _operators(E, p)
    return (k.L / k.U) * (dx(VX) + dz(VZ))


def _momentum(E, p, k, c, d):
    dx, dz, lap = _operators(E, p)
    vx, vz = E[0][VX], E[0][VZ]
    return (k.L / (k.U * k.U)) * (E[1][c] + vx * dx(c) + vz * dz(c) + d(P) - k.nu * lap(c))


def _momentum_x(E, p, k):
    return _momentum(E, p, k, VX, _operators(E, p)[0])


def _momentum_z(E, p, k):
    return _momentum(E, p, k, VZ, _operators(E, p)[1])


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
WRAPPED = gsvk.Program(lambda r, p, k: rowsolve.losses.wrapped(r, k.m, k.tau), ('value', 'row'))
STOPBAND = gsvk.Program(lambda r, p, k: stopband(r, k.m, k.cut), ('value', 'row'))
