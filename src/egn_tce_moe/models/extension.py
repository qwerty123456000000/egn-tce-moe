"""Extension-distance functions used by the Extension Gating Network.

The routing mechanism treats every expert as an entity whose competence over
the j-th embedding dimension is described by an elastic interval
``V_ij = [a_ij, b_ij]`` with an optimum point ``o_ij``.  The affinity between an
incoming embedding value and an expert interval is measured with the extension
distance of extension theory, which is signed, bounded and piecewise linear.
"""

from __future__ import annotations

import torch


def extension_distance(
    value: torch.Tensor,
    optimum: torch.Tensor,
    lower: torch.Tensor,
    upper: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    r"""Normalised asymmetric extension distance.

    For an interval :math:`[a, b]` with optimum point :math:`o` (``a < o < b``)
    the normalised extension distance of a query value :math:`x` is

    .. math::

        e(x) = \begin{cases}
            \dfrac{o - x}{o - a}, & x \le o \\[1.2em]
            \dfrac{x - o}{b - o}, & x > o
        \end{cases}

    so that ``e = 0`` at the optimum, ``e = 1`` on either interval boundary and
    ``e > 1`` outside the interval.  When the optimum coincides with the
    interval midpoint this reduces to the classical symmetric extension
    distance :math:`2\,|x - o| / (b - a)`.  The signed extension distance
    :math:`\rho = e - 1` is negative inside the interval, zero on the boundary
    and positive outside, matching the qualitative-quantitative description used
    in extension theory.

    Args:
        value:   Tensor of shape ``(B, m)`` with the (scaled) embedding.
        optimum: Tensor of shape ``(n, m)`` with the per-expert optimum points.
        lower:   Tensor of shape ``(n, m)`` with the interval lower bounds.
        upper:   Tensor of shape ``(n, m)`` with the interval upper bounds.
        eps:     Small constant guarding against division by zero.

    Returns:
        Tensor of shape ``(B, n, m)`` with the normalised extension distance of
        every (sample, expert, dimension) triple.
    """
    value = value.unsqueeze(1)          # (B, 1, m)
    optimum = optimum.unsqueeze(0)      # (1, n, m)
    lower = lower.unsqueeze(0)          # (1, n, m)
    upper = upper.unsqueeze(0)          # (1, n, m)

    left = (optimum - value) / (optimum - lower + eps)
    right = (value - optimum) / (upper - optimum + eps)
    return torch.where(value <= optimum, left, right)


def signed_extension_distance(
    value: torch.Tensor,
    optimum: torch.Tensor,
    lower: torch.Tensor,
    upper: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Signed extension distance ``rho = e - 1``.

    Negative values indicate that the query lies inside the expert interval,
    zero indicates the boundary and positive values quantify the violation.
    This form is convenient for interpretability and diagnostics; the gating
    score in :class:`ExtensionGatingNetwork` uses the non-negative form returned
    by :func:`extension_distance`.
    """
    return extension_distance(value, optimum, lower, upper, eps) - 1.0
