# Notice of Modification: Modified from upstream ACE-Music/ACE-Music-V1-Flash for ACE-Music-Studio (2026).
"""Flow-ODE sampling for the DiT.

``steps`` counts network forwards here. The caller converts solver intervals
to that budget. All solvers operate on the ``(x0, eps)`` state pair.
"""

import math
from collections.abc import Callable

import torch
from torch import Tensor

FLOW_SAMPLERS = ("euler", "ab3", "midpoint")


def euler_times(steps: int, shift: float) -> Tensor:
    """Euler node times fp32 [steps + 1] from t = 1 down to t = 0.

    ``u = linspace(1, 0, steps + 1)``; ``t = shift * u / (1 + (shift - 1) * u)``.
    """
    if steps < 1:
        raise ValueError("steps must be at least 1")
    u = torch.linspace(1.0, 0.0, steps + 1)
    return (shift * u / (1 + (shift - 1) * u)).to(torch.float32)


def euler_sample(predict: Callable[[Tensor, Tensor, float], Tensor], noise: Tensor, times: Tensor) -> Tensor:
    """Integrate the flow ODE from ``times[0]`` (= 1) to ``times[-1]`` (= 0).

    The state is the pair ``(x0, eps)`` whose model input is
    ``(1 - t) * x0 + t * eps``; ``predict`` returns the velocity. ``noise`` is
    fp32 ``[S, D]`` and is the state at ``times[0]``. ``predict`` is called once
    per interval, ``len(times) - 1`` times. Returns the state at the last time,
    ``[S, D]``; it does not modify ``noise``.
    """
    x0 = torch.zeros_like(noise)
    eps = noise
    for index in range(len(times) - 1):
        time = float(times[index])
        velocity = predict(x0, eps, time)
        state = (1 - time) * x0 + time * eps
        x0 = state - time * velocity
        eps = state + (1 - time) * velocity
    return x0


def adams_bashforth_weights(nodes: list[float], start: float, end: float) -> list[float]:
    """Weights ``w_j`` of the polynomial extrapolation over ``[end, start]``.

    ``(start - end) * sum_j w_j f_j`` integrates the polynomial through
    ``(nodes_j, f_j)``; ``nodes`` are newest first. Two-point Gauss-Legendre
    quadrature of the Lagrange basis, exact for the at most quadratic bases
    used here. Equal spacing gives ``1``; ``3/2, -1/2``; ``23/12, -16/12, 5/12``.
    """

    middle, half = (start + end) / 2, (start - end) / 2
    points = (middle - half / math.sqrt(3), middle + half / math.sqrt(3))

    def basis(index: int, x: float) -> float:
        value = 1.0
        for other, node in enumerate(nodes):
            if other != index:
                value *= (x - node) / (nodes[index] - node)
        return value

    return [sum(basis(index, x) for x in points) / 2 for index in range(len(nodes))]


def _check_flow_sampler(sampler: str, steps: int) -> None:
    """Reject an unknown sampler or fewer steps than the method needs."""
    if sampler not in FLOW_SAMPLERS:
        raise ValueError(f"unknown flow sampler {sampler!r}, expected one of {FLOW_SAMPLERS}")
    if sampler in ("ab3", "midpoint") and steps < 2:
        raise ValueError(f"the {sampler} sampler needs steps >= 2, got {steps}")


def ab3_sample(predict: Callable[[Tensor, Tensor, float], Tensor], noise: Tensor, times: Tensor) -> Tensor:
    """Integrate the flow ODE from ``times[0]`` to ``times[-1]`` with AB3.

    Third-order Adams-Bashforth with an explicit-midpoint start, on the grid
    ``times`` (``euler_times(steps - 1, shift)``: ``len(times) - 1`` intervals,
    2 forwards in the first and 1 in each later one). Step 0 takes one midpoint
    step to seed the history, step 1 is AB2, later steps are AB3 with the
    variable-step weights of :func:`adams_bashforth_weights`. The state is the
    ``(x0, eps)`` pair of :func:`euler_sample`, kept in float32; velocities are
    cast to float32 before use and the weighted sum is formed there too. The
    product rounds its state to the model dtype once per step; this keeps
    float32. Returns the state at ``times[-1]``, ``[S, D]``.
    """

    if len(times) < 2:
        raise ValueError("the ab3 sampler needs at least two grid nodes")
    x0 = torch.zeros_like(noise)
    eps = noise
    history: list[tuple[float, Tensor]] = []
    for index in range(len(times) - 1):
        time = float(times[index])
        step = time - float(times[index + 1])
        state = (1 - time) * x0 + time * eps
        velocity = predict(x0, eps, time).to(torch.float32)
        history = [(time, velocity), *history[:2]]
        if index == 0:
            # The midpoint pair evaluates to ``state - (step / 2) * velocity``.
            half = (state - time * velocity, state + (1 - time) * velocity)
            increment = predict(*half, time - step / 2).to(torch.float32)
        else:
            weights = adams_bashforth_weights([node for node, _ in history], time, time - step)
            increment = sum(weight * value for weight, (_, value) in zip(weights, history, strict=True))
        x0 = state - time * increment
        eps = state + (1 - time) * increment
    return x0


def _haar_dcw_correct(x0_new: Tensor, x0_prev: Tensor, raw_t: float, s_low: float = 0.05, s_high: float = 0.04) -> Tensor:
    """1D Temporal Haar Wavelet Differential Correction (DCW, CVPR 2026 / ACE-Step 1.5).

    Boosts low-frequency structure early (`t -> 1`) and 40 ms transient sharpness late (`t -> 0`).
    """
    n = (x0_new.shape[0] // 2) * 2
    if n < 4:
        return x0_new
    x_even, x_odd = x0_new[:n:2], x0_new[1:n:2]
    y_even, y_odd = x0_prev[:n:2], x0_prev[1:n:2]
    x_low, x_high = 0.5 * (x_even + x_odd), 0.5 * (x_even - x_odd)
    y_low, y_high = 0.5 * (y_even + y_odd), 0.5 * (y_even - y_odd)
    x_low = x_low + raw_t * s_low * (x_low - y_low)
    x_high = x_high + (1.0 - raw_t) * s_high * (x_high - y_high)
    out = x0_new.clone()
    out[:n:2] = x_low + x_high
    out[1:n:2] = x_low - x_high
    return out


def midpoint_sample(
    predict: Callable[[Tensor, Tensor, float], Tensor], noise: Tensor, steps: int, shift: float
) -> Tensor:
    """2nd-order explicit Midpoint (RK2) flow solver on `(x0, eps)` with `steps` exact NFEs + Haar DCW."""
    lead_euler = steps % 2
    intervals = steps // 2
    times = euler_times(intervals + lead_euler, shift)
    x0 = torch.zeros_like(noise)
    eps = noise
    start_idx = 0
    if lead_euler:
        t0 = float(times[0])
        v0 = predict(x0, eps, t0).to(torch.float32)
        st0 = (1.0 - t0) * x0 + t0 * eps
        x0 = st0 - t0 * v0
        eps = st0 + (1.0 - t0) * v0
        start_idx = 1
    for index in range(start_idx, len(times) - 1):
        time = float(times[index])
        step = time - float(times[index + 1])
        state = (1.0 - time) * x0 + time * eps
        v1 = predict(x0, eps, time).to(torch.float32)
        x0_mid = state - time * v1
        half = (x0_mid, state + (1.0 - time) * v1)
        setattr(predict, "is_midpoint", True)
        try:
            v2 = predict(*half, time - 0.5 * step).to(torch.float32)
        finally:
            setattr(predict, "is_midpoint", False)
        x0_next = state - time * v2
        if index > start_idx:
            x0_next = _haar_dcw_correct(x0_next, x0, time)
        x0 = x0_next
        eps = (state - (1.0 - time) * x0) / max(time, 1e-5)
    return x0


def flow_sample(
    sampler: str,
    predict: Callable[[Tensor, Tensor, float], Tensor],
    noise: Tensor,
    steps: int,
    shift: float,
) -> Tensor:
    """Sample one chunk's flow ODE with exactly ``steps`` network forwards.

    ``sampler`` is one of :data:`FLOW_SAMPLERS`; ``predict`` is called once per
    network forward, in order of decreasing time.
    ``noise`` is fp32 ``[S, D]`` and is the state at t = 1. Returns the state at
    t = 0, ``[S, D]``; it does not modify ``noise``.
    """

    _check_flow_sampler(sampler, steps)
    if sampler == "midpoint":
        if steps % 2:
            raise ValueError("midpoint requires an even number of forward passes")
        times = euler_times(steps // 2, shift).tolist()
        x0, eps = torch.zeros_like(noise), noise
        for start, end in zip(times, times[1:]):
            state = (1 - start) * x0 + start * eps
            first = predict(x0, eps, start).float()
            # Reconstruct the half step from the same state pair as AB3 startup.
            middle = predict(state - start * first, state + (1 - start) * first, (start + end) / 2).float()
            x0, eps = state - start * middle, state + (1 - start) * middle
        return x0
    if sampler == "euler":
        return euler_sample(predict, noise, euler_times(steps, shift))
    if sampler == "midpoint":
        return midpoint_sample(predict, noise, steps, shift)
    return ab3_sample(predict, noise, euler_times(steps - 1, shift))
