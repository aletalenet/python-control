"""Tests for PID constructors (pid, pidstd, pid2) and pidtune."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

import control as ct


# ---------------------------------------------------------------------------
# pid (1-DOF parallel form) tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "Kp, Ki, Kd, Tf",
    [
        (2.5, 0.0, 0.0, 0.0),     # P
        (1.5, 3.0, 0.0, 0.0),     # PI
        (2.0, 0.0, 0.5, 0.0),     # ideal PD
        (2.0, 0.0, 0.5, 0.05),    # filtered PD
        (3.0, 2.0, 0.8, 0.0),     # ideal PID
        (3.0, 2.0, 0.8, 0.04),    # filtered PID
    ],
)
def test_pid_continuous_freqresp(Kp, Ki, Kd, Tf):
    C = ct.pid(Kp, Ki, Kd, Tf)
    assert isinstance(C, ct.PID)
    assert isinstance(C, ct.TransferFunction)
    assert C.Kp == Kp
    assert C.Ki == Ki
    assert C.Kd == Kd
    assert C.Tf == Tf
    assert C.dt == 0

    w = np.logspace(-2, 2, 50)
    s = 1j * w
    expected = Kp + Ki / s + (Kd * s) / (Tf * s + 1.0)
    assert_allclose(C(s), expected, rtol=1e-12, atol=1e-12)


def test_pid_discrete_formulas_and_trapezoidal_vs_tustin():
    Kp, Ki, Kd, Tf = 2.5, 4.0, 0.6, 0.08
    Ts = 0.02
    w = np.linspace(0.1, np.pi / Ts * 0.8, 40)
    z = np.exp(1j * w * Ts)

    # Trapezoidal must match c2d(..., 'tustin')
    C_cont = ct.pid(Kp, Ki, Kd, Tf)
    C_trap = ct.pid(Kp, Ki, Kd, Tf, dt=Ts, i_formula="Trapezoidal", d_formula="Trapezoidal")
    C_tust = ct.c2d(C_cont, Ts, method="tustin")
    assert C_trap.dt == Ts
    assert C_trap.i_formula == "Trapezoidal"
    assert C_trap.d_formula == "Trapezoidal"
    assert_allclose(C_trap(z), C_tust(z), rtol=1e-12, atol=1e-12)

    # ForwardEuler analytical check: 1/s -> Ts / (z - 1)
    C_fe = ct.pid(Kp, Ki, Kd, Tf, dt=Ts, i_formula="ForwardEuler", d_formula="ForwardEuler")
    inv_s_fe = Ts / (z - 1.0)
    expected_fe = Kp + Ki * inv_s_fe + Kd / (Tf + inv_s_fe)
    assert_allclose(C_fe(z), expected_fe, rtol=1e-12, atol=1e-12)

    # BackwardEuler analytical check: 1/s -> Ts * z / (z - 1)
    C_be = ct.pid(Kp, Ki, Kd, Tf, dt=Ts, i_formula="BackwardEuler", d_formula="BackwardEuler")
    inv_s_be = (Ts * z) / (z - 1.0)
    expected_be = Kp + Ki * inv_s_be + Kd / (Tf + inv_s_be)
    assert_allclose(C_be(z), expected_be, rtol=1e-12, atol=1e-12)

    # Mixed formulas (case-insensitive)
    C_mix = ct.pid(Kp, Ki, Kd, Tf, dt=Ts, i_formula="forwardeuler", d_formula="backwardeuler")
    expected_mix = Kp + Ki * inv_s_fe + Kd / (Tf + inv_s_be)
    assert_allclose(C_mix(z), expected_mix, rtol=1e-12, atol=1e-12)


def test_pid_closed_loop_and_validation():
    s = ct.tf("s")
    G = 1.0 / (s * (s + 2.0))
    C = ct.pid(4.0, 2.0, 1.0, 0.05)
    cl = ct.feedback(C * G, 1)
    assert np.all(np.real(cl.poles()) < 0.0)
    t, y = ct.step_response(cl, T=np.linspace(0, 10, 100))
    assert_allclose(y[-1], 1.0, atol=0.02)

    with pytest.raises(ValueError, match="Tf"):
        ct.pid(1.0, 0.0, 1.0, Tf=-0.1)
    with pytest.raises(ValueError, match="dt"):
        ct.pid(1.0, 0.0, 0.0, dt=-0.1)
    with pytest.raises(ValueError, match="Unknown"):
        ct.pid(1.0, 1.0, 0.0, dt=0.1, i_formula="invalid")


# ---------------------------------------------------------------------------
# pidstd tests
# ---------------------------------------------------------------------------

def test_pidstd_continuous_and_discrete():
    Kp, Ti, Td, N = 2.0, 0.5, 0.2, 10.0
    C = ct.pidstd(Kp, Ti, Td, N)
    assert isinstance(C, ct.PID)
    assert_allclose(C.Kp, 2.0)
    assert_allclose(C.Ki, 4.0)
    assert_allclose(C.Kd, 0.4)
    assert_allclose(C.Tf, 0.02)
    assert_allclose(C.Ti, Ti)
    assert_allclose(C.Td, Td)
    assert_allclose(C.N, N)

    w = np.logspace(-2, 2, 40)
    s = 1j * w
    expected = Kp * (1.0 + 1.0 / (Ti * s) + (Td * s) / ((Td / N) * s + 1.0))
    assert_allclose(C(s), expected, rtol=1e-12, atol=1e-12)

    # Discrete pidstd vs discrete pid
    Ts = 0.05
    Cd_std = ct.pidstd(Kp, Ti, Td, N, dt=Ts, i_formula="Trapezoidal", d_formula="Trapezoidal")
    Cd_par = ct.pid(2.0, 4.0, 0.4, 0.02, dt=Ts, i_formula="Trapezoidal", d_formula="Trapezoidal")
    z = np.exp(1j * np.linspace(0.1, np.pi / Ts * 0.8, 30) * Ts)
    assert_allclose(Cd_std(z), Cd_par(z), rtol=1e-12, atol=1e-12)

    # Default pidstd (pure P)
    C_p = ct.pidstd(3.0)
    assert_allclose(C_p(1j * w), 3.0)

    with pytest.raises(ValueError, match="Ti"):
        ct.pidstd(1.0, Ti=0.0)
    with pytest.raises(ValueError, match="Td"):
        ct.pidstd(1.0, Td=-1.0)
    with pytest.raises(ValueError, match="N"):
        ct.pidstd(1.0, Td=0.1, N=0.0)


# ---------------------------------------------------------------------------
# pid2 (2-DOF PID) tests
# ---------------------------------------------------------------------------

def test_pid2_freqresp_and_step():
    Kp, Ki, Kd, Tf = 4.0, 3.0, 1.0, 0.05
    b, c = 0.3, 0.0
    C2 = ct.pid2(Kp, Ki, Kd, Tf, b=b, c=c)
    assert C2.ninputs == 2
    assert C2.noutputs == 1
    assert list(C2.input_labels) == ["r", "y"]
    assert list(C2.output_labels) == ["u"]

    w = np.logspace(-2, 2, 40)
    s = 1j * w
    Cr_expected = b * Kp + Ki / s + (c * Kd * s) / (Tf * s + 1.0)
    Cy_expected = Kp + Ki / s + (Kd * s) / (Tf * s + 1.0)
    resp = C2(s)  # shape (1, 2, N)
    assert_allclose(resp[0, 0, :], Cr_expected, rtol=1e-12, atol=1e-12)
    assert_allclose(resp[0, 1, :], -Cy_expected, rtol=1e-12, atol=1e-12)

    # b=1, c=1 matches 1-DOF pid
    C1 = ct.pid(Kp, Ki, Kd, Tf)
    C2_1dof = ct.pid2(Kp, Ki, Kd, Tf, b=1.0, c=1.0)
    assert_allclose(C2_1dof(s)[0, 0, :], C1(s), rtol=1e-12)
    assert_allclose(C2_1dof(s)[0, 1, :], -C1(s), rtol=1e-12)

    # 2-DOF setpoint weighting reduces step overshoot
    s_tf = ct.tf("s")
    G = 1.0 / (s_tf**2 + s_tf + 1.0)
    T_1dof = ct.feedback(G, -C2_1dof[0, 1]) * C2_1dof[0, 0]
    T_2dof = ct.feedback(G, -C2[0, 1]) * C2[0, 0]
    t = np.linspace(0, 15, 300)
    _, y1 = ct.step_response(T_1dof, t)
    _, y2 = ct.step_response(T_2dof, t)
    assert np.max(y2) < np.max(y1)
    assert_allclose(y2[-1], 1.0, atol=0.02)

    # Discrete pid2
    Ts = 0.05
    C2d = ct.pid2(Kp, Ki, Kd, Tf, b=0.5, c=0.2, dt=Ts, i_formula="Trapezoidal", d_formula="Trapezoidal")
    Crd = ct.pid(0.5 * Kp, Ki, 0.2 * Kd, Tf, dt=Ts, i_formula="Trapezoidal", d_formula="Trapezoidal")
    Cyd = ct.pid(Kp, Ki, Kd, Tf, dt=Ts, i_formula="Trapezoidal", d_formula="Trapezoidal")
    z = np.exp(1j * np.linspace(0.1, np.pi / Ts * 0.8, 30) * Ts)
    respd = C2d(z)
    assert_allclose(respd[0, 0, :], Crd(z), rtol=1e-12)
    assert_allclose(respd[0, 1, :], -Cyd(z), rtol=1e-12)


# ---------------------------------------------------------------------------
# pidtune tests
# ---------------------------------------------------------------------------

def test_pidtune_second_order_pid_spec():
    s = ct.tf("s")
    G = 1.0 / (s**2 + 2.0 * s + 1.0)
    C = ct.pidtune(G, "PID", wc=5.0, phase_margin=60.0)
    assert isinstance(C, ct.PID)
    assert_allclose(C.Tf, 1.0 / (10.0 * 5.0))

    _, pm, _, wcp = ct.margin(C * G)
    assert abs(pm - 60.0) <= 2.0
    assert_allclose(wcp, 5.0, rtol=1e-3)
    assert np.all(np.real(ct.feedback(C * G, 1).poles()) < 0.0)


@pytest.mark.parametrize("ctype", ["P", "I", "pi", "PD", "pidf"])
def test_pidtune_all_types_and_auto_wc(ctype):
    s = ct.tf("s")
    G = 2.0 / ((s + 1.0) * (s + 3.0))
    C = ct.pidtune(G, ctype, wc=None, phase_margin=60.0)
    assert isinstance(C, ct.PID)

    _, pm, _, wcp = ct.margin(C * G)
    assert pm > 45.0
    assert np.isfinite(wcp) and wcp > 0.0
    assert np.all(np.real(ct.feedback(C * G, 1).poles()) < 0.0)


def test_pidtune_explicit_wc_pi_pd():
    s = ct.tf("s")
    G1 = 1.0 / (s + 1.0)
    C_pi = ct.pidtune(G1, "PI", wc=2.0, phase_margin=65.0)
    _, pm_pi, _, wcp_pi = ct.margin(C_pi * G1)
    assert_allclose(pm_pi, 65.0, atol=0.5)
    assert_allclose(wcp_pi, 2.0, rtol=1e-3)

    G2 = 1.0 / (s * (s + 2.0))
    C_pd = ct.pidtune(G2, "PD", wc=3.0, phase_margin=60.0)
    _, pm_pd, _, wcp_pd = ct.margin(C_pd * G2)
    assert_allclose(pm_pd, 60.0, atol=0.5)
    assert_allclose(wcp_pd, 3.0, rtol=1e-3)


def test_pidtune_discrete_and_negative_gain_and_errors():
    s = ct.tf("s")
    Gd = ct.c2d(1.0 / (s**2 + 2.0 * s + 1.0), 0.05, method="zoh")
    Cd = ct.pidtune(Gd, "PID", wc=3.0, phase_margin=55.0)
    assert Cd.dt == 0.05
    _, pm_d, _, wcp_d = ct.margin(Cd * Gd)
    assert_allclose(pm_d, 55.0, atol=2.0)
    assert_allclose(wcp_d, 3.0, rtol=1e-2)
    assert np.all(np.abs(ct.feedback(Cd * Gd, 1).poles()) < 1.0)

    # Negative DC gain plant
    G_neg = -1.0 / (s + 2.0)
    C_neg = ct.pidtune(G_neg, "PI", wc=2.0, phase_margin=60.0)
    assert C_neg.Kp < 0.0
    assert C_neg.Ki < 0.0
    _, pm_n, _, wcp_n = ct.margin(C_neg * G_neg)
    assert_allclose(pm_n, 60.0, atol=0.5)
    assert_allclose(wcp_n, 2.0, rtol=1e-3)

    # Error handling
    mimo = ct.ss([[-1.0, 0.0], [0.0, -2.0]], np.eye(2), np.eye(2), np.zeros((2, 2)))
    with pytest.raises(ct.ControlMIMONotImplemented):
        ct.pidtune(mimo)
    with pytest.raises(ValueError, match="Unknown controller_type"):
        ct.pidtune(G_neg, "INVALID")
    with pytest.raises(ValueError, match="wc"):
        ct.pidtune(Gd, "PI", wc=np.pi / 0.05 + 1.0)
