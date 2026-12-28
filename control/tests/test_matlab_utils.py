"""Tests for Workstream 1 utilities: prescale, stabsep, and allmargin."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

import control as ct


# ---------------------------------------------------------------------------
# prescale tests
# ---------------------------------------------------------------------------

def test_prescale_siso_poorly_scaled():
    A = np.array([[-1.0, 1e6], [1e-6, -2.0]])
    B = np.array([[1e6], [1e-6]])
    C = np.array([[1e-6, 1e6]])
    D = np.array([[0.5]])
    sys = ct.ss(A, B, C, D)

    sys_s, info = ct.prescale(sys)
    d = info["T_diag"]
    T = np.diag(d)
    T_inv = np.diag(1.0 / d)

    # Exact powers of 2 -> mantissa from frexp is 0.5
    mantissa, _ = np.frexp(d)
    assert_allclose(mantissa, 0.5)

    # Similarity transformation identity
    assert_allclose(sys_s.A, T_inv @ A @ T, rtol=1e-14, atol=1e-14)
    assert_allclose(sys_s.B, T_inv @ B, rtol=1e-14, atol=1e-14)
    assert_allclose(sys_s.C, C @ T, rtol=1e-14, atol=1e-14)
    assert_allclose(sys_s.D, D, rtol=1e-14, atol=1e-14)

    # Frequency response preserved within 1e-12
    w = np.logspace(-3, 3, 100)
    assert_allclose(sys_s(1j * w), sys(1j * w), rtol=1e-12, atol=1e-12)

    # Condition number of A and block matrix [A, B; C, 0] improves
    M_before = np.block([[A, B], [C, np.zeros((1, 1))]])
    M_after = np.block([[sys_s.A, sys_s.B], [sys_s.C, np.zeros((1, 1))]])
    assert np.linalg.cond(sys_s.A) < np.linalg.cond(sys.A)
    assert np.linalg.cond(M_after) < np.linalg.cond(M_before)
    assert np.linalg.cond(M_after) < 100.0

    # Also verify with unit B, C and poorly scaled A
    sys_u = ct.ss(A, [[1.0], [1.0]], [[1.0, 1.0]], [[0.0]])
    sys_us, _ = ct.prescale(sys_u)
    assert np.linalg.cond(sys_us.A) < np.linalg.cond(sys_u.A)
    assert_allclose(sys_us(1j * w), sys_u(1j * w), rtol=1e-12, atol=1e-12)


def test_prescale_mimo_and_discrete():
    # Non-square 2-input, 3-output poorly scaled discrete-time system
    A = np.array([
        [0.4, 1e6, 0.0],
        [1e-6, 0.3, 1e5],
        [0.0, 1e-5, -0.2],
    ])
    B = np.array([[1e-4, 0.0], [1.0, 1e4], [1e-5, 1.0]])
    C = np.array([
        [1e4, 1e-3, 0.0],
        [0.0, 1.0, 1e4],
        [1e2, 0.0, 1e-2],
    ])
    D = np.zeros((3, 2))
    sys = ct.ss(A, B, C, D, dt=0.05)

    sys_s, info = ct.prescale(sys)
    assert sys_s.dt == 0.05
    assert info["T_diag"].shape == (3,)
    assert np.all(np.frexp(info["T_diag"])[0] == 0.5)

    M_before = np.block([[A, B], [C, np.zeros((3, 2))]])
    M_after = np.block([[sys_s.A, sys_s.B], [sys_s.C, np.zeros((3, 2))]])
    assert np.linalg.cond(M_after) < np.linalg.cond(M_before)

    w = np.linspace(0.01, np.pi / 0.05 * 0.9, 50)
    z = np.exp(1j * w * 0.05)
    assert_allclose(sys_s(z), sys(z), rtol=1e-12, atol=1e-12)


def test_prescale_static_system():
    sys = ct.ss([], [], [], [[1.0, 2.0], [3.0, 4.0]])
    sys_s, info = ct.prescale(sys)
    assert sys_s.nstates == 0
    assert info["T_diag"].shape == (0,)
    assert_allclose(sys_s.D, sys.D)


# ---------------------------------------------------------------------------
# stabsep tests
# ---------------------------------------------------------------------------

def test_stabsep_mixed_continuous():
    # 2 stable poles (-1, -3), 1 integrator (0), 1 unstable pole (+2)
    A_diag = np.diag([-1.0, -3.0, 0.0, 2.0])
    # Similarity transform so A is coupled (non-diagonal)
    Q, _ = np.linalg.qr(np.array([
        [1.0, 2.0, -1.0, 0.5],
        [0.5, -1.0, 1.5, 1.0],
        [-1.0, 0.5, 2.0, -1.0],
        [1.5, 1.0, -0.5, 2.0],
    ]))
    A = Q @ A_diag @ Q.T
    B = np.array([[1.0], [2.0], [-1.0], [0.5]])
    C = np.array([[0.5, -1.0, 1.5, 2.0]])
    D = np.array([[0.25]])
    G = ct.ss(A, B, C, D)

    G_s, G_u = ct.stabsep(G, rtol=1e-8)

    assert G_s.nstates == 2
    assert G_u.nstates == 2
    assert np.all(np.real(G_s.poles()) < -1e-8)
    assert np.all(np.real(G_u.poles()) >= -1e-8)
    assert_allclose(G_u.D, 0.0, atol=1e-15)
    assert_allclose(G_s.D, D, atol=1e-15)

    # Check frequency response G_s(jw) + G_u(jw) == G(jw)
    w = np.logspace(-2, 2, 100)
    resp_sum = G_s(1j * w) + G_u(1j * w)
    resp_ref = G(1j * w)
    assert_allclose(resp_sum, resp_ref, rtol=1e-10, atol=1e-10)


def test_stabsep_discrete_time():
    # Discrete poles: 2 strictly inside unit circle (0.3, -0.5),
    # 1 on unit circle (1.0), 1 outside (1.5)
    A_diag = np.diag([0.3, -0.5, 1.0, 1.5])
    T = np.array([
        [1.0, 0.2, -0.3, 0.1],
        [0.0, 1.0, 0.4, -0.2],
        [0.2, -0.1, 1.0, 0.3],
        [-0.1, 0.3, 0.0, 1.0],
    ])
    A = T @ A_diag @ np.linalg.inv(T)
    B = np.array([[1.0, 0.5], [-0.5, 1.0], [0.2, -0.3], [1.0, 1.0]])
    C = np.array([[1.0, 0.0, -0.5, 0.2], [0.3, 1.0, 0.2, -0.4]])
    D = np.array([[0.1, 0.0], [0.0, -0.2]])
    G = ct.ss(A, B, C, D, dt=0.1)

    G_s, G_u = ct.stabsep(G, rtol=1e-8)

    assert G_s.dt == 0.1
    assert G_u.dt == 0.1
    assert G_s.nstates == 2
    assert G_u.nstates == 2
    assert np.all(np.abs(G_s.poles()) < 1.0 - 1e-8)
    assert np.all(np.abs(G_u.poles()) >= 1.0 - 1e-8)
    assert_allclose(G_u.D, 0.0, atol=1e-15)

    w = np.linspace(0.05, np.pi / 0.1 * 0.9, 60)
    z = np.exp(1j * w * 0.1)
    assert_allclose(G_s(z) + G_u(z), G(z), rtol=1e-10, atol=1e-10)


def test_stabsep_edge_cases():
    # All stable
    G_stable = ct.ss([[-1.0, 0.2], [0.0, -2.0]], [[1.0], [1.0]], [[1.0, 2.0]], [[0.5]])
    Gs, Gu = ct.stabsep(G_stable)
    assert Gs.nstates == 2
    assert Gu.nstates == 0
    assert_allclose(Gu.D, 0.0)

    # All unstable
    G_unstab = ct.ss([[1.0, 0.1], [0.0, 2.0]], [[1.0], [1.0]], [[1.0, 2.0]], [[0.5]])
    Gs, Gu = ct.stabsep(G_unstab)
    assert Gs.nstates == 0
    assert Gu.nstates == 2
    assert_allclose(Gs.D, [[0.5]])
    assert_allclose(Gu.D, 0.0)

    # Static system
    G_static = ct.ss([], [], [], [[3.0]])
    Gs, Gu = ct.stabsep(G_static)
    assert Gs.nstates == 0 and Gu.nstates == 0
    assert_allclose(Gs.D, [[3.0]])
    assert_allclose(Gu.D, [[0.0]])

    with pytest.raises(ValueError, match="non-negative"):
        ct.stabsep(G_stable, rtol=-1e-3)


# ---------------------------------------------------------------------------
# allmargin tests
# ---------------------------------------------------------------------------

def test_allmargin_resonant_three_crossings():
    s = ct.tf("s")
    L = (
        (8.75 * (4 * s**2 + 0.4 * s + 1))
        / ((100 * s + 1) * (s**2 + 0.22 * s + 1))
        / (s**2 / 10.0**2 + 2 * 0.04 * s / 10.0 + 1)
    )

    res = ct.allmargin(L)
    assert isinstance(res, ct.AllMarginResult)
    assert res.stable is True

    # 3 gain crossings and 1 phase crossing
    assert res.pm_frequency.size == 3
    assert res.phase_margin.size == 3
    assert res.gm_frequency.size == 1
    assert res.gain_margin.size == 1
    assert_allclose(res.dm_frequency, res.pm_frequency)

    gm_ref, pm_ref, _, wcg_ref, wcp_ref, _ = ct.stability_margins(L, returnall=True)
    assert_allclose(res.gm_frequency, wcg_ref, rtol=1e-6)
    assert_allclose(res.gain_margin, gm_ref, rtol=1e-6)
    assert_allclose(res.pm_frequency, wcp_ref, rtol=1e-6)
    assert_allclose(res.phase_margin, pm_ref, rtol=1e-5)


def test_allmargin_stable_and_unstable_flags():
    # Stable closed-loop: L(s) = 1 / (s + 1)^3 -> GM = 8 at w = sqrt(3)
    L_stable = ct.tf([1.0], [1.0, 3.0, 3.0, 1.0])
    res_s = ct.allmargin(L_stable)
    assert res_s.stable is True
    assert_allclose(res_s.gm_frequency, [np.sqrt(3.0)], rtol=1e-6)
    assert_allclose(res_s.gain_margin, [8.0], rtol=1e-6)
    assert res_s.pm_frequency.size == 0

    # Unstable closed-loop: L(s) = 9 / (s + 1)^3 -> GM = 8/9 < 1, PM < 0
    L_unstable = 9.0 * L_stable
    res_u = ct.allmargin(L_unstable)
    assert res_u.stable is False
    assert_allclose(res_u.gm_frequency, [np.sqrt(3.0)], rtol=1e-6)
    assert_allclose(res_u.gain_margin, [8.0 / 9.0], rtol=1e-6)
    assert res_u.pm_frequency.size == 1
    assert res_u.phase_margin[0] < 0.0
    assert res_u.delay_margin[0] < 0.0


def test_allmargin_delay_multiple_phase_crossings():
    # Pure input delay causes multiple -180 deg crossings
    L = ct.tf([2.0], [1.0, 1.0], input_delay=0.5)
    res = ct.allmargin(L)
    assert res.stable is True
    assert res.gm_frequency.size >= 3
    assert res.pm_frequency.size == 1
    assert_allclose(res.pm_frequency, [np.sqrt(3.0)], rtol=1e-6)
    expected_pm = 180.0 - np.degrees(np.arctan(np.sqrt(3.0)) + 0.5 * np.sqrt(3.0))
    assert_allclose(res.phase_margin, [expected_pm], rtol=1e-6)
    assert_allclose(res.delay_margin, np.deg2rad(res.phase_margin) / res.pm_frequency, rtol=1e-6)


def test_allmargin_discrete_and_no_crossings():
    # First-order continuous system: no gain or phase crossings
    L_no_cross = ct.tf([0.5], [1.0, 1.0])
    res0 = ct.allmargin(L_no_cross)
    assert res0.stable is True
    assert res0.gain_margin.size == 0
    assert res0.phase_margin.size == 0
    assert res0.delay_margin.size == 0

    # Discrete-time system with known crossing
    Lc = ct.tf([2.0], [1.0, 2.0, 1.0])
    Ld = ct.c2d(Lc, 0.2, method="zoh")
    res_d = ct.allmargin(Ld)
    assert res_d.stable is True
    assert res_d.pm_frequency.size == 1
    assert_allclose(res_d.delay_margin, np.deg2rad(res_d.phase_margin) / (res_d.pm_frequency * 0.2))


def test_allmargin_frd_and_mimo_error():
    L = ct.tf([2.0], [1.0, 3.0, 3.0, 1.0])
    omega = np.logspace(-2, 2, 500)
    frd_sys = ct.frd(L, omega, smooth=True)
    res_frd = ct.allmargin(frd_sys)
    assert res_frd.stable is None
    assert_allclose(res_frd.gm_frequency, [np.sqrt(3.0)], rtol=1e-3)
    assert_allclose(res_frd.gain_margin, [4.0], rtol=1e-3)

    mimo = ct.ss([[-1.0, 0.0], [0.0, -2.0]], np.eye(2), np.eye(2), np.zeros((2, 2)))
    with pytest.raises(ct.ControlMIMONotImplemented):
        ct.allmargin(mimo)
