"""Tests for Workstream 4: dss, passive_index/is_passive, thiran, and frdfun."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

import control as ct


# ---------------------------------------------------------------------------
# DescriptorStateSpace (dss) tests
# ---------------------------------------------------------------------------

def test_dss_mechanical_invertible_E():
    # Mass-damper-spring: m*q'' + c*q' + k*q = u, y = q
    m, c, k = 2.0, 3.0, 5.0
    E = np.array([[1.0, 0.0], [0.0, m]])
    A = np.array([[0.0, 1.0], [-k, -c]])
    B = np.array([[0.0], [1.0]])
    C = np.array([[1.0, 0.0]])
    D = np.array([[0.0]])

    G_dss = ct.dss(A, B, C, D, E)
    assert isinstance(G_dss, ct.DescriptorStateSpace)
    G_ss = G_dss.to_ss()
    assert isinstance(G_ss, ct.StateSpace)

    assert_allclose(np.sort_complex(G_dss.poles()), np.sort_complex(G_ss.poles()), rtol=1e-12)
    w = np.logspace(-2, 2, 50)
    assert_allclose(G_dss(1j * w), G_ss(1j * w), rtol=1e-12, atol=1e-12)
    assert_allclose(G_dss.dcgain(), 1.0 / k, rtol=1e-12)


def test_dss_singular_E_poles_and_freqresp():
    # Index-1 DAE:
    # x1' = -2*x1 + x2 + u
    # 0   = x1 - x2 + u  => x2 = x1 + u  => x1' = -x1 + 2u, y = x2 = x1 + u
    # Analytical G(s) = (s + 3) / (s + 1) = 1 + 2 / (s + 1), single finite pole at -1
    E = np.array([[1.0, 0.0], [0.0, 0.0]])
    A = np.array([[-2.0, 1.0], [1.0, -1.0]])
    B = np.array([[1.0], [1.0]])
    C = np.array([[0.0, 1.0]])
    D = np.array([[0.0]])

    G = ct.dss(A, B, C, D, E)
    poles = G.poles()
    assert poles.size == 1
    assert_allclose(poles, [-1.0 + 0j], atol=1e-12)

    w = np.logspace(-2, 2, 40)
    s = 1j * w
    expected = (s + 3.0) / (s + 1.0)
    assert_allclose(G(s), expected, rtol=1e-12, atol=1e-12)
    assert_allclose(G.dcgain(), 3.0, rtol=1e-12)

    with pytest.raises(ValueError, match="singular"):
        G.to_ss()


def test_dss_mimo_interconnections_with_singular_E():
    # 2x2 descriptor system with singular E (1 algebraic state)
    E1 = np.diag([1.0, 2.0, 0.0])
    A1 = np.array([
        [-1.0, 0.2, 0.5],
        [0.0, -2.0, 0.3],
        [1.0, -1.0, -1.0],
    ])
    B1 = np.array([[1.0, 0.0], [0.5, 1.0], [0.2, -0.4]])
    C1 = np.array([[1.0, 0.0, 0.5], [0.0, 1.0, -0.5]])
    D1 = np.array([[0.1, 0.0], [0.0, 0.2]])
    G1 = ct.dss(A1, B1, C1, D1, E1)

    # Second 2x2 descriptor system with singular E
    E2 = np.diag([1.0, 0.0])
    A2 = np.array([[-3.0, 1.0], [0.5, -1.0]])
    B2 = np.array([[1.0, 0.2], [0.3, 1.0]])
    C2 = np.array([[0.8, 0.4], [-0.2, 1.0]])
    D2 = np.zeros((2, 2))
    G2 = ct.dss(A2, B2, C2, D2, E2)

    w = np.logspace(-2, 2, 25)
    s = 1j * w
    H1 = G1(s)
    H2 = G2(s)

    # Parallel
    G_par = ct.parallel(G1, G2)
    assert isinstance(G_par, ct.DescriptorStateSpace)
    assert_allclose(G_par(s), H1 + H2, rtol=1e-12, atol=1e-12)

    # Series: ct.series(G1, G2) == G2 * G1
    G_ser = ct.series(G1, G2)
    assert isinstance(G_ser, ct.DescriptorStateSpace)
    H_ser_ref = np.einsum("ijk,jmk->imk", H2, H1)
    assert_allclose(G_ser(s), H_ser_ref, rtol=1e-12, atol=1e-12)

    # Feedback: ct.feedback(G1, G2)
    G_fb = ct.feedback(G1, G2)
    assert isinstance(G_fb, ct.DescriptorStateSpace)
    H_fb_ref = np.empty_like(H1)
    for k in range(w.size):
        H_fb_ref[:, :, k] = np.linalg.solve(
            np.eye(2) + H1[:, :, k] @ H2[:, :, k], H1[:, :, k]
        )
    assert_allclose(G_fb(s), H_fb_ref, rtol=1e-11, atol=1e-11)

    # Mixed StateSpace + DescriptorStateSpace
    ss_blk = ct.ss([[-1.0, 0.0], [0.0, -2.0]], np.eye(2), np.eye(2), np.zeros((2, 2)))
    G_mix = ss_blk * G1
    assert isinstance(G_mix, ct.DescriptorStateSpace)
    assert_allclose(G_mix(s), np.einsum("ijk,jmk->imk", ss_blk(s), H1), rtol=1e-12)


def test_dss_discrete_and_singular_feedback():
    # Discrete descriptor system
    E = np.array([[2.0, 0.0], [0.0, 0.0]])
    A = np.array([[1.0, 0.2], [0.5, -1.0]])
    B = np.array([[1.0], [0.5]])
    C = np.array([[1.0, 1.0]])
    D = np.array([[0.0]])
    Gd = ct.dss(A, B, C, D, E, dt=0.1)
    assert Gd.dt == 0.1
    assert_allclose(Gd.poles(), [0.55 + 0j], atol=1e-12)

    # Singular algebraic loop in feedback (1 + D1*D2 == 0):
    # G1 = 1/(s+1) + 1 (D1=1), G2 = 1 (D2=1), sign=-1 => 1 + 1*1 != 0,
    # test positive feedback sign=+1 with D1=1, D2=1 => M = 1 - 1 = 0!
    G1 = ct.dss([[-1.0]], [[1.0]], [[1.0]], [[1.0]], [[1.0]])
    G2 = ct.dss(np.zeros((0, 0)), np.zeros((0, 1)), np.zeros((1, 0)), [[1.0]], np.zeros((0, 0)))
    G_sing = G1.feedback(G2, sign=1)
    # Closed loop of (1/(s+1) + 1) with positive unity feedback:
    # (1 + 1/(s+1)) / (1 - (1 + 1/(s+1))) = -(s+2)
    w = np.logspace(-1, 1, 20)
    assert_allclose(G_sing(1j * w), -(1j * w + 2.0), rtol=1e-11)


# ---------------------------------------------------------------------------
# passive_index and is_passive tests
# ---------------------------------------------------------------------------

def test_passive_index_and_is_passive_continuous():
    s = ct.tf("s")

    # 1/(s+1): nu = 0, passive
    G1 = 1.0 / (s + 1.0)
    assert_allclose(ct.passive_index(G1), 0.0, atol=1e-6)
    assert ct.is_passive(G1) is True

    # 1/(s+1) + 0.5: strictly input-feedforward passive, nu = 0.5
    G2 = 1.0 / (s + 1.0) + 0.5
    assert_allclose(ct.passive_index(G2), 0.5, rtol=1e-6, atol=1e-6)
    assert ct.is_passive(G2) is True

    # 1/(s+1)^2: minimum real part is -0.125 at w = sqrt(3) -> not passive
    G3 = 1.0 / (s + 1.0) ** 2
    assert_allclose(ct.passive_index(G3), -0.125, rtol=1e-6, atol=1e-6)
    assert ct.is_passive(G3) is False

    # (1 - s)/(1 + s): all-pass non-minimum phase, nu = -1.0 -> not passive
    G4 = (1.0 - s) / (1.0 + s)
    assert_allclose(ct.passive_index(G4), -1.0, rtol=1e-6, atol=1e-6)
    assert ct.is_passive(G4) is False

    # Integrator 1/s is passive, whereas -1/s is not passive
    assert ct.is_passive(1.0 / s) is True
    assert ct.is_passive(-1.0 / s) is False

    # Unstable system with positive Re(G(jw)) = 1/(w^2 + 1) > 0: NOT passive!
    G_unstab = -1.0 / (s - 1.0)
    assert ct.passive_index(G_unstab) >= 0.0
    assert ct.is_passive(G_unstab) is False


def test_passive_index_mimo_discrete_and_frd():
    # 2x2 passive MIMO continuous system: diagonal + small skew coupling + D = 0.2*I
    A = np.diag([-1.0, -2.0])
    B = np.eye(2)
    C = np.array([[1.0, 0.2], [-0.2, 1.0]])
    D = 0.2 * np.eye(2)
    G = ct.ss(A, B, C, D)
    nu = ct.passive_index(G)
    assert nu > 0.1
    assert ct.is_passive(G) is True

    # Bilinear (Tustin) discretization preserves passivity
    Gd = ct.c2d(G, 0.1, method="tustin")
    assert ct.passive_index(Gd) > 0.1
    assert ct.is_passive(Gd) is True

    # FRD passivity check
    omega = np.logspace(-2, 2, 200)
    F = ct.frd(G, omega)
    assert ct.passive_index(F) > 0.1
    assert ct.is_passive(F) is True

    # Non-square system raises ControlDimension
    G_rect = ct.ss([[-1.0]], [[1.0, 1.0]], [[1.0]], [[0.0, 0.0]])
    with pytest.raises(ct.ControlDimension):
        ct.passive_index(G_rect)
    with pytest.raises(ct.ControlDimension):
        ct.is_passive(G_rect)


# ---------------------------------------------------------------------------
# thiran tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("tau, Ts, expected_order", [
    (0.0, 0.1, 0),
    (0.04, 0.1, 1),
    (0.14, 0.1, 2),
    (0.25, 0.1, 3),
    (0.30, 0.1, 3),
])
def test_thiran_allpass_and_group_delay(tau, Ts, expected_order):
    H = ct.thiran(tau, Ts)
    assert isinstance(H, ct.TransferFunction)
    assert H.dt == Ts
    assert len(H.den[0][0]) - 1 == expected_order

    # All poles strictly inside unit circle
    poles = H.poles()
    if poles.size:
        assert np.all(np.abs(poles) < 1.0)

    # Exact unit magnitude across all frequencies up to Nyquist
    w = np.linspace(1e-4, np.pi / Ts, 200)
    z = np.exp(1j * w * Ts)
    resp = H(z)
    assert_allclose(np.abs(resp), 1.0, rtol=1e-12, atol=1e-12)

    # Low-frequency group delay matches tau
    w_low = 1e-3 / Ts
    phase_low = np.angle(H(np.exp(1j * w_low * Ts)))
    gd_dc = -phase_low / w_low
    assert_allclose(gd_dc, tau, rtol=1e-4, atol=1e-5)


def test_thiran_errors():
    with pytest.raises(ValueError, match="tau"):
        ct.thiran(-0.1, 0.1)
    with pytest.raises(ValueError, match="Ts"):
        ct.thiran(0.1, 0.0)


# ---------------------------------------------------------------------------
# frdfun tests
# ---------------------------------------------------------------------------

def test_frdfun_mimo_operations():
    G = ct.ss([[-1.0, 0.2], [0.0, -2.0]], np.eye(2), np.eye(2), 0.1 * np.eye(2))
    omega = np.logspace(-2, 2, 30)
    F = ct.frd(G, omega, smooth=True)

    # Matrix inverse
    F_inv = ct.frdfun(np.linalg.inv, F)
    assert isinstance(F_inv, ct.FrequencyResponseData)
    assert F_inv.shape == (2, 2)
    assert_allclose(F_inv.omega, omega)
    for k in range(omega.size):
        assert_allclose(F_inv.frdata[:, :, k], np.linalg.inv(F.frdata[:, :, k]), rtol=1e-12)

    # Singular values (1D output -> (2, 1) FRD)
    F_sv = ct.frdfun(np.linalg.svdvals, F)
    assert F_sv.shape == (2, 1)
    for k in range(omega.size):
        assert_allclose(F_sv.frdata[:, 0, k], np.linalg.svdvals(F.frdata[:, :, k]), rtol=1e-12)

    # Determinant (scalar output -> (1, 1) FRD)
    F_det = ct.frdfun(np.linalg.det, F)
    assert F_det.shape == (1, 1)
    for k in range(omega.size):
        assert_allclose(F_det.frdata[0, 0, k], np.linalg.det(F.frdata[:, :, k]), rtol=1e-12)

    with pytest.raises(TypeError):
        ct.frdfun(np.linalg.inv, G)
    with pytest.raises(TypeError):
        ct.frdfun("not_callable", F)
