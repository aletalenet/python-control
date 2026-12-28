"""Tests for AnalysisPoint and loop introspection functions."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

import control as ct


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_siso_loop(sign=-1, dt=0):
    A_g = np.array([[-1.0, 0.5], [0.0, -2.0]]) if dt == 0 else np.array([[0.6, 0.1], [0.0, 0.4]])
    G = ct.ss(A_g, [[1.0], [0.5]], [[1.0, -0.5]], [[0.0]], dt=dt, name="G")
    A_k = np.array([[-0.5]]) if dt == 0 else np.array([[0.8]])
    K = ct.ss(A_k, [[1.0]], [[2.0]], [[1.5]], dt=dt, name="K")

    sumblk = ct.summing_junction(
        inputs=["r", "y" if sign == 1 else "-y"], output="e", name="sum", dt=dt
    )
    ap_u = ct.AnalysisPoint("u_plant", n=1, dt=dt)
    ap_y = ct.AnalysisPoint("y_plant", n=1, dt=dt)

    T_cl = ct.interconnect(
        [G, K, sumblk, ap_u, ap_y],
        connections=[
            ["K.u", "sum.e"],
            ["u_plant.u", "K.y"],
            ["G.u", "u_plant.y"],
            ["y_plant.u", "G.y"],
            ["sum.y", "y_plant.y"],
        ],
        inplist=["sum.r"],
        outlist=["y_plant.y"],
        inputs="r",
        outputs="y",
    )
    return G, K, T_cl


def _build_mimo_loop(dt=0):
    if dt == 0:
        A_g = np.array([[-1.0, 0.3, 0.0], [0.0, -2.0, 0.4], [-0.2, 0.0, -3.0]])
        A_k = np.array([[-0.5, 0.1], [0.0, -1.5]])
    else:
        A_g = np.array([[0.6, 0.1, 0.0], [0.0, 0.5, 0.1], [-0.1, 0.0, 0.4]])
        A_k = np.array([[0.7, 0.05], [0.0, 0.6]])

    B_g = np.array([[1.0, 0.2], [0.0, 1.0], [0.5, -0.3]])
    C_g = np.array([[1.0, 0.4, 0.0], [-0.2, 0.5, 1.0]])
    G = ct.ss(A_g, B_g, C_g, np.zeros((2, 2)), dt=dt, name="G")

    B_k = np.array([[1.2, -0.4], [0.3, 0.9]])
    C_k = np.array([[0.8, 0.2], [-0.5, 1.1]])
    D_k = np.array([[0.5, 0.1], [0.0, 0.4]])
    K = ct.ss(A_k, B_k, C_k, D_k, dt=dt, name="K")

    sumblk = ct.summing_junction(
        inputs=["r", "-y"], output="e", dimension=2, name="sum", dt=dt
    )
    ap_u = ct.AnalysisPoint("u_plant", n=2, dt=dt)
    ap_y = ct.AnalysisPoint("y_plant", n=2, dt=dt)

    T_cl = ct.interconnect(
        [G, K, sumblk, ap_u, ap_y],
        connections=[
            ["K.u", "sum.e"],
            ["u_plant.u", "K.y"],
            ["G.u", "u_plant.y"],
            ["y_plant.u", "G.y"],
            ["sum.y", "y_plant.y"],
        ],
        inplist=["sum.r"],
        outlist=["y_plant.y"],
        inputs=["r[0]", "r[1]"],
        outputs=["y[0]", "y[1]"],
    )
    return G, K, T_cl


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_analysis_point_constructor_and_identity():
    ap = ct.AnalysisPoint("ap1", n=3, dt=0.1)
    assert isinstance(ap, ct.AnalysisPoint)
    assert isinstance(ap, ct.StateSpace)
    assert ap._is_analysis_point is True
    assert ap.ap_name == "ap1"
    assert ap.name == "ap1"
    assert ap.nstates == 0
    assert ap.ninputs == 3
    assert ap.noutputs == 3
    assert ap.dt == 0.1
    assert_allclose(ap.D, np.eye(3))

    with pytest.raises(ValueError, match="non-empty"):
        ct.AnalysisPoint("")
    with pytest.raises(ValueError, match="positive integer"):
        ct.AnalysisPoint("bad", n=0)


def test_siso_loop_introspection():
    G, K, T_cl = _build_siso_loop(sign=-1)
    w = np.logspace(-2, 2, 40)
    s = 1j * w

    # AnalysisPoints do not disturb nominal closed-loop transfer
    T_ref = ct.feedback(G * K, 1)
    assert_allclose(T_cl(s), T_ref(s), rtol=1e-12, atol=1e-12)

    L_u = ct.get_loop_transfer(T_cl, "u_plant")
    L_y = ct.get_loop_transfer(T_cl, "y_plant")
    assert_allclose(L_u(s), (K * G)(s), rtol=1e-12, atol=1e-12)
    assert_allclose(L_y(s), (G * K)(s), rtol=1e-12, atol=1e-12)

    S_u = ct.get_sensitivity(T_cl, "u_plant")
    T_u = ct.get_comp_sensitivity(T_cl, "u_plant")
    assert_allclose(S_u(s), 1.0 / (1.0 + (K * G)(s)), rtol=1e-12, atol=1e-12)
    assert_allclose(T_u(s), (K * G)(s) / (1.0 + (K * G)(s)), rtol=1e-12, atol=1e-12)
    assert_allclose(S_u(s) + T_u(s), 1.0, rtol=1e-12, atol=1e-12)


def test_siso_positive_feedback():
    G, K, T_pos = _build_siso_loop(sign=+1)
    w = np.logspace(-2, 2, 30)
    s = 1j * w

    L_u = ct.get_loop_transfer(T_pos, "u_plant", sign=+1)
    S_u = ct.get_sensitivity(T_pos, "u_plant", sign=+1)
    T_u = ct.get_comp_sensitivity(T_pos, "u_plant", sign=+1)

    assert_allclose(L_u(s), (K * G)(s), rtol=1e-12, atol=1e-12)
    assert_allclose(S_u(s), 1.0 / (1.0 - (K * G)(s)), rtol=1e-12, atol=1e-12)
    assert_allclose(S_u(s) + T_u(s), 1.0, rtol=1e-12, atol=1e-12)


def test_mimo_loop_transfer_and_sensitivity():
    G, K, T_cl = _build_mimo_loop()
    w = np.logspace(-2, 2, 35)
    s = 1j * w

    L_u = ct.get_loop_transfer(T_cl, "u_plant")
    L_y = ct.get_loop_transfer(T_cl, "y_plant")

    KG = K * G
    GK = G * K
    assert_allclose(L_u(s), KG(s), rtol=1e-12, atol=1e-12)
    assert_allclose(L_y(s), GK(s), rtol=1e-12, atol=1e-12)
    # Confirm non-commutativity so u_plant vs y_plant are genuinely distinct
    assert not np.allclose(KG(s), GK(s))

    I2 = np.eye(2, dtype=complex)[:, :, None]
    for ap, L_ref in [("u_plant", KG), ("y_plant", GK)]:
        S = ct.get_sensitivity(T_cl, ap)
        T = ct.get_comp_sensitivity(T_cl, ap)
        assert S.shape == (2, 2)
        assert T.shape == (2, 2)

        L_resp = L_ref(s)
        S_expected = np.empty_like(L_resp)
        for k in range(w.size):
            S_expected[:, :, k] = np.linalg.inv(np.eye(2) + L_resp[:, :, k])

        assert_allclose(S(s), S_expected, rtol=1e-11, atol=1e-11)
        assert_allclose(S(s) + T(s), np.broadcast_to(I2, S(s).shape), rtol=1e-12, atol=1e-12)


def test_get_io_transfer_and_openings():
    G, K, T_cl = _build_mimo_loop()
    w = np.logspace(-2, 2, 30)
    s = 1j * w

    # Closed-loop r -> y matches T_cl
    H_ry = ct.get_io_transfer(T_cl, "r", "y")
    assert_allclose(H_ry(s), T_cl(s), rtol=1e-12, atol=1e-12)

    # Opening u_plant: u_plant -> y_plant yields G
    H_G = ct.get_io_transfer(T_cl, "u_plant", "y_plant", openings="u_plant")
    assert_allclose(H_G(s), G(s), rtol=1e-12, atol=1e-12)

    # Opening u_plant: r -> u_plant yields K
    H_K = ct.get_io_transfer(T_cl, "r", "u_plant", openings=["u_plant"])
    assert_allclose(H_K(s), K(s), rtol=1e-12, atol=1e-12)

    # Closed-loop u_plant -> u_plant equals sensitivity S_u
    H_Su = ct.get_io_transfer(T_cl, "u_plant", "u_plant")
    S_u = ct.get_sensitivity(T_cl, "u_plant")
    assert_allclose(H_Su(s), S_u(s), rtol=1e-12, atol=1e-12)

    # Subsystem signal spec with opening at y_plant: u_plant -> G.y yields G
    H_Gy = ct.get_io_transfer(T_cl, "u_plant", "G.y", openings="y_plant")
    assert_allclose(H_Gy(s), G(s), rtol=1e-12, atol=1e-12)


def test_mimo_discrete_analysis_points():
    dt = 0.1
    G, K, T_cl = _build_mimo_loop(dt=dt)
    w = np.linspace(0.05, np.pi / dt * 0.8, 25)
    z = np.exp(1j * w * dt)

    L_u = ct.get_loop_transfer(T_cl, "u_plant")
    L_y = ct.get_loop_transfer(T_cl, "y_plant")
    assert L_u.dt == dt
    assert L_y.dt == dt
    assert_allclose(L_u(z), (K * G)(z), rtol=1e-12, atol=1e-12)
    assert_allclose(L_y(z), (G * K)(z), rtol=1e-12, atol=1e-12)

    S_u = ct.get_sensitivity(T_cl, "u_plant")
    T_u = ct.get_comp_sensitivity(T_cl, "u_plant")
    I2 = np.eye(2, dtype=complex)[:, :, None]
    assert_allclose(S_u(z) + T_u(z), np.broadcast_to(I2, S_u(z).shape), rtol=1e-12, atol=1e-12)


def test_analysis_point_errors():
    _, _, T_cl = _build_siso_loop()
    with pytest.raises(ValueError, match="not found"):
        ct.get_loop_transfer(T_cl, "nonexistent")
    with pytest.raises(ValueError, match="not found"):
        ct.get_io_transfer(T_cl, "r", "y", openings="nonexistent")
    with pytest.raises(ValueError, match="Could not resolve"):
        ct.get_io_transfer(T_cl, "no_such_input", "y")
    with pytest.raises(ValueError, match="Could not resolve"):
        ct.get_io_transfer(T_cl, "r", "no_such_output")
    with pytest.raises(TypeError, match="InterconnectedSystem"):
        ct.get_sensitivity(ct.tf([1], [1, 1]), "u_plant")
