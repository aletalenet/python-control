"""Tests for ZeroPolesGain (zpk) and ZPK conversions."""

import numpy as np

import control as ct


def test_zpk_siso_eval_and_dcgain():
    g = ct.ZeroPolesGain([-1.0], [-2.0, -3.0], 6.0)
    assert g.issiso()
    np.testing.assert_allclose(g.dcgain(), 1.0, rtol=1e-12)

    omega = np.logspace(-2, 2, 50)
    s = 1j * omega
    val = g(s)
    expected = 6.0 * (s + 1.0) / ((s + 2.0) * (s + 3.0))
    np.testing.assert_allclose(val, expected, rtol=1e-12, atol=1e-12)


def test_zpk_mimo_eval():
    zeros = [[[-1.0], []], [[0.0], [-2.0]]]
    poles = [[[-2.0, -3.0], [-1.0]], [[-4.0], [-5.0, -6.0]]]
    gain = [[2.0, 3.0], [4.0, 5.0]]
    g = ct.ZeroPolesGain(zeros, poles, gain)
    assert g.noutputs == 2
    assert g.ninputs == 2

    s = np.array([1j * 0.5, 1j * 2.0])
    resp = g(s)
    assert resp.shape == (2, 2, 2)
    np.testing.assert_allclose(
        resp[0, 0, :], 2.0 * (s + 1.0) / ((s + 2.0) * (s + 3.0))
    )
    np.testing.assert_allclose(resp[0, 1, :], 3.0 / (s + 1.0))


def test_zpk_conversions_roundtrip():
    g_zpk = ct.ZeroPolesGain([-1.0], [-2.0, -5.0], 4.0)
    g_ss = ct.zpk2ss(g_zpk)
    g_tf = ct.zpk2tf(g_zpk)

    s = 1j * np.logspace(-1, 2, 20)
    np.testing.assert_allclose(g_zpk(s), g_ss(s), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(g_zpk(s), g_tf(s), rtol=1e-10, atol=1e-12)

    g_zpk_from_ss = ct.ss2zpk(g_ss)
    g_zpk_from_tf = ct.tf2zpk(g_tf)
    np.testing.assert_allclose(g_zpk(s), g_zpk_from_ss(s), rtol=1e-10)
    np.testing.assert_allclose(g_zpk(s), g_zpk_from_tf(s), rtol=1e-10)


def test_zpk_mimo_ss_roundtrip():
    sys_ss = ct.rss(4, 2, 2)
    sys_zpk = ct.ss2zpk(sys_ss)
    sys_ss2 = ct.zpk2ss(sys_zpk)

    s = 1j * np.logspace(-1, 1, 15)
    np.testing.assert_allclose(sys_ss(s), sys_zpk(s), rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(sys_ss(s), sys_ss2(s), rtol=1e-8, atol=1e-10)
