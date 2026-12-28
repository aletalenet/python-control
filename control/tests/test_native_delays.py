"""Tests for native input/output time delays."""

import numpy as np
import pytest

import control as ct


def test_delay_factory_and_freqresp():
    tau = 0.35
    d = ct.delay(tau)
    omega = np.logspace(-1, 2, 25)
    s = 1j * omega
    np.testing.assert_allclose(d(s), np.exp(-s * tau), rtol=1e-12, atol=1e-12)


def test_ss_tf_zpk_delays_freqresp():
    tau_in = 0.2
    tau_out = 0.3
    g_tf = ct.tf([1.0], [1.0, 2.0], input_delay=tau_in, output_delay=tau_out)
    g_ss = ct.ss([[-2.0]], [[1.0]], [[1.0]], [[0.0]],
                 input_delay=tau_in, output_delay=tau_out)
    g_zpk = ct.zpk([], [-2.0], 1.0, input_delay=tau_in, output_delay=tau_out)

    s = 1j * np.logspace(-1, 1.5, 20)
    expected = (1.0 / (s + 2.0)) * np.exp(-s * (tau_in + tau_out))

    np.testing.assert_allclose(g_tf(s), expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(g_ss(s), expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(g_zpk(s), expected, rtol=1e-12, atol=1e-12)


def test_discrete_delay_freqresp():
    Ts = 0.1
    g_d = ct.tf([0.5], [1.0, -0.5], dt=Ts, output_delay=3)
    omega = np.linspace(0.1, np.pi / Ts * 0.9, 15)
    z = np.exp(1j * omega * Ts)
    expected = (0.5 / (z - 0.5)) * (z ** -3)
    np.testing.assert_allclose(g_d(z), expected, rtol=1e-12, atol=1e-12)


def test_c2d_zoh_fractional_delay():
    # Continuous 1/(s+1) with input_delay=0.25, sampled at Ts=0.1 -> d=2, tf=0.05
    g_c = ct.ss([[-1.0]], [[1.0]], [[1.0]], [[0.0]], input_delay=0.25)
    g_d = ct.c2d(g_c, 0.1, method='zoh')
    assert g_d.input_delay[0] == 2.0
    np.testing.assert_allclose(g_d.dcgain(), 1.0, rtol=1e-12)


def test_absorb_delay_and_feedback_warning():
    g = ct.tf([1.0], [1.0, 1.0], output_delay=0.2)
    g_pade = g.absorb_delay(order=4)
    assert not g_pade.has_delay()

    s = 1j * np.linspace(0.1, 2.0, 10)
    np.testing.assert_allclose(g(s), g_pade(s), rtol=1e-4, atol=1e-4)

    with pytest.warns(UserWarning, match="Padé"):
        cl = ct.feedback(g, 1)
    assert not cl.has_delay()
