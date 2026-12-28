"""Tests for SISO/MIMO disk_margin analysis."""

import numpy as np

import control as ct


def test_disk_margin_siso_vs_disk_margins():
    L = ct.tf([1.0], [1.0, 2.0, 1.0])
    omega = np.logspace(-2, 2, 300)
    res = ct.disk_margin(L, skew=0.0, omega=omega)
    dm_ref, dgm_ref, dpm_ref = ct.disk_margins(L, omega, skew=0.0)

    assert isinstance(res, ct.DiskMarginResult)
    np.testing.assert_allclose(res.alpha, dm_ref, rtol=1e-6)
    np.testing.assert_allclose(
        20.0 * np.log10(res.gain_margin[1]), dgm_ref, rtol=1e-6
    )
    np.testing.assert_allclose(res.phase_margin, dpm_ref, rtol=1e-6)


def test_disk_margin_mimo():
    L = ct.ss([[-1.0, 0.2], [0.0, -2.0]], np.eye(2), np.eye(2), np.zeros((2, 2)))
    res = ct.disk_margin(L, skew=0.0)
    assert res.alpha > 0
    assert res.gain_margin[0] < 1.0 < res.gain_margin[1]
    assert 0.0 < res.phase_margin <= 180.0
    assert res.frequency > 0
