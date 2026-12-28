"""Tests for discrete-to-discrete resampling (d2d)."""

import numpy as np
import pytest

import control as ct


def test_d2d_zoh_and_tustin_ss():
    sys_c = ct.rss(3, 2, 2)
    # Make sure all eigenvalues are well within continuous stability region
    sys_d1 = ct.c2d(sys_c, 0.05, method='zoh')
    sys_d2 = ct.d2d(sys_d1, 0.1, method='zoh')
    sys_d2_ref = ct.c2d(sys_c, 0.1, method='zoh')

    assert sys_d2.dt == 0.1
    np.testing.assert_allclose(
        sys_d2.dcgain(), sys_d2_ref.dcgain(), rtol=1e-8, atol=1e-10
    )

    sys_t1 = ct.c2d(sys_c, 0.05, method='tustin')
    sys_t2 = ct.d2d(sys_t1, 0.1, method='tustin')
    sys_t2_ref = ct.c2d(sys_c, 0.1, method='tustin')
    np.testing.assert_allclose(
        sys_t2.dcgain(), sys_t2_ref.dcgain(), rtol=1e-8, atol=1e-10
    )


def test_d2d_same_dt_and_tf():
    g_c = ct.tf([1.0], [1.0, 2.0, 3.0])
    g_d = ct.c2d(g_c, 0.1, method='zoh')

    g_same = ct.d2d(g_d, 0.1)
    assert g_same is not g_d
    assert g_same.dt == 0.1
    np.testing.assert_allclose(g_same.dcgain(), g_d.dcgain(), rtol=1e-12)

    g_resamp = ct.d2d(g_d, 0.2, method='zoh')
    assert isinstance(g_resamp, ct.TransferFunction)
    assert g_resamp.dt == 0.2
    np.testing.assert_allclose(g_resamp.dcgain(), g_d.dcgain(), rtol=1e-8)


def test_d2d_errors():
    sys_c = ct.tf([1], [1, 1])
    with pytest.raises(ValueError):
        ct.d2d(sys_c, 0.1)

    sys_d = ct.c2d(sys_c, 0.1)
    with pytest.raises(ValueError):
        ct.d2d(sys_d, -0.1)
