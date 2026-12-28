import numpy as np
import pytest
import control as ct


def test_statespace_fast():
    rng = np.random.default_rng(42)
    A = np.ascontiguousarray(rng.standard_normal((4, 4)), dtype=np.float64)
    B = np.ascontiguousarray(rng.standard_normal((4, 2)), dtype=np.float64)
    C = np.ascontiguousarray(rng.standard_normal((3, 4)), dtype=np.float64)
    D = np.ascontiguousarray(rng.standard_normal((3, 2)), dtype=np.float64)

    sys_std = ct.StateSpace(A, B, C, D, dt=0.1)
    sys_fast = ct.StateSpace._fast(A, B, C, D, dt=0.1)

    assert sys_fast.ninputs == sys_std.ninputs
    assert sys_fast.noutputs == sys_std.noutputs
    assert sys_fast.nstates == sys_std.nstates
    assert sys_fast.dt == sys_std.dt
    assert sys_fast.input_labels == sys_std.input_labels
    assert sys_fast.output_labels == sys_std.output_labels
    assert sys_fast.state_labels == sys_std.state_labels
    np.testing.assert_allclose(sys_fast(1j), sys_std(1j), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("p,m,n", [(1, 1, 15), (4, 3, 15)])
def test_freqresp_hessenberg_matches_naive(p, m, n):
    rng = np.random.default_rng(123)
    # Create a stable system
    A = rng.standard_normal((n, n))
    A = A - (np.max(np.real(np.linalg.eigvals(A))) + 0.5) * np.eye(n)
    B = rng.standard_normal((n, m))
    C = rng.standard_normal((p, n))
    D = rng.standard_normal((p, m))

    sys = ct.ss(A, B, C, D)
    omega = np.logspace(-2, 2, 2000)
    s = 1j * omega

    resp = sys(s)

    # Naive reference at a few sample points
    eye_n = np.eye(n)
    for idx in [0, 100, 511, 512, 1024, 1999]:
        expected = C @ np.linalg.solve(s[idx] * eye_n - A, B) + D
        if p == 1 and m == 1:
            np.testing.assert_allclose(resp[idx], expected[0, 0], rtol=1e-10, atol=1e-12)
        else:
            np.testing.assert_allclose(resp[:, :, idx], expected, rtol=1e-10, atol=1e-12)


def test_freqresp_singular_pole():
    # Pure integrator / oscillator with pole at s = 1j
    A = np.array([[0.0, 1.0], [-1.0, 0.0]])
    B = np.array([[0.0], [1.0]])
    C = np.array([[1.0, 0.0]])
    D = np.array([[0.0]])
    sys = ct.ss(A, B, C, D)

    s = np.array([0.5j, 1.0j, 2.0j])
    with pytest.warns(RuntimeWarning, match="singular matrix"):
        resp = sys(s)
    assert np.isinf(resp[1].real) or np.isnan(resp[1].imag)
    np.testing.assert_allclose(resp[0], 1.0 / (1.0 - 0.25), rtol=1e-10)
    np.testing.assert_allclose(resp[2], 1.0 / (1.0 - 4.0), rtol=1e-10)
