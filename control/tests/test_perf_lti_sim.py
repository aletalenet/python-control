"""Tests for native discrete-time LTI simulation and discretization cache."""

import numpy as np
import scipy.signal as sig

import control as ct
import control._native as native


def _run_forced_with_native_flag(sys, T, U, X0):
    resp = ct.forced_response(sys, T, U, X0)
    return resp.t, resp.outputs, resp.states


def test_simulate_discrete_ss_siso_and_mimo():
    rng = np.random.default_rng(42)
    N = 10000

    for n, m, p in [(4, 1, 1), (6, 3, 2)]:
        # Stable random discrete-time system
        A = rng.normal(scale=0.2, size=(n, n))
        B = rng.normal(size=(n, m))
        C = rng.normal(size=(p, n))
        D = rng.normal(size=(p, m))
        X0 = rng.normal(size=n)
        U = rng.normal(size=(m, N))

        sys = ct.ss(A, B, C, D, 0.1)
        T = np.arange(N) * 0.1

        # Reference via scipy.signal.dlsim
        _, y_ref, x_ref = sig.dlsim((A, B, C, D, 0.1), U.T, T, X0)
        y_ref = y_ref.T
        x_ref = x_ref.T

        # Native (or fallback) via forced_response
        t_out, y_out, x_out = _run_forced_with_native_flag(
            sys, T, U if m > 1 else U[0], X0
        )
        np.testing.assert_allclose(t_out, T, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(
            np.atleast_2d(y_out), y_ref, rtol=1e-10, atol=1e-12
        )
        np.testing.assert_allclose(x_out, x_ref, rtol=1e-10, atol=1e-12)

        # Explicitly test pure-Python fallback against native
        y_nat, x_nat = native.simulate_discrete_ss(A, B, C, D, U, X0)
        np.testing.assert_allclose(y_nat, y_ref, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(x_nat, x_ref, rtol=1e-10, atol=1e-12)


def test_continuous_disc_cache_bounded():
    sys = ct.rss(4, 2, 2)
    for k in range(12):
        dt = 0.01 * (k + 1)
        T = np.arange(0, 10) * dt
        U = np.ones((2, len(T)))
        ct.forced_response(sys, T, U)
    assert hasattr(sys, '_disc_cache')
    assert len(sys._disc_cache) <= 8


def test_simulate_tv_ss_variable_dt():
    rng = np.random.default_rng(7)
    n, m, p, N = 4, 2, 3, 200
    Ad_seq = rng.normal(scale=0.2, size=(N - 1, n, n))
    Bd_seq = rng.normal(size=(N - 1, n, m))
    C = rng.normal(size=(p, n))
    D = rng.normal(size=(p, m))
    U = rng.normal(size=(m, N))
    X0 = rng.normal(size=n)

    Y_nat, X_nat = native.simulate_tv_ss(Ad_seq, Bd_seq, C, D, U, X0)

    # Pure-Python reference
    X_ref = np.empty((n, N), dtype=np.float64)
    Y_ref = np.empty((p, N), dtype=np.float64)
    x = X0.copy()
    for k in range(N):
        X_ref[:, k] = x
        Y_ref[:, k] = C @ x + D @ U[:, k]
        if k + 1 < N:
            x = Ad_seq[k] @ x + Bd_seq[k] @ U[:, k]

    np.testing.assert_allclose(Y_nat, Y_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(X_nat, X_ref, rtol=1e-12, atol=1e-12)
