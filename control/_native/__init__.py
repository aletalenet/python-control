import numpy as np

try:
    from control._native.lti_sim import simulate_discrete_ss
    HAS_NATIVE_LTI_SIM = True
except ImportError:
    HAS_NATIVE_LTI_SIM = False

    def simulate_discrete_ss(Ad, Bd, C, D, U, X0):
        """Pure-Python/NumPy fallback for discrete-time state-space simulation."""
        n = Ad.shape[0]
        p = C.shape[0]
        N = U.shape[1]
        X = np.empty((n, N), dtype=np.float64)
        Y = np.empty((p, N), dtype=np.float64)
        x = np.array(X0, dtype=np.float64, copy=True)
        for k in range(N):
            X[:, k] = x
            u_k = U[:, k]
            Y[:, k] = C @ x + D @ u_k
            if k + 1 < N:
                x = Ad @ x + Bd @ u_k
        return Y, X
