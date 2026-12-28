# passivity.py - functions for passive control
#
# Initial author: Mark Yeatman
# Creation date: July 17, 2022

"""Functions for passive control."""

import numpy as np
import scipy.optimize

from control import statesp
from control.exception import ControlArgument, ControlDimension
from control.frdata import FrequencyResponseData
from control.freqplot import _default_frequency_range

try:
    import cvxopt as cvx
except ImportError:
    cvx = None


__all__ = ["get_output_fb_index", "get_input_ff_index",  "ispassive",
           "solve_passivity_LMI", "passive_index", "is_passive"]


def solve_passivity_LMI(sys, rho=None, nu=None):
    """Compute passivity indices and/or solves feasibility via a LMI.

    Constructs a linear matrix inequality (LMI) such that if a solution
    exists and the last element of the solution is positive, the system
    `sys` is passive. Inputs of None for `rho` or `nu` indicate that the
    function should solve for that index (they are mutually exclusive, they
    can't both be None, otherwise you're trying to solve a nonconvex
    bilinear matrix inequality.) The last element of the output `solution`
    is either the output or input passivity index, for `rho` = None and
    `nu` = None, respectively.

    Parameters
    ----------
    sys : LTI
        System to be checked.
    rho : float or None
        Output feedback passivity index.
    nu : float or None
        Input feedforward passivity index.

    Returns
    -------
    solution : ndarray
        The LMI solution.

    References
    ----------
    .. [1] McCourt, Michael J., and Panos J. Antsaklis, "Demonstrating
        passivity and dissipativity using computational methods."

    .. [2] Nicholas Kottenstette and Panos J. Antsaklis,
        "Relationships Between Positive Real, Passive Dissipative, &
        Positive Systems", equation 36.

    """
    if cvx is None:
        raise ModuleNotFoundError("cvxopt required for passivity module")

    if sys.ninputs != sys.noutputs:
        raise ControlDimension(
            "The number of system inputs must be the same as the number of "
            "system outputs.")

    if rho is None and nu is None:
        raise ControlArgument("rho or nu must be given a numerical value.")

    sys = statesp._convert_to_statespace(sys)

    A = sys.A
    B = sys.B
    C = sys.C
    D = sys.D

    # account for strictly proper systems
    [_, m] = D.shape
    [n, _] = A.shape

    def make_LMI_matrix(P, rho, nu, one):
        q = sys.noutputs
        Q = -rho*np.eye(q, q)
        S = 1.0/2.0*(one+rho*nu)*np.eye(q)
        R = -nu*np.eye(m)
        if sys.isctime():
            off_diag = P@B - (C.T@S + C.T@Q@D)
            return np.vstack((
                np.hstack((A.T @ P + P@A - C.T@Q@C,  off_diag)),
                np.hstack((off_diag.T, -(D.T@Q@D + D.T@S + S.T@D + R)))
            ))
        else:
            off_diag = A.T@P@B - (C.T@S + C.T@Q@D)
            return np.vstack((
                np.hstack((A.T @ P  @ A - P - C.T@Q@C,  off_diag)),
                np.hstack((off_diag.T, B.T@P@B-(D.T@Q@D + D.T@S + S.T@D + R)))
            ))

    def make_P_basis_matrices(n, rho, nu):
        """Make list of matrix constraints for passivity LMI.

        Utility function to make basis matrices for a LMI from a
        symmetric matrix P of size n by n representing a parameterized
        symbolic matrix.

        """
        matrix_list = []
        for i in range(0, n):
            for j in range(0, n):
                if j <= i:
                    P = np.zeros((n, n))
                    P[i, j] = 1
                    P[j, i] = 1
                    matrix_list.append(make_LMI_matrix(P, 0, 0, 0).flatten())
        zeros = 0.0*np.eye(n)
        if rho is None:
            matrix_list.append(make_LMI_matrix(zeros, 1, 0, 0).flatten())
        elif nu is None:
            matrix_list.append(make_LMI_matrix(zeros, 0, 1, 0).flatten())
        return matrix_list


    def P_pos_def_constraint(n):
        """Make a list of matrix constraints for P >= 0.

        Utility function to make basis matrices for a LMI that ensures
        parameterized symbolic matrix of size n by n is positive definite
        """
        matrix_list = []
        for i in range(0, n):
            for j in range(0, n):
                if j <= i:
                    P = np.zeros((n, n))
                    P[i, j] = -1
                    P[j, i] = -1
                    matrix_list.append(P.flatten())
        if rho is None or nu is None:
            matrix_list.append(np.zeros((n, n)).flatten())
        return matrix_list

    n = sys.nstates

    # coefficients for passivity indices and feasibility matrix
    sys_matrix_list = make_P_basis_matrices(n, rho, nu)

    # get constants for numerical values of rho and nu
    sys_constants = list()
    if rho is not None and nu is not None:
        sys_constants = -make_LMI_matrix(np.zeros_like(A), rho, nu, 1.0)
    elif rho is not None:
        sys_constants = -make_LMI_matrix(np.zeros_like(A), rho, 0.0, 1.0)
    elif nu is not None:
        sys_constants = -make_LMI_matrix(np.zeros_like(A), 0.0, nu, 1.0)

    sys_coefficents = np.vstack(sys_matrix_list).T

    # LMI to ensure P is positive definite
    P_matrix_list = P_pos_def_constraint(n)
    P_coefficents = np.vstack(P_matrix_list).T
    P_constants = np.zeros((n, n))

    # cost function
    number_of_opt_vars = int(
        (n**2-n)/2 + n)
    c = cvx.matrix(0.0, (number_of_opt_vars, 1))

    #we're maximizing a passivity index, include it in the cost function
    if rho is None or nu is None:
        c = cvx.matrix(np.append(np.array(c), -1.0))

    Gs = [cvx.matrix(sys_coefficents)] + [cvx.matrix(P_coefficents)]
    hs = [cvx.matrix(sys_constants)] + [cvx.matrix(P_constants)]

    # crunch feasibility solution
    cvx.solvers.options['show_progress'] = False
    try:
        sol = cvx.solvers.sdp(c, Gs=Gs, hs=hs)
        return sol["x"]

    except ZeroDivisionError as e:
        raise ValueError(
            "The system is probably ill conditioned. Consider perturbing "
            "the system matrices by a small amount."
        ) from e


def get_output_fb_index(sys):
    """Return the output feedback passivity (OFP) index for the system.

    The OFP is the largest gain that can be placed in positive feedback
    with a system such that the new interconnected system is passive.

    Parameters
    ----------
    sys : LTI
        System to be checked.

    Returns
    -------
    float
        The OFP index.

    """
    sol = solve_passivity_LMI(sys, nu=0.0)
    if sol is None:
        raise RuntimeError("LMI passivity problem is infeasible")
    else:
        return sol[-1]


def get_input_ff_index(sys):
    """Input feedforward passivity (IFP) index for a system.

    The input feedforward passivity (IFP) is the largest gain that can be
    placed in negative parallel interconnection with a system such that the
    new interconnected system is passive.

    Parameters
    ----------
    sys : LTI
        System to be checked.

    Returns
    -------
    float
        The IFP index.

    """
    sol = solve_passivity_LMI(sys, rho=0.0)
    if sol is None:
        raise RuntimeError("LMI passivity problem is infeasible")
    else:
        return sol[-1]


def get_relative_index(sys):
    """Return the relative passivity index for the system.

    (not implemented yet)
    """
    raise NotImplementedError("Relative passivity index not implemented")


def get_combined_io_index(sys):
    """Return the combined I/O passivity index for the system.

    (not implemented yet)
    """
    raise NotImplementedError("Combined I/O passivity index not implemented")


def get_directional_index(sys):
    """Return the directional passivity index for the system.

    (not implemented yet)
    """
    raise NotImplementedError("Directional passivity index not implemented")


def ispassive(sys, ofp_index=0, ifp_index=0):
    r"""Indicate if a linear time invariant (LTI) system is passive.

    Checks if system is passive with the given output feedback (OFP)
    and input feedforward (IFP) passivity indices.

    Parameters
    ----------
    sys : LTI
        System to be checked.
    ofp_index : float
        Output feedback passivity index.
    ifp_index : float
        Input feedforward passivity index.

    Returns
    -------
    bool
        The system is passive.

    Notes
    -----
    Querying if the system is passive in the sense of

    .. math:: V(x) >= 0 \land \dot{V}(x) <= y^T u

    is equivalent to the default case of `ofp_index` = 0 and `ifp_index` =
    0.  Note that computing the `ofp_index` and `ifp_index` for a system,
    then using both values simultaneously as inputs to this function is not
    guaranteed to have an output of True (the system might not be passive
    with both indices at the same time).

    For more details, see [1]_.

    References
    ----------

    .. [1] McCourt, Michael J., and Panos J. Antsaklis "Demonstrating
       passivity and dissipativity using computational methods."
       Technical Report of the ISIS Group at the University of Notre
       Dame.  ISIS-2013-008, Aug. 2013.

    """
    return solve_passivity_LMI(sys, rho=ofp_index, nu=ifp_index) is not None


def _hermitian_min_eig(H):
    """Return 0.5 * lambda_min(H + H^H) for a square matrix H."""
    H = np.atleast_2d(H)
    herm = 0.5 * (H + H.conj().T)
    return float(np.linalg.eigvalsh(herm)[0])


def passive_index(sys, omega=None):
    """Compute the input feedforward passivity (IFP) index without CVXOPT.

    Computes

    .. math::

        \\nu = \\inf_{\\omega} \\frac{1}{2} \\lambda_{\\min}\\!
               \\left(G(j\\omega) + G(j\\omega)^H\\right)

    for continuous-time systems (or evaluating at :math:`z = e^{j\\omega T_s}`
    for discrete-time systems).

    Parameters
    ----------
    sys : LTI or `FrequencyResponseData`
        Square LTI or FRD system (``ninputs == noutputs``).
    omega : array_like, optional
        Frequency grid (rad/s) at which to evaluate.  If ``None``, a dense
        frequency grid is constructed automatically and refined around the
        grid minimum.

    Returns
    -------
    nu : float
        Input feedforward passivity index.
    """
    if sys.ninputs != sys.noutputs:
        raise ControlDimension(
            "System must be square (ninputs == noutputs) to compute passive_index."
        )

    is_frd = isinstance(sys, FrequencyResponseData)
    is_dt = sys.isdtime(strict=True)
    dt = (1.0 if sys.dt is True else float(sys.dt)) if is_dt else 0.0

    def _eval_mat(w):
        s = np.exp(1j * w * dt) if is_dt else 1j * w
        resp = sys(s, squeeze=False) if is_frd else sys(s, squeeze=False, warn_infinite=False)
        return np.asarray(resp, dtype=complex)

    if omega is not None:
        omega_grid = np.sort(np.asarray(omega, dtype=float))
        if omega_grid.ndim != 1 or omega_grid.size == 0:
            raise ValueError("omega must be a non-empty 1D array.")
        resp = _eval_mat(omega_grid)
        vals = [
            _hermitian_min_eig(resp[:, :, k])
            for k in range(omega_grid.size)
            if np.all(np.isfinite(resp[:, :, k]))
        ]
        if not vals:
            return float('-inf')
        return float(np.min(vals))

    if is_frd:
        omega_grid = np.asarray(sys.omega, dtype=float)
        resp = np.asarray(sys.frdata, dtype=complex)
        vals = [
            _hermitian_min_eig(resp[:, :, k])
            for k in range(omega_grid.size)
            if np.all(np.isfinite(resp[:, :, k]))
        ]
        return float(np.min(vals)) if vals else float('-inf')

    omega_grid = _default_frequency_range(
        sys, number_of_samples=1000, feature_periphery_decades=2
    )
    if is_dt:
        omega_grid = np.unique(np.concatenate(([0.0], omega_grid[omega_grid < np.pi / dt], [np.pi / dt])))
    else:
        omega_grid = np.unique(np.concatenate(([0.0], omega_grid, [omega_grid[-1] * 100.0])))

    resp = _eval_mat(omega_grid)
    vals = np.array([
        _hermitian_min_eig(resp[:, :, k]) if np.all(np.isfinite(resp[:, :, k])) else np.nan
        for k in range(omega_grid.size)
    ], dtype=float)

    finite_idx = np.where(np.isfinite(vals))[0]
    if finite_idx.size == 0:
        return float('-inf')

    best_k = int(finite_idx[int(np.argmin(vals[finite_idx]))])
    nu = float(vals[best_k])

    # Local 1D refinement around the grid minimum
    if 0 < best_k < omega_grid.size - 1:
        lo, hi = omega_grid[best_k - 1], omega_grid[best_k + 1]
        if np.isfinite(vals[best_k - 1]) and np.isfinite(vals[best_k + 1]) and lo < hi:
            res = scipy.optimize.minimize_scalar(
                lambda w: _hermitian_min_eig(_eval_mat(np.array([w]))[:, :, 0]),
                bounds=(lo, hi),
                method='bounded',
            )
            if np.isfinite(res.fun):
                nu = min(nu, float(res.fun))

    # Also check asymptotic D matrix for proper continuous-time systems
    if not is_dt and hasattr(sys, 'D') and sys.D is not None:
        if not (hasattr(sys, 'has_delay') and sys.has_delay()):
            nu = min(nu, _hermitian_min_eig(np.asarray(sys.D, dtype=complex)))

    return nu


def is_passive(sys, tol=1e-8, omega=None):
    """Check whether a square LTI system is passive without CVXOPT.

    Verifies that ``sys`` has no unstable poles and that its input feedforward
    passivity index satisfies :math:`\\nu \\ge -\\text{tol}`.

    Parameters
    ----------
    sys : LTI or `FrequencyResponseData`
        Square LTI or FRD system.
    tol : float, optional
        Numerical tolerance (default ``1e-8``).
    omega : array_like, optional
        Optional frequency grid passed to `passive_index`.

    Returns
    -------
    passive : bool
        ``True`` if stable and :math:`\\nu \\ge -\\text{tol}`.
    """
    if tol < 0.0:
        raise ValueError("tol must be non-negative.")
    if sys.ninputs != sys.noutputs:
        raise ControlDimension(
            "System must be square (ninputs == noutputs) to check passivity."
        )

    is_frd = isinstance(sys, FrequencyResponseData)
    is_dt = sys.isdtime(strict=True)
    dt = (1.0 if sys.dt is True else float(sys.dt)) if is_dt else 0.0

    if not is_frd:
        poles = np.asarray(sys.poles(), dtype=complex)
        if poles.size > 0:
            if is_dt:
                if np.any(np.abs(poles) > 1.0 + tol):
                    return False
                # If poles lie on unit circle, check shifted circle |z| = 1 + eps
                if np.any(np.abs(np.abs(poles) - 1.0) <= tol):
                    w_chk = np.linspace(0.01, np.pi / dt * 0.99, 100)
                    z_chk = (1.0 + 1e-4) * np.exp(1j * w_chk * dt)
                    resp_chk = np.asarray(sys(z_chk, squeeze=False, warn_infinite=False))
                    for k in range(w_chk.size):
                        if np.all(np.isfinite(resp_chk[:, :, k])):
                            if _hermitian_min_eig(resp_chk[:, :, k]) < -max(tol, 1e-6):
                                return False
            else:
                if np.any(np.real(poles) > tol):
                    return False
                # If poles lie on imaginary axis, verify positive-realness in RHP
                if np.any(np.abs(np.real(poles)) <= tol):
                    w_chk = np.geomspace(1e-3, 1e3, 100)
                    s_chk = 1e-4 + 1j * w_chk
                    resp_chk = np.asarray(sys(s_chk, squeeze=False, warn_infinite=False))
                    for k in range(w_chk.size):
                        if np.all(np.isfinite(resp_chk[:, :, k])):
                            if _hermitian_min_eig(resp_chk[:, :, k]) < -max(tol, 1e-6):
                                return False

    nu = passive_index(sys, omega=omega)
    return bool(np.isfinite(nu) and nu >= -tol)
