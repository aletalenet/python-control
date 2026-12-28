# dtime.py - functions for manipulating discrete-time systems
#
# Initial author: Richard M. Murray
# Creation date: 6 October 2012

"""Functions for manipulating discrete-time systems."""

import math

import numpy as np

from .iosys import isctime

__all__ = ['sample_system', 'c2d', 'd2d', 'thiran']

# Sample a continuous-time system
def sample_system(sysc, Ts, method='zoh', alpha=None, prewarp_frequency=None,
        name=None, copy_names=True, **kwargs):
    """Convert a continuous-time system to discrete time by sampling.

    Parameters
    ----------
    sysc : `StateSpace` or `TransferFunction`
        Continuous time system to be converted.
    Ts : float > 0
        Sampling period.
    method : string
        Method to use for conversion, e.g. 'bilinear', 'zoh' (default).
    alpha : float within [0, 1]
        The generalized bilinear transformation weighting parameter, which
        should only be specified with method="gbt", and is ignored
        otherwise. See `scipy.signal.cont2discrete`.
    prewarp_frequency : float within [0, infinity)
        The frequency [rad/s] at which to match with the input continuous-
        time system's magnitude and phase (only valid for method='bilinear',
        'tustin', or 'gbt' with alpha=0.5).

    Returns
    -------
    sysd : LTI of the same class (`StateSpace` or `TransferFunction`)
        Discrete time system, with sampling rate `Ts`.

    Other Parameters
    ----------------
    inputs : int, list of str or None, optional
        Description of the system inputs.  If not specified, the original
        system inputs are used.  See `InputOutputSystem` for more
        information.
    outputs : int, list of str or None, optional
        Description of the system outputs.  Same format as `inputs`.
    states : int, list of str, or None, optional
        Description of the system states.  Same format as `inputs`. Only
        available if the system is `StateSpace`.
    name : string, optional
        Set the name of the sampled system.  If not specified and
        if `copy_names` is False, a generic name 'sys[id]' is generated
        with a unique integer id.  If `copy_names` is True, the new system
        name is determined by adding the prefix and suffix strings in
        `config.defaults['iosys.sampled_system_name_prefix']` and
        `config.defaults['iosys.sampled_system_name_suffix']`, with the
        default being to add the suffix '$sampled'.
    copy_names : bool, optional
        If True, copy the names of the input signals, output
        signals, and states to the sampled system.

    Notes
    -----
    See `StateSpace.sample` or `TransferFunction.sample` for further
    details on implementation for state space and transfer function
    systems, including available methods.

    Examples
    --------
    >>> Gc = ct.tf([1], [1, 2, 1])
    >>> Gc.isdtime()
    False
    >>> Gd = ct.sample_system(Gc, 1, method='bilinear')
    >>> Gd.isdtime()
    True

    """

    # Make sure we have a continuous-time system
    if not isctime(sysc):
        raise ValueError("First argument must be continuous-time system")

    return sysc.sample(Ts,
        method=method, alpha=alpha, prewarp_frequency=prewarp_frequency,
        name=name, copy_names=copy_names, **kwargs)


# Convenience aliases
c2d = sample_system


def d2d(sys, Ts, method='zoh'):
    """Resample a discrete-time LTI system to a new sampling period Ts.

    Parameters
    ----------
    sys : StateSpace or TransferFunction
        Discrete-time LTI system with ``sys.dt > 0``.
    Ts : float
        New sampling period (must be > 0).
    method : {'zoh', 'tustin', 'bilinear'}, optional
        Resampling method (default is ``'zoh'``).

    Returns
    -------
    sys_d : StateSpace or TransferFunction
        Resampled discrete-time system with sampling time ``Ts``.
    """
    import numpy as np
    import scipy.linalg as la
    from .statesp import StateSpace, _convert_to_statespace
    from .xferfcn import _convert_to_transfer_function

    if not sys.isdtime(strict=True) or sys.dt is None or sys.dt <= 0:
        raise ValueError("System must be discrete-time with dt > 0.")
    if Ts <= 0:
        raise ValueError("New sampling period Ts must be > 0.")

    if np.isclose(sys.dt, Ts):
        return sys.copy()

    was_tf = not isinstance(sys, StateSpace)
    sys_ss = _convert_to_statespace(sys) if was_tf else sys
    dt_old = float(sys_ss.dt)
    n = sys_ss.nstates
    m = sys_ss.ninputs

    if method == 'zoh':
        M = np.block([
            [sys_ss.A, sys_ss.B],
            [np.zeros((m, n)), np.eye(m)],
        ])
        logM = np.real(la.logm(M)) / dt_old
        Ac = logM[:n, :n]
        Bc = logM[:n, n:]
        sys_c = StateSpace(Ac, Bc, sys_ss.C, sys_ss.D, dt=0)
    elif method in ('tustin', 'bilinear'):
        I_n = np.eye(n)
        inv_term = la.inv(I_n + sys_ss.A)
        Ac = (2.0 / dt_old) * (sys_ss.A - I_n) @ inv_term
        Bc = (2.0 / np.sqrt(dt_old)) * inv_term @ sys_ss.B
        Cc = (2.0 / np.sqrt(dt_old)) * sys_ss.C @ inv_term
        Dc = sys_ss.D - sys_ss.C @ inv_term @ sys_ss.B
        sys_c = StateSpace(Ac, Bc, Cc, Dc, dt=0)
    else:
        raise ValueError(f"Unsupported d2d method: {method!r}")

    sys_new = sample_system(sys_c, Ts, method=method)
    return _convert_to_transfer_function(sys_new) if was_tf else sys_new


def thiran(tau, Ts):
    """Create a discrete-time Thiran all-pass fractional-delay filter.

    Approximates a continuous-time delay :math:`e^{-\\tau s}` at sampling
    period ``Ts`` using an order-:math:`N = \\lceil \\tau / T_s \\rceil`
    all-pass filter with exact unit magnitude at all frequencies and
    maximally flat group delay :math:`\\tau` at DC.

    Parameters
    ----------
    tau : float
        Time delay in seconds (must be ``>= 0``).
    Ts : float
        Sampling period in seconds (must be ``> 0``).

    Returns
    -------
    H : `TransferFunction`
        Discrete-time all-pass `TransferFunction` with sampling time ``Ts``.
    """
    from .xferfcn import TransferFunction

    tau_val = float(tau)
    Ts_val = float(Ts)
    if tau_val < 0.0:
        raise ValueError("Delay tau must be non-negative.")
    if Ts_val <= 0.0:
        raise ValueError("Sampling period Ts must be positive.")

    D = tau_val / Ts_val
    N_round = round(D)
    if abs(D - N_round) <= 1e-12:
        if N_round == 0:
            return TransferFunction([1.0], [1.0], Ts_val)
        den = np.zeros(N_round + 1, dtype=float)
        den[0] = 1.0
        return TransferFunction([1.0], den, Ts_val)

    N = int(math.ceil(D))
    a = np.ones(N + 1, dtype=float)
    for k in range(1, N + 1):
        prod = 1.0
        for n in range(N + 1):
            prod *= (D - N + n) / (D - N + k + n)
        a[k] = ((-1.0) ** k) * math.comb(N, k) * prod

    num = a[::-1].copy()
    den = a.copy()
    return TransferFunction(num, den, Ts_val)
