# margins.py - functions for computing stability margins
#
# Initial author: Richard M. Murray
# Creation date: 14 July 2011

"""Functions for computing stability margins and related functions."""

import math
from dataclasses import dataclass
from warnings import catch_warnings, simplefilter, warn

import numpy as np
import scipy as sp

from . import frdata, freqplot, xferfcn, statesp
from .exception import ControlMIMONotImplemented
from .iosys import issiso
from .ctrlutil import mag2db
try:
    from slycot import ab13md
except ImportError:
    ab13md = None

__all__ = ['stability_margins', 'phase_crossover_frequencies', 'margin',
           'allmargin', 'AllMarginResult', 'disk_margins', 'disk_margin',
           'DiskMarginResult']

# private helper functions
def _poly_iw(sys):
    """Apply s = iw to G(s)=num(s)/den(s)

    Splits the num and den polynomials with (iw) applied into real and
    imaginary parts with w applied
    """
    num = sys.num[0][0]
    den = sys.den[0][0]
    num_iw = (1J)**np.arange(len(num) - 1, -1, -1) * num
    den_iw = (1J)**np.arange(len(den) - 1, -1, -1) * den
    return num_iw, den_iw


def _poly_iw_sqr(pol_iw):
    return np.real(np.polymul(pol_iw, pol_iw.conj()))


def _poly_iw_real_crossing(num_iw, den_iw, epsw):
    # Return w where imag(H(iw)) == 0

    # Compute the imaginary part of H = (num.r + j num.i)/(den.r + j den.i)
    test_w = np.polysub(np.polymul(num_iw.imag, den_iw.real),
                        np.polymul(num_iw.real, den_iw.imag))

    # Find the real-valued w > 0 where imag(H(iw)) = 0
    w = np.roots(test_w)
    w = np.real(w[np.isreal(w)])
    w = w[w >= epsw]

    return w


def _poly_iw_mag1_crossing(num_iw, den_iw, epsw):
    # Return w where |H(iw)| == 1, |num(iw)| - |den(iw)| == 0
    w = np.roots(np.polysub(_poly_iw_sqr(num_iw), _poly_iw_sqr(den_iw)))
    w = np.real(w[np.isreal(w)])
    w = w[w > epsw]
    return w


def _poly_iw_wstab(num_iw, den_iw, epsw):
    # Stability margin: minimum distance to point -1
    # find zero derivative. Second derivative needs to be >0
    # to have a minimum
    test_wstabn = _poly_iw_sqr(np.polyadd(num_iw, den_iw))
    test_wstabd = _poly_iw_sqr(den_iw)
    test_wstab = np.polysub(
        np.polymul(np.polyder(test_wstabn), test_wstabd),
        np.polymul(np.polyder(test_wstabd), test_wstabn))

    # find the solutions, for positive omega, and only real ones
    wstab = np.roots(test_wstab)
    wstab = np.real(wstab[np.isreal(wstab)])
    wstab = wstab[wstab > epsw]

    # and find the value of the 2nd derivative there, needs to be positive
    wstabplus = np.polyval(np.polyder(test_wstab), wstab)
    wstab = wstab[wstabplus > 0.]
    return wstab


def _poly_z_invz(sys):
    num = sys.num[0][0]  # num(z) = a_p * z^p + a_(p-1) * z^(p-1) + ... + a_0
    den = sys.den[0][0]  # num(z) = b_q * z^p + b_(q-1) * z^(q-1) + ... + b_0
    p_q = len(num) - len(den)
    if p_q > 0:
        raise ValueError("Not a proper transfer function: Denominator must "
                         "have equal or higher order than numerator.")
    num_inv_zp = num[::-1]  # num(1/z) * z^p
    den_inv_zq = den[::-1]  # den(1/z) * z^q
    return num, den, num_inv_zp, den_inv_zq, p_q, sys.dt


def _z_filter(z, dt, eps):
    # z = exp(1J w dt)
    # |z| == 1 with some float precision tolerance
    z = z[np.abs(np.abs(z) - 1.) < eps]
    zarg = np.angle(z)
    zidx = (0 <= zarg) * (zarg < np.pi)
    omega = zarg[zidx] / dt
    return z[zidx], omega


def _poly_z_real_crossing(num, den, num_inv_zp, den_inv_zq, p_q, dt, epsw):
    # H(z)==H(1/z), num(z)*den(1/z) == num(1/z)*den(z)
    p1 = np.polymul(num, den_inv_zq)
    p2 = np.polymul(num_inv_zp, den)
    if p_q < 0:
        # * z**(-p_q)
        x = [1] + [0] * (-p_q)
        p2 = np.polymul(p2, x)
    z = np.roots(np.polysub(p1, p2))
    eps = np.finfo(float).eps**(1 / len(p2))
    z, w = _z_filter(z, dt, eps)
    z = z[w >= epsw]
    w = w[w >= epsw]
    return z, w


def _poly_z_mag1_crossing(num, den, num_inv_zp, den_inv_zq, p_q, dt, epsw):
    # |H(z)| = 1, H(z)*H(1/z)=1, num(z)*num(1/z) == den(z)*den(1/z)
    p1 = np.polymul(num, num_inv_zp)
    p2 = np.polymul(den, den_inv_zq)
    if p_q < 0:
        # * z**(-p_q)
        x = [1] + [0] * (-p_q)
        p1 = np.polymul(p1, x)
    z = np.roots(np.polysub(p1, p2))
    eps = np.finfo(float).eps**(1 / len(p2))
    z, w = _z_filter(z, dt, eps)
    z = z[w > epsw]
    w = w[w > epsw]
    return z, w


def _poly_z_wstab(num, den, num_inv_zp, den_inv_zq, p_q, dt, epsw):
    # Stability margin: Minimum distance to -1

    # TODO: Find a way to solve for z or omega analytically with given
    # polynomials
    # d|1 + H(z)|/dz = 0, or d|1 + H(exp(iwdt))|/dw = 0

    # optimization function to minimize
    def fun(wdt):
        with np.errstate(all='ignore'):  # den=0 is okay
            return np.abs(1 + (np.polyval(num, np.exp(1J * wdt)) /
                               np.polyval(den, np.exp(1J * wdt))))

    # find initial guess
    wdt_v = np.geomspace(1e-4, 2 * np.pi, num=100)
    wdt0 = wdt_v[np.argmin(fun(wdt_v))]

    # Use `minimize` instead of univariate `minimize_scalars` because we want
    # to provide some initial value in order to not converge on frequencies
    # with extremely low gradients.
    res = sp.optimize.minimize(
        fun=fun,
        x0=[wdt0],
        bounds=[(0, 2 * np.pi)])
    if res.success:
        wdt = res.x
        z = np.exp(1J * wdt)
        w = wdt / dt
    else:
        z = np.array([])
        w = np.array([])

    return z, w


def _likely_numerical_inaccuracy(sys):
    # crude, conservative check for if
    # num(z)*num(1/z) << den(z)*den(1/z) for DT systems
    num, den, num_inv_zp, den_inv_zq, p_q, dt = _poly_z_invz(sys)
    p1 = np.polymul(num, num_inv_zp)
    p2 = np.polymul(den, den_inv_zq)
    if p_q < 0:
        # * z**(-p_q)
        x = [1] + [0] * (-p_q)
        p1 = np.polymul(p1, x)
    return np.linalg.norm(p1) < 1e-4 * np.linalg.norm(p2)

# Took the framework for the old function by
# Sawyer B. Fuller <minster@uw.edu>, removed a lot of the innards
# and replaced with analytical polynomial functions for LTI systems.
#
# The idea for the frequency data solution copied/adapted from
# https://github.com/alchemyst/Skogestad-Python/blob/master/BODE.py
# Rene van Paassen <rene.vanpaassen@gmail.com>
#
# RvP, July 8, 2014, corrected to exclude phase=0 crossing for the gain
#                    margin polynomial
#
# RvP, July 8, 2015, augmented to calculate all phase/gain crossings with
#                    frd data. Correct to return smallest phase
#                    margin, smallest gain margin and their frequencies
#
# RvP, Jun 10, 2017, modified the inclusion of roots found for phase crossing
#                    to include all >= 0, made subsequent calc insensitive to
#                    div by 0.  Also changed the selection of which crossings
#                    to return on basis of "A note on the Gain and Phase
#                    Margin Concepts" Journal of Control and Systems
#                    Engineering, Yazdan Bavafi-Toosi, Dec 2015, vol 3 issue
#                    1, pp 51-59, closer to Matlab behavior, but not
#                    completely identical in edge cases, which don't cross but
#                    touch gain=1.
#
# BG, Nov 9, 2020,   removed duplicate implementations of the same code
#                    for crossover frequencies and enhanced to handle discrete
#                    systems


# TODO: consider handling sysdata similar to margin (via *sysdata?)
def stability_margins(sysdata, returnall=False, epsw=0.0, method='best'):
    """Stability margins and associated crossover frequencies.

    Parameters
    ----------
    sysdata : LTI system or 3-tuple of array_like
        Linear SISO system representing the loop transfer function.
        Alternatively, a three tuple of the form (mag, phase, omega)
        providing the frequency response can be passed.
    returnall : bool, optional
        If true, return all margins found. If False (default), return only the
        minimum stability margins. For frequency data or FRD systems, only
        margins in the given frequency region can be found and returned.
    epsw : float, optional
        Frequencies below this value (default 0.0) are considered static gain,
        and not returned as margin.
    method : string, optional
        Method to use (default is 'best'):

        * 'poly': use polynomial method if passed a `LTI` system.
        * 'frd': calculate crossover frequencies using numerical
          interpolation of a `FrequencyResponseData` representation
          of the system if passed a `LTI` system.
        * 'best': use the 'poly' method if possible, reverting to 'frd' if
          it is detected that numerical inaccuracy is likely to arise in the
          'poly' method for for discrete-time systems.

    Returns
    -------
    gm : float or array_like
        Gain margin.
    pm : float or array_like
        Phase margin.
    sm : float or array_like
        Stability margin, the minimum distance from the Nyquist plot to -1.
    wpc : float or array_like
        Phase crossover frequency (where phase crosses -180 degrees), which is
        associated with the gain margin.
    wgc : float or array_like
        Gain crossover frequency (where gain crosses 1), which is associated
        with the phase margin.
    wms : float or array_like
        Stability margin frequency (where Nyquist plot is closest to -1).

    Notes
    -----
    The gain margin is determined by the gain of the loop transfer function
    at the phase crossover frequency(s), the phase margin is determined by
    the phase of the loop transfer function at the gain crossover
    frequency(s), and the stability margin is determined by the frequency
    of maximum sensitivity (given by the magnitude of 1/(1+L)).

    """
    # TODO: FRD method for cont-time systems doesn't work
    try:
        if isinstance(sysdata, frdata.FRD):
            sys = frdata.FRD(sysdata, smooth=True)
        elif isinstance(sysdata, xferfcn.TransferFunction):
            sys = sysdata
        elif getattr(sysdata, '__iter__', False) and len(sysdata) == 3:
            mag, phase, omega = sysdata
            sys = frdata.FRD(mag * np.exp(1j * phase * math.pi / 180.),
                             omega, smooth=True)
        else:
            sys = xferfcn._convert_to_transfer_function(sysdata)
    except Exception as e:
        print(e)
        raise ValueError("Margin sysdata must be either a linear system or "
                         "a 3-sequence of mag, phase, omega.")

    # check for siso
    if not issiso(sys):
        raise ControlMIMONotImplemented(
            "Can only do margins for SISO system")

    if method == 'frd':
        # convert to FRD if we got a transfer function
        if isinstance(sys, xferfcn.TransferFunction):
            omega_sys = freqplot._default_frequency_range(sys)
            if sys.isctime():
                sys = frdata.FRD(sys, omega_sys)
            else:
                omega_sys = omega_sys[omega_sys < np.pi / sys.dt]
                sys = frdata.FRD(sys, omega_sys, smooth=True)
    elif method == 'best':
        # convert to FRD if anticipated numerical issues
        if isinstance(sys, xferfcn.TransferFunction) and not sys.isctime():
            if _likely_numerical_inaccuracy(sys):
                warn("stability_margins: Falling back to 'frd' method "
                "because of chance of numerical inaccuracy in 'poly' method.",
                stacklevel=2)
                omega_sys = freqplot._default_frequency_range(sys)
                omega_sys = omega_sys[omega_sys < np.pi / sys.dt]
                sys = frdata.FRD(sys, omega_sys, smooth=True)
    elif method != 'poly':
        raise ValueError("method " + method + " unknown")

    if isinstance(sys, xferfcn.TransferFunction):
        if sys.isctime():
            num_iw, den_iw = _poly_iw(sys)
            # frequency for gain margin: phase crosses -180 degrees
            w_180 = _poly_iw_real_crossing(num_iw, den_iw, epsw)
            w180_resp = sys(1J * w_180, warn_infinite=False)  # den=0 is okay

            # frequency for phase margin : gain crosses magnitude 1
            wc = _poly_iw_mag1_crossing(num_iw, den_iw, epsw)
            wc_resp = sys(1J * wc)

            # stability margin
            wstab = _poly_iw_wstab(num_iw, den_iw, epsw)
            ws_resp = sys(1J * wstab)

        else:  # Discrete Time
            zargs = _poly_z_invz(sys)
            # gain margin
            z, w_180 = _poly_z_real_crossing(*zargs, epsw=epsw)
            w180_resp = sys(z)

            # phase margin
            z, wc = _poly_z_mag1_crossing(*zargs, epsw=epsw)
            wc_resp = sys(z)

            # stability margin
            z, wstab = _poly_z_wstab(*zargs, epsw=epsw)
            ws_resp = sys(z)

        # only keep frequencies where the negative real axis is crossed
        w_180 = w_180[w180_resp <= 0.]
        w180_resp = w180_resp[w180_resp <= 0.]

        # sort
        idx = np.argsort(w_180)
        w_180 = w_180[idx]
        w180_resp = w180_resp[idx]

        idx = np.argsort(wc)
        wc = wc[idx]
        wc_resp = wc_resp[idx]

        idx = np.argsort(wstab)
        wstab = wstab[idx]
        ws_resp = ws_resp[idx]

    else:
        # a bit coarse, have the interpolated frd evaluated again
        def _mod(w):
            """Calculate |G(jw)| - 1"""
            return np.abs(sys(1j * w)) - 1

        def _arg(w):
            """Calculate the phase angle at -180 deg"""
            return np.angle(-sys(1j * w))

        def _dstab(w):
            """Calculate the distance from -1 point"""
            return np.abs(sys(1j * w) + 1.)

        # find the phase crossings ang(H(jw) == -180
        widx = np.where(np.diff(np.sign(_arg(sys.omega))))[0]
        widx = widx[np.real(sys(1j * sys.omega[widx])) <= 0]
        w_180 = np.array(
            [sp.optimize.brentq(_arg, sys.omega[i], sys.omega[i+1])
             for i in widx])
        w180_resp = sys(1j * w_180)

        # Find all crossings, note that this depends on omega having
        # a correct range
        widx = np.where(np.diff(np.sign(_mod(sys.omega))))[0]
        wc = np.array(
            [sp.optimize.brentq(_mod, sys.omega[i], sys.omega[i+1])
             for i in widx])
        wc_resp = sys(1j * wc)

        # find all stab margins?
        widx, = np.where(np.diff(np.sign(np.diff(_dstab(sys.omega)))) > 0)
        wstab = np.array(
            [sp.optimize.minimize_scalar(
                _dstab, bracket=(sys.omega[i], sys.omega[i+1])).x
             for i in widx])
        wstab = wstab[(wstab >= sys.omega[0]) * (wstab <= sys.omega[-1])]
        ws_resp = sys(1j * wstab)

    with np.errstate(all='ignore'):  # |G|=0 is okay and yields inf
        GM = 1. / np.abs(w180_resp)
    PM = np.remainder(np.angle(wc_resp, deg=True), 360.) - 180.
    SM = np.abs(ws_resp + 1.)

    if returnall:
        return GM, PM, SM, w_180, wc, wstab
    else:
        if GM.shape[0] and not np.isinf(GM).all():
            with np.errstate(all='ignore'):
                gmidx = np.where(np.abs(np.log(GM)) ==
                                 np.min(np.abs(np.log(GM))))
        else:
            gmidx = -1
        if PM.shape[0]:
            pmidx = np.where(np.abs(PM) == np.amin(np.abs(PM)))[0]
        return (
            (not gmidx != -1 and float('inf')) or GM[gmidx][0],
            (not PM.shape[0] and float('inf')) or PM[pmidx][0],
            (not SM.shape[0] and float('inf')) or np.amin(SM),
            (not gmidx != -1 and float('nan')) or w_180[gmidx][0],
            (not wc.shape[0] and float('nan')) or wc[pmidx][0],
            (not wstab.shape[0] and float('nan')) or
            wstab[SM == np.amin(SM)][0])


# Contributed by Steffen Waldherr <waldherr@ist.uni-stuttgart.de>
def phase_crossover_frequencies(sys):
    """Compute Nyquist plot real-axis crossover frequencies and gains.

    Parameters
    ----------
    sys : LTI
        SISO LTI system.

    Returns
    -------
    omega : ndarray
        1d array of (non-negative) frequencies where Nyquist plot
        intersects the real axis.
    gains : ndarray
        1d array of corresponding gains.

    Examples
    --------
    >>> G = ct.tf([1], [1, 2, 3, 4])
    >>> x_omega, x_gain = ct.phase_crossover_frequencies(G)

    """
    # Convert to a transfer function
    tf = xferfcn._convert_to_transfer_function(sys)

    if not issiso(tf):
        raise ControlMIMONotImplemented(
            "Can only calculate crossovers for SISO system")

    # Compute frequencies that we cross over the real axis
    if sys.isctime():
        num_iw, den_iw = _poly_iw(tf)
        omega = _poly_iw_real_crossing(num_iw, den_iw, 0.)

        # using real() to avoid rounding errors and results like 1+0j
        gains = np.real(sys(omega * 1j, warn_infinite=False))
    else:
        zargs = _poly_z_invz(sys)
        z, omega = _poly_z_real_crossing(*zargs, epsw=0.)
        gains = np.real(sys(z, warn_infinite=False))

    return omega, gains


def margin(*args):
    """
    margin(sys) \
    margin(mag, phase, omega)

    Gain and phase margins and associated crossover frequencies.

    Can be called as ``margin(sys)`` where `sys` is a SISO LTI system or
    ``margin(mag, phase, omega)``.

    Parameters
    ----------
    sys : `StateSpace` or `TransferFunction`
        Linear SISO system representing the loop transfer function.
    mag, phase, omega : sequence of array_like
        Input magnitude, phase (in deg.), and frequencies (rad/sec) from
        bode frequency response data.

    Returns
    -------
    gm : float
        Gain margin.
    pm : float
        Phase margin (in degrees).
    wcg : float or array_like
        Crossover frequency associated with gain margin (phase crossover
        frequency), where phase crosses below -180 degrees.
    wcp : float or array_like
        Crossover frequency associated with phase margin (gain crossover
        frequency), where gain crosses below 1.

    Margins are calculated for a SISO open-loop system.

    If there is more than one gain crossover, the one at the smallest margin
    (deviation from gain = 1), in absolute sense, is returned. Likewise the
    smallest phase margin (in absolute sense) is returned.

    Examples
    --------
    >>> G = ct.tf(1, [1, 2, 1, 0])
    >>> gm, pm, wcg, wcp = ct.margin(G)

    """
    if len(args) == 1:
        sys = args[0]
        margin = stability_margins(sys)
    elif len(args) == 3:
        margin = stability_margins(args)
    else:
        raise ValueError("Margin needs 1 or 3 arguments; received %i."
                         % len(args))

    return margin[0], margin[1], margin[3], margin[4]


def disk_margins(L, omega, skew=0.0, returnall=False):
    """Disk-based stability margins of loop transfer function.

    Parameters
    ----------
    L : `StateSpace` or `TransferFunction`
        Linear SISO or MIMO loop transfer function.
    omega : sequence of array_like
        1D array of (non-negative) frequencies (rad/s) at which
        to evaluate the disk-based stability margins.
    skew : float or array_like, optional
        Skew parameter(s) for disk margin (default = 0.0):

        * skew = 0.0 "balanced" sensitivity function 0.5*(S - T)
        * skew = 1.0 sensitivity function S
        * skew = -1.0 complementary sensitivity function T

    returnall : bool, optional
        If True, return frequency-dependent margins.
        If False (default), return worst-case (minimum) margins.

    Returns
    -------
    DM : float or array_like
        Disk margin.
    DGM : float or array_like
        Disk-based gain margin.
    DPM : float or array_like
        Disk-based phase margin.

    Examples
    --------
    >> omega = np.logspace(-1, 3, 1001)
    >> P = control.ss([[0, 10], [-10, 0]], np.eye(2), [[1, 10],
    [-10, 1]], 0)
    >> K = control.ss([], [], [], [[1, -2], [0, 1]])
    >> L = P * K
    >> DM, DGM, DPM = control.disk_margins(L, omega, skew=0.0)
    """

    # First argument must be a system
    if not isinstance(L, (statesp.StateSpace, xferfcn.TransferFunction)):
        raise ValueError(
            "Loop gain must be state-space or transfer function object")

    # Loop transfer function must be square
    if statesp.ss(L).B.shape[1] != statesp.ss(L).C.shape[0]:
        raise ValueError("Loop gain must be square (n_inputs = n_outputs)")

    # Need slycot if L is MIMO, for mu calculation
    if not L.issiso() and ab13md == None:
        raise ControlMIMONotImplemented(
            "Need slycot to compute MIMO disk_margins")

    # Get dimensions of feedback system
    num_loops = statesp.ss(L).C.shape[0]
    I = statesp.ss([], [], [], np.eye(num_loops))

    # Loop sensitivity function
    S = I.feedback(L)

    # Compute frequency response of the "balanced" (according
    # to the skew parameter "sigma") sensitivity function [1-2]
    ST = S + 0.5 * (skew - 1) * I
    ST_mag, ST_phase, _ = ST.frequency_response(omega)
    ST_jw = (ST_mag * np.exp(1j * ST_phase))
    if not L.issiso():
        ST_jw = ST_jw.transpose(2, 0, 1)

    # Frequency-dependent complex disk margin, computed using
    # upper bound of the structured singular value, a.k.a. "mu",
    # of (S + (skew - I)/2).
    DM = np.zeros(omega.shape)
    DGM = np.zeros(omega.shape)
    DPM = np.zeros(omega.shape)
    for ii in range(0, len(omega)):
        # Disk margin (a.k.a. "alpha") vs. frequency
        if L.issiso() and ab13md == None:
            # For the SISO case, the norm on (S + (skew - I)/2) is
            # unstructured, and can be computed as the magnitude
            # of the frequency response.
            DM[ii] = 1.0 / ST_mag[ii]
        else:
            # For the MIMO case, the norm on (S + (skew - I)/2)
            # assumes a single complex uncertainty block diagonal
            # uncertainty structure. AB13MD provides an upper bound
            # on this norm at the given frequency omega[ii].
            DM[ii] = 1.0 / ab13md(ST_jw[ii], np.array(num_loops * [1]),
                                  np.array(num_loops * [2]))[0]

        # Disk-based gain margin (dB) and phase margin (deg)
        with np.errstate(divide='ignore', invalid='ignore'):
            # Real-axis intercepts with the disk
            gamma_min = (1 - 0.5 * DM[ii] * (1 - skew)) \
                      / (1 + 0.5 * DM[ii] * (1 + skew))
            gamma_max = (1 + 0.5 * DM[ii] * (1 - skew)) \
                      / (1 - 0.5 * DM[ii] * (1 + skew))

            # Gain margin (dB)
            DGM[ii] = mag2db(np.minimum(1 / gamma_min, gamma_max))
            if np.isnan(DGM[ii]):
                DGM[ii] = float('inf')

            # Phase margin (deg)
            if np.isinf(gamma_max):
                DPM[ii] = 90.0
            else:
                DPM[ii] = (1 + gamma_min * gamma_max) \
                        / (gamma_min + gamma_max)
                if abs(DPM[ii]) >= 1.0:
                    DPM[ii] = float('Inf')
                else:
                    DPM[ii] = np.rad2deg(np.arccos(DPM[ii]))

    if returnall:
        # Frequency-dependent disk margin, gain margin and phase margin
        return DM, DGM, DPM
    else:
        # Worst-case disk margin, gain margin and phase margin
        if DGM.shape[0] and not np.isinf(DGM).all():
            with np.errstate(all='ignore'):
                gmidx = np.where(DGM == np.min(DGM))
        else:
            gmidx = -1

        if DPM.shape[0]:
            pmidx = np.where(DPM == np.min(DPM))

        return (
            float('inf') if DM.shape[0] == 0 else np.amin(DM),
            float('inf') if gmidx == -1 else DGM[gmidx][0],
            float('inf') if DPM.shape[0] == 0 else DPM[pmidx][0])


class DiskMarginResult:
    """Result of SISO/MIMO disk margin analysis.

    Parameters
    ----------
    alpha : float
        Disk margin (inverse of peak skewed sensitivity).
    gain_margin : tuple of float
        Guaranteed simultaneous gain margin ``(g_min, g_max)``.
    phase_margin : float
        Guaranteed simultaneous phase margin in degrees.
    frequency : float
        Critical frequency (rad/s) where the worst-case margin occurs.
    """

    def __init__(self, alpha, gain_margin, phase_margin, frequency):
        self.alpha = float(alpha)
        self.gain_margin = gain_margin
        self.phase_margin = float(phase_margin)
        self.frequency = float(frequency)

    def __repr__(self):
        return (
            f"DiskMarginResult(alpha={self.alpha:.4g}, "
            f"gain_margin={self.gain_margin}, "
            f"phase_margin={self.phase_margin:.4g}, "
            f"frequency={self.frequency:.4g})"
        )


def disk_margin(L, skew=0.0, omega=None):
    """Compute SISO/MIMO disk-based stability margins without Slycot.

    Parameters
    ----------
    L : LTI
        Open-loop transfer function (SISO or square MIMO).
    skew : float, optional
        Skew parameter ``sigma`` (default 0.0 for symmetric margin).
    omega : array_like, optional
        Angular frequencies (rad/s) at which to evaluate ``L``.

    Returns
    -------
    result : DiskMarginResult
        Named result with ``alpha``, ``gain_margin`` ``(g_min, g_max)``,
        ``phase_margin`` (degrees), and ``frequency`` (rad/s).
    """
    if L.ninputs != L.noutputs:
        raise ValueError("Loop transfer function L must be square.")

    if omega is None:
        if L.isdtime(strict=True):
            omega = np.logspace(-3, np.log10(np.pi / L.dt), 400)
        else:
            omega = np.logspace(-3, 3, 400)
    else:
        omega = np.asarray(omega, dtype=float)

    s = (np.exp(1j * omega * L.dt) if L.isdtime(strict=True)
         else 1j * omega)
    L_resp = L(s, squeeze=False)  # shape (n, n, N)

    n = L.ninputs
    I_n = np.eye(n, dtype=complex)
    shift = (1.0 - skew) / 2.0

    max_sv = np.empty(omega.size, dtype=float)
    for k in range(omega.size):
        S_k = np.linalg.inv(I_n + L_resp[:, :, k])
        M_k = S_k - shift * I_n
        max_sv[k] = np.linalg.svd(M_k, compute_uv=False)[0]

    idx_worst = int(np.argmax(max_sv))
    peak_sv = max_sv[idx_worst]
    alpha = float('inf') if peak_sv == 0 else float(1.0 / peak_sv)
    freq_worst = float(omega[idx_worst])

    denom_max = 1.0 - 0.5 * (1.0 + skew) * alpha
    g_max = (float('inf') if denom_max <= 0
             else (1.0 + 0.5 * (1.0 - skew) * alpha) / denom_max)
    g_min = (1.0 - 0.5 * (1.0 + skew) * alpha) / (
        1.0 + 0.5 * (1.0 - skew) * alpha
    )
    g_min = max(0.0, float(g_min))

    if skew == 0.0:
        phi_rad = 2.0 * np.arctan(alpha / 2.0)
    else:
        cos_phi = (1.0 - 0.25 * (1.0 - skew ** 2) * alpha ** 2) / np.sqrt(
            (1.0 + 0.5 * (1.0 - skew) * alpha) ** 2
            * (1.0 - 0.5 * (1.0 + skew) * alpha) ** 2
        ) if denom_max > 0 else -1.0
        phi_rad = np.arccos(np.clip(cos_phi, -1.0, 1.0))

    phase_deg = float(np.degrees(phi_rad))
    return DiskMarginResult(alpha, (g_min, g_max), phase_deg, freq_worst)


@dataclass(init=False)
class AllMarginResult:
    """Result of multi-crossing stability margin analysis.

    Parameters
    ----------
    gain_margin : ndarray
        Gain margins at each phase crossover (linear scale, ``1 / |L(jw_cg)|``).
    gm_frequency : ndarray
        Phase crossover frequencies (rad/s) where phase crosses -180 deg.
    phase_margin : ndarray
        Phase margins (degrees) at each gain crossover.
    pm_frequency : ndarray
        Gain crossover frequencies (rad/s) where ``|L(jw_cp)| == 1``.
    delay_margin : ndarray
        Delay margins (seconds for continuous time, sample periods for discrete
        time) at each gain crossover.
    dm_frequency : ndarray
        Frequencies (rad/s) associated with ``delay_margin`` (equals
        ``pm_frequency``).
    stable : bool or None
        True if the nominal unity-feedback closed-loop system is
        asymptotically stable, False if unstable/marginal, or None
        when closed-loop stability cannot be determined (e.g., FRD input).
    """

    gain_margin: np.ndarray
    gm_frequency: np.ndarray
    phase_margin: np.ndarray
    pm_frequency: np.ndarray
    delay_margin: np.ndarray
    dm_frequency: np.ndarray
    stable: bool | None

    def __init__(
        self,
        gain_margin,
        gm_frequency,
        phase_margin,
        pm_frequency,
        delay_margin,
        dm_frequency,
        stable,
    ):
        self.gain_margin = gain_margin
        self.gm_frequency = gm_frequency
        self.phase_margin = phase_margin
        self.pm_frequency = pm_frequency
        self.delay_margin = delay_margin
        self.dm_frequency = dm_frequency
        self.stable = stable


def _dedup_roots(roots, rtol=1e-9, atol=1e-12):
    """Sort and deduplicate closely spaced root frequencies."""
    if not roots:
        return np.empty(0, dtype=float)
    arr = np.sort(np.asarray(roots, dtype=float))
    kept = [arr[0]]
    for r in arr[1:]:
        if not np.isclose(r, kept[-1], rtol=rtol, atol=atol):
            kept.append(r)
    return np.asarray(kept, dtype=float)


def _dense_allmargin_omega(sys):
    """Build a dense frequency grid capturing resonant features."""
    omega = freqplot._default_frequency_range(
        sys, number_of_samples=2000, feature_periphery_decades=2
    )
    is_dt = sys.isdtime(strict=True)
    dt = (1.0 if sys.dt is True else float(sys.dt)) if is_dt else 0.0

    if not isinstance(sys, frdata.FRD):
        extra = [omega]
        features = np.concatenate((sys.poles(), sys.zeros()))
        for r in features:
            if is_dt:
                if abs(r) > 0:
                    wn = abs(np.angle(r)) / dt
                    if wn > 0 and 0.7 < abs(r) < 1.3:
                        extra.append(np.geomspace(0.8 * wn, 1.25 * wn, 80))
            else:
                wn = abs(r)
                if wn > 0 and abs(r.real) < 0.25 * wn:
                    extra.append(np.geomspace(0.8 * wn, 1.25 * wn, 80))
        if len(extra) > 1:
            omega = np.unique(np.concatenate(extra))

    if is_dt:
        nyq = np.pi / dt
        omega = omega[(omega > 0.0) & (omega < nyq * (1.0 - 1e-7))]
    else:
        omega = omega[omega > 0.0]
    return omega


def allmargin(sys, omega=None):
    """Compute all gain, phase, and delay margins.

    Unlike `margin`, which only reports the smallest margins, ``allmargin``
    returns every 0 dB gain crossover and every -180 deg (mod 360 deg) phase
    crossover over the frequency range.

    Parameters
    ----------
    sys : LTI or `FrequencyResponseData`
        SISO open-loop transfer function, state-space, ZPK, or FRD model.
    omega : array_like, optional
        Frequency grid (rad/s) over which to search for crossings.  If None,
        a dense logarithmic grid (refined near lightly damped poles/zeros) is
        generated automatically.

    Returns
    -------
    result : AllMarginResult
        Dataclass with ``gain_margin``, ``gm_frequency``, ``phase_margin``,
        ``pm_frequency``, ``delay_margin``, ``dm_frequency``, and ``stable``.
    """
    is_frd = isinstance(sys, frdata.FRD)
    if is_frd and getattr(sys, '_ifunc', None) is None:
        sys = frdata.FRD(sys, smooth=True)

    if not issiso(sys):
        raise ControlMIMONotImplemented(
            "Can only compute allmargin for SISO systems"
        )

    is_dt = sys.isdtime(strict=True)
    dt = (1.0 if sys.dt is True else float(sys.dt)) if is_dt else 0.0

    if omega is None:
        if is_frd:
            omega_grid = np.sort(np.asarray(sys.omega, dtype=float))
            if is_dt:
                omega_grid = omega_grid[omega_grid < np.pi / dt]
        else:
            omega_grid = _dense_allmargin_omega(sys)
    else:
        omega_grid = np.sort(np.asarray(omega, dtype=float))
        if omega_grid.ndim != 1 or omega_grid.size < 2:
            raise ValueError("omega must be a 1D array with at least 2 points.")
        if np.any(omega_grid < 0.0):
            raise ValueError("omega frequencies must be non-negative.")

    def _eval_vec(w):
        s = np.exp(1j * w * dt) if is_dt else 1j * w
        resp = sys(s) if is_frd else sys(s, warn_infinite=False)
        return np.asarray(resp).reshape(-1)

    def _eval_scalar(w):
        s = np.exp(1j * w * dt) if is_dt else 1j * w
        resp = sys(s) if is_frd else sys(s, warn_infinite=False)
        return complex(np.asarray(resp).reshape(-1)[0])

    L_grid = _eval_vec(omega_grid)
    mag = np.abs(L_grid)
    with np.errstate(divide='ignore'):
        log_mag = np.where(mag > 0.0, np.log(mag), -700.0)

    # 1. Gain crossovers: log|L(jw)| == 0
    wcp_list = []
    for i in range(omega_grid.size - 1):
        y0, y1 = log_mag[i], log_mag[i + 1]
        if not (np.isfinite(y0) and np.isfinite(y1)):
            continue
        if y0 == 0.0:
            wcp_list.append(omega_grid[i])
        elif y0 * y1 < 0.0:
            try:
                root = sp.optimize.brentq(
                    lambda w: math.log(max(abs(_eval_scalar(w)), 1e-300)),
                    omega_grid[i], omega_grid[i + 1],
                    xtol=1e-12, rtol=1e-12,
                )
                wcp_list.append(root)
            except ValueError:
                pass
    if omega_grid.size > 0 and log_mag[-1] == 0.0:
        wcp_list.append(omega_grid[-1])
    pm_freq = _dedup_roots(wcp_list)

    # 2. Phase crossovers: angle(-L(jw)) == 0 with Re(L(jw)) < 0
    arg_neg = np.angle(-L_grid)
    wcg_list = []
    for i in range(omega_grid.size - 1):
        a0, a1 = arg_neg[i], arg_neg[i + 1]
        if not (np.isfinite(a0) and np.isfinite(a1)):
            continue
        if a0 == 0.0 and np.real(L_grid[i]) < 0.0:
            wcg_list.append(omega_grid[i])
        elif a0 * a1 < 0.0 and abs(a0 - a1) < math.pi:
            try:
                root = sp.optimize.brentq(
                    lambda w: float(np.angle(-_eval_scalar(w))),
                    omega_grid[i], omega_grid[i + 1],
                    xtol=1e-12, rtol=1e-12,
                )
                val = _eval_scalar(root)
                if (np.isfinite(val) and np.real(val) < 0.0
                        and abs(np.imag(val)) <= 1e-6 * abs(val) + 1e-9):
                    wcg_list.append(root)
            except ValueError:
                pass
    if (omega_grid.size > 0 and arg_neg[-1] == 0.0
            and np.real(L_grid[-1]) < 0.0):
        wcg_list.append(omega_grid[-1])
    gm_freq = _dedup_roots(wcg_list)

    # Compute margins
    if gm_freq.size > 0:
        L_cg = _eval_vec(gm_freq)
        with np.errstate(divide='ignore'):
            gm = np.atleast_1d(np.asarray(1.0 / np.abs(L_cg), dtype=float))
    else:
        gm = np.empty(0, dtype=float)

    if pm_freq.size > 0:
        L_cp = _eval_vec(pm_freq)
        pm = np.atleast_1d(np.asarray(
            (np.angle(L_cp, deg=True) % 360.0) - 180.0, dtype=float
        ))
        pm = np.where(pm == -180.0, 180.0, pm)
    else:
        pm = np.empty(0, dtype=float)

    # Closed-loop stability of nominal unity feedback loop
    if isinstance(sys, frdata.FRD):
        stable = None
    else:
        try:
            if sys.has_delay():
                with catch_warnings():
                    simplefilter("ignore")
                    cl = sys.absorb_delay(order=10).feedback(1)
            else:
                cl = sys.feedback(1)
            cl_poles = cl.poles()
            if is_dt:
                stable = bool(np.all(np.abs(cl_poles) < 1.0 - 1e-10))
            else:
                stable = bool(np.all(np.real(cl_poles) < -1e-10))
        except Exception:
            stable = False

    # Delay margins at gain crossovers
    if pm_freq.size > 0:
        pm_eff = np.where((pm < 0.0) & bool(stable), pm + 360.0, pm)
        pm_rad = np.deg2rad(pm_eff)
        with np.errstate(divide='ignore', invalid='ignore'):
            if is_dt:
                dm = np.atleast_1d(np.asarray(pm_rad / (pm_freq * dt), dtype=float))
            else:
                dm = np.atleast_1d(np.asarray(pm_rad / pm_freq, dtype=float))
        dm_freq = pm_freq.copy()
    else:
        dm = np.empty(0, dtype=float)
        dm_freq = np.empty(0, dtype=float)

    return AllMarginResult(
        gain_margin=gm,
        gm_frequency=gm_freq,
        phase_margin=pm,
        pm_frequency=pm_freq,
        delay_margin=dm,
        dm_frequency=dm_freq,
        stable=stable,
    )
