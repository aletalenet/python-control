"""Zero-Pole-Gain (ZPK) linear time-invariant system representation."""

import numpy as np
import scipy.signal as sig

from .lti import LTI
from .statesp import StateSpace
from .xferfcn import TransferFunction

__all__ = [
    'ZeroPolesGain',
    'zpk2ss',
    'ss2zpk',
    'zpk2tf',
    'tf2zpk',
]


def _is_2d_nested(seq):
    """Return True if seq is a 2D nested list/tuple/object array."""
    if isinstance(seq, np.ndarray) and seq.dtype == object and seq.ndim == 2:
        return True
    if isinstance(seq, (list, tuple)) and len(seq) > 0:
        first = seq[0]
        if isinstance(first, (list, tuple, np.ndarray)):
            if len(first) > 0 and isinstance(first[0], (list, tuple, np.ndarray)):
                return True
    return False


class ZeroPolesGain(LTI):
    """Linear time-invariant system in Zero-Pole-Gain (ZPK) form.

    Represents a SISO or MIMO transfer function matrix in factored form:
        G_ij(s) = k_ij * prod(s - z_ij) / prod(s - p_ij)
    without expanding into polynomials, preserving numerical accuracy for
    high-order or fast-sampled discrete systems.

    Parameters
    ----------
    zeros : array_like or 2D list of array_like
        System zeros.
    poles : array_like or 2D list of array_like
        System poles.
    gain : float or 2D array_like
        System gain.
    dt : float or None, optional
        Sampling time (default 0 for continuous-time).
    **kwargs : dict, optional
        Additional keyword arguments passed to `LTI`.
    """

    def __init__(self, zeros, poles, gain, dt=0, **kwargs):
        if _is_2d_nested(zeros) or _is_2d_nested(poles) or (
            np.ndim(gain) == 2
        ):
            gain_arr = np.atleast_2d(np.asarray(gain, dtype=float))
            noutputs, ninputs = gain_arr.shape
            z_mat = np.empty((noutputs, ninputs), dtype=object)
            p_mat = np.empty((noutputs, ninputs), dtype=object)
            for i in range(noutputs):
                for j in range(ninputs):
                    z_mat[i, j] = np.asarray(zeros[i][j], dtype=complex).ravel()
                    p_mat[i, j] = np.asarray(poles[i][j], dtype=complex).ravel()
            self._z_mat = z_mat
            self._p_mat = p_mat
            self._k_mat = gain_arr
        else:
            noutputs, ninputs = 1, 1
            z_arr = np.asarray(zeros, dtype=complex).ravel()
            p_arr = np.asarray(poles, dtype=complex).ravel()
            k_val = float(np.asarray(gain).item())
            self._z_mat = np.empty((1, 1), dtype=object)
            self._p_mat = np.empty((1, 1), dtype=object)
            self._z_mat[0, 0] = z_arr
            self._p_mat[0, 0] = p_arr
            self._k_mat = np.array([[k_val]], dtype=float)

        super().__init__(
            inputs=ninputs, outputs=noutputs, dt=dt, **kwargs
        )

    @property
    def z(self):
        """Zeros (1D array for SISO, 2D object array for MIMO)."""
        return self._z_mat[0, 0] if self.issiso() else self._z_mat

    @property
    def p(self):
        """Poles (1D array for SISO, 2D object array for MIMO)."""
        return self._p_mat[0, 0] if self.issiso() else self._p_mat

    @property
    def k(self):
        """Gain (float for SISO, 2D float array for MIMO)."""
        return float(self._k_mat[0, 0]) if self.issiso() else self._k_mat

    def zeros(self):
        """Return system zeros."""
        if self.issiso():
            return self._z_mat[0, 0].copy()
        return np.concatenate(self._z_mat.ravel())

    def poles(self):
        """Return system poles."""
        if self.issiso():
            return self._p_mat[0, 0].copy()
        return np.concatenate(self._p_mat.ravel())

    def _eval_ij(self, i, j, s_arr):
        z_ij = self._z_mat[i, j]
        p_ij = self._p_mat[i, j]
        k_ij = self._k_mat[i, j]

        if z_ij.size == 0:
            num = np.ones_like(s_arr, dtype=complex)
        else:
            num = np.prod(s_arr[:, None] - z_ij[None, :], axis=1)

        if p_ij.size == 0:
            den = np.ones_like(s_arr, dtype=complex)
        else:
            den = np.prod(s_arr[:, None] - p_ij[None, :], axis=1)

        with np.errstate(divide='ignore', invalid='ignore'):
            return k_ij * (num / den)

    def __call__(self, x, squeeze=None, warn_infinite=True):
        """Evaluate the ZPK system at complex frequency/frequencies x.

        Parameters
        ----------
        x : complex or complex array_like
            Complex frequency or array of frequencies.
        squeeze : bool, optional
            If True, remove single-dimensional entries from output.
        warn_infinite : bool, optional
            If True, warn when evaluating at a pole.

        Returns
        -------
        fresp : complex or complex ndarray
            Frequency response value(s).
        """
        s = np.asarray(x, dtype=complex)
        scalar_input = s.ndim == 0
        s_1d = np.atleast_1d(s).ravel()

        out = np.empty(
            (self.noutputs, self.ninputs, s_1d.size), dtype=complex
        )
        for i in range(self.noutputs):
            for j in range(self.ninputs):
                out[i, j, :] = self._eval_ij(i, j, s_1d)

        if scalar_input:
            out = out[:, :, 0]
            if self.has_delay():
                out = self._apply_delays(out, s)
            if squeeze is True or (squeeze is None and self.issiso()):
                return out[0, 0] if self.issiso() else np.squeeze(out)
            return out

        out = out.reshape((self.noutputs, self.ninputs) + s.shape)
        if self.has_delay():
            out = self._apply_delays(out, s)
        if squeeze is True or (squeeze is None and self.issiso()):
            return np.squeeze(out)
        return out

    def frequency_response(self, omega=None, squeeze=None):
        """Evaluate frequency response at angular frequencies omega.

        Parameters
        ----------
        omega : array_like, optional
            Angular frequencies (rad/s).
        squeeze : bool, optional
            If True, remove single-dimensional entries from output.

        Returns
        -------
        response : FrequencyResponseData
            Frequency response data object.
        """
        from .freqplot import frequency_response
        return frequency_response(self, omega=omega, squeeze=squeeze)

    def dcgain(self, warn_infinite=False):
        """Compute the DC gain of the system.

        Parameters
        ----------
        warn_infinite : bool, optional
            If True, warn if the DC gain is infinite.

        Returns
        -------
        gain : float or ndarray
            DC gain of the system.
        """
        s0 = 1.0 + 0j if self.isdtime(strict=True) else 0.0 + 0j
        val = self(s0, squeeze=False)
        val_real = np.real_if_close(val)
        return float(val_real[0, 0]) if self.issiso() else val_real


def zpk(zeros, poles, gain, dt=0, **kwargs):
    """Create a Zero-Pole-Gain (ZPK) LTI system."""
    return ZeroPolesGain(zeros, poles, gain, dt=dt, **kwargs)


def zpk2ss(sys):
    """Convert a ZeroPolesGain system to StateSpace.

    Parameters
    ----------
    sys : `ZeroPolesGain`
        System to convert.

    Returns
    -------
    sys_ss : `StateSpace`
        Equivalent state-space representation.
    """
    if not isinstance(sys, ZeroPolesGain):
        raise TypeError("Expected a ZeroPolesGain system")
    if sys.issiso():
        A, B, C, D = sig.zpk2ss(sys.z, sys.p, sys.k)
        return StateSpace(A, B, C, D, dt=sys.dt)

    # MIMO: block-diagonal realization per channel summed over inputs
    blocks_A, blocks_B, blocks_C = [], [], []
    D_tot = np.zeros((sys.noutputs, sys.ninputs), dtype=float)
    for i in range(sys.noutputs):
        for j in range(sys.ninputs):
            Aij, Bij, Cij, Dij = sig.zpk2ss(
                sys._z_mat[i, j], sys._p_mat[i, j], sys._k_mat[i, j]
            )
            D_tot[i, j] = float(Dij[0, 0])
            n_ij = Aij.shape[0]
            if n_ij > 0:
                B_full = np.zeros((n_ij, sys.ninputs), dtype=float)
                B_full[:, j] = Bij[:, 0]
                C_full = np.zeros((sys.noutputs, n_ij), dtype=float)
                C_full[i, :] = Cij[0, :]
                blocks_A.append(Aij)
                blocks_B.append(B_full)
                blocks_C.append(C_full)

    if not blocks_A:
        return StateSpace(
            np.zeros((0, 0)),
            np.zeros((0, sys.ninputs)),
            np.zeros((sys.noutputs, 0)),
            D_tot,
            dt=sys.dt,
        )

    from scipy.linalg import block_diag
    A = block_diag(*blocks_A)
    B = np.vstack(blocks_B)
    C = np.hstack(blocks_C)
    return StateSpace(A, B, C, D_tot, dt=sys.dt)


def ss2zpk(sys):
    """Convert a StateSpace system to ZeroPolesGain.

    Parameters
    ----------
    sys : `StateSpace`
        System to convert.

    Returns
    -------
    sys_zpk : `ZeroPolesGain`
        Equivalent zero-pole-gain representation.
    """
    if not isinstance(sys, StateSpace):
        raise TypeError("Expected a StateSpace system")
    if sys.issiso():
        z, p, k = sig.ss2zpk(sys.A, sys.B, sys.C, sys.D)
        return ZeroPolesGain(z, p, k, dt=sys.dt)

    z_mat = np.empty((sys.noutputs, sys.ninputs), dtype=object)
    p_mat = np.empty((sys.noutputs, sys.ninputs), dtype=object)
    k_mat = np.zeros((sys.noutputs, sys.ninputs), dtype=float)
    for i in range(sys.noutputs):
        for j in range(sys.ninputs):
            z, p, k = sig.ss2zpk(
                sys.A,
                sys.B[:, j:j + 1],
                sys.C[i:i + 1, :],
                sys.D[i:i + 1, j:j + 1],
            )
            z_mat[i, j] = z
            p_mat[i, j] = p
            k_mat[i, j] = float(np.real_if_close(k))
    return ZeroPolesGain(z_mat, p_mat, k_mat, dt=sys.dt)


def zpk2tf(sys):
    """Convert a ZeroPolesGain system to TransferFunction.

    Parameters
    ----------
    sys : `ZeroPolesGain`
        System to convert.

    Returns
    -------
    sys_tf : `TransferFunction`
        Equivalent transfer function representation.
    """
    if not isinstance(sys, ZeroPolesGain):
        raise TypeError("Expected a ZeroPolesGain system")
    if sys.issiso():
        num, den = sig.zpk2tf(sys.z, sys.p, sys.k)
        return TransferFunction(num, den, dt=sys.dt)

    num_mat = [[None] * sys.ninputs for _ in range(sys.noutputs)]
    den_mat = [[None] * sys.ninputs for _ in range(sys.noutputs)]
    for i in range(sys.noutputs):
        for j in range(sys.ninputs):
            num, den = sig.zpk2tf(
                sys._z_mat[i, j], sys._p_mat[i, j], sys._k_mat[i, j]
            )
            num_mat[i][j] = num
            den_mat[i][j] = den
    return TransferFunction(num_mat, den_mat, dt=sys.dt)


def tf2zpk(sys):
    """Convert a TransferFunction system to ZeroPolesGain.

    Parameters
    ----------
    sys : `TransferFunction`
        System to convert.

    Returns
    -------
    sys_zpk : `ZeroPolesGain`
        Equivalent zero-pole-gain representation.
    """
    if not isinstance(sys, TransferFunction):
        raise TypeError("Expected a TransferFunction system")
    if sys.issiso():
        z, p, k = sig.tf2zpk(sys.num[0][0], sys.den[0][0])
        return ZeroPolesGain(z, p, k, dt=sys.dt)

    z_mat = np.empty((sys.noutputs, sys.ninputs), dtype=object)
    p_mat = np.empty((sys.noutputs, sys.ninputs), dtype=object)
    k_mat = np.zeros((sys.noutputs, sys.ninputs), dtype=float)
    for i in range(sys.noutputs):
        for j in range(sys.ninputs):
            z, p, k = sig.tf2zpk(sys.num[i][j], sys.den[i][j])
            z_mat[i, j] = z
            p_mat[i, j] = p
            k_mat[i, j] = float(np.real_if_close(k))
    return ZeroPolesGain(z_mat, p_mat, k_mat, dt=sys.dt)
