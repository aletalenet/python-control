# dss.py - Descriptor state-space systems (E dx/dt = Ax + Bu, y = Cx + Du)
#
# Classes: DescriptorStateSpace
# Functions: dss

"""Descriptor (generalized) state-space LTI systems."""

from warnings import warn

import numpy as np
import scipy.linalg

from .iosys import _process_iosys_keywords, common_timebase
from .lti import LTI, _process_frequency_response
from .statesp import StateSpace, _convert_to_statespace, _ssmatrix

__all__ = ['DescriptorStateSpace', 'dss']


def _as_dss(obj):
    """Convert an LTI system, scalar, or 2D array to DescriptorStateSpace."""
    if isinstance(obj, DescriptorStateSpace):
        return obj
    if isinstance(obj, StateSpace):
        n = obj.nstates
        return DescriptorStateSpace(
            obj.A, obj.B, obj.C, obj.D, np.eye(n, dtype=float),
            dt=obj.dt, inputs=obj.input_labels, outputs=obj.output_labels,
        )
    try:
        ss_obj = _convert_to_statespace(obj)
        n = ss_obj.nstates
        return DescriptorStateSpace(
            ss_obj.A, ss_obj.B, ss_obj.C, ss_obj.D, np.eye(n, dtype=float),
            dt=ss_obj.dt,
        )
    except Exception as exc:
        raise TypeError(
            f"Cannot convert {type(obj).__name__} to DescriptorStateSpace."
        ) from exc


class DescriptorStateSpace(LTI):
    """DescriptorStateSpace(A, B, C, D, E[, dt])

    Descriptor state-space linear time-invariant system.

    Represents a continuous- or discrete-time descriptor system:

    .. math::

        E \\dot{x} &= A x + B u \\\\
        y &= C x + D u

    where :math:`E` may be singular (algebraic constraints / DAEs).

    Parameters
    ----------
    A, B, C, D, E : array_like
        Descriptor system matrices with compatible dimensions
        (``A`` and ``E`` are ``n x n``, ``B`` is ``n x m``,
        ``C`` is ``p x n``, ``D`` is ``p x m``).
    dt : float or bool or None, optional
        System timebase (0 for continuous time, positive float or True for
        discrete time).
    """

    def __init__(self, *args, **kwargs):
        if len(args) == 1 and isinstance(args[0], DescriptorStateSpace):
            src = args[0]
            A, B, C, D, E = src.A, src.B, src.C, src.D, src.E
            if 'dt' not in kwargs:
                kwargs['dt'] = src.dt
        elif len(args) == 5:
            A, B, C, D, E = args
        elif len(args) == 6:
            A, B, C, D, E, dt = args
            if 'dt' in kwargs:
                warn(f"received multiple dt arguments, using dt={dt}", stacklevel=2)
            kwargs['dt'] = dt
        else:
            raise TypeError(
                f"Expected 1, 5, or 6 positional arguments; received {len(args)}."
            )

        A = _ssmatrix(A, square=True, name="A")
        E = _ssmatrix(E, square=True, name="E")
        if E.shape != A.shape:
            raise ValueError(
                f"Incompatible dimensions of E matrix: expected {A.shape}, got {E.shape}."
            )
        B = _ssmatrix(
            B, axis=0 if np.asarray(B).ndim == 1 and len(B) == A.shape[0] else 1,
            name="B",
        )
        C = _ssmatrix(
            C, axis=1 if np.asarray(C).ndim == 1 and len(C) == A.shape[0] else 0,
            name="C",
        )
        if np.isscalar(D) and D == 0 and B.shape[1] > 0 and C.shape[0] > 0:
            D = np.zeros((C.shape[0], B.shape[1]), dtype=float)
        D = _ssmatrix(D, name="D")

        if D.size > 0 and B.size == 0:
            B = np.zeros((0, D.shape[1]), dtype=float)
        if D.size > 0 and C.size == 0:
            C = np.zeros((D.shape[0], 0), dtype=float)

        n = A.shape[0]
        if n == 0:
            A = A.reshape((0, 0))
            E = E.reshape((0, 0))
            B = B.reshape((0, D.shape[1] if D.size else B.shape[1]))
            C = C.reshape((D.shape[0] if D.size else C.shape[0], 0))

        m = B.shape[1]
        p = C.shape[0]
        if B.shape != (n, m):
            raise ValueError(f"Incompatible B shape {B.shape}; expected ({n}, {m}).")
        if C.shape != (p, n):
            raise ValueError(f"Incompatible C shape {C.shape}; expected ({p}, {n}).")
        if D.shape != (p, m):
            raise ValueError(f"Incompatible D shape {D.shape}; expected ({p}, {m}).")

        defaults = {'inputs': m, 'outputs': p}
        name, inputs, outputs, states, dt = _process_iosys_keywords(
            kwargs, defaults, static=(n == 0)
        )
        if states:
            raise TypeError("states keyword not allowed for DescriptorStateSpace.")

        super().__init__(name=name, inputs=inputs, outputs=outputs, dt=dt, **kwargs)
        self.A = np.array(A, dtype=float, copy=True)
        self.B = np.array(B, dtype=float, copy=True)
        self.C = np.array(C, dtype=float, copy=True)
        self.D = np.array(D, dtype=float, copy=True)
        self.E = np.array(E, dtype=float, copy=True)
        self.nstates = n

    def __str__(self):
        out = (
            f"<{self.__class__.__name__}>: {self.name}\n"
            f"Inputs ({self.ninputs}): {self.input_labels}\n"
            f"Outputs ({self.noutputs}): {self.output_labels}\n"
            f"States: {self.nstates}\n"
        )
        for label, mat in (("A", self.A), ("B", self.B), ("C", self.C), ("D", self.D), ("E", self.E)):
            out += f"\n{label} =\n{mat}\n"
        return out

    def poles(self):
        """Compute finite generalized eigenvalues of ``(A, E)``."""
        n = self.nstates
        if n == 0:
            return np.empty(0, dtype=complex)
        S, T, _, _ = scipy.linalg.qz(self.A, self.E, output='complex')
        alpha = np.diag(S)
        beta = np.diag(T)
        norm_e = max(float(np.linalg.norm(self.E, ord='fro')), 1.0)
        tol = 1e-12 * max(n, 1) * norm_e
        finite_mask = np.abs(beta) > tol
        return alpha[finite_mask] / beta[finite_mask]

    def __call__(self, x, squeeze=None, warn_infinite=True):
        """Evaluate transfer function ``G(s) = C (s E - A)^{-1} B + D``."""
        s_arr = np.asarray(x, dtype=complex)
        s_1d = np.atleast_1d(s_arr).ravel()
        n = self.nstates
        p, m = self.noutputs, self.ninputs
        N = s_1d.size

        if n == 0:
            out = np.broadcast_to(self.D[:, :, None], (p, m, N)).astype(complex, copy=True)
        else:
            M = s_1d[:, None, None] * self.E[None, :, :] - self.A[None, :, :]
            B_batch = np.broadcast_to(self.B[None, :, :], (N, n, m))
            try:
                X = np.linalg.solve(M, B_batch)
                out = np.einsum('pn,knm->pmk', self.C, X) + self.D[:, :, None]
            except np.linalg.LinAlgError:
                out = np.empty((p, m, N), dtype=complex)
                for k, sk in enumerate(s_1d):
                    try:
                        Xk = np.linalg.solve(sk * self.E - self.A, self.B)
                        out[:, :, k] = self.C @ Xk + self.D
                    except np.linalg.LinAlgError:
                        if warn_infinite:
                            warn(
                                f"DescriptorStateSpace singular at s={sk}.",
                                stacklevel=2,
                            )
                        out[:, :, k] = np.full((p, m), np.nan + 1j * np.nan)

        return _process_frequency_response(self, x, out, squeeze=squeeze)

    def dcgain(self, warn_infinite=False):
        """Compute zero-frequency (DC) gain of the descriptor system.

        Parameters
        ----------
        warn_infinite : bool, optional
            If True, issue a warning when the system has a pole at zero.

        Returns
        -------
        gain : ndarray
            Zero-frequency (DC) gain matrix.
        """
        s0 = 1.0 + 0j if self.isdtime(strict=True) else 0.0 + 0j
        val = self(s0, warn_infinite=warn_infinite)
        return np.real_if_close(val)

    def to_ss(self):
        """Convert to standard `StateSpace` when ``E`` is invertible."""
        n = self.nstates
        if n == 0:
            return StateSpace(
                self.A, self.B, self.C, self.D, dt=self.dt,
                inputs=self.input_labels, outputs=self.output_labels,
            )
        if np.linalg.matrix_rank(self.E) < n:
            raise ValueError(
                "Cannot convert DescriptorStateSpace to StateSpace: E matrix is singular."
            )
        try:
            A_ss = scipy.linalg.solve(self.E, self.A)
            B_ss = scipy.linalg.solve(self.E, self.B)
        except np.linalg.LinAlgError as exc:
            raise ValueError(
                "Cannot convert DescriptorStateSpace to StateSpace: E matrix is singular."
            ) from exc

        return StateSpace(
            A_ss, B_ss, self.C.copy(), self.D.copy(), dt=self.dt,
            inputs=self.input_labels, outputs=self.output_labels,
        )

    def __neg__(self):
        return DescriptorStateSpace(
            self.A, self.B, -self.C, -self.D, self.E, dt=self.dt
        )

    def __pos__(self):
        return DescriptorStateSpace(self)

    def __add__(self, other):
        if isinstance(other, (int, float, complex, np.number)):
            other = np.full((self.noutputs, self.ninputs), float(other))
        try:
            other_d = _as_dss(other)
        except TypeError:
            return NotImplemented

        if self.shape != other_d.shape:
            raise ValueError(
                f"Incompatible dimensions for parallel connection: "
                f"{self.shape} vs {other_d.shape}."
            )
        dt = common_timebase(self.dt, other_d.dt)
        E = scipy.linalg.block_diag(self.E, other_d.E)
        A = scipy.linalg.block_diag(self.A, other_d.A)
        B = np.vstack((self.B, other_d.B))
        C = np.hstack((self.C, other_d.C))
        D = self.D + other_d.D
        return DescriptorStateSpace(A, B, C, D, E, dt=dt)

    def __radd__(self, other):
        return self.__add__(other)

    def __sub__(self, other):
        return self.__add__(-_as_dss(other) if not isinstance(other, (int, float, complex, np.number)) else -other)

    def __rsub__(self, other):
        return (-self).__add__(other)

    def __mul__(self, other):
        """Series connection ``self * other`` (input -> other -> self -> output)."""
        if isinstance(other, (int, float, complex, np.number)):
            other = np.eye(self.ninputs) * float(other)
        try:
            other_d = _as_dss(other)
        except TypeError:
            return NotImplemented

        if self.ninputs != other_d.noutputs:
            raise ValueError(
                f"Incompatible dimensions for series connection: "
                f"{self.shape} * {other_d.shape}."
            )
        dt = common_timebase(self.dt, other_d.dt)
        # Input -> other_d (sys1) -> self (sys2) -> output
        E = scipy.linalg.block_diag(other_d.E, self.E)
        A = np.block([
            [other_d.A, np.zeros((other_d.nstates, self.nstates))],
            [self.B @ other_d.C, self.A],
        ])
        B = np.vstack((other_d.B, self.B @ other_d.D))
        C = np.hstack((self.D @ other_d.C, self.C))
        D = self.D @ other_d.D
        return DescriptorStateSpace(A, B, C, D, E, dt=dt)

    def __rmul__(self, other):
        """Series connection ``other * self`` (input -> self -> other -> output)."""
        if isinstance(other, (int, float, complex, np.number)):
            other = np.eye(self.noutputs) * float(other)
        try:
            other_d = _as_dss(other)
        except TypeError:
            return NotImplemented
        return other_d.__mul__(self)

    def series(self, other):
        """Series interconnection ``other * self``.

        Parameters
        ----------
        other : `DescriptorStateSpace`, `StateSpace`, or array_like
            Downstream system in series with ``self``.

        Returns
        -------
        sys : `DescriptorStateSpace`
            Series interconnection.
        """
        return _as_dss(other).__mul__(self)

    def parallel(self, other):
        """Parallel interconnection ``self + other``.

        Parameters
        ----------
        other : `DescriptorStateSpace`, `StateSpace`, or array_like
            System in parallel with ``self``.

        Returns
        -------
        sys : `DescriptorStateSpace`
            Parallel interconnection.
        """
        return self.__add__(other)

    def feedback(self, other=1, sign=-1):
        """Feedback interconnection of two descriptor systems.

        Parameters
        ----------
        other : `DescriptorStateSpace`, `StateSpace`, or scalar, optional
            Feedback system (default 1).
        sign : int or float, optional
            Feedback sign convention (default -1).

        Returns
        -------
        sys : `DescriptorStateSpace`
            Closed-loop descriptor system.
        """
        if isinstance(other, (int, float, complex, np.number)):
            if self.ninputs != self.noutputs:
                raise ValueError("Scalar feedback requires square forward system.")
            other = np.eye(self.ninputs) * float(other)
        other_d = _as_dss(other)

        if self.noutputs != other_d.ninputs or self.ninputs != other_d.noutputs:
            raise ValueError(
                f"Incompatible dimensions for feedback: {self.shape} and {other_d.shape}."
            )
        dt = common_timebase(self.dt, other_d.dt)
        s = float(sign)
        p1, m1 = self.noutputs, self.ninputs
        M = np.eye(p1) - s * (self.D @ other_d.D)

        try:
            # Standard non-singular feedback loop
            Minv_C1 = np.linalg.solve(M, self.C)
            Minv_D1_C2 = np.linalg.solve(M, self.D @ other_d.C)
            Minv_D1 = np.linalg.solve(M, self.D)

            y1_C1 = Minv_C1
            y1_C2 = s * Minv_D1_C2
            y1_D = Minv_D1

            u1_C1 = s * (other_d.D @ y1_C1)
            u1_C2 = s * (other_d.C + other_d.D @ y1_C2)
            u1_D = np.eye(m1) + s * (other_d.D @ y1_D)

            E = scipy.linalg.block_diag(self.E, other_d.E)
            A = np.block([
                [self.A + self.B @ u1_C1, self.B @ u1_C2],
                [other_d.B @ y1_C1, other_d.A + other_d.B @ y1_C2],
            ])
            B = np.vstack((self.B @ u1_D, other_d.B @ y1_D))
            C = np.hstack((y1_C1, y1_C2))
            D = y1_D
        except np.linalg.LinAlgError:
            # Exact algebraic descriptor augmentation when M is singular:
            # States: [x1, x2, y1], algebraic eq: -M * y1 + C1 x1 + s D1 C2 x2 + D1 r = 0
            n1, n2 = self.nstates, other_d.nstates
            E = scipy.linalg.block_diag(self.E, other_d.E, np.zeros((p1, p1)))
            A = np.block([
                [self.A, s * self.B @ other_d.C, s * self.B @ other_d.D],
                [np.zeros((n2, n1)), other_d.A, other_d.B],
                [self.C, s * self.D @ other_d.C, -M],
            ])
            B = np.vstack((self.B, np.zeros((n2, m1)), self.D))
            C = np.hstack((np.zeros((p1, n1 + n2)), np.eye(p1)))
            D = np.zeros((p1, m1))

        return DescriptorStateSpace(A, B, C, D, E, dt=dt)


def dss(*args, **kwargs):
    """dss(A, B, C, D, E[, dt])

    Create a `DescriptorStateSpace` system.

    Parameters
    ----------
    A, B, C, D, E : array_like
        Descriptor state-space matrices for
        :math:`E \\dot{x} = A x + B u`, :math:`y = C x + D u`.
    dt : float or bool or None, optional
        System timebase (0 for continuous time, positive float or True for
        discrete time).

    Returns
    -------
    sys : `DescriptorStateSpace`
        Descriptor state-space system.
    """
    return DescriptorStateSpace(*args, **kwargs)
