# pid.py - PID controller representations and auto-tuning
#
# Functions: PID, pid, pidstd, pid2, pidtune

"""PID controller constructors (1-DOF, standard form, 2-DOF) and auto-tuning."""

import numpy as np
import scipy.optimize

from .exception import ControlMIMONotImplemented
from .iosys import issiso
from .xferfcn import TransferFunction

__all__ = ['PID', 'pid', 'pidstd', 'pid2', 'pidtune']

_FORMULA_ALIASES = {
    'forwardeuler': 'ForwardEuler',
    'backwardeuler': 'BackwardEuler',
    'trapezoidal': 'Trapezoidal',
    'tustin': 'Trapezoidal',
}


def _normalize_formula(formula, name='formula'):
    if not isinstance(formula, str):
        raise ValueError(f"{name} must be a string, got {type(formula).__name__}.")
    key = formula.strip().lower().replace('_', '').replace('-', '').replace(' ', '')
    if key not in _FORMULA_ALIASES:
        raise ValueError(
            f"Unknown {name} '{formula}'. Expected 'ForwardEuler', "
            "'BackwardEuler', or 'Trapezoidal'."
        )
    return _FORMULA_ALIASES[key]


def _validate_dt(dt):
    if dt is None or dt == 0:
        return 0, False, 0.0
    if isinstance(dt, bool):
        if dt:
            return True, True, 1.0
        return 0, False, 0.0
    dt_val = float(dt)
    if dt_val < 0.0:
        raise ValueError("Sampling time dt must be non-negative.")
    return dt_val, True, dt_val


def _poly_add_rat(num1, den1, num2, den2):
    """Add two rational polynomials num1/den1 + num2/den2."""
    num = np.polyadd(np.polymul(num1, den2), np.polymul(num2, den1))
    den = np.polymul(den1, den2)
    return num, den


def _discrete_integrator_poly(Ts, formula):
    """Return (num, den) of discrete approximation to 1/s."""
    if formula == 'ForwardEuler':
        return np.array([Ts], dtype=float), np.array([1.0, -1.0], dtype=float)
    if formula == 'BackwardEuler':
        return np.array([Ts, 0.0], dtype=float), np.array([1.0, -1.0], dtype=float)
    # Trapezoidal
    return np.array([0.5 * Ts, 0.5 * Ts], dtype=float), np.array([1.0, -1.0], dtype=float)


def _discrete_derivative_poly(Kd, Tf, Ts, formula):
    """Return (num, den) of discrete approximation to Kd * s / (Tf * s + 1)."""
    if formula == 'ForwardEuler':
        num = np.array([Kd, -Kd], dtype=float)
        if Tf == 0.0:
            den = np.array([Ts], dtype=float)
        else:
            den = np.array([Tf, Ts - Tf], dtype=float)
        return num, den
    if formula == 'BackwardEuler':
        num = np.array([Kd, -Kd], dtype=float)
        den = np.array([Tf + Ts, -Tf], dtype=float)
        return num, den
    # Trapezoidal
    num = np.array([Kd, -Kd], dtype=float)
    den = np.array([Tf + 0.5 * Ts, 0.5 * Ts - Tf], dtype=float)
    return num, den


def _build_pid_num_den(Kp, Ki, Kd, Tf, dt, i_formula, d_formula):
    """Build SISO numerator and denominator arrays for parallel PID."""
    _, is_dt, Ts = _validate_dt(dt)
    if Tf < 0.0:
        raise ValueError("Derivative filter time constant Tf must be non-negative.")

    Kp = float(Kp)
    Ki = float(Ki)
    Kd = float(Kd)
    Tf = float(Tf)

    if not is_dt:
        num = np.array([Kp], dtype=float)
        den = np.array([1.0], dtype=float)
        if Ki != 0.0:
            num, den = _poly_add_rat(
                num, den, np.array([Ki], dtype=float), np.array([1.0, 0.0], dtype=float)
            )
        if Kd != 0.0:
            d_num = np.array([Kd, 0.0], dtype=float)
            d_den = np.array([Tf, 1.0], dtype=float) if Tf > 0.0 else np.array([1.0], dtype=float)
            num, den = _poly_add_rat(num, den, d_num, d_den)
        return num, den

    num = np.array([Kp], dtype=float)
    den = np.array([1.0], dtype=float)
    if Ki != 0.0:
        i_num, i_den = _discrete_integrator_poly(Ts, i_formula)
        num, den = _poly_add_rat(num, den, Ki * i_num, i_den)
    if Kd != 0.0:
        d_num, d_den = _discrete_derivative_poly(Kd, Tf, Ts, d_formula)
        num, den = _poly_add_rat(num, den, d_num, d_den)
    return num, den


class PID(TransferFunction):
    """Parallel-form 1-DOF PID controller.

    Represents the continuous-time controller

    .. math::

        C(s) = K_p + \\frac{K_i}{s} + \\frac{K_d s}{T_f s + 1}

    or its discrete-time counterpart obtained via ``ForwardEuler``,
    ``BackwardEuler``, or ``Trapezoidal`` discretization of the integral
    and derivative terms.

    Parameters
    ----------
    Kp : float, optional
        Proportional gain (default 1.0).
    Ki : float, optional
        Integral gain (default 0.0).
    Kd : float, optional
        Derivative gain (default 0.0).
    Tf : float, optional
        Derivative filter time constant (default 0.0).
    dt : float or bool, optional
        Sampling time (0 for continuous time).
    i_formula : {'ForwardEuler', 'BackwardEuler', 'Trapezoidal'}, optional
        Discretization formula for the integrator.
    d_formula : {'ForwardEuler', 'BackwardEuler', 'Trapezoidal'}, optional
        Discretization formula for the derivative filter.
    """

    def __init__(
        self,
        Kp=1.0,
        Ki=0.0,
        Kd=0.0,
        Tf=0.0,
        dt=0,
        i_formula='ForwardEuler',
        d_formula='ForwardEuler',
        **kwargs,
    ):
        dt_norm, _, _ = _validate_dt(dt)
        i_norm = _normalize_formula(i_formula, 'i_formula')
        d_norm = _normalize_formula(d_formula, 'd_formula')
        num, den = _build_pid_num_den(Kp, Ki, Kd, Tf, dt_norm, i_norm, d_norm)
        super().__init__(num, den, dt_norm, **kwargs)
        self.Kp = float(Kp)
        self.Ki = float(Ki)
        self.Kd = float(Kd)
        self.Tf = float(Tf)
        self.i_formula = i_norm
        self.d_formula = d_norm
        self._Ti_override = None
        self._Td_override = None
        self._N_override = None

    @property
    def Ti(self):
        """Integral time constant ``Kp / Ki`` (``inf`` if ``Ki == 0``)."""
        if self._Ti_override is not None:
            return self._Ti_override
        if self.Ki == 0.0:
            return np.inf
        return self.Kp / self.Ki

    @property
    def Td(self):
        """Derivative time constant ``Kd / Kp``."""
        if self._Td_override is not None:
            return self._Td_override
        if self.Kp == 0.0:
            return 0.0
        return self.Kd / self.Kp

    @property
    def N(self):
        """Derivative filter divisor ``Td / Tf`` (``inf`` if ``Tf == 0``)."""
        if self._N_override is not None:
            return self._N_override
        if self.Tf == 0.0:
            return np.inf
        return self.Td / self.Tf


def pid(
    Kp=1.0,
    Ki=0.0,
    Kd=0.0,
    Tf=0.0,
    dt=0,
    i_formula='ForwardEuler',
    d_formula='ForwardEuler',
    **kwargs,
):
    """Create a parallel-form 1-DOF PID controller.

    Parameters
    ----------
    Kp : float, optional
        Proportional gain (default 1.0).
    Ki : float, optional
        Integral gain (default 0.0).
    Kd : float, optional
        Derivative gain (default 0.0).
    Tf : float, optional
        Derivative filter time constant (default 0.0).
    dt : float or bool, optional
        Sampling time (0 for continuous time, positive float or True for
        discrete time).
    i_formula : {'ForwardEuler', 'BackwardEuler', 'Trapezoidal'}, optional
        Discretization formula for the integrator (default ``'ForwardEuler'``).
    d_formula : {'ForwardEuler', 'BackwardEuler', 'Trapezoidal'}, optional
        Discretization formula for the derivative filter (default
        ``'ForwardEuler'``).

    Returns
    -------
    C : `PID`
        PID controller instance (a subclass of `TransferFunction`).
    """
    return PID(
        Kp=Kp, Ki=Ki, Kd=Kd, Tf=Tf, dt=dt,
        i_formula=i_formula, d_formula=d_formula, **kwargs,
    )


def pidstd(
    Kp=1.0,
    Ti=np.inf,
    Td=0.0,
    N=np.inf,
    dt=0,
    i_formula='ForwardEuler',
    d_formula='ForwardEuler',
    **kwargs,
):
    """Create a standard-form 1-DOF PID controller.

    Represents:

    .. math::

        C(s) = K_p \\left(1 + \\frac{1}{T_i s} + \\frac{T_d s}{(T_d/N) s + 1}\\right)

    Parameters
    ----------
    Kp : float, optional
        Proportional gain (default 1.0).
    Ti : float, optional
        Integral time constant (default ``np.inf``, disabling integral action).
    Td : float, optional
        Derivative time constant (default 0.0).
    N : float, optional
        Derivative filter divisor (default ``np.inf``, ideal derivative).
    dt : float or bool, optional
        Sampling time (0 for continuous time).
    i_formula, d_formula : str, optional
        Discretization formulas for discrete time.

    Returns
    -------
    C : `PID`
        PID controller instance.
    """
    Ti_val = float(Ti)
    Td_val = float(Td)
    N_val = float(N)
    Kp_val = float(Kp)

    if Ti_val <= 0.0:
        raise ValueError("Integral time constant Ti must be positive (or np.inf).")
    if Td_val < 0.0:
        raise ValueError("Derivative time constant Td must be non-negative.")
    if N_val <= 0.0:
        raise ValueError("Derivative filter divisor N must be positive (or np.inf).")

    Ki_val = 0.0 if np.isinf(Ti_val) else Kp_val / Ti_val
    Kd_val = Kp_val * Td_val
    Tf_val = 0.0 if (Td_val == 0.0 or np.isinf(N_val)) else Td_val / N_val

    ctrl = PID(
        Kp=Kp_val, Ki=Ki_val, Kd=Kd_val, Tf=Tf_val, dt=dt,
        i_formula=i_formula, d_formula=d_formula, **kwargs,
    )
    ctrl._Ti_override = Ti_val
    ctrl._Td_override = Td_val
    ctrl._N_override = N_val
    return ctrl


def pid2(
    Kp=1.0,
    Ki=0.0,
    Kd=0.0,
    Tf=0.0,
    b=1.0,
    c=1.0,
    dt=0,
    i_formula='ForwardEuler',
    d_formula='ForwardEuler',
    **kwargs,
):
    """Create a 2-DOF PID controller with setpoint weights.

    Returns a 2-input (``['r', 'y']``), 1-output (``['u']``) `TransferFunction`
    implementing:

    .. math::

        u = K_p (b r - y) + K_i H_I(s)(r - y) + K_d \\frac{s}{T_f s + 1}(c r - y)

    Parameters
    ----------
    Kp, Ki, Kd, Tf : float
        Parallel PID gains and derivative filter time constant.
    b : float, optional
        Proportional setpoint weight (default 1.0).
    c : float, optional
        Derivative setpoint weight (default 1.0).
    dt : float or bool, optional
        Sampling time (0 for continuous time).
    i_formula, d_formula : str, optional
        Discretization formulas for discrete time.
    inputs, outputs : list of str, optional
        Input and output signal names (defaults ``['r', 'y']`` and ``['u']``).

    Returns
    -------
    C : `TransferFunction`
        2-input, 1-output transfer function with inputs ``['r', 'y']`` and
        output ``['u']``.
    """
    dt_norm, _, _ = _validate_dt(dt)
    i_norm = _normalize_formula(i_formula, 'i_formula')
    d_norm = _normalize_formula(d_formula, 'd_formula')

    num_r, den_r = _build_pid_num_den(
        float(b) * float(Kp), Ki, float(c) * float(Kd), Tf, dt_norm, i_norm, d_norm
    )
    num_y, den_y = _build_pid_num_den(
        Kp, Ki, Kd, Tf, dt_norm, i_norm, d_norm
    )

    inputs = kwargs.pop('inputs', ['r', 'y'])
    outputs = kwargs.pop('outputs', ['u'])
    return TransferFunction(
        [[num_r, -num_y]], [[den_r, den_y]], dt_norm,
        inputs=inputs, outputs=outputs, **kwargs,
    )


def _select_auto_wc(plant, ctype, pm_target):
    """Select a reasonable target crossover frequency wc for pidtune."""
    is_dt = plant.isdtime(strict=True)
    dt = (1.0 if plant.dt is True else float(plant.dt)) if is_dt else 0.0

    if is_dt:
        nyq = np.pi / dt
        w_grid = np.geomspace(1e-4 * nyq, 0.7 * nyq, 500)
        resp = np.asarray(
            plant(np.exp(1j * w_grid * dt), warn_infinite=False)
        ).reshape(-1)
        w_ref = float(0.1 * nyq)
    else:
        feats = np.concatenate((np.abs(plant.poles()), np.abs(plant.zeros())))
        feats = feats[feats > 1e-6]
        w_ref = float(np.median(feats)) if feats.size else 1.0
        w_grid = np.geomspace(1e-3 * w_ref, 1e3 * w_ref, 800)
        resp = np.asarray(plant(1j * w_grid, warn_infinite=False)).reshape(-1)

    phase_deg = np.rad2deg(np.unwrap(np.angle(resp)))
    if phase_deg[0] > 180.0:
        phase_deg -= 360.0
    elif phase_deg[0] <= -180.0:
        phase_deg += 360.0

    if ctype == 'P':
        target_phi = -180.0 + pm_target
    elif ctype == 'I':
        target_phi = -90.0 + pm_target
    elif ctype == 'PI':
        target_phi = -130.0 + pm_target
    elif ctype in ('PD', 'PDF'):
        target_phi = -205.0 + pm_target
    else:
        target_phi = -195.0 + pm_target

    diff = phase_deg - target_phi
    idx = np.where(diff[:-1] * diff[1:] <= 0.0)[0]
    if idx.size:
        i = idx[-1]
        return float(0.5 * (w_grid[i] + w_grid[i + 1]))

    mag = np.abs(resp)
    idx0 = np.where((mag[:-1] - 1.0) * (mag[1:] - 1.0) <= 0.0)[0]
    if idx0.size:
        return float(w_grid[idx0[-1]])

    if np.isfinite(mag[0]) and mag[0] > 0.0:
        half = mag <= mag[0] / np.sqrt(2.0)
        if np.any(half):
            return float(w_grid[np.argmax(half)])

    return w_ref


def _solve_pid_gains(Cre, Cim, H_I, H_D):
    """Solve for (Kp, Ki, Kd) >= 0 matching C(sc) = Cre + j*Cim with Kp^2 = 4*Ki*Kd."""
    Ire, Iim = H_I.real, H_I.imag  # Iim < 0
    Dre, Dim = H_D.real, H_D.imag  # Dim > 0

    def kp_ki_from_kd(kd):
        ki = (Cim - kd * Dim) / Iim
        kp = Cre - kd * Dre - ki * Ire
        return kp, ki

    # Feasibility bounds for kp >= 0 and ki >= 0:
    # ki >= 0  <=>  kd >= Cim / Dim (since Iim < 0)
    kd_min = max(0.0, Cim / Dim)

    # kp(kd) = (Cre - Cim * Ire / Iim) - kd * (Dre - Dim * Ire / Iim)
    kp0 = Cre - Cim * (Ire / Iim)
    slope = Dre - Dim * (Ire / Iim)
    if slope > 1e-15:
        kd_max = kp0 / slope
    elif kp0 >= 0.0:
        kd_max = max(kd_min + 1.0, 10.0 * (abs(Cre) + abs(Cim)) / max(Dim, 1e-12))
    else:
        kd_max = -1.0

    if kd_max <= kd_min:
        # Fallback: project to closest feasible (Kp, Ki, Kd) >= 0
        c_mag = np.hypot(Cre, Cim)
        if Cre <= 0.0 and Cim < 0.0:
            return 0.0, c_mag / abs(H_I), 0.0
        if Cre <= 0.0 and Cim >= 0.0:
            return 0.0, 0.0, c_mag / abs(H_D)
        return max(0.0, Cre), 0.0, 0.0

    def eq(kd):
        kp, ki = kp_ki_from_kd(kd)
        return kp * kp - 4.0 * ki * kd

    if eq(kd_min) >= 0.0 and eq(kd_max) <= 0.0:
        kd = scipy.optimize.brentq(eq, kd_min, kd_max, xtol=1e-12, rtol=1e-12)
        kp, ki = kp_ki_from_kd(kd)
    else:
        # Pick kd maximizing Ki while keeping Kp >= 0 (use midpoint if needed)
        res = scipy.optimize.minimize_scalar(
            lambda kd: abs(eq(kd)), bounds=(kd_min, kd_max), method='bounded'
        )
        kd = float(res.x)
        kp, ki = kp_ki_from_kd(kd)

    return max(0.0, float(kp)), max(0.0, float(ki)), max(0.0, float(kd))


def pidtune(plant, controller_type='PI', wc=None, phase_margin=60.0):
    """Tune a SISO PID controller for target crossover and PM.

    Shapes the loop transfer function :math:`L(s) = C(s) G(s)` so that
    :math:`|L(j\\omega_c)| = 1` and :math:`\\angle L(j\\omega_c) = -180^\\circ + \\mathrm{PM}`
    using analytical inversion for ``'P'``, ``'I'``, ``'PI'``, and ``'PD'``,
    and 1D root-finding/optimization with filter :math:`T_f = 1 / (10 \\omega_c)`
    for ``'PID'`` / ``'PIDF'``.

    Parameters
    ----------
    plant : LTI
        SISO plant model (continuous or discrete time).
    controller_type : {'P', 'I', 'PI', 'PD', 'PDF', 'PID', 'PIDF'}, optional
        Controller structure (default ``'PI'``, case-insensitive).
    wc : float, optional
        Target gain crossover frequency (rad/s).  If None, chosen
        automatically from the plant phase/bandwidth characteristics.
    phase_margin : float, optional
        Desired phase margin in degrees (default 60.0).

    Returns
    -------
    C : `PID`
        Tuned PID controller matching the plant's timebase.
    """
    if not issiso(plant):
        raise ControlMIMONotImplemented("pidtune only supports SISO plants.")

    ctype = controller_type.strip().upper()
    valid_types = {'P', 'I', 'PI', 'PD', 'PDF', 'PID', 'PIDF'}
    if ctype not in valid_types:
        raise ValueError(
            f"Unknown controller_type '{controller_type}'. "
            f"Expected one of {sorted(valid_types)}."
        )

    dt_norm, is_dt, Ts = _validate_dt(plant.dt)

    if wc is None:
        wc_val = _select_auto_wc(plant, ctype, float(phase_margin))
    else:
        wc_val = float(wc)
        if wc_val <= 0.0:
            raise ValueError("Target crossover frequency wc must be positive.")
        if is_dt and wc_val >= np.pi / Ts:
            raise ValueError("Target crossover frequency wc must be below Nyquist pi/dt.")

    sc = np.exp(1j * wc_val * Ts) if is_dt else 1j * wc_val
    Gc = complex(np.asarray(plant(sc, warn_infinite=False)).reshape(-1)[0])
    if not np.isfinite(Gc) or abs(Gc) == 0.0:
        raise ValueError("Plant frequency response at wc is zero or infinite.")

    # Check if plant has negative low-frequency gain
    sgn = 1.0
    try:
        dc = complex(
            np.asarray(plant(1.0 + 0j if is_dt else 0j, warn_infinite=False)).reshape(-1)[0]
        )
        if np.isfinite(dc) and abs(dc) > 0.0 and dc.real < 0.0:
            sgn = -1.0
    except Exception:
        pass

    G_eff = sgn * Gc
    theta_req = (
        np.deg2rad(-180.0 + float(phase_margin)) - np.angle(G_eff) + np.pi
    ) % (2.0 * np.pi) - np.pi

    Cre = np.cos(theta_req) / abs(G_eff)
    Cim = np.sin(theta_req) / abs(G_eff)

    # Integrator & filtered derivative basis functions at sc
    if is_dt:
        H_I = Ts / (sc - 1.0)
        Tf = 1.0 / (10.0 * wc_val) if ctype in ('PD', 'PDF', 'PID', 'PIDF') else 0.0
        H_D = 1.0 / (Tf + H_I)
    else:
        H_I = 1.0 / sc
        Tf = 1.0 / (10.0 * wc_val) if ctype in ('PD', 'PDF', 'PID', 'PIDF') else 0.0
        H_D = sc / (Tf * sc + 1.0)

    Kp = 0.0
    Ki = 0.0
    Kd = 0.0

    if ctype == 'P':
        Kp = 1.0 / abs(G_eff)
        Tf = 0.0
    elif ctype == 'I':
        Ki = 1.0 / (abs(G_eff) * abs(H_I))
        Tf = 0.0
    elif ctype == 'PI':
        Tf = 0.0
        Ki = Cim / H_I.imag
        Kp = Cre - Ki * H_I.real
        if Kp < 0.0 or Ki < 0.0:
            if Cim >= 0.0:
                Kp, Ki = 1.0 / abs(G_eff), 0.0
            else:
                Kp, Ki = 0.0, 1.0 / (abs(G_eff) * abs(H_I))
    elif ctype in ('PD', 'PDF'):
        Kd = Cim / H_D.imag
        Kp = Cre - Kd * H_D.real
        if Kp < 0.0 or Kd < 0.0:
            if Cim <= 0.0:
                Kp, Kd = 1.0 / abs(G_eff), 0.0
            else:
                Kp, Kd = 0.0, 1.0 / (abs(G_eff) * abs(H_D))
    else:  # PID / PIDF
        Kp, Ki, Kd = _solve_pid_gains(Cre, Cim, H_I, H_D)

    return PID(
        Kp=sgn * Kp, Ki=sgn * Ki, Kd=sgn * Kd, Tf=Tf, dt=dt_norm,
    )
