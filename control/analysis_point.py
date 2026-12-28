# analysis_point.py - AnalysisPoint block and loop introspection tools
#
# Classes: AnalysisPoint
# Functions: get_loop_transfer, get_sensitivity, get_comp_sensitivity,
#            get_io_transfer

"""Analysis points and closed-loop introspection for interconnected systems."""

import numpy as np
from scipy.linalg import block_diag

from .nlsys import InterconnectedSystem, _parse_spec
from .statesp import StateSpace

__all__ = [
    'AnalysisPoint',
    'get_loop_transfer',
    'get_sensitivity',
    'get_comp_sensitivity',
    'get_io_transfer',
]


class AnalysisPoint(StateSpace):
    """Identity block for inserting named loop-breaking / probing points.

    An ``AnalysisPoint`` acts as a transparent identity block (:math:`y = u`,
    dimension ``n``) when inserted into an `interconnect` diagram, while
    allowing `get_loop_transfer`, `get_sensitivity`, `get_comp_sensitivity`,
    and `get_io_transfer` to inject virtual disturbances and measure or open
    the feedback loop at that point.

    Parameters
    ----------
    name : str
        Unique name identifying this analysis point in the diagram.
    n : int, optional
        Signal dimension (default 1).
    dt : float or bool or None, optional
        Sampling time (default 0 for continuous time).
    **kwargs : dict, optional
        Additional keyword arguments passed to `StateSpace` (e.g., ``inputs``,
        ``outputs``).
    """

    def __init__(self, name, n=1, dt=0, **kwargs):
        if not isinstance(name, str) or not name:
            raise ValueError("AnalysisPoint name must be a non-empty string.")
        if isinstance(n, bool) or int(n) != n or n < 1:
            raise ValueError("AnalysisPoint dimension n must be a positive integer.")
        n = int(n)
        inputs = kwargs.pop('inputs', n)
        outputs = kwargs.pop('outputs', n)
        super().__init__(
            np.zeros((0, 0)),
            np.zeros((0, n)),
            np.zeros((n, 0)),
            np.eye(n),
            dt=dt,
            name=name,
            inputs=inputs,
            outputs=outputs,
            **kwargs,
        )
        self._is_analysis_point = True
        self.ap_name = name
        self.n = n


def _validate_interconnected(sys):
    if not isinstance(sys, InterconnectedSystem):
        raise TypeError(
            "Expected an InterconnectedSystem (created via interconnect), "
            f"got {type(sys).__name__}."
        )


def _find_analysis_point(sys, ap_name):
    """Return index of AnalysisPoint named `ap_name` in `sys.syslist`, or None."""
    for idx, sub in enumerate(sys.syslist):
        if getattr(sub, '_is_analysis_point', False):
            if getattr(sub, 'ap_name', None) == ap_name or sub.name == ap_name:
                return idx
    return None


def _require_analysis_point(sys, ap_name):
    _validate_interconnected(sys)
    idx = _find_analysis_point(sys, ap_name)
    if idx is None:
        raise ValueError(f"AnalysisPoint '{ap_name}' not found in system.")
    return idx


def _stacked_ss_matrices(sys, open_ap_indices=()):
    """Build block-diagonal (A, B, C, D) across subsystems, opening listed APs."""
    open_set = set(open_ap_indices)
    A_list, B_list, C_list, D_list = [], [], [], []
    for idx, sub in enumerate(sys.syslist):
        if isinstance(sub, StateSpace):
            ss_sub = sub
        else:
            ss_sub = sub.linearize(0, 0)
        A_list.append(np.asarray(ss_sub.A, dtype=float))
        B_list.append(np.asarray(ss_sub.B, dtype=float))
        C_list.append(np.asarray(ss_sub.C, dtype=float))
        if idx in open_set:
            D_list.append(np.zeros((ss_sub.noutputs, ss_sub.ninputs), dtype=float))
        else:
            D_list.append(np.asarray(ss_sub.D, dtype=float))

    A_blk = block_diag(*A_list) if A_list else np.zeros((0, 0))
    B_blk = block_diag(*B_list) if B_list else np.zeros((0, 0))
    C_blk = block_diag(*C_list) if C_list else np.zeros((0, 0))
    D_blk = block_diag(*D_list) if D_list else np.zeros((0, 0))
    return A_blk, B_blk, C_blk, D_blk


def _build_transfer_ss(
    sys,
    K_in,
    K_out,
    D_feedthrough=None,
    open_ap_indices=(),
    inputs=None,
    outputs=None,
):
    """Compute exact StateSpace transfer for rewired interconnection."""
    A_blk, B_blk, C_blk, D_blk = _stacked_ss_matrices(
        sys, open_ap_indices=open_ap_indices
    )
    n_u = D_blk.shape[1]
    n_y = D_blk.shape[0]
    n_x = A_blk.shape[0]
    n_ext_in = K_in.shape[1]
    n_ext_out = K_out.shape[0]

    K_conn = np.asarray(sys.connect_map, dtype=float)
    if n_u > 0:
        M = np.eye(n_u) - K_conn @ D_blk
        try:
            M_inv_Kconn = np.linalg.solve(M, K_conn)
            M_inv_Kin = np.linalg.solve(M, K_in)
        except np.linalg.LinAlgError as exc:
            raise ValueError("Algebraic loop encountered in interconnection.") from exc
        u_C = M_inv_Kconn @ C_blk
        u_D = M_inv_Kin
    else:
        u_C = np.zeros((0, n_x))
        u_D = np.zeros((0, n_ext_in))

    A_cl = A_blk + B_blk @ u_C
    B_cl = B_blk @ u_D

    y_C = C_blk + D_blk @ u_C
    y_D = D_blk @ u_D

    yu_C = np.vstack((y_C, u_C)) if (n_y + n_u) > 0 else np.zeros((0, n_x))
    yu_D = np.vstack((y_D, u_D)) if (n_y + n_u) > 0 else np.zeros((0, n_ext_in))

    C_cl = K_out @ yu_C
    D_cl = K_out @ yu_D
    if D_feedthrough is not None:
        D_cl = D_cl + D_feedthrough

    kw = {'dt': sys.dt}
    if inputs is not None:
        kw['inputs'] = inputs
    if outputs is not None:
        kw['outputs'] = outputs
    if n_ext_out == 0 or n_ext_in == 0:
        D_cl = np.zeros((n_ext_out, n_ext_in), dtype=float)

    return StateSpace(A_cl, B_cl, C_cl, D_cl, **kw)


def _ap_slices(sys, ap_idx):
    sub = sys.syslist[ap_idx]
    n_ap = sub.ninputs
    u0 = sys.input_offset[ap_idx]
    y0 = sys.output_offset[ap_idx]
    return n_ap, slice(u0, u0 + n_ap), slice(y0, y0 + n_ap)


def get_loop_transfer(sys, ap_name, sign=-1):
    """Compute the open-loop transfer function seen at an `AnalysisPoint`.

    Opens the loop at ``ap_name``, injects a test signal downstream of the
    analysis point, and measures the returned signal arriving at the input of
    the analysis point, scaled by ``sign`` (default ``-1`` for negative
    feedback so that :math:`L = K G` or :math:`G K` is returned with positive
    feedback sign convention matching `feedback`).

    Parameters
    ----------
    sys : `InterconnectedSystem`
        Interconnected system containing ``AnalysisPoint(ap_name, ...)``.
    ap_name : str
        Name of the `AnalysisPoint` at which to open the loop.
    sign : int or float, optional
        Feedback sign convention (default ``-1`` for negative feedback).

    Returns
    -------
    L : `StateSpace`
        Open-loop transfer function seen at ``ap_name``.
    """
    ap_idx = _require_analysis_point(sys, ap_name)
    n_ap, u_slice, y_slice = _ap_slices(sys, ap_idx)

    n_u = sum(s.ninputs for s in sys.syslist)
    n_y = sum(s.noutputs for s in sys.syslist)

    K_in = np.asarray(sys.connect_map[:, y_slice], dtype=float)
    K_out = np.zeros((n_ap, n_y + n_u), dtype=float)
    K_out[:, n_y + u_slice.start:n_y + u_slice.stop] = float(sign) * np.eye(n_ap)

    return _build_transfer_ss(sys, K_in, K_out, open_ap_indices=(ap_idx,))


def get_sensitivity(sys, ap_name, sign=-1):
    """Compute the closed-loop sensitivity function :math:`S` at ``ap_name``.

    For negative feedback (``sign=-1``), :math:`S(s) = (I + L(s))^{-1}`,
    corresponding to the transfer from a disturbance injected after
    ``ap_name`` to the post-disturbance signal at ``ap_name``.

    Parameters
    ----------
    sys : `InterconnectedSystem`
        Interconnected system containing ``AnalysisPoint(ap_name, ...)``.
    ap_name : str
        Name of the `AnalysisPoint`.
    sign : int or float, optional
        Feedback sign convention (default ``-1``).

    Returns
    -------
    S : `StateSpace`
        Sensitivity transfer function at ``ap_name``.
    """
    del sign  # Closed-loop sign is encoded in the interconnection map
    ap_idx = _require_analysis_point(sys, ap_name)
    n_ap, u_slice, y_slice = _ap_slices(sys, ap_idx)

    n_u = sum(s.ninputs for s in sys.syslist)
    n_y = sum(s.noutputs for s in sys.syslist)

    K_in = np.asarray(sys.connect_map[:, y_slice], dtype=float)
    K_out = np.zeros((n_ap, n_y + n_u), dtype=float)
    K_out[:, n_y + u_slice.start:n_y + u_slice.stop] = np.eye(n_ap)
    D_feed = np.eye(n_ap, dtype=float)

    return _build_transfer_ss(sys, K_in, K_out, D_feedthrough=D_feed)


def get_comp_sensitivity(sys, ap_name, sign=-1):
    """Compute the closed-loop complementary sensitivity :math:`T = I - S` at ``ap_name``.

    Parameters
    ----------
    sys : `InterconnectedSystem`
        Interconnected system containing ``AnalysisPoint(ap_name, ...)``.
    ap_name : str
        Name of the `AnalysisPoint`.
    sign : int or float, optional
        Feedback sign convention (default ``-1``).

    Returns
    -------
    T : `StateSpace`
        Complementary sensitivity transfer function at ``ap_name``.
    """
    del sign  # Closed-loop sign is encoded in the interconnection map
    ap_idx = _require_analysis_point(sys, ap_name)
    n_ap, u_slice, y_slice = _ap_slices(sys, ap_idx)

    n_u = sum(s.ninputs for s in sys.syslist)
    n_y = sum(s.noutputs for s in sys.syslist)

    K_in = np.asarray(sys.connect_map[:, y_slice], dtype=float)
    K_out = np.zeros((n_ap, n_y + n_u), dtype=float)
    K_out[:, n_y + u_slice.start:n_y + u_slice.stop] = -np.eye(n_ap)

    return _build_transfer_ss(sys, K_in, K_out)


def _as_spec_list(specs):
    if isinstance(specs, str):
        return [specs]
    return list(specs)


def _labels_for_signal(base, count):
    clean = base.replace('.', '_')
    if count == 1:
        return [clean]
    return [f"{clean}[{i}]" for i in range(count)]


def get_io_transfer(sys, inputs, outputs, openings=None):
    """Compute the transfer function between named signals with optional openings.

    Parameters
    ----------
    sys : `InterconnectedSystem`
        Interconnected system created by `interconnect`.
    inputs : str or list of str
        Input signal name(s): may refer to `AnalysisPoint` names, external
        system input labels, or subsystem signal specs (``'sys.sig'``).
    outputs : str or list of str
        Output signal name(s): may refer to `AnalysisPoint` names, external
        system output labels, or subsystem signal specs (``'sys.sig'``).
    openings : str or list of str, optional
        `AnalysisPoint` name(s) at which to break the loop before computing
        the transfer.

    Returns
    -------
    H : `StateSpace`
        State-space realization of the requested I/O transfer function.
    """
    _validate_interconnected(sys)

    open_ap_indices = set()
    if openings is not None:
        for ap_name in _as_spec_list(openings):
            open_ap_indices.add(_require_analysis_point(sys, ap_name))

    n_u = sum(s.ninputs for s in sys.syslist)
    n_y = sum(s.noutputs for s in sys.syslist)

    in_cols = []
    in_labels = []
    ap_input_cols = {}  # ap_idx -> list of column indices in K_in

    col_cursor = 0
    for spec in _as_spec_list(inputs):
        ap_idx = _find_analysis_point(sys, spec)
        if ap_idx is not None:
            n_ap, _, y_slice = _ap_slices(sys, ap_idx)
            K_block = np.asarray(sys.connect_map[:, y_slice], dtype=float)
            in_cols.append(K_block)
            in_labels.extend(_labels_for_signal(spec, n_ap))
            ap_input_cols.setdefault(ap_idx, []).extend(
                range(col_cursor, col_cursor + n_ap)
            )
            col_cursor += n_ap
            continue

        ext_idx = sys._find_signals(spec, sys.input_index)
        if ext_idx is not None:
            K_block = np.asarray(sys.input_map[:, ext_idx], dtype=float)
            in_cols.append(K_block)
            in_labels.extend(sys.input_labels[i] for i in ext_idx)
            col_cursor += len(ext_idx)
            continue

        try:
            sub_idx, indices, gain = _parse_spec(sys.syslist, spec, 'input')
            K_block = np.zeros((n_u, len(indices)), dtype=float)
            for k, sig_i in enumerate(indices):
                K_block[sys.input_offset[sub_idx] + sig_i, k] = float(gain)
            in_cols.append(K_block)
            in_labels.extend(_labels_for_signal(spec, len(indices)))
            col_cursor += len(indices)
            continue
        except ValueError:
            pass

        try:
            sub_idx, indices, gain = _parse_spec(sys.syslist, spec, 'output')
            y_indices = [sys.output_offset[sub_idx] + sig_i for sig_i in indices]
            K_block = float(gain) * np.asarray(sys.connect_map[:, y_indices], dtype=float)
            in_cols.append(K_block)
            in_labels.extend(_labels_for_signal(spec, len(indices)))
            col_cursor += len(indices)
            continue
        except ValueError:
            pass

        raise ValueError(f"Could not resolve input signal '{spec}'.")

    K_in = np.hstack(in_cols) if in_cols else np.zeros((n_u, 0), dtype=float)
    n_ext_in = K_in.shape[1]

    out_rows = []
    out_labels = []
    feedthrough_entries = []  # (row_start, ap_idx, n_ap)

    row_cursor = 0
    for spec in _as_spec_list(outputs):
        ap_idx = _find_analysis_point(sys, spec)
        if ap_idx is not None:
            n_ap, u_slice, _ = _ap_slices(sys, ap_idx)
            K_block = np.zeros((n_ap, n_y + n_u), dtype=float)
            K_block[:, n_y + u_slice.start:n_y + u_slice.stop] = np.eye(n_ap)
            out_rows.append(K_block)
            out_labels.extend(_labels_for_signal(spec, n_ap))
            if ap_idx in ap_input_cols and ap_idx not in open_ap_indices:
                feedthrough_entries.append((row_cursor, ap_idx, n_ap))
            row_cursor += n_ap
            continue

        ext_idx = sys._find_signals(spec, sys.output_index)
        if ext_idx is not None:
            K_block = np.asarray(sys.output_map[ext_idx, :], dtype=float)
            out_rows.append(K_block)
            out_labels.extend(sys.output_labels[i] for i in ext_idx)
            row_cursor += len(ext_idx)
            continue

        try:
            indices, gain = sys._parse_output_spec(spec)
            K_block = np.zeros((len(indices), n_y + n_u), dtype=float)
            for k, sig_i in enumerate(indices):
                K_block[k, sig_i] = float(gain)
            out_rows.append(K_block)
            out_labels.extend(_labels_for_signal(spec, len(indices)))
            row_cursor += len(indices)
            continue
        except ValueError:
            pass

        raise ValueError(f"Could not resolve output signal '{spec}'.")

    K_out = np.vstack(out_rows) if out_rows else np.zeros((0, n_y + n_u), dtype=float)
    n_ext_out = K_out.shape[0]

    D_feed = np.zeros((n_ext_out, n_ext_in), dtype=float)
    for row_start, ap_idx, n_ap in feedthrough_entries:
        cols = ap_input_cols[ap_idx]
        for k in range(n_ap):
            D_feed[row_start + k, cols[k]] += 1.0

    return _build_transfer_ss(
        sys,
        K_in,
        K_out,
        D_feedthrough=D_feed,
        open_ap_indices=open_ap_indices,
        inputs=in_labels,
        outputs=out_labels,
    )
