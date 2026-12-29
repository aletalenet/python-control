Python Control Systems Library (Fork)
=====================================

This repository (branch ``dev``) is an extended fork of the
`Python Control Systems Library (python-control) <https://github.com/python-control/python-control>`_.
All credit for the core library, architecture, and original documentation goes
to the `python-control authors and contributors <https://github.com/python-control/python-control/blob/main/README.rst>`_.

The Python Control Systems Library is a Python module that implements basic
operations for analysis and design of feedback control systems.

For the upstream project, original installation instructions (PyPI / conda-forge),
and official documentation, please refer to the
`original python-control README <https://github.com/python-control/python-control/blob/main/README.rst>`_.

Features
--------

Core upstream features:

- Linear input/output systems in state-space and frequency domain
- Block diagram algebra: serial, parallel, feedback, and other interconnections
- Time response: initial, step, impulse
- Frequency response: Bode, Nyquist, and Nichols plots
- Control analysis: stability, reachability, observability, stability margins, root locus
- Control design: eigenvalue placement, linear quadratic regulator, sisotool, hinfsyn, rootlocus_pid_designer
- Estimator design: linear quadratic estimator (Kalman filter)
- Nonlinear systems: optimization-based control, describing functions, differential flatness

Additions in this fork (``dev`` branch):

- **Zero-Pole-Gain models:** ``ZeroPolesGain`` (``zpk``) class and ``zpk``/``ss``/``tf`` conversions
- **Discrete resampling & delays:** ``d2d`` resampling, native ``input_delay``/``output_delay``, ZOH fractional delay discretization, ``absorb_delay``, and ``thiran`` all-pass filters
- **Robustness & numerical tools:** SISO/MIMO ``disk_margin`` without Slycot, ``allmargin``, ``prescale``, ``stabsep``, ``passive_index``, ``is_passive``, and ``frdfun``
- **PID & loop introspection:** ``pid``, ``pidstd``, ``pid2``, ``pidtune``, and ``AnalysisPoint`` (``get_loop_transfer``, ``get_sensitivity``, ``get_comp_sensitivity``, ``get_io_transfer``)
- **Descriptor systems:** ``DescriptorStateSpace`` (``dss``)
- **Simulation & performance:** optional native C extension (``control/_native/lti_sim.c``) for discrete-time and variable-``dt`` simulation (``simulate_tv_ss``) with automatic pure-Python fallback, plus Hessenberg batch frequency response

Upstream Links
--------------

- Upstream home page: https://python-control.org
- Upstream repository: https://github.com/python-control/python-control
- Upstream documentation: https://python-control.readthedocs.io/
- Upstream issue tracker: https://github.com/python-control/python-control/issues

Dependencies
------------

Runtime dependencies:

- ``numpy >= 1.23``
- ``scipy >= 1.8``
- ``matplotlib >= 3.6``

Optional runtime dependencies:

- ``slycot >= 0.4.0`` (Fortran/C wrapper for additional MIMO/SLICOT routines)
- ``cvxopt >= 1.2.0`` (for LMI-based passivity/convex optimization routines)

Optional C build dependencies (for ``control/_native/lti_sim.c``):

- A C compiler (e.g., ``gcc``/``clang``) and Python development headers (``python3-dev``)
- ``setuptools``, ``setuptools-scm``, ``wheel``, and ``numpy`` (used by ``setup.py``)

If the native C extension is not compiled, ``python-control`` automatically
falls back to pure-Python/NumPy/SciPy implementations.

Installation
============

Note that ``pip install control`` and ``conda install -c conda-forge control``
install the **upstream** release, not this fork.

Installing from source (this fork)
----------------------------------

Clone this repository on the ``dev`` branch and install it in a Python >= 3.10
environment::

  git clone -b dev https://github.com/aletalenet/python-control.git
  cd python-control
  pip install .

For an editable development install (or to build the optional C extension
in-place)::

  pip install -e . --no-build-isolation
  # or to build only the native C extension in-place:
  python setup.py build_ext --inplace

Article and Citation Information
================================

An `article <https://ieeexplore.ieee.org/abstract/document/9683368>`_ about
the library is available on IEEE Explore. If the Python Control Systems Library helped you in your research, please cite::

  @inproceedings{python-control2021,
    title={The Python Control Systems Library (python-control)},
    author={Fuller, Sawyer and Greiner, Ben and Moore, Jason and
            Murray, Richard and van Paassen, Ren{\'e} and Yorke, Rory},
    booktitle={60th IEEE Conference on Decision and Control (CDC)},
    pages={4875--4881},
    year={2021},
    organization={IEEE}
  }

or the GitHub site: https://github.com/python-control/python-control

Development
===========

Code
----

You can check out the latest development source code of this fork with::

  git clone -b dev https://github.com/aletalenet/python-control.git

Testing
-------

You can run the unit tests with `pytest`_ to make sure that everything is
working correctly.  Inside the source directory, run::

  pytest -v

or to test the installed package::

  pytest --pyargs control -v

.. _pytest: https://docs.pytest.org/

License
-------

This is free software released under the terms of `the BSD 3-Clause
License <https://opensource.org/licenses/BSD-3-Clause>`_.  There is no
warranty; not even for merchantability or fitness for a particular
purpose.  Consult LICENSE for copying conditions.

When code is modified or re-distributed, the LICENSE file should
accompany the code or any subset of it, however small.  As an
alternative, the LICENSE text can be copied within files, if so
desired.

Contributing
------------

Your contributions are welcome!  Simply fork the GitHub repository and send a
`pull request`_.

.. _pull request: https://github.com/python-control/python-control/pulls

Please see the `Developer's Wiki`_ for detailed instructions.

.. _Developer's Wiki: https://github.com/python-control/python-control/wiki

Please follow the `AI Policy of NumPy`_ when writing issues and pull requests.

.. _AI Policy of NumPy: https://numpy.org/doc/stable/dev/ai_policy.html
