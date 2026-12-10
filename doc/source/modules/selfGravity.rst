.. _selfGravityModule:

Self Gravity module
===================

Equations solved and method
---------------------------

The ``SelfGravity`` module implements the computation of a self-gravitational potential generated
by the gas distribution. Physically, it solves for the potential :math:`\psi_{SG}` that satisfies the
Poisson equation

:math:`\Delta \psi_{SG}=4\pi G_c\,\rho` (where :math:`G_c` is the gravitational constant in code
units)

This computation becomes relevant when the said gas distribution
is massive enough to influence its own dynamic. This is the case for example in young protoplanetary
discs, which are subject to gravitational instabilities and for which this module was originally designed.

The ``SelfGravity`` module implemented in *Idefix* follows the algorithm of the BIConjugate Gradient
STABilized (BICGSTAB) method, a common iterative method designed to solve sparse linear systems (see for example
Saad, Y. (2003). Iterative methods for sparse linear systems. Society for Industrial and Applied Mathematics.).
This specific method allows to solve the Poisson equation in any dimensions and any geometries.

.. note::
    By default, the selfGravity module uses the BICGSTAB method to invert the Poisson equation.
    However, an optional preconditionning feature (PBICGSTAB) is
    implemented to handle particularly irregular and inhomogeneous grids, that may prevent the
    convergence of the classic BICGSTAB. Note also that a simpler (yet very slow) Jacobi method
    has been left for debug purpose. The user can also try the conjugate gradient and minimal residual
    methods which have been tested successfully and are faster than BICGSTAB for some problems/grids.

The main output of the ``SelfGravity`` module is the addition of the self-gravitational potential inferred from the
gas distribution to the various sources of gravitational potential. At the beginning of every (M)HD step, the module is called to compute
the potential due to the mass distribution at the given time. The potential computed by the ``SelfGravity`` module
is then added to the other potential sources by the ``Gravity`` class (planets, central and user-defined potential).
The computational cost of one selfGravity computation depends on the complexity of the
gravitational field and the speed at which the density field evolves.

Main parameters of the module
-----------------------------

The ``SelfGravity`` module is a submodule of the ``Gravity`` module to compute the gravitationnal potential. Hence, it is enabled
by adding ``selfgravity`` to the ``potential`` in the ``[Gravity]`` block (see :ref:`gravitySection`). The parameters specific to self gravity are to be
set in a dedicated ``[SelfGravity]`` block:

+----------------+-------------------------+---------------------------------------------------------------------------------------------+
|  Entry name    | Parameter type          | Comment                                                                                     |
+================+=========================+=============================================================================================+
| solver         | string                  | | Specifies which solver should be used. Can be ``Jacobi``, ``CG``, ``MINRES``, ``BICGSTAB``|
|                |                         | | which corresponds to Jacobin, conjugate gradient, Minimal residual or bi-conjugate        |
|                |                         | | stabilised method. Note that a preconditionned version is available adding a ``P`` to     |
|                |                         | | the solver  name (e.g. ``PCG`` or ``PBIGCSTAB`` ).                                        |
+----------------+-------------------------+---------------------------------------------------------------------------------------------+
| targetError    | real                    | | Set the error allowed in the residual :math:`r=\Delta\psi_{SG}/(4\pi G_c)-\rho`. The error|
|                |                         | | computation is based on a L2 norm. Default is 1e-2.                                       |
+----------------+-------------------------+---------------------------------------------------------------------------------------------+
| maxIter        | int                     | | Set the maximum number of iterations allowed to the solver to reach convergence. Default  |
|                |                         | | is 1000.                                                                                  |
+----------------+-------------------------+---------------------------------------------------------------------------------------------+
| skip           | int                     | | Set the number of integration cycles between each computation of self-gravity potential.  |
|                |                         | | Default is 1 (i.e. self-gravity is computed at every cycle).                              |
+----------------+-------------------------+---------------------------------------------------------------------------------------------+


Spectral solvers
----------------

Besides the iterative solvers, the module provides spectral (FFT-based) solvers built on
the `heFFTe <https://mdsdk.github.io/heFFTe>`_ library. They are enabled at build time with
the ``Idefix_HEFFTE`` CMake option (heFFTe requires MPI at build time, but the solvers also
work on a single rank), and selected with the ``solver`` entry of the ``[SelfGravity]`` block.
All spectral solvers are fully parallelised (CPU and GPU) and produce bitwise-identical
results across all supported domain decompositions.

+-------------------+-------------------------------------------------------------------------------+
| solver            | Method                                                                        |
+===================+===============================================================================+
| ``FFT``           | Periodic Cartesian grid, any dimensionality. The potential is obtained by     |
|                   | multiplying the density transform by :math:`-1/k^2`.                          |
+-------------------+-------------------------------------------------------------------------------+
| ``FFTShearingBox2D`` | 2D shearing box (razor-thin or Bessel kernel, see below).                  |
+-------------------+-------------------------------------------------------------------------------+
| ``FFTShearingBox3D`` | 3D shearing box with vertical vacuum boundary conditions                   |
|                   | (the VGF-HybridBC method of Rendon Restrepo & Gressel 2026, A&A 706, A65).   |
+-------------------+-------------------------------------------------------------------------------+
| ``FFTPolarDisk2D`` | 2D polar disc: the log-polar Bessel-kernel solver, computing a body force   |
|                   | (no potential). See below.                                                    |
+-------------------+-------------------------------------------------------------------------------+

The shearing-box solvers handle the shear exactly through spectral phases (SAFI): the
azimuthal spectrum of each radial (or x) column is phase-shifted while the other direction
is still real, and the kernel is applied at the sheared in-plane wave number
:math:`k_x \to k_x - \dot\gamma\,k_y`. This makes the pairing between the field shift and the
kernel exact at all shear phases, including after arbitrarily many shear wraps, with no
remap interpolation anywhere.

``FFTShearingBox2D`` options: ``kernel`` (``razor`` or ``razor-thin``, or ``bessel``),
``scaleHeight`` (the disc scale height, mandatory), ``lambda`` (the softening length,
mandatory for ``razor``, must be smaller than the scale height) or ``eta`` (mandatory for
``bessel``). It requires the azimuthal direction to be local: use ``-dec n 1`` with
:math:`n \leq N_y/2+1`. The recommended layout splits X1 only.

``FFTShearingBox3D`` options: ``pipeline`` (``padded``, the default, or ``compact``). The
``padded`` pipeline is the historical method: one distributed transform of the quadrupled
(:math:`4N_z`) grid with the spectral kernel of eq. 14 of Rendon Restrepo & Gressel (2026)
- the exact weights of the discrete problem; it requires ``nproc(X3) = 1``. The ``compact``
pipeline operates on the unpadded grid with pencil transposes and the analytic kernel on
the doubled (:math:`2N_z`) grid: the raw convolution is the midpoint quadrature of the
box-restricted integral, raised to clean 4th order by the kink correction
(:math:`+h_z^2/12\,4\pi G\,\rho`, applied once in real space) and the Euler-Maclaurin
boundary correction (:math:`+h_z^2/24\,4\pi G\,[f'(b)-f'(a)]` per horizontal mode); it
supports any ``-dec n 1 p`` with :math:`nproc(X2) = 1`, including the recommended
single-transpose layout ``-dec 1 1 n``.

``FFTPolarDisk2D``: the spectral self-gravity of a 2D disc on a logarithmically spaced
polar grid, as a body force - the force kernels of Rendon Restrepo et al. (2026, A&A 706,
A279) are convolved with the surface density in the variables
:math:`(\ln r, \varphi)`, the radial direction being zero-padded to :math:`2N_r` so the
cyclic FFT convolution recovers the linear one. Options:

+----------------+-------------+------------------------------------------------------------------------------+
| Entry name     | Type        | Comment                                                                      |
+================+=============+==============================================================================+
| kernel         | string      | The force kernel prescription. ``bessel`` (the default) is implemented;      |
|                |             | ``razor-thin`` and ``smoothing`` are reserved slots.                         |
+----------------+-------------+------------------------------------------------------------------------------+
| aspectRatio    | real        | The disc aspect ratio :math:`H/r` used by the kernels. Mandatory.           |
+----------------+-------------+------------------------------------------------------------------------------+
| indirectTerm   | bool        | Include the indirect force (the acceleration of the coordinate frame),      |
|                |             | computed in the same spectral stage at no extra forward cost. Default false. |
+----------------+-------------+------------------------------------------------------------------------------+
| kernelUpdate   | int         | Rebuild the kernels every n solves from the mean aspect ratio of the flow    |
|                |             | (reduced across all ranks), when it drifts by more than 0.1%. Requires the   |
|                |             | thermal-energy equation of state. Default 0 (build once from aspectRatio).  |
+----------------+-------------+------------------------------------------------------------------------------+

The solver requires ``-dec n 1`` with :math:`n \leq N_\varphi/2+1` and a genuinely
logarithmic radial grid (constant :math:`r_{i+1}/r_i`, verified at start-up). Since it
produces a force rather than a potential, the gravitational work term
:math:`\rho\,\mathbf{v}\cdot\mathbf{f}` enters the energy equation automatically through
the body-force machinery, and no self-gravity boundary condition is needed.

The spectral solvers are validated by the ``SelfGravity`` test suite: ``ShearingWave``
(the linear shearing wave and the exact eigenmode response),
``GaussianMixedBC`` and ``VerticalGaussian`` (the vertical vacuum boundary conditions),
``ExponentialDisk`` (the razor-thin limit of the Bessel kernel against the analytic
exponential disc force of Freeman 1970) and ``PolarGI`` (the gravitational instability
machinery; its smoke variant runs in the suite, the production run is manual).

Boundary conditions on self-gravitating potential
--------------------------------------------------

Solving for the self-gravitating potential require the definition of a boundary condition for said potential. This is done with the entries
``boundary-Xn-dir`` of the ``[SelfGravity]`` block, where ``n`` can be 1, 2 or 3 and is the direction for the boundary condition and ``dir`` can be ``beg`` or ``end`` and
indicates the side of the boundary.

The boundary conditions can be following

+-----------------------+------------------------------------------------------------------------------------------------------------------+
| ``boundary-Xn-dir``   | Comment                                                                                                          |
+=======================+==================================================================================================================+
| nullpot               | Zero potential boundary conditions. The potential is set to zero in the ghost cells.                             |
+-----------------------+------------------------------------------------------------------------------------------------------------------+
| nullgrad              | Zero gradient boundary conditions. The potential in the last active cell is copied in the ghost cells.           |
+-----------------------+------------------------------------------------------------------------------------------------------------------+
| periodic              | Periodic boundary conditions. The potential is copied between beg and end sides of the boundary.                 |
+-----------------------+------------------------------------------------------------------------------------------------------------------+
| axis                  | | Axis boundary condition. Should be used in spherical coordinate in the X2 direction when the domain starts/stop|
|                       | | on the axis.                                                                                                   |
+-----------------------+------------------------------------------------------------------------------------------------------------------+
| origin                | | In spherical coordinates, artificially extends the grid used to compute the potential close to R=0.            |
|                       | | should only be used in X1-beg direction.                                                                       |
+-----------------------+------------------------------------------------------------------------------------------------------------------+
| userdef               | |User-defined boundary conditions. The boundary condition function should be enrolled in the setup constructor   |
|                       | | (see :ref:`userdefBoundaries`).                                                                                |
+-----------------------+------------------------------------------------------------------------------------------------------------------+

.. note::
    The method in fully periodic setups requires the removal of the mean gas density
    before solving Poisson equation. This is done automatically if all of the self-gravity boundaries are set to ``periodic``.
    Hence, make sure to specify all self-gravity boundary conditions as periodic for such setups, otherwise the solver will
    fail to converge.

The selfGravity module in *Idefix* is fully parallelised. This means that one can have a MPI domain decomposition in any spatial direction
either on CPU or GPU.
