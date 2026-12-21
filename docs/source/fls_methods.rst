FLS Calculation Methods
=======================

pyCaRM computes the thermal interference between boreholes with the Finite Line
Source (FLS) analytical model, with its real part and, by default, its image part (see
`Real and image parts`_). Two methods are available to evaluate the effective distance
between boreholes, controlled by the ``fls_mode`` parameter of
:class:`~carm.simulation.Simulation`.

Real and image parts
--------------------

The FLS response combines a real part and, by default, an image part, set by
the ``fls_image`` parameter of :class:`~carm.simulation.Simulation` (``True``
by default, ``False`` for the real part only). The
real part is the borehole as a line source of length :math:`H = L` in an
infinite medium. The image part is a sink mirrored above the ground surface:
it keeps the FLS temperature perturbation at zero on the surface. 
The top of the borehole is buried at depth
:math:`D = L_{sup}`, the thickness of the upper ground layer.

With :math:`\mathrm{ierf}(x) = x\,\mathrm{erf}(x) - (1 - e^{-x^2})/\sqrt{\pi}`,
the response at distance :math:`d` and time :math:`t` is

.. math::

   h(d, t) = \int_{1/\sqrt{4\alpha t}}^{\infty}
   \frac{e^{-d^2 s^2}}{2 H s^2}
   \Big[\underbrace{2\,\mathrm{ierf}(Hs)}_{\text{real}}
   + \underbrace{2\,\mathrm{ierf}((2D + H)s) - \mathrm{ierf}(2Ds)
   - \mathrm{ierf}((2D + 2H)s)}_{\text{image}}\Big]\, ds

following Claesson and Javed (2011). This equation is validated against
pygfunction (Cimmino, 2018) in the test suite.

Where the FLS is applied
------------------------

The FLS is applied on the ground side, at the outer boundary of each
borehole's ground domain, the equivalent radius :math:`r_{eq}` (see
`Overview`_). The borehole and the ground up to that radius are solved by
CaRM. On the boundary, the temperature is the undisturbed Kusuda-Achenbach
temperature plus the ground temperature change coming from the thermal
interference, given by the FLS (the *penalty*). At short times the heat has not yet reached
the boundary, this change is close to zero and the boundary stays at the
undisturbed temperature.

Helical heat exchangers are also represented in the FLS as a line along the
borehole axis. This is an approximation, acceptable because the outer
boundary is far from the borehole compared with the helix diameter.

Overview
--------

Each borehole is assigned a Voronoi cell of area :math:`A_i`, from which an
equivalent radius is derived:

.. math::

   r_{eq,i} = \sqrt{\frac{A_i}{\pi}}

This radius represents the effective influence area of borehole :math:`i` and
is used to compute the distance entering the FLS integral. Two strategies are
implemented.

sqrt method (default)
---------------------

The effective distance between source borehole :math:`j` and receiver borehole
:math:`i` is computed as:

.. math::

   d_{ij} = \sqrt{d_{Euclidean,ij}^2 + r_{eq,i}^2}

where :math:`r_{eq,i}` is the equivalent radius of the **receiver** cell. This
is a scalar approximation — a single distance value per borehole pair — and is
the default method due to its low computational cost.

continuous method
-----------------

The receiver borehole wall is discretized into :math:`N_\theta` equally spaced
points along its equivalent radius:

.. math::

   \mathbf{p}_k = (x_i + r_{eq,i}\cos\theta_k,\ y_i + r_{eq,i}\sin\theta_k),
   \quad \theta_k = \frac{2\pi k}{N_\theta},\ k = 0, \ldots, N_\theta - 1

The FLS response is evaluated at each point and averaged:

.. math::

   \bar{h}_{ij} = \frac{1}{N_\theta} \sum_{k=0}^{N_\theta - 1} h(d_{ijk})

where :math:`d_{ijk}` is the distance from source :math:`j` to point
:math:`k` on receiver :math:`i`. This method is more accurate but
significantly more expensive.

Comparing the two methods
-------------------------

Both methods look at the same thing: the boundary of the receiver's cell, a
circle of radius :math:`r_{eq,i}`. The mean squared distance from source
:math:`j` to the points of that circle is :math:`d^2 + r_{eq,i}^2`, which is
exactly the squared distance to the point at 90° from the source direction.
So ``"sqrt"`` evaluates the FLS once, at that point, while ``"continuous"``
averages it over :math:`N_\theta` points of the circle. The two differ only
because :math:`h` is not linear in the distance.

.. figure:: fls_mode_geometry.svg
   :width: 100%

   Left: a five-borehole field (four corners and a centre, 6 m square, field
   box extending 3 m beyond the outer boreholes) with its Voronoi cells and
   equivalent radii. Right: the distances each method uses from a corner
   source to the centre receiver.

The figures below compare the two methods on that field: single U-tube,
100 m boreholes, parallel connection, constant inlet temperature of 2 °C and
mass flow of 0.1657 kg/s, ground conductivity 1.8 W/(m K), synthetic
weather, two years of hourly steps. ``"continuous"`` is taken as the
reference.

.. figure:: fls_mode_time.svg
   :width: 80%

   Computation time, measured on a single run on one machine. The extra cost
   of ``"continuous"`` is all in the FLS precomputation, done once when the
   simulation is built; the time-step loop is the same for both methods.

.. figure:: fls_mode_accuracy.svg
   :width: 90%

   Outlet fluid temperature difference between the two methods for the
   centre and a corner borehole. ``"sqrt"`` underestimates the interference,
   so its outlet temperature is higher. The difference peaks within the
   first months and then decreases.

.. figure:: fls_mode_spacing.svg
   :width: 80%

   Largest outlet temperature difference over the two years, for square
   sides from 4 to 10 m. The field box always extends half a side beyond the
   outer boreholes.

Number of ring points in the continuous method
----------------------------------------------

``"continuous"`` uses :math:`N_\theta = 8` points on the receiver ring
(``FiniteLineSolution.N_THETA``). The figures below repeat the simulation of
the previous section (6 m square, one year of hourly steps) with
:math:`N_\theta` from 4 to 64, taking :math:`N_\theta = 64` as the
reference.

.. figure:: fls_ntheta_time.svg
   :width: 80%

   Computation time, measured on a single run on one machine. Only the setup,
   which includes the FLS precomputation, grows with :math:`N_\theta`; the
   time-step loop is the same for every case.

.. figure:: fls_ntheta_difference.svg
   :width: 100%

   Outlet fluid temperature difference from :math:`N_\theta = 64` for the
   centre and a corner borehole. With :math:`N_\theta = 8` the largest
   difference is 0.006 °C, with :math:`N_\theta = 16` it is below
   0.001 °C. ``"sqrt"`` is shown for comparison.

Choosing a method
-----------------

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - ``fls_mode``
     - Cost
   * - ``"sqrt"``
     - Low — single distance per pair
   * - ``"continuous"``
     - High — scales with :math:`N_\theta \times n_{BHE}^2`

Use ``"sqrt"`` (default) for parametric studies and large fields. Use
``"continuous"`` when high accuracy is required and the field is small.

Full superposition
------------------

With ``fls_aggregation=False`` on :class:`~carm.simulation.Simulation`, both
methods store the response increments
:math:`\Delta R_k = R_{k+1} - R_k` (the FLS integral over each time step),
computed once when the simulation is built. At step :math:`n` the penalty at
receiver borehole :math:`j` is the superposition of the whole heat history of
the source boreholes :math:`i`,

.. math::

   \Delta T_j(n) = \frac{1}{2\pi k L} \sum_{t=0}^{n-1} \sum_i q_i(t)\, \Delta R_{n-1-t,\, ij}

evaluated as one matrix-vector product per step. Both the stored increments
(one :math:`n_{BHE} \times n_{BHE}` matrix per time step) and the work per
step grow with the length of the run: ten years of hourly steps for a
100-borehole field need several GB of increments, and the last steps are
more than ten times slower than the first ones.

Load aggregation
----------------

By default (``fls_aggregation=True``) the penalty is computed by load
aggregation. The full load history of each borehole is stored, and to
compute the penalty the past loads are grouped into aggregation cells, with
the cell layout of Claesson and Javed (2012): the 32 most recent loads are
kept separate, older ones are averaged over cells that double in width every
32 cells. The FLS response is then needed only at the cell edges, so the
time per step stays roughly constant over the run. The only approximation is
that each load inside a cell is paired with the response of the whole cell
instead of its own.

**Accuracy and time.** The figures below compare load aggregation with full
superposition on a simple field:
four 100 m boreholes on a 6 m square, ``fls_mode="sqrt"`` with the image
part, 30 years of hourly steps (262 800 steps), and a heating-dominated
load with yearly and daily cycles and random noise, peaking at about 4 kW
per borehole. Only the FLS penalty is computed, without the rest of the
simulation. Runs of up to 32 steps give exactly the full-superposition
result.

.. figure:: fls_aggregation_accuracy.svg
   :width: 90%

   Penalty difference between load aggregation and full superposition,
   largest over the four boreholes and over each day. The largest
   difference is 0.8 mK, 0.02 % of the peak penalty (3.9 K), and it does
   not grow over the 30 years.

.. figure:: fls_aggregation_time.svg
   :width: 90%

   FLS time per step, averaged over each month, measured on one machine.
   Load aggregation stays at about 12 µs per step; full superposition grows
   with the length of the history, to 1.8 ms per step in year 30. Over the
   whole run the penalty took 3 s with load aggregation and 232 s with full
   superposition, which also spent 71 s computing the increments upfront
   (0.1 s for the cell responses).

The whole simulation of the same field over the same 30 years (mesh of
``examples/SingleUtube_multi_parallel.py``, seasonal inlet temperature,
mass flow of 0.1657 kg/s per borehole) took 202 s with load aggregation and
515 s with full superposition, 77 s of which to build the simulation. The
outlet fluid temperatures of the two runs differ by at most 0.09 mK.

**When to turn it off.** Use ``fls_aggregation=False`` to reproduce results
from pyCaRM 0.3 and earlier exactly, to read
``FiniteLineSolution.response_matrix`` (rebuilt from the per-step increments,
which load aggregation does not compute), or to reuse the response cache
below. Single-borehole runs have no FLS and ignore the switch.

Response cache
--------------

With full superposition (``fls_aggregation=False``), the increments can be
stored on disk with the ``fls_cache_dir`` parameter of
:class:`~carm.simulation.Simulation`:

.. code-block:: python

    simulation = Simulation(..., fls_aggregation=False, fls_cache_dir="fls_cache")

The increments are saved in that folder as a ``.npy`` file, with a ``.json``
file listing the inputs they were computed from (``fls_mode``, ``fls_image``,
time step, ground properties, borehole length and depth, field layout). A
later simulation of the same field pointing at the same folder reads them
instead of computing them again; flows, temperatures and weather can differ.
A file from a longer run also serves a shorter one. The time step must be
constant. ``None`` (default) keeps the increments in memory and writes
nothing. With load aggregation on, ``fls_cache_dir`` is ignored with a
warning: the cell responses take seconds to compute and are not cached.
