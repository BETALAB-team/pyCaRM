Discretization
==============

The simulation domain is discretized into four zones along the borehole depth. 
Upper and lower layers are axial only, while the ground and borehole domains 
are discretized both axially and radially.

Overview
--------

.. figure:: bhe_discretization.svg
   :width: 100%
   :alt: BHE discretization schema

Upper layers
------------

Axial nodes only — no radial discretization. Each node represents a single
temperature for the ground above the active borehole section. These layers
account for the thermal mass between the surface and the borehole top. The 
upper node is the surface one.

Ground domain
-------------

``m_mesh`` axial layers, each containing ``n_mesh`` radial nodes. The domain
extends radially from the borehole wall to the outer boundary ``rn``.
Stored row-major: all ``n_mesh`` radial nodes of axial layer 0, then layer 1,
and so on.

Borehole domain
---------------

``m_mesh`` axial nodes, each described by a local system of ``n_equations``,
known basing on the chosen configuration. The number of equations and their 
positions within each node block depend on the BHE type:

.. list-table::
   :header-rows: 1
   :widths: 20 10 10 10 10 10 10

   * - BHE type
     - n_equations
     - shell
     - core
     - shell middle
     - fluid down
     - fluid up
   * - SingleUtube
     - 6
     - 0
     - 1
     - n.d.
     - 4
     - 5
   * - DoubleUtube
     - 10
     - 0
     - 1
     - n.d.
     - 8
     - 9
   * - Coaxial
     - 5
     - 0
     - n.d.
     - n.d.
     - 3
     - 4
   * - Helical
     - 7
     - 0
     - 1
     - 2
     - 5
     - 6

The offsets ``n_equations - 2`` and ``n_equations - 1`` always point to
fluid down and fluid up respectively. If the BHE
is Coaxial or Helical, check which is the inlet pipe to adjust indexes.

Lower layers
------------

Axial nodes only — no radial discretization. Symmetric to the upper layers,
representing the deep ground below the active borehole section.

Initial and boundary conditions
--------------------------------

The initial temperature field and the temperature imposed at the outer boundary
are both derived from the Kusuda-Achenbach analytical model [Kusuda1965]_. At the
start of the simulation, every node in the domain is initialised with the
temperature predicted by this model at the corresponding depth and time. The
same profile is imposed at the outer boundary throughout the simulation with
the default temperature boundary condition, so the outer boundary follows the
undisturbed seasonal ground temperature cycle rather than a fixed value. The
outer boundary is ``rn`` for a single borehole and the equivalent radius
``r_eq`` in a multi-borehole field, where the penalty is added on top (see
below).

Choosing the boundary condition
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The boundary condition at each borehole's outer boundary is chosen with
``Simulation(boundary_condition=...)``:

- ``"temperature"`` (default): a first-type (Dirichlet) condition. The
  Kusuda-Achenbach temperature is imposed at the outer boundary node. In
  multi-borehole mode the FLS thermal interference model (see
  :doc:`fls_methods`) adds the penalty from inter-borehole interference on
  top of it at each timestep.
- ``"adiabatic"``: a second-type (Neumann) condition of zero heat flux at the
  outer boundary. No FLS is computed, so the run is faster, and the FLS
  options (``fls_mode``, ``fls_image``, ``fls_aggregation``,
  ``fls_cache_dir``) are ignored.

The adiabatic condition stands for a symmetry plane between neighbouring
boreholes, which holds only when every borehole exchanges the same heat. Use
it for a regularly spaced field connected in parallel with the same mass flow
and inlet temperature in every borehole:

.. code-block:: python

    simulation = Simulation(..., boundary_condition="adiabatic")
    simulation.run(parallel=True)

Keep the default in every other case: irregular spacing, series connection,
or different loads per borehole. With a single borehole the default imposes
the Kusuda-Achenbach temperature at ``rn``; the adiabatic condition instead
models one cell of an infinite field of identical boreholes spaced
``2·rn`` apart.

.. [Kusuda1965] Kusuda, T., Achenbach, P.R. (1965). *Earth temperature and 
   thermal diffusivity at selected stations in the United States.* 
   ASHRAE Transactions, 71(1).