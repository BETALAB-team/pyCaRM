Output
======

Choosing what to save
---------------------

What a simulation saves is set by an ``OutputConfig`` passed to the
``Simulation`` constructor, next to ``heat_flux_mode``. ``run()`` returns a
dictionary of named NumPy arrays, also kept as ``simulation.results``:

.. code-block:: python

    from carm import OutputConfig, Simulation

    simulation = Simulation(
        model=model, envinput=env_input, envprops=env_props,
        timesteps=dt, n_steps=n_steps, mw_tot=mw_tot, Tf1=Tf1,
        output=OutputConfig(
            variables=["T_in", "T_out", "T_bw"],   # or "all"
            boreholes=[0, 5],                      # or "all" (default)
            every=1,                               # save the time series every N steps
            field_steps=[0, 150, 276],             # full temperature field at these steps
            path=None,                             # None = RAM; a directory = stream to disk
        ),
    )
    results = simulation.run(parallel=True)

    results["T_out"][:, 0]       # outlet fluid of borehole 0 over time [°C]
    results["T_ground"][2, 1]    # ground of borehole 5 at step 276, shape (m_mesh, n_mesh)

Without ``output=``, the run saves ``T_in``, ``T_out`` and ``q`` of every
borehole at every step, plus ``COP`` and ``EER`` with ``HeatFluxMode``, and
no temperature field.

.. list-table::
   :header-rows: 1
   :widths: 18 30 52

   * - Field
     - Default
     - Meaning
   * - ``variables``
     - ``T_in``, ``T_out``, ``q`` (+ ``COP``, ``EER``)
     - Time series to save, by name (see below), or ``"all"``.
   * - ``boreholes``
     - ``"all"``
     - Borehole indices kept, in the time series and in the field.
   * - ``every``
     - ``1``
     - Save the time series at steps ``every, 2·every, …``.
   * - ``field_steps``
     - ``None`` (no field)
     - Steps where the full temperature field is saved: a list, a
       ``range`` or ``"all"``. ``0`` is the initial field.
   * - ``path``
     - ``None``
     - ``None`` keeps everything in RAM; a directory streams it to disk
       (see `Saving to disk`_).

The settings are checked when the ``Simulation`` is built. An unknown
variable name, ``COP`` or ``EER`` without ``HeatFluxMode``, a borehole index
out of range, ``every < 1`` or a field step outside ``[0, n_steps]`` raises
``ValueError``. ``"all"`` saves only the names that apply to the run.
``boreholes`` and ``field_steps`` are sorted and duplicates dropped.

``OutputConfig(variables="all", field_steps="all")`` saves every time series
and the full temperature field of every borehole at every step.

Time series
-----------

The initial condition is not included in the time series. With
``n_saved = n_steps // every``, row ``k`` of every series is the end of
step ``(k + 1) * every``, and ``results["steps"]`` lists these steps.
``n_sel`` is the number of selected boreholes: column ``b`` is borehole
``results["boreholes"][b]``, not borehole ``b``.

.. list-table::
   :header-rows: 1
   :widths: 12 22 66

   * - Name
     - Shape
     - Meaning
   * - ``T_in``
     - ``(n_saved, n_sel)``
     - Inlet fluid temperature, top borehole layer [°C].
   * - ``T_out``
     - ``(n_saved, n_sel)``
     - Outlet fluid temperature, top borehole layer [°C].
   * - ``T_bw``
     - ``(n_saved, n_sel)``
     - Borehole wall temperature, averaged over depth [°C].
   * - ``q``
     - ``(n_saved, n_sel)``
     - Heat flux of each borehole [W].
   * - ``COP``, ``EER``
     - ``(n_saved,)``
     - Heat pump performance coefficients, ``HeatFluxMode`` only (see
       :doc:`heatflux_mode`).

``T_in`` and ``T_out`` follow the flow direction of each BHE type,
including ``supply_and_return`` for Coaxial and Helical, so no node index
is needed:

.. code-block:: python

    import matplotlib.pyplot as plt

    time = results["steps"] * dt / 3600   # [h]
    plt.plot(time, results["T_out"][:, 0])

Temperature field
-----------------

At each step in ``field_steps``, the whole temperature field of the selected
boreholes is saved, split by domain (see :doc:`discretization`). With
``n_field = len(field_steps)``:

.. list-table::
   :header-rows: 1
   :widths: 14 40 46

   * - Name
     - Shape
     - Content [°C]
   * - ``T_ground``
     - ``(n_field, n_sel, m_mesh, n_mesh)``
     - Ground around the borehole, by layer and radial node.
   * - ``T_borehole``
     - ``(n_field, n_sel, m_mesh, n_equations)``
     - Borehole nodes by layer, in the order of :doc:`discretization`.
   * - ``T_sup``
     - ``(n_field, n_sel, m_mesh_sup + 1)``
     - Ground above the borehole.
   * - ``T_inf``
     - ``(n_field, n_sel, m_mesh_inf)``
     - Ground below the borehole.

The four arrays are views of one block, so they take no extra memory.

The first two indices are positions among what was saved, not step or
borehole numbers. Index ``i`` is a position in ``results["field_steps"]``:
it picks step ``results["field_steps"][i]``. Index ``b`` is a position in
``results["boreholes"]``: it picks borehole ``results["boreholes"][b]``. With
``field_steps=[0, 150, 276]`` and ``boreholes=[0, 5]``, borehole 5 at step
276 is ``i = 2``, ``b = 1``:

.. code-block:: python

    i = list(results["field_steps"]).index(276)   # 2
    b = list(results["boreholes"]).index(5)       # 1

**Shell temperature vertical profile** of that borehole at that step:

.. code-block:: python

    T_shell = results["T_borehole"][i, b, :, props_b.id_shell]

**Fluid temperature vertical profiles** in the inlet and outlet pipes
(``id_inlet`` and ``id_outlet`` follow ``supply_and_return`` for Coaxial and
Helical):

.. code-block:: python

    T_inlet_pipe  = results["T_borehole"][i, b, :, props_b.id_inlet]
    T_outlet_pipe = results["T_borehole"][i, b, :, props_b.id_outlet]

**Ground temperature map**, layers by radial nodes:

.. code-block:: python

    T_map = results["T_ground"][i, b]   # shape (m_mesh, n_mesh)

Depth axis
~~~~~~~~~~

To associate profile values with physical depth:

.. code-block:: python

    import numpy as np

    dz    = model.ground[0].dz
    depth = np.arange(-L_sup, -L_sup - dz * m_mesh, -dz)

``depth`` has length ``m_mesh`` and matches the layer axis of ``T_ground``
and ``T_borehole`` element by element.

Other entries
-------------

Every results dictionary also holds:

- ``steps``: the steps of the time series rows.
- ``field_steps``: the steps of the field rows (empty without a field).
- ``boreholes``: the selected borehole indices.
- ``timesteps``: the time step duration [s].
- ``rn_list``: the outer radius of each borehole's ground domain [m].
- with ``water_input``: ``k_borehole``, ``cp_borehole``, ``rho_borehole``,
  ``water_content_borehole``, one value per step.

Saving to disk
--------------

By default the results are held in RAM as float64. With ``path`` set to a
directory, they are written to disk step by step during the run, so nothing
saved grows in memory:

.. code-block:: python

    simulation = Simulation(..., output=OutputConfig(field_steps="all", path="results/run1"))
    results = simulation.run(parallel=True)

The directory is created if missing. Each selected time series is a float32
``.npy`` file (``T_in.npy``, ``T_out.npy``, …), the field is one
``field.npy``, and ``results.npz``, written at the end of ``run()``, holds
the other entries and what is needed to read the files back. The files of an
earlier run in the same directory are removed first. ``simulation.results``
then holds memory maps of these files.

On Windows, files that are still open cannot be removed: a run into a
directory whose files another simulation's ``results`` (or the output of
``load_results``) still holds raises ``PermissionError``. Give each run its
own ``path``, or delete those results first.

Read the results back later, with the same keys as ``simulation.results``:

.. code-block:: python

    import carm

    results = carm.load_results("results/run1")

The arrays are float32 and opened with ``mmap_mode="r"``, so only the parts
you index are read from disk. If the run did not finish, ``results.npz`` is
missing and ``load_results`` raises ``FileNotFoundError``; the ``.npy``
files still hold every completed step and can be opened with ``np.load``.

With ``path=None`` nothing is written to disk.

Memory check
------------

With ``path=None``, ``run()`` checks before the first step that the selected
output fits in the available RAM, and raises ``MemoryError`` if it does not.
The message gives the size of the field and of the time series and suggests
``path=``, or saving less with ``every=``, ``boreholes=`` or fewer
``field_steps``. With ``fls_aggregation=False`` and no ``fls_cache_dir``,
it also suggests ``fls_cache_dir=``, which memory-maps the FLS responses
held in RAM. Only the output
is counted, not the solver's own arrays.
With ``path`` set there is no check.

Progress messages
-----------------

pyCaRM reports progress through Python's standard ``logging`` module and
prints nothing by default. Turn it on in your own script:

.. code-block:: python

    import logging

    logging.basicConfig(level=logging.INFO)   # running time
    logging.basicConfig(level=logging.DEBUG)  # also one line per Picard step

The level can also be set for pyCaRM alone, for example
``logging.getLogger("carm").setLevel(logging.DEBUG)``. A Picard step that
reaches the iteration limit without converging is logged as a warning, which
Python shows even without any setup.

.. note::
   Complete working examples are available in the ``examples/`` directory
   of the repository, covering single-borehole, parallel, and series configurations.
