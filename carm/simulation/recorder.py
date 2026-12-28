# -*- coding: utf-8 -*-
"""
Recorder of the saved output during a ``Simulation`` run.

Fills the selected time series and the full temperature field, one row per
saved step, from the state the solver has just converged.
"""

from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .output_config import OutputConfig


class Recorder:
    """
    Arrays of one run's saved output, filled step by step.

    Parameters
    ----------
    output : OutputConfig
        Resolved output settings (concrete lists, see ``OutputConfig``).
    n_steps : int
        Number of simulation steps.
    ground : GroundProperties
        Ground properties of the first borehole, for the state vector layout.
    borehole : BoreholeProperties
        Borehole model (``model.borehole``), for the state vector layout and
        the ``id_inlet``, ``id_outlet``, ``id_shell`` nodes.
    q : NDArray[np.float64]
        Solver borehole heat flux ``q_nbhes``, shape (n_steps, n_bhes) [W].
    cop, eer : NDArray[np.float64] or None
        Solver ``COP`` and ``EER``, shape (n_steps,), with ``HeatFluxMode``.
    field_path : str, Path or None
        ``None`` keeps the field block in RAM as float64; otherwise it is a
        float32 ``.npy`` memmap at this path (parent folders created).

    Attributes
    ----------
    series : dict
        The selected time series, by name, shape (n_saved, n_sel) or
        (n_saved,) for ``COP``, ``EER``.
    results : dict
        The selected series, the field views ``T_ground``, ``T_borehole``,
        ``T_sup``, ``T_inf`` (with ``field_steps``), ``steps``,
        ``field_steps`` and ``boreholes``.
    field : NDArray
        The field block, shape (n_field, n_sel, n_dof) [°C].
    """

    def __init__(
        self,
        output: OutputConfig,
        n_steps: int,
        ground,
        borehole,
        q: NDArray[np.float64],
        cop: NDArray[np.float64] | None = None,
        eer: NDArray[np.float64] | None = None,
        field_path: str | Path | None = None,
    ):
        ns = ground.m_mesh_sup + 1  # upper ground layers
        nm = ground.m_mesh * ground.n_mesh  # middle ground layers
        nb = borehole.m_mesh * borehole.n_equations  # middle borehole layers
        ninf = ground.m_mesh_inf  # lower ground layers
        n_dof = ns + nm + nb + ninf

        self._every = output.every
        self._boreholes = np.array(output.boreholes, dtype=np.int64)
        self._field_rows = {step: row for row, step in enumerate(output.field_steps)}
        self._q, self._cop, self._eer = q, cop, eer
        top = ns + nm  # first borehole node of the top layer
        self._inlet = top + borehole.id_inlet
        self._outlet = top + borehole.id_outlet
        self._wall = top + np.arange(borehole.m_mesh) * borehole.n_equations + borehole.id_shell

        n_saved = n_steps // output.every
        n_sel = len(self._boreholes)
        self.series = {
            name: np.empty((n_saved,) if name in ("COP", "EER") else (n_saved, n_sel))
            for name in output.variables
        }

        shape = (len(output.field_steps), n_sel, n_dof)
        if field_path is None:
            self.field = np.empty(shape, dtype=np.float64)
        else:
            Path(field_path).parent.mkdir(parents=True, exist_ok=True)
            self.field = np.lib.format.open_memmap(
                field_path, mode="w+", dtype=np.float32, shape=shape
            )

        self.results = dict(self.series)
        if output.field_steps:
            n_field = len(output.field_steps)
            # the solver's order: layer j's nodes are contiguous (see carm/matrix/assembly.py)
            self.results.update(
                T_ground=self.field[:, :, ns : ns + nm].reshape(
                    n_field, n_sel, ground.m_mesh, ground.n_mesh
                ),
                T_borehole=self.field[:, :, ns + nm : ns + nm + nb].reshape(
                    n_field, n_sel, borehole.m_mesh, borehole.n_equations
                ),
                T_sup=self.field[:, :, :ns],
                T_inf=self.field[:, :, ns + nm + nb :],
            )
        self.results.update(
            steps=np.arange(1, n_saved + 1) * output.every,
            field_steps=np.array(output.field_steps, dtype=np.int64),
            boreholes=self._boreholes.copy(),
        )

    def record(self, step: int, T_state: NDArray[np.float64]) -> None:
        """
        Save the state at the end of step ``step`` (``0`` is the initial
        condition): its field row if ``step`` is a field step, and a row of
        every series if ``step`` is a multiple of ``every``.
        """
        T = T_state[self._boreholes]

        row = self._field_rows.get(step)
        if row is not None:
            self.field[row] = T

        if step == 0 or step % self._every:
            return
        k = step // self._every - 1
        for name, array in self.series.items():
            if name == "T_in":
                array[k] = T[:, self._inlet]
            elif name == "T_out":
                array[k] = T[:, self._outlet]
            elif name == "T_bw":
                array[k] = T[:, self._wall].mean(axis=1)
            elif name == "q":
                array[k] = self._q[step - 1, self._boreholes]
            elif name == "COP":
                array[k] = self._cop[step - 1]
            elif name == "EER":
                array[k] = self._eer[step - 1]
