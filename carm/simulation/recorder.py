# -*- coding: utf-8 -*-
"""
Recorder of the saved output during a ``Simulation`` run.

Fills the selected time series and the full temperature field, one row per
saved step, from the state the solver has just converged, in RAM or in
``.npy`` files that ``load_results`` reads back.
"""

from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .output_config import OutputConfig

LAYOUT = ("nsup", "ninf", "m_mesh", "n_mesh", "n_equations")  # state vector layout in results.npz
OUTPUT_FILES = ("T_in", "T_out", "T_bw", "q", "COP", "EER", "field")  # the .npy files a run can write


def _field_views(field, nsup: int, ninf: int, m_mesh: int, n_mesh: int, n_equations: int) -> dict:
    """``T_ground``, ``T_borehole``, ``T_sup``, ``T_inf``: views of the field block."""
    n_field, n_sel, n_dof = field.shape
    nm = m_mesh * n_mesh
    nb = n_dof - nsup - nm - ninf
    # the solver's order: layer j's nodes are contiguous (see carm/matrix/assembly.py)
    return dict(
        T_ground=field[:, :, nsup : nsup + nm].reshape(n_field, n_sel, m_mesh, n_mesh),
        T_borehole=field[:, :, nsup + nm : nsup + nm + nb].reshape(
            n_field, n_sel, nb // n_equations, n_equations
        ),
        T_sup=field[:, :, :nsup],
        T_inf=field[:, :, nsup + nm + nb :],
    )


def load_results(path: str | Path) -> dict:
    """
    Read back the results a run saved with ``OutputConfig(path=path)``.

    Parameters
    ----------
    path : str or Path
        The ``OutputConfig.path`` directory of the run.

    Returns
    -------
    dict
        The same keys as ``Simulation.results``. The time series and the
        field are float32, opened with ``mmap_mode="r"``; ``T_ground``,
        ``T_borehole``, ``T_sup``, ``T_inf`` are views of ``field.npy``.

    Raises
    ------
    FileNotFoundError
        If ``results.npz`` is missing, as after a run that did not finish.
        Its ``.npy`` files still hold every completed step and can be read
        with ``np.load``.
    """
    path = Path(path)
    try:
        archive = np.load(path / "results.npz")
    except FileNotFoundError:
        raise FileNotFoundError(
            f"No results.npz in {path}: the run that wrote this directory did not "
            f"finish. Its .npy files hold every completed step and can still be "
            f"read with np.load."
        ) from None
    with archive:
        fixed = {key: archive[key] for key in archive.files}

    variables = [str(name) for name in fixed.pop("variables")]
    layout = {key: int(fixed.pop(key)) for key in LAYOUT}
    results = {name: np.load(path / f"{name}.npy", mmap_mode="r") for name in variables}
    if len(fixed["field_steps"]):
        results.update(_field_views(np.load(path / "field.npy", mmap_mode="r"), **layout))
    results.update(fixed)
    return results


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

    With ``output.path`` set, every series and the field block are float32
    ``.npy`` memmaps in that directory (created if missing, files
    overwritten, those of an earlier run removed), and ``finish`` writes
    ``results.npz``; otherwise they are
    float64 arrays in RAM.

    Attributes
    ----------
    series : dict
        The selected time series, by name, shape (n_saved, n_sel) or
        (n_saved,) for ``COP``, ``EER``.
    results : dict
        The selected series, the field views ``T_ground``, ``T_borehole``,
        ``T_sup``, ``T_inf`` (with ``field_steps``), ``steps``,
        ``field_steps`` and ``boreholes``, then what ``finish`` adds.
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

        self._path = None if output.path is None else Path(output.path)
        if self._path is not None:
            self._path.mkdir(parents=True, exist_ok=True)
            # a previous run's files: results.npz goes first, so a crashed rerun is not read as finished
            for name in ("results.npz", *(f"{v}.npy" for v in OUTPUT_FILES)):
                try:
                    (self._path / name).unlink(missing_ok=True)
                except PermissionError as err:  # Windows: still mapped by earlier results
                    raise PermissionError(
                        f"Cannot overwrite {self._path / name}: it is still open by the "
                        f"results of an earlier run (sim.results or carm.load_results). "
                        f"On Windows, files in use cannot be replaced. Use a different "
                        f"OutputConfig(path=...) for each run, or delete the earlier "
                        f"results first."
                    ) from err
        self._layout = dict(
            nsup=ns, ninf=ninf, m_mesh=ground.m_mesh, n_mesh=ground.n_mesh,
            n_equations=borehole.n_equations,
        )

        n_saved = n_steps // output.every
        n_sel = len(self._boreholes)
        self.series = {
            name: self._new_array(name, (n_saved,) if name in ("COP", "EER") else (n_saved, n_sel))
            for name in output.variables
        }
        self.field = self._new_array("field", (len(output.field_steps), n_sel, n_dof))

        self.results = dict(self.series)
        if output.field_steps:
            self.results.update(_field_views(self.field, **self._layout))
        self._fixed = dict(
            steps=np.arange(1, n_saved + 1) * output.every,
            field_steps=np.array(output.field_steps, dtype=np.int64),
            boreholes=self._boreholes.copy(),
        )
        self.results.update(self._fixed)

    def _new_array(self, name: str, shape: tuple) -> NDArray:
        """A float64 array in RAM, or a float32 ``<name>.npy`` memmap in ``path``."""
        if self._path is None:
            return np.empty(shape, dtype=np.float64)
        return np.lib.format.open_memmap(
            self._path / f"{name}.npy", mode="w+", dtype=np.float32, shape=shape
        )

    def finish(self, **fixed: NDArray) -> dict:
        """
        Add the run's fixed entries (``timesteps``, ``rn_list``, ...) to
        ``results`` and return it. With ``path``, flush the ``.npy`` files
        and write them, with the layout ``load_results`` needs, to
        ``results.npz``.
        """
        self.results.update(fixed)
        if self._path is not None:
            for array in (*self.series.values(), self.field):
                array.flush()
            np.savez(
                self._path / "results.npz",
                variables=np.array(list(self.series), dtype=str),
                **self._fixed,
                **fixed,
                **self._layout,
            )
        return self.results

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
