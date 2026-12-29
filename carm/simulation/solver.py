# -*- coding: utf-8 -*-
"""
Time-stepping orchestrator for the BHE simulation.

Assembles all physical inputs, initializes the FLS model and boundary
conditions, and runs the simulation via ``run()``. Supports parallel
(independent boreholes) and series (fluid outlet of one borehole feeds
the next) configurations.
"""

from dataclasses import dataclass, field

from numpy.typing import NDArray
from typing import Callable, Dict

from ..matrix import build_global_rhs
from ..external_environment import (
    ExternalEnvironment,
    EnvironmentalProperties,
    EnvironmentalTimeSeries,
)
from ..model import PhysicalModel
from ..state import State
from ..thermal_interference import FiniteLineSolution
from ..initial_conditions import kusuda_achenbach
from ..properties import SoilMoisture
from .heat_flux_mode import HeatFluxMode
from .output_config import OutputConfig
from .recorder import Recorder
from .factorization_cache import FactorizationCache

from pathlib import Path

import time
import copy
import logging
import warnings
import numpy as np
import psutil

logger = logging.getLogger(__name__)


@dataclass
class Simulation:
    """
    Time-stepping orchestrator for the BHE simulation.

    Assembles all physical inputs, initializes the FLS model and boundary
    conditions, and runs the simulation via ``run()``. Supports parallel
    (independent boreholes) and series (fluid outlet of one borehole feeds
    the next) configurations.

    Attributes
    ----------
    model : PhysicalModel
        Full physical model of the BHE system.
    envprops : EnvironmentalProperties
        Static radiative and thermal properties of the external environment.
    envinput : EnvironmentalTimeSeries
        Time series of external air temperature and solar irradiance.
    timesteps : float
        Duration of each time step [s].
    n_steps : int
        Total number of simulation time steps.
    mw_tot : NDArray[np.float64]
        Mass flow rate time series, shape (n_bhes, n_steps) or
        (n_groups, n_steps) in series mode [kg/s].
    Tf1 : NDArray[np.float64]
        Inlet fluid temperature time series, shape (n_bhes, n_steps) or
        (n_groups, n_steps) [°C].
        When mw is 0 this value must be set as NaN.

        Example
        -------
        >>> Tf1_5 = np.full((1, 100), 4, dtype = np.float64)
        >>> Tf1_null = np.full((1, 200), np.nan, dtype = np.float64)
        >>> Tf1 = np.concatenate((Tf1_5, Tf1_null), axis = 1)

    heat_flux_mode : HeatFluxMode or None
        Building-side load, supply temperature, and heat pump performance
        curves. When set, ``Tf1`` must be ``None``: the inlet fluid
        temperature is solved for internally each timestep instead of
        being prescribed. ``None`` by default (``Tf1``-driven mode).
    output : OutputConfig or None
        What the run saves and where. ``None`` (default) means
        ``OutputConfig()``. Validated at construction; afterwards it holds
        the resolved settings, with ``"all"`` and ``None`` replaced by
        concrete lists.
    fls_mode : str
        FLS simulation mode. Accepts ``'sqrt'`` or ``'continuous'``.
        The first is less expensive; the latter is more accurate.
        Ignored with a single borehole or with
        ``boundary_condition="adiabatic"``.
    groups : dict or None
        Series groups mapping group index to ordered list of borehole indices.
        Required for series mode, ``None`` in parallel mode.
    fls_cache_dir : str, Path or None
        Folder where the FLS thermal responses are saved and reused.
        ``None`` (default) keeps them in memory and saves nothing. When set,
        any later simulation of the same borefield (same geometry, ground
        properties and time step) reuses the saved file instead of
        recomputing it. Only used with ``fls_aggregation=False``: with load
        aggregation it is ignored with a warning. Ignored with a single
        borehole or with ``boundary_condition="adiabatic"``. See
        :class:`~carm.thermal_interference.FiniteLineSolution`.
    fls_image : bool
        ``True`` (default) adds the FLS image part. The BHE top is buried at
        ``D = ground_geom.L_sup``. ``False`` uses the real part only.
        Ignored with a single borehole or with
        ``boundary_condition="adiabatic"``. See
        :class:`~carm.thermal_interference.FiniteLineSolution`.
    fls_aggregation : bool
        ``True`` (default) computes the FLS penalty by load aggregation, the
        exact means of the past loads over aggregation cells: the time per
        step stays roughly constant over the run, the FLS memory grows only
        with ``n_steps x n_bhes``, and ``fls_cache_dir`` is ignored with a
        warning. ``False`` uses exact full superposition, as before, with
        the FLS cache. Ignored with a single borehole or with
        ``boundary_condition="adiabatic"``. See
        :class:`~carm.thermal_interference.FiniteLineSolution`.
    boundary_condition : str
        Boundary condition at each borehole's outer boundary (``rn``, or
        the equivalent radius in a multi-borehole field).

        - ``"temperature"`` (default): first type (Dirichlet). The Kusuda
          temperature is imposed at the outer boundary node; in a
          multi-borehole field the FLS penalty is added to it, to account
          for the interference between boreholes.
        - ``"adiabatic"``: second type (Neumann) with zero heat flux. It
          stands for a symmetry plane between identical neighbours, so it
          holds for a regularly spaced field where every borehole exchanges
          the same heat. No FLS is computed.

        The FLS options (``fls_mode``, ``fls_image``, ``fls_aggregation``,
        ``fls_cache_dir``) apply only to ``"temperature"``; with
        ``"adiabatic"`` they are ignored. Any other value raises
        ``ValueError``.

        With ``"adiabatic"``, ``run()`` issues a ``UserWarning`` (once,
        before the time loop) when the condition is an approximation: a
        series connection, mass flows (rows of ``mw_tot``) that differ
        between boreholes, or, in parallel, inlet temperatures (rows of
        ``Tf1``) that differ. With a single borehole it warns that the
        model is one cell of an infinite field of identical boreholes
        spaced ``2·rn`` apart, not an isolated borehole. Filter it with
        :mod:`warnings` when the approximation is acceptable. The field's
        edge boreholes, which have no neighbour on their outer side, are an
        approximation too, but are not warned about.
    env : ExternalEnvironment
        Assembled external environment, built at construction time.
    T_sup_kusuda : NDArray[np.float64]
        Kusuda-Achenbach temperature profile for upper ground layers,
        shape (n_steps, m_mesh_sup + 1) [°C].
    T_middle_kusuda : NDArray[np.float64]
        Kusuda-Achenbach temperature profile for middle ground and borehole layers,
        shape (n_steps, m_mesh * (n_mesh + n_equations)) [°C].
    T_inf_kusuda : NDArray[np.float64]
        Kusuda-Achenbach temperature profile for lower ground layers,
        shape (n_steps, m_mesh_inf) [°C].
    T_bc : NDArray[np.float64]
        Outer boundary temperature (Kusuda, plus the penalty in a multi-borehole
        field), used only by the temperature boundary condition,
        shape (n_steps, n_bhes, m_mesh) [°C].
    results : dict
        Output of the last ``run`` (also its return value), replaced on every
        rerun. Keys: the selected time series (``T_in``, ``T_out``, ``T_bw``,
        ``q``: shape (n_saved, n_sel); ``COP``, ``EER``: shape (n_saved,)),
        with ``field_steps`` the full field as ``T_ground`` (n_field, n_sel,
        m_mesh, n_mesh), ``T_borehole`` (n_field, n_sel, m_mesh,
        n_equations), ``T_sup`` (n_field, n_sel, m_mesh_sup + 1) and
        ``T_inf`` (n_field, n_sel, m_mesh_inf), views of one block; and
        always ``steps``, ``field_steps``, ``boreholes``, ``timesteps``,
        ``rn_list``, plus ``k_borehole``, ``cp_borehole``, ``rho_borehole``,
        ``water_content_borehole`` with ``water_input``. Row ``k`` of every
        series is step ``(k + 1) * every``. float64 in RAM; with
        ``output.path``, the series and the field are float32 ``.npy``
        memmaps in that directory (see ``carm.load_results``).
    fls : FiniteLineSolution or None
        FLS thermal interference model. ``None`` in single-borehole mode
        and with ``boundary_condition="adiabatic"``.
    gr_p_varprops : SoilMoisture or None
        Soil moisture module for ground thermophysical properties.
        Instantiated only if ``envinput.water_input`` is not ``None``.
    bh_p_varprops : SoilMoisture or None
        Soil moisture module for borehole thermophysical properties.
        Instantiated only if ``envinput.water_input`` is not ``None``.
    k_ground_history : NDArray[np.float64]
        Thermal conductivity history for the ground, shape (n_steps, n_bhes) [W/(m K)].
        Available only if ``envinput.water_input`` is not ``None``.
    cp_ground_history : NDArray[np.float64]
        Volumetric heat capacity history for the ground, shape (n_steps, n_bhes) [J/(m³ K)].
        Available only if ``envinput.water_input`` is not ``None``.
    rho_ground_history : NDArray[np.float64]
        Density history for the ground, shape (n_steps, n_bhes) [kg/m³].
        Available only if ``envinput.water_input`` is not ``None``.
    k_borehole_history : NDArray[np.float64]
        Thermal conductivity history for the borehole, shape (n_steps, n_bhes) [W/(m K)].
        Available only if ``envinput.water_input`` is not ``None``.
    cp_borehole_history : NDArray[np.float64]
        Volumetric heat capacity history for the borehole, shape (n_steps, n_bhes) [J/(m³ K)].
        Available only if ``envinput.water_input`` is not ``None``.
    rho_borehole_history : NDArray[np.float64]
        Density history for the borehole, shape (n_steps, n_bhes) [kg/m³].
        Available only if ``envinput.water_input`` is not ``None``.
    wc_history_ground : NDArray[np.float64]
        Residual water volume history for the ground, shape (n_steps, n_bhes) [m³].
        Available only if ``envinput.water_input`` is not ``None``.
    wc_history_borehole : NDArray[np.float64]
        Residual water volume history for the borehole, shape (n_steps, n_bhes) [m³].
        Available only if ``envinput.water_input`` is not ``None``.
    """

    model: PhysicalModel
    envprops: EnvironmentalProperties
    envinput: EnvironmentalTimeSeries
    timesteps: float
    n_steps: int
    mw_tot: NDArray[np.float64]  # shape: (n_bhes, n_steps) | (n_groups, n_steps)
    Tf1: NDArray[np.float64] | None = (
        None  # shape: (n_bhes, n_steps) | (n_groups, n_steps))
    )
    heat_flux_mode: HeatFluxMode | None = None
    output: OutputConfig | None = None
    fls_mode: str = "sqrt"  # "sqrt" | "continuous"
    groups: Dict | None = None
    fls_cache_dir: str | Path | None = None
    fls_image: bool = True
    fls_aggregation: bool = True
    boundary_condition: str = "temperature"  # "temperature" | "adiabatic"
    T_sup_kusuda: NDArray[np.float64] = field(init=False)
    T_middle_kusuda: NDArray[np.float64] = field(init=False)
    T_inf_kusuda: NDArray[np.float64] = field(init=False)
    env: ExternalEnvironment = field(init=False)
    T_bc: NDArray[np.float64] = field(init=False)  # boundary condition array
    results: dict = field(init=False)  # output of the last run
    fls: FiniteLineSolution | None = field(default=None, init=False)

    def __post_init__(self):
        # Tf1 calculation mode and field input check
        if self.heat_flux_mode is not None:
            if self.Tf1 is not None:
                raise ValueError(
                    "When heat_flux_mode is set, Tf1 must be set as None."
                )
            if self.model.fieldinput is None:
                if (len(self.heat_flux_mode.Q_buildings) != self.n_steps) or (
                    len(self.heat_flux_mode.T_supply) != self.n_steps
                    or (self.mw_tot.shape[1] != self.n_steps)
                ):
                    raise ValueError(
                        "Q_buildings, T_supply, and mw time series must have n_steps"
                    )
            else:
                if self.groups is not None:
                    if self.mw_tot.shape != (len(self.groups), self.n_steps):
                        raise ValueError(
                            "mw_tot time series must have n_bhes rows and n_steps columns"
                        )

                else:
                    if self.mw_tot.shape != (
                        self.model.fieldinput.n_bhes,
                        self.n_steps,
                    ):
                        raise ValueError(
                            "mw_tot time series must have n_bhes rows and n_steps columns"
                        )

        else:
            if self.Tf1 is None:
                raise ValueError(
                    "When heat_flux_mode is not set, Tf1 must be given as input."
                )

            if self.model.fieldinput is None:
                if (self.mw_tot.shape[1] != self.n_steps) or (
                    self.Tf1.shape[1] != self.n_steps
                ):
                    raise ValueError("mw_tot and Tf1 time series must have n_steps")
            else:
                if self.groups is not None:
                    if self.mw_tot.shape != (
                        len(self.groups),
                        self.n_steps,
                    ) or self.Tf1.shape != (len(self.groups), self.n_steps):
                        raise ValueError(
                            "mw_tot and Tf1 time series must have n_bhes rows and n_steps columns"
                        )

                else:
                    if self.mw_tot.shape != (
                        self.model.fieldinput.n_bhes,
                        self.n_steps,
                    ) or self.Tf1.shape != (self.model.fieldinput.n_bhes, self.n_steps):
                        raise ValueError(
                            "mw_tot and Tf1 time series must have n_bhes rows and n_steps columns"
                        )

        self.output = (self.output or OutputConfig())._resolve(
            self.n_steps, len(self.model.ground), self.heat_flux_mode is not None
        )

        # environmental input check
        if (
            len(self.envinput.T_ext) < self.n_steps
            or len(self.envinput.SolarRad) < self.n_steps
        ):
            raise ValueError(
                "T_ext and SolarRad time series have less than n_steps values"
            )
        if (
            len(self.envinput.T_ext) > self.n_steps
            or len(self.envinput.SolarRad) > self.n_steps
        ):
            warnings.warn(
                "T_ext and SolarRad lengths > n_steps, the first n_steps values are used",
                UserWarning,
                stacklevel=3,
            )

        if self.envinput.water_input is not None:
            water_input = self.envinput.water_input
            if len(water_input) < self.n_steps:
                raise ValueError("water_input time series has less than n_steps values")
            if (self.model.borehole.D_irrigation is None) | (
                self.model.borehole.perf_fraction is None
            ):
                raise ValueError(
                    "When water_input is defined, D_irrigation and perf_fraction must be set as float in the BoreholeGeomtery class"
                )

            self.bh_p_varprops = SoilMoisture(
                water_input=water_input,
                rho_dry=np.mean(self.model.borehole.rho_0),
                soil_type=self.model.borehole.soil_type,
            )

            self.k_borehole_history = np.zeros((self.n_steps), dtype=np.float64)
            self.cp_borehole_history = copy.deepcopy(self.k_borehole_history)
            self.rho_borehole_history = copy.deepcopy(self.k_borehole_history)

            self.wc_history_borehole = copy.deepcopy(self.k_borehole_history)

        if self.boundary_condition not in {"temperature", "adiabatic"}:
            raise ValueError(
                "boundary_condition must be 'temperature' or 'adiabatic', "
                f"got {self.boundary_condition!r}"
            )
        # to properly build ground rhs term
        self.adiabatic = self.boundary_condition == "adiabatic"
        # for the adiabatic warnings, judged on the inputs because run() overwrites
        # Tf1; NaN (pump off) compares equal when every borehole is off together
        self._uneven_mw = not np.allclose(self.mw_tot, self.mw_tot[0])
        self._uneven_tf1 = not self.heat_flux and not np.allclose(
            self.Tf1, self.Tf1[0], equal_nan=True
        )

        self.env = ExternalEnvironment(envprops=self.envprops, envinput=self.envinput)
        self.T_sup_kusuda, self.T_middle_kusuda, self.T_inf_kusuda = kusuda_achenbach(
            self.model.ground[0],
            self.model.borehole,
            self.envprops,
            self.envinput.Tm,
            self.timesteps,
            self.n_steps,
        )
        self._init_fls()
        self._boundary_condition()

        if self.heat_flux_mode is not None:
            self._init_heat_flux_state()

    @property
    def heat_flux(self) -> bool:
        return self.heat_flux_mode is not None

    def _init_heat_flux_state(self) -> None:
        self.COP = np.full(self.n_steps, np.nan, dtype=np.float64)
        self.EER = np.full(self.n_steps, np.nan, dtype=np.float64)
        self.Q_ground = np.full(self.n_steps, np.nan, dtype=np.float64)
        self.abs_err = np.full(self.n_steps, np.nan, dtype=np.float64)

    def _boundary_condition(self) -> None:
        self.T_bc = self.T_middle_kusuda[
            :,
            [
                j * self.model.ground[0].n_mesh
                for j in range(self.model.ground[0].m_mesh)
            ],
        ]
        self.T_bc = np.repeat(self.T_bc[:, None, :], len(self.model.ground), axis=1)

    def _init_fls(self) -> None:
        fls_modes = {"sqrt", "continuous"}
        if self.fls_mode not in fls_modes:
            raise ValueError(
                "fls_mode must be sqrt or continuous, see documentations to choose the one you prefer"
            )

        time_hist = np.arange(
            self.timesteps,
            self.timesteps * (self.n_steps + 1),
            self.timesteps,
            dtype=np.float64,
        )  # dt array: (dt, 2 dt, 3 dt, 4 dt, ...., (n_steps + 1) * dt)

        if len(self.model.ground) > 1 and not self.adiabatic:
            self.fls = FiniteLineSolution(
                physicalmodel=self.model,
                n_steps=self.n_steps,
                time_hist=time_hist,
                fls_mode=self.fls_mode,
                fls_image=self.fls_image,
                aggregation=self.fls_aggregation,
                cache_dir=self.fls_cache_dir,
            )

    def run(
        self,
        parallel: bool | None = None,
        series: bool | None = None,
    ) -> dict:
        """
        Run the simulation in parallel or series mode.

        Dispatches to ``_run_parallel()`` or ``_run_series()`` based on the
        provided flags. For single-borehole configurations, ``parallel`` and
        ``series`` must both be ``None``.

        Parameters
        ----------
        parallel : bool or None
            Set to ``True`` to run in parallel mode (independent boreholes).
        series : bool or None
            Set to ``True`` to run in series mode (fluid outlet chaining).

        Returns
        -------
        dict
            ``self.results``: the output selected by ``self.output``. With
            ``output.path`` it is also written to that directory, one row
            per saved step during the run and ``results.npz`` at the end;
            ``carm.load_results`` reads it back.

        Raises
        ------
        ValueError
            If both or neither flags are set, or if series groups are not defined.
        MemoryError
            Before the first step, if the selected output (float64, held in
            RAM when ``output.path`` is ``None``) is larger than the available memory
            (``psutil.virtual_memory().available``). Only the output is
            counted, not the solver's own arrays (``q_nbhes``, the aggregation
            sums, ``qfluid`` in series mode, ``T_bc``), which grow with
            ``n_steps x n_bhes`` whatever ``self.output`` selects. With ``fls_aggregation=False`` the FLS
            increments are already allocated when ``run`` starts, so they are
            already out of the available memory. The message gives the field
            and time-series sizes and suggests ``OutputConfig(path=...)``,
            ``every=``, ``boreholes=`` or fewer ``field_steps``, and
            ``fls_cache_dir=`` when full superposition holds the increments
            in RAM. No check when ``output.path`` is set.

        Examples
        --------
        >>> results = sim.run(parallel=True)
        >>> results["T_out"].shape
        (n_steps, n_bhes)
        """

        self._check_memory()

        if len(self.model.ground) > 1:

            if parallel is True and series is None:
                return self._run_parallel()

            elif parallel is None and series is True:
                nodes = sorted(list(self.model.field._borehole_graph))
                neighbors = {
                    b: list(self.model.field._borehole_graph.neighbors(b))
                    for b in nodes
                }

                if self.groups is None:
                    raise ValueError("Define series groups to put in parallel")

                for group in self.groups.values():
                    if not all(b in neighbors[a] for a, b in zip(group, group[1:])):
                        raise ValueError("Some borehole can't be connected in series")

                return self._run_series()

            else:
                raise ValueError(
                    "Invalid configuration: set exactly one of parallel or series to True"
                )
        else:
            if parallel is not None and series is not None:
                raise ValueError(
                    "Series and Parallel must be set as None when running single borehole configuration"
                )
            else:
                return self._run_parallel()

    def _warn_adiabatic(self, series: bool) -> None:
        """Warn when the adiabatic condition is an approximation for this run."""
        if not self.adiabatic:
            return
        if len(self.model.ground) == 1:
            warnings.warn(
                "boundary_condition='adiabatic' with a single borehole models one "
                "cell of an infinite field of identical boreholes spaced "
                f"2·rn = {2 * self.model.ground_geom.rn:g} m apart, not an "
                "isolated borehole. Use the default 'temperature' condition for "
                "an isolated borehole.",
                UserWarning,
                stacklevel=4,  # run -> _run_* -> here
            )
            return
        reasons = []
        if series:
            reasons.append("the boreholes are connected in series")
        if self._uneven_mw:
            reasons.append("the mass flows differ between boreholes")
        if not series and self._uneven_tf1:
            reasons.append("the inlet temperatures differ between boreholes")
        if reasons:
            warnings.warn(
                "boundary_condition='adiabatic' is an approximation here: "
                + "; ".join(reasons)
                + ", so the boreholes don't exchange the same heat and there is "
                "no symmetry plane between neighbours. Use the default "
                "'temperature' condition to account for the interference with "
                "the FLS penalty.",
                UserWarning,
                stacklevel=4,  # run -> _run_* -> here
            )

    def _solve_borehole(
        self,
        j: int,
        gr_p,
        mw: float,
        Tf1_j: float,
        T_bc_j: NDArray[np.float64],
        old_state: tuple,
        T_ext: float,
        T_sky: float,
        SolarRad: float,
        adiabatic: bool,
    ) -> NDArray[np.float64]:
        """Solve one borehole for one Picard iteration.

        Gets the factorized system matrix from ``self._factorizations``;
        assembles the RHS from the previous-timestep state (``old_state``,
        the tuple returned by ``PhysicalModel._get_temperatures``); and
        solves for the new borehole state.
        """
        _, lu = self._factorizations.get(j, mw, adiabatic)

        T_borehole_old, T_ground_old, T_ground_sup_old, T_ground_inf_old, Ts_old = (
            old_state
        )

        b = build_global_rhs(
            self.model,
            gr_p,
            self.env,
            self.timesteps,
            T_ground_old,
            T_borehole_old,
            T_ground_sup_old,
            T_ground_inf_old,
            Ts_old,
            T_ext,
            T_sky,
            T_bc_j,
            SolarRad,
            mw,
            Tf1_j,
            adiabatic,
        )

        assert np.all(np.isfinite(b)), "b contains NaN or Inf"

        T_new_j = lu.solve(b)

        assert np.all(np.isfinite(T_new_j)), "T_new is not finite"

        return T_new_j

    def _picard_step(
        self,
        step: int,
        currstate: State,
        outlet_idx,
        tf1_array: NDArray[np.float64],
        tf1_bookkeeping: Callable[[], None],
        solve_and_chain: Callable[[], NDArray[np.float64]],
        q_nbhes_seed: Callable[[str], None],
    ) -> None:
        """Run one timestep's Picard fixed-point iteration.

        Owns the outer skeleton shared by ``_run_parallel``/``_run_series``:
        the ``while`` loop control, the COP/EER/``Q_ground`` block, the
        convergence check, and the output record. Adapters supply
        ``tf1_bookkeeping`` (idx_null/idx_on handling), ``solve_and_chain``
        (the per-unit solve: parallel's flat loop vs. series' chained
        groups, built on ``_solve_borehole``), and ``q_nbhes_seed`` (sets
        the borehole heat flux ``q_nbhes[step]`` used by the FLS; called
        with ``phase`` "pre_loop", "in_loop" and "post_loop", and each
        adapter acts only on the phase(s) its mode needs).
        """
        model = self.model
        ground = model.ground[0]
        borehole = model.borehole
        ns = ground.m_mesh_sup + 1
        nm = ground.m_mesh * ground.n_mesh

        maxerr = 10  # W
        Niter = 200  # -

        tf1_bookkeeping()

        T_bc_base = self.T_bc[step].copy()

        Tfout_iter = np.mean(
            currstate.T_state[outlet_idx, ns + nm + borehole.id_outlet]
        )

        # COP, EER and Qground values are calculated before entering in Picard loop if heat_flux mode is True
        if self.heat_flux and step != 0 and self.heat_flux_mode.Q_buildings[step] != 0:

            Tfout = currstate.T_state[outlet_idx, ns + nm + borehole.id_outlet]
            Tfout_iter = np.sum(self.mw_tot[:, step] * Tfout) / np.sum(
                self.mw_tot[:, step]
            )  # Temperature weighted average according to mass flow

            if self.heat_flux_mode.Q_buildings[step] > 0:

                self.COP[step] = self.heat_flux_mode.cop_curve(
                    self.heat_flux_mode.T_supply[step] - Tfout_iter
                )
                self.Q_ground[step] = -self.heat_flux_mode.Q_buildings[step] * (
                    1 - 1 / self.COP[step]
                )

            elif self.heat_flux_mode.Q_buildings[step] < 0:

                self.EER[step] = self.heat_flux_mode.eer_curve(
                    Tfout_iter - self.heat_flux_mode.T_supply[step]
                )
                self.Q_ground[step] = -self.heat_flux_mode.Q_buildings[step] * (
                    1 + 1 / self.EER[step]
                )

        q_nbhes_seed("pre_loop")

        err = np.inf
        it = 0

        # Picard iteration to calculate Tfout untile 200 iterations are reached or Qground (from COP / EER) - q_liv (m*cp*dT) < 10 W
        while err > maxerr and it < Niter:

            if self.heat_flux and step != 0 and self.heat_flux_mode.Q_buildings[step] != 0:
                tf1_array[:, step] = Tfout_iter + self.Q_ground[step] / (
                    np.sum(self.mw_tot[:, step]) * self.model.fluid.cp_w
                )

            q_nbhes_seed("in_loop")

            # Boundary condition is updated on T_bc_base to avoid cumulating penalty temeprature during the while cycle according to new q_nbhes
            if self.fls is not None:
                self.T_bc[step] = T_bc_base + self.fls._compute_delta_t(
                    q_nbhes=self.q_nbhes, step=step
                )

            T_new_step = solve_and_chain()

            currstate.update(T_new_step)

            if self.heat_flux and step != 0 and self.heat_flux_mode.Q_buildings[step] != 0:
                Tfout = currstate.T_state[outlet_idx, ns + nm + borehole.id_outlet]
                Tfout_iter = np.sum(self.mw_tot[:, step] * Tfout) / np.sum(
                    self.mw_tot[:, step]
                )
                q_liv = (
                    np.sum(self.mw_tot[:, step])
                    * self.model.fluid.cp_w
                    * (Tfout_iter - np.mean(tf1_array[:, step]))
                )
                err = abs(self.Q_ground[step] - (-q_liv))
                it += 1

                self.abs_err[step] = err

            else:
                err = 0.0
                break

        if err > maxerr:
            logger.warning(
                "Picard step %d did not converge in %d iterations (residual %.1f W)",
                step,
                Niter,
                err,
            )

        if self.heat_flux:
            logger.debug(
                "step %5d | it %3d | EER %7.3f | COP %7.3f | Q_ground %10.1f | Tf1 %7.2f | Tfout %7.2f | err %8.2f",
                step,
                it,
                self.EER[step],
                self.COP[step],
                self.Q_ground[step],
                np.mean(tf1_array[:, step]),
                Tfout_iter,
                err,
            )

        q_nbhes_seed("post_loop")

        self._recorder.record(step + 1, currstate.T_state)

    def _check_memory(self) -> None:
        """Raise ``MemoryError`` if the selected output will not fit in the available RAM."""
        if self.output.path is not None:
            return
        gib = 1024**3
        ground = self.model.ground[0]
        borehole = self.model.borehole
        n_dof = (
            (ground.m_mesh_sup + 1)  # upper ground layers
            + ground.m_mesh * ground.n_mesh  # middle ground layers
            + borehole.m_mesh * borehole.n_equations  # middle borehole layers
            + ground.m_mesh_inf  # lower ground layers
        )
        n_sel = len(self.output.boreholes)
        n_saved = self.n_steps // self.output.every
        itemsize = np.dtype(np.float64).itemsize
        field_bytes = len(self.output.field_steps) * n_sel * n_dof * itemsize
        series_bytes = itemsize * sum(
            n_saved if name in ("COP", "EER") else n_saved * n_sel
            for name in self.output.variables
        )
        output_bytes = field_bytes + series_bytes
        # under full superposition the FLS increments are already allocated, so available excludes them
        available = psutil.virtual_memory().available
        if output_bytes <= available:
            return

        message = (
            f"The selected output needs {output_bytes / gib:.2f} GiB in RAM (field: "
            f"{field_bytes / gib:.2f} GiB, time series: {series_bytes / gib:.2f} GiB), "
            f"but only {available / gib:.2f} GiB are available. Pass "
            f"OutputConfig(path=...) to stream it to disk, or save less with every=, "
            f"boreholes= or fewer field_steps."
        )
        if (
            self.fls is not None
            and not self.fls.aggregation
            and not isinstance(self.fls._response_increments, np.memmap)
        ):
            fls_bytes = self.fls._response_increments.nbytes
            message += (
                f" The FLS increments already hold {fls_bytes / gib:.2f} GiB in RAM: "
                f"fls_cache_dir= on Simulation would memory-map them and free that memory."
            )
        raise MemoryError(message)

    def _new_recorder(self) -> Recorder:
        """
        Build the recorder of this run, after ``q_nbhes`` is allocated.
        Releases the previous run's results first, so that a rerun can
        reopen the same files.
        """
        self.results = None
        self._recorder = None
        return Recorder(
            self.output,
            self.n_steps,
            self.model.ground[0],
            self.model.borehole,
            self.q_nbhes,
            self.COP if self.heat_flux else None,
            self.EER if self.heat_flux else None,
        )

    def _finish_results(self) -> dict:
        """Add the fixed entries to the recorded output and store it as ``self.results``."""
        fixed = dict(
            timesteps=np.array(self.timesteps),
            rn_list=np.array([gr_p.rn for gr_p in self.model.ground]),
        )
        if self.envinput.water_input is not None:
            fixed.update(
                k_borehole=self.k_borehole_history.copy(),
                cp_borehole=self.cp_borehole_history.copy(),
                rho_borehole=self.rho_borehole_history.copy(),
                water_content_borehole=self.wc_history_borehole.copy(),
            )
        self.results = self._recorder.finish(**fixed)
        return self.results

    def _run_parallel(self) -> dict:
        self._warn_adiabatic(series=False)
        tic = time.time()  # start simulation

        model = self.model
        ground = model.ground[0]  # alias for ground
        borehole = model.borehole  # alias for borehole
        n = len(model.ground)  # number of boreholes
        ns = ground.m_mesh_sup + 1  # upper ground layers
        nm = ground.m_mesh * ground.n_mesh  # middle ground layers
        nb = borehole.m_mesh * borehole.n_equations  # middle borehole layers
        ninf = ground.m_mesh_inf  # lower ground layers

        T0_matrix = np.zeros(
            (n, (ns + nm + nb + ninf)), dtype=np.float64
        )  # Starting condition initialization

        self.q_nbhes = np.zeros(
            (self.n_steps, n), dtype=np.float64
        )  # Borehole heat flux array, n_steps x n_bhes

        self._recorder = self._new_recorder()

        Tstartsup = self.T_sup_kusuda[0, :].ravel()
        Tstartmiddle = self.T_middle_kusuda[0, :].ravel()
        Tstartinf = self.T_inf_kusuda[0, :].ravel()

        T0 = np.concatenate((Tstartsup, Tstartmiddle, Tstartinf))
        T0_matrix[:] = T0  # broadcasting on number of borehole axis

        currstate = State(T0_matrix)
        self._recorder.record(0, T0_matrix)

        self._factorizations = FactorizationCache(model, self.env, self.timesteps)

        if self.heat_flux:
            self.Tf1 = np.zeros((n, self.n_steps), dtype=np.float64)
            self.Tf1[:, 0] = T0_matrix[:, ns + nm + borehole.id_inlet]

        for step in range(self.n_steps):
            # external environment aliasing
            T_ext = self.envinput.T_ext[step]
            T_sky = self.env.T_sky[step]
            SolarRad = self.env.envinput.SolarRad[step]

            currstate.save_old()

            if self.envinput.water_input is not None and step != 0:
                tol = 1e-3
                k_bh, cp_bh, rho_bh = self._props_calculation(
                    step=step,
                    borehole=borehole,
                )
                if (
                    abs(np.mean(borehole.k0) - k_bh) > tol
                    or abs(np.mean(borehole.cp_0) - cp_bh) > tol
                    or abs(np.mean(borehole.rho_0) - rho_bh) > tol
                ):
                    borehole._update_properties(k_bh, cp_bh, rho_bh)

            def tf1_bookkeeping() -> None:
                # Tf1 is updated according to simulated values for boreholes in off-status
                idx_null = np.where(self.mw_tot[:, step] == 0)[0]
                if len(idx_null) > 0:
                    self.Tf1[idx_null, step] = currstate.T_old[
                        idx_null, ns + nm + (borehole.id_inlet)
                    ]

            def solve_and_chain() -> NDArray[np.float64]:
                T_new_step = np.zeros((n, (ns + nm + nb + ninf)))
                for j, gr_p in enumerate(model.ground):

                    old_state = self.model._get_temperatures(currstate, j, use_old=True)

                    T_new_j = self._solve_borehole(
                        j,
                        gr_p,
                        self.mw_tot[j, step],
                        self.Tf1[j, step],
                        self.T_bc[step, j],
                        old_state,
                        T_ext,
                        T_sky,
                        SolarRad,
                        self.adiabatic,
                    )

                    T_new_step[j, :] = T_new_j

                return T_new_step

            def q_nbhes_seed(phase: str) -> None:
                if phase == "in_loop" and step != 0:
                    Tfout_now = currstate.T_state[:, ns + nm + borehole.id_outlet]
                    self.q_nbhes[step] = (
                        self.mw_tot[:, step]
                        * model.fluid.cp_w
                        * (self.Tf1[:, step] - Tfout_now)
                    )
                elif phase == "post_loop" and self.heat_flux and step != 0:
                    # If heat_flux is True the new q_nbhes is evaluated according to last Tfout calculated
                    Tfout_fin = currstate.T_state[:, ns + nm + borehole.id_outlet]
                    self.q_nbhes[step] = (
                        self.mw_tot[:, step]
                        * model.fluid.cp_w
                        * (self.Tf1[:, step] - Tfout_fin)
                    )

            self._picard_step(
                step,
                currstate,
                outlet_idx=slice(None),
                tf1_array=self.Tf1,
                tf1_bookkeeping=tf1_bookkeeping,
                solve_and_chain=solve_and_chain,
                q_nbhes_seed=q_nbhes_seed,
            )

        toc = time.time()

        logger.info("Simulation loop running time: %.2f seconds", toc - tic)

        return self._finish_results()

    def _run_series(self) -> dict:
        self._warn_adiabatic(series=True)
        tic = time.time()  # start simulation

        model = self.model
        ground = model.ground[0]  # alias for ground
        borehole = model.borehole  # alias for borehole
        n = len(model.ground)  # number of boreholes
        ns = ground.m_mesh_sup + 1  # upper ground layers
        nm = ground.m_mesh * ground.n_mesh  # middle ground layers
        nb = borehole.m_mesh * borehole.n_equations  # middle borehole layers
        ninf = ground.m_mesh_inf  # lower ground layers
        n_groups = len(self.groups.values())

        T0_matrix = np.zeros(
            (n, (ns + nm + nb + ninf)), dtype=np.float64
        )  # Starting condition initialization

        self.q_nbhes = np.zeros((self.n_steps, n), dtype=np.float64)  # fluid heat flux array, n_steps x n_bhes

        self._recorder = self._new_recorder()

        qfluid = copy.deepcopy(self.q_nbhes)

        Tstartsup = self.T_sup_kusuda[0, :].ravel()
        Tstartmiddle = self.T_middle_kusuda[0, :].ravel()
        Tstartinf = self.T_inf_kusuda[0, :].ravel()

        T0 = np.concatenate((Tstartsup, Tstartmiddle, Tstartinf))
        T0_matrix[:] = T0  # broadcasting on number of borehole axis

        currstate = State(T0_matrix)
        self._recorder.record(0, T0_matrix)

        self._factorizations = FactorizationCache(model, self.env, self.timesteps)

        group_inlet_fluid_idx = np.array([g[0] for g in self.groups.values()]) # to define the head boreholes of each series connection
        group_outlet_fluid_idx = np.array([g[-1] for g in self.groups.values()]) # to define the bottom boreholes of each series connection
        mw_boreholes = np.repeat(self.mw_tot, [len(g) for g in self.groups.values()], axis = 0) # to account for the massflow of each borehole

        self.Tf1_groups = np.zeros((n_groups, self.n_steps), dtype=np.float64)
        self.Tf1_groups[:, 0] = T0_matrix[group_outlet_fluid_idx, ns + nm + borehole.id_inlet]

        for step in range(self.n_steps):
            # external environment aliasing
            T_ext = self.envinput.T_ext[step]
            T_sky = self.env.T_sky[step]
            SolarRad = self.env.envinput.SolarRad[step]

            currstate.save_old()

            # borehole properties are updated according to the following condition
            if self.envinput.water_input is not None and step != 0:
                tol = 1e-3
                k_bh, cp_bh, rho_bh = self._props_calculation(
                    step=step,
                    borehole=borehole,
                )
                if (
                    abs(np.mean(borehole.k0) - k_bh) > tol
                    or abs(np.mean(borehole.cp_0) - cp_bh) > tol
                    or abs(np.mean(borehole.rho_0) - rho_bh) > tol
                ):
                    borehole._update_properties(k_bh, cp_bh, rho_bh)

            def tf1_bookkeeping() -> None:
                idx_null = np.where(self.mw_tot[:, step] == 0)[0]
                if len(idx_null) > 0:
                    self.Tf1_groups[idx_null, step] = currstate.T_old[
                        group_inlet_fluid_idx[idx_null], ns + nm + (borehole.id_inlet)
                    ]

                # When mw is on and heat_flux is False, the head-of-group known
                # term must come from the user-provided Tf1. In heat_flux mode
                # self.Tf1 is None; Tf1_groups is instead set below from Q_ground.
                if not self.heat_flux:
                    idx_on = np.where(self.mw_tot[:, step] != 0)[0]
                    if len(idx_on) > 0:
                        self.Tf1_groups[idx_on, step] = self.Tf1[idx_on, step]

            def solve_and_chain() -> NDArray[np.float64]:
                T_new_step = np.zeros((n, (ns + nm + nb + ninf)))
                for i, group in enumerate(self.groups.values()):

                    mw_loc = self.mw_tot[i, step]
                    Tf1_loc = self.Tf1_groups[i, step]
                    for j in group:
                        gr_p = self.model.ground[j]

                        old_state = self.model._get_temperatures(currstate, j, use_old=True)

                        T_new_i_j = self._solve_borehole(
                            j,
                            gr_p,
                            mw_loc,
                            Tf1_loc,
                            self.T_bc[step, j],
                            old_state,
                            T_ext,
                            T_sky,
                            SolarRad,
                            False,
                        )

                        Tfout_loc = T_new_i_j[ns + nm + borehole.id_outlet]
                        qfluid[step, j] = mw_loc * model.fluid.cp_w * (Tf1_loc - Tfout_loc)
                        self.q_nbhes[step, j] = qfluid[step, j]

                        Tf1_loc = Tfout_loc

                        T_new_step[j, :] = T_new_i_j

                return T_new_step

            def q_nbhes_seed(phase: str) -> None:
                if phase == "pre_loop" and step != 0:
                    Tfinlet_fls = currstate.T_old[:, ns + nm + borehole.id_inlet]
                    Tfout_fls = currstate.T_old[:, ns + nm + borehole.id_outlet]
                    qfluid[step] = (
                        mw_boreholes[:, step]
                        * model.fluid.cp_w
                        * (Tfinlet_fls - Tfout_fls)
                    )
                    self.q_nbhes[step] = qfluid[step]

            self._picard_step(
                step,
                currstate,
                outlet_idx=group_outlet_fluid_idx,
                tf1_array=self.Tf1_groups,
                tf1_bookkeeping=tf1_bookkeeping,
                solve_and_chain=solve_and_chain,
                q_nbhes_seed=q_nbhes_seed,
            )

        toc = time.time()

        logger.info("Simulation loop running time: %.2f seconds", toc - tic)

        return self._finish_results()

    def _props_calculation(self, step: int, borehole):

        k_bh, cp_bh, rho_bh = self.bh_p_varprops._properties_calculation(
            step=step,
            timesteps=self.timesteps,
            V=np.pi * (borehole.D0**2) / 4.0 * borehole.Lbore,
            L=borehole.Lbore,
            A_irr=np.pi
            * borehole.D_irrigation
            * borehole.perf_fraction
            * borehole.Lbore,
            q=np.mean(
                self.q_nbhes[step - 1]
            ),  # shared status because wc sensitivity to the borehole heat flux is very low
        )

        self.k_borehole_history[step] = k_bh
        self.cp_borehole_history[step] = cp_bh
        self.rho_borehole_history[step] = rho_bh

        self.wc_history_borehole[step] = self.bh_p_varprops.Wvol_r

        return k_bh, cp_bh, rho_bh
