# -*- coding: utf-8 -*-
"""
Results test: the warnings ``Simulation.run()`` raises when
``boundary_condition="adiabatic"`` is an approximation.

The adiabatic condition stands for a symmetry plane between identical
neighbours. ``run()`` warns, once and before the time loop, when the
boreholes don't exchange the same heat (series connection, different mass
flows, different inlet temperatures) or the model is a single borehole.
The checks need the series/parallel choice, which is only known in
``run()``, so each test runs a short simulation on a 1- or 2-borehole model.
"""
import warnings

import numpy as np
import pytest

from carm import (
    GroundGeometry,
    GroundMesh,
    BoreholeGeometry,
    BoreholeMesh,
    BoreholeThermalProperties,
    SingleUtube,
    Fluid,
    FieldInput,
    PhysicalModel,
    EnvironmentalProperties,
    EnvironmentalTimeSeries,
    Simulation,
    HeatFluxMode,
)

N_STEPS = 3
TG = 13.0


@pytest.fixture
def fluid():
    return Fluid(
        k_w=0.568709114496803,
        rho_w=1000.1435933169,
        cp_w=4207.40834247225,
        ni_w=1.49626063208248e-6,
    )


@pytest.fixture
def borehole(fluid):
    return SingleUtube(
        geom=BoreholeGeometry(Lbore=20.0, D0=0.15),
        mesh=BoreholeMesh(m_mesh=6),
        thermalprops=BoreholeThermalProperties(cp_0=1460.0, rho_0=1655.0, k0=1.8),
        fluid=fluid,
        pipe_thick=0.003,
        pipe_spacing=0.0823,
        Dpi=0.026,
        n_pipes=2,
        Rp0=0.25,
        RppB=0.72,
    )


@pytest.fixture
def env_props():
    return EnvironmentalProperties(
        R_ext=0.04, absorptance=0.6, eps=0.9, At=10.0,
        tau=3600.0, tau_y=31_536_000.0, tau_shift=1_296_000.0,
    )


@pytest.fixture
def env_series():
    T_ext = np.full(N_STEPS, 10.0, dtype=np.float64)
    solar_rad = np.full(N_STEPS, 200.0, dtype=np.float64)
    return EnvironmentalTimeSeries.from_array(TG, T_ext, solar_rad)


def _model(borehole, fluid, n_bhes):
    fi = None
    if n_bhes > 1:
        fi = FieldInput(n_bhes=n_bhes, xmin=-5.0, ymin=-5.0, xmax=15.0, ymax=5.0, rb=0.075)
        fi.from_array(np.arange(n_bhes) * 5.0, np.zeros(n_bhes))
    return PhysicalModel(
        ground_geom=GroundGeometry(rn=None if fi else 5.0, D0=0.15, L=20.0, L_sup=1.0, L_inf=5.0),
        ground_mesh=GroundMesh(n_mesh=4, m_mesh=6, m_mesh_sup=2, m_mesh_inf=2),
        borehole=borehole,
        fluid=fluid,
        Tg=TG,
        stratification=[(1.8, 947.37, 1900.0, 26.0)],
        fieldinput=fi,
    )


@pytest.fixture
def run(borehole, fluid, env_props, env_series):
    """Build a Simulation on an ``n_bhes`` model and run it.

    ``mw_tot`` and ``Tf1`` default to the same value in every row;
    ``mw``/``tf1`` override single rows as ``{row: value}``.
    """
    def _run(n_bhes, *, mw=None, tf1=None, groups=None, heat_flux=False,
             boundary_condition="adiabatic", **run_kwargs):
        n_rows = len(groups) if groups else n_bhes
        mw_tot = np.full((n_rows, N_STEPS), 0.2, dtype=np.float64)
        Tf1 = np.full((n_rows, N_STEPS), TG - 5.0, dtype=np.float64)
        for row, value in (mw or {}).items():
            mw_tot[row] = value
        for row, value in (tf1 or {}).items():
            Tf1[row] = value
        kwargs = {}
        if heat_flux:
            Tf1 = None
            kwargs["heat_flux_mode"] = HeatFluxMode(
                Q_buildings=np.full(N_STEPS, 3000.0), T_supply=np.full(N_STEPS, 45.0)
            )
        sim = Simulation(
            model=_model(borehole, fluid, n_bhes), envprops=env_props,
            envinput=env_series, timesteps=3600.0, n_steps=N_STEPS,
            mw_tot=mw_tot, Tf1=Tf1, groups=groups,
            boundary_condition=boundary_condition, **kwargs,
        )
        return sim.run(**run_kwargs)
    return _run


def test_series_warns(run):
    with pytest.warns(UserWarning, match="series"):
        run(2, groups={0: [0, 1]}, series=True)


def test_uneven_mass_flows_warn_in_parallel(run):
    with pytest.warns(UserWarning, match="mass flows differ"):
        run(2, mw={1: 0.3}, parallel=True)


def test_uneven_inlet_temperatures_warn_in_parallel(run):
    with pytest.warns(UserWarning, match="inlet temperatures differ"):
        run(2, tf1={1: TG - 3.0}, parallel=True)


def test_several_reasons_give_one_warning(run):
    with pytest.warns(UserWarning) as record:
        run(2, mw={1: 0.3}, tf1={1: TG - 3.0}, parallel=True)
    assert len(record) == 1
    assert "mass flows differ" in str(record[0].message)
    assert "inlet temperatures differ" in str(record[0].message)


def test_uneven_mass_flows_warn_in_heat_flux_mode(run):
    with pytest.warns(UserWarning, match="mass flows differ"):
        run(2, mw={1: 0.3}, heat_flux=True, parallel=True)


def test_single_borehole_warns_it_models_an_infinite_field(run):
    with pytest.warns(UserWarning, match=r"infinite field .* 10(\.0)? m apart"):
        run(1)


def test_parallel_with_equal_loads_does_not_warn(run):
    """Equal rows, pump-off steps (NaN inlet temperature) included."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        run(2, mw={0: [0.2, 0.0, 0.2], 1: [0.2, 0.0, 0.2]},
            tf1={0: [8.0, np.nan, 8.0], 1: [8.0, np.nan, 8.0]}, parallel=True)


@pytest.mark.parametrize(
    "case",
    [
        dict(n_bhes=1),
        dict(n_bhes=2, groups={0: [0, 1]}, series=True),
        dict(n_bhes=2, mw={1: 0.3}, tf1={1: TG - 3.0}, parallel=True),
    ],
    ids=["single", "series", "uneven-parallel"],
)
def test_temperature_condition_does_not_warn(run, case):
    case = dict(case)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        run(case.pop("n_bhes"), boundary_condition="temperature", **case)

