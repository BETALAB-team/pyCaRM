# -*- coding: utf-8 -*-
"""
Results test: ``sim.results``, the in-RAM dictionary that ``run()`` returns.

Every series must equal the matching slice of the full field saved with
``OutputConfig(variables="all", field_steps="all")``, so the field is the
source of truth here; the field itself is pinned against its own flat block
and against the initial condition.
"""
import numpy as np
import pytest

from carm import (
    GroundGeometry,
    GroundMesh,
    BoreholeGeometry,
    BoreholeMesh,
    BoreholeThermalProperties,
    SingleUtube,
    Coaxial,
    Fluid,
    FieldInput,
    PhysicalModel,
    EnvironmentalProperties,
    EnvironmentalTimeSeries,
    Simulation,
    HeatFluxMode,
    OutputConfig,
)

N_STEPS = 12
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
def thermal_props():
    return BoreholeThermalProperties(cp_0=1460.0, rho_0=1655.0, k0=1.8)


@pytest.fixture
def single_utube(fluid, thermal_props):
    return SingleUtube(
        geom=BoreholeGeometry(Lbore=20.0, D0=0.15),
        mesh=BoreholeMesh(m_mesh=6),
        thermalprops=thermal_props,
        fluid=fluid,
        pipe_thick=0.003,
        pipe_spacing=0.0823,
        Dpi=0.026,
        n_pipes=2,
        Rp0=0.25,
        RppB=0.72,
    )


@pytest.fixture
def coaxial_swapped(fluid, thermal_props):
    # "2_1" swaps id_inlet / id_outlet: id_outlet is n_equations - 2
    return Coaxial(
        geom=BoreholeGeometry(Lbore=20.0, D0=0.15),
        mesh=BoreholeMesh(m_mesh=6),
        thermalprops=thermal_props,
        fluid=fluid,
        Dp1i=0.032,
        Dp2i=0.110,
        pipe1_thick=0.003,
        pipe2_thick=0.006,
        k_pipe1=0.38,
        k_pipe2=0.38,
        supply_and_return="2_1",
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
    return EnvironmentalTimeSeries.from_array(13.0, T_ext, solar_rad)


def _model(borehole, fluid, n_bhes):
    fi = None
    if n_bhes > 1:
        fi = FieldInput(
            n_bhes=n_bhes, xmin=-5.0, ymin=-5.0, xmax=15.0, ymax=5.0, rb=0.075,
            layout="irregular",
        )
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


def _sim(model, env_props, env_series, mode=None, heat_flux=False, output=None):
    n_bhes = len(model.ground)
    groups = {0: list(range(n_bhes))} if mode == "series" else None
    n_rows = 1 if groups else n_bhes
    mw_tot = np.full((n_rows, N_STEPS), 0.2, dtype=np.float64)
    kwargs = {}
    if heat_flux:
        kwargs["heat_flux_mode"] = HeatFluxMode(
            Q_buildings=np.full(N_STEPS, 1000.0, dtype=np.float64),
            T_supply=np.full(N_STEPS, 45.0, dtype=np.float64),
        )
        kwargs["Tf1"] = None
    else:
        kwargs["Tf1"] = np.full((n_rows, N_STEPS), TG - 5.0, dtype=np.float64)
    return Simulation(
        model=model, envprops=env_props, envinput=env_series, timesteps=3600.0,
        n_steps=N_STEPS, mw_tot=mw_tot, groups=groups, output=output, **kwargs,
    )


def _run(sim, mode):
    return sim.run(**({mode: True} if mode else {}))


FULL = OutputConfig(variables="all", field_steps="all")


@pytest.mark.parametrize(
    "case",
    [
        ("single_utube", 2, "parallel", False),
        ("single_utube", 2, "series", False),
        ("single_utube", 2, "series", True),
        ("coaxial_swapped", 1, None, False),
    ],
)
def test_series_match_full_field(case, fluid, env_props, env_series, request):
    """T_in, T_out, T_bw, q, COP and EER equal the matching slices of the full
    field (and of the solver's q_nbhes / COP / EER) in both run modes, with
    the swapped Coaxial reading id_outlet = n_equations - 2."""
    bhe, n_bhes, mode, heat_flux = case
    borehole = request.getfixturevalue(bhe)
    sim = _sim(_model(borehole, fluid, n_bhes), env_props, env_series, mode, heat_flux, FULL)
    results = _run(sim, mode)

    assert results is sim.results
    T_bh = results["T_borehole"][1:]  # (n_steps, n_bhes, m_mesh, n_equations)
    np.testing.assert_array_equal(results["T_in"], T_bh[:, :, 0, borehole.id_inlet])
    np.testing.assert_array_equal(results["T_out"], T_bh[:, :, 0, borehole.id_outlet])
    np.testing.assert_allclose(
        results["T_bw"], T_bh[:, :, :, borehole.id_shell].mean(axis=2), rtol=1e-14
    )
    np.testing.assert_array_equal(results["q"], sim.q_nbhes)
    np.testing.assert_array_equal(results["steps"], np.arange(1, N_STEPS + 1))
    if heat_flux:
        np.testing.assert_array_equal(results["COP"], sim.COP)
        np.testing.assert_array_equal(results["EER"], sim.EER)
    else:
        assert "COP" not in results


@pytest.mark.parametrize("every", [3, 5])
@pytest.mark.parametrize("mode", ["parallel", "series"])
def test_every_and_boreholes_select_rows_and_columns(
    every, mode, single_utube, fluid, env_props, env_series
):
    """every= keeps steps every, 2·every, … up to n_steps (12 // 5 = 2 rows),
    boreholes= keeps the chosen columns, in the series and in the field."""
    model = _model(single_utube, fluid, 2)
    full = _run(_sim(model, env_props, env_series, mode, output=FULL), mode)
    sub = _run(
        _sim(model, env_props, env_series, mode, output=OutputConfig(
            variables="all", boreholes=[1], every=every, field_steps=[0, 7, 12],
        )),
        mode,
    )

    steps = np.arange(every, N_STEPS + 1, every)
    np.testing.assert_array_equal(sub["steps"], steps)
    np.testing.assert_array_equal(sub["field_steps"], [0, 7, 12])
    np.testing.assert_array_equal(sub["boreholes"], [1])
    for name in ("T_in", "T_out", "T_bw", "q"):
        assert sub[name].shape == (len(steps), 1)
        np.testing.assert_array_equal(sub[name], full[name][steps - 1][:, [1]])
    for name in ("T_ground", "T_borehole", "T_sup", "T_inf"):
        np.testing.assert_array_equal(sub[name], full[name][[0, 7, 12]][:, [1]])


def test_default_output_has_no_field(single_utube, fluid, env_props, env_series):
    """The default keeps T_in, T_out, q and no field."""
    results = _run(_sim(_model(single_utube, fluid, 1), env_props, env_series), None)

    assert set(results) == {
        "T_in", "T_out", "q", "steps", "field_steps", "boreholes", "timesteps", "rn_list",
    }
    assert results["T_out"].shape == (N_STEPS, 1)
    assert results["field_steps"].shape == (0,)


def test_field_views_share_one_block_in_solver_order(
    single_utube, fluid, env_props, env_series
):
    """T_ground, T_borehole, T_sup, T_inf are views of one block (no copy),
    and the initial field (Kusuda-Achenbach, depth-only) is constant along
    each layer's radial ground nodes and borehole nodes: a transposed
    reshape would mix depths within a row."""
    sim = _sim(_model(single_utube, fluid, 2), env_props, env_series, "parallel", output=FULL)
    results = sim.run(parallel=True)
    views = [results[name] for name in ("T_ground", "T_borehole", "T_sup", "T_inf")]

    block = views[0].base
    assert block is not None
    for view in views:
        assert view.base is block
        assert np.shares_memory(view, block)

    T_ground, T_borehole = results["T_ground"][0], results["T_borehole"][0]
    assert T_ground.shape == (2, 6, 4)
    assert T_borehole.shape == (2, 6, single_utube.n_equations)
    np.testing.assert_array_equal(T_ground, np.repeat(T_ground[:, :, :1], 4, axis=2))
    np.testing.assert_array_equal(T_borehole, np.repeat(T_ground[:, :, :1], T_borehole.shape[2], axis=2))
    assert np.ptp(T_ground[0, :, 0]) > 0  # depths differ
    np.testing.assert_array_equal(results["T_sup"][0], np.tile(sim.T_sup_kusuda[0], (2, 1)))
    np.testing.assert_array_equal(results["T_inf"][0], np.tile(sim.T_inf_kusuda[0], (2, 1)))


def test_rerun_replaces_results(single_utube, fluid, env_props, env_series):
    """A second run builds a new dict with the same values."""
    sim = _sim(_model(single_utube, fluid, 1), env_props, env_series, output=FULL)
    first = sim.run()
    second = sim.run()

    assert second is sim.results
    assert second is not first
    assert not np.shares_memory(first["T_ground"], second["T_ground"])
    for name in first:
        np.testing.assert_array_equal(first[name], second[name])
