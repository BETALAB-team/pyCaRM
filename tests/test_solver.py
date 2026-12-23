# -*- coding: utf-8 -*-
"""
Tests for the simulation orchestrator module.

Covers: Simulation.__post_init__ — input validation (heat_flux/Tf1
combinations, mw_tot/Tf1 shape checks, environmental time series length,
water_input/soil-moisture prerequisites, fls_mode validation), and the
derived state it builds at construction time (adiabatic flag, FLS
instantiation, Kusuda-Achenbach profile shapes, boundary condition shape).

These are unit tests on construction, plus ``Simulation.run()``'s own
dispatch validation (parallel/series flag combinations, series-group
checks) — those guard clauses raise before any time-stepping happens, so
they stay as cheap as a construction-only test. The full time-stepping
loop itself is deliberately out of scope here and belongs to the
"results" test suite (energy-balance / regression checks). Mesh and step
counts are kept small on purpose to keep construction fast.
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
    Fluid,
    FieldInput,
    PhysicalModel,
    EnvironmentalProperties,
    EnvironmentalTimeSeries,
    Simulation,
    HeatFluxMode,
)
from carm.properties import SoilMoisture
from carm.state import State
from carm.matrix import build_global_matrix, build_global_rhs
from carm.simulation.factorization_cache import FactorizationCache

N_STEPS = 5


# ============================================================
# FIXTURES — building blocks
# ============================================================

@pytest.fixture
def fluid():
    return Fluid(
        k_w=0.568709114496803,
        rho_w=1000.1435933169,
        cp_w=4207.40834247225,
        ni_w=1.49626063208248e-6,
    )


@pytest.fixture
def ground_mesh():
    return GroundMesh(n_mesh=4, m_mesh=6, m_mesh_sup=2, m_mesh_inf=2)


@pytest.fixture
def stratification():
    return [(1.8, 947.37, 1900.0, 26.0)]  # L + L_sup + L_inf = 20 + 1 + 5


@pytest.fixture
def single_utube(fluid):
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
def single_utube_irrigation(fluid):
    """Same BHE, but with irrigation and soil_type enabled for the water_input tests."""
    return SingleUtube(
        geom=BoreholeGeometry(
            Lbore=20.0, D0=0.15, D_irrigation=0.02, perf_fraction=0.3
        ),
        mesh=BoreholeMesh(m_mesh=6),
        thermalprops=BoreholeThermalProperties(
            cp_0=1460.0, rho_0=1655.0, k0=1.8, soil_type="sand"
        ),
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
    return EnvironmentalTimeSeries.from_array(13.0, T_ext, solar_rad)


def _model_single(ground_mesh, stratification, borehole, fluid, rn=5.0):
    return PhysicalModel(
        ground_geom=GroundGeometry(rn=rn, D0=0.15, L=20.0, L_sup=1.0, L_inf=5.0),
        ground_mesh=ground_mesh,
        borehole=borehole,
        fluid=fluid,
        Tg=13.0,
        stratification=stratification,
    )


def _model_multi(ground_mesh, stratification, borehole, fluid, layout):
    fi = FieldInput(
        n_bhes=2, xmin=-5.0, ymin=-5.0, xmax=15.0, ymax=5.0, rb=0.075, layout=layout
    )
    fi.from_array(np.array([0.0, 5.0]), np.array([0.0, 0.0]))
    return PhysicalModel(
        ground_geom=GroundGeometry(rn=None, D0=0.15, L=20.0, L_sup=1.0, L_inf=5.0),
        ground_mesh=ground_mesh,
        borehole=borehole,
        fluid=fluid,
        Tg=13.0,
        stratification=stratification,
        fieldinput=fi,
    )


@pytest.fixture
def model_single(ground_mesh, stratification, single_utube, fluid):
    return _model_single(ground_mesh, stratification, single_utube, fluid)


@pytest.fixture
def model_multi_regular(ground_mesh, stratification, single_utube, fluid):
    return _model_multi(ground_mesh, stratification, single_utube, fluid, "regular")


@pytest.fixture
def model_multi_irregular(ground_mesh, stratification, single_utube, fluid):
    return _model_multi(ground_mesh, stratification, single_utube, fluid, "irregular")


# ============================================================
# Simulation — heat_flux_mode / Tf1 validation (single borehole)
# ============================================================

def test_heat_flux_mode_rejects_tf1(model_single, env_props, env_series):
    mw_tot = np.full((1, N_STEPS), 0.2, dtype=np.float64)
    Q_buildings = np.full(N_STEPS, 1000.0, dtype=np.float64)
    T_supply = np.full(N_STEPS, 45.0, dtype=np.float64)
    heat_flux_mode = HeatFluxMode(Q_buildings=Q_buildings, T_supply=T_supply)
    Tf1 = np.full((1, N_STEPS), 2.0, dtype=np.float64)
    with pytest.raises(ValueError):
        Simulation(
            model=model_single, envprops=env_props, envinput=env_series,
            timesteps=3600.0, n_steps=N_STEPS, mw_tot=mw_tot,
            heat_flux_mode=heat_flux_mode, Tf1=Tf1,
        )


def test_heat_flux_mode_valid_construction(model_single, env_props, env_series):
    mw_tot = np.full((1, N_STEPS), 0.2, dtype=np.float64)
    Q_buildings = np.full(N_STEPS, 1000.0, dtype=np.float64)
    T_supply = np.full(N_STEPS, 45.0, dtype=np.float64)
    heat_flux_mode = HeatFluxMode(Q_buildings=Q_buildings, T_supply=T_supply)
    sim = Simulation(
        model=model_single, envprops=env_props, envinput=env_series,
        timesteps=3600.0, n_steps=N_STEPS, mw_tot=mw_tot,
        heat_flux_mode=heat_flux_mode,
    )
    assert sim.heat_flux is True
    assert sim.Tf1 is None


def test_heat_flux_mode_none_requires_tf1(model_single, env_props, env_series):
    mw_tot = np.full((1, N_STEPS), 0.2, dtype=np.float64)
    with pytest.raises(ValueError):
        Simulation(
            model=model_single, envprops=env_props, envinput=env_series,
            timesteps=3600.0, n_steps=N_STEPS, mw_tot=mw_tot,
            heat_flux_mode=None, Tf1=None,
        )


# ============================================================
# Simulation — mw_tot / Tf1 shape validation
# ============================================================

def test_single_borehole_mw_tot_wrong_n_steps(model_single, env_props, env_series):
    mw_tot = np.full((1, N_STEPS + 1), 0.2, dtype=np.float64)  # wrong length
    Tf1 = np.full((1, N_STEPS), 2.0, dtype=np.float64)
    with pytest.raises(ValueError):
        Simulation(
            model=model_single, envprops=env_props, envinput=env_series,
            timesteps=3600.0, n_steps=N_STEPS, mw_tot=mw_tot, Tf1=Tf1,
        )


def test_single_borehole_tf1_wrong_n_steps(model_single, env_props, env_series):
    """In single-borehole mode only the number of columns (n_steps) is validated."""
    mw_tot = np.full((1, N_STEPS), 0.2, dtype=np.float64)
    Tf1 = np.full((1, N_STEPS + 1), 2.0, dtype=np.float64)  # wrong length
    with pytest.raises(ValueError):
        Simulation(
            model=model_single, envprops=env_props, envinput=env_series,
            timesteps=3600.0, n_steps=N_STEPS, mw_tot=mw_tot, Tf1=Tf1,
        )


def test_multi_borehole_mw_tot_must_match_n_bhes(model_multi_regular, env_props, env_series):
    mw_tot = np.full((1, N_STEPS), 0.2, dtype=np.float64)  # should be (2, N_STEPS)
    Tf1 = np.full((2, N_STEPS), 2.0, dtype=np.float64)
    with pytest.raises(ValueError):
        Simulation(
            model=model_multi_regular, envprops=env_props, envinput=env_series,
            timesteps=3600.0, n_steps=N_STEPS, mw_tot=mw_tot, Tf1=Tf1,
        )


def test_multi_borehole_valid_shapes(model_multi_regular, env_props, env_series):
    mw_tot = np.full((2, N_STEPS), 0.2, dtype=np.float64)
    Tf1 = np.full((2, N_STEPS), 2.0, dtype=np.float64)
    sim = Simulation(
        model=model_multi_regular, envprops=env_props, envinput=env_series,
        timesteps=3600.0, n_steps=N_STEPS, mw_tot=mw_tot, Tf1=Tf1,
    )
    assert sim.mw_tot.shape == (2, N_STEPS)


def test_multi_borehole_groups_mw_tot_must_match_n_groups(
    model_multi_irregular, env_props, env_series
):
    groups = {0: [0, 1]}  # 1 group, not 2 independent boreholes
    mw_tot = np.full((2, N_STEPS), 0.2, dtype=np.float64)  # should be (1, N_STEPS)
    Tf1 = np.full((1, N_STEPS), 2.0, dtype=np.float64)
    with pytest.raises(ValueError):
        Simulation(
            model=model_multi_irregular, envprops=env_props, envinput=env_series,
            timesteps=3600.0, n_steps=N_STEPS, mw_tot=mw_tot, Tf1=Tf1, groups=groups,
        )


def test_multi_borehole_groups_valid_shapes(model_multi_irregular, env_props, env_series):
    groups = {0: [0, 1]}
    mw_tot = np.full((1, N_STEPS), 0.2, dtype=np.float64)
    Tf1 = np.full((1, N_STEPS), 2.0, dtype=np.float64)
    sim = Simulation(
        model=model_multi_irregular, envprops=env_props, envinput=env_series,
        timesteps=3600.0, n_steps=N_STEPS, mw_tot=mw_tot, Tf1=Tf1, groups=groups,
    )
    assert sim.groups == groups


# ============================================================
# Simulation — environmental series validation
# ============================================================

def test_envinput_shorter_than_n_steps_raises(model_single, env_props):
    T_ext = np.full(N_STEPS - 1, 10.0, dtype=np.float64)
    solar_rad = np.full(N_STEPS - 1, 200.0, dtype=np.float64)
    env_series_short = EnvironmentalTimeSeries.from_array(13.0, T_ext, solar_rad)

    mw_tot = np.full((1, N_STEPS), 0.2, dtype=np.float64)
    Tf1 = np.full((1, N_STEPS), 2.0, dtype=np.float64)
    with pytest.raises(ValueError):
        Simulation(
            model=model_single, envprops=env_props, envinput=env_series_short,
            timesteps=3600.0, n_steps=N_STEPS, mw_tot=mw_tot, Tf1=Tf1,
        )


def test_envinput_longer_than_n_steps_warns(model_single, env_props):
    T_ext = np.full(N_STEPS + 1, 10.0, dtype=np.float64)
    solar_rad = np.full(N_STEPS + 1, 200.0, dtype=np.float64)
    env_series_long = EnvironmentalTimeSeries.from_array(13.0, T_ext, solar_rad)

    mw_tot = np.full((1, N_STEPS), 0.2, dtype=np.float64)
    Tf1 = np.full((1, N_STEPS), 2.0, dtype=np.float64)
    with pytest.warns(UserWarning, match="the first n_steps values are used") as record:
        Simulation(
            model=model_single, envprops=env_props, envinput=env_series_long,
            timesteps=3600.0, n_steps=N_STEPS, mw_tot=mw_tot, Tf1=Tf1,
        )
    # stacklevel points the warning at the caller's line, not at solver.py
    assert record[0].filename == __file__


# ============================================================
# Simulation — water_input / soil moisture
# ============================================================

def test_water_input_requires_irrigation_geometry(
    ground_mesh, stratification, single_utube, fluid, env_props
):
    """water_input set but borehole without D_irrigation/perf_fraction must fail."""
    model = _model_single(ground_mesh, stratification, single_utube, fluid)
    T_ext = np.full(N_STEPS, 10.0, dtype=np.float64)
    solar_rad = np.full(N_STEPS, 200.0, dtype=np.float64)
    water_input = np.full(N_STEPS, 1e-7, dtype=np.float64)
    env_series_wet = EnvironmentalTimeSeries.from_array(13.0, T_ext, solar_rad, water_input)

    mw_tot = np.full((1, N_STEPS), 0.2, dtype=np.float64)
    Tf1 = np.full((1, N_STEPS), 2.0, dtype=np.float64)
    with pytest.raises(ValueError):
        Simulation(
            model=model, envprops=env_props, envinput=env_series_wet,
            timesteps=3600.0, n_steps=N_STEPS, mw_tot=mw_tot, Tf1=Tf1,
        )


def test_water_input_builds_soil_moisture_and_histories(
    ground_mesh, stratification, single_utube_irrigation, fluid, env_props
):
    model = _model_single(ground_mesh, stratification, single_utube_irrigation, fluid)
    T_ext = np.full(N_STEPS, 10.0, dtype=np.float64)
    solar_rad = np.full(N_STEPS, 200.0, dtype=np.float64)
    water_input = np.full(N_STEPS, 1e-7, dtype=np.float64)
    env_series_wet = EnvironmentalTimeSeries.from_array(13.0, T_ext, solar_rad, water_input)

    mw_tot = np.full((1, N_STEPS), 0.2, dtype=np.float64)
    Tf1 = np.full((1, N_STEPS), 2.0, dtype=np.float64)
    sim = Simulation(
        model=model, envprops=env_props, envinput=env_series_wet,
        timesteps=3600.0, n_steps=N_STEPS, mw_tot=mw_tot, Tf1=Tf1,
    )
    assert isinstance(sim.bh_p_varprops, SoilMoisture)
    assert sim.k_borehole_history.shape == (N_STEPS,)
    assert sim.cp_borehole_history.shape == (N_STEPS,)
    assert sim.rho_borehole_history.shape == (N_STEPS,)
    np.testing.assert_array_equal(sim.k_borehole_history, np.zeros(N_STEPS))


def test_water_input_shorter_than_n_steps_raises(
    ground_mesh, stratification, single_utube_irrigation, fluid, env_props
):
    model = _model_single(ground_mesh, stratification, single_utube_irrigation, fluid)
    T_ext = np.full(N_STEPS, 10.0, dtype=np.float64)
    solar_rad = np.full(N_STEPS, 200.0, dtype=np.float64)
    water_input_short = np.full(N_STEPS - 1, 1e-7, dtype=np.float64)
    env_series_wet = EnvironmentalTimeSeries.from_array(
        13.0, T_ext, solar_rad, water_input_short
    )

    mw_tot = np.full((1, N_STEPS), 0.2, dtype=np.float64)
    Tf1 = np.full((1, N_STEPS), 2.0, dtype=np.float64)
    with pytest.raises(ValueError):
        Simulation(
            model=model, envprops=env_props, envinput=env_series_wet,
            timesteps=3600.0, n_steps=N_STEPS, mw_tot=mw_tot, Tf1=Tf1,
        )


# ============================================================
# Simulation — adiabatic flag
# ============================================================

def test_adiabatic_false_for_single_borehole(model_single, env_props, env_series):
    mw_tot = np.full((1, N_STEPS), 0.2, dtype=np.float64)
    Tf1 = np.full((1, N_STEPS), 2.0, dtype=np.float64)
    sim = Simulation(
        model=model_single, envprops=env_props, envinput=env_series,
        timesteps=3600.0, n_steps=N_STEPS, mw_tot=mw_tot, Tf1=Tf1,
    )
    assert sim.adiabatic is False


def test_adiabatic_true_for_regular_layout(model_multi_regular, env_props, env_series):
    mw_tot = np.full((2, N_STEPS), 0.2, dtype=np.float64)
    Tf1 = np.full((2, N_STEPS), 2.0, dtype=np.float64)
    sim = Simulation(
        model=model_multi_regular, envprops=env_props, envinput=env_series,
        timesteps=3600.0, n_steps=N_STEPS, mw_tot=mw_tot, Tf1=Tf1,
    )
    assert sim.adiabatic is True


def test_adiabatic_false_for_irregular_layout(model_multi_irregular, env_props, env_series):
    mw_tot = np.full((2, N_STEPS), 0.2, dtype=np.float64)
    Tf1 = np.full((2, N_STEPS), 2.0, dtype=np.float64)
    sim = Simulation(
        model=model_multi_irregular, envprops=env_props, envinput=env_series,
        timesteps=3600.0, n_steps=N_STEPS, mw_tot=mw_tot, Tf1=Tf1,
    )
    assert sim.adiabatic is False


# ============================================================
# Simulation — fls_mode and FLS instantiation
# ============================================================

def test_invalid_fls_mode_raises(model_single, env_props, env_series):
    mw_tot = np.full((1, N_STEPS), 0.2, dtype=np.float64)
    Tf1 = np.full((1, N_STEPS), 2.0, dtype=np.float64)
    with pytest.raises(ValueError):
        Simulation(
            model=model_single, envprops=env_props, envinput=env_series,
            timesteps=3600.0, n_steps=N_STEPS, mw_tot=mw_tot, Tf1=Tf1,
            fls_mode="invalid_mode",
        )


def test_fls_not_built_for_single_borehole(model_single, env_props, env_series):
    mw_tot = np.full((1, N_STEPS), 0.2, dtype=np.float64)
    Tf1 = np.full((1, N_STEPS), 2.0, dtype=np.float64)
    sim = Simulation(
        model=model_single, envprops=env_props, envinput=env_series,
        timesteps=3600.0, n_steps=N_STEPS, mw_tot=mw_tot, Tf1=Tf1,
    )
    assert sim.fls is None


def test_fls_not_built_for_regular_layout(model_multi_regular, env_props, env_series):
    mw_tot = np.full((2, N_STEPS), 0.2, dtype=np.float64)
    Tf1 = np.full((2, N_STEPS), 2.0, dtype=np.float64)
    sim = Simulation(
        model=model_multi_regular, envprops=env_props, envinput=env_series,
        timesteps=3600.0, n_steps=N_STEPS, mw_tot=mw_tot, Tf1=Tf1,
    )
    assert sim.fls is None


def test_fls_built_for_irregular_multi_borehole(model_multi_irregular, env_props, env_series):
    mw_tot = np.full((2, N_STEPS), 0.2, dtype=np.float64)
    Tf1 = np.full((2, N_STEPS), 2.0, dtype=np.float64)
    sim = Simulation(
        model=model_multi_irregular, envprops=env_props, envinput=env_series,
        timesteps=3600.0, n_steps=N_STEPS, mw_tot=mw_tot, Tf1=Tf1,
        fls_aggregation=False,
    )
    assert sim.fls is not None
    assert sim.fls.response_matrix.shape == (N_STEPS + 1, 2, 2)


def test_fls_cache_dir_reaches_fls(model_multi_irregular, env_props, env_series, tmp_path):
    mw_tot = np.full((2, N_STEPS), 0.2, dtype=np.float64)
    Tf1 = np.full((2, N_STEPS), 2.0, dtype=np.float64)
    sim = Simulation(
        model=model_multi_irregular, envprops=env_props, envinput=env_series,
        timesteps=3600.0, n_steps=N_STEPS, mw_tot=mw_tot, Tf1=Tf1,
        fls_cache_dir=tmp_path / "fls_cache", fls_aggregation=False,
    )
    (npy,) = (tmp_path / "fls_cache").glob("*.npy")
    assert np.load(npy).shape == (N_STEPS, 2, 2)
    assert isinstance(sim.fls._response_increments, np.memmap)


def test_fls_cache_dir_ignored_with_aggregation(model_multi_irregular, env_props, env_series, tmp_path):
    mw_tot = np.full((2, N_STEPS), 0.2, dtype=np.float64)
    Tf1 = np.full((2, N_STEPS), 2.0, dtype=np.float64)
    with pytest.warns(UserWarning, match="fls_cache_dir is ignored"):
        Simulation(
            model=model_multi_irregular, envprops=env_props, envinput=env_series,
            timesteps=3600.0, n_steps=N_STEPS, mw_tot=mw_tot, Tf1=Tf1,
            fls_cache_dir=tmp_path / "fls_cache",
        )
    assert not list(tmp_path.rglob("*.npy"))


@pytest.mark.parametrize("fls_image", [True, False])
def test_fls_image_reaches_fls(model_multi_irregular, env_props, env_series, fls_image):
    mw_tot = np.full((2, N_STEPS), 0.2, dtype=np.float64)
    Tf1 = np.full((2, N_STEPS), 2.0, dtype=np.float64)
    sim = Simulation(
        model=model_multi_irregular, envprops=env_props, envinput=env_series,
        timesteps=3600.0, n_steps=N_STEPS, mw_tot=mw_tot, Tf1=Tf1,
        fls_image=fls_image,
    )
    assert sim.fls.fls_image is fls_image


def test_fls_image_on_by_default(model_multi_irregular, env_props, env_series):
    mw_tot = np.full((2, N_STEPS), 0.2, dtype=np.float64)
    Tf1 = np.full((2, N_STEPS), 2.0, dtype=np.float64)
    sim = Simulation(
        model=model_multi_irregular, envprops=env_props, envinput=env_series,
        timesteps=3600.0, n_steps=N_STEPS, mw_tot=mw_tot, Tf1=Tf1,
    )
    assert sim.fls_image is True
    assert sim.fls.fls_image is True


def test_fls_aggregation_on_by_default(model_multi_irregular, env_props, env_series):
    mw_tot = np.full((2, N_STEPS), 0.2, dtype=np.float64)
    Tf1 = np.full((2, N_STEPS), 2.0, dtype=np.float64)
    sim = Simulation(
        model=model_multi_irregular, envprops=env_props, envinput=env_series,
        timesteps=3600.0, n_steps=N_STEPS, mw_tot=mw_tot, Tf1=Tf1,
    )
    assert sim.fls_aggregation is True
    assert sim.fls.aggregation is True


# ============================================================
# Simulation — Kusuda-Achenbach profiles and boundary condition
# ============================================================

def test_kusuda_profile_shapes(model_single, env_props, env_series, ground_mesh):
    mw_tot = np.full((1, N_STEPS), 0.2, dtype=np.float64)
    Tf1 = np.full((1, N_STEPS), 2.0, dtype=np.float64)
    sim = Simulation(
        model=model_single, envprops=env_props, envinput=env_series,
        timesteps=3600.0, n_steps=N_STEPS, mw_tot=mw_tot, Tf1=Tf1,
    )
    assert sim.T_sup_kusuda.shape == (N_STEPS, ground_mesh.m_mesh_sup + 1)
    assert sim.T_inf_kusuda.shape == (N_STEPS, ground_mesh.m_mesh_inf)
    n_equations = model_single.borehole.n_equations
    expected_middle_cols = ground_mesh.m_mesh * (ground_mesh.n_mesh + n_equations)
    assert sim.T_middle_kusuda.shape == (N_STEPS, expected_middle_cols)


def test_boundary_condition_shape(model_single, env_props, env_series, ground_mesh):
    mw_tot = np.full((1, N_STEPS), 0.2, dtype=np.float64)
    Tf1 = np.full((1, N_STEPS), 2.0, dtype=np.float64)
    sim = Simulation(
        model=model_single, envprops=env_props, envinput=env_series,
        timesteps=3600.0, n_steps=N_STEPS, mw_tot=mw_tot, Tf1=Tf1,
    )
    assert sim.T_bc.shape == (N_STEPS, 1, ground_mesh.m_mesh)


# ============================================================
# Simulation — heat_flux_mode mw_tot/Q_buildings/T_supply shape validation
#
# Mirrors the "mw_tot / Tf1 shape validation" section above, but for the
# heat_flux_mode branch of __post_init__ (a separate set of shape checks
# that never shared coverage with the Tf1-based ones).
# ============================================================

def test_heat_flux_mode_single_borehole_wrong_n_steps(model_single, env_props, env_series):
    # Same (wrong) length on both, so HeatFluxMode's own length-match check
    # passes and Simulation's n_steps cross-check is what raises.
    Q_buildings = np.full(N_STEPS + 1, 1000.0, dtype=np.float64)  # wrong length
    T_supply = np.full(N_STEPS + 1, 45.0, dtype=np.float64)
    heat_flux_mode = HeatFluxMode(Q_buildings=Q_buildings, T_supply=T_supply)
    mw_tot = np.full((1, N_STEPS), 0.2, dtype=np.float64)
    with pytest.raises(ValueError):
        Simulation(
            model=model_single, envprops=env_props, envinput=env_series,
            timesteps=3600.0, n_steps=N_STEPS, mw_tot=mw_tot, Tf1=None,
            heat_flux_mode=heat_flux_mode,
        )


def test_heat_flux_mode_multi_borehole_groups_shape_mismatch(
    model_multi_irregular, env_props, env_series
):
    groups = {0: [0, 1]}  # 1 group, so mw_tot must have 1 row, not 2
    Q_buildings = np.full(N_STEPS, 1000.0, dtype=np.float64)
    T_supply = np.full(N_STEPS, 45.0, dtype=np.float64)
    heat_flux_mode = HeatFluxMode(Q_buildings=Q_buildings, T_supply=T_supply)
    mw_tot = np.full((2, N_STEPS), 0.2, dtype=np.float64)
    with pytest.raises(ValueError):
        Simulation(
            model=model_multi_irregular, envprops=env_props, envinput=env_series,
            timesteps=3600.0, n_steps=N_STEPS, mw_tot=mw_tot, Tf1=None, groups=groups,
            heat_flux_mode=heat_flux_mode,
        )


def test_heat_flux_mode_multi_borehole_shape_mismatch(model_multi_regular, env_props, env_series):
    Q_buildings = np.full(N_STEPS, 1000.0, dtype=np.float64)
    T_supply = np.full(N_STEPS, 45.0, dtype=np.float64)
    heat_flux_mode = HeatFluxMode(Q_buildings=Q_buildings, T_supply=T_supply)
    mw_tot = np.full((1, N_STEPS), 0.2, dtype=np.float64)  # should be (2, N_STEPS)
    with pytest.raises(ValueError):
        Simulation(
            model=model_multi_regular, envprops=env_props, envinput=env_series,
            timesteps=3600.0, n_steps=N_STEPS, mw_tot=mw_tot, Tf1=None,
            heat_flux_mode=heat_flux_mode,
        )


# ============================================================
# Simulation.run() — parallel/series dispatch validation
#
# These raise before any time-stepping happens (the checks sit at the top
# of run(), ahead of the dispatch to _run_parallel/_run_series), so they
# stay cheap despite exercising run() rather than just __post_init__.
# ============================================================

def test_run_series_without_groups_raises(model_multi_irregular, env_props, env_series):
    mw_tot = np.full((2, N_STEPS), 0.2, dtype=np.float64)
    Tf1 = np.full((2, N_STEPS), 2.0, dtype=np.float64)
    sim = Simulation(
        model=model_multi_irregular, envprops=env_props, envinput=env_series,
        timesteps=3600.0, n_steps=N_STEPS, mw_tot=mw_tot, Tf1=Tf1,
    )
    with pytest.raises(ValueError):
        sim.run(series=True)


def test_run_series_disconnected_group_raises(
    ground_mesh, stratification, single_utube, fluid, env_props, env_series
):
    """Borehole 1 sits geometrically between 0 and 2, so their Voronoi cells
    never touch; grouping them in series must be rejected."""
    fi = FieldInput(
        n_bhes=3, xmin=-5.0, ymin=-5.0, xmax=15.0, ymax=5.0, rb=0.075, layout="irregular"
    )
    fi.from_array(np.array([0.0, 5.0, 10.0]), np.array([0.0, 0.0, 0.0]))
    model = PhysicalModel(
        ground_geom=GroundGeometry(rn=None, D0=0.15, L=20.0, L_sup=1.0, L_inf=5.0),
        ground_mesh=ground_mesh, borehole=single_utube, fluid=fluid, Tg=13.0,
        stratification=stratification, fieldinput=fi,
    )
    groups = {0: [0, 2]}
    mw_tot = np.full((1, N_STEPS), 0.2, dtype=np.float64)
    Tf1 = np.full((1, N_STEPS), 2.0, dtype=np.float64)
    sim = Simulation(
        model=model, envprops=env_props, envinput=env_series,
        timesteps=3600.0, n_steps=N_STEPS, mw_tot=mw_tot, Tf1=Tf1, groups=groups,
    )
    with pytest.raises(ValueError):
        sim.run(series=True)


def test_run_multi_borehole_no_flags_raises(model_multi_irregular, env_props, env_series):
    mw_tot = np.full((2, N_STEPS), 0.2, dtype=np.float64)
    Tf1 = np.full((2, N_STEPS), 2.0, dtype=np.float64)
    sim = Simulation(
        model=model_multi_irregular, envprops=env_props, envinput=env_series,
        timesteps=3600.0, n_steps=N_STEPS, mw_tot=mw_tot, Tf1=Tf1,
    )
    with pytest.raises(ValueError):
        sim.run()


def test_run_single_borehole_both_flags_raises(model_single, env_props, env_series):
    mw_tot = np.full((1, N_STEPS), 0.2, dtype=np.float64)
    Tf1 = np.full((1, N_STEPS), 2.0, dtype=np.float64)
    sim = Simulation(
        model=model_single, envprops=env_props, envinput=env_series,
        timesteps=3600.0, n_steps=N_STEPS, mw_tot=mw_tot, Tf1=Tf1,
    )
    with pytest.raises(ValueError):
        sim.run(parallel=True, series=True)


# ============================================================
# Simulation._solve_borehole — direct unit test
#
# Exercises the shared per-borehole Picard step (matrix from the cache,
# RHS assembly via the bundled old-state tuple, solve, and the
# finite/residual invariants) in isolation on synthetic construction-time
# state, independent of running a full multi-step simulation via
# ``sim.run()``.
# ============================================================

def _construction_time_state(sim) -> State:
    """Build the same T0 State that _run_parallel/_run_series seed with,
    without going through a full sim.run()."""
    ground = sim.model.ground[0]
    borehole = sim.model.borehole
    n = len(sim.model.ground)
    ns = ground.m_mesh_sup + 1
    nm = ground.m_mesh * ground.n_mesh
    nb = borehole.m_mesh * borehole.n_equations
    ninf = ground.m_mesh_inf

    Tstartsup = sim.T_sup_kusuda[0, :].ravel()
    Tstartmiddle = sim.T_middle_kusuda[0, :].ravel()
    Tstartinf = sim.T_inf_kusuda[0, :].ravel()
    T0 = np.concatenate((Tstartsup, Tstartmiddle, Tstartinf))

    T0_matrix = np.zeros((n, ns + nm + nb + ninf), dtype=np.float64)
    T0_matrix[:] = T0
    return State(T0_matrix)


def _single_borehole_sim(model_single, env_props, env_series, mw_val=0.2):
    mw_tot = np.full((1, N_STEPS), mw_val, dtype=np.float64)
    Tf1 = np.full((1, N_STEPS), 2.0, dtype=np.float64)
    sim = Simulation(
        model=model_single, envprops=env_props, envinput=env_series,
        timesteps=3600.0, n_steps=N_STEPS, mw_tot=mw_tot, Tf1=Tf1,
    )
    sim._factorizations = FactorizationCache(sim.model, sim.env, sim.timesteps)
    return sim


def test_solve_borehole_returns_finite_state_satisfying_residual(
    model_single, env_props, env_series
):
    sim = _single_borehole_sim(model_single, env_props, env_series)
    builds = []

    def counting_builder(*args):
        builds.append(args)
        return build_global_matrix(*args)

    sim._factorizations = FactorizationCache(
        sim.model, sim.env, sim.timesteps, builder=counting_builder
    )
    state = _construction_time_state(sim)
    old_state = sim.model._get_temperatures(state, 0, use_old=True)

    T_new = sim._solve_borehole(
        0,
        sim.model.ground[0],
        sim.mw_tot[0, 0],
        sim.Tf1[0, 0],
        sim.T_bc[0, 0],
        old_state,
        sim.envinput.T_ext[0],
        sim.env.T_sky[0],
        sim.env.envinput.SolarRad[0],
        sim.adiabatic,
    )

    assert np.all(np.isfinite(T_new))

    T_borehole_old, T_ground_old, T_ground_sup_old, T_ground_inf_old, Ts_old = old_state
    b_expected = build_global_rhs(
        sim.model, sim.model.ground[0], sim.env, sim.timesteps,
        T_ground_old, T_borehole_old, T_ground_sup_old, T_ground_inf_old, Ts_old,
        sim.envinput.T_ext[0], sim.env.T_sky[0], sim.T_bc[0, 0],
        sim.env.envinput.SolarRad[0], sim.mw_tot[0, 0], sim.Tf1[0, 0], sim.adiabatic,
    )
    assert len(builds) == 1
    # The solve must have filled the entry for this key: reading it back
    # is a hit, not a second build.
    A, _ = sim._factorizations.get(0, sim.mw_tot[0, 0], sim.adiabatic)
    assert len(builds) == 1
    residual = A @ T_new - b_expected
    assert np.max(np.abs(residual)) < 1e-6

