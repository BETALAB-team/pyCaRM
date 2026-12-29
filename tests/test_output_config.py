# -*- coding: utf-8 -*-
"""
Tests for OutputConfig: what a Simulation saves.

Covers its validation and resolution in Simulation.__post_init__, which
needs n_steps, the number of boreholes and heat_flux_mode. The resolved
settings are read back from ``sim.output``.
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
    OutputConfig,
)

N_STEPS = 20


@pytest.fixture
def model():
    """Two boreholes; ``_simulation`` uses the adiabatic condition (no FLS,
    cheap to construct)."""
    fluid = Fluid(
        k_w=0.568709114496803,
        rho_w=1000.1435933169,
        cp_w=4207.40834247225,
        ni_w=1.49626063208248e-6,
    )
    borehole = SingleUtube(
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
    fi = FieldInput(n_bhes=2, xmin=-5.0, ymin=-5.0, xmax=15.0, ymax=5.0, rb=0.075)
    fi.from_array(np.array([0.0, 5.0]), np.array([0.0, 0.0]))
    return PhysicalModel(
        ground_geom=GroundGeometry(rn=None, D0=0.15, L=20.0, L_sup=1.0, L_inf=5.0),
        ground_mesh=GroundMesh(n_mesh=4, m_mesh=6, m_mesh_sup=2, m_mesh_inf=2),
        borehole=borehole,
        fluid=fluid,
        Tg=13.0,
        stratification=[(1.8, 947.37, 1900.0, 26.0)],
        fieldinput=fi,
    )


def _simulation(model, output=None, heat_flux=False):
    envprops = EnvironmentalProperties(
        R_ext=0.04, absorptance=0.6, eps=0.9, At=10.0,
        tau=3600.0, tau_y=31_536_000.0, tau_shift=1_296_000.0,
    )
    envinput = EnvironmentalTimeSeries.from_array(
        13.0, np.full(N_STEPS, 10.0), np.full(N_STEPS, 200.0)
    )
    mw_tot = np.full((2, N_STEPS), 0.2, dtype=np.float64)
    if heat_flux:
        mode = HeatFluxMode(
            Q_buildings=np.full(N_STEPS, 1000.0), T_supply=np.full(N_STEPS, 45.0)
        )
        kwargs = dict(heat_flux_mode=mode)
    else:
        kwargs = dict(Tf1=np.full((2, N_STEPS), 2.0, dtype=np.float64))
    return Simulation(
        model=model, envprops=envprops, envinput=envinput,
        timesteps=3600.0, n_steps=N_STEPS, mw_tot=mw_tot, output=output,
        boundary_condition="adiabatic", **kwargs,
    )


def test_defaults_without_heat_flux_mode(model):
    out = _simulation(model).output

    assert out.variables == ["T_in", "T_out", "q"]
    assert out.boreholes == [0, 1]
    assert out.every == 1
    assert out.field_steps == []
    assert out.path is None


def test_defaults_with_heat_flux_mode_add_cop_and_eer(model):
    out = _simulation(model, heat_flux=True).output

    assert out.variables == ["T_in", "T_out", "q", "COP", "EER"]


def test_all_variables_without_heat_flux_mode_skips_cop_and_eer(model):
    out = _simulation(model, OutputConfig(variables="all")).output

    assert out.variables == ["T_in", "T_out", "T_bw", "q"]


def test_all_variables_with_heat_flux_mode(model):
    out = _simulation(model, OutputConfig(variables="all"), heat_flux=True).output

    assert out.variables == ["T_in", "T_out", "T_bw", "q", "COP", "EER"]


def test_unknown_variable_raises(model):
    with pytest.raises(ValueError, match="T_history"):
        _simulation(model, OutputConfig(variables=["T_in", "T_history"]))


@pytest.mark.parametrize("name", ["COP", "EER"])
def test_cop_and_eer_without_heat_flux_mode_raise(model, name):
    with pytest.raises(ValueError, match=name):
        _simulation(model, OutputConfig(variables=["T_out", name]))


def test_cop_and_eer_accepted_with_heat_flux_mode(model):
    out = _simulation(model, OutputConfig(variables=["EER"]), heat_flux=True).output

    assert out.variables == ["EER"]


def test_boreholes_are_sorted_and_deduplicated(model):
    out = _simulation(model, OutputConfig(boreholes=[1, 0, 1])).output

    assert out.boreholes == [0, 1]


@pytest.mark.parametrize("boreholes", [[2], [-1]])
def test_borehole_out_of_range_raises(model, boreholes):
    with pytest.raises(ValueError, match="borehole"):
        _simulation(model, OutputConfig(boreholes=boreholes))


@pytest.mark.parametrize("every", [0, -3])
def test_every_below_one_raises(model, every):
    with pytest.raises(ValueError, match="every"):
        _simulation(model, OutputConfig(every=every))


def test_field_steps_range_accepted(model):
    out = _simulation(model, OutputConfig(field_steps=range(0, N_STEPS + 1, 10))).output

    assert out.field_steps == [0, 10, 20]


def test_field_steps_all(model):
    out = _simulation(model, OutputConfig(field_steps="all")).output

    assert out.field_steps == list(range(N_STEPS + 1))


def test_field_steps_are_sorted_and_deduplicated(model):
    out = _simulation(model, OutputConfig(field_steps=[15, 0, 15, 3])).output

    assert out.field_steps == [0, 3, 15]


@pytest.mark.parametrize("step", [-1, N_STEPS + 1])
def test_field_step_out_of_range_raises(model, step):
    with pytest.raises(ValueError, match="field step"):
        _simulation(model, OutputConfig(field_steps=[0, step]))


def test_numpy_arrays_accepted(model):
    out = _simulation(
        model, OutputConfig(boreholes=np.array([1]), field_steps=np.arange(0, 6, 5))
    ).output

    assert out.boreholes == [1]
    assert out.field_steps == [0, 5]


@pytest.mark.parametrize(
    "output",
    [
        OutputConfig(variables="T_in"),
        OutputConfig(boreholes="none"),
        OutputConfig(field_steps="last"),
    ],
)
def test_string_other_than_all_raises(model, output):
    with pytest.raises(ValueError, match="all"):
        _simulation(model, output)
