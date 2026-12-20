# -*- coding: utf-8 -*-
"""
Results test: FLS penalty by load aggregation (exact cell means over the
Claesson and Javed, 2012, cell layout).

Compares the aggregated penalty of ``FiniteLineSolution`` with full
superposition (``aggregation=False``) on a small irregular field (3 short
boreholes) over two years of daily steps, with a random load history that
changes sign and with a constant load.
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
)
from carm.thermal_interference import FiniteLineSolution

H = 20.0
D0 = 0.15
DT = 86400.0
N_STEPS = 730
TIME_HIST = np.arange(DT, DT * (N_STEPS + 1), DT, dtype=np.float64)


@pytest.fixture(scope="module")
def three_borehole_model():
    ground_geom = GroundGeometry(D0=D0, L=H, L_sup=1.0, L_inf=5.0, rn=None)
    ground_mesh = GroundMesh(n_mesh=4, m_mesh=6, m_mesh_sup=2, m_mesh_inf=2)
    fluid = Fluid(k_w=0.568, rho_w=1000.0, cp_w=4207.0, ni_w=1.496e-6)

    borehole = SingleUtube(
        geom=BoreholeGeometry(Lbore=H, D0=D0),
        mesh=BoreholeMesh(m_mesh=6),
        thermalprops=BoreholeThermalProperties(cp_0=1460.0, rho_0=1655.0, k0=1.8),
        fluid=fluid,
        pipe_thick=0.003,
        pipe_spacing=0.05,
        Dpi=0.032,
        n_pipes=2,
        Rp0=0.1,
        RppB=0.1,
    )

    fi = FieldInput(n_bhes=3, xmin=-3.0, ymin=-3.0, xmax=9.0, ymax=7.0, rb=D0 / 2)
    fi.from_array(np.array([0.0, 4.0, 1.5]), np.array([0.0, 0.5, 4.0]))

    return PhysicalModel(
        ground_geom=ground_geom,
        ground_mesh=ground_mesh,
        borehole=borehole,
        fluid=fluid,
        Tg=13.0,
        stratification=[(1.8, 947.37, 1900.0, H + 6.0)],
        fieldinput=fi,
    )


@pytest.fixture(scope="module")
def q_nbhes():
    """Seasonal load per borehole plus daily noise, changing sign over the year."""
    rng = np.random.default_rng(8)
    days = np.arange(N_STEPS)
    seasonal = 30.0 * np.cos(2.0 * np.pi * days / 365.0)[:, None] * np.array([1.0, 0.7, 1.2])
    return seasonal + rng.normal(0.0, 10.0, (N_STEPS, 3))


def _fls(model, mode, *, aggregation, image=True):
    return FiniteLineSolution(
        physicalmodel=model, n_steps=N_STEPS, time_hist=TIME_HIST,
        fls_mode=mode, fls_image=image, aggregation=aggregation,
    )


@pytest.fixture(
    scope="module",
    params=[("sqrt", True), ("continuous", True), ("sqrt", False)],
    ids=["sqrt", "continuous", "sqrt-no-image"],
)
def fls_pair(request, three_borehole_model):
    """(aggregated, full superposition) for one fls_mode and fls_image."""
    mode, image = request.param
    return (
        _fls(three_borehole_model, mode, aggregation=True, image=image),
        _fls(three_borehole_model, mode, aggregation=False, image=image),
    )


def test_first_eight_steps_equal_full_superposition(fls_pair, q_nbhes):
    """Level-1 cells are one step wide: the 8 most recent loads are never averaged."""
    agg, full = fls_pair
    for step in range(1, 9):
        np.testing.assert_allclose(
            agg._compute_delta_t(q_nbhes, step), full._compute_delta_t(q_nbhes, step),
            rtol=1e-12, atol=1e-14,
        )


def test_aggregation_close_to_full_superposition(fls_pair, q_nbhes):
    """Every step within 1 % of the peak full-superposition penalty."""
    agg, full = fls_pair
    dT_agg = np.array([agg._compute_delta_t(q_nbhes, s)[:, 0] for s in range(N_STEPS + 1)])
    dT_full = np.array([full._compute_delta_t(q_nbhes, s)[:, 0] for s in range(N_STEPS + 1)])
    peak = np.abs(dT_full).max()
    assert np.abs(dT_agg - dT_full).max() < 0.01 * peak


def test_constant_load_equals_full_superposition_on_cell_edges(fls_pair):
    """With a constant load, a history ending on a cell edge leaves every cell
    either full or empty, so the cell means are exact and the penalty equals
    full superposition up to the integration round-off."""
    agg, full = fls_pair
    q_const = np.tile([10.0, -5.0, 7.0], (N_STEPS, 1))
    n = FiniteLineSolution.N_CELLS
    edges = [n * (2**v - 1) for v in range(1, 7)]  # 8, 24, 56, 120, 248, 504
    for step in edges:
        np.testing.assert_allclose(
            agg._compute_delta_t(q_const, step), full._compute_delta_t(q_const, step),
            rtol=1e-8,
        )


def test_same_step_twice_gives_same_penalty(three_borehole_model, q_nbhes):
    """The Picard loop calls the penalty repeatedly at one step: each past
    load is folded in once, so the calls agree, and agree with a fresh FLS."""
    fls = _fls(three_borehole_model, "sqrt", aggregation=True)
    first = fls._compute_delta_t(q_nbhes, 400)
    np.testing.assert_array_equal(fls._compute_delta_t(q_nbhes, 400), first)
    np.testing.assert_allclose(
        first, _fls(three_borehole_model, "sqrt", aggregation=True)._compute_delta_t(q_nbhes, 400),
        rtol=1e-14,
    )


def test_earlier_step_rebuilds_the_history(three_borehole_model, q_nbhes):
    fls = _fls(three_borehole_model, "sqrt", aggregation=True)
    fls._compute_delta_t(q_nbhes, 500)
    np.testing.assert_allclose(
        fls._compute_delta_t(q_nbhes, 100),
        _fls(three_borehole_model, "sqrt", aggregation=True)._compute_delta_t(q_nbhes, 100),
        rtol=1e-14,
    )


def test_cache_dir_with_aggregation_warns_and_writes_nothing(three_borehole_model, tmp_path):
    with pytest.warns(UserWarning, match="fls_aggregation=False"):
        FiniteLineSolution(
            physicalmodel=three_borehole_model, n_steps=N_STEPS, time_hist=TIME_HIST,
            cache_dir=tmp_path,
        )
    assert list(tmp_path.iterdir()) == []


def test_response_matrix_needs_full_superposition(three_borehole_model):
    fls = _fls(three_borehole_model, "sqrt", aggregation=True)
    with pytest.raises(RuntimeError, match="fls_aggregation=False"):
        fls.response_matrix


def test_aggregation_needs_uniform_time_grid(three_borehole_model):
    uneven = np.cumsum(np.linspace(DT, 2.0 * DT, 20))
    with pytest.raises(ValueError, match="uniform"):
        FiniteLineSolution(physicalmodel=three_borehole_model, n_steps=20, time_hist=uneven)
