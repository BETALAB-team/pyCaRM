# -*- coding: utf-8 -*-
"""
Finite Line Source (FLS) module.

Computes the far-field thermal response of the borehole field using the
Finite Line Source analytical model. Handles both single and multi-borehole
configurations, superposing the heat load history either by load aggregation
(exact means of the past loads over the cells of Claesson and Javed, 2012) or by
full superposition of precomputed response increments.

The FLS uses the real part (the borehole as a line source in an infinite
medium) and, by default, the image part (a mirrored sink above the ground
surface). The image keeps the FLS perturbation at zero on the surface, which
then stays at the undisturbed (Kusuda) temperature.
"""
from carm import PhysicalModel

from numpy.typing import NDArray
from pathlib import Path
from typing import Callable

import contextlib
import hashlib
import json
import os
import traceback
import warnings
import numpy as np
from scipy.special import erf
from scipy.integrate import quad_vec


class FiniteLineSolution:
    """
    Finite Line Source thermal response for a borehole field.

    Computes the FLS response once, at construction, and at each time step
    superposes it over the heat load history to get the penalty, the
    borehole wall temperature change due to the field. With ``aggregation`` (default) past loads are
    averaged over aggregation cells and the response is needed only at the
    cell edges; without it every past load is paired with its own response
    increment (full superposition). The method is described in
    :doc:`fls_methods`.

    Parameters
    ----------
    physicalmodel : PhysicalModel
        Full physical model of the BHE system.
    n_steps : int
        Total number of simulation time steps.
    time_hist : NDArray
        Cumulative simulation times [s], shape (n_steps,). Must be uniform
        (dt, 2 dt, ...).
    fls_mode : str
        ``'sqrt'`` or ``'continuous'``, see :doc:`fls_methods`.
    fls_image : bool
        ``True`` (default) adds the image part, so the FLS perturbation is
        zero at the ground surface. ``False`` uses the real part only.
    aggregation : bool
        ``True`` (default) computes the penalty by load aggregation, with
        ``N_CELLS`` cells per level. ``False`` uses full superposition. Both
        need a uniform time grid.
    cache_dir : str, Path or None
        Folder where the full-superposition increments are saved and reused.
        ``None`` (default) keeps them in memory and saves nothing. Ignored,
        with a warning, when ``aggregation`` is on.

    Attributes
    ----------
    physicalmodel : PhysicalModel
        Full physical model of the BHE system.
    n_steps : int
        Total number of simulation time steps.
    time_hist : NDArray
        Cumulative simulation times [s], shape (n_steps,).
    response_matrix : NDArray
        Cumulative FLS response, shape (n_steps + 1, n_bhes, n_bhes), rebuilt
        from the increments on each access. Not used by the solver, and only
        available with ``aggregation=False``.
    """
    CACHE_FORMAT_VERSION = 3
    N_THETA = 8  # receiver wall points of the continuous mode
    N_CELLS = 32  # aggregation cells per level

    def __init__(
        self,
        *,
        physicalmodel: PhysicalModel,
        n_steps: int,
        time_hist: NDArray,
        fls_mode: str = "sqrt",
        fls_image: bool = True,
        aggregation: bool = True,
        cache_dir: str | Path | None = None,
    ) -> None:

        self.physicalmodel = physicalmodel
        self.n_steps = n_steps
        self.time_hist = time_hist
        self.fls_mode = fls_mode
        self.fls_image = fls_image
        self.aggregation = aggregation

        n_bhes = self.physicalmodel.fieldinput.n_bhes
        if aggregation:
            if cache_dir is not None:
                warnings.warn(
                    "fls_cache_dir is ignored with load aggregation: the FLS cache only "
                    "stores the increments of full superposition (fls_aggregation=False).",
                    UserWarning,
                    stacklevel=2,
                )
            self._build_cells()
        elif cache_dir is None:
            self._response_increments: NDArray = np.empty(
                (n_steps, n_bhes, n_bhes), dtype=np.float64
            )
            self._fill_increments(self._response_increments)
        else:
            self._response_increments: NDArray = self._cached_increments(Path(cache_dir))

    @property
    def response_matrix(self) -> NDArray:
        if self.aggregation:
            raise RuntimeError(
                "response_matrix is rebuilt from the full-superposition increments, which "
                "load aggregation does not compute: use fls_aggregation=False on Simulation "
                "(aggregation=False on FiniteLineSolution)."
            )
        dR = self._response_increments
        response_matrix = np.zeros((dR.shape[0] + 1, *dR.shape[1:]), dtype=np.float64)
        np.cumsum(dR, axis=0, out=response_matrix[1:])
        return response_matrix

    def _compute_delta_t(self, q_nbhes: NDArray, step: int) -> NDArray:
        # ground conductivity
        k_mean = self.physicalmodel.ground[0].k_mean

        # ground perforation
        L = self.physicalmodel.ground_geom.L

        # ground mesh
        m_mesh = self.physicalmodel.ground_mesh.m_mesh

        # n_bhes
        n_bhes = self.physicalmodel.fieldinput.n_bhes

        dT = np.zeros((n_bhes, m_mesh), dtype=np.float64)
        if step == 0:
            return dT

        const = 1.0 / (2.0 * np.pi * k_mean * L)

        assert q_nbhes[0:step].shape == (step, n_bhes), "q_nbhes shape must be 2D"

        if self.aggregation:
            # the penalty depends only on past loads: repeated Picard calls reuse it
            if step != self._n_added:
                self._add_loads(q_nbhes, step)
                # cell (a, b] in steps of age holds the loads q[step - b : step - a]
                S = self._load_sum
                newest = np.maximum(step - self._cell_edges[:-1], 0)
                oldest = np.maximum(step - self._cell_edges[1:], 0)
                cell_mean = (S[newest] - S[oldest]) / self._cell_width[:, None]
                self._penalty = (
                    cell_mean.reshape(-1) @ self._cell_response.reshape(-1, n_bhes)
                ) * const
            dT[:] = self._penalty[:, None]
            return dT

        # q[t] pairs with dR[step - 1 - t]: reverse q and flatten (t, i) on both sides
        dT_j = (
            q_nbhes[step - 1 :: -1].reshape(-1)
            @ self._response_increments[:step].reshape(-1, n_bhes)
        )[:, None] * const
        dT[:] = dT_j

        return dT

    def _build_cells(self) -> None:
        """Aggregation cells covering the whole run, newest first: ``N_CELLS``
        per level, level ``v`` cells ``2**(v-1)`` steps wide, the last level
        cut once the run is covered. The response of each cell is computed
        between its edges."""
        dt = self._uniform_dt()
        n_bhes = self.physicalmodel.fieldinput.n_bhes

        n_levels = max(int(self.n_steps).bit_length(), 1)  # 2**n_levels > n_steps: enough
        widths = 2 ** (np.arange(n_levels * self.N_CELLS) // self.N_CELLS)
        n_cells = int(np.searchsorted(np.cumsum(widths), self.n_steps)) + 1
        self._cell_width = widths[:n_cells].astype(np.float64)
        self._cell_edges = np.concatenate(([0], np.cumsum(widths[:n_cells])))  # in steps

        self._cell_response = np.empty((n_cells, n_bhes, n_bhes), dtype=np.float64)
        self._fill_responses(
            self._cell_response, self._cell_edges[:-1] * dt, self._cell_edges[1:] * dt
        )
        # running sum of the past loads: _load_sum[t] = q[0] + ... + q[t-1]
        self._load_sum = np.zeros((self.n_steps + 1, n_bhes), dtype=np.float64)
        self._n_added = 0  # loads q[0 : _n_added] are in the running sum

    def _add_loads(self, q_nbhes: NDArray, step: int) -> None:
        """Bring the running sum up to the loads ``q[0:step]``, adding each new
        past load once; an earlier step rebuilds it from step 0."""
        if step == self._n_added + 1:
            np.add(self._load_sum[step - 1], q_nbhes[step - 1], out=self._load_sum[step])
            self._n_added = step
            return
        start = self._n_added if step >= self._n_added else 0
        np.cumsum(q_nbhes[start:step], axis=0, out=self._load_sum[start + 1 : step + 1])
        self._load_sum[start + 1 : step + 1] += self._load_sum[start]
        self._n_added = step

    def _fill_increments(self, out: NDArray) -> None:
        t_end = self.time_hist
        t_start = np.concatenate(([0.0], t_end[:-1]))
        self._fill_responses(out, t_start, t_end)

    def _fill_responses(self, out: NDArray, t_start: NDArray, t_end: NDArray) -> None:
        """FLS response gained between ``t_start[k]`` and ``t_end[k]``, into ``out[k]``."""
        if self.fls_mode == "sqrt":
            self._fill_responses_sqrt(out, t_start, t_end)
        else:
            self._fill_responses_continuous(out, t_start, t_end)

    def _uniform_dt(self) -> float:
        dt = float(self.time_hist[0])
        if not np.allclose(np.diff(self.time_hist), dt, rtol=1e-9, atol=0.0):
            raise ValueError(
                "The FLS increments cache and load aggregation need a uniform time grid "
                "(time_hist = dt, 2 dt, ...)"
            )
        return dt

    def _cache_key_inputs(self) -> dict:
        """Everything the increments depend on, as JSON-serialisable values."""
        dt = self._uniform_dt()
        ground = self.physicalmodel.ground[0]
        n_bhes = self.physicalmodel.fieldinput.n_bhes
        return {
            "format_version": self.CACHE_FORMAT_VERSION,
            "fls_mode": self.fls_mode,
            "fls_image": self.fls_image,
            "dt": dt,
            "k": float(ground.k_mean),
            "rho": float(ground.rho_mean),
            "cp": float(ground.cp_mean),
            "L": float(self.physicalmodel.ground_geom.L),
            "D": float(self.physicalmodel.ground_geom.L_sup),
            "coordinates": [
                [float(x), float(y)]
                for x, y in self.physicalmodel.fieldinput._borehole_coordinates
            ],
            "req": [
                float(self.physicalmodel.field.field_dict[j]["req"]) for j in range(n_bhes)
            ],
            "rb": float(self.physicalmodel.borehole.D0 / 2.0),
            "n_theta": self.N_THETA,
        }

    def _cached_increments(self, cache_dir: Path) -> NDArray:
        inputs = self._cache_key_inputs()
        key = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()[:16]
        path = cache_dir / f"fls_{key}.npy"

        if path.exists():
            cached = np.load(path, mmap_mode="r")
            if cached.shape[0] >= self.n_steps:
                return cached[: self.n_steps]
            del cached  # too short: release the map before replacing the file

        # miss: fill a temporary .npy on disk, then rename it into place
        cache_dir.mkdir(parents=True, exist_ok=True)
        n_bhes = self.physicalmodel.fieldinput.n_bhes
        tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp")
        out = None
        try:
            out = np.lib.format.open_memmap(
                tmp, mode="w+", dtype=np.float64, shape=(self.n_steps, n_bhes, n_bhes)
            )
            self._fill_increments(out)
            out.flush()
            out = None  # close the map before the rename
            try:
                os.replace(tmp, path)
            except PermissionError as err:
                raise PermissionError(
                    f"Cannot replace the cached FLS increments {path}: the file is open "
                    "(memory-mapped) in this or another process. Close those simulations, "
                    "or build the longest run first so that shorter runs only read it."
                ) from err
        except BaseException as err:
            # close the map (also referenced by the failed frames) so the
            # temporary file can be removed, on Windows too
            out = None
            traceback.clear_frames(err.__traceback__)
            with contextlib.suppress(OSError):
                tmp.unlink()
            raise

        sidecar = {"key": key, "n_steps": self.n_steps, **inputs}
        tmp_json = path.with_name(f"{path.stem}.{os.getpid()}.json.tmp")
        tmp_json.write_text(json.dumps(sidecar, indent=2), encoding="utf-8")
        os.replace(tmp_json, path.with_suffix(".json"))

        return np.load(path, mmap_mode="r")

    def _integrand(self, d: NDArray) -> Callable[[float], NDArray]:
        """FLS integrand in ``s`` for the distances ``d``, real part plus the
        image part when ``fls_image`` (see :doc:`fls_methods`). ``1 / L`` is applied by the
        caller."""
        L = self.physicalmodel.ground_geom.L
        D = self.physicalmodel.ground_geom.L_sup

        def ierf(x):
            return x * erf(x) - (1.0 / np.sqrt(np.pi)) * (1.0 - np.exp(-(x**2.0)))

        def func(s):
            parts = ierf(s * L)
            if self.fls_image:
                parts = parts + (
                    ierf((2.0 * D + L) * s)
                    - 0.5 * (ierf(2.0 * D * s) + ierf((2.0 * D + 2.0 * L) * s))
                )
            return s**-2.0 * np.exp(-(d**2.0) * s**2.0) * parts

        return func

    def _s_limits(self, t_start: NDArray, t_end: NDArray) -> tuple[NDArray, NDArray]:
        """Integration limits in ``s`` for the times ``t_start < t_end``
        (``t_start = 0`` gives an infinite upper limit)."""
        k_mean = self.physicalmodel.ground[0].k_mean
        cp_mean = self.physicalmodel.ground[0].cp_mean
        rho_mean = self.physicalmodel.ground[0].rho_mean
        alpha_mean = k_mean / (rho_mean * cp_mean)

        with np.errstate(divide="ignore"):
            return 1 / np.sqrt(4 * alpha_mean * t_end), 1 / np.sqrt(4 * alpha_mean * t_start)

    def _fill_responses_sqrt(self, out: NDArray, t_start: NDArray, t_end: NDArray) -> None:
        # ground perforation
        L = self.physicalmodel.ground_geom.L

        # distance matrix squared
        d = self.physicalmodel.field._distance_matrix

        a, b = self._s_limits(t_start, t_end)

        func = self._integrand(d)

        for k, (a_k, b_k) in enumerate(zip(a, b)):
            out[k] = 1 / L * quad_vec(func, a_k, b_k)[0]

    def _fill_responses_continuous(
        self, out: NDArray, t_start: NDArray, t_end: NDArray
    ) -> None:
        # ground perforation
        L = self.physicalmodel.ground_geom.L

        # nbhes
        n_bhes = self.physicalmodel.fieldinput.n_bhes

        #field parameters
        coords = np.array(self.physicalmodel.fieldinput._borehole_coordinates) #shape (n, 2)
        req = np.array([self.physicalmodel.field.field_dict[j]["req"] for j in range(n_bhes)])
        rb = self.physicalmodel.borehole.D0 / 2.0
        n_theta = self.N_THETA

        a, b = self._s_limits(t_start, t_end)

        theta = np.linspace(0, 2 * np.pi, n_theta, endpoint=False)

        x = coords[:, 0]
        y = coords[:, 1]

        dx = x[None, :, None] - x[:, None, None] + req[None, :, None] * np.cos(theta)[None, None, :]
        dy = y[None, :, None] - y[:, None, None] + req[None, :, None] * np.sin(theta)[None, None, :]
        d = np.maximum(np.sqrt(dx**2 + dy**2), rb)

        func = self._integrand(d)

        for k, (a_k, b_k) in enumerate(zip(a, b)):
            out[k] = 1 / L * np.mean(quad_vec(func, a_k, b_k)[0], axis=-1)
