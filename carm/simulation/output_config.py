# -*- coding: utf-8 -*-
"""
Output configuration for the BHE simulation.

Selects which time series, boreholes, and full temperature fields
``Simulation`` saves, and where.
"""

from dataclasses import dataclass, replace

from pathlib import Path
from typing import Literal, Sequence


@dataclass(frozen=True, slots=True)
class OutputConfig:
    """
    What a ``Simulation`` saves and where.

    Validated and resolved by ``Simulation`` at construction, which knows
    ``n_steps``, the number of boreholes and ``heat_flux_mode``. After that,
    ``Simulation.output`` holds concrete lists in place of ``"all"`` and
    ``None``.

    Attributes
    ----------
    variables : list of str, "all" or None
        Time series to save: ``T_in``, ``T_out``, ``T_bw``, ``q``, and with
        ``HeatFluxMode`` also ``COP``, ``EER``. ``None`` (default) saves
        ``T_in``, ``T_out``, ``q``, plus ``COP``, ``EER`` with
        ``HeatFluxMode``. ``"all"`` saves every name that applies.
    boreholes : list of int or "all"
        Boreholes kept, in the time series and in the field. ``"all"`` by
        default.
    every : int
        Save the time series at steps ``every, 2·every, …``. ``1`` by default.
    field_steps : list of int, range, "all" or None
        Steps where the full temperature field is saved, in
        ``[0, n_steps]``; ``0`` is the initial field. ``None`` (default)
        saves no field.
    path : str, Path or None
        ``None`` (default) keeps the results in RAM; otherwise a directory.
    """

    variables: Sequence[str] | Literal["all"] | None = None
    boreholes: Sequence[int] | Literal["all"] = "all"
    every: int = 1
    field_steps: Sequence[int] | Literal["all"] | None = None
    path: str | Path | None = None

    def _resolve(self, n_steps: int, n_bhes: int, heat_flux: bool) -> "OutputConfig":
        """Validate against the simulation and return a copy with concrete lists."""
        for name, value in (
            ("variables", self.variables),
            ("boreholes", self.boreholes),
            ("field_steps", self.field_steps),
        ):
            if isinstance(value, str) and value != "all":
                raise ValueError(
                    f"Output {name} must be a list or \"all\", got {value!r}."
                )

        default = ["T_in", "T_out", "q"]
        available = ["T_in", "T_out", "T_bw", "q"]
        if heat_flux:
            default += ["COP", "EER"]
            available += ["COP", "EER"]

        if self.variables is None:
            variables = default
        elif isinstance(self.variables, str):
            variables = available
        else:
            variables = list(self.variables)
            for name in variables:
                if name in ("COP", "EER") and not heat_flux:
                    raise ValueError(
                        f"Output variable {name!r} needs heat_flux_mode to be set."
                    )
                if name not in available:
                    raise ValueError(
                        f"Unknown output variable {name!r}; choose from {available}."
                    )

        if isinstance(self.boreholes, str):
            boreholes = list(range(n_bhes))
        else:
            boreholes = sorted({int(j) for j in self.boreholes})
            for j in boreholes:
                if not 0 <= j < n_bhes:
                    raise ValueError(
                        f"Output borehole {j} is out of range; the field has "
                        f"{n_bhes} borehole(s), indices 0 to {n_bhes - 1}."
                    )

        if self.every < 1:
            raise ValueError(f"Output every must be at least 1, got {self.every}.")

        if self.field_steps is None:
            field_steps = []
        elif isinstance(self.field_steps, str):
            field_steps = list(range(n_steps + 1))
        else:
            field_steps = sorted({int(step) for step in self.field_steps})
            for step in field_steps:
                if not 0 <= step <= n_steps:
                    raise ValueError(
                        f"Output field step {step} is out of range; it must be "
                        f"between 0 and n_steps = {n_steps}."
                    )

        return replace(
            self, variables=variables, boreholes=boreholes, field_steps=field_steps
        )
