"""Vega-Lite charts, rendered from their templates to PNG."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from importlib import resources
from pathlib import Path

import minijinja
import vl_convert as vlc

type ChartRow = Mapping[str, float | int | str]
"""One row a chart plots, by field."""


def render_vl_to_png(
    name: str, values: Sequence[ChartRow], output: Path, *, scale: int = 2
) -> None:
    """Render the Vega-Lite template *name*, holding *values*, to a PNG file at *output*."""
    template = resources.files("rbtr_eval.templates").joinpath(f"{name}.vl.json.j2").read_text()
    spec = minijinja.Environment().render_str(template, values=values)
    png = vlc.vegalite_to_png(spec, scale=scale)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(png)
