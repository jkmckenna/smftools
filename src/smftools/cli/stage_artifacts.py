"""Standard output layout and artifact catalogs for partitioned CLI stages."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Mapping

import pandas as pd

from ..readwrite import atomic_write_json

DEFAULT_PLOT_CATEGORIES = (
    "global",
    "reference",
    "sample",
    "diagnostics",
)
STAGE_PLOT_CATEGORIES = {
    "preprocess": (
        "barcode_summary",
        "read_qc",
        "modification_qc",
        "variant_qc",
        # Variant reporting runs inside preprocess in the partitioned pipeline,
        # so its segment clustermaps land here rather than under the separate
        # (pre-partition) "variant" stage below.
        "variant_segments",
        # Strand-chemistry segments from the deamination lane (`EGL-21`),
        # alongside the allele-identity ones above.
        "deamination_segments",
        # Per-read sequence/mismatch panels the pre-partition `variant` CLI
        # produced (`EGL-26`); reference-error diagnostics rather than
        # allele or chemistry calls, so they get their own category.
        "mismatch_clustermaps",
        "duplicate_qc",
        "library_complexity",
        "read_span_quality",
        "coverage",
        "task_diagnostics",
        # Sequence context of passing reads' calls per barcode (`SCQ-01`).
        "context_qc",
    ),
    "variant": (
        "mismatch_frequency",
        "variant_calls",
        "variant_segments",
        "clustermaps",
        "diagnostics",
    ),
    "spatial": (
        "clustermaps",
        "autocorrelation",
        "periodicity",
        "rolling_metrics",
        "position_correlation",
        "embeddings",
        "diagnostics",
    ),
    "hmm": (
        "training",
        "emissions",
        "features",
        "clustermaps",
        "diagnostics",
        # Sequence context of state calls per emission variant (`SCQ-02`).
        "context_qc",
    ),
    "latent": ("embeddings", "loadings", "clusters", "diagnostics"),
    "chimeric": ("segments", "classifications", "clustermaps", "diagnostics"),
}
PLOT_CATALOG_COLUMNS = (
    "artifact_id",
    "stage",
    "category",
    "plot_type",
    "reference",
    "sample",
    "core_start",
    "core_end",
    "model_id",
    "model_checksum",
    "source_manifest",
    "path",
    "created_at",
)


@dataclass(frozen=True)
class StagePlotPaths:
    """Paths for one stage's automated plot artifacts."""

    root: Path
    catalog: Path
    context: Path
    categories: dict[str, Path]


def prepare_stage_plot_layout(
    stage_root: str | Path,
    *,
    stage: str,
    source_spine: str | Path | None = None,
    categories: Iterable[str] = DEFAULT_PLOT_CATEGORIES,
) -> StagePlotPaths:
    """Create a predictable plotting tree and initialize its artifact catalog."""
    stage_root = Path(stage_root)
    plot_root = stage_root / "plots"
    category_paths = {str(category): plot_root / str(category) for category in categories}
    for path in category_paths.values():
        path.mkdir(parents=True, exist_ok=True)
    catalog = plot_root / "catalog.parquet"
    if not catalog.exists():
        pd.DataFrame(columns=PLOT_CATALOG_COLUMNS).to_parquet(catalog, index=False)
    context = plot_root / "context.json"
    atomic_write_json(
        context,
        {
            "stage": str(stage),
            "source_spine": (
                str(Path(source_spine).resolve()) if source_spine is not None else None
            ),
            "categories": {
                name: path.relative_to(stage_root).as_posix()
                for name, path in category_paths.items()
            },
        },
    )
    return StagePlotPaths(
        root=plot_root,
        catalog=catalog,
        context=context,
        categories=category_paths,
    )


def prepare_analysis_plot_layout(
    stage_root: str | Path,
    *,
    stage: str,
    source_spine: str | Path | None = None,
) -> StagePlotPaths:
    """Create the standard category tree for a known analysis stage."""
    stage = str(stage).lower()
    categories = STAGE_PLOT_CATEGORIES.get(stage, DEFAULT_PLOT_CATEGORIES)
    return prepare_stage_plot_layout(
        stage_root,
        stage=stage,
        source_spine=source_spine,
        categories=categories,
    )


def register_plot_artifact(
    layout: StagePlotPaths,
    plot_path: str | Path,
    *,
    stage: str,
    category: str,
    plot_type: str,
    reference: str | None = None,
    sample: str | None = None,
    core_start: int | None = None,
    core_end: int | None = None,
    model_id: str | None = None,
    model_checksum: str | None = None,
    source_manifest: str | Path | None = None,
) -> Path:
    """Append one generated plot to the stage plot catalog."""
    if category not in layout.categories:
        raise KeyError(f"unknown plot category {category!r}")
    plot_path = Path(plot_path)
    try:
        relative_path = plot_path.resolve().relative_to(layout.root.parent.resolve())
    except ValueError as exc:
        raise ValueError("plot artifacts must be stored inside the stage directory") from exc
    catalog = pd.read_parquet(layout.catalog)
    relative_manifest = None
    if source_manifest is not None:
        source_manifest = Path(source_manifest)
        try:
            relative_manifest = source_manifest.resolve().relative_to(layout.root.parent.resolve())
        except ValueError as exc:
            raise ValueError(
                "plot source manifests must be stored inside the stage directory"
            ) from exc
    artifact_id = f"{stage}:{category}:{plot_type}:{len(catalog):06d}"
    row = pd.DataFrame(
        [
            {
                "artifact_id": artifact_id,
                "stage": str(stage),
                "category": str(category),
                "plot_type": str(plot_type),
                "reference": reference,
                "sample": sample,
                "core_start": core_start,
                "core_end": core_end,
                "model_id": model_id,
                "model_checksum": model_checksum,
                "source_manifest": (
                    relative_manifest.as_posix() if relative_manifest is not None else None
                ),
                "path": relative_path.as_posix(),
                "created_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
            }
        ]
    )
    pd.concat([catalog, row], ignore_index=True).to_parquet(layout.catalog, index=False)
    return layout.catalog


def read_plot_source_manifest(path: str | Path) -> dict:
    """Read a plot source manifest, resolving its selection to inline uids.

    Schema 2 stores ``selected_molecule_uids`` once per selection under
    ``selections/<sha>.json`` and references it, so a caller that wants the uids
    does not have to know which schema wrote the file. Schema 1 manifests, which
    inline the list, are returned unchanged -- old generations stay readable.

    Args:
        path: Path to a ``source_manifests/plot-<digest>.json``.

    Returns:
        The manifest with ``selected_molecule_uids`` populated.

    Raises:
        RuntimeError: if a schema 2 manifest names a selection file that is
            absent, which means the provenance it claims cannot be produced.
    """
    import json

    path = Path(path)
    manifest = json.loads(path.read_text())
    if "selected_molecule_uids" in manifest:
        return manifest
    relative = manifest.get("selection_path")
    if not relative:
        manifest["selected_molecule_uids"] = []
        return manifest
    # `selection_path` is relative to the stage directory, the parent of `plots/`.
    selection = (path.parent.parent.parent / relative).resolve()
    if not selection.is_file():
        raise RuntimeError(f"plot selection file is missing: {relative} (for {path.name})")
    manifest["selected_molecule_uids"] = json.loads(selection.read_text()).get(
        "selected_molecule_uids", []
    )
    return manifest


def write_plot_source_manifest(
    layout: StagePlotPaths,
    plot_path: str | Path,
    *,
    stage: str,
    plot_type: str,
    region: Mapping[str, object],
    layers: Iterable[str] = (),
    selection_seed: int | None = None,
    selection_sha256: str | None = None,
    selected_molecule_uids: Iterable[str] = (),
) -> Path:
    """Write deterministic plot-to-task provenance beside a stage's plot catalog."""
    plot_path = Path(plot_path)
    try:
        relative_plot = plot_path.resolve().relative_to(layout.root.parent.resolve())
    except ValueError as exc:
        raise ValueError("plot artifacts must be stored inside the stage directory") from exc
    digest = hashlib.sha256(relative_plot.as_posix().encode("utf-8")).hexdigest()[:24]
    path = layout.root / "source_manifests" / f"plot-{digest}.json"

    # The molecule list is written once per *selection*, not once per plot. Plots of
    # the same region share a selection -- measured at 830 manifests over 9 distinct
    # selections in one 260820 HMM generation, where inlining the uids cost 616 MB
    # against 3.5 MB stored once (the uid list was 99.5% of every manifest). The
    # manifest keeps `selection_sha256`, which already identified the selection, plus
    # a path to it, so provenance becomes addressable rather than copied.
    uids = [str(uid) for uid in selected_molecule_uids]
    selection_relative = None
    if uids:
        key = selection_sha256 or hashlib.sha256("\n".join(uids).encode("utf-8")).hexdigest()
        selection_path = layout.root / "selections" / f"{key}.json"
        if not selection_path.exists():
            atomic_write_json(
                selection_path,
                {
                    "schema_version": 1,
                    "selection_sha256": selection_sha256,
                    "molecule_count": len(uids),
                    "selected_molecule_uids": uids,
                },
            )
        selection_relative = (
            selection_path.resolve().relative_to(layout.root.parent.resolve()).as_posix()
        )

    atomic_write_json(
        path,
        {
            "schema_version": 2,
            "stage": str(stage),
            "plot_type": str(plot_type),
            "plot_path": relative_plot.as_posix(),
            "region": dict(region),
            "layers": sorted(map(str, layers)),
            "selection_seed": selection_seed,
            "selection_sha256": selection_sha256,
            "molecule_count": len(uids),
            "selection_path": selection_relative,
        },
    )
    return path
