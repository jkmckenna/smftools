"""Execute bounded preprocessing work units into derived partition stores."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Iterable
from urllib.parse import quote

import anndata as ad
import numpy as np
import pandas as pd

from smftools.constants import REFERENCE_STRAND
from smftools.logging_utils import get_logger

from ..informatics.derived_read_index import DERIVED_READ_INDEX_DIRNAME
from ..informatics.experiment_spine import write_experiment_spine
from ..informatics.incremental_zarr import (
    append_zarr_layer,
    consolidate_zarr_store,
)
from ..informatics.partition_read import load_spine, materialize, relative_uns_path
from ..informatics.physical_layout import portable_matrix_chunks
from ..informatics.sidecar_manifest import register_sidecar, sidecar_manifest_path
from ..informatics.stage_obs import write_stage_obs
from ..readwrite import safe_write_h5ad, safe_write_zarr
from .dispatch_plan import PreprocessTask, plan_preprocess_tasks, write_preprocess_task_catalog
from .partitioned_plots import generate_preprocess_summary_plots

logger = get_logger(__name__)

PREPROCESS_STORE_SUBDIR = "store"
PREPROCESS_SPINE_FILENAME = "spine.h5ad"
PREPROCESS_TASK_CATALOG = "task_catalog.parquet"
PREPROCESS_PARTITION_CATALOG = "catalog.parquet"
PREPROCESS_VAR_CATALOG = "var.parquet"
PREPROCESS_OBS_SIDECAR = "obs.parquet"
# Distinct from PREPROCESS_OBS_SIDECAR above: that file is a denormalized, internal
# working artifact (full obs copy, mutated across QC/dedup steps). This is the
# normalized "newly-produced columns only" artifact from
# dev/plans/completed/experiment_storage_schema.md (Phase 3), read via informatics.stage_obs.
PREPROCESS_STAGE_OBS = "stage_obs.parquet"
YOUDEN_FIT_SUBDIR = "02B_Position_wide_Youden_threshold_performance"

# uns pointer key -> path relative to the variant reporting subdirectory.
# Module-level so the staging and publication bindings cannot drift apart.
_VARIANT_POINTER_RELATIVES = {
    "preprocess_variant_obs": "variant_obs",
    "preprocess_variant_read_index": "read_index",
    "preprocess_variant_reference_catalog": "reference_catalog.json",
    "preprocess_variant_generation_manifest": "generation_manifest.json",
    "preprocess_variant_task_catalog": "task_catalog.parquet",
    "preprocess_variant_task_store": "task_store",
    "preprocess_variant_qc_metrics": "variant_qc_metrics.parquet",
    "preprocess_variant_qc_summary": "variant_qc_summary.json",
    "preprocess_variant_qc_summary_tsv": "variant_qc_summary.tsv",
}

DERIVED_LAYER_ABSENT_FILL = {
    "nan0_0minus1": 0.0,
    "nan1_12": 1.0,
    "nan_minus_1": -1.0,
    "nan_half": 0.5,
}


def _component(value: str) -> str:
    return quote(str(value), safe="._-")


def _task_path(output_dir: Path, task: PreprocessTask) -> Path:
    return (
        output_dir
        / PREPROCESS_STORE_SUBDIR
        / f"reference={_component(task.reference)}"
        / f"core={task.core_start:012d}-{task.core_end:012d}"
        / f"barcode={_component(task.barcode)}"
        / f"chunk={task.chunk_index:05d}"
    )


def fit_direct_modality_youden_thresholds(
    spine_path: str | Path,
    cfg,
    references: Iterable[str],
    output_dir: str | Path,
) -> dict[str, pd.DataFrame]:
    """Fit per-position Youden methylation thresholds once per reference.

    Threshold fitting (``calculate_position_Youden``) needs the whole control-sample
    population covering a position at once -- it can't run per bounded task the way
    the rest of partitioned preprocessing does. This runs as a pre-pass before task
    dispatch, reusing the same per-reference windowing (``reference_windows``) that
    task planning uses: for locus references that's a single window spanning the
    whole reference (small, so no tiling needed); for genome-mode references it's
    the same haloed tiles the rest of partitioned preprocessing already bounds
    memory with, since a read only ever covers a small local span of a
    chromosome-scale reference. Each window's fit keeps only its own core range
    (the halo is covered by an adjacent window) before results from all windows
    for a reference are concatenated into one lookup table.

    Returns:
        Mapping of reference -> DataFrame indexed by genomic position (int) with
        columns ``threshold``, ``j_statistic``, ``passed_qc``.
    """
    from .calculate_position_Youden import calculate_position_Youden
    from .dispatch_plan import reference_windows

    ref_column = str(cfg.reference_column)
    roc_dir = Path(output_dir) / YOUDEN_FIT_SUBDIR
    roc_dir.mkdir(parents=True, exist_ok=True)
    # Load once and reuse across references/windows rather than re-reading
    # spine.h5ad repeatedly. materialize() only infers base_dir from a *path*,
    # and the raw spine deliberately doesn't carry its own source_base_dir
    # (derived spines inherit its uns wholesale and need to fall back to
    # their own on-disk location, not the original raw store's), so it must
    # be passed explicitly whenever an in-memory spine object is handed in.
    spine_path = Path(spine_path)
    spine = load_spine(spine_path, verbose=False)
    base_dir = Path(spine.uns.get("source_base_dir", spine_path.parent))

    positive_sample = cfg.positive_control_sample_methylation_fitting
    negative_sample = cfg.negative_control_sample_methylation_fitting
    # When explicit control samples are configured, restrict materialization
    # to just those samples -- narrower than calculate_position_Youden's own
    # post-hoc filtering, which matters once a window covers many multiplexed
    # samples. Percentile-based inference needs every read's signal in the
    # window to compute its cutoffs, so it can't take this shortcut.
    control_samples = (
        [positive_sample, negative_sample] if positive_sample and negative_sample else None
    )

    thresholds: dict[str, pd.DataFrame] = {}
    for reference in references:
        windows = reference_windows(spine, reference, spine_path=spine_path)
        reference_obs = spine.obs.loc[spine.obs[REFERENCE_STRAND].astype(str) == str(reference)]
        window_tables: list[pd.DataFrame] = []
        for window_index, (core_start, core_end, load_start, load_end) in enumerate(windows):
            # Skip windows whose core owns no reads at all -- same ownership
            # rule plan_preprocess_tasks uses, and avoids materialize()
            # raising on a genuinely empty selection for a sparsely-covered
            # genome-mode reference.
            overlapping = reference_obs.loc[
                (reference_obs["reference_start"].astype("int64") < core_end)
                & (reference_obs["reference_end"].astype("int64") > core_start)
            ]
            if overlapping.empty:
                continue
            ref_adata = materialize(
                spine,
                references=reference,
                samples=control_samples,
                base_dir=base_dir,
                start=load_start,
                end=load_end,
            )
            if ref_column in ref_adata.obs and hasattr(ref_adata.obs[ref_column], "cat"):
                ref_adata.obs[ref_column] = ref_adata.obs[ref_column].cat.remove_unused_categories()
            window_roc_dir = (
                roc_dir if len(windows) == 1 else roc_dir / f"window_{window_index:05d}"
            )
            if len(windows) != 1:
                window_roc_dir.mkdir(parents=True, exist_ok=True)
            calculate_position_Youden(
                ref_adata,
                positive_control_sample=positive_sample,
                negative_control_sample=negative_sample,
                J_threshold=cfg.fit_j_threshold,
                ref_column=ref_column,
                sample_column=cfg.sample_column,
                infer_on_percentile=cfg.infer_on_percentile_sample_methylation_fitting,
                inference_variable=cfg.inference_variable_sample_methylation_fitting,
                save=True,
                output_directory=window_roc_dir,
            )
            stats_col = f"{reference}_position_methylation_thresholding_Youden_stats"
            qc_col = f"{reference}_position_passed_Youden_thresholding_QC"
            stats = ref_adata.var[stats_col].to_numpy()
            table = pd.DataFrame(
                {
                    "threshold": [t[0] if isinstance(t, (tuple, list)) else np.nan for t in stats],
                    "j_statistic": [
                        t[1] if isinstance(t, (tuple, list)) else np.nan for t in stats
                    ],
                    "passed_qc": ref_adata.var[qc_col].to_numpy(dtype=bool),
                },
                index=pd.Index(np.asarray(ref_adata.var_names, dtype=np.int64), name="position"),
            )
            # Keep only this window's core range: halo positions are owned by
            # (and already fit within) an adjacent window.
            core_mask = (table.index >= core_start) & (table.index < core_end)
            window_tables.append(table.loc[core_mask])
            del ref_adata
        thresholds[reference] = (
            pd.concat(window_tables).sort_index()
            if window_tables
            else pd.DataFrame(
                columns=["threshold", "j_statistic", "passed_qc"],
                index=pd.Index([], dtype=np.int64, name="position"),
            )
        )
    del spine
    return thresholds


def _apply_youden_thresholds(
    adata: ad.AnnData,
    cfg,
    reference: str,
    thresholds: pd.DataFrame,
    target_layer: str,
) -> None:
    """Inject one reference's fitted thresholds into a task's window, then binarize."""
    from .binarize_on_Youden import binarize_on_Youden

    positions = np.asarray(adata.var_names, dtype=np.int64)
    aligned = thresholds.reindex(positions)
    stats_col = f"{reference}_position_methylation_thresholding_Youden_stats"
    qc_col = f"{reference}_position_passed_Youden_thresholding_QC"
    adata.var[stats_col] = list(
        zip(aligned["threshold"].to_numpy(), aligned["j_statistic"].to_numpy())
    )
    adata.var[qc_col] = aligned["passed_qc"].fillna(False).to_numpy(dtype=bool)
    binarize_on_Youden(
        adata,
        ref_column=str(cfg.reference_column),
        output_layer_name=target_layer,
    )


def _apply_non_nan_transforms(
    adata: ad.AnnData,
    cfg,
    youden_thresholds: dict[str, pd.DataFrame] | None = None,
) -> str | None:
    """Apply binarize/Youden (``direct`` only) and base-context annotation.

    Runs on the full loaded window (not yet cropped to the task's core), same as
    before this function was split out of the old ``_run_local_transforms`` --
    ``append_base_context``'s var columns and (for ``direct``) the binarized
    layer are both derived per-position with no cross-window dependency, so
    operating on the full window vs. the core slice makes no numeric difference
    for them specifically. ``clean_NaN`` is deliberately not called here -- see
    ``execute_preprocess_task``, where its NaN-fill variants are streamed
    directly to disk instead of returned.

    Returns the binarized layer's name (``clean_NaN``'s read source) for
    ``direct`` modality, or ``None`` for ``conversion``/``deaminase`` (which
    read ``X`` directly).
    """
    from .append_base_context import append_base_context
    from .binarize import binarize_adata

    modality = str(cfg.smf_modality)
    target_layer = str(getattr(cfg, "output_binary_layer_name", "binarized_methylation"))
    if modality == "direct":
        if getattr(cfg, "fit_position_methylation_thresholds", False):
            reference = str(adata.obs[REFERENCE_STRAND].astype(str).iloc[0])
            if not youden_thresholds or reference not in youden_thresholds:
                raise ValueError(
                    f"missing fitted Youden thresholds for reference {reference!r}; "
                    "fit_direct_modality_youden_thresholds must run before task dispatch"
                )
            _apply_youden_thresholds(
                adata, cfg, reference, youden_thresholds[reference], target_layer
            )
        else:
            binarize_adata(
                adata,
                source="X",
                target_layer=target_layer,
                threshold=float(cfg.binarize_on_fixed_methlyation_threshold),
            )
        nan_source = target_layer
    else:
        nan_source = None

    append_base_context(
        adata,
        ref_column=str(cfg.reference_column),
        use_consensus=False,
        native=modality == "direct",
        mod_target_bases=list(cfg.mod_target_bases),
        bypass=bool(cfg.bypass_append_base_context),
        force_redo=True,
    )
    return nan_source


def _core_skeleton(
    adata: ad.AnnData,
    task: PreprocessTask,
    core_mask: np.ndarray,
    derived_var: Iterable[str],
    nan_source: str | None,
) -> ad.AnnData:
    """Build the core-cropped ``obs``/``var``/``X`` skeleton (no ``layers``).

    ``layers`` are streamed separately in ``execute_preprocess_task`` -- see
    that function for why (each is written to disk and freed as soon as it's
    computed, rather than being collected here first).
    """
    core = adata[:, core_mask]
    var = core.var[list(derived_var)].copy()
    coverage_matrix = core.layers[nan_source] if nan_source else core.X
    var["valid_count_partial"] = np.sum(~np.isnan(coverage_matrix), axis=0).astype(np.int64)
    var["n_reads_partial"] = core.n_obs
    obs = core.obs.copy()
    obs["Raw_modification_signal_partial"] = np.nansum(core.X, axis=1)
    reference = task.reference
    for column in derived_var:
        prefix = f"{reference}_"
        if not column.startswith(prefix) or not column.endswith("_site"):
            continue
        site_type = column.removeprefix(prefix)
        site_mask = core.var[column].to_numpy(dtype=bool)
        site_values = np.asarray(coverage_matrix)[:, site_mask]
        obs[f"Modified_{site_type}_count_partial"] = np.nansum(site_values, axis=1)
        obs[f"Total_{site_type}_in_read_partial"] = np.sum(~np.isnan(site_values), axis=1)
    result = ad.AnnData(obs=obs, var=var, X=np.asarray(core.X))
    result.uns.update(
        {
            "task_id": task.task_id,
            "reference": task.reference,
            "core_start": task.core_start,
            "core_end": task.core_end,
            "load_start": task.load_start,
            "load_end": task.load_end,
            "analysis_core_id": task.analysis_core_id,
            "analysis_region_ids": list(task.analysis_region_ids),
            "analysis_planner_version": task.analysis_planner_version,
        }
    )
    return result


def execute_preprocess_task(
    spine_path: str | Path,
    task: PreprocessTask,
    cfg,
    output_dir: str | Path,
    *,
    youden_thresholds: dict[str, pd.DataFrame] | None = None,
) -> dict[str, object]:
    """Materialize, transform, core-crop, and write one preprocessing task.

    Layers are streamed to disk (``incremental_zarr.append_zarr_layer``) as
    soon as each is computed, then freed, instead of being collected in memory
    and written together at the end -- see dev/plans/audits/pipeline_scaling_audit.md and
    the plan that implemented this. Ordering is modality-aware: for ``direct``,
    the binarized layer is both a reportable derived layer *and* ``clean_NaN``'s
    read source, so it can't be written+freed until after ``clean_NaN`` returns.
    """
    from .clean_NaN import clean_NaN

    output_dir = Path(output_dir)
    adata = materialize(
        spine_path,
        references=task.reference,
        read_ids=task.read_ids,
        start=task.load_start,
        end=task.load_end,
    )
    if REFERENCE_STRAND in adata.obs and hasattr(adata.obs[REFERENCE_STRAND], "cat"):
        adata.obs[REFERENCE_STRAND] = adata.obs[REFERENCE_STRAND].cat.remove_unused_categories()

    positions = np.asarray(adata.var_names, dtype=np.int64)
    core_mask = (positions >= task.core_start) & (positions < task.core_end)

    nan_source = _apply_non_nan_transforms(adata, cfg, youden_thresholds)
    reference = task.reference
    derived_var = sorted(
        column for column in adata.var.columns if column.startswith(f"{reference}_")
    )

    result = _core_skeleton(adata, task, core_mask, derived_var, nan_source)
    path = _task_path(output_dir, task)
    chunks = portable_matrix_chunks(result.shape, result.X.dtype)
    safe_write_zarr(result, path, backup=True, verbose=False, zarr_format=3, chunks=chunks)

    written_layers: list[str] = []

    def _write_layer(name: str, array: np.ndarray) -> None:
        append_zarr_layer(
            path, name, np.asarray(array)[:, core_mask], chunks=chunks, consolidate=False
        )
        written_layers.append(name)

    clean_NaN(
        adata,
        layer=nan_source,
        bypass=bool(cfg.bypass_clean_nan),
        force_redo=True,
        layers_to_build=getattr(cfg, "clean_nan_layers", None),
        on_layer=_write_layer,
        keep_in_adata=False,
    )
    if nan_source is not None:
        # The binarized/Youden layer was clean_NaN's read source -- safe to
        # write and free only now that clean_NaN no longer needs it.
        _write_layer(nan_source, adata.layers[nan_source])
        del adata.layers[nan_source]
    consolidate_zarr_store(path)

    derived_layers = sorted(written_layers)
    from ..informatics.derived_read_index import write_derived_read_index

    read_index_path = write_derived_read_index(
        output_dir,
        stage="preprocess",
        task=task,
        obs=result.obs,
        group_path=path.relative_to(output_dir).as_posix(),
        stage_schema_version=2,
    )
    return {
        **task.to_dict(include_read_ids=False),
        "group_path": path.relative_to(output_dir).as_posix(),
        "n_positions": result.n_vars,
        "layers": derived_layers,
        "has_x": True,
        "read_index_path": read_index_path.relative_to(output_dir).as_posix(),
    }


def reduce_partial_coverage(
    catalog_path: str | Path,
    spine,
    output_path: str | Path,
    *,
    minimum_valid_fraction: float,
) -> Path:
    """Reduce task-local coverage counts into one row per genomic position."""
    from ..readwrite import safe_read_zarr

    if not 0 <= minimum_valid_fraction <= 1:
        raise ValueError("minimum_valid_fraction must be between zero and one")
    catalog_path = Path(catalog_path)
    output_path = Path(output_path)
    catalog = pd.read_parquet(catalog_path)
    plans = spine.uns.get("reference_plans", {})
    valid_counts: dict[tuple[str, int], int] = {}
    context_rows: dict[tuple[str, int], dict[str, object]] = {}
    for record in catalog.to_dict("records"):
        group_path = catalog_path.parent / str(record["group_path"])
        result, _ = safe_read_zarr(group_path)
        reference = str(record["reference"])
        positions = np.asarray(result.var_names, dtype=np.int64)
        counts = result.var["valid_count_partial"].to_numpy(dtype=np.int64)
        for position, count in zip(positions, counts, strict=True):
            key = (reference, int(position))
            valid_counts[key] = valid_counts.get(key, 0) + int(count)
        context_columns = [
            column
            for column in result.var.columns
            if column not in {"valid_count_partial", "n_reads_partial"}
        ]
        if context_columns:
            for row_index, position in enumerate(positions):
                key = (reference, int(position))
                if key not in context_rows:
                    context_rows[key] = {
                        column: result.var.iloc[row_index][column] for column in context_columns
                    }
    columns = ["reference", "position", "valid_count", "valid_fraction", "position_valid"]
    if not valid_counts:
        reduced = pd.DataFrame(columns=columns)
    else:
        reduced = pd.DataFrame(
            (
                {
                    "reference": reference,
                    "position": position,
                    "valid_count": count,
                    **context_rows.get((reference, position), {}),
                }
                for (reference, position), count in sorted(valid_counts.items())
            )
        )
        denominators = {
            str(reference): int(dict(plan)["n_reads"]) for reference, plan in dict(plans).items()
        }
        reduced["valid_fraction"] = reduced["valid_count"] / reduced["reference"].map(denominators)
        reduced["position_valid"] = reduced["valid_fraction"] >= minimum_valid_fraction
        context_columns = [column for column in reduced if column not in columns]
        reduced = reduced[[*columns, *context_columns]]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    reduced.to_parquet(output_path, index=False)
    return output_path


def write_read_qc_sidecar(spine, cfg, output_path: str | Path) -> Path:
    """Compute read-level QC as an aligned mask without deleting spine rows.

    Entry point of the preprocess-stage QC/dedup chain. The full chain, in
    execution order, is:

    1. ``write_read_qc_sidecar`` (this function) -> ``obs["passes_read_qc"]``:
       length/quality/mapping thresholds (``filter_reads_on_length_quality_mapping``:
       ``read_len_filter_thresholds``, ``mapped_len_filter_thresholds``, ratio
       thresholds, ``read_quality_filter_thresholds``,
       ``read_mapping_quality_filter_thresholds``) AND CIGAR indel size limits
       (``filter_reads_on_cigar_indels``: ``max_internal_insertion_length``,
       ``max_internal_deletion_length``). For deaminase modality, reads labeled
       as PCR chimeras (``deaminase_chimera_mask``: ``ct_event_count``,
       ``ga_event_count``, ``strand_segment_purity`` thresholded by
       ``deaminase_chimera_min_events_per_span``,
       ``deaminase_chimera_min_segment_purity``,
       ``deaminase_chimera_max_single_strand_fraction``) are recorded on
       ``obs["deaminase_PCR_chimera"]``, and -- when
       ``deaminase_chimera_filter_stage`` is ``"read_qc"``, the default -- ANDed
       out of ``passes_read_qc`` too, i.e. removed before dedup. Set it to
       ``"post_dedup"`` to flag without removing, so the chimeras survive QC and
       dedup carrying the flag and their frequency can be reported at each stage;
       removal is then the consumer's job, and note the ``filter_mask`` remark at
       the end of this docstring.
    2. ``append_modification_qc_mask`` -> ``obs["passes_modification_qc"]``
       (``filter_reads_on_modification_thresholds``: per-site-type modification
       fraction thresholds plus ``min_valid_fraction_positions_in_read_vs_ref``)
       and ``obs["passes_qc"] = passes_read_qc & passes_modification_qc``.
    3. ``reduce_duplicate_reads`` -> ``obs["passes_dedup"] = passes_qc & ~is_duplicate``
       (windowed Hamming-distance duplicate detection over nonvariant-QC-pass
       reads, with variant-pass keeper preference, gated by
       ``bypass_flag_duplicate_reads``).

    Downstream, ``execute_partitioned_spatial``/``execute_partitioned_hmm`` both
    select ``next(col for col in ("passes_dedup", "passes_qc") if col in spine.obs)``
    as ``plan_preprocess_tasks``'s ``filter_mask``, so only reads passing the full
    chain (or ``passes_qc`` alone, if dedup hasn't run) are ever included in a
    task's ``read_ids`` -- reads failing any step never reach spatial/HMM
    materialization, not merely get flagged.

    Consequence of ``deaminase_chimera_filter_stage="post_dedup"``: because that
    mask no longer fails chimeric reads at step 1, they pass ``passes_dedup`` and
    so do reach spatial/HMM materialization. That is intended -- it is what makes
    them countable at each stage -- but a caller fitting models on these stages
    must exclude ``obs["deaminase_PCR_chimera"]`` itself.
    """
    from .filter_reads_on_cigar_indels import filter_reads_on_cigar_indels
    from .filter_reads_on_length_quality_mapping import (
        filter_reads_on_length_quality_mapping,
    )

    qc_input = ad.AnnData(obs=spine.obs.copy())
    filtered = filter_reads_on_length_quality_mapping(
        qc_input,
        filter_on_coordinates=False,
        read_length=cfg.read_len_filter_thresholds,
        mapped_length=cfg.mapped_len_filter_thresholds,
        length_ratio=cfg.read_len_to_ref_ratio_filter_thresholds,
        mapped_length_ratio=cfg.mapped_len_to_ref_ratio_filter_thresholds,
        mapped_to_read_ratio=cfg.mapped_len_to_read_len_ratio_filter_thresholds,
        read_quality=cfg.read_quality_filter_thresholds,
        mapping_quality=cfg.read_mapping_quality_filter_thresholds,
        bypass=bool(getattr(cfg, "bypass_filter_reads_on_length_quality_mapping", False)),
        force_redo=True,
    )
    filtered = filter_reads_on_cigar_indels(
        filtered,
        max_insertion_length=getattr(cfg, "max_internal_insertion_length", 10),
        max_deletion_length=getattr(cfg, "max_internal_deletion_length", 10),
        bypass=bool(getattr(cfg, "bypass_filter_reads_on_cigar_indels", False)),
        force_redo=True,
    )
    output = spine.obs.copy()
    if "mapped_length_to_reference_length_ratio" not in output and {
        "mapped_length",
        "reference_length",
    }.issubset(output.columns):
        mapped = pd.to_numeric(output["mapped_length"], errors="coerce")
        reference = pd.to_numeric(output["reference_length"], errors="coerce")
        output["mapped_length_to_reference_length_ratio"] = np.divide(
            mapped,
            reference,
            out=np.full(len(output), np.nan, dtype=float),
            where=reference.to_numpy() != 0,
        )
    if "read_id" not in output:
        output.insert(0, "read_id", output.index.astype(str))
    output["passes_read_qc"] = output["read_id"].isin(filtered.obs_names)

    if str(getattr(cfg, "smf_modality", "conversion")) == "deaminase" and not bool(
        getattr(cfg, "bypass_label_deaminase_pcr_chimeras", False)
    ):
        from .label_deaminase_pcr_chimeras import _REQUIRED_COLUMNS, deaminase_chimera_mask

        missing = [column for column in _REQUIRED_COLUMNS if column not in output.columns]
        if missing:
            logger.warning(
                "Deaminase chimera labeling skipped: obs is missing %s. "
                "Re-run raw extraction to populate strand-switch metrics.",
                missing,
            )
            output["deaminase_PCR_chimera"] = False
        else:
            output["deaminase_PCR_chimera"] = deaminase_chimera_mask(
                output["ct_event_count"],
                output["ga_event_count"],
                output["strand_segment_purity"],
                min_events_per_span=cfg.deaminase_chimera_min_events_per_span,
                min_segment_purity=cfg.deaminase_chimera_min_segment_purity,
                max_single_strand_fraction=cfg.deaminase_chimera_max_single_strand_fraction,
            )
            # Under "post_dedup" the flag is recorded but not applied here, so the
            # chimeras survive QC and dedup and a frequency can be reported at each
            # stage. Removal then belongs to the consumer.
            if str(getattr(cfg, "deaminase_chimera_filter_stage", "read_qc")) == "read_qc":
                output["passes_read_qc"] = (
                    output["passes_read_qc"] & ~output["deaminase_PCR_chimera"]
                )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_parquet(output_path, index=False)
    return output_path


def reduce_read_modification_stats(
    catalog_path: str | Path,
    var_path: str | Path,
    obs_path: str | Path,
) -> Path:
    """Reduce non-overlapping core partials into legacy-compatible read metrics."""
    from ..readwrite import safe_read_zarr

    catalog_path = Path(catalog_path)
    var_frame = pd.read_parquet(var_path)
    obs = pd.read_parquet(obs_path)
    if "read_id" not in obs:
        raise ValueError("preprocess obs sidecar is missing required read_id column")
    row_by_read = pd.Series(np.arange(len(obs), dtype=np.int64), index=obs["read_id"].astype(str))
    accumulators: dict[str, np.ndarray] = {}
    references = np.full(len(obs), None, dtype=object)
    saw_partial = False
    for record in pd.read_parquet(catalog_path).to_dict("records"):
        result, _ = safe_read_zarr(catalog_path.parent / str(record["group_path"]), verbose=False)
        columns = [column for column in result.obs if column.endswith("_partial")]
        if not columns:
            continue
        read_ids = result.obs.get("read_id", result.obs.index.to_series()).astype(str)
        row_indices = row_by_read.reindex(read_ids).to_numpy()
        if pd.isna(row_indices).any():
            missing = read_ids[pd.isna(row_indices)].tolist()[:5]
            raise ValueError(f"preprocess partial contains unknown read IDs: {missing}")
        row_indices = row_indices.astype(np.int64)
        references[row_indices] = str(record["reference"])
        for column in columns:
            values = pd.to_numeric(result.obs[column], errors="coerce").fillna(0).to_numpy()
            target = accumulators.setdefault(column, np.zeros(len(obs), dtype=np.float64))
            np.add.at(target, row_indices, values)
        saw_partial = True
    if not saw_partial:
        return Path(obs_path)
    reduced = pd.DataFrame(
        {
            "read_id": obs["read_id"].astype(str).to_numpy(),
            "reference": references,
            **accumulators,
        }
    )
    reduced = reduced.loc[reduced["reference"].notna()].reset_index(drop=True)
    partial_columns = list(accumulators)
    reduced = reduced.rename(
        columns={
            "Raw_modification_signal_partial": "Raw_modification_signal",
            **{
                column: column.removesuffix("_partial")
                for column in partial_columns
                if column != "Raw_modification_signal_partial"
            },
        }
    )
    count_columns = [
        column for column in reduced if column.startswith("Total_") and column.endswith("_in_read")
    ]
    for count_column in count_columns:
        site_type = count_column.removeprefix("Total_").removesuffix("_in_read")
        modified_column = f"Modified_{site_type}_count"
        fraction_column = f"Fraction_{site_type}_modified"
        reduced[fraction_column] = np.divide(
            reduced[modified_column],
            reduced[count_column],
            out=np.full(len(reduced), np.nan, dtype=float),
            where=reduced[count_column].to_numpy() != 0,
        )
        # Total valid sites per reference for this site_type: computed once per
        # *unique* reference, not once per read. `column` here is a pure
        # function of `reference` (always f"{reference}_{site_type}"), so the
        # previous per-row dict comprehension recomputed the exact same
        # var_frame["reference"] == reference scan (35,830 rows in a real
        # experiment) redundantly for every one of up to 1.3M reads -- an
        # O(n_reads * n_var_rows) blowup (~233 billion comparisons on real
        # 260420 data) that took 30+ minutes on one thread, when only
        # O(n_unique_references) (~10) lookups are actually needed. See
        # dev/plans/audits/pipeline_scaling_audit.md.
        totals_by_reference: dict[str, int] = {}
        for reference in reduced["reference"].unique():
            column = f"{reference}_{site_type}"
            if column not in var_frame:
                continue
            totals_by_reference[reference] = int(
                var_frame.loc[var_frame["reference"] == reference, column]
                .astype("boolean")
                .fillna(False)
                .sum()
            )
        total_reference_column = f"Total_{site_type}_in_reference"
        reduced[total_reference_column] = (
            reduced["reference"].map(totals_by_reference).fillna(0).astype(int)
        )
        reduced[f"Valid_{site_type}_in_read_vs_reference"] = np.divide(
            reduced[count_column],
            reduced[total_reference_column],
            out=np.full(len(reduced), np.nan, dtype=float),
            where=reduced[total_reference_column].to_numpy() != 0,
        )
    for foreground in ("GpC", "CpG"):
        foreground_column = f"Fraction_{foreground}_site_modified"
        background_column = "Fraction_other_C_site_modified"
        if foreground_column in reduced and background_column in reduced:
            reduced[f"{foreground}_to_other_C_mod_ratio"] = np.divide(
                reduced[foreground_column],
                reduced[background_column],
                out=np.full(len(reduced), np.nan, dtype=float),
                where=reduced[background_column].to_numpy() != 0,
            )
    obs = obs.merge(reduced.drop(columns="reference"), on="read_id", how="left")
    obs.to_parquet(obs_path, index=False)
    return Path(obs_path)


def append_modification_qc_mask(obs_path: str | Path, cfg) -> Path:
    """Apply legacy modification thresholds to reduced metrics as a mask."""
    from .filter_reads_on_modification_thresholds import (
        filter_reads_on_modification_thresholds,
    )

    obs_path = Path(obs_path)
    obs = pd.read_parquet(obs_path).set_index("read_id", drop=False)
    input_adata = ad.AnnData(obs=obs.drop(columns="read_id"))
    filtered = filter_reads_on_modification_thresholds(
        input_adata,
        smf_modality=str(cfg.smf_modality),
        mod_target_bases=list(cfg.mod_target_bases),
        gpc_thresholds=cfg.read_mod_filtering_gpc_thresholds,
        cpg_thresholds=cfg.read_mod_filtering_cpg_thresholds,
        any_c_thresholds=cfg.read_mod_filtering_c_thresholds,
        a_thresholds=cfg.read_mod_filtering_a_thresholds,
        use_other_c_as_background=bool(cfg.read_mod_filtering_use_other_c_as_background),
        min_valid_fraction_positions_in_read_vs_ref=(
            cfg.min_valid_fraction_positions_in_read_vs_ref
        ),
        bypass=bool(cfg.bypass_filter_reads_on_modification_thresholds),
        force_redo=True,
        reference_column=str(cfg.reference_column),
        compute_obs_if_missing=False,
    )
    obs["passes_modification_qc"] = obs.index.isin(filtered.obs_names)
    obs["passes_qc"] = obs["passes_read_qc"] & obs["passes_modification_qc"]
    obs.reset_index(drop=True).to_parquet(obs_path, index=False)
    return obs_path


def reduce_duplicate_reads(
    preprocess_spine_path: str | Path,
    obs_path: str | Path,
    cfg,
) -> Path:
    """Run bounded, parallel, multi-round duplicate comparisons and reconcile clusters.

    Delegates the actual per-group comparison work to
    ``duplicate_detection_dispatch.run_duplicate_detection_rounds``, which chunks a
    group's reads, dispatches chunk tasks through the shared memory-watchdog-covered
    worker pool, and iterates bounded rounds until the group's survivor pool
    converges -- see that module's docstring for the full design rationale. This
    function keeps ownership of the single global ``UnionFind``/``hamming_minima``
    arrays spanning every read in the dataset (workers never see them directly) and
    the final per-dataset keeper/cluster reconciliation.
    """
    from .duplicate_detection_dispatch import (
        execute_duplicate_detection_group,
        merge_duplicate_detection_group,
    )
    from .flag_duplicate_reads import UnionFind

    obs_path = Path(obs_path)
    obs = pd.read_parquet(obs_path).set_index("read_id", drop=False)
    if bool(cfg.bypass_flag_duplicate_reads):
        obs["is_duplicate"] = False
        obs["duplicate_cluster_id"] = -1
        obs["duplicate_cluster_size"] = 1
        obs["passes_dedup"] = obs["passes_qc"]
        obs.reset_index(drop=True).to_parquet(obs_path, index=False)
        return obs_path

    spine = load_spine(preprocess_spine_path)
    read_ids = list(map(str, obs.index))
    read_position = {read_id: index for index, read_id in enumerate(read_ids)}
    union_find = UnionFind(len(read_ids))
    hamming_columns = (
        "fwd_hamming_to_next",
        "rev_hamming_to_prev",
        "sequence__hier_hamming_to_pair",
        "sequence__min_hamming_to_pair",
    )
    hamming_minima = {
        column: np.full(len(read_ids), np.nan, dtype=float) for column in hamming_columns
    }
    plans = dict(spine.uns.get("reference_plans", {}))
    reference_lengths = dict(spine.uns.get("reference_lengths", {}))
    sample_column = str(getattr(cfg, "sample_name_col_for_plotting", "Sample"))
    if sample_column not in obs:
        sample_column = "Sample" if "Sample" in obs else "Barcode"

    # Collect every (reference, sample, core) group first, then dispatch them
    # together. Walking them sequentially left each group parallelising only
    # across its own one or two chunks, so 1-2 of 12 cores were busy and 314
    # groups projected to five hours.
    dedup_groups: list[tuple] = []
    for reference, raw_plan in sorted(plans.items()):
        plan = dict(raw_plan)
        reference_length = int(reference_lengths.get(reference, plan["reference_length"]))
        tile_size = (
            reference_length if plan.get("analysis_mode") == "locus" else int(plan["tile_size"])
        )
        duplicate_candidates = (
            obs["passes_nonvariant_qc"] if "passes_nonvariant_qc" in obs else obs["passes_qc"]
        ).astype(bool)
        reference_obs = obs.loc[
            (obs[REFERENCE_STRAND].astype(str) == str(reference)) & duplicate_candidates
        ]
        for sample, sample_obs in reference_obs.groupby(sample_column, sort=True, observed=True):
            for core_start in range(0, reference_length, tile_size):
                core_end = min(core_start + tile_size, reference_length)
                core_obs = sample_obs.loc[
                    (sample_obs["reference_start"].astype("int64") < core_end)
                    & (sample_obs["reference_end"].astype("int64") > core_start)
                ]
                if len(core_obs) < 2:
                    continue
                load_start = max(0, int(core_obs["reference_start"].min()))
                load_end = min(reference_length, int(core_obs["reference_end"].max()))
                dedup_groups.append(
                    (
                        preprocess_spine_path,
                        core_obs,
                        str(reference),
                        str(sample),
                        core_start,
                        core_end,
                        load_start,
                        load_end,
                        cfg,
                        hamming_columns,
                    )
                )

    if dedup_groups:
        from ..memory_guard import run_tasks_parallel

        logger.info(
            "Duplicate detection: %d (reference, sample, core) group(s) to dispatch",
            len(dedup_groups),
        )
        # Merging happens here, in order, on the parent's shared state: the
        # workers never touch it. Both merges are order-independent, so this is
        # the same answer the sequential walk produced.
        run_tasks_parallel(
            execute_duplicate_detection_group,
            dedup_groups,
            cfg=cfg,
            pool_label=f"duplicate detection ({len(dedup_groups)} groups)",
            per_item_memory_mb=float(getattr(cfg, "target_task_memory_mb", 512) or 512),
            on_result=lambda _index, contribution: merge_duplicate_detection_group(
                contribution, union_find, read_position, hamming_minima
            ),
        )

    clusters: dict[int, list[str]] = {}
    for read_id, index in read_position.items():
        candidate_column = "passes_nonvariant_qc" if "passes_nonvariant_qc" in obs else "passes_qc"
        if not bool(obs.at[read_id, candidate_column]):
            continue
        clusters.setdefault(union_find.find(index), []).append(read_id)
    duplicate = pd.Series(False, index=obs.index)
    cluster_id_series = pd.Series(-1, index=obs.index, dtype="int64")
    cluster_size_series = pd.Series(1, index=obs.index, dtype="int64")
    preferred_demux = set(map(str, cfg.duplicate_detection_demux_types_to_use))
    metric = str(cfg.duplicate_detection_keep_best_metric)
    ordered_clusters = sorted(clusters.values(), key=lambda members: min(members))
    for cluster_id, members in enumerate(ordered_clusters):
        cluster_id_series.loc[members] = cluster_id
        cluster_size_series.loc[members] = len(members)
        if len(members) == 1:
            continue
        keeper = _select_duplicate_keeper(
            obs,
            members,
            preferred_demux=preferred_demux,
            metric=metric,
        )
        duplicate.loc[[member for member in members if member != keeper]] = True

    for column, values in hamming_minima.items():
        obs[column] = values
    obs["duplicate_cluster_id"] = cluster_id_series
    obs["duplicate_cluster_size"] = cluster_size_series
    obs["is_duplicate"] = duplicate
    obs["is_duplicate_reason"] = np.where(duplicate, "sequence_cluster", "")
    obs["passes_dedup"] = obs["passes_qc"].astype(bool) & ~duplicate
    obs.reset_index(drop=True).to_parquet(obs_path, index=False)
    return obs_path


def _select_duplicate_keeper(
    obs: pd.DataFrame,
    members: list[str],
    *,
    preferred_demux: set[str],
    metric: str,
) -> str:
    """Select one deterministic keeper, preferring variant-pass candidates."""
    candidates = members
    if "passes_variant_qc" in obs:
        variant_pass = [
            member for member in candidates if bool(obs.at[member, "passes_variant_qc"])
        ]
        if variant_pass:
            candidates = variant_pass
    if "demux_type" in obs and preferred_demux:
        preferred = [
            member for member in candidates if str(obs.at[member, "demux_type"]) in preferred_demux
        ]
        if preferred:
            candidates = preferred
    if metric in obs:
        values = pd.to_numeric(obs.loc[candidates, metric], errors="coerce")
        return str(values.idxmax() if values.notna().any() else min(candidates))
    return min(candidates)


def _generate_preprocess_summary_plots_legacy(obs_path, var_path, plot_layout) -> None:
    """Generate bounded summary figures from reduced preprocessing sidecars."""
    import matplotlib.pyplot as plt

    from ..cli.stage_artifacts import register_plot_artifact

    obs = pd.read_parquet(obs_path)
    var = pd.read_parquet(var_path)

    if "read_length" in obs:
        figure, axis = plt.subplots(figsize=(7, 4))
        for label, mask, color in (
            ("pass", obs["passes_read_qc"].astype(bool), "#197278"),
            ("fail", ~obs["passes_read_qc"].astype(bool), "#d95d39"),
        ):
            values = pd.to_numeric(obs.loc[mask, "read_length"], errors="coerce").dropna()
            if not values.empty:
                axis.hist(values, bins=50, alpha=0.65, label=label, color=color)
        axis.set(xlabel="Read length", ylabel="Reads", title="Read-length QC")
        axis.legend(frameon=False)
        figure.tight_layout()
        path = plot_layout.categories["read_qc"] / "read_length_qc.png"
        figure.savefig(path, dpi=150)
        plt.close(figure)
        register_plot_artifact(
            plot_layout,
            path,
            stage="preprocess",
            category="read_qc",
            plot_type="read_length_histogram",
        )

    fraction_columns = [
        column for column in obs if column.startswith("Fraction_") and column.endswith("_modified")
    ]
    if fraction_columns:
        figure, axis = plt.subplots(figsize=(7, 4))
        for column in fraction_columns:
            values = pd.to_numeric(obs[column], errors="coerce").dropna()
            if not values.empty:
                axis.hist(values, bins=40, histtype="step", linewidth=1.5, label=column)
        axis.set(xlabel="Modified fraction", ylabel="Reads", title="Modification QC")
        axis.legend(frameon=False, fontsize=7)
        figure.tight_layout()
        path = plot_layout.categories["modification_qc"] / "modification_fractions.png"
        figure.savefig(path, dpi=150)
        plt.close(figure)
        register_plot_artifact(
            plot_layout,
            path,
            stage="preprocess",
            category="modification_qc",
            plot_type="modification_fraction_histograms",
        )

    if "duplicate_cluster_size" in obs:
        sizes = pd.to_numeric(obs["duplicate_cluster_size"], errors="coerce").dropna()
        sizes = sizes.loc[sizes >= 1]
        if not sizes.empty:
            figure, axis = plt.subplots(figsize=(7, 4))
            axis.hist(sizes, bins=min(50, max(1, int(sizes.max()))), color="#6c5b7b")
            axis.set(
                xlabel="Duplicate cluster size",
                ylabel="Reads",
                title="Duplicate-cluster distribution",
                yscale="log",
            )
            figure.tight_layout()
            path = plot_layout.categories["duplicate_qc"] / "duplicate_cluster_sizes.png"
            figure.savefig(path, dpi=150)
            plt.close(figure)
            register_plot_artifact(
                plot_layout,
                path,
                stage="preprocess",
                category="duplicate_qc",
                plot_type="duplicate_cluster_size_histogram",
            )

    for reference, reference_var in var.groupby("reference", sort=True, observed=True):
        figure, axis = plt.subplots(figsize=(8, 3.5))
        axis.plot(
            reference_var["position"],
            reference_var["valid_fraction"],
            color="#31572c",
            linewidth=0.8,
        )
        axis.set(
            xlabel="Reference position",
            ylabel="Valid read fraction",
            title=f"Coverage: {reference}",
            ylim=(0, 1.02),
        )
        figure.tight_layout()
        path = plot_layout.categories["coverage"] / f"{_component(reference)}_coverage.png"
        figure.savefig(path, dpi=150)
        plt.close(figure)
        register_plot_artifact(
            plot_layout,
            path,
            stage="preprocess",
            category="coverage",
            plot_type="valid_fraction_by_position",
            reference=str(reference),
        )


def execute_partitioned_preprocessing(
    spine_path: str | Path,
    cfg,
    output_dir: str | Path,
    *,
    tasks: Iterable[PreprocessTask] | None = None,
    publication_dir: str | Path | None = None,
    run_root: str | Path | None = None,
    refresh_experiment_spine: bool = True,
    reuse_task_artifacts_from: str | Path | None = None,
    analysis_generation_id: str | None = None,
) -> dict[str, Path]:
    """Execute planned tasks and write catalogs plus a derived spine.

    ``output_dir`` is the physical write location. ``publication_dir`` may name
    the immutable location those files will occupy after validation, allowing
    spine pointers to be final before an enclosing publisher atomically moves a
    staging directory into place.
    """
    spine_path = Path(spine_path)
    output_dir = Path(output_dir)
    publication_dir = Path(publication_dir) if publication_dir is not None else output_dir
    run_root = Path(run_root) if run_root is not None else output_dir.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    from ..cli.stage_artifacts import prepare_analysis_plot_layout

    plot_layout = prepare_analysis_plot_layout(
        output_dir,
        stage="preprocess",
        source_spine=spine_path,
    )
    spine = load_spine(spine_path)
    variant_outputs: dict[str, Path] = {}
    deamination_outputs: dict[str, Path] = {}
    from .partitioned_deamination import (
        DEAMINATION_SUBDIR,
        deamination_reporting_enabled,
        execute_partitioned_deamination,
    )
    from .variant_reporting import (
        VARIANT_REPORTING_SUBDIR,
        resolve_variant_reference_set,
        variant_candidate_positions_by_reference,
        variant_reporting_enabled,
    )

    # Order matters, and it is the reverse of what it was. Deamination
    # segmentation runs *before* variant evidence so `EGL-20a` can take variant
    # acceptance from the chemistry local to each position. The dependency is
    # acyclic because the candidate site list is derived from the references
    # alone: candidates -> deamination (excluding them) -> variant calls
    # (consuming the segments). Nothing flows backwards.
    candidate_positions: dict[str, set[int]] = {}
    if variant_reporting_enabled(cfg):
        candidate_positions = variant_candidate_positions_by_reference(spine_path, cfg)

    if deamination_reporting_enabled(cfg):
        try:
            deamination_outputs = execute_partitioned_deamination(
                spine_path,
                output_dir,
                cfg=cfg,
                excluded_positions_by_reference=candidate_positions,
            )
        except Exception:
            # Deamination evidence is diagnostic; a failure must not abort an
            # otherwise complete generation. It is logged loudly rather than
            # swallowed -- silent absence is what let `F13` and `F17` persist.
            logger.exception("Deamination evidence failed; generation still published")

    if variant_reporting_enabled(cfg):
        from .partitioned_variant import execute_partitioned_variant_evidence

        reference_set = resolve_variant_reference_set(spine_path, cfg)
        variant_outputs = execute_partitioned_variant_evidence(
            spine_path,
            [reference_set],
            output_dir / VARIANT_REPORTING_SUBDIR,
            max_workers=max(1, int(getattr(cfg, "threads", 1) or 1)),
            memory_budget_mb=max(
                1,
                int(getattr(cfg, "target_task_memory_mb", 512))
                * max(1, int(getattr(cfg, "threads", 1) or 1)),
            ),
            cfg=cfg,
            deamination_segments_path=(
                deamination_outputs.get("segments") if deamination_outputs else None
            ),
        )

    obs_sidecar = write_read_qc_sidecar(spine, cfg, output_dir / PREPROCESS_OBS_SIDECAR)
    catalog_path = output_dir / PREPROCESS_PARTITION_CATALOG
    task_catalog = output_dir / PREPROCESS_TASK_CATALOG
    if reuse_task_artifacts_from is not None:
        from ..informatics.experiment_manifest import artifact_record

        reuse_root = Path(reuse_task_artifacts_from)
        for relative in (
            PREPROCESS_STORE_SUBDIR,
            "read_index",
        ):
            shutil.copytree(reuse_root / relative, output_dir / relative, dirs_exist_ok=True)
        for relative in (PREPROCESS_TASK_CATALOG, PREPROCESS_PARTITION_CATALOG):
            shutil.copy2(reuse_root / relative, output_dir / relative)
        for relative in (
            PREPROCESS_STORE_SUBDIR,
            "read_index",
            PREPROCESS_TASK_CATALOG,
            PREPROCESS_PARTITION_CATALOG,
        ):
            source_checksum = artifact_record(
                reuse_root / relative,
                reuse_root,
                checksum=True,
            )["sha256"]
            copied_checksum = artifact_record(
                output_dir / relative,
                output_dir,
                checksum=True,
            )["sha256"]
            if source_checksum != copied_checksum:
                raise RuntimeError(f"reused preprocess artifact copy is corrupt: {relative}")
        record_frame = pd.read_parquet(catalog_path)
        records = record_frame.to_dict("records")
        logger.info(
            "Reused %d validated preprocess task result(s) from %s",
            len(records),
            reuse_root,
        )
    else:
        from ..informatics.derived_read_index import prepare_derived_read_index

        prepare_derived_read_index(output_dir)
        task_list = (
            list(tasks)
            if tasks is not None
            else plan_preprocess_tasks(
                spine,
                target_task_memory_mb=int(getattr(cfg, "target_task_memory_mb", 512)),
                spine_path=spine_path,
            )
        )
        if not task_list:
            raise RuntimeError("partitioned preprocessing has no non-empty analysis tasks")
        task_catalog = write_preprocess_task_catalog(
            task_list, output_dir / PREPROCESS_TASK_CATALOG
        )
        youden_thresholds: dict[str, pd.DataFrame] | None = None
        if str(cfg.smf_modality) == "direct" and getattr(
            cfg, "fit_position_methylation_thresholds", False
        ):
            fit_references = sorted({task.reference for task in task_list})
            logger.info(
                "Fitting Youden position thresholds for %d reference(s) before task dispatch",
                len(fit_references),
            )
            youden_thresholds = fit_direct_modality_youden_thresholds(
                spine_path, cfg, fit_references, output_dir
            )

        import functools

        from ..memory_guard import require_memory_headroom, run_tasks_parallel

        bound_worker = functools.partial(
            execute_preprocess_task, youden_thresholds=youden_thresholds
        )
        estimated_task_bytes = max(
            (task.estimated_memory_bytes for task in task_list),
            default=int(getattr(cfg, "target_task_memory_mb", 512)) * (1024**2),
        )
        records = run_tasks_parallel(
            bound_worker,
            [(spine_path, task, cfg, output_dir) for task in task_list],
            cfg=cfg,
            pool_label=f"preprocess derived-layer tasks ({len(task_list)} tasks)",
            per_item_memory_mb=estimated_task_bytes / (1024**2),
            estimator="preprocess_task_plan_peak",
        )
        record_frame = pd.DataFrame(records)
        record_frame.to_parquet(catalog_path, index=False)
    core_columns = [
        column for column in ("reference", "core_start", "core_end") if column in record_frame
    ]
    reduced_positions = (
        int(record_frame.groupby(core_columns, observed=True)["n_positions"].max().sum())
        if core_columns and not record_frame.empty
        else 0
    )
    estimated_reducer_bytes = len(spine.obs) * 4096 + reduced_positions * 2048
    from ..memory_guard import require_memory_headroom

    require_memory_headroom(
        cfg,
        estimated_memory_mb=max(1, estimated_reducer_bytes) / 1024**2,
        operation_label="preprocess reducers",
        estimator="preprocess_reducer_peak",
    )
    var_catalog = reduce_partial_coverage(
        catalog_path,
        spine,
        output_dir / PREPROCESS_VAR_CATALOG,
        minimum_valid_fraction=1 - float(cfg.position_max_nan_threshold),
    )
    obs_sidecar = reduce_read_modification_stats(catalog_path, var_catalog, obs_sidecar)
    obs_sidecar = append_modification_qc_mask(obs_sidecar, cfg)
    if deamination_outputs:
        from .partitioned_deamination import append_deamination_annotations

        obs_sidecar = append_deamination_annotations(obs_sidecar, deamination_outputs["obs"])
    if variant_outputs:
        from .variant_reporting import append_variant_reporting_annotations

        obs_sidecar = append_variant_reporting_annotations(
            obs_sidecar,
            variant_outputs["obs"],
            cfg,
        )

    # After every chimera method has had its chance to contribute a column, so
    # the union reflects what actually ran rather than what was configured.
    from .chimera_classes import append_composite_chimera_column

    composite_obs = pd.read_parquet(obs_sidecar)
    composite_obs = append_composite_chimera_column(composite_obs)
    composite_obs.to_parquet(obs_sidecar, index=False)

    derived_spine = spine.copy()
    # Stored relative to the run's output_directory (not output_dir itself), so
    # these pointers stay correct even after being copied unchanged into a later
    # stage's spine (spatial/hmm), which lives in a sibling directory -- see
    # informatics.partition_read._run_root_from_spine_path.
    derived_spine.uns["preprocess_source_spine"] = relative_uns_path(spine_path, run_root)
    derived_spine.uns["source_base_dir"] = relative_uns_path(spine_path.parent, run_root)

    def _bind_artifact_pointers(base_dir: Path) -> None:
        """Point this spine's artifact pointers at ``base_dir``.

        Called twice with different bases, and the difference is the whole
        point. ``publication_dir`` is where the artifacts will *end up*;
        ``output_dir`` is where they are *right now*, because
        ``staged_generation`` only moves the staging tree into place at
        publish. Any consumer that runs mid-execute -- ``reduce_duplicate
        _reads`` below is one -- resolves these pointers before that move, so a
        staging spine carrying publication paths points at a directory that
        does not exist yet.

        That is not hypothetical: it silently zeroed duplicate detection.
        ``_overlay_preprocess_var`` returns quietly when the var catalog is
        missing, so dedup saw no site-type or membership columns, built an
        empty comparison mask, and reported every read unique with no error
        anywhere. See `F12`.
        """
        derived_spine.uns["preprocess_store"] = relative_uns_path(
            base_dir / PREPROCESS_STORE_SUBDIR, run_root
        )
        derived_spine.uns["preprocess_catalog"] = relative_uns_path(
            base_dir / PREPROCESS_PARTITION_CATALOG, run_root
        )
        derived_spine.uns["preprocess_task_catalog"] = relative_uns_path(
            base_dir / PREPROCESS_TASK_CATALOG, run_root
        )
        derived_spine.uns["preprocess_var"] = relative_uns_path(
            base_dir / PREPROCESS_VAR_CATALOG, run_root
        )
        derived_spine.uns["preprocess_obs"] = relative_uns_path(
            base_dir / PREPROCESS_OBS_SIDECAR, run_root
        )
        derived_spine.uns["preprocess_read_index"] = relative_uns_path(
            base_dir / DERIVED_READ_INDEX_DIRNAME, run_root
        )
        derived_spine.uns["preprocess_stage_obs"] = relative_uns_path(
            base_dir / PREPROCESS_STAGE_OBS, run_root
        )
        derived_spine.uns["preprocess_plot_catalog"] = relative_uns_path(
            base_dir / "plots" / "catalog.parquet", run_root
        )
        if variant_outputs:
            for key, relative in _VARIANT_POINTER_RELATIVES.items():
                derived_spine.uns[key] = relative_uns_path(
                    base_dir / VARIANT_REPORTING_SUBDIR / relative,
                    run_root,
                )

    read_index_dir = output_dir / DERIVED_READ_INDEX_DIRNAME
    derived_spine.uns["preprocess_schema_version"] = 2
    published_layers = sorted({layer for record in records for layer in record.get("layers", [])})
    derived_spine.uns["preprocess_layer_absent_fill"] = {
        layer: float(DERIVED_LAYER_ABSENT_FILL.get(layer, np.nan)) for layer in published_layers
    }
    output_spine = output_dir / PREPROCESS_SPINE_FILENAME
    # reduce_duplicate_reads needs a real spine.h5ad on disk (materialize()/
    # load_spine() resolve partition data relative to it), but must NOT write
    # that pre-dedup snapshot to the *final* output_spine path: cli.preprocess
    # _adata's "skip if partitioned_pp_path.exists()" restart check only tests
    # existence, not whether QC/dedup actually completed. A spine.h5ad written
    # here and then left behind by a crash inside reduce_duplicate_reads (a
    # real production incident: the 260420 experiment's Hamming-distance
    # dedup pass over ~1.3M reads never finished, but its pre-dedup spine.h5ad
    # was already on disk, so every later restart silently skipped
    # preprocessing and downstream stages analyzed unfiltered, non-dedup'd
    # data with no error). Write to a staging path instead; only the fully
    # merged spine (QC + dedup columns both present) ever lands at
    # output_spine.
    staging_spine = output_dir / f"{PREPROCESS_SPINE_FILENAME}.partial"
    # Staging paths for the whole of execute. Every consumer that runs before
    # publication resolves these pointers while the artifacts are still in
    # `output_dir` -- duplicate detection just below, and the summary plots
    # further down, both materialize slices. They are rebound to
    # `publication_dir` exactly once, after the last such consumer.
    _bind_artifact_pointers(output_dir)
    safe_write_h5ad(derived_spine, staging_spine, backup=False, verbose=False)
    obs_sidecar = reduce_duplicate_reads(staging_spine, obs_sidecar, cfg)
    if variant_outputs:
        import json

        from .variant_metrics import write_variant_qc_metric_artifacts

        if analysis_generation_id is None:
            with Path(variant_outputs["generation_manifest"]).open(encoding="utf-8") as handle:
                analysis_generation_id = str(json.load(handle)["generation_id"])
        variant_outputs.update(
            write_variant_qc_metric_artifacts(
                obs_sidecar,
                output_dir / VARIANT_REPORTING_SUBDIR,
                source_generation_id=analysis_generation_id,
            )
        )
    derived_obs = pd.read_parquet(obs_sidecar).set_index("read_id")
    for column in derived_obs.columns:
        if column not in derived_spine.obs:
            derived_spine.obs[column] = derived_obs[column].reindex(derived_spine.obs_names)
    safe_write_h5ad(derived_spine, output_spine, backup=False, verbose=False)
    staging_spine.unlink(missing_ok=True)
    new_columns = [
        column for column in derived_spine.obs.columns if column not in spine.obs.columns
    ]
    stage_obs_path = write_stage_obs(
        output_dir, derived_spine.obs, columns=new_columns, filename=PREPROCESS_STAGE_OBS
    )
    # Re-write after adding the stage-obs pointer. The earlier write is needed
    # while reducers materialize against a concrete staging spine.
    safe_write_h5ad(derived_spine, output_spine, backup=False, verbose=False)
    if refresh_experiment_spine:
        write_experiment_spine(run_root)

    # Barcode contamination QC (`EGL-31`). Deliberately outside the
    # `emit_automated_plots` guard below: this is a measurement, not a picture,
    # and it is the only record of how much cross-library mis-barcoding the run
    # carries. It self-skips when the run declares no spike-in and when the
    # store predates the identity split (`F35`), so it is safe to run always.
    from .barcode_contamination_qc import write_barcode_contamination_qc

    try:
        write_barcode_contamination_qc(
            derived_spine.obs,
            output_dir,
            spike_in_references=getattr(cfg, "spike_in_references", None) or [],
        )
    except Exception:
        # A QC failure must not abort an otherwise publishable generation, but
        # it must be visible.
        logger.exception("Barcode contamination QC failed; generation still published")

    # Barcode ligation / tagging model (`BQC-02`): separates miscalls, ends
    # without a barcode and free-end tagging using the per-end evidence from
    # `BQC-01`; ligation kits only, and it self-skips on stores without that
    # evidence.
    from .barcode_tagging_model import kit_barcode_count, write_barcode_tagging_qc

    try:
        kit = getattr(cfg, "barcode_kit", None)
        write_barcode_tagging_qc(
            derived_spine.obs,
            output_dir,
            barcode_kit=kit,
            spike_in_references=getattr(cfg, "spike_in_references", None) or [],
            kit_size=kit_barcode_count(kit),
            unclassified_dropped=bool(getattr(cfg, "skip_unclassified", False)),
        )
    except KeyError as error:
        logger.info("Barcode tagging model skipped: %s", error)
    except Exception:
        logger.exception("Barcode tagging model failed; generation still published")

    # Sequence-context QC (`SCQ-01`): needs the final QC/dedup flags, so it
    # reads the finished store here. Tables always; figures with the plots.
    from .stage_context_qc import write_stage_context_qc

    try:
        context_qc_dir = write_stage_context_qc(
            output_dir,
            task_catalog,
            derived_spine.obs,
            derived_spine.uns,
            cfg,
            plot_layout=plot_layout if bool(getattr(cfg, "emit_automated_plots", True)) else None,
            workers=max(1, int(getattr(cfg, "threads", 1) or 1)),
        )
    except Exception:
        context_qc_dir = None
        logger.exception("Context QC failed; generation still published")

    if bool(getattr(cfg, "emit_automated_plots", True)):
        generate_preprocess_summary_plots(
            obs_sidecar,
            var_catalog,
            plot_layout,
            cfg=cfg,
            spine_path=output_spine,
            task_catalog=task_catalog,
            read_index=read_index_dir,
        )
        # Before the `publication_dir` rebind below, like every other consumer
        # that materializes slices (`EGL-14`): these read through the spine's
        # artifact pointers, which still describe where the files actually are.
        if bool(getattr(cfg, "plot_mismatch_clustermaps", True)):
            from .partitioned_mismatch_plots import generate_mismatch_clustermaps

            try:
                generate_mismatch_clustermaps(
                    output_spine,
                    plot_layout,
                    task_catalog,
                    read_index_dir,
                    cfg=cfg,
                )
            except Exception:
                # A plot failure must not abort an otherwise publishable
                # generation, but it must be visible -- the reason these were
                # missing for months is that nothing said so.
                logger.exception("Mismatch clustermaps failed; generation still published")

        if variant_outputs:
            from .variant_metrics import generate_variant_qc_plots

            generate_variant_qc_plots(variant_outputs["metrics"], plot_layout)

            from .partitioned_deamination_plots import generate_deamination_segment_plots
            from .partitioned_variant_plots import generate_variant_segment_plots

            try:
                generate_variant_segment_plots(
                    output_dir / VARIANT_REPORTING_SUBDIR,
                    obs_sidecar,
                    plot_layout,
                    cfg=cfg,
                )
            except Exception:
                # A plot failure must not abort a generation that is otherwise
                # complete and publishable, but it must be visible: the whole
                # reason these were missing for months is that nothing said so.
                logger.exception("Variant segment clustermaps failed; generation still published")

            if deamination_outputs:
                try:
                    generate_deamination_segment_plots(
                        output_dir / DEAMINATION_SUBDIR,
                        obs_sidecar,
                        plot_layout,
                        cfg=cfg,
                    )
                except Exception:
                    logger.exception(
                        "Deamination segment clustermaps failed; generation still published"
                    )

    # Last mid-execute consumer has run; the spine can now describe where the
    # artifacts will live rather than where they are. `_bind_generation_spine`
    # rewrites these again at publish -- this keeps the contract intact for
    # direct callers that publish some other way.
    _bind_artifact_pointers(publication_dir)
    safe_write_h5ad(derived_spine, output_spine, backup=False, verbose=False)

    manifest = sidecar_manifest_path(output_dir)
    register_sidecar(manifest, "preprocess_store", output_dir / PREPROCESS_STORE_SUBDIR)
    register_sidecar(manifest, "preprocess_catalog", catalog_path)
    register_sidecar(manifest, "preprocess_task_catalog", task_catalog)
    register_sidecar(manifest, "preprocess_read_index", read_index_dir)
    register_sidecar(manifest, "preprocess_var", var_catalog)
    if deamination_outputs:
        register_sidecar(manifest, "preprocess_deamination", output_dir / DEAMINATION_SUBDIR)
    register_sidecar(manifest, "preprocess_obs", obs_sidecar)
    register_sidecar(manifest, "preprocess_stage_obs", stage_obs_path)
    register_sidecar(manifest, "preprocess_spine", output_spine)
    register_sidecar(manifest, "preprocess_plots", plot_layout.root)
    if context_qc_dir is not None:
        register_sidecar(manifest, "preprocess_context_qc", context_qc_dir)
    register_sidecar(manifest, "preprocess_plot_catalog", plot_layout.catalog)
    if variant_outputs:
        for key, path in {
            "preprocess_variant_obs": variant_outputs["obs"],
            "preprocess_variant_read_index": variant_outputs["read_index"],
            "preprocess_variant_reference_catalog": variant_outputs["reference_catalog"],
            "preprocess_variant_generation_manifest": variant_outputs["generation_manifest"],
            "preprocess_variant_task_catalog": variant_outputs["task_catalog"],
            "preprocess_variant_task_store": variant_outputs["task_store"],
            "preprocess_variant_qc_metrics": variant_outputs["metrics"],
            "preprocess_variant_qc_summary": variant_outputs["summary_json"],
            "preprocess_variant_qc_summary_tsv": variant_outputs["summary_tsv"],
        }.items():
            register_sidecar(manifest, key, path)
    logger.info("Wrote %d partitioned preprocessing task result(s)", len(records))
    outputs = {
        "store": output_dir / PREPROCESS_STORE_SUBDIR,
        "spine": output_spine,
        "catalog": catalog_path,
        "task_catalog": task_catalog,
        "read_index": read_index_dir,
        "var": var_catalog,
        "obs": obs_sidecar,
        "stage_obs": stage_obs_path,
        "plots": plot_layout.root,
        "plot_catalog": plot_layout.catalog,
        "manifest": manifest,
    }
    outputs.update({f"variant_{key}": path for key, path in variant_outputs.items()})
    return outputs
