from __future__ import annotations

import logging
import warnings
from pathlib import Path
from typing import Any, Optional, Tuple

import anndata as ad

from smftools.constants import LOGGING_DIR, VARIANT_DIR
from smftools.logging_utils import get_logger, setup_logging

logger = get_logger(__name__)

VARIANT_DEPRECATION_MESSAGE = (
    "`smftools experiment variant` is deprecated as a standalone H5AD stage. "
    "It now requests the authoritative variant evidence, cohort metrics, and plots "
    "integrated into preprocessing. Configure `variant_analysis_mode: report` (or "
    "the explicitly thresholded `filter` mode) and use `smftools experiment preprocess`."
)


class LegacyVariantMigrationError(RuntimeError):
    """Raised when legacy retained-row data cannot produce complete variant evidence."""


def _current_generation_has_integrated_variant(output_directory: Path) -> bool:
    from ..constants import PREPROCESS_DIR
    from ..preprocessing.preprocess_generation import (
        PreprocessGenerationError,
        resolve_current_preprocess_generation,
    )
    from ..preprocessing.semantic_upgrade import (
        PREPROCESS_VARIANT_EVIDENCE_NODE,
        PREPROCESS_VARIANT_METRICS_NODE,
        PREPROCESS_VARIANT_REFERENCE_NODE,
    )

    try:
        current = resolve_current_preprocess_generation(output_directory / PREPROCESS_DIR)
    except PreprocessGenerationError:
        return False
    if current is None:
        return False
    manifest = current[1]
    complete_nodes = {
        str(result.get("analysis_id"))
        for result in manifest.get("node_results", [])
        if isinstance(result, dict) and result.get("state") == "complete"
    }
    required = {
        PREPROCESS_VARIANT_REFERENCE_NODE,
        PREPROCESS_VARIANT_EVIDENCE_NODE,
        PREPROCESS_VARIANT_METRICS_NODE,
    }
    return required.issubset(complete_nodes)


def _partitioned_raw_source(paths: Any) -> Path | None:
    from ..informatics.partition_read import load_spine

    for attribute in ("spine", "raw_spine"):
        candidate = getattr(paths, attribute, None)
        if candidate is None or not Path(candidate).is_file():
            continue
        try:
            spine = load_spine(candidate, verbose=False)
        except Exception:
            continue
        if bool(spine.uns.get("is_spine")) and bool(dict(spine.uns.get("reference_plans", {}))):
            return Path(candidate)
    return None


def _legacy_migration_error(paths: Any) -> LegacyVariantMigrationError:
    pp = Path(paths.pp)
    pp_dedup = Path(paths.pp_dedup)
    raw = Path(paths.raw)
    legacy_variant = Path(paths.variant)
    if pp_dedup != pp and pp_dedup.is_file():
        return LegacyVariantMigrationError(
            "legacy deduplicated preprocess input contains retained rows only; it cannot "
            "be represented as complete all-molecule variant evidence. Restore the original "
            "partitioned raw source and rerun preprocess with variant_analysis_mode enabled."
        )
    if pp.is_file():
        return LegacyVariantMigrationError(
            "legacy monolithic preprocess input cannot publish authoritative partitioned "
            "all-molecule variant evidence. Restore or regenerate the partitioned raw source."
        )
    if raw.is_file():
        return LegacyVariantMigrationError(
            "legacy monolithic raw H5AD input is not an authoritative partitioned variant "
            "source. Rerun `smftools experiment raw`, then preprocess with "
            "variant_analysis_mode enabled."
        )
    if legacy_variant.is_file():
        return LegacyVariantMigrationError(
            "only a legacy standalone variant H5AD is available and the original raw source "
            "is missing. It remains readable with read_legacy_variant_adata(), but cannot be "
            "upgraded to complete all-molecule evidence."
        )
    return LegacyVariantMigrationError(
        "integrated variant evidence is unavailable and the original partitioned raw source "
        "is missing; a complete upgrade cannot be reconstructed from filtered outputs."
    )


def variant_adata(
    config_path: str,
) -> Tuple[Optional[Path], Optional[Path]]:
    """Request authoritative integrated variant preprocessing for compatibility."""
    from ..preprocessing.variant_reference import normalize_legacy_variant_pair
    from .helpers import get_adata_paths, load_experiment_config
    from .preprocess_adata import preprocess_adata

    warnings.warn(VARIANT_DEPRECATION_MESSAGE, FutureWarning, stacklevel=2)
    logger.warning(VARIANT_DEPRECATION_MESSAGE)
    cfg = load_experiment_config(config_path)
    paths = get_adata_paths(cfg)
    mode = str(getattr(cfg, "variant_analysis_mode", "off")).strip().lower()
    if mode not in {"report", "filter"}:
        raise ValueError(
            "the variant compatibility command requires variant_analysis_mode='report' "
            "or the explicitly configured 'filter' mode"
        )
    if (
        normalize_legacy_variant_pair(
            getattr(cfg, "references_to_align_for_variant_annotation", [None, None])
        )
        is None
    ):
        raise ValueError(
            "integrated variant reporting requires two references_to_align_for_variant_annotation"
        )
    if (
        not _current_generation_has_integrated_variant(Path(cfg.output_directory))
        and _partitioned_raw_source(paths) is None
    ):
        raise _legacy_migration_error(paths)
    return preprocess_adata(config_path, cfg=cfg)


def read_legacy_variant_adata(path: str | Path):
    """Read a historical standalone variant H5AD without treating it as current evidence."""
    from ..readwrite import safe_read_h5ad

    warnings.warn(
        "legacy standalone variant H5ADs are retained-row snapshots, not authoritative "
        "integrated all-molecule evidence",
        FutureWarning,
        stacklevel=2,
    )
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    return safe_read_h5ad(path)


def variant_adata_core(
    adata: ad.AnnData,
    cfg,
    paths: AdataPaths,
    source_adata_path: Optional[Path] = None,
    config_path: Optional[str] = None,
) -> Tuple[ad.AnnData, Path]:
    """Run the historical standalone variant H5AD implementation.

    This remains importable for existing programmatic callers and legacy-file
    reproducibility, but the public CLI no longer dispatches to it.
    """
    import os
    import warnings
    from datetime import datetime
    from pathlib import Path

    import numpy as np
    import pandas as pd

    from ..metadata import record_smftools_metadata
    from ..plotting import (
        plot_mismatch_base_frequency_by_position,
        plot_sequence_integer_encoding_clustermaps,
        plot_variant_segment_clustermaps,
        plot_variant_segment_clustermaps_multi_obs,
    )
    from ..preprocessing import (
        append_mismatch_frequency_sites,
        append_sequence_mismatch_annotations,
        append_variant_call_layer,
        append_variant_segment_layer,
        load_sample_sheet,
    )

    # Imported directly from the submodule -- see cli/spatial_adata.py's
    # identical note for why the lazy `from ..preprocessing import X` package
    # attribute is order-dependent-fragile (empirically confirmed here too,
    # via `pytest -k variant` collecting alongside a raw qualified-submodule
    # import elsewhere first).
    from ..preprocessing.reindex_references_adata import reindex_references_adata
    from ..readwrite import make_dirs
    from .helpers import write_gz_h5ad

    # -----------------------------
    # General setup
    # -----------------------------
    date_str = datetime.today().strftime("%y%m%d")
    now = datetime.now()
    time_str = now.strftime("%H%M%S")
    log_level = getattr(logging, cfg.log_level.upper(), logging.INFO)

    output_directory = Path(cfg.output_directory)
    variant_directory = output_directory / VARIANT_DIR
    logging_directory = variant_directory / LOGGING_DIR

    make_dirs([output_directory, variant_directory])

    if cfg.emit_log_file:
        log_file = logging_directory / f"{date_str}_{time_str}_log.log"
        make_dirs([logging_directory])
    else:
        log_file = None

    setup_logging(level=log_level, log_file=log_file, reconfigure=log_file is not None)

    smf_modality = cfg.smf_modality
    if smf_modality == "conversion":
        deaminase = False
    else:
        deaminase = True

    # -----------------------------
    # Optional sample sheet metadata
    # -----------------------------
    if getattr(cfg, "sample_sheet_path", None):
        load_sample_sheet(
            adata,
            cfg.sample_sheet_path,
            mapping_key_column=cfg.sample_sheet_mapping_column,
            as_category=True,
            force_reload=cfg.force_reload_sample_sheet,
        )

    # -----------------------------
    # Optional reindexing by reference
    # -----------------------------
    reindex_references_adata(
        adata,
        reference_col=cfg.reference_column,
        offsets=getattr(cfg, "reindexing_offsets", None),
        new_col=getattr(cfg, "reindexed_var_suffix", None) or "reindexed",
        invert=getattr(cfg, "reindexing_invert", None),
    )
    if adata.uns.get("reindex_references_adata_performed", False):
        reindex_suffix = getattr(cfg, "reindexed_var_suffix", None) or "reindexed"
    else:
        reindex_suffix = None

    # ============================================================
    # 1) Reference variant position annotation
    # ============================================================
    seq1_col, seq2_col = getattr(cfg, "references_to_align_for_variant_annotation", [None, None])
    if seq1_col and seq2_col:
        append_sequence_mismatch_annotations(adata, seq1_col, seq2_col)

    ############################################### Append mismatch frequency per position ###############################################
    append_mismatch_frequency_sites(
        adata,
        ref_column=cfg.reference_column,
        mismatch_layer=cfg.mismatch_frequency_layer,
        read_span_layer=cfg.mismatch_frequency_read_span_layer,
        mismatch_frequency_range=cfg.mismatch_frequency_range,
        bypass=cfg.bypass_append_mismatch_frequency_sites,
        force_redo=cfg.force_redo_append_mismatch_frequency_sites,
    )

    # ============================================================
    # 2) Per-read variant call layer at reference mismatch sites
    # ============================================================
    if seq1_col and seq2_col:
        # For conversion SMF, derive converted column names so variant calling
        # compares read bases against the converted reference (which reads are mapped to).
        # Unconverted: "{chrom}_{strand}_strand_FASTA_base"
        # Converted:   "{chrom}_{conversion}_{strand}_{strand}_strand_FASTA_base"
        # e.g. "6B6_top_strand_FASTA_base" -> "6B6_5mC_top_top_strand_FASTA_base"
        def _find_converted_column(unconverted_col: str, var_columns) -> str | None:
            """Find the converted FASTA column corresponding to an unconverted one.

            Unconverted columns follow the pattern ``{chromosome}_{strand}_strand_FASTA_base``.
            Converted columns follow ``{chromosome}_{conversion}_{strand}_{strand}_strand_FASTA_base``
            (e.g. ``6B6_5mC_top_top_strand_FASTA_base`` for unconverted ``6B6_top_strand_FASTA_base``).
            """
            suffix = "_strand_FASTA_base"
            if not unconverted_col.endswith(suffix):
                return None
            stem = unconverted_col[: -len(suffix)]  # e.g. "6B6_top"
            # Parse strand from end of stem: "6B6_top" -> strand="top", chrom="6B6"
            for strand in ("top", "bottom"):
                if stem.endswith(f"_{strand}"):
                    chrom = stem[: -len(f"_{strand}")]
                    # Converted column: {chrom}_{conversion}_{strand}_{strand}_strand_FASTA_base
                    # The strand appears twice: once in the record name, once in the suffix.
                    prefix = f"{chrom}_"
                    end = f"_{strand}_{strand}{suffix}"
                    candidates = [
                        c
                        for c in var_columns
                        if c.startswith(prefix) and c.endswith(end) and c != unconverted_col
                    ]
                    if len(candidates) == 1:
                        return candidates[0]
                    if len(candidates) > 1:
                        logger.info(
                            "Multiple converted column candidates for '%s': %s",
                            unconverted_col,
                            candidates,
                        )
                        return candidates[0]
                    break
            return None

        seq1_conv = _find_converted_column(seq1_col, adata.var.columns)
        seq2_conv = _find_converted_column(seq2_col, adata.var.columns)
        if seq1_conv and seq2_conv:
            logger.info("Using converted columns: '%s', '%s'", seq1_conv, seq2_conv)

        append_variant_call_layer(
            adata,
            seq1_column=seq1_col,
            seq2_column=seq2_col,
            seq1_converted_column=seq1_conv,
            seq2_converted_column=seq2_conv,
            read_span_layer=cfg.mismatch_frequency_read_span_layer,
            reference_col=cfg.reference_column,
        )

        append_variant_segment_layer(
            adata,
            seq1_column=seq1_col,
            seq2_column=seq2_col,
            read_span_layer=cfg.mismatch_frequency_read_span_layer,
            reference_col=cfg.reference_column,
            min_adjacent_sites=int(getattr(cfg, "variant_chimera_min_adjacent_sites", 1) or 1),
        )

    ############################################### Plot mismatch base frequencies ###############################################
    if cfg.mismatch_frequency_layer not in adata.layers:
        logger.debug(
            "Mismatch layer '%s' not found; skipping mismatch base frequency plots.",
            cfg.mismatch_frequency_layer,
        )
    elif not adata.uns.get("mismatch_integer_encoding_map"):
        logger.debug("Mismatch encoding map not found; skipping mismatch base frequency plots.")
    else:
        mismatch_base_freq_dir = (
            variant_directory / "deduplicated" / "01_mismatch_base_frequency_plots"
        )
        if mismatch_base_freq_dir.is_dir() and not cfg.force_redo_preprocessing:
            logger.debug(
                f"{mismatch_base_freq_dir} already exists. Skipping mismatch base frequency plots."
            )
        else:
            make_dirs([mismatch_base_freq_dir])
            plot_mismatch_base_frequency_by_position(
                adata,
                sample_col=cfg.sample_name_col_for_plotting,
                reference_col=cfg.reference_column,
                mismatch_layer=cfg.mismatch_frequency_layer,
                read_span_layer=cfg.mismatch_frequency_read_span_layer,
                exclude_mod_sites=True,  # cfg.mismatch_base_frequency_exclude_mod_sites,
                mod_site_bases=cfg.mod_target_bases,
                save_path=mismatch_base_freq_dir,
                plot_zscores=True,
            )

    ############################################### Plot integer sequence encoding clustermaps ###############################################
    if "sequence_integer_encoding" not in adata.layers:
        logger.debug(
            "sequence_integer_encoding layer not found; skipping integer encoding clustermaps."
        )
    else:
        seq_clustermap_dir = (
            variant_directory / "deduplicated" / "02_sequence_integer_encoding_clustermaps"
        )
        if seq_clustermap_dir.is_dir() and not cfg.force_redo_preprocessing:
            logger.debug(
                f"{seq_clustermap_dir} already exists. Skipping sequence integer encoding clustermaps."
            )
        else:
            make_dirs([seq_clustermap_dir])
            plot_sequence_integer_encoding_clustermaps(
                adata,
                sample_col=cfg.sample_name_col_for_plotting,
                reference_col=cfg.reference_column,
                demux_types=cfg.clustermap_demux_types_to_plot,
                min_quality=None,
                min_length=None,
                min_mapped_length_to_reference_length_ratio=None,
                sort_by="none",
                max_unknown_fraction=0.5,
                save_path=seq_clustermap_dir,
                show_position_axis=True,
                n_jobs=getattr(cfg, "threads", 1) or 1,
                cfg=cfg,
                index_col_suffix=reindex_suffix,
            )

        if "mismatch_integer_encoding" in adata.layers:
            mismatch_clustermap_dir = (
                variant_directory
                / "deduplicated"
                / "03_mismatch_integer_encoding_clustermaps_no_mod_sites"
            )
            if mismatch_clustermap_dir.is_dir():
                logger.debug(
                    f"{mismatch_clustermap_dir} already exists. "
                    "Skipping mismatch clustermaps without mod sites."
                )
            else:
                make_dirs([mismatch_clustermap_dir])
                plot_sequence_integer_encoding_clustermaps(
                    adata,
                    sample_col=cfg.sample_name_col_for_plotting,
                    reference_col=cfg.reference_column,
                    demux_types=cfg.clustermap_demux_types_to_plot,
                    min_quality=None,
                    min_length=None,
                    min_mapped_length_to_reference_length_ratio=None,
                    sort_by="none",
                    max_unknown_fraction=0.5,
                    save_path=mismatch_clustermap_dir,
                    show_position_axis=True,
                    exclude_mod_sites=True,
                    mod_site_bases=cfg.mod_target_bases,
                    n_jobs=getattr(cfg, "threads", 1) or 1,
                    cfg=cfg,
                    index_col_suffix=reindex_suffix,
                )

    # ============================================================
    # 4) Variant segment clustermaps
    # ============================================================
    if seq1_col and seq2_col:
        segment_layer_name = f"{seq1_col}__{seq2_col}_variant_segments"
        if segment_layer_name in adata.layers:
            segment_dir = variant_directory / "deduplicated" / "04_variant_segment_clustermaps"
            if segment_dir.exists():
                logger.info(
                    "Variant segment clustermaps already exist at %s; skipping.",
                    segment_dir,
                )
            else:
                make_dirs([segment_dir])
                plot_variant_segment_clustermaps(
                    adata,
                    seq1_column=seq1_col,
                    seq2_column=seq2_col,
                    sample_col=cfg.sample_name_col_for_plotting,
                    reference_col=cfg.reference_column,
                    variant_segment_layer=segment_layer_name,
                    read_span_layer=cfg.mismatch_frequency_read_span_layer,
                    save_path=segment_dir,
                    ref1_marker_color=getattr(cfg, "variant_overlay_seq1_color", "white"),
                    ref2_marker_color=getattr(cfg, "variant_overlay_seq2_color", "black"),
                    marker_size=getattr(cfg, "variant_overlay_marker_size", 4.0),
                    show_position_axis=True,
                    n_jobs=getattr(cfg, "threads", 1) or 1,
                    cfg=cfg,
                    index_col_suffix=reindex_suffix,
                )

            segment_type_dir = (
                variant_directory
                / "deduplicated"
                / "05_variant_segment_clustermaps_with_mismatch_type"
            )
            if segment_type_dir.exists():
                logger.info(
                    "Variant segment mismatch-type clustermaps already exist at %s; skipping.",
                    segment_type_dir,
                )
            else:
                make_dirs([segment_type_dir])
                plot_variant_segment_clustermaps(
                    adata,
                    seq1_column=seq1_col,
                    seq2_column=seq2_col,
                    sample_col=cfg.sample_name_col_for_plotting,
                    reference_col=cfg.reference_column,
                    variant_segment_layer=segment_layer_name,
                    read_span_layer=cfg.mismatch_frequency_read_span_layer,
                    save_path=segment_type_dir,
                    ref1_marker_color=getattr(cfg, "variant_overlay_seq1_color", "white"),
                    ref2_marker_color=getattr(cfg, "variant_overlay_seq2_color", "black"),
                    marker_size=getattr(cfg, "variant_overlay_marker_size", 4.0),
                    show_position_axis=True,
                    mismatch_type_obs_col="chimeric_variant_sites_type",
                    n_jobs=getattr(cfg, "threads", 1) or 1,
                    cfg=cfg,
                    index_col_suffix=reindex_suffix,
                )

    # ============================================================
    # 4b) Variant segment clustermaps with UMI dominant-pair status
    # ============================================================
    if (
        seq1_col
        and seq2_col
        and getattr(cfg, "use_umi", False)
        and "RX_is_dominant_pair" in adata.obs.columns
        and "RX_edge_count" in adata.obs.columns
    ):
        segment_layer_name = f"{seq1_col}__{seq2_col}_variant_segments"
        if segment_layer_name in adata.layers:
            # Build a 3-state categorical column for the strip
            umi_status_col = "RX_dominant_pair_status"
            statuses = []
            for edge_count, is_dom in zip(
                adata.obs["RX_edge_count"], adata.obs["RX_is_dominant_pair"]
            ):
                if int(edge_count) == 0:
                    statuses.append("no_UMI_pair")
                elif bool(is_dom):
                    statuses.append("dominant")
                else:
                    statuses.append("not_dominant")
            adata.obs[umi_status_col] = pd.Categorical(
                statuses, categories=["dominant", "not_dominant", "no_UMI_pair"]
            )

            umi_status_colors = {
                "dominant": "#2ca02c",  # green
                "not_dominant": "#d62728",  # red
                "no_UMI_pair": "#d9d9d9",  # neutral gray
            }

            umi_segment_dir = (
                variant_directory
                / "deduplicated"
                / "06_variant_segment_clustermaps_with_umi_status"
            )
            if umi_segment_dir.exists():
                logger.info(
                    "Variant segment UMI-status clustermaps already exist at %s; skipping.",
                    umi_segment_dir,
                )
            else:
                make_dirs([umi_segment_dir])
                plot_variant_segment_clustermaps(
                    adata,
                    seq1_column=seq1_col,
                    seq2_column=seq2_col,
                    sample_col=cfg.sample_name_col_for_plotting,
                    reference_col=cfg.reference_column,
                    variant_segment_layer=segment_layer_name,
                    read_span_layer=cfg.mismatch_frequency_read_span_layer,
                    save_path=umi_segment_dir,
                    ref1_marker_color=getattr(cfg, "variant_overlay_seq1_color", "white"),
                    ref2_marker_color=getattr(cfg, "variant_overlay_seq2_color", "black"),
                    marker_size=getattr(cfg, "variant_overlay_marker_size", 4.0),
                    show_position_axis=True,
                    mismatch_type_obs_col=umi_status_col,
                    mismatch_type_colors=umi_status_colors,
                    mismatch_type_legend_prefix="RX bipartite",
                    n_jobs=getattr(cfg, "threads", 1) or 1,
                    cfg=cfg,
                    index_col_suffix=reindex_suffix,
                )

    # ============================================================
    # 4c) Variant segment clustermaps with UMI pass status
    # ============================================================
    if (
        seq1_col
        and seq2_col
        and getattr(cfg, "use_umi", False)
        and (
            ("U1_valid" in adata.obs.columns and "U2_valid" in adata.obs.columns)
            or ("U1_pass" in adata.obs.columns and "U2_pass" in adata.obs.columns)
        )
    ):
        segment_layer_name = f"{seq1_col}__{seq2_col}_variant_segments"
        if segment_layer_name in adata.layers:
            umi_pass_col = "UMI_pass_status"
            u1_status_col = "U1_valid" if "U1_valid" in adata.obs.columns else "U1_pass"
            u2_status_col = "U2_valid" if "U2_valid" in adata.obs.columns else "U2_pass"
            pass_statuses = []
            for u1_state, u2_state in zip(adata.obs[u1_status_col], adata.obs[u2_status_col]):
                u1_ok = bool(u1_state)
                u2_ok = bool(u2_state)
                if u1_ok and u2_ok:
                    pass_statuses.append("both_pass")
                elif u1_ok:
                    pass_statuses.append("U1_only")
                elif u2_ok:
                    pass_statuses.append("U2_only")
                else:
                    pass_statuses.append("neither_pass")
            adata.obs[umi_pass_col] = pd.Categorical(
                pass_statuses,
                categories=["both_pass", "U1_only", "U2_only", "neither_pass"],
            )

            umi_pass_colors = {
                "both_pass": "#2ca02c",
                "U1_only": "#1f77b4",
                "U2_only": "#ff7f0e",
                "neither_pass": "#d9d9d9",
            }

            umi_pass_dir = (
                variant_directory
                / "deduplicated"
                / "07_variant_segment_clustermaps_with_umi_pass_status"
            )
            if umi_pass_dir.exists():
                logger.info(
                    "Variant segment UMI-pass-status clustermaps already exist at %s; skipping.",
                    umi_pass_dir,
                )
            else:
                make_dirs([umi_pass_dir])
                plot_variant_segment_clustermaps(
                    adata,
                    seq1_column=seq1_col,
                    seq2_column=seq2_col,
                    sample_col=cfg.sample_name_col_for_plotting,
                    reference_col=cfg.reference_column,
                    variant_segment_layer=segment_layer_name,
                    read_span_layer=cfg.mismatch_frequency_read_span_layer,
                    save_path=umi_pass_dir,
                    ref1_marker_color=getattr(cfg, "variant_overlay_seq1_color", "white"),
                    ref2_marker_color=getattr(cfg, "variant_overlay_seq2_color", "black"),
                    marker_size=getattr(cfg, "variant_overlay_marker_size", 4.0),
                    show_position_axis=True,
                    mismatch_type_obs_col=umi_pass_col,
                    mismatch_type_colors=umi_pass_colors,
                    mismatch_type_legend_prefix="UMI content",
                    n_jobs=getattr(cfg, "threads", 1) or 1,
                    cfg=cfg,
                    index_col_suffix=reindex_suffix,
                )

    # ============================================================
    # 4d) Variant segment clustermaps with UMI cluster-duplicate status
    # ============================================================
    if (
        seq1_col
        and seq2_col
        and getattr(cfg, "use_umi", False)
        and "U1_cluster_is_duplicate" in adata.obs.columns
        and "U2_cluster_is_duplicate" in adata.obs.columns
        and "U1_cluster" in adata.obs.columns
        and "U2_cluster" in adata.obs.columns
    ):
        segment_layer_name = f"{seq1_col}__{seq2_col}_variant_segments"
        if segment_layer_name in adata.layers:
            umi_dup_col = "UMI_cluster_duplicate_status"
            dup_statuses = []
            for u1_dup, u2_dup, u1_cluster, u2_cluster in zip(
                adata.obs["U1_cluster_is_duplicate"],
                adata.obs["U2_cluster_is_duplicate"],
                adata.obs["U1_cluster"],
                adata.obs["U2_cluster"],
            ):
                has_u1_cluster = pd.notna(u1_cluster)
                has_u2_cluster = pd.notna(u2_cluster)
                if not has_u1_cluster and not has_u2_cluster:
                    dup_statuses.append("no_umi_cluster")
                    continue
                u1_is_dup = bool(u1_dup)
                u2_is_dup = bool(u2_dup)
                if u1_is_dup and u2_is_dup:
                    dup_statuses.append("both_duplicate")
                elif u1_is_dup:
                    dup_statuses.append("U1_duplicate_only")
                elif u2_is_dup:
                    dup_statuses.append("U2_duplicate_only")
                else:
                    dup_statuses.append("neither_duplicate")
            adata.obs[umi_dup_col] = pd.Categorical(
                dup_statuses,
                categories=[
                    "both_duplicate",
                    "U1_duplicate_only",
                    "U2_duplicate_only",
                    "neither_duplicate",
                    "no_umi_cluster",
                ],
            )

            umi_dup_colors = {
                "both_duplicate": "#b2182b",
                "U1_duplicate_only": "#2166ac",
                "U2_duplicate_only": "#ef8a62",
                "neither_duplicate": "#1a9850",
                "no_umi_cluster": "#d9d9d9",
            }

            umi_dup_dir = (
                variant_directory
                / "deduplicated"
                / "08_variant_segment_clustermaps_with_umi_cluster_duplicate_status"
            )
            if umi_dup_dir.exists():
                logger.info(
                    "Variant segment UMI-cluster-duplicate clustermaps already exist at %s; skipping.",
                    umi_dup_dir,
                )
            else:
                make_dirs([umi_dup_dir])
                plot_variant_segment_clustermaps(
                    adata,
                    seq1_column=seq1_col,
                    seq2_column=seq2_col,
                    sample_col=cfg.sample_name_col_for_plotting,
                    reference_col=cfg.reference_column,
                    variant_segment_layer=segment_layer_name,
                    read_span_layer=cfg.mismatch_frequency_read_span_layer,
                    save_path=umi_dup_dir,
                    ref1_marker_color=getattr(cfg, "variant_overlay_seq1_color", "white"),
                    ref2_marker_color=getattr(cfg, "variant_overlay_seq2_color", "black"),
                    marker_size=getattr(cfg, "variant_overlay_marker_size", 4.0),
                    show_position_axis=True,
                    mismatch_type_obs_col=umi_dup_col,
                    mismatch_type_colors=umi_dup_colors,
                    mismatch_type_legend_prefix="UMI cluster duplicate",
                    n_jobs=getattr(cfg, "threads", 1) or 1,
                    cfg=cfg,
                    index_col_suffix=reindex_suffix,
                )

    # ============================================================
    # 4e) Variant segment clustermaps with multiple UMI annotation strips
    # ============================================================
    if (
        seq1_col
        and seq2_col
        and "UMI_pass_status" in adata.obs.columns
        and "UMI_cluster_duplicate_status" in adata.obs.columns
    ):
        segment_layer_name = f"{seq1_col}__{seq2_col}_variant_segments"
        if segment_layer_name in adata.layers:
            multi_obs_dir = (
                variant_directory
                / "deduplicated"
                / "09_variant_segment_clustermaps_with_multi_umi_obs"
            )
            if multi_obs_dir.exists():
                logger.info(
                    "Variant segment multi-UMI-obs clustermaps already exist at %s; skipping.",
                    multi_obs_dir,
                )
            else:
                make_dirs([multi_obs_dir])
                plot_variant_segment_clustermaps_multi_obs(
                    adata,
                    seq1_column=seq1_col,
                    seq2_column=seq2_col,
                    sample_col=cfg.sample_name_col_for_plotting,
                    reference_col=cfg.reference_column,
                    variant_segment_layer=segment_layer_name,
                    read_span_layer=cfg.mismatch_frequency_read_span_layer,
                    save_path=multi_obs_dir,
                    ref1_marker_color=getattr(cfg, "variant_overlay_seq1_color", "white"),
                    ref2_marker_color=getattr(cfg, "variant_overlay_seq2_color", "black"),
                    marker_size=getattr(cfg, "variant_overlay_marker_size", 4.0),
                    show_position_axis=True,
                    annotation_specs=[
                        {
                            "obs_col": "UMI_pass_status",
                            "colors": {
                                "both_pass": "#2ca02c",
                                "U1_only": "#1f77b4",
                                "U2_only": "#ff7f0e",
                                "neither_pass": "#d9d9d9",
                            },
                            "legend_prefix": "UMI content",
                            "strip_title": "UMI Pass",
                        },
                        {
                            "obs_col": "UMI_cluster_duplicate_status",
                            "colors": {
                                "both_duplicate": "#b2182b",
                                "U1_duplicate_only": "#2166ac",
                                "U2_duplicate_only": "#ef8a62",
                                "neither_duplicate": "#1a9850",
                                "no_umi_cluster": "#d9d9d9",
                            },
                            "legend_prefix": "UMI cluster duplicate",
                            "strip_title": "UMI Dup",
                        },
                    ],
                    n_jobs=getattr(cfg, "threads", 1) or 1,
                    cfg=cfg,
                    index_col_suffix=reindex_suffix,
                )

    # ============================================================
    # 5) Save AnnData
    # ============================================================
    if not paths.variant.exists():
        logger.info("Saving variant AnnData")
        record_smftools_metadata(
            adata,
            step_name="variant",
            cfg=cfg,
            config_path=config_path,
            input_paths=[source_adata_path] if source_adata_path else None,
            output_path=paths.variant,
        )
        write_gz_h5ad(adata, paths.variant)

    return adata, paths.variant
