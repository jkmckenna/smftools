from __future__ import annotations

import gc
from pathlib import Path
from typing import Any, Mapping, Optional, Tuple

import anndata as ad

from smftools.constants import (
    BASE_QUALITY_SCORES,
    DEMUX_TYPE,
    MISMATCH_INTEGER_ENCODING,
    PARTITIONED_STAGE_NONEMPTY_DIRECTORIES,
    PARTITIONED_STAGE_REQUIRED_ARTIFACTS,
    PREPROCESS_DIR,
    READ_SPAN_MASK,
    SEQUENCE_INTEGER_ENCODING,
)
from smftools.logging_utils import get_logger, mark_stage_outcome, stage_logging_lifecycle
from smftools.perf_log import measured_substep

logger = get_logger(__name__)


@stage_logging_lifecycle
def preprocess_adata(
    config_path: str,
    *,
    cfg=None,
    lineage_generations: Mapping[str, str] | None = None,
    lineage_provenance: Mapping[str, Any] | None = None,
) -> Tuple[Optional[Path], Optional[Path]]:
    """
    CLI-facing wrapper for preprocessing.

    ``lineage_generations`` pins which generation each upstream stage resolves,
    and ``lineage_provenance`` marks the published result as a re-basecalled
    descendant. Together they let a lineage preprocess its own descendant raw
    generation while ``current.json`` keeps answering for everyone else.

    Called by: `smftools experiment preprocess <config_path>`

    - Resolve a raw spine/AnnData or a later-stage AnnData.
    - Determine which AnnData stages exist (raw, pp, pp_dedup, spatial, hmm).
    - Respect cfg flags (force_redo_preprocessing, force_redo_flag_duplicate_reads).
    - Decide what starting AnnData to load (or whether to early-return).
    - Call `preprocess_adata_core(...)` when appropriate.

    Returns
    -------
    pp_adata_path : Path | None
        Path to preprocessed AnnData.
    pp_dedup_adata_path : Path | None
        Path to preprocessed, duplicate-removed AnnData.
    """
    from ..logging_utils import setup_stage_logging
    from ..readwrite import safe_read_h5ad
    from .helpers import (
        get_adata_paths,
        load_experiment_config,
        partitioned_stage_is_complete,
        publish_stage_outputs,
        stage_lifecycle,
    )

    # 1) Ensure config is loaded and at least *some* AnnData stage exists
    cfg = load_experiment_config(config_path) if cfg is None else cfg

    # Configure logging once, before any branch below (skip / partitioned / legacy)
    # might return without ever reaching preprocess_adata_core.
    if getattr(cfg, "output_directory", None) is not None:
        setup_stage_logging(cfg, Path(cfg.output_directory) / PREPROCESS_DIR)

    # 2) Compute canonical paths. Only a lineage run passes a pin, so the
    # ordinary call is unchanged for every other caller and test double.
    paths = (
        get_adata_paths(cfg, lineage_generations=lineage_generations)
        if lineage_generations
        else get_adata_paths(cfg)
    )
    raw_path = paths.raw
    pp_path = paths.pp
    pp_dedup_path = paths.pp_dedup

    raw_exists = raw_path.exists()
    dense_spine_exists = bool(paths.spine and paths.spine.exists())
    raw_spine_exists = bool(paths.raw_spine and paths.raw_spine.exists())
    pp_exists = pp_path.exists()
    pp_dedup_exists = pp_dedup_path.exists()
    partitioned_pp_path = (
        Path(cfg.output_directory) / PREPROCESS_DIR / "spine.h5ad"
        if getattr(cfg, "output_directory", None) is not None
        else None
    )

    def _use_partitioned(source_path: Path) -> bool:
        mode = str(getattr(cfg, "preprocess_execution_mode", "auto")).lower()
        if mode not in {"auto", "legacy", "partitioned"}:
            raise ValueError("preprocess_execution_mode must be auto, legacy, or partitioned")
        if mode == "legacy":
            return False
        if mode == "partitioned":
            return True
        if source_path not in {paths.spine, paths.raw_spine}:
            return False
        try:
            from ..informatics.partition_read import load_spine

            spine = load_spine(source_path)
        except Exception:
            return False
        plans = spine.uns.get("reference_plans", {})
        return bool(dict(plans))

    def _run_partitioned(source_path: Path):
        from ..perf_log import perf_substep
        from ..preprocessing.preprocess_generation import (
            publish_preprocess_generation,
        )

        output_dir = Path(cfg.output_directory) / PREPROCESS_DIR
        # Only a lineage run publishes a non-selected descendant, so the
        # ordinary call keeps its existing signature.
        lineage_kwargs = (
            {"lineage_provenance": lineage_provenance, "select_current": False}
            if lineage_provenance is not None
            else {}
        )
        with stage_lifecycle(cfg, "preprocess", source_path) as lifecycle:
            with perf_substep("partitioned_preprocess"):
                outputs = publish_preprocess_generation(
                    source_path,
                    cfg,
                    output_dir,
                    **lineage_kwargs,
                )
            publish_stage_outputs(
                lifecycle,
                outputs,
                required=PARTITIONED_STAGE_REQUIRED_ARTIFACTS["preprocess"],
                schema_versions={"preprocess": 2, "derived_read_index": 1},
                nonempty_directory_keys=PARTITIONED_STAGE_NONEMPTY_DIRECTORIES["preprocess"],
                task_count=int(outputs["task_count"]),
                extra={"generation_id": str(outputs["generation_id"])},
            )
        return outputs["spine"], None

    # Helper: read from disk
    def _load(path: Path):
        if path in {paths.spine, paths.raw_spine}:
            from ..informatics.partition_read import materialize

            return materialize(path)
        adata, _ = safe_read_h5ad(path)
        return adata

    def _raw_source() -> Path | None:
        if dense_spine_exists:
            return paths.spine
        if raw_spine_exists:
            return paths.raw_spine
        if raw_exists:
            return raw_path
        return None

    # -----------------------------
    # Case A: full redo of preprocessing
    # -----------------------------
    if getattr(cfg, "force_redo_preprocessing", False):
        logger.info("Forcing full redo of preprocessing workflow.")
        if pp_exists:
            adata = _load(pp_path)
            source_path = pp_path
        elif (source_path := _raw_source()) is not None:
            if _use_partitioned(source_path):
                return _run_partitioned(source_path)
            adata = _load(source_path)
        else:
            logger.error("Cannot redo preprocessing: no AnnData available at any stage.")
            mark_stage_outcome("failed", reason="no AnnData available for preprocessing")
            return (None, None)

        return preprocess_adata_core(
            adata=adata,
            cfg=cfg,
            pp_adata_path=pp_path,
            pp_dup_rem_adata_path=pp_dedup_path,
            source_adata_path=source_path,
            config_path=config_path,
        )

    # -----------------------------
    # Case B: redo duplicate detection only
    # -----------------------------
    if getattr(cfg, "force_redo_flag_duplicate_reads", False):
        logger.info(
            "Forcing redo of duplicate detection workflow, starting from the preprocessed AnnData "
            "if available. Otherwise, will use the raw AnnData."
        )
        if pp_exists:
            adata = _load(pp_path)
            source_path = pp_path
        elif (source_path := _raw_source()) is not None:
            if _use_partitioned(source_path):
                return _run_partitioned(source_path)
            adata = _load(source_path)
        else:
            logger.error(
                "Cannot redo duplicate detection: no compatible AnnData available "
                "(need at least raw or preprocessed)."
            )
            mark_stage_outcome("failed", reason="no AnnData available for duplicate detection")
            return (None, None)

        return preprocess_adata_core(
            adata=adata,
            cfg=cfg,
            pp_adata_path=pp_path,
            pp_dup_rem_adata_path=pp_dedup_path,
            source_adata_path=source_path,
            config_path=config_path,
        )

    # -----------------------------
    # Case C: normal behavior (no explicit redo flags)
    # -----------------------------

    if partitioned_pp_path is not None and partitioned_pp_path.exists():
        from ..pipeline import PlanState
        from ..preprocessing.preprocess_generation import (
            resolve_current_preprocess_generation,
        )
        from ..preprocessing.semantic_upgrade import (
            plan_preprocess_upgrade,
            preprocess_force_targets,
        )

        current_generation = resolve_current_preprocess_generation(partitioned_pp_path.parent)
        source_path = _raw_source()
        semantic_plan = (
            plan_preprocess_upgrade(
                source_path,
                cfg,
                partitioned_pp_path.parent,
                current_generation=current_generation,
                force_targets=preprocess_force_targets(cfg),
            )
            if current_generation is not None and source_path is not None
            else None
        )
        semantic_reuse = semantic_plan is None or all(
            decision.state is PlanState.COMPATIBLE for decision in semantic_plan.decisions
        )
        if current_generation is None:
            logger.warning(
                "Partitioned preprocessing spine uses the legacy in-place schema; "
                "recomputing it as an immutable generation: %s",
                partitioned_pp_path,
            )
        elif not semantic_reuse or not partitioned_stage_is_complete(
            cfg,
            "preprocess",
            required=PARTITIONED_STAGE_REQUIRED_ARTIFACTS["preprocess"],
            source_path=_raw_source(),
            extra_matches={"generation_id": current_generation[1]["generation_id"]},
        ):
            logger.warning(
                "Partitioned preprocessing generation requires a semantic upgrade or lacks a "
                "compatible complete stage record; re-running preprocessing: %s",
                current_generation[0],
            )
        else:
            logger.info(
                "Skipping preprocessing. Current immutable generation found: %s",
                current_generation[0],
            )
            mark_stage_outcome(
                "skipped", reason="compatible preprocess generation is already current"
            )
            return partitioned_pp_path, None

    # If pp_dedup exists, just return paths (no recomputation)
    if pp_dedup_exists:
        logger.info(
            f"Skipping preprocessing. Preprocessed deduplicated AnnData found: {pp_dedup_path}"
        )
        mark_stage_outcome("skipped", reason="legacy preprocess output already exists")
        return (pp_path, pp_dedup_path)

    # If pp exists but pp_dedup does not, load pp and run core
    if pp_exists:
        logger.info(f"Preprocessed AnnData found: {pp_path}")
        adata = _load(pp_path)
        source_path = pp_path
        return preprocess_adata_core(
            adata=adata,
            cfg=cfg,
            pp_adata_path=pp_path,
            pp_dup_rem_adata_path=pp_dedup_path,
            source_adata_path=source_path,
            config_path=config_path,
        )

    # Otherwise, fall back to raw (if available)
    if (source_path := _raw_source()) is not None:
        if _use_partitioned(source_path):
            return _run_partitioned(source_path)
        adata = _load(source_path)
        return preprocess_adata_core(
            adata=adata,
            cfg=cfg,
            pp_adata_path=pp_path,
            pp_dup_rem_adata_path=pp_dedup_path,
            source_adata_path=source_path,
            config_path=config_path,
        )

    logger.error("No AnnData available at any stage for preprocessing.")
    mark_stage_outcome("failed", reason="no AnnData available for preprocessing")
    return (None, None)


@measured_substep("legacy_preprocess")
def preprocess_adata_core(
    adata: ad.AnnData,
    cfg,
    pp_adata_path: Path,
    pp_dup_rem_adata_path: Path,
    source_adata_path: Optional[Path] = None,
    config_path: Optional[str] = None,
) -> Tuple[Optional[Path], Optional[Path]]:
    """
    Core preprocessing pipeline.

    Assumes:

    - `adata` is an AnnData object at some stage (raw/pp/etc.) to start preprocessing from.
    - `cfg` is the ExperimentConfig containing all thresholds & options.
    - `pp_adata_path` and `pp_dup_rem_adata_path` are the target output paths for
      preprocessed and preprocessed+deduplicated AnnData.

    Returns
    -------
    pp_adata_path : Path
        Path where the preprocessed AnnData was written.
    pp_dup_rem_adata_path : Path
        Path where the deduplicated AnnData was written.
    """
    from pathlib import Path

    from ..metadata import record_smftools_metadata
    from ..plotting import (
        plot_read_qc_histograms,
        plot_read_span_quality_clustermaps,
    )
    from ..preprocessing import (
        append_base_context,
        append_binary_layer_by_base_context,
        binarize_adata,
        binarize_on_Youden,
        calculate_complexity_II,
        calculate_coverage,
        calculate_position_Youden,
        calculate_read_modification_stats,
        clean_NaN,
        filter_reads_on_cigar_indels,
        filter_reads_on_length_quality_mapping,
        filter_reads_on_modification_thresholds,
        flag_duplicate_reads,
        invert_adata,
        label_deaminase_pcr_chimeras,
        load_sample_sheet,
        preprocess_umi_annotations,
        reindex_references_adata,
    )
    from ..readwrite import make_dirs
    from .helpers import write_gz_h5ad

    ################################### 1) Load existing  ###################################
    # Logging is configured once by the preprocess_adata() wrapper before dispatch,
    # covering both this (legacy) path and the partitioned executor path.

    # General config variable init - Necessary user passed inputs
    smf_modality = cfg.smf_modality  # needed for specifying if the data is conversion SMF or direct methylation detection SMF. Or deaminase smf Necessary.
    output_directory = Path(
        cfg.output_directory
    )  # Path to the output directory to make for the analysis. Necessary.
    preprocess_directory = output_directory / PREPROCESS_DIR

    make_dirs([output_directory, preprocess_directory])

    ######### Begin Preprocessing #########

    # Drop heavy layers not needed during preprocessing to reduce peak memory.
    # They will be re-attached from the source file before saving.
    _dropped_layers = []
    for _layer_name in (SEQUENCE_INTEGER_ENCODING, MISMATCH_INTEGER_ENCODING):
        if _layer_name in adata.layers:
            del adata.layers[_layer_name]
            _dropped_layers.append(_layer_name)
    if _dropped_layers:
        logger.info("Temporarily dropped layers for memory: %s", _dropped_layers)
        gc.collect()

    ## Load sample sheet metadata based on barcode mapping ##
    if getattr(cfg, "sample_sheet_path", None):
        load_sample_sheet(
            adata,
            cfg.sample_sheet_path,
            mapping_key_column=cfg.sample_sheet_mapping_column,
            as_category=True,
            force_reload=cfg.force_reload_sample_sheet,
        )
    else:
        pass

    # Optional UMI preprocessing section
    if getattr(cfg, "use_umi", False):
        preprocess_umi_annotations(
            adata,
            umi_cols=("U1", "U2"),
            expected_length=getattr(cfg, "umi_length", None),
            min_entropy=float(cfg.umi_min_entropy),
            cluster_max_edit_distance=int(cfg.umi_cluster_max_edit_distance),
            cluster_directional=True,
            sample_col=str(
                getattr(cfg, "sample_sheet_mapping_column", "Experiment_name_and_barcode")
            ),
            reference_col=str(getattr(cfg, "reference_column", "Reference_strand")),
        )
        # UMI bipartite graph analysis (obs annotations)
        from ..preprocessing import analyze_umi_bipartite_graph

        _umi_sample_col = str(
            getattr(cfg, "sample_sheet_mapping_column", "Experiment_name_and_barcode")
        )
        _umi_reference_col = str(getattr(cfg, "reference_column", "Reference_strand"))
        analyze_umi_bipartite_graph(
            adata,
            umi_cols=("U1", "U2"),
            sample_col=_umi_sample_col,
            reference_col=_umi_reference_col,
        )

        # UMI bipartite fidelity scatter plots
        import pandas as pd

        from ..plotting import plot_umi_bipartite_summary

        pp_umi_bipartite_dir = preprocess_directory / "01B_UMI_bipartite_analysis"
        if pp_umi_bipartite_dir.is_dir() and not cfg.force_redo_preprocessing:
            logger.debug(f"{pp_umi_bipartite_dir} already exists. Skipping UMI bipartite plots.")
        else:
            make_dirs([pp_umi_bipartite_dir])
            bipartite_stats = adata.uns.get("umi_bipartite_stats", {})
            for group_label, stats in bipartite_stats.items():
                cm = pd.DataFrame(
                    stats["count_matrix"]["data"],
                    index=stats["count_matrix"]["index"],
                    columns=stats["count_matrix"]["columns"],
                )
                parts = group_label.split("__", 1)
                sample_name = parts[0] if len(parts) > 0 else "all"
                reference_name = parts[1] if len(parts) > 1 else "all"
                save_path = (
                    pp_umi_bipartite_dir / f"{reference_name}__{sample_name}__umi_bipartite.png"
                )
                plot_umi_bipartite_summary(
                    count_matrix=cm,
                    sample_name=sample_name,
                    reference_name=reference_name,
                    save_path=save_path,
                )
    else:
        logger.debug("UMI preprocessing skipped (use_umi=False).")

    # Adding read length, read quality, reference length, mapped_length, and mapping quality metadata to adata object.
    pp_length_qc_dir = preprocess_directory / "01_Read_length_and_quality_QC_metrics"

    if pp_length_qc_dir.is_dir() and not cfg.force_redo_preprocessing:
        logger.debug(f"{pp_length_qc_dir} already exists. Skipping read level QC plotting.")
    else:
        make_dirs([preprocess_directory, pp_length_qc_dir])
        plot_read_qc_histograms(
            adata,
            pp_length_qc_dir,
            cfg.obs_to_plot_pp_qc,
            sample_key=cfg.sample_name_col_for_plotting,
            rows_per_fig=cfg.rows_per_qc_histogram_grid,
        )

    # Filter on read length, read quality, reference length, mapped_length, and mapping quality metadata.
    print(adata.shape)
    adata = filter_reads_on_length_quality_mapping(
        adata,
        filter_on_coordinates=cfg.read_coord_filter,
        read_length=cfg.read_len_filter_thresholds,
        mapped_length=cfg.mapped_len_filter_thresholds,
        length_ratio=cfg.read_len_to_ref_ratio_filter_thresholds,
        mapped_length_ratio=cfg.mapped_len_to_ref_ratio_filter_thresholds,
        mapped_to_read_ratio=cfg.mapped_len_to_read_len_ratio_filter_thresholds,
        read_quality=cfg.read_quality_filter_thresholds,
        mapping_quality=cfg.read_mapping_quality_filter_thresholds,
        bypass=None,
        force_redo=None,
    )
    print(adata.shape)

    # Filter reads with large internal insertions/deletions (from the alignment CIGAR).
    adata = filter_reads_on_cigar_indels(
        adata,
        max_insertion_length=cfg.max_internal_insertion_length,
        max_deletion_length=cfg.max_internal_deletion_length,
        bypass=cfg.bypass_filter_reads_on_cigar_indels,
        force_redo=cfg.force_redo_filter_reads_on_cigar_indels,
    )
    print(adata.shape)

    pp_length_qc_dir = preprocess_directory / "02_Read_length_and_quality_QC_metrics_post_filtering"

    if pp_length_qc_dir.is_dir() and not cfg.force_redo_preprocessing:
        logger.debug(f"{pp_length_qc_dir} already exists. Skipping read level QC plotting.")
    else:
        make_dirs([preprocess_directory, pp_length_qc_dir])
        plot_read_qc_histograms(
            adata,
            pp_length_qc_dir,
            cfg.obs_to_plot_pp_qc,
            sample_key=cfg.sample_name_col_for_plotting,
            rows_per_fig=cfg.rows_per_qc_histogram_grid,
        )

    ############## Binarize direct modcall data and store in new layer. Clean nans and store as new layers with various nan replacement strategies ##########
    if smf_modality == "direct":
        native = True
        if cfg.fit_position_methylation_thresholds:
            pp_Youden_dir = preprocess_directory / "02B_Position_wide_Youden_threshold_performance"
            make_dirs([pp_Youden_dir])
            # Calculate positional methylation thresholds for mod calls
            calculate_position_Youden(
                adata,
                positive_control_sample=cfg.positive_control_sample_methylation_fitting,
                negative_control_sample=cfg.negative_control_sample_methylation_fitting,
                J_threshold=cfg.fit_j_threshold,
                ref_column=cfg.reference_column,
                sample_column=cfg.sample_column,
                infer_on_percentile=cfg.infer_on_percentile_sample_methylation_fitting,
                inference_variable=cfg.inference_variable_sample_methylation_fitting,
                save=True,
                output_directory=pp_Youden_dir,
            )
            # binarize the modcalls based on the determined thresholds
            binarize_on_Youden(
                adata,
                ref_column=cfg.reference_column,
                output_layer_name=cfg.output_binary_layer_name,
            )
        else:
            binarize_adata(
                adata,
                source="X",
                target_layer=cfg.output_binary_layer_name,
                threshold=cfg.binarize_on_fixed_methlyation_threshold,
            )

        clean_NaN(
            adata,
            layer=cfg.output_binary_layer_name,
            bypass=cfg.bypass_clean_nan,
            force_redo=cfg.force_redo_clean_nan,
            layers_to_build=getattr(cfg, "clean_nan_layers", None),
        )
    else:
        native = False
        clean_NaN(
            adata,
            bypass=cfg.bypass_clean_nan,
            force_redo=cfg.force_redo_clean_nan,
            layers_to_build=getattr(cfg, "clean_nan_layers", None),
        )

    ############### Calculate positional coverage by reference set in dataset ###############
    calculate_coverage(
        adata,
        ref_column=cfg.reference_column,
        position_nan_threshold=1 - cfg.position_max_nan_threshold,
        smf_modality=smf_modality,
        target_layer=cfg.output_binary_layer_name,
    )

    ############### Add base context to each position for each Reference_strand and calculate read level methylation/deamination stats ###############
    append_base_context(
        adata,
        ref_column=cfg.reference_column,
        use_consensus=False,
        native=native,
        mod_target_bases=cfg.mod_target_bases,
        bypass=cfg.bypass_append_base_context,
        force_redo=cfg.force_redo_append_base_context,
    )

    ############### Calculate read methylation/deamination statistics for specific base contexts defined by append_base_context ###############
    calculate_read_modification_stats(
        adata,
        cfg.reference_column,
        cfg.sample_column,
        cfg.mod_target_bases,
        bypass=cfg.bypass_calculate_read_modification_stats,
        force_redo=cfg.force_redo_calculate_read_modification_stats,
        smf_modality=cfg.smf_modality,
    )

    ### Make a dir for outputting sample level read modification metrics before filtering ###
    pp_meth_qc_dir = preprocess_directory / "03_read_modification_QC_metrics"

    if pp_meth_qc_dir.is_dir() and not cfg.force_redo_preprocessing:
        logger.debug(
            f"{pp_meth_qc_dir} already exists. Skipping read level methylation QC plotting."
        )
    else:
        make_dirs([preprocess_directory, pp_meth_qc_dir])
        obs_to_plot = ["Raw_modification_signal"]
        if any(base in cfg.mod_target_bases for base in ["GpC", "CpG", "C"]):
            obs_to_plot += [
                "Fraction_GpC_site_modified",
                "Fraction_CpG_site_modified",
                "Fraction_other_C_site_modified",
                "Fraction_C_site_modified",
            ]
        if "A" in cfg.mod_target_bases:
            obs_to_plot += ["Fraction_A_site_modified"]
        plot_read_qc_histograms(
            adata,
            pp_meth_qc_dir,
            obs_to_plot,
            sample_key=cfg.sample_name_col_for_plotting,
            rows_per_fig=cfg.rows_per_qc_histogram_grid,
        )

    ##### Optionally filter reads on modification metrics
    adata = filter_reads_on_modification_thresholds(
        adata,
        smf_modality=smf_modality,
        mod_target_bases=cfg.mod_target_bases,
        gpc_thresholds=cfg.read_mod_filtering_gpc_thresholds,
        cpg_thresholds=cfg.read_mod_filtering_cpg_thresholds,
        any_c_thresholds=cfg.read_mod_filtering_c_thresholds,
        a_thresholds=cfg.read_mod_filtering_a_thresholds,
        use_other_c_as_background=cfg.read_mod_filtering_use_other_c_as_background,
        min_valid_fraction_positions_in_read_vs_ref=cfg.min_valid_fraction_positions_in_read_vs_ref,
        bypass=cfg.bypass_filter_reads_on_modification_thresholds,
        force_redo=cfg.force_redo_filter_reads_on_modification_thresholds,
    )

    pp_meth_qc_dir = preprocess_directory / "04_read_modification_QC_metrics_post_filtering"

    if pp_meth_qc_dir.is_dir() and not cfg.force_redo_preprocessing:
        logger.debug(
            f"{pp_meth_qc_dir} already exists. Skipping read level methylation QC plotting."
        )
    else:
        make_dirs([preprocess_directory, pp_meth_qc_dir])
        obs_to_plot = ["Raw_modification_signal"]
        if any(base in cfg.mod_target_bases for base in ["GpC", "CpG", "C"]):
            obs_to_plot += [
                "Fraction_GpC_site_modified",
                "Fraction_CpG_site_modified",
                "Fraction_other_C_site_modified",
                "Fraction_C_site_modified",
            ]
        if "A" in cfg.mod_target_bases:
            obs_to_plot += ["Fraction_A_site_modified"]
        plot_read_qc_histograms(
            adata,
            pp_meth_qc_dir,
            obs_to_plot,
            sample_key=cfg.sample_name_col_for_plotting,
            rows_per_fig=cfg.rows_per_qc_histogram_grid,
        )

    ############### Calculate final positional coverage by reference set in dataset after filtering reads ###############
    calculate_coverage(
        adata,
        ref_column=cfg.reference_column,
        position_nan_threshold=1 - cfg.position_max_nan_threshold,
        smf_modality=smf_modality,
        target_layer=cfg.output_binary_layer_name,
        force_redo=True,
    )

    ############### Add base context to each position for each Reference_strand and calculate read level methylation/deamination stats after filtering reads ###############
    # Additionally, store base_context level binary modification arrays in adata.obsm
    append_base_context(
        adata,
        ref_column=cfg.reference_column,
        use_consensus=False,
        native=native,
        mod_target_bases=cfg.mod_target_bases,
        bypass=cfg.bypass_append_base_context,
        force_redo=True,
    )

    # Add site type binary modification layers for valid coverage sites
    adata = append_binary_layer_by_base_context(
        adata,
        cfg.reference_column,
        smf_modality,
        bypass=cfg.bypass_append_binary_layer_by_base_context,
        force_redo=cfg.force_redo_append_binary_layer_by_base_context,
        from_valid_sites_only=True,
    )

    gc.collect()

    ############### Label deaminase PCR chimeras (C->T <-> G->A strand switch) ###############
    if smf_modality == "deaminase":
        adata = label_deaminase_pcr_chimeras(
            adata,
            min_events_per_span=cfg.deaminase_chimera_min_events_per_span,
            min_segment_purity=cfg.deaminase_chimera_min_segment_purity,
            max_single_strand_fraction=cfg.deaminase_chimera_max_single_strand_fraction,
            bypass=cfg.bypass_label_deaminase_pcr_chimeras,
        )

    ############### Duplicate detection for conversion/deamination SMF ###############
    if smf_modality != "direct":
        references = adata.obs[cfg.reference_column].cat.categories

        var_filters_sets = []
        for ref in references:
            for site_type in cfg.duplicate_detection_site_types:
                var_filters_sets += [[f"{ref}_{site_type}_site", f"position_in_{ref}"]]

        pp_dup_qc_dir = preprocess_directory / "05_read_duplication_QC_metrics"

        make_dirs([pp_dup_qc_dir])

        # Flag duplicate reads and plot duplicate detection QC
        adata_unique, adata = flag_duplicate_reads(
            adata,
            var_filters_sets,
            distance_threshold=cfg.duplicate_detection_distance_threshold,
            obs_reference_col=cfg.reference_column,
            sample_col=cfg.sample_name_col_for_plotting,
            output_directory=pp_dup_qc_dir,
            metric_keys=cfg.hamming_vs_metric_keys,
            keep_best_metric=cfg.duplicate_detection_keep_best_metric,
            bypass=cfg.bypass_flag_duplicate_reads,
            force_redo=cfg.force_redo_flag_duplicate_reads,
            window_size=cfg.duplicate_detection_window_size_for_hamming_neighbors,
            min_overlap_positions=cfg.duplicate_detection_min_overlapping_positions,
            do_pca=cfg.duplicate_detection_do_pca,
            pca_n_components=50,
            pca_center=True,
            do_hierarchical=cfg.duplicate_detection_do_hierarchical,
            hierarchical_linkage=cfg.duplicate_detection_hierarchical_linkage,
            hierarchical_metric="euclidean",
            hierarchical_window=cfg.duplicate_detection_window_size_for_hamming_neighbors,
            demux_types=cfg.duplicate_detection_demux_types_to_use,
            demux_col=DEMUX_TYPE,
            n_jobs=cfg.threads or 1,
        )

        # Use the flagged duplicate read groups and perform complexity analysis
        complexity_outs = pp_dup_qc_dir / "sample_complexity_analyses"
        make_dirs([complexity_outs])
        calculate_complexity_II(
            adata=adata,
            output_directory=complexity_outs,
            sample_col=cfg.sample_name_col_for_plotting,
            ref_col=cfg.reference_column,
            cluster_col="sequence__merged_cluster_id",
            plot=True,
            save_plot=True,  # set False to display instead
            n_boot=30,
            n_depths=12,
            random_state=42,
            csv_summary=True,
            bypass=cfg.bypass_complexity_analysis,
            force_redo=cfg.force_redo_complexity_analysis,
        )

    else:
        adata_unique = adata
    ########################################################################################################################

    ############################################### Re-attach dropped layers from source file ###############################################
    if _dropped_layers and source_adata_path is not None:
        logger.info("Re-attaching dropped layers from %s", source_adata_path)
        source_backed = ad.read_h5ad(source_adata_path, backed="r")
        for _layer_name in _dropped_layers:
            if _layer_name in source_backed.layers:
                obs_mask = source_backed.obs_names.isin(adata.obs_names)
                layer_data = source_backed[obs_mask].layers[_layer_name].copy()
                adata.layers[_layer_name] = layer_data
                if adata_unique is not None and adata_unique is not adata:
                    unique_mask = source_backed.obs_names.isin(adata_unique.obs_names)
                    adata_unique.layers[_layer_name] = (
                        source_backed[unique_mask].layers[_layer_name].copy()
                    )
                del layer_data
        source_backed.file.close()
        del source_backed
        gc.collect()

    gc.collect()

    ############################################### Save preprocessed adata with duplicate detection ###############################################
    if not pp_adata_path.exists() or cfg.force_redo_preprocessing:
        logger.info("Saving preprocessed adata.")
        record_smftools_metadata(
            adata,
            step_name="preprocess",
            cfg=cfg,
            config_path=config_path,
            input_paths=[source_adata_path] if source_adata_path else None,
            output_path=pp_adata_path,
        )
        write_gz_h5ad(adata, pp_adata_path)

    # Free the full `adata` before the deduplicated transforms/write below, so the
    # full object and the (separate) deduplicated copy are not both resident at
    # full layer weight -- that double-materialization is a large part of the
    # preprocess memory peak on conversion/deaminase runs. Only safe when
    # `adata_unique` is a genuinely distinct object (for `direct` modality it IS
    # `adata`, so we must not free it) and when the optional full-`adata`
    # clustermap below is not going to run (it is the only remaining consumer of
    # the full object). The clustermap section further down sources its layer-key
    # checks from whichever object survives.
    _plot_full_clustermap = getattr(cfg, "preprocessed_plot_read_span_quality_clustermaps", False)
    if adata_unique is not None and adata_unique is not adata and not _plot_full_clustermap:
        del adata
        gc.collect()
        adata = None

    # Apply inversion and reindexing only to adata_unique (the deduplicated
    # copy used by downstream analysis).  The full adata is saved without
    # these transforms to avoid the peak memory of inverting all layers.
    if adata_unique is not None and adata_unique is not adata:
        if getattr(cfg, "invert_adata", False):
            adata_unique = invert_adata(adata_unique)
        reindex_references_adata(
            adata_unique,
            reference_col=cfg.reference_column,
            offsets=cfg.reindexing_offsets,
            new_col=cfg.reindexed_var_suffix,
        )

    if not pp_dup_rem_adata_path.exists() or cfg.force_redo_preprocessing:
        logger.info("Saving preprocessed adata with duplicates removed.")
        record_smftools_metadata(
            adata_unique,
            step_name="preprocess",
            cfg=cfg,
            config_path=config_path,
            input_paths=[pp_adata_path],
            output_path=pp_dup_rem_adata_path,
        )
        write_gz_h5ad(adata_unique, pp_dup_rem_adata_path)

    ########################################################################################################################

    gc.collect()

    ############################################### Plot read span mask + base quality clustermaps ###############################################
    # `adata` may have been freed above to relieve the double-copy peak; source the
    # layer-key checks from whichever object survives (adata_unique has the same
    # layer set).
    _layer_source = adata if adata is not None else adata_unique
    quality_layer = None
    if BASE_QUALITY_SCORES in _layer_source.layers:
        quality_layer = BASE_QUALITY_SCORES
    elif "base_qualities" in _layer_source.layers:
        quality_layer = "base_qualities"

    if READ_SPAN_MASK not in _layer_source.layers or quality_layer is None:
        logger.debug(
            "read_span_mask and base quality layers not found; skipping read span/base quality clustermaps."
        )
    else:
        if adata is not None and getattr(
            cfg, "preprocessed_plot_read_span_quality_clustermaps", False
        ):
            pp_span_quality_dir = preprocess_directory / "06_read_span_and_quality_clustermaps"
            if pp_span_quality_dir.is_dir() and not cfg.force_redo_preprocessing:
                logger.debug(
                    f"{pp_span_quality_dir} already exists. Skipping read span/base quality clustermaps."
                )
            else:
                make_dirs([pp_span_quality_dir])
                plot_read_span_quality_clustermaps(
                    adata,
                    sample_col=cfg.sample_name_col_for_plotting,
                    reference_col=cfg.reference_column,
                    quality_layer=quality_layer,
                    read_span_layer=READ_SPAN_MASK,
                    sort_method=cfg.read_span_quality_clustermap_sort_method,
                    pca_n_components=cfg.read_span_quality_clustermap_pca_n_components,
                    pca_sort_component=cfg.read_span_quality_clustermap_pca_sort_component,
                    demux_types=cfg.clustermap_demux_types_to_plot,
                    save_path=pp_span_quality_dir,
                    show_position_axis=True,
                    max_nan_fraction=0.5,
                    n_jobs=cfg.threads or 1,
                    cfg=cfg,
                )

        if getattr(cfg, "preprocessed_dedup_plot_read_span_quality_clustermaps", True):
            pp_dedup_span_quality_dir = (
                preprocess_directory / "deduplicated" / "06_read_span_and_quality_clustermaps"
            )
            if pp_dedup_span_quality_dir.is_dir() and not cfg.force_redo_preprocessing:
                logger.debug(
                    f"{pp_dedup_span_quality_dir} already exists. Skipping read span/base quality clustermaps."
                )
            elif quality_layer in adata_unique.layers and READ_SPAN_MASK in adata_unique.layers:
                make_dirs([pp_dedup_span_quality_dir])
                plot_read_span_quality_clustermaps(
                    adata_unique,
                    sample_col=cfg.sample_name_col_for_plotting,
                    reference_col=cfg.reference_column,
                    quality_layer=quality_layer,
                    read_span_layer=READ_SPAN_MASK,
                    sort_method=cfg.read_span_quality_clustermap_sort_method,
                    pca_n_components=cfg.read_span_quality_clustermap_pca_n_components,
                    pca_sort_component=cfg.read_span_quality_clustermap_pca_sort_component,
                    demux_types=cfg.clustermap_demux_types_to_plot,
                    save_path=pp_dedup_span_quality_dir,
                    show_position_axis=True,
                    max_nan_fraction=0.5,
                    n_jobs=cfg.threads or 1,
                    cfg=cfg,
                )

    ########################################################################################################################

    return (pp_adata_path, pp_dup_rem_adata_path)
