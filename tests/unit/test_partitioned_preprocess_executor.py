from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from smftools.informatics.partition_read import materialize, relative_uns_path
from smftools.informatics.raw_store import write_raw_store
from smftools.informatics.stage_obs import read_joined_obs
from smftools.preprocessing.partitioned_executor import (
    _select_duplicate_keeper,
    execute_partitioned_preprocessing,
    execute_preprocess_task,
    fit_direct_modality_youden_thresholds,
)
from smftools.preprocessing.partitioned_variant import query_partitioned_variant_evidence
from smftools.preprocessing.variant_reporting import (
    append_variant_reporting_annotations,
    query_preprocess_variant_evidence,
)
from smftools.project.catalog import project_adata
from smftools.project.registry import add_experiment, init_project
from smftools.readwrite import safe_read_h5ad, safe_read_zarr
from smftools.tools.partitioned_spatial import (
    _cap_clustermap_rows,
    _compute_read_spatial_statistics,
    _position_matrix_estimated_bytes,
    _validate_position_matrix_budget,
    execute_partitioned_spatial,
)


def _frame():
    return pd.DataFrame(
        [
            {
                "read_id": "read1",
                "reference": "ref",
                "Reference_strand": "ref_top",
                "barcode": "bc1",
                "sample": "bc1",
                "reference_start": 0,
                "cigar": "4M",
                "aligned_length": 4,
                "sequence": [0, 1, 2, 3],
                "quality": [30, 30, 30, 30],
                "mismatch": [4, 4, 4, 4],
                "modification_signal": [1.0, np.nan, 0.0, 1.0],
                "read_length": 4,
                "mapped_length": 4,
                "reference_length": 12,
                "read_quality": 30,
                "mapping_quality": 60,
                "read_length_to_reference_length_ratio": 4 / 12,
                "mapped_length_to_reference_length_ratio": 4 / 12,
                "mapped_length_to_read_length_ratio": 1.0,
            },
            {
                "read_id": "read2",
                "reference": "ref",
                "Reference_strand": "ref_top",
                "barcode": "bc1",
                "sample": "bc1",
                "reference_start": 5,
                "cigar": "4M",
                "aligned_length": 4,
                "sequence": [0, 1, 2, 3],
                "quality": [31, 31, 31, 31],
                "mismatch": [4, 4, 4, 4],
                "modification_signal": [0.0, 1.0, 1.0, 0.0],
                "read_length": 3,
                "mapped_length": 3,
                "reference_length": 12,
                "read_quality": 31,
                "mapping_quality": 50,
                "read_length_to_reference_length_ratio": 3 / 12,
                "mapped_length_to_reference_length_ratio": 3 / 12,
                "mapped_length_to_read_length_ratio": 1.0,
            },
        ]
    )


def _cfg():
    return SimpleNamespace(
        smf_modality="conversion",
        output_binary_layer_name="binarized_methylation",
        bypass_clean_nan=False,
        clean_nan_layers=["nan0_0minus1", "nan_half"],
        reference_column="Reference_strand",
        mod_target_bases=["GpC", "CpG"],
        bypass_append_base_context=False,
        target_task_memory_mb=1,
        position_max_nan_threshold=0.6,
        read_len_filter_thresholds=[4, None],
        mapped_len_filter_thresholds=[None, None],
        read_len_to_ref_ratio_filter_thresholds=[None, None],
        mapped_len_to_ref_ratio_filter_thresholds=[None, None],
        mapped_len_to_read_len_ratio_filter_thresholds=[None, None],
        read_quality_filter_thresholds=[None, None],
        read_mapping_quality_filter_thresholds=[None, None],
        bypass_filter_reads_on_length_quality_mapping=False,
        read_mod_filtering_gpc_thresholds=None,
        read_mod_filtering_cpg_thresholds=None,
        read_mod_filtering_c_thresholds=None,
        read_mod_filtering_a_thresholds=None,
        read_mod_filtering_use_other_c_as_background=False,
        min_valid_fraction_positions_in_read_vs_ref=None,
        bypass_filter_reads_on_modification_thresholds=False,
        bypass_flag_duplicate_reads=True,
        duplicate_detection_site_types=["GpC", "CpG"],
        duplicate_detection_distance_threshold=0.07,
        duplicate_detection_keep_best_metric="read_quality",
        duplicate_detection_window_size_for_hamming_neighbors=50,
        duplicate_detection_min_overlapping_positions=3,
        duplicate_detection_do_hierarchical=False,
        duplicate_detection_hierarchical_linkage="average",
        duplicate_detection_do_pca=False,
        duplicate_detection_pca_n_components=50,
        duplicate_detection_pca_center=True,
        duplicate_detection_demux_types_to_use=[],
        duplicate_detection_max_reads_per_window=1000,
        duplicate_detection_n_permutation_passes=4,
        duplicate_detection_permutation_seed=0,
        duplicate_detection_max_rounds=6,
        duplicate_detection_min_progress_rounds_before_stop=1,
        duplicate_detection_chunk_presort_metric="Fraction_any_C_site_modified",
        duplicate_detection_round_shuffle_seed=0,
        duplicate_detection_hierarchical_max_representatives=5000,
        sample_name_col_for_plotting="Sample",
    )


def _deaminase_frame():
    frame = _frame()
    # Strand-switch metrics carried from raw extraction (see ragged_store).
    # read1 is a clean C->T/G->A chimera; read2 is one-sided (pure top).
    frame["ct_event_count"] = [8, 9]
    frame["ga_event_count"] = [8, 0]
    frame["strand_segment_purity"] = [1.0, 1.0]
    frame["strand_switch_position"] = [6, -1]
    return frame


def _deaminase_cfg():
    cfg = _cfg()
    cfg.smf_modality = "deaminase"
    cfg.bypass_label_deaminase_pcr_chimeras = False
    cfg.deaminase_chimera_min_events_per_span = 3
    cfg.deaminase_chimera_min_segment_purity = 0.9
    cfg.deaminase_chimera_max_single_strand_fraction = 0.8
    return cfg


def test_variant_reporting_precedes_qc_and_preserves_filter_masks(tmp_path):
    pytest.importorskip("pyarrow")
    raw = write_raw_store(
        _frame(),
        tmp_path / "raw_outputs",
        reference_lengths={"ref_top": 12},
        extra_uns={
            "experiment": "experiment",
            "modality": "conversion",
            "reference_uids": {"ref_top": "uid-ref"},
            "References": {
                "ref_FASTA_sequence": "ACGCGTACGTAC",
                "alt_FASTA_sequence": "ATGCGTACGTAC",
            },
        },
    )
    cfg = _cfg()
    cfg.variant_analysis_mode = "report"
    cfg.references_to_align_for_variant_annotation = [
        "ref_top_strand_FASTA_base",
        "alt_top_strand_FASTA_base",
    ]

    outputs = execute_partitioned_preprocessing(
        raw["spine"],
        cfg,
        tmp_path / "preprocess_outputs",
    )

    obs = pd.read_parquet(outputs["obs"]).set_index("read_id")
    assert obs["passes_read_qc"].tolist() == [True, False]
    assert obs["passes_nonvariant_qc"].tolist() == obs["passes_qc"].tolist()
    assert obs["passes_dedup"].tolist() == obs["passes_qc"].tolist()
    assert obs["passes_variant_qc"].tolist() == [True, True]
    assert obs["passes_variant_qc"].dtype == bool
    assert obs["passes_nonvariant_qc"].dtype == bool
    assert obs.loc["read2", "variant_evidence_status"] == "complete"
    assert obs.loc["read2", "nonvariant_qc_reason"] == "failed_read_qc"
    metrics = pd.read_parquet(outputs["variant_metrics"])
    assert set(metrics["cohort"]) == {
        "all_aligned",
        "pre_dedup_nonvariant_qc",
        "post_dedup_nonvariant_qc",
        "pre_dedup_final_qc",
        "post_dedup_final_qc",
    }
    assert {
        "variant_read_rates_by_cohort",
        "variant_cluster_rates_by_cohort",
    }.issubset(set(pd.read_parquet(outputs["plot_catalog"])["plot_type"]))

    queried = query_partitioned_variant_evidence(
        tmp_path / "preprocess_outputs" / "variant",
    )
    assert set(queried["obs"]["read_id"]) == {"read1", "read2"}
    discovered = query_preprocess_variant_evidence(outputs["spine"])
    assert set(discovered["obs"]["read_id"]) == {"read1", "read2"}

    materialized = materialize(outputs["spine"], references="ref_top")
    assert "chimeric_variant_sites" in materialized.obs
    project = tmp_path / "project"
    init_project(project)
    add_experiment(project, outputs["spine"], stage="preprocess")
    pooled = project_adata(project, "uid-ref", stage="preprocess", layers=[])
    assert "chimeric_variant_sites" in pooled.obs
    preprocess_spine, _ = safe_read_h5ad(outputs["spine"], verbose=False)
    assert "preprocess_variant_read_index" in preprocess_spine.uns


def test_variant_filter_uses_raw_evidence_thresholds_and_stable_reasons(tmp_path):
    obs = pd.DataFrame(
        {
            "read_id": [
                "self",
                "breakpoint",
                "fraction_below",
                "state_below",
                "isolated_other",
                "discordant",
                "missing",
            ],
            "passes_read_qc": [True] * 7,
            "passes_modification_qc": [True] * 7,
            "passes_qc": [True] * 7,
        }
    )
    evidence = pd.DataFrame(
        {
            "read_id": obs["read_id"],
            "variant_reference_set_id": ["set"] * 7,
            "aligned_member_index": [0] * 7,
            "evidence_status": [
                "complete",
                "complete",
                "complete",
                "complete",
                "complete",
                "complete",
                "blocked_missing_input",
            ],
            "informative_site_count": [4, 8, 10, 4, 10, 4, np.nan],
            "callable_site_count": [4, 4, 4, 4, 1, 4, np.nan],
            "no_call_count": [0, 4, 6, 0, 9, 0, np.nan],
            "member_1_call_count": [4, 2, 2, 3, 0, 0, np.nan],
            "member_2_call_count": [0, 2, 2, 1, 1, 4, np.nan],
            "has_breakpoint": [False, True, True, True, False, False, False],
            # Deliberately large interpolated segment: it must not bypass the
            # one-call evidence gate.
            "other_base_count": [0, 2, 2, 1, 1000, 4, np.nan],
        }
    )
    obs_path = tmp_path / "obs.parquet"
    evidence_path = tmp_path / "evidence.parquet"
    obs.to_parquet(obs_path, index=False)
    evidence.to_parquet(evidence_path, index=False)
    cfg = SimpleNamespace(
        variant_analysis_mode="filter",
        variant_qc_min_callable_sites=4,
        variant_qc_min_callable_fraction=0.5,
        variant_qc_min_calls_per_state=2,
        variant_qc_disallowed_event_classes=["breakpoint"],
    )

    append_variant_reporting_annotations(obs_path, evidence_path, cfg)
    filtered = pd.read_parquet(obs_path).set_index("read_id")

    assert filtered["variant_qc_class"].to_dict() == {
        "self": "self_consistent",
        "breakpoint": "breakpoint",
        "fraction_below": "insufficient_evidence",
        "state_below": "insufficient_evidence",
        "isolated_other": "insufficient_evidence",
        "discordant": "ambiguous_reference_assignment",
        "missing": "evidence_unavailable",
    }
    assert filtered["passes_variant_qc"].to_dict() == {
        "self": True,
        "breakpoint": False,
        "fraction_below": True,
        "state_below": True,
        "isolated_other": True,
        "discordant": True,
        "missing": True,
    }
    assert filtered.loc["breakpoint", "variant_qc_reason"] == "disallowed_breakpoint"
    assert not bool(filtered.loc["breakpoint", "passes_qc"])
    assert bool(filtered.loc["isolated_other", "passes_qc"])

    obs.to_parquet(obs_path, index=False)
    cfg.variant_analysis_mode = "report"
    append_variant_reporting_annotations(obs_path, evidence_path, cfg)
    reported = pd.read_parquet(obs_path).set_index("read_id")
    assert reported["variant_qc_class"].to_dict() == filtered["variant_qc_class"].to_dict()
    assert reported["passes_variant_qc"].all()


def test_duplicate_keeper_prefers_variant_pass_before_demux_and_quality():
    obs = pd.DataFrame(
        {
            "passes_variant_qc": [False, True, True],
            "demux_type": ["preferred", "other", "preferred"],
            "read_quality": [50, 20, 10],
        },
        index=["variant_fail", "variant_pass", "variant_pass_preferred"],
    )

    keeper = _select_duplicate_keeper(
        obs,
        list(obs.index),
        preferred_demux={"preferred"},
        metric="read_quality",
    )

    assert keeper == "variant_pass_preferred"


def _direct_youden_frame():
    def _read(read_id, sample, signal):
        return {
            "read_id": read_id,
            "reference": "ref",
            "Reference_strand": "ref_top",
            "barcode": "bc1",
            "sample": sample,
            "reference_start": 0,
            "cigar": "4M",
            "aligned_length": 4,
            "sequence": [0, 1, 2, 3],
            "quality": [30, 30, 30, 30],
            "mismatch": [4, 4, 4, 4],
            "modification_signal": signal,
            "read_length": 4,
            "mapped_length": 4,
            "reference_length": 12,
            "read_quality": 30,
            "mapping_quality": 60,
            "read_length_to_reference_length_ratio": 4 / 12,
            "mapped_length_to_reference_length_ratio": 4 / 12,
            "mapped_length_to_read_length_ratio": 1.0,
        }

    # Positions 0-3 are covered by both control samples with a clean
    # separation (positive=1.0, negative=0.0) so Youden fitting has an
    # unambiguous threshold to find. "high1" is a non-control read used only
    # to check threshold *application* -- the fitted threshold for perfectly
    # separable data lands exactly on the smallest positive-control value
    # (1.0 here), and binarize_on_Youden classifies with strict ``>``, so a
    # control read sitting exactly at that value is a boundary tie, not a
    # meaningful check of which side of the threshold it falls on.
    return pd.DataFrame(
        [
            _read("pos1", "positive_ctrl", [1.0, 1.0, 1.0, 1.0]),
            _read("pos2", "positive_ctrl", [1.0, 1.0, 1.0, 1.0]),
            _read("neg1", "negative_ctrl", [0.0, 0.0, 0.0, 0.0]),
            _read("neg2", "negative_ctrl", [0.0, 0.0, 0.0, 0.0]),
            _read("high1", "experimental", [5.0, 5.0, 5.0, 5.0]),
        ]
    )


def _direct_youden_cfg():
    cfg = _cfg()
    cfg.smf_modality = "direct"
    cfg.sample_column = "Sample"
    cfg.fit_position_methylation_thresholds = True
    cfg.positive_control_sample_methylation_fitting = "positive_ctrl"
    cfg.negative_control_sample_methylation_fitting = "negative_ctrl"
    cfg.infer_on_percentile_sample_methylation_fitting = False
    cfg.inference_variable_sample_methylation_fitting = "Raw_modification_signal"
    cfg.fit_j_threshold = 0.5
    cfg.binarize_on_fixed_methlyation_threshold = 0.5
    return cfg


def _multi_reference_strand_frame():
    def _read(read_id, reference_strand, signal):
        return {
            "read_id": read_id,
            "reference": "ref",
            "Reference_strand": reference_strand,
            "barcode": "bc1",
            "sample": "bc1",
            "reference_start": 0,
            "cigar": "4M",
            "aligned_length": 4,
            "sequence": [0, 1, 2, 3],
            "quality": [30, 30, 30, 30],
            "mismatch": [4, 4, 4, 4],
            "modification_signal": signal,
            "read_length": 4,
            "mapped_length": 4,
            "reference_length": 12,
            "read_quality": 30,
            "mapping_quality": 60,
            "read_length_to_reference_length_ratio": 4 / 12,
            "mapped_length_to_reference_length_ratio": 4 / 12,
            "mapped_length_to_read_length_ratio": 1.0,
        }

    # Two Reference_strand values ("top"/"bottom") of the same underlying locus,
    # sharing the same position axis -- the shape project.catalog.project_adata
    # produces when a canonical reference (sequence-hash identity) pools both
    # strands of one experiment into a single materialize() call.
    return pd.DataFrame(
        [
            _read("top1", "ref_top", [1.0, np.nan, 0.0, 1.0]),
            _read("top2", "ref_top", [0.0, 1.0, 1.0, 0.0]),
            _read("bottom1", "ref_bottom", [1.0, 0.0, 1.0, 1.0]),
            _read("bottom2", "ref_bottom", [0.0, 0.0, 1.0, 0.0]),
        ]
    )


def test_materialize_derived_layers_across_multiple_reference_strands(tmp_path):
    pytest.importorskip("pyarrow")
    raw = write_raw_store(
        _multi_reference_strand_frame(),
        tmp_path / "raw_outputs",
        reference_lengths={"ref_top": 12, "ref_bottom": 12},
        extra_uns={"References": {"ref_FASTA_sequence": "ACGCGTACGTAC"}},
    )
    output_dir = tmp_path / "preprocess_outputs"

    outputs = execute_partitioned_preprocessing(raw["spine"], _cfg(), output_dir)
    read_index = pd.concat(
        [pd.read_parquet(path) for path in outputs["read_index"].glob("*.parquet")],
        ignore_index=True,
    )
    assert set(read_index["stage"]) == {"preprocess"}
    assert set(read_index["read_id"]) == set(_multi_reference_strand_frame()["read_id"])

    # A single materialize() call spanning both strands of the same locus must not
    # raise -- _overlay_preprocess_layers previously hard-required exactly one
    # Reference_strand in the result, which this exercises directly. "nan_half" is
    # one of the derived (task-catalog) layers this config actually produces (see
    # test_partitioned_executor_writes_derived_layers_context_and_reduced_coverage).
    derived = materialize(
        outputs["spine"], references=["ref_top", "ref_bottom"], layers=["nan_half"]
    )
    assert set(derived.obs["Reference_strand"].astype(str)) == {"ref_top", "ref_bottom"}
    assert derived.layers["nan_half"].shape == derived.shape

    # Each strand's overlay values match a same-strand-only materialize -- the
    # per-reference catalog lookup isn't cross-contaminating between strands.
    top_only = materialize(outputs["spine"], references="ref_top", layers=["nan_half"])
    for read_id in top_only.obs_names:
        row_combined = derived.obs_names.get_loc(read_id)
        row_solo = top_only.obs_names.get_loc(read_id)
        assert np.array_equal(
            derived.layers["nan_half"][row_combined],
            top_only.layers["nan_half"][row_solo],
            equal_nan=True,
        )


def test_partitioned_executor_fits_youden_thresholds_for_direct_modality(tmp_path):
    pytest.importorskip("pyarrow")
    raw = write_raw_store(
        _direct_youden_frame(),
        tmp_path / "raw_outputs",
        reference_lengths={"ref_top": 12},
        analysis_mode="locus",
        extra_uns={"References": {"ref_FASTA_sequence": "ACGCGTACGTAC"}},
    )
    output_dir = tmp_path / "preprocess_outputs"

    outputs = execute_partitioned_preprocessing(raw["spine"], _direct_youden_cfg(), output_dir)

    # The fit pre-pass ran once per reference (not raising the old
    # "not yet supported" error) and left the same ROC diagnostics the
    # legacy path saves.
    roc_dir = output_dir / "02B_Position_wide_Youden_threshold_performance"
    assert roc_dir.is_dir()
    assert any(roc_dir.iterdir())

    derived = materialize(outputs["spine"], layers=["binarized_methylation"])
    by_read = dict(zip(derived.obs_names, derived.layers["binarized_methylation"]))
    assert list(by_read["high1"][:4]) == [1.0, 1.0, 1.0, 1.0]
    for read_id in ("neg1", "neg2"):
        assert list(by_read[read_id][:4]) == [0.0, 0.0, 0.0, 0.0]


def test_direct_modality_streams_binarized_layer_only_after_clean_nan(tmp_path, monkeypatch):
    """Regression test for an ordering bug caught during planning: the
    binarized/Youden layer is clean_NaN's read source for `direct` modality, so
    it must be written (and freed) only *after* clean_NaN has consumed it --
    never immediately after binarize/Youden returns.
    """
    pytest.importorskip("pyarrow")
    from smftools.preprocessing import partitioned_executor

    calls: list[tuple[str, str]] = []
    real_append = partitioned_executor.append_zarr_layer

    def _spy(path, name, array, **kwargs):
        calls.append((str(path), name))
        return real_append(path, name, array, **kwargs)

    monkeypatch.setattr(partitioned_executor, "append_zarr_layer", _spy)

    raw = write_raw_store(
        _direct_youden_frame(),
        tmp_path / "raw_outputs",
        reference_lengths={"ref_top": 12},
        analysis_mode="locus",
        extra_uns={"References": {"ref_FASTA_sequence": "ACGCGTACGTAC"}},
    )
    execute_partitioned_preprocessing(
        raw["spine"], _direct_youden_cfg(), tmp_path / "preprocess_outputs"
    )

    assert calls  # sanity: the spy actually fired
    by_path: dict[str, list[str]] = {}
    for path, name in calls:
        by_path.setdefault(path, []).append(name)
    for path, names in by_path.items():
        assert "binarized_methylation" in names, path
        binarize_index = names.index("binarized_methylation")
        clean_nan_names = [name for name in names if name != "binarized_methylation"]
        assert clean_nan_names, path  # each task has at least one NaN-fill variant
        # Every clean_NaN variant must precede the binarized layer's own write.
        assert all(names.index(name) < binarize_index for name in clean_nan_names), (
            path,
            names,
        )


def test_conversion_modality_streams_layers_incrementally_with_no_binarize_step(
    tmp_path, monkeypatch
):
    """conversion/deaminase skip binarize entirely -- clean_NaN reads X directly
    and there's no extra "write after clean_NaN" step, unlike direct modality.
    """
    from smftools.preprocessing import partitioned_executor

    calls: list[tuple[str, str]] = []
    real_append = partitioned_executor.append_zarr_layer

    def _spy(path, name, array, **kwargs):
        calls.append((str(path), name))
        return real_append(path, name, array, **kwargs)

    monkeypatch.setattr(partitioned_executor, "append_zarr_layer", _spy)

    raw = write_raw_store(
        _frame(),
        tmp_path / "raw_outputs",
        reference_lengths={"ref_top": 12},
        analysis_mode="locus",
        extra_uns={"References": {"ref_FASTA_sequence": "ACGCGTACGTAC"}},
    )
    execute_partitioned_preprocessing(raw["spine"], _cfg(), tmp_path / "preprocess_outputs")

    assert calls  # streamed incrementally, not skipped
    names = {name for _, name in calls}
    assert "binarized_methylation" not in names  # never produced for this modality
    assert names == {"nan0_0minus1", "nan_half"}  # default clean_nan_layers


def _direct_youden_genome_frame():
    def _read(read_id, sample, reference_start, signal):
        return {
            "read_id": read_id,
            "reference": "ref",
            "Reference_strand": "ref_top",
            "barcode": "bc1",
            "sample": sample,
            "reference_start": reference_start,
            "cigar": "4M",
            "aligned_length": 4,
            "sequence": [0, 1, 2, 3],
            "quality": [30, 30, 30, 30],
            "mismatch": [4, 4, 4, 4],
            "modification_signal": signal,
            "read_length": 4,
            "mapped_length": 4,
            "reference_length": 12,
            "read_quality": 30,
            "mapping_quality": 60,
            "read_length_to_reference_length_ratio": 4 / 12,
            "mapped_length_to_reference_length_ratio": 4 / 12,
            "mapped_length_to_read_length_ratio": 1.0,
        }

    # Two well-separated tiles (genome_tile_size=4 below): positions 0-3 (tile
    # core 0) and positions 8-11 (tile core 2), each with its own control
    # population, so a correct implementation must fit each tile's window
    # independently and combine them rather than needing the whole reference
    # materialized at once.
    return pd.DataFrame(
        [
            _read("pos1", "positive_ctrl", 0, [1.0, 1.0, 1.0, 1.0]),
            _read("pos2", "positive_ctrl", 0, [1.0, 1.0, 1.0, 1.0]),
            _read("neg1", "negative_ctrl", 0, [0.0, 0.0, 0.0, 0.0]),
            _read("neg2", "negative_ctrl", 0, [0.0, 0.0, 0.0, 0.0]),
            _read("high1", "experimental", 0, [5.0, 5.0, 5.0, 5.0]),
            _read("pos3", "positive_ctrl", 8, [1.0, 1.0, 1.0, 1.0]),
            _read("pos4", "positive_ctrl", 8, [1.0, 1.0, 1.0, 1.0]),
            _read("neg3", "negative_ctrl", 8, [0.0, 0.0, 0.0, 0.0]),
            _read("neg4", "negative_ctrl", 8, [0.0, 0.0, 0.0, 0.0]),
            _read("high2", "experimental", 8, [5.0, 5.0, 5.0, 5.0]),
        ]
    )


def test_partitioned_executor_fits_youden_thresholds_for_genome_mode(tmp_path):
    pytest.importorskip("pyarrow")
    raw = write_raw_store(
        _direct_youden_genome_frame(),
        tmp_path / "raw_outputs",
        reference_lengths={"ref_top": 12},
        analysis_mode="genome",
        genome_tile_size=4,
        genome_tile_halo=1,
        extra_uns={"References": {"ref_FASTA_sequence": "ACGCGTACGTAC"}},
    )
    output_dir = tmp_path / "preprocess_outputs"

    outputs = execute_partitioned_preprocessing(raw["spine"], _direct_youden_cfg(), output_dir)

    catalog = pd.read_parquet(outputs["catalog"])
    # Both covered tiles (core_start 0 and 8) got tasks; the empty middle tile
    # (core_start 4, no reads) did not.
    assert set(catalog["core_start"]) == {0, 8}

    # The fit pre-pass ran once per covered window (per-tile ROC diagnostics),
    # not once for the whole (chromosome-scale, in real usage) reference. The
    # empty middle tile (core_start 4) is skipped, same as task planning.
    roc_dir = output_dir / "02B_Position_wide_Youden_threshold_performance"
    assert roc_dir.is_dir()
    window_dirs = sorted(p.name for p in roc_dir.iterdir() if p.is_dir())
    assert window_dirs == ["window_00000", "window_00002"]

    derived = materialize(
        outputs["spine"], references="ref_top", start=0, end=12, layers=["binarized_methylation"]
    )
    by_read = dict(zip(derived.obs_names, derived.layers["binarized_methylation"]))
    for read_id, positions in (("high1", slice(0, 4)), ("high2", slice(8, 12))):
        assert list(by_read[read_id][positions]) == [1.0, 1.0, 1.0, 1.0]
    for read_id, positions in (
        ("neg1", slice(0, 4)),
        ("neg2", slice(0, 4)),
        ("neg3", slice(8, 12)),
        ("neg4", slice(8, 12)),
    ):
        assert list(by_read[read_id][positions]) == [0.0, 0.0, 0.0, 0.0]


def test_youden_fit_loads_spine_once_and_reuses_it(tmp_path, monkeypatch):
    spine = SimpleNamespace(
        obs=pd.DataFrame(
            {
                "Reference_strand": pd.Categorical(["ref_top", "ref_top"]),
                "Sample": ["positive_ctrl", "negative_ctrl"],
                "Raw_modification_signal": [2.0, 0.0],
                "reference_start": [0, 0],
                "reference_end": [2, 2],
            },
            index=["read1", "read2"],
        ),
        var=pd.DataFrame(index=pd.Index([0, 1], name="position")),
        var_names=pd.Index([0, 1]),
        uns={"reference_plans": {"ref_top": {"analysis_mode": "locus", "reference_length": 2}}},
    )
    cfg = SimpleNamespace(
        reference_column="Reference_strand",
        positive_control_sample_methylation_fitting="positive_ctrl",
        negative_control_sample_methylation_fitting="negative_ctrl",
        fit_j_threshold=0.5,
        sample_column="Sample",
        infer_on_percentile_sample_methylation_fitting=False,
        inference_variable_sample_methylation_fitting="Raw_modification_signal",
    )
    materialize_calls = []
    load_spine_calls = []

    def fake_load_spine(path, *, verbose=True):
        load_spine_calls.append((path, verbose))
        return spine

    def fake_materialize(spine_arg, *, references, samples, base_dir, start, end):
        materialize_calls.append((spine_arg, references, samples, base_dir, start, end))
        return SimpleNamespace(
            obs=spine.obs.loc[spine.obs["Reference_strand"] == references].copy(),
            var=pd.DataFrame(
                {
                    f"{references}_position_methylation_thresholding_Youden_stats": [
                        (0.5, 0.9),
                        (0.5, 0.9),
                    ],
                    f"{references}_position_passed_Youden_thresholding_QC": [True, True],
                },
                index=spine.var.index,
            ),
            var_names=spine.var_names,
            uns={},
        )

    def fake_calculate_position_Youden(ref_adata, **kwargs):
        return None

    import importlib

    youden_module = importlib.import_module("smftools.preprocessing.calculate_position_Youden")
    monkeypatch.setattr("smftools.preprocessing.partitioned_executor.load_spine", fake_load_spine)
    monkeypatch.setattr("smftools.preprocessing.partitioned_executor.materialize", fake_materialize)
    monkeypatch.setattr(youden_module, "calculate_position_Youden", fake_calculate_position_Youden)

    fit_direct_modality_youden_thresholds(
        tmp_path / "spine.h5ad",
        cfg,
        ["ref_top"],
        tmp_path / "out",
    )

    assert load_spine_calls == [(tmp_path / "spine.h5ad", False)]
    # No source_base_dir in the (mock) spine's uns, so base_dir falls back to
    # the spine file's own directory. Locus mode is a single window spanning
    # the whole (2-position) reference, so start/end cover it exactly once.
    assert materialize_calls == [
        (spine, "ref_top", ["positive_ctrl", "negative_ctrl"], tmp_path, 0, 2)
    ]


def test_partitioned_executor_labels_deaminase_pcr_chimeras(tmp_path):
    raw = write_raw_store(
        _deaminase_frame(),
        tmp_path / "raw_outputs",
        reference_lengths={"ref_top": 12},
        analysis_mode="locus",
        extra_uns={"References": {"ref_FASTA_sequence": "ACGCGTACGTAC"}},
    )

    outputs = execute_partitioned_preprocessing(
        raw["spine"], _deaminase_cfg(), tmp_path / "preprocess_outputs"
    )

    # Label lands on the obs sidecar parquet ...
    obs = pd.read_parquet(outputs["obs"]).set_index("read_id")
    assert obs["deaminase_PCR_chimera"].to_dict() == {"read1": True, "read2": False}
    # ... and chimeric reads are excluded from read QC, even though read1 would
    # otherwise pass length/quality/mapping filters (see _frame()/_deaminase_frame()).
    assert obs["passes_read_qc"].to_dict() == {"read1": False, "read2": False}

    # ... and propagates onto the derived spine obs.
    spine, _ = safe_read_h5ad(outputs["spine"])
    assert spine.obs["deaminase_PCR_chimera"].to_dict() == {"read1": True, "read2": False}
    assert spine.obs["passes_read_qc"].to_dict() == {"read1": False, "read2": False}


def test_deaminase_chimera_filter_stage_post_dedup_flags_without_removing(tmp_path):
    """`post_dedup` records the chimera but leaves read QC alone.

    read1 is a chimera that would otherwise pass length/quality/mapping (see
    `_deaminase_frame`), so under the default `read_qc` stage it fails read QC
    purely for being chimeric -- asserted by
    `test_partitioned_executor_labels_deaminase_pcr_chimeras`. Here the same read
    must keep its label and its QC verdict, which is what lets a chimera
    frequency be reported at each processing stage.
    """
    raw = write_raw_store(
        _deaminase_frame(),
        tmp_path / "raw_outputs",
        reference_lengths={"ref_top": 12},
        analysis_mode="locus",
        extra_uns={"References": {"ref_FASTA_sequence": "ACGCGTACGTAC"}},
    )
    cfg = _deaminase_cfg()
    cfg.deaminase_chimera_filter_stage = "post_dedup"

    outputs = execute_partitioned_preprocessing(raw["spine"], cfg, tmp_path / "preprocess_outputs")

    obs = pd.read_parquet(outputs["obs"]).set_index("read_id")
    # Still labelled ...
    assert obs["deaminase_PCR_chimera"].to_dict() == {"read1": True, "read2": False}
    # ... but no longer ANDed out of read QC. read1 now passes, which is the whole
    # point: being chimeric was the only thing failing it. read2 still fails, on the
    # length/quality/mapping filters, so the two outcomes are distinguishable --
    # under the default stage both are False and the cause is indistinguishable.
    assert obs["passes_read_qc"].to_dict() == {"read1": True, "read2": False}

    spine, _ = safe_read_h5ad(outputs["spine"])
    assert spine.obs["deaminase_PCR_chimera"].to_dict() == {"read1": True, "read2": False}


def test_partitioned_executor_writes_derived_layers_context_and_reduced_coverage(tmp_path):
    raw = write_raw_store(
        _frame(),
        tmp_path / "raw_outputs",
        reference_lengths={"ref_top": 12},
        analysis_mode="locus",
        extra_uns={"References": {"ref_FASTA_sequence": "ACGCGTACGTAC"}},
    )

    outputs = execute_partitioned_preprocessing(
        raw["spine"], _cfg(), tmp_path / "preprocess_outputs"
    )

    catalog = pd.read_parquet(outputs["catalog"])
    assert len(catalog) == 1
    result, _ = safe_read_zarr(outputs["catalog"].parent / catalog.iloc[0]["group_path"])
    assert set(result.layers) == {"nan0_0minus1", "nan_half"}
    assert "ref_top_GpC_site" in result.var
    assert list(result.var_names) == [str(position) for position in range(12)]

    coverage = pd.read_parquet(outputs["var"]).set_index("position")
    assert coverage.loc[0, "valid_count"] == 1
    assert coverage.loc[0, "valid_fraction"] == 0.5
    assert bool(coverage.loc[0, "position_valid"])
    assert coverage.loc[1, "valid_count"] == 0
    assert not bool(coverage.loc[1, "position_valid"])

    spine, _ = safe_read_h5ad(outputs["spine"])
    # Stored relative to the run root (tmp_path here), not absolute, so the store
    # stays readable after the containing directory tree is moved/copied.
    assert spine.uns["preprocess_catalog"] == relative_uns_path(outputs["catalog"], tmp_path)
    assert spine.uns["preprocess_var"] == relative_uns_path(outputs["var"], tmp_path)
    assert spine.obs["passes_read_qc"].to_dict() == {"read1": True, "read2": False}
    assert outputs["plots"].is_dir()
    assert set(path.name for path in outputs["plots"].iterdir() if path.is_dir()) == {
        "barcode_summary",
        "read_qc",
        "modification_qc",
        "variant_qc",
        # Variant reporting runs inside preprocess in the partitioned pipeline,
        # so its segment clustermaps land under this stage.
        "variant_segments",
        # Strand-chemistry segments from the deamination lane (`EGL-21`).
        "deamination_segments",
        # Per-read sequence/mismatch panels (`EGL-26`).
        "mismatch_clustermaps",
        "duplicate_qc",
        "library_complexity",
        "read_span_quality",
        "coverage",
        "task_diagnostics",
        "context_qc",
        "source_manifests",
        # Molecule selections, stored once per selection and referenced by the
        # per-plot manifests in `source_manifests` rather than inlined in each.
        "selections",
    }
    plot_catalog = pd.read_parquet(outputs["plot_catalog"])
    assert {
        "read_qc_metric_dashboard",
        "barcode_reference_overview",
        "barcode_reference_read_metric_distributions",
        "barcode_reference_modification_distributions",
        "modification_qc_metric_dashboard",
        "duplicate_rate_by_sample_reference",
        "valid_fraction_by_position",
        "read_span_base_quality",
    }.issubset(set(plot_catalog["plot_type"]))
    barcode_summary = pd.read_parquet(
        outputs["plots"] / "barcode_summary" / "barcode_reference_summary.parquet"
    ).set_index(["barcode", "reference"])
    assert barcode_summary.loc[("bc1", "ref_top"), "n_reads"] == 2
    assert barcode_summary.loc[("bc1", "ref_top"), "n_read_qc_pass"] == 1
    assert barcode_summary.loc[("bc1", "ref_top"), "read_length_median"] == 3.5
    obs = pd.read_parquet(outputs["obs"])
    assert set(obs["read_id"]) == {"read1", "read2"}
    assert obs.set_index("read_id")["passes_read_qc"].to_dict() == {
        "read1": True,
        "read2": False,
    }
    obs_by_read = obs.set_index("read_id")
    assert obs_by_read["Raw_modification_signal"].to_dict() == {
        "read1": 2.0,
        "read2": 2.0,
    }
    assert obs_by_read.loc["read2", "Fraction_CpG_site_modified"] == 1.0

    spatial_cfg = _cfg()
    spatial_cfg.autocorr_site_types = ["GpC", "CpG", "C"]
    spatial_cfg.autocorr_max_lag = 4
    spatial_cfg.autocorr_normalization_method = "pearson"
    spatial = execute_partitioned_spatial(
        outputs["spine"], spatial_cfg, tmp_path / "spatial_outputs"
    )
    spatial_spine, _ = safe_read_h5ad(spatial["spine"])
    assert spatial_spine.uns["spatial_source_spine"] == relative_uns_path(
        outputs["spine"], tmp_path
    )
    spatial_tasks = pd.read_parquet(spatial["task_catalog"])
    assert spatial_tasks["n_reads"].sum() == 1
    spatial_read_index = pd.concat(
        [pd.read_parquet(path) for path in spatial["read_index"].glob("*.parquet")],
        ignore_index=True,
    )
    assert set(spatial_read_index["stage"]) == {"spatial"}
    # group_path/obsm_keys: same store-per-task addressing convention as
    # preprocess/hmm's catalogs, replacing the old bespoke read_metrics_path
    # column now that read_obsm was actually computed for this task. Only "C"/
    # "CpG" sites exist in this fixture's tiny reference sequence (no GpC dinucs),
    # so only those site types produce read-level outputs.
    assert spatial_tasks["group_path"].notna().all()
    obsm_keys = set(spatial_tasks["obsm_keys"].iloc[0])
    for site_type in ("CpG", "C"):
        assert {
            f"{site_type}_spatial_autocorr",
            f"{site_type}_spatial_autocorr_counts",
            f"{site_type}_lomb_scargle_power",
        } <= obsm_keys
    metrics = pd.read_parquet(spatial["metrics"])
    assert set(metrics["reference"]) == {"ref_top"}
    assert set(metrics["barcode"]) == {"bc1"}
    assert metrics["n_reads"].max() == 1
    assert spatial["position_store"].is_dir()
    spatial_plot_types = set(pd.read_parquet(spatial["plot_catalog"])["plot_type"])
    assert "barcode_position_modification_profile" in spatial_plot_types
    assert obs["passes_modification_qc"].all()
    assert obs_by_read["passes_qc"].to_dict() == {"read1": True, "read2": False}
    assert obs_by_read["passes_dedup"].to_dict() == {"read1": True, "read2": False}

    derived = materialize(outputs["spine"], layers=["nan_half"])
    assert set(derived.layers) == {"nan_half"}
    assert derived.layers["nan_half"][0, 0] == 1.0
    assert derived.layers["nan_half"][0, 1] == 0.5
    assert "ref_top_GpC_site" in derived.var
    assert derived.var.loc["0", "ref_top_valid_count"] == 1
    assert bool(derived.var.loc["0", "position_in_ref_top"])


def test_materialize_derived_layer_from_immutable_raw_generation(tmp_path):
    staging_raw = tmp_path / "raw-staging"
    write_raw_store(
        _frame(),
        staging_raw,
        reference_lengths={"ref_top": 12},
        analysis_mode="locus",
        extra_uns={"References": {"ref_FASTA_sequence": "ACGCGTACGTAC"}},
    )
    generation = tmp_path / "raw_outputs" / "generations" / "generation-a"
    generation.parent.mkdir(parents=True)
    staging_raw.rename(generation)

    outputs = execute_partitioned_preprocessing(
        generation / "spine.h5ad",
        _cfg(),
        tmp_path / "preprocess_outputs",
    )
    restored = materialize(outputs["spine"], layers=["nan0_0minus1"])

    assert "nan0_0minus1" in restored.layers
    assert restored.shape == (2, 12)


def test_partitioned_executor_writes_normalized_stage_obs(tmp_path):
    raw = write_raw_store(
        _frame(),
        tmp_path / "raw_outputs",
        reference_lengths={"ref_top": 12},
        analysis_mode="locus",
        extra_uns={"References": {"ref_FASTA_sequence": "ACGCGTACGTAC"}},
    )
    raw_obs = pd.read_parquet(raw["obs"])

    outputs = execute_partitioned_preprocessing(
        raw["spine"], _cfg(), tmp_path / "preprocess_outputs"
    )

    assert outputs["stage_obs"] == tmp_path / "preprocess_outputs" / "stage_obs.parquet"
    stage_obs = pd.read_parquet(outputs["stage_obs"])

    # Only newly-produced columns -- nothing raw's obs.parquet already carries.
    assert "read_id" in stage_obs.columns
    assert not (set(stage_obs.columns) & set(raw_obs.columns) - {"read_id"})
    assert "passes_read_qc" in stage_obs.columns
    assert set(stage_obs["read_id"]) == {"read1", "read2"}
    assert stage_obs.set_index("read_id")["passes_read_qc"].to_dict() == {
        "read1": True,
        "read2": False,
    }

    # The pre-existing denormalized QC sidecar (outputs["obs"]) is untouched by this
    # addition -- it still carries the full obs copy, not just the new columns.
    legacy_sidecar = pd.read_parquet(outputs["obs"])
    assert set(raw_obs.columns) - {"read_id"} <= set(legacy_sidecar.columns)

    joined = read_joined_obs([tmp_path / "raw_outputs", tmp_path / "preprocess_outputs"])
    assert list(joined.index) == ["read1", "read2"]
    assert joined["passes_read_qc"].to_dict() == {"read1": True, "read2": False}
    assert set(raw_obs.columns) - {"read_id"} <= set(joined.columns)


def test_partitioned_executor_leaves_no_final_spine_if_dedup_crashes(tmp_path, monkeypatch):
    # Regression test for a real production incident: reduce_duplicate_reads
    # crashed partway through a long Hamming-distance pass over ~1.3M reads,
    # but spine.h5ad had already been written (pre-dedup) to the *final*
    # output path -- so cli.preprocess_adata's "skip if spine.h5ad exists"
    # restart check silently treated the crashed run as complete on every
    # later invocation, and downstream stages analyzed unfiltered,
    # non-dedup'd data with no error anywhere in the chain. The final
    # output_spine must not exist (or must be the prior complete version, if
    # any) after a crash inside reduce_duplicate_reads -- only a staging path
    # should ever hold the pre-dedup snapshot.
    import smftools.preprocessing.partitioned_executor as partitioned_executor_module

    raw = write_raw_store(
        _frame(),
        tmp_path / "raw_outputs",
        reference_lengths={"ref_top": 12},
        analysis_mode="locus",
        extra_uns={"References": {"ref_FASTA_sequence": "ACGCGTACGTAC"}},
    )

    def boom(*args, **kwargs):
        raise RuntimeError("simulated crash mid-dedup")

    monkeypatch.setattr(partitioned_executor_module, "reduce_duplicate_reads", boom)

    output_dir = tmp_path / "preprocess_outputs"
    with pytest.raises(RuntimeError, match="simulated crash mid-dedup"):
        execute_partitioned_preprocessing(raw["spine"], _cfg(), output_dir)

    assert not (output_dir / "spine.h5ad").exists()
    assert (output_dir / "spine.h5ad.partial").exists()


def test_genome_derived_layers_stitch_across_cores_with_absent_read_fill(tmp_path):
    raw = write_raw_store(
        _frame(),
        tmp_path / "raw_outputs",
        reference_lengths={"ref_top": 12},
        analysis_mode="genome",
        genome_tile_size=4,
        genome_tile_halo=1,
        extra_uns={"References": {"ref_FASTA_sequence": "ACGCGTACGTAC"}},
    )
    outputs = execute_partitioned_preprocessing(
        raw["spine"], _cfg(), tmp_path / "preprocess_outputs"
    )

    catalog = pd.read_parquet(outputs["catalog"])
    assert set(catalog["core_start"]) == {0, 4, 8}
    derived = materialize(
        outputs["spine"], references="ref_top", start=3, end=9, layers=["nan_half"]
    )

    assert list(derived.var_names) == ["3", "4", "5", "6", "7", "8"]
    assert derived.layers["nan_half"][0].tolist() == [1.0, 0.5, 0.5, 0.5, 0.5, 0.5]
    assert derived.layers["nan_half"][1].tolist() == [0.5, 0.5, 0.0, 1.0, 1.0, 0.0]


def test_genome_spatial_without_regions_bed_publishes_a_portable_region_catalog(tmp_path):
    """`F27b` changed this contract deliberately.

    A genome-mode reference short enough to render whole now receives a
    fallback locus region instead of nothing. This fixture's reference is 12 bp,
    so it is trivially plottable and now gets one -- which is the intended
    behaviour, not a regression: judging plot feasibility on total read count
    left real 4 kb amplicons unable to produce any dense product.

    What this test actually guards is that the catalog stays *portable* --
    correct columns and dtypes, round-tripping through parquet -- which is
    unchanged.
    """
    raw = write_raw_store(
        _frame(),
        tmp_path / "raw_outputs",
        reference_lengths={"ref_top": 12},
        analysis_mode="genome",
        genome_tile_size=4,
        genome_tile_halo=1,
        extra_uns={"References": {"ref_FASTA_sequence": "ACGCGTACGTAC"}},
    )
    cfg = _cfg()
    cfg.read_len_filter_thresholds = [None, None]
    preprocess = execute_partitioned_preprocessing(
        raw["spine"], cfg, tmp_path / "preprocess_outputs"
    )
    cfg.autocorr_site_types = ["C"]
    cfg.autocorr_max_lag = 4
    cfg.spatial_generate_clustermaps = True
    cfg.spatial_generate_position_matrices = True
    cfg.threads = 1

    spatial = execute_partitioned_spatial(preprocess["spine"], cfg, tmp_path / "spatial_outputs")

    tasks = pd.read_parquet(spatial["task_catalog"])
    regions = pd.read_parquet(spatial["region_catalog"])
    spatial_spine, _ = safe_read_h5ad(spatial["spine"])

    assert not tasks.empty
    assert set(tasks["analysis_mode"]) == {"genome"}
    assert list(regions.columns) == ["reference", "start", "end", "name", "source"]
    assert set(regions["reference"]) == {"ref_top"}, "short genome-mode refs get a fallback region"
    assert list(regions["source"]) == ["locus"]
    assert spatial["manifest"].is_file()
    assert spatial_spine.uns["spatial_region_catalog"] == relative_uns_path(
        spatial["region_catalog"], tmp_path
    )


def test_duplicate_reduction_reconciles_clusters_across_genome_core_boundary(tmp_path):
    frame = pd.DataFrame(
        [
            {
                **_frame().iloc[0].to_dict(),
                "read_id": "lower_quality",
                "reference_start": 2,
                "cigar": "6M",
                "aligned_length": 6,
                "sequence": [1] * 6,
                "quality": [20] * 6,
                "mismatch": [4] * 6,
                "modification_signal": [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
                "read_length": 6,
                "mapped_length": 6,
                "read_quality": 20,
            },
            {
                **_frame().iloc[0].to_dict(),
                "read_id": "higher_quality",
                "reference_start": 3,
                "cigar": "6M",
                "aligned_length": 6,
                "sequence": [1] * 6,
                "quality": [40] * 6,
                "mismatch": [4] * 6,
                "modification_signal": [1.0, 0.0, 1.0, 0.0, 1.0, 0.0],
                "read_length": 6,
                "mapped_length": 6,
                "read_quality": 40,
            },
            {
                **_frame().iloc[0].to_dict(),
                "read_id": "distinct",
                "reference_start": 2,
                "cigar": "6M",
                "aligned_length": 6,
                "sequence": [1] * 6,
                "quality": [30] * 6,
                "mismatch": [4] * 6,
                "modification_signal": [1.0, 0.0, 1.0, 0.0, 1.0, 0.0],
                "read_length": 6,
                "mapped_length": 6,
                "read_quality": 30,
            },
        ]
    )
    raw = write_raw_store(
        frame,
        tmp_path / "raw_outputs",
        reference_lengths={"ref_top": 12},
        analysis_mode="genome",
        genome_tile_size=4,
        genome_tile_halo=1,
        extra_uns={"References": {"ref_FASTA_sequence": "CCCCCCCCCCCC"}},
    )
    cfg = _cfg()
    cfg.mod_target_bases = ["C"]
    cfg.duplicate_detection_site_types = ["C"]
    cfg.duplicate_detection_distance_threshold = 0.1
    cfg.bypass_flag_duplicate_reads = False

    outputs = execute_partitioned_preprocessing(raw["spine"], cfg, tmp_path / "preprocess_outputs")
    obs = pd.read_parquet(outputs["obs"]).set_index("read_id")

    assert bool(obs.loc["lower_quality", "is_duplicate"])
    assert not bool(obs.loc["higher_quality", "is_duplicate"])
    assert not bool(obs.loc["distinct", "is_duplicate"])
    assert (
        obs.loc["lower_quality", "duplicate_cluster_id"]
        == obs.loc["higher_quality", "duplicate_cluster_id"]
    )
    assert obs.loc["lower_quality", "duplicate_cluster_size"] == 2
    assert {
        "fwd_hamming_to_next",
        "rev_hamming_to_prev",
        "sequence__hier_hamming_to_pair",
        "sequence__min_hamming_to_pair",
    }.issubset(obs.columns)
    plot_types = set(pd.read_parquet(outputs["plot_catalog"])["plot_type"])
    assert "hamming_distance_by_reference" in plot_types
    assert "duplicate_cluster_size_histogram" in plot_types


def test_duplicate_detection_never_materializes_more_than_one_chunk_at_once(tmp_path, monkeypatch):
    # Regression test for the real production crash: reduce_duplicate_reads used
    # to materialize an entire (reference, sample) group's read x site matrix in
    # one call, with no chunking axis at all for locus-mode references. A group
    # of 15 reads with duplicate_detection_max_reads_per_window=3 must never be
    # materialized in one piece -- confirms the chunking axis added one level
    # above _process_group actually bounds materialize() calls, not just
    # in-memory array sizes further downstream.
    import smftools.preprocessing.duplicate_detection_dispatch as dispatch_module

    raw = write_raw_store(
        _many_reads_frame(15),
        tmp_path / "raw_outputs",
        reference_lengths={"ref_top": 12},
        analysis_mode="locus",
        extra_uns={"References": {"ref_FASTA_sequence": "ACGCGTACGTAC"}},
    )
    cfg = _cfg()
    cfg.read_len_filter_thresholds = [None, None]
    cfg.bypass_flag_duplicate_reads = False
    cfg.duplicate_detection_site_types = ["C"]
    cfg.duplicate_detection_max_reads_per_window = 3
    cfg.duplicate_detection_min_overlapping_positions = 1
    cfg.mod_target_bases = ["C"]
    # This test observes materialize() calls through a parent-process monkeypatch;
    # multiprocessing behavior is covered separately. Keep execution local so the
    # assertion remains portable and avoids forking a multithreaded pytest process.
    cfg.threads = 1

    materialize_call_sizes = []
    real_materialize = dispatch_module.materialize

    def spy_materialize(spine_path, *, references, read_ids, start, end, layers):
        read_ids = list(read_ids)
        materialize_call_sizes.append(len(read_ids))
        return real_materialize(
            spine_path,
            references=references,
            read_ids=read_ids,
            start=start,
            end=end,
            layers=layers,
        )

    monkeypatch.setattr(dispatch_module, "materialize", spy_materialize)

    execute_partitioned_preprocessing(raw["spine"], cfg, tmp_path / "preprocess_outputs")

    assert materialize_call_sizes  # duplicate detection actually ran
    assert all(size <= 3 for size in materialize_call_sizes)


def test_partitioned_spatial_writes_locus_clustermaps_and_position_matrices(tmp_path):
    raw = write_raw_store(
        _frame(),
        tmp_path / "raw_outputs",
        reference_lengths={"ref_top": 12},
        analysis_mode="locus",
        extra_uns={"References": {"ref_FASTA_sequence": "ACGCGTACGTAC"}},
    )
    cfg = _cfg()
    cfg.read_len_filter_thresholds = [None, None]
    preprocess = execute_partitioned_preprocessing(
        raw["spine"], cfg, tmp_path / "preprocess_outputs"
    )
    cfg.autocorr_site_types = ["C"]
    cfg.autocorr_max_lag = 4
    cfg.autocorr_normalization_method = "pearson"
    cfg.spatial_generate_clustermaps = True
    cfg.spatial_generate_position_matrices = True
    cfg.spatial_matrix_min_reads = 2
    cfg.spatial_clustermap_sortby = "none"
    cfg.layer_for_clustermap_plotting = "nan0_0minus1"
    cfg.clustermap_cmap_c = "coolwarm"
    cfg.clustermap_cmap_gpc = "coolwarm"
    cfg.clustermap_cmap_cpg = "viridis"
    cfg.clustermap_cmap_a = "coolwarm"
    cfg.correlation_matrix_types = ["binary_covariance"]
    cfg.correlation_matrix_site_types = ["GpC_site"]
    cfg.correlation_matrix_cmaps = ["viridis"]
    cfg.correlation_matrix_flip_axes = True
    cfg.correlation_matrix_n_ticks = 4
    cfg.correlation_matrix_tick_fontsize = 6
    cfg.correlation_matrix_tick_rotation = 90
    cfg.rows_per_qc_autocorr_grid = 4
    cfg.threads = 1

    spatial = execute_partitioned_spatial(preprocess["spine"], cfg, tmp_path / "spatial_outputs")

    regions = pd.read_parquet(spatial["region_catalog"])
    assert regions[["reference", "start", "end", "source"]].to_dict("records") == [
        {"reference": "ref_top", "start": 0, "end": 12, "source": "locus"}
    ]
    assert list(spatial["matrix_store"].rglob("*.parquet"))
    matrix_plots = list(
        (tmp_path / "spatial_outputs" / "plots" / "position_correlation").rglob("method=*/*.png")
    )
    assert len(matrix_plots) == len(list(spatial["matrix_store"].rglob("*.parquet")))
    assert all("page" not in path.name for path in matrix_plots)
    plot_catalog = pd.read_parquet(spatial["plot_catalog"])
    plot_types = set(plot_catalog["plot_type"])
    assert "barcode_region_clustermap" in plot_types
    assert "barcode_region_position_matrix" in plot_types
    assert "read_lomb_scargle_metrics" in plot_types
    assert "read_autocorrelation_clustermap" in plot_types
    matrix_catalog = plot_catalog.loc[plot_catalog["plot_type"] == "barcode_region_position_matrix"]
    assert matrix_catalog["sample"].notna().all()

    read_metric_paths = list(spatial["task_store"].rglob("read_metrics.zarr"))
    assert len(read_metric_paths) == 1
    read_metrics, _ = safe_read_zarr(read_metric_paths[0])
    assert set(read_metrics.obs_names) == {"read1", "read2"}
    assert read_metrics.obsm["C_spatial_autocorr"].shape == (2, cfg.autocorr_max_lag + 1)
    assert read_metrics.obsm["C_spatial_autocorr_counts"].shape == (
        2,
        cfg.autocorr_max_lag + 1,
    )
    assert read_metrics.obsm["C_lomb_scargle_power"].shape == (2, 321)
    assert set(read_metrics.obs["C_ls_status"]) == {"insufficient_sites_or_signal"}
    assert list(read_metrics.uns["C_spatial_autocorr_lags"]) == list(
        range(cfg.autocorr_max_lag + 1)
    )
    assert pd.read_parquet(spatial["read_autocorrelation_axis"])["lag_bp"].tolist() == list(
        range(cfg.autocorr_max_lag + 1)
    )
    spatial_spine, _ = safe_read_h5ad(spatial["spine"])
    assert spatial_spine.uns["spatial_task_store"] == relative_uns_path(
        spatial["task_store"], tmp_path
    )

    # materialize(read_metrics=...) re-attaches spatial's per-read outputs -- a
    # later stage (or the project layer) can pull them back from spatial's spine
    # without needing to know spatial's internal task-store layout.
    with_metrics = materialize(spatial["spine"], references="ref_top", read_metrics=True)
    assert set(with_metrics.obs["C_ls_status"]) == {"insufficient_sites_or_signal"}
    # C_n_sites is int-sourced; every read is covered by the one spatial task here,
    # but the absent-fill path (float, not int) must still hold for reads a task
    # doesn't cover -- an int dtype can't represent that and silently corrupts
    # instead of raising.
    assert with_metrics.obs["C_n_sites"].dtype == np.float64
    assert with_metrics.obsm["C_spatial_autocorr"].shape == (2, cfg.autocorr_max_lag + 1)
    assert with_metrics.obsm["C_lomb_scargle_power"].shape == (2, 321)
    assert list(with_metrics.uns["C_spatial_autocorr_lags"]) == list(
        range(cfg.autocorr_max_lag + 1)
    )

    # Backward compat: a spatial task_catalog.parquet written before the
    # group_path/obsm_keys rename (read_metrics_path only) must still resolve
    # correctly -- no forced backfill for already-registered experiments.
    legacy_catalog = pd.read_parquet(spatial["task_catalog"])
    legacy_catalog = legacy_catalog.rename(columns={"group_path": "read_metrics_path"}).drop(
        columns=["obsm_keys"]
    )
    legacy_catalog.to_parquet(spatial["task_catalog"], index=False)
    legacy_metrics = materialize(spatial["spine"], references="ref_top", read_metrics=True)
    assert legacy_metrics.obsm["C_spatial_autocorr"].shape == (2, cfg.autocorr_max_lag + 1)

    # Off by default, and filterable to a name subset.
    without_metrics = materialize(spatial["spine"], references="ref_top")
    assert "C_ls_status" not in without_metrics.obs
    assert "C_spatial_autocorr" not in without_metrics.obsm

    filtered = materialize(
        spatial["spine"], references="ref_top", read_metrics={"C_spatial_autocorr"}
    )
    assert "C_spatial_autocorr" in filtered.obsm
    assert "C_lomb_scargle_power" not in filtered.obsm
    assert "C_ls_status" not in filtered.obs


def test_cap_clustermap_rows_bounds_hierarchical_clustering_input():
    # Regression test: _plot_read_metric_clustermaps used to hand every read
    # in a barcode straight to scipy's hierarchical linkage (O(n^2) memory,
    # worse-than-quadratic time). On a real busy barcode (~27,000 reads for
    # one 6B6_top barcode) this turned one read-metric clustermap PNG into a
    # multi-minute single-threaded stall observed live in production.
    rng = np.random.default_rng(0)
    matrix = rng.random((10_000, 5))

    uncapped = _cap_clustermap_rows(matrix, max_rows=20_000)
    assert uncapped is matrix

    capped = _cap_clustermap_rows(matrix, max_rows=50)
    assert capped.shape == (50, 5)
    # Every kept row must be a real row from the source matrix, not fabricated.
    assert all((matrix == row).all(axis=1).any() for row in capped)

    # Reproducible: same seed -> identical selection, matching
    # subsample_reads_for_plot/subsample_read_ids's convention elsewhere.
    again = _cap_clustermap_rows(matrix, max_rows=50)
    np.testing.assert_array_equal(capped, again)

    assert _cap_clustermap_rows(matrix, max_rows=None) is matrix
    assert _cap_clustermap_rows(matrix, max_rows=0) is matrix


def test_position_matrix_estimate_accounts_for_methods_barcodes_and_transients():
    assert _position_matrix_estimated_bytes(100, n_methods=2, n_barcodes=3) == (
        100 * 100 * 8 * 2 * 3 * 3
    )
    with pytest.raises(ValueError, match="max_width"):
        _validate_position_matrix_budget(
            "ref",
            0,
            101,
            n_methods=1,
            n_barcodes=1,
            max_width=100,
            max_bytes=1024**3,
        )
    with pytest.raises(ValueError, match="max_mb"):
        _validate_position_matrix_budget(
            "ref",
            0,
            100,
            n_methods=2,
            n_barcodes=3,
            max_width=100,
            max_bytes=1,
        )


def test_partitioned_spatial_task_keeps_site_values_float32(tmp_path, monkeypatch):
    # Regression test: execute_spatial_task used to build
    # np.asarray(core.X, dtype=float)[:, site_mask] -- upcasting the *entire*
    # locus-width window to float64 before masking down to the actual site
    # columns. core.X is already float32 binary/NaN data, and nothing
    # downstream needs float64 at this stage (binary_autocorrelation_with_spacing
    # and analyze_ls_periodicity_direct each upcast per-read, on the smaller
    # already-masked row, only when they need to). Confirmed on real data this
    # was a major contributor to spatial workers reaching 5.5-6.9GB RSS against
    # a 512MB per-task budget. Capture the dtype actually reaching the
    # per-read ACF call to guard against the wasteful upcast creeping back in.
    import smftools.tools.partitioned_spatial as partitioned_spatial_module

    raw = write_raw_store(
        _frame(),
        tmp_path / "raw_outputs",
        reference_lengths={"ref_top": 12},
        analysis_mode="locus",
        extra_uns={"References": {"ref_FASTA_sequence": "ACGCGTACGTAC"}},
    )
    cfg = _cfg()
    cfg.read_len_filter_thresholds = [None, None]
    preprocess = execute_partitioned_preprocessing(
        raw["spine"], cfg, tmp_path / "preprocess_outputs"
    )
    cfg.autocorr_site_types = ["C"]
    cfg.spatial_generate_clustermaps = False
    cfg.spatial_generate_position_matrices = False

    seen_dtypes = []
    real_acf = partitioned_spatial_module.binary_autocorrelation_with_spacing

    def spy_acf(row, *args, **kwargs):
        seen_dtypes.append(row.dtype)
        return real_acf(row, *args, **kwargs)

    monkeypatch.setattr(partitioned_spatial_module, "binary_autocorrelation_with_spacing", spy_acf)

    execute_partitioned_spatial(preprocess["spine"], cfg, tmp_path / "spatial_outputs")

    assert seen_dtypes
    assert all(dtype == np.float32 for dtype in seen_dtypes)


def _many_reads_frame(n_reads: int) -> pd.DataFrame:
    rows = []
    for i in range(n_reads):
        rows.append(
            {
                "read_id": f"read{i}",
                "reference": "ref",
                "Reference_strand": "ref_top",
                "barcode": "bc1",
                "sample": "bc1",
                "reference_start": 0,
                "cigar": "4M",
                "aligned_length": 4,
                "sequence": [0, 1, 2, 3],
                "quality": [30, 30, 30, 30],
                "mismatch": [4, 4, 4, 4],
                "modification_signal": [float(i % 2), np.nan, float((i + 1) % 2), 1.0],
                "read_length": 4,
                "mapped_length": 4,
                "reference_length": 12,
                "read_quality": 30,
                "mapping_quality": 60,
                "read_length_to_reference_length_ratio": 4 / 12,
                "mapped_length_to_reference_length_ratio": 4 / 12,
                "mapped_length_to_read_length_ratio": 1.0,
            }
        )
    return pd.DataFrame(rows)


def test_partitioned_spatial_plot_read_metric_clustermaps_caps_rows(tmp_path, monkeypatch):
    # Integration-level companion to test_cap_clustermap_rows_bounds_hierarchical_
    # clustering_input: confirms _plot_read_metric_clustermaps actually wires
    # clustermap_max_reads_per_plot into the values it hands to
    # _plot_read_profile_clustermap (and therefore into _clustered_row_order's
    # hierarchical linkage), not just that the helper function works in isolation.
    import smftools.tools.partitioned_spatial as partitioned_spatial_module
    from smftools.informatics import partition_query

    raw = write_raw_store(
        _many_reads_frame(40),
        tmp_path / "raw_outputs",
        reference_lengths={"ref_top": 12},
        analysis_mode="locus",
        extra_uns={"References": {"ref_FASTA_sequence": "ACGCGTACGTAC"}},
    )
    cfg = _cfg()
    cfg.read_len_filter_thresholds = [None, None]
    preprocess = execute_partitioned_preprocessing(
        raw["spine"], cfg, tmp_path / "preprocess_outputs"
    )
    cfg.autocorr_site_types = ["C"]
    cfg.autocorr_max_lag = 4
    cfg.autocorr_normalization_method = "pearson"
    cfg.spatial_generate_clustermaps = False
    cfg.spatial_generate_position_matrices = False
    cfg.rows_per_qc_autocorr_grid = 4
    cfg.threads = 1
    cfg.clustermap_max_reads_per_plot = 3

    seen_row_counts = []
    loaded_row_counts = []
    real_plot = partitioned_spatial_module._plot_read_profile_clustermap
    real_subset = partition_query.read_zarr_subset

    def spy_plot(values, *args, **kwargs):
        seen_row_counts.append(values.shape[0])
        return real_plot(values, *args, **kwargs)

    def spy_subset(*args, row_indices=None, **kwargs):
        loaded_row_counts.append(len(row_indices))
        return real_subset(*args, row_indices=row_indices, **kwargs)

    monkeypatch.setattr(partitioned_spatial_module, "_plot_read_profile_clustermap", spy_plot)
    monkeypatch.setattr(partition_query, "read_zarr_subset", spy_subset)

    execute_partitioned_spatial(preprocess["spine"], cfg, tmp_path / "spatial_outputs")

    assert seen_row_counts
    assert all(count <= 3 for count in seen_row_counts)
    assert loaded_row_counts
    assert all(count <= 3 for count in loaded_row_counts)


def test_partitioned_spatial_clustermaps_apply_reindexing_offsets(tmp_path, monkeypatch):
    # reindex_references_adata (previously only wired into the legacy,
    # non-partitioned pipeline -- see preprocessing/reindex_references_adata.py)
    # should now run before spatial clustermap plotting: it's purely additive
    # (writes a new var display column, never touches X/layers), so it's safe
    # to run per region materialization.
    import smftools.plotting as plotting_pkg

    raw = write_raw_store(
        _frame(),
        tmp_path / "raw_outputs",
        reference_lengths={"ref_top": 12},
        analysis_mode="locus",
        extra_uns={"References": {"ref_FASTA_sequence": "ACGCGTACGTAC"}},
    )
    cfg = _cfg()
    cfg.read_len_filter_thresholds = [None, None]
    preprocess = execute_partitioned_preprocessing(
        raw["spine"], cfg, tmp_path / "preprocess_outputs"
    )
    cfg.spatial_generate_clustermaps = True
    cfg.reindexing_offsets = {"ref_top": 1000}
    cfg.reindexed_var_suffix = "reindexed"

    captured = {}

    def fake_raw_clustermap(adata, *args, index_col_suffix=None, **kwargs):
        captured["var"] = adata.var.copy()
        captured["index_col_suffix"] = index_col_suffix

    monkeypatch.setattr(plotting_pkg, "combined_raw_clustermap", fake_raw_clustermap)

    execute_partitioned_spatial(preprocess["spine"], cfg, tmp_path / "spatial_outputs")

    assert captured["index_col_suffix"] == "reindexed"
    reindexed_col = captured["var"]["ref_top_reindexed"]
    var_coords = captured["var"].index.astype(int)
    assert (reindexed_col.astype(int) == var_coords + 1000).all()


def test_partitioned_spatial_position_matrices_apply_reindexing_offsets(tmp_path, monkeypatch):
    # index_suffix used to only be computed inside the spatial_generate_clustermaps
    # block, so compute_positionwise_statistics never received it when clustermaps
    # were disabled -- confirm it's now wired regardless of that flag.
    import smftools.tools.position_stats as position_stats_module

    raw = write_raw_store(
        _frame(),
        tmp_path / "raw_outputs",
        reference_lengths={"ref_top": 12},
        analysis_mode="locus",
        extra_uns={"References": {"ref_FASTA_sequence": "ACGCGTACGTAC"}},
    )
    cfg = _cfg()
    cfg.read_len_filter_thresholds = [None, None]
    preprocess = execute_partitioned_preprocessing(
        raw["spine"], cfg, tmp_path / "preprocess_outputs"
    )
    cfg.spatial_generate_clustermaps = False
    cfg.spatial_generate_position_matrices = True
    cfg.reindexing_offsets = {"ref_top": 1000}
    cfg.reindexed_var_suffix = "reindexed"

    captured = {}

    def fake_compute_positionwise_statistics(adata, *args, index_col_suffix=None, **kwargs):
        captured["var"] = adata.var.copy()
        captured["index_col_suffix"] = index_col_suffix

    monkeypatch.setattr(
        position_stats_module,
        "compute_positionwise_statistics",
        fake_compute_positionwise_statistics,
    )

    execute_partitioned_spatial(preprocess["spine"], cfg, tmp_path / "spatial_outputs")

    assert captured["index_col_suffix"] == "reindexed"
    reindexed_col = captured["var"]["ref_top_reindexed"]
    var_coords = captured["var"].index.astype(int)
    assert (reindexed_col.astype(int) == var_coords + 1000).all()


def test_read_spatial_statistics_saves_known_direct_periodicity():
    rng = np.random.default_rng(42)
    positions = np.sort(rng.choice(4000, size=300, replace=False)).astype(float)
    probability = 0.5 + 0.4 * np.cos(2 * np.pi * positions / 185.0)
    values = (rng.random((1, len(positions))) < probability).astype(float)
    cfg = SimpleNamespace(
        autocorr_max_lag=300,
        autocorr_normalization_method="pearson",
        spatial_save_read_autocorrelation=True,
        spatial_compute_read_lomb_scargle=True,
        spatial_lomb_scargle_period_range_bp=[80, 400],
        spatial_lomb_scargle_peak_range_bp=[150, 250],
        spatial_lomb_scargle_poly_degree=2,
        spatial_lomb_scargle_min_sites=40,
    )

    result = _compute_read_spatial_statistics(values, positions, cfg)

    assert result["autocorrelation"].shape == (1, 301)
    assert result["pair_counts"].shape == (1, 301)
    assert result["status"].tolist() == ["ok"]
    assert 150 <= result["ls_nrl_bp"][0] <= 250
    assert result["ls_peak_power"][0] > 0
    assert result["periodogram_power"].shape == (1, 321)
