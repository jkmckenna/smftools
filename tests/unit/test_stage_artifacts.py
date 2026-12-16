import json

import pandas as pd
import pytest

from smftools.cli.stage_artifacts import (
    prepare_analysis_plot_layout,
    prepare_stage_plot_layout,
    register_plot_artifact,
    write_plot_source_manifest,
)


def test_stage_plot_layout_and_catalog_registration(tmp_path):
    source_spine = tmp_path / "raw" / "spine.h5ad"
    layout = prepare_stage_plot_layout(
        tmp_path / "preprocess",
        stage="preprocess",
        source_spine=source_spine,
        categories=("read_qc", "coverage"),
    )
    plot = layout.categories["coverage"] / "ref_top_0_100.png"
    plot.touch()
    register_plot_artifact(
        layout,
        plot,
        stage="preprocess",
        category="coverage",
        plot_type="valid_fraction",
        reference="ref_top",
        core_start=0,
        core_end=100,
    )

    assert set(layout.categories) == {"read_qc", "coverage"}
    context = json.loads(layout.context.read_text())
    assert context["stage"] == "preprocess"
    assert context["source_spine"] == str(source_spine.resolve())
    catalog = pd.read_parquet(layout.catalog)
    assert len(catalog) == 1
    assert catalog.iloc[0]["path"] == "plots/coverage/ref_top_0_100.png"
    assert catalog.iloc[0]["reference"] == "ref_top"


def test_plot_registration_rejects_external_path(tmp_path):
    layout = prepare_stage_plot_layout(tmp_path / "stage", stage="variant")
    external = tmp_path / "outside.png"
    external.touch()

    with pytest.raises(ValueError, match="inside the stage"):
        register_plot_artifact(
            layout,
            external,
            stage="variant",
            category="global",
            plot_type="summary",
        )


def test_analysis_stage_uses_specific_plot_categories(tmp_path):
    layout = prepare_analysis_plot_layout(tmp_path / "spatial", stage="spatial")

    assert set(layout.categories) == {
        "clustermaps",
        "autocorrelation",
        "periodicity",
        "rolling_metrics",
        "position_correlation",
        "embeddings",
        "diagnostics",
    }


def test_plot_catalog_links_deterministic_source_manifest(tmp_path):
    layout = prepare_analysis_plot_layout(tmp_path / "hmm", stage="hmm")
    plot = layout.categories["clustermaps"] / "region.png"
    plot.touch()
    manifest = write_plot_source_manifest(
        layout,
        plot,
        stage="hmm",
        plot_type="feature",
        region={
            "reference": "ref_top",
            "start": 3,
            "end": 8,
            "task_ids": ["left", "right"],
            "artifact_paths": ["left.zarr", "right.zarr"],
            "model_ids": ["model-a"],
        },
        layers=["raw", "feature"],
        selection_seed=7,
        selection_sha256="abc",
        selected_molecule_uids=["molecule-1"],
    )
    register_plot_artifact(
        layout,
        plot,
        stage="hmm",
        category="clustermaps",
        plot_type="feature",
        reference="ref_top",
        core_start=3,
        core_end=8,
        source_manifest=manifest,
    )

    payload = json.loads(manifest.read_text())
    catalog = pd.read_parquet(layout.catalog)
    assert payload["region"]["task_ids"] == ["left", "right"]
    assert payload["selection_seed"] == 7
    assert catalog.iloc[0]["source_manifest"] == manifest.relative_to(tmp_path / "hmm").as_posix()


def test_plot_selection_is_stored_once_and_shared(tmp_path):
    """Plots sharing a selection share one selection file, not one copy each.

    Measured motivation: one 260820 HMM generation held 830 manifests over 9
    distinct selections, and the inlined uid list was 99.5% of every file --
    616 MB where storing each selection once costs 3.5 MB.
    """
    import json

    from smftools.cli.stage_artifacts import read_plot_source_manifest

    layout = prepare_analysis_plot_layout(tmp_path / "hmm", stage="hmm")
    uids = [f"mol-{i:05d}" for i in range(500)]
    manifests = []
    for index in range(3):
        plot = layout.categories["clustermaps"] / f"region-{index}.png"
        plot.touch()
        manifests.append(
            write_plot_source_manifest(
                layout,
                plot,
                stage="hmm",
                plot_type="feature",
                region={"reference": "ref_top", "core_start": 0, "core_end": 100},
                selection_seed=7,
                selection_sha256="a" * 64,
                selected_molecule_uids=uids,
            )
        )

    # Three manifests, one selection file between them.
    assert len(list((layout.root / "selections").glob("*.json"))) == 1
    assert len({m.name for m in manifests}) == 3

    for manifest in manifests:
        payload = json.loads(manifest.read_text())
        # The expensive field is not in the per-plot file any more...
        assert "selected_molecule_uids" not in payload
        assert payload["molecule_count"] == 500
        assert payload["selection_sha256"] == "a" * 64
        # ...but the reader still produces it.
        assert read_plot_source_manifest(manifest)["selected_molecule_uids"] == uids

    # A manifest is now far smaller than the selection it points at.
    assert (
        manifests[0].stat().st_size
        < (layout.root / "selections" / f"{'a' * 64}.json").stat().st_size
    )


def test_read_plot_source_manifest_accepts_schema_1(tmp_path):
    """Old generations inlined the uids; they must stay readable unchanged."""
    import json

    from smftools.cli.stage_artifacts import read_plot_source_manifest

    path = tmp_path / "hmm" / "plots" / "source_manifests" / "plot-legacy.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"schema_version": 1, "selected_molecule_uids": ["a", "b"]}))
    assert read_plot_source_manifest(path)["selected_molecule_uids"] == ["a", "b"]


def test_read_plot_source_manifest_rejects_a_missing_selection(tmp_path):
    """A manifest claiming provenance it cannot produce is an error, not an empty list."""
    import json

    from smftools.cli.stage_artifacts import read_plot_source_manifest

    path = tmp_path / "hmm" / "plots" / "source_manifests" / "plot-x.json"
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps({"schema_version": 2, "selection_path": "plots/selections/gone.json"})
    )
    with pytest.raises(RuntimeError, match="selection file is missing"):
        read_plot_source_manifest(path)
