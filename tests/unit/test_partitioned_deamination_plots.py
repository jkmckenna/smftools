"""Tests for the deamination segment panels.

The module had no tests, which is how an unbounded read of ``events.parquet``
shipped: that file carries one row per molecule per informative position, so a
production run reached 2,452,110,377 rows -- about 851 GiB once materialized in
pandas -- to draw panels capped at 10,000 reads each. Reading it whole killed
two experiments' preprocess stage. The tests here pin the two properties that
prevent a repeat: only the selected reads' events are ever read, and only the
columns the panels use.
"""

from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest

from smftools.preprocessing import partitioned_deamination_plots as plots


def _write_store(deamination_dir, segments: pd.DataFrame, events: pd.DataFrame) -> None:
    """Lay out a task_store the way `partitioned_deamination` publishes one."""
    task_store = deamination_dir / "task_store" / "task=0"
    task_store.mkdir(parents=True)
    segments.to_parquet(task_store / "segments.parquet", index=False)
    events.to_parquet(task_store / "events.parquet", index=False)


def _segments(read_ids: list[str]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "experiment_uid": ["exp"] * len(read_ids),
            "read_id": read_ids,
            "molecule_uid": [f"mol-{read_id}" for read_id in read_ids],
            "reference": ["ref_top"] * len(read_ids),
            "start": [0] * len(read_ids),
            "end": [9] * len(read_ids),
            "strand": ["top"] * len(read_ids),
            "n_observations": [10] * len(read_ids),
            "n_converted": [5] * len(read_ids),
        }
    )


def _events(read_ids: list[str], *, positions_per_read: int = 4) -> pd.DataFrame:
    rows = []
    for read_id in read_ids:
        for position in range(positions_per_read):
            rows.append(
                {
                    "experiment_uid": "exp",
                    "read_id": read_id,
                    "molecule_uid": f"mol-{read_id}",
                    "reference": "ref_top",
                    "position": position,
                    "strand": "top",
                    # Alternating, so a test can tell the converted filter apart
                    # from the read filter.
                    "converted": bool(position % 2 == 0),
                }
            )
    return pd.DataFrame(rows)


def test_read_events_for_returns_only_selected_reads(tmp_path):
    deamination = tmp_path / "deamination"
    read_ids = [f"read-{index}" for index in range(10)]
    _write_store(deamination, _segments(read_ids), _events(read_ids))

    frame = plots._read_events_for(deamination, {"read-2", "read-7"})

    assert set(frame["read_id"]) == {"read-2", "read-7"}


def test_read_events_for_returns_only_converted_rows(tmp_path):
    deamination = tmp_path / "deamination"
    read_ids = [f"read-{index}" for index in range(4)]
    _write_store(deamination, _segments(read_ids), _events(read_ids))

    frame = plots._read_events_for(deamination, set(read_ids))

    # Positions 0 and 2 of each read were written converted, 1 and 3 were not:
    # the unconverted rows become no overlay mark, so they are never built.
    assert frame["converted"].all()
    assert sorted(frame["position"].unique()) == [0, 2]


def test_read_events_for_reads_only_the_columns_the_panels_use(tmp_path):
    deamination = tmp_path / "deamination"
    read_ids = ["read-0", "read-1"]
    _write_store(deamination, _segments(read_ids), _events(read_ids))

    frame = plots._read_events_for(deamination, {"read-0"})

    assert list(frame.columns) == plots._EVENT_COLUMNS
    # molecule_uid and experiment_uid are the expensive ones: a Python string
    # object per row, for identity the panels never consult.
    assert "molecule_uid" not in frame.columns
    assert "experiment_uid" not in frame.columns


def test_read_events_for_reads_nothing_without_a_selection(tmp_path):
    deamination = tmp_path / "deamination"
    read_ids = ["read-0", "read-1"]
    _write_store(deamination, _segments(read_ids), _events(read_ids))

    def fail(*args, **kwargs):  # pragma: no cover - only runs on regression
        raise AssertionError("events.parquet was opened for an empty selection")

    import pyarrow.parquet

    original = pyarrow.parquet.read_table
    pyarrow.parquet.read_table = fail
    try:
        frame = plots._read_events_for(deamination, set())
    finally:
        pyarrow.parquet.read_table = original

    assert frame.empty


def test_read_shards_prunes_segment_columns(tmp_path):
    deamination = tmp_path / "deamination"
    read_ids = ["read-0", "read-1"]
    _write_store(deamination, _segments(read_ids), _events(read_ids))

    frame = plots._read_shards(deamination, "segments.parquet", columns=plots._SEGMENT_COLUMNS)

    assert list(frame.columns) == plots._SEGMENT_COLUMNS
    assert len(frame) == len(read_ids)


def test_read_shards_on_a_missing_artifact_is_empty(tmp_path):
    frame = plots._read_shards(tmp_path / "absent", "events.parquet")
    assert frame.empty


def test_events_are_read_once_for_the_post_qc_selection(tmp_path, monkeypatch):
    """The read filter must cover the analysed population, and nothing wider.

    This is the regression guard. Before the fix the events were read before
    any selection existed, so the filter could not have been applied even in
    principle; the panels then narrowed an already-materialized frame.
    """
    from smftools.cli.stage_artifacts import prepare_analysis_plot_layout

    deamination = tmp_path / "deamination"
    kept = [f"read-{index}" for index in range(6)]
    # Carries segments and events but fails QC, so no panel ever draws it.
    dropped = ["read-dropped"]
    all_reads = kept + dropped
    _write_store(deamination, _segments(all_reads), _events(all_reads))

    obs_path = tmp_path / "obs.parquet"
    pd.DataFrame(
        {
            "read_id": all_reads,
            "Reference_strand": ["ref_top"] * len(all_reads),
            "Sample": ["sample-a"] * len(all_reads),
            "passes_qc": [True] * len(kept) + [False] * len(dropped),
        }
    ).to_parquet(obs_path, index=False)

    asked: list[set[str]] = []
    real_read_events_for = plots._read_events_for

    def spy(directory, read_ids):
        asked.append(set(read_ids))
        return real_read_events_for(directory, read_ids)

    monkeypatch.setattr(plots, "_read_events_for", spy)
    monkeypatch.setattr(
        plots, "plot_variant_segment_clustermaps", lambda *args, **kwargs: [], raising=False
    )
    # The renderer is imported inside the function, so patch it at the source.
    import smftools.plotting

    monkeypatch.setattr(
        smftools.plotting, "plot_variant_segment_clustermaps", lambda *args, **kwargs: []
    )

    layout = prepare_analysis_plot_layout(tmp_path / "stage", stage="preprocess")
    plots.generate_deamination_segment_plots(
        deamination,
        obs_path,
        layout,
        cfg=SimpleNamespace(clustermap_max_reads_per_plot=10000, threads=1),
    )

    assert len(asked) == 1, "events.parquet should be scanned once for every panel"
    assert asked[0] == set(kept)
    assert "read-dropped" not in asked[0]


@pytest.mark.parametrize("cap", [2, 3])
def test_the_read_cap_bounds_what_is_read(tmp_path, monkeypatch, cap):
    """A smaller cap must shrink the read set, not just the drawn rows."""
    from smftools.cli.stage_artifacts import prepare_analysis_plot_layout

    deamination = tmp_path / "deamination"
    read_ids = [f"read-{index}" for index in range(12)]
    _write_store(deamination, _segments(read_ids), _events(read_ids))

    obs_path = tmp_path / "obs.parquet"
    pd.DataFrame(
        {
            "read_id": read_ids,
            "Reference_strand": ["ref_top"] * len(read_ids),
            "Sample": ["sample-a"] * len(read_ids),
            "passes_qc": [True] * len(read_ids),
        }
    ).to_parquet(obs_path, index=False)

    asked: list[set[str]] = []
    real_read_events_for = plots._read_events_for
    monkeypatch.setattr(
        plots,
        "_read_events_for",
        lambda directory, ids: (asked.append(set(ids)), real_read_events_for(directory, ids))[1],
    )
    import smftools.plotting

    monkeypatch.setattr(
        smftools.plotting, "plot_variant_segment_clustermaps", lambda *args, **kwargs: []
    )

    layout = prepare_analysis_plot_layout(tmp_path / "stage", stage="preprocess")
    plots.generate_deamination_segment_plots(
        deamination,
        obs_path,
        layout,
        cfg=SimpleNamespace(clustermap_max_reads_per_plot=cap, threads=1),
    )

    assert len(asked[0]) == cap
