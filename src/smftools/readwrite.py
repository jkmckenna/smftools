## readwrite ##
from __future__ import annotations

import json
import os
import re
import tempfile
import warnings
from pathlib import Path
from typing import Any, Iterable, List, Sequence, Union

import anndata as ad
import pandas as pd
from Bio import SeqIO

from smftools.logging_utils import get_logger

logger = get_logger(__name__)


######################################################################################################
## Datetime functionality
def date_string():
    """
    Each time this is called, it returns the current date string
    """
    from datetime import datetime

    current_date = datetime.now()
    date_string = current_date.strftime("%Y%m%d")
    date_string = date_string[2:]
    return date_string


def time_string():
    """
    Each time this is called, it returns the current time string
    """
    from datetime import datetime

    current_time = datetime.now()
    return current_time.strftime("%H:%M:%S")


######################################################################################################


######################################################################################################
## General file and directory handling
def make_dirs(directories: Union[str, Path, Iterable[Union[str, Path]]]) -> None:
    """
    Create one or multiple directories.

    Parameters
    ----------
    directories : str | Path | list/iterable of str | Path
        Paths of directories to create. If a file path is passed,
        the parent directory is created.

    Returns
    -------
    None
    """

    # allow user to pass a single string/Path
    if isinstance(directories, (str, Path)):
        directories = [directories]

    for d in directories:
        p = Path(d)

        # If someone passes in a file path, make its parent
        if p.suffix:  # p.suffix != "" means it's a file
            p = p.parent

        p.mkdir(parents=True, exist_ok=True)


def atomic_write_json(
    path: str | Path,
    payload: Any,
    *,
    indent: int | None = 2,
    sort_keys: bool = True,
    default=str,
) -> Path:
    """Atomically publish JSON using a temporary file on the target filesystem.

    The temporary file is flushed and synchronized before :func:`os.replace`
    publishes it. If serialization or publication fails, an existing target is
    left untouched and the temporary file is removed.

    Args:
        path: Final JSON path.
        payload: JSON-serializable value.
        indent: Indentation passed to :func:`json.dump`.
        sort_keys: Whether to sort mapping keys.
        default: Fallback serializer for otherwise unsupported values.

    Returns:
        The final path.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(file_descriptor, "w", encoding="utf-8") as handle:
            json.dump(
                payload,
                handle,
                indent=indent,
                sort_keys=sort_keys,
                default=default,
            )
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise
    return path


def add_or_update_column_in_csv(
    csv_path: str | Path,
    column_name: str,
    values,
    index: bool = False,
):
    """
    Add (or overwrite) a column in a CSV file.
    If the CSV does not exist, create it containing only that column.

    Parameters
    ----------
    csv_path : str | Path
        Path to the CSV file.
    column_name : str
        Name of the column to add or update.
    values : list | scalar | callable
        - If list/Series: must match the number of rows.
        - If scalar: broadcast to all rows (or single-row CSV if new file).
        - If callable(df): function should return the column values based on df.
    index : bool
        Whether to write the pandas index into the CSV. Default False.

    Returns
    -------
    pd.DataFrame : the updated DataFrame.
    """
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    # Case 1 — CSV does not exist → create it
    if not csv_path.exists():
        if hasattr(values, "__len__") and not isinstance(values, str):
            df = pd.DataFrame({column_name: list(values)})
        else:
            df = pd.DataFrame({column_name: [values]})
        df.to_csv(csv_path, index=index)
        return df

    # Case 2 — CSV exists → load + modify
    df = pd.read_csv(csv_path)

    # If values is callable, call it with df
    if callable(values):
        values = values(df)

    # Broadcast scalar
    if not hasattr(values, "__len__") or isinstance(values, str):
        df[column_name] = values
        df.to_csv(csv_path, index=index)
        return df

    # Sequence case: lengths must match
    if len(values) != len(df):
        raise ValueError(
            f"Length mismatch: CSV has {len(df)} rows but values has {len(values)} entries."
        )

    df[column_name] = list(values)
    df.to_csv(csv_path, index=index)
    return df


######################################################################################################

######################################################################################################
## Numpy, Pandas, Anndata functionality


def adata_to_df(adata, layer=None):
    """
    Convert an AnnData object into a Pandas DataFrame.

    Parameters:
        adata (AnnData): The input AnnData object.
        layer (str, optional): The layer to extract. If None, uses adata.X.

    Returns:
        pd.DataFrame: A DataFrame where rows are observations and columns are positions.
    """
    import pandas as pd

    # Validate that the requested layer exists
    if layer and layer not in adata.layers:
        raise ValueError(f"Layer '{layer}' not found in adata.layers.")

    # Extract the data matrix
    data_matrix = adata.layers.get(layer, adata.X)

    # Ensure matrix is dense (handle sparse formats)
    if hasattr(data_matrix, "toarray"):
        data_matrix = data_matrix.toarray()

    # Ensure obs and var have unique indices
    if adata.obs.index.duplicated().any():
        raise ValueError(
            "Duplicate values found in `adata.obs.index`. Ensure unique observation indices."
        )

    if adata.var.index.duplicated().any():
        raise ValueError(
            "Duplicate values found in `adata.var.index`. Ensure unique variable indices."
        )

    # Convert to DataFrame
    df = pd.DataFrame(data_matrix, index=adata.obs.index, columns=adata.var.index)

    return df


def save_matrix(matrix, save_name):
    """
    Input: A numpy matrix and a save_name
    Output: A txt file representation of the data matrix
    """
    import numpy as np

    np.savetxt(f"{save_name}.txt", matrix)


def _harmonize_var_schema(adatas: List[ad.AnnData]) -> None:
    """
    In-place:
      - Make every AnnData.var have the *union* of columns.
      - Normalize dtypes so columns can hold NaN and round-trip via HDF5:
          * ints -> float64 (to support NaN)
          * objects -> try numeric->float64, else pandas 'string'
    """
    import numpy as np

    # 1) Union of all .var columns
    all_cols = set()
    for a in adatas:
        all_cols.update(a.var.columns)
    all_cols = list(all_cols)

    # 2) Add any missing columns as float64 NaN
    for a in adatas:
        missing = [c for c in all_cols if c not in a.var.columns]
        for c in missing:
            a.var[c] = np.nan  # becomes float64 by default

    # 3) Normalize dtypes per AnnData so concat doesn't create mixed/object columns
    for a in adatas:
        for c in a.var.columns:
            s = a.var[c]
            dt = s.dtype

            # Integer/unsigned -> float64 (so NaN fits)
            if dt.kind in ("i", "u"):
                a.var[c] = s.astype("float64")
                continue

            # Object -> numeric if possible; else pandas 'string'
            if dt == "O":
                try:
                    s_num = pd.to_numeric(s, errors="raise")
                    a.var[c] = s_num.astype("float64")
                except Exception:
                    a.var[c] = s.astype("string")

    # Optional: ensure consistent column order (sorted + stable)
    # Not required, but can make diffs easier to read:
    all_cols_sorted = sorted(all_cols)
    for a in adatas:
        a.var = a.var.reindex(columns=all_cols_sorted)


_STAGE_SUFFIXES = {
    "_variant": "variant",
    "_hmm": "hmm",
    "_spatial": "spatial",
    "_latent": "latent",
    "_chimeric": "chimeric",
    "_preprocessed_duplicates_removed": "pp_dedup",
    "_preprocessed": "pp",
}


def _detect_stage_from_paths(h5_paths: list[Path]) -> str | None:
    """Detect pipeline stage from input filenames.

    Strips ``.h5ad.gz`` / ``.h5ad`` suffix from each filename, then checks
    which ``_STAGE_SUFFIXES`` key the stem ends with.  If all inputs agree,
    returns the corresponding stage key.  If mixed or unknown, logs a warning
    and returns ``None``.
    """
    detected: set[str] = set()
    # Sort longest suffixes first so e.g. _preprocessed_duplicates_removed
    # matches before _preprocessed
    ordered_keys = sorted(_STAGE_SUFFIXES.keys(), key=len, reverse=True)

    for p in h5_paths:
        name = p.name
        # Strip .h5ad.gz or .h5ad
        if name.endswith(".h5ad.gz"):
            stem = name[: -len(".h5ad.gz")]
        elif name.endswith(".h5ad"):
            stem = name[: -len(".h5ad")]
        else:
            stem = p.stem

        matched = False
        for suffix_key in ordered_keys:
            if stem.endswith(suffix_key):
                detected.add(_STAGE_SUFFIXES[suffix_key])
                matched = True
                break
        if not matched:
            detected.add("unknown")

    if len(detected) == 1:
        stage = detected.pop()
        if stage == "unknown":
            logger.warning("Could not detect pipeline stage from input filenames")
            return None
        logger.info("Detected pipeline stage from input filenames: %s", stage)
        return stage

    logger.warning(
        "Mixed pipeline stages detected in input filenames: %s. "
        "Cannot auto-detect output path; falling back to explicit output_path.",
        detected,
    )
    return None


def concatenate_h5ads(
    output_path: str | Path,
    *,
    input_dir: str | Path | None = None,
    csv_path: str | Path | None = None,
    csv_column: str = "h5ad_path",
    file_suffixes: Sequence[str] = (".h5ad", ".h5ad.gz"),
    delete_inputs: bool = False,
    restore_backups: bool = True,
    recompute_pp_vars: bool = False,
    config_path: str | Path | None = None,
) -> Path:
    """
    Concatenate multiple .h5ad files into one AnnData and write it safely.

    Two input modes (choose ONE):
      1) Directory mode: use all *.h5ad / *.h5ad.gz in `input_dir`.
      2) CSV mode: use file paths from column `csv_column` in `csv_path`.

    Parameters
    ----------
    output_path
        Path to the final concatenated .h5ad (can be .h5ad or .h5ad.gz).
        When ``config_path`` is provided, this may be overridden by auto-
        detected stage output path.
    input_dir
        Directory containing .h5ad files to concatenate. If None and csv_path
        is also None, defaults to the current working directory.
    csv_path
        Path to a CSV containing file paths to concatenate (in column `csv_column`).
    csv_column
        Name of the column in the CSV containing .h5ad paths.
    file_suffixes
        Tuple of allowed suffixes (default: (".h5ad", ".h5ad.gz")).
    delete_inputs
        If True, delete the input .h5ad files after successful write of output.
    restore_backups
        Passed through to `safe_read_h5ad(restore_backups=...)`.
    recompute_pp_vars
        If True, recompute ``calculate_coverage`` and ``append_base_context``
        after concatenation using the experiment config.
    config_path
        Path to an experiment config CSV.  Used for stage-based output path
        auto-detection and for recomputing preprocessing ``.var`` columns.

    Returns
    -------
    Path
        The path to the written concatenated .h5ad file.

    Raises
    ------
    ValueError
        If both `input_dir` and `csv_path` are provided, or none contain files.
    FileNotFoundError
        If specified CSV or directory does not exist.
    """

    # ------------------------------------------------------------------
    # Setup and input resolution
    # ------------------------------------------------------------------
    output_path = Path(output_path)

    if input_dir is not None and csv_path is not None:
        raise ValueError("Provide either `input_dir` OR `csv_path`, not both.")

    if csv_path is None:
        # Directory mode
        input_dir = Path(input_dir) if input_dir is not None else Path.cwd()
        if not input_dir.exists():
            raise FileNotFoundError(f"Input directory does not exist: {input_dir}")
        if not input_dir.is_dir():
            raise ValueError(f"input_dir is not a directory: {input_dir}")

        # collect all *.h5ad / *.h5ad.gz (or whatever file_suffixes specify)
        suffixes_lower = tuple(s.lower() for s in file_suffixes)
        h5_paths = sorted(
            p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in suffixes_lower
        )

    else:
        # CSV mode
        csv_path = Path(csv_path)
        if not csv_path.exists():
            raise FileNotFoundError(f"CSV path does not exist: {csv_path}")

        df = pd.read_csv(csv_path, dtype=str)
        if csv_column not in df.columns:
            raise ValueError(f"CSV {csv_path} must contain column '{csv_column}' with .h5ad paths.")
        paths = df[csv_column].dropna().astype(str).tolist()
        if not paths:
            raise ValueError(f"No non-empty paths in column '{csv_column}' of {csv_path}.")

        h5_paths = [Path(p).expanduser() for p in paths]

    if not h5_paths:
        raise ValueError("No input .h5ad files found to concatenate.")

    # ------------------------------------------------------------------
    # Concatenate
    # ------------------------------------------------------------------
    warnings.filterwarnings("ignore", category=UserWarning, module="anndata")
    warnings.filterwarnings("ignore", category=FutureWarning, module="anndata")

    print(f"{time_string()}: Found {len(h5_paths)} input h5ad files:")
    for p in h5_paths:
        print(f"  - {p}")

    # Load all first so we can harmonize schemas before concat
    loaded: List[ad.AnnData] = []
    for p in h5_paths:
        print(f"{time_string()}: Reading {p}")
        a, _ = safe_read_h5ad(p, restore_backups=restore_backups)
        loaded.append(a)

    # Critical: make every .var share the same columns + safe dtypes
    _harmonize_var_schema(loaded)

    print(f"{time_string()}: Concatenating {len(loaded)} AnnData objects")
    final_adata = ad.concat(
        loaded,
        axis=0,  # stack observations
        join="outer",  # keep union of variables
        merge="unique",
        uns_merge="unique",
        index_unique=None,
    )

    # Defensive pass: ensure final var dtypes are write-safe
    for c in final_adata.var.columns:
        s = final_adata.var[c]
        dt = s.dtype
        if dt.kind in ("i", "u"):
            final_adata.var[c] = s.astype("float64")
        elif dt == "O":
            try:
                s_num = pd.to_numeric(s, errors="raise")
                final_adata.var[c] = s_num.astype("float64")
            except Exception:
                final_adata.var[c] = s.astype("string")

    # ------------------------------------------------------------------
    # Auto-detect output path from stage when config is provided
    # ------------------------------------------------------------------
    if config_path is not None:
        from smftools.cli.helpers import get_adata_paths, load_experiment_config

        cfg = load_experiment_config(str(config_path))
        stage = _detect_stage_from_paths(h5_paths)

        _STAGE_TO_ATTR = {
            "variant": "variant",
            "hmm": "hmm",
            "spatial": "spatial",
            "latent": "latent",
            "chimeric": "chimeric",
            "pp_dedup": "pp_dedup",
            "pp": "pp",
        }

        if stage is not None and stage in _STAGE_TO_ATTR:
            paths = get_adata_paths(cfg)
            output_path = getattr(paths, _STAGE_TO_ATTR[stage])
            logger.info("Auto-detected output path for stage '%s': %s", stage, output_path)
        else:
            logger.info("Using explicit output path: %s", output_path)

    # ------------------------------------------------------------------
    # Recompute preprocessing .var columns if requested
    # ------------------------------------------------------------------
    if recompute_pp_vars:
        if config_path is None:
            raise ValueError("recompute_pp_vars requires config_path to be provided.")

        from smftools.preprocessing.append_base_context import append_base_context
        from smftools.preprocessing.calculate_coverage import calculate_coverage

        # cfg was already loaded above when config_path is not None
        smf_modality = cfg.smf_modality or "conversion"
        native = smf_modality == "direct"

        print(f"{time_string()}: Recomputing calculate_coverage after concatenation")
        calculate_coverage(
            final_adata,
            ref_column=cfg.reference_column,
            position_nan_threshold=1 - cfg.position_max_nan_threshold,
            smf_modality=smf_modality,
            target_layer=cfg.output_binary_layer_name,
            force_redo=True,
        )

        print(f"{time_string()}: Recomputing append_base_context after concatenation")
        append_base_context(
            final_adata,
            ref_column=cfg.reference_column,
            use_consensus=False,
            native=native,
            mod_target_bases=cfg.mod_target_bases,
            force_redo=True,
        )

    # Let anndata write pandas StringArray reliably
    ad.settings.allow_write_nullable_strings = True

    # Ensure directory for output exists
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"{time_string()}: Writing concatenated AnnData to {output_path}")
    safe_write_h5ad(final_adata, output_path, backup=restore_backups)

    # ------------------------------------------------------------------
    # Optional cleanup (delete inputs)
    # ------------------------------------------------------------------
    if delete_inputs:
        out_resolved = output_path.resolve()
        for p in h5_paths:
            try:
                # Don't delete the output file if it happens to be in the list
                if p.resolve() == out_resolved:
                    continue
                if p.exists():
                    p.unlink()
                    print(f"Deleted input file: {p}")
            except OSError as e:
                print(f"Error deleting file {p}: {e}")
    else:
        print("Keeping input files.")

    return output_path


def _sanitize_adata_for_write(adata, *, backup, backup_dir, verbose):
    """Sanitize obs/var/uns/layers/obsm/varm/X for on-disk writing.

    Shared by :func:`safe_write_h5ad` and :func:`safe_write_zarr` so the
    object-column coercion and pickle-backup behavior stays identical across
    the HDF5 and zarr backends. Returns a dict with the cleaned structures
    (``obs``/``var``/``uns``/``layers``/``obsm``/``varm``/``X``) plus the
    diagnostic ``report``.
    """
    import json
    import os
    import pickle

    import numpy as np
    import pandas as pd

    backup_dir = Path(backup_dir)
    os.makedirs(backup_dir, exist_ok=True)

    # report structure
    report = {
        "obs_converted_columns": [],
        "obs_backed_up_columns": [],
        "var_converted_columns": [],
        "var_backed_up_columns": [],
        "uns_backed_up_keys": [],
        "uns_json_keys": [],
        "layers_converted": [],
        "layers_skipped": [],
        "obsm_converted": [],
        "obsm_skipped": [],
        "varm_converted": [],
        "varm_skipped": [],
        "X_replaced_or_converted": None,
        "errors": [],
    }

    def _backup(obj, name):
        """Pickle obj to backup_dir/name.pkl and return filename (or None)."""
        fname = backup_dir / f"{name}.pkl"
        try:
            with open(fname, "wb") as fh:
                pickle.dump(obj, fh, protocol=pickle.HIGHEST_PROTOCOL)
            if verbose:
                print(f"  backed up {name} -> {fname}")
            return fname
        except Exception as e:
            msg = f"failed to back up {name}: {e}"
            if verbose:
                print("  " + msg)
            report["errors"].append(msg)
            return None

    def _make_obs_var_safe(df: pd.DataFrame, which: str):
        """
        Return a sanitized copy of df where:
          - object columns converted to strings (with backup)
          - categorical columns' categories coerced to str (with backup)
        """
        # Shallow copy: only columns actually reassigned below get new memory;
        # every untouched column keeps sharing the original DataFrame's
        # underlying array. At production scale (hundreds of thousands of
        # rows), a blanket deep .copy() of the whole frame just to convert a
        # handful of object/categorical columns was real, avoidable overhead
        # held for the entire safe_write_h5ad call.
        df = df.copy(deep=False)
        for col in list(df.columns):
            ser = df[col]
            # categorical handling
            try:
                is_cat = isinstance(ser.dtype, pd.CategoricalDtype)
            except Exception:
                is_cat = False

            if is_cat:
                try:
                    cats = ser.cat.categories
                    cats_str = cats.astype(str)
                    df[col] = pd.Categorical(ser.astype(str), categories=cats_str)
                    if verbose:
                        logger.debug(
                            f"  coerced categorical column '{which}.{col}' -> string categories"
                        )
                    if which == "obs":
                        report["obs_converted_columns"].append(col)
                    else:
                        report["var_converted_columns"].append(col)
                except Exception:
                    # backup then coerce
                    if backup:
                        _backup(ser, f"{which}.{col}_categorical_backup")
                        if which == "obs":
                            report["obs_backed_up_columns"].append(col)
                        else:
                            report["var_backed_up_columns"].append(col)
                    df[col] = ser.astype(str)
                    if verbose:
                        logger.debug(
                            f"  coerced categorical column '{which}.{col}' -> strings (backup={backup})"
                        )
                continue

            # object dtype handling: try to coerce each element to string
            try:
                is_obj = ser.dtype == object or pd.api.types.is_object_dtype(ser.dtype)
            except Exception:
                is_obj = False

            if is_obj:
                # Coerce object columns to a *variable-length* object array of
                # Python str, element by element. This is the memory-critical
                # path: the previous code used numpy's `ser.values.astype(str)`,
                # which allocates a FIXED-WIDTH unicode array sized to the single
                # longest string in the column -- n_rows * 4 bytes * max_len --
                # and did it twice (a throwaway `np.array(...astype(str))`
                # convertibility probe plus the real assignment). For the long
                # MM/ML methylation-tag strings in direct-modality data that was
                # ~5 GiB *per column* at 150k reads (measured), and MM+ML+others
                # together drove the load-stage write to a ~94 GiB peak and a
                # SIGKILL. A per-element object array instead stores each string
                # once at its own length (already-str elements are reused, not
                # copied), so the footprint is ~the strings' real bytes, once,
                # with no padding and no doubling. anndata then writes it as an
                # HDF5 variable-length string dataset (confirmed: writing this is
                # ~1x memory). Nulls become the literal "nan"/"None"/"NA" text via
                # str(), matching the previous astype(str) behavior; lists/dicts
                # (e.g. alignment-span columns) prefer round-trippable json.
                def _stringify(v):
                    if isinstance(v, str):
                        return v
                    if v is None:
                        return "None"
                    try:
                        if np.isscalar(v) and pd.isna(v):
                            return "nan"
                    except (TypeError, ValueError):
                        pass
                    if isinstance(v, (list, tuple, dict)):
                        try:
                            return json.dumps(v, default=str)
                        except Exception:
                            return str(v)
                    return str(v)

                if backup:
                    _backup(ser.values, f"{which}.{col}_backup")
                    if which == "obs":
                        report["obs_backed_up_columns"].append(col)
                    else:
                        report["var_backed_up_columns"].append(col)
                df[col] = np.array([_stringify(v) for v in ser.values], dtype=object)
                if verbose:
                    logger.debug(
                        f"  coerced object column '{which}.{col}' -> vlen strings (backup={backup})"
                    )
                if which == "obs":
                    report["obs_converted_columns"].append(col)
                else:
                    report["var_converted_columns"].append(col)
        return df

    def _sanitize_uns(uns: dict):
        """
        For each key/value in uns:
          - if json.dumps(value) works: keep it
          - else: pickle value to backup dir, and add a JSON-stringified representation under key+'_json'
        """
        clean = {}
        backed_up = []
        for k, v in uns.items():
            try:
                json.dumps(v)
                clean[k] = v
            except Exception:
                try:
                    s = json.dumps(v, default=str)
                    clean[k + "_json"] = s
                    if backup:
                        _backup(v, f"uns_{k}_backup")
                    backed_up.append(k)
                    if verbose:
                        logger.debug(
                            f"  uns['{k}'] non-JSON -> stored '{k}_json' and backed up (backup={backup})"
                        )
                    report["uns_json_keys"].append(k)
                except Exception:
                    try:
                        if backup:
                            _backup(v, f"uns_{k}_backup")
                        clean[k + "_str"] = str(v)
                        backed_up.append(k)
                        if verbose:
                            logger.debug(
                                f"  uns['{k}'] stored as string under '{k}_str' (backed up)."
                            )
                        report["uns_backed_up_keys"].append(k)
                    except Exception as e:
                        msg = f"uns['{k}'] could not be preserved: {e}"
                        report["errors"].append(msg)
                        if verbose:
                            logger.debug("  " + msg)
        if backed_up and verbose:
            logger.debug(f"Sanitized .uns keys (backed up): {backed_up}")
        return clean

    def _sanitize_layers_obsm(src_dict, which: str):
        """
        Ensure arrays in layers/obsm/varm are numeric and non-object dtype.
        Returns a cleaned dict suitable to pass into AnnData(...)
        If an entry is not convertible, it is backed up & skipped.
        """
        report_map = {
            "layers": ("layers_converted", "layers_skipped"),
            "obsm": ("obsm_converted", "obsm_skipped"),
            "varm": ("varm_converted", "varm_skipped"),
        }
        converted_key, skipped_key = report_map[which]
        cleaned = {}
        for k, v in src_dict.items():
            try:
                arr = np.asarray(v)
                if arr.dtype == object:
                    try:
                        arr_f = arr.astype(float)
                        cleaned[k] = arr_f
                        report_key = f"{which}.{k}"
                        report[converted_key].append(report_key)
                        if verbose:
                            logger.debug(f"  {which}.{k} object array coerced to float.")
                    except Exception:
                        try:
                            arr_i = arr.astype(int)
                            cleaned[k] = arr_i
                            report_key = f"{which}.{k}"
                            report[converted_key].append(report_key)
                            if verbose:
                                logger.debug(f"  {which}.{k} object array coerced to int.")
                        except Exception:
                            if backup:
                                _backup(v, f"{which}_{k}_backup")
                            report[skipped_key].append(k)
                            if verbose:
                                logger.debug(
                                    f"  SKIPPING {which}.{k} (object dtype not numeric). Backed up: {backup}"
                                )
                            continue
                else:
                    cleaned[k] = arr
            except Exception as e:
                if backup:
                    _backup(v, f"{which}_{k}_backup")
                report[skipped_key].append(k)
                msg = f"  SKIPPING {which}.{k} due to conversion error: {e}"
                report["errors"].append(msg)
                if verbose:
                    logger.debug(msg)
                continue
        return cleaned

    # ---------- sanitize obs, var ----------
    try:
        obs_clean = _make_obs_var_safe(adata.obs, "obs")
    except Exception as e:
        msg = f"Failed to sanitize obs: {e}"
        report["errors"].append(msg)
        if verbose:
            logger.debug(msg)
        obs_clean = adata.obs.copy()

    try:
        var_clean = _make_obs_var_safe(adata.var, "var")
    except Exception as e:
        msg = f"Failed to sanitize var: {e}"
        report["errors"].append(msg)
        if verbose:
            logger.debug(msg)
        var_clean = adata.var.copy()

    # ---------- sanitize uns ----------
    try:
        uns_clean = _sanitize_uns(adata.uns)
    except Exception as e:
        msg = f"Failed to sanitize uns: {e}"
        report["errors"].append(msg)
        if verbose:
            logger.debug(msg)
        uns_clean = {}

    # ---------- sanitize layers and obsm ----------
    layers_src = getattr(adata, "layers", {})
    obsm_src = getattr(adata, "obsm", {})
    varm_src = getattr(adata, "varm", {})

    try:
        layers_clean = _sanitize_layers_obsm(layers_src, "layers")
    except Exception as e:
        msg = f"Failed to sanitize layers: {e}"
        report["errors"].append(msg)
        if verbose:
            logger.debug(msg)
        layers_clean = {}

    try:
        obsm_clean = _sanitize_layers_obsm(obsm_src, "obsm")
    except Exception as e:
        msg = f"Failed to sanitize obsm: {e}"
        report["errors"].append(msg)
        if verbose:
            logger.debug(msg)
        obsm_clean = {}

    try:
        varm_clean = _sanitize_layers_obsm(varm_src, "varm")
    except Exception as e:
        msg = f"Failed to sanitize varm: {e}"
        report["errors"].append(msg)
        if verbose:
            logger.debug(msg)
        varm_clean = {}

    # ---------- handle X ----------
    # X may legitimately be None (e.g. an obs-only "spine" AnnData). Leave it as
    # None: np.asarray(None) yields a 0-d object array that would be coerced to a
    # 0-d float and break AnnData's 2-D check downstream.
    X_to_use = adata.X
    if adata.X is not None:
        try:
            X_arr = np.asarray(adata.X)
            if X_arr.dtype == object:
                try:
                    X_to_use = X_arr.astype(float)
                    report["X_replaced_or_converted"] = "converted_to_float"
                    if verbose:
                        logger.debug("Converted adata.X object-dtype -> float")
                except Exception:
                    if backup:
                        _backup(adata.X, "X_backup")
                    X_to_use = np.zeros_like(X_arr, dtype=float)
                    report["X_replaced_or_converted"] = "replaced_with_zeros_backup"
                    if verbose:
                        logger.debug(
                            "adata.X had object dtype and couldn't be converted; replaced with zeros (backup set)."
                        )
        except Exception as e:
            msg = f"Error handling adata.X: {e}"
            report["errors"].append(msg)
            if verbose:
                logger.debug(msg)
            X_to_use = adata.X

    return {
        "obs": obs_clean,
        "var": var_clean,
        "uns": uns_clean,
        "layers": layers_clean,
        "obsm": obsm_clean,
        "varm": varm_clean,
        "X": X_to_use,
        "report": report,
    }


#: ``uns`` keys whose values are string lists and must keep list semantics.
UNS_STRING_LIST_KEYS = ("ragged_store", "signal_columns")


def uns_string_list(value: Any) -> list[str]:
    """Coerce one ``uns`` string-list entry back into a plain list of strings.

    AnnData reads string lists back from HDF5 as numpy arrays, and older writes
    degraded them further into a string *representation* (numpy's repr omits
    commas, so ``"['a' 'b']"`` is possible alongside ``"['a', 'b']"``). Accept
    all three forms so already-published artifacts stay readable.

    Args:
        value: The raw ``uns`` value, possibly ``None``, a string, an array, or
            an already-correct list.

    Returns:
        The entry as a plain list of strings; empty when ``value`` is ``None``.
    """
    if value is None:
        return []
    if isinstance(value, str):
        if value.startswith("["):
            # Parse quoted items directly rather than splitting on commas, since
            # a numpy repr has no commas and Python would concatenate adjacent
            # string literals.
            quoted = re.findall(r"['\"]([^'\"]+)['\"]", value)
            if quoted or value.strip() in {"[]", "[ ]"}:
                return quoted
        return [value]
    return [str(item) for item in value]


def normalize_uns_string_lists(adata, keys: Sequence[str] = UNS_STRING_LIST_KEYS) -> None:
    """Restore plain-list semantics for string-list ``uns`` entries, in place.

    Call this immediately before :func:`safe_write_h5ad` on any AnnData that was
    read back from disk. The sanitizer keeps JSON-serializable values verbatim
    but stringifies a numpy array, so a read/modify/write cycle silently
    degrades these entries unless they are normalized first.

    Args:
        adata: The AnnData whose ``uns`` should be normalized in place.
        keys: The ``uns`` keys to normalize; defaults to
            :data:`UNS_STRING_LIST_KEYS`.

    Returns:
        None
    """
    for key in keys:
        if key in adata.uns:
            adata.uns[key] = uns_string_list(adata.uns[key])


#: Set from ``write_csv_exports`` when an experiment config is loaded; worker
#: processes inherit it. Unset means off.
CSV_EXPORTS_ENV = "SMFTOOLS_WRITE_CSV_EXPORTS"


def csv_exports_enabled() -> bool:
    return os.environ.get(CSV_EXPORTS_ENV, "0") == "1"


def safe_write_h5ad(
    adata,
    path,
    compression=None,
    backup=False,
    backup_dir=None,
    verbose=True,
    write_csvs: bool | None = None,
):
    """
    Save an AnnData safely by sanitizing .obs, .var, .uns, .layers, and .obsm.

    Returns a report dict and prints a summary of what was converted/backed up/skipped.

    `compression` defaults to None (uncompressed HDF5 chunks), not "gzip". These
    files are almost always read back by the *next* pipeline stage (or opened
    backed/lazily), and HDF5's gzip filter forces full-chunk decompression on
    every touched chunk -- fine for a single sequential full-file read, but
    catastrophic for scattered/boolean-masked row access (measured: a ~2%
    scattered row read took 32s under gzip vs. a fraction of a second
    uncompressed, on a real ~9GB load-stage output). Pass compression="gzip"
    explicitly only for a deliberate, final archival copy that won't be read
    back by this pipeline -- and prefer compressing the finished uncompressed
    file with a real outer `gzip` afterward instead, so the archived copy
    isn't confusingly opened directly by anndata/h5py as if it were live data.

    `write_csvs` writes obs / var / keys CSV copies under ``csvs/`` beside the
    file; ``None`` follows the loaded experiment config's ``write_csv_exports``
    (off by default -- the file holds the same tables).
    """
    import json
    import os
    import pickle
    from pathlib import Path

    import anndata as _ad
    import numpy as np
    import pandas as pd

    path = Path(path)

    if not backup_dir:
        backup_dir = path.parent / str(path.name).split(".")[0]
    # Coerce to Path: _backup() below builds paths with `backup_dir / name`, which
    # raises "unsupported operand /: str and str" if a caller passed a plain string.
    backup_dir = Path(backup_dir)

    os.makedirs(backup_dir, exist_ok=True)

    _san = _sanitize_adata_for_write(adata, backup=backup, backup_dir=backup_dir, verbose=verbose)
    report = _san["report"]
    obs_clean, var_clean, uns_clean = _san["obs"], _san["var"], _san["uns"]
    layers_clean, obsm_clean, varm_clean = _san["layers"], _san["obsm"], _san["varm"]
    X_to_use = _san["X"]

    # ---------- decide whether a sanitized copy is actually needed ----------
    # If nothing above needed converting/backing up/skipping, obs_clean,
    # var_clean, uns_clean, layers_clean, obsm_clean, varm_clean, and X_to_use
    # are all just the original data (obs/var already share memory with
    # adata.obs/adata.var per _make_obs_var_safe's shallow copy; layers/obsm/
    # varm/X are unchanged np.asarray views). Building a second AnnData and
    # writing that instead of `adata` directly is then pure overhead: a
    # redundant object holding references to every layer/X array alongside
    # the original, for no behavioral difference in what gets written. Skip
    # it and write `adata` in place whenever the report confirms there's
    # nothing to sanitize.
    # Only .obs/.var/.uns were sanitized -- X, layers, obsm, varm are untouched.
    # This is by far the common case (obs string/object columns like MM/ML/CIGAR
    # need coercion, but the big numeric layers do not). Reconstructing a whole
    # second AnnData for this case is not just wasteful, it is the direct cause
    # of the load-stage write OOM: `_ad.AnnData(X=..., layers=layers_clean, ...)`
    # forces a second full set of references to every layer/X array, and at
    # production scale (~300k reads x ~6.6k positions x 5 layers ~= 22 GiB
    # resident) that second object -- plus whatever transient copies anndata's
    # constructor/writer make of it -- pushed peak RSS past 80 GiB and got the
    # process SIGKILLed mid-write. Instead, temporarily swap the sanitized
    # .obs/.var/.uns onto the *original* adata, write it (its layers/X are
    # written straight from their existing buffers, no duplication), then restore.
    metadata_only_changes = bool(
        report["obs_converted_columns"]
        or report["obs_backed_up_columns"]
        or report["var_converted_columns"]
        or report["var_backed_up_columns"]
        or report["uns_json_keys"]
        or report["uns_backed_up_keys"]
    )
    array_changes = bool(
        report["layers_converted"]
        or report["layers_skipped"]
        or report["obsm_converted"]
        or report["obsm_skipped"]
        or report["varm_converted"]
        or report["varm_skipped"]
        or report["X_replaced_or_converted"]
    )

    def _write_with_track_order_fallback(obj):
        """Write obj to path, retrying with HDF5 dense attribute storage on overflow."""
        try:
            obj.write_h5ad(path, compression=compression)
        except OSError as _write_err:
            if "object header message is too large" not in str(_write_err):
                raise
            # HDF5 compact attribute storage exceeded (too many/long column names).
            # Retry with track_order=True, which switches to dense attribute storage.
            import h5py as _h5py

            _orig_file_cls = _h5py.File

            class _TrackOrderFile(_orig_file_cls):
                def __init__(self, *args, **kwargs):
                    kwargs.setdefault("track_order", True)
                    super().__init__(*args, **kwargs)

            _h5py.File = _TrackOrderFile
            try:
                if path.exists():
                    path.unlink()
                obj.write_h5ad(path, compression=compression)
                logger.warning(
                    "Wrote %s with track_order=True due to HDF5 object header size limit "
                    "(%d obs cols, %d var cols).",
                    path,
                    obj.obs.shape[1],
                    obj.var.shape[1],
                )
            finally:
                _h5py.File = _orig_file_cls

    # Default target for the post-write diagnostic report / keys-manifest / CSV
    # dump below. The metadata-only and no-op branches write the original `adata`
    # (restored afterward), so they report against it; the array-conversion
    # branch overrides this with its reconstructed copy.
    adata_copy = adata

    try:
        if array_changes:
            # A layer/obsm/varm/X genuinely needed conversion (e.g. object dtype
            # -> float). Those converted arrays are new allocations regardless, so
            # fall back to constructing a sanitized copy (unchanged historical
            # behavior). obs_clean/var_clean share memory with the originals.
            adata_copy = _ad.AnnData(
                X=X_to_use,
                obs=obs_clean,
                var=var_clean,
                layers=layers_clean,
                uns=uns_clean,
                obsm=obsm_clean,
                varm=varm_clean,
            )
            try:
                adata_copy.obs_names = adata.obs_names.astype(str)
                adata_copy.var_names = adata.var_names.astype(str)
            except Exception:
                adata_copy.obs_names = adata.obs_names
                adata_copy.var_names = adata.var_names
            _write_with_track_order_fallback(adata_copy)
        elif metadata_only_changes:
            # Only metadata needed sanitizing: swap the cleaned frames onto the
            # ORIGINAL adata (O(1) reference swaps, no array duplication), write,
            # then restore so the caller's object is left exactly as it was.
            if verbose:
                logger.debug(
                    "Only obs/var/uns needed sanitizing; writing original adata "
                    "in place (no layer/X copy)."
                )
            saved_obs, saved_var, saved_uns = adata.obs, adata.var, adata.uns
            try:
                adata.obs = obs_clean
                adata.var = var_clean
                adata.uns = uns_clean
                _write_with_track_order_fallback(adata)
            finally:
                adata.obs = saved_obs
                adata.var = saved_var
                adata.uns = saved_uns
        else:
            # Nothing needed sanitizing at all: write the original directly.
            if verbose:
                logger.debug("Nothing needed sanitizing; writing adata directly (no copy).")
            _write_with_track_order_fallback(adata)
        if verbose:
            logger.debug(f"Saved safely to {path}")
    except Exception as e:
        msg = f"Failed to write h5ad: {e}"
        report["errors"].append(msg)
        if verbose:
            logger.error(msg)
        raise

    # Print a concise interactive report
    logger.info("\n=== safe_write_h5ad REPORT ===")
    logger.info(f"Saved file: {path}")
    logger.info(f"Adata shape: {adata.shape}")
    if report["obs_converted_columns"] or report["obs_backed_up_columns"]:
        logger.debug(f"obs: converted columns -> {report['obs_converted_columns']}")
        logger.debug(f"obs: backed-up columns -> {report['obs_backed_up_columns']}")
    else:
        logger.debug("obs: no problematic columns found.")

    if report["var_converted_columns"] or report["var_backed_up_columns"]:
        logger.debug(f"var: converted columns -> {report['var_converted_columns']}")
        logger.debug(f"var: backed-up columns -> {report['var_backed_up_columns']}")
    else:
        logger.debug("var: no problematic columns found.")

    if report["uns_json_keys"] or report["uns_backed_up_keys"]:
        logger.debug(f".uns: jsonified keys -> {report['uns_json_keys']}")
        logger.debug(f".uns: backed-up keys -> {report['uns_backed_up_keys']}")
    else:
        logger.debug(".uns: no problematic keys found.")

    if report["layers_converted"] or report["layers_skipped"]:
        logger.debug(f"layers: converted -> {report['layers_converted']}")
        logger.debug(f"layers: skipped -> {report['layers_skipped']}")
    else:
        logger.debug("layers: no problematic entries found.")

    if report["obsm_converted"] or report["obsm_skipped"]:
        logger.debug(f"obsm: converted -> {report['obsm_converted']}")
        logger.debug(f"obsm: skipped -> {report['obsm_skipped']}")
    else:
        logger.debug("obsm: no problematic entries found.")

    if report["X_replaced_or_converted"]:
        logger.debug(f"adata.X handled: {report['X_replaced_or_converted']}")
    else:
        logger.debug("adata.X: no changes.")

    if report["errors"]:
        logger.error("\nWarnings / errors encountered:")
        for e in report["errors"]:
            logger.error(" - %s", e)

    logger.info("=== end report ===\n")

    # ---------- CSV copies of obs / var / keys (``write_csv_exports``) ----------
    if not (csv_exports_enabled() if write_csvs is None else bool(write_csvs)):
        return report
    try:
        csv_dir = path.parent / "csvs"
        csv_dir.mkdir(exist_ok=True)
        if verbose:
            logger.info(f"CSV outputs will be written to: {csv_dir}")
    except Exception as e:
        msg = f"Failed to create CSV output directory: {e}"
        report["errors"].append(msg)
        if verbose:
            logger.error(msg)
        csv_dir = path.parent  # fallback just in case

    # ---------- write keys summary CSV ----------
    try:
        meta_rows = []

        # obs columns
        for col in adata_copy.obs.columns:
            meta_rows.append(
                {
                    "kind": "obs",
                    "name": col,
                    "dtype": str(adata_copy.obs[col].dtype),
                }
            )

        # var columns
        for col in adata_copy.var.columns:
            meta_rows.append(
                {
                    "kind": "var",
                    "name": col,
                    "dtype": str(adata_copy.var[col].dtype),
                }
            )

        # layers
        for k, v in adata_copy.layers.items():
            meta_rows.append(
                {
                    "kind": "layer",
                    "name": k,
                    "dtype": str(np.asarray(v).dtype),
                }
            )

        # obsm
        for k, v in adata_copy.obsm.items():
            meta_rows.append(
                {
                    "kind": "obsm",
                    "name": k,
                    "dtype": str(np.asarray(v).dtype),
                }
            )

        # varm
        for k, v in adata_copy.varm.items():
            meta_rows.append(
                {
                    "kind": "varm",
                    "name": k,
                    "dtype": str(np.asarray(v).dtype),
                }
            )

        # obsp
        for k, v in adata_copy.obsp.items():
            meta_rows.append(
                {
                    "kind": "obsp",
                    "name": k,
                    "dtype": str(np.asarray(v).dtype),
                }
            )

        # uns
        for k, v in adata_copy.uns.items():
            meta_rows.append(
                {
                    "kind": "uns",
                    "name": k,
                    "dtype": type(v).__name__,
                }
            )

        meta_df = pd.DataFrame(meta_rows)

        # same base name, inside csvs/
        base = path.stem  # removes .h5ad
        meta_path = csv_dir / f"{base}.keys.csv"

        meta_df.to_csv(meta_path, index=False)
        if verbose:
            logger.info(f"Wrote keys summary CSV to {meta_path}")

    except Exception as e:
        msg = f"Failed to write keys CSV: {e}"
        report["errors"].append(msg)
        if verbose:
            logger.error(msg)

    # ---------- write full obs and var dataframes ----------
    try:
        base = path.stem

        obs_path = csv_dir / f"{base}.obs.csv"
        var_path = csv_dir / f"{base}.var.csv"

        adata_copy.obs.to_csv(obs_path, index=True)
        adata_copy.var.to_csv(var_path, index=True)

        if verbose:
            logger.info(f"Wrote obs DataFrame to {obs_path}")
            logger.info(f"Wrote var DataFrame to {var_path}")

    except Exception as e:
        msg = f"Failed to write obs/var CSVs: {e}"
        report["errors"].append(msg)
        if verbose:
            logger.error(msg)

    return report


def safe_write_zarr(
    adata,
    path,
    *,
    backup=False,
    backup_dir=None,
    verbose=True,
    zarr_format=3,
    chunks=None,
    shard=False,
):
    """Sanitize (shared with :func:`safe_write_h5ad`) then write to a zarr store.

    Applies the same obs/var/uns object-column coercion and pickle-backup behavior
    as :func:`safe_write_h5ad` via :func:`_sanitize_adata_for_write`, then writes
    zarr. The zarr on-disk format is pinned explicitly (default v3) so the output
    is deterministic regardless of the installed anndata's default (anndata 0.12
    defaults to v2; 0.13+ to v3 -- both honor ``settings.zarr_write_format``).

    Intended for partition/spine-scale objects (per-(reference, sample) partitions
    or the thin molecule-index spine), not the full monolithic AnnData.

    ``shard`` pins anndata's ``auto_shard_zarr_v3`` for the duration of the write.
    It defaults to False, which is what these stores already do, because sharding
    packs *multiple chunks of one array* into a single file and every array we
    write is already a single chunk (``chunk_shape == shape``) -- there is nothing
    to pack, so enabling it changes the on-disk layout without reducing the file
    count. The reason to set it explicitly at all is that anndata's default is
    ``None``, which both warns and is documented to become sharding in the next
    minor release; pinning keeps the format from changing under us on upgrade.
    Pass ``shard=True`` if arrays ever become multi-chunk, where it would help.

    Args:
        shard: Whether to let anndata auto-shard zarr v3 arrays. See above for
            why the default is False rather than True.

    Returns:
        The sanitization report dict.
    """
    import anndata as _ad

    path = Path(path)
    if not backup_dir:
        backup_dir = path.parent / str(path.name).split(".")[0]
    backup_dir = Path(backup_dir)

    _san = _sanitize_adata_for_write(adata, backup=backup, backup_dir=backup_dir, verbose=verbose)
    report = _san["report"]
    array_changes = bool(
        report["layers_converted"]
        or report["layers_skipped"]
        or report["obsm_converted"]
        or report["obsm_skipped"]
        or report["varm_converted"]
        or report["varm_skipped"]
        or report["X_replaced_or_converted"]
    )

    write_kwargs = {} if chunks is None else {"chunks": chunks}
    # Older anndata may lack the format setting; guard so we never hard-fail on it.
    has_format_setting = hasattr(_ad.settings, "zarr_write_format")
    prev_format = _ad.settings.zarr_write_format if has_format_setting else None
    # Guarded the same way as zarr_write_format: older anndata lacks the setting.
    has_shard_setting = hasattr(_ad.settings, "auto_shard_zarr_v3")
    prev_shard = _ad.settings.auto_shard_zarr_v3 if has_shard_setting else None
    try:
        if has_format_setting:
            _ad.settings.zarr_write_format = zarr_format
        if has_shard_setting:
            _ad.settings.auto_shard_zarr_v3 = bool(shard)
        if array_changes:
            # A layer/obsm/varm/X genuinely needed conversion: write the sanitized copy.
            obj = _ad.AnnData(
                X=_san["X"],
                obs=_san["obs"],
                var=_san["var"],
                layers=_san["layers"],
                uns=_san["uns"],
                obsm=_san["obsm"],
                varm=_san["varm"],
            )
            obj.write_zarr(path, **write_kwargs)
        else:
            # Metadata-only (the common case): temporarily swap sanitized
            # obs/var/uns onto the original object and write it in place (X/layers
            # stream straight from their existing buffers, no duplication), then
            # restore -- mirrors safe_write_h5ad's peak-memory optimization.
            _obs, _var, _uns = adata.obs, adata.var, adata.uns
            try:
                adata.obs, adata.var, adata.uns = _san["obs"], _san["var"], _san["uns"]
                adata.write_zarr(path, **write_kwargs)
            finally:
                adata.obs, adata.var, adata.uns = _obs, _var, _uns
    finally:
        if has_format_setting:
            _ad.settings.zarr_write_format = prev_format
        if has_shard_setting:
            _ad.settings.auto_shard_zarr_v3 = prev_shard

    return report


def safe_read_zarr(
    path,
    backup_dir=None,
    restore_backups=True,
    re_categorize=True,
    categorical_threshold=100,
    verbose=True,
):
    """Load an AnnData from a zarr store written by :func:`safe_write_zarr`.

    Mirrors :func:`safe_read_h5ad`, sharing :func:`_restore_after_read` for pickled
    backup restoration and column re-categorization. Returns ``(adata, report)``.
    """
    import anndata as _ad

    path = Path(path)
    if not backup_dir:
        backup_dir = path.parent / str(path.name).split(".")[0]

    if verbose:
        logger.info(f"[safe_read_zarr] loading {path}")
    try:
        adata = _ad.read_zarr(path)
    except Exception as e:
        raise RuntimeError(f"Failed to read zarr at {path}: {e}")

    report = _restore_after_read(
        adata,
        backup_dir=backup_dir,
        restore_backups=restore_backups,
        re_categorize=re_categorize,
        categorical_threshold=categorical_threshold,
        verbose=verbose,
    )
    return adata, report


def _restore_after_read(
    adata,
    *,
    backup_dir,
    restore_backups=True,
    re_categorize=True,
    categorical_threshold=100,
    verbose=True,
):
    """Restore pickled backups and re-categorize columns on a freshly-read AnnData.

    Format-agnostic tail shared by :func:`safe_read_h5ad` and
    :func:`safe_read_zarr`. Mutates ``adata`` in place and returns the report.
    """
    import json
    import os
    import pickle

    import numpy as np
    import pandas as pd

    backup_dir = Path(backup_dir)

    report = {
        "restored_obs_columns": [],
        "restored_var_columns": [],
        "restored_uns_keys": [],
        "parsed_uns_json_keys": [],
        "restored_layers": [],
        "restored_obsm": [],
        "restored_varm": [],
        "recategorized_obs": [],
        "recategorized_var": [],
        "missing_backups": [],
        "errors": [],
    }

    # Ensure backup_dir exists (may be relative to cwd)
    if verbose:
        logger.debug(f"[safe_read_h5ad] looking for backups in {backup_dir}")

    def _load_pickle_if_exists(fname):
        if os.path.exists(fname):
            try:
                with open(fname, "rb") as fh:
                    val = pickle.load(fh)
                return val
            except Exception as e:
                report["errors"].append(f"Failed to load pickle {fname}: {e}")
                if verbose:
                    logger.error(f"  error loading {fname}: {e}")
                return None
        return None

    # 2) Restore obs columns
    for col in list(adata.obs.columns):
        # Look for backup with exact naming from safe_write_h5ad: "obs.<col>_backup.pkl" or "obs.<col>_categorical_backup.pkl"
        bname1 = backup_dir / f"obs.{col}_backup.pkl"
        bname2 = backup_dir / f"obs.{col}_categorical_backup.pkl"
        restored = False

        if restore_backups:
            val = _load_pickle_if_exists(bname2)
            if val is not None:
                # val may be the categorical series or categories
                try:
                    # If pickled numpy array or pandas Series, coerce to same index alignment
                    if hasattr(val, "shape") and (len(val) == adata.shape[0]):
                        adata.obs[col] = pd.Series(val, index=adata.obs.index)
                    else:
                        # fallback: place pickled object directly
                        adata.obs[col] = pd.Series([val] * adata.shape[0], index=adata.obs.index)
                    report["restored_obs_columns"].append((col, bname2))
                    restored = True
                    if verbose:
                        logger.debug(f"[safe_read_h5ad] restored obs.{col} from {bname2}")
                except Exception as e:
                    report["errors"].append(f"Failed to restore obs.{col} from {bname2}: {e}")
                    restored = False

            if not restored:
                val = _load_pickle_if_exists(bname1)
                if val is not None:
                    try:
                        if hasattr(val, "shape") and (len(val) == adata.shape[0]):
                            adata.obs[col] = pd.Series(val, index=adata.obs.index)
                        else:
                            adata.obs[col] = pd.Series(
                                [val] * adata.shape[0], index=adata.obs.index
                            )
                        report["restored_obs_columns"].append((col, bname1))
                        restored = True
                        if verbose:
                            logger.debug(f"[safe_read_h5ad] restored obs.{col} from {bname1}")
                    except Exception as e:
                        report["errors"].append(f"Failed to restore obs.{col} from {bname1}: {e}")
                        restored = False

        # If not restored and column dtype is object but contains JSON-like strings, try json.loads per element
        if (not restored) and (adata.obs[col].dtype == object):
            sample_vals = adata.obs[col].dropna().astype(str).head(20).tolist()
            looks_like_json = False
            for sv in sample_vals:
                svs = sv.strip()
                if (svs.startswith("{") and svs.endswith("}")) or (
                    svs.startswith("[") and svs.endswith("]")
                ):
                    looks_like_json = True
                    break
            if looks_like_json:
                parsed = []
                success_parse = True
                for v in adata.obs[col].astype(str).values:
                    try:
                        parsed.append(json.loads(v))
                    except Exception:
                        # if any element fails, don't convert whole column
                        success_parse = False
                        break
                if success_parse:
                    adata.obs[col] = pd.Series(parsed, index=adata.obs.index)
                    report["restored_obs_columns"].append((col, "parsed_json"))
                    restored = True
                    if verbose:
                        logger.debug(
                            f"[safe_read_h5ad] parsed obs.{col} JSON strings back to Python objects"
                        )

        # If still not restored and re_categorize=True, try to convert small unique string columns back to categorical
        if (not restored) and re_categorize and adata.obs[col].dtype == object:
            try:
                nunique = adata.obs[col].dropna().astype(str).nunique()
                if nunique > 0 and nunique <= categorical_threshold:
                    # cast to category
                    adata.obs[col] = adata.obs[col].astype(str).astype("category")
                    report["recategorized_obs"].append(col)
                    if verbose:
                        logger.debug(
                            f"[safe_read_h5ad] recast obs.{col} -> categorical (n_unique={nunique})"
                        )
            except Exception as e:
                report["errors"].append(f"Failed to recategorize obs.{col}: {e}")

    # 3) Restore var columns (same logic)
    for col in list(adata.var.columns):
        bname1 = os.path.join(backup_dir, f"var.{col}_backup.pkl")
        bname2 = os.path.join(backup_dir, f"var.{col}_categorical_backup.pkl")
        restored = False

        if restore_backups:
            val = _load_pickle_if_exists(bname2)
            if val is not None:
                try:
                    if hasattr(val, "shape") and (len(val) == adata.shape[1]):
                        adata.var[col] = pd.Series(val, index=adata.var.index)
                    else:
                        adata.var[col] = pd.Series([val] * adata.shape[1], index=adata.var.index)
                    report["restored_var_columns"].append((col, bname2))
                    restored = True
                    if verbose:
                        logger.debug(f"[safe_read_h5ad] restored var.{col} from {bname2}")
                except Exception as e:
                    report["errors"].append(f"Failed to restore var.{col} from {bname2}: {e}")

            if not restored:
                val = _load_pickle_if_exists(bname1)
                if val is not None:
                    try:
                        if hasattr(val, "shape") and (len(val) == adata.shape[1]):
                            adata.var[col] = pd.Series(val, index=adata.var.index)
                        else:
                            adata.var[col] = pd.Series(
                                [val] * adata.shape[1], index=adata.var.index
                            )
                        report["restored_var_columns"].append((col, bname1))
                        restored = True
                        if verbose:
                            logger.debug(f"[safe_read_h5ad] restored var.{col} from {bname1}")
                    except Exception as e:
                        report["errors"].append(f"Failed to restore var.{col} from {bname1}: {e}")

        if (not restored) and (adata.var[col].dtype == object):
            # try JSON parsing
            sample_vals = adata.var[col].dropna().astype(str).head(20).tolist()
            looks_like_json = False
            for sv in sample_vals:
                svs = sv.strip()
                if (svs.startswith("{") and svs.endswith("}")) or (
                    svs.startswith("[") and svs.endswith("]")
                ):
                    looks_like_json = True
                    break
            if looks_like_json:
                parsed = []
                success_parse = True
                for v in adata.var[col].astype(str).values:
                    try:
                        parsed.append(json.loads(v))
                    except Exception:
                        success_parse = False
                        break
                if success_parse:
                    adata.var[col] = pd.Series(parsed, index=adata.var.index)
                    report["restored_var_columns"].append((col, "parsed_json"))
                    if verbose:
                        logger.debug(
                            f"[safe_read_h5ad] parsed var.{col} JSON strings back to Python objects"
                        )

        if (not restored) and re_categorize and adata.var[col].dtype == object:
            try:
                nunique = adata.var[col].dropna().astype(str).nunique()
                if nunique > 0 and nunique <= categorical_threshold:
                    adata.var[col] = adata.var[col].astype(str).astype("category")
                    report["recategorized_var"].append(col)
                    if verbose:
                        logger.debug(
                            f"[safe_read_h5ad] recast var.{col} -> categorical (n_unique={nunique})"
                        )
            except Exception as e:
                report["errors"].append(f"Failed to recategorize var.{col}: {e}")

    # 4) Restore uns: look for uns_{k}_backup.pkl, or keys like "<k>_json"
    uns_keys = list(adata.uns.keys())
    # First, if we have "<k>_json", convert back into k
    for k in uns_keys:
        if k.endswith("_json"):
            base = k[:-5]
            sval = adata.uns.get(k)
            try:
                parsed = json.loads(sval)
                adata.uns[base] = parsed
                report["parsed_uns_json_keys"].append(base)
                if verbose:
                    logger.debug(f"[safe_read_h5ad] parsed adata.uns['{k}'] -> adata.uns['{base}']")
                # remove the _json entry
                try:
                    del adata.uns[k]
                except KeyError:
                    pass
            except Exception as e:
                report["errors"].append(f"Failed to json-parse uns['{k}']: {e}")

    # Now try to restore pickled backups for uns keys
    # Look for files named uns_<key>_backup.pkl
    # We will attempt to restore into adata.uns[key] if backup exists
    for fname in os.listdir(backup_dir) if os.path.isdir(backup_dir) else []:
        if not fname.startswith("uns_") or not fname.endswith("_backup.pkl"):
            continue
        # fname example: "uns_clustermap_results_backup.pkl" -> key name between 'uns_' and '_backup.pkl'
        key = fname[len("uns_") : -len("_backup.pkl")]
        full = os.path.join(backup_dir, fname)
        val = _load_pickle_if_exists(full)
        if val is not None:
            adata.uns[key] = val
            report["restored_uns_keys"].append((key, full))
            if verbose:
                logger.debug(f"[safe_read_h5ad] restored adata.uns['{key}'] from {full}")

    # 5) Restore layers and obsm from backups if present
    # expected backup names: layers_<name>_backup.pkl, obsm_<name>_backup.pkl, varm_<name>_backup.pkl
    if os.path.isdir(backup_dir):
        for fname in os.listdir(backup_dir):
            if fname.startswith("layers_") and fname.endswith("_backup.pkl"):
                layer_name = fname[len("layers_") : -len("_backup.pkl")]
                full = os.path.join(backup_dir, fname)
                val = _load_pickle_if_exists(full)
                if val is not None:
                    try:
                        adata.layers[layer_name] = np.asarray(val)
                        report["restored_layers"].append((layer_name, full))
                        if verbose:
                            logger.debug(
                                f"[safe_read_h5ad] restored layers['{layer_name}'] from {full}"
                            )
                    except Exception as e:
                        report["errors"].append(
                            f"Failed to restore layers['{layer_name}'] from {full}: {e}"
                        )

            if fname.startswith("obsm_") and fname.endswith("_backup.pkl"):
                obsm_name = fname[len("obsm_") : -len("_backup.pkl")]
                full = os.path.join(backup_dir, fname)
                val = _load_pickle_if_exists(full)
                if val is not None:
                    try:
                        adata.obsm[obsm_name] = np.asarray(val)
                        report["restored_obsm"].append((obsm_name, full))
                        if verbose:
                            logger.debug(
                                f"[safe_read_h5ad] restored obsm['{obsm_name}'] from {full}"
                            )
                    except Exception as e:
                        report["errors"].append(
                            f"Failed to restore obsm['{obsm_name}'] from {full}: {e}"
                        )

            if fname.startswith("varm_") and fname.endswith("_backup.pkl"):
                varm_name = fname[len("varm_") : -len("_backup.pkl")]
                full = os.path.join(backup_dir, fname)
                val = _load_pickle_if_exists(full)
                if val is not None:
                    try:
                        adata.varm[varm_name] = np.asarray(val)
                        report["restored_varm"].append((varm_name, full))
                        if verbose:
                            logger.debug(
                                f"[safe_read_h5ad] restored varm['{varm_name}'] from {full}"
                            )
                    except Exception as e:
                        report["errors"].append(
                            f"Failed to restore varm['{varm_name}'] from {full}: {e}"
                        )

    # 6) If restore_backups True but some expected backups missing, note them
    if restore_backups and os.path.isdir(backup_dir):
        # detect common expected names from obs/var/uns/layers in adata
        expected_missing = []
        # obs/var columns
        for col in list(adata.obs.columns):
            p1 = os.path.join(backup_dir, f"obs.{col}_backup.pkl")
            p2 = os.path.join(backup_dir, f"obs.{col}_categorical_backup.pkl")
            if (not os.path.exists(p1)) and (not os.path.exists(p2)):
                # we don't require backups for every column; only record if column still looks like placeholder strings
                if adata.obs[col].dtype == object:
                    expected_missing.append(("obs", col))
        for col in list(adata.var.columns):
            p1 = os.path.join(backup_dir, f"var.{col}_backup.pkl")
            p2 = os.path.join(backup_dir, f"var.{col}_categorical_backup.pkl")
            if (not os.path.exists(p1)) and (not os.path.exists(p2)):
                if adata.var[col].dtype == object:
                    expected_missing.append(("var", col))
        # uns keys
        for k in adata.uns.keys():
            # if we have *_json or *_str variants we expect backups optionally
            if k.endswith("_json") or k.endswith("_str"):
                b = os.path.join(backup_dir, f"uns_{k[:-5]}_backup.pkl")
                if not os.path.exists(b):
                    report["missing_backups"].append(("uns", k))
        if expected_missing and verbose:
            n = len(expected_missing)
            if verbose:
                logger.warning(
                    f"[safe_read_h5ad] note: {n} obs/var object columns may not have backups; check if their content is acceptable."
                )
            # add to report
            report["missing_backups"].extend(expected_missing)

    # final summary print
    if verbose:
        logger.info("\n=== safe_read_h5ad summary ===")
        if report["restored_obs_columns"]:
            logger.info("Restored obs columns: %s", report["restored_obs_columns"])
        if report["restored_var_columns"]:
            logger.info("Restored var columns: %s", report["restored_var_columns"])
        if report["restored_uns_keys"]:
            logger.info("Restored uns keys: %s", report["restored_uns_keys"])
        if report["parsed_uns_json_keys"]:
            logger.info("Parsed uns JSON keys: %s", report["parsed_uns_json_keys"])
        if report["restored_layers"]:
            logger.info("Restored layers: %s", report["restored_layers"])
        if report["restored_obsm"]:
            logger.info("Restored obsm: %s", report["restored_obsm"])
        if report["restored_varm"]:
            logger.info("Restored varm: %s", report["restored_varm"])
        if report["recategorized_obs"] or report["recategorized_var"]:
            logger.info(
                "Recategorized columns (obs/var): %s, %s",
                report["recategorized_obs"],
                report["recategorized_var"],
            )
        if report["missing_backups"]:
            logger.info(
                "Missing backups or object columns without backups (investigate): %s",
                report["missing_backups"],
            )
        if report["errors"]:
            logger.error("Errors encountered (see report['errors']):")
            for e in report["errors"]:
                logger.error(" - %s", e)
        logger.info("=== end summary ===\n")

    return report


def safe_read_h5ad(
    path,
    backup_dir=None,
    restore_backups=True,
    re_categorize=True,
    categorical_threshold=100,
    verbose=True,
):
    """
    Safely load an AnnData saved by safe_write_h5ad and attempt to restore complex objects
    from the backup_dir produced during save.

    Parameters
    ----------
    path : str
        Path to the cleaned .h5ad produced by safe_write_h5ad.
    backup_dir : str
        Directory where safe_write_h5ad stored pickled backups (default "./uns_backups").
    restore_backups : bool
        If True, attempt to load pickled backups and restore original objects into adata.
    re_categorize : bool
        If True, try to coerce small unique-count string columns back into pandas.Categorical.
    categorical_threshold : int
        Max unique values for a column to be considered categorical for automatic recasting.
    verbose : bool
        Print progress/summary.

    Returns
    -------
    (adata, report) :
        adata : AnnData
            The reloaded (and possibly restored) AnnData instance.
        report : dict
            A report describing restored items, parsed JSON keys, and any failures.
    """
    import json
    import os
    import pickle
    from pathlib import Path

    import anndata as _ad
    import numpy as np
    import pandas as pd

    path = Path(path)

    if not backup_dir:
        backup_dir = path.parent / str(path.name).split(".")[0]

    if verbose:
        logger.info(f"[safe_read_h5ad] loading {path}")

    # 1) load the cleaned h5ad
    try:
        adata = _ad.read_h5ad(path)
    except Exception as e:
        raise RuntimeError(f"Failed to read h5ad at {path}: {e}")

    report = _restore_after_read(
        adata,
        backup_dir=backup_dir,
        restore_backups=restore_backups,
        re_categorize=re_categorize,
        categorical_threshold=categorical_threshold,
        verbose=verbose,
    )
    return adata, report


def merge_barcoded_anndatas_core(adata_single, adata_double):
    import anndata as ad
    import numpy as np

    # Step 1: Identify overlap
    overlap = np.intersect1d(adata_single.obs_names, adata_double.obs_names)

    # Step 2: Filter out overlaps from adata_single
    adata_single_filtered = adata_single[~adata_single.obs_names.isin(overlap)].copy()

    # Step 3: Add source tag
    adata_single_filtered.obs["source"] = "single_barcode"
    adata_double.obs["source"] = "double_barcode"

    # Step 4: Concatenate all components
    adata_merged = ad.concat(
        [adata_single_filtered, adata_double], join="outer", merge="same"
    )  # merge='same' preserves matching layers, obsm, etc.

    # Step 5: Merge `.uns`
    adata_merged.uns = {**adata_single.uns, **adata_double.uns}

    return adata_merged


######################################################################################################

### File conversion misc ###


def genbank_to_gff(genbank_file, output_file, record_id):
    with open(output_file, "w") as out:
        for record in SeqIO.parse(genbank_file, "genbank"):
            for feature in record.features:
                # Skip features without location information
                if feature.location is None:
                    continue
                # Extract feature information
                start = feature.location.start + 1  # Convert to 1-based index
                end = feature.location.end
                strand = "+" if feature.location.strand == 1 else "-"
                feature_type = feature.type
                # Format attributes
                attributes = ";".join(f"{k}={v}" for k, v in feature.qualifiers.items())
                # Write GFF3 line
                gff3_line = "\t".join(
                    str(x)
                    for x in [
                        record_id,
                        feature.type,
                        feature_type,
                        start,
                        end,
                        ".",
                        strand,
                        ".",
                        attributes,
                    ]
                )
                out.write(gff3_line + "\n")
