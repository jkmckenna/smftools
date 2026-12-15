# experiment_config.py
from __future__ import annotations

import ast
import json
import math
import warnings
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import IO, Any, Dict, List, Literal, Optional, Sequence, Tuple, Union, cast

from smftools.constants import (
    BAM_OUTPUTS_DIR,
    BAM_SUFFIX,
    BARCODE_BOTH_ENDS,
    BED_OUTPUTS_DIR,
    CONVERSIONS,
    FASTA_OUTPUTS_DIR,
    INFORMATICS_OUTPUTS_DIR,
    LOAD_DIR,
    MOD_LIST,
    MOD_MAP,
    MODKIT_OUTPUTS_DIR,
    REF_COL,
    SAMPLE_COL,
    SPLIT_DIR,
    STRANDS,
    TRIM,
)
from smftools.informatics.alignment_adapters import adapter_names
from smftools.informatics.basecall_source_selection import (
    describe_rejection,
    select_read_source,
)
from smftools.informatics.experiment_identity import resolve_experiment_id
from smftools.informatics.input_manifest import inspect_input_manifest
from smftools.logging_utils import get_logger

from .discover_input_files import discover_input_files
from .input_availability import (
    INPUT_OFFLINE,
    INPUT_PRESENT,
    resolve_input_availability,
    restore_offline_input_identity,
)
from .roots import resolve_config_path

# Optional dependency for YAML handling
try:
    import yaml
except Exception:
    yaml = None

import numpy as np
import pandas as pd

logger = get_logger(__name__)

#: Path values a user writes by hand, and the only ones root expansion and
#: config-relative anchoring apply to (`PSR-04`). Every other path on
#: ``ExperimentConfig`` is derived from ``output_directory`` via ``constants``.
USER_SUPPLIED_PATH_FIELDS = (
    "input_data_path",
    "input_manifest_path",
    "output_directory",
    "fasta",
    "alignment_regions_bed",
    "analysis_regions_bed",
    "plot_regions_bed",
    "fasta_regions_of_interest",
    "sample_sheet_path",
    "sequencing_summary_path",
    "model_dir",
    "custom_barcode_yaml",
    "umi_yaml",
)


def _config_directory(config_source: Optional[str]) -> Optional[Path]:
    """The directory a config was loaded from, or None when it was not a file.

    ``from_var_dict`` is also called with in-memory dicts (tests, programmatic
    construction). Those have no directory to anchor against, so relative paths
    keep resolving against the working directory for them.
    """
    if not config_source:
        return None
    candidate = Path(str(config_source)).expanduser()
    if candidate.is_file():
        return candidate.parent
    return None


AlignmentMode = Literal["align", "existing"]
InputSourceRole = Literal["raw_signal", "reads", "alignment"]

SUPPORTED_ALIGNMENT_MODES = frozenset({"align", "existing"})
SUPPORTED_ALIGNERS = frozenset(adapter_names())
_ALIGNER_ALIASES = {
    "bowtie": "bowtie2",
    "bt2": "bowtie2",
    "bwa": "bwa-mem2",
    "bwa_mem2": "bwa-mem2",
    "bwamem2": "bwa-mem2",
    "mm2": "minimap2",
    "minimap": "minimap2",
    "minimap-2": "minimap2",
}
_DISCOVERY_KIND_ORDER = ("pod5", "fast5", "fastq", "bam", "sam", "cram", "h5ad")


def _normalize_alignment_mode(value: Any) -> AlignmentMode:
    """Return a supported alignment mode or raise a configuration error."""
    mode = str(value or "align").strip().lower()
    if mode not in SUPPORTED_ALIGNMENT_MODES:
        supported = ", ".join(sorted(SUPPORTED_ALIGNMENT_MODES))
        raise ValueError(f"alignment_mode must be one of: {supported}; got {value!r}.")
    return cast(AlignmentMode, mode)


def _normalize_aligner(value: Any) -> str:
    """Normalize supported aligner aliases and reject unknown aligners early."""
    requested = str(value or "minimap2").strip().lower()
    aligner = _ALIGNER_ALIASES.get(requested, requested)
    if aligner not in SUPPORTED_ALIGNERS:
        supported = ", ".join(sorted(SUPPORTED_ALIGNERS))
        raise ValueError(f"aligner must be one of: {supported}; got {value!r}.")
    return aligner


def _recognized_discovery_counts(found: Dict[str, Any]) -> Dict[str, int]:
    """Return deterministic nonzero counts for recognized input kinds."""
    return {
        kind: len(found[f"{kind}_paths"])
        for kind in _DISCOVERY_KIND_ORDER
        if found.get(f"{kind}_paths")
    }


def _source_role_for_input(
    input_type: Optional[str], alignment_mode: AlignmentMode
) -> Optional[InputSourceRole]:
    """Derive the ingestion role from source kind and alignment policy."""
    if input_type in {"pod5", "fast5"}:
        return "raw_signal"
    if alignment_mode == "existing" and input_type in {"bam", "cram"}:
        return "alignment"
    if input_type in {"fastq", "bam"}:
        return "reads"
    return None


# -------------------------
# Utility parsing functions
# -------------------------
def _parse_bool(v: Any) -> bool:
    if isinstance(v, bool):
        return v
    if v is None:
        return False
    s = str(v).strip().lower()
    if s in ("1", "true", "t", "yes", "y", "on"):
        return True
    if s in ("0", "false", "f", "no", "n", "off", ""):
        return False
    try:
        return float(s) != 0.0
    except Exception:
        return False


def _parse_list(v: Any) -> List:
    if v is None:
        return []
    if isinstance(v, (list, tuple)):
        return list(v)
    s = str(v).strip()
    if s == "" or s.lower() == "none":
        return []
    # try JSON
    try:
        parsed = json.loads(s)
        if isinstance(parsed, list):
            return parsed
    except Exception:
        pass
    # try python literal eval
    try:
        lit = ast.literal_eval(s)
        if isinstance(lit, (list, tuple)):
            return list(lit)
    except Exception:
        pass
    # fallback comma separated
    s2 = s.strip("[]() ")
    parts = [p.strip() for p in s2.split(",") if p.strip() != ""]
    return parts


def _parse_numeric(v: Any, fallback: Any = None) -> Any:
    if v is None:
        return fallback
    if isinstance(v, (int, float)):
        return v
    s = str(v).strip()
    if s == "" or s.lower() == "none":
        return fallback
    try:
        return int(s)
    except Exception:
        try:
            return float(s)
        except Exception:
            return fallback


def _parse_resource_number(
    value: Any,
    *,
    name: str,
    default: float | int | None,
    integral: bool = False,
) -> float | int | None:
    """Strictly parse a resource value instead of silently applying a fallback."""
    if value is None or (isinstance(value, str) and value.strip().lower() in {"", "none", "null"}):
        return default
    if isinstance(value, bool):
        raise ValueError(f"{name} must be numeric, not boolean.")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric; got {value!r}.") from exc
    if not math.isfinite(parsed):
        raise ValueError(f"{name} must be finite; got {value!r}.")
    if integral:
        if not parsed.is_integer():
            raise ValueError(f"{name} must be an integer; got {value!r}.")
        return int(parsed)
    return parsed


def _parse_max_workers(v: Any) -> Optional[Union[int, str]]:
    """Parse the `direct_max_workers` config value: None, "auto", or a positive int."""
    if v is None:
        return None
    if isinstance(v, int):
        return v
    s = str(v).strip()
    if s == "" or s.lower() == "none":
        return None
    if s.lower() == "auto":
        return "auto"
    try:
        return int(s)
    except Exception:
        return None


def _try_json_or_literal(s: Any) -> Any:
    """Try parse JSON or python literal; otherwise return original string."""
    if s is None:
        return None
    if not isinstance(s, str):
        return s
    s0 = s.strip()
    if s0 == "":
        return None
    # try json
    try:
        return json.loads(s0)
    except Exception:
        pass
    # try python literal
    try:
        return ast.literal_eval(s0)
    except Exception:
        pass
    return s


def resolve_alignment_regions_bed(
    alignment_regions_bed: Any,
    fasta_regions_of_interest: Any,
) -> Optional[str]:
    """Resolve the alignment BED and its deprecated legacy alias.

    Args:
        alignment_regions_bed: New alignment-scope BED configuration value.
        fasta_regions_of_interest: Deprecated alignment-scope alias.

    Returns:
        The resolved BED path, or ``None`` when neither value is configured.

    Raises:
        ValueError: If both fields identify different paths.
    """
    current = None if alignment_regions_bed in (None, "") else str(alignment_regions_bed)
    legacy = None if fasta_regions_of_interest in (None, "") else str(fasta_regions_of_interest)
    if legacy is not None:
        warnings.warn(
            "fasta_regions_of_interest is deprecated; use alignment_regions_bed instead.",
            FutureWarning,
            stacklevel=3,
        )
    if current is None:
        return legacy
    if legacy is None:
        return current
    current_path = Path(current).expanduser().resolve(strict=False)
    legacy_path = Path(legacy).expanduser().resolve(strict=False)
    if current_path != legacy_path:
        raise ValueError(
            "alignment_regions_bed and deprecated fasta_regions_of_interest conflict; "
            "configure only alignment_regions_bed or give both fields the same path."
        )
    return current


def resolve_aligner_args(
    merged: dict,
    default_by_aligner: Optional[Dict[str, List[str]]] = None,
    aligner_synonyms: Optional[Dict[str, str]] = None,
) -> List[str]:
    """
    Resolve merged['aligner_args'] into a concrete list for the chosen aligner and sequencer.

    Behavior (search order):
      1. If aligner_args is a dict, try keys in this order (case-insensitive):
          a) "<aligner>@<sequencer>" (top-level combined key)
          b) aligner -> (if dict) sequencer (nested) -> 'default' fallback
          c) aligner -> (if list) use that list
          d) top-level 'default' key in aligner_args dict
      2. If aligner_args is a list -> return it (applies to any aligner/sequencer).
      3. If aligner_args is a string -> try parse JSON/literal or return single-element list.
      4. Otherwise fall back to builtin defaults per aligner.
    """
    # builtin defaults (aligner -> args)
    builtin_defaults = {
        "bowtie2": [],
        "bwa-mem2": [],
        "minimap2": ["-a", "-x", "map-ont", "--MD", "-Y", "-y", "-N", "5", "--secondary=no"],
        "dorado": ["--mm2-opts", "-N", "5"],
    }
    if default_by_aligner is None:
        default_by_aligner = builtin_defaults

    # synonyms mapping
    synonyms = dict(_ALIGNER_ALIASES)
    if aligner_synonyms:
        synonyms.update(aligner_synonyms)

    # canonicalize requested aligner and sequencer
    raw_aligner = merged.get("aligner", "minimap2") or "minimap2"
    raw_sequencer = merged.get("sequencer", None)  # e.g. 'ont', 'pacbio', 'illumina'
    key_align = str(raw_aligner).strip().lower()
    key_seq = None if raw_sequencer is None else str(raw_sequencer).strip().lower()
    if key_align in synonyms:
        key_align = synonyms[key_align]

    raw = merged.get("aligner_args", None)

    # helper to coerce a candidate to list[str]
    def _coerce_to_list(val):
        if isinstance(val, (list, tuple)):
            return [str(x) for x in val]
        if isinstance(val, str):
            parsed = _try_json_or_literal(val)
            if isinstance(parsed, (list, tuple)):
                return [str(x) for x in parsed]
            return [str(parsed)]
        if val is None:
            return None
        return [str(val)]

    # If dict, do layered lookups
    if isinstance(raw, dict):
        # case-insensitive dict
        top_map = {str(k).lower(): v for k, v in raw.items()}

        # 1) try combined top-level key "aligner@sequencer"
        if key_seq:
            combined_key = f"{key_align}@{key_seq}"
            if combined_key in top_map:
                res = _coerce_to_list(top_map[combined_key])
                if res:
                    return res

        # 2) try aligner key
        if key_align in top_map:
            val = top_map[key_align]
            # if nested dict: try sequencer key then 'default'
            if isinstance(val, dict):
                submap = {str(k).lower(): v for k, v in val.items()}
                if key_seq and key_seq in submap:
                    res = _coerce_to_list(submap[key_seq])
                    if res:
                        return res
                if "default" in submap:
                    res = _coerce_to_list(submap["default"])
                    if res:
                        return res
                # nothing matched inside aligner->dict; fall back to top-level aligner (no sequencer)
            else:
                # aligner maps to list/str: use it
                res = _coerce_to_list(val)
                if res:
                    return res

        # 3) try top-level 'default' key inside aligner_args mapping
        if "default" in top_map:
            res = _coerce_to_list(top_map["default"])
            if res:
                return res

        # 4) last top-level attempt: any key equal to aligner synonyms etc (already handled)
        # fallthrough to builtin
    # If user provided a concrete list -> use it
    if isinstance(raw, (list, tuple)):
        return [str(x) for x in raw]

    # If scalar string, attempt to parse
    if isinstance(raw, str):
        parsed = _try_json_or_literal(raw)
        if isinstance(parsed, (list, tuple)):
            return [str(x) for x in parsed]
        return [str(parsed)]

    # Nothing found -> fallback builtin default
    return list(default_by_aligner.get(key_align, []))


# HMM default params and helper functions
def normalize_hmm_feature_sets(raw: Any) -> Dict[str, dict]:
    """
    Normalize user-provided `hmm_feature_sets` into canonical structure:

      { group_name: {"features": {label: (lo, hi), ...}, "state": "<Modified|Non-Modified>"} }

    Accepts dict, JSON/string, None. Returns {} for empty input.
    """
    if raw is None:
        return {}
    parsed = raw
    if isinstance(raw, str):
        parsed = _try_json_or_literal(raw)
    if not isinstance(parsed, dict):
        return {}

    def _coerce_bound(x):
        if x is None:
            return None
        if isinstance(x, (int, float)):
            return float(x)
        s = str(x).strip().lower()
        if s in ("inf", "infty", "infinite"):
            return np.inf
        if s in ("none", ""):
            return None
        try:
            return float(x)
        except Exception:
            return None

    def _coerce_feature_map(feats):
        out = {}
        if not isinstance(feats, dict):
            return out
        for fname, rng in feats.items():
            if rng is None:
                out[fname] = (0.0, np.inf)
                continue
            if isinstance(rng, (list, tuple)) and len(rng) >= 2:
                lo = _coerce_bound(rng[0]) or 0.0
                hi = _coerce_bound(rng[1])
                if hi is None:
                    hi = np.inf
                out[fname] = (float(lo), float(hi) if not np.isinf(hi) else np.inf)
            else:
                # scalar -> treat as upper bound
                val = _coerce_bound(rng)
                out[fname] = (0.0, float(val) if val is not None else np.inf)
        return out

    canonical = {}
    for grp, info in parsed.items():
        if not isinstance(info, dict):
            feats = _coerce_feature_map(info)
            canonical[grp] = {"features": feats, "state": "Modified"}
            continue
        feats = _coerce_feature_map(info.get("features", info.get("ranges", {})))
        state = info.get("state", info.get("label", "Modified"))
        canonical[grp] = {"features": feats, "state": state}
    return canonical


def normalize_peak_feature_configs(raw: Any) -> Dict[str, dict]:
    """
    Normalize user-provided `hmm_peak_feature_configs` into::

      {
        layer_name: {
          "min_distance": int,
          "peak_width": int,
          "peak_prominence": float,
          "peak_threshold": float,
          "rolling_window": int,
        },
        ...
      }

    Accepts dict, JSON/string, None. Returns {} for empty input.
    """
    if raw is None:
        return {}

    parsed = raw
    if isinstance(raw, str):
        parsed = _try_json_or_literal(raw)
    if not isinstance(parsed, dict):
        return {}

    defaults = {
        "min_distance": 200,
        "peak_width": 200,
        "peak_prominence": 0.2,
        "peak_threshold": 0.8,
        "rolling_window": 1,
    }

    out: Dict[str, dict] = {}
    for layer, conf in parsed.items():
        if conf is None:
            conf = {}
        if not isinstance(conf, dict):
            # allow shorthand like 300 -> interpreted as peak_width
            conf = {"peak_width": conf}

        full = defaults.copy()
        full.update(conf)
        out[str(layer)] = {
            "min_distance": int(full["min_distance"]),
            "peak_width": int(full["peak_width"]),
            "peak_prominence": float(full["peak_prominence"]),
            "peak_threshold": float(full["peak_threshold"]),
            "rolling_window": int(full["rolling_window"]),
        }
    return out


# -------------------------
# LoadExperimentConfig
# -------------------------
class LoadExperimentConfig:
    """
    Load an experiment CSV (or DataFrame / file-like) into a typed var_dict.

    CSV expected columns: 'variable', 'value', optional 'type'.
    If 'type' missing, the loader will infer type.

    Example
    -------
    loader = LoadExperimentConfig("experiment_config.csv")
    var_dict = loader.var_dict
    """

    def __init__(self, experiment_config: Union[str, Path, IO, pd.DataFrame]):
        self.source = experiment_config
        self.df = self._load_df(experiment_config)
        self.var_dict = self._parse_df(self.df)

    @staticmethod
    def _load_df(source: Union[str, Path, IO, pd.DataFrame]) -> pd.DataFrame:
        """Load a pandas DataFrame from path, file-like, or accept if already DataFrame."""
        if isinstance(source, pd.DataFrame):
            df = source.copy()
        else:
            if isinstance(source, (str, Path)):
                p = Path(source)
                if not p.exists():
                    raise FileNotFoundError(f"Config file not found: {source}")
                df = pd.read_csv(p, dtype=str, keep_default_na=False, na_values=[""])
            else:
                # file-like
                df = pd.read_csv(source, dtype=str, keep_default_na=False, na_values=[""])
        # normalize column names
        df.columns = [c.strip() for c in df.columns]
        if "variable" not in df.columns:
            raise ValueError("Config CSV must contain a 'variable' column.")
        if "value" not in df.columns:
            df["value"] = ""
        if "type" not in df.columns:
            df["type"] = ""
        return df

    @staticmethod
    def _parse_value_as_type(value_str: Optional[str], dtype_hint: Optional[str]) -> Any:
        """
        Parse a single value string into a Python object guided by dtype_hint (or infer).
        Supports int, float, bool, list, JSON, Python literal, or string.
        """
        if value_str is None:
            return None
        v = str(value_str).strip()
        if v == "" or v.lower() == "none":
            return None

        hint = "" if dtype_hint is None else str(dtype_hint).strip().lower()

        def parse_bool(s: str):
            s2 = s.strip().lower()
            if s2 in ("1", "true", "t", "yes", "y", "on"):
                return True
            if s2 in ("0", "false", "f", "no", "n", "off"):
                return False
            raise ValueError(f"Cannot parse boolean from '{s}'")

        def parse_list_like(s: str):
            # try JSON first
            try:
                val = json.loads(s)
                if isinstance(val, list):
                    return val
            except Exception:
                pass
            # try python literal
            try:
                val = ast.literal_eval(s)
                if isinstance(val, (list, tuple)):
                    return list(val)
            except Exception:
                pass
            # fallback split
            parts = [p.strip() for p in s.strip("()[] ").split(",") if p.strip() != ""]
            return parts

        if hint in ("int", "integer"):
            return int(v)
        if hint in ("float", "double"):
            return float(v)
        if hint in ("bool", "boolean"):
            return parse_bool(v)
        if hint in ("list", "array"):
            return parse_list_like(v)
        if hint in ("string", "str"):
            return v

        # infer
        try:
            return int(v)
        except Exception:
            pass
        try:
            return float(v)
        except Exception:
            pass
        try:
            return parse_bool(v)
        except Exception:
            pass
        try:
            j = json.loads(v)
            return j
        except Exception:
            pass
        try:
            lit = ast.literal_eval(v)
            return lit
        except Exception:
            pass
        if ("," in v) and (not any(ch in v for ch in "{}[]()")):
            return [p.strip() for p in v.split(",") if p.strip() != ""]
        return v

    def _parse_df(self, df: pd.DataFrame) -> Dict[str, Any]:
        parsed: Dict[str, Any] = {}
        for idx, row in df.iterrows():
            name = str(row["variable"]).strip()
            if name == "":
                continue
            raw_val = row.get("value", "")
            raw_type = row.get("type", "")
            if pd.isna(raw_val) or str(raw_val).strip() == "":
                raw_val = None
            if name in LITERAL_NONE_KEYS and str(raw_val or "").strip().lower() == "none":
                parsed[name] = "none"  # a setting, not "unset": overrides modality defaults
                continue
            # NaN is truthy, so `raw_type or ""` does not blank an empty cell.
            hint_given = not pd.isna(raw_type) and str(raw_type).strip() != ""
            if not hint_given and name in _string_valued_fields():
                # No type hint given, but the field is declared ``str`` or
                # ``Optional[str]``: let the declaration govern rather than infer
                # from the value's shape. Inference maps "off"/"on"/"no"/"yes" to a
                # bool, so ``variant_analysis_mode: off`` -- the field's own default
                # and the documented way to disable the variant panel -- arrived as
                # boolean False and then failed the very check that names "off" as
                # valid. Every string option whose value happens to read as a
                # boolean or a number was exposed to this. Same spirit as
                # LITERAL_NONE_KEYS above.
                raw_type = "str"
            try:
                parsed_val = self._parse_value_as_type(raw_val, raw_type)
            except Exception as e:
                warnings.warn(
                    f"Failed to parse config variable '{name}' (row {idx}): {e}. Storing raw value."
                )
                parsed_val = None if raw_val is None else raw_val
            if name in parsed:
                warnings.warn(
                    f"Duplicate config variable '{name}' encountered (row {idx}). Overwriting previous value."
                )
            parsed[name] = parsed_val
        return parsed

    def to_dataframe(self) -> pd.DataFrame:
        """Return parsed config as a pandas DataFrame (variable, value)."""
        rows = []
        for k, v in self.var_dict.items():
            rows.append({"variable": k, "value": v})
        return pd.DataFrame(rows)


# -------------------------
# deep merge & defaults loader (with inheritance)
# -------------------------
def deep_merge(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    """
    Recursively merge two dicts: returns new dict = a merged with b, where b overrides.
    If both values are dicts -> merge recursively; else b replaces a.
    """
    out = dict(a or {})
    for k, v in (b or {}).items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _load_defaults_file(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    text = path.read_text(encoding="utf8")
    suffix = path.suffix.lower()
    if suffix in (".yaml", ".yml"):
        if yaml is None:
            raise RuntimeError("PyYAML required to load YAML defaults (pip install pyyaml).")
        return yaml.safe_load(text) or {}
    elif suffix == ".json":
        return json.loads(text or "{}")
    else:
        # try json then yaml if available
        try:
            return json.loads(text)
        except Exception:
            if yaml is not None:
                return yaml.safe_load(text) or {}
            raise RuntimeError(f"Unknown defaults file type for {path}; provide JSON or YAML.")


def load_defaults_with_inheritance(
    defaults_dir: Union[str, Path],
    modality: Optional[str],
    *,
    default_basename: str = "default",
    allowed_exts: Tuple[str, ...] = (".yaml", ".yml", ".json"),
    debug: bool = False,
) -> Tuple[Dict[str, Any], List[str]]:
    """
    Strict loader: only loads default + modality + any explicit 'extends' chain.

    - defaults_dir: directory containing defaults files.
    - modality: name of modality (e.g. "GpC"). We look for <modality>.<ext> in defaults_dir.
    - default_basename: name of fallback default file (without extension).
    - allowed_exts: allowed extensions to try.
    - debug: if True, prints what was loaded.

    Returns (merged_defaults_dict, load_order_list) where load_order_list are resolved file paths read.
    """
    pdir = Path(defaults_dir) if defaults_dir is not None else None
    if pdir is None or not pdir.exists():
        return {}, []

    # Resolve a "name" to a file in defaults_dir.
    # Only treat `name` as an explicit path if it contains a path separator or is absolute.
    def resolve_name_to_path(name: str) -> Optional[Path]:
        n = str(name).strip()
        if n == "":
            return None
        cand = Path(n)
        # If user provided a path-like string (contains slash/backslash or absolute), allow it
        if cand.is_absolute() or ("/" in n) or ("\\" in n):
            if cand.exists() and cand.suffix.lower() in allowed_exts:
                return cand.resolve()
            return None
        # Otherwise only look inside defaults_dir for name + ext (do NOT treat bare name as arbitrary file)
        for ext in allowed_exts:
            p = pdir / f"{n}{ext}"
            if p.exists():
                return p.resolve()
        return None

    visited = set()
    load_order: List[str] = []

    def _rec_load(name_or_path: Union[str, Path]) -> Dict[str, Any]:
        # Resolve to a file path (strict)
        if isinstance(name_or_path, Path):
            p = name_or_path
        else:
            p = resolve_name_to_path(str(name_or_path))
        if p is None:
            if debug:
                print(f"[defaults loader] resolve failed for '{name_or_path}'")
            return {}
        p = Path(p).resolve()
        p_str = str(p)
        if p_str in visited:
            if debug:
                print(f"[defaults loader] already visited {p_str} (skipping to avoid cycle)")
            return {}
        visited.add(p_str)

        data = _load_defaults_file(p)  # reuse your existing helper
        if not isinstance(data, dict):
            if debug:
                print(f"[defaults loader] file {p_str} did not produce a dict -> ignoring")
            data = {}

        # Extract any extends/inherits keys (string or list). They reference other named default files.
        bases = []
        for key in ("extends", "inherits", "base"):
            if key in data:
                b = data.pop(key)
                if isinstance(b, (list, tuple)):
                    bases = list(b)
                elif isinstance(b, str):
                    bases = [b]
                break

        merged = {}
        # Load bases first (in order); bases are resolved relative to defaults_dir unless given as path
        for base_name in bases:
            base_defaults = _rec_load(base_name)
            merged = deep_merge(merged, base_defaults)

        # Then merge this file's data (this file overrides its bases)
        merged = deep_merge(merged, data)
        load_order.append(p_str)
        if debug:
            print(f"[defaults loader] loaded {p_str}")
        return merged

    merged_defaults = {}
    # Load default.* first if present
    def_path = resolve_name_to_path(default_basename)
    if def_path is not None:
        merged_defaults = deep_merge(merged_defaults, _rec_load(def_path))

    # Load modality.* if present (modality overrides default)
    if modality:
        mod_path = resolve_name_to_path(modality)
        if mod_path is not None:
            merged_defaults = deep_merge(merged_defaults, _rec_load(mod_path))
        else:
            if debug:
                print(f"[defaults loader] no modality file found for '{modality}' in {pdir}")

    if debug:
        print("[defaults loader] final load order:", load_order)
    return merged_defaults, load_order


# -------------------------
# ExperimentConfig dataclass
# -------------------------
_DEFAULT_LEIDEN_RESOLUTION_BY_STRATEGY = {"pca": 0.5, "umap": 0.01, "nmf": 0.01, "cp": 0.0005}


# Keys whose value "none" is a choice (it must override a modality default),
# not an unset value.
LITERAL_NONE_KEYS = frozenset({"hmm_context_model"})


@lru_cache(maxsize=1)
def _string_valued_fields() -> frozenset:
    """Names of ``ExperimentConfig`` fields declared as a plain string.

    Used by `LoadExperimentConfig._parse_df` to keep a declared ``str`` field
    from being inferred into a bool or a number when the config CSV leaves the
    ``type`` column blank. Resolved on first use, not at import: the dataclass is
    defined below this point.
    """
    return frozenset(
        name
        for name, field in ExperimentConfig.__dataclass_fields__.items()
        if str(field.type) in ("str", "Optional[str]")
    )


HMM_EMISSION_SCOPES = ("auto", "fit_group", "shared", "shared_efficiency")
HMM_TRANSITION_SCOPES = ("fit_group", "pooled")


def _parse_hmm_transition_scope(value: Any) -> str:
    """``hmm_transition_scope`` (`HPS-16`): fit_group (default) | pooled."""
    scope = str(value or "fit_group").strip().lower()
    if scope not in HMM_TRANSITION_SCOPES:
        raise ValueError(
            f"hmm_transition_scope must be one of {HMM_TRANSITION_SCOPES}, not {value!r}"
        )
    return scope


def _parse_hmm_emission_scope(value: Any) -> str:
    """``hmm_emission_scope`` (`HPS-01`): fit_group (default) | shared | shared_efficiency."""
    scope = str(value or "fit_group").strip().lower()
    if scope not in HMM_EMISSION_SCOPES:
        raise ValueError(f"hmm_emission_scope must be one of {HMM_EMISSION_SCOPES}, not {value!r}")
    return scope


def _parse_hmm_axis(value: Any) -> str:
    """``hmm_axis`` (`HPS-11`): ``bp`` (default) or ``sites``."""
    axis = str(value or "bp").strip().lower()
    if axis not in ("sites", "bp"):
        raise ValueError(f"hmm_axis must be 'sites' or 'bp', not {value!r}")
    return axis


def _parse_hmm_reference_groups(value: Any) -> Dict[str, List[str]]:
    """``hmm_reference_groups`` from config (`HXR-01`): name -> references sharing
    one HMM fit; a mapping, or its JSON/YAML text (CSV configs)."""
    if value is None or (isinstance(value, str) and value.strip().lower() in ("", "none", "{}")):
        return {}
    if isinstance(value, str):
        import yaml

        value = yaml.safe_load(value)
    if not isinstance(value, dict):
        raise ValueError(
            f"hmm_reference_groups must be a mapping of name -> references, not {value!r}"
        )
    groups: Dict[str, List[str]] = {}
    for name, members in value.items():
        if isinstance(members, str):
            members = [members]
        groups[str(name)] = [str(member) for member in (members or [])]
    return groups


def _parse_hmm_variants(value: Any) -> Dict[str, Dict[str, Any]]:
    """``hmm_variants`` from config: a mapping, or its JSON/YAML text (CSV configs)."""
    if value is None or (isinstance(value, str) and value.strip().lower() in ("", "none", "{}")):
        return {}
    if isinstance(value, str):
        import yaml

        value = yaml.safe_load(value)
    if not isinstance(value, dict):
        raise ValueError(f"hmm_variants must be a mapping of name -> settings, not {value!r}")
    return {str(name): dict(settings or {}) for name, settings in value.items()}


#: The endogenous CpG model's defaults (`HPS-15`; also in ``default.yaml``).
DEFAULT_HMM_CPG_SETTINGS: Dict[str, Any] = {
    "hmm_axis": "sites",
    "hmm_emission_scope": "shared",
    "hmm_emission_groupby": [],
    "hmm_efficiency_groupby": [],
    "hmm_efficiency_covariates": [],
}


def _parse_hmm_settings(value: Any) -> Dict[str, Any]:
    """A settings mapping (e.g. ``hmm_cpg_settings``), or its JSON/YAML text."""
    if value is None or (isinstance(value, str) and value.strip().lower() in ("", "none", "{}")):
        return {}
    if isinstance(value, str):
        import yaml

        value = yaml.safe_load(value)
    if not isinstance(value, dict):
        raise ValueError(f"HMM settings must be a mapping of setting -> value, not {value!r}")
    return {str(key): setting for key, setting in value.items()}


@dataclass
class ExperimentConfig:
    # Compute
    threads: Optional[int] = None
    plot_threads_fraction: float = 0.5
    device: str = "auto"

    # General I/O
    input_data_path: Optional[str] = None
    input_manifest_path: Optional[str] = None
    input_manifest_digest: Optional[str] = None
    output_directory: Optional[str] = None
    emit_log_file: Optional[bool] = True
    emit_perf_log: Optional[bool] = True
    perf_log_sample_interval_seconds: float = 2.0
    log_level: Optional[str] = "INFO"
    fasta: Optional[str] = None
    bam_suffix: str = BAM_SUFFIX
    recursive_input_search: bool = True
    input_type: Optional[str] = None
    input_files: Optional[List[Path]] = None
    # Whether the configured raw input can be read right now. `offline` means the
    # path is on a detached volume -- expected once raw data is archived, and only
    # an error for the stages that actually consume it (`PSR-01`).
    input_availability: str = INPUT_PRESENT
    input_unavailable_volume: Optional[str] = None
    input_unavailable_detail: Optional[str] = None
    alignment_mode: AlignmentMode = "align"
    input_source_role: Optional[InputSourceRole] = None
    informatics_outputs_dir: str = INFORMATICS_OUTPUTS_DIR
    informatics_outputs_path: Optional[str] = None
    bam_outputs_dir: str = BAM_OUTPUTS_DIR
    bam_outputs_path: Optional[str] = None
    fasta_outputs_dir: str = FASTA_OUTPUTS_DIR
    fasta_outputs_path: Optional[str] = None
    bed_outputs_dir: str = BED_OUTPUTS_DIR
    bed_outputs_path: Optional[str] = None
    modkit_outputs_dir: str = MODKIT_OUTPUTS_DIR
    modkit_outputs_path: Optional[str] = None
    split_dir: str = SPLIT_DIR
    split_path: Optional[str] = None
    strands: List[str] = field(default_factory=lambda: STRANDS)
    conversions: List[str] = field(default_factory=lambda: CONVERSIONS)
    alignment_regions_bed: Optional[str] = None
    analysis_regions_bed: Optional[str] = None
    plot_regions_bed: Optional[str] = None
    plot_allow_unanalyzed_gaps: bool = False
    plot_subsample_seed: int = 0
    fasta_regions_of_interest: Optional[str] = None
    sample_sheet_path: Optional[str] = None
    sample_sheet_mapping_column: Optional[str] = "Experiment_name_and_barcode"
    experiment_id: Optional[str] = None
    experiment_name: Optional[str] = None
    input_already_demuxed: bool = False
    # Re-scan read sequences for barcodes even when the input is already
    # demultiplexed, purely to recover the single- vs double-ended status that
    # a demuxed FASTQ tree does not carry (`EGL-29a`). The assigned barcode
    # stays authoritative -- this only adds `demux_type`, plus a
    # `barcode_agreement` column reporting where the re-derived call differs.
    # Separate from `input_already_demuxed`, whose meaning ("do not demux") is
    # correct as it stands and should not be overloaded.
    derive_demux_status_from_sequence: bool = False
    # Reference name(s) of an unbarcoded spike-in amplicon carried through the
    # prep (`F35`). Because it is pooled without a barcode of its own, its true
    # assignment is known for every read, so any barcode observed on one is a
    # mis-barcoding event by construction -- a direct count of known errors
    # rather than an inferred rate. Named explicitly rather than guessed at:
    # inferring "the unbarcoded reference" would silently pick the wrong
    # amplicon on a run that has none.
    spike_in_references: List[str] = field(default_factory=list)
    # Use dorado/MinKNOW's `sequencing_summary.txt` for demux status when one is
    # present (`EGL-29c`). Free when available, absent often enough that the
    # sequence scanner above stays the primary route. None auto-discovers beside
    # the input.
    use_sequencing_summary_demux_status: bool = True
    sequencing_summary_path: Optional[str] = None
    # Per-end barcode score above which an end counts as barcoded. The scores
    # are bimodal with a valley near 60-65; the split moves ~4 points across
    # thresholds from 55 to 70, so this is not a delicate choice.
    barcode_end_score_threshold: float = 62.0
    # Warn when more than this fraction of comparable reads disagree.
    barcode_disagreement_warn_fraction: float = 0.01
    summary_file: Optional[Path] = None

    # FASTQ input specific
    fastq_barcode_map: Optional[Dict[str, str]] = None
    fastq_auto_pairing: bool = True

    # Remove intermediate file options
    delete_intermediate_bams: bool = False
    delete_intermediate_tsvs: bool = True

    # Conversion/Deamination file handling
    delete_intermediate_hdfs: bool = True

    # Direct SMF specific params for initial AnnData loading
    batch_size: int = 4
    skip_unclassified: bool = True
    skip_bam_split: bool = True
    skip_bam_qc: bool = False
    delete_batch_hdfs: bool = True
    # None (default) processes batches serially in-process, unchanged from prior
    # releases. A positive int processes up to that many batches concurrently via
    # multiprocessing.Pool (set batch_size=1 for one worker task per sample, the
    # finest granularity); "auto" picks a worker count from CPU count and estimated
    # per-batch memory footprint. See modkit_extract_to_adata's max_workers docstring.
    direct_max_workers: Optional[Union[int, str]] = None

    # Read subsampling
    max_basecall_reads: Optional[int] = None
    max_reads_per_barcode: Optional[int] = None

    # NaN fill strategy layers
    clean_nan_layers: List[str] = field(default_factory=lambda: ["nan0_0minus1", "nan_half"])

    # Sequencing modality and general experiment params
    smf_modality: Optional[str] = None
    sequencer: Optional[str] = None

    # Enzyme / mod targets
    mod_target_bases: List[str] = field(default_factory=lambda: ["GpC", "CpG"])
    enzyme_target_bases: List[str] = field(default_factory=lambda: ["GpC"])

    # Conversion/deamination
    conversion_types: List[str] = field(default_factory=lambda: ["5mC"])

    # Nanopore specific for basecalling and demultiplexing
    model_dir: Optional[str] = None
    barcode_kit: Optional[str] = None
    barcodes_to_include: Optional[List[str]] = None
    emit_moves: Optional[bool] = True
    model: str = "hac"
    barcode_both_ends: bool = BARCODE_BOTH_ENDS
    trim: bool = TRIM
    demux_backend: str = "dorado"  # "smftools" or "dorado"
    use_umi: bool = False
    umi_adapters: List[Optional[str]] = field(default_factory=lambda: [None, None])
    umi_length: Optional[int] = None
    umi_min_entropy: float = 1.65
    umi_cluster_max_edit_distance: int = 2
    umi_search_window: int = 200
    umi_adapter_matcher: str = "exact"
    umi_adapter_max_edits: Optional[int] = None
    # smftools barcode extraction (when demux_backend="smftools")
    # barcode_kit can be an alias from BARCODE_KIT_ALIASES or "custom" (requires custom_barcode_yaml)
    custom_barcode_yaml: Optional[str] = None
    barcode_adapters: List[Optional[str]] = field(default_factory=lambda: [None, None])
    barcode_search_window: int = 200
    barcode_max_edit_distance: Optional[int] = None
    barcode_adapter_matcher: str = "edlib"
    barcode_composite_max_edits: Optional[int] = None
    barcode_min_separation: Optional[int] = None
    barcode_min_score: Optional[int] = None
    # Barcode flanking configuration
    barcode_ends: Optional[str] = None  # both | read_start | read_end | left_only | right_only
    barcode_amplicon_gap_tolerance: Optional[int] = None
    # UMI flanking configuration
    umi_ends: Optional[str] = None
    umi_flank_mode: Optional[str] = None
    umi_amplicon_max_edits: Optional[int] = None
    same_orientation: Optional[bool] = None  # UMI flanking orientation override
    umi_kit: Optional[str] = (
        None  # UMI kit alias (e.g. "dual-nextera-12") or "custom" with umi_yaml
    )
    umi_yaml: Optional[str] = None  # Path to UMI YAML config file (when umi_kit is "custom")
    # General basecalling params
    filter_threshold: float = 0.8
    # Modified basecalling specific params
    m6A_threshold: float = 0.7
    m5C_threshold: float = 0.7
    hm5C_threshold: float = 0.7
    thresholds: List[float] = field(default_factory=list)
    mod_list: List[str] = field(
        default_factory=lambda: list(MOD_LIST)
    )  # Dorado modified basecalling codes
    mod_map: Dict[str, str] = field(
        default_factory=lambda: dict(MOD_MAP)
    )  # Map from dorado modified basecalling codes to codes used in modkit_extract_to_adata function

    # Alignment params
    mapping_threshold: float = 0.01  # Min threshold for fraction of reads in a sample mapping to a reference in order to include the reference in the anndata
    align_from_bam: bool = (
        False  # Whether minimap2 should align from a bam file as input. If False, aligns from FASTQ
    )
    aligner: str = "dorado"
    aligner_args: Optional[List[str]] = None
    make_bigwigs: bool = False
    make_beds: bool = False
    annotate_secondary_supplementary: bool = True
    # Post-alignment rescue pass: when the alignment FASTA has nested/
    # overlapping reference variants for one locus (e.g. a WT contig and a
    # shorter deletion-allele contig), minimap2's primary-alignment pick can
    # be objectively worse (less read coverage) than one of its own secondary
    # alignments. Re-flags primary/secondary BAM bits by read coverage before
    # anything downstream commits a read's Reference_strand. Modality-
    # agnostic; a no-op for reads with no secondary alignments, so on by
    # default.
    rescue_secondary_alignments: bool = True
    rescue_min_margin_bp: int = 20
    rescue_min_margin_fraction: float = 0.01
    samtools_backend: str = "auto"
    bedtools_backend: str = "auto"
    bigwig_backend: str = "auto"
    # direct modality's modification-signal source: "pysam" decodes BAM MM/ML tags
    # directly (no external tool, streaming-compatible; see dev/pipeline_
    # scaling_audit.md's Track B notes for why it was added); "modkit" runs
    # modkit extract to a TSV first (the original path). modkit is the
    # default for now -- on real data, pysam's decode (even with
    # direct_signal_impute_uncalled_canonical enabled) produces a
    # substantially lower downstream QC-pass rate than modkit's own output
    # on the same reads, and the root cause of that gap (a real per-position
    # probability-value divergence, not just a coverage/count difference)
    # isn't understood yet. Revisit once that's root-caused.
    direct_signal_backend: str = "modkit"
    # pysam backend only: positions of the canonical base with no explicit MM/ML
    # tag entry are left NaN (no information) by default -- the honest reading
    # of the SAM spec. modkit's own convention instead fills these with a
    # synthetic "canonical, probability 1.0" call (its TSV's inferred=True
    # rows). Set True to mirror modkit's imputation exactly, for A/B comparison
    # against modkit-extract-era results on the same data; leave False for the
    # statistically correct default. No effect when direct_signal_backend="modkit".
    direct_signal_impute_uncalled_canonical: bool = False

    # Anndata structure
    reference_column: Optional[str] = REF_COL
    sample_column: Optional[str] = SAMPLE_COL

    # General Plotting
    sample_name_col_for_plotting: Optional[str] = "Barcode"
    rows_per_qc_histogram_grid: int = 12
    clustermap_demux_types_to_plot: List[str] = field(
        default_factory=lambda: ["single", "double", "already"]
    )
    plot_mismatch_clustermaps: bool = True
    read_span_quality_clustermap_sort_method: str = "hierarchical"
    read_span_quality_clustermap_pca_n_components: Optional[int] = 20
    read_span_quality_clustermap_pca_sort_component: int = 0

    # Preprocessing - Read length and quality filter params
    read_coord_filter: Optional[Sequence[float]] = field(default_factory=lambda: [None, None])
    read_len_filter_thresholds: Optional[Sequence[float]] = field(
        default_factory=lambda: [None, None]
    )
    mapped_len_filter_thresholds: Optional[Sequence[float]] = field(
        default_factory=lambda: [100, None]
    )
    read_len_to_ref_ratio_filter_thresholds: Optional[Sequence[float]] = field(
        default_factory=lambda: [None, None]
    )
    mapped_len_to_ref_ratio_filter_thresholds: Optional[Sequence[float]] = field(
        default_factory=lambda: [0.4, 1.5]
    )
    mapped_len_to_read_len_ratio_filter_thresholds: Optional[Sequence[float]] = field(
        default_factory=lambda: [None, None]
    )
    read_quality_filter_thresholds: Optional[Sequence[float]] = field(
        default_factory=lambda: [15, None]
    )
    read_mapping_quality_filter_thresholds: Optional[Sequence[float]] = field(
        default_factory=lambda: [None, None]
    )

    # Preprocessing - CIGAR-based internal indel filter params
    max_internal_insertion_length: Optional[float] = 10
    max_internal_deletion_length: Optional[float] = 10
    bypass_filter_reads_on_cigar_indels: bool = False
    force_redo_filter_reads_on_cigar_indels: bool = True

    # Preprocessing - Deaminase PCR-chimera labeling params (deaminase modality only)
    bypass_label_deaminase_pcr_chimeras: bool = False
    deaminase_chimera_min_events_per_span: int = 3
    # How many consecutive same-direction deamination events form a supported
    # segment. Counted over events, not genomic distance: a retained base says a
    # position resisted conversion, not that the opposite strand's chemistry
    # applied. The variant lane's `variant_chimera_min_adjacent_sites` is the
    # same idea for SNP sites (`EGL-16`); this is its deamination counterpart.
    # BIC-style cost per added change point in deamination segmentation. The
    # number of switches is inferred from this, not supplied: long reads may
    # carry several joins, which a fixed two-segment model cannot express.
    deaminase_segment_penalty_scale: float = 3.0
    # Minimum informative positions on either side of a candidate change point.
    deaminase_segment_min_observations: int = 3
    # Conversion efficiency / error for segmentation: "library" pools them from the
    # run's pure molecules (`estimate_library_rates`); "read" estimates them per read,
    # which dilutes on a chimera -- both strands then convert at about half rate --
    # and hides the switch it should find.
    deaminase_segment_rates: str = "library"
    # Reads sampled (spread over every batch) to estimate the library rates.
    deaminase_rate_calibration_reads: int = 2000
    # Conversions needed on a second strand before the change-point search runs;
    # reads with fewer cannot hold a supported switch and get one segment directly.
    deaminase_segment_min_minority_events: int = 4
    # Reads per parallel segmentation batch. Batched within ragged shards, not
    # per shard: raw stores are heavily skewed (one `251105` shard holds 72% of
    # reads), so shard-level dispatch would cap the speedup near 1.4x.
    deaminase_segment_batch_reads: int = 250
    deaminase_chimera_min_segment_purity: float = 0.9
    deaminase_chimera_max_single_strand_fraction: float = 0.8
    # When a deaminase PCR chimera is removed, as opposed to merely flagged on
    # obs["deaminase_PCR_chimera"].
    #   "read_qc"    -- ANDed out of passes_read_qc, so removed before dedup.
    #   "post_dedup" -- flagged only; the consumer decides. Chimeras then survive
    #                   QC and dedup carrying their flag, which is what lets a
    #                   chimera frequency be reported at each processing stage.
    # Default preserves the original ordering, so existing runs reproduce. Under
    # "post_dedup", complexity no longer excludes chimeras for free (read QC is
    # not doing it), which `_complexity_plots` handles explicitly, and chimeric
    # reads reach spatial/HMM materialization, since those stages select
    # passes_dedup/passes_qc as their filter_mask.
    deaminase_chimera_filter_stage: str = "read_qc"
    # Raw - emit per reference x barcode chimera-rate QC plot (deaminase modality only)
    bypass_raw_chimera_rate_plot: bool = False

    # Preprocessing - Optional reindexing params
    reindexing_offsets: Dict[str, int] = field(default_factory=dict)
    reindexed_var_suffix: Optional[str] = "reindexed"
    # Per-reference display inversion: {ref: True} flips the sign of that
    # reference's reindexed coordinate (see reindex_references_adata) so
    # "left of anchor = negative, right of anchor = positive" still holds
    # once the reference is rendered in reverse column order. Pass a single
    # bool (e.g. True) instead of a dict to invert every reference at once
    # without listing them individually. Additive to reindexing_offsets;
    # independent of the legacy global invert_adata flag.
    reindexing_invert: Union[bool, Dict[str, bool]] = field(default_factory=dict)

    # Preprocessing - Direct mod detection binarization params
    fit_position_methylation_thresholds: Optional[bool] = (
        False  # Whether to use Youden J-stat to determine position by positions thresholds for modification binarization.
    )
    binarize_on_fixed_methlyation_threshold: Optional[float] = (
        0.7  # The threshold used to binarize the anndata using a fixed value if fitting parameter above is False.
    )
    positive_control_sample_methylation_fitting: Optional[str] = (
        None  # A positive control Sample_name to use for fully modified template data
    )
    negative_control_sample_methylation_fitting: Optional[str] = (
        None  # A negative control Sample_name to use for fully unmodified template data
    )
    infer_on_percentile_sample_methylation_fitting: Optional[int] = (
        10  # If a positive/negative control are not provided and fitting the data is requested, use the indicated percentile windows from the top and bottom of the dataset.
    )
    inference_variable_sample_methylation_fitting: Optional[str] = (
        "Raw_modification_signal"  # The obs column value used for the percentile metric above.
    )
    fit_j_threshold: Optional[float] = (
        0.5  # The J-statistic threhold to use for determining which positions pass qc for mod detection thresholding
    )
    output_binary_layer_name: Optional[str] = "binarized_methylation"

    # Preprocessing - Read modification filter params
    read_mod_filtering_gpc_thresholds: List[float] = field(default_factory=lambda: [0.025, 0.975])
    read_mod_filtering_cpg_thresholds: List[float] = field(default_factory=lambda: [0.00, 1])
    read_mod_filtering_c_thresholds: List[float] = field(default_factory=lambda: [0.025, 0.975])
    read_mod_filtering_a_thresholds: List[float] = field(default_factory=lambda: [0.025, 0.975])
    read_mod_filtering_use_other_c_as_background: bool = True
    min_valid_fraction_positions_in_read_vs_ref: float = 0.2

    # Preprocessing - plotting params
    obs_to_plot_pp_qc: List[str] = field(
        default_factory=lambda: [
            "read_length",
            "mapped_length",
            "read_quality",
            "mapping_quality",
            "mapped_length_to_reference_length_ratio",
            "mapped_length_to_read_length_ratio",
            "Raw_modification_signal",
        ]
    )

    # Preprocessing - Duplicate detection params
    duplicate_detection_site_types: List[str] = field(
        default_factory=lambda: ["GpC", "CpG", "ambiguous_GpC_CpG"]
    )
    duplicate_detection_demux_types_to_use: List[str] = field(
        default_factory=lambda: ["single", "double", "already"]
    )
    duplicate_detection_distance_threshold: float = 0.07
    hamming_vs_metric_keys: List[str] = field(default_factory=lambda: ["Fraction_C_site_modified"])
    duplicate_detection_keep_best_metric: str = "read_quality"
    duplicate_detection_window_size_for_hamming_neighbors: int = 50
    duplicate_detection_min_overlapping_positions: int = 20
    duplicate_detection_do_hierarchical: bool = True
    duplicate_detection_hierarchical_linkage: str = "average"
    duplicate_detection_do_pca: bool = False
    duplicate_detection_pca_n_components: int = 50
    duplicate_detection_pca_center: bool = True
    duplicate_detection_max_reads_per_window: int = 20000
    duplicate_detection_n_permutation_passes: int = 4
    duplicate_detection_permutation_seed: int = 0
    duplicate_detection_max_rounds: int = 6
    duplicate_detection_min_progress_rounds_before_stop: int = 1
    duplicate_detection_chunk_presort_metric: str = "Fraction_any_C_site_modified"
    duplicate_detection_round_shuffle_seed: int = 0
    duplicate_detection_hierarchical_max_representatives: int = 5000
    duplicate_detection_span_agnostic_banding: bool = True
    duplicate_detection_anchor_window_sites: int = 0
    duplicate_detection_anchor_window_stride_sites: int = 0
    duplicate_detection_max_anchor_windows: int = 512
    duplicate_detection_banding_uniform_span_skip_fraction: float = 0.9

    # Preprocessing - Position QC
    position_max_nan_threshold: float = 0.1
    mismatch_frequency_range: Sequence[float] = field(default_factory=lambda: [0.05, 0.95])
    mismatch_frequency_layer: str = "mismatch_integer_encoding"
    mismatch_frequency_read_span_layer: str = "read_span_mask"
    mismatch_base_frequency_exclude_mod_sites: bool = False
    variant_analysis_mode: str = "off"
    variant_qc_min_callable_sites: Optional[int] = None
    variant_qc_min_callable_fraction: Optional[float] = None
    variant_qc_min_calls_per_state: Optional[int] = None
    variant_qc_disallowed_event_classes: List[str] = field(default_factory=list)
    # How many consecutive informative variant sites must call the *other*
    # reference before a read is reported as a reference-switching chimera.
    # Sites, not bases: variant sites are sparse, so one discordant site would
    # otherwise open an interpolated segment spanning hundreds of positions.
    # The variant caller previously had no such floor -- unlike the deaminase
    # chimera path, which has carried `deaminase_chimera_min_events_per_span`
    # all along -- and flagged 100% of QC-passing pilot reads on 2-3 discordant
    # bases out of ~2,300 (`F14`). Set to 1 to restore the previous behavior.
    variant_chimera_min_adjacent_sites: int = 2
    references_to_align_for_variant_annotation: List[Optional[str]] = field(
        default_factory=lambda: [None, None]
    )

    # Spatial Analysis - Clustermap params
    layer_for_clustermap_plotting: Optional[str] = "nan0_0minus1"
    clustermap_cmap_c: Optional[str] = "coolwarm"
    clustermap_cmap_gpc: Optional[str] = "coolwarm"
    clustermap_cmap_cpg: Optional[str] = "coolwarm"
    clustermap_cmap_a: Optional[str] = "coolwarm"
    spatial_clustermap_sortby: Optional[str] = "gpc"
    # Crop the plotted x-axis to the union of read spans for each reference.
    # Default on: on the `241213` pilot ~40% of the full reference had no
    # read at all, so the uncropped panel spends most of its width on
    # positions no molecule covers. Per reference rather than per barcode --
    # barcode spans there differ from the union by <2% of positions, which
    # does not justify losing a common x-axis across panels.
    spatial_clustermap_restrict_to_read_span: bool = True
    # Reads drawn per (reference, sample) clustermap; larger groups are
    # randomly subsampled with a seed. Raised to 10,000 (`EGL-27`) in the
    # dataclass *and* `default.yaml` -- the YAML sits above the dataclass on the
    # CLI path (`F18`), so changing only one leaves every real run on the old
    # value, which is the trap `EGL-22` hit.
    clustermap_max_reads_per_plot: Optional[int] = 10000
    spatial_position_matrix_max_reads: int = 1000
    spatial_position_matrix_min_count_for_pairwise: int = 10
    spatial_position_matrix_max_width: int = 5000
    spatial_position_matrix_max_mb: int = 1024
    omit_chimeric_reads: bool = True
    overlay_variant_calls: bool = False
    variant_overlay_seq1_color: str = "white"
    variant_overlay_seq2_color: str = "black"
    variant_overlay_marker_size: float = 4.0
    rolling_nn_layer: Optional[str] = "nan0_0minus1"
    rolling_nn_plot_layer: Optional[str] = "nan0_0minus1"
    rolling_nn_plot_layers: List[str] = field(
        default_factory=lambda: ["nan0_0minus1", "nan0_0minus1"]
    )
    rolling_nn_window: int = 10
    rolling_nn_step: int = 1
    rolling_nn_min_overlap: int = 8
    rolling_nn_return_fraction: bool = True
    rolling_nn_obsm_key: str = "rolling_nn_dist"
    rolling_nn_site_types: Optional[List[str]] = None
    rolling_nn_write_zero_pairs_csvs: bool = True
    rolling_nn_zero_pairs_uns_key: Optional[str] = None
    rolling_nn_zero_pairs_segments_key: Optional[str] = None
    rolling_nn_zero_pairs_layer_key: Optional[str] = None
    rolling_nn_zero_pairs_refine: bool = True
    rolling_nn_zero_pairs_max_nan_run: Optional[int] = None
    rolling_nn_zero_pairs_merge_gap: int = 0
    rolling_nn_zero_pairs_max_segments_per_read: Optional[int] = None
    rolling_nn_zero_pairs_max_overlap: Optional[int] = None
    rolling_nn_zero_pairs_layer_overlap_mode: str = "binary"
    rolling_nn_zero_pairs_layer_overlap_value: Optional[int] = None
    rolling_nn_zero_pairs_keep_uns: bool = True
    rolling_nn_zero_pairs_segments_keep_uns: bool = True
    rolling_nn_zero_pairs_top_segments_per_read: Optional[int] = None
    rolling_nn_zero_pairs_top_segments_max_overlap: Optional[int] = None
    rolling_nn_zero_pairs_top_segments_min_span: Optional[float] = None
    rolling_nn_zero_pairs_top_segments_write_csvs: bool = True
    rolling_nn_zero_pairs_segment_histogram_bins: int = 30

    # Cross-sample rolling NN analysis
    cross_sample_analysis: bool = False
    cross_sample_grouping_col: Optional[str] = None
    cross_sample_random_seed: int = 42
    delta_hamming_chimeric_span_threshold: int = 200

    # Spatial Analysis - UMAP/Leiden params
    layer_for_umap_plotting: Optional[str] = "nan_half"
    umap_layers_to_plot: List[str] = field(
        default_factory=lambda: ["mapped_length", "Raw_modification_signal"]
    )

    # Spatial Analysis - Spatial Autocorrelation params
    autocorr_normalization_method: str = "pearson"
    rows_per_qc_autocorr_grid: int = 12
    autocorr_rolling_window_size: int = 25
    autocorr_max_lag: int = 800
    autocorr_site_types: List[str] = field(default_factory=lambda: ["GpC", "CpG", "C"])

    # Spatial Analysis - Correlation Matrix params
    correlation_matrix_types: List[str] = field(
        default_factory=lambda: ["pearson", "binary_covariance"]
    )
    correlation_matrix_cmaps: List[str] = field(default_factory=lambda: ["seismic", "viridis"])
    correlation_matrix_site_types: List[str] = field(default_factory=lambda: ["GpC_site"])
    correlation_matrix_flip_axes: bool = True
    correlation_matrix_n_ticks: int = 10
    correlation_matrix_tick_fontsize: int = 7
    correlation_matrix_tick_rotation: float = 90.0
    correlation_matrix_filter_positions: bool = True

    # HMM params
    hmm_n_states: int = 2
    hmm_init_emission_probs: List[list] = field(default_factory=lambda: [[0.8, 0.2], [0.2, 0.8]])
    hmm_init_transition_probs: List[list] = field(default_factory=lambda: [[0.9, 0.1], [0.1, 0.9]])
    hmm_init_start_probs: List[float] = field(default_factory=lambda: [0.5, 0.5])
    hmm_eps: float = 1e-8
    # Sequence-context QC of a stage's calls (`SCQ`): plot/QC only, not hashed.
    stage_context_qc: bool = True
    stage_context_qc_flank: int = 3
    stage_context_qc_kmers: List[int] = field(default_factory=lambda: [1, 3])
    # Sequence-context-aware emissions (`HCE`): none | table | learned.
    hmm_context_model: str = "none"
    hmm_context_k: int = 3
    hmm_context_states: str = "modified"
    hmm_context_table: Optional[str] = None
    hmm_context_table_group: str = "enzyme"
    hmm_context_cpg: str = "separate"
    hmm_context_shrinkage: float = 50.0
    hmm_context_weight_bounds: List[float] = field(default_factory=lambda: [0.1, 10.0])
    # Further emission variants in the same HMM run (`HCE-06`): name -> settings.
    hmm_variants: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    hmm_cpg_settings: Dict[str, Any] = field(default_factory=lambda: dict(DEFAULT_HMM_CPG_SETTINGS))
    # References sharing one HMM fit per sample (`HXR`): name -> references.
    hmm_reference_groups: Dict[str, List[str]] = field(default_factory=dict)
    # Position axis (`HPS-11`): "sites" (site columns) | "bp" (full per-bp grid).
    hmm_axis: str = "bp"
    # Emission scopes (`HPS-01`): what the emission model is shared across.
    hmm_emission_scope: str = "fit_group"
    hmm_transition_scope: str = "fit_group"
    hmm_clustermap_posterior_panel: bool = False
    hmm_clustermap_max_reads_per_plot: Optional[int] = 2500
    hmm_posterior_cmap: str = "RdBu_r"
    hmm_fit_reads_per_sample: int = 200
    hmm_min_fit_reads: int = 20
    hmm_emission_groupby: List[str] = field(default_factory=list)
    hmm_efficiency_groupby: List[str] = field(default_factory=list)
    hmm_efficiency_covariates: List[str] = field(default_factory=list)
    hmm_efficiency_prior_sd: float = 1.0
    hmm_tied_rounds: int = 50
    hmm_tied_tol: float = 1e-5
    hmm_tied_transition_iters: int = 3
    hmm_dtype: str = "float64"
    hmm_annotation_threshold: float = 0.5
    hmm_batch_size: int = 1024
    hmm_use_viterbi: bool = False
    # Defaults to "cpu", not "auto" -- unlike GPU-friendly stages, HMM fitting
    # runs a small-state (K=2-3) sequential position loop where GPU dispatch
    # overhead dominates: measured ~1.5x *slower* per iteration on MPS than
    # CPU on real data, on top of GPU fits being forced fully sequential
    # across tasks (concurrent processes sharing one GPU context crashes --
    # see execute_partitioned_hmm's force_sequential). Set explicitly (e.g.
    # "mps"/"cuda"/"auto") to opt back into GPU for HMM specifically.
    hmm_device: Optional[str] = "cpu"
    hmm_methbases: Optional[List[str]] = (
        None  # if None, HMM.annotate_adata will fall back to mod_target_bases
    )
    # HMM fitting/application strategy
    hmm_fit_strategy: str = "per_group"  # "per_group" | "shared_transitions"
    hmm_shared_scope: List[str] = field(default_factory=lambda: ["reference", "methbase"])
    hmm_groupby: List[str] = field(default_factory=lambda: ["sample", "reference", "methbase"])
    # Shared-transitions adaptation behavior
    hmm_adapt_emissions: bool = True
    hmm_adapt_startprobs: bool = True
    hmm_emission_adapt_iters: int = 5
    hmm_emission_adapt_tol: float = 1e-4
    hmm_max_fit_reads: int = 1000
    hmm_fit_selection_seed: int = 0
    footprints: Optional[bool] = True
    accessible_patches: Optional[bool] = True
    cpg: Optional[bool] = False
    hmm_feature_sets: Dict[str, Any] = field(default_factory=dict)
    hmm_feature_colormaps: Dict[str, Any] = field(default_factory=dict)
    hmm_merge_layer_features: Optional[List[Tuple]] = field(
        default_factory=lambda: [
            ("all_accessible_features", 60),
            ("all_footprint_features", 10),
        ]
    )
    clustermap_cmap_hmm: Optional[str] = "coolwarm"
    hmm_clustermap_feature_layers: List[str] = field(
        default_factory=lambda: [
            "all_accessible_features",
            "all_accessible_features_merged",
            "all_footprint_features_merged",
        ]
    )
    hmm_clustermap_length_layers: List[str] = field(
        default_factory=lambda: [
            "all_footprint_features",
            "all_footprint_features_merged",
        ]
    )
    hmm_clustermap_sortby: Optional[str] = "hmm"
    # Crop the plotted x-axis to the union of read spans for each reference.
    # Default on: on the `241213` pilot ~40% of the full reference had no
    # read at all, so the uncropped panel spends most of its width on
    # positions no molecule covers. Per reference rather than per barcode --
    # barcode spans there differ from the union by <2% of positions, which
    # does not justify losing a common x-axis across panels.
    hmm_clustermap_restrict_to_read_span: bool = True
    hmm_peak_feature_configs: Dict[str, Any] = field(default_factory=dict)

    # Pipeline control flow - load adata
    force_redo_load_adata: bool = False
    raw_parquet_shard_size: int = 100000
    raw_bucket_max_reads: int = 4000
    raw_shard_flush_max_reads: int = 20000
    analysis_mode: str = "auto"
    load_cache_mode: str = "auto"
    max_full_matrix_gb: float = 8.0
    target_task_memory_mb: int = 512
    # Aggregate memory budget for the whole workflow (raw/preprocess/spatial/hmm,
    # including all parallel workers combined), not per-task. The more
    # restrictive of the two applies when both are set -- see
    # memory_guard.resolve_memory_budget_bytes. Enforced via a Linux cgroup v2
    # cap (whole process tree) or, on macOS, a per-worker RSS watchdog plus
    # capping how many workers run concurrently; see smftools.memory_guard.
    max_memory_percent: Optional[float] = 60.0
    max_memory_gb: Optional[float] = None
    memory_reserve_gb: float = 1.0
    genome_tile_size: int = 10000
    genome_tile_halo: int = 1000
    parquet_start_bin_size: int = 1000000
    preprocess_execution_mode: str = "auto"
    spatial_execution_mode: str = "auto"
    hmm_execution_mode: str = "auto"
    latent_execution_mode: str = "auto"
    full_run_latent: bool = True
    write_csv_exports: bool = False
    latent_n_pcs: int = 10
    latent_nmf_components: int = 2
    latent_nmf_max_iter: int = 500
    latent_knn_neighbors: int = 15
    latent_leiden_resolution: float = 0.1
    latent_knn_metric: str = "euclidean"
    # Per-strategy overrides, keyed by strategy name (`pca`, `umap`, `nmf`,
    # `cp`). Empty means every strategy uses the shared knobs above, so
    # existing configs are unaffected. The right resolution for a 10-component
    # PCA and a 2-component UMAP are not the same number (`EGL-28a`).
    latent_knn_neighbors_by_strategy: Dict[str, int] = field(default_factory=dict)
    # Chosen 2026-08-21 to land each strategy near 4-10 clusters, measured by
    # sweeping 13 resolutions across all 24 embeddings of the DAF and EMseq
    # pilots. A single shared resolution cannot do this: at 0.1, PCA collapsed
    # to 1-2 clusters while UMAP gave 10-18 and CP gave up to 150. `cp` is
    # included for completeness but cannot reach the band at any resolution --
    # its `non_mod_site` variants stay above 50 clusters throughout.
    latent_leiden_resolution_by_strategy: Dict[str, float] = field(
        default_factory=lambda: dict(_DEFAULT_LEIDEN_RESOLUTION_BY_STRATEGY)
    )
    latent_knn_metric_by_strategy: Dict[str, str] = field(default_factory=dict)
    latent_cluster_embeddings: bool = True
    # Which strategies get latent-ordered clustermaps (`EGL-28c`). Clustering
    # itself still runs for every embedding; this bounds only the figures,
    # which multiply as strategies x suffixes x references x regions. Defaults
    # to the pair the reference analysis used. Empty means every strategy.
    latent_clustermap_strategies: List[str] = field(default_factory=lambda: ["pca", "umap"])
    latent_plot_clustermaps: bool = True
    latent_plot_composition: bool = True
    # Obs columns to break Leiden composition down by. Empty falls back to
    # `sample_name_col_for_plotting`. There is no biorep column in the store
    # today, so naming one here (once it exists in obs) is how the per-biorep
    # breakdown appears -- no code change needed.
    latent_composition_group_columns: List[str] = field(default_factory=list)
    latent_composition_min_group_size: int = 10
    latent_random_state: int = 0
    latent_max_fit_reads: int = 5000
    latent_transform_chunk_reads: int = 2000
    latent_min_reads: int = 3
    latent_run_pca_umap: bool = True
    latent_run_nmf: bool = True
    latent_run_cp: bool = True
    latent_cp_rank: int = 2
    latent_cp_iterations: int = 100
    latent_cp_memory_policy: str = "skip"
    latent_plot_max_reads: int = 10000
    spatial_regions_bed: Optional[str] = None
    spatial_generate_clustermaps: bool = True
    spatial_generate_position_matrices: bool = True
    spatial_matrix_min_reads: int = 2
    spatial_save_read_autocorrelation: bool = True
    spatial_compute_read_lomb_scargle: bool = True
    spatial_plot_read_lomb_scargle: bool = True
    spatial_plot_read_metric_clustermaps: bool = True
    spatial_lomb_scargle_period_range_bp: List[float] = field(default_factory=lambda: [80.0, 400.0])
    spatial_lomb_scargle_peak_range_bp: List[float] = field(default_factory=lambda: [150.0, 250.0])
    spatial_lomb_scargle_poly_degree: int = 2
    spatial_lomb_scargle_min_sites: int = 40

    # Pipeline control flow - preprocessing and QC
    force_redo_preprocessing: bool = False
    force_reload_sample_sheet: bool = True
    bypass_add_read_length_and_mapping_qc: bool = False
    force_redo_add_read_length_and_mapping_qc: bool = False
    bypass_clean_nan: bool = False
    force_redo_clean_nan: bool = False
    bypass_append_base_context: bool = False
    force_redo_append_base_context: bool = False
    invert_adata: bool = False
    bypass_append_binary_layer_by_base_context: bool = False
    force_redo_append_binary_layer_by_base_context: bool = False
    bypass_append_mismatch_frequency_sites: bool = False
    force_redo_append_mismatch_frequency_sites: bool = False
    bypass_calculate_read_modification_stats: bool = False
    force_redo_calculate_read_modification_stats: bool = False
    bypass_filter_reads_on_modification_thresholds: bool = False
    force_redo_filter_reads_on_modification_thresholds: bool = False
    # Skip PELT deamination segmentation. Distinct from the modality gate: a
    # `direct` run has no deamination chemistry and already pays nothing, while
    # this is for *having* the chemistry and declining the compute. The scalar
    # `deaminase_PCR_chimera` column is still produced, so bypassing removes the
    # expensive half rather than chimera detection entirely (`EGL-25`).
    #
    # Defaults to *on*: segmentation costs ~2h of saturated 12-way CPU on a
    # 1.3M-read run, and on the one dataset where both paths were compared it
    # changed 0 chimera calls and ~0.03% of variant calls (330,814 -> 330,705).
    # That is a poor trade to make silently on every run.
    #
    # Turning it off is not free of consequences and they are worth stating:
    # `deaminase_segment_chimera` disappears, so the composite
    # `is_chimeric_any` rests on two methods instead of three; the deamination
    # segment plots are not produced; and variant acceptance falls back from
    # `EGL-20a`'s chemistry-local logic to the per-read path. Set this to
    # `False` on a run that needs located strand switches rather than a
    # per-read chimera flag.
    bypass_deamination_segmentation: bool = True
    bypass_flag_duplicate_reads: bool = False
    force_redo_flag_duplicate_reads: bool = False
    bypass_complexity_analysis: bool = False
    force_redo_complexity_analysis: bool = False

    # Pipeline control flow - Spatial Analyses
    force_redo_spatial_analyses: bool = False
    bypass_basic_clustermaps: bool = False
    force_redo_basic_clustermaps: bool = False
    bypass_basic_umap: bool = False
    force_redo_basic_umap: bool = False
    bypass_spatial_autocorr_calculations: bool = False
    force_redo_spatial_autocorr_calculations: bool = False
    bypass_spatial_autocorr_plotting: bool = False
    force_redo_spatial_autocorr_plotting: bool = False
    bypass_matrix_corr_calculations: bool = False
    force_redo_matrix_corr_calculations: bool = False
    bypass_matrix_corr_plotting: bool = False
    force_redo_matrix_corr_plotting: bool = False

    # Pipeline control flow - HMM Analyses
    bypass_hmm_fit: bool = False
    force_redo_hmm_fit: bool = False
    bypass_hmm_apply: bool = False
    force_redo_hmm_apply: bool = False
    force_redo_hmm_plots: bool = False

    # Pipeline control flow - Latent Analyses
    force_redo_latent_analyses: bool = False

    # AnnData stage override (for CLI commands like plot-current)
    from_adata_stage: Optional[str] = None

    # Plot-current CLI params
    plot_current_read_ids: List[str] = field(default_factory=list)
    plot_current_reference_start: Optional[int] = None
    plot_current_reference_end: Optional[int] = None
    plot_current_var_start: Optional[int] = None
    plot_current_var_end: Optional[int] = None

    # Concatenation
    concatenate_input_dir: Optional[str] = None
    concatenate_csv_path: Optional[str] = None
    concatenate_csv_column: str = "h5ad_path"
    concatenate_file_suffixes: List[str] = field(default_factory=lambda: [".h5ad", ".h5ad.gz"])
    concatenate_delete_inputs: bool = False
    concatenate_restore_backups: bool = True
    concatenate_recompute_pp_vars: bool = True

    # metadata
    config_source: Optional[str] = None

    # -------------------------
    # Construction helpers
    # -------------------------
    @classmethod
    def from_var_dict(
        cls,
        var_dict: Optional[Dict[str, Any]],
        date_str: Optional[str] = None,
        config_source: Optional[str] = None,
        defaults_dir: Optional[Union[str, Path]] = None,
        defaults_map: Optional[Dict[str, Dict[str, Any]]] = None,
        merge_with_defaults: bool = True,
        override_with_csv: bool = True,
        allow_csv_extends: bool = True,
        allow_null_override: bool = False,
    ) -> Tuple["ExperimentConfig", Dict[str, Any]]:
        """
        Create ExperimentConfig from a raw var_dict (as produced by LoadExperimentConfig).
        Returns (instance, report) where report contains modality/defaults/merged info.

        merge_with_defaults: load defaults from defaults_dir or defaults_map.
        override_with_csv: CSV values override defaults; if False defaults take precedence.
        allow_csv_extends: allow the CSV to include 'extends' to pull in extra defaults files.
        allow_null_override: if False, CSV keys with value None will NOT override defaults (keeps defaults).
        """
        var_dict = var_dict or {}

        # 1) normalize incoming values
        normalized: Dict[str, Any] = {}
        for k, v in var_dict.items():
            if v is None:
                normalized[k] = None
                continue
            if isinstance(v, str):
                s = v.strip()
                if k in LITERAL_NONE_KEYS and s.lower() == "none":
                    normalized[k] = "none"
                elif s == "" or s.lower() == "none":
                    normalized[k] = None
                else:
                    normalized[k] = _try_json_or_literal(s)
            else:
                normalized[k] = v

        modality = normalized.get("smf_modality")
        if isinstance(modality, (list, tuple)) and len(modality) > 0:
            modality = modality[0]

        defaults_loaded = {}
        defaults_source_chain: List[str] = []
        if merge_with_defaults:
            if defaults_map and modality in defaults_map:
                defaults_loaded = dict(defaults_map[modality] or {})
                defaults_source_chain = [f"defaults_map['{modality}']"]
            elif defaults_dir is not None:
                defaults_loaded, defaults_source_chain = load_defaults_with_inheritance(
                    defaults_dir, modality
                )

        # If CSV asks to extend defaults, load those and merge
        merged = dict(defaults_loaded or {})

        if allow_csv_extends:
            extends = normalized.get("extends") or normalized.get("inherits")
            if extends:
                if isinstance(extends, str):
                    ext_list = [extends]
                elif isinstance(extends, (list, tuple)):
                    ext_list = list(extends)
                else:
                    ext_list = []
                for ext in ext_list:
                    ext_defaults, ext_sources = (
                        load_defaults_with_inheritance(defaults_dir, ext)
                        if defaults_dir
                        else ({}, [])
                    )
                    merged = deep_merge(merged, ext_defaults)
                    for s in ext_sources:
                        if s not in defaults_source_chain:
                            defaults_source_chain.append(s)

        # Now overlay CSV values
        # Prepare csv_effective depending on allow_null_override
        csv_effective = {}
        for k, v in normalized.items():
            if k in ("extends", "inherits"):
                continue
            if v is None and not allow_null_override:
                # skip: keep default
                continue
            csv_effective[k] = v

        if override_with_csv:
            merged = deep_merge(merged, csv_effective)
        else:
            # defaults take precedence: only set keys missing in merged
            for k, v in csv_effective.items():
                if k not in merged:
                    merged[k] = v

        # Resolve every user-supplied path once, here, before any consumer reads
        # one. `${root}` expands through the machine-local binding and a bare
        # relative path anchors to the config file's own directory rather than
        # the working directory, so the same config means the same thing wherever
        # it is run from (`PSR-04`, `PSR-05`). Derived paths are not touched:
        # they are built from `output_directory`, which is resolved here.
        config_dir = _config_directory(config_source)
        for field_name in USER_SUPPLIED_PATH_FIELDS:
            raw_value = merged.get(field_name)
            if raw_value is None:
                continue
            text = str(raw_value).strip()
            if not text or text.lower() in {"none", "null"}:
                continue
            merged[field_name] = resolve_config_path(text, config_dir=config_dir, field=field_name)

        # experiment_name is retained as a compatibility alias for output
        # filenames, but experiment_id is the canonical human-readable label.
        # Existing configs that provide only experiment_name are promoted
        # without changing their output names. The output-directory fallback is
        # intentionally noisy so new configs do not silently acquire an id from
        # whichever path happened to be supplied at execution time.
        experiment_id = resolve_experiment_id(
            {
                "experiment_id": merged.get("experiment_id"),
                "experiment_name": merged.get("experiment_name"),
            }
        )
        raw_output_directory = merged.get("output_directory")
        has_output_directory = raw_output_directory is not None and str(
            raw_output_directory
        ).strip().lower() not in ("", "none", "null")
        if experiment_id is None and has_output_directory:
            experiment_id = Path(str(raw_output_directory)).name
            if not experiment_id:
                raise ValueError(
                    "experiment_id cannot be derived from output_directory "
                    f"{raw_output_directory!r}; set experiment_id explicitly."
                )
            warnings.warn(
                "experiment_id and experiment_name are unset; deriving experiment identity "
                f"{experiment_id!r} from output_directory. Set experiment_id explicitly.",
                UserWarning,
                stacklevel=2,
            )
        merged["experiment_id"] = experiment_id
        merged["experiment_name"] = experiment_id

        # Normalize public alignment vocabulary before filesystem writes or
        # external-tool checks can occur.
        alignment_mode = _normalize_alignment_mode(merged.get("alignment_mode", "align"))
        merged["alignment_mode"] = alignment_mode
        if alignment_mode == "align":
            merged["aligner"] = _normalize_aligner(merged.get("aligner", "minimap2"))
        else:
            merged["aligner"] = str(merged.get("aligner") or "unknown").strip().lower()

        # Input file types and path handling. Full content hashing is deferred
        # to task execution so config loading remains read-only.
        raw_input_data_path = merged.get("input_data_path")
        raw_input_manifest_path = merged.get("input_manifest_path")
        has_input_path = raw_input_data_path is not None and str(
            raw_input_data_path
        ).strip().lower() not in ("", "none", "null")
        has_manifest_path = raw_input_manifest_path is not None and str(
            raw_input_manifest_path
        ).strip().lower() not in ("", "none", "null")
        if has_input_path and has_manifest_path:
            raise ValueError(
                "Configure exactly one of input_data_path or input_manifest_path, not both."
            )

        # `invert_adata` physically flipped X and every layer; it is honoured
        # only by the legacy CLI and does nothing in a partitioned run. Left
        # silent, a config asking for inverted data quietly gets uninverted
        # data -- which is exactly what happened to eight EMseq runs here while
        # the DAFseq runs, already migrated, inverted correctly. Reject the
        # value that carries intent; `False` is the default and stays silent.
        if _parse_bool(merged.get("invert_adata", False)):
            raise ValueError(
                "invert_adata is superseded and is not honoured by the partitioned "
                "pipeline. Use reindexing_invert instead: it projects the display "
                "coordinate system without altering stored data, so one store serves "
                "every orientation. Replace `invert_adata: True` with "
                "`reindexing_invert: True` (or a {reference: bool} mapping for "
                "per-reference control). See the coordinate systems section of the "
                "experiment configuration tutorial."
            )

        run_output_directory = merged.get("output_directory")
        input_manifest_path = None
        input_availability_state = resolve_input_availability(None)
        if has_manifest_path:
            # A manifest commonly lives in the analyses tree while its sources sit
            # on the archive volume, so classify the sources and keep parsing when
            # only they are offline (`PSR-01`).
            manifest_availability = resolve_input_availability(
                raw_input_manifest_path, output_directory=run_output_directory
            )
            inspected = inspect_input_manifest(
                raw_input_manifest_path,
                alignment_mode=alignment_mode,
                require_sources=manifest_availability.is_present,
            )
            if manifest_availability.is_present:
                offline_sources = [
                    resolve_input_availability(source, output_directory=run_output_directory)
                    for source in inspected.source_paths
                ]
                input_availability_state = next(
                    (state for state in offline_sources if not state.is_present),
                    input_availability_state,
                )
            else:
                input_availability_state = manifest_availability
            if not input_availability_state.is_present:
                if input_availability_state.state != INPUT_OFFLINE:
                    raise ValueError(input_availability_state.detail)
                logger.warning(
                    "input is offline: %s. Stages that read raw input will refuse "
                    "until volume %s is attached; every other stage runs normally.",
                    input_availability_state.path,
                    input_availability_state.volume or input_availability_state.volume_id,
                )
            input_manifest_path = inspected.path
            input_files = list(inspected.source_paths)
            input_type = inspected.input_type
            input_data_path = input_files[0] if len(input_files) == 1 else None
            modality = str(merged.get("smf_modality") or "").strip().lower()
            if modality == "direct" and input_type == "fastq":
                raise ValueError(
                    "Direct-modification analysis requires raw signal or modification-tagged "
                    "BAM input; FASTQ is sequence-only and cannot preserve MM/ML probabilities."
                )
        elif has_input_path:
            input_data_path = Path(raw_input_data_path)
            input_type = None
            input_files = None

            # Classify before discovering. `discover_input_files` raises on an
            # absent path, which used to make every stage command fail the moment
            # an archive volume was detached -- including the stages that read no
            # raw input at all (`PSR-01`). An offline volume is an expected state
            # and parsing continues; a path missing while its volume is attached
            # is still an error here, so a mistyped path is caught exactly as
            # early as it always was.
            input_availability_state = resolve_input_availability(
                input_data_path, output_directory=run_output_directory
            )
            if not input_availability_state.is_present:
                if input_availability_state.state == INPUT_OFFLINE:
                    logger.warning(
                        "input is offline: %s. Stages that read raw input will refuse "
                        "until volume %s is attached; every other stage runs normally.",
                        input_data_path,
                        input_availability_state.volume or input_availability_state.volume_id,
                    )
                    # `input_type`/`input_files` feed each stage's config hash, so
                    # leaving them unset would make a finished raw generation look
                    # incompatible and send every downstream stage back to
                    # ingestion for data it cannot reach.
                    restored = restore_offline_input_identity(
                        merged.get("output_directory"),
                        bam_suffix=merged.get("bam_suffix", BAM_SUFFIX),
                    )
                    if restored is not None:
                        input_type, input_files = restored
                        logger.info(
                            "Recovered offline input identity from the run's resolved input "
                            "manifest: %d %s source(s)",
                            len(input_files),
                            input_type,
                        )
                    else:
                        logger.warning(
                            "No resolved input manifest under %s, so the offline input's "
                            "identity is unknown. Stages will treat raw as incomplete.",
                            merged.get("output_directory"),
                        )
                else:
                    raise ValueError(input_availability_state.detail)
            else:
                if input_availability_state.path is not None:
                    # `PSR-12`'s exact classification may resolve `is_present` from a
                    # relocated path (the volume reattached under a different mount) --
                    # substitute it, or discovery below would still hit the original,
                    # now-nonexistent path and raise.
                    input_data_path = input_availability_state.path
                input_is_directory = input_data_path.is_dir()
                found = discover_input_files(
                    input_data_path,
                    bam_suffix=merged.get("bam_suffix", BAM_SUFFIX),
                    recursive=bool(merged.get("recursive_input_search", True)),
                )
                # Kept unmodified for reporting; `found` may be narrowed below.
                discovered = dict(found)
                recognized_counts = _recognized_discovery_counts(found)
                if len(recognized_counts) > 1:
                    # A run directory legitimately holds several representations
                    # of one set of reads -- POD5 beside a fastq_pass tree beside
                    # BAMs from whichever model ran. Refusing it outright forced
                    # users to point at one subdirectory by hand and record the
                    # reason in a config comment. Express a *model* instead and
                    # let selection pick the representation that satisfies it
                    # (`BCS-01`).
                    selection = select_read_source(
                        found,
                        model_selector=str(merged.get("model", "hac")),
                        modality=str(merged.get("smf_modality") or ""),
                    )
                    if selection.resolved:
                        input_type = selection.kind
                        input_files = list(selection.paths)
                        recognized_counts = {input_type: len(input_files)}
                        found = {**found, f"{input_type}_paths": input_files}
                        logger.info(
                            "Mixed-source directory resolved to %d %s file(s) for model %r",
                            len(input_files),
                            input_type,
                            merged.get("model", "hac"),
                        )
                    elif selection.must_basecall:
                        signal = "pod5" if found.get("pod5_paths") else "fast5"
                        input_type = signal
                        input_files = found[f"{signal}_paths"]
                        recognized_counts = {signal: len(input_files)}
                        # Warned, not merely noted: reads were discovered and
                        # every one was rejected. Falling through to basecalling
                        # is correct, but a user who pointed at this directory
                        # expecting its reads to be used should be told why they
                        # were not, rather than discovering it from a GPU bill.
                        logger.warning(
                            "No discovered read source satisfies model %r, so %d %s "
                            "signal file(s) will be basecalled. Rejected: %s",
                            merged.get("model", "hac"),
                            len(input_files),
                            signal,
                            "; ".join(candidate.describe() for candidate in selection.candidates)
                            or "none",
                        )
                    else:
                        raise ValueError(
                            describe_rejection(
                                selection, model_selector=str(merged.get("model", "hac"))
                            )
                        )
                if not recognized_counts:
                    raise ValueError(
                        f"input_data_path contains no supported input files: {input_data_path}"
                    )

                input_type = next(iter(recognized_counts))
                input_files = found[f"{input_type}_paths"]
                if input_type == "sam":
                    raise ValueError(
                        f"{input_type.upper()} input is not supported yet. Convert it to BAM and use "
                        "alignment_mode='existing' for an already-produced alignment, or "
                        "alignment_mode='align' to realign its reads."
                    )
                if input_type == "cram" and alignment_mode != "existing":
                    raise ValueError("CRAM input requires alignment_mode='existing'.")
                if input_is_directory and input_type in {"bam", "cram"}:
                    raise ValueError(
                        "Alignment directory input is ambiguous. Supply one BAM/CRAM file or an "
                        "explicit input manifest for validated source partitions."
                    )
                if alignment_mode == "existing":
                    if input_type not in {"bam", "cram"}:
                        raise ValueError(
                            "alignment_mode='existing' requires aligned BAM or CRAM input."
                        )
                modality = str(merged.get("smf_modality") or "").strip().lower()
                if modality == "direct" and input_type == "fastq":
                    raise ValueError(
                        "Direct-modification analysis requires raw signal or modification-tagged "
                        "BAM input; FASTQ is sequence-only and cannot preserve MM/ML probabilities."
                    )

                if input_is_directory:
                    # Reports what was *discovered*. Selection may narrow this --
                    # excluding a fastq_fail tree, say -- and printing the
                    # narrowed counts here would misreport the directory.
                    print(
                        f"Found {discovered['all_files_searched']} files; "
                        f"fastq={len(discovered['fastq_paths'])}, "
                        f"bam={len(discovered['bam_paths'])}, "
                        f"pod5={len(discovered['pod5_paths'])}, "
                        f"fast5={len(discovered['fast5_paths'])}, "
                        f"h5ad={len(discovered['h5ad_paths'])}"
                    )
                    if input_files is not None and len(input_files) != len(
                        discovered.get(f"{input_type}_paths", ())
                    ):
                        print(
                            f"Selected {len(input_files)} of "
                            f"{len(discovered[f'{input_type}_paths'])} {input_type} file(s) "
                            f"for model {merged.get('model', 'hac')!r}"
                        )
        else:
            input_data_path = None
            input_type = None
            input_files = None

        input_source_role = _source_role_for_input(input_type, alignment_mode)

        # output_directory and derived paths
        raw_output_dir = merged.get("output_directory")
        if raw_output_dir is not None and str(raw_output_dir).strip().lower() not in (
            "",
            "none",
            "null",
        ):
            output_dir = Path(raw_output_dir)
        else:
            output_dir = None

        if output_dir is not None:
            summary_file_basename = merged["experiment_name"] + "_output_summary.csv"
            summary_file = output_dir / summary_file_basename
        else:
            summary_file = None

        # Resolve informatics output root from constants (non-user-tunable).
        informatics_outputs_dir = INFORMATICS_OUTPUTS_DIR
        informatics_outputs_path = output_dir / informatics_outputs_dir if output_dir else None

        # Resolve load BAM directories from constants (non-user-tunable).
        bam_outputs_dir = BAM_OUTPUTS_DIR
        bam_outputs_path = (
            informatics_outputs_path / bam_outputs_dir if informatics_outputs_path else None
        )

        # Resolve FASTA output directories from constants (non-user-tunable).
        fasta_outputs_dir = FASTA_OUTPUTS_DIR
        fasta_outputs_path = (
            informatics_outputs_path / fasta_outputs_dir if informatics_outputs_path else None
        )

        # Resolve BED output directories from constants (non-user-tunable).
        bed_outputs_dir = BED_OUTPUTS_DIR
        bed_outputs_path = (
            informatics_outputs_path / bed_outputs_dir if informatics_outputs_path else None
        )

        # Resolve modkit directories from constants (non-user-tunable).
        modkit_outputs_dir = MODKIT_OUTPUTS_DIR
        modkit_outputs_path = (
            informatics_outputs_path / modkit_outputs_dir if informatics_outputs_path else None
        )

        # Demultiplexing output path
        split_dir = SPLIT_DIR
        split_path = bam_outputs_path / split_dir if bam_outputs_path else None

        # final normalization
        merged["alignment_regions_bed"] = resolve_alignment_regions_bed(
            merged.get("alignment_regions_bed"),
            merged.get("fasta_regions_of_interest"),
        )
        if "strands" in merged:
            merged["strands"] = _parse_list(merged["strands"])
        if "conversions" in merged:
            merged["conversions"] = _parse_list(merged["conversions"])
        if "mod_target_bases" in merged:
            merged["mod_target_bases"] = _parse_list(merged["mod_target_bases"])
        if "conversion_types" in merged:
            merged["conversion_types"] = _parse_list(merged["conversion_types"])
        from smftools.preprocessing.variant_reference import (
            normalize_legacy_variant_pair,
        )

        if "references_to_align_for_variant_annotation" in merged:
            variant_pair = normalize_legacy_variant_pair(
                _parse_list(merged["references_to_align_for_variant_annotation"])
            )
            merged["references_to_align_for_variant_annotation"] = (
                list(variant_pair) if variant_pair is not None else [None, None]
            )
        variant_pair_configured = bool(
            normalize_legacy_variant_pair(
                merged.get("references_to_align_for_variant_annotation", [None, None])
            )
        )
        deaminase_chimera_filter_stage = (
            str(merged.get("deaminase_chimera_filter_stage", "read_qc")).strip().lower()
        )
        if deaminase_chimera_filter_stage not in {"read_qc", "post_dedup"}:
            raise ValueError("deaminase_chimera_filter_stage must be one of: read_qc, post_dedup")
        requested_variant_mode = str(merged.get("variant_analysis_mode", "auto")).strip().lower()
        if requested_variant_mode not in {"auto", "off", "report", "filter"}:
            raise ValueError("variant_analysis_mode must be one of: auto, off, report, filter")
        if requested_variant_mode in {"report", "filter"} and not variant_pair_configured:
            raise ValueError(
                f"variant_analysis_mode={requested_variant_mode!r} requires "
                "references_to_align_for_variant_annotation"
            )
        merged["variant_analysis_mode"] = (
            "report"
            if requested_variant_mode == "auto" and variant_pair_configured
            else requested_variant_mode
            if requested_variant_mode in {"report", "filter"}
            else "off"
        )

        variant_integer_thresholds = (
            "variant_qc_min_callable_sites",
            "variant_qc_min_calls_per_state",
        )
        for key in variant_integer_thresholds:
            value = _parse_numeric(merged.get(key), None)
            if value is not None:
                numeric_value = float(value)
                if not numeric_value.is_integer():
                    raise ValueError(f"{key} must be an integer")
                value = int(numeric_value)
                if value < 1:
                    raise ValueError(f"{key} must be at least 1")
            merged[key] = value
        callable_fraction = _parse_numeric(merged.get("variant_qc_min_callable_fraction"), None)
        if callable_fraction is not None:
            callable_fraction = float(callable_fraction)
            if not 0 < callable_fraction <= 1:
                raise ValueError("variant_qc_min_callable_fraction must be in (0, 1]")
        merged["variant_qc_min_callable_fraction"] = callable_fraction
        disallowed_event_classes = sorted(
            {
                str(value).strip().lower()
                for value in _parse_list(merged.get("variant_qc_disallowed_event_classes", []))
                if str(value).strip()
            }
        )
        supported_event_classes = {"breakpoint", "ambiguous_reference_assignment"}
        unsupported_event_classes = sorted(
            set(disallowed_event_classes).difference(supported_event_classes)
        )
        if unsupported_event_classes:
            raise ValueError(
                "variant_qc_disallowed_event_classes contains unsupported classes: "
                f"{unsupported_event_classes}"
            )
        merged["variant_qc_disallowed_event_classes"] = disallowed_event_classes
        if requested_variant_mode == "filter":
            required_policy = (
                *variant_integer_thresholds,
                "variant_qc_min_callable_fraction",
            )
            missing_policy = [key for key in required_policy if merged[key] is None]
            if missing_policy or not disallowed_event_classes:
                raise ValueError(
                    "variant_analysis_mode='filter' requires explicit "
                    "variant_qc_min_callable_sites, variant_qc_min_callable_fraction, "
                    "variant_qc_min_calls_per_state, and non-empty "
                    "variant_qc_disallowed_event_classes"
                )

        merged["filter_threshold"] = float(_parse_numeric(merged.get("filter_threshold", 0.8), 0.8))
        merged["m6A_threshold"] = float(_parse_numeric(merged.get("m6A_threshold", 0.7), 0.7))
        merged["m5C_threshold"] = float(_parse_numeric(merged.get("m5C_threshold", 0.7), 0.7))
        merged["hm5C_threshold"] = float(_parse_numeric(merged.get("hm5C_threshold", 0.7), 0.7))
        merged["thresholds"] = [
            merged["filter_threshold"],
            merged["m6A_threshold"],
            merged["m5C_threshold"],
            merged["hm5C_threshold"],
        ]

        for bkey in (
            "barcode_both_ends",
            "trim",
            "use_umi",
            "input_already_demuxed",
            "make_bigwigs",
            "skip_unclassified",
            "skip_bam_split",
            "skip_bam_qc",
            "delete_batch_hdfs",
        ):
            if bkey in merged:
                merged[bkey] = _parse_bool(merged[bkey])

        if "batch_size" in merged:
            merged["batch_size"] = int(_parse_numeric(merged.get("batch_size", 4), 4))
        if "umi_length" in merged:
            umi_length_val = _parse_numeric(merged.get("umi_length", None), None)
            merged["umi_length"] = None if umi_length_val is None else int(umi_length_val)
        if "umi_min_entropy" in merged:
            merged["umi_min_entropy"] = float(
                _parse_numeric(merged.get("umi_min_entropy", 1.65), 1.65)
            )
        # Backward compat: rename old key to new key
        if (
            "umi_hamming_cluster_distance" in merged
            and "umi_cluster_max_edit_distance" not in merged
        ):
            merged["umi_cluster_max_edit_distance"] = merged.pop("umi_hamming_cluster_distance")
        if "umi_cluster_max_edit_distance" in merged:
            merged["umi_cluster_max_edit_distance"] = int(
                _parse_numeric(merged.get("umi_cluster_max_edit_distance", 2), 2)
            )
        if "umi_search_window" in merged:
            merged["umi_search_window"] = int(
                _parse_numeric(merged.get("umi_search_window", 200), 200)
            )
        if "umi_adapter_max_edits" in merged:
            merged_uae = _parse_numeric(merged.get("umi_adapter_max_edits", None), None)
            merged["umi_adapter_max_edits"] = None if merged_uae is None else int(merged_uae)
        if "umi_adapter_matcher" in merged:
            merged["umi_adapter_matcher"] = str(merged.get("umi_adapter_matcher", "exact")).lower()
        if "threads" in merged:
            merged["threads"] = _parse_resource_number(
                merged.get("threads"),
                name="threads",
                default=None,
                integral=True,
            )
        if "umi_adapters" in merged:
            merged["umi_adapters"] = _parse_list(merged.get("umi_adapters"))

        # smftools barcode extraction config parsing
        if "demux_backend" in merged:
            merged["demux_backend"] = str(merged.get("demux_backend", "dorado")).lower()
        if "barcode_adapters" in merged:
            merged["barcode_adapters"] = _parse_list(merged.get("barcode_adapters"))
        if "barcode_search_window" in merged:
            merged["barcode_search_window"] = int(
                _parse_numeric(merged.get("barcode_search_window", 200), 200)
            )
        if "barcode_max_edit_distance" in merged:
            merged_bmed = _parse_numeric(merged.get("barcode_max_edit_distance", None), None)
            merged["barcode_max_edit_distance"] = None if merged_bmed is None else int(merged_bmed)
        if "barcode_min_separation" in merged:
            merged_bms = _parse_numeric(merged.get("barcode_min_separation", None), None)
            merged["barcode_min_separation"] = None if merged_bms is None else int(merged_bms)
        if "barcode_adapter_matcher" in merged:
            merged["barcode_adapter_matcher"] = str(
                merged.get("barcode_adapter_matcher", "edlib")
            ).lower()
        if "barcode_composite_max_edits" in merged:
            merged_bcme = _parse_numeric(merged.get("barcode_composite_max_edits", None), None)
            merged["barcode_composite_max_edits"] = (
                None if merged_bcme is None else int(merged_bcme)
            )
        if "barcode_min_score" in merged:
            bms = _parse_numeric(merged.get("barcode_min_score", None), None)
            merged["barcode_min_score"] = None if bms is None else int(bms)

        # Barcode flanking config parsing
        if "barcode_ends" in merged:
            val = merged.get("barcode_ends")
            merged["barcode_ends"] = (
                None
                if val is None or str(val).strip().lower() in ("", "none", "null")
                else str(val).strip().lower()
            )
        if "barcode_amplicon_gap_tolerance" in merged:
            val = _parse_numeric(merged.get("barcode_amplicon_gap_tolerance", None), None)
            merged["barcode_amplicon_gap_tolerance"] = None if val is None else int(val)
        if "same_orientation" in merged:
            val = merged.get("same_orientation")
            if val is None or str(val).strip().lower() in ("", "none", "null"):
                merged["same_orientation"] = None
            else:
                merged["same_orientation"] = _parse_bool(val)

        # UMI flanking config parsing
        if "umi_ends" in merged:
            val = merged.get("umi_ends")
            merged["umi_ends"] = (
                None
                if val is None or str(val).strip().lower() in ("", "none", "null")
                else str(val).strip().lower()
            )
        if "umi_flank_mode" in merged:
            val = merged.get("umi_flank_mode")
            merged["umi_flank_mode"] = (
                None
                if val is None or str(val).strip().lower() in ("", "none", "null")
                else str(val).strip().lower()
            )
        if "umi_amplicon_max_edits" in merged:
            val = _parse_numeric(merged.get("umi_amplicon_max_edits", None), None)
            merged["umi_amplicon_max_edits"] = None if val is None else int(val)
        if "umi_kit" in merged:
            val = merged.get("umi_kit")
            merged["umi_kit"] = (
                None
                if val is None or str(val).strip().lower() in ("", "null", "none")
                else str(val).strip()
            )
        if "umi_yaml" in merged:
            val = merged.get("umi_yaml")
            merged["umi_yaml"] = (
                None
                if val is None or str(val).strip().lower() in ("", "null", "none")
                else str(val)
            )

        if "aligner_args" in merged and merged.get("aligner_args") is None:
            merged.pop("aligner_args", None)

        # Plot-current params
        if "plot_current_read_ids" in merged:
            merged["plot_current_read_ids"] = _parse_list(merged["plot_current_read_ids"])
        for _int_key in (
            "plot_current_reference_start",
            "plot_current_reference_end",
            "plot_current_var_start",
            "plot_current_var_end",
        ):
            if _int_key in merged:
                _val = _parse_numeric(merged.get(_int_key, None), None)
                merged[_int_key] = None if _val is None else int(_val)

        # Concatenation config parsing
        for _concat_str_key in ("concatenate_input_dir", "concatenate_csv_path"):
            if _concat_str_key in merged:
                val = merged.get(_concat_str_key)
                merged[_concat_str_key] = (
                    None
                    if val is None or str(val).strip().lower() in ("", "none", "null")
                    else str(val)
                )
        if "concatenate_csv_column" in merged:
            merged["concatenate_csv_column"] = str(
                merged.get("concatenate_csv_column", "h5ad_path")
            )
        if "concatenate_file_suffixes" in merged:
            merged["concatenate_file_suffixes"] = _parse_list(
                merged.get("concatenate_file_suffixes")
            )
        for _concat_bool_key in (
            "concatenate_delete_inputs",
            "concatenate_restore_backups",
            "concatenate_recompute_pp_vars",
        ):
            if _concat_bool_key in merged:
                merged[_concat_bool_key] = _parse_bool(merged[_concat_bool_key])

        # from_adata_stage normalization (strip whitespace, allow None)
        raw_stage = merged.get("from_adata_stage", None)
        if raw_stage is not None:
            raw_stage = str(raw_stage).strip()
            if raw_stage.lower() in ("", "none"):
                raw_stage = None
        merged["from_adata_stage"] = raw_stage

        # --- Resolve aligner_args into concrete list for the chosen aligner ---
        merged["aligner_args"] = resolve_aligner_args(merged)

        if "mod_list" in merged:
            merged["mod_list"] = _parse_list(merged.get("mod_list"))

        # Preprocessing args
        obs_to_plot_pp_qc = _parse_list(merged.get("obs_to_plot_pp_qc", None))

        # HMM feature set handling
        if "hmm_feature_sets" in merged:
            merged["hmm_feature_sets"] = normalize_hmm_feature_sets(merged["hmm_feature_sets"])
        else:
            # allow older names (footprint_ranges, accessible_ranges, cpg_ranges) — optional:
            maybe_fs = {}
            if "footprint_ranges" in merged or "hmm_footprint_ranges" in merged:
                maybe_fs["footprint"] = {
                    "features": merged.get("hmm_footprint_ranges", merged.get("footprint_ranges")),
                    "state": merged.get("hmm_footprint_state", "Non-Modified"),
                }
            if "accessible_ranges" in merged or "hmm_accessible_ranges" in merged:
                maybe_fs["accessible"] = {
                    "features": merged.get(
                        "hmm_accessible_ranges", merged.get("accessible_ranges")
                    ),
                    "state": merged.get("hmm_accessible_state", "Modified"),
                }
            if "cpg_ranges" in merged or "hmm_cpg_ranges" in merged:
                maybe_fs["cpg"] = {
                    "features": merged.get("hmm_cpg_ranges", merged.get("cpg_ranges")),
                    "state": merged.get("hmm_cpg_state", "Modified"),
                }
            if maybe_fs:
                merged.setdefault("hmm_feature_sets", {})
                for k, v in maybe_fs.items():
                    merged["hmm_feature_sets"].setdefault(k, v)

            # final normalization will be done below
            # (do not set local hmm_feature_sets here — do it once below)
            pass

        # Final normalization of hmm_feature_sets and canonical local variables
        merged["hmm_feature_sets"] = normalize_hmm_feature_sets(merged.get("hmm_feature_sets", {}))
        hmm_feature_sets = merged.get("hmm_feature_sets", {})
        hmm_feature_colormaps = merged.get("hmm_feature_colormaps", {})
        if not isinstance(hmm_feature_colormaps, dict):
            hmm_feature_colormaps = {}
        hmm_annotation_threshold = merged.get("hmm_annotation_threshold", 0.5)
        hmm_batch_size = int(merged.get("hmm_batch_size", 1024))
        hmm_use_viterbi = bool(merged.get("hmm_use_viterbi", False))
        hmm_device = merged.get("hmm_device", "cpu")
        hmm_methbases = _parse_list(merged.get("hmm_methbases", None))
        if not hmm_methbases:  # None or []
            hmm_methbases = _parse_list(merged.get("mod_target_bases", None))
        if not hmm_methbases:
            hmm_methbases = ["C"]
        hmm_methbases = list(hmm_methbases)
        hmm_merge_layer_features = _parse_list(merged.get("hmm_merge_layer_features", None))
        hmm_clustermap_feature_layers = _parse_list(
            merged.get(
                "hmm_clustermap_feature_layers",
                "all_accessible_features,all_accessible_features_merged,all_footprint_features_merged",
            )
        )
        hmm_clustermap_length_layers = _parse_list(
            merged.get(
                "hmm_clustermap_length_layers",
                "all_footprint_features,all_footprint_features_merged",
            )
        )

        hmm_fit_strategy = str(merged.get("hmm_fit_strategy", "per_group")).strip()
        hmm_shared_scope = _parse_list(merged.get("hmm_shared_scope", ["reference", "methbase"]))
        hmm_groupby = _parse_list(merged.get("hmm_groupby", ["sample", "reference", "methbase"]))

        hmm_adapt_emissions = _parse_bool(merged.get("hmm_adapt_emissions", True))
        hmm_adapt_startprobs = _parse_bool(merged.get("hmm_adapt_startprobs", True))
        hmm_emission_adapt_iters = int(_parse_numeric(merged.get("hmm_emission_adapt_iters", 5), 5))
        hmm_emission_adapt_tol = float(
            _parse_numeric(merged.get("hmm_emission_adapt_tol", 1e-4), 1e-4)
        )

        # HMM peak feature configs (for call_hmm_peaks)
        merged["hmm_peak_feature_configs"] = normalize_peak_feature_configs(
            merged.get("hmm_peak_feature_configs", {})
        )
        hmm_peak_feature_configs = merged.get("hmm_peak_feature_configs", {})

        # instantiate dataclass
        instance = cls(
            annotate_secondary_supplementary=merged.get("annotate_secondary_supplementary", True),
            smf_modality=merged.get("smf_modality"),
            input_data_path=input_data_path,
            input_availability=input_availability_state.state,
            input_unavailable_volume=(
                str(input_availability_state.volume)
                if input_availability_state.volume is not None
                else input_availability_state.volume_id
            ),
            input_unavailable_detail=input_availability_state.detail or None,
            input_manifest_path=input_manifest_path,
            input_manifest_digest=merged.get("input_manifest_digest"),
            recursive_input_search=bool(merged.get("recursive_input_search", True)),
            input_type=input_type,
            input_files=input_files,
            alignment_mode=alignment_mode,
            input_source_role=input_source_role,
            output_directory=output_dir,
            summary_file=summary_file,
            fasta=merged.get("fasta"),
            sequencer=merged.get("sequencer"),
            model_dir=merged.get("model_dir"),
            barcode_kit=merged.get("barcode_kit"),
            barcodes_to_include=(
                [str(value) for value in _parse_list(merged.get("barcodes_to_include"))] or None
            ),
            fastq_barcode_map=merged.get("fastq_barcode_map"),
            fastq_auto_pairing=merged.get("fastq_auto_pairing"),
            bam_suffix=merged.get("bam_suffix", BAM_SUFFIX),
            informatics_outputs_dir=informatics_outputs_dir,
            informatics_outputs_path=informatics_outputs_path,
            bam_outputs_dir=bam_outputs_dir,
            bam_outputs_path=bam_outputs_path,
            fasta_outputs_dir=fasta_outputs_dir,
            fasta_outputs_path=fasta_outputs_path,
            bed_outputs_dir=bed_outputs_dir,
            bed_outputs_path=bed_outputs_path,
            modkit_outputs_dir=modkit_outputs_dir,
            modkit_outputs_path=modkit_outputs_path,
            split_dir=split_dir,
            split_path=split_path,
            strands=merged.get("strands", STRANDS),
            conversions=merged.get("conversions", CONVERSIONS),
            alignment_regions_bed=merged.get("alignment_regions_bed"),
            analysis_regions_bed=merged.get("analysis_regions_bed"),
            plot_regions_bed=merged.get("plot_regions_bed"),
            plot_allow_unanalyzed_gaps=_parse_bool(merged.get("plot_allow_unanalyzed_gaps", False)),
            plot_subsample_seed=int(_parse_numeric(merged.get("plot_subsample_seed", 0), 0)),
            fasta_regions_of_interest=merged.get("fasta_regions_of_interest"),
            mapping_threshold=float(merged.get("mapping_threshold", 0.01)),
            experiment_id=merged.get("experiment_id"),
            experiment_name=merged.get("experiment_name"),
            model=merged.get("model", "hac"),
            emit_moves=merged.get("emit_moves", True),
            barcode_both_ends=merged.get("barcode_both_ends", BARCODE_BOTH_ENDS),
            trim=merged.get("trim", TRIM),
            demux_backend=merged.get("demux_backend", "dorado"),
            use_umi=merged.get("use_umi", False),
            umi_adapters=merged.get("umi_adapters", [None, None]),
            umi_length=merged.get("umi_length", None),
            umi_min_entropy=float(merged.get("umi_min_entropy", 1.65)),
            umi_cluster_max_edit_distance=int(merged.get("umi_cluster_max_edit_distance", 2)),
            umi_search_window=merged.get("umi_search_window", 200),
            umi_adapter_matcher=merged.get("umi_adapter_matcher", "exact"),
            umi_adapter_max_edits=merged.get("umi_adapter_max_edits", None),
            # smftools barcode extraction config
            custom_barcode_yaml=merged.get("custom_barcode_yaml", None),
            barcode_adapters=merged.get("barcode_adapters", [None, None]),
            barcode_search_window=merged.get("barcode_search_window", 200),
            barcode_max_edit_distance=merged.get("barcode_max_edit_distance", None),
            barcode_adapter_matcher=merged.get("barcode_adapter_matcher", "edlib"),
            barcode_composite_max_edits=merged.get("barcode_composite_max_edits", None),
            barcode_min_separation=merged.get("barcode_min_separation", None),
            barcode_min_score=merged.get("barcode_min_score", None),
            barcode_ends=merged.get("barcode_ends", None),
            barcode_amplicon_gap_tolerance=merged.get("barcode_amplicon_gap_tolerance", None),
            same_orientation=merged.get("same_orientation", None),
            umi_ends=merged.get("umi_ends", None),
            umi_flank_mode=merged.get("umi_flank_mode", None),
            umi_amplicon_max_edits=merged.get("umi_amplicon_max_edits", None),
            umi_kit=merged.get("umi_kit", None),
            umi_yaml=merged.get("umi_yaml", None),
            input_already_demuxed=merged.get("input_already_demuxed", False),
            derive_demux_status_from_sequence=_parse_bool(
                merged.get("derive_demux_status_from_sequence", False)
            ),
            spike_in_references=_parse_list(merged.get("spike_in_references", [])),
            use_sequencing_summary_demux_status=_parse_bool(
                merged.get("use_sequencing_summary_demux_status", True)
            ),
            sequencing_summary_path=merged.get("sequencing_summary_path"),
            barcode_end_score_threshold=float(
                _parse_numeric(merged.get("barcode_end_score_threshold", 62.0), 62.0)
            ),
            barcode_disagreement_warn_fraction=float(
                _parse_numeric(merged.get("barcode_disagreement_warn_fraction", 0.01), 0.01)
            ),
            threads=merged.get("threads"),
            plot_threads_fraction=float(merged.get("plot_threads_fraction", 0.5)),
            emit_log_file=merged.get("emit_log_file", True),
            emit_perf_log=_parse_bool(merged.get("emit_perf_log", True)),
            perf_log_sample_interval_seconds=_parse_numeric(
                merged.get("perf_log_sample_interval_seconds", 2.0), 2.0
            ),
            log_level=merged.get("log_level", "INFO"),
            sample_sheet_path=merged.get("sample_sheet_path"),
            sample_sheet_mapping_column=merged.get("sample_sheet_mapping_column"),
            delete_intermediate_bams=merged.get("delete_intermediate_bams", False),
            delete_intermediate_tsvs=merged.get("delete_intermediate_tsvs", True),
            align_from_bam=merged.get("align_from_bam", False),
            aligner=merged.get("aligner", "minimap2"),
            aligner_args=merged.get("aligner_args", None),
            device=merged.get("device", "auto"),
            make_bigwigs=merged.get("make_bigwigs", False),
            make_beds=merged.get("make_beds", False),
            samtools_backend=merged.get("samtools_backend", "auto"),
            bedtools_backend=merged.get("bedtools_backend", "auto"),
            bigwig_backend=merged.get("bigwig_backend", "auto"),
            direct_signal_backend=merged.get("direct_signal_backend", "modkit"),
            direct_signal_impute_uncalled_canonical=_parse_bool(
                merged.get("direct_signal_impute_uncalled_canonical", False)
            ),
            rescue_secondary_alignments=_parse_bool(
                merged.get("rescue_secondary_alignments", True)
            ),
            rescue_min_margin_bp=int(merged.get("rescue_min_margin_bp", 20)),
            rescue_min_margin_fraction=float(merged.get("rescue_min_margin_fraction", 0.01)),
            delete_intermediate_hdfs=merged.get("delete_intermediate_hdfs", True),
            mod_target_bases=merged.get("mod_target_bases", ["GpC", "CpG"]),
            enzyme_target_bases=merged.get("enzyme_target_bases", ["GpC"]),
            conversion_types=merged.get("conversions", ["unconverted"])
            + merged.get("conversion_types", ["5mC"]),
            filter_threshold=merged.get("filter_threshold", 0.8),
            m6A_threshold=merged.get("m6A_threshold", 0.7),
            m5C_threshold=merged.get("m5C_threshold", 0.7),
            hm5C_threshold=merged.get("hm5C_threshold", 0.7),
            thresholds=merged.get("thresholds", []),
            mod_list=merged.get("mod_list", list(MOD_LIST)),
            mod_map=merged.get("mod_map", list(MOD_MAP)),
            batch_size=merged.get("batch_size", 4),
            skip_unclassified=merged.get("skip_unclassified", True),
            skip_bam_split=merged.get("skip_bam_split", True),
            skip_bam_qc=merged.get("skip_bam_qc", False),
            delete_batch_hdfs=merged.get("delete_batch_hdfs", True),
            direct_max_workers=_parse_max_workers(merged.get("direct_max_workers", None)),
            max_basecall_reads=_parse_numeric(merged.get("max_basecall_reads", None), None),
            max_reads_per_barcode=_parse_numeric(merged.get("max_reads_per_barcode", None), None),
            clean_nan_layers=_parse_list(
                merged.get("clean_nan_layers", ["nan0_0minus1", "nan_half"])
            ),
            reference_column=merged.get("reference_column", REF_COL),
            sample_column=merged.get("sample_column", SAMPLE_COL),
            sample_name_col_for_plotting=merged.get("sample_name_col_for_plotting", "Barcode"),
            obs_to_plot_pp_qc=obs_to_plot_pp_qc,
            fit_position_methylation_thresholds=merged.get(
                "fit_position_methylation_thresholds", False
            ),
            binarize_on_fixed_methlyation_threshold=merged.get(
                "binarize_on_fixed_methlyation_threshold", 0.7
            ),
            positive_control_sample_methylation_fitting=merged.get(
                "positive_control_sample_methylation_fitting", None
            ),
            negative_control_sample_methylation_fitting=merged.get(
                "negative_control_sample_methylation_fitting", None
            ),
            infer_on_percentile_sample_methylation_fitting=merged.get(
                "infer_on_percentile_sample_methylation_fitting", 10
            ),
            inference_variable_sample_methylation_fitting=merged.get(
                "inference_variable_sample_methylation_fitting", "Raw_modification_signal"
            ),
            fit_j_threshold=merged.get("fit_j_threshold", 0.5),
            output_binary_layer_name=merged.get(
                "output_binary_layer_name", "binarized_methylation"
            ),
            reindexing_offsets=merged.get("reindexing_offsets", {}),
            reindexed_var_suffix=merged.get("reindexed_var_suffix", "reindexed"),
            reindexing_invert=merged.get("reindexing_invert", {}),
            plot_mismatch_clustermaps=_parse_bool(merged.get("plot_mismatch_clustermaps", True)),
            clustermap_demux_types_to_plot=merged.get(
                "clustermap_demux_types_to_plot", ["single", "double", "already"]
            ),
            read_span_quality_clustermap_sort_method=merged.get(
                "read_span_quality_clustermap_sort_method", "hierarchical"
            ),
            read_span_quality_clustermap_pca_n_components=_parse_numeric(
                merged.get("read_span_quality_clustermap_pca_n_components", 20), 20
            ),
            read_span_quality_clustermap_pca_sort_component=int(
                _parse_numeric(merged.get("read_span_quality_clustermap_pca_sort_component", 0), 0)
            ),
            layer_for_clustermap_plotting=merged.get(
                "layer_for_clustermap_plotting", "nan0_0minus1"
            ),
            clustermap_cmap_c=merged.get("clustermap_cmap_c", "coolwarm"),
            clustermap_cmap_gpc=merged.get("clustermap_cmap_gpc", "coolwarm"),
            clustermap_cmap_cpg=merged.get("clustermap_cmap_cpg", "coolwarm"),
            clustermap_cmap_a=merged.get("clustermap_cmap_a", "coolwarm"),
            spatial_clustermap_sortby=merged.get("spatial_clustermap_sortby", "gpc"),
            spatial_clustermap_restrict_to_read_span=_parse_bool(
                merged.get("spatial_clustermap_restrict_to_read_span", True)
            ),
            clustermap_max_reads_per_plot=_parse_numeric(
                merged.get("clustermap_max_reads_per_plot", 10000), None
            ),
            spatial_position_matrix_max_reads=int(
                _parse_numeric(merged.get("spatial_position_matrix_max_reads", 1000), 1000)
            ),
            spatial_position_matrix_min_count_for_pairwise=int(
                _parse_numeric(merged.get("spatial_position_matrix_min_count_for_pairwise", 10), 10)
            ),
            spatial_position_matrix_max_width=int(
                _parse_numeric(merged.get("spatial_position_matrix_max_width", 5000), 5000)
            ),
            spatial_position_matrix_max_mb=int(
                _parse_numeric(merged.get("spatial_position_matrix_max_mb", 1024), 1024)
            ),
            omit_chimeric_reads=_parse_bool(merged.get("omit_chimeric_reads", True)),
            overlay_variant_calls=_parse_bool(merged.get("overlay_variant_calls", False)),
            variant_overlay_seq1_color=merged.get("variant_overlay_seq1_color", "white"),
            variant_overlay_seq2_color=merged.get("variant_overlay_seq2_color", "black"),
            variant_overlay_marker_size=float(merged.get("variant_overlay_marker_size", 4.0)),
            rolling_nn_layer=merged.get("rolling_nn_layer", "nan0_0minus1"),
            rolling_nn_plot_layer=merged.get("rolling_nn_plot_layer", "nan0_0minus1"),
            rolling_nn_plot_layers=merged.get(
                "rolling_nn_plot_layers", ["nan0_0minus1", "nan0_0minus1"]
            ),
            rolling_nn_window=merged.get("rolling_nn_window", 15),
            rolling_nn_step=merged.get("rolling_nn_step", 2),
            rolling_nn_min_overlap=merged.get("rolling_nn_min_overlap", 10),
            rolling_nn_return_fraction=merged.get("rolling_nn_return_fraction", True),
            rolling_nn_obsm_key=merged.get("rolling_nn_obsm_key", "rolling_nn_dist"),
            rolling_nn_site_types=merged.get("rolling_nn_site_types", None),
            rolling_nn_write_zero_pairs_csvs=merged.get("rolling_nn_write_zero_pairs_csvs", True),
            rolling_nn_zero_pairs_uns_key=merged.get("rolling_nn_zero_pairs_uns_key", None),
            rolling_nn_zero_pairs_segments_key=merged.get(
                "rolling_nn_zero_pairs_segments_key", None
            ),
            rolling_nn_zero_pairs_layer_key=merged.get("rolling_nn_zero_pairs_layer_key", None),
            rolling_nn_zero_pairs_refine=merged.get("rolling_nn_zero_pairs_refine", True),
            rolling_nn_zero_pairs_max_nan_run=merged.get("rolling_nn_zero_pairs_max_nan_run", None),
            rolling_nn_zero_pairs_merge_gap=merged.get("rolling_nn_zero_pairs_merge_gap", 0),
            rolling_nn_zero_pairs_max_segments_per_read=merged.get(
                "rolling_nn_zero_pairs_max_segments_per_read", None
            ),
            rolling_nn_zero_pairs_max_overlap=merged.get("rolling_nn_zero_pairs_max_overlap", None),
            rolling_nn_zero_pairs_layer_overlap_mode=merged.get(
                "rolling_nn_zero_pairs_layer_overlap_mode", "binary"
            ),
            rolling_nn_zero_pairs_layer_overlap_value=merged.get(
                "rolling_nn_zero_pairs_layer_overlap_value", None
            ),
            rolling_nn_zero_pairs_keep_uns=merged.get("rolling_nn_zero_pairs_keep_uns", True),
            rolling_nn_zero_pairs_segments_keep_uns=merged.get(
                "rolling_nn_zero_pairs_segments_keep_uns", True
            ),
            rolling_nn_zero_pairs_top_segments_per_read=merged.get(
                "rolling_nn_zero_pairs_top_segments_per_read", None
            ),
            rolling_nn_zero_pairs_top_segments_max_overlap=merged.get(
                "rolling_nn_zero_pairs_top_segments_max_overlap", None
            ),
            rolling_nn_zero_pairs_top_segments_min_span=merged.get(
                "rolling_nn_zero_pairs_top_segments_min_span", None
            ),
            rolling_nn_zero_pairs_top_segments_write_csvs=merged.get(
                "rolling_nn_zero_pairs_top_segments_write_csvs", True
            ),
            rolling_nn_zero_pairs_segment_histogram_bins=merged.get(
                "rolling_nn_zero_pairs_segment_histogram_bins", 30
            ),
            cross_sample_analysis=merged.get("cross_sample_analysis", False),
            cross_sample_grouping_col=merged.get("cross_sample_grouping_col", None),
            cross_sample_random_seed=merged.get("cross_sample_random_seed", 42),
            delta_hamming_chimeric_span_threshold=merged.get(
                "delta_hamming_chimeric_span_threshold", 200
            ),
            layer_for_umap_plotting=merged.get("layer_for_umap_plotting", "nan_half"),
            umap_layers_to_plot=merged.get(
                "umap_layers_to_plot", ["mapped_length", "Raw_modification_signal"]
            ),
            rows_per_qc_histogram_grid=merged.get("rows_per_qc_histogram_grid", 12),
            rows_per_qc_autocorr_grid=merged.get("rows_per_qc_autocorr_grid", 12),
            autocorr_normalization_method=merged.get("autocorr_normalization_method", "pearson"),
            autocorr_rolling_window_size=merged.get("autocorr_rolling_window_size", 25),
            autocorr_max_lag=merged.get("autocorr_max_lag", 800),
            autocorr_site_types=merged.get("autocorr_site_types", ["GpC", "CpG", "C"]),
            hmm_n_states=merged.get("hmm_n_states", 2),
            hmm_init_emission_probs=merged.get("hmm_init_emission_probs", [[0.8, 0.2], [0.2, 0.8]]),
            hmm_init_transition_probs=merged.get(
                "hmm_init_transition_probs", [[0.9, 0.1], [0.1, 0.9]]
            ),
            hmm_init_start_probs=merged.get("hmm_init_start_probs", [0.5, 0.5]),
            hmm_eps=merged.get("hmm_eps", 1e-8),
            stage_context_qc=_parse_bool(merged.get("stage_context_qc", True)),
            stage_context_qc_flank=int(merged.get("stage_context_qc_flank", 3) or 3),
            stage_context_qc_kmers=[
                int(k) for k in _parse_list(merged.get("stage_context_qc_kmers", [1, 3]))
            ],
            hmm_context_model=str(merged.get("hmm_context_model", "none") or "none"),
            hmm_context_k=int(merged.get("hmm_context_k", 3)),
            hmm_context_states=str(merged.get("hmm_context_states", "modified")),
            hmm_context_table=merged.get("hmm_context_table"),
            hmm_context_table_group=str(merged.get("hmm_context_table_group", "enzyme")),
            hmm_context_cpg=str(merged.get("hmm_context_cpg", "separate")),
            hmm_context_shrinkage=float(merged.get("hmm_context_shrinkage", 50.0)),
            hmm_context_weight_bounds=list(merged.get("hmm_context_weight_bounds", [0.1, 10.0])),
            hmm_variants=_parse_hmm_variants(merged.get("hmm_variants")),
            hmm_cpg_settings=_parse_hmm_settings(
                merged.get("hmm_cpg_settings", DEFAULT_HMM_CPG_SETTINGS)
            ),
            hmm_reference_groups=_parse_hmm_reference_groups(merged.get("hmm_reference_groups")),
            hmm_axis=_parse_hmm_axis(merged.get("hmm_axis")),
            hmm_emission_scope=_parse_hmm_emission_scope(merged.get("hmm_emission_scope")),
            hmm_transition_scope=_parse_hmm_transition_scope(merged.get("hmm_transition_scope")),
            hmm_clustermap_posterior_panel=_parse_bool(
                merged.get("hmm_clustermap_posterior_panel", False)
            ),
            hmm_clustermap_max_reads_per_plot=_parse_numeric(
                merged.get("hmm_clustermap_max_reads_per_plot", 2500), None
            ),
            hmm_posterior_cmap=str(merged.get("hmm_posterior_cmap") or "RdBu_r"),
            hmm_fit_reads_per_sample=int(merged.get("hmm_fit_reads_per_sample", 200) or 200),
            hmm_min_fit_reads=int(merged.get("hmm_min_fit_reads", 20) or 0),
            hmm_emission_groupby=[
                str(v) for v in _parse_list(merged.get("hmm_emission_groupby", []))
            ],
            hmm_efficiency_groupby=[
                str(v) for v in _parse_list(merged.get("hmm_efficiency_groupby", []))
            ],
            hmm_efficiency_covariates=[
                str(v) for v in _parse_list(merged.get("hmm_efficiency_covariates", []))
            ],
            hmm_efficiency_prior_sd=float(merged.get("hmm_efficiency_prior_sd", 1.0)),
            hmm_tied_rounds=int(merged.get("hmm_tied_rounds", 50)),
            hmm_tied_tol=float(merged.get("hmm_tied_tol", 1e-5)),
            hmm_tied_transition_iters=int(merged.get("hmm_tied_transition_iters", 3)),
            hmm_fit_strategy=hmm_fit_strategy,
            hmm_shared_scope=hmm_shared_scope,
            hmm_groupby=hmm_groupby,
            hmm_adapt_emissions=hmm_adapt_emissions,
            hmm_adapt_startprobs=hmm_adapt_startprobs,
            hmm_emission_adapt_iters=hmm_emission_adapt_iters,
            hmm_emission_adapt_tol=hmm_emission_adapt_tol,
            hmm_max_fit_reads=int(_parse_numeric(merged.get("hmm_max_fit_reads", 1000), 1000)),
            hmm_fit_selection_seed=int(_parse_numeric(merged.get("hmm_fit_selection_seed", 0), 0)),
            hmm_dtype=merged.get("hmm_dtype", "float64"),
            hmm_feature_sets=hmm_feature_sets,
            hmm_feature_colormaps=hmm_feature_colormaps,
            hmm_annotation_threshold=hmm_annotation_threshold,
            hmm_batch_size=hmm_batch_size,
            hmm_use_viterbi=hmm_use_viterbi,
            hmm_methbases=hmm_methbases,
            hmm_device=hmm_device,
            hmm_merge_layer_features=hmm_merge_layer_features,
            clustermap_cmap_hmm=merged.get("clustermap_cmap_hmm", "coolwarm"),
            hmm_clustermap_feature_layers=hmm_clustermap_feature_layers,
            hmm_clustermap_length_layers=hmm_clustermap_length_layers,
            hmm_clustermap_sortby=merged.get("hmm_clustermap_sortby", "hmm"),
            hmm_clustermap_restrict_to_read_span=_parse_bool(
                merged.get("hmm_clustermap_restrict_to_read_span", True)
            ),
            hmm_peak_feature_configs=hmm_peak_feature_configs,
            footprints=merged.get("footprints", None),
            accessible_patches=merged.get("accessible_patches", None),
            cpg=merged.get("cpg", None),
            read_coord_filter=merged.get("read_coord_filter", [None, None]),
            read_len_filter_thresholds=merged.get("read_len_filter_thresholds", [None, None]),
            mapped_len_filter_thresholds=merged.get("mapped_len_filter_thresholds", [100, None]),
            read_len_to_ref_ratio_filter_thresholds=merged.get(
                "read_len_to_ref_ratio_filter_thresholds", [None, None]
            ),
            mapped_len_to_ref_ratio_filter_thresholds=merged.get(
                "mapped_len_to_ref_ratio_filter_thresholds", [0.3, None]
            ),
            mapped_len_to_read_len_ratio_filter_thresholds=merged.get(
                "mapped_len_to_read_len_ratio_filter_thresholds", [None, None]
            ),
            read_quality_filter_thresholds=merged.get("read_quality_filter_thresholds", [15, None]),
            read_mapping_quality_filter_thresholds=merged.get(
                "read_mapping_quality_filter_thresholds", [None, None]
            ),
            max_internal_insertion_length=_parse_numeric(
                merged.get("max_internal_insertion_length", 10), None
            ),
            max_internal_deletion_length=_parse_numeric(
                merged.get("max_internal_deletion_length", 10), None
            ),
            bypass_filter_reads_on_cigar_indels=merged.get(
                "bypass_filter_reads_on_cigar_indels", False
            ),
            force_redo_filter_reads_on_cigar_indels=merged.get(
                "force_redo_filter_reads_on_cigar_indels", True
            ),
            bypass_label_deaminase_pcr_chimeras=merged.get(
                "bypass_label_deaminase_pcr_chimeras", False
            ),
            deaminase_chimera_min_events_per_span=int(
                _parse_numeric(merged.get("deaminase_chimera_min_events_per_span", 3), 3)
            ),
            deaminase_chimera_min_segment_purity=float(
                _parse_numeric(merged.get("deaminase_chimera_min_segment_purity", 0.9), 0.9)
            ),
            deaminase_chimera_max_single_strand_fraction=float(
                _parse_numeric(merged.get("deaminase_chimera_max_single_strand_fraction", 0.8), 0.8)
            ),
            deaminase_chimera_filter_stage=deaminase_chimera_filter_stage,
            bypass_raw_chimera_rate_plot=merged.get("bypass_raw_chimera_rate_plot", False),
            read_mod_filtering_gpc_thresholds=merged.get(
                "read_mod_filtering_gpc_thresholds", [0.025, 0.975]
            ),
            read_mod_filtering_cpg_thresholds=merged.get(
                "read_mod_filtering_cpg_thresholds", [0.0, 1.0]
            ),
            read_mod_filtering_c_thresholds=merged.get(
                "read_mod_filtering_c_thresholds", [0.025, 0.975]
            ),
            read_mod_filtering_a_thresholds=merged.get(
                "read_mod_filtering_a_thresholds", [0.025, 0.975]
            ),
            read_mod_filtering_use_other_c_as_background=merged.get(
                "read_mod_filtering_use_other_c_as_background", True
            ),
            min_valid_fraction_positions_in_read_vs_ref=merged.get(
                "min_valid_fraction_positions_in_read_vs_ref", 0.2
            ),
            duplicate_detection_site_types=merged.get(
                "duplicate_detection_site_types", ["GpC", "CpG", "ambiguous_GpC_CpG"]
            ),
            duplicate_detection_demux_types_to_use=merged.get(
                "duplicate_detection_demux_types_to_use", ["single", "double", "already"]
            ),
            duplicate_detection_distance_threshold=merged.get(
                "duplicate_detection_distance_threshold", 0.07
            ),
            duplicate_detection_keep_best_metric=merged.get(
                "duplicate_detection_keep_best_metric", "read_quality"
            ),
            duplicate_detection_window_size_for_hamming_neighbors=merged.get(
                "duplicate_detection_window_size_for_hamming_neighbors", 50
            ),
            duplicate_detection_min_overlapping_positions=merged.get(
                "duplicate_detection_min_overlapping_positions", 20
            ),
            duplicate_detection_do_hierarchical=merged.get(
                "duplicate_detection_do_hierarchical", True
            ),
            duplicate_detection_hierarchical_linkage=merged.get(
                "duplicate_detection_hierarchical_linkage", "average"
            ),
            duplicate_detection_do_pca=merged.get("duplicate_detection_do_pca", False),
            duplicate_detection_pca_n_components=int(
                _parse_numeric(merged.get("duplicate_detection_pca_n_components", 50), 50)
            ),
            duplicate_detection_pca_center=_parse_bool(
                merged.get("duplicate_detection_pca_center", True)
            ),
            duplicate_detection_max_reads_per_window=int(
                _parse_numeric(merged.get("duplicate_detection_max_reads_per_window", 20000), 20000)
            ),
            duplicate_detection_n_permutation_passes=int(
                _parse_numeric(merged.get("duplicate_detection_n_permutation_passes", 4), 4)
            ),
            duplicate_detection_permutation_seed=int(
                _parse_numeric(merged.get("duplicate_detection_permutation_seed", 0), 0)
            ),
            duplicate_detection_max_rounds=int(
                _parse_numeric(merged.get("duplicate_detection_max_rounds", 6), 6)
            ),
            duplicate_detection_min_progress_rounds_before_stop=int(
                _parse_numeric(
                    merged.get("duplicate_detection_min_progress_rounds_before_stop", 1), 1
                )
            ),
            duplicate_detection_chunk_presort_metric=merged.get(
                "duplicate_detection_chunk_presort_metric", "Fraction_any_C_site_modified"
            ),
            duplicate_detection_round_shuffle_seed=int(
                _parse_numeric(merged.get("duplicate_detection_round_shuffle_seed", 0), 0)
            ),
            duplicate_detection_hierarchical_max_representatives=int(
                _parse_numeric(
                    merged.get("duplicate_detection_hierarchical_max_representatives", 5000), 5000
                )
            ),
            duplicate_detection_span_agnostic_banding=_parse_bool(
                merged.get("duplicate_detection_span_agnostic_banding", True)
            ),
            duplicate_detection_anchor_window_sites=int(
                _parse_numeric(merged.get("duplicate_detection_anchor_window_sites", 0), 0)
            ),
            duplicate_detection_anchor_window_stride_sites=int(
                _parse_numeric(merged.get("duplicate_detection_anchor_window_stride_sites", 0), 0)
            ),
            duplicate_detection_max_anchor_windows=int(
                _parse_numeric(merged.get("duplicate_detection_max_anchor_windows", 512), 512)
            ),
            duplicate_detection_banding_uniform_span_skip_fraction=float(
                _parse_numeric(
                    merged.get("duplicate_detection_banding_uniform_span_skip_fraction", 0.9), 0.9
                )
            ),
            position_max_nan_threshold=merged.get("position_max_nan_threshold", 0.1),
            correlation_matrix_types=merged.get(
                "correlation_matrix_types", ["pearson", "binary_covariance"]
            ),
            correlation_matrix_cmaps=merged.get("correlation_matrix_cmaps", ["seismic", "viridis"]),
            correlation_matrix_site_types=merged.get("correlation_matrix_site_types", ["GpC_site"]),
            correlation_matrix_flip_axes=_parse_bool(
                merged.get("correlation_matrix_flip_axes", True)
            ),
            correlation_matrix_n_ticks=int(
                _parse_numeric(merged.get("correlation_matrix_n_ticks", 10), 10)
            ),
            correlation_matrix_tick_fontsize=int(
                _parse_numeric(merged.get("correlation_matrix_tick_fontsize", 7), 7)
            ),
            correlation_matrix_tick_rotation=float(
                _parse_numeric(merged.get("correlation_matrix_tick_rotation", 90.0), 90.0)
            ),
            correlation_matrix_filter_positions=_parse_bool(
                merged.get("correlation_matrix_filter_positions", True)
            ),
            hamming_vs_metric_keys=merged.get(
                "hamming_vs_metric_keys", ["Fraction_C_site_modified"]
            ),
            force_redo_load_adata=merged.get("force_redo_load_adata", False),
            raw_parquet_shard_size=int(
                _parse_numeric(merged.get("raw_parquet_shard_size", 100000), 100000)
            ),
            raw_bucket_max_reads=int(
                _parse_numeric(merged.get("raw_bucket_max_reads", 4000), 4000)
            ),
            raw_shard_flush_max_reads=int(
                _parse_numeric(merged.get("raw_shard_flush_max_reads", 20000), 20000)
            ),
            analysis_mode=str(merged.get("analysis_mode", "auto")),
            load_cache_mode=str(merged.get("load_cache_mode", "auto")),
            max_full_matrix_gb=float(_parse_numeric(merged.get("max_full_matrix_gb", 8.0), 8.0)),
            target_task_memory_mb=_parse_resource_number(
                merged.get("target_task_memory_mb", 512),
                name="target_task_memory_mb",
                default=512,
                integral=True,
            ),
            max_memory_percent=_parse_resource_number(
                merged.get("max_memory_percent", 60.0),
                name="max_memory_percent",
                default=None,
            ),
            max_memory_gb=_parse_resource_number(
                merged.get("max_memory_gb"),
                name="max_memory_gb",
                default=None,
            ),
            memory_reserve_gb=_parse_resource_number(
                merged.get("memory_reserve_gb", 1.0),
                name="memory_reserve_gb",
                default=1.0,
            ),
            genome_tile_size=int(_parse_numeric(merged.get("genome_tile_size", 10000), 10000)),
            genome_tile_halo=int(_parse_numeric(merged.get("genome_tile_halo", 1000), 1000)),
            parquet_start_bin_size=int(
                _parse_numeric(merged.get("parquet_start_bin_size", 1000000), 1000000)
            ),
            preprocess_execution_mode=str(merged.get("preprocess_execution_mode", "auto")),
            spatial_execution_mode=str(merged.get("spatial_execution_mode", "auto")),
            hmm_execution_mode=str(merged.get("hmm_execution_mode", "auto")),
            latent_execution_mode=str(merged.get("latent_execution_mode", "auto")),
            full_run_latent=_parse_bool(merged.get("full_run_latent", True)),
            write_csv_exports=_parse_bool(merged.get("write_csv_exports", False)),
            latent_n_pcs=int(_parse_numeric(merged.get("latent_n_pcs", 10), 10)),
            latent_nmf_components=int(_parse_numeric(merged.get("latent_nmf_components", 2), 2)),
            latent_nmf_max_iter=int(_parse_numeric(merged.get("latent_nmf_max_iter", 500), 500)),
            latent_knn_neighbors=int(_parse_numeric(merged.get("latent_knn_neighbors", 15), 15)),
            latent_knn_metric=str(merged.get("latent_knn_metric", "euclidean")),
            latent_knn_neighbors_by_strategy=merged.get("latent_knn_neighbors_by_strategy", {})
            or {},
            latent_leiden_resolution_by_strategy=merged.get(
                "latent_leiden_resolution_by_strategy", None
            )
            or dict(_DEFAULT_LEIDEN_RESOLUTION_BY_STRATEGY),
            latent_knn_metric_by_strategy=merged.get("latent_knn_metric_by_strategy", {}) or {},
            latent_cluster_embeddings=_parse_bool(merged.get("latent_cluster_embeddings", True)),
            latent_clustermap_strategies=_parse_list(
                merged.get("latent_clustermap_strategies", ["pca", "umap"])
            ),
            latent_plot_clustermaps=_parse_bool(merged.get("latent_plot_clustermaps", True)),
            latent_plot_composition=_parse_bool(merged.get("latent_plot_composition", True)),
            latent_composition_group_columns=_parse_list(
                merged.get("latent_composition_group_columns", [])
            ),
            latent_composition_min_group_size=int(
                _parse_numeric(merged.get("latent_composition_min_group_size", 10), 10)
            ),
            latent_leiden_resolution=float(
                _parse_numeric(merged.get("latent_leiden_resolution", 0.1), 0.1)
            ),
            latent_random_state=int(_parse_numeric(merged.get("latent_random_state", 0), 0)),
            latent_max_fit_reads=int(
                _parse_numeric(merged.get("latent_max_fit_reads", 5000), 5000)
            ),
            latent_transform_chunk_reads=int(
                _parse_numeric(merged.get("latent_transform_chunk_reads", 2000), 2000)
            ),
            latent_min_reads=int(_parse_numeric(merged.get("latent_min_reads", 3), 3)),
            latent_run_pca_umap=_parse_bool(merged.get("latent_run_pca_umap", True)),
            latent_run_nmf=_parse_bool(merged.get("latent_run_nmf", True)),
            latent_run_cp=_parse_bool(merged.get("latent_run_cp", True)),
            latent_cp_rank=int(_parse_numeric(merged.get("latent_cp_rank", 2), 2)),
            latent_cp_iterations=int(_parse_numeric(merged.get("latent_cp_iterations", 100), 100)),
            latent_cp_memory_policy=str(merged.get("latent_cp_memory_policy", "skip")),
            latent_plot_max_reads=_parse_resource_number(
                merged.get("latent_plot_max_reads", 10000),
                name="latent_plot_max_reads",
                default=10000,
                integral=True,
            ),
            spatial_regions_bed=merged.get("spatial_regions_bed"),
            spatial_generate_clustermaps=_parse_bool(
                merged.get("spatial_generate_clustermaps", True)
            ),
            spatial_generate_position_matrices=_parse_bool(
                merged.get("spatial_generate_position_matrices", True)
            ),
            spatial_matrix_min_reads=int(
                _parse_numeric(merged.get("spatial_matrix_min_reads", 2), 2)
            ),
            spatial_save_read_autocorrelation=_parse_bool(
                merged.get("spatial_save_read_autocorrelation", True)
            ),
            spatial_compute_read_lomb_scargle=_parse_bool(
                merged.get("spatial_compute_read_lomb_scargle", True)
            ),
            spatial_plot_read_lomb_scargle=_parse_bool(
                merged.get("spatial_plot_read_lomb_scargle", True)
            ),
            spatial_plot_read_metric_clustermaps=_parse_bool(
                merged.get("spatial_plot_read_metric_clustermaps", True)
            ),
            spatial_lomb_scargle_period_range_bp=[
                float(value)
                for value in _parse_list(
                    merged.get("spatial_lomb_scargle_period_range_bp", [80, 400])
                )
            ],
            spatial_lomb_scargle_peak_range_bp=[
                float(value)
                for value in _parse_list(
                    merged.get("spatial_lomb_scargle_peak_range_bp", [150, 250])
                )
            ],
            spatial_lomb_scargle_poly_degree=int(
                _parse_numeric(merged.get("spatial_lomb_scargle_poly_degree", 2), 2)
            ),
            spatial_lomb_scargle_min_sites=int(
                _parse_numeric(merged.get("spatial_lomb_scargle_min_sites", 40), 40)
            ),
            force_redo_preprocessing=merged.get("force_redo_preprocessing", False),
            force_reload_sample_sheet=merged.get("force_reload_sample_sheet", True),
            bypass_add_read_length_and_mapping_qc=merged.get(
                "bypass_add_read_length_and_mapping_qc", False
            ),
            force_redo_add_read_length_and_mapping_qc=merged.get(
                "force_redo_add_read_length_and_mapping_qc", False
            ),
            bypass_clean_nan=merged.get("bypass_clean_nan", False),
            force_redo_clean_nan=merged.get("force_redo_clean_nan", False),
            bypass_append_base_context=merged.get("bypass_append_base_context", False),
            force_redo_append_base_context=merged.get("force_redo_append_base_context", False),
            invert_adata=merged.get("invert_adata", False),
            bypass_append_binary_layer_by_base_context=merged.get(
                "bypass_append_binary_layer_by_base_context", False
            ),
            force_redo_append_binary_layer_by_base_context=merged.get(
                "force_redo_append_binary_layer_by_base_context", False
            ),
            bypass_calculate_read_modification_stats=merged.get(
                "bypass_calculate_read_modification_stats", False
            ),
            force_redo_calculate_read_modification_stats=merged.get(
                "force_redo_calculate_read_modification_stats", False
            ),
            bypass_filter_reads_on_modification_thresholds=merged.get(
                "bypass_filter_reads_on_modification_thresholds", False
            ),
            force_redo_filter_reads_on_modification_thresholds=merged.get(
                "force_redo_filter_reads_on_modification_thresholds", False
            ),
            bypass_deamination_segmentation=_parse_bool(
                # Matches the dataclass default above. They are only ever both
                # consulted when `default.yaml` lacks the key, and disagreeing
                # there would make the effective default depend on which file
                # was loaded.
                merged.get("bypass_deamination_segmentation", True)
            ),
            bypass_flag_duplicate_reads=merged.get("bypass_flag_duplicate_reads", False),
            force_redo_flag_duplicate_reads=merged.get("force_redo_flag_duplicate_reads", False),
            bypass_complexity_analysis=merged.get("bypass_complexity_analysis", False),
            force_redo_complexity_analysis=merged.get("force_redo_complexity_analysis", False),
            force_redo_spatial_analyses=merged.get("force_redo_spatial_analyses", False),
            bypass_basic_clustermaps=merged.get("bypass_basic_clustermaps", False),
            force_redo_basic_clustermaps=merged.get("force_redo_basic_clustermaps", False),
            bypass_basic_umap=merged.get("bypass_basic_umap", False),
            force_redo_basic_umap=merged.get("force_redo_basic_umap", False),
            bypass_spatial_autocorr_calculations=merged.get(
                "bypass_spatial_autocorr_calculations", False
            ),
            force_redo_spatial_autocorr_calculations=merged.get(
                "force_redo_spatial_autocorr_calculations", False
            ),
            bypass_spatial_autocorr_plotting=merged.get("bypass_spatial_autocorr_plotting", False),
            force_redo_spatial_autocorr_plotting=merged.get(
                "force_redo_spatial_autocorr_plotting", False
            ),
            bypass_matrix_corr_calculations=merged.get("bypass_matrix_corr_calculations", False),
            force_redo_matrix_corr_calculations=merged.get(
                "force_redo_matrix_corr_calculations", False
            ),
            bypass_matrix_corr_plotting=merged.get("bypass_matrix_corr_plotting", False),
            force_redo_matrix_corr_plotting=merged.get("force_redo_matrix_corr_plotting", False),
            bypass_hmm_fit=merged.get("bypass_hmm_fit", False),
            force_redo_hmm_fit=merged.get("force_redo_hmm_fit", False),
            bypass_hmm_apply=merged.get("bypass_hmm_apply", False),
            force_redo_hmm_apply=merged.get("force_redo_hmm_apply", False),
            force_redo_hmm_plots=merged.get("force_redo_hmm_plots", False),
            force_redo_latent_analyses=_parse_bool(merged.get("force_redo_latent_analyses", False)),
            references_to_align_for_variant_annotation=merged.get(
                "references_to_align_for_variant_annotation", [None, None]
            ),
            variant_analysis_mode=merged.get("variant_analysis_mode", "off"),
            variant_qc_min_callable_sites=merged.get("variant_qc_min_callable_sites"),
            variant_qc_min_callable_fraction=merged.get("variant_qc_min_callable_fraction"),
            variant_qc_min_calls_per_state=merged.get("variant_qc_min_calls_per_state"),
            variant_qc_disallowed_event_classes=merged.get(
                "variant_qc_disallowed_event_classes", []
            ),
            variant_chimera_min_adjacent_sites=merged.get("variant_chimera_min_adjacent_sites", 2),
            from_adata_stage=merged.get("from_adata_stage", None),
            plot_current_read_ids=merged.get("plot_current_read_ids", []),
            plot_current_reference_start=merged.get("plot_current_reference_start", None),
            plot_current_reference_end=merged.get("plot_current_reference_end", None),
            plot_current_var_start=merged.get("plot_current_var_start", None),
            plot_current_var_end=merged.get("plot_current_var_end", None),
            concatenate_input_dir=merged.get("concatenate_input_dir", None),
            concatenate_csv_path=merged.get("concatenate_csv_path", None),
            concatenate_csv_column=merged.get("concatenate_csv_column", "h5ad_path"),
            concatenate_file_suffixes=merged.get(
                "concatenate_file_suffixes", [".h5ad", ".h5ad.gz"]
            ),
            concatenate_delete_inputs=merged.get("concatenate_delete_inputs", False),
            concatenate_restore_backups=merged.get("concatenate_restore_backups", True),
            concatenate_recompute_pp_vars=merged.get("concatenate_recompute_pp_vars", True),
            config_source=config_source or "<var_dict>",
        )

        instance.validate_resources()
        instance.validate_latent()
        report = {
            "modality": modality,
            "defaults_source_chain": defaults_source_chain,
            "defaults_loaded": defaults_loaded,
            "csv_normalized": normalized,
            "merged": merged,
        }
        return instance, report

    # convenience: load from CSV via LoadExperimentConfig
    @classmethod
    def from_csv(
        cls,
        csv_input: Union[str, Path, IO, pd.DataFrame],
        date_str: Optional[str] = None,
        config_source: Optional[str] = None,
        defaults_dir: Optional[Union[str, Path]] = None,
        defaults_map: Optional[Dict[str, Dict[str, Any]]] = None,
        **kwargs,
    ) -> Tuple["ExperimentConfig", Dict[str, Any]]:
        """
        Load CSV using LoadExperimentConfig (or accept DataFrame) and build ExperimentConfig.
        Additional kwargs passed to from_var_dict().
        """
        loader = (
            LoadExperimentConfig(csv_input)
            if not isinstance(csv_input, pd.DataFrame)
            else LoadExperimentConfig(pd.DataFrame(csv_input))
        )
        var_dict = loader.var_dict
        return cls.from_var_dict(
            var_dict,
            date_str=date_str,
            config_source=config_source,
            defaults_dir=defaults_dir,
            defaults_map=defaults_map,
            **kwargs,
        )

    # -------------------------
    # validation & serialization
    # -------------------------
    def validate_resources(self, *, raise_on_error: bool = True) -> List[str]:
        """Validate CPU, memory, and resource-observability configuration."""
        errors: List[str] = []
        if self.threads is not None and (isinstance(self.threads, bool) or self.threads <= 0):
            errors.append("threads must be a positive integer or null.")
        if self.max_memory_percent is not None and not (
            0.0 < float(self.max_memory_percent) <= 100.0
        ):
            errors.append("max_memory_percent must be in (0,100] or null.")
        if self.max_memory_gb is not None and float(self.max_memory_gb) <= 0.0:
            errors.append("max_memory_gb must be positive or null.")
        if float(self.memory_reserve_gb) < 0.0:
            errors.append("memory_reserve_gb must be non-negative.")
        if int(self.target_task_memory_mb) <= 0:
            errors.append("target_task_memory_mb must be positive.")
        if int(self.spatial_position_matrix_max_width) <= 0:
            errors.append("spatial_position_matrix_max_width must be positive.")
        if int(self.spatial_position_matrix_max_mb) <= 0:
            errors.append("spatial_position_matrix_max_mb must be positive.")
        if int(self.hmm_max_fit_reads) <= 0:
            errors.append("hmm_max_fit_reads must be positive.")
        if float(self.perf_log_sample_interval_seconds) <= 0.0:
            errors.append("perf_log_sample_interval_seconds must be positive.")
        if not (0.0 < float(self.plot_threads_fraction) <= 1.0):
            errors.append("plot_threads_fraction must be in (0,1].")
        if raise_on_error and errors:
            raise ValueError(
                "ExperimentConfig resource validation failed:\n  " + "\n  ".join(errors)
            )
        return errors

    def validate_latent(self, *, raise_on_error: bool = True) -> List[str]:
        """Validate latent execution mode and enabled representation settings."""
        errors: List[str] = []
        execution_mode = str(self.latent_execution_mode).strip().lower()
        if execution_mode not in {"auto", "legacy", "partitioned"}:
            errors.append("latent_execution_mode must be auto, legacy, or partitioned.")

        any_algorithm_enabled = (
            self.latent_run_pca_umap or self.latent_run_nmf or self.latent_run_cp
        )
        if any_algorithm_enabled:
            if int(self.latent_min_reads) < 2:
                errors.append("latent_min_reads must be at least 2.")
            if int(self.latent_max_fit_reads) < int(self.latent_min_reads):
                errors.append(
                    "latent_max_fit_reads must be greater than or equal to latent_min_reads."
                )

        if self.latent_run_pca_umap:
            if int(self.latent_n_pcs) < 1:
                errors.append(
                    "latent_n_pcs must be at least 1 when latent_run_pca_umap is enabled."
                )
            if int(self.latent_knn_neighbors) < 2:
                errors.append(
                    "latent_knn_neighbors must be at least 2 when latent_run_pca_umap is enabled."
                )
            if not float(self.latent_leiden_resolution) > 0.0:
                errors.append(
                    "latent_leiden_resolution must be positive when latent_run_pca_umap is enabled."
                )

        if self.latent_run_nmf:
            if int(self.latent_nmf_components) < 1:
                errors.append(
                    "latent_nmf_components must be at least 1 when latent_run_nmf is enabled."
                )
            if int(self.latent_nmf_max_iter) < 1:
                errors.append(
                    "latent_nmf_max_iter must be at least 1 when latent_run_nmf is enabled."
                )

        if (self.latent_run_pca_umap or self.latent_run_nmf) and (
            int(self.latent_transform_chunk_reads) < 1
        ):
            errors.append(
                "latent_transform_chunk_reads must be at least 1 when PCA/UMAP or NMF is enabled."
            )

        if self.latent_run_cp:
            if int(self.latent_cp_rank) < 1:
                errors.append("latent_cp_rank must be at least 1 when latent_run_cp is enabled.")
            if int(self.latent_cp_iterations) < 1:
                errors.append(
                    "latent_cp_iterations must be at least 1 when latent_run_cp is enabled."
                )
            if str(self.latent_cp_memory_policy).strip().lower() not in {"skip", "fail"}:
                errors.append(
                    "latent_cp_memory_policy must be skip or fail when latent_run_cp is enabled."
                )

        if isinstance(self.latent_plot_max_reads, bool) or int(self.latent_plot_max_reads) < 1:
            errors.append("latent_plot_max_reads must be at least 1.")

        if raise_on_error and errors:
            raise ValueError("ExperimentConfig latent validation failed:\n  " + "\n  ".join(errors))
        return errors

    @staticmethod
    def _validate_hmm_features_structure(hfs: dict) -> List[str]:
        errs = []
        if not isinstance(hfs, dict):
            errs.append("hmm_feature_sets must be a mapping if provided.")
            return errs
        for g, info in hfs.items():
            if not isinstance(info, dict):
                errs.append(
                    f"hmm_feature_sets['{g}'] must be a mapping with 'features' and 'state'."
                )
                continue
            feats = info.get("features")
            if not isinstance(feats, dict) or len(feats) == 0:
                errs.append(f"hmm_feature_sets['{g}'] must include non-empty 'features' mapping.")
                continue
            for fname, rng in feats.items():
                try:
                    lo, hi = float(rng[0]), float(rng[1])
                    if lo < 0 or hi <= lo:
                        errs.append(
                            f"Feature range for {g}:{fname} must satisfy 0 <= lo < hi; got {rng}."
                        )
                except Exception:
                    errs.append(f"Feature range for {g}:{fname} is invalid: {rng}")
        return errs

    def require_input_available(self, stage: str) -> None:
        """Refuse to run a stage that reads raw input when the input cannot be read.

        Stages that consume raw sequencing input (`raw`, `load`, `plot-current`,
        re-basecalling) call this; stages downstream of ingestion do not, which is
        what lets an experiment be analysed with its raw data archived (`PSR-01`).

        Args:
            stage: The stage name, named in the error.

        Raises:
            FileNotFoundError: If the input is offline or missing.
        """
        from .input_availability import InputAvailability, require_input_available

        require_input_available(
            InputAvailability(
                state=self.input_availability,
                path=Path(self.input_data_path) if self.input_data_path else None,
                volume=(
                    Path(self.input_unavailable_volume) if self.input_unavailable_volume else None
                ),
                detail=self.input_unavailable_detail or "",
            ),
            stage=stage,
        )

    def validate(self, require_paths: bool = True, raise_on_error: bool = True) -> List[str]:
        """
        Validate the config. If require_paths True, check paths (input_data_path, fasta) exist;
        attempt to create output_directory if missing.
        Returns a list of error messages (empty if none). Raises ValueError if raise_on_error True.
        """
        errors: List[str] = []
        errors.extend(self.validate_resources(raise_on_error=False))
        errors.extend(self.validate_latent(raise_on_error=False))
        if not self.input_data_path and not self.input_manifest_path:
            errors.append("One of input_data_path or input_manifest_path is required but missing.")
        if not self.output_directory:
            errors.append("output_directory is required but missing.")
        if not self.fasta:
            errors.append("fasta (reference FASTA) is required but missing.")
        try:
            experiment_id = resolve_experiment_id(
                {
                    "experiment_id": self.experiment_id,
                    "experiment_name": self.experiment_name,
                }
            )
        except ValueError as exc:
            errors.append(str(exc))
        else:
            if experiment_id is None:
                errors.append("experiment_id is required but missing.")

        if require_paths:
            if (
                self.input_data_path
                and self.input_availability == INPUT_PRESENT
                and not Path(self.input_data_path).exists()
            ):
                errors.append(f"input_data_path does not exist: {self.input_data_path}")
            if self.input_manifest_path and not Path(self.input_manifest_path).exists():
                errors.append(f"input_manifest_path does not exist: {self.input_manifest_path}")
            if self.fasta and not Path(self.fasta).exists():
                errors.append(f"fasta does not exist: {self.fasta}")
            for field_name in (
                "alignment_regions_bed",
                "analysis_regions_bed",
                "plot_regions_bed",
            ):
                configured_path = getattr(self, field_name)
                if configured_path and not Path(configured_path).exists():
                    errors.append(f"{field_name} does not exist: {configured_path}")
            outp = Path(self.output_directory) if self.output_directory else None
            if outp and not outp.exists():
                try:
                    outp.mkdir(parents=True, exist_ok=True)
                except Exception as e:
                    errors.append(f"Could not create output_directory {self.output_directory}: {e}")

        if not (0.0 <= float(self.mapping_threshold) <= 1.0):
            errors.append("mapping_threshold must be in [0,1].")
        if int(self.plot_subsample_seed) < 0:
            errors.append("plot_subsample_seed must be non-negative.")
        for t in (
            self.filter_threshold,
            self.m6A_threshold,
            self.m5C_threshold,
            self.hm5C_threshold,
        ):
            if not (0.0 <= float(t) <= 1.0):
                errors.append(f"threshold value {t} must be in [0,1].")

        if raise_on_error and errors:
            raise ValueError("ExperimentConfig validation failed:\n  " + "\n  ".join(errors))

        # Qualified: this is a `@staticmethod` on the class, so the bare name
        # raised `NameError` on every call to `validate()`, whatever the config.
        # Found by the first test to call `validate()`; unrelated to `PSR-01`.
        errs = self._validate_hmm_features_structure(self.hmm_feature_sets)
        errors.extend(errs)

        return errors

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_yaml(self, path: Optional[Union[str, Path]] = None) -> str:
        """
        Dump config to YAML (string if path None) or save to file at path.
        If pyyaml is not installed, fallback to JSON for file write.
        """
        data = self.to_dict()
        if path is None:
            if yaml is None:
                return json.dumps(data, indent=2)
            return yaml.safe_dump(data, sort_keys=False)
        else:
            p = Path(path)
            if yaml is None:
                p.write_text(json.dumps(data, indent=2), encoding="utf8")
            else:
                p.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf8")
            return str(p)

    def save(self, path: Union[str, Path]) -> str:
        return self.to_yaml(path)

    def __repr__(self) -> str:
        return f"<ExperimentConfig modality={self.smf_modality} experiment_id={self.experiment_id} source={self.config_source}>"
