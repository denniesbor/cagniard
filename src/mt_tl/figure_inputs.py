"""
Role: Verified inputs for figures that illustrate the archive studies.
Description: Reads exported arrays without opening an external archive or
refitting a model. Hashes bind the arrays to the study CSVs and the numerical
code that produced them. Missing or stale inputs stop the build.
Author: Dennies Bor
"""

import hashlib
import json
from pathlib import Path

import numpy as np

from mt_tl.logging_config import get_logger

log = get_logger(__name__)

INPUT_FILES = (
    "data/emtf_study.csv", "data/source_study.csv", "data/observatories.csv",
    "src/mt_tl/constants.py", "src/mt_tl/model.py", "src/mt_tl/impedance.py",
    "src/mt_tl/inversion.py", "src/mt_tl/emtf.py", "src/mt_tl/observatory.py",
    "src/mt_tl/source.py", "scripts/export_figure_inputs.py",
)


def load_figure_inputs(data_dir: Path) -> dict[str, np.ndarray]:
    """Load arrays after checking their integrity and local provenance."""
    artifact = data_dir / "figure_inputs.npz"
    manifest_path = artifact.with_suffix(".json")
    for path in (artifact, manifest_path):
        if not path.is_file():
            raise FileNotFoundError(
                f"missing figure input {path}. Run scripts/export_figure_inputs.py "
                "with the archives available.")
    manifest = json.loads(manifest_path.read_text())
    if manifest["schema"] != 1:
        raise ValueError(f"unsupported figure input schema in {manifest_path}")
    if hashlib.sha256(artifact.read_bytes()).hexdigest() != manifest["artifact_sha256"]:
        raise ValueError(f"figure input integrity check failed: {artifact}")
    if set(manifest["inputs_sha256"]) != set(INPUT_FILES):
        raise ValueError(f"incomplete figure input provenance in {manifest_path}")
    root = data_dir.parent
    for name, expected in manifest["inputs_sha256"].items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"stale figure inputs: {name} changed. "
                             "Run scripts/export_figure_inputs.py with the archives.")
    with np.load(artifact, allow_pickle=False) as data:
        result = {key: data[key] for key in data.files}
    for name, value in result.items():
        if value.dtype.kind in "fci" and not np.all(np.isfinite(value)):
            raise ValueError(f"nonfinite figure input: {name} in {artifact}")
    log.info("verified figure inputs from %s", artifact)
    return result
