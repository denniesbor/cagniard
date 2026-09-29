"""
Role: Tests for reproducible figure inputs.
Description: Checks that study figures build without either archive and that
missing, stale, or altered inputs stop rendering before they can enter a paper.
Author: Dennies Bor
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from mt_tl.figure_inputs import INPUT_FILES, load_figure_inputs

REPOSITORY = Path(__file__).resolve().parents[1]


def _copy_inputs(destination: Path) -> Path:
    for name in (*INPUT_FILES, "data/figure_inputs.npz", "data/figure_inputs.json"):
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPOSITORY / name, target)
    return destination / "data"


def test_study_figures_build_without_external_archives(tmp_path: Path) -> None:
    environment = dict(os.environ, MT_TL_EMTF_ROOT=str(tmp_path / "absent-emtf"),
                       MT_TL_GEOMAG_ROOT=str(tmp_path / "absent-observatories"))
    result = subprocess.run(
        [sys.executable, "scripts/make_figures.py", "--only", "emtf_fit", "source",
         "--outdir", str(tmp_path / "figures")], cwd=REPOSITORY, env=environment,
        capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    assert (tmp_path / "figures/fig_emtf_fit.pdf").is_file()
    assert (tmp_path / "figures/fig_source.pdf").is_file()


def test_missing_inputs_name_the_export_command(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="export_figure_inputs.py"):
        load_figure_inputs(tmp_path)


def test_altered_arrays_are_refused(tmp_path: Path) -> None:
    data = _copy_inputs(tmp_path)
    with (data / "figure_inputs.npz").open("ab") as handle:
        handle.write(b"unexpected data")
    with pytest.raises(ValueError, match="integrity check failed"):
        load_figure_inputs(data)


def test_changed_study_results_make_the_export_stale(tmp_path: Path) -> None:
    data = _copy_inputs(tmp_path)
    with (data / "emtf_study.csv").open("a") as handle:
        handle.write("\n")
    with pytest.raises(ValueError, match="stale figure inputs: data/emtf_study.csv"):
        load_figure_inputs(data)
