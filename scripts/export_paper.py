#!/usr/bin/env python3
"""
Role: Export the validated manuscript and an independently compiled Overleaf package.
Description: Collects the referenced figures, tables, bibliography, style, and
logo into a flat package, compiles it in a temporary directory, and refuses the
export if its log has any warning or its text differs from the main build.
Writes the PDF, the Overleaf ZIP, and a record of hashes to exports/.
Author: Dennies Bor
"""

import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mt_tl.logging_config import get_logger

log = get_logger(__name__)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pdf_text(path: Path) -> str:
    return subprocess.check_output(["pdftotext", "-layout", str(path), "-"], text=True)


def main() -> int:
    manuscript = ROOT / "manuscript"
    main_path = manuscript / "mt_transmission_line.tex"
    built_pdf = manuscript / ".build/mt-transmission-line/mt_transmission_line.pdf"
    text = main_path.read_text()
    files = {"gmu_project.sty": manuscript / "gmu_project.sty"}
    for name in re.findall(r"\\input\{([^}]+)\}", text):
        path = ROOT / name
        files[path.relative_to(manuscript).as_posix()] = path
    for name in re.findall(r"\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}", text):
        path = manuscript / "figures" / name
        files["figures/" + path.name] = path
    for name in re.findall(r"\\setgmulogo\{([^}]+)\}", text):
        path = ROOT / name
        files[path.relative_to(manuscript).as_posix()] = path
    for name in re.findall(r"\\proposalbibliography\{([^}]+)\}", text):
        files[name + ".bib"] = manuscript / (name + ".bib")
    for path in [main_path, *files.values()]:
        if not path.is_file():
            raise FileNotFoundError(path)
        if not built_pdf.is_file() or path.stat().st_mtime_ns > built_pdf.stat().st_mtime_ns:
            raise ValueError(f"Paper is older than {path}. Run make export to rebuild it first.")
    portable = re.sub(r"(\\includegraphics(?:\[[^]]*\])?)\{([^}]+)\}",
                      lambda match: match[1] + "{figures/" + Path(match[2]).name + "}", text)
    portable = portable.replace(r"\graphicspath{{manuscript/}{manuscript/figures/}{figures/}{./}}", r"\graphicspath{{./}}")
    portable = portable.replace("manuscript/", "")
    exports = ROOT / "exports"
    exports.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="cagniard-overleaf-") as directory:
        package = Path(directory)
        (package / "main.tex").write_text(portable)
        for name, path in files.items():
            target = package / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
        command = ["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error",
                   "-file-line-error", "-outdir=build", "main.tex"]
        completed = subprocess.run(command, cwd=package, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True)
        build = manuscript / ".build/export"
        build.mkdir(parents=True, exist_ok=True)
        (build / "overleaf-build.log").write_text(completed.stdout)
        if completed.returncode:
            raise RuntimeError(f"Overleaf compilation failed. See {build / 'overleaf-build.log'}")
        latex_log = (package / "build/main.log").read_text()
        issues = [line for line in latex_log.splitlines()
                  if re.search(r"Warning|Overfull|Underfull|undefined|^!", line)]
        if issues:
            raise ValueError("Overleaf log has warnings: " + " | ".join(issues))
        if pdf_text(package / "build/main.pdf") != pdf_text(built_pdf):
            raise ValueError("Overleaf PDF text differs from the manuscript build")
        archive = package / "mt_transmission_line_overleaf.zip"
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
            for name in sorted(["main.tex", *files]):
                bundle.write(package / name, name)
        with zipfile.ZipFile(archive) as bundle:
            if bundle.testzip() is not None:
                raise ValueError("Overleaf ZIP integrity check failed")
        shutil.copy2(archive, exports / archive.name)
        shutil.copy2(built_pdf, exports / built_pdf.name)
    record = {
        "source_files": len(files) + 1,
        "pages": len(pdf_text(built_pdf).rstrip().split("\f")),
        "independently_compiled_overleaf": True,
        "overleaf_log_warnings": 0,
        "overleaf_text_matches_manuscript": True,
        "inputs_sha256": {str(path.relative_to(ROOT)): digest(path) for path in [main_path, *files.values()]},
        "artifacts": {str(path.relative_to(ROOT)): digest(path) for path in
                      [exports / "mt_transmission_line.pdf", exports / "mt_transmission_line_overleaf.zip"]},
    }
    (exports / "export_record.json").write_text(json.dumps(record, indent=2) + "\n")
    log.info("Exported %s pages and %s Overleaf source files", record["pages"], record["source_files"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
