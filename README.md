# Revisiting magnetotelluric theory: layered induction and geoelectric fields

Code, data, and LaTeX source for a paper by Dennies Bor (George Mason University).

The paper derives the magnetotelluric (MT) impedance of a layered Earth from
Maxwell's equations and shows that the same equations describe a transmission
line. It then tests three steps that turn a magnetic storm record into an
estimate of the electric field in the ground:

1. Replacing a measured MT tensor by a layered model fitted to it, at 1616 US
   survey sites.
2. Estimating the magnetic field at a place with no observatory, by withholding
   each observatory during the storm of 10 and 11 May 2024 and rebuilding its
   record from the others.
3. Estimating the ground response where no MT site exists, by interpolating
   conductivity between sites (kriging) and testing it at sites left out.

## How this was made

This is an example of a research project carried out end to end with AI
assistance. The author chose the questions, the data, and the tests, and
checked the results. Two AI coding agents, Claude (Anthropic) and Codex
(OpenAI), wrote and tested the code, drew the figures, drafted and edited the
text, and reviewed changes. The schematic in the first figure was
made with an image generator. The paper discloses this in its section on the
use of generative AI.

Because much of the text and code was written by AI, the project relies on
automatic checks rather than on anyone's reading of a result:

- No number is typed into the paper. Every number comes from a script and is
  inserted into the text when the paper is compiled.
- Comparative statements in the text, such as one error being larger than
  another, are also checked by a script. If new data make such a statement
  false, the build stops until the sentence is changed.
- The core calculation is checked against exact formulas and against an
  independent package, bezpy.
- Every table, and every figure except the schematic, is produced by code.

## Building the paper

You need [pixi](https://pixi.sh), a LaTeX installation with `latexmk` (TeX
Live 2023 was used), and `pdftotext` and `pdfunite` from Poppler. pixi installs
Python and the exact package versions listed in `uv.lock`.

```bash
git clone https://github.com/denniesbor/cagniard.git
cd cagniard
pixi install --locked
pixi run test     # run the tests
pixi run paper    # build the PDF
pixi run export   # build a zip for Overleaf
```

`pixi run paper` does five things in order, and stops at the first failure:

1. Runs the numerical checks of the implementation and writes their table.
2. Writes every number quoted in the text, and the result tables, from the
   files in `data/`, and checks the comparative statements.
3. Writes the table of symbols and checks the notation.
4. Draws all figures.
5. Compiles `manuscript/mt_transmission_line.tex` with
   `latexmk -pdf -halt-on-error`.

The PDF is written to `manuscript/.build/mt-transmission-line/`.

`pixi run export` then copies the source, figures, tables, style, and
bibliography into one folder, compiles that folder on its own, and fails if the
log shows any LaTeX warning, missing reference, or badly set line, or if its
text differs from the main build. The PDF
and the Overleaf zip go to `exports/`.

## Rerunning the analysis

The paper builds from the results saved in `data/` and
`scripts/conductivity_kriging/results/`. Rerunning the analysis needs two
datasets that are not included here:

- MT transfer functions (EMTF XML files) for the 1616 sites, from the
  EarthScope repository. `data/emtf_provenance.json` lists every file used and
  its checksum.
- One minute magnetic records (IAGA-2002 files) for 10 and 11 May 2024, from
  the United States Geological Survey and the Geological Survey of Canada.

Put them, or links to them, in `external/`, which git ignores:

```text
external/EMTF/          station list and the EarthScope download folders
external/geomag_data/   2024/<station>/<daily files>
```

Or set `MT_TL_EMTF_INVENTORY_ROOT`, `MT_TL_EMTF_ROOT`, and `MT_TL_GEOMAG_ROOT`
to where they are.

| Command | What it computes |
| --- | --- |
| `pixi run study` | Layered fits and the change in the electric field at each MT site |
| `pixi run source-study` | Rebuilding each withheld observatory record |
| `pixi run budget-study` | Both errors passed through the same measured tensors |
| `pixi run audits` | Data selection counts and checks on the input files |
| `pixi run kriging-study` | Conductivity fits, interpolation, and tests at withheld sites |
| `pixi run kriging-sensitivity` | The interpolation under other settings, and two simpler predictors |

## Layout

| Folder | Contents |
| --- | --- |
| `src/mt_tl/` | The physics code |
| `scripts/` | Programs that run the analysis, write the numbers, and draw the figures |
| `scripts/conductivity_kriging/` | The conductivity interpolation study |
| `data/` | Saved results used to build the paper |
| `tests/` | Tests |
| `manuscript/` | LaTeX source, bibliography, generated tables and figures |

## Citation and license

Citation details are in [`CITATION.cff`](CITATION.cff). The code is released
under the MIT license in [`LICENSE`](LICENSE). The manuscript text, figures,
and results in `manuscript/` and `data/` are released under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Acknowledgements

The author thanks Robert Weigel for discussions of electromagnetic induction and
its transmission line representation.
