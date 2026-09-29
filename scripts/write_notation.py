#!/usr/bin/env python3
"""
Role: Generate the symbol table and check the notation and prose of the manuscript.
Description: Reads manuscript/notation.json, refuses a symbol allocated to two
meanings, rejects reserved patterns and prose semicolons in the manuscript and
figure code, and writes manuscript/tables/symbols_and_units.tex. With --check
it verifies that the table is current instead of writing it.
Author: Dennies Bor
"""
from __future__ import annotations
import argparse
import ast
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'manuscript/notation.json'


def validate(catalogue):
    if catalogue['schema'] != 1:
        raise ValueError('Unsupported notation catalogue schema')
    allocated = {}
    for entry in catalogue['entries'] + catalogue['reserved']:
        for field in ('tokens', 'symbol', 'meaning', 'si_unit', 'convention'):
            if not entry.get(field):
                raise ValueError(f'Missing {field} in notation entry {entry}')
        for token in entry['tokens']:
            if token in allocated:
                raise ValueError(f'Symbol {token} allocated to both {allocated[token]} and {entry["meaning"]}')
            allocated[token] = entry['meaning']


def check_sources():
    paths = [ROOT/'manuscript/mt_transmission_line.tex', ROOT/'scripts/make_response_figures.py']
    patterns = {
        r'(?<![A-Za-z\\])G\s*(?:\(|=|/|\$)': 'G is reserved for conductance. Use Z/mu_0 for the response',
        r'\b(?:A_n|B_n|D_n|U_n)\b': 'use directional E amplitudes for the layer solution',
        r'\ba\\mathcal\{[EH]\}': 'source multiplier is alpha. a denotes asymmetry',
        r'\b[AB]\\,?\\ee': 'use directional E amplitudes for the uniform solution',
    }
    for path in paths:
        for number, line in enumerate(path.read_text().splitlines(), 1):
            for pattern, explanation in patterns.items():
                if re.search(pattern, line):
                    raise ValueError(f'{path.relative_to(ROOT)}:{number}: {explanation}')



def check_figure_terms(text, source):
    pattern = r"\b(?:apparent[-\u2010\u2011]resistivity|scalar[-\u2010\u2011]response|full[-\u2010\u2011]tensor)\b"
    if re.search(pattern, text, re.IGNORECASE):
        raise ValueError(f'{source}: Remove the hyphen and identify the quantity being compared.')


def check_prose_text(text, source):
    """Reject prose semicolons and phrases that were removed from the text.

    TeX math spacing (backslash-semicolon) is not printed punctuation. The
    check is a guard against regressions and does not assess all prose.
    """
    check_figure_terms(text, source)
    boilerplate = (
        'component subscripts identify',
        'component and layer subscripts retain',
        'the symbols below retain',
        'describe complementary aspects',
        'describe complementary properties',
        'linked descriptions of the same',
        'provide a common account',
    )
    for number, line in enumerate(text.splitlines(), 1):
        if line.lstrip().startswith('%'):
            continue
        if re.search(r'(?<!\\);', line):
            raise ValueError(f'{source}:{number}: Replace the prose semicolon with a direct sentence.')
        normal = ' '.join(line.lower().split())
        if any(phrase in normal for phrase in boilerplate):
            raise ValueError(f'{source}:{number}: Remove generic narration or state the definition directly.')


def check_prose(catalogue):
    check_figure_sources()
    for name in ('manuscript/mt_transmission_line.tex',):
        check_prose_text((ROOT/name).read_text(), name)
    for row in catalogue['entries'] + catalogue['reserved']:
        for field in ('meaning', 'si_unit', 'convention'):
            check_prose_text(row[field], f'notation.json {row["symbol"]} {field}')
    for text in catalogue['conventions']:
        check_prose_text(text, 'notation.json conventions')
    # Read caption literals without importing or executing the figure builder.
    path = ROOT/'scripts/make_response_figures.py'
    for node in ast.walk(ast.parse(path.read_text())):
        if not isinstance(node, ast.Assign):
            continue
        names = [target.id for target in node.targets if isinstance(target, ast.Name)]
        if 'CAPTIONS' in names:
            for heading, caption in ast.literal_eval(node.value):
                check_prose_text(caption, f'{path.name}: {heading}')
        elif 'caption' in names and isinstance(node.value, ast.Constant):
            check_prose_text(node.value.value, f'{path.name}:{node.lineno}')

def check_figure_sources():
    names = ('src/mt_tl/figures.py', 'src/mt_tl/figures_emtf.py',
             'scripts/conductivity_kriging/reporting.py',
             'scripts/conductivity_kriging/regional_reporting.py',
             'scripts/conductivity_kriging/profile_figures.py')
    for name in names:
        for node in ast.walk(ast.parse((ROOT/name).read_text())):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                check_figure_terms(node.value, f'{name}:{node.lineno}')


def latex(catalogue):
    lines = [r'\begingroup',r'\small',r'\setlength{\tabcolsep}{5pt}',r'\renewcommand{\arraystretch}{1.12}',r'\begin{longtable}{@{}p{0.25\textwidth}p{0.17\textwidth}p{\dimexpr0.58\textwidth-4\tabcolsep\relax}@{}}',r'\caption{Symbols and SI units.}\label{tab:symbols}\\',r'\toprule',r'Symbol & SI unit & Meaning and convention \\',r'\midrule',r'\endfirsthead',r'\multicolumn{3}{l}{\tablename~\thetable{} (continued)}\\',r'\toprule',r'Symbol & SI unit & Meaning and convention \\',r'\midrule',r'\endhead',r'\midrule',r'\multicolumn{3}{r}{Continued on next page}\\',r'\endfoot',r'\bottomrule',r'\endlastfoot']
    group = None
    for row in catalogue['entries']:
        if row['group'] != group:
            group = row['group']
            lines.append(r'\multicolumn{3}{@{}l}{\textbf{'+group+r'}}\\*')
        lines.append('$'+row['symbol']+'$ & $'+row['si_unit']+'$ & '+row['meaning']+'. '+row['convention']+r' \\')
    lines += [r'\end{longtable}',r'\endgroup']
    return '\n'.join(lines)+'\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true',help='Check generated catalogues without writing files')
    args = parser.parse_args()
    catalogue = json.loads(SOURCE.read_text())
    validate(catalogue)
    check_sources()
    check_prose(catalogue)
    outputs = {ROOT/'manuscript/tables/symbols_and_units.tex':latex(catalogue)}
    for path, content in outputs.items():
        if args.check:
            if not path.exists() or path.read_text()!=content:
                raise ValueError(f'{path.relative_to(ROOT)} is stale. Run make notation')
        else:
            path.write_text(content)
    print(f'Notation: {len(catalogue["entries"])} families, {len(catalogue["reserved"])} reserved symbols. Notation and prose checks passed.')


if __name__ == '__main__':
    main()
