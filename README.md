# Bachelor's thesis

LaTeX source of my bachelor's thesis at the Technical University of Denmark.

## Structure

```
main.tex                 root file — compile this
preamble/metadata.tex    title, author, supervisor, dates (edit first)
preamble/packages.tex    packages, layout, bibliography style
preamble/macros.tex      custom commands for consistent notation
frontmatter/             title page, abstract, resumé, preface, acronyms
chapters/                one file per chapter
appendices/              appendix chapters
figures/                 images and plots (prefer PDF for plots)
references.bib           bibliography (biblatex + biber)
build/                   build output incl. main.pdf (ignored by Git)
```

## Requirements

- A TeX distribution with `latexmk` and `biber`:
  - **TeX Live** (recommended on Windows — ships Perl, latexmk and biber): <https://tug.org/texlive/windows.html>
  - or **MiKTeX** (<https://miktex.org>) plus **Strawberry Perl** (<https://strawberryperl.com>), since latexmk needs Perl.
- VS Code with **LaTeX Workshop** (and optionally **LTeX+** for British-English grammar checking).

## Build

- VS Code: save any `.tex` file — LaTeX Workshop builds automatically; the PDF opens in a tab (`Ctrl+Alt+V`).
- Command line: `latexmk` (output in `build/main.pdf`); `latexmk -c` cleans auxiliary files.

## Writing conventions

- One sentence per line → clean Git diffs.
- Quantities with `siunitx`: `\qty{9.81}{\metre\per\second\squared}`.
- Cross-references with `\cref{...}`; label prefixes `ch:`, `sec:`, `fig:`, `tab:`, `eq:`.
- Every bibliography entry carries its DOI where one exists.
- Draft notes: `\todo{...}`; set `todonotes` to `[disable]` before submission.
