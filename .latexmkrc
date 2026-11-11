# latexmk configuration — used by VS Code (LaTeX Workshop) and the command line
@default_files = ('main.tex');
$pdf_mode   = 1;          # pdflatex -> PDF  (use 4 for lualatex)
$out_dir    = 'build';    # all auxiliary files and the PDF go here
$bibtex_use = 2;          # run biber when needed; clean .bbl on -C
$pdflatex   = 'pdflatex -synctex=1 -interaction=nonstopmode -file-line-error %O %S';
