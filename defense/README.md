# defense/

AFIT MS Thesis Defense — Alexander Y. Brookes
Deep Learning-Based Denoising of Bit-Corrupted Aircraft Geospatial Data

## Compile

```powershell
# From ANT_CENTER_GIT/defense/
pdflatex main
biber main        # only if \cite{} is used on slides
pdflatex main
```

With LaTeX Workshop in VS Code: `Ctrl+Alt+B` (or the green play button).
Output lands in `build/main.pdf` — configure LaTeX Workshop outDir accordingly,
or just let it write to the root and add `main.pdf` to .gitignore.

## File structure

```
defense/
├── main.tex                        # root — preamble, \input calls
├── beamercolorthemeafit.sty        # AFIT navy/gold color theme
├── sections/
│   ├── 00_title.tex                # title slide
│   ├── 01_outline.tex              # table of contents
│   ├── 02_introduction.tex         # ~10 slides
│   ├── 03_background.tex           # ~8 slides
│   ├── 04_methodology.tex          # ~15 slides
│   ├── 05_experiments.tex          # ~12 slides
│   ├── 06_results.tex              # ~12 slides  ← includes dark impact slides
│   ├── 07_conclusion.tex           # ~6 slides
│   ├── 08_qa.tex                   # Q&A display slide
│   └── 09_backup.tex               # backup slides (appendix, not counted)
├── figures/                        # all images used in slides
│   └── (copy or symlink from ../figures/)
├── bibliography/
│   └── refs.bib                    # copy or symlink from thesis refs.bib
└── build/                          # gitignored, compiled output
```

## Slide count target

| Section           | Target |
|-------------------|--------|
| Title + Outline   | 2      |
| Introduction      | ~10    |
| Background        | ~8     |
| Methodology       | ~15    |
| Experiments       | ~12    |
| Results           | ~12    |
| Conclusion        | ~6     |
| Q&A               | 1      |
| **Main total**    | **~66** |
| Backup (appendix) | ~10+   |

## Impact slides (dark variant)

The `impactframe` environment switches to dark navy/cyan for high-stakes visuals.
Used sparingly in `06_results.tex`:
- Main RMSE table (CAE vs RF)
- BER vs RMSE crossover line chart

To add more impact slides, wrap content in `\begin{impactframe}{Title} ... \end{impactframe}`.

## .gitignore additions

```
build/
*.aux *.bbl *.bcf *.blg *.fdb_latexmk *.fls *.glg *.glo *.gls
*.ist *.log *.nav *.out *.run.xml *.snm *.synctex.gz *.toc *.vrb
main.pdf
```
