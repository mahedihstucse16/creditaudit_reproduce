"""Collects the Elsevier submission files into one folder and one zip.

Layout follows what the submission system asks for: the LaTeX source with its
class file and figures, each figure as its own file, highlights in a file whose
name contains "highlights", the graphical abstract, the supplement, and the
working files the authors need (reference verification sheet, quality report).
"""
import glob, os, shutil, zipfile
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'out')
SUB = os.path.join(HERE, 'submission')
if os.path.exists(SUB):
    shutil.rmtree(SUB)
for d in ('1_manuscript_source/figures/supp', '2_figures', '3_supplementary/figures/supp', '4_for_the_authors'):
    os.makedirs(os.path.join(SUB, d), exist_ok=True)
src = os.path.join(SUB, '1_manuscript_source')
for f in ('manuscript.tex', 'elsarticle.cls', 'manuscript.pdf'):
    shutil.copy(os.path.join(OUT, f), src)
for f in glob.glob(os.path.join(HERE, 'figures', 'Figure_[0-9].pdf')):
    shutil.copy(f, os.path.join(src, 'figures'))
    shutil.copy(f, os.path.join(SUB, '2_figures'))
for f in ('Graphical_abstract.tiff', 'Graphical_abstract.pdf'):
    shutil.copy(os.path.join(HERE, 'figures', f), os.path.join(SUB, '2_figures'))
shutil.copy(os.path.join(HERE, 'figures', 'Graphical_abstract.pdf'), os.path.join(src, 'figures'))
shutil.copy(os.path.join(OUT, 'highlights.txt'), os.path.join(SUB, 'highlights.txt'))
for f in ('supplementary.pdf', 'supplementary.tex'):
    shutil.copy(os.path.join(OUT, f), os.path.join(SUB, '3_supplementary'))
for f in glob.glob(os.path.join(HERE, 'figures', 'supp', '*.pdf')):
    shutil.copy(f, os.path.join(src, 'figures', 'supp'))
    shutil.copy(f, os.path.join(SUB, '3_supplementary', 'figures', 'supp'))
# one self-contained project for an online LaTeX editor (TeXPage, Overleaf): both documents, shared figures
ed = '/mnt/user-data/outputs/MLWA_latex_project.zip'
if os.path.exists(ed):
    os.remove(ed)
with zipfile.ZipFile(ed, 'w', zipfile.ZIP_DEFLATED) as zz:
    # only manuscript.tex at the top level, so the editor takes it as the main document
    zz.write(os.path.join(OUT, 'manuscript.tex'), 'main.tex')       # editors open main.tex by default
    zz.write(os.path.join(OUT, 'elsarticle.cls'), 'elsarticle.cls')
    zz.writestr('latexmkrc', '$pdf_mode = 1;   # compile with pdfLaTeX\n')
    zz.writestr('README.txt', 'Main document: main.tex (the manuscript). Compiler: pdfLaTeX.\n'
                'Supplement: supplementary/supplementary.tex (set it as the main document to build it).\n'
                'No BibTeX run is needed; the references are inside the .tex files.\n')
    for f in sorted(glob.glob(os.path.join(src, 'figures', '*.pdf'))):
        zz.write(f, os.path.relpath(f, src))
    # the supplement in its own folder, self-contained
    zz.write(os.path.join(OUT, 'supplementary.tex'), 'supplementary/supplementary.tex')
    for f in sorted(glob.glob(os.path.join(src, 'figures', 'supp', '*.pdf'))):
        zz.write(f, 'supplementary/figures/supp/' + os.path.basename(f))
print(f'online-editor project -> {ed}')
for f in ('reference_verification.csv', 'quality_report.md', 'tokens.json', 'length_estimate.pdf'):
    if os.path.exists(os.path.join(OUT, f)):
        shutil.copy(os.path.join(OUT, f), os.path.join(SUB, '4_for_the_authors'))
z = '/mnt/user-data/outputs/MLWA_submission.zip'
if os.path.exists(z):
    os.remove(z)
with zipfile.ZipFile(z, 'w', zipfile.ZIP_DEFLATED) as zz:
    for f in sorted(glob.glob(os.path.join(SUB, '**', '*'), recursive=True)):
        if os.path.isfile(f):
            zz.write(f, os.path.relpath(f, SUB))
print(f'{len(zipfile.ZipFile(z).namelist())} files -> {z} ({os.path.getsize(z) // 1024} KB)')
