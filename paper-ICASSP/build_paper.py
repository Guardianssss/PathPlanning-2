"""Build the ICASSP manuscript using the unmodified supplied style files."""
from pathlib import Path
import subprocess
import shutil

HERE=Path(__file__).resolve().parent
for command in [
    ['pdflatex','-interaction=nonstopmode','-halt-on-error','-file-line-error','icassp.tex'],
    ['bibtex','icassp'],
    ['pdflatex','-interaction=nonstopmode','-halt-on-error','-file-line-error','icassp.tex'],
    ['pdflatex','-interaction=nonstopmode','-halt-on-error','-file-line-error','icassp.tex'],
]:
    result=subprocess.run(command,cwd=HERE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    print(command[0],result.returncode,flush=True)
    if result.returncode:
        print(result.stdout.decode(errors='replace')[-4000:])
        raise SystemExit(result.returncode)
print('Built',HERE/'icassp.pdf')
shutil.copy2(HERE/'icassp.pdf', HERE/'gao.pdf')
print('Submission copy', HERE/'gao.pdf')
