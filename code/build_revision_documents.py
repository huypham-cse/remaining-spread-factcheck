"""Compile revised PDFs in an isolated build directory; promote only after visual QA."""
import argparse
import json
import re
import shutil
import subprocess
from pathlib import Path
from pypdf import PdfReader

ROOT=Path(__file__).resolve().parents[2]
MAN=ROOT/'manuscript'
BUILD=MAN/'build-20261105'


def run(command,label):
    p=subprocess.run(command,cwd=MAN,capture_output=True,text=True,encoding='utf-8',errors='replace')
    (BUILD/(label+'.txt')).write_text(p.stdout+'\n'+p.stderr,encoding='utf-8')
    if p.returncode:
        print(p.stdout[-5000:]);raise RuntimeError('Document command failed: '+label)
    print(label,'passed',flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--document',choices=['main','supplement','both'],default='both');args=parser.parse_args()
    BUILD.mkdir(exist_ok=True);report={}
    for name in (['main','supplement'] if args.document=='both' else [args.document]):
        latex=['pdflatex','-enable-installer','-interaction=nonstopmode','-halt-on-error','-output-directory='+BUILD.name,name+'.tex']
        run(latex,name+'-pass1');run(['bibtex',BUILD.name+'/'+name],name+'-bibtex')
        # TeX resolves an existing source-directory jobname.bbl before the output
        # directory on this MiKTeX setup. Promote the newly generated bibliography
        # before subsequent passes so a received stale .bbl cannot mask new cites.
        shutil.copy2(BUILD/(name+'.bbl'),MAN/(name+'.bbl'))
        run(latex,name+'-pass2');run(latex,name+'-pass3')
        log=(BUILD/(name+'.log')).read_text(encoding='utf-8',errors='replace')
        if re.search(r'There were undefined (references|citations)',log):raise RuntimeError('Unresolved references: '+name)
        reader=PdfReader(BUILD/(name+'.pdf'))
        report[name]={'pages':len(reader.pages),'overfull_hbox_points':re.findall(r'Overfull \\hbox \(([0-9.]+)pt',log),
                      'overfull_vbox_points':re.findall(r'Overfull \\vbox \(([0-9.]+)pt',log),
                      'acmart_version':re.findall(r'Document Class: acmart ([^\n]+)',log),
                      'page_text_headings':[[h for h in ['INTRODUCTION','MODEL','DATA AND IDENTIFICATION','RESULTS','LIMITATIONS AND CONCLUSION','ETHICAL CONSIDERATIONS','REFERENCES'] if h in page.extract_text().upper()] for page in reader.pages]}
    (BUILD/'build-report.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
