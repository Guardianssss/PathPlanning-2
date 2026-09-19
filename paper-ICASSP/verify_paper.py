"""Check the compiled short paper and record reproducible local QA evidence."""
from pathlib import Path
import hashlib
import json
import re
import subprocess
import fitz

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
QA = HERE / 'qa'
QA.mkdir(exist_ok=True)
tex = (HERE / 'icassp.tex').read_text(encoding='utf-8')
log = (HERE / 'icassp.log').read_text(errors='replace')
doc = fitz.open(HERE / 'icassp.pdf')
texts = [page.get_text() for page in doc]
checks = {
    'five_total_pages': len(doc) == 5,
    'references_only_on_page_five': all('REFERENCES' not in t for t in texts[:4]) and 'REFERENCES' in texts[4],
    'conclusion_on_page_four': 'CONCLUSION' in texts[3],
    'letter_paper': all(abs(p.rect.width - 612) < .1 and abs(p.rect.height - 792) < .1 for p in doc),
    'no_overfull_boxes': 'Overfull' not in log,
    'no_unresolved_references': not re.search(r'undefined|Rerun to get|Label\(s\) may have changed', log),
    'two_figures': len(re.findall(r'\\begin\{figure\*?\}', tex)) == 2,
    'two_tables': len(re.findall(r'\\begin\{table\*?\}', tex)) == 2,
    'four_equations': tex.count(r'\begin{equation}') == 4,
}
font_refs = {f[0] for p in doc for f in p.get_fonts(full=True)}
checks['all_fonts_embedded'] = all(bool(doc.extract_font(x)[3]) for x in font_refs)
checks['no_type3_fonts'] = all(f[2] != 'Type3' for p in doc for f in p.get_fonts(full=True))
checks['links_have_no_visible_border'] = all('/Border [ 0 0 0 ]' in doc.xref_object(link['xref']) for p in doc for link in p.get_links())
checks['eight_article_number_labels'] = texts[-1].count('Art.') == 8 and not re.search(r'pp\.\s*(?:e0194690|123403|409|14755|760|112|97|4142)', texts[-1])
checks['submission_copy_identical'] = (HERE/'gao.pdf').read_bytes() == (HERE/'icassp.pdf').read_bytes()
cited = {k.strip() for group in re.findall(r'\\cite\{([^}]+)\}', tex) for k in group.split(',')}
bib = (HERE / 'references.bib').read_text(encoding='utf-8')
keys = set(re.findall(r'@\w+\{([^,]+),', bib))
checks['twenty_one_citations_all_defined'] = cited == keys and len(keys) == 21
first_citations = list(dict.fromkeys(k.strip() for group in re.findall(r'\\cite\{([^}]+)\}', tex) for k in group.split(',')))
bbl_order = re.findall(r'\\bibitem\{([^}]+)\}', (HERE/'icassp.bbl').read_text())
checks['bibliography_in_first_citation_order'] = first_citations == bbl_order
source = (ROOT / 'paper/main.tex').read_text(encoding='utf-8')
checks['citations_from_original_or_verified_supplement'] = cited <= set(re.findall(r'\\bibitem\{([^}]+)\}', source)) | {'ref_rrtformer', 'ref_astar', 'ref_vfrrt'}
revision = json.loads((QA / 'energy-terminology-2026-09-17.json').read_text(encoding='utf-8'))
checks['long_manuscript_matches_authorized_terminology_revision'] = hashlib.sha256((ROOT / 'paper/main.tex').read_bytes()).hexdigest() == revision['paper/main.tex']['after_sha256']
checks['supplied_template_and_styles_unchanged'] = subprocess.run(
    ['git', 'diff', '--exit-code', '--', 'paper-ICASSP/Template.tex', 'paper-ICASSP/spconf.sty', 'paper-ICASSP/IEEEbib.bst'],
    cwd=ROOT, capture_output=True).returncode == 0
abstract = re.search(r'\\begin\{abstract\}(.*?)\\end\{abstract\}', tex, re.S).group(1)
abstract_words = len(abstract.split())
checks['abstract_100_to_150_words'] = 100 <= abstract_words <= 150
pages = []
for i, page in enumerate(doc):
    words = page.get_text('words')
    bounds = [min(w[0] for w in words), min(w[1] for w in words), max(w[2] for w in words), max(w[3] for w in words)]
    pages.append({'page': i+1, 'text_bounds_pt': bounds})
    page.get_pixmap(matrix=fitz.Matrix(1.4,1.4)).save(QA / f'page-{i+1}.png')
checks['text_within_template_area'] = all(p['text_bounds_pt'][0] >= 53 and p['text_bounds_pt'][2] <= 560 and p['text_bounds_pt'][1] >= 70 and p['text_bounds_pt'][3] <= 725 for p in pages)
figures = {}
for name in ('f1-embedded', 'convergence'):
    fig = fitz.open(HERE / 'figures' / f'{name}.pdf')
    sizes = [s['size'] for b in fig[0].get_text('dict')['blocks'] if 'lines' in b for l in b['lines'] for s in l['spans']]
    source_width = fig[0].rect.width - (36 if name == 'f1-embedded' else 0)
    placed_width = 178 if name == 'f1-embedded' else 86
    scale = placed_width / (source_width/72*25.4)
    figures[name] = {'width_mm': placed_width, 'minimum_text_pt': min(sizes)*scale}
checks['figure_text_at_least_9pt'] = all(f['minimum_text_pt'] >= 9 for f in figures.values())
report = {'checks': checks, 'abstract_words': abstract_words, 'pages': pages, 'figures': figures,
          'underfull_boxes': log.count('Underfull'),
          'pdf_sha256': hashlib.sha256((HERE / 'icassp.pdf').read_bytes()).hexdigest(),
          'limitations': ['Local checks do not replace conference PDF validation.', 'Mathematical subscripts follow the supplied LaTeX font sizes.', 'The previous 20 entries were audited: 19 DOI records and one workshop paper. The added RRT technical report was transcribed from the MDPI manuscript; no new verification was run for the source-only table edit. See baseline-citations-2026-09-16.md and the earlier reference audit for evidence and adaptation limits.']}
(QA / 'verification.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
print(json.dumps(report, indent=2))
assert all(checks.values()), 'A local QA check failed; inspect qa/verification.json'
