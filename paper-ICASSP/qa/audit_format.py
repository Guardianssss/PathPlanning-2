from pathlib import Path
import requests, re, json, hashlib, difflib
import fitz
from collections import Counter
HERE=Path(__file__).resolve().parent
BASE=HERE.parent
url='https://cmsworkshops.com/ICASSP2027/papers/paper_kit.php'
h=requests.get(url).text
t=re.sub(r'\s+',' ',re.sub('<[^>]+>',' ',h))
a=t.rfind('File Format')
print('OFFICIAL PDF REQUIREMENTS',t[a:a+4800])
links=re.findall(r'href=[\"\x27]([^\"\x27]+)',h)
print('RELEVANT LINKS',[x for x in links if any(k in x for k in ['tex','Citation','pdf'])])
comp={}
for name in ['spconf.sty','IEEEbib.bst','Template.tex']:
    remote=requests.get('https://cmsworkshops.com/ICASSP2027/papers/PaperFormat/'+name)
    local=(BASE/name).read_text(encoding='utf-8-sig')
    norm=lambda s:'\n'.join(s.replace('\r','').splitlines()).strip()
    comp[name]={'status':remote.status_code,'normalized_match':norm(local)==norm(remote.text)}
    if remote.status_code==200:
        (HERE/('official-'+name)).write_text(remote.text,encoding='utf-8')
        print(name,'DIFF','\n'.join(list(difflib.unified_diff(local.splitlines(),remote.text.splitlines()))[:45]))
doc=fitz.open(BASE/'icassp.pdf')
report={'sha256':hashlib.sha256((BASE/'icassp.pdf').read_bytes()).hexdigest(),'bytes':(BASE/'icassp.pdf').stat().st_size,'metadata':doc.metadata,'encrypted':doc.is_encrypted,'pages':len(doc),'official_file_comparison':comp}
fonts=Counter(); small=[]; pageinfo=[]
for i,p in enumerate(doc):
    lines=[l for b in p.get_text('dict')['blocks'] if 'lines' in b for l in b['lines']]
    for l in lines:
        for s in l['spans']:
            fonts[(s['font'],round(s['size'],2))]+=len(s['text'])
            if s['size']<8.9:small.append({'page':i+1,'font':s['font'],'pt':s['size'],'text':s['text']})
    bb=p.get_bboxlog()
    boxes=[v[1] for v in bb if v[0] in ['fill-text','stroke-path','fill-path','fill-image']]
    union=[min(b[0] for b in boxes),min(b[1] for b in boxes),max(b[2] for b in boxes),max(b[3] for b in boxes)]
    pageinfo.append({'page':i+1,'ink_bounds_mm':[round(x*25.4/72,3) for x in union],'links':len(p.get_links()),'images':len(p.get_images()),'annotations':len(list(p.annots() or []))})
    if i==0:
        print('FIRST PAGE LINES',json.dumps([{'text':''.join(s['text'] for s in l['spans']),'bounds_mm':[round(v*25.4/72,2) for v in l['bbox']],'baseline_mm':round(l['spans'][0]['origin'][1]*25.4/72,2)} for l in lines if l['bbox'][0]<310],ensure_ascii=False))
report['page_details']=pageinfo
report['font_usage']=[{'font':k[0],'pdf_pt':k[1],'characters':v} for k,v in fonts.items()]
report['small_spans']=small
report['fonts_embedded']=all(doc.extract_font(f[0])[3] for p in doc for f in p.get_fonts(full=True))
report['fonts_embedded']=bool(report['fonts_embedded'])
(HERE/'format-audit-measurements.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print('MEASUREMENTS',json.dumps({k:v for k,v in report.items() if k!='small_spans'},indent=2))
print('SMALL SPANS SAMPLE',small[:25])
