"""Embed the original diagram's Times New Roman font without changing its drawing."""
from pathlib import Path
from io import BytesIO
import fitz
from fontTools import subset
from fontTools.ttLib import TTFont

HERE = Path(__file__).resolve().parent
font = TTFont('C:/Windows/Fonts/times.ttf')
options = subset.Options()
subsetter = subset.Subsetter(options=options)
chars = set()
for byte in range(256):
    try:
        chars.add(ord(bytes([byte]).decode('cp1252')))
    except UnicodeDecodeError:
        pass
subsetter.populate(unicodes=chars)
subsetter.subset(font)
buffer = BytesIO()
font.save(buffer)
data = buffer.getvalue()
doc = fitz.open(HERE/'figures/f1.pdf')
for xref, _, _, name, *_ in doc[0].get_fonts():
    assert name == 'TimesNewRomanPSMT', name
    descriptor = int(doc.xref_get_key(xref, 'FontDescriptor')[1].split()[0])
    stream = doc.get_new_xref()
    doc.update_object(stream, '<< >>')
    doc.update_stream(stream, data)
    doc.xref_set_key(stream, 'Length1', str(len(data)))
    doc.xref_set_key(descriptor, 'FontFile2', f'{stream} 0 R')
    doc.xref_set_key(descriptor, 'FontName', '/WINGAA+TimesNewRomanPSMT')
    doc.xref_set_key(xref, 'BaseFont', '/WINGAA+TimesNewRomanPSMT')
doc.save(HERE/'figures/f1-embedded.pdf', garbage=4, deflate=True)
print('Prepared f1-embedded.pdf; original drawing and text positions preserved.')
