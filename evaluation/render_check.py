"""Inspect artifact formats, image resolution, embedded fonts and computed labels."""
from pathlib import Path
import xml.etree.ElementTree as ET
import pymupdf
from PIL import Image
from hashlib import sha256
import json

base=Path(__file__).resolve().parents[1]
root=base/'output'
for tag,ht in [('fig1_effects',4.08),('fig2_drivers',3.04),('fig3_screening',3.08)]:
    path=root/'figures'/tag
    with Image.open(path.with_suffix('.png')) as im:
        assert all(abs(a-600)<.05 for a in im.info['dpi'])
        assert im.size==(3990,round(600*ht))
        im.verify()
    with pymupdf.open(path.with_suffix('.pdf')) as pdf:
        assert len(pdf)==1
        fonts=pdf[0].get_fonts()
        assert fonts and all(pdf.extract_font(x[0])[3] for x in fonts)
        assert pdf[0].get_drawings() and not pdf[0].get_images()
        for x,y,r,b,*_ in pdf[0].get_text('words'):
            assert min(x,y)>=0 and r<=pdf[0].rect.width and b<=pdf[0].rect.height
    xml=ET.parse(path.with_suffix('.svg'))
    assert xml.findall('.//{*}text') and xml.findall('.//{*}path')
    print('PASS',tag,'vector PDF, editable SVG, 600 dpi PNG')
refs=json.loads((base/'configs/render.json').read_text())
for name,digest in refs.items():
    f=root/name
    if f.suffix=='.png':
        with Image.open(f) as im: data=im.tobytes()
    else:
        data=f.read_bytes().replace(b'\r\n',b'\n')
    assert sha256(data).hexdigest()==digest, name+' differs from reference rendering'
print('PASS seven tables and three pixel comparisons')
