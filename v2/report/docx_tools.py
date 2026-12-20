"""Small python-docx helpers that reproduce the course form's typography
(Malgun Gothic, 9 pt body, single line spacing, no space before/after paragraphs)."""
import re
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, Inches, RGBColor

FONT = '맑은 고딕'
TOKEN = re.compile(r'(\*\*.+?\*\*|\^\{.+?\}|~\{.+?\})')


def new_document(form_path):
    doc = Document(form_path)                       # inherit page size, margins and styles from the form
    body = doc.element.body
    for el in list(body):
        if el.tag != qn('w:sectPr'): body.remove(el)
    return doc


def _style(run, size, bold=False, italic=False, color=None):
    run.font.name = FONT; run.font.size = Pt(size); run.font.bold = bold; run.font.italic = italic
    fonts = run._r.get_or_add_rPr().get_or_add_rFonts()
    for k in ('ascii', 'hAnsi', 'eastAsia', 'cs'): fonts.set(qn('w:' + k), FONT)
    if color: run.font.color.rgb = RGBColor.from_string(color)


def para(doc_or_cell, text='', size=9, bold=False, align=WD_ALIGN_PARAGRAPH.JUSTIFY, color=None, keep_next=False, first=None):
    """Add a paragraph.  Inline markup: **bold**, ^{superscript}, ~{subscript}."""
    p = first if first is not None else doc_or_cell.add_paragraph()
    f = p.paragraph_format; f.space_before = Pt(0); f.space_after = Pt(0); f.line_spacing = 1.0; f.keep_with_next = keep_next
    p.alignment = align
    for tok in TOKEN.split(text):
        if not tok: continue
        if tok.startswith('**'): _style(p.add_run(tok[2:-2]), size, True, color=color)
        elif tok.startswith('^{'): r = p.add_run(tok[2:-1]); _style(r, size, bold, color=color); r.font.superscript = True
        elif tok.startswith('~{'): r = p.add_run(tok[2:-1]); _style(r, size, bold, color=color); r.font.subscript = True
        else: _style(p.add_run(tok), size, bold, color=color)
    return p


def heading(doc, text): return para(doc, text, size=12, bold=True, align=WD_ALIGN_PARAGRAPH.LEFT, keep_next=True)
def subheading(doc, text): return para(doc, text, size=9, bold=True, align=WD_ALIGN_PARAGRAPH.LEFT, keep_next=True)
def caption(doc, text, keep_next=False): return para(doc, text, size=9, align=WD_ALIGN_PARAGRAPH.JUSTIFY, keep_next=keep_next)


def figure(doc, paths, width_in, gap=False):
    p = doc.add_paragraph(); f = p.paragraph_format; f.space_before = Pt(0); f.space_after = Pt(0); f.line_spacing = 1.0; f.keep_with_next = True
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for i, path in enumerate([paths] if isinstance(paths, (str, bytes)) or hasattr(paths, 'name') else paths):
        if i and gap: _style(p.add_run(' '), 4)
        p.add_run().add_picture(str(path), width=Inches(width_in))
    return p


def _cell_margins(table, top=10, bottom=10, left=50, right=50):
    pr = table._tbl.tblPr; mar = OxmlElement('w:tblCellMar')
    for k, v in (('top', top), ('left', left), ('bottom', bottom), ('right', right)):
        e = OxmlElement('w:' + k); e.set(qn('w:w'), str(v)); e.set(qn('w:type'), 'dxa'); mar.append(e)
    pr.append(mar)


def _borders(cell, top=None, bottom=None):
    pr = cell._tc.get_or_add_tcPr(); b = OxmlElement('w:tcBorders')
    for side, sz in (('top', top), ('bottom', bottom)):
        e = OxmlElement('w:' + side)
        if sz: e.set(qn('w:val'), 'single'); e.set(qn('w:sz'), str(sz)); e.set(qn('w:color'), '000000')
        else: e.set(qn('w:val'), 'nil')
        b.append(e)
    for side in ('left', 'right', 'insideH', 'insideV'):
        e = OxmlElement('w:' + side); e.set(qn('w:val'), 'nil'); b.append(e)
    pr.append(b)


def table(doc, rows, widths_in, header_rows=1, size=9, align=None, bold_rows=(), rules=()):
    """Booktabs-style table: rules above/below the header and below the last row (+ optional rows in `rules`)."""
    t = doc.add_table(rows=len(rows), cols=len(rows[0])); t.alignment = WD_TABLE_ALIGNMENT.CENTER; t.autofit = False
    _cell_margins(t)
    lay = OxmlElement('w:tblLayout'); lay.set(qn('w:type'), 'fixed'); t._tbl.tblPr.append(lay)      # fixed layout so the widths are honoured
    for g, w in zip(t._tbl.tblGrid.findall(qn('w:gridCol')), widths_in): g.set(qn('w:w'), str(int(w * 1440)))
    tw = OxmlElement('w:tblW'); tw.set(qn('w:w'), str(int(sum(widths_in) * 1440))); tw.set(qn('w:type'), 'dxa'); t._tbl.tblPr.append(tw)
    for i, row in enumerate(rows):
        for j, text in enumerate(row):
            c = t.cell(i, j); c.width = Inches(widths_in[j])
            a = (align[j] if align else 'l'); al = {'l': WD_ALIGN_PARAGRAPH.LEFT, 'c': WD_ALIGN_PARAGRAPH.CENTER, 'r': WD_ALIGN_PARAGRAPH.RIGHT}[a]
            para(c, str(text), size=size, bold=(i < header_rows or i in bold_rows), align=al if i >= header_rows or a == 'l' else WD_ALIGN_PARAGRAPH.CENTER, first=c.paragraphs[0])
            _borders(c, top=8 if i == 0 else None, bottom=(4 if i == header_rows - 1 or i in rules else (8 if i == len(rows) - 1 else None)))
    return t


def page_break(doc):
    p = doc.add_paragraph(); p.paragraph_format.space_after = Pt(0); p.add_run().add_break(WD_BREAK.PAGE); return p


# ---------------------------------------------------------------- footnote (python-docx has no API for it)
W_NS = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'


def footnote_ref(paragraph, size=10):
    """Put the reference mark for footnote 1 at the end of the paragraph."""
    r = paragraph.add_run(); _style(r, size); rpr = r._r.get_or_add_rPr()
    va = OxmlElement('w:vertAlign'); va.set(qn('w:val'), 'superscript'); rpr.append(va)
    ref = OxmlElement('w:footnoteReference'); ref.set(qn('w:id'), '1'); r._r.append(ref)


def write_footnote(path, text, size=8):
    """Add word/footnotes.xml holding footnote 1 to a saved document."""
    import shutil, zipfile
    from xml.sax.saxutils import escape
    rpr = (f'<w:rPr><w:rFonts w:ascii="{FONT}" w:hAnsi="{FONT}" w:eastAsia="{FONT}" w:cs="{FONT}"/>'
           f'<w:sz w:val="{size * 2}"/><w:szCs w:val="{size * 2}"/>%s</w:rPr>')
    SUP = '<w:vertAlign w:val="superscript"/>'
    ppr = '<w:pPr><w:spacing w:before="0" w:after="0" w:line="240" w:lineRule="auto"/></w:pPr>'
    xml = (f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:footnotes xmlns:w="{W_NS}">'
           f'<w:footnote w:type="separator" w:id="-1"><w:p>{ppr}<w:r><w:separator/></w:r></w:p></w:footnote>'
           f'<w:footnote w:type="continuationSeparator" w:id="0"><w:p>{ppr}<w:r><w:continuationSeparator/></w:r></w:p></w:footnote>'
           f'<w:footnote w:id="1"><w:p>{ppr}<w:r>{rpr % SUP}<w:footnoteRef/></w:r>'
           f'<w:r>{rpr % ""}<w:t xml:space="preserve"> {escape(text)}</w:t></w:r></w:p></w:footnote></w:footnotes>')
    tmp = str(path) + '.tmp'
    with zipfile.ZipFile(path) as src, zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED) as dst:
        for item in src.infolist():
            if item.is_dir() or item.filename == 'word/footnotes.xml': continue
            data = src.read(item.filename)
            if item.filename == '[Content_Types].xml' and b'footnotes+xml' not in data:
                data = data.replace(b'</Types>', b'<Override PartName="/word/footnotes.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.footnotes+xml"/></Types>')
            if item.filename == 'word/_rels/document.xml.rels' and b'relationships/footnotes' not in data:
                data = data.replace(b'</Relationships>', b'<Relationship Id="rIdFootnotes1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/footnotes" Target="footnotes.xml"/></Relationships>')
            dst.writestr(item.filename, data)
        dst.writestr('word/footnotes.xml', xml)
    shutil.move(tmp, path)


def background_picture(paragraph, path, width_in, x_in, y_in):
    """Anchor a picture behind the text at a fixed position on the page (it takes no space in the layout)."""
    from docx.oxml import parse_xml
    run = paragraph.add_run(); run.add_picture(str(path), width=Inches(width_in))
    inline = run._r.find('.//' + qn('wp:inline'))
    cx, cy = inline.find(qn('wp:extent')).get('cx'), inline.find(qn('wp:extent')).get('cy')
    wp = 'http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing'
    anchor = parse_xml(
        f'<wp:anchor xmlns:wp="{wp}" distT="0" distB="0" distL="0" distR="0" simplePos="0" relativeHeight="0" '
        f'behindDoc="1" locked="0" layoutInCell="1" allowOverlap="1"><wp:simplePos x="0" y="0"/>'
        f'<wp:positionH relativeFrom="page"><wp:posOffset>{int(Inches(x_in))}</wp:posOffset></wp:positionH>'
        f'<wp:positionV relativeFrom="page"><wp:posOffset>{int(Inches(y_in))}</wp:posOffset></wp:positionV>'
        f'<wp:extent cx="{cx}" cy="{cy}"/><wp:effectExtent l="0" t="0" r="0" b="0"/><wp:wrapNone/></wp:anchor>')
    for child in list(inline):
        if child.tag != qn('wp:extent'): anchor.append(child)
    inline.getparent().replace(inline, anchor)
