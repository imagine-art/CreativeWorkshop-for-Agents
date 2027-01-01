"""Create small synthetic, tagged PDF fixtures for the structural audit."""
import argparse
from pathlib import Path
import pikepdf
from pikepdf import Array, Dictionary, Name, String


def make(path, *, fixed=False):
    with pikepdf.new() as pdf:
        pages = [pdf.add_blank_page(page_size=(300, 220)) for _ in range(2)]
        font = pdf.make_indirect(Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica))
        for index, page in enumerate(pages):
            page.obj.Resources = Dictionary(Font=Dictionary(F1=font))
            page.obj.StructParents = index
            page.obj.Contents = pdf.make_stream(
                b"/P <</MCID 0>> BDC BT /F1 14 Tf 24 180 Td (Sample report) Tj ET EMC\n"
                b"/Figure <</MCID 1>> BDC 0.2 0.5 0.8 rg 24 90 75 55 re f EMC\n")
        pdf.Root.MarkInfo = Dictionary(Marked=True)
        if fixed:
            pdf.Root.Lang = String("en-US")
            pdf.docinfo["/Title"] = String("Sample report")
        tree = pdf.make_indirect(Dictionary(Type=Name.StructTreeRoot,
                                             RoleMap=Dictionary(Chart=Name.Figure)))
        pdf.Root.StructTreeRoot = tree
        doc = pdf.make_indirect(Dictionary(Type=Name.StructElem, S=Name.Document, P=tree))
        tree.K = doc
        sections = []
        parent_entries = []
        for index, page in enumerate(pages):
            section = pdf.make_indirect(Dictionary(Type=Name.StructElem, S=Name.Sect, P=doc, Pg=page.obj))
            text = pdf.make_indirect(Dictionary(Type=Name.StructElem, S=Name.P, P=section, K=0))
            figure = pdf.make_indirect(Dictionary(Type=Name.StructElem, S=Name.Chart, P=section, K=1))
            if fixed or index == 1:
                figure.Alt = String("Blue rectangular example chart")
            section.K = Array([text, figure])
            sections.append(section)
            parent_entries.extend([index, Array([text, figure])])
        doc.K = Array(sections)
        # Separate terminal field and widget; the label lives on the field.
        field = pdf.make_indirect(Dictionary(FT=Name.Tx, T=String("contact"), V=String("Sample")))
        if fixed:
            field.TU = String("Contact name")
        widget = pdf.make_indirect(Dictionary(Type=Name.Annot, Subtype=Name.Widget,
                                               Rect=Array([24, 30, 180, 58]), F=4,
                                               Parent=field, P=pages[0].obj, StructParent=2))
        field.Kids = Array([widget])
        pages[0].obj.Annots = Array([widget])
        pdf.Root.AcroForm = Dictionary(Fields=Array([field]))
        form_tag = pdf.make_indirect(Dictionary(Type=Name.StructElem, S=Name.Form, P=sections[0],
                                               K=Dictionary(Type=Name.OBJR, Obj=widget)))
        sections[0].K.append(form_tag)
        parent_entries.extend([2, form_tag])
        tree.ParentTree = pdf.make_indirect(Dictionary(Nums=Array(parent_entries)))
        tree.ParentTreeNextKey = 3
        pdf.save(path, deterministic_id=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", nargs="?", type=Path, default=Path(__file__).with_name("accessibility-audit.pdf"))
    parser.add_argument("--fixed", action="store_true")
    args = parser.parse_args()
    make(args.output, fixed=args.fixed)
