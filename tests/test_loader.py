import pytest
from docx import Document as WordDocument
from PIL import Image, ImageDraw, ImageFont
from reportlab.lib import colors
from reportlab.pdfgen import canvas
from reportlab.platypus import SimpleDocTemplate, Table

from hybrid_rag.parser.loader import DocumentError, load_directory, load_document


def test_load_document(tmp_path):
    path = tmp_path / "note.md"
    path.write_text("\n  Hello loan  \n\n", encoding="utf-8")

    doc = load_document(path)

    assert doc.doc_id == "note.md"
    assert doc.text == "Hello loan"
    assert doc.metadata["file_type"] == ".md"


def test_load_directory(tmp_path):
    for name in ["b.txt", "a.md", "skip.png"]:
        (tmp_path / name).write_text("content", encoding="utf-8")

    docs, flagged = load_directory(tmp_path)

    assert [doc.doc_id for doc in docs] == ["a.md", "b.txt"]
    assert flagged == []


def test_unsupported_type(tmp_path):
    path = tmp_path / "image.png"
    path.write_bytes(b"not a real image")

    with pytest.raises(ValueError):
        load_document(path)


def test_flags_empty_file(tmp_path):
    path = tmp_path / "blank.txt"
    path.write_text("", encoding="utf-8")

    with pytest.raises(DocumentError, match="empty file"):
        load_document(path)


def test_flags_password_protected_pdf(tmp_path):
    path = tmp_path / "locked.pdf"
    pdf = canvas.Canvas(str(path), encrypt="secret")
    pdf.drawString(72, 720, "Hello")
    pdf.save()

    with pytest.raises(DocumentError, match="password protected"):
        load_document(path)


def test_load_csv(tmp_path):
    path = tmp_path / "codes.csv"
    path.write_text("code,product\nBL-SE-204,Enterprise loan\n", encoding="utf-8")

    doc = load_document(path)

    assert doc.text == "code: BL-SE-204, product: Enterprise loan"


def test_load_json(tmp_path):
    path = tmp_path / "codes.json"
    path.write_text('[{"code": "BL-SE-204", "limits": {"months": 60}}]', encoding="utf-8")

    doc = load_document(path)

    assert doc.text == "code: BL-SE-204, limits.months: 60"


def test_load_pdf(tmp_path):
    path = tmp_path / "note.pdf"
    pdf = canvas.Canvas(str(path))
    pdf.drawString(72, 720, "Hello loan")
    pdf.save()

    doc = load_document(path)

    assert doc.text == "Hello loan"


def test_load_pdf_table(tmp_path):
    path = tmp_path / "codes.pdf"
    table = Table([["code", "months"], ["BL-SE-204", "60"]])
    table.setStyle([("GRID", (0, 0), (-1, -1), 1, colors.black)])
    SimpleDocTemplate(str(path)).build([table])

    doc = load_document(path)

    assert doc.text == "code: BL-SE-204, months: 60"


def test_load_docx(tmp_path):
    path = tmp_path / "note.docx"
    word = WordDocument()
    word.add_heading("Products", level=1)
    word.add_paragraph("Hello loan")
    word.save(str(path))

    assert load_document(path).text == "# Products\nHello loan"


def test_load_html(tmp_path):
    path = tmp_path / "page.html"
    path.write_text(
        "<nav>Home</nav><h1>Products</h1><p>Hello <b>loan</b></p><script>x()</script>",
        encoding="utf-8",
    )

    assert load_document(path).text == "# Products\nHello loan"


def test_flags_password_protected_docx(tmp_path):
    path = tmp_path / "locked.docx"
    # imitates the parts of an encrypted file that we check
    path.write_bytes(b"\xd0\xcf\x11\xe0" + "EncryptedPackage".encode("utf-16-le"))

    with pytest.raises(DocumentError, match="password protected"):
        load_document(path)


def test_ocr_scanned_pdf(tmp_path):
    path = tmp_path / "scanned.pdf"
    picture = Image.new("RGB", (1200, 300), "white")
    font = ImageFont.load_default(size=80)
    ImageDraw.Draw(picture).text((60, 100), "Hello loan 2045", fill="black", font=font)
    picture.save(path, resolution=150)

    assert "Hello loan 2045" in load_document(path).text