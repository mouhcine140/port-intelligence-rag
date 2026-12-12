import pymupdf

from src.document_loader import load_document, table_rows

SAMPLE = (
    "2028 2027 VARIATION "
    + "3ème Trimestre Cumul à fin Septembre " * 3
    + "820 MDhs 2 510 MDhs 900 MDhs 2 400 MDhs -8,9% +4,6% Chiffre d'affaires"
)
EXPECTED = [
    "Chiffre d'affaires : troisième trimestre 2028 : 820 MDhs ; "
    "troisième trimestre 2027 : 900 MDhs ; variation : -8,9%.",
    "Chiffre d'affaires : cumul à fin septembre 2028 : 2 510 MDhs ; "
    "cumul à fin septembre 2027 : 2 400 MDhs ; variation : +4,6%.",
]


def test_financial_rows_preserve_periods_and_signs():
    assert table_rows(SAMPLE) == EXPECTED


def test_unrecognized_financial_table_is_not_guessed():
    assert table_rows(SAMPLE.replace("900 MDhs", "900 EUR")) == []


def test_financial_pdf_ingestion_preserves_page(tmp_path):
    path = tmp_path / "financial.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((40, 40), "COMMUNICATION FINANCIÈRE")
        page.insert_textbox(pymupdf.Rect(40, 70, 550, 300), SAMPLE, fontsize=10)
        doc.save(path)
    units = load_document(path)
    for row in EXPECTED:
        assert any(unit.text == row and unit.page == 1 and unit.source == path.name
                   for unit in units)
    assert len(load_document(path, with_tables=False)) == 1
