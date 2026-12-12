import pymupdf

from src.document_loader import load_document


def test_unseen_financial_table(tmp_path):
    path = tmp_path / "unseen_financial_report.pdf"

    with pymupdf.open() as document:
        page = document.new_page()
        page.insert_text((50, 50), "Rapport financier - Test")

        for x in (50, 210, 330):
            page.draw_line((x, 100), (x, 160))

        for y in (100, 130, 160):
            page.draw_line((50, y), (330, y))

        page.insert_text((60, 120), "Indicateur")
        page.insert_text((220, 120), "Valeur")
        page.insert_text((60, 150), "Marge")
        page.insert_text((220, 150), "42 %")

        document.save(path)

    units = load_document(path, with_tables=True)

    assert any(
        "Indicateur: Marge" in unit.text
        and "Valeur: 42 %" in unit.text
        for unit in units
    )
