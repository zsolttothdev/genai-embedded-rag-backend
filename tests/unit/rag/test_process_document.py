from pathlib import Path

from app.rag.process_document import parse_markdown


class TestParseMarkdown:
    def test_parses_multiple_pages_by_page_markers(self, tmp_path: Path):
        md_file = tmp_path / "sample.md"
        md_file.write_text(
            "<!-- page: 1 -->\nElső oldal szövege.\n\n"
            "<!-- page: 2 -->\nMásodik oldal szövege.\nTöbb sorral.\n\n"
            "<!-- page: 3 -->\n   \n",
            encoding="utf-8",
        )

        pages = parse_markdown(md_file)

        assert pages == [
            (1, "Első oldal szövege."),
            (2, "Második oldal szövege.\nTöbb sorral."),
        ]

    def test_parses_markdown_without_page_markers_as_page_1(self, tmp_path: Path):
        md_file = tmp_path / "plain.md"
        md_file.write_text("Egyszerű szöveg marker nélkül.\n", encoding="utf-8")

        pages = parse_markdown(md_file)

        assert pages == [(1, "Egyszerű szöveg marker nélkül.")]

    def test_returns_empty_list_for_blank_file(self, tmp_path: Path):
        md_file = tmp_path / "empty.md"
        md_file.write_text("   \n\n  ", encoding="utf-8")

        assert parse_markdown(md_file) == []
