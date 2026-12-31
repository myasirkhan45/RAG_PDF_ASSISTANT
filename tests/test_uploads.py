import pytest

from src.loader import load_documents


def test_reject_non_pdf(tmp_path):

    file_path = tmp_path / "notes.txt"

    file_path.write_text("This is not a PDF.")

    with pytest.raises(ValueError):
        load_documents([str(file_path)])


def test_reject_non_pdf_extension():

    with pytest.raises(ValueError):
        load_documents(["document.docx"])


if __name__ == "__main__":
    test_reject_non_pdf_extension()
    print("Upload validation test passed!")