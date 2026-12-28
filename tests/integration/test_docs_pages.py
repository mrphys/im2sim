"""The code on the documentation pages runs."""

import re
import textwrap
from pathlib import Path

import pytest

PAGES = Path(__file__).parents[2] / "tools" / "docs" / "tutorials"


@pytest.mark.parametrize("page", ["custom_hybrid_model"])
def test_code_of_a_page_runs(page, tmp_path, monkeypatch):
    text = (PAGES / f"{page}.rst").read_text()
    blocks = re.findall(r"\.\. code-block:: python\n\n((?:(?: {4}.*)?\n)+)", text)
    assert blocks
    monkeypatch.chdir(tmp_path)  # the page saves a file
    exec("\n".join(textwrap.dedent(block) for block in blocks), {"__name__": page})
