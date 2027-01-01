# ==============================================================================
# Copyright 2026 University College London.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""The website with the documentation of several versions."""

import importlib.util
import json
from pathlib import Path

import pytest

TOOL = Path(__file__).parents[2] / "tools" / "docs" / "docs_versions.py"
spec = importlib.util.spec_from_file_location("docs_versions", TOOL)
docs_versions = importlib.util.module_from_spec(spec)
spec.loader.exec_module(docs_versions)


@pytest.fixture
def add(tmp_path, monkeypatch):
    monkeypatch.delenv("DOCS_SITE_URL", raising=False)

    def add(version, text="page"):
        html = tmp_path / "html"
        html.mkdir(exist_ok=True)
        (html / "index.html").write_text(text)
        return docs_versions.publish(html, tmp_path / "site", version)

    add.site = tmp_path / "site"
    return add


def test_versions_are_kept_and_sorted(add):
    add("0.9.0", "old")
    add("dev")
    assert add("0.10.0") == ["dev", "0.10.0", "0.9.0"]
    add("dev", "changed")
    assert (add.site / "0.9.0" / "index.html").read_text() == "old"
    assert (add.site / "dev" / "index.html").read_text() == "changed"


def test_visitors_go_to_the_newest_final_release(add):
    def newest():
        menu = json.loads((add.site / "versions.json").read_text())
        (preferred,) = [entry["version"] for entry in menu if entry.get("preferred")]
        for page in ("index.html", "404.html"):
            assert f"{preferred}/" in (add.site / page).read_text()
        return preferred

    add("dev")
    assert newest() == "dev"
    add("0.1.0")
    assert newest() == "0.1.0"
    add("0.2.0rc1")
    assert newest() == "0.1.0"
    add("0.2.0")
    assert newest() == "0.2.0"


@pytest.mark.parametrize("version", ["v0.1.0", "../0.1.0", "main", "0.1.0 ", ""])
def test_wrong_versions_are_refused(add, version):
    with pytest.raises(SystemExit):
        add(version)


def test_a_release_links_to_its_own_files(monkeypatch):
    monkeypatch.delenv("DOCS_SITE_URL", raising=False)
    text = (
        "git+https://github.com/mrphys/im2sim@main https://raw.githubusercontent.com/mrphys/im2sim/main/a.svg "
        "https://mrphys.github.io/im2sim/tutorials/ https://mrphys.github.io/im2sim/"
    )
    assert docs_versions.use_version(text, "0.1.0") == (
        "git+https://github.com/mrphys/im2sim@v0.1.0 https://raw.githubusercontent.com/mrphys/im2sim/v0.1.0/a.svg "
        "https://mrphys.github.io/im2sim/0.1.0/tutorials/ https://mrphys.github.io/im2sim/"
    )
    assert "im2sim@main" in docs_versions.use_version(text, "dev")


@pytest.mark.parametrize(
    "page, address",
    [
        ("index", "."),  # the browser reads `dev/./` as `dev/`
        ("tutorials/index", "tutorials"),
        ("tutorials/image_track", "tutorials/image_track"),
        ("genindex", "genindex"),
    ],
)
def test_the_menu_gets_addresses_that_exist(page, address):
    script = "<script>DOCUMENTATION_OPTIONS.pagename = '{}';</script>"
    assert docs_versions.fix_menu_address(script.format(page)) == script.format(address)
