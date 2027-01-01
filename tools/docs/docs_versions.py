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
"""
Documentation of several versions on one website, with a menu to choose one.

The website is the `gh-pages` branch, with one folder for each version::

    index.html      forwards to the newest release
    404.html        forwards old addresses without a version to the newest release
    versions.json   the versions in the menu
    0.1.0/          a release, which stays as it was built
    dev/            the main branch

`.github/workflows/docs.yml` runs these steps:

    python docs_versions.py prepare SOURCE       # copy this file into the version to build, which can be an old release
    DOCS_VERSION=0.1.0 make dirhtml              # `configure`, called at the end of conf.py, adds the menu
    python docs_versions.py publish HTML SITE 0.1.0   # put the pages in their folder, and update the files above

Without `DOCS_VERSION`, the documentation is built as a single version without the menu.
"""

import argparse
import json
import os
import re
import shutil
from pathlib import Path

from packaging.version import InvalidVersion, Version

DEV = "dev"
SITE_URL = "https://mrphys.github.io/im2sim/"  # DOCS_SITE_URL replaces it, to try the website on your own computer
PAGES_BRANCH = "gh-pages"
CONF_LINES = "\n\nimport docs_versions\n\ndocs_versions.configure(globals())\n"
SIDEBAR = [
    *("navbar-logo.html", "icon-links.html", "version-switcher.html"),
    *("search-button-field.html", "sbt-sidebar-nav.html"),
]


def site_url():
    return os.environ.get("DOCS_SITE_URL", SITE_URL).rstrip("/") + "/"


def check_version(version):
    """`dev`, or a release such as `0.1.0`. It becomes the name of a folder."""
    if version != DEV:
        try:
            Version(version)
        except InvalidVersion:
            raise SystemExit(f"'{version}' is not '{DEV}' or a release such as 0.1.0.") from None
        if str(Version(version)) != version:
            raise SystemExit(f"Write the version as {Version(version)}, not '{version}'.")
    return version


def use_version(text, version):
    """Point links to the website, and to files on GitHub, to this version instead of to the main branch."""
    text = re.sub(
        re.escape(SITE_URL) + r"(?=(tutorials|api_docs|migration)\b)", site_url() + version + "/", text
    )
    if version != DEV:
        tag = f"v{version}"
        text = text.replace("mrphys/im2sim@main", f"mrphys/im2sim@{tag}")
        text = text.replace("mrphys/im2sim/main/", f"mrphys/im2sim/{tag}/")
        text = text.replace("mrphys/im2sim/blob/main/", f"mrphys/im2sim/blob/{tag}/")
    return text


def fix_menu_address(html):
    """Correct the address of an index page, which the menu and the warning banner of the theme add to that of a version.

    The theme makes `dev//` and `dev/tutorials/index/` of it, instead of `dev/` and `dev/tutorials/`.
    """
    html = html.replace("DOCUMENTATION_OPTIONS.pagename = 'index'", "DOCUMENTATION_OPTIONS.pagename = '.'")
    return re.sub(r"(DOCUMENTATION_OPTIONS\.pagename = '[^']+)/index'", r"\1'", html)


# ---- building one version ----


def prepare(source):
    """Make a checkout of any version, also one from before this file existed, ready to be built."""
    docs = Path(source) / "tools" / "docs"
    if Path(__file__).resolve() != (docs / "docs_versions.py").resolve():
        shutil.copy(__file__, docs / "docs_versions.py")
    conf = docs / "conf.py"
    if "docs_versions" not in conf.read_text():
        conf.write_text(conf.read_text().rstrip() + CONF_LINES)


def configure(conf):
    """Add the menu to the settings in conf.py. `conf` is its `globals()`."""
    version = os.environ.get("DOCS_VERSION")
    if not version:
        return
    check_version(version)
    conf["release"] = conf["version"] = version
    conf["html_baseurl"] = f"{site_url()}{version}/"
    conf["html_sidebars"] = {"**": SIDEBAR}
    conf["html_theme_options"].update(
        switcher={"json_url": f"{site_url()}versions.json", "version_match": version},
        check_switcher=False,  # the first build is made before the file exists
        show_version_warning_banner=True,
        # "Open in Colab" opens the notebook that is published with this version, because `finish` corrects its links
        repository_branch=PAGES_BRANCH,
        path_to_docs=f"{version}/_sources",
    )

    def read_source(app, docname, source):
        source[0] = use_version(source[0], version)

    def finish(app, exception):
        if exception is None and app.builder.format == "html":
            for path in Path(app.outdir).rglob("*"):
                if path.suffix in (".html", ".ipynb"):
                    text = use_version(path.read_text(encoding="utf-8"), version)
                    if path.suffix == ".html" and app.builder.name == "dirhtml":
                        text = fix_menu_address(text)
                    path.write_text(text, encoding="utf-8")

    original_setup = conf.get("setup")

    def setup(app):
        if original_setup:
            original_setup(app)
        app.connect("source-read", read_source, priority=900)  # after those of conf.py
        app.connect("build-finished", finish, priority=900)

    conf["setup"] = setup


# ---- putting the versions together ----


def published_versions(site):
    """The releases on the website, from new to old, and whether it has the development version."""
    releases = []
    for folder in Path(site).iterdir():
        if (folder / "index.html").exists() and folder.name[0].isdigit():
            releases.append(folder.name)
    return sorted(releases, key=Version, reverse=True), (Path(site) / DEV / "index.html").exists()


def publish(html, site, version):
    """Put the pages of one version on the website. The other versions are not touched."""
    check_version(version)
    html, site = Path(html), Path(site)
    if not (html / "index.html").exists():
        raise SystemExit(f"{html} has no index.html. Build the documentation first.")
    site.mkdir(parents=True, exist_ok=True)
    if (site / version).exists():
        shutil.rmtree(site / version)
    shutil.copytree(html, site / version)

    releases, has_dev = published_versions(site)
    # Release candidates are in the menu, but are not the version that visitors see first
    final = [name for name in releases if not Version(name).is_prerelease]
    newest = (final or ([DEV] if has_dev else releases))[0]
    url = site_url()
    menu = []
    if has_dev:
        menu.append({"name": "dev (main branch)", "version": DEV, "url": f"{url}{DEV}/"})
    for name in releases:
        label = f"{name} (newest release)" if name == newest else name
        menu.append({"name": label, "version": name, "url": f"{url}{name}/"})
    for entry in menu:
        if entry["version"] == newest:
            entry["preferred"] = True

    (site / "versions.json").write_text(json.dumps(menu, indent=2) + "\n")
    (site / "index.html").write_text(INDEX.replace("NEWEST", newest))
    names = [entry["version"] for entry in menu]
    (site / "404.html").write_text(
        NOT_FOUND.replace("NEWEST", newest).replace("VERSIONS", json.dumps(names)).replace("ROOT", url)
    )
    (site / "robots.txt").write_text(f"User-agent: *\n\nSitemap: {url}sitemap.xml\n")
    (site / "sitemap.xml").write_text(SITEMAP.replace("URL", f"{url}{newest}/sitemap.xml"))
    (site / ".nojekyll").touch()  # GitHub would leave out folders such as _static
    return names


INDEX = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>IM2SIM documentation</title>
<meta http-equiv="refresh" content="0; url=NEWEST/">
<link rel="canonical" href="NEWEST/">
</head>
<body><p>The documentation is at <a href="NEWEST/">NEWEST</a>.</p></body>
</html>
"""

NOT_FOUND = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Page not found - IM2SIM documentation</title>
<script>
// Addresses from before the website had versions go to the same page of the newest release
const root = "ROOT", versions = VERSIONS;
const base = new URL(root).pathname;
const page = location.pathname.startsWith(base) ? location.pathname.slice(base.length) : "";
if (page && !versions.includes(page.split("/")[0]) && !/^[0-9]/.test(page)) {
  location.replace(root + "NEWEST/" + page + location.search + location.hash);
}
</script>
<style>body { font-family: sans-serif; max-width: 36em; margin: 4em auto; padding: 0 1em; }</style>
</head>
<body>
<h1>Page not found</h1>
<p>This version of the documentation does not have this page. It may have another name.</p>
<p><a href="ROOTNEWEST/">Go to the newest documentation</a></p>
</body>
</html>
"""

SITEMAP = """<?xml version="1.0" encoding="UTF-8"?>
<sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
<sitemap><loc>URL</loc></sitemap>
</sitemapindex>
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Documentation of several versions on one website.")
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("prepare", help="make a checkout of any version ready to be built")
    command.add_argument("source")
    command = commands.add_parser("publish", help="put a built version on the website")
    command.add_argument("html")
    command.add_argument("site")
    command.add_argument("version")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.source)
    else:
        print("Versions on the website:", ", ".join(publish(args.html, args.site, args.version)))
