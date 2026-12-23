"""MkDocs build hooks for anzu's documentation site (configured in mkdocs.yml).

Two jobs, both done while the site is built so that nothing has to be kept in step by hand:

1. The home page is README.md, whose links are written for the repository (for example
   ``docs/tutorial.md``). On the site those pages sit next to the home page, so the ``docs/``
   prefix is removed, CHANGELOG.md points to the changelog page, and links to files that are
   not part of the site (LICENSE, CITATION.cff) point to the file on GitHub. The logo
   header is replaced by a version that follows the site's light and dark toggle.
2. The configuration reference shows the template that ``anzu init`` writes, generated from
   the configuration models, so it always lists every setting with its current default.
3. anzu's docstrings refer to other functions in the Sphinx style (:func:`anzu.x.y`), which
   mkdocstrings shows as written. In the rendered pages these references become code links
   to the object's entry on the Python API pages, or plain code for objects without an
   entry (private names, modules that have no API page, and constants, whose ``#:``
   comments mkdocstrings does not read). Links are checked after the build, when every
   page's anchors are known.
"""

from __future__ import annotations

import posixpath
import re
from pathlib import Path

#: Placeholder in docs/index.md that is replaced by README.md. (MkDocs runs this hook before
#: Markdown extensions such as snippets, so the hook includes the file itself.)
README_PLACEHOLDER = "<!-- anzu-readme -->"

#: Placeholder in docs/configuration.md that is replaced by the configuration template.
CONFIG_PLACEHOLDER = "<!-- anzu-config-template -->"

#: API page of each documented module (see the "Python API" section of mkdocs.yml).
API_PAGES: dict[str, str] = {
    "anzu.quantify": "api/quantify/",
    "anzu.qc.registration": "api/qc/", "anzu.qc.channels": "api/qc/",
    "anzu.qc.filters": "api/qc/", "anzu.qc.ids": "api/qc/",
    "anzu.agreement": "api/analysis/", "anzu.normalize": "api/analysis/",
    "anzu.integrate": "api/analysis/", "anzu.refine": "api/analysis/",
    "anzu.export": "api/export/",
    "anzu.io.images": "api/io/", "anzu.io.protein": "api/io/", "anzu.io.xenium": "api/io/",
    "anzu.geometry": "api/io/",
    "anzu.synthetic": "api/synthetic/",
}  # fmt: skip

#: A Sphinx cross-reference as rendered from a docstring: the role, then the name as code.
_ROLE = re.compile(r":(?:func|class|data|meth|mod|attr|obj):<code>~?([\w.]+)</code>")

#: Repository files linked from the README that have no page on the site; on the site they
#: link to the file in the repository (repo_url in mkdocs.yml).
_NOT_ON_SITE = ("LICENSE", "CITATION.cff")


def _nav_titles(nav: list) -> dict[str, str]:
    """Page titles by file, from the nav section of mkdocs.yml.

    Parameters
    ----------
    nav
        The ``nav`` setting: a list of ``{title: file}`` or ``{title: [subsection]}``.

    Returns
    -------
    dict
        File (for example ``methods.md``) to its title in the navigation.
    """
    titles = {}
    for entry in nav or []:
        for title, target in entry.items():
            if isinstance(target, str):
                titles[target] = title
            else:
                titles.update(_nav_titles(target))
    return titles


#: The README's logo header: a <picture> that follows GitHub's light or dark mode.
_README_LOGO = re.compile(r"<h1>\s*<picture>.*?</picture>\s*</h1>", re.DOTALL)

#: The same logo on the site. A <picture> follows only the system setting, not the site's
#: light and dark toggle, so the site shows both lockups and the Material theme hides the
#: one that does not match (the #only-light and #only-dark endings of the image address).
#: It stays an <h1>: without one, the theme adds the page's navigation title ("Home"). The
#: height is set in CSS because the theme's image styles override the height attribute.
_SITE_LOGO = (
    '<h1><img alt="anzu" src="logo/anzu-lockup-light.svg#only-light" style="height: 4rem">'
    '<img alt="anzu" src="logo/anzu-lockup-dark.svg#only-dark" style="height: 4rem"></h1>'
)


def _site_links(markdown: str, titles: dict[str, str], repo_url: str | None) -> str:
    """Rewrite README links, and its logo header, for the site.

    Parameters
    ----------
    markdown
        Markdown text of README.md.
    titles
        Page titles by file (:func:`_nav_titles`).
    repo_url
        The repository's address (``repo_url`` in mkdocs.yml), or None.

    Returns
    -------
    str
        The text with links that work on the site. A link whose text is its own file path
        (``[docs/methods.md](docs/methods.md)``, as suits GitHub) gets the page's title.
    """

    def titled(match: re.Match) -> str:
        page = match.group(1).removeprefix("docs/")
        page = "changelog.md" if page == "CHANGELOG.md" else page
        return f"[{titles.get(page, page)}]({match.group(1)})"

    markdown = _README_LOGO.sub(lambda _: _SITE_LOGO, markdown, count=1)
    markdown = re.sub(r"\[([\w./-]+\.md)\]\(\1\)", titled, markdown)
    markdown = markdown.replace("](docs/", "](")
    markdown = markdown.replace("](CHANGELOG.md)", "](changelog.md)")
    for name in _NOT_ON_SITE:
        # [text](LICENSE) -> [text](<repo>/blob/main/LICENSE), or plain text without a repo.
        link = re.compile(r"\[([^\]]+)\]\(" + re.escape(name) + r"\)")
        if repo_url:
            target = f"{repo_url.rstrip('/')}/blob/main/{name}"
            markdown = link.sub(lambda m, target=target: f"[{m.group(1)}]({target})", markdown)
        else:
            markdown = link.sub(r"\1", markdown)
    return markdown


def on_page_markdown(markdown: str, page, config, files) -> str:  # noqa: ANN001  (MkDocs hook signature)
    """Fill in the home page from README.md and the configuration template.

    Parameters
    ----------
    markdown
        Markdown of the page as written in docs/.
    page
        The MkDocs page being built.
    config
        MkDocs configuration (for the repository root, where mkdocs.yml is).
    files
        The site's files (unused).

    Returns
    -------
    str
        The Markdown to render.
    """
    if README_PLACEHOLDER in markdown:
        readme = Path(config.config_file_path).parent / "README.md"
        titles = _nav_titles(config["nav"])
        return markdown.replace(
            README_PLACEHOLDER,
            _site_links(readme.read_text("utf-8"), titles, config.get("repo_url")),
        )
    if CONFIG_PLACEHOLDER in markdown:
        from anzu.config import render_template  # imported only when this page is built

        return markdown.replace(CONFIG_PLACEHOLDER, f"```yaml\n{render_template()}```")
    return markdown


def _api_link(identifier: str, page_url: str) -> str | None:
    """Relative link to an object's entry on the API pages, or None if it has none.

    Parameters
    ----------
    identifier
        Full dotted name, for example ``anzu.geometry.rasterize_rings``.
    page_url
        URL of the page the link appears on, relative to the site root (``api/qc/``).

    Returns
    -------
    str or None
        For example ``../io/#anzu.geometry.rasterize_rings``.
    """
    if any(part.startswith("_") for part in identifier.split(".")):
        return None  # private names are not on the API pages
    module = max((m for m in API_PAGES if identifier == m or identifier.startswith(m + ".")),
                 key=len, default=None)  # fmt: skip
    if module is None:
        return None
    target = API_PAGES[module]
    relative = posixpath.relpath(target, page_url or ".") + "/"
    return f"{'' if relative == './' else relative}#{identifier}"


def on_page_content(html: str, page, config, files) -> str:  # noqa: ANN001  (MkDocs hook signature)
    """Turn Sphinx cross-references in rendered docstrings into code links.

    Parameters
    ----------
    html
        Rendered HTML of the page.
    page
        The MkDocs page being built.
    config, files
        MkDocs configuration and files (unused).

    Returns
    -------
    str
        The HTML with ``:func:`` and similar roles replaced.
    """

    def replace(match: re.Match) -> str:
        identifier = match.group(1)
        link = _api_link(identifier, page.url)
        code = f"<code>{identifier}</code>"
        return f'<a href="{link}">{code}</a>' if link else code

    return _ROLE.sub(replace, html)


#: A cross-reference link written by :func:`on_page_content`, in the built HTML.
_LINK = re.compile(r'<a href="([^"#]*)#(anzu[\w.]*)">(<code>[\w.]+</code>)</a>')


def on_post_build(config) -> None:  # noqa: ANN001  (MkDocs hook signature)
    """Turn cross-reference links whose target has no entry back into plain code.

    Parameters
    ----------
    config
        MkDocs configuration (for the site folder).
    """
    site = Path(config["site_dir"])
    pages = {path: path.read_text("utf-8") for path in site.rglob("*.html")}

    for path, html in pages.items():

        def check(match: re.Match, path: Path = path) -> str:
            target = (path.parent / match.group(1) / "index.html").resolve()
            if match.group(1) == "":
                target = path.resolve()
            exists = f'id="{match.group(2)}"' in pages.get(target, "")
            return match.group(0) if exists else match.group(3)

        fixed = _LINK.sub(check, html)
        if fixed != html:
            path.write_text(fixed, "utf-8")
