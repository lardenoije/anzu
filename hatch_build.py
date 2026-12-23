"""Build hook (hatchling): the README as PyPI shows it, with links that work there.

README.md is written for GitHub and the documentation site, where relative links work
(``docs/tutorial.md``, the logo in ``docs/logo/``, ``LICENSE``). PyPI shows the README as the
project description without the repository's files, so those links would break. When the
package is built, this hook replaces them with full addresses: documentation pages on the
documentation site, the logo and other files on GitHub. README.md itself is not changed.

pyproject.toml enables the hook (``[tool.hatch.metadata.hooks.custom]``) and marks the
readme as ``dynamic``.
"""

from __future__ import annotations

import re
from pathlib import Path

try:
    from hatchling.metadata.plugin.interface import MetadataHookInterface
except ImportError:  # hatchling is only installed while building; the tests need only the function
    MetadataHookInterface = object

#: The repository, the documentation site and raw files on the main branch.
REPO = "https://github.com/lardenoije/anzu"
DOCS = "https://lardenoije.github.io/anzu/"
RAW = "https://raw.githubusercontent.com/lardenoije/anzu/main/"


def pypi_readme(text: str) -> str:
    """Rewrite the README's relative links to full addresses.

    Parameters
    ----------
    text
        Markdown text of README.md.

    Returns
    -------
    str
        The text with ``docs/<page>.md`` pointing to the page on the documentation site,
        ``CHANGELOG.md`` to the changelog page, images in ``docs/`` to their raw file on
        GitHub, and ``LICENSE`` and ``CITATION.cff`` to the file on GitHub. Links within the
        README (``#credits``) and full addresses are left as they are.
    """
    # Images (src and srcset attributes of the logo header).
    text = re.sub(r'(src|srcset)="(docs/[^"]+)"', lambda m: f'{m.group(1)}="{RAW}{m.group(2)}"',
                  text)  # fmt: skip
    # Documentation pages: docs/tutorial.md -> <site>/tutorial/ (the site's page addresses).
    text = re.sub(r"\]\(docs/([\w/-]+)\.md(#[\w-]+)?\)",
                  lambda m: f"]({DOCS}{m.group(1)}/{m.group(2) or ''})", text)  # fmt: skip
    text = text.replace("](CHANGELOG.md)", f"]({DOCS}changelog/)")
    for name in ("LICENSE", "CITATION.cff"):
        text = text.replace(f"]({name})", f"]({REPO}/blob/main/{name})")
    return text


class CustomMetadataHook(MetadataHookInterface):
    """Set the package's long description to the README with full addresses."""

    def update(self, metadata: dict) -> None:
        """Fill in the dynamic ``readme`` field.

        Parameters
        ----------
        metadata
            The project metadata from pyproject.toml, changed in place.
        """
        text = (Path(self.root) / "README.md").read_text(encoding="utf-8")
        metadata["readme"] = {"content-type": "text/markdown", "text": pypi_readme(text)}
