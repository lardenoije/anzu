"""The README as PyPI shows it: every relative link becomes a full address."""

import importlib.util
import re
from pathlib import Path

ROOT = Path(__file__).parents[2]
spec = importlib.util.spec_from_file_location("hatch_build", ROOT / "hatch_build.py")
hatch_build = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hatch_build)


def test_readme_links_become_full_addresses():
    text = hatch_build.pypi_readme((ROOT / "README.md").read_text(encoding="utf-8"))
    # Every link target is a full address or a heading within the README.
    targets = re.findall(r"\]\(([^)]+)\)", text) + re.findall(r'(?:src|srcset)="([^"]+)"', text)
    assert targets
    relative = [t for t in targets if not t.startswith(("https://", "#"))]
    assert relative == []


def test_each_kind_of_link():
    text = (
        '<img src="docs/logo/a.svg"> [docs/methods.md](docs/methods.md) '
        "[x](docs/tutorial.md#3-registration) [c](CHANGELOG.md) [l](LICENSE) [k](#credits)"
    )
    out = hatch_build.pypi_readme(text)
    assert f'src="{hatch_build.RAW}docs/logo/a.svg"' in out
    assert f"]({hatch_build.DOCS}methods/)" in out
    assert f"]({hatch_build.DOCS}tutorial/#3-registration)" in out
    assert f"]({hatch_build.DOCS}changelog/)" in out
    assert f"]({hatch_build.REPO}/blob/main/LICENSE)" in out
    assert "](#credits)" in out
