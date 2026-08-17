"""The palette is stated twice; these tests stop the two copies from diverging.

Two duplications are unavoidable and one test file covers both:

1. ``.streamlit/config.toml`` styles the Streamlit chrome and ``eis/theme.py``
   styles the figures. TOML cannot read Python, so the same colours are written
   out in both places. Left unchecked, someone changes the page background and
   the charts keep the old one -- a one-shade seam nobody can quite name.
2. ``eis/theme.py`` is a vendored copy of Yiming's project's
   ``theme.py``. Nothing imports both, so they can drift apart indefinitely with
   both tools still working, differently.

This is the only automated coverage of the shared look. The rest of it is
verified by eye.
"""

from __future__ import annotations

import hashlib
import tomllib
from pathlib import Path

import pytest

from eis import theme

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / ".streamlit" / "config.toml"
# The sibling project, when both are checked out side by side. A deployment holds
# only one of the two, so its absence is a skip and not a failure.
SIBLING_THEME = PROJECT_ROOT.parent / "yiming" / "theme.py"


@pytest.fixture(scope="module")
def config() -> dict:
    with CONFIG_PATH.open("rb") as handle:
        return tomllib.load(handle)


def test_config_exists():
    assert CONFIG_PATH.is_file(), f"missing {CONFIG_PATH}"


def test_theme_is_pinned_light(config):
    """Not "follows the viewer" -- the screen has to match the exported PNG."""
    assert config["theme"]["base"] == "light"


@pytest.mark.parametrize(
    "config_key, token",
    [
        ("backgroundColor", "SURFACE"),
        ("secondaryBackgroundColor", "SURFACE_ALT"),
        ("textColor", "INK_PRIMARY"),
        ("borderColor", "GRIDLINE"),
    ],
)
def test_chrome_colors_match_the_tokens(config, config_key, token):
    assert config["theme"][config_key].lower() == getattr(theme, token).lower(), (
        f"config.toml theme.{config_key} and eis/theme.py {token} disagree"
    )


def test_primary_color_is_series_slot_one(config):
    """Slot 1 of the categorical palette doubles as the app's accent colour."""
    assert config["theme"]["primaryColor"].lower() == theme.SERIES[0].lower()
    assert config["theme"]["linkColor"].lower() == theme.SERIES[0].lower()


def test_chart_categorical_colors_match_series(config):
    declared = [c.lower() for c in config["theme"]["chartCategoricalColors"]]
    assert declared == [c.lower() for c in theme.SERIES]


def test_dark_variant_repeats_the_light_values(config):
    """The Dark toggle in Settings must be a no-op, not a half-dark hybrid."""
    light, dark = config["theme"], config["theme"]["dark"]
    for key in ("backgroundColor", "secondaryBackgroundColor", "textColor",
                "primaryColor", "borderColor", "linkColor"):
        assert dark[key].lower() == light[key].lower(), f"theme.dark.{key} diverges"


def test_upload_limit_is_container_safe(config):
    """400 MB is an out-of-memory restart dressed up as a crash. See config.toml."""
    assert 0 < config["server"]["maxUploadSize"] <= 64


def test_xsrf_protection_is_not_disabled(config):
    """Turning this off to fix uploads behind a proxy is the wrong knob."""
    assert config["server"].get("enableXsrfProtection", True) is True


def test_series_palette_is_short_enough_to_separate():
    """Past about eight, colour stops telling things apart: facet or go continuous."""
    assert 2 <= len(theme.SERIES) <= 8
    assert len(set(theme.SERIES)) == len(theme.SERIES), "duplicate colour in SERIES"


def test_measured_and_fitted_are_the_validated_pair():
    assert (theme.MEASURED, theme.FITTED) == (theme.SERIES[0], theme.SERIES[1])


def test_vendored_theme_matches_the_sibling_project():
    """The two theme.py copies are meant to be byte-identical.

    Equivalent to::

        shasum yiming/theme.py yiyi/eis/theme.py
    """
    if not SIBLING_THEME.is_file():
        pytest.skip(f"sibling project not checked out alongside this one ({SIBLING_THEME})")
    ours = Path(theme.__file__).read_bytes()
    theirs = SIBLING_THEME.read_bytes()
    assert hashlib.sha256(ours).hexdigest() == hashlib.sha256(theirs).hexdigest(), (
        "eis/theme.py and the sibling yiming/theme.py have drifted apart; "
        "they are a vendored pair and must stay byte-identical"
    )
