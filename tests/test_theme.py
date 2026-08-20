from __future__ import annotations

import hashlib
import tomllib
from pathlib import Path

import pytest

from eis import theme

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / ".streamlit" / "config.toml"


SIBLING_THEME = PROJECT_ROOT.parent / "yiming" / "theme.py"


@pytest.fixture(scope="module")
def config() -> dict:
    with CONFIG_PATH.open("rb") as handle:
        return tomllib.load(handle)


def test_config_exists():
    assert CONFIG_PATH.is_file(), f"missing {CONFIG_PATH}"


def test_theme_is_pinned_light(config):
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
    assert config["theme"]["primaryColor"].lower() == theme.SERIES[0].lower()
    assert config["theme"]["linkColor"].lower() == theme.SERIES[0].lower()


def test_chart_categorical_colors_match_series(config):
    declared = [c.lower() for c in config["theme"]["chartCategoricalColors"]]
    assert declared == [c.lower() for c in theme.SERIES]


def test_dark_variant_repeats_the_light_values(config):
    light, dark = config["theme"], config["theme"]["dark"]
    for key in ("backgroundColor", "secondaryBackgroundColor", "textColor",
                "primaryColor", "borderColor", "linkColor"):
        assert dark[key].lower() == light[key].lower(), f"theme.dark.{key} diverges"


def test_upload_limit_is_container_safe(config):
    assert 0 < config["server"]["maxUploadSize"] <= 64


def test_xsrf_protection_is_not_disabled(config):
    assert config["server"].get("enableXsrfProtection", True) is True


def test_series_palette_is_short_enough_to_separate():
    assert 2 <= len(theme.SERIES) <= 8
    assert len(set(theme.SERIES)) == len(theme.SERIES), "duplicate colour in SERIES"


def test_measured_and_fitted_are_the_validated_pair():
    assert (theme.MEASURED, theme.FITTED) == (theme.SERIES[0], theme.SERIES[1])


def test_vendored_theme_matches_the_sibling_project():
    if not SIBLING_THEME.is_file():
        pytest.skip(f"sibling project not checked out alongside this one ({SIBLING_THEME})")
    ours = Path(theme.__file__).read_bytes()
    theirs = SIBLING_THEME.read_bytes()
    assert hashlib.sha256(ours).hexdigest() == hashlib.sha256(theirs).hexdigest(), (
        "eis/theme.py and the sibling yiming/theme.py have drifted apart; "
        "they are a vendored pair and must stay byte-identical"
    )
