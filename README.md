# Yiyi's project

A browser-based tool for fitting equivalent circuits to electrochemical
impedance spectra:

**Upload → Parse → Select circuit → Fit → Visualize → Export**

Everything is Python. The page is [Streamlit](https://streamlit.io/); the
circuit equations, parameter bounds and weighting come from
[`impedance.py`](https://impedancepy.readthedocs.io/en/latest/).

## Running it

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

```bash
.venv/bin/streamlit run app.py
```

The page opens at <http://localhost:8501>. Drag files into the sidebar
uploader to begin.

## What it accepts

| Format | Notes |
|---|---|
| `.mpr` | BioLogic binary, read directly — no EC-Lab export step needed |
| `.mpt` | EC-Lab text export ("converted data file") |
| `.csv` / `.txt` / `.tsv` | Any file with frequency, real and imaginary impedance columns |

Column names are matched case-insensitively (`freq/Hz`, `Re(Z)/Ohm`,
`-Im(Z)/Ohm`, `Z'`, `Z''`, `Zreal`, …). Files without recognisable impedance
columns are rejected with an explanation — this tool is for EIS only.

Multiple files can be uploaded at once, and a single file containing several
samples, cycles or frequency sweeps is split into separate curves
automatically (by `cycle number`, by `Ns`, and by frequency-sweep restarts).

## Conventions and guarantees

**Sign.** Impedance is `Z(f) = Z′(f) + jZ″(f)`. BioLogic files store `-Im(Z)`
(positive for a capacitive response); that sign is inverted once, on import, in
`eis/parsing.py::_build_impedance`. Everything downstream carries the true
`Z″`, and Nyquist plots re-negate for display as usual. Genuinely inductive
points (`Z″ > 0`, present at high frequency in several of the lab's files) are
preserved, never clipped.

**Invalid rows.** Rows with a zero, negative or non-finite frequency are
discarded before fitting, as are rows with a non-finite or zero impedance. The
count is reported in the UI. (BioLogic writes 59 zero-frequency padding rows
per cycle in this lab's files, so 118 of 208 rows per file are dropped.)

**Fitting.** `impedance.py`'s `CustomCircuit.fit` runs
`scipy.optimize.curve_fit` against `hstack([Z.real, Z.imag])`, so the real and
imaginary parts are fitted **simultaneously** against one shared parameter
vector. Modulus weighting (`sigma = hstack([|Z|, |Z|])`) is on by default.
Default bounds are `impedance.py`'s own: 0 to ∞, with CPE and La exponents
capped at 1. Bounds and initial guesses are editable in the UI.

## Circuits

The circuit picker is a dropdown of **18 standard EIS circuits** — one and two
time constants, all four Randles variants, series-inductor forms, nested and
blocking-electrode circuits — with a one-line description of each. In normal
use you never type a circuit string.

`impedance.py` fixes the set of *elements* (`R`, `C`, `L`, `W`, `Wo`, `Ws`,
`CPE`, `La`, `G`, `Gs`, `K`, `Zarc`, `TLMQ`, `T`) but composes circuits from
arbitrary strings, so the set of valid circuits is infinite and cannot be
enumerated. The last dropdown entry, **Custom…**, opens a text box that accepts
any of them — `-` for series, `p(a,b)` for parallel, e.g. `R0-p(R1-W1,CPE1)-G1`.
That is also how to reach the specialised elements (Gerischer, transmission
line, porous electrode) that are kept out of the list to keep it scannable.

The catalog lives in `CIRCUIT_PRESETS` in [eis/fitting.py](eis/fitting.py), and
the test suite is driven from it, so every offered circuit is verified to parse
and to recover its own synthetic response.

Initial guesses are estimated per curve from the shape of the spectrum (series
resistance from the high-frequency intercept, polarisation resistance from the
low-frequency span, capacitance from the peak of `-Z″`), and can be overridden.
For circuits with several parallel branches the polarisation resistance is
split between them and the capacitances are fanned out by a decade each, so the
time constants start well separated — branches that start identical are a flat,
degenerate starting point that `curve_fit` struggles to leave.

Nested and multi-time-constant circuits remain sensitive to starting values.
If a fit looks stuck, adjust the initial guess or turn on the basinhopping
option in the sidebar.

## Export

A single ZIP containing:

| File | Contents |
|---|---|
| `parameters.csv` | fitted value, 1σ standard error, relative error, unit, initial guess |
| `metrics.csv` | RMSE, χ², reduced χ², max and mean residual per curve |
| `pointwise.csv` | measured and fitted `Z′`/`Z″` and residuals at every frequency |
| `sweeps.csv` | the detected-curves table |
| `figures/` | Nyquist, Bode and residual PNGs at 300 dpi, separate files per curve |
| `README.txt` | the sign convention and fit settings used for that run |

The bundle waits for a **Build** click, then offers the download. Change the circuit, the
curve selection or the figure option afterwards and the download is withdrawn until you
rebuild — otherwise the button would keep serving an archive that no longer matches what is
on screen, which for a results bundle is a data-integrity problem rather than a UI nit.

## Layout

```
app.py                    Streamlit page
eis/mpr.py                BioLogic .mpr binary reader
eis/parsing.py            file dispatch, cleaning, sweep splitting
eis/fitting.py            impedance.py wrapper, initial-guess heuristics
eis/plots.py              Plotly (interactive) and Matplotlib (export) figures
eis/theme.py              shared palette and chart chrome -- VENDORED, see below
eis/export.py             results bundle
tests/                    synthetic validation, real-file regression, theme consistency
.streamlit/config.toml    pinned light theme, upload limit, viewer toolbar
```

The app is upload-only: it ships no bundled data. The five reference `.mpr` files live
outside the project at `~/Downloads/zhang-archive/yiyi-raw_data/`; restore them into
`raw_data/` when you want to run the real-file regression tests (see below).

## The shared theme

`eis/theme.py` is a **vendored copy**. An identical file lives at `../yiming/theme.py`, and
the two are meant to be byte-for-byte the same so that figures from both tools look like
they came from the same lab. The projects are deliberately kept separate — separate
dependencies, separate deployments — so a shared package would couple them for the sake of
one small file. Copying is the cheaper trade, as long as the copies stay in step:

```bash
shasum -a 256 eis/theme.py ../yiming/theme.py
```

`tests/test_theme.py` asserts this automatically whenever both projects are checked out side
by side (and skips otherwise), and also checks that the tokens in `eis/theme.py` still agree
with the `[theme]` block of `.streamlit/config.toml` — TOML cannot read Python, so those
colours are written out twice and can drift apart unnoticed.

`eis/plots.py` aliases the five tokens it actually draws with (`MEASURED`, `FITTED`,
`SURFACE`, `INK_SECONDARY`, `BASELINE`) under the names they have always had; reach into
`theme` directly for anything else.

> One note if you are editing the charts: do **not** add `theme=None` to `st.plotly_chart`.
> It reads like "no Streamlit involvement" and does close to the opposite — it hands unset
> trace colours to Plotly's own palette, drops the x-grid suppression and centres the
> titles. The docstring in `eis/theme.py` explains the mechanism. Determinism comes from
> `style_figure` setting `colorway` explicitly, which it already does.

## Tests

Run from the project root, so `from eis...` resolves:

```bash
.venv/bin/python -m pytest tests/ -v
```

**69 passed, 16 skipped** by default. `tests/test_synthetic.py` is the primary correctness
check: it generates spectra from known circuit parameters and asserts they are recovered
(to <0.1% noise-free, <5% with 1% noise), covering every offered preset, plus the sign
convention through a CSV round trip. `tests/test_theme.py` guards the shared look — that
`.streamlit/config.toml` and `eis/theme.py` still agree, and that the vendored theme file
matches the sibling project's copy.

The 16 skips are `tests/test_mpr.py`, which needs the real `.mpr` files. Restore them and
the full suite runs (97 tests):

```bash
cp -R ~/Downloads/zhang-archive/yiyi-raw_data raw_data && .venv/bin/python -m pytest tests/ -q
```

Do that before changing anything in `eis/mpr.py` or `eis/parsing.py`. Those tests pin the
real-file behaviour — 10 curves of 45 points from the 5 files, padding rows removed, DC bias
matching each filename, `|Z|`/phase consistent with the values EC-Lab stored — and they are
the only coverage of the binary layout. The synthetic suite cannot catch a regression there.

## Two notes on the `.mpr` reader

**`galvani` 0.5.0 cannot read this lab's `.mpr` files.** Its EC-Lab ≥ 11.50
branch reads the column-ID block bytewise and keeps every second byte, so a
two-byte column ID such as 471 (`<Ece>/V`) is truncated to 215 and the parse
fails. `eis/mpr.py` tries `galvani` first — so an upstream fix is picked up
automatically — and otherwise probes the known layouts, accepting the one where
all column IDs resolve and the remaining bytes are an exact whole number of
records. Worth reporting upstream.

**Licensing.** `galvani` is GPL-3.0-or-later, so importing it makes this tool
GPL for redistribution purposes. `impedance.py` is MIT. See the note under
Deployment for what that means when you publish the repo.

## Deployment (Streamlit Community Cloud)

Each tool is deployed as its own app, from its own GitHub repository. Community Cloud reads
`.streamlit/config.toml` reliably only from the **repository root**, so `app.py` and
`.streamlit/` must sit at the top of the repo — an app in a subdirectory can silently lose
its theme, which is the whole point of the shared palette.

1. Create a GitHub repo for this folder and push it:
   ```bash
   git init && git add . && git commit -m "Initial commit" && git branch -M main
   ```
   ```bash
   git remote add origin git@github.com:<you>/<repo>.git && git push -u origin main
   ```
   `.gitignore` already excludes `.venv/`, `__pycache__/`, `.DS_Store` and
   `.streamlit/secrets.toml`. There is no bundled data to worry about — both apps are
   upload-only.
2. At <https://share.streamlit.io>, **Create app** → **Deploy from GitHub**, pick the repo
   and branch, and set the main file path to `app.py`.
3. Under **Advanced settings**, choose the **Python version**: pick **3.13**, which is what
   these projects are pinned and verified against. Community Cloud does not read a
   `.python-version` file — this dropdown is the only place it is set, and changing it later
   means redeploying. If 3.13 is not offered, anything **3.11 or newer** will resolve, since
   `pandas==3.0.5` requires it; below that the install fails outright.
4. Deploy. Dependencies come from `requirements.txt`; there is nothing else to configure.

Updates are automatic: push to the tracked branch and the app redeploys.

### What the free tier means for these tools

- **~1 GB of memory per app.** This is the real constraint — see the note below.
- **Apps sleep after about 12 hours without traffic.** The first visitor after that waits
  through a cold start. Nothing is lost; it just takes a moment.
- **Unlimited public apps, but only one private app.** Both of these deploy from GitHub, so
  if you want them both private you would need more than the free tier. A public repo is
  fine for code that has no credentials in it — and neither app embeds any data.

### The memory limit, concretely

This app starts heavier than its sibling — about 223 MB resident once `impedance` pulls in
scipy, matplotlib and altair — but its inputs are tiny: the `.mpr` files are around 40 kB
each. `maxUploadSize` is set to 5 MB, which is still two orders of magnitude more than any
realistic measurement, and fitting stays well inside the limit.

If an app does exceed the limit, the container is killed rather than raising an error. On
screen that looks like the app simply dying, and nothing useful appears in the logs, so it
is worth recognising.

> **Before making the repo public:** `galvani` is GPL-3.0-or-later, so this tool is GPL for
> redistribution purposes. Publishing the source on GitHub is exactly what the licence asks
> for, so a public repo is the *compliant* option here rather than a problem — just be
> deliberate about it. `impedance.py` is MIT.

## Dependency pinning

Versions are pinned exactly, and match Yiming's project wherever the two
share a package. The two tools are supposed to render identically but are installed
separately, so only exact pins make that a guarantee rather than a hope. Bump both projects
together and re-run each one's checks.

`requirements.txt` is the runtime set; `requirements-dev.txt` adds `pytest` on top.
