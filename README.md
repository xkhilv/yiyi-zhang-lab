# Yiyi's project

A web page for fitting equivalent circuits to electrochemical impedance spectra. Upload
BioLogic `.mpr` or `.mpt` files or CSVs, pick a circuit, fit, and export the parameters,
the pseudo-capacitance and the figures.

## Setup

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
```

Use `requirements.txt` instead if you do not need to run the tests.

## Run

```bash
.venv/bin/streamlit run app.py
```

Opens at http://localhost:8501.

## Tests

```bash
.venv/bin/python -m pytest tests/ -v
```

Run from this folder. 125 tests. The `.mpr` tests need real files in `raw_data/`; without
them those tests skip instead of failing. To restore them:

```bash
cp -R ~/Downloads/zhang-archive/yiyi-raw_data raw_data
```

Do that before changing anything in Sections 2 or 3, because those tests are the only
check on the binary file reader.

## Deploy

Streamlit Community Cloud. Push this folder to its own GitHub repository, with `app.py` at
the top level, then at https://share.streamlit.io choose Create app, point it at the repo,
set the main file to `app.py`, and under Advanced settings pick Python 3.13.

Two things to know:

1. The config file is only read from the repository root. If `app.py` sits in a
   subfolder, the light theme is lost.
2. `galvani` is licensed GPL-3.0-or-later, which makes this tool GPL when you share it.
   Publishing the source on GitHub is what that licence asks for, so a public repository
   is the straightforward option. `impedance.py` is MIT.

## What each file does

| File | What it is |
| --- | --- |
| `app.py` | The web page. Everything you see and click. |
| `eis/parsing.py` | Reads any input file and splits it into curves. |
| `eis/mpr.py` | Reads the BioLogic `.mpr` binary format. |
| `eis/fitting.py` | The circuit list, starting guesses, and the fit itself. |
| `eis/capacitance.py` | Works out pseudo-capacitance from fitted CPE values. |
| `eis/plots.py` | All charts, on screen and exported. |
| `eis/export.py` | Builds the results ZIP. |
| `eis/theme.py` | Colours and chart styling. A copy of the same file in Yiming's project. |
| `tests/` | Checks. See Tests above. |

Each section marker in the code, such as `# Section 4h`, matches a row below.

## app.py

| Section | What it does | Change it to |
| --- | --- | --- |
| 1a | Page title and wide layout | Rename the browser tab |
| 1b | Reads uploaded files, cached | Nothing usually |
| 1c | Clears results when the circuit changes | Change what is forgotten on a circuit change |
| 1d | Remembers which points you selected per curve | Nothing usually |
| 1e | Turns a box drawn on a chart into point numbers | Nothing usually |
| 1f | Sidebar heading and the file uploader | Change the accepted file types |
| 1g | The starting page shown before anything is uploaded | Reword it or change the steps table |
| 1h | Parses the uploads and reports per-file errors | Reword the error message |
| 1i | The circuit picker and the Custom option | Change the default circuit or the descriptions |
| 1j | Fitting options: weighting, global search, frequency range | Add a fitting option |
| 1k | The whole results area: curve table, guesses, Fit button, parameters, pseudo-capacitance, charts, export | Most layout changes to the page |

## eis/parsing.py

Turns a file of any supported type into a list of curves.

| Section | What it does | Change it to |
| --- | --- | --- |
| 2a | Shortest usable curve, and how a restarted sweep is detected | Change how curves are split |
| 2b | The error raised for a file that is not EIS data | Reword it |
| 2c | One curve: frequency, impedance, and its label | Carry extra information per curve |
| 2d | Tidies column names before matching | Nothing usually |
| 2e | The column names recognised for frequency and impedance | Add a spelling your instrument uses |
| 2f | Finds a column by any of its names | Nothing usually |
| 2g | Records which impedance columns were found | Nothing usually |
| 2h | Decides whether a file is EIS data at all | Change what counts as EIS data |
| 2i | Reads `.mpt` text exports | Support another text layout |
| 2j | Reads CSV, TSV and TXT | Change separator or decimal handling |
| 2k | Picks the right reader for a file | Add a new file type |
| 2l | Drops padding rows and invalid frequencies | Change what is discarded |
| 2m | **Applies the sign convention** | See Things worth knowing below. Change nothing here without reading it. |
| 2n | Splits a file where the frequency sweep restarts | Change the restart sensitivity |
| 2o | Finds the cycle or step column to group by | Group by a different column |
| 2p | Collects DC bias, timing and dropped row counts | Show more in the curve table |
| 2q | Runs the whole sequence for one file | Nothing usually |
| 2r | Runs it for many files, collecting errors | Nothing usually |

## eis/mpr.py

Reads the BioLogic binary format. `galvani` cannot read this lab's files, so there is a
fallback reader here.

| Section | What it does | Change it to |
| --- | --- | --- |
| 3a | The error raised for an unreadable file | Reword it |
| 3b | The decoded table plus notes about the layout | Nothing usually |
| 3c | Accepts a path, bytes or an open file | Nothing usually |
| 3d | Expands packed flag columns | Nothing usually |
| 3e | Decodes the measurement block, trying known layouts | Add a layout if a new EC-Lab version fails to read |
| 3f | Reads dates and settings from the file header | Pull out more header fields |
| 3g | The way in. Tries `galvani` first, then the fallback | Nothing usually |

## eis/fitting.py

The circuit catalogue and the fit.

| Section | What it does | Change it to |
| --- | --- | --- |
| 4a | The default circuit and the list of 18 offered circuits | **Add a circuit to the dropdown here.** The tests read this list, so a new entry is checked automatically. |
| 4b | The error raised for a circuit string that will not parse | Reword it |
| 4c | One fit result: values, errors, fitted curve, quality numbers | Carry extra information per fit |
| 4d | Gets parameter names and units for a circuit | Nothing usually |
| 4e | Default bounds, 0 to infinity with CPE exponents capped at 1 | Change the default bounds |
| 4f | Guesses starting values from the shape of the spectrum | Improve the starting guesses |
| 4g | Works out the fit quality numbers | Add a quality measure |
| 4h | **Fits one curve.** Handles the frequency range and the points you selected | Change how points are chosen or how failures are reported |
| 4i | Fits every selected curve in turn | Nothing usually |

## eis/capacitance.py

Pseudo-capacitance from fitted CPE values.

| Section | What it does | Change it to |
| --- | --- | --- |
| 5a | Pattern for splitting an element name into letters and number | Nothing usually |
| 5b | One node of a parsed circuit | Nothing usually |
| 5c | Parses a circuit string into a tree | Nothing usually |
| 5d | Reads elements joined in series | Nothing usually |
| 5e | Reads a parallel group | Nothing usually |
| 5f | **Works out which resistor each CPE is paired with** | Change the pairing rule |
| 5g | Gets the element type from its name | Nothing usually |
| 5h | Searches the tree for the resistor across a CPE | Change the pairing rule |
| 5i | **The capacitance formula** | Change the formula. See Things worth knowing below. |
| 5j | Builds one table row per CPE, and per Zarc | Add a column to the table |
| 5k | Does that for every fitted curve | Nothing usually |

## eis/plots.py

Every chart. On-screen charts are interactive, exported ones are 300 dpi images.

| Section | What it does | Change it to |
| --- | --- | --- |
| 6a | Names for the measured and fitted colours | Change the two colours in `theme.py` instead |
| 6b | Applies the shared styling to a chart | Chart height and margins |
| 6c | The measured points | Marker size |
| 6d | The fitted line | Line width |
| 6e | The Nyquist chart. This is the one you drag a box on | Axis labels, equal aspect |
| 6f | The Bode chart, magnitude above phase | Panel spacing |
| 6g | The residuals chart | What counts as a residual |
| 6h | One small Nyquist per curve | Number of columns in the grid |
| 6i | Styling for exported charts | Grid, spines, tick colours |
| 6j | Exported Nyquist | Figure size |
| 6k | Exported Bode | Figure size |
| 6l | Exported residuals | Figure size |

## eis/export.py

Builds the ZIP.

| Section | What it does | Change it to |
| --- | --- | --- |
| 7a | The text of the README included in the ZIP | Reword it |
| 7b | Makes curve names safe for file names | Nothing usually |
| 7c | `parameters.csv` | Add a column |
| 7d | `capacitance.csv` | Add a column |
| 7e | `metrics.csv` | Add a quality measure |
| 7f | `pointwise.csv`, measured and fitted values at each frequency | Add a column |
| 7g | `sweeps.csv`, the detected curves table | Add a column |
| 7h | Renders one figure to PNG | Change the resolution |
| 7i | Assembles the ZIP | Add or remove a file from the download |

## eis/theme.py

Colours and chart styling. This file is identical to `theme.py` in Yiming's project so that
graphs from both tools match. If you change it here, copy it there:

```bash
shasum -a 256 eis/theme.py ../yiming/theme.py
```

Both lines must show the same value. `tests/test_theme.py` checks this automatically when
both projects sit side by side.

| Section | What it does |
| --- | --- |
| T1 | Background, text and gridline colours |
| T2 | The colour list used for separate series |
| T3 | Names for the first two colours, measured and fitted |
| T4 | The colour ramp used for ordered values, and the font |
| T5 | Marker and line sizes |
| T6 | Legend positions, margins, gridline on/off |
| T7 | Picks a colour from the list |
| T8 | Applies everything to an on-screen chart |
| T9 | The right hand axis, unused here |
| T10 | Applies everything to an exported chart |

## Things worth knowing

**The sign convention.** Impedance is `Z = Z' + jZ''`. BioLogic files store `-Im(Z)`, which
is positive for a normal capacitive response. That sign is flipped once, in Section 2m, and
everything after it carries the true `Z''`. Nyquist charts flip it back for display,
because plotting `-Z''` upward is the usual convention. Genuinely inductive points are kept,
not treated as errors.

**Invalid rows are dropped and counted.** Rows with zero, negative or missing frequency go,
and the count is shown on the page. In this lab's files that is 118 rows of 208 per file.

**Choosing points to fit.** Drag a box on the Nyquist chart to fit only those points. The
curve refits straight away. Use all points puts it back. The selection stays with the curve
when you change circuit, because which points are trustworthy is a property of the
measurement, not of the model.

**Pseudo-capacitance** is `C = Q^(1/alpha) x R^((1/alpha) - 1)`, from BioLogic application
note 20. It is only defined where a CPE sits in parallel with a resistor, so a blocking
electrode reports no value and says why. Zarc is the same branch written differently, giving
`C = tau / R`.

**Fitting is explicit.** Everything else on the page updates as you change it, but the fit
only runs when you press Fit, or when you drag a box on a chart. Change the circuit after
fitting and the old results stay on screen under a warning naming the circuit they came
from.

**One bad file never stops the rest.** An unreadable file is reported on its own and the
others still load. A curve that will not converge is reported and the others still fit.
