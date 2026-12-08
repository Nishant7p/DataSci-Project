<div align="center">

# Do multi-listing hosts drag ratings down?

**Evidence from 91,954 London Airbnb listings**

CSE558 Data Science &middot; Monsoon 2026 &middot; IIIT-Delhi &middot; Midterm (statistical inference) and end-term (training on a summary)

![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-notebook-F37626?logo=jupyter&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-3.1-150458?logo=pandas&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-1.18-8CAAE6?logo=scipy&logoColor=white)
![statsmodels](https://img.shields.io/badge/statsmodels-0.15-4B8BBE)
![Data licence](https://img.shields.io/badge/data-CC%20BY%204.0-lightgrey)

</div>

One in four London Airbnb listings is run by a host with ten or more properties. Do guests rate
those listings differently from homes run by someone with a single listing? And does a
description stuffed with words like *stunning* and *luxury* come back to bite a listing when
guests judge whether it matched its page? We answer both questions with pre-registered
hypothesis tests on the Inside Airbnb London snapshot of 17 September 2026.

## Contents

- [Key results](#key-results)
- [What the data looks like](#what-the-data-looks-like)
- [How we did it](#how-we-did-it)
- [End-term: training on a summary of the data](#end-term-training-on-a-summary-of-the-data)
- [Dataset](#dataset)
- [Reproduce the results](#reproduce-the-results)
- [Repository structure](#repository-structure)
- [Team](#team)

## Key results

- **Large hosts rate lower, by a margin that matters.** Within the same borough and bedroom
  count, a home run by a host with 10+ London listings scores **0.145 star lower** than one run
  by a single-listing host (95% CI 0.122 to 0.168 lower). We had set 0.10 star as the smallest
  gap worth caring about before running any test.
- **They miss the Superhost bar far more often.** 65.5% of large-host homes fall below Airbnb's
  4.8 rating bar, against 34.6% of single-host homes: **3.2 times the odds** after holding borough
  and size fixed.
- **The finding survives three different designs.** Comparing listings within strata,
  clustering standard errors by host, and counting every host only once all give a gap of 0.15
  to 0.16 star.
- **Hype in descriptions does not matter.** Listings with two or more superlatives score
  **+0.008 star** on accuracy. The difference is statistically detectable, but about a tenth of
  what a guest could notice.

<p align="center">
  <img src="outputs/figures/fig5_test_summary.png" alt="Estimates and 95% intervals for the four tests" width="640">
  <br>
  <sub>Each dot is an estimate with its 95% interval. Shaded bands mark differences we decided in advance were too small to matter.</sub>
</p>

| Test | Question | Method | Estimate (95% CI) | Holm-adjusted p | Verdict |
|:---:|---|---|---|---|---|
| T1 | P1 | within-stratum gap, host-clustered standard errors | -0.145 star (-0.168, -0.122) | 2.3e-34 | reject H0, matters |
| T2 | P1 | Cochran-Mantel-Haenszel, share below 4.8 | odds ratio 3.22 (2.97, 3.49) | 1.1e-183 | reject H0, matters |
| T3 | P1 | Welch t-test on host-level means | -0.164 star (-0.182, -0.146) | 1.0e-55 | reject H0, matters |
| T4 | P2 | stratified permutation test | +0.008 star (+0.0004, +0.016) | 0.044 | reject H0, too small to matter |

The full write-up, with every test's hypotheses, alternatives and limitations, is
[`report/report.pdf`](report/report.pdf).

## What the data looks like

All four figures come from the exploration split only. The tests above used the other 70% of
hosts, which we did not look at until the hypotheses were fixed.

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="outputs/figures/fig2_host_concentration.png" alt="Share of hosts and listings by portfolio size">
      <br><sub><b>Few hosts, many listings.</b> Hosts with 10+ London listings are 1.7% of hosts but run 25.1% of listings.</sub>
    </td>
    <td width="50%" valign="top">
      <img src="outputs/figures/fig1_rating_ecdf.png" alt="Rating distribution for single and large hosts">
      <br><sub><b>A visible gap.</b> 70.9% of large-host homes sit below the 4.8 Superhost bar, against 33.8% of single-host homes.</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="outputs/figures/fig3_large_share_by_borough.png" alt="Share of entire homes run by large hosts in each borough">
      <br><sub><b>Location confounds it.</b> Large hosts run 5% of homes in Bexley but 72% in the City of London, so every comparison holds borough fixed.</sub>
    </td>
    <td width="50%" valign="top">
      <img src="outputs/figures/fig4_accuracy_by_hype.png" alt="Accuracy score by number of hype words">
      <br><sub><b>Hype barely moves accuracy.</b> Mean accuracy stays within 0.025 star of the no-hype level at every count.</sub>
    </td>
  </tr>
</table>

## How we did it

```mermaid
flowchart LR
    A["Inside Airbnb London<br/>91,954 listings x 90 columns"] --> B["Clean<br/>parse, flag, de-duplicate"]
    B --> C{"Split by host<br/>seed 558"}
    C -- "30% of hosts" --> D["Exploration<br/>figures, choices"]
    C -- "70% of hosts" --> E["Confirmation<br/>held out"]
    D --> F["Pre-registration<br/>hypotheses fixed"]
    F --> G["Four tests<br/>+ Holm correction"]
    E --> G
    G --> H["Report"]
```

### Data preparation

The raw file needed real work. Every step, and the reason for it, is logged in
[`outputs/tables/prep_log.csv`](outputs/tables/prep_log.csv).

- **Prices** were stored as text with a `$`, even though Airbnb's own quotes give the currency as
  GBP. We parsed them to numbers.
- **35% of prices were missing**, but not at random: 87% of those listings had no availability
  at all, so we flagged them instead of inventing prices.
- **179 units were listed twice.** 95 of the copies belonged to large hosts, the very group we
  study, so leaving them in would have counted those hosts twice.
- **15 columns were completely empty**, bathrooms existed only as free text in 47 forms, and 7
  listings had impossible rating averages below 1 star.
- After encoding, the table is **91,775 x 219 = 20.1 million cells**, well above the course's 3
  million floor. The full data dictionary is in [`docs/data_dictionary.md`](docs/data_dictionary.md).

### The tests, and why these ones

| Test | Why this test | Also compared |
|---|---|---|
| T1 | A large operator's listings are not independent, so standard errors are clustered by host, and comparisons stay inside borough-by-bedroom strata | Welch and pooled t, Mann-Whitney, stratified permutation |
| T2 | A yes/no outcome compared across 96 strata | pooled chi-square, two-proportion z, Fisher, Breslow-Day check |
| T3 | Counting each host once removes dependence by design rather than by a model | pooled t, Mann-Whitney, permutation |
| T4 | Accuracy scores are bounded and bunched near 5, so a permutation test avoids assuming normality | Welch t, Mann-Whitney, Spearman dose-response |

> [!NOTE]
> Hypotheses, significance level, sidedness, test choice and the smallest difference that
> matters were all written to [`docs/preregistration.json`](docs/preregistration.json) before any
> test touched the confirmation data. The notebook prints that file's SHA-256 before testing, and
> a Holm correction controls the error rate across all four tests.

<!-- endterm:start -->
## End-term: training on a summary of the data

The end-term uses the same snapshot with a new question. Can we predict which established listings fall below
Airbnb's 4.8 bar, and how small a weighted sample of the training rows trains the same model? Everything below comes
from [`notebooks/endterm_scalable_training.ipynb`](notebooks/endterm_scalable_training.ipynb). The numbers are in
[`outputs/endterm/tables/`](outputs/endterm/tables) and the figures in [`outputs/endterm/figures/`](outputs/endterm/figures).

### Setup

We keep the 38,602 listings with at least 10 reviews and a valid rating, from 22,383 hosts, and
predict whether the rating is below 4.8 (47.6% are). After encoding there are 215
features, so 38,602 x 215 = 8,299,430 cells. Two kinds of column would give the answer away
and were dropped: the rating's six sub-scores, and the Superhost badge, which Airbnb only gives to hosts rated 4.8 or
more. 22.4% of Superhosts miss the bar, against
60.1% of everyone else.

The data is split once, before anything else: 80/20 by host, stratified on the target, seed 558. That gives
30,885 training and 7,717 test listings, with no host on both sides. The test set is only
used for scoring. The model is L2-regularised logistic regression with C = 0.01, picked by 5-fold
cross-validation on the training rows with folds grouped by host. A full fit takes 418 ms
on one thread of an Apple M1.

| Model (full training set) | Setting | Accuracy | F1 | AUC | Log-loss | Fit time (one fit) |
|---|---|---|---|---|---|---|
| Logistic regression (L2) | C = 0.01 | 71.9% | 70.0% | 0.794 | 0.548 | 0.39 s |
| Majority class | always 'not below 4.8' | 52.4% | 0.0% | 0.500 | 0.692 | 0.00 s |
| Decision tree | max depth 4 | 67.8% | 64.2% | 0.737 | 0.599 | 0.34 s |
| Gradient-boosted trees | 15 leaves, 356 trees | 72.9% | 71.1% | 0.810 | 0.529 | 18.20 s |
| Random forest | 300 trees, leaf 1 | 72.2% | 69.2% | 0.800 | 0.550 | 27.04 s |

Logistic regression is about a point behind boosted trees. We use it because its loss is convex, so there is one
optimum to measure every summary against, and row weights go straight into the loss.

### Methods compared (7 sizes from 250 to 16,000 rows, 5 runs each with new seeds)

| Method | Rows drawn | Weight |
|---|---|---|
| Uniform (baseline) | m rows without replacement | n/m |
| Root ridge leverage | m i.i.d. draws, p proportional to sqrt(ridge leverage) + 1/n | 1/(m p) |
| Coreset (course recipe) | 5 rough models on 1,000 rows each, s_i = max_t f_i/F + 1/n, m i.i.d. draws with p = s/S | 1/(m p) |
| **Ours** | the same sensitivities, drawn without repeats by systematic PPS with pi_i = min(1, c s_i) | 1/pi_i |

### Results

We would train on 8,000 rows, 26% of the training set, a size picked on the training folds.
On the test set that costs 0.29 points of accuracy and changes F1 by
+0.01 points. A fit takes 238 ms instead of
418 ms. Uniform sampling at the same size takes 105 ms.

Per row, sensitivity sampling without repeats does better than uniform. Uniform needs about
10,400 rows to reach our training gap at 8,000, and our gap
is lower in at least 90% of the 25 run pairs from 2,000 rows up. The course coreset draws i.i.d. and is
clearly ahead only at 4,000. On test accuracy every method is within noise at 8,000 rows.

The ceiling on this data is low. To first order, even the best i.i.d. sampling probabilities could save only
1.48x the rows of uniform. Sensitivity at the optimum gets 1.31x
and root leverage 1.06x. A row moves the fit when the model gets it wrong, so its pull
tracks its loss (log correlation 0.96). Leverage tracks it at 0.15.

The coreset recipe gave a largest roughness alpha of 1.44 and a total sensitivity
S = 3.02. For every method the parameter error falls at about half the rate of the training gap (slope
ratios 0.52, 0.47, 0.50 over 2k to 16k rows), as a quadratic bowl
around the optimum predicts. Across all runs the gap divided by its quadratic term has median
0.93.

| m | share | build ms | train ms | ours speed-up | coreset speed-up | uniform speed-up | uniform gap / ours | uniform gap / coreset |
|---|---|---|---|---|---|---|---|---|
| 250 | 1% | 123 | 13 | 3.0x | 2.9x | 30.3x | 0.92x | 0.89x |
| 500 | 2% | 146 | 16 | 2.6x | 2.7x | 24.2x | 1.28x | 0.92x |
| 1,000 | 3% | 122 | 19 | 3.0x | 3.0x | 22.4x | 1.05x | 1.05x |
| 2,000 | 6% | 120 | 28 | 2.8x | 2.8x | 14.6x | 1.14x | 1.07x |
| 4,000 | 13% | 122 | 42 | 2.6x | 2.6x | 10.0x | 1.50x | 1.17x |
| 8,000 | 26% | 141 | 97 | 1.8x | 1.9x | 4.0x | 1.53x | 1.00x |
| 16,000 | 52% | 117 | 167 | 1.5x | 1.7x | 2.5x | 1.56x | 0.57x |

<p align="center">
  <img src="outputs/endterm/figures/plot1_test_accuracy.png" alt="Plot 1: test accuracy against summary size" width="410">
  <img src="outputs/endterm/figures/plot3_train_gap.png" alt="Plot 3: training gap against summary size" width="410">
</p>

[`notebooks/midterm_sidedness_check.ipynb`](notebooks/midterm_sidedness_check.ipynb) follows up the midterm. It shows why
the four tests were two-sided and runs the one-sided margin and equivalence tests that do fit those questions.
<!-- endterm:end -->

## Dataset

| | |
|---|---|
| Source | [Inside Airbnb](https://insideairbnb.com/get-the-data/), London, England, United Kingdom |
| Snapshot | compiled 17 September 2026 |
| File | [`listings.csv.gz`](https://data.insideairbnb.com/united-kingdom/england/london/2026-09-17/data/listings.csv.gz) (detailed listings, 48 MB) |
| Size | 91,954 listings x 90 columns |
| SHA-256 | `8017870734a9bffa1b424937372e5f02f8c4a114e5060534d7423be5fd718b4c` |
| Licence | CC BY 4.0 |

The raw file is not committed. The notebook downloads it and checks the SHA-256 above. Inside
Airbnb keeps about a year of snapshots online, after which this one can be requested from their
archive.

## Reproduce the results

You need Python 3.13 (we used 3.13.15 on macOS), an internet connection for the 48 MB download,
and about a minute.

```bash
git clone https://github.com/Nishant7p/DataSci-Project.git
cd DataSci-Project
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# run the full analysis from a clean kernel
jupyter nbconvert --to notebook --execute --inplace notebooks/midterm_analysis.ipynb

# end-term (about 8 minutes, single-threaded) and the midterm one- vs two-sided follow-up
jupyter nbconvert --to notebook --execute --inplace notebooks/endterm_scalable_training.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/midterm_sidedness_check.ipynb

# unit tests, plus checks that every key number in the report matches the outputs
python -m pytest -q
```

Every random step uses seed **558**, so a re-run reproduces every table byte for byte. To rebuild
the report, run `tectonic report/report.tex`, or upload the `report/` folder to Overleaf and
compile with pdfLaTeX.

## Repository structure

```
notebooks/midterm_analysis.ipynb   the full analysis, executed, with outputs
notebooks/endterm_scalable_training.ipynb
                                   end-term: split, model, sampling, coreset, Plots 1 to 5
notebooks/midterm_sidedness_check.ipynb
                                   why the midterm tests are two-sided; margin and TOST tests
src/
  prep.py                          download, checksum, cleaning, split, encoding
  stats_tests.py                   clustered fixed-effects t, Cochran-Mantel-Haenszel,
                                   stratified permutation and bootstrap, Welch, Holm
  dictionary.py                    data dictionary specification
  figures.py                       all midterm figures
  endterm_data.py                  end-term population, target, split and feature pipeline
  coreset.py                       objective, uniform, leverage, sensitivity coreset, PPS
  scaling.py                       tuning, model comparison, the size grid, theory, timing
  endterm_figures.py               Plots 1 to 5, sensitivity histogram, checks
tests/                             unit tests and report-consistency checks (pytest)
docs/                              data dictionary and pre-registered hypotheses
outputs/
  tables/                          every number used in the report (JSON, CSV)
  figures/                         Figures 1 to 5 (PDF and PNG)
  endterm/tables, endterm/figures  every end-term number and plot
report/                            report.tex, report.pdf and the figures it uses
```

## Team

Group **Setitirum**

| Name | Roll no. | Worked on |
|---|---|---|
| Nischay Soni | 2023353 | data sourcing, size check, data dictionary |
| Nishant Tomer | 2023355 | cleaning pipeline, before-and-after audit |
| Sarthak | 2023490 | exploration split, EDA figures, problem statements |
| Syed Musa Kazim | 2023543 | pre-registration, Tests 1 and 2 |
| Yash | 2023605 | Tests 3 and 4, limitations, README |

Data from [Inside Airbnb](https://insideairbnb.com), used under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
