# REEF911

**Predicting Coral Bleaching from Thermal Stress and Satellite-Derived Ocean Productivity**  
CS 245 · Machine Learning

| Team member | Student ID | Contribution |
|---|---|---|
| **Tahreem Zahir Khan** | 503816 | Integration and model development |
| **Sarmad Saleem** | 505576 | Preprocessing and exploratory analysis |

**Instructors:** Dr. Junaid Younas (Instructor) · Iram Tariq Bhatti (Lab Engineer)

[Executed notebook](REEF911.ipynb) · [Model metrics](outputs/metrics/scores.csv) · [Paired differences](outputs/metrics/ablation.csv) · [Matching report](outputs/reports/integration.csv)

Can previous-month chlorophyll-a help identify bleaching at reef sites the model has never seen? On 3,442 held-out surveys, adding chlorophyll-a to a thermal random forest produced **36 fewer missed cases and 27 fewer false alarms**. The F1 gain was 0.0158. Once depth and turbidity were available, the forest's F1 changed by only −0.0002. The benefit depended on the model and available environmental information.

![Changes in F1 and paired bootstrap intervals for the two feature comparisons](outputs/figures/11_ablation.png)

## The REEF911 app

**An Intelligence System for Coral Reef Survival.** The interactive app turns the saved models and evaluation files into a marine research platform with five pages. It never retrains a model and never shows a number that the notebook did not produce.

![Ocean Observatory: hero, dataset statistics and global map](docs/screenshots/01-observatory.png)

| Page | What you can do |
|---|---|
| **01 · Ocean Observatory** | Explore an interactive globe or flat map of the real survey locations, with three layers: reef sites coloured by bleaching share, individual outcomes, and a 2° hotspot grid. You can filter by satellite match status. Ecoregion hotspots carry 95% Wilson intervals. An environmental timeline (filterable by year and basin) plots bleaching share with its interval against survey effort, heat stress or chlorophyll-a. The research objective panel quotes the live ablation result. |
| **02 · Reef Risk Simulator** | Drive the saved pipelines with environmental sliders in real units: °C, °C·weeks, mg/m³ on a log scale, m. Scenarios start from real *held-out* surveys and show their recorded outcome. A coral illustration loses its pigment as the fused model's probability rises. Two animated gauges compare the models **without and with chlorophyll-a**. A thermal-stress indicator places the DHW on NOAA Coral Reef Watch alert levels. The explanations come from the fitted model itself: exact log-odds terms for logistic regression, and one-at-a-time median substitution for the forest and KNN. A **"model estimate vs. validated reality"** panel reports how often held-out surveys with a similar score actually bleached. A risk landscape scores a 36 × 36 grid of heat × chlorophyll-a. |
| **03 · Ocean Intelligence** | Map the geographic distribution of chlorophyll-a and its seasonal cycle by hemisphere. Plot heat stress against chlorophyll-a for every matched survey. **Box or lasso a region** to filter the bleaching-rate grid, the KPI ribbon, the density curves and the split violins together. Basin, year and hemisphere filters apply to every panel. |
| **04 · Model Laboratory** | Select any feature set and model. The page shows a leaderboard heatmap across all 20 models, a confusion matrix, and interactive ROC and precision–recall curves comparing all models or the same model with and without chlorophyll-a. It also shows the actual Δ F1, Δ recall and Δ ROC-AUC with paired site-bootstrap intervals, dumbbell and forest-plot charts of the chlorophyll-a effect, permutation importance, score distributions by outcome, error medians and the grouped-CV tuning table. A plain-language interpretation is generated from the numbers. |
| **05 · Behind the Science** | Step through an animated integration pipeline with counts read from the audit reports. Further panels cover the satellite-to-reef matching geometry, the real distribution of match distances, an interactive preceding-month timeline, the coverage funnel and selection check, and a map of real site groups showing the site-grouped split. The research findings are **regenerated from `scores.csv` and `ablation.csv` on every load**. The page ends with limitations, future work and the team. |

<table><tr>
<td width="50%"><img src="docs/screenshots/02-simulator-heat.png" alt="Reef Risk Simulator in a severe heat-stress scenario: bleached coral, paired gauges, NOAA alert level"></td>
<td width="50%"><img src="docs/screenshots/04-laboratory-ablation.png" alt="Model Laboratory: chlorophyll-a effect with paired bootstrap intervals"></td>
</tr><tr>
<td><sub>Simulator, starting from a held-out survey under severe heat stress (its recorded outcome: bleaching). The coral has drained of colour, and both models agree.</sub></td>
<td><sub>The research question in one view: identical models and sites, with and without chlorophyll-a.</sub></td>
</tr></table>

<details><summary><b>More screenshots</b></summary>

![Observatory map and hotspots](docs/screenshots/01-observatory-map.png)
![Reef Risk Simulator](docs/screenshots/02-simulator.png)
![Ocean Intelligence](docs/screenshots/03-intelligence.png)
![Model Laboratory](docs/screenshots/04-laboratory.png)
![Behind the Science](docs/screenshots/05-science.png)

</details>

**Run it on your own machine.** The processed survey table, the fitted models and the held-out predictions are committed, so the full app runs straight after cloning. You don't need to download data or rerun the notebook. Use Python 3.11 or newer. The pinned scikit-learn version matters because the fitted models are loaded from `models/*.joblib`.

```powershell
git clone https://github.com/tahreemzahirk2005/REEF911.git
cd REEF911
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-app.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

On macOS or Linux, use `.venv/bin/python` in place of the Windows path. The app opens at http://localhost:8501.

**Design and integrity principles**

- *One colour, one meaning.* Turquoise always means "no recorded bleaching" and coral always means "bleached". The four learned models use a separate categorical set, checked for colour-vision deficiency and contrast on the dark surface, and every line also has its own dash style. The notebook figures use light-paper steps of the same hues.
- *Real data only.* Maps, distributions and timelines read `data/processed/eligible.csv`. Model views read `outputs/metrics/`. The simulator reads `models/*.joblib`. Nothing is simulated or mocked. The coral drawing is labelled as illustrative.
- *Estimate ≠ validated risk.* Every gauge sits beside held-out recall, precision and ROC-AUC, plus an empirical check of the score against real outcomes. Probabilities are explicitly described as uncalibrated.
- *Fast and safe.* Data and models are cached (`st.cache_data` / `st.cache_resource`), and interactive controls use `st.fragment` so a slider or filter reruns only the affected panels. A slider move only scores the saved pipelines — no retraining — and batches scenario, explanation and landscape scoring into combined `predict_proba` calls. If an artifact is missing (for example, after deleting `models/`), the affected view or section shows a helpful empty state instead of an error.
- *No paid services.* Plotly maps use built-in Natural Earth geometry. There are no API keys or tile servers. Fonts load from Google Fonts, and system fonts are the offline fallback.

To refresh the screenshots, start the app on port 8611 and run `python scripts/capture_screenshots.py --full`. This needs `pip install playwright` and drives the locally installed Chrome.

## Reproduce the project

The notebook includes all outputs. To inspect them, open it directly on GitHub or in Jupyter. To rerun, use Python 3.14 with the pinned packages. Run commands from the repository root. A fresh clone includes the processed survey table, fitted models and saved outputs needed to run the app; the raw survey CSV and NOAA cache are not committed, so add them before rerunning the pipeline.

### Fresh installation on Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Place the unmodified [BCO-DMO 773466 survey CSV](https://www.bco-dmo.org/dataset/773466/description) at `global_bleaching_environmental.csv` in the root or point `coral_csv` in [config.yaml](config.yaml) at that file. The downloader checks the public release by SHA-256 before making any location requests. Do not resave the input in Excel.

```powershell
.\.venv\Scripts\python.exe download_data.py
.\.venv\Scripts\python.exe run_notebook.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The first command requests NOAA data and creates the integration outputs. It checkpoints each validated batch and reuses the cache on restart. Run just one downloader at a time. The second command executes the notebook from top to bottom and writes an HTML reading copy to `outputs/reports/REEF911.html`. Alternatively, run `.\.venv\Scripts\python.exe -m jupyterlab REEF911.ipynb` and choose **Restart Kernel and Run All Cells**. On macOS or Linux use `.venv/bin/python` instead of the Windows executable path.

### Interactive app

See [The REEF911 app](#the-reef911-app) above. It runs from a fresh clone using the committed artifacts. Rerunning the notebook regenerates those artifacts, and the app picks up the new versions. The app's probabilities have no independent calibration study and should not guide operational alerts.

## Data and integration

| Source | Fields and scope |
|---|---|
| [Global bleaching and environmental data](https://www.bco-dmo.org/dataset/773466/description) | 41,361 rows, 62 columns, 1980–2020. Percent_Bleaching > 0 means bleached. Zero means no recorded bleaching. Missing and invalid outcomes are excluded. |
| [NASA Aqua MODIS, 2018 processing](https://doi.org/10.5067/AQUA/MODIS/L3M/CHL/2018) through [NOAA OceanWatch](https://oceanwatch.pifsc.noaa.gov/erddap/info/aqua_chla_monthly_2018_0/index.html) | `aqua_chla_monthly_2018_0`, monthly `chlor_a` in mg/m³, July 2002–April 2022, 1/24° spacing, 4,320 × 8,640 centers. |

**Committed data and attribution.** The repository includes `data/processed/eligible.csv`. This is a derived table of the 19,266 eligible surveys in the satellite period, with matched chlorophyll-a values for 17,152 of them. It is provided so that the app runs anywhere. The raw source CSV and the NOAA download cache are not committed. The survey data come from BCO-DMO dataset 773466, *Bleaching and environmental data for global coral reef sites from 1980–2020* (van Woesik, Burkepile, Kratochwill, Rauch). Cite it with the accompanying paper: van Woesik, R., & Kratochwill, C. (2022). A global coral-bleaching database, 1980–2020. *Scientific Data*, 9(1). https://doi.org/10.1038/s41597-022-01121-y. The chlorophyll-a values are NASA Aqua MODIS data served by NOAA OceanWatch.

The NOAA request sends only satellite cell centers and preceding-month timestamps to [ERDDAP](https://oceanwatch.pifsc.noaa.gov/erddap/convert/interpolate.html). The server receives no bleaching outcomes, site IDs or documents. The code reads the time and grid axes, converts longitude conventions, ranks local cells by Haversine distance and asks for the nearest center with `Nearest/1`. It examines another center only when the closer options are unusable. No global chlorophyll raster is downloaded. No missing value is filled from another month.

The default **5 km** cap is about one nominal pixel spacing. Change `max_distance_km` in `config.yaml` to test sensitivity, rerun the downloader, then rerun the notebook. The narrative and results below refer to the published 5 km run. A modified configuration may require updating them.

| Step | Count |
|---|---:|
| Source rows | 41,361 |
| In temporal overlap before label filtering | 33,361 |
| Missing labels across the archive | 6,846 |
| Labeled rows outside preceding-month coverage | 4,047 |
| Overlapping labeled rows | 30,468 |
| Redundant sample rows | 11,202 |
| Distinct eligible site–sample surveys | 19,266 |
| Distinct satellite cells with month requested, including fallback and missing readings | 14,615 |
| Matched surveys, from 8,139 site IDs | **17,152 (89.03%)** |
| No valid pixel in range | 2,114 |

The archive includes multiple substrate rows for some sampling events. We check agreement on predictors, date, coordinates and binary outcome before retaining one row per site and sample. The audit preserves source row numbers and original IDs. Of the successful matches, 3,913 needed a farther valid pixel. Median distance was 2.07 km and the 95th percentile was 4.07 km.

![Survey matching coverage by location, year and distance](outputs/figures/04_coverage.png)

## Study design

- **A and B** use survey-time temperature, SSTA, TSA and both degree heating week variables. B adds satellite chlorophyll-a.
- **C and D** add depth and turbidity to A and B respectively. The same 17,152 matched surveys enter all four experiments.
- **Site separation** keeps all observations from each site together and groups aliases with identical coordinates. A seeded 80/20 group split gives 13,710 training and 3,442 test surveys. No site IDs overlap. Nearby but distinct sites can still share environmental conditions.
- **Training** uses three stratified group folds to select settings by F1. A scikit-learn pipeline fits median imputation and standardization within each training fold. Nonnegative skewed indicators use log1p. Identifiers, severity, percentages, comments, source and coordinates never enter the feature matrix.
- **Evaluation** uses the default decision rules and continuous scores. A paired bootstrap resamples entire test site groups 1,000 times. It measures sensitivity to the held-out sites with fitted models fixed. The intervals are unadjusted for multiple comparisons.

## Results at held-out sites

| Random forest | F1 | Recall | ROC-AUC | Missed cases | False alarms |
|---|---:|---:|---:|---:|---:|
| A · Thermal | 0.7698 | 0.7922 | 0.8124 | 415 | 531 |
| B · Thermal + chlorophyll-a | 0.7856 | 0.8102 | 0.8285 | 379 | 504 |
| C · Thermal + depth + turbidity | **0.7977** | 0.8202 | 0.8384 | 359 | 472 |
| D · All eight predictors | 0.7975 | **0.8212** | **0.8439** | 357 | 476 |

| Learner | B − A F1 | 95% site interval | D − C F1 | 95% site interval |
|---|---:|---:|---:|---:|
| Class-prior reference | 0.0000 | [0.0000, 0.0000] | 0.0000 | [0.0000, 0.0000] |
| Logistic regression | −0.0038 | [−0.0103, +0.0023] | −0.0001 | [−0.0072, +0.0066] |
| K-nearest neighbors | +0.0050 | [−0.0065, +0.0162] | +0.0050 | [−0.0051, +0.0153] |
| Linear SVM | +0.0011 | [−0.0030, +0.0056] | +0.0014 | [−0.0054, +0.0082] |
| Random forest | **+0.0158** | **[+0.0057, +0.0261]** | −0.0002 | [−0.0087, +0.0075] |

These are absolute changes. For example, +0.0158 equals 1.58 points on a 100-point scale. The dummy flags every survey, yielding 100% recall and zero specificity. The forest was the only learner with a primary F1 interval entirely above zero. No supplementary F1 interval excluded zero. Ranking can behave differently. KNN gained 0.0132 ROC-AUC in D versus C.

### Interpretation and limits

Chlorophyll-a is an indirect proxy for surface productivity and correlates strongly with turbidity in the matched sample (Spearman ρ = 0.83). The environmental forest may already have access to related information. These predictive comparisons do not establish causation.

Bleaching prevalence was 58.3% among matched surveys and 45.0% among unmatched surveys. Cloud, coastal masks, water optics and uneven monitoring coverage can affect who enters the analysis. Thermal measurements refer to the survey period. Turbidity is a historical site descriptor whose averaging window may extend beyond a given survey. A prospective warning study would require predictors available before an alert and separate validation on future years and regions.

## Repository guide

| Path | Contents |
|---|---|
| `REEF911.ipynb` | Executed study, interpreted results and 14 figures |
| `download_data.py`, `src/data_loading.py`, `src/integration.py` | Public input check, sample audit, batched satellite lookup and spatial matching |
| `src/preprocessing.py`, `src/training.py`, `src/evaluation.py` | Fold-safe pipelines, search, attribution and site bootstrap |
| `src/visualization.py`, `outputs/figures/` | Figure code and 300 DPI exports |
| `outputs/metrics/`, `outputs/reports/` | Held-out predictions, split, scores, classification reports, ROC and PR data, tuning results, importance, errors and integration audit |
| `data/processed/eligible.csv` | Committed eligible surveys with matched chlorophyll-a, used by the app. `data/raw/` and the other processed files are local only |
| `models/` | Committed fitted pipelines (`*.joblib`) and example rows, used by the simulator |
| `app.py`, `views/`, `reefui/`, `.streamlit/` | Five-page Streamlit app: router, page scripts, theme / data loaders / SVG components, dark theme config |
| `docs/screenshots/`, `scripts/capture_screenshots.py` | Real app screenshots for this README and the script that captures them |
| `tests/` | Integration, leakage, model and app checks (every page renders; explanations match the fitted models) |

## GitHub and data handling

The repository commits the code, executed notebook, figures, aggregate metrics, the processed eligible table, fitted pipelines, row-level predictions and the split ledger needed to run and verify the app. The [ignore rules](.gitignore) exclude root-level source CSV/PDF/DOCX inputs, `data/raw/` and intermediate processed tables, NOAA network files, temporary outputs, virtual environments, caches and local secrets. Check `git status --short --untracked-files=all` before committing. Keep source data under the data providers' own terms.
