# Electric Vehicle Market Performance & Insights

![Dashboard](outputs/dashboard_official.png)

Tableau data-analytics project by **Mansoor Badshah**, built from the official SkillWallet/Kaggle dataset.

## Official source
- Kaggle: https://www.kaggle.com/datasets/tharishreddy22/electric-vehicle-market-classification-dataset?resource=download
- Downloaded: 2026-12-31
- Train: 200,000 rows; Test: 100,000 rows; clean combined: 299,999 records.

> **Important limitation:** manufacturers/models appear synthetic/fictional and geography/year patterns are near-uniform. “Sales share” in this project means share **within this dataset**, not real-world market share. Summed `annual_sales_units` and revenue proxy must not be presented as verified market size or company revenue.

## Key insights (computed from official data)
- Dataset sales units sum to **2.32B** across 296,982 non-missing sales records.
- **Two-Wheeler Scooter** leads categories with **11.2%** of dataset sales; Family Daily Use leads use cases with **39.6%**.
- **NMC** and **LFP** dominate battery volume; **Solid-State** has the lowest average 5-year degradation (**7.4%**) and highest cycle life.
- Average price is **$64,951** (median $42,813); average range is **324 km**; average rating is **4.09/5**.
- Range by model year is essentially flat (324 km in 2018 to 325 km in 2026), a synthetic-data warning.
- Top manufacturer **AmpereWorks** has only **0.59%** dataset share across 200 fictional manufacturers.

## Project structure
```text
analysis/build_official_project.py   Reproducible build script
data/agg_*.csv                       Tableau-ready aggregate tables
data/ev_market_official_sample_50000.csv  Stratified extract for GitHub/Tableau practice
outputs/dashboard_official.png       Dashboard preview
outputs/*Report.pdf                  Full project report
outputs/EV_Official_Analysis_Workbook.xlsx
demo/index.html                      Self-contained interactive demo
tableau/TABLEAU_BUILD_GUIDE_OFFICIAL.md
submission/SUBMISSION_CHECKLIST_OFFICIAL.md
```

## Run
```bash
python analysis/build_official_project.py --input /path/to/kaggle-archive.zip
```
The script rebuilds aggregates, sample, charts, dashboard, workbook, report, demo and docs.

## Tableau
Follow `tableau/TABLEAU_BUILD_GUIDE_OFFICIAL.md`: union train+test for the full 300,000-row source, create calculated fields, build worksheets/dashboard/story, publish to Tableau Public, then paste the public link as SkillWallet Demo Link.

## Author
Mansoor Badshah — Data Analytics with Tableau project.
