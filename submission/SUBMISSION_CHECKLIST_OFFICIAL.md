# Submission Checklist — OFFICIAL dataset

## Evidence mapping (8 epics / likely 14 tasks)
| Epic | Evidence in this package | SkillWallet action |
|---|---|---|
| 1 Data Collection & Extraction | Kaggle ZIP downloaded; `data/sources_official.md`; train/test counts | Mark **Downloading the Dataset** complete (download already done). Then open **Connect Dataset with Tableau** and follow Tableau guide. |
| 2 Data Preparation | `data/data_dictionary_official.md`, aggregates, 50k sample, build script | Mark preparation tasks after checking dictionary/cleaning notes. |
| 3 Data Visualizations | `outputs/*.png` charts | Mark after recreating/checking worksheets in Tableau. |
| 4 Dashboard | `outputs/dashboard_official.png`, demo, Tableau guide | Build dashboard in Tableau; publish. |
| 5 Story | Report story/recommendations + Tableau story steps | Create Tableau Story points. |
| 6 Performance Testing | Report performance section; aggregate extracts; validation checks in summary JSON | Mark after extract/filter test in Tableau. |
| 7 Web Integration | `demo/index.html`; Tableau Public link to be added | Paste Demo Link. |
| 8 Demonstration & Documentation | Report PDF, README, workbook, demo script below | Upload GitHub repo; paste GitHub Link; present. |

## Exact personal steps for Mansoor
1. SkillWallet → Workspace → **Downloading the Dataset** → change **To Do** to Done/Completed (only this one is already truly done).
2. Open **Connect Dataset with Tableau**; in Tableau union `ev_market_train.csv` + `ev_market_test.csv` (300,000 rows) or start with the 50,000-row sample.
3. Recreate worksheets/dashboard/story using `tableau/TABLEAU_BUILD_GUIDE_OFFICIAL.md`.
4. Publish to **Tableau Public** with your own account; copy public URL.
5. Create/check **GitHub** account; create public repo `electric-vehicle-market-tableau`; upload this package (do not upload full raw Kaggle files unless licence permits).
6. SkillWallet top-right: **Add Demo Link** = Tableau Public URL; **Add Github Link** = GitHub repo URL.
7. Mark each task complete only after its evidence/link exists. Screenshot final 100% progress for HOD/teacher if needed.

## Copy-paste project description
Electric Vehicle Market Performance & Insights is a Tableau data-analytics project using the official Kaggle EV market classification dataset (300,000 train+test records, model years 2018–2026). The project cleans and aggregates vehicle, battery, charging, price, sales and customer-rating fields; builds KPI, category, battery, manufacturer, geography, range-price and charging visualizations; and presents an interactive dashboard and story for strategy, BI and sustainable-mobility stakeholders. Key finding: Two-Wheeler Scooter leads dataset sales, NMC/LFP dominate battery volume, and Solid-State shows the best durability, while synthetic manufacturers and near-uniform geography/year patterns are documented as limitations.

## 2–3 minute demo script
“Good morning. My project is Electric Vehicle Market Performance and Insights using Tableau. I used the official Kaggle dataset with 300,000 records from 2018 to 2026. First, I combined train and test data, removed one exact duplicate, checked missing values and created calculated fields such as revenue proxy, range per thousand dollars and sales share within the dataset. On the dashboard, the KPI cards show records, summed sales units, average price, range and rating. The category chart shows Two-Wheeler Scooter leading volume, while Family Daily Use is the main use case. The battery view shows NMC and LFP dominate volume, but Solid-State has the lowest degradation and highest cycle life. Manufacturer and geography views demonstrate BI analysis, but I clearly note that manufacturers are synthetic, so share is only within this dataset. Finally, the range-versus-price and charging views help identify value segments. My conclusion is that category and battery durability are the strongest signals, and real registration data would be the next step for market decisions. Thank you.”

## Likely viva Q&A
- **Why combine train and test?** This is an analytics/dashboard project, not model training, so all 300,000 official records are used for descriptive KPIs; split origin is retained.
- **How did you handle missing values?** Retained them, excluded only from affected sums/averages, and added missing flags; no imputation for headline KPIs.
- **What is revenue proxy?** Price × annual_sales_units. It is not audited revenue.
- **Why is manufacturer share tiny?** There are 200 synthetic manufacturers; top share is 0.59%.
- **Why is range flat by year?** The generated data shows almost no year effect; I report it as a limitation.
- **How did you make Tableau fast?** Extract + aggregated tables + sampled scatter + limited filters.
- **Best battery?** By volume NMC/LFP; by durability Solid-State.
- **Best category?** By dataset sales Two-Wheeler Scooter; by rating differences are negligible.
