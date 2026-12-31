# Data dictionary — OFFICIAL dataset

Source: https://www.kaggle.com/datasets/tharishreddy22/electric-vehicle-market-classification-dataset?resource=download  
Downloaded: 2026-12-31  
Files: `ev_market_train.csv` (200,000 rows), `ev_market_test.csv` (100,000 rows), 37 source columns.  
Clean combined analysis set: 299,999 records after removing 1 exact duplicate.

## Source fields
| Field | Meaning / Tableau type |
|---|---|
| vehicle_id | Record identifier (dimension) |
| model_name, manufacturer | Synthetic model/manufacturer names (dimensions) |
| model_year | Model year, 2018–2026 (dimension/continuous) |
| manufacturing_country, market_region | Geography dimensions |
| category | Vehicle category (15 values) |
| battery_capacity_kwh, battery_type, battery_cycle_life, battery_degradation_pct_5yr | Battery specification and durability |
| range_km, efficiency_wh_per_km | Range and efficiency |
| motor_power_kw, torque_nm, num_motors, drivetrain, top_speed_kmph, acceleration_0_100_sec | Performance |
| max_dc_charging_kw, charging_dc_fast_time_min, charging_ac_time_hr, num_charging_ports | Charging |
| num_seats, weight_kg, cargo_capacity_liters | Practicality |
| price_usd, insurance_cost_usd_yearly, warranty_years, resale_value_pct_3yr | Ownership economics |
| safety_rating_stars, autonomous_level, infotainment_screen_inch | Features/safety |
| co2_saved_tons_per_year | Environmental field in source |
| annual_sales_units | Sales units attached to each record; summed values are dataset totals, not verified market totals |
| customer_rating | Rating out of 5 |
| recommended_use_case | Intended use segment |

## Derived fields
- `dataset_split`: train/test origin.
- `revenue_proxy_usd = price_usd × annual_sales_units` (proxy only).
- `range_per_1000usd_km = range_km / (price_usd/1000)`.
- `range_per_kwh_km = range_km / battery_capacity_kwh`.
- `sales_share_dataset_pct = 100 × annual_sales_units / total annual_sales_units`.
- `rating_band`, `price_band`, `range_band`, `charging_band`: dashboard grouping fields.
- `sales_missing_flag`, `rating_missing_flag`: data-quality flags.

## Cleaning decisions
- Missing values by column: {'battery_cycle_life': 5814, 'resale_value_pct_3yr': 9160, 'infotainment_screen_inch': 4608, 'annual_sales_units': 3017, 'customer_rating': 5908}. They were retained; affected sums/averages exclude missing values. No imputation for headline KPIs.
- Outliers retained. Sales p99 = 59,940; max = 1,066,612; 797 records exceed 100,000.
- Manufacturer/model names appear synthetic/fictional. Never label dataset share as real-world market share.
