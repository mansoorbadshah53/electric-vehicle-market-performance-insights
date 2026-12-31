# Tableau Build Guide — OFFICIAL dataset

## 1. Connect the full official data
1. Unzip the Kaggle download. In Tableau Desktop/Public choose **Connect → Text File → ev_market_train.csv**.
2. Drag `ev_market_test.csv` into the union area (or use **New Union**) so Tableau unions train + test = 300,000 rows. If your Tableau Public version will not union two text files, use `data/ev_market_official_sample_50000.csv` for practice and the `data/agg_*.csv` files for the published dashboard.
3. Create an extract (**Data → Extract Data**) for performance. Hide unused ID/text fields after checking types.
4. Types: `model_year` = whole number/dimension; geography/category/battery/use case = dimensions; price/range/sales/rating/charging = measures. Geographic roles: `manufacturing_country` = Country; `market_region` is a custom region (do not force map matching).

## 2. Calculated fields (copy-paste)
```tableau
// Revenue Proxy
[price_usd] * [annual_sales_units]

// Range per $1,000
[range_km] / ([price_usd] / 1000)

// Sales Share (dataset)
SUM([annual_sales_units]) / TOTAL(SUM([annual_sales_units]))

// Rating Band
IF [customer_rating] >= 4.5 THEN "Above 4.5"
ELSEIF [customer_rating] >= 4 THEN "4.0–4.5"
ELSEIF [customer_rating] >= 3.5 THEN "3.5–4.0"
ELSE "Below 3.5" END

// Price Band
IF [price_usd] < 10000 THEN "Under $10k"
ELSEIF [price_usd] < 25000 THEN "$10k–$25k"
ELSEIF [price_usd] < 50000 THEN "$25k–$50k"
ELSEIF [price_usd] < 100000 THEN "$50k–$100k"
ELSE "Above $100k" END

// Range Band
IF [range_km] < 150 THEN "Under 150 km"
ELSEIF [range_km] < 300 THEN "150–300 km"
ELSEIF [range_km] < 450 THEN "300–450 km"
ELSE "Above 450 km" END
```

## 3. Worksheets
1. **KPI Records / Sales / Price / Range / Rating**: text tables with COUNTD(vehicle_id) or COUNT(records), SUM(annual_sales_units), AVG/MEDIAN(price), AVG(range), AVG(rating).
2. **Sales by Model Year**: columns model_year, rows SUM(annual_sales_units), dual axis AVG(range_km).
3. **Top Manufacturers**: manufacturer sorted by SUM(annual_sales_units), Top 12 filter, label Sales Share (dataset). Title must say “within synthetic dataset”.
4. **Category Sales + Rating**: category bars for SUM(sales), label AVG(customer_rating).
5. **Battery Mix & Durability**: pie/donut by battery_type using SUM(sales); bars for AVG(degradation) and AVG(cycle life).
6. **Region & Manufacturing Country**: two bar charts (or map for country) using SUM(sales).
7. **Range vs Price**: sampled scatter (use sample extract), price log axis, range rows, colour category, detail vehicle_id.
8. **Rating by Use Case**: bars AVG(customer_rating), fixed axis note because differences are tiny.
9. **Charging by Category**: bars AVG(max_dc_charging_kw), label AVG(charging_dc_fast_time_min).

## 4. Dashboard and story
- Dashboard size 1600×900. KPI row on top; category + battery in middle; year + charging below. Add filters: model_year, category, market_region, battery_type, price_band.
- Dashboard actions: Filter action from Category to Battery/Charging; Highlight action from Manufacturer.
- Story points: 1 KPI + limitation, 2 Category/use case, 3 Battery durability, 4 Manufacturer/geography, 5 Range-price value, 6 Recommendations.
- Caption on dashboard: “Synthetic manufacturers/models. Share = within official Kaggle dataset only.”

## 5. Performance for 300,000 rows
Use extract, aggregate before publishing, limit scatter marks, avoid COUNTD on every view, hide unused columns, use context filters sparingly, and test filter response after publishing.

## 6. Publish
**Server → Tableau Public → Save to Tableau Public**, sign in with your own account, name it “Electric Vehicle Market Performance & Insights — Mansoor Badshah”, copy the public URL, and paste it into SkillWallet **Add Demo Link**. Do not share your password.
