# Part B: Business Case Analysis — Promotion Effectiveness

## B1. Problem Formulation

### B1(a) — ML Problem Formulation

**Target variable:** `items_sold` — the number of items sold during a store-month-promotion combination.

**Input features:** store_size, location_type, competition_density, monthly footfall, 
customer demographics, promotion_type, is_weekend, is_festival, month, and historical 
sales performance.

**Problem type:** This is a supervised regression problem. The target is a continuous 
numerical quantity (items sold), not a category. However, if the goal is reframed as 
"which of the 5 promotions to deploy," it becomes a multi-class classification or a 
ranking/recommendation problem. Given the business objective of maximising items sold, 
a regression model that predicts expected items_sold for each promotion type and then 
selects the highest-predicted option is the most interpretable approach.

### B1(b) — Why Items Sold Over Revenue

Revenue is affected by price variability, discounts, and margin decisions that are 
outside the model's control. A Flat Discount promotion may generate high revenue simply 
because prices were not reduced enough, not because it drove volume. Items sold is a 
cleaner, more direct measure of promotion effectiveness and customer response behaviour.

The broader principle is that target variables should measure the outcome the business 
actually wants to influence, not a proxy that is confounded by other business decisions. 
Revenue as a target conflates pricing strategy with promotion effectiveness.

### B1(c) — Alternatives to One Global Model

A single global model assumes all 50 stores respond identically to promotions, which 
the scenario explicitly contradicts. A better strategy is a **hierarchical or 
store-segmented modelling approach**:

- Group stores by location type (urban, semi-urban, rural) and train one model per 
  group, which is more feasible than 50 individual models and still captures 
  location-driven differences.
- Alternatively, train a global model but include store-level features (size, location, 
  footfall, demographics) as inputs and add store_id as a categorical feature, 
  allowing the model to learn store-specific patterns from shared data.

## B2. Data and EDA Strategy

### B2(a) — Joining the Four Tables

The four tables should be joined as follows:

- **transactions** is the fact table (grain: one row per transaction).
- Join **store_attributes** on `store_id` to bring in size, location, footfall, 
  and demographics.
- Join **promotion_details** on `promotion_id` or `promotion_type` to bring in 
  promotion characteristics.
- Join the **calendar** table on `transaction_date` to bring in `is_weekend` and 
  `is_festival` flags.

**Final modelling grain:** One row = one store × one month × one promotion type.

**Aggregations:** Sum `items_sold` per store-month-promotion. Average or take the 
modal value for store attributes (stable within a month). Count transaction days 
per month as an additional feature.

### B2(b) — EDA Plan

1. **Promotion type vs average items_sold (bar chart):** Identify which promotions 
   drive the highest volume on average. Findings would inform whether class imbalance 
   in the target (Section B2c) is also promotion-type-specific.

2. **Interaction heatmap — promotion type × location type (pivot table or heatmap):** 
   Reveals whether BOGO works better in urban stores while Loyalty Points work 
   better in rural ones. Would directly motivate adding interaction features.

3. **Time series plot of items_sold by month:** Identifies seasonality and trend. 
   If December is consistently higher, month and is_festival features become critical.

4. **Distribution of items_sold by store_size and competition_density (box plots):** 
   Checks whether large stores in low-competition areas always outsell regardless of 
   promotion, which would indicate store-level confounding that needs to be controlled for.

### B2(c) — Handling the 80% No-Promotion Imbalance

If 80% of records have no promotion, the model will be biased toward predicting 
performance in the no-promotion state and may underfit the promotion effect. Approaches:

- **Reframe the problem** to model only promotion transactions, with a separate 
  baseline model for no-promotion periods.
- **Stratified sampling** to ensure promotion types are proportionally represented 
  in train and test splits.
- **Add a binary `has_promotion` feature** so the model explicitly learns the 
  baseline vs promotion distinction.

## B3. Model Evaluation and Deployment

### B3(a) — Train-Test Split and Metrics

With 3 years of monthly data across 50 stores, a **temporal split** is appropriate: 
train on the first 2–2.5 years, test on the most recent 6–12 months. This simulates 
real deployment where the model predicts future months it has never seen.

A random split is inappropriate because it would allow future months to appear in 
training, creating data leakage and an overly optimistic evaluation.

**Metrics:**
- **RMSE** (Root Mean Squared Error): penalises large prediction errors heavily — 
  useful because a badly wrong recommendation could cost significant lost sales. 
  Linear Regression achieved RMSE of 27.12 vs Random Forest's 30.84, meaning 
  Linear Regression makes fewer extreme errors.
- **MAE** (Mean Absolute Error): on average the model's prediction is off by 21.05 
  items (Linear Regression) or 24.24 items (Random Forest) — directly interpretable 
  to the business as the expected error per store-month recommendation.
- **Promotion ranking accuracy:** For each store-month, rank the 5 promotions by 
  predicted items_sold and check whether the top-ranked promotion matches the 
  historically best-performing one.

Notably, Linear Regression outperformed Random Forest on both metrics in this case, 
suggesting the relationship between features and items_sold is largely linear. 
Random Forest may be overfitting on the relatively small dataset (1,200 rows).


### B3(b) — Feature Importance for Model Explainability

To explain why the model recommends Loyalty Points in December but Flat Discount in 
March for Store 12, extract the feature importances from the Random Forest model 
for those specific predictions.

The top drivers in this model are is_festival (17.3%), store_size_small (16.8%), 
and location_type_urban (10.8%), followed by day_of_week (8.6%) and is_weekend (6.1%).

In December, is_festival=1 likely activates the festival effect — the strongest 
single predictor in the model — pushing Loyalty Points to the top, since the model 
learned that customers during festival periods respond better to reward-accumulation 
promotions that encourage repeat visits.

In March, with no festival, store size and location type become the dominant factors. 
For a small Store 12, the model has learned that Flat Discount drives the highest 
volume in non-festival periods, likely because price sensitivity is higher in 
smaller stores with lower baseline footfall.

Present these to the marketing team as a simple table showing the top 3 factors 
that drove each recommendation and their percentage contribution, making the 
model's reasoning transparent and actionable.

### B3(c) — End-to-End Deployment

**Saving the model:** Use `joblib.dump(pipeline, 'promo_model.pkl')` to serialise 
the full scikit-learn pipeline (including the preprocessor) so new data is 
transformed consistently.

**Monthly data preparation:** At the start of each month, collect the 50 store 
records with that month's features (is_festival, competition_density, etc.), 
run them through `pipeline.predict()` for each of the 5 promotion types per store, 
and recommend the promotion with the highest predicted items_sold.

**Monitoring for degradation:**
- Track **prediction vs actual items_sold** each month as actuals come in. 
  If MAE rises beyond a threshold (e.g., 20% above baseline), trigger retraining.
- Monitor **feature distribution drift** (e.g., competition_density or footfall 
  shifting significantly vs training data) using statistical tests like PSI 
  (Population Stability Index).
- Set a scheduled **quarterly retrain** regardless, incorporating the newest data.