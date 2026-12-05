# Branch Balance

A research prototype for the report's XGBoost demand forecasting and multi-branch inventory redistribution framework.

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens in your browser with a synthetic example network. Upload your own CSV files from the **Data** tab to analyze a real dataset.

## Input formats

### Daily sales (`sales.csv`)

Required: `Date`, `Branch_ID`, `Product_ID`, `Sales_Quantity`.

Optional: `Price`, `Promotion`, `Holiday`. Use one row per date/branch/product; duplicates are aggregated. Dates must be parseable by pandas. At least 14 distinct sales dates are required.

### Current inventory (`inventory.csv`)

Required: `Branch_ID`, `Product_ID`, `Inventory_Level`.

Optional: `Safety_Stock` (fixed unit buffer). Missing inventory pairs are treated as zero available units.

### Direct route costs (`routes.csv`)

Required: `From_Branch`, `To_Branch`, `Cost_Per_Unit`. Optional: `Capacity`, the maximum units allowed on that route. If no route file is provided, every source/destination pair is considered available at the same unit cost.

## Implementation notes

- Forecasting uses historical sales lags (1, 7, and 30 days), trailing means, price/promotion/holiday inputs, branch and product one-hot features, and calendar fields.
- Validation is chronological. XGBoost is evaluated on the final time segment and then retrained on all history for the forward forecast.
- Forward predictions are recursive, so a predicted day becomes history for subsequent days. Future promotions and holidays default to zero; future price uses the recent mean price.
- Required inventory equals forecast demand for the selected horizon plus the greater of the uploaded fixed safety stock or the configured number of average forecast days.
- Transfer quantities are integer decision variables. The mixed-integer optimizer minimizes route cost while respecting source surplus, destination shortage, and route capacity.
- The app reports forecast MAE/RMSE and feature importance. The supplied example is synthetic and does not demonstrate real-world performance.

This is a decision-support prototype. Validate data, costs, lead times, and business constraints before acting on recommendations.
