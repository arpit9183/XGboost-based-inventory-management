from __future__ import annotations

import pandas as pd
import streamlit as st

from inventory_engine import (
    ForecastError,
    prepare_sales,
    train_and_forecast,
    recommend_transfers,
)


st.set_page_config(page_title="Branch Balance", page_icon="↔", layout="wide")

st.markdown(
    """
    <style>
      .block-container {max-width: 1440px; padding-top: 2rem;}
      [data-testid="stMetric"] {background:#f3f6f4; padding:16px; border-radius:12px;}
      h1 {letter-spacing:-.04em;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Branch Balance")
st.caption("Demand forecasting and cost-aware inventory redistribution")

with st.sidebar:
    st.header("Run settings")
    horizon = st.slider("Forecast horizon (days)", 1, 30, 7)
    safety_days = st.number_input("Safety stock (days of forecast demand)", 0.0, 30.0, 1.0, 0.5)
    train_fraction = st.slider("Training share", 0.6, 0.9, 0.8, 0.05)
    st.divider()
    st.caption("Upload daily sales, current branch inventory, and optional route costs. Files are processed in this session.")

example_sales = pd.read_csv("sample_data/sales.csv")
example_inventory = pd.read_csv("sample_data/inventory.csv")
example_routes = pd.read_csv("sample_data/routes.csv")

tab_upload, tab_results, tab_about = st.tabs(["Data", "Forecast & transfers", "How it works"])

with tab_upload:
    st.subheader("Provide the network data")
    st.write("Use the included example or upload your own CSV files. The app expects one sales row per date, branch, and product.")
    use_example = st.toggle("Use example dataset", value=True)
    c1, c2, c3 = st.columns(3)
    with c1:
        sales_file = st.file_uploader("Daily sales CSV", type="csv", disabled=use_example)
    with c2:
        inventory_file = st.file_uploader("Current inventory CSV", type="csv", disabled=use_example)
    with c3:
        routes_file = st.file_uploader("Route costs CSV (optional)", type="csv", disabled=use_example)

    if use_example:
        sales, inventory, routes = example_sales, example_inventory, example_routes
        st.success("Example data loaded: 3 branches, 2 products, and 180 days of sales.")
    else:
        sales = pd.read_csv(sales_file) if sales_file else None
        inventory = pd.read_csv(inventory_file) if inventory_file else None
        routes = pd.read_csv(routes_file) if routes_file else pd.DataFrame()
        if sales is not None and inventory is not None:
            st.success(f"Loaded {len(sales):,} sales observations, {len(inventory):,} inventory rows, and {len(routes):,} routes.")

    with st.expander("Required columns and CSV templates"):
        st.markdown("""
        **Sales:** `Date`, `Branch_ID`, `Product_ID`, `Sales_Quantity`. Optional columns: `Price`, `Promotion`, `Holiday`.

        **Inventory:** `Branch_ID`, `Product_ID`, `Inventory_Level`. Optional column: `Safety_Stock`.

        **Routes:** `From_Branch`, `To_Branch`, `Cost_Per_Unit`, `Capacity` (optional; omit or leave blank for unlimited capacity). Costs are in your chosen currency per unit moved.
        """)
        st.download_button("Download sample sales", example_sales.to_csv(index=False), "sales_template.csv", "text/csv")
        st.download_button("Download sample inventory", example_inventory.to_csv(index=False), "inventory_template.csv", "text/csv")
        st.download_button("Download sample routes", example_routes.to_csv(index=False), "routes_template.csv", "text/csv")

with tab_results:
    st.subheader("Network recommendation")
    if 'sales' not in locals() or sales is None or inventory is None:
        st.info("Load sales and inventory data on the Data tab to run the analysis.")
    else:
        if st.button("Generate forecast and transfer plan", type="primary"):
            try:
                clean_sales = prepare_sales(sales)
                with st.spinner("Training the demand model and optimizing transfers…"):
                    forecast, metrics, importance = train_and_forecast(
                        clean_sales, horizon=horizon, train_fraction=train_fraction
                    )
                    inventory_position, positions = recommend_transfers(
                        forecast, inventory, routes, safety_days=safety_days
                    )
                st.session_state["result"] = (inventory_position, metrics, importance, positions)
            except ForecastError as exc:
                st.error(str(exc))
            except Exception as exc:
                st.error(f"Could not complete the run: {exc}")

        if "result" in st.session_state:
            inventory_position, metrics, importance, positions = st.session_state["result"]
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Forecast horizon", f"{horizon} days")
            k2.metric("Test MAE", f"{metrics['MAE']:.2f} units/day")
            k3.metric("Test RMSE", f"{metrics['RMSE']:.2f} units/day")
            k4.metric("Recommended moves", f"{len(positions)}")

            st.markdown("#### Forecast and inventory position")
            st.caption("Required inventory = forecasted horizon demand + safety stock. Forecasts and transfers are calculated per branch and product.")
            st.dataframe(inventory_position, use_container_width=True, hide_index=True)
            st.markdown("#### Recommended direct transfers")
            if positions.empty:
                st.info("No feasible cost-effective transfers were found for the current inventory position.")
            else:
                st.dataframe(positions, use_container_width=True, hide_index=True)
                st.download_button(
                    "Download transfer plan (CSV)", positions.to_csv(index=False),
                    "transfer_recommendations.csv", "text/csv", type="primary"
                )
            if not importance.empty:
                with st.expander("Model feature importance"):
                    st.bar_chart(importance.set_index("Feature")["Importance"])
            st.caption("Evaluation uses a chronological holdout. Recommendations are decision support and should be reviewed against operational constraints before execution.")

with tab_about:
    st.subheader("Prediction → detection → optimization")
    st.markdown("""
    1. **Prepare history:** validate required columns, aggregate duplicate date/branch/product rows, and build lag, rolling, calendar, promotion, and price features using past observations only.
    2. **Forecast demand:** train an XGBoost regressor with a chronological holdout, report MAE and RMSE, then recursively predict demand over the selected horizon.
    3. **Find imbalance:** compare forecast demand plus safety stock with current inventory to classify surplus and shortage.
    4. **Optimize transfers:** solve a minimum-cost integer allocation from surplus branches to shortage branches, respecting route costs and optional capacities.

    The sample dataset is synthetic. Real-world results depend on data quality, available history, and realistic route costs.
    """)

