from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from sklearn.metrics import mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor


class ForecastError(ValueError):
    """Raised when input data cannot support a useful forecast."""


SALES_REQUIRED = {"Date", "Branch_ID", "Product_ID", "Sales_Quantity"}
INVENTORY_REQUIRED = {"Branch_ID", "Product_ID", "Inventory_Level"}


def prepare_sales(frame: pd.DataFrame) -> pd.DataFrame:
    missing = SALES_REQUIRED - set(frame.columns)
    if missing:
        raise ForecastError(f"Sales CSV is missing required columns: {', '.join(sorted(missing))}.")
    data = frame.copy()
    data["Date"] = pd.to_datetime(data["Date"], errors="coerce")
    data["Sales_Quantity"] = pd.to_numeric(data["Sales_Quantity"], errors="coerce")
    data = data.dropna(subset=["Date", "Branch_ID", "Product_ID", "Sales_Quantity"])
    if data.empty:
        raise ForecastError("No usable sales rows remain after validating dates and quantities.")
    if (data["Sales_Quantity"] < 0).any():
        raise ForecastError("Negative sales were found. Review returns or correct the data before forecasting.")
    for col, default in (("Price", 0.0), ("Promotion", 0), ("Holiday", 0)):
        if col not in data:
            data[col] = default
        data[col] = pd.to_numeric(data[col], errors="coerce").fillna(default)
    data["Branch_ID"] = data["Branch_ID"].astype(str)
    data["Product_ID"] = data["Product_ID"].astype(str)
    data = data.groupby(["Date", "Branch_ID", "Product_ID"], as_index=False).agg(
        Sales_Quantity=("Sales_Quantity", "sum"),
        Price=("Price", "mean"),
        Promotion=("Promotion", "max"),
        Holiday=("Holiday", "max"),
    )
    return data.sort_values(["Branch_ID", "Product_ID", "Date"]).reset_index(drop=True)


def _features(data: pd.DataFrame) -> pd.DataFrame:
    result = data.copy().sort_values(["Branch_ID", "Product_ID", "Date"])
    group = result.groupby(["Branch_ID", "Product_ID"], sort=False)["Sales_Quantity"]
    result["Lag_1"] = group.shift(1)
    result["Lag_7"] = group.shift(7)
    result["Lag_30"] = group.shift(30)
    result["MA_7"] = group.transform(lambda s: s.shift(1).rolling(7, min_periods=1).mean())
    result["MA_30"] = group.transform(lambda s: s.shift(1).rolling(30, min_periods=1).mean())
    baseline = group.transform(lambda s: s.shift(1).expanding(min_periods=1).mean())
    for col in ["Lag_1", "Lag_7", "Lag_30", "MA_7", "MA_30"]:
        result[col] = result[col].fillna(baseline).fillna(0)
    result["DayOfWeek"] = result["Date"].dt.dayofweek
    result["DayOfMonth"] = result["Date"].dt.day
    result["Month"] = result["Date"].dt.month
    result["WeekOfYear"] = result["Date"].dt.isocalendar().week.astype(int)
    result["IsWeekend"] = (result["Date"].dt.dayofweek >= 5).astype(int)
    return result


def _model_frame(data: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    numeric = ["Price", "Promotion", "Holiday", "Lag_1", "Lag_7", "Lag_30", "MA_7", "MA_30", "DayOfWeek", "DayOfMonth", "Month", "WeekOfYear", "IsWeekend"]
    categorical = pd.get_dummies(data[["Branch_ID", "Product_ID"]].astype(str), columns=["Branch_ID", "Product_ID"], dtype=float)
    x = pd.concat([data[numeric].astype(float).reset_index(drop=True), categorical.reset_index(drop=True)], axis=1)
    if columns is not None:
        x = x.reindex(columns=columns, fill_value=0)
    return x


def train_and_forecast(sales: pd.DataFrame, horizon: int = 7, train_fraction: float = 0.8):
    if sales["Date"].nunique() < 14:
        raise ForecastError("At least 14 distinct days of sales history are needed for a chronological holdout.")
    featured = _features(sales)
    unique_dates = np.array(sorted(featured["Date"].unique()))
    split_index = min(max(int(len(unique_dates) * train_fraction), 1), len(unique_dates) - 1)
    split_date = pd.Timestamp(unique_dates[split_index])
    train = featured[featured["Date"] < split_date]
    test = featured[featured["Date"] >= split_date]
    if len(train) < 10 or test.empty:
        raise ForecastError("Not enough observations in the chronological training/test split.")

    x_train = _model_frame(train)
    x_test = _model_frame(test, list(x_train.columns))
    validation_model = _new_model()
    validation_model.fit(x_train, train["Sales_Quantity"])
    predicted = np.maximum(validation_model.predict(x_test), 0)
    metrics = {
        "MAE": float(mean_absolute_error(test["Sales_Quantity"], predicted)),
        "RMSE": float(np.sqrt(mean_squared_error(test["Sales_Quantity"], predicted))),
    }

    all_x = _model_frame(featured)
    model = _new_model()
    model.fit(all_x, featured["Sales_Quantity"])
    feature_cols = list(all_x.columns)
    importance = pd.DataFrame({"Feature": feature_cols, "Importance": model.feature_importances_})
    importance = importance.sort_values("Importance", ascending=False).head(15).reset_index(drop=True)

    history = sales.copy().sort_values(["Branch_ID", "Product_ID", "Date"])
    last_date = history["Date"].max()
    future_rows = []
    keys = history[["Branch_ID", "Product_ID"]].drop_duplicates().itertuples(index=False, name=None)
    for branch, sku in keys:
        series = history[(history["Branch_ID"] == branch) & (history["Product_ID"] == sku)].sort_values("Date")
        values = list(series["Sales_Quantity"].astype(float))
        average_price = float(series["Price"].tail(30).mean())
        for offset in range(1, horizon + 1):
            date = last_date + pd.Timedelta(days=offset)
            row = {
                "Date": date, "Branch_ID": branch, "Product_ID": sku,
                "Sales_Quantity": 0.0, "Price": average_price,
                "Promotion": 0, "Holiday": 0,
                "Lag_1": values[-1],
                "Lag_7": values[-7] if len(values) >= 7 else float(np.mean(values)),
                "Lag_30": values[-30] if len(values) >= 30 else float(np.mean(values)),
                "MA_7": float(np.mean(values[-7:])),
                "MA_30": float(np.mean(values[-30:])),
                "DayOfWeek": date.dayofweek,
                "DayOfMonth": date.day,
                "Month": date.month,
                "WeekOfYear": int(date.isocalendar().week),
                "IsWeekend": int(date.dayofweek >= 5),
            }
            x_future = _model_frame(pd.DataFrame([row]), feature_cols)
            demand = max(0.0, float(model.predict(x_future)[0]))
            values.append(demand)
            future_rows.append({"Date": date, "Branch_ID": branch, "Product_ID": sku, "Predicted_Daily_Demand": demand})
    future = pd.DataFrame(future_rows)
    summary = future.groupby(["Branch_ID", "Product_ID"], as_index=False).agg(
        Forecast_Demand=("Predicted_Daily_Demand", "sum"),
        Average_Daily_Forecast=("Predicted_Daily_Demand", "mean"),
    )
    summary["Forecast_Demand"] = summary["Forecast_Demand"].round(2)
    summary["Average_Daily_Forecast"] = summary["Average_Daily_Forecast"].round(2)
    return summary, metrics, importance


def _new_model() -> XGBRegressor:
    return XGBRegressor(
        objective="reg:squarederror", n_estimators=300, max_depth=5,
        learning_rate=0.04, subsample=0.85, colsample_bytree=0.85,
        reg_lambda=1.0, random_state=42, n_jobs=4, verbosity=0,
    )


def recommend_transfers(forecast: pd.DataFrame, inventory: pd.DataFrame, routes: pd.DataFrame, safety_days: float = 1.0) -> pd.DataFrame:
    missing = INVENTORY_REQUIRED - set(inventory.columns)
    if missing:
        raise ForecastError(f"Inventory CSV is missing required columns: {', '.join(sorted(missing))}.")
    stock = inventory.copy()
    stock["Branch_ID"] = stock["Branch_ID"].astype(str)
    stock["Product_ID"] = stock["Product_ID"].astype(str)
    stock["Inventory_Level"] = pd.to_numeric(stock["Inventory_Level"], errors="coerce")
    if stock["Inventory_Level"].isna().any() or (stock["Inventory_Level"] < 0).any():
        raise ForecastError("Inventory levels must be valid non-negative numbers.")
    if "Safety_Stock" not in stock:
        stock["Safety_Stock"] = 0.0
    stock["Safety_Stock"] = pd.to_numeric(stock["Safety_Stock"], errors="coerce").fillna(0).clip(lower=0)
    positions = forecast.merge(stock, on=["Branch_ID", "Product_ID"], how="left")
    positions["Inventory_Level"] = positions["Inventory_Level"].fillna(0)
    positions["Safety_Stock"] = positions["Safety_Stock"].fillna(0)
    positions["Safety_Requirement"] = np.maximum(
        positions["Safety_Stock"], positions["Average_Daily_Forecast"] * max(0, safety_days)
    )
    positions["Required_Inventory"] = positions["Forecast_Demand"] + positions["Safety_Requirement"]
    positions["Surplus"] = np.maximum(positions["Inventory_Level"] - positions["Required_Inventory"], 0).round().astype(int)
    positions["Shortage"] = np.maximum(positions["Required_Inventory"] - positions["Inventory_Level"], 0).round().astype(int)
    positions["Status"] = np.select([positions["Surplus"] > 0, positions["Shortage"] > 0], ["Surplus", "Shortage"], default="Balanced")

    transfer_rows = []
    if routes is None:
        routes = pd.DataFrame()
    required_route_cols = {"From_Branch", "To_Branch", "Cost_Per_Unit"}
    if not routes.empty and not required_route_cols.issubset(routes.columns):
        raise ForecastError("Routes CSV must include From_Branch, To_Branch, and Cost_Per_Unit columns.")

    for sku, group in positions.groupby("Product_ID"):
        sources = group[group["Surplus"] > 0].reset_index(drop=True)
        sinks = group[group["Shortage"] > 0].reset_index(drop=True)
        if sources.empty or sinks.empty:
            continue
        arcs = []
        for i, src in sources.iterrows():
            for j, dst in sinks.iterrows():
                if src["Branch_ID"] == dst["Branch_ID"]:
                    continue
                if routes.empty:
                    cost, cap = 1.0, None
                else:
                    match = routes[(routes["From_Branch"].astype(str) == src["Branch_ID"]) & (routes["To_Branch"].astype(str) == dst["Branch_ID"])]
                    if match.empty:
                        continue
                    route = match.iloc[0]
                    cost = float(route["Cost_Per_Unit"])
                    cap = float(route["Capacity"]) if "Capacity" in routes and pd.notna(route.get("Capacity")) else None
                if cost < 0:
                    raise ForecastError("Route costs cannot be negative.")
                arcs.append((i, j, cost, cap))
        if not arcs:
            continue
        n = len(arcs)
        constraints, lower, upper = [], [], []
        for i in range(len(sources)):
            constraints.append([1.0 if a[0] == i else 0.0 for a in arcs])
            lower.append(-np.inf); upper.append(float(sources.loc[i, "Surplus"]))
        for j in range(len(sinks)):
            constraints.append([1.0 if a[1] == j else 0.0 for a in arcs])
            lower.append(-np.inf); upper.append(float(sinks.loc[j, "Shortage"]))
        for k, arc in enumerate(arcs):
            if arc[3] is not None:
                row = [0.0] * n; row[k] = 1.0
                constraints.append(row); lower.append(-np.inf); upper.append(arc[3])
        result = milp(
            c=np.array([a[2] for a in arcs]),
            integrality=np.ones(n),
            bounds=Bounds(np.zeros(n), np.array([min(sources.loc[a[0], "Surplus"], sinks.loc[a[1], "Shortage"], a[3] if a[3] is not None else np.inf) for a in arcs], dtype=float)),
            constraints=LinearConstraint(np.asarray(constraints), np.asarray(lower), np.asarray(upper)),
            options={"time_limit": 10.0},
        )
        if result.x is None:
            continue
        for quantity, (i, j, cost, _) in zip(result.x, arcs):
            quantity = int(round(quantity))
            if quantity > 0:
                transfer_rows.append({
                    "Product_ID": sku,
                    "From_Branch": sources.loc[i, "Branch_ID"],
                    "To_Branch": sinks.loc[j, "Branch_ID"],
                    "Transfer_Quantity": quantity,
                    "Cost_Per_Unit": round(cost, 2),
                    "Estimated_Cost": round(quantity * cost, 2),
                    "Reason": f"{sources.loc[i, 'Branch_ID']} has surplus and {sinks.loc[j, 'Branch_ID']} has forecast shortage.",
                })
    transfer_plan = pd.DataFrame(transfer_rows, columns=["Product_ID", "From_Branch", "To_Branch", "Transfer_Quantity", "Cost_Per_Unit", "Estimated_Cost", "Reason"])
    position_columns = [
        "Branch_ID", "Product_ID", "Forecast_Demand", "Average_Daily_Forecast",
        "Inventory_Level", "Safety_Requirement", "Required_Inventory", "Surplus", "Shortage", "Status",
    ]
    positions = positions[position_columns].round({
        "Average_Daily_Forecast": 2, "Inventory_Level": 2,
        "Safety_Requirement": 2, "Required_Inventory": 2,
    })
    return positions, transfer_plan

