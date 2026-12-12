
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="INVENTORY DEMAND FORECASTING",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# DASHBOARD DESIGN
# ==========================================

st.markdown("""
<style>
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}
[data-testid="stMetric"] {
    border: 1px solid #dce3ed;
    padding: 18px;
    border-radius: 10px;
}
[data-testid="stMetricValue"] {
    color: #2563eb;
    font-weight: bold;
}
.dashboard-header {
    background-color: #174A91;
    color: white;
    padding: 20px;
    border-radius: 10px;
    margin-bottom: 20px;
}
</style>
""", unsafe_allow_html=True)

# ==========================================
# LOAD DATASET
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

file_path = (
    BASE_DIR / "data" /
    "Inventory_Demand_Forecast_With_Recommendations.csv"
)

if not file_path.exists():
    st.error("Dataset file not found!")
    st.write("Searching location:", str(file_path))
    st.stop()

@st.cache_data
def load_data(path, modified_time):
    data = pd.read_csv(path)
    data.columns = data.columns.str.strip()
    return data

df = load_data(str(file_path), file_path.stat().st_mtime)

# Handle reorder level naming differences
df = df.rename(columns={
    "Reorder_level": "Reorder_Level"
})

# Verify required columns
required_columns = [
    "date",
    "Store_Name",
    "Product_Name",
    "Category",
    "demand",
    "Predicted_Demand",
    "Current_Stock",
    "Projected_Stock",
    "Reorder_Level",
    "Suggested_Reorder_Qty",
    "Stock_Status"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    st.error(f"Missing columns: {missing_columns}")
    st.write("Available columns:", df.columns.tolist())
    st.stop()

# Convert date column
df["date"] = pd.to_datetime(
    df["date"], errors="coerce"
).dt.normalize()

# Convert numeric columns
numeric_columns = [
    "demand",
    "Predicted_Demand",
    "Current_Stock",
    "Projected_Stock",
    "Reorder_Level",
    "Suggested_Reorder_Qty"
]

for col in numeric_columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

invalid_rows = df[["date"] + numeric_columns].isna().any(axis=1)

if invalid_rows.any():
    st.warning(
        f"{invalid_rows.sum()} invalid records excluded "
        "from dashboard calculations."
    )

df = df.loc[~invalid_rows].copy()

if df.empty:
    st.error("No valid records available.")
    st.stop()

# ==========================================
# 3. TOP NAVIGATION
# ==========================================

if "page" not in st.session_state:
    st.session_state.page = "Overview"

def change_page(name):
    st.session_state.page = name

with st.container(border=True):

    logo, nav1, nav2, nav3 = st.columns(
        [3, 1.2, 1.8, 1.5]
    )

    with logo:
        st.markdown(
            '<div class="brand-title">'
            '📦 INVENTORY DEMAND FORECASTINGI'
            '</div>',
            unsafe_allow_html=True
        )

    with nav1:
        st.button(
            "Overview",
            key="overview_btn",
            use_container_width=True,
            type="primary"
            if st.session_state.page == "Overview"
            else "secondary",
            on_click=change_page,
            args=("Overview",)
        )

    with nav2:
        st.button(
            "Inventory Management",
            key="inventory_btn",
            use_container_width=True,
            type="primary"
            if st.session_state.page == "Inventory Management"
            else "secondary",
            on_click=change_page,
            args=("Inventory Management",)
        )

    with nav3:
        st.button(
            "Model Performance",
            key="performance_btn",
            use_container_width=True,
            type="primary"
            if st.session_state.page == "Model Performance"
            else "secondary",
            on_click=change_page,
            args=("Model Performance",)
        )

page = st.session_state.page

# ==========================================
# SIDEBAR FILTERS
# ==========================================

st.sidebar.header("Dashboard Filters")

store = st.sidebar.selectbox(
    "Select Store",
    ["All"] + sorted(
        df["Store_Name"].dropna().unique().tolist()
    )
)

product = st.sidebar.selectbox(
    "Select Product",
    ["All"] + sorted(
        df["Product_Name"].dropna().unique().tolist()
    )
)

category = st.sidebar.selectbox(
    "Select Category",
    ["All"] + sorted(
        df["Category"].dropna().unique().tolist()
    )
)

date_range = st.sidebar.date_input(
    "Select Date Range",
    value=(
        df["date"].min().date(),
        df["date"].max().date()
    ),
    min_value=df["date"].min().date(),
    max_value=df["date"].max().date()
)

# ==========================================
# APPLY FILTERS
# ==========================================

filtered_df = df.copy()

if store != "All":
    filtered_df = filtered_df[
        filtered_df["Store_Name"] == store
    ]

if product != "All":
    filtered_df = filtered_df[
        filtered_df["Product_Name"] == product
    ]

if category != "All":
    filtered_df = filtered_df[
        filtered_df["Category"] == category
    ]

if len(date_range) == 2:
    start_date, end_date = date_range

    filtered_df = filtered_df[
        (filtered_df["date"].dt.date >= start_date) &
        (filtered_df["date"].dt.date <= end_date)
    ]
else:
    st.info("Select both start and end dates.")
    st.stop()

if filtered_df.empty:
    st.warning("No records found for selected filters.")
    st.stop()

# ==========================================
# COMMON CALCULATIONS
# ==========================================

latest_date = filtered_df["date"].max()

latest_data = filtered_df[
    filtered_df["date"] == latest_date
].copy()

total_demand = filtered_df["demand"].sum()

predicted_demand = filtered_df[
    "Predicted_Demand"
].sum()

current_stock = latest_data[
    "Current_Stock"
].sum()

projected_stock = latest_data[
    "Projected_Stock"
].sum()

suggested_reorder = latest_data[
    "Suggested_Reorder_Qty"
].sum()

products_to_reorder = latest_data.loc[
    latest_data["Suggested_Reorder_Qty"] > 0,
    "Product_Name"
].nunique()

# Calculate weekly starting date (Monday)
filtered_df["Week_Start"] = (
    filtered_df["date"] -
    pd.to_timedelta(
        filtered_df["date"].dt.weekday,
        unit="D"
    )
)

# Common chart colors
BLUE = "#2563EB"
ORANGE = "#F59E0B"
GREEN = "#16A34A"
RED = "#DC2626"

# Common chart function
def show_chart(fig):
    fig.update_layout(
        margin=dict(l=20, r=20, t=50, b=20),
        height=350,
        legend_title_text=""
    )
    st.plotly_chart(fig, use_container_width=True)

# ==========================================
# PAGE 1 - BUSINESS OVERVIEW
# ==========================================

if page == "Overview":

    st.markdown("""
    <div class="dashboard-header">
        <h2>Inventory Demand Forecasting</h2>
        Business Overview Dashboard
    </div>
    """, unsafe_allow_html=True)

    # KPI cards
    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Demand",
        f"{total_demand:,.0f}"
    )

    col2.metric(
        "Predicted Demand",
        f"{predicted_demand:,.0f}"
    )

    col3.metric(
        "Current Stock",
        f"{current_stock:,.0f}"
    )

    col4.metric(
        "Suggested Reorder",
        f"{suggested_reorder:,.0f}"
    )

    st.caption(
        f"Stock and reorder as of {latest_date.date()}"
    )

    st.divider()

    # Weekly demand comparison
    weekly = filtered_df.groupby(
        "Week_Start", as_index=False
    ).agg({
        "demand": "sum",
        "Predicted_Demand": "sum"
    })

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=weekly["Week_Start"],
        y=weekly["demand"],
        name="Actual Demand",
        mode="lines+markers",
        line=dict(color=BLUE)
    ))

    fig.add_trace(go.Scatter(
        x=weekly["Week_Start"],
        y=weekly["Predicted_Demand"],
        name="Predicted Demand",
        mode="lines+markers",
        line=dict(color=ORANGE)
    ))

    fig.update_layout(
        title="Weekly Actual vs Predicted Demand",
        xaxis_title="Week",
        yaxis_title="Demand Units"
    )

    show_chart(fig)

    st.caption(
        "Weekly totals include all selected records. "
        "Boundary weeks may be partial."
    )

    # Product and store charts
    left, right = st.columns(2)

    with left:

        product_data = filtered_df.groupby(
            "Product_Name", as_index=False
        )[["demand", "Predicted_Demand"]].sum()

        fig = px.bar(
            product_data,
            x="Product_Name",
            y=["demand", "Predicted_Demand"],
            barmode="group",
            title="Demand by Product",
            color_discrete_sequence=[BLUE, ORANGE],
            labels={
                "value": "Demand Units",
                "Product_Name": "Product"
            }
        )

        show_chart(fig)

    with right:

        store_data = filtered_df.groupby(
            "Store_Name", as_index=False
        )[["demand", "Predicted_Demand"]].sum()

        fig = px.bar(
            store_data,
            x=["demand", "Predicted_Demand"],
            y="Store_Name",
            orientation="h",
            barmode="group",
            title="Demand by Store",
            color_discrete_sequence=[BLUE, ORANGE],
            labels={
                "value": "Demand Units",
                "Store_Name": "Store"
            }
        )

        show_chart(fig)

    # Stock charts
    left, right = st.columns(2)

    with left:

        stock_data = latest_data.groupby(
            "Product_Name", as_index=False
        )[["Current_Stock", "Projected_Stock"]].sum()

        fig = px.bar(
            stock_data,
            x="Product_Name",
            y=["Current_Stock", "Projected_Stock"],
            barmode="group",
            title="Current vs Projected Stock",
            color_discrete_sequence=[BLUE, GREEN],
            labels={
                "value": "Stock Units",
                "Product_Name": "Product"
            }
        )

        show_chart(fig)

    with right:

        status_data = (
            latest_data["Stock_Status"]
            .fillna("Unknown")
            .value_counts()
            .rename_axis("Stock_Status")
            .reset_index(name="Count")
        )

        fig = px.pie(
            status_data,
            names="Stock_Status",
            values="Count",
            hole=0.55,
            title="Stock Status Distribution",
            color="Stock_Status",
            color_discrete_map={
                "Stock OK": GREEN,
                "Reorder Now": RED,
                "Unknown": "#94A3B8"
            }
        )

        show_chart(fig)

    # Dataset table
    with st.expander("View Inventory Dataset"):

        st.dataframe(
            filtered_df,
            use_container_width=True,
            hide_index=True
        )

        st.write("Total Records:", len(filtered_df))

        st.download_button(
            label="Download Filtered Dataset",
            data=filtered_df.to_csv(index=False),
            file_name="inventory_overview.csv",
            mime="text/csv"
        )

# ==========================================
# PAGE 2 - INVENTORY MANAGEMENT
# ==========================================

elif page == "Inventory Management":

    st.markdown("""
    <div class="dashboard-header">
        <h2>Inventory Management</h2>
        Stock Monitoring and Reorder Recommendations
    </div>
    """, unsafe_allow_html=True)

    # Inventory KPI cards
    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Current Stock",
        f"{current_stock:,.0f}"
    )

    col2.metric(
        "Projected Stock",
        f"{projected_stock:,.0f}"
    )

    col3.metric(
        "Suggested Reorder",
        f"{suggested_reorder:,.0f}"
    )

    col4.metric(
        "Products to Reorder",
        products_to_reorder
    )

    st.caption(
        f"Inventory snapshot: {latest_date.date()}"
    )

    st.divider()

    # Inventory alerts
    if products_to_reorder > 0:

        st.warning(
            f"{products_to_reorder} product(s) "
            "require reorder attention."
        )

    else:

        st.success(
            "No reorder requirement in the selected snapshot."
        )

    left, right = st.columns(2)

    # Reorder quantity chart
    with left:

        reorder_data = latest_data.groupby(
            "Product_Name", as_index=False
        )["Suggested_Reorder_Qty"].sum()

        fig = px.bar(
            reorder_data,
            x="Product_Name",
            y="Suggested_Reorder_Qty",
            title="Reorder Quantity by Product",
            color_discrete_sequence=[BLUE],
            text_auto=True,
            labels={
                "Product_Name": "Product",
                "Suggested_Reorder_Qty": "Reorder Units"
            }
        )

        show_chart(fig)

    # Projected stock comparison
    with right:

        comparison = latest_data.groupby(
            "Product_Name", as_index=False
        )[["Projected_Stock", "Reorder_Level"]].sum()

        fig = px.bar(
            comparison,
            x="Product_Name",
            y=["Projected_Stock", "Reorder_Level"],
            barmode="group",
            title="Projected Stock vs Reorder Level",
            color_discrete_sequence=[BLUE, ORANGE],
            labels={
                "Product_Name": "Product",
                "value": "Stock Units"
            }
        )

        show_chart(fig)

    # Inventory action table
    st.subheader("Inventory Action Table")

    show_reorder_only = st.checkbox(
        "Show only products requiring reorder"
    )

    action_columns = [
        "Store_Name",
        "Product_Name",
        "Category",
        "Current_Stock",
        "Projected_Stock",
        "Reorder_Level",
        "Suggested_Reorder_Qty",
        "Stock_Status"
    ]

    if "price" in latest_data.columns:
        action_columns.insert(4, "price")

    action_table = latest_data[action_columns].copy()

    if show_reorder_only:
        action_table = action_table[
            action_table["Suggested_Reorder_Qty"] > 0
        ]

    action_table = action_table.sort_values(
        "Suggested_Reorder_Qty",
        ascending=False
    )

    st.dataframe(
        action_table,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        label="Download Inventory Action Report",
        data=action_table.to_csv(index=False),
        file_name="inventory_action_report.csv",
        mime="text/csv"
    )

# ==========================================
# PAGE 3 - MODEL PERFORMANCE
# ==========================================

elif page == "Model Performance":

    st.markdown("""
    <div class="dashboard-header">
        <h2>Machine Learning Model Performance</h2>
        Demand Prediction Evaluation
    </div>
    """, unsafe_allow_html=True)

    performance = filtered_df.copy()

    actual = performance["demand"]

    predicted = performance["Predicted_Demand"]

    performance["Error"] = actual - predicted

    performance["Absolute_Error"] = (
        performance["Error"].abs()
    )

    performance["Squared_Error"] = (
        performance["Error"] ** 2
    )

    # MAE
    mae = performance["Absolute_Error"].mean()

    # RMSE
    rmse = np.sqrt(
        performance["Squared_Error"].mean()
    )

    # WAPE
    denominator = actual.abs().sum()

    wape = (
        performance["Absolute_Error"].sum()
        / denominator * 100
        if denominator > 0 else np.nan
    )

    # R-squared
    ss_res = performance["Squared_Error"].sum()

    ss_tot = ((actual - actual.mean()) ** 2).sum()

    r2 = (
        1 - ss_res / ss_tot
        if len(actual) > 1 and ss_tot > 0
        else np.nan
    )

    # Performance KPI cards
    col1, col2, col3, col4 = st.columns(4)

    col1.metric("MAE", f"{mae:.2f}")

    col2.metric("RMSE", f"{rmse:.2f}")

    col3.metric(
        "WAPE",
        f"{wape:.2f}%" if pd.notna(wape) else "N/A"
    )

    col4.metric(
        "R² Score",
        f"{r2:.3f}" if pd.notna(r2) else "N/A"
    )

    st.caption(
        "Metrics are calculated from the selected CSV records. "
        "Independent test-set performance is not established."
    )

    st.divider()

    left, right = st.columns(2)

    # Actual vs predicted scatter plot
    with left:

        fig = px.scatter(
            performance,
            x="demand",
            y="Predicted_Demand",
            color="Product_Name",
            title="Actual vs Predicted Demand",
            opacity=0.65,
            labels={
                "demand": "Actual Demand",
                "Predicted_Demand": "Predicted Demand"
            }
        )

        min_value = min(actual.min(), predicted.min())

        max_value = max(actual.max(), predicted.max())

        fig.add_trace(go.Scatter(
            x=[min_value, max_value],
            y=[min_value, max_value],
            mode="lines",
            name="Perfect Prediction",
            line=dict(color=RED, dash="dash")
        ))

        show_chart(fig)

    # MAE by product
    with right:

        product_mae = performance.groupby(
            "Product_Name", as_index=False
        )["Absolute_Error"].mean()

        product_mae = product_mae.sort_values(
            "Absolute_Error",
            ascending=False
        )

        fig = px.bar(
            product_mae,
            x="Product_Name",
            y="Absolute_Error",
            title="MAE by Product",
            color_discrete_sequence=[BLUE],
            labels={
                "Product_Name": "Product",
                "Absolute_Error": "MAE"
            }
        )

        show_chart(fig)

    # Weekly MAE trend
    weekly_mae = performance.groupby(
        "Week_Start", as_index=False
    )["Absolute_Error"].mean()

    fig = px.line(
        weekly_mae,
        x="Week_Start",
        y="Absolute_Error",
        markers=True,
        title="Weekly MAE Trend",
        color_discrete_sequence=[BLUE],
        labels={
            "Week_Start": "Week",
            "Absolute_Error": "MAE"
        }
    )

    show_chart(fig)

    # Metric explanations
    with st.expander("Understand Model Evaluation Metrics"):

        st.write(
            "**MAE:** Average absolute prediction error."
        )

        st.write(
            "**RMSE:** Prediction error that gives greater "
            "importance to large mistakes."
        )

        st.write(
            "**WAPE:** Total absolute error as a percentage "
            "of total absolute actual demand."
        )

        st.write(
            "**R²:** Measures model fit relative to "
            "predicting the mean actual demand."
        )

    st.download_button(
        label="Download Model Performance Report",
        data=performance.to_csv(index=False),
        file_name="model_performance_report.csv",
        mime="text/csv"
    )

# ==========================================
# SIDEBAR FOOTER
# ==========================================
st.divider()
st.info("Inventory Demand Forecasting | Made • by • Jayavarman J")
