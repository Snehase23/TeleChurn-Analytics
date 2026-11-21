
from pathlib import Path

import joblib
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from styles import apply_global_styles


# ============================================================
# 1. APPLICATION CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="TeleChurn | Customer Intelligence",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded"
)

apply_global_styles()

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "data" / "raw" / "telecom_customer_churn.csv"
MODEL_PATH = BASE_DIR / "models" / "telechurn_gradient_boosting_pipeline.joblib"

CHURN_THRESHOLD = 0.45

BG = "#050B1C"
SURFACE = "#101B35"
TEXT = "#F3F5FF"
MUTED = "#A8B5D0"
VIOLET = "#9147FF"
PURPLE = "#7435ED"
CYAN = "#27C8F5"
MAGENTA = "#F044A6"


# ============================================================
# 2. DATA AND MODEL LOADING
# ============================================================

@st.cache_data
def load_customer_data():
    df = pd.read_csv(DATA_PATH, encoding="cp1252")

    df = df[df["Customer Status"].isin(["Churned", "Stayed"])].copy()
    df["Churn"] = (df["Customer Status"] == "Churned").astype(int)

    return df


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


try:
    df = load_customer_data()
    model = load_model()
except FileNotFoundError as error:
    st.error(f"Required project file not found: {error.filename}")
    st.stop()
except Exception as error:
    st.error(f"Application initialization failed: {error}")
    st.stop()


# ============================================================
# 3. BUSINESS METRICS
# ============================================================

total_customers = len(df)
churned_customers = int(df["Churn"].sum())
retained_customers = total_customers - churned_customers

churn_rate = (churned_customers / total_customers) * 100
retention_rate = (retained_customers / total_customers) * 100

average_monthly_charge = df["Monthly Charge"].mean()

contract_churn = (
    df.groupby("Contract", observed=True)["Churn"]
    .mean()
    .mul(100)
    .sort_values(ascending=False)
)

contract_counts = df["Contract"].value_counts()

highest_risk_contract = contract_churn.index[0]
highest_risk_rate = contract_churn.iloc[0]

# Verified five-fold cross-validation results from model evaluation.
model_performance = pd.DataFrame({
    "Model": [
        "Logistic Regression",
        "Decision Tree",
        "Random Forest",
        "Gradient Boosting"
    ],
    "Accuracy": [84.99, 84.82, 87.46, 88.45],
    "ROC-AUC": [91.27, 90.05, 92.86, 94.15]
})


# ============================================================
# 4. REUSABLE HTML COMPONENTS
# ============================================================

def render_kpi_card(label, value, subtitle, accent, icon):
    st.html(f"""
    <div style="
        min-height:126px;
        padding:18px 19px;
        border-radius:17px;
        border:1px solid rgba(116,135,230,0.25);
        background:linear-gradient(145deg,#17264B,#0C1731);
        box-shadow:0 12px 30px rgba(0,0,0,0.22);
        position:relative;
        overflow:hidden;
    ">
        <div style="
            position:absolute;
            right:15px;
            top:12px;
            width:43px;
            height:43px;
            border-radius:13px;
            background:{accent}20;
            color:{accent};
            display:flex;
            align-items:center;
            justify-content:center;
            font-size:22px;
        ">{icon}</div>

        <div style="
            color:#A8B5D0;
            font-size:12px;
            font-weight:700;
            letter-spacing:1px;
            margin-bottom:12px;
        ">{label}</div>

        <div style="
            color:#F3F5FF;
            font-family:Manrope,sans-serif;
            font-size:30px;
            font-weight:800;
            line-height:1.2;
        ">{value}</div>

        <div style="
            color:{accent};
            font-size:12px;
            margin-top:7px;
            font-weight:600;
        ">{subtitle}</div>
    </div>
    """)


def render_section_heading(title, subtitle, accent=VIOLET):
    st.html(f"""
    <div style="display:flex;align-items:flex-start;gap:11px;margin-bottom:9px;">
        <div style="
            width:10px;height:10px;min-width:10px;
            margin-top:6px;border-radius:50%;
            background:{accent};
            box-shadow:0 0 12px {accent};
        "></div>
        <div>
            <div style="
                color:#F3F5FF;
                font-size:17px;
                font-weight:700;
                font-family:Manrope,sans-serif;
            ">{title}</div>
            <div style="
                color:#9BAFC9;
                font-size:12px;
                margin-top:3px;
            ">{subtitle}</div>
        </div>
    </div>
    """)


def chart_style(fig, height=280):
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            family="DM Sans",
            color="#C7D3E9",
            size=11
        ),
        margin=dict(l=12, r=12, t=22, b=12),
        showlegend=False,
        hoverlabel=dict(
            bgcolor="#172443",
            bordercolor="#6652B8",
            font=dict(color="#FFFFFF")
        )
    )

    fig.update_xaxes(
        showgrid=False,
        zeroline=False,
        linecolor="rgba(125,145,190,0.2)",
        tickfont=dict(color="#A8B5D0", size=10)
    )

    fig.update_yaxes(
        gridcolor="rgba(125,145,190,0.13)",
        zeroline=False,
        tickfont=dict(color="#A8B5D0", size=10)
    )

    return fig


# ============================================================
# 5. SIDEBAR
# ============================================================

with st.sidebar:

    st.html("""
    <div style="padding:5px 7px 18px 7px;">
        <div style="
            font-size:37px;
            color:#9147FF;
            text-shadow:0 0 22px rgba(145,71,255,0.65);
            line-height:1;
        ">◢◢◢</div>

        <div style="
            font-family:Manrope,sans-serif;
            color:#F3F5FF;
            font-size:23px;
            font-weight:800;
            letter-spacing:1px;
            margin-top:12px;
        ">TELECHURN</div>

        <div style="
            color:#A8B5D0;
            font-size:12px;
            margin-top:3px;
            line-height:1.5;
        ">Customer Intelligence<br>Platform</div>
    </div>
    """)

    st.markdown("---")

    navigation = [
        "⌂  Executive Overview",
        "◉  Customer Intelligence",
        "◈  Model Intelligence",
        "⌁  Prediction Studio",
        "▤  Batch Prediction"
    ]

    selected_page = st.radio(
        "WORKSPACE",
        navigation,
        label_visibility="visible"
    )

    st.markdown("---")

    st.html(f"""
    <div style="
        padding:15px;
        border-radius:15px;
        border:1px solid rgba(100,119,220,0.28);
        background:linear-gradient(145deg,#121F42,#0B1530);
    ">
        <div style="
            color:#A8B5D0;
            font-size:10px;
            font-weight:700;
            letter-spacing:1px;
        ">MODEL STATUS</div>

        <div style="
            display:flex;
            align-items:center;
            gap:9px;
            margin-top:13px;
        ">
            <div style="
                width:10px;height:10px;border-radius:50%;
                background:#00E7A2;
                box-shadow:0 0 12px #00E7A2;
            "></div>
            <span style="color:#F3F5FF;font-size:13px;font-weight:700;">
                Gradient Boosting Active
            </span>
        </div>

        <div style="
            color:#B7C3DB;
            font-size:11px;
            margin-top:10px;
        ">Classification threshold: 0.45</div>

        <div style="
            color:#8F6DFF;
            font-size:24px;
            text-align:right;
            margin-top:10px;
            letter-spacing:3px;
        ">⌁⌁⌁⌁</div>
    </div>
    """)

    st.caption("TELECOM CUSTOMER ANALYTICS · 2026")


# ============================================================
# 6. EXECUTIVE OVERVIEW
# ============================================================

if selected_page == "⌂  Executive Overview":

    # Hero section
    st.html("""
    <div style="
        position:relative;
        overflow:hidden;
        padding:5px 0 19px 0;
    ">
        <div style="
            color:#A65CFF;
            font-size:12px;
            font-weight:700;
            letter-spacing:2px;
            margin-bottom:12px;
        ">TELECOM ANALYTICS</div>

        <div style="
            font-family:Manrope,sans-serif;
            font-size:clamp(32px,4vw,47px);
            font-weight:800;
            letter-spacing:-2px;
            line-height:1.15;
            color:#F3F5FF;
        ">
            Executive
            <span style="
                background:linear-gradient(90deg,#A16BFF,#D69AFF);
                -webkit-background-clip:text;
                -webkit-text-fill-color:transparent;
            "> Intelligence</span>
        </div>

        <div style="
            color:#A8B5D0;
            font-size:15px;
            margin-top:9px;
        ">Customer retention at a glance — powered by predictive analytics</div>
    </div>
    """)

    # KPI row
    k1, k2, k3, k4 = st.columns(4, gap="medium")

    with k1:
        render_kpi_card(
            "TOTAL CUSTOMERS",
            f"{total_customers:,}",
            "Eligible customer cohort",
            "#65B9FF",
            "♟"
        )

    with k2:
        render_kpi_card(
            "CHURN RATE",
            f"{churn_rate:.2f}%",
            f"{churned_customers:,} customers churned",
            MAGENTA,
            "↗"
        )

    with k3:
        render_kpi_card(
            "MODEL ACCURACY",
            "86.12%",
            "Held-out test set · threshold 0.45",
            CYAN,
            "✓"
        )

    with k4:
        render_kpi_card(
            "ROC–AUC",
            "93.24%",
            "Held-out test set",
            "#A88AFF",
            "▥"
        )

    st.write("")

    # --------------------------------------------------------
    # ANALYTICS ROW
    # --------------------------------------------------------

    portfolio_col, contract_col, model_col = st.columns(
        [1.2, 1.05, 1.3],
        gap="medium"
    )

    # Customer portfolio doughnut
    with portfolio_col:

        render_section_heading(
            "Customer Portfolio",
            "Customer status distribution across the eligible cohort"
        )

        fig_portfolio = go.Figure(
            data=[
                go.Pie(
                    labels=["Retained", "Churned"],
                    values=[retained_customers, churned_customers],
                    hole=0.68,
                    sort=False,
                    marker=dict(
                        colors=[VIOLET, MAGENTA],
                        line=dict(color=BG, width=3)
                    ),
                    textinfo="none",
                    hovertemplate=(
                        "<b>%{label}</b><br>"
                        "%{value:,} customers<br>"
                        "%{percent}<extra></extra>"
                    )
                )
            ]
        )

        fig_portfolio.add_annotation(
            text=(
                f"<b>{total_customers:,}</b>"
                "<br><span style='font-size:11px'>Total</span>"
            ),
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=19, color=TEXT)
        )

        fig_portfolio.update_layout(
            annotations=fig_portfolio.layout.annotations,
            height=260,
            margin=dict(l=0, r=0, t=8, b=0),
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color=TEXT, family="DM Sans"),
            legend=dict(
                orientation="h",
                y=-0.08,
                x=0.5,
                xanchor="center",
                font=dict(size=11, color="#C7D3E9")
            )
        )

        st.plotly_chart(
            fig_portfolio,
            use_container_width=True,
            config={"displayModeBar": False}
        )

        st.html(f"""
        <div style="
            display:flex;justify-content:space-between;
            padding:0 8px 5px 8px;font-size:12px;
        ">
            <span style="color:#A8B5D0;">Retained</span>
            <b style="color:#C6A5FF;">{retained_customers:,} ({retention_rate:.2f}%)</b>
        </div>
        <div style="
            display:flex;justify-content:space-between;
            padding:5px 8px;font-size:12px;
        ">
            <span style="color:#A8B5D0;">Churned</span>
            <b style="color:#F044A6;">{churned_customers:,} ({churn_rate:.2f}%)</b>
        </div>
        """)

    # Contract churn
    with contract_col:

        render_section_heading(
            "Churn by Contract",
            "Observed churn rate across contract types",
            MAGENTA
        )

        fig_contract = go.Figure()

        contract_colors = [
            MAGENTA if i == 0 else VIOLET if i == 1 else CYAN
            for i in range(len(contract_churn))
        ]

        fig_contract.add_trace(
            go.Bar(
                x=contract_churn.values,
                y=contract_churn.index,
                orientation="h",
                marker=dict(
                    color=contract_colors,
                    line=dict(width=0),
                    cornerradius=7
                ),
                text=[f"{value:.2f}%" for value in contract_churn.values],
                textposition="outside",
                textfont=dict(color=TEXT, size=11),
                hovertemplate=(
                    "<b>%{y}</b><br>"
                    "Churn rate: %{x:.2f}%<extra></extra>"
                )
            )
        )

        fig_contract.update_layout(
            yaxis=dict(autorange="reversed"),
            xaxis=dict(
                range=[0, max(contract_churn.values) * 1.3],
                ticksuffix="%",
                title=None
            )
        )

        chart_style(fig_contract, 260)

        st.plotly_chart(
            fig_contract,
            use_container_width=True,
            config={"displayModeBar": False}
        )

        st.caption(
            f"Highest observed churn: {highest_risk_contract} "
            f"({highest_risk_rate:.2f}%)"
        )

    # Model comparison
    with model_col:

        render_section_heading(
            "Model Performance",
            "Five-fold cross-validation comparison",
            CYAN
        )

        fig_models = go.Figure()

        fig_models.add_trace(
            go.Bar(
                name="Accuracy",
                x=model_performance["Model"],
                y=model_performance["Accuracy"],
                marker_color=VIOLET,
                hovertemplate="%{x}<br>Accuracy: %{y:.2f}%<extra></extra>"
            )
        )

        fig_models.add_trace(
            go.Bar(
                name="ROC-AUC",
                x=model_performance["Model"],
                y=model_performance["ROC-AUC"],
                marker_color=CYAN,
                hovertemplate="%{x}<br>ROC-AUC: %{y:.2f}%<extra></extra>"
            )
        )

        fig_models.update_layout(
            barmode="group",
            yaxis=dict(
                range=[0, 105],
                ticksuffix="%"
            ),
            xaxis=dict(
                tickangle=-15,
                tickfont=dict(size=9)
            ),
            legend=dict(
                orientation="h",
                y=1.12,
                x=0.5,
                xanchor="center",
                font=dict(size=10)
            ),
            margin=dict(l=5, r=5, t=35, b=35)
        )

        chart_style(fig_models, 260)

        st.plotly_chart(
            fig_models,
            use_container_width=True,
            config={"displayModeBar": False}
        )

        st.caption("Gradient Boosting leads both cross-validation metrics.")


    # --------------------------------------------------------
    # INSIGHTS AND BUSINESS SNAPSHOT
    # --------------------------------------------------------

    st.write("")

    insights_col, snapshot_col = st.columns(
        [1.35, 1],
        gap="medium"
    )

    with insights_col:

        render_section_heading(
            "Key Insights",
            "Signals derived from the observed customer portfolio",
            "#F6C65B"
        )

        st.html(f"""
        <div style="
            background:linear-gradient(120deg,#111D3C,#0B1630);
            border:1px solid rgba(112,104,220,0.25);
            border-radius:17px;
            padding:19px;
        ">
            <div style="display:flex;gap:14px;margin-bottom:19px;">
                <div style="
                    width:40px;height:40px;min-width:40px;
                    border-radius:12px;background:#F044A622;
                    color:#F044A6;display:flex;align-items:center;
                    justify-content:center;font-size:20px;
                ">↗</div>
                <div>
                    <div style="color:#F044A6;font-weight:700;font-size:14px;">
                        Highest Churn Exposure
                    </div>
                    <div style="color:#C1CDE2;font-size:12px;margin-top:4px;">
                        {highest_risk_contract} customers show the highest
                        observed churn rate at {highest_risk_rate:.2f}%.
                    </div>
                </div>
            </div>

            <div style="display:flex;gap:14px;margin-bottom:19px;">
                <div style="
                    width:40px;height:40px;min-width:40px;
                    border-radius:12px;background:#27C8F522;
                    color:#27C8F5;display:flex;align-items:center;
                    justify-content:center;font-size:20px;
                ">♟</div>
                <div>
                    <div style="color:#27C8F5;font-weight:700;font-size:14px;">
                        Customer Retention
                    </div>
                    <div style="color:#C1CDE2;font-size:12px;margin-top:4px;">
                        {retention_rate:.2f}% of the eligible customer
                        portfolio remains retained.
                    </div>
                </div>
            </div>

            <div style="display:flex;gap:14px;">
                <div style="
                    width:40px;height:40px;min-width:40px;
                    border-radius:12px;background:#9147FF22;
                    color:#A88AFF;display:flex;align-items:center;
                    justify-content:center;font-size:20px;
                ">◎</div>
                <div>
                    <div style="color:#B99AFF;font-weight:700;font-size:14px;">
                        Predictive Model
                    </div>
                    <div style="color:#C1CDE2;font-size:12px;margin-top:4px;">
                        Gradient Boosting achieved 86.12% test accuracy
                        and 93.24% ROC-AUC.
                    </div>
                </div>
            </div>
        </div>
        """)

    with snapshot_col:

        render_section_heading(
            "Business Snapshot",
            "Financial and retention indicators",
            CYAN
        )

        st.html(f"""
        <div style="
            background:linear-gradient(145deg,#111D3C,#0A1530);
            border:1px solid rgba(112,104,220,0.25);
            border-radius:17px;
            padding:20px;
        ">
            <div style="color:#A8B5D0;font-size:12px;">
                Average Monthly Charge
            </div>

            <div style="
                color:#F3F5FF;
                font-family:Manrope,sans-serif;
                font-size:34px;
                font-weight:800;
                margin-top:6px;
            ">${average_monthly_charge:.2f}</div>

            <div style="
                border-top:1px solid rgba(112,130,190,0.2);
                margin:18px 0;
            "></div>

            <div style="
                display:flex;justify-content:space-between;
                align-items:center;
            ">
                <div>
                    <div style="color:#A8B5D0;font-size:12px;">
                        Customer Retention
                    </div>
                    <div style="
                        color:#D6C3FF;
                        font-size:29px;
                        font-weight:800;
                        font-family:Manrope,sans-serif;
                        margin-top:7px;
                    ">{retention_rate:.2f}%</div>
                    <div style="color:#A8B5D0;font-size:11px;margin-top:3px;">
                        {retained_customers:,} of {total_customers:,} customers
                    </div>
                </div>

                <div style="
                    width:85px;height:85px;border-radius:50%;
                    background:conic-gradient(
                        #27C8F5 {retention_rate}%,
                        #29375A {retention_rate}% 100%
                    );
                    display:flex;align-items:center;justify-content:center;
                ">
                    <div style="
                        width:65px;height:65px;border-radius:50%;
                        background:#101B35;
                    "></div>
                </div>
            </div>
        </div>
        """)


# ============================================================
# 7. OTHER WORKSPACE PAGES
# ============================================================

elif selected_page == "◉  Customer Intelligence":

    # ========================================================
    # CUSTOMER INTELLIGENCE — ANALYTICAL WORKSPACE
    # ========================================================

    st.html("""
    <div style="padding:5px 0 20px 0;">
        <div style="
            color:#A65CFF;font-size:12px;font-weight:700;
            letter-spacing:2px;margin-bottom:10px;
        ">CUSTOMER ANALYTICS</div>

        <div style="
            font-family:Manrope,sans-serif;
            font-size:38px;font-weight:800;
            color:#F3F5FF;letter-spacing:-1.5px;
        ">Customer <span style="
            color:#B38AFF;
        ">Intelligence</span></div>

        <div style="
            color:#A8B5D0;font-size:14px;margin-top:8px;
        ">Explore customer demographics, service adoption, tenure and churn behaviour</div>
    </div>
    """)

    # --------------------------------------------------------
    # FILTERS
    # --------------------------------------------------------

    st.html("""
    <div style="
        color:#C7B2FF;font-size:11px;font-weight:700;
        letter-spacing:1.5px;margin:0 0 10px 0;
    ">CUSTOMER SEGMENTATION FILTERS</div>
    """)

    filter_col1, filter_col2, filter_col3, filter_col4 = st.columns(4)

    def get_options(column):
        if column not in df.columns:
            return ["All"]

        values = sorted(
            df[column].dropna().astype(str).unique().tolist()
        )
        return ["All"] + values

    with filter_col1:
        gender_filter = st.selectbox(
            "Gender",
            get_options("Gender"),
            key="ci_gender"
        )

    with filter_col2:
        contract_filter = st.selectbox(
            "Contract",
            get_options("Contract"),
            key="ci_contract"
        )

    with filter_col3:
        internet_filter = st.selectbox(
            "Internet Type",
            get_options("Internet Type"),
            key="ci_internet"
        )

    with filter_col4:
        status_filter = st.selectbox(
            "Customer Status",
            ["All", "Churned", "Stayed"],
            key="ci_status"
        )

    # Age range filter
    age_min = int(df["Age"].min())
    age_max = int(df["Age"].max())

    if age_min < age_max:
        age_range = st.slider(
            "Customer Age Range",
            min_value=age_min,
            max_value=age_max,
            value=(age_min, age_max),
            key="ci_age_range"
        )
    else:
        age_range = (age_min, age_max)

    # Tenure range filter
    tenure_min = int(df["Tenure in Months"].min())
    tenure_max = int(df["Tenure in Months"].max())

    if tenure_min < tenure_max:
        tenure_range = st.slider(
            "Tenure in Months",
            min_value=tenure_min,
            max_value=tenure_max,
            value=(tenure_min, tenure_max),
            key="ci_tenure_range"
        )
    else:
        tenure_range = (tenure_min, tenure_max)

    # --------------------------------------------------------
    # FILTERED DATA
    # --------------------------------------------------------

    filtered_df = df.copy()

    if gender_filter != "All":
        filtered_df = filtered_df[
            filtered_df["Gender"].astype(str) == gender_filter
        ]

    if contract_filter != "All":
        filtered_df = filtered_df[
            filtered_df["Contract"].astype(str) == contract_filter
        ]

    if internet_filter != "All":
        filtered_df = filtered_df[
            filtered_df["Internet Type"].astype(str) == internet_filter
        ]

    if status_filter != "All":
        filtered_df = filtered_df[
            filtered_df["Customer Status"] == status_filter
        ]

    filtered_df = filtered_df[
        filtered_df["Age"].between(age_range[0], age_range[1])
    ]

    filtered_df = filtered_df[
        filtered_df["Tenure in Months"].between(
            tenure_range[0], tenure_range[1]
        )
    ]

    if filtered_df.empty:
        st.warning("No customers match the selected filters.")
        st.stop()

    filtered_total = len(filtered_df)
    filtered_churned = int(filtered_df["Churn"].sum())
    filtered_retained = filtered_total - filtered_churned

    filtered_churn_rate = (
        filtered_churned / filtered_total * 100
        if filtered_total else 0
    )

    filtered_retention_rate = (
        filtered_retained / filtered_total * 100
        if filtered_total else 0
    )

    filtered_avg_charge = filtered_df["Monthly Charge"].mean()

    # --------------------------------------------------------
    # FILTERED KPI ROW
    # --------------------------------------------------------

    st.write("")

    ci_k1, ci_k2, ci_k3, ci_k4 = st.columns(4, gap="medium")

    with ci_k1:
        render_kpi_card(
            "CUSTOMERS IN SEGMENT",
            f"{filtered_total:,}",
            "Customers matching current filters",
            "#65B9FF",
            "♟"
        )

    with ci_k2:
        render_kpi_card(
            "SEGMENT CHURN RATE",
            f"{filtered_churn_rate:.2f}%",
            f"{filtered_churned:,} churned",
            MAGENTA,
            "↗"
        )

    with ci_k3:
        render_kpi_card(
            "RETENTION RATE",
            f"{filtered_retention_rate:.2f}%",
            f"{filtered_retained:,} retained",
            CYAN,
            "✓"
        )

    with ci_k4:
        render_kpi_card(
            "AVERAGE MONTHLY CHARGE",
            f"${filtered_avg_charge:.2f}",
            "Filtered customer segment",
            "#A88AFF",
            "$"
        )

    st.write("")

    # --------------------------------------------------------
    # AGE DISTRIBUTION AND GENDER ANALYSIS
    # --------------------------------------------------------

    age_col, gender_col = st.columns([1.15, 1], gap="medium")

    with age_col:

        render_section_heading(
            "Customer Age Distribution",
            "Age profile across the filtered customer segment",
            CYAN
        )

        age_bins = [18, 25, 35, 45, 55, 65, 75, 100]
        age_labels = [
            "18–24", "25–34", "35–44", "45–54",
            "55–64", "65–74", "75+"
        ]

        age_group_df = filtered_df.copy()

        age_group_df["Age Band"] = pd.cut(
            age_group_df["Age"],
            bins=age_bins,
            labels=age_labels,
            right=False
        )

        age_group_counts = (
            age_group_df.groupby("Age Band", observed=False)
            .size()
            .reset_index(name="Customers")
        )

        age_group_counts = age_group_counts[
            age_group_counts["Customers"] > 0
        ]

        fig_age = go.Figure()

        fig_age.add_trace(
            go.Bar(
                x=age_group_counts["Age Band"].astype(str),
                y=age_group_counts["Customers"],
                marker=dict(
                    color=[
                        "#5943D9", "#7548E8", "#9255F2",
                        "#AC68F5", "#C17AF7", "#D295FA", "#DCA8FC"
                    ][:len(age_group_counts)],
                    line=dict(width=0)
                ),
                text=age_group_counts["Customers"],
                textposition="outside",
                textfont=dict(color=TEXT, size=10),
                hovertemplate=(
                    "<b>Age band %{x}</b><br>"
                    "Customers: %{y:,}<extra></extra>"
                )
            )
        )

        fig_age.update_layout(
            yaxis_title="Customers",
            xaxis_title=None
        )

        chart_style(fig_age, 310)

        st.plotly_chart(
            fig_age,
            use_container_width=True,
            config={"displayModeBar": False}
        )

    with gender_col:

        render_section_heading(
            "Churn by Gender",
            "Customer status composition within each gender",
            MAGENTA
        )

        gender_group = (
            filtered_df.groupby("Gender", observed=True)["Churn"]
            .agg(["count", "sum"])
            .reset_index()
        )

        gender_group["Retained"] = (
            gender_group["count"] - gender_group["sum"]
        )

        gender_group["Churned"] = gender_group["sum"]

        fig_gender = go.Figure()

        fig_gender.add_trace(
            go.Bar(
                name="Retained",
                x=gender_group["Gender"],
                y=gender_group["Retained"],
                marker_color=VIOLET,
                hovertemplate=(
                    "%{x}<br>Retained: %{y:,}<extra></extra>"
                )
            )
        )

        fig_gender.add_trace(
            go.Bar(
                name="Churned",
                x=gender_group["Gender"],
                y=gender_group["Churned"],
                marker_color=MAGENTA,
                hovertemplate=(
                    "%{x}<br>Churned: %{y:,}<extra></extra>"
                )
            )
        )

        fig_gender.update_layout(
            barmode="stack",
            yaxis_title="Customers",
            xaxis_title=None,
            legend=dict(
                orientation="h",
                y=1.12,
                x=0.5,
                xanchor="center",
                font=dict(size=10)
            )
        )

        chart_style(fig_gender, 310)

        st.plotly_chart(
            fig_gender,
            use_container_width=True,
            config={"displayModeBar": False}
        )

    st.write("")

    # --------------------------------------------------------
    # TENURE ANALYSIS
    # --------------------------------------------------------

    tenure_col, charge_col = st.columns([1.15, 1], gap="medium")

    with tenure_col:

        render_section_heading(
            "Churn Across Customer Tenure",
            "Observed churn rate by tenure band",
            MAGENTA
        )

        tenure_bins = [0, 6, 12, 24, 36, 48, 60, 100]
        tenure_labels = [
            "0–5", "6–11", "12–23", "24–35",
            "36–47", "48–59", "60+"
        ]

        tenure_analysis = filtered_df.copy()

        tenure_analysis["Tenure Band"] = pd.cut(
            tenure_analysis["Tenure in Months"],
            bins=tenure_bins,
            labels=tenure_labels,
            right=False
        )

        tenure_summary = (
            tenure_analysis.groupby("Tenure Band", observed=False)
            .agg(
                Customers=("Churn", "count"),
                Churned=("Churn", "sum")
            )
            .reset_index()
        )

        tenure_summary = tenure_summary[
            tenure_summary["Customers"] > 0
        ]

        tenure_summary["Churn Rate"] = (
            tenure_summary["Churned"]
            / tenure_summary["Customers"]
            * 100
        )

        fig_tenure = go.Figure()

        fig_tenure.add_trace(
            go.Bar(
                x=tenure_summary["Tenure Band"].astype(str),
                y=tenure_summary["Churn Rate"],
                marker=dict(
                    color=tenure_summary["Churn Rate"],
                    colorscale=[
                        [0, "#27C8F5"],
                        [0.5, "#9147FF"],
                        [1, "#F044A6"]
                    ],
                    line=dict(width=0)
                ),
                text=[
                    f"{value:.1f}%"
                    for value in tenure_summary["Churn Rate"]
                ],
                textposition="outside",
                textfont=dict(color=TEXT, size=10),
                hovertemplate=(
                    "<b>Tenure %{x} months</b><br>"
                    "Churn rate: %{y:.2f}%<extra></extra>"
                )
            )
        )

        fig_tenure.update_layout(
            yaxis_title="Churn Rate",
            xaxis_title="Tenure (months)",
            yaxis=dict(ticksuffix="%")
        )

        chart_style(fig_tenure, 310)

        st.plotly_chart(
            fig_tenure,
            use_container_width=True,
            config={"displayModeBar": False}
        )

    # --------------------------------------------------------
    # MONTHLY CHARGE DISTRIBUTION
    # --------------------------------------------------------

    with charge_col:

        render_section_heading(
            "Monthly Charge Distribution",
            "Monthly billing distribution by customer status",
            CYAN
        )

        fig_charge = go.Figure()

        fig_charge.add_trace(
            go.Box(
                y=filtered_df.loc[
                    filtered_df["Churn"] == 0,
                    "Monthly Charge"
                ],
                name="Retained",
                marker_color=CYAN,
                boxpoints=False,
                line=dict(color=CYAN, width=2),
                fillcolor="rgba(39,200,245,0.12)",
                hovertemplate=(
                    "Monthly charge: $%{y:.2f}<extra>Retained</extra>"
                )
            )
        )

        fig_charge.add_trace(
            go.Box(
                y=filtered_df.loc[
                    filtered_df["Churn"] == 1,
                    "Monthly Charge"
                ],
                name="Churned",
                marker_color=MAGENTA,
                boxpoints=False,
                line=dict(color=MAGENTA, width=2),
                fillcolor="rgba(240,68,166,0.12)",
                hovertemplate=(
                    "Monthly charge: $%{y:.2f}<extra>Churned</extra>"
                )
            )
        )

        fig_charge.update_layout(
            yaxis_title="Monthly Charge ($)",
            xaxis_title=None,
            legend=dict(
                orientation="h",
                y=1.12,
                x=0.5,
                xanchor="center",
                font=dict(size=10)
            )
        )

        chart_style(fig_charge, 310)

        st.plotly_chart(
            fig_charge,
            use_container_width=True,
            config={"displayModeBar": False}
        )

    st.write("")

    # --------------------------------------------------------
    # CONTRACT ANALYSIS
    # --------------------------------------------------------

    render_section_heading(
        "Contract Behaviour",
        "Customer volume and observed churn rate by contract",
        "#A88AFF"
    )

    contract_analysis = (
        filtered_df.groupby("Contract", observed=True)
        .agg(
            Customers=("Churn", "count"),
            Churned=("Churn", "sum")
        )
        .reset_index()
    )

    contract_analysis["Churn Rate"] = (
        contract_analysis["Churned"]
        / contract_analysis["Customers"]
        * 100
    )

    contract_analysis = contract_analysis.sort_values(
        "Churn Rate", ascending=False
    )

    fig_contract_intelligence = go.Figure()

    fig_contract_intelligence.add_trace(
        go.Bar(
            name="Customers",
            x=contract_analysis["Contract"],
            y=contract_analysis["Customers"],
            marker_color="#5543C9",
            hovertemplate=(
                "<b>%{x}</b><br>"
                "Customers: %{y:,}<extra></extra>"
            ),
            yaxis="y"
        )
    )

    fig_contract_intelligence.add_trace(
        go.Scatter(
            name="Churn Rate",
            x=contract_analysis["Contract"],
            y=contract_analysis["Churn Rate"],
            mode="lines+markers",
            marker=dict(
                color=MAGENTA,
                size=10,
                line=dict(color="#FFFFFF", width=1)
            ),
            line=dict(color=MAGENTA, width=3),
            hovertemplate=(
                "<b>%{x}</b><br>"
                "Churn rate: %{y:.2f}%<extra></extra>"
            ),
            yaxis="y2"
        )
    )

    fig_contract_intelligence.update_layout(
        yaxis=dict(
            title="Customer Count",
            gridcolor="rgba(125,145,190,0.13)"
        ),
        yaxis2=dict(
            title="Churn Rate (%)",
            overlaying="y",
            side="right",
            range=[0, max(100, contract_analysis["Churn Rate"].max() * 1.15)],
            ticksuffix="%",
            showgrid=False
        ),
        xaxis_title=None,
        legend=dict(
            orientation="h",
            y=1.12,
            x=0.5,
            xanchor="center"
        ),
        margin=dict(l=15, r=15, t=35, b=15)
    )

    chart_style(fig_contract_intelligence, 350)

    st.plotly_chart(
        fig_contract_intelligence,
        use_container_width=True,
        config={"displayModeBar": False}
    )

    # --------------------------------------------------------
    # SERVICE ADOPTION
    # --------------------------------------------------------

    st.write("")

    render_section_heading(
        "Service Adoption & Churn",
        "Observed churn rate across subscribed service categories",
        CYAN
    )

    service_columns = [
        "Phone Service",
        "Internet Service",
        "Online Security",
        "Online Backup",
        "Device Protection Plan",
        "Premium Tech Support",
        "Streaming TV",
        "Streaming Movies",
        "Streaming Music",
        "Unlimited Data"
    ]

    available_services = [
        column for column in service_columns
        if column in filtered_df.columns
    ]

    service_data = []

    for column in available_services:

        service_temp = filtered_df[[column, "Churn"]].copy()

        service_temp[column] = (
            service_temp[column]
            .fillna("Unknown")
            .astype(str)
        )

        grouped_service = (
            service_temp.groupby(column, observed=True)["Churn"]
            .agg(["count", "mean"])
            .reset_index()
        )

        for _, row in grouped_service.iterrows():

            service_data.append({
                "Service": column,
                "Category": row[column],
                "Customers": int(row["count"]),
                "Churn Rate": float(row["mean"] * 100)
            })

    service_df = pd.DataFrame(service_data)

    if not service_df.empty:

        fig_services = go.Figure()

        fig_services.add_trace(
            go.Bar(
                x=service_df["Churn Rate"],
                y=(
                    service_df["Service"]
                    + " · "
                    + service_df["Category"]
                ),
                orientation="h",
                marker=dict(
                    color=service_df["Churn Rate"],
                    colorscale=[
                        [0, "#27C8F5"],
                        [0.5, "#9147FF"],
                        [1, "#F044A6"]
                    ],
                    line=dict(width=0)
                ),
                text=[
                    f"{value:.1f}%"
                    for value in service_df["Churn Rate"]
                ],
                textposition="outside",
                textfont=dict(color=TEXT, size=10),
                hovertemplate=(
                    "<b>%{y}</b><br>"
                    "Churn rate: %{x:.2f}%<extra></extra>"
                )
            )
        )

        fig_services.update_layout(
            xaxis=dict(
                title="Observed Churn Rate",
                ticksuffix="%"
            ),
            yaxis=dict(
                autorange="reversed"
            ),
            margin=dict(l=15, r=55, t=15, b=15)
        )

        chart_style(fig_services, max(350, len(service_df) * 24))

        st.plotly_chart(
            fig_services,
            use_container_width=True,
            config={"displayModeBar": False}
        )

    # --------------------------------------------------------
    # SEGMENT SUMMARY
    # --------------------------------------------------------

    st.write("")

    render_section_heading(
        "Segment Summary",
        "Customer records matching the current filters"
    )

    summary_columns = [
        "Customer ID",
        "Gender",
        "Age",
        "Contract",
        "Tenure in Months",
        "Internet Type",
        "Monthly Charge",
        "Customer Status"
    ]

    available_summary_columns = [
        column for column in summary_columns
        if column in filtered_df.columns
    ]

    st.dataframe(
        filtered_df[available_summary_columns],
        use_container_width=True,
        hide_index=True,
        height=350
    )

    st.caption(
        f"Displaying {filtered_total:,} customer records "
        "after applying the selected filters."
    )

elif selected_page == "◈  Model Intelligence":

    import numpy as np
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import (
        roc_curve,
        confusion_matrix,
        roc_auc_score,
        precision_score,
        recall_score,
        f1_score,
        accuracy_score
    )

    # ---------------------------------------------------------
    # 1. PAGE HEADER
    # ---------------------------------------------------------

    st.html("""
    <div style="padding:8px 0 24px 0;">
        <div style="font-size:12px;letter-spacing:3px;color:#A78BFA;
                    font-weight:700;text-transform:uppercase;">
            MODEL EVALUATION & DIAGNOSTICS
        </div>
        <div style="font-size:34px;font-weight:800;color:#F3F5FF;
                    font-family:Manrope,sans-serif;margin-top:8px;">
            Model Intelligence
        </div>
        <div style="font-size:14px;color:#A8B5D0;margin-top:8px;">
            Performance evaluation, validation evidence and decision behaviour
            of the churn classification models.
        </div>
    </div>
    """)

    # ---------------------------------------------------------
    # 2. VERIFIED CROSS-VALIDATION RESULTS
    # ---------------------------------------------------------

    cv_results = pd.DataFrame({
        "Model": [
            "Logistic Regression",
            "Decision Tree",
            "Random Forest",
            "Gradient Boosting"
        ],
        "Accuracy": [0.8499, 0.8482, 0.8746, 0.8845],
        "Precision": [0.7473, 0.7257, 0.8327, 0.8492],
        "Recall": [0.7124, 0.7492, 0.6983, 0.7204],
        "F1 Score": [0.7288, 0.7368, 0.7593, 0.7794],
        "ROC-AUC": [0.9127, 0.9005, 0.9286, 0.9415]
    })

    # ---------------------------------------------------------
    # 3. RECREATE THE ORIGINAL TEST SPLIT
    # ---------------------------------------------------------

    ci_df = load_customer_data()
    ci_model = load_model()

    numerical_features = [
        "Age",
        "Number of Dependents",
        "Latitude",
        "Longitude",
        "Number of Referrals",
        "Tenure in Months",
        "Avg Monthly Long Distance Charges",
        "Avg Monthly GB Download",
        "Monthly Charge"
    ]

    categorical_features = [
        "Gender",
        "Married",
        "Offer",
        "Phone Service",
        "Multiple Lines",
        "Internet Service",
        "Internet Type",
        "Online Security",
        "Online Backup",
        "Device Protection Plan",
        "Premium Tech Support",
        "Streaming TV",
        "Streaming Movies",
        "Streaming Music",
        "Unlimited Data",
        "Contract",
        "Paperless Billing",
        "Payment Method"
    ]

    model_features = numerical_features + categorical_features

    X_model = ci_df[model_features].copy()
    y_model = ci_df["Churn"].copy()

    X_train_ci, X_test_ci, y_train_ci, y_test_ci = train_test_split(
        X_model,
        y_model,
        test_size=0.20,
        random_state=42,
        stratify=y_model
    )

    # Predictions from the saved, trained pipeline
    test_probabilities = ci_model.predict_proba(X_test_ci)[:, 1]
    test_predictions = (
        test_probabilities >= CHURN_THRESHOLD
    ).astype(int)

    test_accuracy = accuracy_score(
        y_test_ci, test_predictions
    )

    test_precision = precision_score(
        y_test_ci, test_predictions, zero_division=0
    )

    test_recall = recall_score(
        y_test_ci, test_predictions, zero_division=0
    )

    test_f1 = f1_score(
        y_test_ci, test_predictions, zero_division=0
    )

    test_auc = roc_auc_score(
        y_test_ci, test_probabilities
    )

    # ---------------------------------------------------------
    # 4. PERFORMANCE SUMMARY
    # ---------------------------------------------------------

    render_section_heading(
        "Performance Summary",
        "Final Gradient Boosting model evaluated on the held-out test set."
    )

    m1, m2, m3, m4, m5 = st.columns(5)

    with m1:
        render_kpi_card(
            "TEST ACCURACY",
            f"{test_accuracy:.1%}",
            "Correct classifications",
            "#9147FF",
            "◈"
        )

    with m2:
        render_kpi_card(
            "TEST PRECISION",
            f"{test_precision:.1%}",
            "Predicted churners that churned",
            "#27C8F5",
            "◎"
        )

    with m3:
        render_kpi_card(
            "TEST RECALL",
            f"{test_recall:.1%}",
            "Actual churners detected",
            "#F044A6",
            "◉"
        )

    with m4:
        render_kpi_card(
            "TEST F1 SCORE",
            f"{test_f1:.1%}",
            "Precision–recall balance",
            "#B794FF",
            "✦"
        )

    with m5:
        render_kpi_card(
            "TEST ROC-AUC",
            f"{test_auc:.1%}",
            "Discrimination capability",
            "#36D9B6",
            "⌁"
        )

    st.markdown("")

    # ---------------------------------------------------------
    # 5. MODEL COMPARISON
    # ---------------------------------------------------------

    render_section_heading(
        "Comparative Model Evaluation",
        "Five-fold stratified cross-validation results across four classifiers."
    )

    metric_choice = st.selectbox(
        "Performance metric",
        ["ROC-AUC", "F1 Score", "Accuracy", "Precision", "Recall"],
        key="model_comparison_metric"
    )

    metric_colors = {
        "Logistic Regression": "#27C8F5",
        "Decision Tree": "#F044A6",
        "Random Forest": "#B794FF",
        "Gradient Boosting": "#9147FF"
    }

    fig_compare = go.Figure()

    for model_name in cv_results["Model"]:

        selected_row = cv_results[
            cv_results["Model"] == model_name
        ]

        value = selected_row[metric_choice].values[0]

        fig_compare.add_trace(
            go.Bar(
                x=[model_name],
                y=[value],
                name=model_name,
                marker_color=metric_colors[model_name],
                marker_line_width=0,
                text=[f"{value:.2%}"],
                textposition="outside",
                textfont=dict(
                    color="#F3F5FF",
                    size=13
                ),
                hovertemplate=(
                    "<b>%{x}</b><br>"
                    + metric_choice
                    + ": %{y:.2%}<extra></extra>"
                )
            )
        )

    fig_compare.update_layout(
        barmode="group",
        height=390,
        showlegend=False,
        margin=dict(l=20, r=20, t=35, b=50),
        yaxis=dict(
            title=metric_choice,
            range=[0, 1.08],
            tickformat=".0%",
            gridcolor="rgba(148,163,184,0.12)"
        ),
        xaxis=dict(
            tickfont=dict(size=12)
        )
    )

    chart_style(fig_compare, height=390)
    st.plotly_chart(
        fig_compare,
        use_container_width=True,
        key="ci_model_comparison"
    )

    # Detailed comparison table

    display_cv = cv_results.copy()

    for col in [
        "Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"
    ]:
        display_cv[col] = display_cv[col].map(
            lambda value: f"{value:.2%}"
        )

    st.dataframe(
        display_cv,
        use_container_width=True,
        hide_index=True
    )

    st.html("""
    <div style="padding:16px 20px;border:1px solid rgba(145,71,255,0.25);
    border-radius:15px;background:linear-gradient(120deg,
    rgba(94,55,190,0.12),rgba(15,25,50,0.55));">
    <div style="font-size:14px;color:#E9D5FF;font-weight:700;">
    Model selection evidence
    </div>
    <div style="font-size:13px;color:#A8B5D0;margin-top:8px;line-height:1.7;">
    Gradient Boosting achieved the highest mean cross-validation accuracy,
    F1-score and ROC-AUC among the four evaluated classifiers.
    The final model was selected after comparing validation performance
    and subsequently evaluated on the held-out test set.
    </div>
    </div>
    """)

    st.markdown("")

    # ---------------------------------------------------------
    # 6. CROSS-VALIDATION ANALYSIS
    # ---------------------------------------------------------

    render_section_heading(
        "Validation Performance",
        "Mean scores obtained through stratified five-fold cross-validation."
    )

    fig_cv = go.Figure()

    cv_metrics = ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"]

    cv_gradient_boosting = cv_results[
        cv_results["Model"] == "Gradient Boosting"
    ].iloc[0]

    cv_values = [
        cv_gradient_boosting[metric]
        for metric in cv_metrics
    ]

    fig_cv.add_trace(
        go.Scatterpolar(
            r=cv_values,
            theta=cv_metrics,
            fill="toself",
            name="Gradient Boosting",
            line=dict(
                color="#9147FF",
                width=3
            ),
            fillcolor="rgba(145,71,255,0.22)"
        )
    )

    fig_cv.update_layout(
        polar=dict(
            bgcolor="rgba(10,16,35,0.3)",
            radialaxis=dict(
                visible=True,
                range=[0, 1],
                tickformat=".0%",
                gridcolor="rgba(148,163,184,0.15)"
            ),
            angularaxis=dict(
                gridcolor="rgba(148,163,184,0.15)"
            )
        ),
        height=400,
        margin=dict(l=40, r=40, t=35, b=35),
        showlegend=False
    )

    chart_style(fig_cv, height=400)

    cv_left, cv_right = st.columns([1.1, 1])

    with cv_left:
        st.plotly_chart(
            fig_cv,
            use_container_width=True,
            key="ci_cv_radar"
        )

    with cv_right:

        st.html("""
        <div style="padding:18px;border-radius:16px;
        border:1px solid rgba(105,119,220,0.23);
        background:rgba(13,24,51,0.72);">
        <div style="font-size:12px;color:#A8B5D0;
        letter-spacing:1.4px;font-weight:700;">
        VALIDATION PROTOCOL
        </div>
        <div style="font-size:25px;font-weight:800;color:#F3F5FF;
        margin-top:12px;">
        Stratified 5-Fold CV
        </div>
        <div style="font-size:13px;color:#A8B5D0;
        line-height:1.8;margin-top:12px;">
        The training data was partitioned into five stratified folds.
        Each model was evaluated across the folds, and the mean
        metrics were used to compare candidate classifiers.
        </div>
        <div style="height:1px;background:rgba(105,119,220,0.2);
        margin:16px 0;"></div>
        <div style="font-size:13px;color:#E9D5FF;font-weight:700;">
        Why validation matters
        </div>
        <div style="font-size:13px;color:#A8B5D0;
        line-height:1.8;margin-top:8px;">
        Cross-validation provides a broader estimate of performance
        than relying on a single split. It supports model selection
        while keeping the final test set separate.
        </div>
        </div>
        """)

    # ---------------------------------------------------------
    # 7. CONFUSION MATRIX
    # ---------------------------------------------------------

    render_section_heading(
        "Classification Diagnostics",
        "Actual versus predicted churn labels at the selected decision threshold."
    )

    cm = confusion_matrix(
        y_test_ci,
        test_predictions,
        labels=[0, 1]
    )

    fig_cm = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=["Predicted Stayed", "Predicted Churn"],
            y=["Actual Stayed", "Actual Churn"],
            colorscale=[
                [0, "#101B35"],
                [0.35, "#5145E5"],
                [0.7, "#9147FF"],
                [1, "#F044A6"]
            ],
            text=cm,
            texttemplate="%{text}",
            textfont=dict(
                size=20,
                color="#FFFFFF"
            ),
            hovertemplate=(
                "Actual: %{y}<br>"
                "Predicted: %{x}<br>"
                "Count: %{z}<extra></extra>"
            )
        )
    )

    fig_cm.update_layout(
        height=370,
        margin=dict(l=30, r=30, t=30, b=30)
    )

    chart_style(fig_cm, height=370)

    cm_left, cm_right = st.columns([1.15, 1])

    with cm_left:
        st.plotly_chart(
            fig_cm,
            use_container_width=True,
            key="ci_confusion_matrix"
        )

    with cm_right:

        tn, fp, fn, tp = cm.ravel()

        st.html(f"""
        <div style="display:grid;grid-template-columns:1fr 1fr;
        gap:12px;margin-top:10px;">

        <div style="padding:18px;border:1px solid rgba(39,200,245,0.25);
        border-radius:14px;background:rgba(39,200,245,0.07);">
        <div style="color:#27C8F5;font-size:12px;font-weight:700;">
        TRUE NEGATIVES
        </div>
        <div style="font-size:27px;color:#F3F5FF;font-weight:800;
        margin-top:8px;">{tn}</div>
        <div style="color:#A8B5D0;font-size:12px;margin-top:6px;">
        Correctly identified retained customers
        </div>
        </div>

        <div style="padding:18px;border:1px solid rgba(244,114,182,0.25);
        border-radius:14px;background:rgba(244,114,182,0.07);">
        <div style="color:#F044A6;font-size:12px;font-weight:700;">
        FALSE POSITIVES
        </div>
        <div style="font-size:27px;color:#F3F5FF;font-weight:800;
        margin-top:8px;">{fp}</div>
        <div style="color:#A8B5D0;font-size:12px;margin-top:6px;">
        Retained customers flagged as churn risks
        </div>
        </div>

        <div style="padding:18px;border:1px solid rgba(244,114,182,0.25);
        border-radius:14px;background:rgba(244,114,182,0.07);">
        <div style="color:#F044A6;font-size:12px;font-weight:700;">
        FALSE NEGATIVES
        </div>
        <div style="font-size:27px;color:#F3F5FF;font-weight:800;
        margin-top:8px;">{fn}</div>
        <div style="color:#A8B5D0;font-size:12px;margin-top:6px;">
        Churners missed by the classifier
        </div>
        </div>

        <div style="padding:18px;border:1px solid rgba(145,71,255,0.25);
        border-radius:14px;background:rgba(145,71,255,0.07);">
        <div style="color:#B794FF;font-size:12px;font-weight:700;">
        TRUE POSITIVES
        </div>
        <div style="font-size:27px;color:#F3F5FF;font-weight:800;
        margin-top:8px;">{tp}</div>
        <div style="color:#A8B5D0;font-size:12px;margin-top:6px;">
        Churners correctly detected
        </div>
        </div>

        </div>
        """)

    # ---------------------------------------------------------
    # 8. ROC CURVE
    # ---------------------------------------------------------

    render_section_heading(
        "Discrimination Analysis",
        "ROC curve for the final Gradient Boosting classifier on the test set."
    )

    fpr, tpr, roc_thresholds = roc_curve(
        y_test_ci,
        test_probabilities
    )

    fig_roc = go.Figure()

    fig_roc.add_trace(
        go.Scatter(
            x=fpr,
            y=tpr,
            mode="lines",
            name=f"Gradient Boosting · AUC {test_auc:.3f}",
            line=dict(
                color="#9147FF",
                width=3
            ),
            fill="tozeroy",
            fillcolor="rgba(145,71,255,0.10)"
        )
    )

    fig_roc.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random baseline",
            line=dict(
                color="#A8B5D0",
                width=1.5,
                dash="dash"
            )
        )
    )

    fig_roc.update_layout(
        height=400,
        xaxis=dict(
            title="False Positive Rate",
            range=[0, 1],
            gridcolor="rgba(148,163,184,0.12)"
        ),
        yaxis=dict(
            title="True Positive Rate",
            range=[0, 1],
            gridcolor="rgba(148,163,184,0.12)"
        ),
        margin=dict(l=30, r=30, t=30, b=30),
        legend=dict(
            orientation="h",
            y=-0.18
        )
    )

    chart_style(fig_roc, height=400)

    st.plotly_chart(
        fig_roc,
        use_container_width=True,
        key="ci_roc_curve"
    )

    # ---------------------------------------------------------
    # 9. FEATURE IMPORTANCE
    # ---------------------------------------------------------

    render_section_heading(
        "Feature Influence",
        "Relative contribution of transformed input features in the trained Gradient Boosting model."
    )

    preprocessor = ci_model.named_steps["preprocessor"]
    classifier = ci_model.named_steps["classifier"]

    transformed_names = preprocessor.get_feature_names_out()
    importances = classifier.feature_importances_

    importance_df = pd.DataFrame({
        "Feature": transformed_names,
        "Importance": importances
    })

    importance_df["Feature"] = (
        importance_df["Feature"]
        .str.replace("num__", "", regex=False)
        .str.replace("cat__", "", regex=False)
    )

    importance_df = importance_df.sort_values(
        "Importance",
        ascending=False
    )

    top_n = st.slider(
        "Number of features displayed",
        min_value=5,
        max_value=min(27, len(importance_df)),
        value=min(15, len(importance_df)),
        key="ci_feature_slider"
    )

    top_features = importance_df.head(top_n).sort_values(
        "Importance",
        ascending=True
    )

    fig_imp = go.Figure()

    fig_imp.add_trace(
        go.Bar(
            x=top_features["Importance"],
            y=top_features["Feature"],
            orientation="h",
            marker=dict(
                color=top_features["Importance"],
                colorscale=[
                    [0, "#27C8F5"],
                    [0.5, "#7435ED"],
                    [1, "#F044A6"]
                ],
                line=dict(width=0)
            ),
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Importance: %{x:.4f}<extra></extra>"
            )
        )
    )

    fig_imp.update_layout(
        height=max(420, top_n * 29),
        xaxis=dict(
            title="Feature Importance",
            gridcolor="rgba(148,163,184,0.12)"
        ),
        yaxis=dict(
            title="",
            gridcolor="rgba(148,163,184,0.05)"
        ),
        margin=dict(l=20, r=30, t=30, b=30)
    )

    chart_style(fig_imp, height=max(420, top_n * 29))

    st.plotly_chart(
        fig_imp,
        use_container_width=True,
        key="ci_feature_importance"
    )

    st.caption(
        "Feature importance measures relative contribution within the "
        "trained model. It does not establish causation or reveal "
        "whether a feature increases or decreases churn probability."
    )

    # ---------------------------------------------------------
    # 10. THRESHOLD ANALYSIS
    # ---------------------------------------------------------

    render_section_heading(
        "Decision Threshold Analysis",
        "Explore the precision–recall trade-off using out-of-fold "
        "threshold evaluation results."
    )

    threshold_df = pd.DataFrame({
        "Threshold": [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60],
        "Accuracy": [0.8638, 0.8727, 0.8786, 0.8854, 0.8845, 0.8858, 0.8833],
        "Precision": [0.7242, 0.7578, 0.7914, 0.8240, 0.8494, 0.8768, 0.9000],
        "Recall": [0.8395, 0.8100, 0.7766, 0.7579, 0.7204, 0.6950, 0.6622],
        "F1 Score": [0.7776, 0.7831, 0.7839, 0.7895, 0.7796, 0.7754, 0.7630]
    })

    fig_threshold = go.Figure()

    threshold_colors = {
        "Accuracy": "#27C8F5",
        "Precision": "#B794FF",
        "Recall": "#F044A6",
        "F1 Score": "#9147FF"
    }

    for metric in ["Accuracy", "Precision", "Recall", "F1 Score"]:

        fig_threshold.add_trace(
            go.Scatter(
                x=threshold_df["Threshold"],
                y=threshold_df[metric],
                mode="lines+markers",
                name=metric,
                line=dict(
                    color=threshold_colors[metric],
                    width=3
                ),
                marker=dict(
                    size=8
                )
            )
        )

    fig_threshold.add_vline(
        x=CHURN_THRESHOLD,
        line_dash="dash",
        line_color="#F3F5FF",
        annotation_text=f"Selected threshold: {CHURN_THRESHOLD:.2f}",
        annotation_position="top"
    )

    fig_threshold.update_layout(
        height=420,
        xaxis=dict(
            title="Probability Threshold",
            tickformat=".0%",
            gridcolor="rgba(148,163,184,0.12)"
        ),
        yaxis=dict(
            title="Metric Score",
            range=[0.60, 1.0],
            tickformat=".0%",
            gridcolor="rgba(148,163,184,0.12)"
        ),
        legend=dict(
            orientation="h",
            y=-0.2
        ),
        margin=dict(l=30, r=30, t=50, b=50)
    )

    chart_style(fig_threshold, height=420)

    st.plotly_chart(
        fig_threshold,
        use_container_width=True,
        key="ci_threshold_curve"
    )

    threshold_display = threshold_df.copy()

    for col in ["Accuracy", "Precision", "Recall", "F1 Score"]:
        threshold_display[col] = threshold_display[col].map(
            lambda value: f"{value:.2%}"
        )

    threshold_display["Threshold"] = threshold_display[
        "Threshold"
    ].map(lambda value: f"{value:.2f}")

    st.dataframe(
        threshold_display,
        use_container_width=True,
        hide_index=True
    )

    st.html("""
    <div style="padding:18px;border-radius:15px;
    border:1px solid rgba(145,71,255,0.28);
    background:rgba(13,24,51,0.72);">
    <div style="font-size:14px;color:#E9D5FF;font-weight:700;">
    Threshold selection
    </div>
    <div style="font-size:13px;color:#A8B5D0;line-height:1.8;
    margin-top:8px;">
    The 0.45 threshold was selected using out-of-fold predictions
    on the training set based on F1-score. The threshold analysis
    shown here is based on training-set out-of-fold evaluation,
    not the final test set.
    </div>
    </div>
    """)

    # ---------------------------------------------------------
    # 11. MODEL DETAILS
    # ---------------------------------------------------------

    render_section_heading(
        "Model Configuration",
        "Training configuration of the final deployed classifier."
    )

    detail1, detail2, detail3 = st.columns(3)

    with detail1:
        st.html("""
        <div style="padding:18px;border-radius:15px;
        background:rgba(13,24,51,0.8);
        border:1px solid rgba(105,119,220,0.23);">
        <div style="color:#A8B5D0;font-size:12px;font-weight:700;">
        CLASSIFIER
        </div>
        <div style="font-size:21px;color:#F3F5FF;font-weight:800;
        margin-top:10px;">Gradient Boosting</div>
        </div>
        """)

    with detail2:
        st.html("""
        <div style="padding:18px;border-radius:15px;
        background:rgba(13,24,51,0.8);
        border:1px solid rgba(105,119,220,0.23);">
        <div style="color:#A8B5D0;font-size:12px;font-weight:700;">
        DECISION THRESHOLD
        </div>
        <div style="font-size:21px;color:#F3F5FF;font-weight:800;
        margin-top:10px;">0.45</div>
        </div>
        """)

    with detail3:
        st.html("""
        <div style="padding:18px;border-radius:15px;
        background:rgba(13,24,51,0.8);
        border:1px solid rgba(105,119,220,0.23);">
        <div style="color:#A8B5D0;font-size:12px;font-weight:700;">
        TRAINING STRATEGY
        </div>
        <div style="font-size:21px;color:#F3F5FF;font-weight:800;
        margin-top:10px;">80 / 20 Split</div>
        </div>
        """)

    st.markdown("")

    st.markdown("""
    | Parameter | Configuration |
    |---|---|
    | Algorithm | Gradient Boosting Classifier |
    | Number of estimators | 100 |
    | Learning rate | 0.1 |
    | Maximum depth | 3 |
    | Random state | 42 |
    | Cross-validation | Stratified 5-fold |
    | Decision threshold | 0.45 |
    | Feature preprocessing | Median / mode imputation, StandardScaler, OneHotEncoder |
    """)

elif selected_page == "⌁  Prediction Studio":

    import numpy as np
    import plotly.graph_objects as go

    # ---------------------------------------------------------
    # PAGE HEADER
    # ---------------------------------------------------------
    st.html("""
    <div style="
        padding:12px 0 24px 0;
        border-bottom:1px solid rgba(130,110,255,0.22);
        margin-bottom:24px;">
        <div style="
            color:#A78BFA;
            font-size:11px;
            font-weight:700;
            letter-spacing:3px;
            text-transform:uppercase;
            margin-bottom:10px;">
            ANALYTICAL WORKSPACE / CUSTOMER RISK
        </div>
        <div style="
            font-family:Manrope,sans-serif;
            font-size:36px;
            font-weight:800;
            color:#F3F5FF;
            letter-spacing:-1.5px;">
            Individual Risk Assessment
        </div>
        <div style="
            color:#A8B5D0;
            font-size:14px;
            margin-top:9px;">
            Evaluate customer-level churn propensity using the trained
            Gradient Boosting classification pipeline.
        </div>
    </div>
    """)

    if model is None or df is None:
        st.error(
            "The customer dataset or trained model could not be loaded. "
            "Verify the data and model paths in app.py."
        )
        st.stop()

    # ---------------------------------------------------------
    # FEATURE DEFINITIONS
    # ---------------------------------------------------------
    numeric_features = [
        "Age",
        "Number of Dependents",
        "Latitude",
        "Longitude",
        "Number of Referrals",
        "Tenure in Months",
        "Avg Monthly Long Distance Charges",
        "Avg Monthly GB Download",
        "Monthly Charge",
    ]

    categorical_features = [
        "Gender",
        "Married",
        "Offer",
        "Phone Service",
        "Multiple Lines",
        "Internet Service",
        "Internet Type",
        "Online Security",
        "Online Backup",
        "Device Protection Plan",
        "Premium Tech Support",
        "Streaming TV",
        "Streaming Movies",
        "Streaming Music",
        "Unlimited Data",
        "Contract",
        "Paperless Billing",
        "Payment Method",
    ]

    model_features = numeric_features + categorical_features

    missing_features = [
        feature for feature in model_features
        if feature not in df.columns
    ]

    if missing_features:
        st.error(
            "The dataset does not contain the required model features: "
            + ", ".join(missing_features)
        )
        st.stop()

    # ---------------------------------------------------------
    # INPUT WORKSPACE
    # ---------------------------------------------------------
    st.markdown(
        "### Customer profile",
        help="Enter a customer profile to estimate churn probability."
    )

    st.caption(
        "All inputs correspond to the original features used during "
        "training. Values are processed by the saved model pipeline."
    )

    # Form avoids rerunning the entire page for every input change
    with st.form("prediction_studio_form"):

        st.markdown("#### Demographics & relationship")

        col1, col2, col3 = st.columns(3)

        with col1:
            age = st.number_input(
                "Age",
                min_value=18,
                max_value=100,
                value=int(df["Age"].median()),
                step=1
            )

            gender_options = sorted(
                df["Gender"].dropna().astype(str).unique().tolist()
            )

            gender = st.selectbox(
                "Gender",
                gender_options
            )

            married_options = sorted(
                df["Married"].dropna().astype(str).unique().tolist()
            )

            married = st.selectbox(
                "Married",
                married_options
            )

        with col2:
            dependents = st.number_input(
                "Number of Dependents",
                min_value=0,
                max_value=20,
                value=int(df["Number of Dependents"].median()),
                step=1
            )

            referrals = st.number_input(
                "Number of Referrals",
                min_value=0,
                max_value=100,
                value=int(df["Number of Referrals"].median()),
                step=1
            )

            tenure = st.slider(
                "Tenure in Months",
                min_value=0,
                max_value=72,
                value=int(df["Tenure in Months"].median()),
                step=1
            )

        with col3:
            contract_options = sorted(
                df["Contract"].dropna().astype(str).unique().tolist()
            )

            contract = st.selectbox(
                "Contract",
                contract_options
            )

            offer_options = sorted(
                df["Offer"].dropna().astype(str).unique().tolist()
            )

            offer = st.selectbox(
                "Offer",
                offer_options
            )

            billing_options = sorted(
                df["Paperless Billing"].dropna().astype(str).unique().tolist()
            )

            billing = st.selectbox(
                "Paperless Billing",
                billing_options
            )

        st.markdown("---")
        st.markdown("#### Connectivity & services")

        col4, col5, col6 = st.columns(3)

        with col4:

            phone_options = sorted(
                df["Phone Service"].dropna().astype(str).unique().tolist()
            )

            phone_service = st.selectbox(
                "Phone Service",
                phone_options
            )

            multiple_lines_options = sorted(
                df["Multiple Lines"].dropna().astype(str).unique().tolist()
            )

            multiple_lines = st.selectbox(
                "Multiple Lines",
                multiple_lines_options
            )

            internet_options = sorted(
                df["Internet Service"].dropna().astype(str).unique().tolist()
            )

            internet_service = st.selectbox(
                "Internet Service",
                internet_options
            )

        with col5:

            internet_type_options = sorted(
                df["Internet Type"].dropna().astype(str).unique().tolist()
            )

            internet_type = st.selectbox(
                "Internet Type",
                internet_type_options
            )

            security_options = sorted(
                df["Online Security"].dropna().astype(str).unique().tolist()
            )

            online_security = st.selectbox(
                "Online Security",
                security_options
            )

            backup_options = sorted(
                df["Online Backup"].dropna().astype(str).unique().tolist()
            )

            online_backup = st.selectbox(
                "Online Backup",
                backup_options
            )

        with col6:

            protection_options = sorted(
                df["Device Protection Plan"].dropna().astype(str).unique().tolist()
            )

            device_protection = st.selectbox(
                "Device Protection Plan",
                protection_options
            )

            support_options = sorted(
                df["Premium Tech Support"].dropna().astype(str).unique().tolist()
            )

            premium_support = st.selectbox(
                "Premium Tech Support",
                support_options
            )

            unlimited_options = sorted(
                df["Unlimited Data"].dropna().astype(str).unique().tolist()
            )

            unlimited_data = st.selectbox(
                "Unlimited Data",
                unlimited_options
            )

        st.markdown("---")
        st.markdown("#### Entertainment & payment")

        col7, col8, col9 = st.columns(3)

        with col7:

            tv_options = sorted(
                df["Streaming TV"].dropna().astype(str).unique().tolist()
            )

            streaming_tv = st.selectbox(
                "Streaming TV",
                tv_options
            )

            movies_options = sorted(
                df["Streaming Movies"].dropna().astype(str).unique().tolist()
            )

            streaming_movies = st.selectbox(
                "Streaming Movies",
                movies_options
            )

        with col8:

            music_options = sorted(
                df["Streaming Music"].dropna().astype(str).unique().tolist()
            )

            streaming_music = st.selectbox(
                "Streaming Music",
                music_options
            )

            payment_options = sorted(
                df["Payment Method"].dropna().astype(str).unique().tolist()
            )

            payment_method = st.selectbox(
                "Payment Method",
                payment_options
            )

        with col9:

            monthly_charge = st.number_input(
                "Monthly Charge",
                min_value=0.0,
                max_value=1000.0,
                value=float(df["Monthly Charge"].median()),
                step=1.0
            )

            long_distance = st.number_input(
                "Avg Monthly Long Distance Charges",
                min_value=0.0,
                max_value=1000.0,
                value=float(
                    df["Avg Monthly Long Distance Charges"].median()
                ),
                step=1.0
            )

            monthly_download = st.number_input(
                "Avg Monthly GB Download",
                min_value=0.0,
                max_value=10000.0,
                value=float(
                    df["Avg Monthly GB Download"].median()
                ),
                step=1.0
            )

        st.markdown("---")
        st.markdown("#### Geographic attributes")

        col10, col11 = st.columns(2)

        with col10:

            latitude = st.number_input(
                "Latitude",
                min_value=-90.0,
                max_value=90.0,
                value=float(df["Latitude"].median()),
                step=0.01,
                format="%.6f"
            )

        with col11:

            longitude = st.number_input(
                "Longitude",
                min_value=-180.0,
                max_value=180.0,
                value=float(df["Longitude"].median()),
                step=0.01,
                format="%.6f"
            )

        submitted = st.form_submit_button(
            "Evaluate Churn Risk",
            use_container_width=True
        )

    # ---------------------------------------------------------
    # PREDICTION
    # ---------------------------------------------------------
    if submitted:

        input_data = {
            "Age": age,
            "Number of Dependents": dependents,
            "Latitude": latitude,
            "Longitude": longitude,
            "Number of Referrals": referrals,
            "Tenure in Months": tenure,
            "Avg Monthly Long Distance Charges": long_distance,
            "Avg Monthly GB Download": monthly_download,
            "Monthly Charge": monthly_charge,

            "Gender": gender,
            "Married": married,
            "Offer": offer,
            "Phone Service": phone_service,
            "Multiple Lines": multiple_lines,
            "Internet Service": internet_service,
            "Internet Type": internet_type,
            "Online Security": online_security,
            "Online Backup": online_backup,
            "Device Protection Plan": device_protection,
            "Premium Tech Support": premium_support,
            "Streaming TV": streaming_tv,
            "Streaming Movies": streaming_movies,
            "Streaming Music": streaming_music,
            "Unlimited Data": unlimited_data,
            "Contract": contract,
            "Paperless Billing": billing,
            "Payment Method": payment_method,
        }

        input_df = pd.DataFrame(
            [input_data],
            columns=model_features
        )

        try:

            probability = float(
                model.predict_proba(input_df)[0][1]
            )

            prediction = int(
                probability >= CHURN_THRESHOLD
            )

        except Exception as e:

            st.error(
                f"Prediction could not be generated: {e}"
            )
            st.stop()

        # -----------------------------------------------------
        # RISK CLASSIFICATION
        # -----------------------------------------------------
        if probability >= CHURN_THRESHOLD:

            risk_label = "Elevated Churn Risk"
            risk_color = "#F044A6"
            risk_message = (
                "This customer is classified as a churn candidate "
                "under the configured decision threshold."
            )

        elif probability >= 0.25:

            risk_label = "Moderate Churn Probability"
            risk_color = "#F4B860"
            risk_message = (
                "The estimated probability is below the classification "
                "threshold, but this customer may merit monitoring."
            )

        else:

            risk_label = "Lower Churn Probability"
            risk_color = "#27C8F5"
            risk_message = (
                "The estimated probability is comparatively low "
                "under the current model."
            )

        # -----------------------------------------------------
        # RESULTS
        # -----------------------------------------------------
        st.markdown("---")

        st.markdown(
            "## Assessment results"
        )

        st.caption(
            "Results generated by the saved Gradient Boosting pipeline."
        )

        result_col1, result_col2 = st.columns(
            [1.05, 1.5],
            gap="large"
        )

        with result_col1:

            st.html(f"""
            <div style="
                background:linear-gradient(
                    145deg,
                    rgba(22,34,69,0.96),
                    rgba(10,18,42,0.96)
                );
                border:1px solid {risk_color}55;
                border-radius:22px;
                padding:26px;
                box-shadow:0 12px 40px rgba(0,0,0,0.22);
            ">
                <div style="
                    color:#A8B5D0;
                    font-size:12px;
                    letter-spacing:2px;
                    font-weight:700;
                    text-transform:uppercase;">
                    Estimated Churn Probability
                </div>

                <div style="
                    color:{risk_color};
                    font-family:Manrope,sans-serif;
                    font-size:54px;
                    font-weight:800;
                    margin:16px 0 10px 0;">
                    {probability:.1%}
                </div>

                <div style="
                    color:{risk_color};
                    font-size:16px;
                    font-weight:700;">
                    {risk_label}
                </div>

                <div style="
                    color:#A8B5D0;
                    font-size:13px;
                    margin-top:15px;
                    line-height:1.7;">
                    {risk_message}
                </div>
            </div>
            """)

        with result_col2:

            fig_gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=probability * 100,
                    number={
                        "suffix": "%",
                        "font": {
                            "size": 36,
                            "color": "#F3F5FF"
                        }
                    },
                    gauge={
                        "axis": {
                            "range": [0, 100],
                            "tickvals": [0, 25, 45, 75, 100],
                            "tickfont": {
                                "color": "#A8B5D0",
                                "size": 11
                            }
                        },
                        "bar": {
                            "color": risk_color,
                            "thickness": 0.24
                        },
                        "bgcolor": "#101B35",
                        "borderwidth": 0,
                        "steps": [
                            {
                                "range": [0, 25],
                                "color": "rgba(39,200,245,0.15)"
                            },
                            {
                                "range": [25, 45],
                                "color": "rgba(244,184,96,0.15)"
                            },
                            {
                                "range": [45, 100],
                                "color": "rgba(240,68,166,0.15)"
                            }
                        ],
                        "threshold": {
                            "line": {
                                "color": "#FFFFFF",
                                "width": 3
                            },
                            "thickness": 0.8,
                            "value": CHURN_THRESHOLD * 100
                        }
                    }
                )
            )

            fig_gauge.update_layout(
                height=300,
                margin=dict(
                    l=20,
                    r=20,
                    t=40,
                    b=20
                ),
                paper_bgcolor="rgba(0,0,0,0)",
                font=dict(
                    color="#F3F5FF"
                )
            )

            st.plotly_chart(
                fig_gauge,
                use_container_width=True
            )

            st.caption(
                f"Decision threshold: {CHURN_THRESHOLD:.0%}. "
                "The white marker indicates the configured threshold."
            )

        # -----------------------------------------------------
        # CLASSIFICATION OUTCOME
        # -----------------------------------------------------
        if prediction == 1:

            st.warning(
                f"Classification: CHURN CANDIDATE — probability "
                f"{probability:.1%} meets or exceeds the "
                f"{CHURN_THRESHOLD:.0%} threshold."
            )

        else:

            st.success(
                f"Classification: NOT FLAGGED — probability "
                f"{probability:.1%} is below the "
                f"{CHURN_THRESHOLD:.0%} threshold."
            )

        # -----------------------------------------------------
        # PROFILE SUMMARY
        # -----------------------------------------------------
        st.markdown("---")

        st.markdown(
            "### Customer profile summary"
        )

        summary_col1, summary_col2, summary_col3, summary_col4 = (
            st.columns(4)
        )

        summary_col1.metric(
            "Contract",
            contract
        )

        summary_col2.metric(
            "Tenure",
            f"{tenure} months"
        )

        summary_col3.metric(
            "Monthly Charge",
            f"${monthly_charge:,.2f}"
        )

        summary_col4.metric(
            "Internet Type",
            internet_type
        )

        # -----------------------------------------------------
        # INPUT PROFILE TABLE
        # -----------------------------------------------------
        with st.expander(
            "Review all submitted customer attributes"
        ):

            st.dataframe(
                input_df.T.rename(
                    columns={0: "Input Value"}
                ),
                use_container_width=True
            )

        # -----------------------------------------------------
        # INTERPRETATION
        # -----------------------------------------------------
        st.markdown("---")

        st.markdown(
            "### Interpretation"
        )

        st.markdown(
            f"""
            - **Estimated probability:** {probability:.1%}
            - **Decision threshold:** {CHURN_THRESHOLD:.0%}
            - **Classification:** {"Churn candidate" if prediction == 1 else "Not flagged"}
            - **Model:** Gradient Boosting Classifier
            - **Assessment basis:** The customer's supplied feature values
              processed through the trained preprocessing pipeline.
            """
        )

        st.caption(
            "Probability is a model estimate, not a certainty or a "
            "causal explanation. The classification threshold determines "
            "the label, not the probability itself."
        )

elif selected_page == "▤  Batch Prediction":

    import numpy as np
    import pandas as pd
    import plotly.express as px
    import plotly.graph_objects as go

    # ---------------------------------------------------------
    # HEADER
    # ---------------------------------------------------------
    st.html("""
    <div style="
        padding:12px 0 24px 0;
        border-bottom:1px solid rgba(130,110,255,0.22);
        margin-bottom:24px;">
        <div style="
            color:#A78BFA;
            font-size:11px;
            font-weight:700;
            letter-spacing:3px;
            text-transform:uppercase;
            margin-bottom:10px;">
            ANALYTICAL WORKSPACE / PORTFOLIO SCORING
        </div>
        <div style="
            font-family:Manrope,sans-serif;
            font-size:36px;
            font-weight:800;
            color:#F3F5FF;
            letter-spacing:-1.5px;">
            Batch Risk Assessment
        </div>
        <div style="
            color:#A8B5D0;
            font-size:14px;
            margin-top:9px;">
            Score customer portfolios, prioritise retention opportunities
            and export actionable risk intelligence.
        </div>
    </div>
    """)

    # ---------------------------------------------------------
    # CHECK MODEL
    # ---------------------------------------------------------
    if model is None or df is None:

        st.error(
            "The dataset or trained model could not be loaded. "
            "Check the paths in app.py."
        )

        st.stop()

    # ---------------------------------------------------------
    # REQUIRED MODEL FEATURES
    # ---------------------------------------------------------
    numeric_features = [
        "Age",
        "Number of Dependents",
        "Latitude",
        "Longitude",
        "Number of Referrals",
        "Tenure in Months",
        "Avg Monthly Long Distance Charges",
        "Avg Monthly GB Download",
        "Monthly Charge",
    ]

    categorical_features = [
        "Gender",
        "Married",
        "Offer",
        "Phone Service",
        "Multiple Lines",
        "Internet Service",
        "Internet Type",
        "Online Security",
        "Online Backup",
        "Device Protection Plan",
        "Premium Tech Support",
        "Streaming TV",
        "Streaming Movies",
        "Streaming Music",
        "Unlimited Data",
        "Contract",
        "Paperless Billing",
        "Payment Method",
    ]

    model_features = numeric_features + categorical_features

    # ---------------------------------------------------------
    # UPLOAD SECTION
    # ---------------------------------------------------------
    st.markdown("### Portfolio upload")

    st.markdown(
        """
        Upload a CSV file containing customer records and the model's
        required input features.

        <span style="color:#A8B5D0;font-size:13px;">
        Customer identifiers and additional non-model columns are
        preserved in the export when provided.
        </span>
        """,
        unsafe_allow_html=True
    )

    uploaded_file = st.file_uploader(
        "Choose customer CSV",
        type=["csv"],
        key="batch_customer_upload"
    )

    # ---------------------------------------------------------
    # TEMPLATE DOWNLOAD
    # ---------------------------------------------------------
    template_df = df[model_features].head(5).copy()

    template_csv = template_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="Download sample input template",
        data=template_csv,
        file_name="telechurn_batch_input_template.csv",
        mime="text/csv",
        use_container_width=False
    )

    st.caption(
        "The template contains the 27 model input columns and sample "
        "records from the dataset. Replace the sample rows with the "
        "customer records you wish to score."
    )

    # ---------------------------------------------------------
    # PROCESS UPLOAD
    # ---------------------------------------------------------
    if uploaded_file is not None:

        try:

            uploaded_file.seek(0)

            batch_df = pd.read_csv(
                uploaded_file
            )

        except Exception as e:

            st.error(
                f"Could not read the uploaded CSV file: {e}"
            )

            st.stop()

        if batch_df.empty:

            st.error(
                "The uploaded file contains no customer records."
            )

            st.stop()

        # -----------------------------------------------------
        # COLUMN VALIDATION
        # -----------------------------------------------------
        missing_features = [
            feature
            for feature in model_features
            if feature not in batch_df.columns
        ]

        if missing_features:

            st.error(
                "The uploaded CSV is missing required model features:"
            )

            st.code(
                "\n".join(missing_features)
            )

            st.markdown(
                "Download the sample template above and ensure the "
                "uploaded file contains all 27 required feature columns."
            )

            st.stop()

        # -----------------------------------------------------
        # DUPLICATE COLUMN VALIDATION
        # -----------------------------------------------------
        duplicated_columns = batch_df.columns[
            batch_df.columns.duplicated()
        ].tolist()

        if duplicated_columns:

            st.error(
                "The uploaded CSV contains duplicate column names: "
                + ", ".join(map(str, duplicated_columns))
            )

            st.stop()

        # -----------------------------------------------------
        # PREPARE MODEL INPUT
        # -----------------------------------------------------
        batch_input = batch_df[
            model_features
        ].copy()

        # -----------------------------------------------------
        # VALIDATE NUMERICAL FEATURES
        # -----------------------------------------------------
        numerical_validation_errors = []

        for feature in numeric_features:

            original_values = batch_input[feature]

            converted_values = pd.to_numeric(
                original_values,
                errors="coerce"
            )

            invalid_mask = (
                original_values.notna()
                & converted_values.isna()
            )

            if invalid_mask.any():

                numerical_validation_errors.append(
                    f"{feature}: "
                    f"{int(invalid_mask.sum())} invalid non-numeric value(s)"
                )

            batch_input[feature] = converted_values

        if numerical_validation_errors:

            st.error(
                "Numerical validation failed. Correct the following "
                "columns in your CSV:"
            )

            for error in numerical_validation_errors:

                st.write(
                    f"- {error}"
                )

            st.stop()

        # -----------------------------------------------------
        # VALIDATE INFINITE NUMBERS
        # -----------------------------------------------------
        infinite_columns = []

        for feature in numeric_features:

            values = batch_input[feature]

            if values.notna().any():

                if np.isinf(
                    values.dropna().to_numpy(dtype=float)
                ).any():

                    infinite_columns.append(feature)

        if infinite_columns:

            st.error(
                "Infinite numerical values were detected in: "
                + ", ".join(infinite_columns)
            )

            st.stop()

        # -----------------------------------------------------
        # VALIDATE CATEGORICAL FEATURES
        # -----------------------------------------------------
        categorical_validation_errors = []

        for feature in categorical_features:

            values = batch_input[feature]

            if (
                values.notna()
                & values.astype(str).str.strip().eq("")
            ).any():

                categorical_validation_errors.append(
                    feature
                )

        if categorical_validation_errors:

            st.warning(
                "Blank categorical values detected in: "
                + ", ".join(categorical_validation_errors)
                + ". These will be treated as missing and handled "
                "by the model's fitted imputation pipeline."
            )

            for feature in categorical_validation_errors:

                batch_input[feature] = (
                    batch_input[feature]
                    .replace(
                        r"^\s*$",
                        np.nan,
                        regex=True
                    )
                )

        # -----------------------------------------------------
        # SCORING
        # -----------------------------------------------------
        st.markdown("---")

        st.markdown(
            "### Portfolio scoring"
        )

        st.caption(
            "All records are evaluated using the loaded model "
            "and its fitted preprocessing pipeline."
        )

        try:

            probabilities = model.predict_proba(
                batch_input
            )[:, 1]

            predictions = (
                probabilities >= CHURN_THRESHOLD
            ).astype(int)

        except Exception as e:

            st.error(
                f"Batch prediction failed: {e}"
            )

            st.stop()

        # -----------------------------------------------------
        # RESULT DATAFRAME
        # -----------------------------------------------------
        results_df = batch_df.copy()

        results_df["Churn Probability"] = probabilities

        results_df["Churn Probability (%)"] = (
            probabilities * 100
        ).round(2)

        results_df["Churn Prediction"] = predictions

        results_df["Prediction Label"] = np.where(
            predictions == 1,
            "Churn Candidate",
            "Not Flagged"
        )

        # -----------------------------------------------------
        # RISK BANDS
        # -----------------------------------------------------
        results_df["Risk Segment"] = np.select(
            [
                probabilities >= CHURN_THRESHOLD,
                probabilities >= 0.25,
            ],
            [
                "Elevated",
                "Moderate",
            ],
            default="Lower"
        )

        # -----------------------------------------------------
        # IDENTIFIER
        # -----------------------------------------------------
        if "Customer ID" in results_df.columns:

            results_df["Customer ID"] = (
                results_df["Customer ID"]
                .astype(str)
            )

        # -----------------------------------------------------
        # SORTING
        # -----------------------------------------------------
        results_df = results_df.sort_values(
            by="Churn Probability",
            ascending=False
        ).reset_index(drop=True)

        results_df.insert(
            0,
            "Risk Rank",
            np.arange(
                1,
                len(results_df) + 1
            )
        )

        # -----------------------------------------------------
        # PORTFOLIO METRICS
        # -----------------------------------------------------
        total_customers = len(results_df)

        flagged_customers = int(
            results_df["Churn Prediction"].sum()
        )

        not_flagged_customers = (
            total_customers - flagged_customers
        )

        portfolio_risk_rate = (
            flagged_customers / total_customers
            if total_customers > 0
            else 0
        )

        average_probability = float(
            results_df["Churn Probability"].mean()
        )

        elevated_count = int(
            (results_df["Risk Segment"] == "Elevated").sum()
        )

        moderate_count = int(
            (results_df["Risk Segment"] == "Moderate").sum()
        )

        lower_count = int(
            (results_df["Risk Segment"] == "Lower").sum()
        )

        # -----------------------------------------------------
        # KPI CARDS
        # -----------------------------------------------------
        st.markdown(
            "### Portfolio intelligence"
        )

        kpi1, kpi2, kpi3, kpi4 = st.columns(4)

        with kpi1:

            render_kpi_card(
                "Customers Scored",
                f"{total_customers:,}",
                "Records successfully processed",
                "#9147FF",
                "◈"
            )

        with kpi2:

            render_kpi_card(
                "Churn Candidates",
                f"{flagged_customers:,}",
                f"{portfolio_risk_rate:.1%} of uploaded portfolio",
                "#F044A6",
                "◉"
            )

        with kpi3:

            render_kpi_card(
                "Average Probability",
                f"{average_probability:.1%}",
                "Mean estimated churn probability",
                "#27C8F5",
                "⌁"
            )

        with kpi4:

            render_kpi_card(
                "Elevated Risk",
                f"{elevated_count:,}",
                f"Threshold ≥ {CHURN_THRESHOLD:.0%}",
                "#F4B860",
                "△"
            )

        # -----------------------------------------------------
        # RISK DISTRIBUTION
        # -----------------------------------------------------
        st.markdown("---")

        st.markdown(
            "### Risk distribution"
        )

        risk_col1, risk_col2 = st.columns(
            [1.05, 1.4],
            gap="large"
        )

        with risk_col1:

            risk_distribution = pd.DataFrame({
                "Risk Segment": [
                    "Elevated",
                    "Moderate",
                    "Lower"
                ],
                "Customers": [
                    elevated_count,
                    moderate_count,
                    lower_count
                ]
            })

            fig_risk = go.Figure(
                data=[
                    go.Pie(
                        labels=risk_distribution[
                            "Risk Segment"
                        ],
                        values=risk_distribution[
                            "Customers"
                        ],
                        hole=0.68,
                        sort=False,
                        marker=dict(
                            colors=[
                                "#F044A6",
                                "#F4B860",
                                "#27C8F5"
                            ],
                            line=dict(
                                color="#050B1C",
                                width=3
                            )
                        ),
                        textinfo="label+percent",
                        textfont=dict(
                            color="#F3F5FF",
                            size=12
                        ),
                        hovertemplate=(
                            "%{label}<br>"
                            "Customers: %{value:,}<br>"
                            "Share: %{percent}<extra></extra>"
                        )
                    )
                ]
            )

            fig_risk.update_layout(
                height=360,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                legend=dict(
                    font=dict(
                        color="#A8B5D0"
                    )
                ),
                margin=dict(
                    l=10,
                    r=10,
                    t=20,
                    b=20
                )
            )

            st.plotly_chart(
                fig_risk,
                use_container_width=True
            )

        with risk_col2:

            risk_breakdown = pd.DataFrame({
                "Segment": [
                    "Elevated",
                    "Moderate",
                    "Lower"
                ],
                "Customers": [
                    elevated_count,
                    moderate_count,
                    lower_count
                ],
                "Share": [
                    elevated_count / total_customers,
                    moderate_count / total_customers,
                    lower_count / total_customers
                ]
            })

            st.dataframe(
                risk_breakdown.assign(
                    Share=risk_breakdown["Share"].map(
                        lambda x: f"{x:.1%}"
                    )
                ),
                hide_index=True,
                use_container_width=True
            )

            st.markdown(
                f"""
                <div style="
                    background:rgba(22,34,69,0.7);
                    border:1px solid rgba(105,119,220,0.25);
                    border-radius:14px;
                    padding:18px;
                    margin-top:12px;">
                    <div style="
                        color:#A8B5D0;
                        font-size:12px;
                        letter-spacing:1px;
                        font-weight:700;">
                        PORTFOLIO FLAGGING THRESHOLD
                    </div>
                    <div style="
                        color:#F3F5FF;
                        font-size:26px;
                        font-weight:800;
                        font-family:Manrope,sans-serif;
                        margin-top:8px;">
                        {CHURN_THRESHOLD:.0%}
                    </div>
                    <div style="
                        color:#A8B5D0;
                        font-size:13px;
                        line-height:1.7;
                        margin-top:8px;">
                        Customers with probability at or above this
                        threshold are flagged as churn candidates.
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

        # -----------------------------------------------------
        # PROBABILITY DISTRIBUTION
        # -----------------------------------------------------
        st.markdown("---")

        st.markdown(
            "### Probability landscape"
        )

        fig_hist = px.histogram(
            results_df,
            x="Churn Probability",
            nbins=25,
            color_discrete_sequence=[
                "#9147FF"
            ]
        )

        fig_hist.add_vline(
            x=CHURN_THRESHOLD,
            line_dash="dash",
            line_color="#F044A6",
            line_width=2,
            annotation_text=(
                f"Threshold {CHURN_THRESHOLD:.0%}"
            ),
            annotation_font_color="#F044A6"
        )

        fig_hist.update_layout(
            height=350,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(
                color="#A8B5D0"
            ),
            xaxis=dict(
                title="Estimated Churn Probability",
                gridcolor="rgba(105,119,220,0.15)"
            ),
            yaxis=dict(
                title="Customer Count",
                gridcolor="rgba(105,119,220,0.15)"
            ),
            margin=dict(
                l=20,
                r=20,
                t=30,
                b=30
            )
        )

        st.plotly_chart(
            fig_hist,
            use_container_width=True
        )

        # -----------------------------------------------------
        # TOP RISK CUSTOMERS
        # -----------------------------------------------------
        st.markdown("---")

        st.markdown(
            "### Highest-risk customers"
        )

        top_n = min(
            20,
            total_customers
        )

        top_risk_df = results_df.head(
            top_n
        ).copy()

        if "Customer ID" in top_risk_df.columns:

            display_customer_label = (
                "Customer ID"
            )

        else:

            display_customer_label = (
                "Risk Rank"
            )

        fig_top = px.bar(
            top_risk_df,
            x="Churn Probability",
            y=display_customer_label,
            orientation="h",
            color="Churn Probability",
            color_continuous_scale=[
                "#27C8F5",
                "#7435ED",
                "#F044A6"
            ],
            hover_data=[
                "Risk Segment",
                "Churn Probability (%)"
            ]
        )

        fig_top.update_layout(
            height=max(
                380,
                top_n * 27
            ),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(
                color="#A8B5D0"
            ),
            xaxis=dict(
                title="Churn Probability",
                tickformat=".0%",
                gridcolor="rgba(105,119,220,0.15)"
            ),
            yaxis=dict(
                title="",
                autorange="reversed"
            ),
            coloraxis_showscale=False,
            margin=dict(
                l=20,
                r=20,
                t=30,
                b=30
            )
        )

        st.plotly_chart(
            fig_top,
            use_container_width=True
        )

        # -----------------------------------------------------
        # CONTRACT ANALYSIS IF AVAILABLE
        # -----------------------------------------------------
        if "Contract" in results_df.columns:

            st.markdown("---")

            st.markdown(
                "### Risk by contract"
            )

            contract_risk = (
                results_df.groupby(
                    "Contract",
                    observed=True
                )
                .agg(
                    Customers=(
                        "Churn Probability",
                        "size"
                    ),
                    Average_Probability=(
                        "Churn Probability",
                        "mean"
                    ),
                    Flagged=(
                        "Churn Prediction",
                        "sum"
                    )
                )
                .reset_index()
            )

            contract_risk[
                "Flagged Rate"
            ] = (
                contract_risk["Flagged"]
                / contract_risk["Customers"]
            )

            fig_contract = go.Figure()

            fig_contract.add_trace(
                go.Bar(
                    x=contract_risk["Contract"],
                    y=contract_risk["Customers"],
                    name="Customers",
                    marker_color="#7435ED"
                )
            )

            fig_contract.add_trace(
                go.Scatter(
                    x=contract_risk["Contract"],
                    y=contract_risk["Average_Probability"],
                    name="Average Churn Probability",
                    yaxis="y2",
                    mode="lines+markers",
                    line=dict(
                        color="#27C8F5",
                        width=3
                    ),
                    marker=dict(
                        size=8
                    )
                )
            )

            fig_contract.update_layout(
                height=380,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(
                    color="#A8B5D0"
                ),
                yaxis=dict(
                    title="Customer Count",
                    gridcolor="rgba(105,119,220,0.15)"
                ),
                yaxis2=dict(
                    title="Average Probability",
                    overlaying="y",
                    side="right",
                    tickformat=".0%"
                ),
                legend=dict(
                    orientation="h",
                    y=-0.18
                ),
                margin=dict(
                    l=20,
                    r=50,
                    t=30,
                    b=60
                )
            )

            st.plotly_chart(
                fig_contract,
                use_container_width=True
            )

        # -----------------------------------------------------
        # RESULT TABLE
        # -----------------------------------------------------
        st.markdown("---")

        st.markdown(
            "### Scored customer portfolio"
        )

        st.caption(
            "Records are sorted from highest to lowest estimated "
            "churn probability."
        )

        preferred_columns = []

        if "Risk Rank" in results_df.columns:

            preferred_columns.append(
                "Risk Rank"
            )

        if "Customer ID" in results_df.columns:

            preferred_columns.append(
                "Customer ID"
            )

        preferred_columns.extend([
            "Churn Probability (%)",
            "Prediction Label",
            "Risk Segment"
        ])

        for feature in [
            "Contract",
            "Tenure in Months",
            "Monthly Charge",
            "Internet Type"
        ]:

            if feature in results_df.columns:

                preferred_columns.append(
                    feature
                )

        preferred_columns = list(
            dict.fromkeys(
                preferred_columns
            )
        )

        st.dataframe(
            results_df[
                preferred_columns
            ],
            hide_index=True,
            use_container_width=True,
            height=450
        )

        # -----------------------------------------------------
        # FILTER RESULTS
        # -----------------------------------------------------
        st.markdown(
            "#### Filter scored portfolio"
        )

        risk_filter = st.multiselect(
            "Risk segments",
            options=[
                "Elevated",
                "Moderate",
                "Lower"
            ],
            default=[
                "Elevated",
                "Moderate",
                "Lower"
            ],
            key="batch_risk_filter"
        )

        filtered_results = results_df[
            results_df["Risk Segment"].isin(
                risk_filter
            )
        ]

        st.dataframe(
            filtered_results[
                preferred_columns
            ],
            hide_index=True,
            use_container_width=True,
            height=350
        )

        # -----------------------------------------------------
        # EXPORT
        # -----------------------------------------------------
        st.markdown("---")

        st.markdown(
            "### Export scored portfolio"
        )

        export_col1, export_col2 = st.columns(
            2
        )

        with export_col1:

            scored_csv = results_df.to_csv(
                index=False
            ).encode("utf-8-sig")

            st.download_button(
                label="Download complete scored portfolio",
                data=scored_csv,
                file_name="telechurn_scored_portfolio.csv",
                mime="text/csv",
                use_container_width=True
            )

        with export_col2:

            filtered_csv = filtered_results.to_csv(
                index=False
            ).encode("utf-8-sig")

            st.download_button(
                label="Download filtered portfolio",
                data=filtered_csv,
                file_name="telechurn_filtered_portfolio.csv",
                mime="text/csv",
                use_container_width=True
            )

        st.success(
            f"Successfully scored {total_customers:,} customer records."
        )

        st.caption(
            "The exported probability is the model-estimated "
            "probability of churn. The classification flag is "
            "determined using the configured 45% threshold. "
            "These estimates should not be interpreted as certainty."
        )

    else:

        # -----------------------------------------------------
        # EMPTY STATE
        # -----------------------------------------------------
        st.html("""
        <div style="
            background:linear-gradient(
                145deg,
                rgba(22,34,69,0.8),
                rgba(10,18,42,0.8)
            );
            border:1px solid rgba(105,119,220,0.25);
            border-radius:20px;
            padding:35px 30px;
            margin-top:20px;
            text-align:center;">
            <div style="
                font-size:38px;
                color:#9147FF;
                margin-bottom:15px;">
                ◈
            </div>
            <div style="
                color:#F3F5FF;
                font-family:Manrope,sans-serif;
                font-size:22px;
                font-weight:800;">
                Awaiting customer portfolio
            </div>
            <div style="
                color:#A8B5D0;
                font-size:14px;
                max-width:650px;
                margin:12px auto 0 auto;
                line-height:1.8;">
                Upload a customer CSV above to generate individual
                churn probabilities, portfolio risk segmentation,
                prioritised customer rankings and downloadable results.
            </div>
        </div>
        """)
