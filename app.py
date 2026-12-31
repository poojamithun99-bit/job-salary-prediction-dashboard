import os
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

st.set_page_config(
    page_title="Global AI Job Salary Dashboard",
    page_icon="💼",
    layout="wide",
)

# Adaptive CSS — Midnight Navy & Amber palette (works in Light & Dark modes)
st.markdown(
    """
    <style>
    /* Clean underline bar matching Amber accent */
    .stTabs [data-baseweb="tab-highlight"] {
        background-color: #D97706 !important;
        height: 2px !important;
    }

    /* Clean tab bar container */
    .stTabs [data-baseweb="tab-list"] {
        gap: 24px;
        border-bottom: 1px solid rgba(128, 128, 128, 0.25);
        padding-bottom: 0px;
    }

    /* Inactive tabs - clean text only */
    .stTabs [data-baseweb="tab"] {
        border-radius: 0px !important;
        padding: 10px 4px !important;
        background-color: transparent !important;
        border: none !important;
        color: var(--text-color) !important;
        font-weight: 500;
        opacity: 0.65;
        transition: opacity 0.2s ease;
    }

    .stTabs [data-baseweb="tab"]:hover {
        background-color: transparent !important;
        opacity: 1;
    }

    /* Active tab - clean bold text only, no background box */
    .stTabs [aria-selected="true"] {
        background-color: transparent !important;
        color: var(--text-color) !important;
        border: none !important;
        box-shadow: none !important;
        font-weight: 700 !important;
        opacity: 1 !important;
    }

    /* Rounded KPI metric cards (adaptive for Light & Dark modes) */
    [data-testid="stMetric"] {
        background-color: var(--secondary-background-color);
        border: 1px solid rgba(128, 128, 128, 0.22);
        border-radius: 14px;
        padding: 18px 20px;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.05);
        transition: border-color 0.2s ease, transform 0.15s ease;
    }
    [data-testid="stMetric"]:hover {
        border-color: #3B82F6;
        transform: translateY(-2px);
    }
    [data-testid="stMetricLabel"] {
        font-size: 0.9rem !important;
        opacity: 0.85;
    }
    [data-testid="stMetricValue"] {
        font-size: 1.75rem !important;
        font-weight: 700 !important;
    }

    /* Primary & Form Submit buttons — Deep Navy */
    div.stButton > button,
    div.stFormSubmitButton > button {
        background-color: #1E3A8A;
        color: #FFFFFF;
        border: none;
        border-radius: 10px;
        padding: 0.55rem 1.4rem;
        font-weight: 600;
        transition: background-color 0.2s ease, transform 0.1s ease;
    }
    div.stButton > button:hover,
    div.stFormSubmitButton > button:hover {
        background-color: #1D4ED8;
        color: #FFFFFF;
        transform: translateY(-1px);
    }

    /* Prediction output card — Amber accent border & value */
    .prediction-card {
        background-color: var(--secondary-background-color);
        border: 1px solid rgba(217, 119, 6, 0.45);
        border-radius: 14px;
        padding: 1.5rem 1.75rem;
        margin-top: 1.25rem;
        color: var(--text-color);
    }
    .prediction-value {
        color: #D97706;
        font-size: 2.1rem;
        font-weight: 700;
        margin: 0.35rem 0;
    }
    .prediction-sub {
        color: var(--text-color);
        opacity: 0.85;
        margin-bottom: 0;
        font-size: 0.98rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Friendly display labels for coded columns
LABELS = {
    "experience_level": {
        "EN": "EN — Entry-level / Junior",
        "MI": "MI — Mid-level",
        "SE": "SE — Senior",
        "EX": "EX — Executive",
    },
    "employment_type": {
        "FT": "FT — Full-time",
        "PT": "PT — Part-time",
        "CT": "CT — Contract",
        "FL": "FL — Freelance",
    },
    "company_size": {
        "S": "S — Small (<50)",
        "M": "M — Medium (50–250)",
        "L": "L — Large (>250)",
    },
    "remote_ratio": {
        0: "0% — On-site",
        50: "50% — Hybrid",
        100: "100% — Fully Remote",
    },
}

COUNTRY_NAMES = {
    "AE": "United Arab Emirates",
    "AM": "Armenia",
    "AR": "Argentina",
    "AS": "American Samoa",
    "AT": "Austria",
    "AU": "Australia",
    "BA": "Bosnia and Herzegovina",
    "BE": "Belgium",
    "BR": "Brazil",
    "CA": "Canada",
    "CF": "Central African Republic",
    "CH": "Switzerland",
    "CL": "Chile",
    "CN": "China",
    "CO": "Colombia",
    "CZ": "Czechia",
    "DE": "Germany",
    "DK": "Denmark",
    "DZ": "Algeria",
    "EE": "Estonia",
    "EG": "Egypt",
    "ES": "Spain",
    "FI": "Finland",
    "FR": "France",
    "GB": "United Kingdom",
    "GH": "Ghana",
    "GR": "Greece",
    "HK": "Hong Kong",
    "HR": "Croatia",
    "HU": "Hungary",
    "ID": "Indonesia",
    "IE": "Ireland",
    "IL": "Israel",
    "IN": "India",
    "IQ": "Iraq",
    "IR": "Iran",
    "IT": "Italy",
    "JP": "Japan",
    "KE": "Kenya",
    "KR": "South Korea",
    "LT": "Lithuania",
    "LU": "Luxembourg",
    "LV": "Latvia",
    "MD": "Moldova",
    "MT": "Malta",
    "MX": "Mexico",
    "MY": "Malaysia",
    "NG": "Nigeria",
    "NL": "Netherlands",
    "NO": "Norway",
    "NZ": "New Zealand",
    "PH": "Philippines",
    "PK": "Pakistan",
    "PL": "Poland",
    "PR": "Puerto Rico",
    "PT": "Portugal",
    "RO": "Romania",
    "RU": "Russia",
    "SA": "Saudi Arabia",
    "SE": "Sweden",
    "SG": "Singapore",
    "SI": "Slovenia",
    "SK": "Slovakia",
    "TH": "Thailand",
    "TR": "Turkey",
    "UA": "Ukraine",
    "US": "United States",
    "VN": "Vietnam",
    "ZA": "South Africa",
}


def format_country(code):
    return f"{code} — {COUNTRY_NAMES[code]}" if code in COUNTRY_NAMES else code


def style_chart(fig, height=400):
    """Apply transparent, theme-adaptive styling to Plotly figures."""
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=20, r=20, t=50, b=30),
        title_font=dict(size=16),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_xaxes(
        showgrid=True,
        gridcolor="rgba(128, 128, 128, 0.18)",
        zerolinecolor="rgba(128, 128, 128, 0.25)",
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor="rgba(128, 128, 128, 0.18)",
        zerolinecolor="rgba(128, 128, 128, 0.25)",
    )
    return fig


DATA_PATH = "ai_job_dataset.csv"


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def train_and_load_artifacts():
    df_raw = pd.read_csv(DATA_PATH)

    target = "salary_in_usd"
    cat_features = [
        "job_title",
        "experience_level",
        "employment_type",
        "company_location",
        "company_size",
        "employee_residence",
    ]
    num_features = [
        "work_year",
        "remote_ratio",
    ]

    cat_cols = [c for c in cat_features if c in df_raw.columns]
    num_cols = [c for c in num_features if c in df_raw.columns]
    feature_cols = cat_cols + num_cols

    df_clean = df_raw[feature_cols + [target]].dropna(subset=[target]).copy()
    X = df_clean[feature_cols]
    y = df_clean[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                num_cols,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                cat_cols,
            ),
        ]
    )

    model_defs = {
        "Linear Regression": Pipeline(
            [("preprocessor", preprocessor), ("regressor", LinearRegression())]
        ),
        "Random Forest": Pipeline(
            [
                ("preprocessor", preprocessor),
                (
                    "regressor",
                    RandomForestRegressor(
                        n_estimators=150,
                        max_depth=20,
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }

    metrics = {}
    trained_models = {}
    for name, pipe in model_defs.items():
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        metrics[name] = {
            "r2": round(float(r2_score(y_test, preds)), 4),
            "mae": round(float(mean_absolute_error(y_test, preds)), 2),
            "rmse": round(float(np.sqrt(mean_squared_error(y_test, preds))), 2),
        }
        trained_models[name] = pipe

    meta = {
        "categorical_features": cat_cols,
        "numeric_features": num_cols,
        "feature_cols": feature_cols,
        "metrics": metrics,
        "dropdown_options": {
            col: sorted(df_clean[col].dropna().astype(str).unique().tolist())
            for col in cat_cols
        },
        "numeric_ranges": {
            col: {
                "min": float(df_clean[col].min()),
                "max": float(df_clean[col].max()),
                "median": float(df_clean[col].median()),
            }
            for col in num_cols
        },
    }
    return trained_models, meta


if not os.path.exists(DATA_PATH):
    st.error(f"Dataset file `{DATA_PATH}` not found. Make sure it is in the same folder as `app.py`.")
    st.stop()

df = load_data()
models, metadata = train_and_load_artifacts()

st.title("Global AI Job Market & Salary Prediction Dashboard")
st.caption("Explore global AI/Data salaries across positions and countries, then predict compensation with ML.")

# Sidebar global filters
st.sidebar.header("Explore Filters")
if "experience_level" in df.columns:
    exp_options = sorted(df["experience_level"].dropna().unique())
    selected_exp = st.sidebar.multiselect(
        "Experience Level",
        exp_options,
        default=exp_options,
        format_func=lambda x: LABELS["experience_level"].get(x, x),
    )
    filtered_df = df[df["experience_level"].isin(selected_exp)].copy()
else:
    filtered_df = df.copy()

if "company_location" in filtered_df.columns:
    country_filter = st.sidebar.multiselect(
        "Filter Countries (optional)",
        sorted(df["company_location"].dropna().unique()),
        format_func=format_country,
    )
    if country_filter:
        filtered_df = filtered_df[filtered_df["company_location"].isin(country_filter)]

tab1, tab2, tab3, tab4 = st.tabs(
    ["1. Statistics", "2. Visualizations", "3. Feature Impact", "4. Salary Prediction"]
)

# ---------------- TAB 1: STATISTICS ----------------
with tab1:
    st.subheader("Dataset Overview & Key Metrics")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Job Listings", f"{len(filtered_df):,}")
    col2.metric("Average Salary (USD)", f"${filtered_df['salary_in_usd'].mean():,.0f}")
    col3.metric("Median Salary (USD)", f"${filtered_df['salary_in_usd'].median():,.0f}")
    col4.metric(
        "Countries",
        f"{filtered_df['company_location'].nunique()}" if "company_location" in filtered_df.columns else "N/A",
    )

    st.markdown("**Numeric Summary Statistics**")
    st.dataframe(filtered_df.describe().T, use_container_width=True)

    st.markdown("**Dataset Preview**")
    st.dataframe(filtered_df.head(15), use_container_width=True)

# ---------------- TAB 2: VISUALIZATIONS ----------------
with tab2:
    st.subheader("Market Distributions Across Roles & Countries")

    c1, c2 = st.columns(2)
    with c1:
        fig_hist = px.histogram(
            filtered_df,
            x="salary_in_usd",
            nbins=40,
            title="Salary Distribution (USD)",
            color_discrete_sequence=["#1E3A8A"],
        )
        fig_hist.update_layout(xaxis_title="Annual Salary (USD)", yaxis_title="Count")
        st.plotly_chart(style_chart(fig_hist), use_container_width=True)

    with c2:
        if "job_title" in filtered_df.columns:
            top_roles = (
                filtered_df.groupby("job_title")["salary_in_usd"]
                .mean()
                .sort_values(ascending=False)
                .head(10)
                .reset_index()
            )
            fig_roles = px.bar(
                top_roles.sort_values("salary_in_usd"),
                x="salary_in_usd",
                y="job_title",
                orientation="h",
                title="Top 10 Highest-Paying Job Titles",
                color_discrete_sequence=["#3B82F6"],
            )
            fig_roles.update_layout(xaxis_title="Avg Salary (USD)", yaxis_title="")
            st.plotly_chart(style_chart(fig_roles), use_container_width=True)

    if "company_location" in filtered_df.columns:
        country_avg = (
            filtered_df.groupby("company_location")["salary_in_usd"]
            .mean()
            .sort_values(ascending=False)
            .head(15)
            .reset_index()
        )
        fig_country = px.bar(
            country_avg,
            x="company_location",
            y="salary_in_usd",
            title="Top 15 Countries by Average Salary (USD)",
            color="salary_in_usd",
            color_continuous_scale=["#DBEAFE", "#3B82F6", "#1E3A8A"],
        )
        fig_country.update_layout(xaxis_title="Country", yaxis_title="Avg Salary (USD)")
        st.plotly_chart(style_chart(fig_country, height=420), use_container_width=True)

# ---------------- TAB 3: FEATURE IMPACT ----------------
with tab3:
    st.subheader("How Salary Changes Across Key Factors")

    col_a, col_b = st.columns(2)
    with col_a:
        if "work_year" in filtered_df.columns:
            year_trend = (
                filtered_df.groupby("work_year")["salary_in_usd"]
                .mean()
                .reset_index()
                .sort_values("work_year")
            )
            fig_year = px.line(
                year_trend,
                x="work_year",
                y="salary_in_usd",
                markers=True,
                title="Average Salary Trend by Work Year",
                color_discrete_sequence=["#D97706"],
            )
            fig_year.update_traces(line=dict(width=3), marker=dict(size=8, color="#1E3A8A"))
            fig_year.update_layout(xaxis_title="Work Year", yaxis_title="Avg Salary (USD)")
            st.plotly_chart(style_chart(fig_year), use_container_width=True)

    with col_b:
        if "remote_ratio" in filtered_df.columns:
            temp = filtered_df.copy()
            temp["work_mode"] = (
                temp["remote_ratio"]
                .map(LABELS["remote_ratio"])
                .fillna(temp["remote_ratio"].astype(str))
            )
            fig_remote = px.box(
                temp,
                x="work_mode",
                y="salary_in_usd",
                title="Salary Spread by Work Mode",
                color_discrete_sequence=["#3B82F6"],
            )
            fig_remote.update_layout(xaxis_title="Work Mode", yaxis_title="Salary (USD)")
            st.plotly_chart(style_chart(fig_remote), use_container_width=True)

    if "company_size" in filtered_df.columns and "experience_level" in filtered_df.columns:
        temp_size = filtered_df.copy()
        temp_size["experience_label"] = (
            temp_size["experience_level"]
            .map(LABELS["experience_level"])
            .fillna(temp_size["experience_level"])
        )
        temp_size["company_size_label"] = (
            temp_size["company_size"]
            .map(LABELS["company_size"])
            .fillna(temp_size["company_size"])
        )
        fig_size = px.box(
            temp_size,
            x="experience_label",
            y="salary_in_usd",
            color="company_size_label",
            title="Salary by Experience Level & Company Size",
            color_discrete_sequence=["#1E3A8A", "#3B82F6", "#64748B"],
        )
        fig_size.update_layout(xaxis_title="Experience Level", yaxis_title="Salary (USD)")
        st.plotly_chart(style_chart(fig_size, height=430), use_container_width=True)

# ---------------- TAB 4: PREDICTION ----------------
with tab4:
    st.subheader("Predict Annual Job Salary")
    st.write("Enter job profile details below and compare model predictions.")

    m_cols = st.columns(len(metadata["metrics"]))
    for idx, (m_name, m_vals) in enumerate(metadata["metrics"].items()):
        m_cols[idx].metric(
            label=f"{m_name} — R²",
            value=f"{m_vals['r2']:.3f}",
            delta=f"MAE: ${m_vals['mae']:,.0f} | RMSE: ${m_vals['rmse']:,.0f}",
            delta_color="off",
        )

    with st.expander("What do these metrics (R², MAE, RMSE) mean?"):
        st.markdown(
            """
            - **R² (R-Squared):** How much of the salary variation the model explains (closer to **1.0** is better).
            - **MAE (Mean Absolute Error):** Average dollar difference between the predicted and actual salary (lower is better).
            - **RMSE (Root Mean Squared Error):** Like MAE, but penalizes large prediction misses more heavily (lower is better).
            """
        )

    st.divider()

    top_c1, top_c2, top_c3 = st.columns(3)
    with top_c1:
        selected_model_name = st.selectbox("Choose Prediction Model", list(models.keys()), index=1)
    with top_c2:
        usd_to_inr = st.number_input("USD → INR rate (for local estimate)", value=84.0, step=0.5)
    with top_c3:
        annual_growth_pct = st.slider(
            "Assumed Annual Growth Rate for Future Years (%)",
            min_value=0.0,
            max_value=12.0,
            value=4.0,
            step=0.5,
            help="Used when predicting beyond the latest year in the dataset (e.g., 2027) with Random Forest.",
        )

    max_data_year = int(metadata["numeric_ranges"]["work_year"]["max"])

    with st.form("prediction_form"):
        input_data = {}
        cols = st.columns(3)

        all_fields = metadata["categorical_features"] + metadata["numeric_features"]
        for i, feat in enumerate(all_fields):
            label = feat.replace("_", " ").title()
            with cols[i % 3]:
                if feat in metadata["categorical_features"]:
                    options = metadata["dropdown_options"][feat]
                    if feat in LABELS:
                        input_data[feat] = st.selectbox(
                            label,
                            options,
                            format_func=lambda x, f=feat: LABELS[f].get(x, x),
                        )
                    elif feat in ("company_location", "employee_residence"):
                        input_data[feat] = st.selectbox(
                            label,
                            options,
                            format_func=format_country,
                        )
                    else:
                        input_data[feat] = st.selectbox(label, options)
                else:
                    r = metadata["numeric_ranges"][feat]
                    if feat == "remote_ratio":
                        input_data[feat] = st.selectbox(
                            label,
                            [0, 50, 100],
                            index=1,
                            format_func=lambda x: LABELS["remote_ratio"][x],
                        )
                    elif feat == "work_year":
                        input_data[feat] = st.slider(
                            label,
                            min_value=int(r["min"]),
                            max_value=2027,
                            value=2027,
                            step=1,
                        )
                    else:
                        input_data[feat] = st.slider(
                            label,
                            min_value=float(r["min"]),
                            max_value=float(r["max"]),
                            value=float(r["median"]),
                            step=1.0,
                        )

        submitted = st.form_submit_button("Predict Salary")

    if submitted:
        input_df = pd.DataFrame([input_data])[metadata["feature_cols"]]
        raw_pred_usd = float(models[selected_model_name].predict(input_df)[0])
        selected_year = int(input_data.get("work_year", max_data_year))
        years_ahead = max(0, selected_year - max_data_year)

        if years_ahead > 0 and selected_model_name == "Random Forest":
            pred_usd = raw_pred_usd * ((1 + annual_growth_pct / 100.0) ** years_ahead)
            note_text = (
                f"Base {max_data_year} Random Forest estimate (${raw_pred_usd:,.0f}) adjusted forward "
                f"{years_ahead} year(s) at {annual_growth_pct:.1f}%/year to project {selected_year}."
            )
        elif years_ahead > 0:
            pred_usd = raw_pred_usd
            note_text = (
                f"Linear Regression extrapolated {selected_year} from the historical "
                f"{int(metadata['numeric_ranges']['work_year']['min'])}–{max_data_year} trend."
            )
        else:
            pred_usd = raw_pred_usd
            note_text = ""

        pred_inr_lakhs = (pred_usd * usd_to_inr) / 100000

        st.markdown(
            f"""
            <div class="prediction-card">
                <h4 style="margin-top:0; margin-bottom:0;">Estimated Annual Compensation — {selected_year} ({selected_model_name})</h4>
                <div class="prediction-value">${pred_usd:,.0f} USD / year</div>
                <p class="prediction-sub">
                    Approx. <strong>₹{pred_inr_lakhs:,.2f} Lakhs / year</strong> (at ₹{usd_to_inr}/USD)
                    &nbsp;|&nbsp; ~${pred_usd/12:,.0f} USD / month
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if note_text:
            st.caption(note_text)