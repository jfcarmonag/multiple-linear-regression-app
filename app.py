import io

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


st.set_page_config(
    page_title="Multiple Linear Regression Lab",
    page_icon="chart_with_upwards_trend",
    layout="wide",
)


def create_template_file() -> bytes:
    """Create a simple Excel template with predictors X1, X2 and target Y."""
    template = pd.DataFrame(
        {
            "X1": [1, 2, 3, 4, 5, 6],
            "X2": [10, 9, 7, 6, 4, 3],
            "Y": [6.2, 7.1, 8.9, 10.0, 11.8, 13.1],
        }
    )

    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        template.to_excel(writer, index=False, sheet_name="data")

    return output.getvalue()


def validate_data(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Validate an uploaded file for multiple linear regression."""
    if "Y" not in df.columns:
        raise ValueError("The file must contain a column named exactly Y.")

    predictor_columns = [column for column in df.columns if column != "Y"]

    if len(predictor_columns) < 2:
        raise ValueError("The file must contain at least two predictor columns in addition to Y.")

    clean_df = df[predictor_columns + ["Y"]].copy()
    clean_df = clean_df.dropna()

    for column in clean_df.columns:
        clean_df[column] = pd.to_numeric(clean_df[column], errors="coerce")

    clean_df = clean_df.dropna()

    if len(clean_df) < 3:
        raise ValueError("The file must contain at least three valid numeric rows.")

    usable_predictors = [
        column for column in predictor_columns if clean_df[column].nunique() >= 2
    ]

    if len(usable_predictors) < 2:
        raise ValueError("At least two predictor columns must contain two or more different values.")

    return clean_df[usable_predictors + ["Y"]], usable_predictors


def fit_multiple_regression(df: pd.DataFrame, predictor_columns: list[str]):
    """Fit a multiple linear regression model and return results."""
    x = df[predictor_columns]
    y = df["Y"]

    model = LinearRegression()
    model.fit(x, y)

    df_results = df.copy()
    df_results["Predicted Y"] = model.predict(x)
    df_results["Residual"] = df_results["Y"] - df_results["Predicted Y"]
    df_results["Absolute Error"] = df_results["Residual"].abs()
    df_results["Squared Error"] = df_results["Residual"] ** 2

    metrics = {
        "intercept": model.intercept_,
        "mae": mean_absolute_error(df_results["Y"], df_results["Predicted Y"]),
        "mse": mean_squared_error(df_results["Y"], df_results["Predicted Y"]),
        "rmse": np.sqrt(mean_squared_error(df_results["Y"], df_results["Predicted Y"])),
        "r2": r2_score(df_results["Y"], df_results["Predicted Y"]),
    }

    coefficients = pd.DataFrame(
        {
            "Predictor": predictor_columns,
            "Coefficient": model.coef_,
        }
    )

    return model, df_results, metrics, coefficients


def format_equation(intercept: float, coefficients: pd.DataFrame) -> str:
    """Create a readable LaTeX equation for the fitted model."""
    terms = [f"{intercept:.4f}"]
    for _, row in coefficients.iterrows():
        sign = "+" if row["Coefficient"] >= 0 else "-"
        terms.append(f"{sign} {abs(row['Coefficient']):.4f}{row['Predictor']}")
    return r"\hat{Y} = " + " ".join(terms)


def plot_observed_vs_predicted(df_results: pd.DataFrame):
    """Create an observed versus predicted plot."""
    min_value = min(df_results["Y"].min(), df_results["Predicted Y"].min())
    max_value = max(df_results["Y"].max(), df_results["Predicted Y"].max())

    fig, ax = plt.subplots(figsize=(8, 5))
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#F8FAFC")
    ax.scatter(
        df_results["Y"],
        df_results["Predicted Y"],
        color="#0EA5E9",
        edgecolor="#FFFFFF",
        linewidth=0.7,
        s=56,
    )
    ax.plot([min_value, max_value], [min_value, max_value], color="#EA580C", linewidth=2.2)
    ax.set_xlabel("Observed Y")
    ax.set_ylabel("Predicted Y")
    ax.set_title("Observed vs. Predicted")
    ax.tick_params(colors="#475569")
    ax.xaxis.label.set_color("#0F172A")
    ax.yaxis.label.set_color("#0F172A")
    ax.title.set_color("#0F172A")
    ax.grid(True, color="#CBD5E1", linewidth=0.8, alpha=0.65)
    for spine in ax.spines.values():
        spine.set_color("#CBD5E1")

    return fig


def plot_residuals(df_results: pd.DataFrame):
    """Create a residual plot against predicted values."""
    fig, ax = plt.subplots(figsize=(8, 5))
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#F8FAFC")
    ax.scatter(
        df_results["Predicted Y"],
        df_results["Residual"],
        color="#14B8A6",
        edgecolor="#FFFFFF",
        linewidth=0.7,
        s=56,
    )
    ax.axhline(0, linestyle="--", color="#EA580C", linewidth=1.7)
    ax.set_xlabel("Predicted Y")
    ax.set_ylabel("Residual")
    ax.set_title("Residual Plot")
    ax.tick_params(colors="#475569")
    ax.xaxis.label.set_color("#0F172A")
    ax.yaxis.label.set_color("#0F172A")
    ax.title.set_color("#0F172A")
    ax.grid(True, color="#CBD5E1", linewidth=0.8, alpha=0.65)
    for spine in ax.spines.values():
        spine.set_color("#CBD5E1")

    return fig


st.markdown(
    """
    <style>
        :root {
            --app-ink: #0F172A;
            --app-muted: #475569;
            --app-blue: #2563EB;
        }

        .stApp {
            background:
                radial-gradient(circle at top left, rgba(37, 99, 235, 0.10), transparent 30rem),
                linear-gradient(180deg, #F8FBFF 0%, #EEF6FF 48%, #FFFFFF 100%);
            color: var(--app-ink);
        }

        .block-container {
            padding-top: 2.8rem;
            padding-bottom: 4rem;
            max-width: 1180px;
        }

        h1 {
            color: var(--app-ink);
            letter-spacing: 0;
            line-height: 1;
            margin-bottom: 0.85rem;
        }

        h2, h3 {
            color: var(--app-ink);
            letter-spacing: 0;
        }

        div[data-testid="stVerticalBlockBorderWrapper"] {
            border-color: rgba(37, 99, 235, 0.18);
            background: rgba(255, 255, 255, 0.78);
            box-shadow: 0 18px 45px rgba(15, 23, 42, 0.06);
        }

        div[data-testid="stFileUploader"] section {
            border: 1px dashed rgba(37, 99, 235, 0.42);
            background: rgba(239, 246, 255, 0.92);
            border-radius: 14px;
        }

        div[data-testid="stFileUploader"] button,
        div[data-testid="stDownloadButton"] button {
            border-radius: 999px;
            border-color: rgba(37, 99, 235, 0.38);
            color: var(--app-blue);
            background: #FFFFFF;
        }

        div[data-testid="stFileUploader"] button:hover,
        div[data-testid="stDownloadButton"] button:hover {
            border-color: var(--app-blue);
            color: #1D4ED8;
            background: #F8FAFC;
        }

        div[data-testid="stMetric"] {
            border: 1px solid rgba(37, 99, 235, 0.14);
            border-radius: 14px;
            padding: 1rem 1rem;
            background: rgba(255, 255, 255, 0.86);
            box-shadow: 0 12px 30px rgba(15, 23, 42, 0.045);
        }

        div[data-testid="stMetric"] label {
            color: var(--app-muted);
        }

        div[data-testid="stMetric"] [data-testid="stMetricValue"] {
            color: var(--app-ink);
        }

        .hero-copy {
            color: var(--app-muted);
            font-size: 1.08rem;
            line-height: 1.65;
            max-width: 780px;
            margin-bottom: 1.2rem;
        }

        .stAlert {
            border-radius: 12px;
        }

        hr {
            border-color: rgba(37, 99, 235, 0.12);
            margin: 2rem 0;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


st.title("Multiple Linear Regression Lab")

st.markdown(
    """
<div class="hero-copy">
Upload an Excel file with one target column named <strong>Y</strong> and at least two numeric predictor columns.
The app fits the model, calculates errors, and shows the plots you need for interpretation.
</div>
""",
    unsafe_allow_html=True,
)

with st.container(border=True):
    st.latex(r"Y = \beta_0 + \beta_1 X_1 + \beta_2 X_2 + \cdots + \beta_p X_p")

st.divider()

upload_col, guide_col = st.columns([1.1, 1], gap="large")

with upload_col:
    st.subheader("Start With Your Data")
    uploaded_file = st.file_uploader(
        "Upload an Excel file",
        type=["xlsx"],
        help="Use a workbook with one Y column and at least two numeric predictor columns.",
    )

with guide_col:
    st.subheader("File Checklist")
    st.markdown(
        """
    - `.xlsx` format
    - A column named exactly `Y`
    - At least two predictor columns
    - Numeric values in all model columns
    - Empty rows are ignored
    """
    )

    st.download_button(
        label="Download template",
        data=create_template_file(),
        file_name="multiple_linear_regression_template.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        use_container_width=True,
    )

if uploaded_file is None:
    st.info("Upload an Excel file to generate the regression results.")
    st.stop()

try:
    raw_df = pd.read_excel(uploaded_file)
    df, predictor_columns = validate_data(raw_df)
    model, df_results, metrics, coefficients = fit_multiple_regression(df, predictor_columns)

except Exception as error:
    st.error(str(error))
    st.stop()


st.subheader("Uploaded Data")
st.dataframe(df, use_container_width=True)


st.subheader("Model Equation")
st.latex(format_equation(metrics["intercept"], coefficients))


st.subheader("Model Metrics")

col1, col2, col3 = st.columns(3)
col1.metric("Intercept", f"{metrics['intercept']:.4f}")
col2.metric("R²", f"{metrics['r2']:.4f}")
col3.metric("RMSE", f"{metrics['rmse']:.4f}")

col4, col5, col6 = st.columns(3)
col4.metric("MAE", f"{metrics['mae']:.4f}")
col5.metric("MSE", f"{metrics['mse']:.4f}")
col6.metric("Predictors", str(len(predictor_columns)))


st.subheader("Coefficients")
st.dataframe(coefficients, use_container_width=True)


st.subheader("Results Table")
st.dataframe(df_results, use_container_width=True)

csv_results = df_results.to_csv(index=False).encode("utf-8")

st.download_button(
    label="Download results as CSV",
    data=csv_results,
    file_name="multiple_linear_regression_results.csv",
    mime="text/csv",
)


st.subheader("Observed vs. Predicted Plot")
st.pyplot(plot_observed_vs_predicted(df_results))


st.subheader("Residual Plot")
st.pyplot(plot_residuals(df_results))
