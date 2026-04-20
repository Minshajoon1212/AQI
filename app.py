import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings("ignore")

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AQI Prediction App",
    page_icon="🌿",
    layout="wide",
)

# ── Title ─────────────────────────────────────────────────────────────────────
st.title("🌿 Air Quality Index (AQI) Prediction")
st.markdown("Upload your AQI dataset, train a model, and predict AQI values.")

# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.header("⚙️ Configuration")
model_choice = st.sidebar.selectbox(
    "Select Model",
    ["Random Forest", "Gradient Boosting", "Linear Regression"],
)
test_size = st.sidebar.slider("Test Size (%)", 10, 40, 20) / 100
random_state = st.sidebar.number_input("Random State", value=42, step=1)

# ── File Upload ───────────────────────────────────────────────────────────────
st.header("📂 Upload Dataset")
uploaded_file = st.file_uploader("Upload your AQI Excel/CSV file", type=["xlsx", "csv"])

@st.cache_data
def load_data(file):
    if file.name.endswith(".csv"):
        return pd.read_csv(file)
    else:
        return pd.read_excel(file)

if uploaded_file:
    df = load_data(uploaded_file)

    st.success(f"✅ Dataset loaded: {df.shape[0]} rows × {df.shape[1]} columns")

    # ── Data Preview ──────────────────────────────────────────────────────────
    with st.expander("📋 Preview Dataset", expanded=True):
        st.dataframe(df.head(20), use_container_width=True)

    with st.expander("📊 Dataset Info"):
        col1, col2 = st.columns(2)
        with col1:
            st.write("**Shape:**", df.shape)
            st.write("**Dtypes:**")
            st.dataframe(df.dtypes.rename("dtype").reset_index().rename(columns={"index": "Column"}))
        with col2:
            st.write("**Missing Values:**")
            missing = df.isnull().sum().reset_index()
            missing.columns = ["Column", "Missing Count"]
            st.dataframe(missing[missing["Missing Count"] > 0] if missing["Missing Count"].sum() > 0 else pd.DataFrame({"Info": ["No missing values"]}))

    # ── EDA ───────────────────────────────────────────────────────────────────
    st.header("📈 Exploratory Data Analysis")

    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()

    eda1, eda2 = st.columns(2)

    with eda1:
        st.subheader("Descriptive Statistics")
        st.dataframe(df[numeric_cols].describe().T, use_container_width=True)

    with eda2:
        st.subheader("Distribution Plot")
        dist_col = st.selectbox("Select column for distribution", numeric_cols)
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.hist(df[dist_col].dropna(), bins=30, color="#4CAF50", edgecolor="white")
        ax.set_title(f"Distribution of {dist_col}", fontsize=13)
        ax.set_xlabel(dist_col)
        ax.set_ylabel("Frequency")
        st.pyplot(fig)
        plt.close()

    # Correlation heatmap
    st.subheader("🔥 Correlation Heatmap")
    fig2, ax2 = plt.subplots(figsize=(12, 6))
    corr = df[numeric_cols].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdYlGn", ax=ax2,
                linewidths=0.5, annot_kws={"size": 8})
    ax2.set_title("Feature Correlation Matrix", fontsize=14)
    st.pyplot(fig2)
    plt.close()

    # ── Model Training ────────────────────────────────────────────────────────
    st.header("🤖 Model Training")

    target_col = st.selectbox("Select Target Column (AQI)", numeric_cols,
                              index=numeric_cols.index("AQI") if "AQI" in numeric_cols else 0)

    feature_cols = st.multiselect(
        "Select Feature Columns",
        [c for c in df.columns if c != target_col],
        default=[c for c in numeric_cols if c != target_col][:6],
    )

    if st.button("🚀 Train Model", type="primary") and feature_cols:
        # Preprocessing
        model_df = df[feature_cols + [target_col]].dropna()

        # Encode categorical features
        le_dict = {}
        for col in feature_cols:
            if model_df[col].dtype == "object":
                le = LabelEncoder()
                model_df[col] = le.fit_transform(model_df[col].astype(str))
                le_dict[col] = le

        X = model_df[feature_cols]
        y = model_df[target_col]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=int(random_state)
        )

        # Model selection
        if model_choice == "Random Forest":
            model = RandomForestRegressor(n_estimators=100, random_state=int(random_state))
        elif model_choice == "Gradient Boosting":
            model = GradientBoostingRegressor(n_estimators=100, random_state=int(random_state))
        else:
            model = LinearRegression()

        with st.spinner(f"Training {model_choice}..."):
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

        # ── Metrics ───────────────────────────────────────────────────────────
        mae  = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2   = r2_score(y_test, y_pred)

        st.subheader("📊 Model Performance")
        m1, m2, m3 = st.columns(3)
        m1.metric("MAE",  f"{mae:.3f}")
        m2.metric("RMSE", f"{rmse:.3f}")
        m3.metric("R² Score", f"{r2:.4f}")

        # ── Actual vs Predicted ───────────────────────────────────────────────
        col_a, col_b = st.columns(2)

        with col_a:
            st.subheader("Actual vs Predicted")
            fig3, ax3 = plt.subplots(figsize=(6, 5))
            ax3.scatter(y_test, y_pred, alpha=0.6, color="#2196F3", edgecolors="white", s=50)
            mn, mx = min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())
            ax3.plot([mn, mx], [mn, mx], "r--", lw=2, label="Perfect Fit")
            ax3.set_xlabel("Actual AQI")
            ax3.set_ylabel("Predicted AQI")
            ax3.set_title("Actual vs Predicted AQI")
            ax3.legend()
            st.pyplot(fig3)
            plt.close()

        with col_b:
            st.subheader("Residuals Plot")
            residuals = y_test.values - y_pred
            fig4, ax4 = plt.subplots(figsize=(6, 5))
            ax4.scatter(y_pred, residuals, alpha=0.6, color="#FF5722", edgecolors="white", s=50)
            ax4.axhline(0, color="black", linestyle="--", lw=2)
            ax4.set_xlabel("Predicted AQI")
            ax4.set_ylabel("Residuals")
            ax4.set_title("Residuals vs Predicted")
            st.pyplot(fig4)
            plt.close()

        # ── Feature Importance ────────────────────────────────────────────────
        if hasattr(model, "feature_importances_"):
            st.subheader("🔑 Feature Importance")
            fi = pd.Series(model.feature_importances_, index=feature_cols).sort_values(ascending=True)
            fig5, ax5 = plt.subplots(figsize=(8, max(4, len(feature_cols) * 0.4)))
            fi.plot(kind="barh", color="#4CAF50", ax=ax5)
            ax5.set_title("Feature Importances")
            ax5.set_xlabel("Importance")
            st.pyplot(fig5)
            plt.close()

        # ── Live Prediction ───────────────────────────────────────────────────
        st.header("🔮 Predict AQI")
        st.markdown("Enter values below to predict AQI in real-time.")

        input_data = {}
        pred_cols = st.columns(min(3, len(feature_cols)))
        for i, col in enumerate(feature_cols):
            with pred_cols[i % 3]:
                if col in le_dict:
                    options = le_dict[col].classes_.tolist()
                    val = st.selectbox(f"{col}", options, key=f"pred_{col}")
                    input_data[col] = le_dict[col].transform([val])[0]
                else:
                    mn_v = float(X[col].min())
                    mx_v = float(X[col].max())
                    mean_v = float(X[col].mean())
                    input_data[col] = st.number_input(
                        f"{col}", min_value=mn_v, max_value=mx_v,
                        value=mean_v, key=f"pred_{col}"
                    )

        if st.button("⚡ Predict AQI"):
            input_df = pd.DataFrame([input_data])
            prediction = model.predict(input_df)[0]

            # AQI category
            if prediction <= 50:
                category, color = "Good 🟢", "green"
            elif prediction <= 100:
                category, color = "Moderate 🟡", "orange"
            elif prediction <= 150:
                category, color = "Unhealthy for Sensitive Groups 🟠", "orange"
            elif prediction <= 200:
                category, color = "Unhealthy 🔴", "red"
            elif prediction <= 300:
                category, color = "Very Unhealthy 🟣", "purple"
            else:
                category, color = "Hazardous ⚫", "maroon"

            st.markdown(f"""
            <div style="padding:20px; border-radius:12px; background-color:#f0f4f8; text-align:center;">
                <h2 style="color:{color};">Predicted AQI: {prediction:.2f}</h2>
                <h3>Category: {category}</h3>
            </div>
            """, unsafe_allow_html=True)

else:
    st.info("👆 Please upload your AQI dataset (Excel or CSV) to get started.")
    st.markdown("""
    ### Expected Dataset Format
    Your dataset should contain pollutant columns such as:
    - `PM2.5`, `PM10`, `NO2`, `SO2`, `CO`, `O3` (features)
    - `AQI` (target variable)
    
    Other columns like `City`, `Date`, `State` are also supported.
    """)
