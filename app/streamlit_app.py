from pathlib import Path
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

warnings.filterwarnings("ignore", category=FutureWarning)

# ---------------------------------------------------------------------
# VOLTEX AI — software-only EV / V2G energy management demonstrator
# ---------------------------------------------------------------------
st.set_page_config(
    page_title="VOLTEX AI",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

APP_DIR = Path(__file__).resolve().parent
PROJECT_DIR = APP_DIR.parent
DATA_PATH = PROJECT_DIR / "data" / "voltex_dataset.csv"
MODEL_DIR = PROJECT_DIR / "models"

FEATURES = [
    "hour_of_day",
    "day_of_week",
    "grid_demand_kw",
    "ev_battery_level_pct",
    "ev_battery_capacity_kwh",
    "electricity_price_per_kwh",
    "solar_generation_kw",
    "temperature_c",
    "ev_connected",
    "user_departure_in_hrs",
    "grid_stability_score",
    "v2g_enabled",
]

DARK_CSS = """
<style>
    .stApp { background: #0b1220; color: #e5e7eb; }
    [data-testid="stSidebar"] { background: #111827; }
    [data-testid="stMetric"] {
        background: #111c2e; border: 1px solid #26364d;
        padding: 14px; border-radius: 12px;
    }
    div[data-testid="stAlert"] { border-radius: 10px; }
    .voltex-note {
        padding: 12px 15px; border: 1px solid #26364d;
        border-radius: 10px; background: #111c2e;
    }
</style>
"""
st.markdown(DARK_CSS, unsafe_allow_html=True)


# ------------------------------ Data/model loading --------------------
@st.cache_data
def load_data(path_string: str) -> pd.DataFrame:
    path = Path(path_string)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    return pd.read_csv(path)


@st.cache_resource
def load_models(model_dir_string: str):
    model_dir = Path(model_dir_string)
    classifier_path = model_dir / "voltex_classifier.pkl"
    regressor_path = model_dir / "voltex_regressor.pkl"
    encoder_path = model_dir / "label_encoder.pkl"

    missing = [
        str(p.name)
        for p in [classifier_path, regressor_path, encoder_path]
        if not p.exists()
    ]
    if missing:
        raise FileNotFoundError(
            "Missing model file(s): " + ", ".join(missing)
        )

    classifier = joblib.load(classifier_path)
    regressor = joblib.load(regressor_path)
    encoder = joblib.load(encoder_path)

    # Prefer a saved explainer when available. Otherwise create it from
    # the already-trained classifier; no model retraining is performed.
    explainer_path = model_dir / "shap_explainer.pkl"
    if explainer_path.exists():
        try:
            explainer = joblib.load(explainer_path)
        except Exception:
            explainer = None
    else:
        explainer = None

    if explainer is None:
        try:
            import shap
            explainer = shap.TreeExplainer(classifier)
        except Exception:
            explainer = None

    return classifier, regressor, encoder, explainer


@st.cache_data
def get_model_metadata():
    return {"features": FEATURES}


try:
    df = load_data(str(DATA_PATH))
    rf_classifier, rf_regressor, le, explainer = load_models(str(MODEL_DIR))
except Exception as exc:
    st.error("VOLTEX AI could not load its dataset or trained models.")
    st.code(str(exc))
    st.info(
        "Check that data/voltex_dataset.csv and the three trained model "
        "files exist inside the VOLTEX_AI project folder."
    )
    st.stop()

missing_features = [c for c in FEATURES if c not in df.columns]
if missing_features:
    st.error("The dataset is missing required model features: " + ", ".join(missing_features))
    st.stop()

if "transfer_direction" not in df.columns:
    st.error("The dataset must contain a 'transfer_direction' column.")
    st.stop()

# ------------------------------ Helpers -------------------------------
def decode_class(class_value):
    """Decode integer-encoded classes; tolerate already-decoded labels."""
    try:
        return str(le.inverse_transform([int(class_value)])[0])
    except Exception:
        return str(class_value)


def class_label_for_encoder_index(index):
    try:
        return str(le.inverse_transform([int(index)])[0])
    except Exception:
        return str(index)


def make_local_shap_values(model_explainer, input_frame, class_index):
    """Return a 1-D SHAP vector for the requested classifier class."""
    if model_explainer is None:
        raise RuntimeError("SHAP explainer is unavailable.")

    values = model_explainer.shap_values(input_frame)
    if hasattr(values, "values"):
        values = values.values

    if isinstance(values, list):
        if class_index >= len(values):
            raise IndexError("SHAP class index is out of range.")
        array = np.asarray(values[class_index])
        return array[0] if array.ndim > 1 else array

    array = np.asarray(values)
    if array.ndim == 3:
        # Common SHAP format: samples x features x classes.
        if array.shape[2] > class_index:
            return array[0, :, class_index]
        # Alternate format: classes x samples x features.
        if array.shape[0] > class_index:
            return array[class_index, 0, :]
    if array.ndim == 2:
        return array[0]
    raise ValueError(f"Unsupported SHAP output shape: {array.shape}")



def local_fallback_answer(question: str) -> str:
    """VOLTEX AI local assistant using actual project results."""

    q = question.lower().strip()

    # ---------------------------------------------------------
    # 1. LATEST OPTIMIZER SCHEDULE
    # ---------------------------------------------------------
    if any(x in q for x in [
        "schedule", "optimizer", "hourly plan", "energy plan"
    ]):
        records = st.session_state.get("latest_schedule")
        summary = st.session_state.get("latest_schedule_summary")

        if not records or not summary:
            return (
                "No Optimizer schedule is available yet.\n\n"
                "Please open the Optimizer page and generate a schedule."
            )

        schedule_df = pd.DataFrame(records)

        charge_hours = schedule_df.loc[
            schedule_df["Action"] == "G2V (Charge)", "Hour"
        ].tolist()

        export_hours = schedule_df.loc[
            schedule_df["Action"] == "V2G (Discharge)", "Hour"
        ].tolist()

        idle_hours = schedule_df.loc[
            schedule_df["Action"] == "Idle", "Hour"
        ].tolist()

        return (
            "**Latest simulated 24-hour energy schedule**\n\n"
            f"- Total G2V charging: {summary['charge_energy']:.2f} kWh\n"
            f"- Total V2G export: {summary['export_energy']:.2f} kWh\n"
            f"- Ending battery SOC: {summary['ending_soc']:.1f}%\n"
            f"- Battery capacity: {summary['battery_capacity']:.1f} kWh\n\n"
            f"**Charging hours:** {charge_hours}\n\n"
            f"**Export hours:** {export_hours}\n\n"
            f"**Idle hours:** {idle_hours}\n\n"
            "This is an illustrative simulation, not a live grid schedule."
        )

    # ---------------------------------------------------------
    # 2. LATEST AI PREDICTION
    # ---------------------------------------------------------
    if any(x in q for x in [
        "prediction", "predicted", "predict", "last result",
        "latest result", "classification", "confidence"
    ]):
        direction = st.session_state.get("last_prediction_direction")
        energy = st.session_state.get("last_prediction_energy")
        input_data = st.session_state.get("last_prediction_input")

        if direction is None or energy is None or input_data is None:
            return (
                "No AI prediction is available yet.\n\n"
                "Open AI Prediction, enter the input values and click "
                "Predict Energy Transfer first."
            )

        result = (
            "**Latest VOLTEX AI prediction**\n\n"
            f"- Predicted direction: **{direction}**\n"
            f"- Estimated energy: **{abs(float(energy)):.2f} kWh**\n"
        )

        # Calculate current classifier probability
        if hasattr(rf_classifier, "predict_proba"):
            try:
                probabilities = rf_classifier.predict_proba(input_data)[0]
                predicted_class = rf_classifier.predict(input_data)[0]
                predicted_index = list(rf_classifier.classes_).index(
                    predicted_class
                )
                confidence = float(probabilities[predicted_index]) * 100
                result += f"- Classifier probability estimate: **{confidence:.2f}%**\n"
            except Exception:
                pass

        result += "\n**Interpretation:**\n"

        if direction == "V2G":
            result += (
                "The model predicts simulated energy export from the EV "
                "battery to the grid."
            )
        elif direction == "G2V":
            result += (
                "The model predicts simulated energy flow from the grid "
                "into the EV battery."
            )
        else:
            result += (
                "The model predicts Idle, meaning no energy transfer "
                "is proposed for these inputs."
            )

        result += (
            "\n\nThis is an ML prediction based on the project's "
            "training data, not a real-world grid instruction."
        )

        return result

    # ---------------------------------------------------------
    # 3. LOCAL SHAP EXPLANATION
    # ---------------------------------------------------------
    if any(x in q for x in [
        "local shap", "prediction explanation",
        "why prediction", "why did", "explain prediction",
        "which features affected"
    ]):
        input_data = st.session_state.get("last_prediction_input")
        predicted_class = st.session_state.get("last_prediction_class")

        if input_data is None or predicted_class is None:
            return (
                "No prediction is available for explanation.\n\n"
                "Generate a prediction first in the AI Prediction page."
            )

        if explainer is None:
            return "The SHAP explainer is currently unavailable."

        try:
            class_index = list(rf_classifier.classes_).index(predicted_class)

            shap_vector = make_local_shap_values(
                explainer, input_data, class_index
            )

            shap_df = pd.DataFrame({
                "Feature": FEATURES,
                "SHAP contribution": np.asarray(shap_vector).reshape(-1)
            })

            shap_df["Absolute impact"] = (
                shap_df["SHAP contribution"].abs()
            )

            shap_df = shap_df.sort_values(
                "Absolute impact", ascending=False
            ).head(6)

            lines = [
                "**Latest prediction — SHAP explanation**",
                "",
                "Features with the largest absolute contributions:"
            ]

            for _, row in shap_df.iterrows():
                lines.append(
                    f"- {row['Feature']}: "
                    f"{row['SHAP contribution']:.5f}"
                )

            lines.extend([
                "",
                "Positive and negative SHAP values indicate different "
                "directions of contribution to the explained model output.",
                "SHAP explains model behaviour; it does not prove physical causation."
            ])

            return "\n".join(lines)

        except Exception as exc:
            return f"Could not calculate the local SHAP explanation: {exc}"

    # ---------------------------------------------------------
    # 4. GLOBAL SHAP FEATURE IMPORTANCE
    # ---------------------------------------------------------
    if any(x in q for x in [
        "global shap", "feature importance",
        "most important feature", "important features",
        "top features", "global explanation"
    ]):
        if explainer is None:
            return "The SHAP explainer is currently unavailable."

        try:
            sample_size = min(200, len(df))

            X_sample = df[FEATURES].sample(
                n=sample_size, random_state=42
            ) if sample_size else df[FEATURES]

            shap_values = explainer.shap_values(X_sample)

            if hasattr(shap_values, "values"):
                shap_values = shap_values.values

            if isinstance(shap_values, list):
                arrays = [np.asarray(v) for v in shap_values]
                mean_abs = np.mean(
                    np.stack([np.abs(a) for a in arrays], axis=0),
                    axis=(0, 1)
                )
            else:
                array = np.asarray(shap_values)

                if array.ndim == 3:
                    mean_abs = np.abs(array).mean(axis=(0, 2))
                elif array.ndim == 2:
                    mean_abs = np.abs(array).mean(axis=0)
                else:
                    raise ValueError(
                        f"Unsupported SHAP shape: {array.shape}"
                    )

            importance_df = pd.DataFrame({
                "Feature": FEATURES,
                "Mean absolute SHAP": mean_abs
            }).sort_values(
                "Mean absolute SHAP", ascending=False
            ).head(8)

            lines = [
                "**Global SHAP feature importance**",
                "",
                "Top features based on mean absolute SHAP values:"
            ]

            for index, row in enumerate(
                importance_df.itertuples(), start=1
            ):
                lines.append(
                    f"{index}. {row.Feature}: "
                    f"{row._2:.5f}"
                )

            lines.extend([
                "",
                "Higher values indicate greater average influence "
                "on the model output magnitude.",
                "These values do not establish physical causation."
            ])

            return "\n".join(lines)

        except Exception as exc:
            return f"Could not calculate global SHAP importance: {exc}"

    # ---------------------------------------------------------
    # 5. BATTERY INFORMATION FROM LATEST PREDICTION
    # ---------------------------------------------------------
    if any(x in q for x in [
        "battery", "soc", "state of charge", "battery level",
        "battery capacity", "reserve"
    ]):
        input_data = st.session_state.get("last_prediction_input")

        if input_data is not None:
            battery_level = float(
                input_data["ev_battery_level_pct"].iloc[0]
            )
            capacity = float(
                input_data["ev_battery_capacity_kwh"].iloc[0]
            )

            stored_energy = capacity * battery_level / 100

            return (
                "**Latest prediction battery information**\n\n"
                f"- Battery SOC: {battery_level:.1f}%\n"
                f"- Battery capacity: {capacity:.1f} kWh\n"
                f"- Estimated stored energy: {stored_energy:.2f} kWh\n\n"
                "SOC represents the percentage of usable battery capacity "
                "currently stored. A V2G system should preserve a suitable "
                "reserve for the vehicle owner's travel needs."
            )

        return (
            "Battery SOC represents the remaining stored energy as a "
            "percentage of usable battery capacity. Generate a prediction "
            "to let me report its actual battery inputs."
        )

    # ---------------------------------------------------------
    # 6. GRID DEMAND AND ELECTRICITY PRICE
    # ---------------------------------------------------------
    if any(x in q for x in [
        "electricity price", "power price", "grid demand",
        "peak demand", "solar generation", "renewable"
    ]):
        input_data = st.session_state.get("last_prediction_input")

        if input_data is not None:
            demand = float(
                input_data["grid_demand_kw"].iloc[0]
            )
            price = float(
                input_data["electricity_price_per_kwh"].iloc[0]
            )
            solar = float(
                input_data["solar_generation_kw"].iloc[0]
            )

            return (
                "**Latest prediction — grid information**\n\n"
                f"- Grid demand: {demand:.2f} kW\n"
                f"- Electricity price: ${price:.3f}/kWh\n"
                f"- Solar generation: {solar:.2f} kW\n\n"
                "These are the input values used in the latest prediction. "
                "The model uses them as decision features; they are not "
                "live grid measurements."
            )

        return (
            "Grid demand represents requested electrical power. "
            "Electricity price and solar generation can influence "
            "EV charging and simulated V2G scheduling. Generate a "
            "prediction to see the actual input values."
        )

    # ---------------------------------------------------------
    # 7. V2G AND G2V
    # ---------------------------------------------------------
    if any(x in q for x in [
        "v2g", "vehicle to grid", "vehicle-to-grid"
    ]):
        return (
            "**V2G (Vehicle-to-Grid)** is a bidirectional energy concept "
            "where a compatible EV can export stored energy to the grid.\n\n"
            "VOLTEX AI simulates V2G decisions using ML and scheduling "
            "logic. Its measured charging telemetry does not itself "
            "demonstrate real bidirectional operation."
        )

    if any(x in q for x in [
        "g2v", "grid to vehicle", "charging", "charge"
    ]):
        return (
            "**G2V (Grid-to-Vehicle)** means energy flows from the "
            "electricity grid into an EV battery.\n\n"
            "Charging decisions can consider electricity prices, "
            "battery SOC, solar generation and departure requirements."
        )

    # ---------------------------------------------------------
    # 8. RANDOM FOREST AND MACHINE LEARNING
    # ---------------------------------------------------------
    if any(x in q for x in [
        "random forest", "classifier", "regressor",
        "machine learning", "how model", "ml model"
    ]):
        return (
            "**VOLTEX AI Machine Learning**\n\n"
            "- Random Forest classifier: predicts G2V, Idle or V2G.\n"
            "- Random Forest regressor: estimates energy transfer.\n"
            "- SHAP: explains model contributions.\n\n"
            "The reported model performance comes from the project's "
            "synthetic training data and is not real-world validation."
        )

    # ---------------------------------------------------------
    # 9. PROJECT INFORMATION
    # ---------------------------------------------------------
    if any(x in q for x in [
        "what is voltex", "about", "project"
    ]):
        return (
            "**VOLTEX AI — Vehicle Optimization and Load Transfer "
            "using Explainable AI**\n\n"
            "It is a software-only Smart Grid and Vehicle-to-Grid "
            "demonstrator combining EV charging telemetry, simulated "
            "V2G scenarios, Random Forest prediction, an illustrative "
            "energy optimizer and SHAP explainability."
        )

    # ---------------------------------------------------------
    # 10. GREETING
    # ---------------------------------------------------------
    if any(x in q for x in ["hello", "hi", "hey"]):
        return (
            "Hello! I am the VOLTEX AI Energy Assistant.\n\n"
            "I can explain your latest prediction, Optimizer schedule, "
            "battery information, grid inputs and SHAP results."
        )

    # ---------------------------------------------------------
    # 11. DEFAULT RESPONSE
    # ---------------------------------------------------------
    return (
        "I am the VOLTEX AI local Energy Assistant. I work without "
        "OpenAI API credits.\n\n"
        "Try asking:\n"
        "- Explain the current energy schedule\n"
        "- Explain my latest prediction\n"
        "- Explain the local SHAP results\n"
        "- Show global feature importance\n"
        "- What is my current battery SOC?\n"
        "- Explain grid demand and electricity price\n"
        "- What is V2G and G2V?"
    )


def ask_openai_or_fallback(messages):
    """Try OpenAI when configured; gracefully fall back to local FAQ."""
    try:
        api_key = st.secrets.get("OPENAI_API_KEY", "")
        model_name = st.secrets.get("OPENAI_MODEL", "")
        if not api_key or not model_name:
            return local_fallback_answer(messages[-1]["content"]), "Local assistant"

        from openai import OpenAI

        client = OpenAI(api_key=api_key, timeout=25.0, max_retries=0)
        instructions = """
You are the VOLTEX AI project assistant. Explain EV charging, V2G, G2V,
smart grids, Random Forest and SHAP in beginner-friendly language.
This is a software-only simulation. The measured charging dataset does not
establish bidirectional V2G. Clearly distinguish measured telemetry from
simulated V2G scenarios. Never claim live hardware access or experimental
validation of simulated results. Do not invent project metrics.
"""
        response = client.responses.create(
            model=model_name,
            instructions=instructions,
            input=messages[-12:],
            max_output_tokens=600,
        )
        answer = response.output_text.strip()
        if answer:
            return answer, "OpenAI"
        return local_fallback_answer(messages[-1]["content"]), "Local assistant"
    except Exception as exc:
        # Do not expose credentials or raw request details in the UI.
        st.session_state["chat_api_issue"] = type(exc).__name__
        return local_fallback_answer(messages[-1]["content"]), "Local fallback"


# ------------------------------ Sidebar -------------------------------
st.sidebar.title("⚡ VOLTEX AI")
st.sidebar.caption("Smart Grid + V2G Energy Transfer")
st.sidebar.markdown("---")
page = st.sidebar.radio(
    "Navigate",
    [
        "🏠 Dashboard",
        "📊 EDA",
        "🤖 AI Prediction",
        "🧠 Explainable AI",
        "⚙️ Optimizer",
        "💬 AI Chat",
    ],
)
st.sidebar.markdown("---")
st.sidebar.caption("Software-only simulation • Not connected to live grid hardware")


# ============================== DASHBOARD =============================
if page == "🏠 Dashboard":
    st.title("⚡ VOLTEX AI — Smart Grid Energy Transfer")
    st.subheader("Vehicle-to-Grid (V2G) Optimization using Explainable AI")
    st.info(
        "Demonstration notice: V2G actions are simulated. The measured EV "
        "charging telemetry is not evidence of real bidirectional V2G."
    )

    total_records = len(df)
    direction_counts = df["transfer_direction"].astype(str).value_counts()
    v2g_count = int(direction_counts.get("V2G", 0))
    g2v_count = int(direction_counts.get("G2V", 0))
    idle_count = int(direction_counts.get("Idle", 0))

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Dataset Records", f"{total_records:,}")
    c2.metric("V2G-labelled Rows", f"{v2g_count:,}")
    c3.metric("G2V-labelled Rows", f"{g2v_count:,}")
    c4.metric("Idle-labelled Rows", f"{idle_count:,}")

    st.markdown("---")
    left, right = st.columns([1.25, 1])
    with left:
        st.subheader("📋 Dataset Preview")
        st.dataframe(df.head(12), use_container_width=True)
    with right:
        st.subheader("🔋 Transfer Direction Breakdown")
        counts = direction_counts.reindex(["G2V", "Idle", "V2G"]).dropna()
        fig, ax = plt.subplots(figsize=(7, 4))
        color_map = {"G2V": "#3498db", "Idle": "#95a5a6", "V2G": "#e67e22"}
        counts.plot(
            kind="bar",
            ax=ax,
            color=[color_map.get(str(x), "#64748b") for x in counts.index],
            edgecolor="black",
        )
        ax.set_xlabel("Transfer direction")
        ax.set_ylabel("Rows")
        ax.tick_params(axis="x", rotation=0)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    st.subheader("Project data provenance")
    st.markdown(
        "- **Synthetic records:** generated for labelled V2G/G2V/Idle model training.\n"
        "- **Measured charging telemetry:** supports charging behaviour analysis.\n"
        "- **V2G simulation:** represents a software scenario, not a measured "
        "bidirectional field test."
    )


# ============================== EDA ====================================
elif page == "📊 EDA":
    st.title("📊 Exploratory Data Analysis")
    numeric_df = df.select_dtypes(include=[np.number])

    st.subheader("Dataset overview")
    m1, m2, m3 = st.columns(3)
    m1.metric("Rows", f"{df.shape[0]:,}")
    m2.metric("Columns", f"{df.shape[1]:,}")
    m3.metric("Missing cells", f"{int(df.isna().sum().sum()):,}")

    with st.expander("Missing values by column"):
        missing = df.isna().sum().sort_values(ascending=False)
        st.dataframe(
            missing[missing > 0].rename("Missing values").to_frame(),
            use_container_width=True,
        )

    if numeric_df.shape[1] >= 2:
        st.subheader("🔥 Numeric Feature Correlation")
        fig, ax = plt.subplots(figsize=(12, 8))
        sns.heatmap(
            numeric_df.corr(),
            annot=True,
            fmt=".2f",
            cmap="coolwarm",
            center=0,
            ax=ax,
        )
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    st.subheader("📈 Feature Distributions")
    available = [
        c for c in [
            "grid_demand_kw",
            "ev_battery_level_pct",
            "electricity_price_per_kwh",
            "solar_generation_kw",
            "energy_transfer_kwh",
        ]
        if c in df.columns
    ]
    selected = st.multiselect(
        "Choose numeric features",
        options=available,
        default=available[:2],
    )
    if selected:
        for feature in selected:
            fig, ax = plt.subplots(figsize=(9, 3))
            ax.hist(df[feature].dropna(), bins=30, edgecolor="black", alpha=0.8)
            ax.set_title(f"Distribution: {feature}")
            ax.set_xlabel(feature)
            ax.set_ylabel("Frequency")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

    if "transfer_direction" in df.columns:
        st.subheader("Transfer labels")
        st.bar_chart(df["transfer_direction"].astype(str).value_counts())


# ============================== PREDICTION =============================
elif page == "🤖 AI Prediction":
    st.title("🤖 AI Energy Transfer Prediction")
    st.caption("Random Forest classifier + regressor with per-prediction explanation")
    st.warning(
        "This is a model-based simulation output. It is not a real-time "
        "dispatch instruction or a safety-certified energy controller."
    )

    col1, col2 = st.columns(2)
    with col1:
        hour = st.slider("🕐 Hour of Day", 0, 23, 12)
        day = st.slider("📅 Day of Week", 0, 6, 0)
        grid_demand = st.slider("⚡ Grid Demand (kW)", 100, 5000, 2500)
        battery_level = st.slider("🔋 Battery Level (%)", 10, 100, 60)
        battery_capacity = st.slider("🔋 Battery Capacity (kWh)", 40, 100, 70)
        electricity_price = st.slider(
            "💰 Electricity Price ($/kWh)", 0.05, 0.50, 0.15, step=0.01
        )
    with col2:
        solar_gen = st.slider("☀️ Solar Generation (kW)", 0, 800, 200)
        temperature = st.slider("🌡️ Temperature (°C)", -10, 45, 25)
        ev_connected = st.selectbox(
            "🔌 EV Connected?", [1, 0],
            format_func=lambda x: "Yes" if x == 1 else "No",
        )
        departure_hrs = st.slider("🚗 Hours Until Departure", 0, 12, 6)
        grid_stability = st.slider("📊 Grid Stability Score", 0.0, 1.0, 0.7)
        v2g_enabled = st.selectbox(
            "⚡ V2G Enabled?", [1, 0],
            format_func=lambda x: "Yes" if x == 1 else "No",
        )

    if st.button("🚀 Predict Energy Transfer", type="primary"):
        input_data = pd.DataFrame(
            [[
                hour, day, grid_demand, battery_level, battery_capacity,
                electricity_price, solar_gen, temperature, ev_connected,
                departure_hrs, grid_stability, v2g_enabled,
            ]],
            columns=FEATURES,
        )

        try:
            predicted_class = rf_classifier.predict(input_data)[0]
            direction = decode_class(predicted_class)
            energy_prediction = float(rf_regressor.predict(input_data)[0])

            st.session_state["last_prediction_input"] = input_data
            st.session_state["last_prediction_class"] = predicted_class
            st.session_state["last_prediction_direction"] = direction
            st.session_state["last_prediction_energy"] = energy_prediction

            st.markdown("---")
            st.subheader("🎯 Prediction Result")
            r1, r2, r3 = st.columns(3)
            r1.metric("Predicted direction", direction)
            r2.metric("Energy estimate", f"{abs(energy_prediction):.2f} kWh")
            r3.metric("EV connected", "Yes" if ev_connected else "No")

            if direction == "V2G":
                st.warning("⚡ V2G: simulated energy flow from EV to grid.")
            elif direction == "G2V":
                st.success("🔋 G2V: simulated energy flow from grid to EV.")
            else:
                st.info("💤 Idle: the classifier predicts no energy transfer.")

            if hasattr(rf_classifier, "predict_proba"):
                probabilities = rf_classifier.predict_proba(input_data)[0]
                class_labels = [decode_class(c) for c in rf_classifier.classes_]
                predicted_index = list(rf_classifier.classes_).index(predicted_class)
                confidence = float(probabilities[predicted_index]) * 100

                st.subheader("📊 Classifier probability estimates")
                st.metric("Predicted-class probability", f"{confidence:.2f}%")
                probability_df = pd.DataFrame({
                    "Direction": class_labels,
                    "Probability (%)": probabilities * 100,
                }).sort_values("Probability (%)", ascending=False)
                st.bar_chart(probability_df.set_index("Direction"))
                st.caption(
                    "These are Random Forest probability estimates, not a "
                    "guarantee of correctness and not necessarily calibrated."
                )
            else:
                predicted_index = None
                st.info("This classifier does not expose predict_proba().")

            st.subheader("🧠 Local explanation")
            if explainer is not None and predicted_index is not None:
                try:
                    shap_vector = make_local_shap_values(
                        explainer, input_data, predicted_index
                    )
                    shap_df = pd.DataFrame({
                        "Feature": FEATURES,
                        "SHAP contribution": np.asarray(shap_vector).reshape(-1),
                    })
                    shap_df["Absolute impact"] = shap_df["SHAP contribution"].abs()
                    shap_df = shap_df.sort_values(
                        "Absolute impact", ascending=False
                    ).head(6)
                    st.write("Features with the largest absolute SHAP contributions:")
                    st.bar_chart(
                        shap_df.set_index("Feature")["SHAP contribution"]
                    )
                    st.dataframe(
                        shap_df[["Feature", "SHAP contribution"]],
                        hide_index=True,
                        use_container_width=True,
                    )
                    st.caption(
                        "SHAP contributions explain the model output. They do "
                        "not establish physical causation."
                    )
                except Exception as exc:
                    st.warning(f"Could not calculate this SHAP explanation: {exc}")
            else:
                st.info("SHAP explainer is unavailable. The prediction still works.")

            with st.expander("View input values and raw output"):
                st.dataframe(
                    input_data.T.rename(columns={0: "Input value"}),
                    use_container_width=True,
                )
                st.write(f"Raw signed regressor output: {energy_prediction:.5f} kWh")
        except Exception as exc:
            st.error("Prediction failed.")
            st.code(str(exc))


# ============================== EXPLAINABLE AI =========================
elif page == "🧠 Explainable AI":
    st.title("🧠 Explainable AI")
    st.subheader("Global SHAP Feature Importance")
    st.caption(
        "Global importance summarizes the magnitude of model contributions "
        "across a sample. It is not the same as correlation or causation."
    )

    sample_size = min(200, len(df))
    X_sample = df[FEATURES].sample(
        n=sample_size, random_state=42
    ) if sample_size else df[FEATURES]

    if explainer is None:
        st.error(
            "SHAP explainer is unavailable. Install/verify SHAP or check "
            "the trained classifier compatibility."
        )
    else:
        try:
            shap_values = explainer.shap_values(X_sample)
            if hasattr(shap_values, "values"):
                shap_values = shap_values.values

            if isinstance(shap_values, list):
                arrays = [np.asarray(v) for v in shap_values]
                mean_abs = np.mean(
                    np.stack([np.abs(a) for a in arrays], axis=0),
                    axis=(0, 1),
                )
            else:
                array = np.asarray(shap_values)
                if array.ndim == 3:
                    # samples x features x classes
                    mean_abs = np.abs(array).mean(axis=(0, 2))
                elif array.ndim == 2:
                    mean_abs = np.abs(array).mean(axis=0)
                else:
                    raise ValueError(f"Unsupported SHAP shape: {array.shape}")

            importance_df = pd.DataFrame({
                "Feature": FEATURES,
                "Mean absolute SHAP": mean_abs,
            }).sort_values("Mean absolute SHAP", ascending=False)

            fig, ax = plt.subplots(figsize=(10, 6))
            plot_df = importance_df.sort_values("Mean absolute SHAP")
            ax.barh(plot_df["Feature"], plot_df["Mean absolute SHAP"])
            ax.set_xlabel("Mean absolute SHAP value")
            ax.set_title("Global feature importance")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
            st.dataframe(importance_df, hide_index=True, use_container_width=True)
        except Exception as exc:
            st.error("Could not calculate global SHAP importance.")
            st.code(str(exc))

    st.markdown("---")
    st.subheader("💡 Interpreting the project features")
    st.markdown(
        "- **EV battery level:** input describing current battery charge.\n"
        "- **Grid demand:** input representing the simulated grid load.\n"
        "- **EV connected:** indicates whether the vehicle is available.\n"
        "- **V2G enabled:** indicates whether export capability is enabled in the scenario.\n"
        "- **Departure time:** represents how soon the vehicle is expected to be needed."
    )
    st.info(
        "These are feature definitions and project assumptions, not claims "
        "that every feature always increases or decreases V2G probability."
    )


# ============================== OPTIMIZER ==============================
elif page == "⚙️ Optimizer":
    st.title("⚙️ 24-Hour Energy Scheduling Simulator")
    st.warning(
        "Illustrative rule-based schedule only. Prices and decisions are "
        "sample inputs, not live electricity-market data or an optimized "
        "real-world dispatch plan."
    )

    default_prices = [
        0.08, 0.07, 0.06, 0.06, 0.07, 0.08, 0.12, 0.18,
        0.22, 0.20, 0.19, 0.18, 0.17, 0.16, 0.17, 0.19,
        0.22, 0.25, 0.28, 0.26, 0.22, 0.18, 0.14, 0.10,
    ]

    c1, c2, c3 = st.columns(3)
    battery_kwh = c1.number_input(
        "EV battery capacity (kWh)", min_value=10.0, max_value=200.0,
        value=70.0, step=5.0
    )
    starting_soc = c2.slider("Starting battery level (%)", 10, 100, 60)
    reserve_soc = c3.slider("Minimum reserve (%)", 10, 90, 30)

    cheap_threshold = st.slider(
        "Charge below price ($/kWh)", 0.01, 0.30, 0.09, step=0.01
    )
    export_threshold = st.slider(
        "Export above price ($/kWh)", 0.10, 0.50, 0.22, step=0.01
    )
    max_power = st.slider("Maximum simulated power (kW)", 1.0, 22.0, 7.0, step=0.5)
    prices = st.checkbox("Use illustrative default 24-hour prices", value=True)

    if prices:
        hourly_prices = default_prices
    else:
        hourly_prices = st.session_state.get("custom_prices", default_prices)

    price_df = pd.DataFrame({
        "Hour": list(range(24)),
        "Price ($/kWh)": hourly_prices,
    })
    with st.expander("Edit illustrative hourly prices"):
        edited = st.data_editor(
            price_df,
            hide_index=True,
            use_container_width=True,
            disabled=["Hour"],
            key="optimizer_prices",
        )
        hourly_prices = edited["Price ($/kWh)"].astype(float).tolist()

    if export_threshold <= cheap_threshold:
        st.error("Export threshold must be higher than the charging threshold.")
    else:
        soc = float(starting_soc)
        reserve_energy = battery_kwh * reserve_soc / 100
        actions, soc_values, energy_values = [], [], []
        charge_energy = 0.0
        export_energy = 0.0

        for price in hourly_prices:
            action = "Idle"
            energy = 0.0
            if price < cheap_threshold:
                available_room = max(0.0, battery_kwh - soc * battery_kwh / 100)
                energy = min(max_power, available_room)
                if energy > 0:
                    action = "G2V (Charge)"
                    charge_energy += energy
                    soc += energy / battery_kwh * 100
            elif price > export_threshold:
                available_energy = max(
                    0.0, soc * battery_kwh / 100 - reserve_energy
                )
                energy = min(max_power, available_energy)
                if energy > 0:
                    action = "V2G (Discharge)"
                    export_energy += energy
                    soc -= energy / battery_kwh * 100

            actions.append(action)
            energy_values.append(energy)
            soc_values.append(soc)

        sim_df = pd.DataFrame({
            "Hour": range(24),
            "Price ($/kWh)": hourly_prices,
            "Action": actions,
            "Energy (kWh)": energy_values,
            "Projected SOC (%)": soc_values,
        })

        # Save latest Optimizer schedule for AI Chat
        st.session_state["latest_schedule"] = sim_df.to_dict(orient="records")

        st.session_state["latest_schedule_summary"] = {
            "charge_energy": charge_energy,
            "export_energy": export_energy,
            "ending_soc": soc,
            "battery_capacity": battery_kwh,
        }

        fig, ax = plt.subplots(figsize=(13, 4))
        color_map = {
            "G2V (Charge)": "#3498db",
            "V2G (Discharge)": "#e67e22",
            "Idle": "#64748b",
        }
        ax.bar(
            sim_df["Hour"],
            sim_df["Price ($/kWh)"],
            color=[color_map[a] for a in actions],
            edgecolor="black",
        )
        ax.set_xlabel("Hour of day")
        ax.set_ylabel("Illustrative price ($/kWh)")
        ax.set_title("Illustrative price and scheduled action")
        ax.set_xticks(range(24))
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        m1, m2, m3 = st.columns(3)
        m1.metric("Scheduled G2V energy", f"{charge_energy:.2f} kWh")
        m2.metric("Scheduled V2G energy", f"{export_energy:.2f} kWh")
        m3.metric("Ending battery level", f"{soc:.1f}%")
        st.subheader("Hourly schedule")
        st.dataframe(sim_df, hide_index=True, use_container_width=True)
        st.caption(
            "This simple hourly simulation does not include round-trip "
            "efficiency, degradation, export compensation, grid constraints, "
            "charger limits beyond the selected power, or user mobility uncertainty. "
            "No financial savings claim is calculated."
        )


# ============================== AI CHAT ===============================
elif page == "💬 AI Chat":
    st.title("💬 VOLTEX AI Assistant")
    st.caption("OpenAI when available; local FAQ fallback when unavailable.")
    st.info(
        "The local fallback works without API credits. OpenAI requests may "
        "incur separate API charges when the account has available credits."
    )

    if "voltex_messages" not in st.session_state:
        st.session_state.voltex_messages = []

    for message in st.session_state.voltex_messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    prompt = st.chat_input("Ask about V2G, G2V, EV charging, ML or SHAP...")
    if prompt:
        st.session_state.voltex_messages.append(
            {"role": "user", "content": prompt}
        )
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Preparing an answer..."):
                answer, mode = ask_openai_or_fallback(
                    st.session_state.voltex_messages
                )
            st.markdown(answer)
            st.caption(f"Response mode: {mode}")

        st.session_state.voltex_messages.append(
            {"role": "assistant", "content": answer}
        )

    if st.button("🗑️ Clear chat"):
        st.session_state.voltex_messages = []
        st.rerun()

    if st.session_state.get("chat_api_issue"):
        st.caption(
            "OpenAI is currently unavailable "
            f"({st.session_state['chat_api_issue']}); local fallback is active."
        )
