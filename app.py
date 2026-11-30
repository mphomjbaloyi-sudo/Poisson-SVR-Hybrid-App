
import streamlit as st
import pandas as pd
import numpy as np
import statsmodels.api as sm
import matplotlib.pyplot as plt
import io

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    median_absolute_error
)
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR


# ==========================================
# 1. Application Title
# ==========================================

st.set_page_config(
    page_title="Poisson + SVR Hybrid Model",
    page_icon="📊",
    layout="wide"
)

st.title("Poisson Regression + SVR Hybrid Model")

st.write(
    "Upload your own dataset, select your dependent "
    "and independent variables, and estimate the "
    "Poisson Regression and Poisson + SVR Hybrid models."
)

st.info(
    "Your dataset and variables are not fixed. "
    "You can select your own variables below."
)


# ==========================================
# 2. Upload Dataset
# ==========================================

st.header("1. Upload Your Dataset")

uploaded_file = st.file_uploader(
    "Upload an Excel or CSV file",
    type=["xlsx", "xls", "csv"]
)

if uploaded_file is not None:

    try:

        if uploaded_file.name.endswith(".csv"):
            data = pd.read_csv(uploaded_file)

        else:
            data = pd.read_excel(uploaded_file)

        st.success("Dataset uploaded successfully!")

        st.subheader("Dataset Preview")

        st.dataframe(data.head(10), use_container_width=True)

        st.write("Number of observations:", data.shape[0])
        st.write("Number of variables:", data.shape[1])


        # ==========================================
        # 3. Select Variables
        # ==========================================

        st.header("2. Select Your Variables")

        available_columns = data.columns.tolist()

        target_col = st.selectbox(
            "Select your dependent variable (Y)",
            available_columns
        )

        available_features = [
            col for col in available_columns
            if col != target_col
        ]

        selected_features = st.multiselect(
            "Select your independent variables (X)",
            available_features,
            default=available_features
        )


        # ==========================================
        # 4. Train-Test Split Selection
        # ==========================================

        st.header("3. Model Settings")

        test_size = st.slider(
            "Select testing data percentage",
            min_value=10,
            max_value=50,
            value=30,
            step=5
        )

        random_state = st.number_input(
            "Random state",
            min_value=0,
            value=42,
            step=1
        )


        # ==========================================
        # 5. Run Model
        # ==========================================

        if st.button("Run Models", type="primary"):

            if len(selected_features) == 0:

                st.error(
                    "Please select at least one independent variable."
                )

            else:

                try:

                    # Select the user's variables

                    model_data = data[
                        [target_col] + selected_features
                    ].copy()

                    # Convert dependent variable to numeric

                    y = pd.to_numeric(
                        model_data[target_col],
                        errors="coerce"
                    )

                    # Remove missing and invalid target values

                    model_data = model_data.loc[y.notna()].copy()

                    y = y.loc[model_data.index].astype(float)

                    # Poisson regression requires non-negative counts

                    if (y < 0).any():

                        raise ValueError(
                            "The dependent variable must contain "
                            "non-negative values."
                        )

                    # Remove missing observations

                    model_data = model_data.dropna()

                    y = model_data[target_col]

                    y = pd.to_numeric(
                        y,
                        errors="coerce"
                    ).astype(float)

                    if not np.isfinite(y).all():

                        raise ValueError(
                            "The dependent variable contains "
                            "infinite or invalid values."
                        )

                    if y.nunique() < 2:

                        raise ValueError(
                            "The dependent variable must have "
                            "at least two different values."
                        )

                    # Separate independent variables

                    X_raw = model_data[selected_features].copy()

                    # Convert categorical variables into dummies

                    X = pd.get_dummies(
                        X_raw,
                        drop_first=True,
                        dtype=float
                    )

                    # Convert all independent variables to numeric

                    X = X.astype(float)

                    # Remove constant predictors

                    X = X.loc[
                        :,
                        X.nunique(dropna=False) > 1
                    ]

                    if X.shape[1] == 0:

                        raise ValueError(
                            "No usable independent variables remain."
                        )

                    if not np.isfinite(X.to_numpy()).all():

                        raise ValueError(
                            "Independent variables contain "
                            "infinite or invalid values."
                        )

                    if len(X) < 10:

                        raise ValueError(
                            "Please upload at least 10 complete "
                            "observations."
                        )

                    # Add intercept

                    X = sm.add_constant(
                        X,
                        has_constant="add"
                    )

                    # ==========================================
                    # 6. Train-Test Split
                    # ==========================================

                    X_train, X_test, y_train, y_test = train_test_split(
                        X,
                        y,
                        test_size=test_size / 100,
                        random_state=int(random_state)
                    )

                    # ==========================================
                    # 7. Primary Model: Poisson Regression
                    # ==========================================

                    with st.spinner(
                        "Training Poisson Regression..."
                    ):

                        poisson_model = sm.GLM(
                            y_train,
                            X_train,
                            family=sm.families.Poisson()
                        )

                        poisson_results = poisson_model.fit()

                    poisson_pred_train = (
                        poisson_results.predict(X_train)
                    )

                    poisson_pred_test = (
                        poisson_results.predict(X_test)
                    )

                    # ==========================================
                    # 8. Secondary Model: SVR
                    # ==========================================

                    # Calculate Poisson residuals

                    PRM_resid = (
                        y_train - poisson_pred_train
                    )

                    # Scale independent variables

                    scaler = StandardScaler()

                    X_train_scaled = scaler.fit_transform(
                        X_train
                    )

                    X_test_scaled = scaler.transform(
                        X_test
                    )

                    with st.spinner(
                        "Training SVR Hybrid Model..."
                    ):

                        svr_model = SVR(
                            kernel="linear",
                            C=1.0,
                            epsilon=0.1
                        )

                        svr_model.fit(
                            X_train_scaled,
                            PRM_resid
                        )

                    # Predict residual adjustments

                    svr_pred_residuals = svr_model.predict(
                        X_test_scaled
                    )

                    # Combine Poisson and SVR predictions

                    hybrid_predictions = (
                        poisson_pred_test.to_numpy()
                        + svr_pred_residuals
                    )

                    # Ensure non-negative predictions

                    hybrid_predictions = np.maximum(
                        0,
                        hybrid_predictions
                    )

                    # ==========================================
                    # 9. Model Evaluation Metrics
                    # ==========================================

                    def compute_metrics(
                        y_true,
                        y_pred,
                        y_train_ref
                    ):

                        mse = mean_squared_error(
                            y_true,
                            y_pred
                        )

                        rmse = np.sqrt(mse)

                        mae = mean_absolute_error(
                            y_true,
                            y_pred
                        )

                        medae = median_absolute_error(
                            y_true,
                            y_pred
                        )

                        mean_bias = np.mean(
                            y_pred - np.asarray(y_true)
                        )

                        naive_mae = mean_absolute_error(
                            y_train_ref,
                            np.full(
                                len(y_train_ref),
                                y_train_ref.mean()
                            )
                        )

                        mase = (
                            mae / naive_mae
                            if naive_mae != 0
                            else np.nan
                        )

                        return {
                            "MSE": mse,
                            "RMSE": rmse,
                            "MAE": mae,
                            "MedAE": medae,
                            "Mean Bias": mean_bias,
                            "MASE": mase
                        }

                    poisson_metrics = compute_metrics(
                        y_test,
                        poisson_pred_test,
                        y_train
                    )

                    hybrid_metrics = compute_metrics(
                        y_test,
                        hybrid_predictions,
                        y_train
                    )

                    metrics_df = pd.DataFrame(
                        [
                            poisson_metrics,
                            hybrid_metrics
                        ],
                        index=[
                            "Poisson Regression",
                            "Poisson + SVR Hybrid"
                        ]
                    )

                    # ==========================================
                    # 10. Display Results
                    # ==========================================

                    st.header("4. Model Performance Results")

                    st.dataframe(
                        metrics_df.round(4),
                        use_container_width=True
                    )

                    st.subheader("Model Comparison")

                    best_model = (
                        metrics_df["RMSE"].idxmin()
                    )

                    st.success(
                        f"Best model based on RMSE: {best_model}"
                    )

                    # ==========================================
                    # 11. Visualisation
                    # ==========================================

                    st.header("5. Actual vs Predicted Values")

                    fig, axes = plt.subplots(
                        1, 2,
                        figsize=(14, 5)
                    )

                    axes[0].scatter(
                        y_test,
                        poisson_pred_test,
                        alpha=0.5
                    )

                    axes[0].set_xlabel("Actual Values")
                    axes[0].set_ylabel("Predicted Values")

                    axes[0].set_title(
                        "Poisson Regression"
                    )

                    axes[0].grid(True)

                    axes[1].scatter(
                        y_test,
                        hybrid_predictions,
                        alpha=0.5
                    )

                    axes[1].set_xlabel("Actual Values")
                    axes[1].set_ylabel("Predicted Values")

                    axes[1].set_title(
                        "Poisson + SVR Hybrid"
                    )

                    axes[1].grid(True)

                    plt.tight_layout()

                    st.pyplot(fig)

                    plt.close(fig)

                    # ==========================================
                    # 12. Predictions and Residuals
                    # ==========================================

                    st.header("6. Prediction Results")

                    predictions_df = pd.DataFrame({

                        "Actual Values": y_test.to_numpy(),

                        "Poisson Predictions":
                            poisson_pred_test.to_numpy(),

                        "Hybrid Predictions":
                            hybrid_predictions,

                        "Poisson Residuals":
                            y_test.to_numpy()
                            - poisson_pred_test.to_numpy(),

                        "Hybrid Residuals":
                            y_test.to_numpy()
                            - hybrid_predictions

                    }, index=y_test.index)

                    st.dataframe(
                        predictions_df.head(20),
                        use_container_width=True
                    )

                    # ==========================================
                    # 13. Export Results to Excel
                    # ==========================================

                    output = io.BytesIO()

                    with pd.ExcelWriter(
                        output,
                        engine="openpyxl"
                    ) as writer:

                        metrics_df.to_excel(
                            writer,
                            sheet_name="Model Metrics"
                        )

                        predictions_df.to_excel(
                            writer,
                            sheet_name="Predictions"
                        )

                        poisson_results.params.to_frame(
                            name="Poisson Coefficients"
                        ).to_excel(
                            writer,
                            sheet_name="Poisson Coefficients"
                        )

                    st.download_button(
                        label="Download Results to Excel",
                        data=output.getvalue(),
                        file_name="Hybrid_Model_Results.xlsx",
                        mime=(
                            "application/vnd.openxmlformats-officedocument."
                            "spreadsheetml.sheet"
                        )
                    )

                    st.success(
                        "Both models have been successfully estimated!"
                    )

                except Exception as e:

                    st.error(
                        f"An error occurred: {e}"
                    )

