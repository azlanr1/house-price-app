"""Train a regression model on the California Housing dataset and save it.

Run during the Docker build so the trained model is baked into the image.
"""
import os

import joblib
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

MODEL_DIR = os.getenv("MODEL_DIR", "model")
MODEL_PATH = os.path.join(MODEL_DIR, "model.joblib")
MODEL_VERSION = "v2"


def main() -> None:
    # 20,640 samples, 8 numeric features. Target = median house value in $100,000s.
    X, y = fetch_california_housing(return_X_y=True, as_frame=True)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # --- Final task: swap this for GradientBoostingRegressor and set MODEL_VERSION = "v2" ---
        model = GradientBoostingRegressor(n_estimators=300, learning_rate=0.1, max_depth=5, random_state=42)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    print(f"Model: {type(model).__name__} ({MODEL_VERSION})")
    print(f"R^2 : {r2_score(y_test, preds):.4f}")
    print(f"MAE : ${mean_absolute_error(y_test, preds) * 100_000:,.0f}")

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(
        {"model": model, "features": list(X.columns), "version": MODEL_VERSION},
        MODEL_PATH,
    )
    print(f"Saved model to {MODEL_PATH}")


if __name__ == "__main__":
    main()
