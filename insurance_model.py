"""의료보험료(연간 청구 금액) 예측 모델 생성 코드.

실행:  python insurance_model.py
결과:  models/insurance_model.joblib (학습된 모델 파이프라인)
       models/metrics.json            (알고리즘별 성능 비교 결과)

데이터 출처: Medical Cost Personal Datasets (Brett Lantz, "Machine Learning with R")
             data/insurance.csv  (1,338명, 연간 의료보험 청구 금액 charges 단위: USD)
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "insurance.csv"
MODEL_PATH = BASE_DIR / "models" / "insurance_model.joblib"
METRICS_PATH = BASE_DIR / "models" / "metrics.json"
RANDOM_STATE = 42

NUM_COLS = ["age", "bmi", "children", "smoker_bmi30", "smoker_age"]
CAT_COLS = ["sex", "smoker", "region"]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """파생 변수 추가 (앱에서도 동일하게 사용하므로 이 모듈의 함수를 import 한다).

    EDA 결과 '흡연 + 비만(BMI>=30)' 조합에서 보험료가 급격히 커지고,
    흡연자는 나이에 따라 보험료가 더 가파르게 오르는 상호작용이 보였다.
    """
    out = df.copy()
    is_smoker = (out["smoker"] == "yes").astype(int)
    out["smoker_bmi30"] = is_smoker * (out["bmi"] >= 30).astype(int)
    out["smoker_age"] = is_smoker * out["age"]
    return out


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("num", StandardScaler(), NUM_COLS),
            ("cat", OneHotEncoder(drop="if_binary", handle_unknown="ignore"), CAT_COLS),
        ]
    )


def evaluate(name, model, X_train, X_test, y_train, y_test, cv) -> dict:
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    cv_r2 = cross_val_score(model, X_train, y_train, cv=cv, scoring="r2")
    result = {
        "model": name,
        "cv_r2_mean": float(cv_r2.mean()),
        "test_r2": float(r2_score(y_test, pred)),
        "test_mae": float(mean_absolute_error(y_test, pred)),
        "test_rmse": float(np.sqrt(mean_squared_error(y_test, pred))),
    }
    print(
        f"{name:<22} CV R2={result['cv_r2_mean']:.4f}  Test R2={result['test_r2']:.4f}  "
        f"MAE={result['test_mae']:,.0f}  RMSE={result['test_rmse']:,.0f}"
    )
    return result


def main():
    # 1) 데이터 불러오기 & 간단한 점검
    df = pd.read_csv(DATA_PATH)
    print(f"데이터 크기: {df.shape}, 결측치 합계: {int(df.isna().sum().sum())}, 중복 행: {int(df.duplicated().sum())}")
    df = df.drop_duplicates().reset_index(drop=True)

    # 2) 특성 / 타깃 분리
    X = add_features(df.drop(columns="charges"))
    y = df["charges"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE)
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # 3) 여러 알고리즘 비교 (기본 하이퍼파라미터)
    candidates = {
        "LinearRegression": LinearRegression(),
        "Ridge": Ridge(alpha=1.0),
        "RandomForest": RandomForestRegressor(n_estimators=300, random_state=RANDOM_STATE),
        "GradientBoosting": GradientBoostingRegressor(random_state=RANDOM_STATE),
    }
    results, fitted = [], {}
    for name, reg in candidates.items():
        pipe = Pipeline([("prep", build_preprocessor()), ("reg", reg)])
        results.append(evaluate(name, pipe, X_train, X_test, y_train, y_test, cv))
        fitted[name] = pipe

    # 4) 하이퍼파라미터 튜닝 (GridSearchCV)
    grid = GridSearchCV(
        Pipeline([("prep", build_preprocessor()), ("reg", GradientBoostingRegressor(random_state=RANDOM_STATE))]),
        param_grid={
            "reg__n_estimators": [100, 200, 300],
            "reg__learning_rate": [0.03, 0.05, 0.1],
            "reg__max_depth": [2, 3, 4],
            "reg__min_samples_leaf": [5, 10, 20],
            "reg__subsample": [0.8, 1.0],
        },
        cv=cv,
        scoring="r2",
        n_jobs=1,
    )
    grid.fit(X_train, y_train)
    print("최적 하이퍼파라미터:", grid.best_params_)
    best = grid.best_estimator_
    results.append(evaluate("GradientBoosting(tuned)", best, X_train, X_test, y_train, y_test, cv))
    fitted["GradientBoosting(tuned)"] = best

    # 5) 교차검증 R2가 가장 높은 모델을 최종 모델로 선택하여 저장 (joblib)
    top = max(results, key=lambda r: r["cv_r2_mean"])
    best = fitted[top["model"]]
    final_r2 = top["test_r2"]
    print(f"최종 선택 모델: {top['model']}")
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(best, MODEL_PATH)
    METRICS_PATH.write_text(
        json.dumps(
            {"final_model": top["model"], "best_params": grid.best_params_, "results": results, "n_train": len(X_train), "n_test": len(X_test)},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n최종 모델 저장: {MODEL_PATH.name}  (테스트 R2 = {final_r2:.4f}, 목표 0.80 이상 {'달성' if final_r2 >= 0.8 else '미달'})")


if __name__ == "__main__":
    main()
