"""의료보험료 예측 CLI 프로그램 (모델 활용 응용 SW).

먼저 `python insurance_model.py` 로 모델을 만든 뒤, 이 프로그램을 실행한다.
    python insurance_app.py

저장된 모델(models/insurance_model.joblib)을 joblib 으로 불러와 사용하므로 앱 실행 시 재학습하지 않는다.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from insurance_model import add_features  # 모델 학습 때와 똑같은 파생 변수 생성 함수

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "insurance_model.joblib"
METRICS_PATH = BASE_DIR / "models" / "metrics.json"
DATA_PATH = BASE_DIR / "data" / "insurance.csv"

DEFAULT_KRW_PER_USD = 1400  # 환율 기본값 (사용자가 바꿀 수 있음)
REGIONS = {"1": ("northeast", "북동부"), "2": ("northwest", "북서부"), "3": ("southeast", "남동부"), "4": ("southwest", "남서부")}


def load_model():
    if not MODEL_PATH.exists():
        raise SystemExit("모델 파일이 없습니다. 먼저 `python insurance_model.py` 를 실행하세요.")
    return joblib.load(MODEL_PATH)


def model_mae() -> float:
    """모델의 평균 절대 오차(USD). 예측값의 오차 범위로 보여 준다."""
    try:
        data = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        final = data["final_model"]
        return next(r["test_mae"] for r in data["results"] if r["model"] == final)
    except Exception:
        return 2500.0


# ---------------------------------------------------------------- 입력 도우미
def ask_number(prompt, lo, hi, cast=float):
    while True:
        raw = input(prompt).strip()
        try:
            value = cast(raw)
        except ValueError:
            print("  숫자로 입력해 주세요.")
            continue
        if lo <= value <= hi:
            return value
        print(f"  {lo} ~ {hi} 범위로 입력해 주세요.")


def ask_choice(prompt, choices):
    while True:
        raw = input(prompt).strip().lower()
        if raw in choices:
            return choices[raw]
        print(f"  {'/'.join(choices)} 중에서 선택해 주세요.")


def ask_profile() -> dict:
    """사용자 정보 입력 -> 모델 입력 형식(dict)으로 반환."""
    print("\n[사용자 정보 입력]")
    age = ask_number("나이 (18~64): ", 18, 64, int)
    sex = ask_choice("성별 (m=남성 / f=여성): ", {"m": "male", "f": "female"})
    height = ask_number("키(cm): ", 120, 220)
    weight = ask_number("몸무게(kg): ", 30, 250)
    bmi = round(weight / (height / 100) ** 2, 2)
    print(f"  -> BMI {bmi}")
    children = ask_number("자녀(부양가족) 수 (0~5): ", 0, 5, int)
    smoker = ask_choice("흡연 여부 (y/n): ", {"y": "yes", "n": "no"})
    print("거주 지역: 1.북동부  2.북서부  3.남동부  4.남서부")
    region = ask_choice("지역 번호: ", {k: v[0] for k, v in REGIONS.items()})
    return {"age": age, "sex": sex, "bmi": bmi, "children": children, "smoker": smoker, "region": region}


def _rate_with_default() -> float:
    while True:
        raw = input(f"적용 환율(원/USD, 엔터=기본 {DEFAULT_KRW_PER_USD}): ").strip()
        if not raw:
            return float(DEFAULT_KRW_PER_USD)
        try:
            value = float(raw)
        except ValueError:
            print("  숫자로 입력해 주세요.")
            continue
        if 500 <= value <= 3000:
            return value
        print("  500 ~ 3000 범위로 입력해 주세요.")


def predict_annual(model, profile: dict) -> float:
    """연간 보험료(USD) 예측."""
    X = add_features(pd.DataFrame([profile]))
    return float(max(model.predict(X)[0], 0))


def usd_krw(usd: float, rate: float) -> str:
    return f"${usd:,.0f} (약 {usd * rate:,.0f}원)"


# ================================================================ 기능 1
def feature_predict_annual(model):
    """기능 1: 입력한 조건으로 연간 의료보험료를 예측한다."""
    profile = ask_profile()
    rate = _rate_with_default()
    annual = predict_annual(model, profile)
    mae = model_mae()
    print("\n===== 연간 보험료 예측 결과 =====")
    print(f"예상 연간 보험료 : {usd_krw(annual, rate)}")
    print(f"예상 범위(±평균오차): {usd_krw(max(annual - mae, 0), rate)} ~ {usd_krw(annual + mae, rate)}")
    return profile, annual, rate


# ================================================================ 메인 메뉴
def main():
    model = load_model()
    menu = {
        "1": ("연간 보험료 예측", feature_predict_annual),
    }
    print("=" * 46)
    print("   의료보험료 예측 서비스")
    print("=" * 46)
    while True:
        print()
        for key, (name, _) in menu.items():
            print(f"  {key}. {name}")
        print("  0. 종료")
        choice = input("메뉴 선택: ").strip()
        if choice == "0":
            print("이용해 주셔서 감사합니다.")
            break
        if choice in menu:
            menu[choice][1](model)
        else:
            print("  메뉴에 있는 번호를 입력해 주세요.")


if __name__ == "__main__":
    main()
