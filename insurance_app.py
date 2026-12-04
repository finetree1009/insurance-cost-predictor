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


# ================================================================ 기능 2
def feature_monthly_and_saving(model):
    """기능 2: 월 납입액을 계산하고, 금연/체중 관리 시 줄어드는 보험료를 시뮬레이션한다."""
    profile = ask_profile()
    rate = _rate_with_default()
    annual = predict_annual(model, profile)
    print("\n===== 월 보험료 및 생활습관 개선 시뮬레이션 =====")
    print(f"예상 연간 보험료 : {usd_krw(annual, rate)}")
    print(f"예상 월 보험료   : {usd_krw(annual / 12, rate)}")

    scenarios = []
    if profile["smoker"] == "yes":
        scenarios.append(("금연", {**profile, "smoker": "no"}))
    if profile["bmi"] > 24.9:
        scenarios.append(("BMI 24.9로 체중 관리", {**profile, "bmi": 24.9}))
    if profile["smoker"] == "yes" and profile["bmi"] > 24.9:
        scenarios.append(("금연 + 체중 관리", {**profile, "smoker": "no", "bmi": 24.9}))

    if not scenarios:
        print("\n이미 비흡연이고 BMI가 정상 범위(24.9 이하)라서 추가로 줄일 항목이 없습니다.")
        return
    print("\n[개선 시나리오별 예상 절감액]")
    best = None
    for label, changed in scenarios:
        new_annual = predict_annual(model, changed)
        saving = annual - new_annual
        print(f" - {label:<18}: 연 {saving:>9,.0f} USD 절감 (월 약 {saving / 12 * rate:,.0f}원) -> 연 보험료 {new_annual:,.0f} USD")
        if best is None or saving > best[1]:
            best = (label, saving)
    if best and best[1] > 0:
        print(f"\n가장 효과가 큰 방법은 '{best[0]}' 이며, 1년에 약 {best[1] * rate:,.0f}원을 아낄 수 있습니다.")
    else:
        print("\n모델 예측상 개선으로 인한 뚜렷한 절감 효과는 없습니다.")


# ================================================================ 기능 3
def grade_by_percentile(pct: float) -> str:
    if pct < 25:
        return "낮음 (같은 조건 사람들보다 저렴한 편)"
    if pct < 75:
        return "보통"
    if pct < 90:
        return "높음"
    return "매우 높음 (상위 10%)"


def feature_premium_level(model):
    """기능 3: 보험료가 비슷한 조건의 사람들(같은 연령대·흡연 상태) 중 어느 수준인지 평가한다."""
    profile = ask_profile()
    rate = _rate_with_default()
    predicted = predict_annual(model, profile)
    print(f"\n모델 예측 연간 보험료: {usd_krw(predicted, rate)}")
    raw = input("현재 실제로 내는(또는 견적받은) 연간 보험료를 원화로 입력하세요 (엔터=예측값으로 평가): ").strip().replace(",", "")
    premium_usd = predicted
    if raw:
        try:
            premium_usd = float(raw) / rate
        except ValueError:
            print("  숫자가 아니어서 예측값으로 평가합니다.")

    data = pd.read_csv(DATA_PATH)
    group = data[(data["smoker"] == profile["smoker"]) & (data["age"].between(profile["age"] - 5, profile["age"] + 5))]
    if len(group) < 20:
        group = data[data["smoker"] == profile["smoker"]]
    pct = float((group["charges"] < premium_usd).mean() * 100)
    median = float(group["charges"].median())
    overall_pct = float((data["charges"] < premium_usd).mean() * 100)

    print("\n===== 보험료 수준 평가 =====")
    print(f"비교 집단: {'흡연자' if profile['smoker'] == 'yes' else '비흡연자'}, 나이 {profile['age'] - 5}~{profile['age'] + 5}세 ({len(group)}명)")
    print(f"평가 대상 보험료   : {usd_krw(premium_usd, rate)}")
    print(f"비교 집단 중간값   : {usd_krw(median, rate)}")
    print(f"비교 집단 내 순위  : 하위 {pct:.0f}% 지점 -> {grade_by_percentile(pct)}")
    print(f"전체 가입자 내 순위: 하위 {overall_pct:.0f}% 지점")
    diff = premium_usd - predicted
    if raw:
        if diff > model_mae():
            print(f"모델 예측보다 약 {diff * rate:,.0f}원 비쌉니다. 다른 상품과 비교해 볼 만합니다.")
        elif diff < -model_mae():
            print(f"모델 예측보다 약 {-diff * rate:,.0f}원 저렴합니다. 좋은 조건입니다.")
        else:
            print("모델 예측과 비슷한 수준입니다.")


# ================================================================ 메인 메뉴
def main():
    model = load_model()
    menu = {
        "1": ("연간 보험료 예측", feature_predict_annual),
        "2": ("월 보험료 및 절감 시뮬레이션", feature_monthly_and_saving),
        "3": ("보험료 수준 평가", feature_premium_level),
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
