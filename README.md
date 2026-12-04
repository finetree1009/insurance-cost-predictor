# 의료보험료 예측 서비스 (Insurance Cost Predictor)

데이터과학과인공지능 과제: 공개 데이터셋으로 **회귀 모델**을 만들고, 모델을 활용하는 **CLI 프로그램**을 개발했습니다.

- 주제: 의료보험료 예측
- 데이터: [Medical Cost Personal Datasets](https://www.kaggle.com/datasets/mirichoi0218/insurance) (Brett Lantz, *Machine Learning with R*), `data/insurance.csv`
- 최종 모델: GradientBoostingRegressor (튜닝) - 테스트 R2 약 0.90 (목표 0.80 이상)

## 구성
| 파일 | 설명 |
| --- | --- |
| `insurance_model.py` | 모델 생성 코드 (전처리, 알고리즘 비교, GridSearchCV 튜닝, joblib 저장) |
| `insurance_app.py` | 저장된 모델을 불러와 사용하는 CLI 응용 SW (3가지 기능) |
| `models/insurance_model.joblib` | 학습된 모델 |
| `models/metrics.json` | 알고리즘별 성능 비교 결과 |

## 실행 방법
```bash
pip install -r requirements.txt
python insurance_model.py   # (선택) 모델 재생성
python insurance_app.py     # 프로그램 실행
```

## 세부 기능
1. 연간 보험료 예측
2. 월 보험료 및 금연/체중 관리 절감 시뮬레이션
3. 비슷한 조건 집단 대비 보험료 수준 평가

> 데이터는 미국 가입자 기준(USD)이며, 원화 금액은 사용자가 입력한 환율로 단순 환산한 참고 값입니다.
