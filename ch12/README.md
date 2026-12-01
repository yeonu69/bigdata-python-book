# 12장 작년 이맘때처럼: 시계열 분석

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yeonu69/bigdata-python-book/blob/main/ch12/12%EC%9E%A5_%EC%8B%9C%EA%B3%84%EC%97%B4_%EC%8B%A4%EC%8A%B5_colab_v6.ipynb)

| 파일 | 설명 |
|---|---|
<<<<<<< HEAD
| [`12장_시계열_실습_colab_v5.ipynb`](12%EC%9E%A5_%EC%8B%9C%EA%B3%84%EC%97%B4_%EC%8B%A4%EC%8A%B5_colab_v5.ipynb) | 실습 노트북(v5, 지금 판, 쉬운 판). 원고 v11과 같은 코드입니다. ★ 실습(12-1, 12-5~12-9)을 판다스 기본과 `for` 문만으로 다시 썼고(한 칸에 한 가지 일), 빠진 어려운 코드(무게 13개 이동평균, shift 누수, 틀리는 방향, 랜덤워크, 요일별 오차 등)는 맨 끝 [더 해 보기 1~5]에 있습니다. ☆ 12-2~12-4와 미니 프로젝트도 들어 있습니다. 결과 숫자는 책과 같습니다. |
=======
| [`12장_시계열_실습_colab_v6.ipynb`](12%EC%9E%A5_%EC%8B%9C%EA%B3%84%EC%97%B4_%EC%8B%A4%EC%8A%B5_colab_v6.ipynb) | 실습 노트북(v6, 지금 판, 쉬운 개념판). 원고 v12와 같은 코드입니다. 통계 식과 어려운 개념(ADF 검정, 항공사 모델 식·AIC, 지수평활 손 계산)은 맨 끝 [심화 1~3]으로 옮기고, 그 자리에 ARIMA를 쉽게 익히는 ★ 실습 12-4(세 글자 풀기 → 회귀로 AR(1) 숫자 찾기 → 차분 → 작은 ARIMA → 계절 ARIMA와 기준선 비교)를 넣었습니다. 결과 숫자는 책과 같습니다. |
| [`12장_시계열_실습_colab_v5.ipynb`](12%EC%9E%A5_%EC%8B%9C%EA%B3%84%EC%97%B4_%EC%8B%A4%EC%8A%B5_colab_v5.ipynb) | 이전 판 노트북(v5, 쉬운 실습판). 원고 v11과 같은 코드입니다. ★ 실습(12-1, 12-5~12-9)을 판다스 기본과 `for` 문만으로 다시 썼고(한 칸에 한 가지 일), 빠진 어려운 코드(무게 13개 이동평균, shift 누수, 틀리는 방향, 랜덤워크, 요일별 오차 등)는 맨 끝 [더 해 보기 1~5]에 있습니다. ☆ 12-2~12-4와 미니 프로젝트는 v4와 같습니다. 결과 숫자는 책과 같습니다. |
| [`12장_시계열_실습_colab_v4.ipynb`](12%EC%9E%A5_%EC%8B%9C%EA%B3%84%EC%97%B4_%EC%8B%A4%EC%8A%B5_colab_v4.ipynb) | 이전 판 노트북(v4). 강의 슬라이드 v13의 QR이 가리킵니다. |
| [`12장_시계열_실습_colab_v3.ipynb`](12%EC%9E%A5_%EC%8B%9C%EA%B3%84%EC%97%B4_%EC%8B%A4%EC%8A%B5_colab_v3.ipynb) | 이전 판 노트북(v3). |
| [`12장_시계열_실습_colab_v2.ipynb`](12%EC%9E%A5_%EC%8B%9C%EA%B3%84%EC%97%B4_%EC%8B%A4%EC%8A%B5_colab_v2.ipynb) | 이전 판 노트북(본문 실습이 독일 전력). |
>>>>>>> d525e0a4a88efaf291a4940c4d56fcde9eedd796
| [`practice_ch12.py`](practice_ch12.py) | v3 노트북과 같은 코드를 파이썬 파일 하나로 모은 것(본문은 한국 전력, MP-k는 독일 전력 미니 프로젝트). `# ### 12-k` 조각 하나가 [파이썬 실습 12-k] 하나입니다. |
| [시계열 시뮬레이터](https://yeonu69.github.io/bigdata-python-book/sim/ch12/) | 책 04절의 [시뮬레이터로 해 보기]. 웹 브라우저에서 이동평균과 계절 지수, 자기상관과 차분, 지수평활, 기준선 겨루기와 오차(MAE·MAPE)를 직접 움직여 봅니다. 책의 항공 승객과 한국 전력 데이터로 계산한 값이 들어 있습니다. 파일: [`sim/ch12/index.html`](../sim/ch12/index.html) |

## 이 저장소에 들어 있는 데이터 (`data/`)

노트북의 **데이터 받기** 셀이 이 파일들을 코랩으로 자동으로 내려받습니다.

| 파일 | 쓰는 곳 | 크기 | 내용과 출처 | 읽을 때 |
|---|---|---|---|---|
| [`kpx_시간별_전국_전력수요량_2021_2025.csv`](data/kpx_%EC%8B%9C%EA%B0%84%EB%B3%84_%EC%A0%84%EA%B5%AD_%EC%A0%84%EB%A0%A5%EC%88%98%EC%9A%94%EB%9F%89_2021_2025.csv) | 본문(실습 12-5~12-9) | 0.4MB | 한국전력거래소, 시간별 전국 전력수요량 2021~2025 (공공데이터포털)를 한 파일로 합침 |  |

## 인터넷에서 바로 읽는 데이터

아래 데이터는 이 저장소에 넣지 않았습니다. 노트북이 원래 주소에서 바로 읽습니다.

| 파일 | 쓰는 곳 | 크기 | 내용과 출처 | 주소 |
|---|---|---|---|---|
| airline-passengers.csv | 본문 | 2KB | 국제선 항공 승객 1949~1960 (Box & Jenkins) | [바로 가기](https://raw.githubusercontent.com/jbrownlee/Datasets/master/airline-passengers.csv) |
| opsd_germany_daily.csv | 미니 프로젝트 | 0.2MB | Open Power System Data, 독일 일별 전력 소비·풍력·태양광 2006~2017 | [바로 가기](https://raw.githubusercontent.com/jenfly/opsd/master/opsd_germany_daily.csv) |

## 파이썬 파일로 실행하기

```bash
cd ch12/data
python ../practice_ch12.py
```
