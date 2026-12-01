# 13장 몸을 가진 AI: 센서 데이터로 읽는 피지컬 AI

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yeonu69/bigdata-python-book/blob/main/ch13/13%EC%9E%A5_%ED%94%BC%EC%A7%80%EC%BB%ACAI_%EC%8B%A4%EC%8A%B5_colab_v8.ipynb)

| 파일 | 설명 |
|---|---|
| [`13장_피지컬AI_실습_colab_v8.ipynb`](13%EC%9E%A5_%ED%94%BC%EC%A7%80%EC%BB%ACAI_%EC%8B%A4%EC%8A%B5_colab_v8.ipynb) | **쉬운 개념 판(책 v12판과 같은 번호·같은 코드)**. 통계·수학 식을 줄이고 [알고리즘 따라 하기 13-1]~[13-4]를 꼭대기 세기, 틀린 개수 세기, 다수결 표처럼 쉬운 계산으로 바꾸었습니다. 책에서 뺀 FFT 계산 원리, 지니 불순도, 숲의 표본 뽑기, 식 계산은 끝의 [더 해 보기 4~7](선택·심화)에 있습니다. |
| [`13장_피지컬AI_실습_colab_v7.ipynb`](13%EC%9E%A5_%ED%94%BC%EC%A7%80%EC%BB%ACAI_%EC%8B%A4%EC%8A%B5_colab_v7.ipynb) | 이전 쉬운 판(책 v11판). [실습 예제 13-1]~[13-6], [알고리즘 따라 하기 13-1]~[13-4]. 동작 인식 데이터는 아래 특징표 한 장을 읽어 판다스 기본(`read_csv`·`groupby`·`drop`)과 사이킷런 `fit`·`predict`만 씁니다. 끝에 더 해 보기(원신호에서 특징표 만들기, 사람 수 늘리기, 출력 구간별 고장률), 코랩 실습 13-7~13-11, 종합 프로젝트, 연습문제가 있습니다. |
| [`13장_피지컬AI_실습_colab_v2.ipynb`](13%EC%9E%A5_%ED%94%BC%EC%A7%80%EC%BB%ACAI_%EC%8B%A4%EC%8A%B5_colab_v2.ipynb) | 예전 판 실습 노트북. 책의 [파이썬 실습], 미니 프로젝트, 연습문제 정답 코드가 책과 같은 번호로 들어 있습니다. |
| [`practice_ch13.py`](practice_ch13.py) | 같은 코드를 파이썬 파일 하나로 모은 것. `# ### 13-k` 조각 하나가 [파이썬 실습 13-k] 하나입니다. |
| [피지컬 AI 시뮬레이터](https://yeonu69.github.io/bigdata-python-book/sim/ch13/) | 책 04절의 [시뮬레이터로 해 보기]. 웹 브라우저에서 샘플링과 FFT, 중력과 기울기, 사람 단위로 나누기(데이터 누수), 출력과 고장을 직접 움직여 봅니다. 책의 동작 인식(HAR)·공장 기계(AI4I) 데이터로 계산한 값이 들어 있습니다. 파일: [`sim/ch13/index.html`](../sim/ch13/index.html) |

## 이 저장소에 들어 있는 데이터 (`data/`)

노트북의 **데이터 받기** 셀이 이 파일들을 코랩으로 자동으로 내려받습니다.

| 파일 | 쓰는 곳 | 크기 | 내용과 출처 | 읽을 때 |
|---|---|---|---|---|
| [`har_features.csv.gz`](data/har_features.csv.gz) | 13-1~13-5 | 8.2MB | UCI HAR(#240, CC BY 4.0) 원신호에서 계산한 특징표. 2.56초 윈도우 10,299행 × 115열(나눔·사람·동작번호·동작·몸흔들림 + 신호 11개 × 통계 10개). 만드는 코드는 노트북 [더 해 보기 1] |  |
| [`har_raw_sample.csv`](data/har_raw_sample.csv) | 13-1·13-2 | 33KB | UCI HAR 1번 참가자의 동작별 윈도우 하나씩(전체 가속도 x·y·z, 128칸 × 6동작) |  |
| [`asos_서울108_시간자료_2023_2026.csv`](data/asos_%EC%84%9C%EC%9A%B8108_%EC%8B%9C%EA%B0%84%EC%9E%90%EB%A3%8C_2023_2026.csv) | 종합 프로젝트 | 1.4MB | 기상청 기상자료개방포털, ASOS 서울(108) 시간자료 2023-01~2026-10을 7개 열로 정리 |  |
| [`kpx_시간별_전국_전력수요량_2021_2025.csv`](data/kpx_%EC%8B%9C%EA%B0%84%EB%B3%84_%EC%A0%84%EA%B5%AD_%EC%A0%84%EB%A0%A5%EC%88%98%EC%9A%94%EB%9F%89_2021_2025.csv) | 종합 프로젝트 A | 0.4MB | 한국전력거래소, 시간별 전국 전력수요량 2021~2025 (공공데이터포털)를 한 파일로 합침 |  |
| [`서울교통공사_서울전체_일별_시간대별_승하차_2023_2024.csv`](data/%EC%84%9C%EC%9A%B8%EA%B5%90%ED%86%B5%EA%B3%B5%EC%82%AC_%EC%84%9C%EC%9A%B8%EC%A0%84%EC%B2%B4_%EC%9D%BC%EB%B3%84_%EC%8B%9C%EA%B0%84%EB%8C%80%EB%B3%84_%EC%8A%B9%ED%95%98%EC%B0%A8_2023_2024.csv) | 종합 프로젝트 B | 0.2MB | 서울교통공사, 역별 일별 시간대별 승하차인원 2023~2024 (공공데이터포털)를 서울 전체 합계로 정리 |  |
| [`에어코리아_서울_도시대기평균_시간별_2023_2026.csv`](data/%EC%97%90%EC%96%B4%EC%BD%94%EB%A6%AC%EC%95%84_%EC%84%9C%EC%9A%B8_%EB%8F%84%EC%8B%9C%EB%8C%80%EA%B8%B0%ED%8F%89%EA%B7%A0_%EC%8B%9C%EA%B0%84%EB%B3%84_2023_2026.csv) | 종합 프로젝트 C | 1.1MB | 에어코리아 확정자료 2023-01~2026-04, 서울 25개 도시대기 측정소 시간별 평균 |  |

## 인터넷에서 바로 읽는 데이터

아래 데이터는 이 저장소에 넣지 않았습니다. 노트북이 원래 주소에서 바로 읽습니다.

| 파일 | 쓰는 곳 | 크기 | 내용과 출처 | 주소 |
|---|---|---|---|---|
| UCI_HAR_필요파일.zip | 본문 | 59.2MB | UCI 머신러닝 저장소 #240 Human Activity Recognition Using Smartphones에서 실습이 쓰는 파일(센서 신호 9채널, 정답, 참가자 번호, 특징 561개) | [바로 가기](https://raw.githubusercontent.com/bidhanbaray/UCI_HAR_Dataset/master/) |
| ai4i2020.csv | 13-6 | 0.5MB | UCI 머신러닝 저장소 #601 AI4I 2020 Predictive Maintenance | [바로 가기](https://raw.githubusercontent.com/lingchenlijing/AI4I-2020-Predictive-Maintenance-Dataset/master/data/ai4i2020.csv) |

교수용 정답 예시(종합 프로젝트 주제별 모범 풀이)는 이 저장소에 넣지 않았습니다.

## 파이썬 파일로 실행하기

```bash
cd ch13/data
python ../practice_ch13.py
```
