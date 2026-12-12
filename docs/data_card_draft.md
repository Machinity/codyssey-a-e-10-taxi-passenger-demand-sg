# 데이터 카드: Chicago Taxi Trips (2024-)

<!-- 작성 안내 (제출 전 이 주석들을 모두 지운다)
- "초안: 이전 블록 대화에서..." 주석이 붙은 네 문단(선정 이유, 사용 기간, 구역 번호 선택, 30분·상위 20개 근거)은 과제 제약상 본인 말로 다듬어야 한다.
- 7절 외부 변수는 블록 7에서 채운다.
- 숫자는 모두 2026-12-11~12 사용자 PC 실행 결과(블록 2~5)에서 왔다.
-->

이 카드는 구역별 승차 건수와 차량 운영지표 예측(모듈 2), 인센티브 배분(모듈 3)의 입력이 되는 데이터를 어떻게 고르고 정리했는지 기록한다. 원시 운행 기록은 저장소에 올리지 않고, 내려받는 코드(`module1_preprocessing/download.py`)와 집계 표만 올린다.

## 1. 후보 비교와 선정

| 후보 | 이용 조건 | 공간 해상도 | 시간 해상도 | 기간 |
| --- | --- | --- | --- | --- |
| 시카고 Taxi Trips (2024-), 데이터셋 ID ajtu-isnz | 데이터셋 라이선스 표기 "See Terms of Use" → 시카고시 공통 Data Terms of Use(있는 그대로 제공, 파생 앱은 지정 면책 문구 게시, 시가 이용 중단을 요구할 수 있음, 이용자 면책 의무). 무료, 가입 없음, API 대량 호출은 앱 토큰 권장 | 커뮤니티 구역 번호 77개(승차 구역 결측 2.4%), 인구조사 구역(사생활 보호로 일부 숨김), 구역 중심점 위도·경도 | 승·하차 시각 가장 가까운 15분으로 반올림, 운행 시간(초)은 별도 열 | 2024-01-01 ~ 2026-10-31, 월 단위 갱신, 19,788,081행(2026-12-12 조회, 마지막 갱신 2026-12-10). 2013~2023은 별도 데이터셋 |
| 뉴욕 TLC Yellow Taxi Trip Records | 사이트 공통 NYC.gov 이용약관 + TLC 고지(정확성 보증 없음). 데이터 자체 라이선스 표기 없음. 무료, 가입 없음 | 택시존 번호 263개(2016년 7월부터 좌표 없음) | 승·하차 시각 초 단위 | 2009 ~ 2026-10, 월별 Parquet, 약 2개월 지연 공개 |

공통 사항: 두 후보 모두 호출(배차 요청) 시각 열이 없다. 뉴욕 옐로캡에는 차량이나 기사 식별자가 없고, 시카고에는 차량(메달리온) 단위 식별자 `taxi_id`가 있다.

**선정: 시카고 Taxi Trips (ajtu-isnz)**

<!-- 초안: 이전 블록 대화에서 정한 근거를 옮겨 적은 문장이다. 제출 전 본인 말로 다듬고 이 주석을 지운다. -->
선정 이유: 이 과제의 목적은 예측 결과를 근거로 기사가 공급이 부족한 구역으로 이동하도록 인센티브를 나누는 것이다. 비교표에서 이용 조건과 기간은 결정을 가르지 못했다. 두 후보 모두 무료이고 가입 없이 받을 수 있으며, 교육 목적 사용이나 가공을 막는 조항이 없다. 기간도 둘 다 2026년 10월분까지 공개되어 있다. 처음에는 시카고가 더 최신이라는 점을 근거로 생각했지만, 뉴욕도 약 2개월 지연으로 계속 공개되어 근거가 되지 못했다.

결정은 해상도에서 갈렸다. 첫째, 두 후보 모두 호출 시각 열이 없어 대기시간 대신 같은 차량의 하차 후 다음 승차까지 경과시간을 예측해야 한다. 이 값은 차량 식별자(`taxi_id`)가 있는 시카고에서만 계산할 수 있다. 둘째, 시카고의 공간 단위인 커뮤니티 구역 77개는 시 행정 단위라 구역별 인센티브 지급 단위로 그대로 쓸 수 있다. 셋째, 승차 상위 4개 구역이 승차의 69.8%를 차지할 만큼 수요가 쏠려 있어 공급 재배치가 필요한 환경이다. 대신 시각이 15분 단위로 반올림되어 뉴욕(초 단위)보다 시간 해상도가 낮은 점은 감수했고, 구간 길이를 30분으로 정해 그 영향을 줄였다(4절). 이용 조건을 확인한 결과 교육 목적의 정제, 집계, 학습은 허용되는 것으로 판단했고, 원시 기록은 올리지 않고 집계 표만 공개한다(2절 9번).

## 2. 데이터 카드

| 항목 | 내용 |
| --- | --- |
| 1. 출처 URL | 데이터셋: https://data.cityofchicago.org/Transportation/Taxi-Trips-2024-/ajtu-isnz <br> API: https://data.cityofchicago.org/resource/ajtu-isnz.json <br> 이용 조건: https://www.chicago.gov/city/en/narr/foia/data_disclaimer.html |
| 2. 이용 조건 | 데이터셋 라이선스 표기 "See Terms of Use"(별도 라이선스 링크 없음) → 시카고시 Data Terms of Use 적용. 원문은 아래 "이용 조건 원문" 인용 |
| 3. 받은 날짜 | 2026-12-11 18:47 ~ 20:59 (KST), `module1_preprocessing/download.py`로 월별 6개 파일 수집. 6개월 모두 서버 행 수와 일치(`data/raw/download_log.csv`). 포털의 마지막 데이터 갱신은 2026-12-10 22:59 UTC |
| 4. 기간 | 사용 기간 2026-05-01 00:00 ~ 2026-10-31 23:45 (승차 시각 기준, 6개월, 184일). 데이터셋 전체는 2024-01-01 ~ 2026-10-31 |
| 5. 크기 | 데이터셋 전체 19,788,081행 × 23열. 받은 원시: 3,870,825행 × 10열(월 597,328 ~ 713,394행), CSV 951.3 MB, 택시 3,004대. 정제 후 승차 건수용 3,743,175행. 최종 승차 건수 표 176,640행(20구역 × 8,832구간), 4.4 MB |
| 6. 공간 해상도 | 원본: 커뮤니티 구역 번호(1~77), 인구조사 구역, 중심점 위도·경도. 사용: 승차 커뮤니티 구역 번호, 승차 상위 20개 구역 (4절) |
| 7. 시간 해상도 | 원본: 승·하차 시각을 가장 가까운 15분으로 반올림. 사용: 30분 구간 (4절) |
| 8. 알려진 결함 | 3절 표 (결함 16개, 결함마다 처리 방법과 처리한 행 수) |
| 9. 이용 조건 확인 결과 | 아래 "이용 조건 확인 결과" 참고 |

<!-- 초안: 이전 블록 대화에서 정한 근거를 옮겨 적은 문장이다. 제출 전 본인 말로 다듬고 이 주석을 지운다. -->
**사용 기간을 6개월로 정한 이유:** 30분 구간이면 한 주가 336구간이고, seasonal naive와 주간 시차 변수는 1주 전 같은 시각을 쓴다. 그래서 기간은 달이 아니라 주 단위로 셌다. 학습에 같은 요일·시각이 8~12번 반복되고, 검증과 테스트에 각각 2주 이상, 시차 변수의 준비 기간 1주가 필요해 최소 약 3개월이 든다. 6개월(학습 5~8월, 검증 9월, 테스트 10월)이면 이 조건을 넉넉히 넘으면서 내 노트북에서 학습이 끝나는 규모다. 과적합은 기간을 줄이는 대신 트리 깊이 제한과 조기 종료로 다룬다. 약점은 기간 안 공휴일이 적고, 여름에 학습해 10월에 테스트한다는 점이다.

### 이용 조건 원문

데이터셋 자체 라이선스: 포털 메타데이터의 라이선스 표기는 "See Terms of Use"(licenseId `SEE_TERMS_OF_USE`)이고 별도 라이선스 링크는 없다. 출처 표기는 "City of Chicago (https://www.chicago.gov)". 따라서 적용되는 조건은 시카고시 공통 Data Terms of Use이며, 이 데이터셋에 추가 조건은 표기되어 있지 않다. (2026-12-12 `card_facts.py`로 조회)

데이터셋 설명 원문(사생활 보호 처리):

> Taxi trips, starting January 2024, reported to the City of Chicago in its role as a regulatory agency. To protect privacy but allow for aggregate analyses, the Taxi ID is consistent for any given taxi medallion number but does not show the number, Census Tracts are suppressed in some cases, and times are rounded to the nearest 15 minutes.

출처: City of Chicago, Data Terms of Use, https://www.chicago.gov/city/en/narr/foia/data_disclaimer.html (2026-12-12 확인)

(1) 보증 없음 (DISCLAIMER OF LIABILITY)

> The City of Chicago ("City") voluntarily provides the data on this website as a service to the public. The City makes no warranty, representation, or guaranty as to the content, accuracy, timeliness, or completeness of any of the data provided at this website. The City makes this data available on an "as is" basis and explicitly disclaims any representations and warranties, including, without limitation, the implied warranties of merchantability and fitness for a particular purpose. ...

(2) 이용 중단 요구와 파생 애플리케이션의 의무 (USE OF DATA)

> The City may require a user of this data to terminate any and all display, distribution or other use of any or all of the data provided at this website for any reason including, without limitation, violation of these Terms of Use or other terms as defined by City agencies or departments contributing data to this website.
>
> Any user of this website providing any software application, or other secondary or derivative application using data supplied at this website shall do the following:
>
> Include the following disclaimer at the site where the software application, or other secondary or derivative application can be accessed or downloaded:
>
> "This site provides applications using data that has been modified for use from its original source, www.cityofchicago.org, the official website of the City of Chicago. The City of Chicago makes no claims as to the content, accuracy, timeliness, or completeness of any of the data provided at this site. The data provided at this site is subject to change at any time. It is understood that the data provided at this site is being used at one's own risk."
>
> Comply with any additional Terms of Use set forth by the City agency or department providing data used by the software application, or other secondary or derivative application, including, without limitation, requirements to include additional citations or disclaimers at the site where the application can be accessed or downloaded.

(3) 권리 유보와 면책 (RESERVATION OF RIGHTS, INDEMNITY)

> The City reserves the right to discontinue availability of content on this website at any time and for any reason. ...

> To the fullest extent permitted by law, any user of the data provided at this website shall indemnify and hold harmless the City from any claim, loss, damage, injury, or liability of any kind ... that arises directly or indirectly, in whole or in part, from that user's use of this data, including any secondary or derivative use of the information provided herein. ...

### 이용 조건 확인 결과

교육 목적 사용과 가공이 허용되는지 확인한 결과와, 그에 따라 이 저장소에서 데이터를 쓰는 범위다.

| 확인 항목 | 결과 | 이유 (원문 근거) |
| --- | --- | --- |
| 교육 목적 사용 | 허용으로 판단 | 약관에 이용 목적을 제한하거나 상업·비상업을 구분하는 조항이 없고, 데이터를 "as a service to the public"으로 제공한다. 데이터셋은 공개 상태이며 가입이나 승인 없이 받을 수 있다. 교육 목적을 명시적으로 허용하는 문장은 없으므로 "금지 조항이 없음"에 근거한 판단이다 |
| 가공(정제, 집계, 모델 학습) | 허용으로 판단 | USE OF DATA 절이 "secondary or derivative application"과 "data that has been modified for use from its original source"를 전제로 의무를 정하므로, 가공과 파생 이용을 예정한 조건이다. 데이터셋 설명도 "allow for aggregate analyses"라고 집계 분석을 목적으로 밝힌다 |
| 데이터셋 추가 조건 | 없음 | 라이선스 표기가 "See Terms of Use"뿐이고 추가 인용이나 면책 요구가 표기되어 있지 않다 |
| 원시 기록 재배포 | 하지 않음 | 시가 "display, distribution or other use"의 중단을 언제든 요구할 수 있고, 과제 제약도 원시 기록을 올리지 않도록 한다. 원시 CSV는 저장소에 넣지 않고 `download.py`로 다시 받게 한다 |
| 결과물 공개 시 의무 | 면책 문구 게시 | 이 저장소는 운행 데이터를 가공한 파생 결과물이므로 README와 이 카드에 지정 면책 문구를 그대로 붙인다 |
| 정확성과 책임 | 이용자 책임 | "as is" 제공이고 오류에 시가 책임지지 않으므로, 결함 점검(3절)과 그 한계 기록은 이용자인 이 저장소의 몫이다 |
| 개인정보 | 재식별 시도 안 함 | 데이터셋 설명대로 `taxi_id`는 메달리온 번호를 가리고 시각은 15분으로 반올림했다. 차량 단위 값은 구역·구간 평균으로만 공개한다 |

사용 범위 요약: 이 저장소는 시카고 운행 기록을 교육 과제 안에서 정제·집계·학습에 쓰고, 공개하는 것은 구역 × 30분 단위 집계 표(`data/demand_table.csv`, `data/idle_table.csv`)와 그 결과(예측 오차, 배분 표)뿐이다. 원시 운행 기록과 차량 단위 중간 산출물(`data/raw/`, `data/interim/*.parquet`)은 올리지 않는다. 시가 이용 중단을 요구하면 공개한 집계 표도 내린다.

면책 문구 (README에도 같은 문구를 넣는다):

> This site provides applications using data that has been modified for use from its original source, www.cityofchicago.org, the official website of the City of Chicago. The City of Chicago makes no claims as to the content, accuracy, timeliness, or completeness of any of the data provided at this site. The data provided at this site is subject to change at any time. It is understood that the data provided at this site is being used at one's own risk.

## 3. 알려진 결함과 처리

대상: 원시 3,870,825행(2026-05 ~ 10), 택시 3,004대. 실행 `python module1_preprocessing/clean.py --max-idle-min 180`, 기계 판독용 표 `data/defect_log.csv`. 한 행이 여러 결함에 해당할 수 있어 행 수의 합은 제외 행 수와 같지 않다.

| 결함 | 판정 기준 | 처리한 행 수 | 비율 | 처리 방법 | 승차 건수 | 운영지표 |
| --- | --- | ---: | ---: | --- | --- | --- |
| 시작 구역 결측 | pickup_community_area 빈 값 | 91,466 | 2.363% | 사전상 시카고 밖 출발이라 예측 범위 밖으로 보고 제외 | 제외 | 유지 |
| 하차 구역 결측 | dropoff_community_area 빈 값 | 293,019 | 7.570% | 시카고 밖 하차라 하차 구역 기준 집계 불가 | 유지 | 제외 |
| taxi_id 결측 | taxi_id 빈 값 | 3 | 0.000% | 차량 연결 불가 | 유지 | 제외 |
| 종료 시각 결측 | trip_end_timestamp 빈 값 | 147 | 0.004% | 하차 시각이 없어 경과시간 계산 불가 | 유지 | 제외 |
| 종료 < 시작 (범위 밖 값) | 종료 시각이 시작보다 앞섬 | 7 | 0.000% | 기록을 믿기 어려워 두 용도 모두 제외 | 제외 | 제외 |
| 운행 시간 0 이하 또는 결측 (범위 밖 값) | trip_seconds ≤ 0 또는 빈 값 | 43,722 | 1.130% | 거리도 0이면 아래 행으로 제외, 거리가 있으면 유지 | 일부 | 일부 |
| 실운행 아님 추정 | trip_seconds ≤ 0(빈 값) 그리고 trip_miles = 0(빈 값) | 41,140 | 1.063% | 취소나 시험 기록으로 보고 제외 | 제외 | 제외 |
| 긴 운행 | trip_seconds > 10,800 (3시간) | 2,880 | 0.074% | 시작 시각과 구역은 유효해 표시만 하고 유지 | 유지 | 유지 |
| 거리 이상 (범위 밖 값) | trip_miles 빈 값, > 100, 또는 평균 속도 > 80 mph (최대 2,817.98마일) | 1,375 | 0.036% | 분석에 쓰지 않는 열이라 유지 | 유지 | 유지 |
| 요금 이상 (범위 밖 값) | fare 빈 값, ≤ 0, 또는 > 500 (최대 $9,000) | 19,598 | 0.506% | 분석에 쓰지 않는 열이라 유지 | 유지 | 유지 |
| 같은 택시 운행 겹침 | 다음 승차 시작 < 이번 하차 | 35,032 | 0.905% | 그 경과시간을 제외 | 유지 | 제외 |
| 긴 공백(근무 종료 추정) | 하차 후 다음 승차까지 > 180분 | 522,685 | 13.503% | 대기가 아니라 휴무로 보고 제외 (아래 상한 근거) | 유지 | 제외 |
| 다음 운행 없음 | 택시의 기간 내 마지막 운행 | 3,003 | 0.078% | 경과시간 정의 불가 | 유지 | 제외 |
| 시각 15분 반올림 | 시작·종료 시각 모두 15분 배수(위반 0행) | 3,870,825 | 100% | 처리 불가 한계. 실제 시각과 최대 ±7.5분 차이라 구간 경계 근처 승차가 이웃 구간으로 옮겨질 수 있다. 짧은 운행은 종료=시작(23.5%), 경과시간 0분이 많다(q0.25 = 0분). 그래서 구간 길이를 15분보다 긴 30분으로 정했다 | - | - |
| 호출 시각 열 없음 | 열 자체가 없음 | 전체 | 100% | 승객 대기시간 대신 차량 운영지표를 예측한다: 같은 `taxi_id`의 하차 후 다음 승차까지 경과시간(분)을 하차 구역과 하차 시각 구간 기준으로 평균한 값. 이 값은 승객 대기시간으로 해석하지 않는다 | - | - |
| 승차 건수 ≠ 호출 수요 | 취소되거나 배차되지 않은 호출 기록 없음 | 전체 | 100% | 처리 불가 한계. 승차 건수는 실제 호출 수요의 하한이며, 차가 부족한 구역·시간일수록 태우지 못한 호출이 빠져 수요가 더 과소 추정된다. 앱 호출, 길거리 승차의 구분도 없다 | - | - |

구역 번호 1~77 밖 값, 정수가 아닌 구역 값, trip_id 중복, 시작 월 불일치는 점검 결과 0행이었다. 시 공식 고지에 따르면 일부 운행은 보고되지 않았을 수 있어, 승차 건수는 절대 수요보다 구역 간 상대 수요로 해석한다.

### 데이터 사전 열 설명과 실제 값 분포 대조

출처: https://data.cityofchicago.org/Transportation/Taxi-Trips-2024-/ajtu-isnz (Columns 표). 큰 파일이라 받을 때부터 23개 열 중 10개 열만 골랐다(`$select`: trip_id, taxi_id, trip_start_timestamp, trip_end_timestamp, trip_seconds, trip_miles, pickup_community_area, dropoff_community_area, fare, payment_type).

| 열 | 데이터 사전 원문 | 실제 값 분포 | 대조 결과와 처리 |
| --- | --- | --- | --- |
| trip_id | "A unique identifier for the trip." | 결측 0, 중복 0 | 일치 |
| taxi_id | "A unique identifier for the taxi." | 결측 3, 3,004대 | 차량 식별자(기사 아님). 결측 3행은 운영지표에서 제외 |
| trip_start_timestamp | "When the trip started, rounded to the nearest 15 minutes." | 15분 배수 위반 0행, 2026-05-01 00:00 ~ 10-31 23:45 | 일치 |
| trip_end_timestamp | "When the trip ended, rounded to the nearest 15 minutes." | 위반 0행, 결측 147, 종료<시작 7, 종료=시작 23.5% | 결측과 역전은 해당 용도에서 제외 |
| trip_seconds | "Time of the trip in seconds." | 0 이하 43,128(1.1%), 결측 594, 최대 85,968초 | 사전에 없는 0초 운행 존재. 거리도 0이면 실운행 아님으로 제외 |
| trip_miles | "Distance of the trip in miles." | 0마일 267,724(6.9%), 최대 2,817.98 | 분석에 쓰지 않아 유지, 실운행 판정에만 사용 |
| pickup_community_area | "The Community Area where the trip began. This column will be blank for locations outside Chicago." | 결측 91,466(2.4%), 값 1~77 | 결측은 시 경계 밖 출발. 예측 범위 밖이라 제외 |
| dropoff_community_area | "The Community Area where the trip ended. This column will be blank for locations outside Chicago." | 결측 293,019(7.6%), 값 1~77 | 시 경계 밖 하차. 운영지표에서 제외 |

사전은 "시카고 밖이면 빈 값"이라고만 적고 빈 값이 그 경우뿐이라고는 하지 않으므로, 다른 이유의 결측이 섞였을 가능성은 남는다. 인구조사 구역 열은 사전에 "For privacy, this Census Tract is not shown for some trips."라고 적혀 있어 공간 단위로 쓰지 않았다.

### 운영지표 공백 상한 180분의 근거

- 위쪽 한계: 시카고 조례 9-112-250조는 택시 기사가 12시간 리스 전 또는 12시간 연속 운행 뒤 최소 8시간 연속 휴식하도록 정한다. 상한 없이 계산한 공백 분포는 420~480분에서 바닥을 찍고 다시 늘어(720분 이상 8.18%) 밤샘 휴식 봉우리와 대기 봉우리 사이의 골이 8시간 직전에 있다. 단 `taxi_id`는 차량 단위라 교대 운행이 있으면 차량 공백이 곧 기사 휴식은 아니어서, 조례는 바깥 한계로만 쓴다.
  > 9-112-250 (b) Furthermore, licensees must implement processes to ensure that chauffeurs rest or refrain from operating a taxicab for a period of 8 consecutive hours prior to the start of a 12 hour lease.
  > (출처: https://codelibrary.amlegal.com/codes/chicago/latest/chicago_il/0-0-0-2648500)
- 아래쪽 한계: 120분에서 자르면 오헤어(76) 하차 공백의 23.7%, 도심(8, 32)은 13.5%가 잘려 공항만 1.75배 더 잘린다. 180분에서는 12.6% 대 10.4%(1.2배)로 쏠림이 대부분 사라진다.
- 180분은 이 쏠림을 없애는 가장 짧은 값이다. 예측 대상이 평균이라 긴 꼬리(3~7시간 공백, 야간 근무 종료)를 넣으면 평균이 크게 흔들린다.
- 한계: 근무 상태 표시가 없어 대기와 휴식을 완벽히 가를 수 없다. 공백은 하차 구역 기준이라, 도심에서 내린 뒤 공항 대기장으로 빈 차로 이동해 기다린 시간은 도심 공백으로 잡힌다.

운영지표 경과시간 분위수(분): q0.25 = 0, q0.5 = 15, q0.75 = 45, q0.9 = 90, q0.99 = 165.

## 4. 공간 단위와 시간 구간

**구역 매핑: 승차 커뮤니티 구역 번호(`pickup_community_area`)를 그대로 쓴다.** 이 데이터는 구역 번호 열과 위도·경도 열을 함께 제공하지만 하나만 쓴다.

<!-- 초안: 이전 블록 대화에서 정한 근거를 옮겨 적은 문장이다. 제출 전 본인 말로 다듬고 이 주석을 지운다. -->
이유: 데이터에는 승차 커뮤니티 구역 번호와 승차 위도·경도 열이 함께 있다. 위도·경도는 실제 승차 지점이 아니라 인구조사 구역의 중심점이고, 인구조사 구역이 숨겨진 운행은 커뮤니티 구역의 중심점이다. 그래서 H3 격자로 나눠도 한 구역의 승차가 한 육각형에 몰릴 뿐 해상도가 늘지 않는다(`h3.latlng_to_cell`을 쓸 이유가 없음). 더 촘촘한 인구조사 구역은 사생활 보호로 일부 숨겨져 있어(전체 기간 약 55%) 공간 단위로 쓰면 승차 절반이 빠진다. 반면 구역 번호는 승차 결측이 2.4%뿐이고 그마저 시카고 밖 출발이며, 인센티브를 지급할 행정 구역과 그대로 대응한다. 그래서 구역 번호를 택했고, 위도·경도 열은 처음부터 받지 않았다.

**시간 구간: 30분. 대상 구역: 승차 상위 20개 커뮤니티 구역.** 실행 `python module1_preprocessing/interval_stats.py` → `data/zone_interval_stats.csv`, `python module1_preprocessing/resolution_check.py`.

구간 길이별 구역당 승차 건수 분포 (77개 구역, 빈 칸 0 채움)

| 구간 | 격자 칸 | 0건 구간 비율 | 구역별 0건 비율 중앙값 | 0건 ≥ 50% 구역 | 칸당 평균 승차 | 운영지표 빈 칸 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 15분 | 1,360,128 | 68.0% | 78.8% | 60 | 2.75 | 67.4% |
| 30분 | 680,064 | 56.9% | 63.8% | 49 | 5.50 | 55.9% |
| 60분 | 340,032 | 44.0% | 44.5% | 34 | 11.01 | 43.0% |

승차 상위 K개 구역만 쓸 때 (0건 구간 비율, 15 / 30 / 60분)

| 상위 K | 승차 비중 | 0건 구간 비율 | 운영지표 빈 칸 | 학습 행(30분) |
| ---: | ---: | --- | --- | ---: |
| 10 | 88.1% | 9.9 / 5.6 / 2.8% | 12.9 / 7.2 / 3.3% | 88,320 |
| 20 | 93.8% | 27.5 / 17.6 / 10.3% | 29.2 / 18.7 / 10.9% | 176,640 |
| 30 | 96.5% | 39.1 / 26.6 / 16.2% | 39.2 / 26.5 / 16.2% | 264,960 |
| 77 | 100% | 68.0 / 56.9 / 44.0% | 67.4 / 55.9 / 43.0% | 680,064 |

15분 대 30분 (상위 20개 구역, 2026-09, 1주 전 seasonal naive, 테스트 기간 10월은 사용하지 않음)

| 항목 | 15분 | 30분 |
| --- | ---: | ---: |
| 승차 WAPE | 34.5% | 28.9% |
| 운영지표 비교 가능 칸 | 57.7% | 71.1% |
| 운영지표 칸 중 관측 1~2개뿐 | 40.1% | 29.2% |
| 운영지표 WAPE | 60.5% | 53.5% |

<!-- 초안: 이전 블록 대화에서 정한 근거를 옮겨 적은 문장이다. 제출 전 본인 말로 다듬고 이 주석을 지운다. -->
선정 근거: 77개 구역을 모두 쓰면 30분 구간에서도 0건이 56.9%이고 구역 49개가 절반 넘게 0건이라, 하위 구역은 사실상 0을 맞히는 문제가 된다. 승차 상위 20개 구역은 승차의 93.8%를 차지하고, 21위부터는 15분 구간 0건 비율이 50%를 넘기 시작해 20개에서 끊었다.

15분과 30분 중에서는 두 가지를 봤다. 첫째, 시각이 15분 단위로 반올림되어 있어 15분 칸은 실제로 앞뒤 7.5분씩 섞인 값이다. 30분 값은 15분 두 칸의 합이라 총량 정보는 잃지 않고, 잃는 것은 30분 안의 앞뒤 차이뿐이다. 둘째, 9월(검증 기간, 테스트 기간 10월은 쓰지 않음)을 1주 전 값으로 예측해 보니 30분의 승차 WAPE가 28.9%(15분은 34.5%)였다. 운영지표를 비교할 수 있는 칸은 71.1%(15분은 57.7%)여서 두 번째 예측 대상인 운영지표에서 차이가 특히 컸다. 즉 30분 안의 앞뒤 차이는 대부분 예측할 수 없는 흔들림이었다.

30분 × 상위 20개에서는 0건 17.6%, 운영지표 빈 칸 18.7%로 두 대상 모두 80%가 넘는 칸을 쓸 수 있고, 학습 격자는 176,640행이라 시공간 딥러닝 모델까지 내 노트북에서 학습할 수 있는 규모다. 또 30분은 기사가 인센티브 공지를 보고 옆 구역으로 이동해 손님을 받을 시간이 들어가는 길이라 배분 결정 단위로도 맞다. 60분은 0건이 더 낮지만(상위 20개 10.3%) 배분이 하루 24번으로 거칠어지고 한 시간 안에서도 수급이 크게 바뀌어 고르지 않았다.

상위 20개 구역(승차 순위순): 8, 76, 32, 28, 6, 33, 7, 56, 3, 24, 77, 41, 35, 22, 38, 2, 1, 39, 43, 4. 목록은 코드가 `data/zone_interval_stats.csv`의 `순위` 1~20에서 읽는다.

한계: 하위 57개 구역(승차 6.2%)은 예측과 배분 대상이 아니다. 상위 20개만 쓰면 이웃 구역 표가 듬성해진다(시공간 모델).

## 5. 처리 이력

| 단계 | 명령 | 입력 → 출력 | 행 수 |
| --- | --- | --- | ---: |
| 1. 내려받기 | `python module1_preprocessing/download.py` | Socrata API → `data/raw/trips_2026-05.csv` ~ `10.csv` (저장소 제외) | 3,870,825 (월별 서버 행 수와 일치) |
| 2. 원시 점검 | `python module1_preprocessing/profile_raw.py` | 원시 CSV → 열별 결측·범위 출력 | - |
| 3. 결함 처리 | `python module1_preprocessing/clean.py --max-idle-min 180` | 원시 CSV → `data/defect_log.csv`, `data/interim/trips_clean.parquet`, `idle_gaps.parquet` (parquet은 저장소 제외) | 승차용 3,743,175 (제외 127,650) / 경과시간 3,058,012 |
| 4. 공간·시간 단위 선정 | `python module1_preprocessing/interval_stats.py`, `resolution_check.py` | 정제 기록 → `data/zone_interval_stats.csv` | 77 |
| 5. 표 생성 | `python module1_preprocessing/build_table.py` | 정제 기록 → `data/demand_table.csv`, `data/idle_table.csv` | 176,640 / 143,672 |

행 수 대조
- 원시 3,870,825 = 승차용 3,743,175 + 제외 127,650 (시작 구역 결측 ∪ 실운행 아님 ∪ 종료<시작)
- 승차 건수: 승차용 3,743,175 − 상위 20개 밖 구역 233,269 = 3,509,906 = `demand_table.csv`의 승차 건수 합계
- 운영지표: 경과시간 3,058,012 − 상위 20개 밖 하차 구역 266,562 = 2,791,450 = `idle_table.csv`의 경과시간 수 합계

## 6. 산출 표

| 파일 | 열 | 행 | 빈 칸 처리 |
| --- | --- | ---: | --- |
| `data/demand_table.csv` | 구역, 구간 시작 시각, 승차 건수 | 176,640 (20구역 × 8,832구간, 2026-05-01 00:00 ~ 10-31 23:30) | 승차가 없던 칸은 0으로 채움(0건 17.6%, 칸당 평균 19.87, 최대 309) |
| `data/idle_table.csv` | 구역, 구간 시작 시각, 운영지표 평균(분), 경과시간 수 | 143,672 (관측 있는 칸만) | 하차가 없던 칸은 평균을 정의할 수 없어 행을 만들지 않음(빈 칸 18.7%) |

구간 시작 시각은 시카고 현지 시각(데이터 원본 그대로), 형식 `YYYY-MM-DD HH:MM:SS`, 인코딩 utf-8-sig.

## 7. 외부 변수

<!-- 사용 방법
  (1) "## 7. 외부 변수" 아래 전체를 docs/data_card.md 7절의 "<블록 7에서 작성>" 자리에 붙인다.
  (2) "## 예측 리포트용" 아래 두 표는 블록 13에서 docs/forecast_report.md 에 옮긴다.
  "초안" 표시가 있는 문단은 과제 규칙상 본인 말로 다시 쓰고, <!-- 주석은 제출 전에 모두 지운다.
-->

달력 변수 외에 **날씨**와 **행사**를 결합했다. 교통량, 구역 소득, 상업지구 여부, 우버·리프트 운행은 결합하지 않았다(아래 7.3).

### 7.1 날씨 (Open-Meteo Historical Weather API)

| 항목 | 내용 |
| --- | --- |
| 출처 URL | https://open-meteo.com/en/docs/historical-weather-api (요청: `archive-api.open-meteo.com/v1/archive`, 위도 41.8837, 경도 -87.6325, 2026-05-01 ~ 2026-10-31, `timezone=America/Chicago`) |
| 이용 조건 | https://open-meteo.com/en/licence |
| 이용 조건 원문 | 표 아래 "날씨 이용 조건 원문" 인용 |
| 이용 조건 확인 결과 | CC BY 4.0이라 교육 목적 사용과 가공(30분 구간에 맞춰 붙이기, 3시간 합계 계산)이 허용된다. 조건은 출처 표기, 라이선스 링크, 변경 사실 표기이므로 이 절과 README에 출처와 변경 내용을 적는다. 받은 표(`data/weather_hourly.csv`, 152 KB)는 같은 조건으로 저장소에 올린다. |
| 받은 날짜 | <data/weather_download_log.csv 의 받은 시각> |
| 기간·크기 | 2026-05-01 00:00 ~ 10-31 23:00, 1시간 단위 4,416행(기대 4,416, 중복 0, 빠진 시각 0, 결측 0) |
| 공간 해상도 | 한 지점. 응답 격자점은 위도 41.8629, 경도 -87.6488(고도 234 m). 모델 격자는 약 9~25 km(ECMWF IFS, ERA5 혼합) |
| 값 | 기온 2.0 ~ 35.8 °C(평균 19.9), 강수 있는 시간 17.9%, 1 mm 이상 5.2%, 최대 10.8 mm/시간, 강설 0시간 |
| 알려진 한계 | 관측소 값이 아니라 재분석·모델 값이다. 한 지점 값을 20개 구역에 똑같이 붙여 구역별 국지 강수 차이(예: 76번 오헤어와 루프)를 반영하지 못한다. 강설이 없는 기간이라 눈의 효과는 학습할 수 없다. |

#### 날씨 이용 조건 원문

<!-- licence 페이지 전체가 아니라 API 데이터의 라이선스와 출처 표기 조건을 말하는 문단만 옮긴다.
     2절 택시 이용 조건 원문과 같은 방식(> 인용 블록, 끝에 출처 URL과 확인한 날짜). -->

> API data are offered under Attribution 4.0 International (CC BY 4.0) You are free to share: copy and redistribute the material in any medium or format and adapt: remix, transform, and build upon the material.
> 
> Attribution: You must give appropriate credit, provide a link to the licence, and indicate if changes were made. You may do so in any reasonable manner, but not in any way that suggests the licensor endorses you or your use.

출처: https://open-meteo.com/en/licence (2026-12-12 확인)

**구역·구간에 맞춘 방법:** 구간 시작 시각 t의 정시 내림 값(t=14:30이면 14:00 행)을 붙인다. 강수량은 표시 시각 직전 1시간 합계라서 t 이전에 끝난 값이다. 기온은 그 정시의 순간값이다. 모든 구역에 같은 값을 쓴다.

### 7.2 행사 (직접 작성한 행사일 표)

| 항목 | 내용 |
| --- | --- |
| 행사 선정 출처 | Chicago Park District - Outdoor Event Permits, https://data.cityofchicago.org/d/pk66-w54g (143,319행, 2012-01-07 ~ 2027-11-05, 행 갱신 2026-12-07) |
| 이용 조건 | 포털 라이선스 칸 "See Terms of Use", 출처 표기 "Chicago Park District". 택시 데이터와 같은 시카고 데이터 포털 이용 약관(2절 원문)을 따른다. |
| 날짜 출처 | 행사마다 공식 발표·지역 뉴스 URL(`data/event_days.csv` 의 `날짜 출처` 열). 날짜와 시각이라는 사실만 옮겼고 기사 본문은 옮기지 않았다. |
| 이용 조건 확인 결과 | 허가 데이터는 택시 데이터와 같은 약관이라 같은 범위(교육 목적 사용·가공, 원시 기록은 저장소에 올리지 않음)로 쓴다. 원시 허가 기록(`data/raw/park_permits.csv`, 29 MB)은 올리지 않고, 직접 만든 행사일 표 8행만 올린다. |
| 받은 날짜 | 2026-12-12 |
| 결과 표 | `data/event_days.csv` 8행 (행사, 종류, 시작·끝 날짜, 시작·끝 시각, 구역, 날짜 출처) |

<!-- 초안: 블록 7 토의 내용을 정리한 문단. 제출 전에 본인 말투로 다듬고 이 주석을 지울 것 -->

**행사를 제외하지 않고 변수로 넣은 이유**
처음에는 행사가 있던 날을 이상치로 보고 학습에서 빼는 방법도 생각했다. 하지만 인센티브가 가장 필요한 때는 특정 날짜, 특정 구간에 수요가 몰리는 바로 그 날이다. 행사일을 빼면 모델은 급증을 본 적이 없어서 그 날 수요를 낮게 예측하고, 배분이 필요한 구역을 놓친다. 테스트 기간에서 빼면 어려운 날을 골라 낸 셈이 되어 오차가 실제보다 좋게 나온다. 게다가 행사일을 빼려고 해도 언제가 행사일인지는 알아야 하므로, 그 정보를 변수로 넣어 모델이 직접 학습하게 했다.

**허가 날짜를 그대로 쓰지 않은 이유**
공원 허가 기간에는 설치와 철거 기간이 들어 있어 실제 행사일보다 훨씬 길다(롤라팔루자 허가 7/15~8/9, 실제 7/30~8/2; 마라톤 허가 9/24~10/16, 실제 10/11). 설치·철거 기간에 업체 관계자들이 택시를 많이 탄다면 허가 날짜를 그대로 써도 되고, 그렇지 않다면 실제 행사일만 표시해야 한다고 보았다. 그래서 32·33번 구역의 일별 승차를 허가가 없는 같은 요일 중앙값과 비교했다(`module2_prediction/event_days_check.py`). 설치 기간의 비율은 0.82~1.07로 평소와 비슷했고, 실제 행사일에만 올라갔다(롤라팔루자 32번 1.07 → 1.38). 관계자 이동은 관객 수에 비해 너무 작아 승차 건수에 드러나지 않는다고 판단했다. 허가 데이터는 어떤 행사가 있었는지 고르는 데만 쓰고, 날짜와 시각은 공식 발표와 지역 뉴스로 확인했다.

**행사를 축제와 도로 통제로 나눈 이유**
같은 비교에서 마라톤 당일(10/11)은 32번 0.80, 33번 0.54로 오히려 승차가 줄었다. 코스 도로가 06:00~16:00 통제되어 택시가 구역 안으로 들어가거나 손님을 태우기 어려웠기 때문으로 본다. 인파가 모이는 축제는 수요를 올리고 도로를 막는 경주는 수요를 내리므로, "행사 있음" 하나로 묶으면 두 효과가 서로 지워진다. 그래서 축제와 도로 통제를 다른 변수로 두었다. 퍼레이드는 도로를 막으면서 수십만 명이 모이므로 두 변수를 모두 1로 둔다.

**구역·구간에 맞춘 방법:** `축제_당일`, `도로통제_당일`은 표의 구역에서 행사 날짜의 48개 구간 전체를 1로 둔다. 시각이 확인되지 않은 행사가 있어 일 단위로 맞췄다. `행사_종료후2시간`은 끝 시각이 확인된 행사(롤라팔루자 22:00, 트라이애슬론 12:00, 마라톤 16:00)가 끝난 뒤 2시간 구간을 1로 둔다. 행사 일정은 미리 공개되므로 예측 시점에 알 수 있다.

**한계:** 공원 밖 행사(리글리 필드·유나이티드 센터 경기, 맥코믹 플레이스 전시회)는 빠졌다. 10/5~10/10 33번 구역 승차 급증(비율 1.21~1.84)은 이 표로 설명되지 않는다. 도로 통제형 행사는 학습 기간에 트라이애슬론 1건뿐이고 마라톤은 테스트 기간에 있어서, 모델이 마라톤의 수요 감소를 학습하기 어렵다.

### 7.3 결합하지 않은 외부 요인

<!-- 초안: 블록 7 토의 내용을 정리한 표. 제출 전에 본인 말투로 다듬고 이 주석을 지울 것 -->

| 요인 | 결합하지 않은 이유 |
| --- | --- |
| 교통량(Traffic Tracker 혼잡도) | 교통이 혼잡할수록 승객은 막히는 택시보다 정시에 움직이는 지하철 같은 수단을 고를 것이다. 그러면 혼잡도는 택시 수요가 늘어나는 쪽을 알려 주지 못해서, 택시를 재배치하는 판단에는 의미가 없다고 보았다. 혼잡도의 지역 단위도 커뮤니티 구역과 달라 매핑표를 따로 만들어야 한다. |
| 고소득 주거지, 출퇴근 상업지구 | 택시를 자주 타는 고소득 주거지나 출퇴근 때 수요가 몰리는 상업지구는 시간에 따라 바뀌지 않는 구역 고유의 특성이다. 구역이 20개뿐이라 이런 값은 `구역` 변수와 같은 정보가 된다. 출퇴근 몰림은 `구역`, `하루 중 구간`, `요일`과 1일·1주 시차 변수가 이미 담고 있다. 고정 특성은 학습에 없던 새 구역을 예측할 때 쓸모가 있는데, 이번에는 같은 20개 구역만 예측한다. 그래서 변수로 넣지 않고, 오차가 큰 구역의 이유를 해석하는 근거로 쓴다. |
| 우버·리프트 운행(TNP Trips) | 우버 같은 서비스가 택시보다 활발한 구역은 시간에 따라 달라질 수 있어서 검토했다. 같은 포털, 같은 약관이라 이용 조건은 문제가 없다. 하지만 예측 시점에는 그 구간의 우버 건수를 모르니 직전 구간 값만 쓸 수 있다. 우버와 택시는 행사, 날씨, 출퇴근 같은 같은 이유로 함께 움직여서 택시 시차 변수에 더해지는 정보가 작을 것으로 보았다. 택시보다 몇 배 많은 기록을 내려받는 데 몇 시간이 걸려 마감 일정 안에 끝낼 수 없다는 점도 고려했다. |
| SNS(인스타그램·페이스북·X) 행사 게시물 | 행사 날짜와 시간을 더 찾으려고 검토했지만, 로그인 없이는 볼 수 없고 약관에서 자동 수집을 막고 있어 이용 조건을 확인할 수 없다. 행사 공식 계정이 올리는 내용은 공식 발표와 지역 뉴스로 같은 날짜를 확인했다. |

## 예측 리포트용

### 변수 표

예측 시점은 구간 시작 시각 t이고, 예측 대상은 [t, t+30분) 구간 하나의 승차 건수와 운영지표다. 모든 시차 변수는 구역별로 시간순 정렬 후 한 칸 이상 민(shift) 값에서 만든다.

| 변수 | 만든 방법 | 예측 시점에 쓸 수 있는 이유 |
| --- | --- | --- |
| 구역 | 커뮤니티 구역 번호(20개) | 고정값 |
| 하루 중 구간 | 시×2 + 분÷30 (0~47) | t의 달력 정보 |
| 요일, 주말 | t의 요일(월=0), 토·일이면 1 | t의 달력 정보 |
| 공휴일 | `holidays.US(subdiv="IL")`에 있는 날이면 1 (기간 안 6일: 5/25, 6/19, 7/3, 7/4, 9/7, 10/12) | 미리 정해진 달력 |
| 승차_lag1, lag2 | 30분·1시간 전 구간의 승차 건수 | t 이전에 끝난 구간의 관측값 |
| 승차_lag48(1일), lag336(1주) | 하루·1주 전 같은 시각 구간의 승차 건수 | 같은 이유. lag336은 seasonal naive 예측값과 같다 |
| 승차_이동평균3, 이동평균48 | shift(1) 뒤 직전 3구간(1.5시간)·48구간(1일) 평균 | t 직전 구간까지만 평균 |
| 운영_lag1, lag48, lag336 | 직전·1일 전·1주 전 구간의 운영지표 평균(관측 없으면 결측) | t 이전 구간의 관측값 |
| 운영_이동평균48 | shift(1) 뒤 직전 48구간 중 관측 있는 칸 평균 | t 직전 구간까지만 평균 |
| 기온_직전정시 | t를 정시로 내린 시각의 기온 | t 이전(또는 같은) 정시의 값 |
| 강수_직전1시간, 직전3시간 | 그 정시까지 1시간·3시간 강수 합 | t 이전에 끝난 시간의 합계 |
| 축제_당일, 도로통제_당일 | 행사일 표의 구역·날짜면 1 | 행사 일정은 미리 공개됨 |
| 행사_종료후2시간 | 공개된 끝 시각부터 2시간 안 구간이면 1 | 같은 이유 |

결측: 승차 lag48 0.5%, lag336 3.8%(첫 1주), 운영 lag 18.7~21.7%(하차가 없던 칸). 운영지표 결측은 채우지 않고 XGBoost의 결측 처리에 맡긴다.

누수 검사: 10/1 00:00 이후 관측값(승차·운영지표·날씨)을 99999로 바꾸고 변수를 다시 만들었을 때, 10/1 00:00까지 146,900행 × 21개 변수 중 바뀐 칸 0개(통과). 10/1 00:30 행의 승차_lag1만 99999가 되어, 테스트 기간에도 직전 구간 관측값까지만 쓰는 것을 확인했다.

### 기간 표 (구역 20개, 구간 30분)

| 기간 | 시작 | 끝(마지막 구간 시작) | 일수 | 행 수 | 승차 합계 | 0건 비율 | 운영지표 관측 행 | 공휴일 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 준비(제외) | 2026-05-01 00:00 | 2026-05-07 23:30 | 7 | 6,720 | 148,216 | 17.3% | 5,494 | 0 |
| 학습 | 2026-05-08 00:00 | 2026-08-31 23:30 | 116 | 111,360 | 2,264,246 | 17.3% | 91,256 | 4 |
| 검증 | 2026-09-01 00:00 | 2026-09-30 23:30 | 30 | 28,800 | 539,268 | 18.6% | 22,975 | 1 |
| 테스트 | 2026-10-01 00:00 | 2026-10-31 23:30 | 31 | 29,760 | 558,176 | 17.9% | 23,947 | 1 |

첫 1주는 lag336(1주 전 값)이 없어 학습에서 뺐다. 그래서 모든 기간에서 seasonal naive와 트리 모델을 같은 행으로 비교한다. 정규화 통계(CNN-LSTM용)는 학습 기간에서만 계산한다.

행사 변수가 1인 행: 축제_당일 1,104행(학습 912, 검증 192), 도로통제_당일 240행(학습 144, 테스트 96), 행사_종료후2시간 28행(학습 20, 테스트 8). 축제_당일 행의 평균 승차는 60.4로 나머지 19.6보다 높다. 하지만 축제가 대부분 원래 승차가 많은 32번 구역에서 열려서 이 차이가 모두 행사 효과는 아니다.

