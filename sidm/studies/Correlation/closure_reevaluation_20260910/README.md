# Correlation closure 재평가 — 2026-09-10

07의 64개 eligible 평면에 2mu2e pixel hits × lost hits를 추가한 65개를 재평가했다.
각 채널 90개 signal benchmark를 사용했다. 노트북은 수정하지 않았다.

## 방법과 한계

- N_eff 컷은 없다. corrected axis/flow 처리와 각 축 최대 19개의 coarse threshold를 사용했다.
- A 방향은 평면별 reference cut에서 benchmark별 weighted S/B 중앙값이 가장 큰 사분면으로 고정했다.
  Reference: isolation 0.25(EGM isolation 0.1), badness/fail/lost hits 1, pixel hits 3,
  energy ratio 1, hadronic fraction 0.1, pT 100 GeV, mass 200 GeV, |delta phi| pi/2.
  가장 가까운 저장된 경계를 사용했다. 모든 방향 및 실제 reference 값은 fixed_directions.csv에 있다.
- 전체 MC |kappa-1|, sigma(kappa), 같은 방향 3x3 이웃의 |kappa-1|, 성분별 closure,
  signal 효율 median/q10, background 효율을 비교했다. 이웃은 coarse-grid 이웃이다.
- 탐색용 score = sqrt(signal median * signal q10)/sqrt(background efficiency)
  / [1 + correlation_score + |kappa-1| + sigma(kappa) + neighbor deviation q90 + component deviation].
  Component deviation은 유효한 성분의 |kappa-1|을 양의 A 수율로 가중한 값이다.
  미정의 성분은 이 요약에 포함되지 않으므로 반드시 상세 component 표를 함께 봐야 한다.
- 대안 WP 표는 score 최고점, |kappa-1|<=0.2 & sigma<=0.5, <=0.1 & sigma<=0.3,
  또는 signal median>=0.5 & q10>=0.05인 영역의 최소 risk를 각각 기록했다.
  최소 유효 이웃 비율 0.5를 적용했다. 이는 N_eff 컷이 아니다.
- Top 3는 단일 score 순위가 아니라 주변 안정성·정보 중복·component 약점까지 고려한 후속 검토 shortlist다.
  표의 WP는 예시이며 final WP가 아니다. Data는 score 또는 WP 탐색에 사용하지 않았고 사후 대조했다.
- 같은 MC에서 WP 탐색과 closure 평가를 했으므로 독립 검증은 아니다.
- |delta phi|는 pair-level 변수다. 두 축이 각각 다른 한 LJ만을 대표해야 한다는 조건을 엄격히 적용하면
  해당 후보들은 별도의 event-level 연구 후보로 분리해야 한다. 생산 helper 부재로 pair 선택의 세부 정의는 추가 확인이 필요하다.
- 모든 성분 및 Data에서 closure가 검증된 3개씩을 발견한 것은 아니다. 특히 4mu 3위는 비교용 예비 후보다.
- badness cut 2 또는 3은 nominal displacement pass(badness<=0)보다 느슨하다.

## 주요 해석

2mu2e: mu isolation × |delta phi|가 closure/retention 절충에서 유력하다.
최대 badness × 상대 isolation은 새로운 partner 후보이며 signal q10 효율은 낮아진다.
nominal iso×iso는 유용한 기준이지만 DY 및 Data의 비폐쇄가 남는다.

4mu: 최대 isolation × |delta phi|를 먼저 검토하되 TTJets 비폐쇄와 Data 편차를 명시해야 한다.
최대 isolation × 상대 badness는 유지할 가치가 있으나 느슨한 WP에서만 개선되고 일부 성분이 미정의다.
leading isolation × |delta phi|는 1위의 ordering 비교용 예비 후보로, 두 성분 closure가 미정의다.

기존 2mu2e fixed-role iso×EGM badness는 대표 WP (0.05,1)에서 MC kappa~0.951이지만
Data~1.962, signal q10~0.037이다. MC 한 점의 closure만 보고 우선순위를 높이면 안 된다.
