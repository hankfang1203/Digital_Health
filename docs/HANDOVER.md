# ABI→AKI 專案交接文件（Handover）

專案根目錄：`.`（下稱 ROOT）。本文所有路徑皆相對於 ROOT，除非另外註明。

本文件只含彙總數字（MIMIC-IV DUA）：不含 stay_id／subject_id／hadm_id、個別病人資料列，也不含個別 SHAP 範例。

---

公開版說明：以下為 2026-11-26 的文件快照；`artifacts/` 中的來源證據只在授權環境保留，不隨此倉庫散布。動態工作狀態不是即時監控。

## 0. 文件資訊

- 日期：2026-11-26
- 適用版本：feature_schema_version 5（v5）。前處理目錄 `artifacts/mimic_v5_preprocessed_20261126`，主分析 run `artifacts/runs_20261126/primary_v5`。
- 狀態摘要：
  - **Cohort**：分析對象 1,990 人，其中 AKI 1,224 人（61.5%），非 AKI 766 人（來源：`artifacts/mimic_v5_preprocessed_20261126/flowchart.json`、`outcome/table1.md`）。
  - **選中的模型**：Advanced LR（依 validation AP 0.809 選出）。測試集 AUROC 0.670（95% CI 0.619–0.721），AP 0.769（來源：`artifacts/runs_20261126/primary_v5/experiment.json`、`analysis/metrics.csv`、`analysis/test_confidence_intervals.json`）。
  - **探索性 3 層 MLP**：本交接快照未納入；請重新執行後另行記錄，勿將此處當作即時執行狀態。
  - **敏感度分析 S1/S2/S3/G**：目前只有 v4 特徵版本（尚未加入入院體重），**待以 v5 重跑**（見 §9）。

---

## 1. 目標與研究問題

**主要目的**：對成人 ABI 患者（首次 ICU 住院），只用 ICU 0–24 小時、且在第 24 小時前已可取得的資料，預測 **(24h, 168h] 新發 KDIGO AKI**。另比較靜態 Baseline 與「Baseline＋首日動態」Advanced 兩組特徵的增額價值（來源：`docs/PROPOSAL.md` 版本 3.0、`docs/SPEC.md`）。

研究問題（來源：`docs/PROPOSAL.md` 第三節）：
1. **RQ1 資料可用性與事件比例**：有多少患者能判定第 24 小時無既有 AKI？新發 AKI 比例為何？
2. **RQ2 族群差異**：AKI 與非 AKI 在早期人口學、生命徵象、檢驗、神經學資訊上的差異。
3. **RQ3 增額預測價值**：在相同患者切分下，Advanced 是否優於 Baseline？比較 LR／RF／XGBoost 的表現與校準。
4. **RQ4 模型解釋**：特徵重要性（permutation、SHAP）在不同模型與子群間是否一致。

主要假說：首日動態特徵能改善預測。若差異 CI 跨 0，據實報告「未觀察到明確改善」（來源：`docs/PROPOSAL.md`）。

---

## 2. 研究設計

![研究時間軸](figures/study_timeline.png)

*圖：研究時間軸示意圖（`docs/figures/study_timeline.png`，另行製作）。*

### 2.1 時間定義

| 項目 | 定義 |
|---|---|
| 時間起點 | ICU 入住時間 t=0（每位患者自己的去識別化 intime） |
| 特徵觀察期 | 0 ≤ t ≤ 24h，資料須 charttime 在 [0,24h] **且** storetime ≤ 24h |
| 預測時間點（landmark） | t = 24h（第 24 小時屬於觀察／早期 AKI 排除期） |
| 結果期間 | (24h, min(ICU 轉出, 出院, 死亡, 168h)]，只追蹤此次 ICU |
| 主要終點 | 上述期間內首次符合操作型 KDIGO AKI（任何 stage） |

來源：`docs/PROTOCOL.md`（Time and population、Follow-up）、`abi_aki/default_config.json`（`observation_hours`=24、`outcome_end_hours`=168）。

### 2.2 KDIGO 定義與本專案操作規則

**肌酸酐（creatinine，item 50912，mg/dL；µmol/L 除以 88.4）**（來源：`docs/PROTOCOL.md`、`abi_aki/labels.py` `creatinine_stages`）
- 每次量測只和**更早**的樣本比：前 48h 最低值上升 ≥0.3 mg/dL，或前 7 天最低值的比值 ≥1.5 → stage 1。不使用未來的住院最低值。
- Stage 2：比值 ≥2。Stage 3：比值 ≥3，或肌酸酐 ≥4 mg/dL 且有急性上升，或觀察到 RRT。
- ICU 前 7 天內的肌酸酐（以 subject＋時間連結）作為比較參考；沒有時，用 ICU 第 1 天最早一筆（`creatinine_reference_policy=pre_icu_or_first_observation`）。

**尿量（urine output）**（來源：`docs/PROTOCOL.md`、`abi_aki/labels.py` `urine_intervals`／`urine_stages`）
- 使用 MIT-LCP 尿量 item，並扣除同時間的 GU irrigant；淨值為負視為不可評估，不截為 0。
- **第一筆紀錄只當錨點**（收集起點未知）；之後每筆量平均分配到「與前一筆之間」的區間。
- **間隔 >6h 視為未觀察**（`urine_max_gap_hours=6`），絕不當作 0 尿量。
- 視窗：6h 完整覆蓋且 <0.5 mL/kg/h → stage 1；12h <0.5 → stage 2；24h <0.3 或 12h 無尿 → stage 3。
- **體重**：每個 stay 一個固定體重。取 ICU 入住前 **14 天內**最後一筆（chart 入院／每日體重，或 OMR "Weight (Lbs)"）；沒有則用 ICU 7 天內最早一筆（`weight_lookback_days=14`）。
- **結果期的尿量視窗必須完全位於第 24 小時之後**（`uo_outcome_window=after_landmark`），因此最早的尿量結果事件在第 30 小時。尿量條件需依賴 landmark 前尿量者，標為 `excluded_evolving_at_landmark`。

**RRT**：使用透析處置、特定 chart 紀錄／CRRT mode 與 CRRT input 紀錄；只有透析導管不算 AKI。RRT 另外記錄，並視為 stage 3（來源：`docs/PROTOCOL.md`）。

**早期 AKI 排除與追蹤規則**（來源：`docs/PROTOCOL.md`、`docs/SPEC.md`、`abi_aki/default_config.json`、`abi_aki/labels.py` `outcome_observation`）
- 早期 AKI 的搜尋範圍是本次就醫開始（住院或 ED 登記較早者）到第 24 小時（`early_aki_scope=current_encounter`）。
- **只排除「已觀察到」的早期 AKI**（`baseline_requirement=observed_aki_only`）。首日資料不完整本身不排除；能否證明「第 24 小時無 AKI」記錄為 `baseline_confirmed`，供 S3 使用。
- 追蹤到 ICU 轉出（`outcome_followup=icu_discharge`）：**存活轉出且未發生 AKI → 陰性**；**未發生 AKI 即死亡 → censored**（排除）。
- 陰性需「觀察足夠」，否則為 `unknown_outcome`（排除，不當陰性）：
  - ≥1 筆 landmark 後可評估的肌酸酐；
  - 肌酸酐取樣間隔 ≤36h（`creatinine_max_gap_hours=36`）；
  - 追蹤結束前 24h 內有肌酸酐（`creatinine_endpoint_freshness_hours=24`）；
  - 第 2–7 天中，每個有 ≥6h 追蹤的 ICU 日，至少有 1 個完整 6h 尿量視窗（`negative_urine_policy=daily_complete_6h_window`）。
- 這些取樣規則是研究判定假設，**不是 KDIGO 診斷規則**。

### 2.3 已確認 vs 待確認的規則

`docs/PROTOCOL.md` 以 (user) 標示使用者已確認的決定，以 (default) 標示實作時採用的操作預設。

| 規則 | 設定鍵 | 狀態 |
|---|---|---|
| 0–24h 特徵 → (24,168] 新發 AKI | `observation_hours`、`outcome_end_hours` | 使用者已確認 |
| 固定體重：ICU 前 14 天內 | `weight_lookback_days=14` | 使用者已確認（2026-11-24） |
| 只排除已觀察到的早期 AKI | `baseline_requirement=observed_aki_only` | 使用者已確認（2026-11-25） |
| 追蹤到 ICU 轉出；存活轉出為陰性、死亡為 censored | `outcome_followup=icu_discharge` | 使用者已確認（2026-11-25） |
| 尿量區間上限 6h | `urine_max_gap_hours=6` | **操作預設，待確認** |
| 結果期尿量視窗須在第 24 小時之後 | `uo_outcome_window=after_landmark` | **操作預設，待確認** |
| 訓練族群依回溯標籤決定 | `training_baseline=retrospective` | **操作預設，待確認** |

來源：`docs/PROTOCOL.md`、`docs/SPEC.md`、`reports/RESULTS_20261125.md` 第 4 節。

---

## 3. 收案與排除

![v5 收案流程圖](figures/flowchart_v5.png)

*圖：v5 收案流程圖（`docs/figures/flowchart_v5.png`，另行製作）。較嚴格的「confirmed baseline」版本（納入 1,683 人；AKI 978 人）現在改列為敏感度分析 S3。*

下表為同一流程的數字版（圖檔若有誤，以本表為準）。各排除步驟依序扣除。

| 步驟 | 人數 |
|---|---:|
| MIMIC-IV 2.2 所有 ICU stays | 73,181 |
| 每人第一次 ICU | 50,920 |
| 成人（>18 歲） | 50,839 |
| **起點：成人、首次 ICU、有急性 ABI 診斷碼** | **7,580** |
| 排除：本次住院有 ESRD 診斷 | −136 |
| 排除：先前住院有透析依賴／ESRD | −8 |
| 排除：24h 內離開 ICU 或死亡 | −1,428 |
| 排除：第 24 小時前已有 AKI（creatinine/urine/RRT） | −2,422 |
| 排除：無法確認第 24 小時無 AKI（主分析不適用此排除） | −0 |
| 排除：尿量 AKI 視窗跨越第 24 小時 | −65 |
| 排除：第 7 天前死亡且未觀察到 AKI（censored） | −85 |
| 排除：追蹤資料不足，無法判定為非 AKI（unknown） | −1,446 |
| **納入分析** | **1,990** |
| 　AKI | 1,224 |
| 　非 AKI | 766 |

補充（同一來源）：
- 「追蹤資料不足」的原因（一人可有多項，加總大於 1,446）：尿量視窗不足 968、landmark 後無可比較肌酸酐 590、肌酸酐間隔超過上限 143、追蹤結束前無近期肌酸酐 131。
- AKI 首次觸發條件：尿量 966、肌酸酐 258。
- 1,990 人中可證明第 24 小時無 AKI（`baseline_confirmed`）：True 1,683、False 307。
- 非 AKI 者的追蹤終點：ICU／醫院轉出 578、到第 7 天 188。
- 只用第 24 小時前可得資料判定的 eligibility：eligible 1,491、unknown_baseline 495、preexisting_aki 4。

來源：`artifacts/mimic_v5_preprocessed_20261126/flowchart.json`；起點前的三列來自同檔 `upstream`，亦見 `cohort_flow.json`。

**注意：訓練用人數是 1,986，不是 1,990。** 有 4 人回溯標籤為陽性／陰性，但依第 24 小時前已儲存的資料判定為 `preexisting_aki`，因此不在可評分集合內（`training_baseline=retrospective` 只接受 eligible／unknown_baseline）。訓練集分佈為 AKI 1,223、非 AKI 763（來源：`artifacts/mimic_v5_preprocessed_20261126/training_readiness.json`、`abi_aki/readiness.py`）。Table 1 使用 1,990 人，模型使用 1,986 人。

---

## 4. 前處理流程

入口：`preprocess.py` → `abi_aki/prepare.py` `prepare()`。輸出目錄必須是新的（已有 `features.csv` 會報錯）。

1. **SHA256 完整性檢查**（`abi_aki/data_audit.py`）：比對 `SHA256SUMS.txt` 與必要欄位。未通過時寫出 `status.json`、`data_status.json`，跳過後續步驟。
2. **建立 cohort**（`abi_aki/cohort.py`）：每位 subject 先取整個資料庫最早的 ICU stay，再檢查 ABI；年齡 >18；6 個可重疊的 ABI 子型旗標（ICD-9/10）；排除 ESRD 與先前透析依賴；入院前病史只採「本次住院前已出院」的住院。
3. **事件萃取**（`abi_aki/events.py`）：分塊讀取 labevents／chartevents／outputevents／inputevents／procedureevents 與 OMR 體重；單位正規化；尿量 item 扣除 GU irrigant；RRT、藥物（用 `d_items` label 比對）、呼吸器；事件只保留到 168h 與 ICU 轉出。
4. **尿量區間與 KDIGO 分期**（`abi_aki/labels.py`）：第一筆錨點、>6h 間隔視為未觀察、固定體重；肌酸酐只往前比較。
5. **第 24 小時評估**（`labels.py` `landmark_assessment`）：只用第 24 小時前已儲存的資料，判定 eligible／unknown_baseline／preexisting_aki／not_in_icu_at_prediction，寫入 `eligibility.csv`。此結果用於推論旗標，不看未來標籤。
6. **標籤**（`labels.py` `build_labels`）：positive／negative／excluded_preexisting_aki／excluded_evolving_at_landmark／censored_before_prediction／censored_before_horizon／unknown_outcome。
7. **特徵**（`abi_aki/features.py` `build_features`）：見 §5。
8. **輸出**：`cohort.csv`、`features.csv`、`labels.csv`、`eligibility.csv`、`events/`、`cohort_flow.json`、`flowchart.json`、`availability.csv`、`item_mapping.json`、`feature_groups.json`、`training_readiness.json`、`status.json`、`config.json`。

**只改標籤的敏感度分析**：`scripts/relabel.py` 讀取已存的 `events/` 重新計算 labels／flowchart，特徵原樣複製，不需要重新萃取原始資料。可覆寫的只有 label-only 設定鍵（例如 `aki_criteria`、`outcome_min_stage`、`baseline_requirement`、`outcome_design`、`training_baseline`、`urine_max_gap_hours` 等）。

來源：`abi_aki/prepare.py`、`abi_aki/events.py`、`abi_aki/labels.py`、`scripts/relabel.py`、`docs/PROTOCOL.md`。

---

## 5. 特徵：Baseline vs Advanced

| | Baseline | Advanced |
|---|---|---|
| 內容 | 人口學、既往病史與第 24 小時前可得的固定體重 | Baseline ＋ 首日（0–24h）動態特徵 |
| 特徵 | `age`、`gender`、`race`、`admission_weight_kg`（v5 新增）、`history_ckd`、`history_diabetes`、`history_hypertension`、`history_hyperlipidemia`、`has_prior_admission` | 上述 9 項 ＋ 27 個數值 concept × 6 個統計量（162）＋ 7 個其他動態特徵 |
| 候選數 | 9 | 178（9 + 169） |
| 訓練折缺失 >20% 刪除後保留 | 9 | 121 |
| 時間條件 | 體重優先取 ICU 前 14 天內最後一筆，無則取 ICU 0–24h 最早一筆；須在第 24 小時前已儲存 | charttime 在 0–24h 且 storetime ≤ 24h |
| 刻意不放入 | ABI 子型旗標與本次住院診斷碼（第 24 小時時尚不可知）、身高 | 同左 |

**6 個統計量**：`mean`、`min`、`max`、`last`、`std`（母體 SD）、`slope`（每小時線性斜率；需 ≥2 個不同時間點）。

**27 個數值 concept（依類別）**

| 類別 | Concepts |
|---|---|
| 生命徵象 | `heart_rate`、`sbp`、`dbp`、`map`、`resp_rate`、`spo2`、`temperature` |
| 神經學 | `gcs_eye`、`gcs_verbal`、`gcs_motor`（不另造 GCS 總分）、`icp` |
| 腎功能／電解質 | `creatinine`、`bun`、`sodium`、`potassium`、`bicarbonate` |
| 一般檢驗 | `glucose`、`lactate`、`hemoglobin`、`platelets`、`wbc`、`bilirubin` |
| 肌肉損傷／尿蛋白 | `ck`、`myoglobin`、`proteinuria`（只取數值） |
| 體型 | `weight`、`height` |

**7 個其他動態特徵**：`urine_ml`（0–24h 有效區間內尿量）、`urine_covered_hours`（有效尿量區間覆蓋時數）、`fluid_completed_ml`（0–24h 內開始且結束的輸入量，不是總輸液量）、`vasopressor_use`、`ventilation_documented`、`mannitol_use`、`hypertonic_saline_use`。

**因缺失 >20% 被刪除的 concept**
- 整個 concept 全部刪除（8 個）：`bilirubin`（69.2%）、`ck`（67.7%）、`height`（99.3%）、`icp`（88.3%）、`lactate`（60.8%）、`myoglobin`（100.0%）、`proteinuria`（92.5%）、`weight`（64.4%，ICU 內時間序列體重；入院固定體重另以 `admission_weight_kg` 保留在 Baseline）。括號內為 mean 的缺失比例。
- 只刪除 `slope`：檢驗類 `bicarbonate`、`bun`、`creatinine`、`glucose`、`hemoglobin`、`platelets`、`potassium`、`sodium`、`wbc`（缺失 44%–55%）。
- 生命徵象與 GCS 的 6 個統計量全部保留；7 個其他動態特徵全部保留。

處理方式：數值特徵在訓練折內做 1/99 百分位截斷、median 補值＋缺失指標欄、標準化；`gender`、`race` 做 one-hot。

來源：`outcome/FEATURES.md`、`abi_aki/features.py`、`artifacts/runs_20261126/primary_v5/experiment.json`（retained_features：Baseline 9、Advanced 121）。

---

## 6. 病人特徵（Table 1）

以下為 `outcome/table1.md` 全文（v5，1,990 人），格式不變。

> **Table 1. Patient characteristics before imputation, by incident AKI**
>
> Source: artifacts/mimic_v5_preprocessed_20261126. MIMIC-IV 2.2, schema v5; outcome: new KDIGO AKI in (24 h, min(ICU discharge, 168 h)]; criteria=creatinine_and_urine, baseline_requirement=observed_aki_only.
>
> Continuous variables: mean ± SD (Welch t-test); categorical: n (%) with the patients who have a recorded value as denominator (chi-square test). Missing Data counts the whole analysed cohort before imputation. SMD = standardized mean difference (AKI − non-AKI). First-day variables were charted in ICU hours 0–24 and stored by hour 24. Treatment and history flags are 0 when no record exists. Race is grouped for display only.

| Feature | Category | Missing Data, n (%) | Non-AKI (n=766) | AKI (n=1224) | p-value |
|---|---|---|---|---|---|
| Number of patients | - | - | 766 | 1224 |  |
| **Demographics** | | | | | |
| Age, years | - | 0 (0.0%) | 60.63 ± 19.04 | 65.10 ± 17.68 | <0.001 |
| Gender | Male | 0 (0.0%) | 397 (51.8%) | 686 (56.0%) | 0.073 |
|  | Female |  | 369 (48.2%) | 538 (44.0%) |  |
| Race | White | 0 (0.0%) | 467 (61.0%) | 749 (61.2%) | 0.002 |
|  | Unknown/declined |  | 126 (16.4%) | 261 (21.3%) |  |
|  | Black |  | 63 (8.2%) | 104 (8.5%) |  |
|  | Other |  | 48 (6.3%) | 54 (4.4%) |  |
|  | Hispanic/Latino |  | 30 (3.9%) | 30 (2.5%) |  |
|  | Asian |  | 32 (4.2%) | 26 (2.1%) |  |
| First ICU unit | Surgical / trauma ICU | 0 (0.0%) | 601 (78.5%) | 713 (58.3%) | <0.001 |
|  | Neuro ICU / stepdown / intermediate |  | 93 (12.1%) | 321 (26.2%) |  |
|  | Cardiac ICU (CVICU / CCU) |  | 26 (3.4%) | 95 (7.8%) |  |
|  | Medical ICU |  | 32 (4.2%) | 73 (6.0%) |  |
|  | Mixed medical/surgical ICU |  | 14 (1.8%) | 22 (1.8%) |  |
| **ABI subtype (overlapping)** | | | | | |
| Traumatic brain injury | No (0) | 0 (0.0%) | 492 (64.2%) | 867 (70.8%) | 0.002 |
|  | Yes (1) |  | 274 (35.8%) | 357 (29.2%) |  |
| Epidural hemorrhage | No (0) | 0 (0.0%) | 755 (98.6%) | 1207 (98.6%) | 1.000 |
|  | Yes (1) |  | 11 (1.4%) | 17 (1.4%) |  |
| Subdural hemorrhage | No (0) | 0 (0.0%) | 596 (77.8%) | 1017 (83.1%) | 0.004 |
|  | Yes (1) |  | 170 (22.2%) | 207 (16.9%) |  |
| Subarachnoid hemorrhage | No (0) | 0 (0.0%) | 538 (70.2%) | 944 (77.1%) | <0.001 |
|  | Yes (1) |  | 228 (29.8%) | 280 (22.9%) |  |
| Intracerebral hemorrhage | No (0) | 0 (0.0%) | 586 (76.5%) | 868 (70.9%) | 0.007 |
|  | Yes (1) |  | 180 (23.5%) | 356 (29.1%) |  |
| Ischemic stroke | No (0) | 0 (0.0%) | 555 (72.5%) | 732 (59.8%) | <0.001 |
|  | Yes (1) |  | 211 (27.5%) | 492 (40.2%) |  |
| **Prior-admission history** | | | | | |
| Chronic kidney disease | No (0) | 0 (0.0%) | 752 (98.2%) | 1185 (96.8%) | 0.091 |
|  | Yes (1) |  | 14 (1.8%) | 39 (3.2%) |  |
| Diabetes | No (0) | 0 (0.0%) | 736 (96.1%) | 1167 (95.3%) | 0.501 |
|  | Yes (1) |  | 30 (3.9%) | 57 (4.7%) |  |
| Hypertension | No (0) | 0 (0.0%) | 691 (90.2%) | 1085 (88.6%) | 0.307 |
|  | Yes (1) |  | 75 (9.8%) | 139 (11.4%) |  |
| Hyperlipidemia | No (0) | 0 (0.0%) | 706 (92.2%) | 1123 (91.7%) | 0.803 |
|  | Yes (1) |  | 60 (7.8%) | 101 (8.3%) |  |
| Any prior hospital admission | No (0) | 0 (0.0%) | 650 (84.9%) | 1034 (84.5%) | 0.869 |
|  | Yes (1) |  | 116 (15.1%) | 190 (15.5%) |  |
| **Body size** | | | | | |
| Weight, kg (fixed weight for urine KDIGO) | - | 3 (0.2%) | 71.52 ± 16.34 | 79.55 ± 20.81 | <0.001 |
| **Neurological status, 0-24 h** | | | | | |
| GCS eye, minimum | - | 4 (0.2%) | 2.34 ± 1.18 | 2.19 ± 1.20 | 0.009 |
| GCS verbal, minimum | - | 3 (0.2%) | 2.63 ± 1.78 | 2.44 ± 1.74 | 0.023 |
| GCS motor, minimum | - | 3 (0.2%) | 4.61 ± 1.83 | 4.32 ± 1.94 | <0.001 |
| ICP monitored (any ICP value) | No (0) | 0 (0.0%) | 666 (86.9%) | 1092 (89.2%) | 0.143 |
|  | Yes (1) |  | 100 (13.1%) | 132 (10.8%) |  |
| **Vital signs, 0-24 h** | | | | | |
| Heart rate, mean (bpm) | - | 3 (0.2%) | 79.71 ± 14.66 | 82.35 ± 14.91 | <0.001 |
| Mean arterial pressure, minimum (mmHg) | - | 3 (0.2%) | 62.77 ± 13.70 | 63.83 ± 15.62 | 0.111 |
| Systolic BP, minimum (mmHg) | - | 3 (0.2%) | 99.69 ± 16.59 | 100.86 ± 17.93 | 0.139 |
| Respiratory rate, mean (/min) | - | 7 (0.4%) | 18.12 ± 3.01 | 18.95 ± 3.28 | <0.001 |
| SpO2, minimum (%) | - | 3 (0.2%) | 94.03 ± 3.85 | 93.15 ± 4.69 | <0.001 |
| Temperature, maximum (C) | - | 26 (1.3%) | 37.57 ± 0.63 | 37.62 ± 0.74 | 0.140 |
| **Laboratory, 0-24 h** | | | | | |
| Creatinine, last (mg/dL) | - | 28 (1.4%) | 0.86 ± 0.49 | 0.91 ± 0.43 | 0.033 |
| Creatinine, maximum (mg/dL) | - | 28 (1.4%) | 0.90 ± 0.57 | 0.95 ± 0.46 | 0.037 |
| BUN, last (mg/dL) | - | 32 (1.6%) | 15.56 ± 11.31 | 17.15 ± 11.59 | 0.003 |
| Sodium, maximum (mEq/L) | - | 25 (1.3%) | 140.35 ± 4.61 | 141.01 ± 4.85 | 0.002 |
| Potassium, last (mEq/L) | - | 27 (1.4%) | 3.92 ± 0.44 | 3.96 ± 0.51 | 0.098 |
| Bicarbonate, minimum (mEq/L) | - | 30 (1.5%) | 22.83 ± 3.30 | 22.51 ± 3.62 | 0.042 |
| Glucose, maximum (mg/dL) | - | 28 (1.4%) | 142.79 ± 59.03 | 149.65 ± 57.51 | 0.011 |
| Lactate, maximum (mmol/L) | - | 1210 (60.8%) | 2.33 ± 1.57 | 2.52 ± 1.76 | 0.111 |
| Hemoglobin, minimum (g/dL) | - | 43 (2.2%) | 11.47 ± 1.91 | 11.43 ± 2.22 | 0.672 |
| Platelets, minimum (K/uL) | - | 43 (2.2%) | 209.74 ± 91.01 | 200.13 ± 87.67 | 0.021 |
| WBC, maximum (K/uL) | - | 42 (2.1%) | 12.24 ± 9.81 | 12.47 ± 6.99 | 0.575 |
| **Fluids and urine, 0-24 h** | | | | | |
| Urine output recorded, mL | - | 112 (5.6%) | 2061.29 ± 1130.98 | 1958.12 ± 1424.38 | 0.081 |
| Hours covered by urine records | - | 0 (0.0%) | 18.59 ± 5.46 | 16.45 ± 7.45 | <0.001 |
| Urine rate over covered hours, mL/kg/h | - | 114 (5.7%) | 1.58 ± 0.77 | 1.43 ± 0.93 | <0.001 |
| Completed fluid input, mL | - | 0 (0.0%) | 3475.96 ± 2577.62 | 3343.67 ± 3404.86 | 0.326 |
| **Treatments, 0-24 h** | | | | | |
| Vasopressor | No (0) | 0 (0.0%) | 656 (85.6%) | 977 (79.8%) | 0.001 |
|  | Yes (1) |  | 110 (14.4%) | 247 (20.2%) |  |
| Invasive ventilation documented | No (0) | 0 (0.0%) | 643 (83.9%) | 1082 (88.4%) | 0.005 |
|  | Yes (1) |  | 123 (16.1%) | 142 (11.6%) |  |
| Mannitol | No (0) | 0 (0.0%) | 735 (96.0%) | 1153 (94.2%) | 0.105 |
|  | Yes (1) |  | 31 (4.0%) | 71 (5.8%) |  |
| Hypertonic saline | No (0) | 0 (0.0%) | 723 (94.4%) | 1124 (91.8%) | 0.039 |
|  | Yes (1) |  | 43 (5.6%) | 100 (8.2%) |  |
| **Baseline kidney ascertainment** | | | | | |
| Pre-ICU creatinine reference available | No (0) | 0 (0.0%) | 52 (6.8%) | 174 (14.2%) | <0.001 |
|  | Yes (1) |  | 714 (93.2%) | 1050 (85.8%) |  |
| Absence of AKI at hour 24 demonstrable | No (0) | 0 (0.0%) | 61 (8.0%) | 246 (20.1%) | <0.001 |
|  | Yes (1) |  | 705 (92.0%) | 978 (79.9%) |  |

來源：`outcome/table1.md`。表頭提到 SMD，但 `.md` 版沒有 SMD 欄；SMD 數值在 `outcome/table1.csv`。

**主要差異（摘要）**
- **體重與年齡**：AKI 組較重（79.55 ± 20.81 vs 71.52 ± 16.34 kg），年齡較大（65.10 vs 60.63 歲），兩者 p<0.001。這也是 v5 把入院體重加入 Baseline 的原因之一。注意：尿量 KDIGO 以 mL/kg/h 計算，體重較重者較容易達到尿量門檻，因此體重與尿量型標籤有機械性關聯。
- **ABI 子型**：AKI 組缺血性中風較多（40.2% vs 27.5%）；TBI、SDH、SAH 則是非 AKI 組較多。
- **ICU 類型**：非 AKI 組多在 Surgical／trauma ICU（78.5% vs 58.3%）；AKI 組在 Neuro ICU／stepdown 較多（26.2% vs 12.1%）。
- **治療**：AKI 組首日使用升壓劑較多（20.2% vs 14.4%，p=0.001）；有記錄的侵入性呼吸器則較少（11.6% vs 16.1%）。
- **基線腎功能判定**：AKI 組較常缺少 ICU 前肌酸酐參考（14.2% vs 6.8%）；能證明第 24 小時無 AKI 的比例也較低（79.9% vs 92.0%）。首日尿量紀錄覆蓋時數也較短（16.45 vs 18.59 h）。

**補充結果表**（`outcome/table1_outcomes.md`，描述性，不做檢定）：

| Outcome | Category | Non-AKI (n=766) | AKI (n=1224) |
|---|---|---|---|
| Maximum KDIGO stage in follow-up | 1 | 0 (0.0%) | 633 (51.7%) |
|  | 2 | 0 (0.0%) | 534 (43.6%) |
|  | 3 | 0 (0.0%) | 57 (4.7%) |
| First AKI criterion | urine | — | 966 (78.9%) |
|  | creatinine | — | 258 (21.1%) |
| Hours from ICU admission to first AKI | - | — | 57.43 ± 31.80 |
| Follow-up end | icu_or_hospital_discharge | 578 (75.5%) | 649 (53.0%) |
|  | day7 | 188 (24.5%) | 498 (40.7%) |
|  | death | 0 (0.0%) | 77 (6.3%) |
| ICU length of stay, days | - | 5.83 ± 6.63 | 7.92 ± 6.93 |
| In-hospital death | Yes (1) | 40 (5.2%) | 205 (16.7%) |

來源：`outcome/table1_outcomes.md`（stage 0 列與 death No 列省略）。

---

## 7. 模型訓練設定

| 項目 | 設定 |
|---|---|
| 切分 | 患者層級、依結果分層的 60/20/20 train/validation/test，seed 42；Baseline 與 Advanced 共用同一切分。v5：train 1,191、validation 397、test 398 |
| 超參數搜尋 | **只在 train** 做 5-fold stratified CV grid search，評分指標為 AP |
| 折內前處理（`TabularPreprocessor`） | 缺失 >20% 的欄位刪除 → 1/99 百分位截斷 → median 補值＋缺失指標欄 → StandardScaler；`gender`／`race` one-hot（未知類別忽略）。全部在每個訓練折內擬合 |
| 類別不平衡 | 使用 class weight（不用 SMOTE）：LR／RF `class_weight="balanced"`；XGBoost 在每個訓練折內計算 `scale_pos_weight` = 陰性數/陽性數 |
| 模型選擇 | validation AP 最高者；探索性模型（MLP）不參與選擇 |
| 閾值 | validation 上的 Youden J |
| 不確定性 | 測試集患者層級 bootstrap 1,000 次，95% percentile CI；Baseline vs Advanced 以成對 bootstrap 比較 |
| 機率 | `predict_proba[:,1]`；class-weighted，**沒有做事後校準** |

**模型與 grid**

| 模型 | 實作 | Grid |
|---|---|---|
| LR | `LogisticRegression(max_iter=2000, class_weight="balanced")` | C ∈ {0.1, 1, 10} |
| RF | `RandomForestClassifier(n_estimators=200, class_weight="balanced")` | max_depth ∈ {5, None}；min_samples_leaf ∈ {3, 10} |
| XGBoost | `BalancedXGBoost`：150 棵樹、subsample 0.8、colsample_bytree 0.8、hist | max_depth ∈ {2, 4}；learning_rate ∈ {0.03, 0.1} |
| MLP（探索性，**正在跑**） | `BalancedMLP`，見下 | hidden_layer_sizes ∈ {(64,32,16), (128,64,32)}；alpha（L2）∈ {1e-4, 1e-2} |

**探索性 3 層 MLP（正在跑）**：`abi_aki/modeling.py` 的 `BalancedMLP` 包裝 sklearn `MLPClassifier`，固定 3 個 hidden layers，ReLU、Adam（learning_rate_init 1e-3、max_iter 500），early stopping（validation_fraction 0.15、n_iter_no_change 20），並以訓練折計算的 class-balanced sample weights 訓練。它和其他模型使用相同的切分與折內前處理，但列在 `exploratory_models`，**不參與模型選擇**。結果完成後會另外報告於 `analysis/nn_metrics.csv`、`analysis/nn_comparison.json`、`analysis/nn_roc_pr_calibration.png`；本文件不列任何 MLP 數字。

**分析輸出（`--analyze`）**：ROC／PR／calibration 圖、Brier、sensitivity／specificity／PPV／NPV／F1、bootstrap CI、成對特徵消融、探索性 DCA、子群指標、群組描述、permutation importance、SHAP（XGBoost 原生 TreeSHAP、RF TreeExplainer、LR LinearExplainer；`shap_n`=100）。SOFA 未計算。

來源：`abi_aki/modeling.py`、`abi_aki/preprocessing.py`、`abi_aki/default_config.json`、`docs/PROTOCOL.md`、`artifacts/runs_20261126/primary_v5/analysis/analysis_status.json`、`artifacts/runs_20261126/primary_v5/analysis/metrics.csv`（各 split 的 n）。

---

## 8. 目前結果

### 8.1 主分析（v5）測試集表現

| 特徵組 | 模型 | n | 盛行率 | AUROC（95% CI） | AP（95% CI） | Brier | Cal. slope | CITL | Validation AP |
|---|---|---:|---:|---|---|---:|---:|---:|---:|
| **Advanced** | **LR（選中）** | 398 | 0.616 | **0.670（0.619–0.721）** | 0.769（0.715–0.822） | 0.230 | 0.587 | 0.404 | 0.809 |
| Advanced | RF | 398 | 0.616 | 0.638（0.582–0.694） | 0.753（0.696–0.805） | 0.228 | 1.033 | 0.278 | 0.775 |
| Advanced | XGBoost | 398 | 0.616 | 0.634（0.577–0.690） | 0.729（0.669–0.793） | 0.234 | 0.777 | 0.412 | 0.773 |
| Baseline | LR | 398 | 0.616 | 0.614（0.560–0.668） | 0.713（0.653–0.772） | 0.239 | 0.781 | 0.450 | 0.736 |
| Baseline | RF | 398 | 0.616 | 0.600（0.542–0.655） | 0.711（0.652–0.767） | 0.243 | 1.747 | 0.458 | 0.729 |
| Baseline | XGBoost | 398 | 0.616 | 0.596（0.539–0.650） | 0.702（0.641–0.764） | 0.243 | 0.678 | 0.459 | 0.718 |

測試集陽性 245 人。CITL = calibration-in-the-large。選中模型的 validation Youden 閾值為 0.535，最佳 C=0.1。

來源：`artifacts/runs_20261126/primary_v5/analysis/metrics.csv`（test 列）、`analysis/test_confidence_intervals.json`（CI）、`experiment.json`（`selected_experiment`=`advanced__lr`、validation AP、threshold、best_params）。表中已排除所有 `*__mlp` 列。

![v5 測試集 ROC／PR／Calibration](figures/roc_pr_calibration_v5.png)

*圖：v5 測試集 ROC、PR 與 calibration 曲線（6 個非 MLP 實驗）。使用既有分析原圖，未以生圖模型重繪。來源：`artifacts/runs_20261126/primary_v5/analysis/roc_pr_calibration.png`。*

### 8.2 Advanced − Baseline 成對差異（v5 測試集，n=398，bootstrap 1,000 次）

| 模型 | ΔAUROC（95% CI） | ΔAP（95% CI） |
|---|---|---|
| LR | +0.056（0.001–0.110） | +0.056（0.008–0.105） |
| RF | +0.039（−0.019–0.100） | +0.042（−0.005–0.088） |
| XGBoost | +0.038（−0.019–0.097） | +0.027（−0.018–0.077） |

來源：`artifacts/runs_20261126/primary_v5/analysis/paired_feature_ablation.json`（已排除 `mlp`）。

解讀：只有 LR 的 ΔAUROC 與 ΔAP CI 不含 0，而且 ΔAUROC 下界僅 0.001。RF 與 XGBoost 的 CI 都跨 0。

### 8.3 加入入院體重的影響（v4 → v5）

Baseline LR 測試集 AUROC：v4（8 個 Baseline 特徵，無體重）0.556 → v5（加入 `admission_weight_kg`）0.614。來源：`artifacts/runs_20261125/primary/analysis/metrics.csv`、`artifacts/runs_20261126/primary_v5/analysis/metrics.csv`。

因此 v5 的 Advanced − Baseline 差距比 v4 小：LR ΔAUROC 由 v4 的 +0.095（0.027–0.162）降到 v5 的 +0.056（0.001–0.110）。來源：`artifacts/runs_20261125/primary/analysis/paired_feature_ablation.json`、v5 同名檔。Advanced LR 也由 v4 的 0.651 升到 v5 的 0.670。

### 8.4 敏感度分析（**v4 特徵（尚未加入入院體重），待以 v5 重跑**）

> 以下全部是 **v4** 結果：feature_schema_version 4，Baseline 8 個特徵（無 `admission_weight_kg`），Advanced 保留 120 個特徵；不含 MLP。**不能直接和 §8.1 的 v5 數字比較。** 標籤目錄為 `artifacts/sensitivity_20261125/<組別>`，模型為 `artifacts/runs_20261125/<組別>`。

| 組別 | 定義 | 納入（AKI，%） | 訓練用 | 測試 n（盛行率） | 選中模型 | Adv LR AUROC（95% CI） | Adv RF AUROC（95% CI） | Adv XGB AUROC（95% CI） | Baseline LR／RF／XGB AUROC | ΔAUROC LR／RF／XGB（95% CI） |
|---|---|---|---:|---|---|---|---|---|---|---|
| 主分析（v4） | KDIGO Cr+UO，landmark | 1,990（1,224，61.5%） | 1,986 | 398（0.616） | Adv LR | 0.651（0.598–0.703） | 0.626（0.571–0.680） | 0.624（0.567–0.678） | 0.556／0.553／0.535 | +0.095（0.027–0.162）／+0.073（0.006–0.143）／+0.089（0.025–0.155） |
| S1 | 只用肌酸酐 | 3,755（625，16.6%） | 3,755 | 751（0.166） | Adv LR | 0.627（0.568–0.688） | 0.659（0.601–0.720） | 0.652（0.595–0.708） | 0.546／0.551／0.534 | +0.080（0.012–0.146）／+0.108（0.040–0.175）／+0.117（0.050–0.192） |
| S2 | 結果限 KDIGO stage ≥2 | 1,717（566，33.0%） | 1,714 | 343（0.329） | Adv LR | 0.627（0.562–0.686） | 0.640（0.582–0.699） | 0.605（0.546–0.667） | 0.574／0.558／0.540 | +0.053（−0.022–0.135）／+0.082（0.009–0.168）／+0.065（−0.008–0.145） |
| S3 | 需能證明第 24h 無 AKI（confirmed baseline） | 1,683（978，58.1%） | 1,679 | 336（0.583） | Adv RF | 0.696（0.640–0.749） | 0.667（0.611–0.724） | 0.632（0.576–0.690） | 0.575／0.532／0.517 | +0.121（0.052–0.193）／+0.135（0.046–0.216）／+0.116（0.030–0.206） |
| G | Gu 式：ICU 期間任何時間 AKI，不排除早期 AKI | 6,008（3,697，61.5%） | 6,008 | 1,202（0.616） | Adv XGB | 0.818（0.793–0.843） | 0.794（0.765–0.820） | 0.829（0.804–0.852） | 0.576／0.569／0.568 | +0.242（0.207–0.279）／+0.225（0.187–0.263）／+0.261（0.226–0.299） |

來源：`reports/RESULTS_20261125.md`；`artifacts/runs_20261125/<組別>/analysis/metrics.csv`、`test_confidence_intervals.json`、`paired_feature_ablation.json`、`experiment.json`（選中模型）；`artifacts/sensitivity_20261125/<組別>/flowchart.json`、`training_readiness.json`（人數）。S1 的 CITL 約 −1.4 到 −1.6（LR −1.552、XGB −1.425），代表高估風險（來源：`artifacts/runs_20261125/S1_creatinine_only/analysis/metrics.csv`）。

### 8.5 Gu 式對照（G）的意義

- G 組的 3,697 個 AKI 中，**2,395 個（64.8%）在第 24 小時前就已發生**，中位數為第 16.6 小時（來源：`reports/RESULTS_20261125.md`）。
- G 組 Advanced AUROC 約 0.83（XGB 0.829），landmark 設計則約 0.65–0.67（v4 Advanced LR 0.651；v5 Advanced LR 0.670）。G 的高分主要來自「辨識已存在的 AKI」：首日尿量覆蓋時數與首日尿量是 G 組最重要的特徵（來源：`reports/RESULTS_20261125.md`）。
- Gu et al. 2026（MIMIC-IV 3.0、TBI、n=2,986、AKI 68.5%、70/30 切分）報告 validation XGBoost AUROC 0.775，eICU 外部驗證 0.620。他們的結果窗是整段 ICU，且未排除早期 AKI（來源：`docs/LITERATURE_REVIEW.md` §3.1 與總表）。
- **我們不能宣稱優於 Gu et al.**：G 的 0.829 雖然數值較高，但族群（ABI vs TBI）、MIMIC 版本（2.2 vs 3.0）、特徵、前處理與切分都不同，也不是在同一資料上的 head-to-head 重現。若把整段 ICU 的 AKI 判別解讀為第 24 小時後的新發 AKI 預測，就會混入早期已發生事件的辨識能力。G 與 landmark 分析的 AUROC 相差約 0.16–0.18，但兩者的收案與標籤也不同，不能把全部差距歸因於時間洩漏；這是方法學對照，不是文獻排名。

### 8.6 其他注意事項

- **機率沒有再校準**：v5 各實驗的 CITL 約 +0.28 到 +0.46（選中模型 +0.404），選中模型 calibration slope 0.587。class weighting 會把機率往 0.5 拉；若要報告絕對風險，需要在 validation 上做 Platt／isotonic 再校準（來源：`artifacts/runs_20261126/primary_v5/analysis/metrics.csv`、`experiment.json` `probabilities`、`reports/RESULTS_20261125.md`）。
- **測試集小**（n=398）：AUROC CI 寬度約 ±0.05，模型之間的差異多數不顯著。
- 其他已產出的 v5 分析檔：`decision_curve.csv/png`、`subgroups.csv`、`group_descriptive.csv`、`permutation_importance.csv`、`shap_importance.csv`、`shap_summary.png`（皆在 `artifacts/runs_20261126/primary_v5/analysis/`）。`shap_individual.png` 與 `shap_example.json` 是單一病人範例，**不可對外分享**。

---

## 9. 正在進行與尚未執行

- 正在跑：探索性 3 層 MLP（主分析 v5）。
- 尚未執行：以 v5 特徵（含入院體重）重跑四個敏感度分析 S1/S2/S3/G，且這次包含 MLP。

```bash
cd /path/to/Digital_Health
P=artifacts/mimic_v5_preprocessed_20261126
O=artifacts/sensitivity_v5_20261126
# 1) 重新標記（只改標籤，不需重抽原始資料；每組約 10 分鐘）
PYTHONPATH=. .venv/bin/python scripts/relabel.py --prepared $P --output $O/S1_creatinine_only --set aki_criteria='"creatinine_only"' --set training_baseline='"all_in_icu"'
PYTHONPATH=. .venv/bin/python scripts/relabel.py --prepared $P --output $O/S2_stage2 --set outcome_min_stage=2
PYTHONPATH=. .venv/bin/python scripts/relabel.py --prepared $P --output $O/S3_confirmed_baseline --set baseline_requirement='"confirmed"'
PYTHONPATH=. .venv/bin/python scripts/relabel.py --prepared $P --output $O/G_gu_icu_any_time --set outcome_design='"icu_any_time"' --set training_baseline='"all_in_icu"'
# 2) 訓練 + 預測 + 分析（耗時依硬體而異；Baseline/Advanced × LR/RF/XGB/MLP）
for d in S1_creatinine_only S2_stage2 S3_confirmed_baseline G_gu_icu_any_time; do
  .venv/bin/python train_inference.py --data-dir "$O/$d" --check-data || break
  .venv/bin/python train_inference.py --data-dir $O/$d --output-dir artifacts/runs_v5_sensitivity/$d \
    --feature-set both --config configs/train_example.json --analyze > artifacts/runs_v5_sensitivity_$d.log 2>&1 || break
done
```

各步驟說明：
- `P`／`O`：v5 前處理目錄，以及新的 v5 敏感度標籤目錄（必須是新的空目錄；`relabel.py` 遇到非空目錄會報錯）。
- **S1**：`aki_criteria=creatinine_only`，尿量條件不用於早期排除、結果與觀察要求。`training_baseline=all_in_icu` 讓第 24 小時仍在 ICU 的病人都可進入訓練。
- **S2**：`outcome_min_stage=2`，結果限 KDIGO stage ≥2；早期排除仍用任何 stage，所以基礎族群相同。
- **S3**：`baseline_requirement=confirmed`，另外排除無法證明第 24 小時無 AKI 者（預期與 flowchart 的 1,683 人一致）。
- **G**：`outcome_design=icu_any_time`，ICU 期間任何時間的 AKI，不排除早期 AKI，陰性不需觀察要求。
- 第 2 步：先用 `--check-data` 檢查該組可訓練性，再依序訓練 Baseline/Advanced × LR/RF/XGB/MLP（v5 前處理 `config.json` 的 `models` 已含 `mlp`），`--config configs/train_example.json` 只覆寫 `n_jobs=3`。`--analyze` 會在訓練後產生全部分析，log 寫到 `artifacts/runs_v5_sensitivity_<組別>.log`。任一組失敗時停止迴圈，先查看該組 log；不要直接覆寫已產生的部分結果。
- 完成後：用 §8.4 的格式更新表格，並把標題改為 v5。

---

## 10. 下一步與待辦

難度分數：1 = 改設定重跑；5 = 需外部資料或協作。

| # | 項目 | 難度 | 狀態／備註 |
|---|---|:---:|---|
| 1 | 確認 3 項操作預設（6h 尿量上限、結果期尿量視窗在 landmark 後、回溯訓練族群） | 1 | 待使用者確認（§2.3） |
| 2 | 流程圖 | — | **已完成**（本文件 §3 ＋ `docs/figures/flowchart_v5.png`） |
| 3 | v5 敏感度分析重跑（S1/S2/S3/G，含 MLP） | 1 | 見 §9 |
| 4 | 尿量區間上限（例如 `urine_max_gap_hours=null`）與缺失門檻（例如 50%）敏感度分析 | 1 | `relabel.py`／`--config` 即可 |
| 5 | 子群分析（含 EDH/SDH 等 ABI 子型） | 1 | `subgroups.csv` 已有基礎輸出；EDH 人數少（AKI 17、非 AKI 11） |
| 6 | 被排除者 vs 納入者的特徵比較 | 2 | 文獻回顧建議（`docs/LITERATURE_REVIEW.md` §6） |
| 7 | SHAP 跨模型／跨子群比較 | 2 | 對應 RQ4 |
| 8 | 腎功能特徵依賴度分析（移除 creatinine／BUN／尿量特徵後的表現） | 2 | |
| 9 | 機率再校準（validation 上做 Platt／isotonic） | 2 | 目前 CITL ≈ +0.4 |
| 10 | 最新修改（v5 入院體重、MLP）的 code review | 2 | 先前的 review 見 `reports/CODE_REVIEW.md` |
| 11 | 在同一資料上 head-to-head 重現 Gu et al.（相同特徵選擇與設定） | 3 | |
| 12 | 臨床醫師審閱 ICD 代碼字典與標籤規則 | 3 | 需臨床協作 |
| 13 | IRB | 3 | |
| 14 | SOFA 對照模型 | 4 | 目前沒有驗證過的 0–24h SOFA 輸入 |
| 15 | 論文初稿 | 4 | |
| 16 | eICU 外部驗證 | 5 | 需外部資料；需先確認 eICU 尿量資料完整度 |

---

## 11. 如何執行

環境：專案 `.venv` 已建立，直接用 `.venv/bin/python`（見 `README.md` §1）。工作目錄為 ROOT。**所有輸出都要用新的目錄**，程式會拒絕覆寫既有的前處理或訓練結果。

```bash
cd /path/to/Digital_Health

# 1) 前處理（只需跑一次；v5 已完成於 artifacts/mimic_v5_preprocessed_20261126）
.venv/bin/python preprocess.py \
  --data-root /path/to/mimiciv/2.2 \
  --output-dir artifacts/<新的前處理目錄>

# 2) 唯讀檢查可訓練性（不訓練；不足時 exit code 2）
.venv/bin/python train_inference.py --data-dir artifacts/mimic_v5_preprocessed_20261126 --check-data

# 3) 訓練 + 推論 + 分析
.venv/bin/python train_inference.py \
  --data-dir artifacts/mimic_v5_preprocessed_20261126 \
  --output-dir artifacts/<新的 run 目錄> \
  --feature-set both \
  --model-output artifacts/models/<新模型>.joblib \
  --config configs/train_example.json \
  --analyze

# 4) 只做推論（不訓練、不重新切分、不重新擬合）
.venv/bin/python train_inference.py \
  --data-dir artifacts/mimic_v5_preprocessed_20261126 \
  --output-dir artifacts/<新的推論目錄> \
  --trained-model artifacts/models/aki_v5_selected.joblib

# 5) 只改標籤的敏感度分析
PYTHONPATH=. .venv/bin/python scripts/relabel.py --prepared artifacts/mimic_v5_preprocessed_20261126 \
  --output artifacts/<新的標籤目錄> --set KEY=JSON_VALUE

# 6) 重新產生 Table 1 與特徵清單
PYTHONPATH=. .venv/bin/python scripts/make_table1.py --prepared artifacts/mimic_v5_preprocessed_20261126 --output outcome
PYTHONPATH=. .venv/bin/python scripts/make_feature_list.py --prepared artifacts/mimic_v5_preprocessed_20261126 \
  --run artifacts/runs_20261126/primary_v5 --output outcome/FEATURES.md

# 7) 單獨補跑分析
.venv/bin/python -m abi_aki analyze --prepared <前處理目錄> --run <run 目錄> --output <run 目錄>/analysis

# 8) 測試（共 64 個 test）
.venv/bin/python -m unittest discover -s tests
```

注意事項：
- **不要把背景執行的訓練指令（`nohup ... &`）和需要該模型的推論指令貼在一起執行。** 訓練還沒完成時模型檔不存在，推論會直接失敗（`--trained-model` 不存在時會報錯，不會自動改成訓練）。請等訓練 log 出現 `train_and_inference: model=...` 後再跑推論。
- `--trained-model` 推論會沿用模型內存的 feature set；若另外指定不同的 `--feature-set` 會報錯。
- `make_table1.py` 與 `make_feature_list.py` 會覆寫 `outcome/` 內的檔案；如需保留舊版，請先備份。
- 測試數：`tests/test_protocol.py` 53、`tests/test_readiness.py` 7、`tests/test_entrypoints.py` 4，共 64（以 `def test` 計數）。`reports/test_results.txt` 記錄的是較早的 46 個測試，已過時。

來源：`README.md`、`train_inference.py`、`preprocess.py`、`scripts/*.py`、`artifacts/runs_20261126/primary_v5/execution.json`（v5 模型路徑 `artifacts/models/aki_v5_selected.joblib`）。

---

## 12. 檔案地圖

| 路徑 | 內容 |
|---|---|
| `README.md` | 安裝與執行說明 |
| `docs/PROPOSAL.md`、`docs/PROPOSAL_EN.md` | 研究計畫書 v3.0 |
| `docs/SPEC.md` | 使用者確認的需求 |
| `docs/PROTOCOL.md` | 操作型臨床規則（標示 user／default） |
| `docs/LITERATURE_REVIEW.md` | 文獻回顧（含 Gu et al. 2026 分析） |
| `docs/HANDOVER.md` | 本文件 |
| `docs/figures/` | `flowchart_v5.png`、`study_timeline.png`（另行製作） |
| `outcome/table1.md`／`.csv`／`.docx` | Table 1（v5；CSV 含 SMD） |
| `outcome/table1_outcomes.md`／`.csv`／`.docx` | 補充結果表 |
| `outcome/FEATURES.md` | Baseline／Advanced 特徵清單 |
| `reports/RESULTS_20261125.md` | v4 主分析＋敏感度分析結果 |
| `reports/CODE_REVIEW.md`、`reports/VALIDATION.md` | 先前的 code review 與軟體驗證 |
| `reports/TRAINING_DIAGNOSIS_20261104.md` | 早期（2026-11-04）可訓練性診斷，已過時 |
| `artifacts/mimic_v5_preprocessed_20261126/` | **v5 前處理輸出**（features、labels、flowchart、events…） |
| `artifacts/runs_20261126/primary_v5/` | **v5 主分析 run**（experiment.json、models/、predictions、analysis/） |
| `artifacts/models/aki_v5_selected.joblib` | v5 選中的模型（Advanced LR） |
| `artifacts/mimic_v4_preprocessed_20261124/` | v4 前處理輸出 |
| `artifacts/sensitivity_20261125/` | v4 敏感度分析標籤目錄（primary、S1、S2、S3、G） |
| `artifacts/runs_20261125/` | v4 敏感度分析 runs ＋ `train_config.json`（`n_jobs=3`） |
| `artifacts/backups/` | 備份（舊版 proposal、`src_before_claude_20261124.tar.gz`） |
| `abi_aki/*.py` | 核心程式：`cohort`、`events`、`labels`、`features`、`prepare`、`preprocessing`、`modeling`、`analysis`、`readiness`、`data_audit`、`config`、`cli` 等 |
| `abi_aki/default_config.json` | 預設設定（schema v5） |
| `preprocess.py`、`train_inference.py` | 兩個主要入口 |
| `scripts/relabel.py`、`make_table1.py`、`make_feature_list.py` | 標籤重算、Table 1、特徵清單 |
| `tests/` | 單元測試（64 個） |
| `/path/to/mimiciv/2.2` | MIMIC-IV 2.2 原始資料（ROOT 外） |

此文件描述本機研究快照；GitHub 公開版只保留程式、文件及明確挑選的彙總結果。`artifacts/` 內含病人層級資料，不可上傳或分享。

---

## 13. 已知限制與注意事項

- **單一中心、只有內部驗證**（MIMIC-IV 2.2）；沒有外部或前瞻驗證。
- **AKI 以尿量為主**：78.9% 的 AKI 由尿量條件首先觸發（966/1,224，來源：`outcome/table1_outcomes.md`）。尿量的操作化方式（6h 間隔上限、固定體重、第一筆錨點）會直接影響標籤；體重也與尿量型標籤有機械性關聯。
- **轉出 ICU 後的 AKI 無法觀察**：MIMIC-IV 只有 ICU 尿量，追蹤只到 ICU 轉出。存活轉出即為陰性，可能低估 AKI。
- **排除人數多於分析人數**：unknown_outcome 1,446、early AKI 2,422；分析族群可能有選擇偏差。被排除者 vs 納入者的比較尚未做。
- **機率未校準**：CITL ≈ +0.4、選中模型 slope 0.587；不可直接當絕對風險使用。
- **測試集小**（n=398）：CI 寬；Advanced − Baseline 只有 LR 的 CI 勉強不含 0。
- **v4 與 v5 不一致**：§8.4 的敏感度分析使用 v4 特徵（無入院體重），不能和 v5 主分析直接比較；需依 §9 重跑。公開副本的 PROTOCOL 抬頭已對齊 schema v5；歷史 v4 結果仍保留原版本標示。
- **Gu 比較的限制**：族群、資料版本、特徵與切分都不同，G 組不是 Gu 的重現；不能宣稱優於 Gu et al.。
- **ICD 判定 ABI**：是回溯性研究表型，未經臨床審閱；ABI 子型不作為模型特徵。
- **訓練 1,986 vs Table 1 1,990**：差的 4 人是第 24 小時前資料判定為 `preexisting_aki` 者（§3）。
- **MLP 正在跑**：本文件不含 MLP 結果；完成後另行報告（`nn_metrics.csv`、`nn_comparison.json`、`nn_roc_pr_calibration.png`）。
