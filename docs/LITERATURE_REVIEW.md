# ABI–AKI 文獻回顧：急性腦損傷／神經重症族群之 AKI 預測研究

整理日期：2026-11-25。本文件僅整理已發表文獻與公開程式碼，不含任何 MIMIC 病人層級資料。每一項事實都附上來源連結；原文未提供的項目標為「未報告」。若只能取得摘要，會在該篇明確註明。「推論」指作者（本回顧）的解讀，不是原文結論。

讀取狀態說明：除特別註明者外，各篇均閱讀了全文（期刊網站或 PubMed Central）。流程圖若僅以圖片呈現、正文沒有逐步人數，則記為「流程圖逐步人數未於正文報告」。

---

## 1. 摘要

- **唯一以 MIMIC-IV TBI 族群、多模型 ML 預測 AKI 的 Gu 等人（2026）並沒有排除前 24 小時已發生的 AKI。** 該研究的結果窗是「整個 ICU 住院期間」，輸入卻是第一天的最低尿量與最高肌酸酐。換句話說，輸入特徵與結果窗重疊。內部 AUROC 0.775，到 eICU 外部驗證降為 0.620（[Gu 2026](https://doi.org/10.3389/fmed.2026.1712221)）。本專案以第 24 小時為 landmark，並排除早期 AKI，在時間設計上比 Gu 更嚴格。
- **AKI 發生率高度取決於是否納入尿量（UO）標準。**
  - 只用肌酸酐的 ABI／神經重症研究：14–29%（[Tian 2023](https://doi.org/10.1177/23969873231184667)、[She 2023](https://doi.org/10.2147/NDT.S439549)、[Liu 2022](https://doi.org/10.3389/fmed.2022.1043396)、[Zhang 2022](https://doi.org/10.1080/0886022X.2022.2036619)）。
  - 同時使用肌酸酐與 UO 的 MIMIC-IV 研究：缺血性中風 64.2%（[Ma 2024](https://doi.org/10.1016/j.heliyon.2024.e25566)）；TBI 68.5%（[Gu 2026](https://doi.org/10.3389/fmed.2026.1712221)，但未說明是否含 UO）。
  - 多國前瞻 AKI-EPI 使用完整 KDIGO，第一週 ICU AKI 為 57.3%（[Hoste 2015，僅摘要](https://doi.org/10.1007/s00134-015-3934-7)）。
  - 因此本專案前次 58% 的發生率在「Cr+UO、ICU >24h」的設定下屬合理範圍。不過 80%（783/978）的 AKI 由尿量觸發，必須另外報告。
- **明確排除早期／入院時 AKI 的研究不多。**
  - Zimmerman：以 MDRD 回推基線判定 Day 1 AKI 後排除（[Zimmerman 2019](https://doi.org/10.1186/s12911-019-0733-z)）。
  - Hourani：排除第一個預測截點前已符合 KDIGO 者，且「缺少基線 AKI 狀態」者也一併排除（[Hourani 2026](https://doi.org/10.3390/jcm15031191)）。
  - Gao（TBI）排除基線 AKI 604 人（[Gao 2025](https://doi.org/10.3389/fneur.2024.1407107)）；Zhao（SAH）排除入院 24 小時內 AKI（[Zhao 2024](https://doi.org/10.3389/fneur.2024.1433653)）。
  - 其餘 ABI 研究多未處理此問題。
- **死亡與 ICU 出院的處理在 ABI 文獻中幾乎都未報告。** 一般 ICU 研究則多把「整段 ICU 未發生 AKI」直接視為陰性（[Alfieri 2023](https://doi.org/10.1371/journal.pone.0287398)）。本專案明確把死亡設為 censored、把資料不足設為 unknown，屬較嚴謹的作法，但必須報告被排除者的特徵，並做替代標籤的敏感度分析。
- **MIMIC 官方 `kdigo_stages` 會把「無法評估」編成 stage 0。** 該 SQL 以 `COALESCE(...,0)` 合併各項分期，沒有前值的肌酸酐也落入 `ELSE 0`。因此直接使用衍生表的研究會把缺資料視為「無 AKI」（[mimic-code kdigo_stages.sql](https://github.com/MIT-LCP/mimic-code/blob/e3e0310d9ad49dfba7947f630a55e4c7fdfa68f2/mimic-iv/concepts/organfailure/kdigo_stages.sql)）。本專案把資料不足標為 unknown，正好避免這一點。
- **前處理方面，本專案與 Gu 等人幾乎一致**（>20% 缺失刪除、1/99 百分位截斷、class weight），但本專案改在訓練 fold 內擬合，並以 median＋missing indicator 取代 MICE。替代作法可參考 Hourani：刪除缺失 >50% 的變數，其餘缺值不填補，交給 XGBoost 原生處理（[Hourani 2026](https://doi.org/10.3390/jcm15031191)）。
- **ABI 文獻幾乎都沒有報告 AUPRC，calibration 多只是圖或 Hosmer–Lemeshow。** 本專案若報告 AP、Brier 與 calibration slope/intercept，可補足文獻缺口；Hourani 已示範 slope、CITL、ECE 的報告方式。

---

## 2. KDIGO 與 MIMIC 標準做法

### 2.1 KDIGO 2012 指引（[PDF](https://kdigo.org/wp-content/uploads/2016/10/KDIGO-2012-AKI-Guideline-English.pdf)）

- **定義（Recommendation 2.1.1，p.8）**：符合下列任一項即為 AKI：
  - SCr 於 48 小時內上升 ≥0.3 mg/dL；
  - SCr 達基線 ≥1.5 倍，且已知或推定發生於前 7 天內；
  - 尿量 <0.5 mL/kg/h 持續 6 小時。
- **分期（Table 2，p.19）**：
  - Stage 1：SCr 1.5–1.9 倍或上升 ≥0.3；或 UO <0.5 持續 6–12h。
  - Stage 2：SCr 2.0–2.9 倍；或 UO <0.5 持續 ≥12h。
  - Stage 3：SCr ≥3 倍、SCr ≥4.0 mg/dL、開始 RRT（<18 歲另有 eGFR <35）；或 UO <0.3 持續 ≥24h、無尿 ≥12h。
- **UO 標準的效度（p.21）**：指引承認 UO 標準的驗證程度低於 SCr，且對極度肥胖者可能誤判。指引並把「應使用實際體重、理想體重或去脂體重」以及「平均下降或持續下降」列為尚待研究的問題。
- **為何要納入 UO（p.29）**：同時使用 SCr 與 UO 的研究，發生率較高，表示只用 SCr 可能漏掉許多病人。
- **基線肌酸酐（p.29–30）**：
  - 沒有可靠基線時，可假設 eGFR 75，以 MDRD 回推（Table 9）。但若病人有未被辨識的 CKD，此法可能誤判為 AKI。
  - 指引也指出，扣除大量輸液造成的稀釋，住院期間最低 SCr 通常 ≥ 真實基線。

### 2.2 MIT-LCP mimic-code（MIMIC-IV）KDIGO 衍生表

以下依 2026-11-25 讀取的 `main`（commit `e3e0310d`）整理。

**`kdigo_creatinine.sql`**（[連結](https://github.com/MIT-LCP/mimic-code/blob/e3e0310d9ad49dfba7947f630a55e4c7fdfa68f2/mimic-iv/concepts/organfailure/kdigo_creatinine.sql)）
- 以 `subject_id` 連結 itemid 50912。時間範圍從 ICU `intime` 前 7 天到 `outtime`，排除數值 >150。
- 對每個時間點計算「嚴格早於該時間」的兩個最小值：前 48 小時最小值（`creat_low_past_48hr`）與前 7 天最小值（`creat_low_past_7day`）。

**`kdigo_uo.sql`**（[連結](https://github.com/MIT-LCP/mimic-code/blob/e3e0310d9ad49dfba7947f630a55e4c7fdfa68f2/mimic-iv/concepts/organfailure/kdigo_uo.sql)）
- 每筆尿量紀錄對應「距上一筆的時間」。第一筆以 `COALESCE(...,1)` 設為 1 小時。
- 以 RANGE 視窗加總 6/12/24 小時內的尿量與「已記錄時數」。
- 已記錄時數需足夠才計算速率：6h 速率要求 6 ≤ 時數 < 12，12h 要求 ≥12，24h 要求 ≥24。
- 原始碼**沒有**「單一間隔上限」：一筆距前筆 8 小時的紀錄仍會被攤平計入。
- 體重來自 `weight_durations`，是隨時間變動的 Admit/Daily weight。首筆 admit weight 自 `intime − 2h` 起適用（[weight_durations.sql](https://github.com/MIT-LCP/mimic-code/blob/e3e0310d9ad49dfba7947f630a55e4c7fdfa68f2/mimic-iv/concepts/demographics/weight_durations.sql)）。
- 尿量 itemid 清單會把 GU irrigant 輸入當作負值處理（[urine_output.sql](https://github.com/MIT-LCP/mimic-code/blob/e3e0310d9ad49dfba7947f630a55e4c7fdfa68f2/mimic-iv/concepts/measurement/urine_output.sql)）。

**`kdigo_stages.sql`**（[連結](https://github.com/MIT-LCP/mimic-code/blob/e3e0310d9ad49dfba7947f630a55e4c7fdfa68f2/mimic-iv/concepts/organfailure/kdigo_stages.sql)）
- 檔頭註明基線為「前 7 天最低肌酸酐」。
- SCr ≥4 只有在伴隨急性上升（48h 內 +0.3，或 7 天內 ≥1.5 倍）時才判為 stage 3。
- ICU 前 6 小時內的 UO 一律判為 stage 0。
- RRT 只採用 `crrt` 表中 `crrt_mode` 非空的紀錄。肌酸酐段落另有 `TODO: initiation of RRT` 註解，表示間歇性透析不在此表中。
- 最終 `aki_stage = GREATEST(COALESCE(cr,0), COALESCE(uo,0), COALESCE(crrt,0))`。另有 `aki_stage_smoothed`，取前 6 小時內的最大值。
- **關鍵含意**：沒有前值的肌酸酐，因比較式為 NULL 而落入 `ELSE 0`；UO 不可評估時經 COALESCE 也成為 0。因此衍生表無法區分「確認無 AKI」與「無法評估」。

**對照**：Hourani 等人明確表示他們以 mimic-code KDIGO SQL 為基礎，但改成「只用時間點之前的資料」。沒有前值時，不計算 SCr 標準；沒有體重時，UO 分期設為缺失（[Hourani 2026](https://doi.org/10.3390/jcm15031191)）。

---

## 3. 各篇研究逐篇整理

### 3.1 Gu 等人 2026 — Comparative machine learning to predict acute kidney injury in traumatic brain injury: a MIMIC-IV cohort with SHAP interpretation（Front Med 13:1712221）

來源：[DOI](https://doi.org/10.3389/fmed.2026.1712221)；[Frontiers 全文](https://www.frontiersin.org/journals/medicine/articles/10.3389/fmed.2026.1712221/full)；[PMC12992226](https://pmc.ncbi.nlm.nih.gov/articles/PMC12992226/)

| 項目 | 內容 |
|---|---|
| 資料 | 開發：MIMIC-IV v3.0（Methods；關鍵字寫 3.1，前後不一）。外部驗證：eICU-CRD v2.0（208 家醫院，2014–2015）。 |
| 流程 | 85,242 first ICU admissions → 排除 ICU <24h 18,018、非首次 ICU 9,216 → 文中寫剩 67,224 → ICD（800–804、851、S06）TBI 2,986 |
| 數字一致性 | 85,242 − 18,018 = 67,224，所以 9,216 這一步沒有反映在數字中，原文流程數字不一致 |
| 首次 ICU／年齡 | 只用首次 ICU。MIMIC 部分未報告年齡門檻；eICU 為 ≥18 歲 |
| ESRD／CKD／LOS | MIMIC 部分未報告 ESRD／CKD 排除；eICU 排除既有 CKD。ICU LOS ≥24h |
| AKI 定義 | 原文只寫「KDIGO criteria」。是否含 UO、基線肌酸酐、體重：未報告 |
| 時間設計 | 特徵取前 24h（UO 取最小值；肌酸酐、血糖、體溫取最大值）。結果為「any time during the ICU stay」 |
| 早期 AKI | 未排除，也未報告 |
| 出院／死亡／UO 缺失 | 未報告 |
| 發生率 | MIMIC 2,045/2,986（68.5%）；eICU 1,831/3,067（59.7%）。未分 UO／Cr 報告 |
| 特徵 | 候選特徵數未報告。LASSO（10-fold，1-SE）、Boruta、LR 加 100 次 bootstrap，取三者交集，得 8 個：UO、機械通氣、體重、年齡、血糖、鈉、SBP、體溫 |
| 前處理 | 缺失 >20% 刪除；1/99 百分位截斷；MICE（m=5）；scaling 未報告；class weight（XGB／LGBM 用 scale_pos_weight，RF／SVM 用 balanced） |
| 模型／驗證 | LR、DT、RF、XGBoost、LightGBM、SVM、ANN；70/30 切分；grid search 5-fold CV；1,000 次 bootstrap CI |
| 表現 | 驗證集 XGBoost AUROC 0.775（0.747–0.802），RF 0.768，LR 0.763。eICU：XGBoost／RF 0.620。RF 訓練 AUROC 1.000。AUPRC 未報告；calibration 只有圖 |

**評註（推論）**：UO 是最重要的預測因子，而結果窗包含前 24 小時。因此「前 24h 最低 UO」很可能直接對應到「前 24h 已觸發 UO-AKI」，屬於特徵與標籤重疊。文中 Results 與 Table 1 的數值也有不一致，例如機械通氣在正文為 59.1% vs 33.2%，Table 1 為 55.06% vs 32.73%（[全文](https://www.frontiersin.org/journals/medicine/articles/10.3389/fmed.2026.1712221/full)）。

### 3.2 Peng 等人 2023 — A Machine Learning Approach for the Prediction of Severe Acute Kidney Injury Following Traumatic Brain Injury（Neurocrit Care 38:335–344）

來源：[DOI](https://doi.org/10.1007/s12028-022-01606-z)；[PubMed 36195818](https://pubmed.ncbi.nlm.nih.gov/36195818/)。Springer 全文正文可讀，但 Table 1–2 與補充資料未取得。

| 項目 | 內容 |
|---|---|
| 資料 | MIMIC-IV v1.0 開發；eICU-CRD v1.2 外部驗證 |
| 流程 | MIMIC 5,717 TBI → 808（中重度 TBI，GCS <12）。各排除步驟人數未報告。eICU 524 人 |
| 首次 ICU／年齡／LOS | 首次住院的首次 ICU；排除 <16 歲；ICU <48h 排除；排除 24h 內無檢驗者 |
| ESRD／CKD | 未報告 |
| AKI 定義 | 嚴重 AKI = KDIGO stage 3，Cr 與 UO 皆採用（≥3 倍、>4 mg/dL、eGFR <35、UO <0.3 持續 >24h、無尿 >12h、RRT）。基線肌酸酐未報告 |
| 時間設計 | 預測因子取 ICU 前 24h；結果為「at any time 24 h after ICU admission」（原文語意模糊） |
| 早期 AKI | 未報告 |
| 發生率 | MIMIC 60/808（7.43%）；eICU 19/524（3.6%）。未分 UO／Cr |
| 特徵 | 59 個候選，RFE 選出 15 個（含肌酸酐、UO、APTT、BUN、SOFA 等） |
| 前處理 | 正文未描述，Limitations 提到 multiple imputation；缺失比例在補充表（未取得） |
| 模型／驗證 | 8 種模型；5-fold CV 重複 30 次；切分比例未報告 |
| 表現 | eICU：RF 0.819（0.783–0.851）、GBM 0.794、LR 0.769、XGBoost 0.754。RF calibration P=0.795。MIMIC 內部 AUROC 未能從正文取得 |

### 3.3 Ma 等人 2024 — Development of a nomogram to predict the incidence of acute kidney injury among ischemic stroke individuals during ICU hospitalization（Heliyon 10:e25566）

來源：[DOI](https://doi.org/10.1016/j.heliyon.2024.e25566)；[PMC10862667](https://pmc.ncbi.nlm.nih.gov/articles/PMC10862667/)

| 項目 | 內容 |
|---|---|
| 資料 | MIMIC-IV v2.1；無外部驗證 |
| 流程 | 最終 2,089 人（開發 1,452／驗證 637）。流程圖逐步人數未於正文報告 |
| 納入／排除 | ICD 缺血性中風；ICU >1 天；排除 ≥89 歲。首次 ICU、ESRD／CKD 排除：未報告（腎病史是候選變數） |
| AKI 定義 | KDIGO Cr（7 天內 ≥50%、2 天內 ≥26.5 µmol/L）＋ UO（<0.5 mL/kg/h 持續 >6h）。基線為前一週最低 SCr；UO 所用體重未報告 |
| 時間設計 | 特徵取 ICU 第一天；結果為 ICU 住院期間 |
| 早期 AKI／出院死亡 | 未報告 |
| 發生率 | 1,342/2,089（64.24%）；stage 1／2／3 = 267／699／376。未分 UO／Cr |
| 特徵 | LASSO 18 個 → 多變量 LR 12 個（含第一天尿量、GCS、利尿劑等） |
| 前處理 | 0.5/99.5 百分位 winsorize；multiple imputation；缺失門檻未報告 |
| 表現 | C-index 開發 0.837（0.817–0.858）、驗證 0.848（0.818–0.878）；calibration P>0.05；AUPRC 未報告 |

### 3.4 Liu 等人 2022 — A novel risk model based on white blood cell-related biomarkers for acute kidney injury prediction in patients with ischemic stroke admitted to the intensive care unit（Front Med 9:1043396）

來源：[DOI](https://doi.org/10.3389/fmed.2022.1043396)；[PMC9790932](https://pmc.ncbi.nlm.nih.gov/articles/PMC9790932/)

| 項目 | 內容 |
|---|---|
| 資料 | MIMIC-IV v1.0（2008–2019）訓練；eICU-CRD（版本未報告）驗證 |
| 流程 | 訓練 1,994、驗證 2,375。逐步人數未於正文報告 |
| 納入／排除 | 缺血性中風 ICD；≥18 歲；排除住院 <48h、重複 ICU／住院、ESRD、缺 WBC 指標者。CKD 未排除 |
| AKI 定義 | KDIGO，只用 SCr，「in the first 48 h of their ICU admission」。基線未報告 |
| 時間設計 | 檢驗值取入 ICU 後第一次結果；結果窗為 ICU 前 48h，與特徵時間重疊 |
| 早期 AKI／出院死亡 | 未報告 |
| 發生率 | 28.4%（567/1,994）／33.2%（788/2,375） |
| 模型 | 單變量 → 多變量 LR，保留 4 個 WBC 衍生指標 |
| 表現 | AKI AUROC 0.779（CI 未報告）；AUPRC、calibration 未報告 |

### 3.5 Zhang 等人 2022 — Machine learning for the prediction of acute kidney injury in critical care patients with acute cerebrovascular disease（Ren Fail 44:43–53）

來源：[DOI](https://doi.org/10.1080/0886022X.2022.2036619)；[PMC8856083](https://pmc.ncbi.nlm.nih.gov/articles/PMC8856083/)

| 項目 | 內容 |
|---|---|
| 資料 | MIMIC-III v1.4（2001–2012）；外部驗證為福建醫科大學附一院 499 人（2016–2021） |
| 族群 | ICD-9 430–434、852–854（含出血性、缺血性中風與外傷性出血） |
| 納入／排除 | 排除 <18 或 >90 歲；ICU <48h 或 >60 天；資料不全。首次 ICU、ESRD：未報告 |
| 流程 | 最終 MIMIC 2,935、本地 499。逐步人數未報告 |
| AKI 定義 | KDIGO 只用 SCr。原文明說「Urine volume was not included … due to incomplete datasets」。基線為「ICU 入住後最低值」 |
| 時間設計 | 特徵為前 24h 第一個值；結果窗未明確定義 |
| 發生率 | MIMIC 18.3%（536/2,935）；本地 61.7% |
| 前處理 | 缺值直接補 0；偏態變數 log 轉換；無 class imbalance 處理 |
| 模型／驗證 | XGBoost、AdaBoost、RF、LR、MLP；50/25/25 切分；提及 5-fold CV |
| 表現 | XGBoost 內部 0.880（0.831–0.929）、外部 0.780；LR 內部 0.850。AUPRC 未報告 |

**評註（推論）**：基線取「ICU 期間最低值」用到了未來資訊；排除條件 ICU ≤60 天也用到了未來資訊；特徵清單中還有「died after discharge」。這幾點都可能造成資訊洩漏。

### 3.6 She 等人 2023 — Prediction of Acute Kidney Injury in Intracerebral Hemorrhage Patients Using Machine Learning（Neuropsychiatr Dis Treat 19:2765–2773）

來源：[DOI](https://doi.org/10.2147/NDT.S439549)；[PMC10723589](https://pmc.ncbi.nlm.nih.gov/articles/PMC10723589/)

| 項目 | 內容 |
|---|---|
| 資料 | MIMIC-III（版本未報告）；無外部驗證 |
| 流程 | ICD-9 431 共 1,366 → 排除 <18 歲 1、無生命徵象 71、無檢驗 20、無 GCS 2、無連續肌酸酐 59 → 1,213 |
| 首次 ICU／ESRD／LOS | 未報告；慢性腎病（7.3%）作為共變數 |
| AKI 定義 | 稱 KDIGO，但只描述 SCr；UO、基線未報告 |
| 時間設計 | 入院第一天的第一個血液樣本；結果為住院期間 |
| 發生率 | 29.3%（356/1,213） |
| 前處理 | 缺失、填補、class imbalance：未報告 |
| 模型／驗證 | 6 種模型；70/30 切分；5-fold CV |
| 表現 | 驗證集 RF 0.698（0.638–0.759），訓練集 1.000；XGBoost 0.663；LR 0.629 |

### 3.7 Tian 等人 2023 — Predictive model of acute kidney injury after spontaneous intracerebral hemorrhage: A multicenter retrospective study（Eur Stroke J 8:747–755）

來源：[DOI](https://doi.org/10.1177/23969873231184667)；[PMC10472951](https://pmc.ncbi.nlm.nih.gov/articles/PMC10472951/)

| 項目 | 內容 |
|---|---|
| 資料 | 華西醫院（2010–2019）開發與內部驗證；另 3 家中國醫院外部驗證（非 MIMIC） |
| 流程 | 9,649 納入／908 排除。開發 4,130、內部 1,771（70/30）；外部 1,916／1,098／734。逐步人數只在圖中 |
| 納入／排除 | ≥18 歲；排除先前 ICH、繼發性 ICH、無 AKI 紀錄、既有腎衰竭或 CKD |
| AKI 定義 | KDIGO 只用 SCr（48h 內 ≥0.3，或住院期間 ≥1.5 倍）。基線未報告 |
| 時間設計 | 入院 24h 內第一個值；結果為住院期間 |
| 發生率 | 開發 14.3%；外部 6.8–20.6% |
| 特徵 | 40 → 24（專家判斷）→ LASSO 14 → stepwise LR 9 個（含 mannitol、GCS、入院肌酸酐） |
| 前處理 | 缺失 >20% 刪除；每中心各自以 KNN 填補 |
| 表現 | ICH-AKIM 內部 0.816（0.788–0.843）；外部 0.776–0.821；HL p=0.304 |

### 3.8 Gao 等人 2025 — Association between early coagulation disorders and the risk of severe acute kidney injury in traumatic brain injury patients: a retrospective cohort study using the MIMIC-IV database（Front Neurol 15:1407107）

這是關聯性研究，不是預測模型。放入本回顧是因為它的時間設計可以作為對照。

來源：[DOI](https://doi.org/10.3389/fneur.2024.1407107)；[Frontiers 全文](https://www.frontiersin.org/articles/10.3389/fneur.2024.1407107/full)

| 項目 | 內容 |
|---|---|
| 資料 | MIMIC-IV v1.0 |
| 流程 | 2,382 TBI → 排除 ICU <24h 749、基線 AKI 604、ESRD 9、缺 APTT 25、缺 INR 1、缺 GCS 1 → 846 |
| 數字一致性 | 上述排除加總後應剩 993，與 846 不符（原文不一致） |
| AKI 定義 | KDIGO Cr＋UO；結果為嚴重 AKI（stage 2–3）。基線與 UO 體重未報告 |
| 時間設計 | 結果為入 ICU 7 天內嚴重 AKI；追蹤至嚴重 AKI 或第 7 天 |
| 早期 AKI | 排除「AKI at baseline」（604 人） |
| 出院／死亡 | 未報告 |
| 發生率 | 嚴重 AKI 187/846（22.10%）；未分 UO／Cr |
| 模型 | Cox；Model 2 HR 1.40（1.04–1.89）。無 AUROC |

### 3.9 Zhao 等人 2024 — Association between serum calcium level and the risk of acute kidney injury in ICU patients with subarachnoid hemorrhage: a retrospective cohort study（Front Neurol 15:1433653）

這是關聯性研究，放入本回顧作為 SAH 族群在 Cr+UO 定義下的發生率參考。

來源：[DOI](https://doi.org/10.3389/fneur.2024.1433653)；[PMC11670206](https://pmc.ncbi.nlm.nih.gov/articles/PMC11670206/)

| 項目 | 內容 |
|---|---|
| 資料 | MIMIC-III＋MIMIC-IV（版本未報告） |
| 納入／排除 | ≥18 歲；首次 ICU；自發性 SAH；ICU >24h。排除 RRT、ESRD、入院 24h 內 AKI |
| 流程 | 最終 1,128；逐步人數只在圖中 |
| AKI 定義 | KDIGO Cr（48h ≥0.3 或 7 天 ≥1.5 倍）＋ UO（<0.5 mL/kg/h 持續 6h）。基線與體重未報告 |
| 時間設計 | 追蹤自首次 ICU 至出院或 AKI；死亡處理未報告 |
| 發生率 | 457/1,128（40.5%）；未分 UO／Cr |
| 前處理 | 有填補，方法未在正文說明 |

### 3.10 Kim 等人 2025 — Development and Validation of a Machine Learning Model for Early Prediction of Acute Kidney Injury in Neurocritical Care（Diagnostics 15:2061）

來源：[DOI](https://doi.org/10.3390/diagnostics15162061)；[PMC12385729](https://pmc.ncbi.nlm.nih.gov/articles/PMC12385729/)

| 項目 | 內容 |
|---|---|
| 資料 | 三星醫療中心神經外科 ICU，2013–2019（單中心，非 MIMIC）；無外部驗證 |
| 族群 | 接受高滲透壓治療（mannitol／高張鹽水）者；排除 <18 歲、已接受 RRT 的 ESRD、DNR 等。最終 4,886 |
| AKI 定義 | AKIN（SCr ≥0.3 或 ≥50%），不使用 UO；基線未報告 |
| 時間設計 | 初始檢驗取入 ICU 12h 內。但部分特徵（最大氯、最大滲透壓、delta chloride）取自整個 ICU 期間，可能涵蓋 AKI 發生後 |
| 發生率 | 813/4,886（16.6%） |
| 前處理 | 完整個案 vs KNN 填補；SMOTE／ROSE |
| 模型／驗證 | 80/20；10-fold CV |
| 表現 | RF＋KNN 測試 AUROC 0.86（0.82–0.91）；LR 0.814；Youden 閾值在測試集上選定 |

### 3.11 一般 ICU 方法學對照（3 篇）

#### (a) Zimmerman 等人 2019 — Early prediction of acute kidney injury following ICU admission using a multivariate panel of physiological measurements（BMC Med Inform Decis Mak 19:16）

來源：[DOI](https://doi.org/10.1186/s12911-019-0733-z)；[PMC6354330](https://pmc.ncbi.nlm.nih.gov/articles/PMC6354330/)

- **資料與族群**：MIMIC-III（2001–2012）。條件為 ≥18 歲、入 ICU 後 72h 有肌酸酐；排除 eGFR(MDRD) <60 的 CKD。最終 23,950 人；逐步人數未報告。
- **時間設計（landmark）**：特徵取 ICU 第 1 天，結果為第 2–3 天新發 AKI。
- **AKI 定義**：只用 SCr（≥50% 或 ≥0.3）。
- **基線**：入 ICU 前基線依 KDIGO 以年齡、種族、性別回推（MDRD）。
- **早期 AKI**：以 Day 1 最大值與回推基線比較，判定 Day 1 已有 AKI 者排除。之後以 Day 2–3 最大值對 Day 1 最小值判定新發 AKI。
- **發生率**：16.5%（3,945/23,950）。
- **前處理**：缺失 >20% 的變數刪除，其餘以 MICE 填補；以 backward selection 選變數。
- **驗證與表現**：5-fold CV 重複 10 次。AUROC：LR 0.783、RF 0.779、MLP 0.796。

#### (b) Alfieri 等人 2023 — Continuous and early prediction of future moderate and severe Acute Kidney Injury in critically ill patients（PLoS One 18:e0287398）

來源：[DOI](https://doi.org/10.1371/journal.pone.0287398)；[PMC10368244](https://pmc.ncbi.nlm.nih.gov/articles/PMC10368244/)

- **資料**：開發用 MIMIC-III v1.3 與 AmsterdamUMCdb；外部驗證用 eICU 與義大利 Margherita Tre。共 16,760 個 ICU stay；納入再入院。
- **排除條件**：
  - ICU 前 12h 內已有 stage 2/3 AKI 或已開始 RRT；
  - 基線 SCr <0.5；
  - UO／心率／MAP 連續缺失 >4h，或檢驗缺失 >4 天。
- **AKI 與基線**：KDIGO Cr＋UO，預測 stage 2/3。基線為住院期間最低 SCr。
- **UO 與體重**：UO 以 adjusted body weight 標準化（以 IBW 加上實際體重的 0.4 倍差值）。
- **前處理**：以 forward-fill 補值，UO 最多補 4h、檢驗最多 4 天。
- **標籤**：陽性病人的資料在 AKI 發生時截斷；陰性病人使用整段 ICU 資料；每小時更新預測。
- **發生率**：stage 2/3 AKI 為 6–18%。多數資料集中 UO 觸發的 AKI 超過 55%，Margherita Tre 約 40%。
- **表現**：RF 內部 0.884；eICU 0.877；Margherita Tre 0.911。Brier 0.094。

#### (c) Hourani 等人 2026 — Forecasting ICU Acute Kidney Injury with Actionable Lead Time Using Interpretable Machine Learning（J Clin Med 15:1191）

來源：[DOI](https://doi.org/10.3390/jcm15031191)；[PMC12898506](https://pmc.ncbi.nlm.nih.gov/articles/PMC12898506/)。補充資料（包括流程圖 Figure S1）未閱讀。

- **資料**：MIMIC-IV（2008–2022，版本號未明示）與 eICU-CRD。
  - 時間外部驗證：MIMIC-IV 2020–2022 年入院者。
  - 地理外部驗證：eICU 美國東北區 7 家醫院。
- **納入／排除**：
  - 18–88 歲；
  - 排除 ICU 入住時已在 RRT 者；
  - 排除第一個預測截點前已符合 AKI 者；
  - 排除缺少 ESKD 或基線 AKI 狀態者。
- **時間設計**：rolling window，12h 特徵窗、2h gap、24h 結果窗，每 6h 更新一次；在首次 AKI 時截斷。
- **AKI 標籤**：使用 mimic-code KDIGO SQL，但改成只用時間點之前的資料。
  - 前 48h 與前 7 天最低 SCr 作為基線；
  - 沒有前值就不計算 SCr 標準；
  - UO 用該時段內記錄的體重，沒有體重則 UO 分期為缺失；
  - RRT 判為 stage 3。
- **規模與發生率**：開發集 51,833 個 ICU stay；以預測窗計，開發集中 11.9% 的窗為陽性。
- **前處理**：全部在訓練資料上擬合；缺失 >50% 的變數刪除；其餘不填補，交給 XGBoost 原生處理；以 SHAP 篩到 61 個特徵。
- **驗證**：patient-level 10-fold CV。
- **表現**：
  - AUROC：開發 0.88、時間驗證 0.84、地理驗證 0.82；
  - AUPRC：0.60、0.60、0.53；
  - Calibration：時間驗證 slope 0.94、CITL 0.074、ECE 0.008。
- **敏感度分析**：比較了 Cr-based 與 UO-based 的 AKI 定義，結果放在補充資料，本回顧未讀取。

### 3.12 補充：其他相關文獻（簡述）

- **Huang 等人 2025**（ICH，MIMIC-IV v3.0）：944 人，AKI 46 人（約 4.9%）。AKI 定義、時間窗、前處理均未清楚報告；最佳組合模型 AUROC 0.764，無 CI（[DOI](https://doi.org/10.1097/MD.0000000000046301)；[PMC12689106](https://pmc.ncbi.nlm.nih.gov/articles/PMC12689106/)）。報告品質不足，不列入總表比較。
- **Kellum 等人 2015**（Pittsburgh，32,045 名 ICU 病人，僅讀摘要）：以 KDIGO Cr 及／或 UO 分類時，74.5% 發生 AKI；同時符合 Cr 與 UO 標準者，死亡與 RRT 風險最高（[DOI](https://doi.org/10.1681/ASN.2014070724)）。
- **Hoste 等人 2015**（AKI-EPI，97 個中心，僅讀摘要）：以完整 KDIGO 標準評估 ICU 第一週，AKI 為 1,032/1,802（57.3%，95% CI 55.0–59.6）（[DOI](https://doi.org/10.1007/s00134-015-3934-7)）。

---

## 4. 總表

縮寫：Cr = 肌酸酐標準；UO = 尿量標準；n.r. = 未報告。

| 研究 | 族群 | 資料 | 最終 N | AKI 定義 | 特徵窗 → 結果窗 | 早期 AKI 處理 | 發生率 | 最佳模型 | AUROC（內部／外部） |
|---|---|---|---|---|---|---|---|---|---|
| [Gu 2026](https://doi.org/10.3389/fmed.2026.1712221) | TBI | MIMIC-IV 3.0；eICU 2.0 | 2,986 | KDIGO（Cr/UO n.r.） | 0–24h → 整段 ICU | 未排除 | 68.5% | XGBoost | 0.775／0.620 |
| [Peng 2023](https://doi.org/10.1007/s12028-022-01606-z) | 中重度 TBI | MIMIC-IV 1.0；eICU 1.2 | 808 | KDIGO stage 3（Cr+UO+RRT） | 0–24h → 24h 後（模糊） | n.r. | 7.43% | RF | n.r.／0.819 |
| [Ma 2024](https://doi.org/10.1016/j.heliyon.2024.e25566) | 缺血性中風 | MIMIC-IV 2.1 | 2,089 | KDIGO Cr+UO | 第 1 天 → ICU 期間 | n.r. | 64.2% | LASSO-LR | 0.848（驗證）／無 |
| [Liu 2022](https://doi.org/10.3389/fmed.2022.1043396) | 缺血性中風 | MIMIC-IV 1.0；eICU | 1,994 | KDIGO Cr | 首次檢驗 → ICU 前 48h | n.r. | 28.4% | LR | 0.779／n.r. |
| [Zhang 2022](https://doi.org/10.1080/0886022X.2022.2036619) | 急性腦血管病 | MIMIC-III 1.4；本地 | 2,935 | KDIGO Cr | 0–24h → n.r. | n.r. | 18.3% | XGBoost | 0.880／0.780 |
| [She 2023](https://doi.org/10.2147/NDT.S439549) | ICH | MIMIC-III | 1,213 | KDIGO（僅 Cr 描述） | 第 1 天 → 住院期間 | n.r. | 29.3% | RF | 0.698／無 |
| [Tian 2023](https://doi.org/10.1177/23969873231184667) | ICH | 中國 4 院 | 5,901＋3,748 | KDIGO Cr | 入院 24h → 住院期間 | 排除 CKD／腎衰竭 | 14.3% | LR | 0.816／0.776–0.821 |
| [Kim 2025](https://doi.org/10.3390/diagnostics15162061) | 神經外科 ICU＋高滲治療 | 韓國單中心 | 4,886 | AKIN Cr | 12h（部分為全程）→ n.r. | n.r. | 16.6% | RF | 0.86／無 |
| [Gao 2025](https://doi.org/10.3389/fneur.2024.1407107)* | TBI | MIMIC-IV 1.0 | 846 | KDIGO Cr+UO，stage 2–3 | 早期 → 7 天 | 排除基線 AKI | 22.1% | Cox | — |
| [Zhao 2024](https://doi.org/10.3389/fneur.2024.1433653)* | SAH | MIMIC-III+IV | 1,128 | KDIGO Cr+UO | 入院 → 出院或 AKI | 排除 24h 內 AKI | 40.5% | LR | — |
| [Zimmerman 2019](https://doi.org/10.1186/s12911-019-0733-z) | 一般 ICU | MIMIC-III | 23,950 | KDIGO Cr | Day 1 → Day 2–3 | 排除 Day 1 AKI（MDRD 基線） | 16.5% | MLP | 0.796（CV） |
| [Alfieri 2023](https://doi.org/10.1371/journal.pone.0287398) | 一般 ICU | MIMIC-III 1.3＋3 庫 | 16,760 stays | KDIGO Cr+UO，stage 2–3 | 連續 → ICU 期間 | 排除前 12h stage 2/3 | 6–18% | RF | 0.884／0.877、0.911 |
| [Hourani 2026](https://doi.org/10.3390/jcm15031191) | 一般 ICU | MIMIC-IV＋eICU | 51,833 stays（開發） | KDIGO Cr+UO+RRT | 12h＋2h gap → 24h | 排除截點前 AKI 與未知狀態 | 11.9%（窗） | XGBoost | 0.88／0.84、0.82 |
| **本專案** | ABI（6 亞型） | MIMIC-IV 2.2 | 1,990（訓練 1,986） | KDIGO Cr+UO+RRT | 0–24h → (24h, min(ICU 出院,168h)] | 排除 24h 前已觀察到的 AKI | 61.5%（UO 觸發 79%） | Advanced LR | 0.651（test）；Gu 式對照 0.829 |

\* 關聯性研究，非預測模型。

---

## 5. 與本專案比較

本專案設計依本次任務描述整理（MIMIC-IV 2.2；7,580 → 排除 ESRD 136、透析依賴 8、24h 內離開 ICU 或死亡 1,428；landmark 24h；結果窗 (24h, min(ICU 出院,168h)]）。前次較嚴格的標記結果：納入 1,683 人，AKI 978 人（58%），其中 783 人由尿量觸發；早期 AKI 排除 2,422 人，其中 1,842 人由尿量觸發。

**2026-11-25 更新（基線改為「只排除已觀察到的早期 AKI」）**：
- 排除步驟：早期 AKI 2,422；尿量 AKI 窗跨過第 24h 65；第 7 天前死亡且未觀察到 AKI 85；追蹤資料不足 1,446。
- 最終納入 **1,990** 人：AKI **1,224（61.5%）**，其中 966 人由 UO 觸發、258 人由 Cr 觸發；非 AKI **766** 人，其中 578 人在第 7 天前存活轉出 ICU，188 人完整追蹤到第 7 天。
- 納入者中有 307 人第 24h 基線無法完整確認（`baseline_confirmed=False`）。訓練用 1,986 人（另外 4 人在第 24h 即時資料中已顯示 AKI）。

### (a) UO 是否納入 KDIGO，以及 58% 是否合理

- **只用 Cr 的研究發生率明顯較低**：Zhang 18.3%、She 29.3%、Tian 14.3%、Liu 28.4%、Zimmerman 16.5%、Kim 16.6%（AKIN）（見總表各連結）。Zhang 明確表示因資料不完整而不使用 UO（[Zhang 2022](https://doi.org/10.1080/0886022X.2022.2036619)）。
- **使用 Cr+UO 的 MIMIC 研究**：Ma（缺血性中風，含第一天）64.2%（[Ma 2024](https://doi.org/10.1016/j.heliyon.2024.e25566)）；Zhao（SAH，已排除前 24h AKI）40.5%（[Zhao 2024](https://doi.org/10.3389/fneur.2024.1433653)）。Gu（TBI）為 68.5%，但定義不明（[Gu 2026](https://doi.org/10.3389/fmed.2026.1712221)）。
- **一般 ICU 的完整 KDIGO**：AKI-EPI 第一週 57.3%（[Hoste 2015](https://doi.org/10.1007/s00134-015-3934-7)，摘要）；Pittsburgh 74.5%（[Kellum 2015](https://doi.org/10.1681/ASN.2014070724)，摘要）。KDIGO 指引也說明加入 UO 會提高發生率（[KDIGO p.29](https://kdigo.org/wp-content/uploads/2016/10/KDIGO-2012-AKI-Guideline-English.pdf)）。
- **結論（推論）**：本專案已排除早期 AKI，且限定 ICU 停留 >24h、有完整觀察的病人，在這個條件下 58% 落在 Cr+UO 研究的範圍內（40–68%），屬合理。但有兩點需要注意：
  1. 80% 的陽性由 UO 觸發，比 Alfieri 在 stage 2/3 層級觀察到的「>55% 為 UO-AKI」更偏向 UO（[Alfieri 2023](https://doi.org/10.1371/journal.pone.0287398)）。推測主要是 stage 1 的 6 小時 UO 標準造成。KDIGO 也承認 UO 標準的效度較弱（[KDIGO p.21](https://kdigo.org/wp-content/uploads/2016/10/KDIGO-2012-AKI-Guideline-English.pdf)）。
  2. 「完整觀察」條件會偏選病情較重、記錄較密集的病人（推論），使發生率高於全體 ABI 病人。
- **幾乎沒有研究分開報告 UO 與 Cr 觸發的比例。** 只有 Alfieri 給了比例，Hourani 做了 Cr／UO 定義的敏感度分析（[Hourani 2026](https://doi.org/10.3390/jcm15031191)）。本專案分開報告即屬加分。

### (b) Landmark 設計與「ICU 期間 AKI」設計：如何避免既有 AKI 造成的標籤洩漏

- **「ICU 期間任何時間 AKI」設計，同時又使用前 24h 特徵**：包括 Gu、Ma、She、Tian、Liu（Liu 的結果窗只有前 48h），以及 Zhang（結果窗未定義）。這些研究都沒有排除特徵窗內已經發生的 AKI（各篇連結見總表）。Gu 最重要的預測因子正是第一天最低 UO（[Gu 2026](https://doi.org/10.3389/fmed.2026.1712221)），這使模型的一部分「預測」其實是在偵測已經發生的 AKI（推論）。
- **明確避免洩漏的作法**：
  - Zimmerman：Day 1 特徵，排除 Day 1 已有 AKI（以 MDRD 回推的入 ICU 前基線判定），結果為 Day 2–3（[Zimmerman 2019](https://doi.org/10.1186/s12911-019-0733-z)）。
  - Hourani：特徵窗後留 2h gap，排除截點前已符合 KDIGO 者，並排除基線 AKI 狀態不明者（[Hourani 2026](https://doi.org/10.3390/jcm15031191)）。
  - Alfieri：排除前 12h 已達 stage 2/3 者，陽性病人的資料在發生時截斷（[Alfieri 2023](https://doi.org/10.1371/journal.pone.0287398)）。
  - Gao（TBI）、Zhao（SAH）：排除基線 AKI 或 24h 內 AKI（[Gao 2025](https://doi.org/10.3389/fneur.2024.1407107)；[Zhao 2024](https://doi.org/10.3389/fneur.2024.1433653)）。
- **本專案的位置**：本專案與 Zimmerman 的 landmark 設計最接近，而且結果窗的 UO 視窗必須完全落在第 24 小時之後，比 Zimmerman 更嚴。差別在於本專案只排除「已觀察到」的早期 AKI，不要求證明前 24h 沒有 AKI。這與 Zimmerman 和 Gao 的作法相同；Hourani 則更嚴，會排除基線狀態不明者。
  - 推論：未觀察到的早期 AKI（例如前 24h 沒有肌酸酐前值、UO 記錄不足）可能在 24h 後才被偵測，進而被標成「新發」。前次早期 AKI 排除了 2,422 人，量體很大，代表這個機制值得量化。

### (c) ICU 出院與死亡的 censoring

- **ABI 文獻**：Gu、Ma、She、Tian、Liu、Zhang、Peng、Kim 均未報告死亡或出院的處理方式。Gao 寫「追蹤至嚴重 AKI 或第 7 天」，Zhao 寫「追蹤至出院或 AKI」，兩者都沒有交代死亡（各連結見第 3 節）。
- **一般 ICU 文獻**：
  - Alfieri 把「整段 ICU 未發生 AKI」直接設為陰性（[Alfieri 2023](https://doi.org/10.1371/journal.pone.0287398)）。
  - Hourani 的每個預測窗只存在於病人仍在 ICU 的期間，並在首次 AKI 時截斷；死亡如何處理未在正文說明（[Hourani 2026](https://doi.org/10.3390/jcm15031191)）。
  - Zimmerman 以「72h 時仍有肌酸酐」為納入條件，等於隱含排除了早期死亡或出院者（[Zimmerman 2019](https://doi.org/10.1186/s12911-019-0733-z)）。
- **本專案**：存活出院視為陰性、死亡設為 censored 並排除、資料不足設為 unknown 並排除。這比文獻透明，但被排除者可能與分析對象有系統性差異（選擇偏差，推論）。
- **文件不一致需先處理**：`docs/SPEC.md` 第 6 點與 `docs/PROTOCOL.md` 寫的是「168h 前離開 ICU 且無 AKI → censored，不是陰性」。這與本次描述的「存活出院 → 陰性」相反。此外，PROTOCOL.md 的尿量區間上限寫 ≤2h，與本次描述的 ≤6h 也不同。兩份文件應與實際程式同步。

### (d) 樣本數比較

- **MIMIC 系 ABI 研究的最終 N**：Peng 808、Gao 846、She 1,213、Zhao 1,128、Liu 1,994、Ma 2,089、Zhang 2,935、Gu 2,986。非 MIMIC 的 Tian 開發加內部驗證共 5,901。
- **本專案最終 1,990 人（前次 1,683）**，比單一亞型的 MIMIC 研究（808–2,986）稍多或相當。
- **納入比例的拆解**（以前次數字相減推得，假設各步驟互斥）：
  - 7,580 − 136 − 8 − 1,428 = 6,008；
  - 再扣除早期 AKI 2,422，剩 3,586；
  - 最終 1,683，約占 6,008 的 28%；
  - 其餘約 1,903 人因死亡 censoring 或資料不足被排除。
- 978 個事件對 LR／RF／XGB 足夠。但被排除者比分析對象還多，因此必須報告被排除者的特徵與流程圖。

### (e) 前處理差異

| 面向 | 本專案 | 文獻對照 |
|---|---|---|
| 缺失門檻 | >20% 刪除（fold 內） | Gu、Zimmerman、Tian 同為 >20%；Hourani 為 >50%（[Gu](https://doi.org/10.3389/fmed.2026.1712221)；[Zimmerman](https://doi.org/10.1186/s12911-019-0733-z)；[Tian](https://doi.org/10.1177/23969873231184667)；[Hourani](https://doi.org/10.3390/jcm15031191)） |
| 填補 | median＋missing indicator | Gu、Zimmerman 用 MICE；Tian、Kim 用 KNN；Zhang 補 0；Alfieri 用 forward-fill；Hourani 不填補（XGB 原生） |
| 離群值 | 1/99 截斷 | Gu 1/99；Ma 0.5/99.5（[Ma](https://doi.org/10.1016/j.heliyon.2024.e25566)） |
| 不平衡 | class weight | Gu 用 class weight；Kim 用 SMOTE／ROSE |
| 特徵選擇 | 不做 LASSO | Gu 用 LASSO＋Boruta＋LR；Ma 用 LASSO；Peng 用 RFE；Tian 用 LASSO＋stepwise |
| 切分 | 60/20/20 患者層級，訓練集 5-fold CV | Gu 70/30；She 70/30；Zhang 50/25/25；Kim 80/20；Hourani patient-level 10-fold |
| 前處理擬合範圍 | 只在訓練 fold 內 | 只有 Hourani 明確說明在訓練資料上擬合；Gu 等多數研究看起來是在切分前對全體資料處理 |
| 閾值選擇 | 驗證集 Youden | Kim 在測試集上選 Youden 閾值（[Kim](https://doi.org/10.3390/diagnostics15162061)） |

結論（推論）：本專案在避免前處理洩漏上比多數 ABI 文獻嚴謹。主要差異是 20% 門檻可能刪掉臨床上重要、但檢驗頻率較低的變數，以及 median 填補與 MICE 的差別。

---

## 6. 建議

1. **把 UO-only AKI 分開報告，並做兩個敏感度分析：Cr-only 結果與 KDIGO stage ≥2 結果。** 依據：KDIGO 承認 UO 標準驗證較弱（[KDIGO p.21](https://kdigo.org/wp-content/uploads/2016/10/KDIGO-2012-AKI-Guideline-English.pdf)）；Hourani 以 Cr 與 UO 定義做敏感度分析（[Hourani 2026](https://doi.org/10.3390/jcm15031191)）；Alfieri 與 Gao 以 stage 2–3 為目標（[Alfieri 2023](https://doi.org/10.1371/journal.pone.0287398)；[Gao 2025](https://doi.org/10.3389/fneur.2024.1407107)）；Kellum 指出同時符合 Cr 與 UO 者預後最差（[Kellum 2015](https://doi.org/10.1681/ASN.2014070724)，摘要）。具體做法：在 Table 1 報告 Cr-only、UO-only、兩者皆有、RRT 的人數，以及各 stage 分布；主要結果之外，再報告 Cr-only AKI 與 stage ≥2 AKI 的 AUROC／AP。
2. **針對 UO 演算法做敏感度分析。**
   - 改用 mimic-code 的計算規則：無單一間隔上限，6h 速率要求 6 ≤ 記錄時數 < 12（[kdigo_uo.sql](https://github.com/MIT-LCP/mimic-code/blob/e3e0310d9ad49dfba7947f630a55e4c7fdfa68f2/mimic-iv/concepts/organfailure/kdigo_uo.sql)）。
   - 改用 adjusted body weight（[Alfieri 2023](https://doi.org/10.1371/journal.pone.0287398)）。KDIGO 也把體重選擇列為未解問題（[KDIGO p.21](https://kdigo.org/wp-content/uploads/2016/10/KDIGO-2012-AKI-Guideline-English.pdf)）。
   - 報告兩種作法下發生率與 UO 觸發比例的變化。
3. **為早期 AKI 排除增加一個「需要無 AKI 證據」的敏感度版本**，例如要求第 24 小時前有肌酸酐比較基準，且前 24h 有足夠的 UO 覆蓋。依據：Hourani 排除基線 AKI 狀態不明者（[Hourani 2026](https://doi.org/10.3390/jcm15031191)）；Zimmerman 以 MDRD 回推基線判定入院 AKI（[Zimmerman 2019](https://doi.org/10.1186/s12911-019-0733-z)）。可另做 MDRD 回推基線的分析，但需註明 KDIGO 對未辨識 CKD 的警告（[KDIGO p.29](https://kdigo.org/wp-content/uploads/2016/10/KDIGO-2012-AKI-Guideline-English.pdf)）。
4. **出院與死亡的標籤政策**：先統一 SPEC／PROTOCOL 與實作的定義，再報告至少三個版本：
   - 現行：存活出院為陰性、死亡排除；
   - 存活出院不滿 168h 者排除（只保留完整 7 天追蹤）；
   - 以「AKI 或死亡」為複合結果。

   依據：ABI 文獻普遍未報告這部分（第 3 節），一般 ICU 研究則多把陰性定義為「整段 ICU 未發生 AKI」（[Alfieri 2023](https://doi.org/10.1371/journal.pone.0287398)）。報告多個版本可以呈現結果對標籤政策的敏感程度。
5. **報告完整流程圖，並比較被排除者與分析對象的特徵**，排除原因包括死亡、資料不足、早期 AKI。依據：多篇研究的流程數字無法對帳，例如 Gu 與 Gao 的加總不一致（[Gu 2026](https://doi.org/10.3389/fmed.2026.1712221)；[Gao 2025](https://doi.org/10.3389/fneur.2024.1407107)）。本專案被排除者多於分析對象（第 5(d) 節）。
6. **做一個「Gu 式」對照分析**：結果改為 ICU 全程 AKI，不排除早期 AKI，其他設定相同。以此量化 landmark 設計與早期 AKI 排除對 AUROC 的影響，也讓本專案能與 Gu 的 0.775 公平比較（[Gu 2026](https://doi.org/10.3389/fmed.2026.1712221)）。
7. **前處理敏感度**：另做一版缺失門檻 50%、XGBoost 不填補（原生處理缺值）的分析，對照 Hourani 的作法（[Hourani 2026](https://doi.org/10.3390/jcm15031191)），並列出因 >20% 門檻被刪除的變數。
8. **評估指標**：除了 AUROC，還要報告 AP（基準等於盛行率，前次約 0.58）、Brier、calibration slope／intercept。依據：ABI 研究幾乎沒有報告 AUPRC，calibration 多為圖或 HL 檢定（第 3 節）；Hourani 已示範 slope、CITL、ECE 的報告方式（[Hourani 2026](https://doi.org/10.3390/jcm15031191)）。
9. **未來外部驗證以 eICU-CRD 為優先**，但要預期效能下降：Gu 由 0.775 降到 0.620（[Gu 2026](https://doi.org/10.3389/fmed.2026.1712221)）；Peng 在 eICU 為 0.819，但事件只有 19 件（[Peng 2023](https://doi.org/10.1007/s12028-022-01606-z)）；Hourani 降到 0.82（[Hourani 2026](https://doi.org/10.3390/jcm15031191)）。也需事先確認 eICU 的尿量資料完整度，Alfieri 以「UO 連續缺失 >4h」作為排除條件（[Alfieri 2023](https://doi.org/10.1371/journal.pone.0287398)）。
10. **報告寫法**：在 PROPOSAL／論文中明確說明，本專案的 RRT 判定涵蓋非 CRRT 的透析，與 mimic-code 只用 CRRT 的作法不同（[kdigo_stages.sql](https://github.com/MIT-LCP/mimic-code/blob/e3e0310d9ad49dfba7947f630a55e4c7fdfa68f2/mimic-iv/concepts/organfailure/kdigo_stages.sql)）。也要說明 mimic-code 會把不可評估編成 0，本專案則標為 unknown，避免讀者誤以為本專案直接使用衍生表。

---

## 7. 參考文獻

1. KDIGO AKI Work Group. KDIGO Clinical Practice Guideline for Acute Kidney Injury. Kidney Int Suppl. 2012;2:1–138. https://kdigo.org/wp-content/uploads/2016/10/KDIGO-2012-AKI-Guideline-English.pdf
2. MIT-LCP. mimic-code, MIMIC-IV concepts（commit e3e0310d，2026-11-25 讀取）：
   - [kdigo_creatinine.sql](https://github.com/MIT-LCP/mimic-code/blob/e3e0310d9ad49dfba7947f630a55e4c7fdfa68f2/mimic-iv/concepts/organfailure/kdigo_creatinine.sql)
   - [kdigo_uo.sql](https://github.com/MIT-LCP/mimic-code/blob/e3e0310d9ad49dfba7947f630a55e4c7fdfa68f2/mimic-iv/concepts/organfailure/kdigo_uo.sql)
   - [kdigo_stages.sql](https://github.com/MIT-LCP/mimic-code/blob/e3e0310d9ad49dfba7947f630a55e4c7fdfa68f2/mimic-iv/concepts/organfailure/kdigo_stages.sql)
   - [weight_durations.sql](https://github.com/MIT-LCP/mimic-code/blob/e3e0310d9ad49dfba7947f630a55e4c7fdfa68f2/mimic-iv/concepts/demographics/weight_durations.sql)
   - [urine_output.sql](https://github.com/MIT-LCP/mimic-code/blob/e3e0310d9ad49dfba7947f630a55e4c7fdfa68f2/mimic-iv/concepts/measurement/urine_output.sql)
3. Gu Z, et al. Comparative machine learning to predict acute kidney injury in traumatic brain injury: a MIMIC-IV cohort with SHAP interpretation. Front Med. 2026;13:1712221. https://doi.org/10.3389/fmed.2026.1712221
4. Peng C, et al. A Machine Learning Approach for the Prediction of Severe Acute Kidney Injury Following Traumatic Brain Injury. Neurocrit Care. 2023;38:335–344. https://doi.org/10.1007/s12028-022-01606-z
5. Ma B, et al. Development of a nomogram to predict the incidence of acute kidney injury among ischemic stroke individuals during ICU hospitalization. Heliyon. 2024;10:e25566. https://doi.org/10.1016/j.heliyon.2024.e25566
6. Liu S, et al. A novel risk model based on white blood cell-related biomarkers for acute kidney injury prediction in patients with ischemic stroke admitted to the intensive care unit. Front Med. 2022;9:1043396. https://doi.org/10.3389/fmed.2022.1043396
7. Zhang X, et al. Machine learning for the prediction of acute kidney injury in critical care patients with acute cerebrovascular disease. Ren Fail. 2022;44:43–53. https://doi.org/10.1080/0886022X.2022.2036619
8. She S, et al. Prediction of Acute Kidney Injury in Intracerebral Hemorrhage Patients Using Machine Learning. Neuropsychiatr Dis Treat. 2023;19:2765–2773. https://doi.org/10.2147/NDT.S439549
9. Tian Y, et al. Predictive model of acute kidney injury after spontaneous intracerebral hemorrhage: A multicenter retrospective study. Eur Stroke J. 2023;8:747–755. https://doi.org/10.1177/23969873231184667
10. Gao Y, Li Y, et al. Association between early coagulation disorders and the risk of severe acute kidney injury in traumatic brain injury patients: a retrospective cohort study using the MIMIC-IV database. Front Neurol. 2025;15:1407107. https://doi.org/10.3389/fneur.2024.1407107
11. Zhao Z, et al. Association between serum calcium level and the risk of acute kidney injury in ICU patients with subarachnoid hemorrhage: a retrospective cohort study. Front Neurol. 2024;15:1433653. https://doi.org/10.3389/fneur.2024.1433653
12. Kim KS, et al. Development and Validation of a Machine Learning Model for Early Prediction of Acute Kidney Injury in Neurocritical Care: A Comparative Analysis of XGBoost, GBM, and Random Forest Algorithms. Diagnostics. 2025;15:2061. https://doi.org/10.3390/diagnostics15162061
13. Huang J, Xiao N. Machine learning-based prediction of acute kidney injury after intracerebral hemorrhage: Comparison of multiple model approaches. Medicine (Baltimore). 2025;104(49):e46301. https://doi.org/10.1097/MD.0000000000046301
14. Zimmerman LP, et al. Early prediction of acute kidney injury following ICU admission using a multivariate panel of physiological measurements. BMC Med Inform Decis Mak. 2019;19(Suppl 1):16. https://doi.org/10.1186/s12911-019-0733-z
15. Alfieri F, et al. Continuous and early prediction of future moderate and severe Acute Kidney Injury in critically ill patients: Development and multi-centric, multi-national external validation of a machine-learning model. PLoS One. 2023;18:e0287398. https://doi.org/10.1371/journal.pone.0287398
16. Hourani AZ, Jakubowska Z, Małyszko J. Forecasting ICU Acute Kidney Injury with Actionable Lead Time Using Interpretable Machine Learning: Development and Multi-Center Validation. J Clin Med. 2026;15:1191. https://doi.org/10.3390/jcm15031191
17. Kellum JA, et al. Classifying AKI by Urine Output versus Serum Creatinine Level. J Am Soc Nephrol. 2015;26:2231–2238. https://doi.org/10.1681/ASN.2014070724（僅讀摘要）
18. Hoste EA, et al. Epidemiology of acute kidney injury in critically ill patients: the multinational AKI-EPI study. Intensive Care Med. 2015;41:1411–1423. https://doi.org/10.1007/s00134-015-3934-7（僅讀摘要）
