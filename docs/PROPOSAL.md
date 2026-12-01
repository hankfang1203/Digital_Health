# 以早期臨床與神經重症特徵預測急性腦損傷患者之新發急性腎損傷

**Early Prediction of Incident Acute Kidney Injury in Patients with Acute Brain Injury Using Clinical and Neurological Features**

研究計畫書｜版本 3.0｜2026 年 11 月 25 日

研究設計：MIMIC-IV 回溯性世代研究與機器學習模型開發

## 摘要（Abstract）

急性腦損傷（acute brain injury, ABI）患者在重症照護期間可能併發急性腎損傷（acute kidney injury, AKI）。若能利用入加護病房初期資訊辨識後續風險，將有助於建立風險分層與監測策略。本研究擬使用 MIMIC-IV 2.2，納入具有急性腦損傷診斷的成人首次 ICU 住院患者，以入 ICU 後 0–24 小時且於第 24 小時前已可取得的資料，預測第 24 小時之後至第 7 天（168 小時）內的新發 AKI。AKI 依血清肌酸酐與尿量之 KDIGO 條件建立，並另外記錄腎替代治療；只排除第 24 小時前已觀察到的 AKI；存活轉出 ICU 且未發生 AKI 者為陰性，未發生 AKI 即死亡者為截尾，追蹤資料不足者為不明，不當作陰性。本研究比較入院前可知的靜態 Baseline 與加入第一天動態資料的 Advanced 特徵的增額預測價值，採 Logistic Regression、Random Forest 及 XGBoost，並以患者層級切分資料。評估包含 AUROC、AUPRC、校準、決策曲線及 SHAP 解釋。本計畫預期建立可重現的研究流程，釐清首日動態臨床資訊是否改善 AKI 風險預測；真實資料的收案已完成，可分析 1,990 人（見 4.9）；模型結果另行報告。

**關鍵字：** 急性腦損傷、急性腎損傷、MIMIC-IV、KDIGO、機器學習、可解釋人工智慧。

## 一、研究背景（Introduction）

急性腦損傷涵蓋創傷性腦損傷、顱內出血與急性缺血性中風等不同疾病。這些患者在 ICU 中的照護不僅涉及神經功能，也涉及全身血流動力學、電解質、體液及腎功能。神經重症中的腦與腎可能透過循環、發炎及治療相關機制彼此影響，因此 AKI 是值得關注的伴隨器官損傷。[1](https://doi.org/10.1186/s13054-023-04632-1)

既有研究已使用機器學習分析腦損傷患者的 AKI。Gu 等人以 MIMIC-IV 的 TBI 患者進行多模型比較及 SHAP 分析，提供本計畫在表格模型、判別能力、校準與解釋性方面的方法參考。其使用前 24 小時資料與 ICU 期間 AKI 終點；但該研究未排除特徵觀察期內已發生的 AKI。在本研究的 MIMIC-IV ABI 世代中，若採同樣的「ICU 期間 AKI」定義，65% 的 AKI 在第 24 小時前就已發生（中位數 16.6 小時），換言之首日特徵有一部分是在辨識已存在的 AKI。本計畫則排除第 24 小時前已觀察到的 AKI，結果期間限定到第 7 天；另保留 Gu 式設計作為對照，以量化兩者差異。[2](https://doi.org/10.3389/fmed.2026.1712221)

本研究將依周鴻杰醫師提供之研究提案，將族群擴展至多類 ABI，並明確分隔特徵觀察期與事件預測期。研究問題不僅是「哪個模型分數最高」，也包括「相對於靜態背景資訊，首日動態臨床資訊是否帶來可重現的預測改善」。

## 二、研究動機與重要性（Motivation and Significance）

本計畫聚焦三項問題。第一，若把 AKI 發生後的肌酸酐、尿量或處置納入預測輸入，模型可能是在辨識既有疾病，而非預測未來事件，因此需要嚴格的時間界線。第二，動態特徵相對於靜態特徵的增額價值尚須以相同患者、相同資料切分及相同模型家族公平比較。第三，MIMIC-IV 為常規照護資料，缺少檢驗或尿量紀錄不代表患者正常；資料可用性與標籤可信度必須先於模型訓練確認。

本研究的貢獻將是建立明確的時間性研究設計、保留不確定標籤，並以成對特徵實驗評估第一天動態臨床資料的價值。此計畫不預設複雜模型必然優於 Logistic Regression，也不以回溯性關聯推論治療的因果效果。

## 三、研究目的與研究問題（Objectives and Research Questions）

**主要目的：** 建立使用 ICU 前 24 小時資訊，預測 ABI 患者於 ICU 第 24–168 小時新發 AKI 的可重現模型。

1. **RQ1：資料可用性與事件比例。** 多少 ABI 患者具備足夠資訊判定第 24 小時無既有 AKI？在可判定且符合收案條件者中，第 24–168 小時新發 AKI 的比例為何？
2. **RQ2：族群差異。** AKI 與非 AKI 患者在早期人口學、生命徵象、檢驗及神經學資訊上有何差異？
3. **RQ3：增額預測價值。** 在相同患者切分下，Advanced（靜態＋首日動態）是否優於僅使用靜態 Baseline？LR、RF、XGBoost 的表現與校準有何差異？
4. **RQ4：模型解釋。** 哪些特徵與模型輸出關聯較強？其重要性是否在不同模型或 ABI 子群中一致？

主要研究假說為 首日動態特徵能改善相對於靜態 Baseline 的預測表現；若差異的信賴區間跨越零，將據實報告未觀察到明確改善，不預先宣告研究成功。

## 四、研究方法（Methods）

### 4.1 研究設計與資料來源

本研究採回溯性世代設計，第一階段僅使用目前正在下載之 **MIMIC-IV 2.2**。資料來源包括 hosp 與 icu 模組的人口學、住院、ICD 診斷、檢驗、生命徵象、輸入／輸出與處置紀錄。MIMIC-IV 的資料結構與使用方式依其資料集文件及原始資料論文設定。[3](https://physionet.org/content/mimiciv/2.2/)、[4](https://doi.org/10.1038/s41597-022-01899-x)

完整檔案驗證通過後才執行真實資料分析。缺失或未完整下載的表格將標記並跳過依賴步驟，不混入其他專案的患者子集。軟體測試可另使用明確標示的合成資料，但其樣本數與模型分數不視為研究結果。

### 4.2 研究族群與收排條件

**納入條件：** 年齡 >18 歲；每位患者在資料集中最早的一次 ICU 住院；同次住院有預先定義的急性 TBI、硬腦膜外／下出血、蜘蛛膜下腔出血、腦內出血或急性缺血性中風之 ICD-9/10 診斷。ABI 子型可重疊，不強迫分成互斥類別。

**排除或另列條件：**
- 本次住院開始至第 24 小時（含）已觀察到 AKI（依肌酸酐、尿量或 RRT 判定）；
- 已記錄末期腎病或透析依賴；
- 未能活著留在 ICU 直到預測時間點；
- 尿量 AKI 的判定窗跨越第 24 小時；
- 第 7 天前死亡且未發生 AKI（截尾）；
- 結果觀察不足（不明）。

首日資料不完整本身不作為排除理由，因為模型實際使用時，面對的正是所有「第 24 小時時尚無已知 AKI」的患者。是否能證明當時確實沒有 AKI，會另外記錄並做敏感度分析。截尾與不明者列入流程圖，不當作 AKI 陰性。

ICD 主要用於回溯性族群確認，並不能單獨證明 ABI 為 ICU 入院主因，或於第 24 小時前已完成診斷。因此，未具早期時間證據的 ABI 子型不直接納入模型特徵，僅作描述與子群分析。正式報告將列出代碼清單與其急慢性分類限制。

### 4.3 時間定義與主要終點

| 項目 | 本研究定義 |
|---|---|
| 時間起點 | ICU 入院時間 t=0 |
| 特徵觀察期 | 0≤t≤24 小時，且資料須已於第 24 小時前可取得 |
| 預測時間點 | t=24 小時 |
| 主要結果期間 | 24<t≤min(轉出 ICU, 168 小時)，僅追蹤此次 ICU |
| 主要終點 | 上述期間內首次符合操作型 KDIGO AKI 定義 |
| 正類／陰類 | AKI=1；存活轉出 ICU 或到第 7 天仍未偵測到 AKI，且觀察足夠=0 |

肌酸酐與尿量雖同時用於早期特徵與未來結果判定，但兩者所用時間不得混淆。對檢驗及量測特徵同時檢查 charttime 與 storetime；事後才登錄的資料不可成為當時的模型輸入。

### 4.4 AKI 定義與觀察不足處理

AKI 參考 KDIGO 2012：血清肌酸酐於 48 小時內增加 ≥0.3 mg/dL，或在七日範圍達參考值 ≥1.5 倍，或尿量 <0.5 mL/kg/h 持續至少六小時；另依肌酸酐、尿量與 RRT 紀錄記錄嚴重度。參考基準僅取當時之前的資料，不使用整次住院未來最低值。[5](https://kdigo.org/wp-content/uploads/2016/10/KDIGO-2012-AKI-Guideline-English.pdf)

實作參考 MIT-LCP 的臨床概念定義，但以本研究的時間界線與保守資料覆蓋規則處理標籤。[6](https://github.com/MIT-LCP/mimic-code/tree/main/mimic-iv/concepts) 尿量判定考慮體重、記錄區間與沖洗液。每位患者固定使用一個體重：入 ICU 前 14 天內最近一次的測量（含門診紀錄），若沒有，則用 ICU 內最早的體重。沒有紀錄不能當成零尿量。第一筆尿量只作為起點，之後每筆尿量平均分配到「與前一筆之間」的區間；區間超過六小時視為未觀察。以逐時及記錄時間點檢查六／十二／二十四小時視窗，而結果期的尿量事件，其判定窗必須完全落在第 24 小時之後。這些是資料操作假設，不等同於臨床連續監測。

MIMIC-IV 只在 ICU 內記錄尿量，因此只追蹤此次 ICU。存活轉出 ICU 或到第 168 小時仍未偵測到 AKI 者為陰性，但須同時符合以下觀察條件：
- 第 24 小時後至少有一次肌酸酐；
- 肌酸酐取樣間隔不超過 36 小時；
- 追蹤結束前 24 小時內有肌酸酐；
- 每個 ICU 日至少有一個完整的六小時尿量窗。

這些是研究上的「可判定性」條件，不是 KDIGO 診斷標準。第 168 小時前死亡且未發生 AKI 者為截尾。可能造成的選擇偏差，將在結果中完整呈現。

### 4.5 特徵建構

| 特徵集合 | 主要內容 |
|---|---|
| Baseline：靜態背景 | 年齡、性別、種族、可從本次住院前已出院的歷次紀錄確認的 CKD／糖尿病／高血壓／高血脂及病史可用性 |
| Advanced 加入：動態量測 | 心跳、血壓、呼吸速率、血氧、體溫、體重、肌酸酐、BUN、電解質、血糖、乳酸及其他可取得檢驗 |
| Advanced 加入：動態體液／支持 | 尿量與記錄覆蓋、已完成輸液量、早期已記錄升壓劑與機械通氣 |
| Advanced 加入：動態神經學／治療 | GCS 各分項、ICP、mannitol 及高張食鹽水使用 |

Baseline 僅包括靜態背景，不包含肌酸酐、尿量、生命徵象、GCS 或任何住院後的量測與處置。兩組都在第 24 小時、同一批符合資格的患者上比較。Advanced 加入首日動態資訊，連續量測以平均、最小、最大、最後值、標準差及趨勢建立表格特徵。罕見檢驗依訓練資料缺失率決定是否保留。未來才發生的感染、超過第 24 小時才完整取得的彙總值及未確認時間的出院診斷不作早期輸入。第一版不納入文字或影像模型。

### 4.6 資料切分與前處理

資料以患者為單位，依 AKI 標籤分層切成訓練／驗證／測試 60%／20%／20%，各組之間不得有相同患者。六個主要實驗共用同一份切分。

僅在訓練資料及其交叉驗證內部擬合：缺失率 >20% 的特徵排除、1st/99th percentile 裁切、中位數補值、缺失指標、標準化與類別編碼。類別不平衡以訓練折內權重處理。驗證集選擇模型與分類閾值，測試集保留至模型選擇完成後評估。

### 4.7 模型與實驗設計（Experiments）

| 實驗 | 特徵 | 模型 |
|---|---|---|
| E1／E2／E3 | Baseline：僅靜態 | LR／RF／XGBoost |
| E4／E5／E6 | Advanced：靜態＋0–24h 動態 | LR／RF／XGBoost |

LR 作為可解釋的比較基準；RF 與 XGBoost 評估非線性關係與交互作用。XGBoost 的方法基礎依其原始文獻。[7](https://arxiv.org/abs/1603.02754) 以訓練資料五折交叉驗證搭配有限網格搜尋選擇超參數；若事件不足，先調整可行折數並揭露，而不強行使用不可靠的設定。主要模型選擇依據為驗證集 average precision。

**主要分析：** 同一模型家族中加入首日動態特徵後的 AP 與 AUROC 差異，使用成對患者 bootstrap 信賴區間。另比較六個實驗的判別、校準與穩定性。

**敏感度與對照分析（已實作為僅改變標籤的設定）：**
- S1：只用肌酸酐判定 AKI；
- S2：KDIGO stage ≥2；
- S3：只納入能證明第 24 小時時沒有 AKI 的患者；
- G：Gu 式對照——預測 ICU 期間任何時間的 AKI，不排除早期 AKI。

後續另評估尿量區間上限、缺失率門檻、腎功能特徵依賴性，以及 ABI／CKD 子群。SOFA 需有同一 0–24 小時資料的完整計算後才納入比較，須確認所有組成資料在第 24 小時前已可取得。

### 4.8 評估與解釋方法

主要指標為 AUPRC（以 average precision 計算）與 AUROC；另提供 sensitivity、specificity、PPV、NPV、F1、accuracy、Brier score 及校準曲線。分類閾值以驗證集 Youden J 選擇後固定。採 1,000 次患者 bootstrap 估計主要指標與特徵增額差異的 95% 信賴區間。

以決策曲線分析作為探索性的臨床效益呈現；未經後續校準與驗證，不把 class-weighted 模型機率直接當成可用於醫療決策的風險。SHAP 提供整體特徵貢獻與個別預測解釋，並輔以 permutation importance；解釋代表模型關聯而非因果效果。[8](https://proceedings.neurips.cc/paper_files/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html)

RQ1 以收案流程與各狀態人數報告；RQ2 以中位數、四分位距、比例及缺失率描述，必要的推論統計應在樣本數確定後預先指定。子群分析屬探索性，不將小樣本差異視為已證實的族群優劣。

### 4.9 樣本數與可行性

本研究使用符合預先指定條件的全部可用患者。MIMIC-IV 2.2 收案流程（2026 年 11 月，排除依序進行）：
- **起點：** 首次 ICU 住院、具急性 ABI 的成人 7,580 人。
- **依序排除：**
  - ESRD 136 人；
  - 先前已依賴透析 8 人；
  - 24 小時內轉出 ICU 或死亡 1,428 人；
  - 第 24 小時前已觀察到 AKI 2,422 人；
  - 尿量 AKI 判定窗跨越第 24 小時 65 人；
  - 第 7 天前死亡且未發生 AKI 85 人；
  - 結果觀察不足 1,446 人。
- **納入分析：** 1,990 人，其中 AKI 1,224 人（61.5%），非 AKI 766 人。

AKI 中有 966 人由尿量標準、258 人由肌酸酐標準首先判定。若只用肌酸酐（S1），發生率為 16.6%（625/3,755），與文獻中「只用肌酸酐」及「合併標準」的 ABI 研究相符。上述方案修訂都是在任何模型評估之前、基於已記錄的可行性問題所做，並非為了提高分數。

## 五、預期結果與交付成果（Expected Outcomes）

1. 一套具明確時間定義、資料檢查及標籤不確定性處理的 ABI–AKI 研究流程。
2. ABI cohort 收案圖、特徵與標籤可用性統計，以及有明確分母的新發 AKI 比例。
3. 六組模型結果及 Advanced 相對於靜態 Baseline 的增額價值估計；無論改善與否均據實呈現。
4. 可重用的前處理資料、可指定 Baseline／Advanced 的訓練與儲存模型推論入口，以及 ROC／PR／校準／DCA 圖與 SHAP 解釋。
5. 可供後續外部驗證與臨床研究討論的分析報告。

**本節為預期成果，不是已完成的臨床實驗結果。** 合成資料的測試通過只能證明指定軟體路徑能執行，不能證明模型具有臨床效益。

## 六、研究限制與風險管理（Limitations）

單一資料來源限制外部可推廣性；回溯性 ICD 無法充分確認早期診斷與 ICU 入院原因。即使使用二十四小時觀察期，仍可能缺乏可靠的入院前腎功能基準，保守的陰性判定會降低樣本數並產生選擇偏差。尿量、體重與處置記錄可能不完整，區間假設仍需個案核對。提前死亡造成資訊性截尾，固定時間的二元分類無法完整處理競爭風險。轉出 ICU 後發生的 AKI 無法判定，因此「陰性」的意思是「觀察到的 ICU 期間內沒有 AKI」。多數 AKI 只符合尿量標準，因此除主要定義外，也並列報告只用肌酸酐與 stage ≥2 的結果。模型也可能學到照護與檢驗強度，而非單純生理風險。

本研究會報告各排除原因與缺失情況、保存一致切分、限制模型選擇對測試集的接觸，並避免將 SHAP 解讀為治療因果效應。外部資料、時間序列模型與前瞻性驗證列為後續工作。

## 七、倫理與資料管理（Ethics and Data Management）

使用經授權取得的去識別化 MIMIC-IV 資料，依資料使用協議保存與處理。原始患者資料與患者層級衍生檔不納入公開程式碼；公開內容以程式、方法及合成範例為主。研究是否需另行申請或取得機構審查認定，依執行機構規定辦理；本提案不自行宣告豁免。模型目前定位為回溯性研究工具。

## 八、預定時程（Tentative Timeline）

以下以必要資料完成下載並驗證後為起點，屬規劃時程。

| 階段 | 預定工作 |
|---|---|
| 第 1–2 週 | 資料可用性、ABI 代碼及 AKI 標籤核對、收案流程確認 |
| 第 3–4 週 | 特徵彙整、資料切分、Baseline 模型與前處理檢查 |
| 第 5–6 週 | 六組實驗、校準與解釋分析、成對比較 |
| 第 7–8 週 | 敏感度與子群分析、方法限制整理、報告與論文草稿 |

## 九、參考文獻（References）

1. Husain-Syed F, Takeuchi T, Neyra JA, et al. Acute kidney injury in neurocritical care. *Critical Care*. 2023;27:341. https://doi.org/10.1186/s13054-023-04632-1
2. Gu Z, Qian K, Wang X, Li M, Zhang B. Comparative machine learning to predict acute kidney injury in traumatic brain injury: a MIMIC-IV cohort with SHAP interpretation. *Frontiers in Medicine*. 2026;13:1712221. https://doi.org/10.3389/fmed.2026.1712221
3. Johnson A, Bulgarelli L, Pollard T, Horng S, Celi LA, Mark R. MIMIC-IV (version 2.2). *PhysioNet*. 2023. https://doi.org/10.13026/6mm1-ek67
4. Johnson AEW, Bulgarelli L, Shen L, et al. MIMIC-IV, a freely accessible electronic health record dataset. *Scientific Data*. 2023;10:1. https://doi.org/10.1038/s41597-022-01899-x
5. Kidney Disease: Improving Global Outcomes (KDIGO) Acute Kidney Injury Work Group. KDIGO Clinical Practice Guideline for Acute Kidney Injury. *Kidney International Supplements*. 2012;2:1–138. https://kdigo.org/wp-content/uploads/2016/10/KDIGO-2012-AKI-Guideline-English.pdf
6. MIT Laboratory for Computational Physiology. MIMIC Code Repository: MIMIC-IV clinical concepts. Accessed 2026-10-26. https://github.com/MIT-LCP/mimic-code/tree/main/mimic-iv/concepts
7. Chen T, Guestrin C. XGBoost: A Scalable Tree Boosting System. *Proceedings of KDD*. 2016:785–794. https://doi.org/10.1145/2939672.2939785
8. Lundberg SM, Lee SI. A Unified Approach to Interpreting Model Predictions. *Advances in Neural Information Processing Systems*. 2017;30. https://proceedings.neurips.cc/paper_files/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html
9. 周鴻杰（Hong-Jie Jhou）. *Machine learning algorithms for prediction of acute kidney injury in neurocritically ill patients with acute brain injury*. 使用者提供之 19 頁研究提案簡報，未標出版年。
