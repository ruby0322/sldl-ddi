# ogbl-ddi 期末 Demo 實作設計

盤點日 2026-12-12，工作樹 `demo`，HEAD `73cb885`。以下路徑相對於含 `AGENTS.md` 的 sldl-ddi 根目錄。本文是交接規格，列為「新增」的程式與指令尚待實作。先讀 `AGENTS.md`、`docs/superpowers/specs/2026-12-03-common-contract.md`。交付目標為 2026-12-17 的 7 分鐘預錄 Demo，主流程控制在 6:40，預留 20 秒。

## 1. 決策與故事

使用 **Python 離線匯出 + 本機靜態網頁**。一份小型、帶來源的 JSON 串接所有場景。錄影機只需瀏覽器及靜態檔案服務，不需 GPU、Jupyter、網路或模型環境。保留現有 Notebook 和 PNG 作備援。MVP 不訓練、不即時推論、不修改共用程式與實驗檔。

全程回答同一題「給 A 兩個候選，誰會排在前面？」先讓觀眾猜，再依序看共同鄰居、遊走、訊息聚合。接著只換一個候選，讓兩個學習模型出現分歧。最後把二選一放回十萬多個驗證負樣本中，再切到正式五個 seeds 的完整測試結果。這樣能分清三件事：模型使用哪些訊息、單一案例的排序，以及整體 Hits@20。

| 時間 | 操作與畫面 | 講者要點 |
|---|---|---|
| 0:00–0:40 | Dataset，切換全資料統計與 train，從 degree 分布點 A | 圖上沒有節點特徵，模型只能使用訓練邊和節點 ID 等允許的訊息 |
| 0:40–1:05 | Metrics，點選與門檻同分的玩具樣本 | 嚴格大於才命中，主指標 Hits@20 |
| 1:05–2:00 | 主案例，投票 B／C／平手，點 X、Y，CN 切到 AA | 對同一組共同鄰居加權仍然平手 |
| 2:00–3:00 | Node2Vec，沿兩條路線走，切換橋接玩具圖，再切到打分 | 遊走影響向量學習，打分時查向量 |
| 3:00–4:00 | GNN，B／C 切換，逐層傳訊，再比較 GCN | 兩個端點的完整鄰域不同，D 是其中一個例子 |
| 4:00–4:55 | 揭曉標籤和排名，換候選 E，再顯示各自 valid 門檻 | 排對一題仍可能沒命中，換候選後模型可以不同意 |
| 4:55–6:25 | 收起案例，Official → Edges 0.5 → Random → Official | 用相同測試指標比較均值與波動，交代每種切分改了什麼 |
| 6:25–6:40 | 定格三個主角、完整表入口與引用 | 本組 Official 上 GraphSAGE 均值最高，AA 與 node2vec 均值接近，波動不同 |

## 2. 現況與可重用邊界

| 位置 | 實際職責與使用方式 |
|---|---|
| `common/data.py` | 唯一資料入口 `load_ddi("official", seed=0)`，用 `train_edge_index` 取雙向訓練邊，用 `split_fingerprint` 驗證順序。其他情境沿用既有結果，禁止另切資料。 |
| `common/interface.py`、`seed.py`、`runner.py`、`io.py`、`cli.py`（均在 common） | `LinkPredictor.fit` 只收 train、valid 複本，`score` 收 CPU [N,2]，回傳對稱 [N]。runner 依 split 原順序分批存 pos/neg，最後寫 metrics。沒有通用 checkpoint 載入器。MVP 不呼叫 run、CLI 或 fit。 |
| `common/evaluate.py` | 真實 Hits 唯一計算入口 `evaluate(pos,neg)`，回傳字串鍵 10、20、50 的 fraction。正式圖只聚合已存指標。訓練指標採樣 train 正例配 valid 負例，不放入測試比較。 |
| `methods/link_prediction/{common_neighbors,adamic_adar,resource_allocation,power_law_cn,local_path}/` | 各自的 model.py、config.yaml、README 和已知圖測試供公式與參數核對。拓樸方法建立全圖矩陣，動畫用集合與權重分解即可，毋須反覆建矩陣。 |
| `methods/node_embedding/node2vec/` | model.py 的 Node2VecPredictor、LinkMLP、三份 config*.yaml。deepwalk 和 node2vec_ep300 是同層的薄子類，分別用 config_deepwalk.yaml、config_ep300.yaml。 |
| `methods/gnn/base.py`、`methods/gnn/{graphsage,gcn}/model.py` | 共用 GNNLinkModel、Encoder、PairPredictor，差異在 make_conv。訓練以 valid Hits@20 選權重，評估快取全圖表示。 |
| `methods/other/random_baseline/model.py` | 依 seed 和無向節點對產生對稱基線分數。只放正式比較，與 random 切分分開命名。 |
| `demo/utils.py` | 直接匯入 METHODS、FAMILIES、SCENARIOS、load_benchmark、summarize_benchmark、benchmark_table。plot_official、plot_scenario 作視覺參考。run_quick_case 會重新執行實驗，且只示範 valid 正負各前兩列，不能拿來抽主案例。 |
| `demo/demo.ipynb`、`demo/README.md`、`demo/figures/00_shared_real_case.png`、`01_official_benchmark.png`、`02_training_edges.png`、`03_data_splitting.png` | 重用六點布局、三組玩具圖、門檻題與正式圖。Notebook 預設 quick，錄影避免 Run All。下節說明手寫表格與執行紀錄的差異。 |
| `methods/{node_embedding/node2vec,gnn/graphsage}/` 的 walkthrough.ipynb、method_card.md 與附圖 | 參考橋接圖、三點鏈、訓練階段與引用。GraphSAGE 的 method_card_figure.py 是製圖腳本。不要執行 walkthrough 取正式分數。 |
| `tests/test_{data,evaluate,runner,cli,seed,node2vec}.py`、`methods/**/test_*.py` | 沿用指紋、洩漏、平手、順序、對稱性、遊走偏置和卷積語義測試。新測試另放 demo 專用檔。 |

**版本風險**：此工作樹的 `demo/`、`methods/node_embedding/`、`results/node_embedding/`、`tests/test_node2vec.py`、`output/` 尚未追蹤。只 checkout HEAD 會缺檔。實作前先盤點並保留原作者內容，交付時逐項核對封裝清單。不要批次加入整個目錄。demo/.gitignore 已忽略 quick_runs/。禁止提交 data/、任何 .pt、個人絕對路徑及快取。記錄來源檔 SHA-256，HEAD 無法單獨代表工作樹內容。

## 3. 已核對的資料與案例

### 3.1 Dataset

以共用 loader 讀取本機 ogbl-ddi，Official seed 0 指紋 `2fd5f8c0449c19e7`。4,267 個節點，1,334,889 條無向正邊，無節點特徵。Official 為 protein-target split。

| 官方切分 | 正邊 | 評估負例 |
|---|---:|---:|
| train | 1,067,911 | 無固定評估負例欄位 |
| valid | 133,489 | 101,882 |
| test | 133,489 | 95,599 |

雙向 train 索引有 2,135,822 欄，平均 degree 約 500.54。總正邊數含留出邊。總覽用分割長條與 train degree 直方圖（每 100 一箱，含零，最後一箱涵蓋最大值），標出 A、B、C；只在 train 上建鄰域。放大時切到六點圖，標「選取 6 節點／7 條訓練邊」，避免在瀏覽器畫百萬條線。節點數字是 OGB index。mapping 說明中的 DDI 描述涵蓋額外邊，不作輸入。評估負例不代表臨床已確認沒有交互作用。

### 3.2 固定 Quick 來源與舊表差異

指定 `demo/quick_runs/20261211T153000Z-e7257254/<family>/<method>/official/seed0/`，三法共用同一 run ID。已讀取本機三個 Quick 目錄共七份 scores_valid.pt，以共用 evaluate 核對各自 valid Hits，均與對應 metrics.json 一致。Quick 的 node2vec 為 10 embedding + 30 scorer epochs，GraphSAGE 為 5 epochs，AA 無訓練。正式 node2vec 設定為 100 + 最多 500，GraphSAGE 最多 200，均有驗證選模。

Notebook 揭曉 Markdown 的 GraphSAGE 0.828、−6.414 符合 `20261209T075657Z-6bcf7491`，與其輸出顯示的 12 月 11 日 run 不符。`20261209T075517Z-2c6fbc16` 只有 AA。禁止按修改日期、單一模型或分數挑檔。舊 run 同 seed 仍有差異，原因未驗證。使用下表作回歸核對，UI 從檔案產生。原 Notebook 未改，備援時避開過時表格。

### 3.3 主案例與補充案例

主案例為原 Notebook 與 PNG 的 A=1145、B=3313、C=219、X=82、Y=1360、D=15。完整 train degree 依序為 **14、648、1553、442、753、427**。六點誘導圖恰有 AX、AY、BX、BY、CX、CY、BD。全 train 的 A–B 和 A–C 共同鄰居均恰為 {82,1360}。D 只在這六點內僅連 B。A–B 在 valid.edge[2130]，A–C 在 valid.edge_neg[16085]，原列為 [219,1145]。所有索引從 0 開始。

**充分性判斷**：主案例足以解釋 AA 的平手、兩種學習方法如何取得不同訊息，無法展示兩者排序分歧，也無法證明 D 的貢獻。原 Quick 範例 (722,548)、(874,3436)、(0,58)、(0,84) 可驗證索引和分數讀取，未共用同一個正負對照錨點。另保留現有玩具題，分別解釋 degree 權重、遊走偏置、聚合與評估。

**建議新增一個已查證的分歧案例**。固定 A–B，依 valid.edge_neg 原列順序找含 A 且 node2vec 和 GraphSAGE 對正例優先與否判斷不同的首列，得到 [24,1145]，索引 1997，記作 E=24。A–E 無共同鄰居。這是事後依 Quick valid 排序挑的教學反例，畫面要明示選取條件，不能據此推估頻率。匯出時固定 ID，禁止重新搜尋更好看的案例。所有候選均檢查不在 train。

| Quick official seed 0，valid | A–B 正例 | A–C 負例 | A–E 負例 | 第 20 高負分 | 主題／換 E 後優先者 |
|---|---:|---:|---:|---:|---|
| AA 拓樸分數 | 0.315133 | 0.315133 | 0 | 93.192024 | 平手／B |
| node2vec sigmoid | 0.166239 | 0.118377 | 0.217733 | 0.975204 | B／E |
| GraphSAGE logit | 0.708179 | −6.692142 | −8.072626 | 4.333312 | B／B |

同列比較、原始精度判斷，表格取六位。三法的 A–B **均未超過各自完整 valid 負例池的門檻**。切換 C／E 不改池、不改 A–B 分數。不要把二選一正確率叫 Hits@20，也不要把 sigmoid 當校準過的藥物風險。沒有正式逐對分數、正式 checkpoint、原始遊走軌跡或移除 D 的實驗。禁止把 Quick 排序寫成正式五個 seeds 的共識。

## 4. 畫面、互動與資料真實性

### 共用舞台

16:9，繁中講解、英文方法名，左側固定 SVG，右側逐步更新公式、分數和一句結論，下方放播放、暫停、上一步、下一步、重播、揭曉和進度。六點正規化座標 X(0.12,0.52)、A(0.50,0.52)、Y(0.88,0.52)、B(0.50,0.29)、C(0.50,0.79)、D(0.50,0.08)。訓練邊實線，候選用帶問號的虛線弧，揭曉前 B、C 同樣式。換 E 時切到獨立對照卡，顯示 A–E 交集為空，勿把 C 的連線留給 E。不要讓投票、浮窗、無障礙文字、順序或顏色提前洩漏答案。

沿用 FAMILIES 的青綠、赭、靛、灰，並配合符號及文字。圖內每一塊資料都標出來源，同畫面可有多種徽章。

| 徽章 | 可顯示內容 | 禁止推論 |
|---|---|---|
| Train 實圖／公式推導 | 真實訓練邊、degree、共同鄰居、由公式算出的個別貢獻 | 畫面上可見的鄰居就是全部鄰居 |
| Quick 實測 | 指定 run 的 valid 分數、負分門檻，顯示 seed、短訓練和可展開的 run ID | 跨模型共用分數軸、以分數高低比模型強弱 |
| 教學示意 | 選出的可行路線、訊息流、玩具權重、示意向量 | 訓練時確實走過此路、邊的重要性、真實 activation |
| Formal 實驗 | results/ 的 Test Hits@K (%)、情境、n、樣本標準差 | 用 Quick 補值、把標準差稱為信賴區間 |

### 各段分鏡

1. **Metrics**。重用 demo.ipynb 的 30 個負分 i/30（i=0…29）與正分 [0.90,0.50,0.34,10/30,0.10]。畫負分刻度，亮第 20 高的 10/30，先問平手是否命中，再逐點亮三個命中，顯示 3/5=60%。只用「每個正例都和同一池負例比，嚴格超過第 K 高負分才算」一句話。10、50 放正式表切換，避免對 30 個負例的玩具圖套 K=50。
2. **AA Family（link_prediction）**。選 B 或 C → 同時亮 A 與候選的鄰居 → 高亮交集 X、Y → 點 X、Y 逐項加總。CN 每點 1，AA 分別為 1/ln(442)、1/ln(753)，較稀有者較重。兩欄同步累加，與保存的 AA 分數核對。D 灰顯，說明它不在交集。延伸卡用原玩具圖 degree 2、3、6 切換 RA 1/d、Power-law d^−β（β=0、0.2、1）。Local Path 用鄰接矩陣 M² + αM³ 的對應元素，正式 α=10⁻⁶，取自 config，勿誤用程式預設 0.001。M³ 計三步 walk，BD 的出現不能單獨解釋 Local Path 分差。未提取配對分數的方法只顯示規則。
3. **Node2Vec Family（node_embedding）**。把「學表示」和「替配對打分」分頁。在實圖逐邊亮 A→X→B→D，切 A→X→C 時標 C–D 不相鄰，停在 C。此為手選合法路徑，不能拿六點圖計完整轉移機率。點「看偏置」進入兩個三角形 0–1–2、3–4–5，以 2–3 相連。固定前一步 1→2，下一點依序 0、1、3。p=1，DeepWalk q=1 時各 1/3，node2vec q=4 時為 4/9、4/9、1/9。切換只改玩具機率。回實圖示意 walk → 視窗共現 → Skip-gram → 凍結 128 維向量，再查 A、B、C，逐元素相乘 → 三層 LinkMLP → sigmoid → Quick 分數。用無刻度方塊示意向量。ep300 是 embedding 階段改 300 epochs 的正式對照，結果放尾頁。
4. **GNN Family（gnn）**。選 B，畫自身向量一路、鄰居平均另一路，X、Y、D 加「其餘 645」；換 C 為 X、Y 加「其餘 1551」。A 也經過相同 encoder。逐層切換 ID embedding → SAGEConv 第一層 → ReLU → 第二層 → 256 維表示 → Hadamard → 兩層 PairPredictor → 原始 logit。評估時 dropout 關閉。實圖箭頭表示訊息方向，無注意力或貢獻大小編碼。用 0–1–2 玩具圖、one-hot 和單位權重比較一層，中心節點 GraphSAGE 自身加鄰居平均為 [0.5,1,0.5]，GCN 含 self-loop、對稱 degree 正規化且共用權重，為 [1/√6,1/3,1/√6]。切 GCN 時隱藏 GraphSAGE 實測值。學得的 ID 表無法直接替新藥推論。
5. **揭曉**。各段按「打分」可看該方法的排序，最後一次揭曉才顯示標籤、投票和並排三列。換 E，標示分歧案例來源，再展開各列第 20 高負分與命中判定。避免將不同分數域疊在同一數值軸。進入正式頁清除 Quick 標籤及案例高亮，標題改為 Full benchmark · Test Hits@20 (%)。

### 正式結果與驗收參考

已逐份讀取 135 份正式 metrics.json 和相應 train_log.csv，核對路徑、種子、指標範圍及有訓練紀錄的最高 valid Hits@20。下表由已存 Test Hits@20 fraction 聚合，單位 **%**，每個有值的格子皆為 seeds 0–4 的平均 ± 樣本標準差（ddof=1）。未重新執行正式模型或重評 test。表只供回歸核對，前端不得硬編碼。

| 方法 | Official | Edges 0.5 | Random |
|---|---:|---:|---:|
| Common Neighbors | 17.73 ± 0.00 | 17.29 ± 0.87 | 15.33 ± 1.03 |
| Adamic–Adar | 18.61 ± 0.00 | 18.06 ± 1.20 | 15.68 ± 0.93 |
| Resource Allocation | 6.23 ± 0.00 | 6.15 ± 0.67 | 10.79 ± 1.96 |
| Local Path | 17.73 ± 0.00 | 17.41 ± 0.91 | 15.34 ± 1.03 |
| Power-law CN | 18.91 ± 0.00 | 18.19 ± 1.17 | 15.94 ± 0.99 |
| DeepWalk | 15.39 ± 1.04 | N/A | N/A |
| node2vec | 18.89 ± 4.00 | 8.81 ± 2.28 | 36.12 ± 3.92 |
| node2vec_ep300 | 15.75 ± 1.41 | N/A | N/A |
| GCN | 36.06 ± 4.89 | 19.73 ± 3.14 | 70.01 ± 5.76 |
| GraphSAGE | 54.50 ± 7.13 | 27.45 ± 4.95 | 88.36 ± 1.84 |
| Random baseline | 0.0204 ± 0.0029 | N/A | N/A |

- Official 預設按家族排列 11 列水平點圖與誤差線，右側列數字和 n，框選三個主角。切換 Hits@10/20/50 時同步更新標題、數值和軸，主講固定 20。結論依當前指標產生或在非 20 時隱藏。
- 情境切換保留相同順序和 0–100% 軸，空心點 Official、實心點所選情境，顯示差值（百分點）。無結果顯示 N/A，無連線。Edges 0.5 留 533,956 條 train 邊，保持官方 valid/test。Random 重新分配正邊並重抽評估負例，不能把變化單獨歸因於切分或視為同一測試集上的提升。兩者的種子波動也包含資料變動。
- 全資料比較意指各情境完整 test 評估，不合併 train/valid/test、不在全圖重訓。Official 拓樸方法固定圖、固定參數，零波動合理。不要以相近均值宣稱顯著差異或等效。引用沿用根 README 的 OGB、DrugBank 和各 method card 的論文出處。

## 5. 資料流與介面契約

```text
建置機，唯讀輸入
  common.data → official 統計、train 鄰接、valid 無向配對索引 ┐
  指定 Quick run → scores_valid.pt + metrics → evaluate 驗證 ├→ cases
  results/ → demo.utils → 分組與百分比 → benchmark           │
  Notebook 教學題 → toys                                     │
                       schema、來源雜湊、跨欄位檢查 ←─────────┘
                                      ↓
                     demo/web/assets/demo.v1.json
                                      ↓
錄影機  localhost 靜態 GET → 載入一次 → 狀態切換 → SVG、表格、字幕
```

**後端**為批次匯出器。模型只在既有實驗階段產生輸出。錄影時沒有 POST、資料庫或長駐推論服務，不必引入 React、打包器或 CDN。使用原生 ES modules、SVG、CSS 和系統字型。不可把 repo 根目錄掛成網站。

### 匯出步驟

1. 從 repo 根目錄執行。檢查 data 所需的 raw/num-node-list.csv.gz 和 split/target 的 train、valid、test.pt 存在後才呼叫 load_ddi，缺檔直接列出，不讓匯出暗中下載。先以 tests/test_data.py 的官方指紋作閘門。只使用 train 建立對稱鄰接，去自環、去重，檢查 degree 總和與無向邊數一致。test 僅取統計與共用指紋，不選題或打分。
2. 固定兩題的節點 ID、標籤和 run ID。對 valid.edge、valid.edge_neg 各自使用 min(u,v)×4267+max(u,v) 找原列，不排序原 tensor。要求每題配對在預期池唯一、另一池及 train 不存在。原列號只作驗收。若新資料重複、缺漏或指紋不同，停止建置並報出配對。
3. 對三個指定方法讀同一 run 下的 metrics、scores_valid。檢查路徑與 metadata、設定、pos/neg 各為有限一維、長度與池相符。僅載入可信本機檔，torch.load 使用 weights_only=True、map_location="cpu"。用 common.evaluate.evaluate 重核 valid 的三個 K，容差 1e-6。原始 Quick metrics 未存 split 指紋，須同時比對已知案例與前兩列輸出，勿聲稱指紋已隨舊 run 保存。取 neg.topk(20).values[-1] 作單題門檻解說，整體指標仍只用 evaluate。不得讀 scores_test.pt 挑題。
4. 逐模型抽出配對分數，與第 3 節核對（六位表容差 1e-6）。AA 另以完整 train 的交集重算分解。比較用未捨入分數。確定案例兩種排序及命中結論一致再匯出。MVP 不讀 checkpoint。
5. 正式資料只允許 results/。load_benchmark 讀原始 fraction，summarize_benchmark 已把 @20 乘 100。@10、@50 可將指定 test_hitsK 指派到暫時副本的 test_hits20 後呼叫同一摘要器，立即標回正確 K，測試核對直接分組結果。依 METHODS × SCENARIOS 補齊 33 格／K。11+8+8 個有效群組，每組恰有 seeds 0–4。驗收版本若遺失整個應有群組、出現未識別組合或 seed 重複，報錯。預期缺六格才是合法 N/A。不得補零或只平均剩餘 seeds。
6. 對所有來源使用相對路徑與 SHA-256，保留每筆 metrics 的 git_commit，與此次建置 HEAD 分欄。固定輸出順序，JSON 禁用 NaN/Infinity，以 null 表示缺值。先寫暫存檔，通過完整驗證才原子替換。失敗退出非零，指出路徑、預期與實際值，不默默沿用舊檔。相同輸入重建應同雜湊，避免嵌入變動時間戳。

### JSON v1 欄位

下列為型別約定，方括號代表陣列。所有方法用資料夾 slug。圖形座標及中文文案留在 UI。僅輸出小型衍生統計與案例，禁止全圖邊表、全池分數、完整向量表及二進位權重。

| 路徑 | 必要值與約束 |
|---|---|
| schemaVersion、provenance | 1；provenance 含 buildCommit、splitFingerprint、quickRunId、sources[{id,path,sha256,gitCommit?}]。sourceId 回指唯一來源。 |
| dataset | numNodes、totalPositive、splitCounts.{train,valid,test}.{pos,neg}（train.neg=null）、trainMeanDegree、degreeBins[{lo,hiExclusive,count}] |
| graph | nodes[{key,id,trainDegree}]（A/B/C/X/Y/D），trainEdges[[key,key]]；E 用 cases 的 ID，無須新增未核對的邊 |
| quick | scenario、seed、methods[{method,scoreKind,config,threshold20,metricsSourceId,scoresSourceId}]，scoreKind 為 topology、sigmoid 或 logit |
| pairs | 以 AB、AC、AE 為鍵，每項含 ids、pool（edge 或 edge_neg）、row、sharedIds、aaTerms[{id,degree,weight}]、scores（method → 原始數值）。AB 只存一次 |
| cases | [{id,pairKeys,selection}]，固定 shared=[AB,AC]、disagreement=[AB,AE]。selection 紀錄如何選題 |
| toys | metric 的分數與 K、橋接圖選項與機率、三點鏈向量、權重例。各項 kind=toy，不得綁定 Quick 實測欄 |
| benchmark | [{family,method,scenario,k,n,meanPct,sdPct,sourceIds}]，K 為整數，99 筆。缺格 n=0、兩值 null、來源空陣列；有值 n=5、五個來源按 seed 排列。顯示層只格式化，不再乘 100 |

**前端狀態**以 scene、step、playing、vote、revealed、caseId、candidate、toyMode、scenario、k 為單一來源。每次切場先取消計時器及未完成動畫，再由完整狀態重繪。←／→ 單步，空白播放暫停，R 重置本段，Home 回到資料頁並清空投票及揭曉；按鈕聚焦時避免重複觸發。支援 reduced motion、直接跳章與無滑鼠操作。玩具模式不得改實測值。缺 JSON、schema 不符或欄位非法則顯示具體錯誤與備援提示，禁止以假資料填充。

## 6. 檔案與實作任務

**預計新增**以下任務表所列檔案。**預計修改**限 demo/README.md，加入播放、重建、來源、舊表警告和錄影步驟。若要同步舊 Notebook，另案將手寫表換成依 run ID 產生的表，MVP 保持原檔。**重用且保持唯讀**第 2 節所列模組、設定、Notebook、圖與全部實驗輸入。當前設計階段只新增本文件。

| 任務與依賴 | 負責檔案 | 可獨立驗收的條件 |
|---|---|---|
| T1 契約與驗證，無依賴 | demo/contract.py、tests/test_demo_contract.py | 有效小型測試資料可往返 JSON；錯版、非有限值、未知來源、缺欄、負數 n 被拒，測試資料不得出現在正式網頁 |
| T2 正式摘要，依 T1 | demo/benchmark_export.py、tests/test_demo_benchmark.py | 135 筆→每 K 27 有值、6 缺值；@20 逐格對照第 4 節，@10/50 核對原始資料；少一 seed、少整組、路徑不符、重複乘百測試能抓出 |
| T3 主圖與案例，依 T1 | demo/case_export.py、tests/test_demo_cases.py | 玩具測試涵蓋反向配對、錯池、洩漏、重複、長度及 run 不符。標記 data 的整合測試核對第 3 節的圖、三列索引、九個分數、三門檻及排序。缺 Quick 的一般環境明示跳過整合部分，正式建置不可跳過 |
| T4 整合匯出，依 T2、T3 | demo/export_demo.py、demo/toys.py、demo/web/assets/demo.v1.json、tests/test_demo_export.py | 一條命令產出可攜靜態檔；相同輸入兩次一致，失敗不破壞前版；來源檔前後雜湊相同；無訓練、下載或 test 打分 |
| T5 舞台與前兩段，依 T1 | demo/web/index.html、styles.css、app.js、overview.js（後三者同目錄） | 用契約測試資料可切場、投票、重播、暫停，快速連按無殘留計時器。直方圖總和 4267，門檻平手未命中，3/5 正確 |
| T6 三家族互動，依 T5 | demo/web/graph.js、families.js、reveal.js | 同一圖位置固定，AA 加總正確、q 切換機率和為 1、中心向量正確。實測與示意徽章同時可見，B/C→B/E 排序和門檻符合第 3 節，重置不洩題 |
| T7 正式結果，依 T2、T5 | demo/web/benchmark.js | 三情境 × 三個 K 逐一檢查，顯示 n、標準差、百分點與 N/A。基線保留四位、其他兩位。離開 Quick 後無個案分數混入 |
| T8 離線交付，依 T4、T6、T7 | demo/README.md、demo/recording_checklist.md | 在另一目錄只複製 web/，斷開外網以 localhost 完整走兩次；無外部請求與 console 錯誤，1080p 無截字，縮至 1366×768 仍可操作，計時 ≤7 分鐘。記錄瀏覽器、實測耗時、檔案雜湊及備援演練 |

### 預定執行與驗收指令

在已安裝相容 Torch、requirements.txt 的 Python 3.11+ 環境，從 repo 根目錄執行。若缺資料，先依 README 透過 `python -m common.data --download` 或移入同一載入器取得的完整資料夾。建置只讀既有 Quick 檔，不需安裝偏置遊走核心來訓練。下列 export_demo 與 test_demo 系列為待實作介面。

```powershell
python -m pytest -m data
python -m pytest tests/test_demo_contract.py tests/test_demo_benchmark.py tests/test_demo_cases.py tests/test_demo_export.py
python -m demo.export_demo --quick-run 20261211T153000Z-e7257254 --out demo/web/assets/demo.v1.json
python -m http.server 8000 --bind 127.0.0.1 --directory demo/web
```

開啟 http://127.0.0.1:8000/ 。播放已驗收的 web/ 只需最後一條命令，依複製位置調整目錄。避免 file:// 對 fetch 和 ES modules 的限制。發布包包含 HTML、CSS、JS、已驗證的衍生 JSON、使用說明、來源引用與備援圖。另核對課程程式碼包包含未追蹤的必要實作及正式 JSON/CSV，禁止帶入 data/、quick_runs/ 或 .pt。

## 7. 風險、降級與加分功能

| 優先 | 風險 | 處理方式 |
|---|---|---|
| P0 | 換電腦缺 Quick、正式 node_embedding 或 demo 原始碼 | 先在現有工作樹完成匯出和驗收，隨展示包保留精簡 JSON。缺原檔且無已驗證匯出時明示案例不可用，只播具來源的圖、玩具例及仍完整的正式資料，列出缺檔，不宣稱完整 MVP 通過 |
| P0 | 指紋錯、A–C 方向反轉、拿錯 run、手寫數值過時 | 依 T3 停止建置。seed 0 參考指紋見 tests/test_data.py，edges0.5 為 bc889b8b3062b96b，random 為 7898d5a1c50eb309。指紋失敗記錄 Torch、NumPy 版本交資料負責人，勿自行修改基準 |
| P0 | 將 valid 案例當測試證據、把 D 動畫解讀成因果 | 固定徽章、口播選例條件、分離數值軸與階段，正式圖只讀 results。無消融證據不下因果結論 |
| P1 | 大圖效能、動畫競態、斷網或錄影卡住 | 限六點 SVG、預先聚合、固定場景、手動步進、停用動態效果。保留 00–03 PNG 與已驗證的新揭曉靜態畫面，錄影前斷網重播 |
| P1 | 環境依賴及已有測試波動 | demo/README.md 曾記錄 GraphSAGE 玩具 loss 測試失敗，非本次重測結果。分開記錄原套件與新增測試狀態，不放寬門檻。既有偏置遊走依賴、SparseAdam 與 CSR 相容性主要影響重新訓練，MVP 避開此路徑 |

**完成 MVP 後才做**，依優先順序如下。

1. 由 train_log.csv 顯示 valid 曲線與已選 epoch。GraphSAGE 使用 selected，node2vec 分 stage、stage_epoch，只連接實際評估點，空白不補零。拓樸方法空 log 標無訓練。正式與 Quick 各自分頁。
2. 離線重播真實 decoder。指定 Quick checkpoint 已確認 node2vec 有 embedding、mlp，GraphSAGE 有 model、node_repr。用同 run config 還原 LinkMLP、GNNLinkModel，strict 載入，eval + inference_mode，在完整向量上解碼，node2vec 補 sigmoid。先與已存分數比對（atol、rtol 各 1e-5），一致才輸出前幾維並註明截取。若要展示中間層，需從完整 train 重新 encode 並核對 node_repr，截取 activation 仍非歸因。本次尚未驗證重播。
3. 自由輸入既有 ID 才需要即時查詢。可選本機唯讀 POST /api/score，限制整數 ID 0–4266、不可相同、只支援指定 Quick 三模型，拒絕未知方法與任意檔案路徑。AA 取鄰居交集，另兩法從常駐向量和 decoder 打分，回傳 method、scoreKind、score、runId、是否 train 邊；不提供 test 標籤。無權重則停用自由查詢，固定案例仍可播放。改 q、改圖或新藥物均不在此功能內。
4. 如需探討 D，另設 GraphSAGE 固定權重移除 BD 後全圖重編碼的敏感度實驗。明示權重曾在原圖訓練。node2vec 的已凍結向量不會因畫面刪邊而改變，研究遊走訓練效應需要另立重訓實驗。兩者目前均無實驗數據，不列入錄影結論。

**交付判準**：T1–T8 全部達標，交接者能在沒有原始資料與權重的機器播放成品，也能在具備指定輸入的建置機追溯每個數字。此盤點已核對官方資料、Quick valid 分數和正式檔案；尚未執行新功能、完整測試套件、效能量測或錄影驗收。
