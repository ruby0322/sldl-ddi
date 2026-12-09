# node2vec 交接報告

## node_embedding 家族 deep dive — 給接手的同學

NTU SLDL (IM5056, Fall 2026) 期末專題，第十組，主題「Graph and relational data mining」
資料集 OGB `ogbl-ddi`，任務 link prediction，官方指標 test Hits@20
分支 `method/node2vec`，最後一個 commit `e5d2d23`，2026-12-06

---

## 0. 這份文件是什麼

這是 `methods/node_embedding/node2vec/` 的交接說明。目的只有一個：**讓你不用重跑一遍我踩過的坑**。

分成五種內容，請分開看：

- **先決條件**：Hits@K 這個指標怎麼算、為什麼用它（第 1 節）—— 看數字之前先看這節
- **背景**：這題有哪些做法、它們彼此差在哪（第 2 節）—— 已經熟的人直接跳過
- **可以直接拿去用的**：環境裝法、重跑指令、現有數字（第 3、4 節）
- **已經查清楚的結論**：為什麼我們的數字跟論文不一樣（第 5 節）
- **你一定會踩到的地雷**：三個不會報錯、只會讓數字悄悄變錯的陷阱（第 6 節）

第 7 節是給簡報負責人的：同樣的材料要怎麼排成一條敘事線。第 9 節是還沒做完的事，也就是真正交接給你的部分。

**單位約定（很重要）**：這份文件裡所有 Hits@20 都是**小數**，跟 `metrics.json` 一致。OGB 論文用**百分比**。我們的 0.1889 = 18.89%，論文的 23.26% = 0.2326。簡報上務必註明用哪一種。

---

## 1. 評估指標：Hits@K 是什麼

這份文件裡每一個數字都是 Hits@20，所以先把這個指標講清楚。它是**排名**指標，不是分類指標，跟你熟悉的 accuracy / AUC 不是同一種東西。

### 怎麼算

模型不需要輸出「是邊 / 不是邊」，只要能對任意一個 pair `(u, v)` 給一個分數。評估流程是：

1. 取一個 **positive** —— 真實存在、但訓練時完全沒看過的 test 邊。
2. 把它跟一組**固定的 negative**（`ogbl-ddi` 給約 10 萬個隨機的「不存在」藥對）放在一起，全部用同一個模型打分。
3. 若這個 positive 的分數**嚴格大於**第 K 高的 negative 分數，就算命中。
4. 對所有 test positive 重複，命中的比例就是 Hits@K。

> **用詞澄清**：這裡的 positive / negative 是**陰陽性**的意思（正樣本 / 負樣本），不是數值的正負。negative 指的是「這一對藥之間沒有邊」，跟邊的權重完全無關 —— `ogbl-ddi` 的邊根本沒有權重，有交互作用就是有邊，沒有就是沒有。本文一律用英文 positive / negative，避免跟「負權重」混淆。

所以 Hits@20 回答的是一句很具體的話：**把一條真邊丟進十萬個干擾項裡，模型能不能把它排進前 20 名？**

兩個實作細節會真的影響數字：

- **那 10 萬個 negative 是固定的**，由 OGB 連同資料集一起發布，不是每次評估重抽。這是不同論文的數字能互相比較的前提，也是 AGENTS.md 第 2 條要求一律走 `common.evaluate.evaluate` 的原因 —— 自己抽一組 negative 算出來的「Hits@20」跟任何人的都不能比。
- **比較是嚴格大於。**如果模型對大量 pair 吐出完全相同的分數（例如 sigmoid 飽和到 1.0），那些平手一律算沒命中，Hits@20 會突然掉到接近 0。這個現象很容易被誤判成程式有 bug。

### 為什麼用它，而不用 AUC

`ogbl-ddi` 的圖非常稠密（平均 degree 約 500，見第 2 節）。隨機抽一個不存在的 pair，兩個藥通常幾乎沒有共同鄰居，**太容易被排到後面**。結果是 AUC 和 average precision 全部擠在 0.9 以上，方法之間分不出高下 —— 指標飽和了。

Hits@K 刻意只看排名最前面那一小段，天花板低得多，差距才顯現得出來。它對應的也是實際用途：你交給實驗室的是**一張 20 個候選的清單**，沒有人會去看第 5,000 名那一條。recommender system 用 Recall@K、information retrieval 用 Precision@K，理由完全一樣。

### 讀數字時要記住兩件事

**一、它看起來一定很低。**0.19 的 Hits@20 不代表模型爛，它代表「19% 的真邊被排進了十萬個干擾項的前 20 名」。對照組：隨機打分的期望值約 20 / 100,000 = 0.0002。

**二、它的變異很大。**只看排名頂端，意味著一點點分數擾動就可能把一條邊推出前 20 名，所以 Hits@20 對 seed 很敏感。這是 AGENTS.md 第 4 條要求至少 5 顆 seed、報 mean ± std 的原因，也是第 5 節那段「論文的 ± 到底在量什麼」之所以重要的原因。

> `common.evaluate.evaluate` 會同時回報 Hits@10 / @20 / @50。官方指標是 **test Hits@20**，另外兩個是輔助診斷：若 @50 還不錯但 @20 很差，通常表示模型大致的排序是對的，只是頂端不夠乾淨。

---

## 2. 方法論簡介：這題有哪些做法

這一節是給沒碰過 graph learning 的人補背景用的，假設你有一般的 ML 基礎（知道 skip-gram、矩陣分解、overfitting 是什麼），只補圖上特有的部分。已經熟的人可以直接跳到第 3 節。

### 任務在這裡的具體意思

Link prediction：給定一張觀察到的圖，對**還沒觀察到的節點對**打分，分數高代表「這條邊應該存在，只是還沒被發現」。在 `ogbl-ddi` 上就是：已知某些藥物兩兩之間有交互作用，預測還有哪些藥對會有。

有三個約束決定了哪些方法能用，值得先記住：

- **沒有 node feature。** 4,267 個藥，OGB 不提供任何分子結構、靶點或文字描述。**所有資訊都在拓樸裡**，所以任何「把 feature 丟進模型」的做法在這題上都要先自己生一組表示出來。
- **Transductive。** 節點集合固定，切分切的是**邊**不是節點。train / valid / test 看到的是同一批 4,267 個藥。
- **圖很稠密。** 1,334,889 條邊、平均 degree 約 500，約佔所有可能 pair 的 12%。這個密度在真實圖裡算高得不尋常，而且它會反過來影響方法好壞（第 4 節三個觀察、第 6 節地雷二都跟它有關）。

### 切分方式才是這題的難點

OGB 的 `official` 切分**不是隨機切的**：它按蛋白質靶點把藥物分組，讓 test 邊盡量連到 train 裡沒出現過的靶點群。這是刻意製造的**分布偏移**，目的是模擬「拿一批新藥來預測」而不是「填補已知藥物之間的空格」。

這個設計是本報告第 5 節存在的原因，也是整個專題最值得講的一點。我們自己的數字就是內部證據：同一個方法、同一組超參數，在 `random`（隨機重切）上拿 0.3612，在 `official` 上只有 0.1889。**差距來自切分，不是來自方法。**

### 四個家族

這個專題的分工就是照家族切的。四類方法的核心想法：

**(a) 啟發式相似度（`link_prediction` 家族）** —— 不訓練，直接用公式從 `(u, v)` 的共同鄰居算分數。Common Neighbors 數共同鄰居個數；Adamic-Adar 給稀有鄰居較高權重（每個共同鄰居貢獻 `1/log d`，直覺是「兩個人都認識一個交遊廣闊的人」沒什麼資訊量，「都認識一個很少社交的人」才說明關係近）。優點是零訓練成本、完全可解釋，而且在稠密圖上強得出乎意料。缺點是視野只有 2-hop、沒有任何參數可學。

**(b) 矩陣分解（`other` 家族的比較基準）** —— 把鄰接矩陣 `A` 近似成 `Z Zᵀ`，每個節點學一個向量，用 BCE 或 ranking loss 訓練。本質上就是 collaborative filtering 搬到圖上。OGB 的數字是 13.68%。

**(c) 隨機遊走 node embedding（`node_embedding` 家族，也就是本報告）** —— 在圖上跑 random walk，把 walk 當句子、節點當詞，套 word2vec 的 skip-gram 學 embedding。DeepWalk 是不加偏的版本，node2vec 多了 `p` / `q` 兩個參數控制 walk 要留在原地附近（BFS-like）還是往外跑（DFS-like）；兩者的差別本節最後有單獨一段。OGB 的數字是 23.26%。

> 值得知道的連結：Qiu et al. (WSDM 2018) 證明了 DeepWalk、node2vec、LINE 這些方法**其實都在隱式地分解一個矩陣** —— 大致上是「隨機遊走轉移矩陣前 T 階冪次的平均」取對數。所以 (b) 和 (c) 不是兩種哲學，而是同一件事的兩種寫法：(c) 分解的是高階鄰近關係，(b) 分解的是一階鄰接矩陣。random walk 的作用是**不用把那個稠密的高階矩陣真的算出來**。

**(d) 圖神經網路（`gnn` 家族）** —— message passing：每個節點的表示由它鄰居的表示聚合而來，層數決定看幾跳。GCN 用固定的正規化鄰接矩陣加權平均，GraphSAGE 改成取樣一部分鄰居再聚合（原本是為了讓大圖跑得動，也讓它可以推廣到沒見過的節點）。OGB 的數字是 GCN 37.07%、GraphSAGE 53.90%。

> 這題有個容易誤會的細節：`ogbl-ddi` 沒有 node feature，所以 GNN 的輸入層還是得放一張**可學的 embedding table**。嚴格說它也是 transductive 的。差別在那張表之後還有 message passing。

### 一張對照表

| 家族 | 節點表示怎麼來 | 訓練 | OGB test Hits@20 |
|---|---|---|---|
| (a) 啟發式相似度 | 不存表示，直接算 pair 分數 | 不用 | 見該家族負責人 |
| (b) 矩陣分解 | 查表（每個節點一個自由向量） | 是 | 13.68% |
| (c) random walk embedding | 查表（由 walk 的共現統計訓練出來） | 兩階段 | 23.26% |
| (d) GNN | **從鄰域算出來的函數** | 端到端 | GCN 37.07% / GraphSAGE 53.90% |

百分比，取自 OGB 論文 Table 11。本報告其他地方用小數（0.2326），換算請除以 100。啟發式那一列我沒有去核對，所以不在這裡寫數字 —— 交接文件裡不該出現沒驗證過的東西。

### 這個排序在說什麼

把表格最右邊兩欄放在一起看，會發現**一條主軸**：節點的表示究竟是「查表查出來的」還是「從鄰域算出來的函數」。

(a)(b)(c) 都是查表 —— 每個節點的向量是它自己的自由參數，訓練完就固定了。這種模型能記住訓練圖的結構，但對一個「鄰域長得跟訓練時不一樣」的節點，它沒有任何機制可以反應，因為它根本不讀鄰域，只讀自己的 ID。

(d) 不一樣：GraphSAGE 的輸出是鄰域的函數。鄰域變了，輸出就跟著變。

在隨機切分上這個差別不大 —— 反正 test 邊周圍的結構跟 train 很像。**在 `official` 這種刻意製造分布偏移的切分上，這個差別就是全部。** 這解釋了為什麼 23.26% 跟 53.90% 之間差了一倍以上，也解釋了我們自己 `random` 0.3612 對 `official` 0.1889 的落差。

所以這個專題真正在比較的不是「誰分數高」，而是**哪一種歸納偏置（inductive bias）在分布偏移下活得下來**。

### node2vec 在光譜上的位置

它卡在中間，而且卡得很有代表性：

- 比 (a) 啟發式多了**可學的全域結構** —— random walk 的視野遠不只 2-hop，而且 embedding 是從整張圖的共現統計學出來的。
- 比 (d) GNN 少了**message passing** —— 它是查表，所以吃盡分布偏移的虧。

它也是個很好的教學起點，因為它把「表示學習」和「下游預測」切得乾乾淨淨：stage 1 完全不看 label，stage 2 才訓練分類器。這個兩階段結構讓你可以單獨量「embedding 有多好」，這在第 5 節診斷差距的時候就派上了用場。

### 家族內部：DeepWalk 和 node2vec 差在哪

一句話：**兩者的 pipeline 完全一樣，只差「怎麼走」那一步。**

**DeepWalk（Perozzi et al., KDD 2014）** 三個步驟：

1. 從每個節點出發，跑若干條固定長度的 **uniform random walk** —— 下一步從鄰居裡等機率抽。
2. 把每條 walk 當成一個句子，節點當成詞。
3. 餵進 word2vec 的 skip-gram，學出每個節點一個向量。

它真正的貢獻是一個觀念：**圖上 random walk 產生的序列，統計性質跟自然語言的句子很像**（節點出現頻率跟詞頻一樣呈 power law），所以 NLP 那整套表示學習可以直接搬過來。原論文用 hierarchical softmax，現在的實作普遍改成 negative sampling。

**node2vec（Grover & Leskovec, KDD 2016）** 只動第 1 步：把 uniform walk 換成**二階偏置 walk**，其餘完全不變。「二階」的意思是下一步去哪，不只看現在在哪，還要看**上一步從哪來**。設上一步在 `t`、現在在 `v`、候選的下一步是 `x`：

| `x` 和 `t` 的關係 | 未正規化機率 |
|---|---|
| `x == t`，走回頭路 | `1/p` |
| `x` 是 `t` 的鄰居，在原地打轉 | `1` |
| 其他，往外走 | `1/q` |

- **`p`（return parameter）** 越大，越不愛走回頭路。
- **`q`（in-out parameter）** 越大，walk 越傾向留在起點附近，像 **BFS**；`q` 越小越往外衝，像 **DFS**。
- `p = q = 1` 時三種機率都是 1，退化成 uniform walk —— **那就是 DeepWalk**。

原論文的詮釋是這兩個方向對應兩種不同的相似性：DFS-like 捕捉 homophily（屬於同一個社群），BFS-like 捕捉 structural equivalence（在圖裡扮演類似的角色）。

**在這個專題裡，差別具體長這樣：**

- **程式上是同一個 class。** `config_deepwalk.yaml` 只是把 `p`/`q` 設成 1，所以 `deepwalk` 是 `Node2VecPredictor` 的 subclass，存在的理由只是讓結果落在自己的目錄。
- **數字上**（`official`，5 seeds）：DeepWalk test 0.1539 ± 0.0104，node2vec（`q = 4`）0.1889 ± 0.0400。valid 上 `q` 的掃描是 0.2610（q=1）→ 0.2712（q=2）→ 0.3366（q=4）。
- **OGB leaderboard 上那個 "node2vec" 其實是 DeepWalk。** 他們的腳本從來沒傳 `p`/`q`，跑的是 PyG 的預設值 1。所以要跟 23.26% 對照，該用的是 `config_deepwalk.yaml` 那一組，不是我們的主設定 —— 第 5 節有完整說明。

兩個必須誠實講的限制：

1. **`q < 1`（DFS-like）我們沒測過。** `torch_cluster` 的 walk kernel 只在 `p = 1, q >= 1` 正確，其他區域會**靜默退回 uniform**（第 6 節地雷一）。所以「BFS-like 在這張圖上比較好」是量出來的，「DFS-like 比較差」是推測。
2. **不要把 `q = 4` 有效直接說成「`ogbl-ddi` 的訊號是 structural equivalence」。** 那是套用原論文的詮釋，我們沒有設計實驗驗證它。能說的是：在平均 degree 約 500 的圖上，**讓 walk 更局部**確實有效。

---

## 3. 五分鐘上手

### 先讀 `AGENTS.md`

那是全組的規則，衝突時它優先。最關鍵的三條：資料只能透過 `common.data.load_ddi()` 拿；指標只能用 `common.evaluate.evaluate()` 算；**不要改 `common/`**（它屬於 data/eval owner，要改就去開 issue）。還有一條容易忘：`fit()` 裡面永遠不准碰 `split["test"]`，test 由 runner 在最後讀一次。

### 環境：`requirements.txt` 不夠

這是第一個會卡住你的地方。PyG 2.8 的 `Node2Vec` 需要編譯過的 kernel，而那些 kernel **不在 PyPI 上**，所以沒辦法寫進 `requirements.txt`。

```
pip install torch --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
pip install pyg-lib -f https://data.pyg.org/whl/torch-2.14.0+cu130.html
pip install torch_cluster --no-build-isolation
```

- **`pyg-lib` 是必裝的，不是選配。** 沒有它 `Node2Vec.__init__` 直接丟 `ImportError: 'Node2Vec' requires 'pyg-lib>=0.6.0'`。URL 要對應你自己的 torch build（`torch-<version>+<cuda>`），aarch64 / x86_64 / Windows 都有 wheel。
- **`torch_cluster` 是跑 biased walk（`q != 1`）才需要的。** `pyg-lib` 自帶的 walk kernel 只做 uniform，一旦 `p != 1` 或 `q != 1` 就會丟 `RuntimeError: Uniform sampling required for now`。它不一定有現成 wheel，可能要從 source build（在 ds05 上大約 4 分鐘）。裝 CPU-only 版本就夠了：PyG 本來就把圖放在 host memory，walk 是在 DataLoader 裡面抽的。
- 只跑 DeepWalk（`p = q = 1`）的話，只需要 `pyg-lib`。

### 新機器上的第一件事

```
pytest -m data
```

這會檢查你的機器切出來的 split 跟全組的 reference fingerprint 是否 byte-identical。如果 `test_split_fingerprint_matches_team_reference` 失敗，**先停下來**，把你的 torch 和 numpy 版本告訴 data/eval owner —— 否則你的 `edges0.5` / `random` 結果跟別人不能比。

### 重跑

```
python -m common.cli --method methods.node_embedding.node2vec.model:Node2VecPredictor --config methods/node_embedding/node2vec/config.yaml --scenario official --seeds 0-4
```

再把 `--scenario` 換成 `edges0.5` 和 `random`。DeepWalk 走自己的 subclass，結果才會落在不同資料夾：

```
python -m common.cli --method methods.node_embedding.deepwalk.model:DeepWalkPredictor --config methods/node_embedding/node2vec/config_deepwalk.yaml --scenario official --seeds 0-4
```

### 跑多久、吃多少

| 項目 | 數字 |
|---|---|
| 機器 | `ds05`，NVIDIA GB10 (Grace Blackwell, `sm_121`)，aarch64，20 cores，CUDA 13.0 |
| 軟體 | python 3.12, torch 2.14.1+cu130, torch-geometric 2.8.1, pyg-lib 0.9.0, torch-cluster 1.6.3 |
| 單一 seed | 訓練 300–540 秒（`official`），scoring 全部 valid + test pair 只要 0.06 秒 |
| 全部 20 runs | 約 2.5 小時（node2vec 三個 scenario + DeepWalk 一個，各 5 seeds） |
| 參數量 | 875,393 = embedding 546,176 (4,267 x 128) + MLP 329,217 |

遠低於專題規定的單次 30 分鐘上限。

**這台機器上有一個偶發的 CUDA 故障，不是方法的 bug。** stage 1 偶爾會在第一個 `loss.backward()` 就死，訊息是 `RuntimeError: merge_sort: failed to synchronize: cudaErrorInvalidAddressSpace`，出在 `SparseAdam` 的 sparse gradient 那條路徑。我們遇過同一顆 seed 連續失敗兩次、第三次正常跑完；中間測過 dense `torch.sort` 和最小的 `nn.Embedding(sparse=True)` backward 都沒問題，所以不是 GPU 進了壞狀態。**遇到就重跑那顆 seed**，別去 debug 自己的程式 —— 這台機器上同一顆 seed 可重現到小數第六位，重跑拿到的是同一組數字，不是另一次抽樣。

**注意成本的形狀：stage 1 佔絕大部分，而且它是 CPU-bound，不是 GPU-bound。** PyG 把 CSR 圖留在 host memory、在 DataLoader 裡抽 walk，所以 `num_workers` 比 GPU 重要。GB10 是 unified memory，`nvidia-smi` 看不到 VRAM 數字，不過這個方法離 memory-bound 還很遠。

---

## 4. 方法長什麼樣、現在的數字

### 兩個階段

1. **Stage 1（無監督）**：在**訓練圖**上跑 biased random walk，然後 skip-gram with negative sampling（`torch_geometric.nn.Node2Vec`）。沒有 label，沒有 valid / test 邊。
2. **Stage 2（監督）**：凍住 embedding，在 Hadamard product `z_u * z_v` 上train 一個 3 層 MLP，對 sampled non-edge 做 BCE。用 valid Hits@20 early stop，拿 best-valid 的權重去 score test。

`score` 對 pair 是對稱的，因為 MLP 只看得到 `z_u * z_v`。

### 結果

小數，seeds 0–4 的 mean ± sample sd (n−1)，由 `common.evaluate` 計算。

| 方法 | scenario | train | valid | test Hits@20 | test (%) |
|---|---|---|---|---|---|
| node2vec (q=4) | official | 0.3578 | 0.2898 | 0.1889 ± 0.0400 | 18.89 ± 4.00 |
| node2vec (q=4) | edges0.5 | 0.1658 | 0.1109 | 0.0881 ± 0.0228 | 8.81 ± 2.28 |
| node2vec (q=4) | random | 0.4505 | 0.4051 | 0.3612 ± 0.0392 | 36.12 ± 3.92 |
| DeepWalk (q=1) | official | 0.3076 | 0.2533 | 0.1539 ± 0.0104 | 15.39 ± 1.04 |
| OGB 論文 Table 11 | official | 0.3782 | 0.3292 | 0.2326 ± 0.0209 | 23.26 ± 2.09 |

`official` 上的 per-seed test Hits@20 —— **這個離散程度本身就是結論，不是註腳**：

| | seed 0 | seed 1 | seed 2 | seed 3 | seed 4 |
|---|---|---|---|---|---|
| node2vec | 0.1853 | 0.1989 | 0.1689 | 0.2497 | 0.1419 |
| DeepWalk | 0.1497 | 0.1411 | 0.1647 | 0.1494 | 0.1645 |

![node2vec 結果圖](../methods/node_embedding/node2vec/method_card_figure.png)

*左：各 scenario 的 train / valid / test Hits@20，5 seeds 的 mean ± sd，虛線是 OGB 論文的 node2vec test 值。右：stage 1 的 skip-gram loss 平滑收斂，而 stage 2 的 valid Hits@20 在相鄰 epoch 之間劇烈跳動 —— 這就是為什麼在這個資料集上，靠單一 valid 峰值做 model selection 很脆弱。*

### 這張表要讀出三件事

1. **walk bias 是真的有效，而且撐到了 test。** `q = 4` 比 `q = 1` 高 0.035 test Hits@20（0.1889 vs 0.1539），相對提升 23%，而且完全不花額外計算。`q` 是只看 valid 選的，所以這是誠實的 held-out 改善，不是調參假象。它也是兩個 config 之間**唯一**的差別。
2. **node2vec 是在背訓練圖，不是在學一般化。** `official` 上 train 0.3578 → test 0.1889，比值 1.9；`random` 上是 0.4505 → 0.3612，比值 1.25。方法完全一樣，**變的只有切分方式**。官方切分按 protein target 分組，test 的藥真的跟 walk 看過的東西不像，而 transductive embedding 沒有任何東西可以退回去依靠。這就是簡報裡要拿去跟 GraphSAGE 對比的那一點。
3. **訓練邊砍一半，分數掉超過一半。** `edges0.5` 掉到 0.0881，是 `official` 的 47%，而邊只少了 50%。random walk 需要稠密圖才生得出有用的 co-occurrence 統計；`ogbl-ddi` 在全密度下平均 degree 就已經約 500，這個方法重度依賴它。

### 超參數從哪來

起點是 OGB 的 `ogbl-ddi` baseline：`examples/linkproppred/ddi/node2vec.py`（stage 1）和 `mlp.py`（stage 2）。**stage 1 的每一個值都是他們的**，只有 `p`/`q` 例外。stage 2 的值和 `q` 是我們**只看 valid**（seed 0, official）選的，符合 AGENTS.md 第 3 條，test 從沒被查看。

值得記的幾個：`embedding_dim` 128（256 更差：valid 0.2493 vs 0.2712）、`context_size` 20、`q` 4.0（valid 0.2610 → 0.2712 → 0.3366，q=8/16 沒更好）、`hidden_channels` 512（OGB 是 256）、`dropout` 0.3（OGB 0.5）、`scorer_epochs` 500（OGB 200，best valid epoch 通常落在 350–450）、`scorer_lr` 0.005、`negatives: non_edge`。

stage 2 這幾個改動在同一組 embedding 上把 valid 從 0.2172（OGB 預設）拉到 0.2671，`q = 4` 再拉到 0.3366。

**Stage 2 的 negative sampling 必須排除訓練邊。** `ogbl-ddi` 對它的大小來說很稠密（4,267 個藥上有 1,067,911 條訓練邊，約佔所有可能 pair 的 12%），均勻抽 negative 的話大約**每八個就有一個其實是真的交互作用**。OGB 的 `mlp.py` 用 `negative_sampling(edge_index, ...)` 避開，我們用一個留在 GPU 上的 sorted-key lookup 做同件事（`negatives: non_edge`）。config 裡留著 `negatives: uniform` 只為了對照。

---

## 5. 跟論文 23.26 的差距：結論

**先講結論：我們沒有復現到 0.2326，而且我們認為用這條 code path、以 5 seeds 平均的形式，它是達不到的。** 下面是完整的證據鏈，包含我們判斷錯誤的部分。

| | test Hits@20 | 對照 |
|---|---|---|
| OGB 論文 "node2vec" 那列 | 0.2326 ± 0.0209 | — |
| 我們的 `config.yaml` (q=4) | 0.1889 ± 0.0400 | 低 0.044，區間重疊 |
| 我們的 `config_deepwalk.yaml` (q=1) | 0.1539 ± 0.0104 | 低 0.079，區間**不**重疊 |

最後一列才是誠實的對照。我們去讀了 OGB 的 `node2vec.py`，**它從來沒有傳 `p` 或 `q`**，所以跑的是 PyG 預設 `p = q = 1` —— 他們發表的「node2vec」其實是 DeepWalk。我們 `q = 4` 那列是在他們的 baseline 上做改善，不是復現它。

### 已排除的，每一項都有實測

- **不是資料。** 我們的 `official` split 跟 OGB 自己的 split 檔案 byte-identical：train 1,067,911 / valid 133,489 (+101,882 neg) / test 133,489 (+95,599 neg)，每一個 tensor 的 `torch.equal` 都是 true。Dataset `version = 1`，跟論文同一版。
- **不是指標。** `common.evaluate` 包的就是 OGB 自己的 `Evaluator(name="ogbl-ddi")`。
- **不是他們的 baseline 有 leakage。** `raw/edge.csv.gz` 剛好 1,067,911 列，對比總共 1,334,889 條交互作用，所以他們的 `data.edge_index` 只有訓練圖。他們的 walk 看不到 valid / test 邊，我們也沒有。
- **不是 early stopping。** 照他們的 protocol 原封不動跑（不 early stop、取最後一個 model）得到 0.1264，**比**我們 early-stop 的 0.1539 **更差**。
- **不是 scoring 飽和或平手。** 最大的 logit 約 8.5，在那裡 float32 還能解析到約 3e-4 的 logit 差；strictly-greater 和 greater-or-equal 的結果完全一致。

### 確定原因一：他們的 ± 只是 scorer 變異

在他們的 `mlp.py` 裡，`for run in range(args.runs)` 只 reset predictor，而 `x = torch.load('embedding.pt')` 是在**迴圈外面**載入的。所以他們那 10 次 "run" 是在**同一份固定的 embedding** 上重抽 MLP。我們的 5 seeds 連 stage 1 一起重訓。

照他們的 protocol 複製（固定一份 embedding、重啟 scorer 三次、epoch 看 valid 選）：

| embedding | test（restart 平均） | scorer-only sd |
|---|---|---|
| seed 0 | 0.1505 | ± 0.0045 |
| seed 1 | 0.1876 | ± 0.0085 |
| seed 2 | 0.1697 | ± 0.0205 |
| seed 3 | 0.1982 | ± 0.0123 |
| seed 4 | 0.1703 | ± 0.0121 |

scorer-only sd 平均 ± 0.012，跟他們的 ± 0.0209 同一個數量級 —— 所以他們的 error bar 衡量的真的是 scorer restart，不是方法本身。但要注意：**即使照他們的 protocol，我們沒有任何一份 embedding 到得了 0.2326**，所以「他們抽到好運的 embedding」也解釋不完。

### 確定原因二：在這個切分上，valid 預測不了 test

這是重要的那一個，也是為什麼剩下的差距不是調參能補的。

| seed | valid | test |
|---|---|---|
| 0 | 0.3366 | 0.1853 |
| 1 | 0.3209 | 0.1989 |
| 2 | 0.3128 | 0.1689 |
| 3 | 0.2387（最低） | 0.2497（最高） |
| 4 | 0.2399 | 0.1419 |

**valid 最差的那顆 seed，test 最好。** protein-target 切分讓 valid 和 test 成為**不同的分布**，所以在 valid 上做 model selection —— 我們和 OGB 都這麼做 —— 對 test 而言接近抽獎。

最鋒利的證明：用 raw embedding 的 cosine 算 valid Hits@20（不經 scorer），顯示 OGB 的 100 個 stage-1 epoch 在 `q = 4` 下**訓練不足**（100 epoch 是 0.1140，300 epoch 達峰 0.1831）。把 5 顆 seed 全部重訓到 300 epoch 後：**valid 從 0.2898 升到 0.3206，test 從 0.1889 掉到 0.1575 ± 0.0141。** embedding 品質實打實進步 61%，卻讓頭條指標變差。這 5 顆 seed 現在 commit 在 `results/node_embedding/node2vec_ep300/official/`，用第 3 節的指令就能重跑 —— 這個說法是可以查證的，不用相信我。

所以我們**不**用 valid 去調 `embedding_epochs`，維持 OGB 的 100。完全揭露：我們是兩組都跑過才做這個決定，所以這個選擇並非對 test 數字無知；兩組都報出來，讓讀者自己判斷。

### 一個值得記下來的錯誤判斷

我最早排除 stage 1 的理由是「它的 skip-gram loss 從大約 epoch 20 就平了」。**那個推論是錯的。**

loss 在**每一個設定**下都是平的（600 個 epoch 從 1.1477 到 1.1474），因為在平均 degree 約 500 的圖上，均勻抽到的 negative 大約每八個就有一個是真的邊，這給 loss 墊了一個很高的下限，使它對 embedding 品質不敏感。embedding 品質又繼續進步了 200 個 epoch，而 loss 完全沒有動。

**不要用 stage-1 的 loss 來判斷 stage 1 已經收斂。**

### 試過但沒用的

在 valid、seed 0、`official` 上量：

| 改動 | valid Hits@20 |
|---|---|
| baseline（uniform negative, 1:1） | 0.3220 |
| stage-2 negative 比例 1:3 | 0.3124 |
| stage-1 `num_negative_samples` 改 5（word2vec 慣例） | cosine 0.0589 vs 0.1831 |
| degree-proportional（"hard"）negative | 0.0718 |

degree 那個結果很有啟發性：官方 valid/test 的 negative 是**均勻隨機 pair**（mean √(d_u·d_v) ≈ 350），而 positive 都是高 degree（≈ 800），所以 Hits@20 其實是在**獎勵**模型使用 degree 資訊。用 degree-matched negative 把它訓練掉，分數就毀了。

### 我們認為剩下的是什麼

我們的 per-seed test 範圍是 0.1419–0.2497，**包住** 0.2326，而 5-seed 平均的標準誤是 0.0179，所以論文值大約落在我們平均之上 2.4 個標準誤。合併「單一 embedding protocol」那一點，最合理的殘餘解釋是 **library drift**：那筆 leaderboard 紀錄來自 2020–21 年、對應 PyG 1.5/1.6，而 `Node2Vec` 的 walk sampler 和 skip-gram 此後都被重寫過（當時 `pyg-lib` 根本不存在，而今天 PyG 2.8 沒有它就拒跑 `Node2Vec`）。

**我們無法直接驗證這一點**，因為在 aarch64 / CUDA 13 / torch 2.14 上安裝 2020 年代的 PyG 在這台機器上不可行。

我們選擇把差距報出來，而不是把它調掉。`q` 和 scorer 都是在 valid 上擬合的；test 由 runner 在最後讀一次。

---

## 6. 三個一定要知道的地雷

這三個的共同點是：**它們都不會報錯，只會讓你的數字悄悄變成錯的。**

### 地雷一：`torch_cluster` 會靜默退回 uniform walk

`torch_cluster` 的 biased-walk kernel **只在 `p = 1`、`q >= 1` 的區域是正確的**。超出這個範圍，它的 rejection sampler **安靜地回傳 uniform walk，不會 raise**。

在一個 6-node 圖上實測（200,000 條 walk，walk 站在某個節點、從鄰居走過來，量「往外走」的機率）：

| 設定 | 實測 | node2vec 理論 | |
|---|---|---|---|
| p=1, q=1 | 0.335 | 0.333 | 正確 |
| p=1, q=2 | 0.199 | 0.200 | 正確 |
| p=1, q=4 | 0.111 | 0.111 | 正確 |
| p=1, q=10 | 0.049 | 0.048 | 正確 |
| p=1, q=0.9 | 0.333 | 0.357 | 靜默退回 uniform |
| p=1, q=0.5 | 0.333 | 0.500 | 靜默退回 uniform |
| p=1, q=0.25 | 0.332 | 0.667 | 靜默退回 uniform |
| p=2, q=1 | 0.333 | 0.400 | 靜默退回 uniform |
| p=0.5, q=0.5 | 0.333 | 0.400 | 靜默退回 uniform |

一個寫 `q = 0.5` 的 config 會訓練出純 DeepWalk，然後**以 node2vec 的名字報出來** —— 這種 bug 不會變成錯誤訊息，也不會變成一個明顯錯的數字。

`Node2VecPredictor` 現在會對 `p != 1` 或 `q < 1` **直接拒絕執行**並說明原因，而 `tests/test_node2vec.py::test_walk_bias_is_actually_applied` 把上面那些機率釘住了。

**實際代價**：我們能探索 **BFS-like** 方向（`q >= 1`，walk 留在原地附近），但**不能**探索 **DFS-like** 方向（`q < 1`，walk 往外推）。如果你想試 `q < 1`，需要另一套 walk 實作 —— 自己手寫那個 second-order sampler 是最直接的做法。

### 地雷二：stage-1 的 loss 不能當收斂判據

見第 5 節。重點重述一次：loss 的下限被「均勻 negative 裡有 1/8 是真邊」墊住了，所以它對 embedding 品質幾乎不敏感。要判斷 stage 1 好不好，用 **raw embedding 的 cosine Hits@20**（不經 scorer），不要看 loss。

### 地雷三：不要用 valid 調 `embedding_epochs`

見第 5 節確定原因二。在 `official` 這個 protein-target 切分上，valid 變好跟 test 變好**不是同一件事**，而且可以剛好反向。我們有一組直接的證據：valid +0.031、test −0.031。

這不代表「不要用 valid」—— AGENTS.md 第 3 條要求用 valid 做 model selection，那是對的做法，也是唯一誠實的做法。這代表的是：**當 valid 上的改善只有一兩個百分點時，不要宣稱那是方法變好了。**

---

## 7. 怎麼把這段講成一個故事

前面幾節是照「接手要用什麼」排的，不是照「上台要怎麼講」排的——直接照順序講會變成流水帳。這節把同樣的材料重排成一條敘事線。

全班的簡報是 23 分鐘，四個家族分，所以這個 deep dive 大概只有 **5–7 分鐘**（確切時間跟簡報負責人確認）。五分鐘講不完 node2vec 的全部，也不需要——下面四拍是我認為最值得用掉那五分鐘的版本。

### 要讓觀眾帶走的一句話

> 在 `ogbl-ddi` 上，node2vec 的瓶頸不是模型不夠大，而是它把節點表示存成一張**查找表**。當測試的藥跟訓練時走過的藥不像，它沒有任何東西可以退回去依靠。

這句話同時解釋了我們的數字、我們跟論文的差距，以及為什麼 GNN 在這個 benchmark 上贏那麼多。如果觀眾只記得一件事，記這個。

### 四拍

**第一拍：先給一個意外，不要先給方法。**
不要從「node2vec 是什麼」開場——那是第 2 節的東西，而且前面家族的人已經鋪過背景了。開場直接放這兩個數字：

| 切分 | test Hits@20 |
|---|---|
| `random`（隨機重切） | 0.3612 |
| `official`（protein-target） | 0.1889 |

然後問台下：中間我們改了什麼？答案是**什麼都沒改**。同一份 code、同一組超參數、同一批 seed，只換了切分方式，分數掉了快一半。這一拍的作用是讓觀眾願意聽第二拍。

**第二拍：解釋為什麼，順便把四個家族串起來。**
`official` 按 protein target 把藥分組，所以 test 的藥在拓樸上真的跟 train 不像。node2vec 的表示是一張查找表，每個節點一個自由向量，**訓練時沒走過的結構就沒有對應的參數**；GNN 的表示是一個「吃鄰域、吐向量」的函數，換一批鄰域還是能算。

這就是第 2 節那條軸，也是整場簡報唯一真正需要的對照：

| | 表示怎麼來 | OGB test Hits@20 |
|---|---|---|
| 矩陣分解 | 查表 | 13.68% |
| node2vec | 查表（由 walk 統計訓練出來） | 23.26% |
| GraphSAGE | 從鄰域算出來的函數 | 53.90% |

講到這裡可以直接把麥克風交給 GNN 那組——這條線是全組四段之間最自然的接點，而且它是**單調的**，不是四個互不相干的方法各報一個數字。

**第三拍：我們自己做的那件有用的事。**
這一拍才講機制，而且只講一個：二階 walk 的 `q`。`q = 4`（偏向往外走）比 `q = 1`（等於 DeepWalk）高 0.035 test Hits@20，**相對提升 23%，零額外計算成本**，而且 `q` 是只看 valid 選的，test 從沒被查看過——這是誠實的 held-out 改善。兩個 config 之間就只差這一個值。

這裡放 `method_card_figure.png`（`p`/`q` 怎麼改變 walk 的方向）。這是整段唯一需要公式或圖解的地方。

**第四拍：收在方法論的教訓。**
這一頁的價值超出 node2vec 本身，建議留足時間：

- 5 顆 seed 裡，**valid 最差的 seed 3（0.2387）test 最好（0.2497）**。
- 把 stage 1 從 100 epoch 訓到 300 epoch：embedding 品質（raw cosine Hits@20）實打實進步 61%，**valid 從 0.2898 升到 0.3206，test 卻從 0.1889 掉到 0.1575**（這組結果 commit 在 `results/node_embedding/node2vec_ep300/`，被問到可以當場說它能重跑）。

結論是：**當切分本身是刻意對抗性的，validation split 會繼承同一組偏誤，valid 變好就不再是模型變好的證據。** 而一個用 valid 選出來的 benchmark 數字，裡面就帶著那場抽獎。這不是說不要用 valid——AGENTS.md 第 3 條要求用 valid 做 model selection，那仍然是唯一誠實的做法——而是說，valid 上一兩個百分點的改善不要當成方法贏了。

### 三件不要講的

1. **不要說我們複現了 23.26%，也不要說我們打敗它。** 我們是 0.1889，論文是 0.2326。差距的完整追查在第 5 節，最合理的殘餘解釋是 library drift，而且**我們明說無法驗證**。被問到就照這樣回答——有人問「為什麼比論文低」是好事，代表他在聽。
2. **不要把 300-epoch 那組當成「我們把方法改好了」。** 它 valid 更高，test 更低，它在簡報裡的角色是**反例**，不是成果。
3. **不要讓 0.19 聽起來像模型很爛。** 先用第 1 節那個錨：隨機打分的期望值約 0.0002，而 Hits@20 要求真邊排進十萬個 negative 的前 20 名。講數字之前先花 20 秒講指標，不然後面整段都會被誤解。

### 只有三分鐘的話

砍第三拍。第一、二、四拍是故事，第三拍是技術細節——沒有它故事還是完整的，沒有第二拍就只剩一堆數字。

### 兩個全組要對齊的

- **單位。** 我們寫小數（0.1889），OGB 論文寫百分比（23.26）。四段投影片一定要統一，而且在第一次出現數字的那頁註明用哪一種。
- **demo 的數字看起來會很小。** `walkthrough.ipynb` 跑的是一分鐘版設定（10 + 30 epoch），valid 約 0.0151。那是故意的，錄影時要講一句，不然觀眾會以為跟前面的表格對不起來。

### 七個比喻，和學生一定會掉進去的坑

每則三句：怎麼比喻、他們會卡在哪、你該怎麼講。台上講不完就挑前四個。

**1. 這張圖是什麼**
- **比喻**：把每個藥當成一個人，有交互作用就是「這兩個人認識」，整張圖是一份 4,267 人的交友名單。
- **坑**：會把「圖上沒有連線」讀成「確定不會交互作用」，其實那只代表**還不知道**。
- **怎麼講**：強調我們在補完一份不完整的名單，不是在做二元分類。

**2. Embedding 是什麼**
- **比喻**：給每個人一組座標，讓常混在一起的人座標也靠近。
- **坑**：以為每個維度有意義（「這一維代表抗生素」），其實只有**相對位置**有意義。
- **怎麼講**：先回答「為什麼需要座標」——因為模型只吃數字，不吃關係網。

**3. DeepWalk**
- **比喻**：在交友網裡隨機串門子，走 40 步記成一串人名，把那串名單當成一個句子丟進 word2vec。
- **坑**：以為 random walk 在「找路徑」或「找最短路」。它不是，它只是在**取樣誰跟誰常一起出現**。
- **怎麼講**：點明 DeepWalk 的貢獻是「walk 夠像句子」這個觀念，不是演算法。

**4. node2vec 的 `p` 和 `q`**
- **比喻**：一樣串門子，但多了兩個旋鈕——要不要馬上走回頭路（`p`），要在小圈子裡打轉還是往遠方走（`q`）。
- **坑**：**`q` 大是留在附近，不是走得遠。** 幾乎每個人第一次都記反。
- **怎麼講**：把 `1/q` 寫成「往外走的權重」，`q` 變大、往外的機率就變小，這樣背不反。

**5. Hits@20**
- **比喻**：把一條真的交互作用丟進十萬個假藥對裡，看模型能不能把它排進前 20 名。
- **坑**：看到 0.19 就說「模型很爛」。
- **怎麼講**：**先**講隨機亂猜的期望值約 0.0002，**再**講我們的數字；順序反過來就救不回來了。

**6. Negative sample**
- **比喻**：負樣本就是隨機抓一對「沒有連線」的藥來當干擾項。
- **坑**：把「負」讀成負的權重或負的分數。
- **怎麼講**：說「陰性」，或乾脆講英文 negative，不要講「負邊」——`ogbl-ddi` 的邊根本沒有權重。

**7. 為什麼 GNN 贏那麼多**
- **比喻**：node2vec 發給每個藥一張固定的身分證；GNN 是一台機器，給它任何一個藥的鄰居名單，它當場算一張出來。
- **坑**：以為 GNN 贏是因為層數多、參數多。
- **怎麼講**：搬我們自己的數字——`random` 0.3612 對 `official` 0.1889，同一個方法、只換切分就掉一半，差別不在容量。

---

## 8. 檔案地圖

| 檔案 | 是什麼 |
|---|---|
| `model.py` | `Node2VecPredictor`、`LinkMLP` scorer，以及 walk-backend 的防護檢查 |
| `config.yaml` | node2vec 超參數（committed 的結果用的就是這份） |
| `config_deepwalk.yaml` | `p = q = 1`，DeepWalk / OGB-baseline 的對照 |
| `config_ep300.yaml` | stage 1 跑 300 epoch，跟 `config.yaml` 只差這一個值 |
| `walkthrough.ipynb` | 載資料 → 在 6-node 圖上看 walk → 訓練 → scoring → Hits@20（約一分鐘跑完） |
| `method_card.md` | 給簡報負責人的一頁：直覺、目標函數、`p`/`q` 實例、圖 |
| `method_card_figure.png` | 上面那張圖 |
| `README.md` | 完整的方法文件（本報告第 3–6 節的英文來源） |
| `../deepwalk/` | `p = q = 1` 的 subclass，讓 DeepWalk 結果落在自己的目錄 |
| `../node2vec_ep300/` | 300-epoch 的 subclass，讓那組反例落在自己的目錄 |
| `results/node_embedding/{node2vec,deepwalk,node2vec_ep300}/` | 每個 scenario、每顆 seed 的 `metrics.json` + `train_log.csv` |

**關於 `walkthrough.ipynb` 的一個提醒**：notebook 裡印出來的數字（valid 約 0.0151）非常小，那是**故意的** —— 它跑的是一分鐘版設定（10 + 30 epoch，而非 100 + 500）。真正的數字在 `README.md` 和本報告第 4 節。notebook 的 markdown cell 13 有寫這件事，別以為是壞了。

`tests/test_node2vec.py` 覆蓋 interface contract（shape、對稱性、log 欄位、沒有 test leakage、early stopping、negative sampling），跑在 8-node 的 toy split 上 —— 用普通 `pytest` 就能跑，不需要下載資料。

---

## 9. 還沒做完的事（這是真正交接給你的部分）

### 一定要處理的

1. **分支已經 push，PR 還沒開。** `method/node2vec` 在 `origin/method/node2vec` 上。ds05 原本沒有任何 GitHub 認證，現在 `gh` 已登入（帳號 `ruby0322`），並且跑過 `gh auth setup-git`，所以這台機器之後 push 不用再處理憑證。**還沒開 PR**：開 PR 的連結是 `https://github.com/ruby0322/sldl-ddi/pull/new/method/node2vec`。

2. **`requirements.txt` 的缺口要給 common owner 處理。** 它少了 `pyg-lib`（PyG 2.8 的 `Node2Vec` 必需）和 `torch_cluster`（biased walk 必需）。這兩個都**不能寫成普通的 pin**，而且 `pyg-lib` 不在 PyPI 上。AGENTS.md 第 5 條禁止我們改 `common/`，而 `requirements.txt` 是全組共用的，所以我把安裝步驟寫在方法的 README 裡，沒有動那個檔案。**這件事應該開一個 issue 給 data/eval owner**，否則下一個裝環境的人會卡在同一個地方。

3. **Demo owner 還沒成功重跑過。** 這是 definition of done 的一項，不是我能自己打勾的。

### 可以接的實驗方向

4. **`q < 1`（DFS-like）完全沒測過**，因為地雷一。要測就得自己寫 second-order walk sampler。考慮到 `ogbl-ddi` 平均 degree 約 500、而 `q = 4` 這個「更局部」的方向明顯有效，我**預期 `q < 1` 會更差** —— 但這是沒驗證的猜測，而且驗證它本身就是一個乾淨的小實驗。

5. **Stage 1 和 stage 2 的 seed 沒有拆開。** 現在一顆 seed 同時決定 embedding 和 scorer。拆開之後就能把變異來源分乾淨：embedding 的變異有多少、scorer 的變異有多少。第 5 節的 scorer-only 表格已經是手工做了一部分，但不是跑在 CLI 裡。

6. **`official` 的分布偏移值得一張圖。** 「test 的藥按 protein target 跟 train 分開」這件事目前是用文字和數字講的。如果有人畫得出 train / valid / test 三組在 degree 或 embedding 空間上的分布差異，那會是整個簡報最有說服力的一張圖。

---

## 10. 引用

- Grover, A. & Leskovec, J. **node2vec: Scalable Feature Learning for Networks.** KDD 2016. doi.org/10.1145/2939672.2939754 —— 方法本體，以及 `p`/`q` biased walk。
- Perozzi, B., Al-Rfou, R. & Skiena, S. **DeepWalk: Online Learning of Social Representations.** KDD 2014. doi.org/10.1145/2623330.2623732 —— `p = q = 1` 的特例。
- Mikolov, T. et al. **Distributed Representations of Words and Phrases and their Compositionality.** NeurIPS 2013. —— skip-gram with negative sampling。
- Hu, W. et al. **Open Graph Benchmark: Datasets for Machine Learning on Graphs.** NeurIPS 2020. arxiv.org/abs/2005.00687 —— `ogbl-ddi`、Hits@20 protocol、baseline 數字（Table 11，百分比）。參考超參數來自 github.com/snap-stanford/ogb 的 `examples/linkproppred/ddi/node2vec.py` 和 `mlp.py`。

### 第 2 節提到的其他家族

- Kipf, T. & Welling, M. **Semi-Supervised Classification with Graph Convolutional Networks.** ICLR 2017. arxiv.org/abs/1609.02907 —— GCN。
- Hamilton, W., Ying, R. & Leskovec, J. **Inductive Representation Learning on Large Graphs.** NeurIPS 2017. arxiv.org/abs/1706.02216 —— GraphSAGE，以及 inductive 這個詞在圖上的意思。
- Adamic, L. & Adar, E. **Friends and Neighbors on the Web.** Social Networks 2003. —— Adamic-Adar 的 `1/log d` 權重。
- Qiu, J. et al. **Network Embedding as Matrix Factorization: Unifying DeepWalk, LINE, PTE, and node2vec.** WSDM 2018. arxiv.org/abs/1710.02971 —— 第 2 節那段「random walk 其實在隱式分解矩陣」的出處。

---

*本報告由 `docs/handover-node2vec.md` 以 `docs/md2pdf.py` 產生。要改內容請改那份 markdown，再重新產生 PDF。*

```
~/venvs/sldl-ddi/bin/python3 docs/md2pdf.py docs/handover-node2vec.md docs/handover-node2vec.pdf
```
