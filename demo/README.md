# SLDL Group 10 · Link Prediction Demo

## Demo v3 · Jupyter Notebook

開啟 [demo_v3.ipynb](demo_v3.ipynb)。在 repo 根目錄啟動 JupyterLab，選 **Restart Kernel and Run All Cells** 啟用七章的逐步操作。

```powershell
python -m pip install jupyterlab ipywidgets
python -m jupyterlab
```

V3 使用同一份已驗證的 `web/assets/demo.v1.json`。播放不需要模型權重、GPU 或本機網站服務。GitHub 預覽可看到已存的靜態結果。要用 Notebook 現場互動，請在 JupyterLab 重跑各儲存格。下方的 V2 網頁仍可做錄影備援。

在三個 Family 章節，上方選單切換方法，同一條步驟條同步更新左邊 A–B 和右邊 A–C。權重例、橋接遊走和三點鏈各有可展開的補充區，有自己的方法選單。比較方法若缺這兩組配對的實測分數，主畫面會顯示缺值，完整測試結果仍可在 Full Benchmark 查看。

Node2Vec 兩欄下方的下一跳機率使用官方完整訓練圖。表內列出圖上鄰居，其他鄰居以機率合計呈現。需要重建這份資料時，在已有官方資料與專案環境的建置機執行 `python -m demo.export_walk_v3`；展示時直接讀取 `walk_v3.json`。

原 Quick run 包含 AA、node2vec 和 GraphSAGE。其餘方法使用相同 Official split 與 seed 0 補跑到原 Quick run 根目錄下的各方法資料夾。DeepWalk 跑 10 + 30 epochs，GCN 跑 5 epochs，node2vec 300 ep. 保留 300 個 embedding epochs 並搭配 30 個 scorer epochs。V3 由 `quick_v3.json` 讀取補跑的配對分數，揭曉章節可展開查看全部補跑方法。Full Benchmark 仍使用正式五 seed 結果。

```powershell
python -m demo.complete_quick_runs
python -m demo.export_quick_v3
```

第一條指令略過已有 `metrics.json` 的補跑結果，可用 `--method` 指定單一方法。第二條指令核對切分、配對索引與已存的 valid 指標，再匯出三組配對分數、門檻和來源雜湊。

## Demo v2 · 互動式網頁

在 repo 根目錄執行下方指令，開啟 http://127.0.0.1:8000/ 。

```powershell
python -m http.server 8000 --bind 127.0.0.1 --directory demo/web
```

播放只需 `demo/web/`，資料已匯出到 `assets/demo.v1.json`。可整份複製到另一台機器並用本機 HTTP 服務播放。章節列可快速跳轉，左右鍵步進，空白鍵播放或暫停，R 重置，Home 返回資料頁。

建置機需安裝本專案相容環境，並保有 Official 資料與指定 Quick run。從 repo 根目錄執行：

```powershell
python -m demo.export_demo --quick-run 20261211T153000Z-e7257254
python -m pytest tests/test_demo_contract.py tests/test_demo_benchmark.py tests/test_demo_cases.py tests/test_demo_export.py
```

匯出器會核對切分指紋、案例列與 valid 分數，聚合 `results/` 的正式指標，並保留各筆輸入的 SHA-256。v2 的 Quick 揭曉使用 2026-12-11 的整組結果。下方原 Notebook 的手寫表內含 2026-12-09 的 GraphSAGE 數字。錄影分鏡與備援見 [錄影清單](recording_checklist.md)。

在 JupyterLab 開啟 [`demo.ipynb`](demo.ipynb)，即可查看已執行的 Quick Demo 與正式圖表。Notebook 以繁體中文解說，圖表、程式碼及輸出欄位使用英文。

## 兩種執行模式

| `MODE` | 執行內容 | 輸出位置 |
| --- | --- | --- |
| `benchmark` | 教學玩具例、五個 seeds 的正式結果、三張比較圖 | `demo/figures/` |
| `quick` | 教學玩具例、真實資料統計、Adamic–Adar 打分、node2vec 10＋30 epochs、GraphSAGE 5 epochs，以及真實 valid/test 評估 | `demo/quick_runs/<run-id>/` |

如需重現，先設定 `MODE`，再在 JupyterLab 選 **Restart Kernel and Run All Cells**。只有一般分析套件時可設 `MODE = "benchmark"`。Quick 可用 `QUICK_METHODS` 選擇要執行的方法。`QUICK_DEVICE` 可以指定 `cpu` 或 `cuda`，預設自動判斷。若所選裝置的 PyG Sparse CSR 測試失敗，可在 Notebook 設 `GNN_SPARSE_ADJACENCY = False` 改走 edge list，並重新量測耗時及記憶體。

## 環境及重現

在含有 `common/`、`methods/` 和 `results/` 的 repo 根目錄執行。正式模式需要 Python 3.11+、JupyterLab、pandas 2.1+、NumPy 和 Matplotlib：

```bash
python -m pip install jupyterlab 'pandas>=2.1' numpy matplotlib
python -m jupyterlab
```

Quick 模式要先在所用的 Python 環境安裝與硬體相容的 PyTorch，再安裝 repo 的 `requirements.txt`。node2vec 額外需要與現有 PyTorch build 相容的 `pyg-lib`，以及提供偏置遊走的 `torch_cluster`。請參照 [node2vec 環境說明](../methods/node_embedding/node2vec/README.md#environment--read-this-before-installing) 核對 OS、Python、Torch、CUDA 與架構。`nvidia-smi` 列的是驅動支援的 CUDA 版本，套件選擇以目前 Torch build 為準。

```bash
python -m pip install -r requirements.txt
python -m common.data --download
python -m pytest -m data
python -m pytest tests/test_node2vec.py
python -m pytest
python -m jupyterlab
```

資料透過專案的共用載入器取得，離線環境可沿用其他機器以同一載入器下載的完整 `data/ogbl_ddi/`。`pytest -m data` 驗證切分指紋及資料洩漏。套件或資料檢查若失敗，請保留版本、裝置及錯誤訊息。GB10 的 node2vec 文件有記錄 SparseAdam 偶發的 CUDA 錯誤，錄影應使用已驗證完成的預先執行結果。

本機 Windows 的 Python 3.13.14 配合 Torch `2.11.0+cu128` 時，已用 `pyg-lib 0.9.0+pt211cu128` 和 `torch_cluster 1.6.3+pt211cu128` 通過分支的 19 個 node2vec 測試，含偏置遊走測試。與此環境相同時可從對應索引安裝。其他 Torch build 要改用相符的索引和版本。 [PyG Windows wheels](https://data.pyg.org/whl/torch-2.11.0+cu128.html)

```bash
python -m pip install --no-index --find-links 'https://data.pyg.org/whl/torch-2.11.0+cu128.html' 'pyg-lib==0.9.0+pt211cu128' 'torch_cluster==1.6.3+pt211cu128'
```

資料來源為 [Open Graph Benchmark · ogbl-ddi](https://ogb.stanford.edu/docs/linkprop/#ogbl-ddi)。拓樸、GNN 和 Random baseline 的結果來自 `main` 的 `73cb885`。node2vec、DeepWalk、300-epoch 對照及對應原始碼來自 `method/node2vec` 的 `db3814a`。正式表格讀取每個 run 的 `metrics.json`，將原始 fraction 轉換成百分比，用 `ddof=1` 計算樣本標準差。`N/A` 表示該情境沒有正式 run。誤差線顯示 seed 間的樣本標準差。

### 本機驗證紀錄

- 正式模式從新的 Jupyter kernel 跑完約 4 秒，讀入 135 份正式結果，產出三張圖。已檢查每格的 seed 數、樣本標準差和 `N/A`，以及執行前後的結果檔雜湊。
- Windows 上以 RTX 5060 Laptop GPU 完整執行含正式圖表的 Quick Notebook，共約 145 秒。Adamic–Adar 在 CPU 建立分數矩陣約 5.0 秒，node2vec 與 GraphSAGE 在 CUDA 訓練分別約 103.5 和 10.7 秒。正式結果檔案執行前後雜湊一致。
- 五個實資料測試全部通過，包含三個切分指紋和資料洩漏檢查。整合後的快速測試為 86 通過、1 失敗。既有的 `test_training_reduces_loss[GraphSAGEPredictor]` 在玩具圖上從平均 `1.1993` 降到 `0.6222`，測試門檻是 `0.5996`。

## 錄影安排（6:40）

錄影前設定 `MODE = "quick"` 並保留 `SHOW_FORMAL_RESULTS = True`。執行完成後，同一份 Notebook 會同時保有短訓練輸出與正式圖表。錄影時依下表捲動畫面即可。正式圖表也可以直接開啟 `demo/figures/` 的 PNG。

| 時間 | 畫面與操作 | 講稿提示 |
| --- | --- | --- |
| 0:00–0:45 | 第 1 節資料統計，捲到玩具圖前 | 「每個藥物是一個節點，已知交互作用是一條邊。沒有節點特徵，所以我們比較三種利用圖結構的方法。輸出是候選藥對的排序。」 |
| 0:45–1:15 | 第 2 節指向門檻及平手那列 | 「把每個正樣本和同一組負樣本比較。只有嚴格高於第 20 高的負樣本才得分。玩具例有五組正樣本，三組命中。」 |
| 1:15–2:05 | 展示第 3 節前的六節點真實圖，用游標指 X 和 Y | 「今天一直問同一題，A 應該把 B 還是 C 排前面？兩個候選都和 A 共享 X、Y。CN 給一樣的分數，AA 按 degree 加權之後還是平手。」 |
| 2:05–3:05 | 留在同一張圖，沿 A → X → B → D 移動游標 | 「node2vec 會收集很多這樣的路線。走到 B 後可以直接到 D，走到 C 後走不了同樣的下一步。模型從遊走共現學向量，再用向量幫配對打分。」 |
| 3:05–4:05 | 留在同一張圖，依序指 B、D 和 C，可簡短切到第 5 節向量表 | 「GraphSAGE 更新 B 時會平均 B 的鄰居，D 在裡面。C 則用自己那一組鄰居。用更新後的向量，就能分別替 A–B 和 A–C 打分。」 |
| 4:05–4:25 | 第 5 節末尾揭曉同一題的三種分數 | 「A–B 是驗證集留出的已知邊。AA 打平，這次 node2vec 和 GraphSAGE 都把 A–B 排在前面。接下來看整批配對的表現。」 |
| 4:25–6:10 | 依序切到 Official、訓練邊減半、Random split 的圖 | 「每點或每柱是五個 seeds 的均值。Official 上 GraphSAGE 最高，node2vec 均值接近 AA。訓練邊減半時，這組學習式方法跌得較多。Random 同時改到正樣本切分與評估負樣本。」 |
| 6:10–6:40 | 捲到第 8 節，停在實務建議 | 「要容易解釋的基準，先看 heuristics。重用固定向量時考慮 node2vec。追求這張圖上的 Hits@20，可優先驗證 GraphSAGE。評估情境要貼近實際可用的圖。」 |

### 工作站與本機瀏覽器

工作站可在 tmux 裡執行 `python -m jupyterlab --no-browser --ip=127.0.0.1 --port=8888`。本機執行 `ssh -N -L 8888:127.0.0.1:8888 <帳號>@<工作站>`，使用工作站 Jupyter 印出的 token URL 開啟本機 `127.0.0.1:8888`。OBS 錄製瀏覽器畫面即可。

### ZIP 建議

包含 `common/`、`methods/`、`tests/`、`demo/`、正式 `metrics.json`、`train_log.csv`、repo README、`AGENTS.md` 和 `requirements.txt`。確認 ZIP 中有 `methods/node_embedding/` 和 `results/node_embedding/`，並能從解壓後的 repo 根目錄獨立執行。資料用來源和下載指令交代。可省去 `data/`、虛擬環境、快取、`.git/`、Quick run 資料夾及模型 `.pt`。


### MEMO 

gnn通常是做最好的
