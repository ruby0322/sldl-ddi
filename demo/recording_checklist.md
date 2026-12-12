
# Demo v2 錄影清單

- 從 repo 根目錄執行 `python -m http.server 8000 --bind 127.0.0.1 --directory demo/web`，用瀏覽器開啟 http://127.0.0.1:8000/ 。切為全螢幕，確認章節列與控制列清楚可見。
- 00:00 Dataset。查看切分、點 A、進入六點圖。
- 00:40 Metrics。點與門檻同分的正樣本，按下一步顯示 3/5。
- 01:05 AA。投票，查看 B、C 和 X、Y 的權重，指出平手。
- 02:00 Node2Vec。切換 B/C，再比較橋接圖的 q 值，推進至 Quick 分數。
- 03:00 GNN。比較 B/C 的完整 train degree。在同一玩具例切換 GraphSAGE / GCN，回到 GraphSAGE 查看 Quick logit。
- 04:00 揭曉。先展示原案例，切 E 看分歧，再顯示 valid 第 20 高負分。說明 E 是依已存驗證結果挑選的例子。
- 04:55 Full benchmark。以 Hits@20 為主，切 Official → Edges 0.5 → Random → Official。6:40 收尾。
- 錄前將 `web/` 複製到另一目錄，關閉外網後開啟本機伺服器。用 1920×1080 和 1366×768 走完全程，確認無外部請求、版面可操作、錄影小於 7 分鐘。
- 準備 `demo/figures/00–03` 的 PNG 與 [分歧案例和門檻備援圖](figures/04_demo_v2_reveal.png)。原 Notebook 的手寫表使用另一個 Quick run 的 GraphSAGE 分數。

## 實作驗收紀錄

- 2026-12-12，Windows、Python 3.13.14、Torch 2.11.0+cu128。Demo 與既有資料切分共 22 個測試通過，包含三種情境的指紋。重建 JSON 的 SHA-256 為 `f5e54d79c2c2055c7535e798a35e219f4a3f0f63cafd9f72b65df12dfbe39f74`，與交付檔一致。
- 將 `web/` 複製到獨立暫存目錄，使用 Edge 的隔離瀏覽器環境，攔截所有非 localhost 請求。1920×1080 與 1366×768 的自動操作均走完七章、兩案例與九種正式比較，無外部請求、瀏覽器錯誤或水平溢位。驗證快速切場會取消播放，兩種尺寸皆容納正式結果和控制列。各輪操作約 4 秒，含切場後的計時器檢查。
- 6:40 是分鏡預估。真人口播與 OBS 錄製計時留待正式彩排。
