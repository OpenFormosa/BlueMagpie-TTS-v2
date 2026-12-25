# 線上試用頁

https://tts.openformosa.com/ 的程式：一個 FastAPI 伺服器、一個手機優先的網頁，以及安裝與守護腳本。
Hugging Face Space 用同一個網頁和同一套規則，見 [deploy/space](../space/README.md)。

## 可以試的功能

公開程式支援的功能都能在網頁上試。打開網頁就能按「唸出來」。下方的 32 個例子會填好文字和設定，按一下就播放。其他調整收在「調整唸法」裡，每個按鈕只做一件事。

| 分類 | 功能 |
|---|---|
| 讀音 | 臺灣讀音、中英夾雜、英文、數字、用拼音或注音指定 |
| 時間與重音 | 停頓、片段的秒數與快慢、重音、整段長度、字幕對時（可以貼 SRT）、語速 |
| 臺語 | 臺語漢字、國語轉臺語、國語夾臺語、臺羅指定、十個地方的腔調 |
| 聲音 | 複製聲音、用文字描述、隨機聲音、同一個聲音換語氣、沿用聲音、下載與載入聲音檔 |
| 播放與微調 | 邊合成邊播放、種子、步調與停頓的多寡、只在標點停頓、合成步數、引導強度、破音檢查開關 |

沒有放上網頁的，是給開發者除錯或比較用的引擎選項：`en_stress`、`tail_guidance`、`end_pause`、`flow_dtype`、`mlx`。

## 複製聲音的規則

- **先同意：** 訪客要勾選「這是我自己的聲音，或我已經取得聲音本人的明確同意」。沒有 `consent: true` 的請求，伺服器一律拒絕。
- **錄音不落地：** 瀏覽器先把錄音轉成 16 kHz 單聲道，最多 15 秒。伺服器只在記憶體裡用它算出聲紋和語速，工作一結束就丟掉。
- **聲音檔：** 結果附上 192 個數字的聲紋，讓訪客自己下載，格式和 `scripts/synth.py --voice` 相同。複製來的聲紋也是個人資料，伺服器和結果一起在 10 分鐘後丟掉。

## 設計

| 項目 | 做法 |
|---|---|
| 隱私 | 文字、錄音與聲音只在記憶體裡。錄音用完就丟；合成的聲音保留 10 分鐘（總量上限 300 MB）後丟掉。伺服器不寫存取紀錄，也不記 IP |
| 排隊 | 先到先做。每位訪客同時 1 個、每小時 60 個；全部最多 30 個在排 |
| 浮水印 | 每段聲音都在引擎裡加上浮水印。模型程序如果交出沒有浮水印的聲音，就會停掉，不再提供服務 |
| 防濫用 | Cloudflare Turnstile（pre-clearance，主機不放 secret）；唸出來的字最多 200 個（連標記最多 600），停頓、長度與錄音秒數都有上限 |
| 邊合成邊播放 | 模型程序每做好 0.4 秒就交給伺服器，再由 WebSocket 送到網頁；整段的 WAV 內容和串流完全相同 |
| 共用程式 | [synthesis.py](synthesis.py) 檢查請求、轉成引擎的參數；兩個試用頁都用它，所以功能和限制一樣 |
| 共用 GPU | `TTS_GPU_MEM_GB` 限制顯示記憶體用量；空間不夠時不在 GPU 上啟動，不會擠掉同一張卡上的其他服務 |

## 安裝（Ubuntu，需要 sudo）

```bash
sudo cp deploy/demo/demo.env.example /etc/bluemagpie-tts-demo.env
sudo chmod 600 /etc/bluemagpie-tts-demo.env      # 依註解填好設定
sudo bash deploy/demo/install.sh                  # 程式跟 main；可改成 <git-ref>，或 --local 使用已複製到 /opt/bluemagpie-tts-demo/src 的程式
```

安裝腳本可以重複執行，只補缺的東西，最後重啟試用頁。

- **權重：** 設定 `HF_TOKEN` 讓腳本下載（伺服器執行時會拿掉這個變數），或從能下載的電腦把權重複製到 `/opt/bluemagpie-tts-demo/assets/BlueMagpie-TTS-v2`。腳本會用 `SHA256SUMS` 檢查。
- **PyTorch：** 依驅動程式支援的 CUDA 版本自動選 cu130、cu128 或 cu126；`TTS_DEVICE=cpu` 用 CPU 版。
- **Tunnel：** `sudo bash deploy/demo/tunnel.sh`（瀏覽器登入，不用 token），或設定 `CF_TUNNEL_TOKEN`。
- **沒有 systemd 的主機（例如容器）：** `start.sh` 會用 `keep.sh` 守護。主機重開後執行 `sudo bash /opt/bluemagpie-tts-demo/src/deploy/demo/start.sh`。

## 介面

| 路徑 | 用途 |
|---|---|
| `GET /` | 網頁 |
| `GET /api/config` | 預設聲音、字數上限等設定 |
| `GET /api/status` | 模型程序與排隊狀態 |
| `POST /api/jobs` | 送出一段文字與設定（JSON，欄位見 `synthesis.parse_request`；錄音是 base64 的 16 kHz 16 位元 PCM） |
| `GET /api/jobs/{id}`、`WS /api/jobs/{id}/ws` | 進度；`stream: true` 的工作會在 WebSocket 送出二進位的聲音片段 |
| `GET /api/jobs/{id}/audio` | 16 kHz WAV（支援 Range） |
| `POST /api/jobs/{id}/cancel` | 取消 |
| `GET /healthz`、`GET /metrics` | 健康檢查、Prometheus 計數 |

## 測試

```bash
# 假模型，不需要權重與 GPU
TTS_FAKE=1 TTS_WORKERS=2 python -m uvicorn server:app --app-dir deploy/demo --port 8765 &
TTS_DEMO_URL=http://127.0.0.1:8765 pytest deploy/demo/tests

# 在主機上確認文字、錄音與聲音不落地，紀錄裡沒有 IP（strace 需要 root）
sudo python3 deploy/demo/tests/no_disk_writes.py --pid auto

# 在主機上用真的模型逐項試功能，並量時間（約 30 秒，錄音是它自己合成的）
PYTHONDONTWRITEBYTECODE=1 /opt/bluemagpie-tts-demo/venv/bin/python deploy/demo/tests/check_features.py http://127.0.0.1:8002
```

每次改部署都要在主機上跑一次 `no_disk_writes.py` 和 `check_features.py`。
