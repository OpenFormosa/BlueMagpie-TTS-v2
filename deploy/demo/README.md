# 線上試用頁

https://tts.openformosa.com/ 的程式：一個 FastAPI 伺服器、一個手機優先的網頁，以及安裝與守護腳本。
試用頁只開放輸入文字與描述聲音，不接受上傳錄音，所以不能複製任何人的聲音。

## 設計

| 項目 | 做法 |
|---|---|
| 隱私 | 文字與聲音只在記憶體裡。聲音保留 10 分鐘（總量上限 300 MB）後丟掉。伺服器不寫存取紀錄，也不記 IP |
| 排隊 | 先到先做。每位訪客同時 1 個、每小時 30 個；全部最多 30 個在排 |
| 浮水印 | 每段聲音都在引擎裡加上浮水印。模型程序如果交出沒有浮水印的聲音，就會停掉，不再提供服務 |
| 防濫用 | Cloudflare Turnstile（pre-clearance，主機不放 secret）；文字最多 200 字，停頓與長度標記有上限 |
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
| `POST /api/jobs` | 送出一段文字（JSON） |
| `GET /api/jobs/{id}`、`WS /api/jobs/{id}/ws` | 進度 |
| `GET /api/jobs/{id}/audio` | 16 kHz WAV（支援 Range） |
| `POST /api/jobs/{id}/cancel` | 取消 |
| `GET /healthz`、`GET /metrics` | 健康檢查、Prometheus 計數 |

## 測試

```bash
# 假模型，不需要權重與 GPU
TTS_FAKE=1 TTS_WORKERS=2 python -m uvicorn server:app --app-dir deploy/demo --port 8765 &
TTS_DEMO_URL=http://127.0.0.1:8765 pytest deploy/demo/tests

# 在主機上確認文字與聲音不落地、紀錄裡沒有 IP（strace 需要 root）
sudo python3 deploy/demo/tests/no_disk_writes.py --pid auto
```

每次改部署都要在主機上跑一次 `no_disk_writes.py`。
