# 01 安裝

**這一步的目標：** 在你的電腦上合成出第一個 `out.wav`。大約需要 20 分鐘，硬碟要留 8 GB 左右。

## 你需要什麼

| 項目 | 需求 |
|---|---|
| Python | 3.10 到 3.12（發布版在 3.12 上測試） |
| 作業系統 | Linux（已測試）。macOS 的 pip 沒有 pynini，要先用 conda 安裝 |
| 硬碟 | 權重 2.6 GB、Barbet 文字編碼器 2.3 GB，再加上 Python 環境 |
| GPU | 不需要。CPU 可以跑；有 NVIDIA GPU 會更快（約需 6 GB 顯示記憶體） |
| Hugging Face 帳號 | 下載權重前要先在模型頁面填寫申請表（自動核准） |

## 1. 下載程式碼

```bash
git clone https://github.com/OpenFormosa/BlueMagpie-TTS-v2
cd BlueMagpie-TTS-v2
```

## 2. 建立環境

先到 https://pytorch.org 依你的機器安裝 PyTorch（請用 2.16 以前的版本；2.16 拿掉了 `torch.jit.script`，浮水印套件 audioseal 0.2.1 會無法匯入），再安裝其他套件：

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

**只需要一個環境。** 文字前端（辭典、未知詞讀音、斷詞）和主程式在同一個環境裡跑。
它用的是內附的 Montreal Forced Aligner 精簡版（`renderer-v5/mfa_lite/`），只需要 pip 就裝得起來的 pynini、spacy-pkuseg、dragonmapper、hanziconv。

macOS 請先用 conda 裝好 pynini，再跑上面的 `pip install`：

```bash
conda install -c conda-forge pynini=2.1.7
```

斷詞器第一次使用時會下載幾 MB 的模型到 `~/.pkuseg`。離線的機器請設定 `PKUSEG_HOME` 指到一份副本。

## 3. 申請並下載權重

1. 到 https://huggingface.co/OpenFormosa/BlueMagpie-TTS-v2 填寫申請表，同意可接受使用政策。
2. 在終端機登入：`hf auth login`
3. 下載：

```bash
python scripts/download_assets.py
```

這會把權重放到 `assets/BlueMagpie-TTS-v2`，把 Barbet 文字編碼器放到 `assets/barbet-1b-structured-sft`，並把前端用的小表格連結到程式旁邊。
文字編碼器固定在訓練時用的版本，所以每個人得到的結果都一樣。

檔案放在別的地方也可以：

```bash
export AF_BUNDLE=/data/BlueMagpie-TTS-v2 AF_TEXT_LM=/data/barbet-1b-structured-sft
python scripts/install_assets.py --bundle "$AF_BUNDLE"
```

## 4. 確認可以跑

```bash
python scripts/synth.py "今天天氣很好，我們去公園散步。" -o out.wav --device cpu
python release/smoke.py out/smoke --device cpu      # 每個功能各跑一次，最後會印出失敗幾項
```

載入引擎約需 10 秒到 1 分鐘（第一次讀檔較慢）。12 執行緒的 CPU 上，長段落大約每秒語音花 1 秒計算；短句有固定開銷，一句約 8 秒。預設的破音修補平均再多花約三成時間。

## 常見問題

| 症狀 | 原因與解法 |
|---|---|
| `pip install` 找不到 pynini | 不是 Linux x86_64 的機器。請先用 conda 安裝 pynini，見第 2 步 |
| 前端啟動失敗（找不到 pynini 或 dragonmapper） | 引擎用 `python3` 啟動前端。請先啟用第 2 步的環境；或設定 `AF_FRONTEND_PYTHON` 指到這個環境的 python |
| 下載權重時出現 401／403 | 還沒申請，或還沒 `hf auth login` |
| 斷詞器下載失敗 | 機器離線，請設定 `PKUSEG_HOME` |

下一篇：[02 第一句話](02-first-sentence.md)
