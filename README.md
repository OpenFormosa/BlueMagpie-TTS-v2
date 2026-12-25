<p align="center"><img src="docs/images/banner.png" alt="BlueMagpie-TTS V2 藍鵲" width="100%"></p>

# BlueMagpie-TTS V2

BlueMagpie-TTS V2（藍鵲）是說台灣華語、也說台語的語音合成模型，給需要在地讀音的開發者與研究者使用。讀音、時長、停頓與重音都可以直接寫在文字裡指定，不用重新訓練。

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-0b6b50?style=flat-square" alt="License: Apache 2.0"></a>
  <a href="https://huggingface.co/OpenFormosa/BlueMagpie-TTS-v2"><img src="https://img.shields.io/badge/Hugging%20Face-model-154f83?style=flat-square" alt="Hugging Face"></a>
  <a href="https://tts.openformosa.com/"><img src="https://img.shields.io/badge/demo-try%20it-c64332?style=flat-square" alt="Demo"></a>
  <img src="https://img.shields.io/badge/python-3.10%E2%80%933.12-64584c?style=flat-square" alt="Python 3.10 to 3.12">
  <a href="https://discord.gg/N4YnrjjcW7"><img src="https://img.shields.io/badge/Discord-join-17120d?style=flat-square" alt="Discord"></a>
</p>

<p align="center"><b>繁體中文</b> · <a href="README.en.md">English</a></p>

<p align="center">
  <a href="https://tts.openformosa.com/">線上試用</a> · <a href="https://huggingface.co/spaces/voidful/BlueMagpie-TTS-v2-Demo">HF 試用頁</a> · <a href="https://huggingface.co/OpenFormosa/BlueMagpie-TTS-v2">模型</a> · <a href="docs/">文件</a> · <a href="https://openformosa.com/community/">社群</a>
</p>

## 為什麼做這個

有些語音合成系統說中文時，用的不是台灣常見的讀音。例如「垃圾」，台灣常見的唸法是 ㄌㄜˋ ㄙㄜˋ，有些系統只會唸 ㄌㄚ ㄐㄧ。台語更難，現成系統大多不會說。

BlueMagpie-TTS V2 把讀音與口音交給文字端決定，聲學模型只負責音色。所以換了聲音，讀音不會跟著跑。時長模型先排好時間表，再一次生成整段，所以長度、停頓、重音都是推論時的輸入。

台灣藍鵲是台灣的代表動物，叫聲宏亮。我們希望它說的是台灣的話。

## 快速開始

### 在本機使用容器（Docker、Podman 或 OrbStack）

容器內已備妥 Python 3.12 與推論套件，不必在主機上建立 Python 環境。先啟動容器引擎，再從儲存庫根目錄依你的環境選一行執行：

| 容器引擎 | 指令 |
| --- | --- |
| Docker | `ctr() { docker "$@"; }` |
| Podman | `ctr() { podman "$@"; }` |
| OrbStack（macOS） | `ctr() { docker --context orbstack "$@"; }` |

依照 [容器指南](docs/container.md#prepare-the-model-files) 下載權重，或把既有的 `BlueMagpie-TTS-v2/` 與 `barbet-1b-structured-sft/` 放到下方的 `$DATA_DIR/assets/`。接著建置映像並離線合成（若已按指南建置，可略過建置指令）：

```sh
ctr build -t bluemagpie-tts-v2:local .
DATA_DIR="${BLUEMAGPIE_DATA_DIR:-$HOME/.local/share/openformosa/bluemagpie-tts-v2}"
mkdir -p "$DATA_DIR/out"
ctr run --rm --network none \
  -v "$DATA_DIR/assets:/assets:ro" -v "$DATA_DIR/out:/out" \
  bluemagpie-tts-v2:local '出門的時候記得順便把垃圾拿去丟。' -o /out/hello.wav
```

音檔會寫到主機的 `$DATA_DIR/out/hello.wav`。在 macOS 上使用 Podman 時，須先啟動 Podman machine；詳細設定見 [容器指南](docs/container.md)。

### 原生 Python 環境

1. 建立 Python 環境並安裝套件。到 [模型頁](https://huggingface.co/OpenFormosa/BlueMagpie-TTS-v2) 申請下載（自動核准）後，登入 Hugging Face：

   ```bash
   git clone https://github.com/OpenFormosa/BlueMagpie-TTS-v2 && cd BlueMagpie-TTS-v2
   python3 -m venv .venv && source .venv/bin/activate
   pip install -r requirements.txt
   hf auth login
   ```

2. 下載權重並合成第一句：

   ```bash
   python scripts/download_assets.py
   python scripts/synth.py "出門的時候記得順便把垃圾拿去丟。" -o hello.wav --device cpu
   ```

3. 打開 `hello.wav`，會聽到「垃圾」唸成 ㄌㄜˋ ㄙㄜˋ。

## 安裝

| 項目 | 需求 |
| --- | --- |
| Python | 3.10 到 3.12 |
| 作業系統 | Linux（已測試）；macOS 要先用 conda 安裝 pynini |
| 硬體 | CPU 即可；有 NVIDIA GPU 會更快（約需 6 GB 顯示記憶體） |
| 硬碟 | 約 5 GB（權重 2.6 GB、Barbet 文字編碼器 2.3 GB），另加 Python 環境 |

文字前端（斷詞與讀音）和主程式在同一個 Python 環境裡執行。它用的是內附的 Montreal Forced Aligner 精簡版（`renderer-v5/mfa_lite/`），所以推論不需要 conda。只有微調時的強制對齊需要完整的 MFA 環境（`environment-frontend.yml`），見 [微調教學](docs/tutorials/05-finetune.md)。完整步驟見 [安裝教學](docs/tutorials/01-install.md)。

## 使用範例

### 台灣華語、英語與中英夾雜

句子裡的英文詞照英文唸，數字依前後文決定唸法。

```python
import sys; sys.path.insert(0, "renderer-v5")
from engine import Engine
eng = Engine(device="cpu")

y, info = eng.synth("這個 model 的 learning rate 要調小一點，不然 loss 會爆掉。")
y, info = eng.synth("臺北 101 一共有 101 層樓。")
```

### 台語

句子開頭加 `[台語]`。國語句子裡也可以用 Tâi-lô 指定一個台語詞。

```python
y, info = eng.synth("[台語]阮阿母逐日去菜市仔買雞肉。")
y, info = eng.synth("這家店的滷肉飯真的[好食]{台:hó-tsia̍h}，下次再來。")
```

在聲音描述寫明地區腔調，例如「臺北腔」「用宜蘭口音」，就會用那個地方的讀音：

```python
y, info = eng.synth("[台語]阮阿母逐日去菜市仔買雞肉。", description="臺北腔，語氣溫和")
```

讀音取自教育部《臺灣台語常用詞辭典》的「語音差異」表（10 個地點，約 400 字），其他字套用偏泉、偏漳兩條通則。只換讀音，語調仍由模型決定。模型不一定每次都照唸，這一版也還沒量過腔調。可用的地名與限制見 [台語說明](docs/taiwanese.md#accent-by-place-地區腔調)。

### 精確控制讀音、時長、停頓、重音

方括號框住一段文字，大括號寫它的屬性。

```python
y, info = eng.synth("他[還]{hai2}沒[還]{huan2}錢。")
y, info = eng.synth("我想一想，{1.0s}好吧，[就這樣決定了]{2.5s}。")
y, info = eng.synth("我沒有說他偷了我的[錢]{重}。")
```

### 選擇聲音

用一句話描述聲音，或讓模型合成一個新的聲音。複製真人聲音必須取得本人明確授權，見 [聲音教學](docs/tutorials/04-voices.md)。

```python
y, info = eng.synth("歡迎收聽今天的節目。", description="音高偏高、咬字清楚、播報式語調")
y, info = eng.synth("大家好。", no_reference="prior", seed=3)
```

## 效果

所有數字都是自動評分，沒有人耳聽測。測試句都沒有參與訓練。

| 項目 | 條件 | 結果 |
| --- | --- | ---: |
| 台灣華語字錯誤率 ↓ | 自編 300 句；用語音辨識轉回文字後比對 | **1.1%** |
| 中英夾雜錯誤率 ↓ | 自編 100 句，中文算字、英文算詞；英文詞正確率 89.6% | **2.6%** |
| 調整語速後的字錯誤率 ↓ | 同 300 句，`rate=0.75`／`rate=1.6`；實際約 0.76 倍／1.5 倍速 | **1.1%／1.6%** |
| 數字唸法正確率 ↑ | 16,363 個數字；只用規則為 88.8% | **97.1%** |
| 聲音相似度 ↑ | 50 位說話人各一段 3 到 6 秒的參考錄音；CAM++ 聲紋餘弦相似度 | **0.61** |
| 指定長度誤差 ↓ | 時間表以 10 毫秒為一格 | **0 毫秒** |

**2026-12-24 更新：** 權重換新，引擎也會自動找出音高突然跳掉的地方（聽起來像破音），只重新合成那一小段。自動音質評分 UTMOS（1 到 5 分）國語從 3.43 升到 3.69，中英夾雜從 3.34 升到 3.74。12/24 以前下載的人，請重新下載 Hugging Face 上的 `renderer.safetensors`，並更新這份程式。完整比較見 [eval/README.md](eval/README.md)。

**2026-12-25 更新：** 只改程式，不用重新下載權重。改了兩件事。第一是聲調。以前前端有時會給字標上臺灣沒有的聲調，例如把「會」標成三聲。現在字只標臺灣有的聲調，「一」「不」和三聲連讀也照實際的變調來標。這些字聽起來是正確聲調的比例，從 49% 升到 69%（程式判斷，判斷本身約 82% 準）。語音整體長了約 3%。第二是破音。檢查音高的方法更細，英文每分鐘的音高突跳從 2.4 次降到 1.7 次，和真人錄音相同。上表除了數字和長度，都用新的程式重新量過。

**怎麼讀這些數字：** 每 100 個華語字，辨識器聽錯約 1 個。這個數字也包含辨識器自己的錯。調快語速時錯誤會稍微變多，請先試聽。聲音相似度是機器判斷，不代表人耳覺得一樣像。評分用的 CAM++ 和模型複製聲音時用的是同一個，所以分數可能偏高。台語這一版沒有自動分數，原因見 [台語說明](docs/taiwanese.md)。

**速度：**

| 硬體 | 短句（約 3 秒語音） | 長段（約 27 秒語音） |
| --- | ---: | ---: |
| 一張 NVIDIA GPU | 2.5 秒 | 3.0 秒 |
| CPU，12 執行緒 | 8.5 秒 | 24.7 秒 |

短句的固定開銷來自預設的「自我定錨」：第一段會先唸一次，用來定下音色。重複使用同一個聲音時，傳入 `voice=` 就能省掉這一步。載入引擎另需 10 秒到 1 分鐘。這張表是加入破音修補之前量的，修補平均多花約六成時間，少數難修的句子會到三、四倍；`Engine(pitch_retries=0)` 可以關掉。

測試句與評分方法放在 [eval/](eval/)。訓練資料不公開。

## 文件

- [安裝](docs/tutorials/01-install.md) · [容器指南（Docker、Podman、OrbStack）](docs/container.md)
- [第一句話](docs/tutorials/02-first-sentence.md)
- [精確控制](docs/tutorials/03-control.md)
- [聲音與授權](docs/tutorials/04-voices.md)
- [微調](docs/tutorials/05-finetune.md)
- [標記一覽](docs/markup.md)、[推論參數](docs/inference.md)、[台語](docs/taiwanese.md)、[縮小版](docs/small.md)
- [使用報告](docs/USAGE_REPORT.md)：給一般讀者

## 限制

- 輸出帶有浮水印。需要確認一段音檔是否由藍鵲合成，請把音檔寄到 hello@openformosa.com。浮水印可能因後續處理而失效；「相符」不能證明來源，驗不出來也不代表是真人錄音。請仍然標示「AI 合成語音」。
- 沒有人耳聽測，所有數字都是自動評分。
- 只輸出 16 kHz，適合說話，不適合音樂製作。
- 台語這一版沒有自動分數，只用語音辨識確認過範例句的意思。長句的韻律較平，陌生聲音說台語時錯誤較多。
- 國語文字轉成台語需要另外架改寫服務，沒有時只會逐詞照唸。
- 地區腔調只換讀音。辭典 10 個地點以外的地名，是我們對應到最近的地點。這一版沒有量過模型照唸的比例。
- 只合成你自己或已取得本人明確授權的聲音，見 [可接受使用政策](https://openformosa.com/acceptable-use/)。

## 參與貢獻

OpenFormosa 是社群專案，每個人都可以是貢獻者。

- 討論與提問：[Discord](https://discord.gg/N4YnrjjcW7) 或 [社群頁](https://openformosa.com/community/)
- 回報問題或提議功能：[Issues](../../issues)
- 送出修改：請先讀 [CONTRIBUTING.md](CONTRIBUTING.md)
- 一般聯絡：<hello@openformosa.com>
- 安全問題：<security@openformosa.com>（請不要公開發 issue）
- 行為準則：[CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md)，回報請寄 <conduct@openformosa.com>

## 授權

本 repository 的程式碼與文件以 [Apache License 2.0](LICENSE) 釋出，© 2026 OpenFormosa contributors。

模型權重同樣以 Apache License 2.0 釋出。

CAM++ 聲紋模型、浮水印元件、CMU Pronouncing Dictionary、Montreal Forced Aligner 的國語辭典與程式碼，以及教育部《臺灣台語常用詞辭典》的開放資料原檔（CC BY-ND 3.0 TW），不在此授權範圍內，依其原始條款使用，見 [NOTICE.md](NOTICE.md)。

## 致謝

致謝請見 [OpenFormosa 官網致謝區](https://openformosa.com/community/#thanks)。

## 引用

```bibtex
@misc{openformosabluemagpiev22026,
  title  = {BlueMagpie-TTS V2: Controllable Text-to-Speech for Taiwan Mandarin and Taigi},
  author = {{OpenFormosa contributors}},
  year   = {2026},
  url    = {https://github.com/OpenFormosa/BlueMagpie-TTS-v2}
}
```
