# 05 微調：用自己的資料訓練

**這一步的目標：** 用你自己的錄音，讓模型更適合某個領域、某種說話風格，或更多臺語說話人。

> **現況要先說清楚。** 訓練程式就是訓練這一版的程式，改成從釋出的權重出發、只用你的資料。
> 資料準備流程（建表、強制對齊、讀取訓練批次）已在 CPU 上從頭到尾跑過；**訓練本身還沒有從公開程式碼重跑過**。
> 下面的超參數是釋出版本訓練時的設定或起點，不是調好的配方。訓練需要 CUDA GPU。

> 用來微調的錄音，請確認你有權使用，並取得說話者的同意。

## 能做什麼

| 目標 | 需要 | 步驟 |
|---|---|---|
| 某個領域或風格（國語、英語、中英夾雜） | 16 kHz 錄音＋逐字稿 | A：建表 → 對齊 → 建索引 → 訓練聲學模型 |
| 更多臺語（說話人、風格） | 錄音＋臺語漢字＋臺羅 | B：對齊 → 建表 → 訓練聲學模型 |
| 讓時長符合你的資料 | A 或 B 的表 | C：訓練時長模型 |

**為什麼需要強制對齊？** 聲學模型學的是「這個音素在這段時間該是什麼聲音」，所以每個音素的起訖時間要先算出來。
對齊要在微調環境（`environment-frontend.yml`，完整的 MFA）裡用 CPU 跑，不需要 GPU。推論用不到這個環境。

## A. 國語、英語、中英夾雜

`rows.jsonl` 一行一筆錄音（16 kHz 單聲道 16-bit PCM wav，每段 3 到 20 秒）：

```json
{"id": "a001", "audio": "/data/me/a001.wav", "text": "今天我們來聊聊 machine learning。", "desc": null, "speaker": "me"}
```

```bash
python scripts/make_table.py prepare rows.jsonl my_voice
renderer-v6/mfa_py.sh align_cs3.py 0 100000000 my_voice --table data/my_voice_src --out aligned --jobs 8
python scripts/make_table.py build my_voice
cd renderer-v6
NPROC=8 bash launch.sh train_v6.py --outdir runs/my-voice --init-v4 ../assets/BlueMagpie-TTS-v2/renderer.safetensors \
    --en-stress --rec --nan-units 200 \
    --n-cs 0 --cs2-name my_voice --n-cs2 16 --batch 16 \
    --lr 2e-5 --lr-new 1e-4 --warmup 200 --schedule const --steps 3000 --save-every 500
```

- `--en-stress --rec --nan-units 200` 是為了重建釋出網路的音素表與輸入，**一定要給**。
  權重檔原有的 420 列音素會全部保留，不必另外設定。
- 這裡沒有內建語料：`--batch` 要等於每張 GPU 從你的表取的筆數。`--n-cs 0` 關掉內建的夾雜表。
- 想減少「忘記原本會的東西」，可以用 `--more 其他表:8` 混入其他同格式的語音。
- 對齊時，前端讀不懂或對不齊的句子會被丟掉，並印出數量（我們的測試是 24 句丟 3 句）。

使用：

```python
eng = Engine(renderer="renderer-v6/runs/my-voice/step-003000.pt")
y, _ = eng.synth("測試一下。", reference="/data/me/a001.wav")
```

每一筆訓練資料都帶著自己錄音的聲紋，所以模型學到的是「給這個聲紋時的聲音」。推論時請給 `reference=` 或存下來的 `voice=`。

## B. 臺語

```json
{"id": "t001", "audio": "/data/tw/t001.wav", "samples": 32032, "han": "一蕊花", "syl": ["tsit8", "lui2", "hue1"]}
```

`syl` 是帶聲調數字的臺羅音節，盡量一個漢字對一個音節。

```bash
renderer-v6/mfa_py.sh ../nan/mfa_nan.py align $PWD/rows.jsonl 0 100000000 $PWD/aligned_tw.jsonl --jobs 8 --name nan-a
python nan/phone_table.py my_tw --rows rows.jsonl --aligned aligned_tw.jsonl --jobs 8
cd renderer-v6
NPROC=8 bash launch.sh train_v6.py --outdir runs/my-tw --init-v4 ../assets/BlueMagpie-TTS-v2/renderer.safetensors \
    --en-stress --rec --nan-units 200 \
    --n-cs 0 --cs2-name my_tw --n-cs2 16 --batch 16 \
    --lr 5e-5 --lr-new 1e-4 --warmup 500 --schedule const --steps 20000 --save-every 2500
```
`--name nan-a` 用的是權重包裡的臺語對齊器。想用自己的對齊器，先跑 `nan/mfa_nan.py train $PWD/rows.jsonl --name my-aligner`，再把 `--name` 換掉；從零訓練對齊器需要幾個小時的錄音，不是幾分鐘。

批次裡沒有國語資料時，請用 `release/smoke.py` 檢查國語有沒有變差。

## C. 時長模型

```bash
cd renderer-v6
NPROC=8 bash launch.sh train_timing_v7.py --outdir runs/timing-my --init ../assets/BlueMagpie-TTS-v2/timing_speech.pt --tl \
    --n-cs 0 --cs2-name my_voice --n-cs2 64 --batch 64 --lr 1e-4 --warmup 100 --steps 2000
```

使用：`Engine(timing="renderer-v6/runs/timing-my/step-002000.pt")`。

## 評估

先跑 `release/smoke.py` 確認所有功能還能用，再用你自己的測試句比較微調前後。
**一定要包含沒有參與訓練的句子。** 只聽訓練過的句子，會高估效果。

## 分享

微調後的權重沿用 Apache 2.0。如果你要公開分享，請：
- 寫清楚是否取得說話者同意；
- 標示這是 BlueMagpie-TTS V2 的衍生模型；
- 不要內附任何未經授權的真人聲紋。

更多細節（新增一種語言的做法、訓練表的每個欄位）見 `docs/finetune.md`。
