---
title: BlueMagpie-TTS V2
emoji: 🐦
colorFrom: blue
colorTo: red
sdk: gradio
sdk_version: 6.34.0
python_version: 3.12.12
app_file: app.py
pinned: true
license: apache-2.0
short_description: 臺灣口音的語音合成，可以複製聲音、說臺語
models:
  - OpenFormosa/BlueMagpie-TTS-v2
startup_duration_timeout: 1h
---

# BlueMagpie-TTS V2 試用頁（Hugging Face Space）

輸入文字，聽它用臺灣的口音唸出來。說臺灣國語、中英夾雜，也說臺語；可以複製聲音、用文字描述聲音，讀音、停頓、長度和重音都能直接寫在文字裡。

這裡和 https://tts.openformosa.com/ 用同一個網頁、同一套功能與限制。程式在 [OpenFormosa/BlueMagpie-TTS-v2](https://github.com/OpenFormosa/BlueMagpie-TTS-v2/tree/main/deploy/space)。

- **複製聲音之前，請先取得聲音本人的明確同意。** 請不要用來冒充別人，分享時請標示「AI 合成語音」。見[可接受使用政策](https://openformosa.com/acceptable-use/)。
- **隱私：** 文字、錄音和合成的聲音只用在那一次合成，這個程式不會把它們存成檔案。
- **額度：** GPU 由 Hugging Face ZeroGPU 提供，每個人每天有免費額度。沒有登入時一天只能試幾次，登入帳號會多一些。
- **聯絡：** hello@openformosa.com

## 維護

```bash
bash deploy/space/build.sh /tmp/space                                        # 從目前的 commit 組出 Space 的內容
hf upload <帳號>/<Space 名稱> /tmp/space . --repo-type space --delete '*'     # 上傳
TTS_FAKE=1 python deploy/space/app.py                                        # 不用權重，在自己的電腦試網頁（要先有 gradio-client.js）
```

權重要同意表單才能下載，所以不放在 Space 裡。把模型 repo 掛成唯讀資料夾 `/weights` 就好，不需要 token。執行的帳號要已經同意模型表單：

```python
from huggingface_hub import HfApi, Volume
HfApi().set_space_volumes('<帳號>/<Space 名稱>', [Volume(type='model', source='OpenFormosa/BlueMagpie-TTS-v2', mount_path='/weights', revision='v2.1')])
```

不能掛載時，改用名為 `HF_TOKEN` 的 secret：建立只能讀取 `OpenFormosa/BlueMagpie-TTS-v2` 的 fine-grained token。程式下載完權重就把它從環境變數移除。
