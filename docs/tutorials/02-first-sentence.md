# 02 第一句話：國語、英語、中英夾雜、臺語

**這一步的目標：** 用同一個模型說四種句子，並知道模型實際唸了什麼。

```python
import sys; sys.path.insert(0, "renderer-v5")
import soundfile as sf
from engine import Engine

eng = Engine(device="cpu")          # 有 GPU：device="cuda:0"

def say(text, name, **kw):
    y, info = eng.synth(text, seed=0, **kw)
    sf.write(f"{name}.wav", y, 16000)
    return info
```

## 國語

```python
say("出門的時候記得順便把垃圾拿去丟。", "zh")
```

「垃圾」會唸臺灣讀音 ㄌㄜˋ ㄙㄜˋ。**為什麼？** 讀音由文字前端決定，前端用的是臺灣國語的辭典與讀音規則。

## 英語與中英夾雜

```python
say("Speech synthesis turns text into speech.", "en")
say("這個 model 的 learning rate 要調小一點，不然 loss 會爆掉。", "cs")
```

句子裡的英文詞照英文唸，不用另外標記。英文詞的讀音由一個小的英文 G2P 模型決定，常見詞先查 CMU 辭典。

## 數字

```python
say("臺北 101 一共有 101 層樓。", "num")
```

第一個唸「一零一」，第二個唸「一百零一」。**為什麼不用規則？** 同一串數字要看前後文才知道怎麼唸。
V2 在語言模型的隱狀態上接一個小模型來判斷：16,363 個數字裡唸對 97.1 %，只用規則是 88.8 %。

## 臺語

句子開頭加 `[台語]`：

```python
info = say("[台語]阮阿母逐日去菜市仔買雞肉。", "nan")
print(info["tw_text"])               # 模型實際讀的臺語文字
```

也可以在國語句子裡夾一個臺語詞，用臺羅指定讀音，不用加 `[台語]`：

```python
say("這家店的滷肉飯真的[好食]{台:hó-tsia̍h}，下次再來。", "mix")
```

**指定地區腔調**：在聲音描述寫明腔調，例如「臺北腔」「用宜蘭口音」：

```python
info = say("[台語]阮阿母逐日去菜市仔買雞肉。", "nan-taipei", description="臺北腔")
print(info["place"], info["description"])   # 臺北 腔調：偏泉、日字讀l
```

讀音取自教育部《臺灣台語常用詞辭典》的「語音差異」表。只換讀音，模型不一定每次都照唸。可用的地名與限制見 `docs/taiwanese.md`。

**國語文字直接說成臺語**（例如 `[台語]下雨了，出門要記得帶雨傘。`）需要另外架一個改寫服務，把國語改寫成臺語漢字。
沒有架的話，模型會一個詞一個詞照著唸，聽得懂但不自然。做法見 `docs/taiwanese.md`。

## 同樣的輸入，同樣的輸出

`seed` 相同，結果就相同。想聽不同的版本，換一個 `seed`。

下一篇：[03 精確控制](03-control.md)
