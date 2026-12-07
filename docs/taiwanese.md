# Taiwanese Hokkien (臺語)

Start the text with `[台語]`. Three kinds of input are accepted, and they can be mixed:

| Input | Example | What happens |
|---|---|---|
| Written Taiwanese (Han characters) | `[台語]逐家好，今仔日欲來講機器學習。` | the front end chooses the Tâi-lô reading of every character |
| Tâi-lô for a span | `[台語][好食]{台:hó-tsia̍h}，[多謝]{台:to1-sia7}。` | exactly this reading (tone marks or tone digits) |
| Mandarin text | `[台語]下雨了，出門要記得帶雨傘。` | rewritten into written Taiwanese first (below), then read |

A Taiwanese span inside a Mandarin sentence needs no tag: `這家店的滷肉飯真的[好食]{台:hó-tsia̍h}。`

`info['tw_text']` returns the written Taiwanese that was actually read.

## How the text becomes phones

1. **Han → Tâi-lô.** A reading table of 124,641 entries (readings of 1–4 character stretches that differ from the
   character-by-character reading) is matched longest-first without cutting a known word. Held-out accuracy (syllables
   with tone): 97.6 % on read sentences. Text that contains characters only written Taiwanese uses
   (毋 袂 佇 咧 矣 閣 攏 啥 …) is never passed through the Mandarin word segmenter.
2. **Tâi-lô → phones.** Each syllable becomes an initial (17), a vowel that carries the tone (`a e i o u oo`, oral or nasal,
   tones 1 2 3 4 5 7 8; tone 6 → 2, 9 → 5), syllabic `m` / `ng`, and a coda (7) — 122 phone symbols that sit in the same
   phone table as the Mandarin and English phones. Citation tones are given; tone sandhi is left to the model, as Mandarin
   third-tone sandhi is.
3. **Durations** come from the same duration model as Mandarin and English; the renderer is the same network.

## Mandarin input and the rewriting server

Mandarin sentences after `[台語]` are first looked up in `tables/zh2tw.json` (a cache of rewrites). Without a server, a
sentence that is not in the table is said in Taiwanese word by word, with a hand-made list of about 150 Mandarin words that
Taiwanese says differently (什麼 → siánn-mih, 我們 → guán, 不 → m̄ …). This is understandable but not idiomatic.

For idiomatic Taiwanese, run an instruction-following LLM that can write Taiwanese Han characters behind an
OpenAI-compatible endpoint and point the engine at it:

```bash
bash nan/zh2tw_serve.sh <model path or id> 8765 0          # vLLM on GPU 0
export ZH2TW_URL=http://localhost:8765
```

The client (`nan/zh2tw.py`) sends a system prompt with spelling conventions and, if `AF_ZH2TW_EXAMPLES` points at a
JSON-lines file of `{"zh": Mandarin, "tw": written Taiwanese}` pairs, the 16 pairs that share the most character bigrams
with the sentence as in-context examples. With 16 such examples, on 102 held-out sentence pairs the rewrite raised the
character overlap with the reference Taiwanese from 0.425 to 0.706 and lowered the syllable mismatch of the resulting
reading from 0.712 to 0.419. Without examples expect less.

## Accent by place (地區腔調)

Name a place's accent in the voice description, and `[台語]` text is read the way that place says it:

```python
y, info = eng.synth("[台語]阮阿母逐日去菜市仔買雞肉。", description="臺北腔，語氣溫和")
info["place"]          # '臺北'
info["description"]    # '語氣溫和，腔調：偏泉、日字讀l', the description the model was given
```

**Places.** The ten places of the Ministry of Education's dictionary: 鹿港, 三峽, 臺北, 宜蘭, 臺南, 高雄, 金門, 馬公,
新竹, 臺中. Other names are mapped to a nearby listed place. This mapping is our approximation, not the dictionary's:

| You write | Read as |
|---|---|
| 台北, 北部, 基隆 | 臺北 |
| 新北 | 三峽 |
| 桃園, 花蓮 | 宜蘭 |
| 苗栗 | 新竹 |
| 台中, 中部, 雲林, 南投 | 臺中 |
| 彰化, 海口 | 鹿港 |
| 台南, 嘉義 | 臺南 |
| 南部, 屏東, 臺東, 台東, 通行腔, 優勢腔 | 高雄 |
| 澎湖 | 馬公 |

A place counts only when it names an accent: `臺北腔`, `用宜蘭口音`, `台南的口音`, `南部人`, or the place alone as a
clause (`宜蘭，語氣溫和`). `來自新竹的工程師` names no accent and is passed on unchanged.

**What changes.**

1. **Readings from the dictionary.** The 語音差異 sheet of the dictionary lists about 400 characters that are read
   differently at the ten places (八: pueh at 臺北, peh at 宜蘭). When the front end reads such a character with one of
   the sheet's readings, the place's reading replaces it.
2. **Two general rules** for everything else, by the accent type of the place. 偏泉 places (鹿港, 三峽, 臺北, 金門, 馬公,
   新竹) say -ue in 20 common e/ue characters (買 bué, 雞 kue, 鞋 uê …) and l- for initial j- (日 li̍t, 熱 lua̍h).
   偏漳 places (宜蘭, 臺中) say -e and keep j-. The dictionary calls the accents of 臺南 and 高雄 mixed; they follow the
   偏漳 rules.
3. **The description.** The place is replaced by the accent words the model was trained with: `腔調：偏泉、日字讀l` or
   `腔調：偏漳、日字讀j`.

`python nan/accent_region.py` prints the readings of two sentences at four places, for checking.

**Limits.**

- Only readings change. Intonation and tone sandhi come from the model. The model learned accent types (偏泉, 偏漳),
  not places, so two places of the same type differ only where their readings differ.
- The accent words are part of the description. Like any description, they can also change the voice and the
  speaking rate.
- Some sounds in the dictionary are not in the phone set. They are replaced by the nearest one: ir → u, er → e,
  ere → ue, ee → e, or → o, tone 6 → 7. For example, 豬 tir is said tu, so part of what makes an accent such as 鹿港
  distinct is lost.
- Only text that the front end reads itself changes. Readings given with `{台:...}` stay as written. Mandarin text
  after `[台語]` is first rewritten into written Taiwanese, then read with the place's readings.
- The model does not always say the reading it is given. During development it often said the common reading
  instead at 偏泉 places. This release has not been measured on accents, so listen before you rely on it.

**The data.** `tables/kautian.ods` in the weight bundle is the dictionary's official open-data file (edition of
2026-12-06), unchanged: 教育部《臺灣台語常用詞辭典》, CC BY-ND 3.0 TW, <https://sutian.moe.edu.tw>.
`scripts/install_assets.py` builds the lookup table `nan/models/accent_regions.json` from it on your machine. The
table is not distributed. Without the file, only the two general rules apply. To use a newer edition of the file:
`python nan/accent_region.py build path/to/kautian.ods`.

## Quality

This release has not been scored on Taiwanese yet, so we publish no Taiwanese number. The example sentences of the
release were checked for meaning with a speech recognizer; that check does not cover tones.

Known weaknesses: the most frequent letter error is the glottal-stop coda `-h`, and most tone errors are sandhi pairs
(1→7, 3→2, 4→8, 2→1). Long sentences sound less natural than Mandarin, and voices far from the training speakers are
clearly weaker. Give the Tâi-lô of names and rare words with `{台:...}`.
