# Markup

Inline markup controls timing, emphasis and pronunciation. Brackets mark a span, braces give its attributes; attributes
can be combined (`[行]{hang2 重}`) and spans can be nested.

| Markup | Meaning |
|---|---|
| `[文字]{1.5s}` | the span takes exactly 1.5 s |
| `[文字]{x1.3}` | the span is 1.3 × as long as it would be (`x0.8` = faster) |
| `[字]{重}`, `[字]{重重}` | emphasis, two strengths (also `!` and `!!`): longer and marked as prominent |
| `{0.5s}` | a pause of exactly 0.5 s |
| `{@3.2s}` | the speech that follows starts 3.2 s after the beginning (dubbing cue) |
| `{@3.2-5.0s}` | … and must be finished by 5.0 s (subtitle cue); see `fit` in [inference.md](inference.md) |
| `[行]{hang2}`, `[銀行]{yin2 hang2}` | Mandarin reading in pinyin with tone digit (5 or 0 = neutral), one syllable per character |
| `[行]{ㄏㄤˊ}` | the same in zhuyin |
| `[多謝]{台:to-siā}` | the span is said in Taiwanese with this Tâi-lô reading (tone marks or digits: `to1-sia7`; also `{tl:...}`) |
| `[台語]…` | Taiwanese speech ([taiwanese.md](taiwanese.md)) |

Durations are planned in 10 ms steps and rendered in 20 ms frames: cue starts are exact, span lengths exact to 10 ms,
and `duration=` makes the whole output exactly that long.

Two timed spans that touch in the text (`[看]{0.38s}[到]{0.24s}`, nothing between them, not even punctuation) get no
pause between them, so together they take exactly the sum of their durations; write a pause between them (`{0.1s}`) to
have one. This makes a character-by-character timing copied from a recording come out as written. Between spans that do
not touch, or after punctuation, the timing model still plans its own pause unless the markup sets it.

A chunk ends with at least 0.3 s of silence, so that its last syllable can fade out; the last 0.1 s of it fades to zero
(`end_pause` in [inference.md](inference.md)). A pause written at the very end (`…。{0.5s}`) sets that silence instead,
as written.

The Mandarin front end reads 唸 as 念 (niàn, the Taiwan reading; its dictionary only has diàn). A reading in the markup
still wins: `[唸]{dian4}`. `Engine(read_as={})` turns this off.

The Mandarin front end reads with the tones of Taiwan:

- About 2,700 words have their own line in `renderer-v5/word_tones.tsv`, for example 雖然 (suī rán), 危險 (wéi xiǎn) and
  企業 (qì yè).
- Everywhere else, a character never gets a tone that it does not have in Taiwan (`renderer-v5/char_tones.tsv`). The aligner that
  gave the front end its readings sometimes chose such tones, for example 會 and 要 with a third tone.
- Tones that change in connected speech are written as they are spoken: 不 before a fourth tone (不會, bú huì), 一 before a fourth
  tone (一定, yí dìng) and before the others (一起, yì qǐ), and a third tone before another one (可以, ké yǐ). 一 keeps its first
  tone where it counts or orders: 第一, 十一, 一月, 一樓. Punctuation between two words blocks the change.

A reading in the markup wins over all of this: `[一]{yi1}起`.

## Examples

```python
eng.synth('這件事[非常]{重}重要，{0.5s}請把[銀行]{yin2 hang2}的資料[再確認一次]{1.5s}。')
eng.synth('{@0.0-2.0s}第一句字幕。{@2.5-4.0s}第二句字幕。')        # subtitle cues
eng.synth('這家店的滷肉飯真的[好食]{台:hó-tsia̍h}，下次再來。')     # one Taiwanese word in a Mandarin sentence
eng.synth('他[還]{hai2}沒[還]{huan2}錢。')                          # polyphones
```

## Numbers

Digits are read by a small head on the LM states that decides between place-value reading (一千兩百八十) and digit by
digit (一二八零) from context; decimals and percentages are spelled by rule. In Taiwanese, numbers are read as
numerals in Taiwanese.
