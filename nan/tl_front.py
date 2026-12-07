#!/usr/bin/env python3
"""Text -> Tâi-lô syllables for the Taiwanese PHONE path.  Three sources, the longest stretch wins at every position (ties: in this order):
  1. the caller's markup          [漢字]{台:Tâi-lô}  (control.py: spans with 'tl') — exact
  2. ZH                           Mandarin words that Taiwanese says with another word (什麼 -> siánn-mih, 我們 -> guán, 不 -> m̄ ...): a
                                  hand-written list of the commonest ones, so that Mandarin text is not read character by character
  3. the reading table            nan/models/han2tl.json (bundle: tables/han2tl.json): stretches of 1-4 characters with their most frequent
                                  reading in hand-transcribed Han / Tâi-lô text
  TLFront()(text, spans=[(a, b, 'tâi-lô'), ...]) -> ([(a, b, [syllables with tone digits])] in text order, [characters without a reading])
A character without a reading is left out (and reported)."""
import json, re, sys
from collections import Counter, defaultdict
from pathlib import Path
HERE = Path(__file__).resolve().parent; G = HERE.parent; sys.path.insert(0, str(HERE))
from tailo_text import parse  # noqa: E402
from tl_phones import symbols_of  # noqa: E402
HAN = re.compile(r'[㐀-鿿\U00020000-\U0003ffff]'); TABLE = HERE / 'models/han2tl.json'
ZH = {'不': 'm7', '不是': 'm7 si7', '沒有': 'bo5', '沒': 'bo5', '在': 'ti7', '很': 'tsin1', '非常': 'tsiok4', '也': 'ma7', '和': 'kap4', '跟': 'kap4', '與': 'kap4', '這': 'tse1', '那': 'he1', '這個': 'tsit4 e5', '那個': 'hit4 e5',
      '這些': 'tsia1 e5', '那些': 'hia1 e5', '這裡': 'tsia1', '那裡': 'hia1', '這樣': 'an2 ne1', '那樣': 'an2 ne1', '他': 'i1', '她': 'i1', '它': 'i1', '妳': 'li2', '您': 'li2', '我們': 'guan2', '你們': 'lin2', '他們': 'in1', '她們': 'in1',
      '咱們': 'lan2', '自己': 'ka1 ki7', '什麼': 'siann2 mih4', '甚麼': 'siann2 mih4', '怎麼': 'an2 tsuann2', '怎樣': 'an2 tsuann2', '怎麼樣': 'an2 tsuann2', '為什麼': 'ui7 siann2 mih4', '誰': 'siang2', '哪裡': 'to2 ui7', '哪': 'to2',
      '多少': 'gua7 tse7', '現在': 'tsit4 ma2', '今天': 'kin1 a2 jit8', '明天': 'bin5 a2 tsai3', '昨天': 'tsa1 hng1', '後天': 'au7 jit8', '早上': 'tsa2 khi2', '中午': 'tiong1 tau3', '下午': 'e7 poo1', '晚上': 'am3 si5',
      '小孩': 'gin2 a2', '孩子': 'gin2 a2', '東西': 'mih8 kiann7', '喜歡': 'kah4 i3', '知道': 'tsai1 iann2', '不知道': 'm7 tsai1', '漂亮': 'sui2', '吃': 'tsiah8', '喝': 'lim1', '說': 'kong2', '給': 'hoo7', '要': 'beh4', '不要': 'mai3',
      '想': 'siunn7', '會': 'e7', '不會': 'be7', '可以': 'e7 sai2', '不可以': 'be7 sai2', '能': 'e7 tang3', '不能': 'be7 tang3', '謝謝': 'to1 sia7', '對不起': 'phainn2 se3', '沒關係': 'bo5 iau3 kin2', '一起': 'tso3 hue2',
      '還': 'iau2', '都': 'long2', '就': 'to7', '才': 'tsiah4', '再': 'koh4', '又': 'koh4', '被': 'hoo7', '把': 'ka7', '嗎': 'bo5', '呢': 'ne1', '吧': 'lah4', '了': 'ah4', '回家': 'tng2 khi3 tshu3', '高興': 'huann1 hi2',
      '時候': 'si5 tsun7', '事情': 'tai7 tsi3', '工作': 'khang1 khue3', '睡覺': 'khun3', '下雨': 'loh8 hoo7', '太陽': 'jit8 thau5', '月亮': 'gueh8 niu5', '大家': 'tak8 ke1', '今年': 'kin1 ni5', '明年': 'me5 ni5', '去年': 'ku7 ni5',
      '一個': 'tsit8 e5', '兩個': 'nng7 e5', '一下': 'tsit8 e7', '起來': 'khi2 lai5', '回來': 'tng2 lai5', '出去': 'tshut4 khi3', '進來': 'jip8 lai5', '裡面': 'lai7 te2', '外面': 'gua7 khau2', '前面': 'thau5 tsing5', '後面': 'au7 piah4',
      '每天': 'tak8 kang1', '已經': 'i2 king1', '因為': 'in1 ui7', '所以': 'soo2 i2', '但是': 'tan7 si7', '可是': 'm7 koh4', '如果': 'na7 si7', '還是': 'iah8 si7', '或是': 'iah8 si7', '一定': 'it4 ting7', '真的': 'tsin1 e5',
      '房子': 'tshu3', '車子': 'tshia1', '衣服': 'sann1', '鞋子': 'e5', '眼睛': 'bak8 tsiu1', '頭髮': 'thau5 mng5', '肚子': 'pak4 too2', '太太': 'thai3 thai3', '先生': 'sian1 sinn1', '醫生': 'i1 sing1', '便宜': 'siok8', '貴': 'kui3',
      '地方': 'soo2 tsai7', '一樣': 'kang5 khuan2', '聊天': 'khai1 kang2', '玩': 'tshit4 tho5', '走': 'kiann5', '找': 'tshue7', '拿': 'theh8', '站': 'khia7', '哭': 'khau3', '笑': 'tshio3', '怕': 'kiann1', '累': 'thiam2', '熱': 'juah8', '冷': 'kuann5'}


TWFIX = {'大家': 'tai7 ke1'}      # written Taiwanese: words whose most frequent reading in the sheets is another word (大家 ta-ke = mother-in-law)
TW = set('毋袂佇咧矣仔閣攏啥遮遐佮欲予阮咱恁逐蹛遮爾按呢彼个濟媠囡喙跤暗暝啉呷睏徛倒踅𪜶𣍐𬦰敢著才會曉煞竟傷誠足閣較上蓋')      # characters of written Taiwanese


class TLFront:
    def __init__(self, path=TABLE):
        wl = HERE / 'models/tl_words.json'; self.words = set(json.loads(wl.read_text())) if wl.exists() else set(); self.guard = True      # nan/tl_words.py: the words of the dictionary and the sheets
        self.hits = []; self.zh_spans = set(); self.t = json.loads(Path(path).read_text()); self.zh = {k: v for k, v in ZH.items() if all(symbols_of(s) for s in v.split())}; assert len(self.zh) == len(ZH), set(ZH) - set(self.zh)

    def read(self, chars):
        """a run of Han characters -> [(first index, end index, [syllables] | None)]"""
        out = []; i = 0; n = len(chars)
        while i < n:
            for m in (4, 3, 2, 1):
                key = ''.join(chars[i:i + m]) if i + m <= n else None; r = key and (self.zh.get(key) or self.t.get(key))
                if r and m > 1 and self.guard and key not in self.words and key not in self.zh and any(''.join(chars[j:j + L]) in self.words for j in range(i + 1, i + m) for L in range(i + m - j + 1, 5) if j + L <= n):
                    continue                                   # a dictionary word starts inside this stretch and runs past its end (你共阮鬥 + 相共 would cut 鬥相共): a shorter stretch
                if r:
                    if key in self.zh:
                        self.hits.append((i, i + m))           # a Mandarin word said with other Taiwanese words: one word of its own (the engine's tl_links)
                    out.append((i, i + m, r.split())); i += m; break
            else:
                out.append((i, i + 1, None)); i += 1
        return out

    def __call__(self, text, spans=(), words=None):
        """words: [(a, b)] word boundaries of a segmenter (the engine's front end): a reading never crosses one ('說明天' is 說 + 明天)"""
        marked = sorted((a, b, parse(tl)) for a, b, tl in spans); out = []; unknown = []; pos = 0; self.zh_spans = set()
        han = len(set(text) & TW) >= 1 and any(c in text for c in '毋袂佇咧矣仔閣攏啥遮遐佮欲予阮恁逐蹛个濟媠')      # written Taiwanese: the Mandarin segmenter's boundaries and the Mandarin word list do not apply ('毋通過喙' is not 毋 + 通過)
        cut = set() if han else {a for a, _ in words or ()} | {b for _, b in words or ()}; zh0 = self.zh
        if han:
            self.zh = dict(TWFIX)

        def plain(a, b):
            run = []                                             # maximal runs of Han characters inside text[a:b]
            for i in range(a, b + 1):
                if i < b and HAN.match(text[i]) and not (run and i in cut):
                    run.append(i); continue
                if run:
                    self.hits = []; got = self.read([text[j] for j in run]); self.zh_spans |= {(run[x], run[y - 1] + 1) for x, y in self.hits}
                    for x, y, syl in got:
                        if syl is None:
                            unknown.append(text[run[x]])
                        else:
                            out.append((run[x], run[y - 1] + 1, syl))
                    run = [i] if i < b and HAN.match(text[i]) else []
        for a, b, syl in marked:
            plain(pos, a)
            ch = [i for i in range(a, b) if HAN.match(text[i])]
            if syl and len(ch) == len(syl):                      # one syllable per character: each on its own character (punctuation inside the stretch keeps its pause)
                out += [(i, i + 1, [x]) for i, x in zip(ch, syl)]
            elif syl:
                out.append((a, b, syl))
            pos = b
        plain(pos, len(text)); self.zh = zh0; return out, unknown
