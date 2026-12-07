"""Numerals of Taiwan Mandarin: cardinal(n) = the place-value reading of an integer (兩 before 百 / 千 / 萬 / 億), cn2int / digitwise = the reverse."""
import re

EXPR = re.compile(r'\d[\d,]*(?:[.:：/／\-~～]\d+)*(?:\s*[%％])?')
NUMERAL = '零〇一二三四五六七八九兩十百千萬億'
D = {c: i for i, c in enumerate('零一二三四五六七八九')}; D.update({'〇': 0, '兩': 2})
UNIT = {'十': 10, '百': 100, '千': 1000}
SEPS = ['百分之', '分之', '點', '比', '到', '至', '月', '年', '號', '日', '時', '分', '秒', '又', '槓', '杠', '的']
CARD = '零一二三四五六七八九'


def cn2int(s):
    """place-value reading of a numeral string, None if it is not one (兩百五 = 250, 十二 = 12, 一百零五 = 105)"""
    if not s or any(c not in NUMERAL for c in s):
        return None
    total = section = 0; num = None; last_unit = None
    for c in s:
        if c in D:
            if num is not None and D[c] != 0 and num != 0:
                return None                                  # two digits in a row: not a place-value reading
            num = D[c] if num in (None, 0) else num
        elif c in UNIT:
            section += (1 if num is None else num) * UNIT[c]; num = None; last_unit = UNIT[c]
        else:                                                # 萬 億
            big = 10000 if c == '萬' else 100000000
            section += num or 0; total = (total + (section or 1)) * big if c == '億' else total + (section or 1) * big; section = 0; num = None; last_unit = big
    if num:
        prev = s[-2] if len(s) > 1 else ''
        section += num * (last_unit // 10) if (last_unit and last_unit >= 100 and prev in '百千萬億' and len(s) > 2) else num
    return total + section


def digitwise(s):
    return ''.join(str(D[c]) for c in s) if s and all(c in D for c in s) else None


def cardinal(n, liang=True):
    """Taiwan Mandarin cardinal of a non-negative integer below 10^12 (兩 before 百 / 千 / 萬 / 億 when liang)"""
    if n == 0:
        return '零'
    def below10k(x, lead):
        out = ''; zero = False
        for unit, name in ((1000, '千'), (100, '百'), (10, '十'), (1, '')):
            d = x // unit % 10
            if d == 0:
                zero = bool(out) or lead; continue
            if zero and (out or lead):
                out += '零'
            zero = False
            if unit == 10 and d == 1 and not out and not lead:
                out += '十'
            else:
                out += ('兩' if liang and d == 2 and unit >= 100 else CARD[d]) + name
        return out
    parts = []; lead = False
    for unit, name in ((100000000, '億'), (10000, '萬'), (1, '')):
        x = n // unit % 10000
        if x:
            s = below10k(x, lead and x < 1000)
            parts.append(('兩' if liang and x == 2 and name else s) + name); lead = True
        elif parts:
            lead = True
    return ''.join(parts)
