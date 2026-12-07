#!/usr/bin/env python3
"""Taiwanese accent by place, for written Taiwanese (Han characters).  A place in the voice description ('臺北腔', '用宜蘭口音',
'海口腔', '南部' ...) picks that place's reading for the characters listed in the 語音差異 sheet of the Ministry of Education's
臺灣台語常用詞辭典 (about 400 entries: characters read differently at 10 places, 鹿港 三峽 臺北 宜蘭 臺南 高雄 金門 馬公 新竹 臺中).
Characters and readings the sheet does not give for the place follow the two general rules of the place's accent type (nan/accent.py),
and the model is told the accent type in the words it was trained with ('腔調：偏泉、日字讀l').  engine.Engine.synth applies all of this
to `[台語]` text (renderer-v5/engine.py: place_accent, place_readings); readings given with {台:...} stay as they are.

Data: the dictionary's open-data file kautian.ods (教育部《臺灣台語常用詞辭典》, CC BY-ND 3.0 TW). The weight bundle carries the
official file unchanged as tables/kautian.ods; the lookup table is built from it on your own machine and is not redistributed:
  python nan/accent_region.py build [path/to/kautian.ods]   -> nan/models/accent_regions.json   (scripts/install_assets.py runs it)
  place_of('用臺北腔，語氣溫和')  -> ('臺北', '語氣溫和')     a place name or alias that names an accent (see place_of)
  reading(ch, syl, place)         -> the place's reading of one character whose ordinary reading is syl
  mark(text, place)               -> '[台語]' + '[漢字]{台:...}' per stretch (for checking a reading)
Without the table (no kautian.ods in the bundle) only the two general rules are applied.
Sounds the model cannot say are replaced by the nearest one it can: ir -> u, er -> e, ere -> ue, ee -> e, or -> o, tone 6 -> 7."""
import json, os, re, sys, zipfile
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
TABLE = HERE / 'models/accent_regions.json'
BUNDLE = Path(os.environ.get('AF_BUNDLE', HERE.parent / 'assets/BlueMagpie-TTS-v2'))
PLACES = ['鹿港', '三峽', '臺北', '宜蘭', '臺南', '高雄', '金門', '馬公', '新竹', '臺中']
# Places the dictionary does not list -> the nearest listed place (our approximation, not the dictionary's)
ALIAS = {'台北': '臺北', '台南': '臺南', '台中': '臺中', '北部': '臺北', '中部': '臺中', '南部': '高雄', '海口': '鹿港', '澎湖': '馬公', '彰化': '鹿港', '新北': '三峽', '基隆': '臺北', '桃園': '宜蘭',
         '嘉義': '臺南', '屏東': '高雄', '臺東': '高雄', '台東': '高雄', '雲林': '臺中', '南投': '臺中', '苗栗': '新竹', '花蓮': '宜蘭', '通行腔': '高雄', '優勢腔': '高雄'}
# The accent type the model was trained with.  The dictionary calls 臺南 and 高雄 mixed (混合); the model only knows 偏泉 / 偏漳.
FEATURE = {'鹿港': '偏泉、日字讀l', '三峽': '偏泉、日字讀l', '臺北': '偏泉、日字讀l', '金門': '偏泉、日字讀l', '馬公': '偏泉、日字讀l', '新竹': '偏泉、日字讀l',
           '宜蘭': '偏漳、日字讀j', '臺中': '偏漳、日字讀j', '臺南': '偏漳、日字讀j', '高雄': '偏漳、日字讀j'}
PUNCT = re.compile(r'[，、；：,;:！？!?。.…\s]+'); SEP = '，,、。；;：: '; _tab = None; _front = None


def norm(s):
    """a syllable with tone digit -> one the phone set can say, or None"""
    from tl_phones import symbols_of
    m = re.fullmatch(r'([a-z]+?)(\d)', s)
    if not m:
        return None
    b, t = m[1], '7' if m[2] == '6' else m[2]
    b = re.sub(r'ere', 'ue', b); b = re.sub(r'ir', 'u', b); b = re.sub(r'er', 'e', b); b = re.sub(r'ee', 'e', b); b = re.sub(r'or(?!r)', 'o', b)
    return b + t if symbols_of(b + t) is not None else None


def build(src=None, out=TABLE):
    """the 語音差異 sheet of kautian.ods -> {character: [{place: syllable}]} (only rows whose places differ after norm)"""
    from xml.etree import ElementTree as ET
    from tailo_text import parse
    src = Path(src or BUNDLE / 'tables/kautian.ods'); T = '{urn:oasis:names:tc:opendocument:xmlns:table:1.0}'
    root = ET.fromstring(zipfile.ZipFile(src).read('content.xml')); table = {}; bad = 0; head = None
    sheet = [s for s in root.iter(T + 'table') if s.get(T + 'name') == '語音差異'][0]
    for r in sheet.iter(T + 'table-row'):
        c = []
        for x in r.iter(T + 'table-cell'):
            c += [''.join(x.itertext()).strip()] * min(int(x.get(T + 'number-columns-repeated', '1')), 12)
        if head is None:
            head = [h[:2] for h in c[2:12]]; continue
        if len(c) < 12 or not c[1]:
            continue
        row = {}
        for p, v in zip(head, c[2:12]):
            try:
                s = parse(v.split(',')[0].split('/')[0].strip()); s = norm(s[0]) if len(s) == 1 else None
            except Exception:
                s = None
            if s:
                row[p] = s
            else:
                bad += 1
        if len(set(row.values())) > 1:
            table.setdefault(c[1], []).append(row)
    assert set(head) == set(PLACES), head
    out = Path(out); out.parent.mkdir(parents=True, exist_ok=True); out.write_text(json.dumps(table, ensure_ascii=False, indent=0))
    return len(table), sum(len(v) for v in table.values()), bad


def place_of(description):
    """-> (place or None, the description without it).  A place name counts only when it names an accent: followed by 腔 / 口音 / 人
    ('臺北腔', '用台南的口音', '宜蘭人'), after 用 / 講 / 說 / 以 / 腔調： ('用台北'), or as a clause of its own ('宜蘭，語氣溫和').
    '來自新竹的工程師' names no accent."""
    if not description:
        return None, description
    for k in sorted(list(ALIAS) + PLACES, key=len, reverse=True):
        for p in (rf'(?:腔調[:：]\s*|[用講說以]\s*)?{k}(?:的?(?:偏[泉漳]腔|混合腔|腔調|腔|口音)|人(?:的(?:口音|腔調|腔))?(?=$|[{SEP}的]))',
                  rf'(?:腔調[:：]\s*|[用講說以]\s*){k}', rf'(?:^|(?<=[{SEP}])){k}(?=$|[{SEP}])'):
            m = re.search(p + '[，,、。；;]?', description)
            if m:
                return ALIAS.get(k, k), (description[:m.start()] + description[m.end():]).strip(SEP) or None
    return None, description


def reading(ch, syl, place):
    """the place's reading of a character whose ordinary reading is syl: the table's, where a row of the character has syl and the place;
    otherwise the two general rules of the place's accent type (nan/accent.py), which leave most syllables as they are"""
    global _tab
    if _tab is None:
        _tab = json.loads(TABLE.read_text()) if TABLE.exists() else {}
    for row in _tab.get(ch, ()):
        if syl in row.values() and place in row:
            return row[place]
    from accent import rewrite
    f = FEATURE[place]; return rewrite(ch, [syl], '泉' if '偏泉' in f else '漳', 'l' if '讀l' in f else 'j')[0]


def mark(text, place):
    global _front
    if _front is None:
        from tl_front import TLFront
        _front = TLFront()
    text = text[len('[台語]'):] if text.startswith('[台語]') else text; groups, _ = _front(text); out = ['[台語]']; pos = 0
    for a, b, syl in groups:
        out.append(''.join(PUNCT.findall(text[pos:a])[:1])); ch = text[a:b]
        out.append(f"[{ch}]{{台:{' '.join([reading(c, s, place) for c, s in zip(ch, syl)] if len(syl) == len(ch) else syl)}}}"); pos = b
    out.append(''.join(PUNCT.findall(text[pos:])[:1])); return ''.join(out)


if __name__ == '__main__':
    if sys.argv[1:2] == ['build']:
        n, rows, bad = build(sys.argv[2] if len(sys.argv) > 2 else None)
        print(f'{TABLE}: {n} characters, {rows} rows that differ by place ({bad} cells without a usable reading)')
    else:
        for t in sys.argv[1:] or ['阮阿母逐日去菜市仔買雞肉，轉來煮飯。', '熱天的時陣，伊攏會去溪仔邊釣魚。']:
            for d in ('高雄腔', '用台北口音', '宜蘭', '鹿港腔，語氣溫和'):
                p, rest = place_of(d); print(d, '->', p, '|', rest, '|', mark(t, p))
