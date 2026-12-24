"""Pinned Mandarin MFA frontend with exact source spans and reading hypotheses.

This module intentionally has no Torch dependency: CPU alignment workers do not
load the native LM. Token offsets come from its unchanged original tokenizer and
template. Unsupported inputs remain explicit pending records.
"""
from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
import hashlib
import itertools
import json
from pathlib import Path
import re
import unicodedata

MODEL_REVISION = 'cfbee14002d514fcf411c16676877a96b7afe6ff'
TOKENIZER_SHA = 'f84754e42cc4b08d5573a6b7306635e86ed04fff68ee707662d76d7044917176'
TEMPLATE_SHA = '479cc1312a0870e3e20ffe97f834ba64b4237b28ac326983ffddbb37f14453df'
FRONTEND_REVISION = 'tw-MFA-word-final-original-token-v4:integer-candidates+nonlexical-punctuation-v1:' + MODEL_REVISION
# Only explicit transcript punctuation can be omitted as a lexical unit. Symbols
# with possible verbalizations (percent, ampersand, slash, etc.) remain pending.
NONLEXICAL_PUNCTUATION = frozenset('.,、。!?;:，！？；：\"\'“”‘’「」『』()（）[]【】〔〕〈〉《》…⋯—–-')
DIGITS = '零一二三四五六七八九'


class UnsupportedInput(ValueError):
    def __init__(self, reason, detail=''):
        super().__init__(reason + ': ' + detail)
        self.reason = reason
        self.detail = detail[:1000]


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def integer_cardinal(number):
    if not 0 <= number < 10**12:
        raise UnsupportedInput('integer_cardinal_outside_declared_bound')
    if number == 0:
        return '零'
    def small(n):
        result = ''
        zero = False
        for divisor, suffix in ((1000, '千'), (100, '百'), (10, '十'), (1, '')):
            digit, n = divmod(n, divisor)
            if digit:
                result += ('零' if zero else '') + DIGITS[digit] + suffix
                zero = False
            elif result and n:
                zero = True
        return result
    groups = []
    for suffix in ('', '萬', '億'):
        number, remainder = divmod(number, 10000)
        groups.append((remainder, suffix))
    result = ''
    gap = False
    for n, suffix in reversed(groups):
        if not n:
            gap = bool(result)
            continue
        if result and (gap or n < 1000):
            result += '零'
        result += small(n) + suffix
        gap = False
    return result[1:] if result.startswith('一十') else result


def integer_readings(literal):
    value = ''.join(str(unicodedata.decimal(c)) for c in literal)
    if len(value) > 12:
        raise UnsupportedInput('integer_outside_declared_12digit_scope', literal)
    variants = [('digit_sequence', ''.join(DIGITS[int(c)] for c in value))]
    if len(value) == 1 or value[0] != '0':
        cardinal = integer_cardinal(int(value))
        variants.append(('integer_cardinal', cardinal))
        alternate = re.sub(r'二(?=[百千萬億])', '兩', cardinal)
        if alternate != cardinal:
            variants.append(('integer_cardinal_liang_variant', alternate))
    seen = set()
    result = []
    for kind, spelling in variants:
        if spelling not in seen:
            seen.add(spelling)
            result.append({'kind': kind, 'verbalization': spelling})
    return result


def eligibility(row, route):
    labels = row['labels']
    if not route['features']['transcript_available']:
        return 'transcript_unavailable'
    if labels['speech_present'] is not True:
        return 'speech_presence_not_positive'
    if set(labels.get('languages') or []) != {'臺灣華語'}:
        return 'other_or_unresolved_window_language'
    if route['features']['latin_letter_present']:
        return 'Latin_or_codeswitch_frontend_pending'
    text = unicodedata.normalize('NFKC', labels['transcript'])
    if re.search(r'\d\s*[.,:/~～—–+\-]\s*\d|\d\s*[%‰°]|[+\-]\s*\d', text) or any(
            unicodedata.category(c) == 'Sc' for c in text):
        return 'decimal_range_time_fraction_percent_or_currency_pending'
    return None


class MandarinFrontend:
    def __init__(self, model_root, native_release, asset_pins, pronunciation_memo=None):
        from dragonmapper.hanzi import to_pinyin
        from hanziconv import HanziConv
        from jinja2 import Environment, StrictUndefined
        from tokenizers import Tokenizer
        import pynini
        import pywrapfst
        try:                                           # the full MFA (conda) when it is there, otherwise the vendored copy (pip only)
            from montreal_forced_aligner.g2p.generator import PhonetisaurusRewriter
            from montreal_forced_aligner.tokenization.chinese import ChineseTokenizer
        except ImportError:
            from mfa_lite import PhonetisaurusRewriter, ChineseTokenizer
        self.root = Path(model_root)
        self.native = Path(native_release)
        for relative, expected in asset_pins.items():
            if (self.root / relative).exists() and digest(self.root / relative) != expected:      # the release ships only the files read here
                raise ValueError('Pinned MFA asset changed: ' + relative)
        if digest(self.native / 'tokenizer.json') != TOKENIZER_SHA or digest(self.native / 'chat_template.jinja') != TEMPLATE_SHA:
            raise ValueError('Original native tokenizer/template changed')
        self.to_pinyin = to_pinyin
        self.hanzi = HanziConv
        self.tokenizer = ChineseTokenizer()
        self.native_tokenizer = Tokenizer.from_file(str(self.native / 'tokenizer.json'))
        self.template = Environment(undefined=StrictUndefined).from_string((self.native / 'chat_template.jinja').read_text())
        self.allowed_phones = set(json.loads((self.root / 'acoustic/meta.json').read_text())['phones'])
        self.dictionary = defaultdict(list)
        for line in (self.root / 'dictionary/mandarin_taiwan_mfa.dict').read_text().splitlines():
            fields = line.split('\t')
            if len(fields) != 6:
                raise ValueError('Pinned pronunciation dictionary layout changed')
            self.dictionary[fields[0]].append(fields[-1].split())
        if pronunciation_memo is not None:
            memo_path = Path(pronunciation_memo['path'])
            if digest(memo_path) != pronunciation_memo['sha256']:
                raise ValueError('Pinned pronunciation memo changed')
            memo = json.loads(memo_path.read_text())
            if memo['source_MFA_revision'] != MODEL_REVISION or memo['source_MFA_asset_sha256'] != asset_pins:
                raise ValueError('Pronunciation memo does not come from the same original MFA assets')
            for word, pronunciations in memo['words'].items():
                if not pronunciations or any(not p or not set(p) <= self.allowed_phones for p in pronunciations):
                    raise ValueError('Invalid memoized pronunciation')
                if word not in self.dictionary:
                    # Only memoize exact previous native-G2P outputs. Original
                    # dictionary variants keep precedence; no new phones added.
                    self.dictionary[word] = pronunciations
        g2p = self.root / 'g2p/mandarin_taiwan_mfa'
        self.g2p_meta = json.loads((g2p / 'meta.json').read_text())
        self.rewriter = PhonetisaurusRewriter(pynini.Fst.read(str(g2p / 'model.fst')),
            pywrapfst.SymbolTable.read_text(str(g2p / 'graphemes.sym')),
            pywrapfst.SymbolTable.read_text(str(g2p / 'phones.sym')), num_pronunciations=2,
            grapheme_order=self.g2p_meta['grapheme_order'], graphemes=self.g2p_meta['graphemes'],
            unicode_decomposition=self.g2p_meta['unicode_decomposition'])
        # Setup must fail loudly rather than turning a broken model into a
        # corpus-wide "unsupported" result.
        assert self.generated('十二') and self.generated('二零二一')

    def normalized(self, text):
        chars, positions = [], []
        for i, char in enumerate(text):
            for c in self.hanzi.toSimplified(unicodedata.normalize('NFKC', char)):
                if c.isspace() or unicodedata.category(c).startswith(('P', 'Z')):
                    continue
                chars.append(c.lower())
                positions.append(i)
        return ''.join(chars), positions

    @lru_cache(maxsize=20000)
    def generated(self, text):
        pinyin = self.to_pinyin(text).lower()
        if not pinyin or any(c not in self.g2p_meta['graphemes'] and not c.isspace() for c in pinyin):
            raise UnsupportedInput('G2P_uncovered_graphemes', text)
        values = self.rewriter(pinyin)
        if not values:
            raise UnsupportedInput('G2P_no_pronunciation', text)
        pronunciations = [value.pronunciation.split() for value in values]
        if any(not p or not set(p) <= self.allowed_phones for p in pronunciations):
            raise UnsupportedInput('G2P_phone_outside_acoustic_inventory', text)
        return pronunciations

    def parts(self, token):
        """[token], or its pieces between punctuation marks when it cannot be read whole: the tokenizer keeps digit groups with commas
        (零九五三，六一八，二七四) as one number"""
        if token in self.dictionary or not any(c in NONLEXICAL_PUNCTUATION for c in token):
            return [token]
        try:
            self.generated(token)
            return [token]
        except UnsupportedInput:
            return [''.join(group) for _, group in itertools.groupby(token, key=NONLEXICAL_PUNCTUATION.__contains__)]

    def prepare(self, text):
        text = text.replace('〇', '零')                       # same length, so the spans still fit the original text
        words, aliases, skipped_punctuation = [], {}, []
        def ordinary(segment, offset):
            spelling, positions = self.normalized(segment)
            cursor = 0
            for word in (part for token in self.tokenizer(segment).normalized_text.split() for part in self.parts(token)):
                normalized, _ = self.normalized(word)
                if not normalized and all(c in NONLEXICAL_PUNCTUATION for c in unicodedata.normalize('NFKC', word)):
                    skipped_punctuation.append(word)
                    continue
                if not normalized or spelling[cursor:cursor + len(normalized)] != normalized:
                    raise UnsupportedInput('tokenized_word_original_span_mismatch', word)
                span = [offset + positions[cursor], offset + positions[cursor + len(normalized) - 1] + 1]
                cursor += len(normalized)
                phones = self.dictionary.get(word) or self.generated(word)
                if any(not p or not set(p) <= self.allowed_phones for p in phones):
                    raise UnsupportedInput('dictionary_phone_outside_acoustic_inventory', word)
                alias = 'word' + hashlib.sha256(word.encode()).hexdigest()[:24]
                aliases[alias] = {'alias': alias, 'kind': 'ordinary_word', 'normalized_word': word,
                    'candidates': [{'kind': 'pinned_dictionary_or_G2P', 'verbalization': word, 'phones': p} for p in phones]}
                words.append({'alias': alias, 'source_span': span, 'kind': 'ordinary_word'})
            if cursor != len(spelling):
                raise UnsupportedInput('original_characters_not_fully_mapped', segment)
        cursor = 0
        for match in re.finditer(r'\d+', text):
            ordinary(text[cursor:match.start()], cursor)
            literal = match.group()
            readings = [{**r, 'phones': p} for r in integer_readings(literal) for p in self.generated(r['verbalization'])]
            alias = 'number' + hashlib.sha256(literal.encode()).hexdigest()[:24]
            aliases[alias] = {'alias': alias, 'kind': 'integer_reading_lattice', 'literal': literal, 'candidates': readings}
            words.append({'alias': alias, 'source_span': [match.start(), match.end()],
                          'kind': 'integer_reading_lattice', 'original_literal': literal})
            cursor = match.end()
        ordinary(text[cursor:], cursor)
        if not words:
            raise UnsupportedInput('no_spoken_word_units')
        if skipped_punctuation:
            words[0]['ignored_nonlexical_token_literals'] = skipped_punctuation
        return words, aliases

    def map_alignment(self, row, route, word_map, aliases, raw, raw_sha256, dictionary_sha256):
        text = row['labels']['transcript']
        rate, samples = row['audio']['sample_rate'], row['audio']['num_samples']
        lexical = [word for word in raw['tiers']['words']['entries'] if word[2] != '<eps>']
        if [w[2] for w in lexical] != [w['alias'] for w in word_map]:
            raise UnsupportedInput('MFA_words_do_not_cover_exact_original_word_sequence')
        prompt = self.template.render(messages=[{'role': 'user', 'content': text}], add_generation_prompt=True,
                                      bos_token='<s>', eos_token='</s>')
        if prompt.count(text) != 1:
            raise UnsupportedInput('native_prompt_text_span_not_unique')
        original_offset = prompt.index(text)
        native = self.native_tokenizer.encode(prompt, add_special_tokens=False)
        if len(native.ids) != route['native_prompt_tokens']:
            raise ValueError('Pinned native token budget differs from exact original prompt')
        def token_at(position):
            matched = [i for i, (a, b) in enumerate(native.offsets) if a <= original_offset + position < b]
            if not matched:
                raise UnsupportedInput('original_character_has_no_native_token')
            return matched[-1]
        prefix = [i for i, (a, b) in enumerate(native.offsets) if a < b <= original_offset]
        if not prefix:
            raise UnsupportedInput('native_role_prefix_unavailable')
        choices = []
        for word, source in zip(lexical, word_map):
            if source['kind'] != 'integer_reading_lattice':
                continue
            a, b, alias = word
            actual = [p for x, y, p in raw['tiers']['phones']['entries'] if a - 1e-7 <= x and y <= b + 1e-7]
            matches = [r for r in aliases[alias]['candidates'] if r['phones'] == actual]
            if not matches:
                raise UnsupportedInput('numeric_phone_path_outside_declared_reading_candidates', source['original_literal'])
            choices.append({'source_span': source['source_span'], 'literal': source['original_literal'],
                            'actual_MFA_phones': actual, 'matching_reading_candidates': matches})
        lexical_map = iter(word_map)
        words = [(round(a * rate), round(b * rate), label, next(lexical_map) if label != '<eps>' else None)
                 for a, b, label in raw['tiers']['words']['entries']]
        phones, intervals, indices = [], [], []
        previous, last_character = 0, None
        for i, (a, b, phone) in enumerate(raw['tiers']['phones']['entries']):
            start, stop = round(a * rate), round(b * rate)
            if phone in ('spn', '<unk>'):
                raise UnsupportedInput('unresolved_MFA_phone')
            if not (start == previous and start < stop <= samples):
                raise UnsupportedInput('phone_zero_duration_gap_overlap_or_clock_error')
            matches = [w for w in words if w[0] <= start and stop <= w[1]]
            if len(matches) != 1:
                raise UnsupportedInput('phone_word_membership_not_unique')
            _, _, alias, source = matches[0]
            if phone == 'sil':
                if alias != '<eps>':
                    raise UnsupportedInput('silence_word_membership_mismatch')
                symbol = '<silence>'
                token = prefix[-1] if last_character is None else token_at(last_character)
            else:
                if source is None:
                    raise UnsupportedInput('spoken_phone_without_original_source_span')
                last_character = source['source_span'][1] - 1
                symbol, token = phone, token_at(last_character)
            phones.append(symbol)
            indices.append(token)
            intervals.append({'phone_index': i, 'start_sample': start, 'end_sample': stop, 'language': 'zh-TW',
                              'evidence_id': 'MFA:' + raw_sha256 + ':phone:' + str(i)})
            previous = stop
        if previous != samples or not phones:
            raise UnsupportedInput('phone_intervals_do_not_cover_complete_waveform')
        return {'record_id': row['record_id'], 'audio_sha256': row['audio']['sha256'],
                'document_sha256': route['transcript_sha256'], 'native_prompt_sha256': hashlib.sha256(prompt.encode()).hexdigest(),
                'phones': phones, 'alignment_intervals': intervals, 'unit_token_indices': indices,
                'unit_alignment_revision': 'MFA3.4.3:integer-candidates-v1:' + dictionary_sha256,
                'frontend_revision': FRONTEND_REVISION, 'mfa_json_sha256': raw_sha256,
                'numeric_reading_choices': choices, 'source_word_spans': word_map,
                'speaker_identity': 'unknown_unless_original_metadata_supplies_identity',
                'estimated_not_gold': True}
