#!/usr/bin/env python3
"""install_assets.py [--bundle DIR]: link the small tables of the weight bundle to the places in the source tree where the code reads
them (next to the modules that use them).  Run once after scripts/download_assets.py; re-running replaces the links.
The bundle itself stays where it is (AF_BUNDLE, default assets/BlueMagpie-TTS-v2).
The forced aligners (aligners/*.zip) are only used for fine-tuning; they are linked when the bundle has them.
Place accents for Taiwanese: the table nan/models/accent_regions.json is built here from tables/kautian.ods, the Ministry of Education's
dictionary file that the bundle carries unchanged (CC BY-ND 3.0 TW); the table itself is not distributed (docs/taiwanese.md)."""
import argparse, os, sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[1]
LINKS = {'renderer-v6/models/g2p.pt': 'g2p_en.pt', 'renderer-v6/models/cmudict.dict': 'third_party/cmudict.dict', 'renderer-v6/models/g2p_lexicon.json': 'tables/g2p_lexicon.json',
         'renderer-v6/models/extra.dict': 'tables/extra.dict', 'renderer-v6/models/en_common.json': 'tables/en_common.json', 'renderer-v6/models/rec_presets.json': 'tables/rec_presets.json',
         'renderer-v6/data/g2p_words.json': 'tables/g2p_words.json', 'renderer-v6/data/g2p_words_compound.json': 'tables/g2p_words_compound.json', 'renderer-v6/data/logdur_v7.json': 'tables/logdur_v7.json',
         'renderer-v5/data/phone_stats.json': 'tables/phone_stats.json', 'renderer-v4/mel_stats.pt': 'tables/mel_stats.pt', 'reading/models/num_head.pt': 'number_reading_head.pt',
         'nan/models/han2tl.json': 'tables/han2tl.json', 'nan/models/tl_words.json': 'tables/tl_words.json', 'nan/models/tailo_syllables.json': 'tables/tailo_syllables.json',
         'nan/data/tl_logdur.json': 'tables/tl_logdur.json', 'nan/data/zh2tw.json': 'tables/zh2tw.json',
         }
OPTIONAL = {'renderer-v6/models/mfa-cs-a.zip': 'aligners/mfa-cs-a.zip', 'renderer-v6/models/mfa-nan-a.zip': 'aligners/mfa-nan-a.zip'}      # fine-tuning only
if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--bundle', default=os.environ.get('AF_BUNDLE', str(REPO / 'assets/BlueMagpie-TTS-v2'))); a = ap.parse_args(); B = Path(a.bundle).resolve()
    missing = [v for v in LINKS.values() if not (B / v).exists()]
    if missing:
        raise SystemExit(f'not in the bundle {B}: {missing}')
    links = dict(LINKS, **{rel: t for rel, t in OPTIONAL.items() if (B / t).exists()})
    for rel, target in links.items():
        p = REPO / rel; p.parent.mkdir(parents=True, exist_ok=True)
        if p.is_symlink() or p.exists():
            p.unlink()
        p.symlink_to(B / target)
    print(len(links), 'tables linked from', B)
    skipped = [t for t in OPTIONAL.values() if not (B / t).exists()]
    if skipped:
        print('not in the bundle (only needed for fine-tuning, see docs/finetune.md):', ', '.join(skipped))
    if (B / 'tables/kautian.ods').exists():
        sys.path.insert(0, str(REPO / 'nan'))
        try:
            import accent_region
            n, rows, bad = accent_region.build(B / 'tables/kautian.ods')
            print(f'place accents: {n} characters, {rows} readings that differ by place (from tables/kautian.ods)')
        except Exception as exc:
            print('place accents: could not read tables/kautian.ods, only the two general rules will be used:', repr(exc)[:200])
    else:
        print('place accents: tables/kautian.ods is not in the bundle, only the two general rules will be used (docs/taiwanese.md)')
