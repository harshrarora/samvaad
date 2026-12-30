"""Replay the 3,000-row Punjabi-English batch from conversation-recorded templates.

RECOVERED REPLAY, NOT AN ORIGINAL ARCHIVED SCRIPT.
This wrapper was written on 2026-12-30. Template strings, loop order,
variants, metadata and shuffle behavior reproduce the generation code
recorded earlier in the SAMVAAD conversation. No model/API is called.
Original temporary path was /tmp/gen.py; that file is no longer present.
"""
import argparse
import json
from pathlib import Path
import pandas as pd


def build_dataset():
    template_path = Path(__file__).parent / 'templates' / 'punjabi_english_3000.json'
    blocks = json.loads(template_path.read_text(encoding='utf-8'))['blocks']
    rows = []
    for b, (topic, slots, rom, gur) in enumerate(blocks):
        for j, (r, g) in enumerate(zip(rom.split('|'), gur.split('|'))):
            for k, slot in enumerate(slots.split('|')):
                family = f'F{b:02d}_{j}'
                for script, frame in [('Latin', r), ('Mixed Latin-Gurmukhi', g)]:
                    base = frame.format(slot)
                    for v in range(2):
                        text = base if v == 0 else (
                            ('oye ' if script == 'Latin' else '\u0a13\u0a0f ') + base
                            if (j + k) % 2 else base + '?'
                        )
                        rows.append(dict(
                            raw_text=text, language_label='Punjabi-English', script=script,
                            english_present=True, punjabi_present=True, hindi_present=False,
                            code_mixed=True, source='SAMVAAD original synthetic',
                            is_synthetic=True, topic=topic,
                            department_hint=topic if topic != 'general' else '',
                            paraphrase_group=family, annotation_status='needs fluent review'))
    df = pd.DataFrame(rows).drop_duplicates('raw_text')
    df = df.sample(frac=1, random_state=551).reset_index(drop=True)
    df.insert(0, 'sample_id', [f'PE{i:05d}' for i in range(1, len(df) + 1)])
    assert len(df) == 3000 and df.raw_text.is_unique
    assert df.paraphrase_group.nunique() == 75
    assert df.groupby('script').size().to_dict() == {
        'Latin': 1500, 'Mixed Latin-Gurmukhi': 1500}
    return df


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=Path('replayed_synthetic'))
    parser.add_argument('--allow-overwrite', action='store_true')
    args = parser.parse_args()
    path = args.output_dir / 'synthetic_punjabi_english.csv'
    if path.exists() and not args.allow_overwrite:
        raise FileExistsError(f'Refusing to replace {path}; choose a separate output directory.')
    df = build_dataset()
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding='utf-8-sig')
    print(f'Wrote {len(df)} replayed rows to {path.resolve()}')
    print('These are replay outputs, not an assertion of byte-identical original CSV recovery.')


if __name__ == '__main__':
    main()
