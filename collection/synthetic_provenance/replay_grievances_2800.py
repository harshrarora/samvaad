"""Replay the 2,800-row grievance batch from conversation-recorded templates.

RECOVERED REPLAY, NOT AN ORIGINAL ARCHIVED SCRIPT.
This wrapper was written on 2026-12-30. Scenario text, frames, loop order,
labels, script selection and shuffle behavior reproduce the generation
code recorded earlier in the SAMVAAD conversation. No model/API is called.
Original temporary path was /tmp/g.py; that file is no longer present.
"""
import argparse
import json
import random
import re
from pathlib import Path
import pandas as pd


def build_dataset():
    template_path = Path(__file__).parent / 'templates' / 'grievances_2800.json'
    specification = json.loads(template_path.read_text(encoding='utf-8'))
    blocks = specification['department_blocks']
    languages = specification['language_order']
    frames = specification['frames']
    rows = []
    for di, (department, block) in enumerate(blocks.items()):
        for si, line in enumerate(block.splitlines()):
            en, hi, pa, dev, gur, anchor = map(str.strip, line.split('|'))
            for li, language in enumerate(languages):
                for v, frame in enumerate(frames[language]):
                    x = [en, dev, hi, hi, gur, pa,
                         pa if (si + v) % 2 == 0 else gur][li]
                    if language == 'Punjabi-English':
                        key = ('punjabi_english_romanized_frame_overrides' if (si + v) % 2 == 0
                               else 'punjabi_english_gurmukhi_frame_overrides')
                        frame = specification[key][v]
                    text = frame.format(x=x, a=anchor)
                    script = ('Devanagari' if li == 1 else 'Gurmukhi' if li == 4
                              else 'Mixed Latin-Gurmukhi'
                              if li == 6 and re.search('[\u0a00-\u0a7f]', text)
                              else 'Latin')
                    rows.append(dict(
                        raw_text=text, language_label=language, department_label=department,
                        script=script, scenario_group=f'G{di+1:02d}_{si+1:02d}',
                        scenario_topic=anchor, source='SAMVAAD AI-assisted original synthetic',
                        is_synthetic=True, annotation_status='pending human review',
                        eligible_for_training=False))
    random.Random(551).shuffle(rows)
    df = pd.DataFrame(rows)
    df.insert(0, 'sample_id', [f'SG{i:04d}' for i in range(1, len(df) + 1)])
    assert len(df) == 2800 and df.raw_text.nunique() == 2800
    assert df.scenario_group.nunique() == 80
    assert (df.groupby(['department_label', 'language_label']).size() == 50).all()
    return df


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=Path('replayed_synthetic'))
    parser.add_argument('--allow-overwrite', action='store_true')
    args = parser.parse_args()
    path = args.output_dir / 'synthetic_university_grievances.csv'
    if path.exists() and not args.allow_overwrite:
        raise FileExistsError(f'Refusing to replace {path}; choose a separate output directory.')
    df = build_dataset()
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding='utf-8-sig')
    print(f'Wrote {len(df)} replayed rows to {path.resolve()}')
    print('These are replay outputs, not an assertion of byte-identical original CSV recovery.')


if __name__ == '__main__':
    main()
