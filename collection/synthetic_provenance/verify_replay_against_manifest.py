"""Check recovered text against the previously supplied frozen split manifest.

This compares NFC-normalized, casefolded, whitespace-collapsed text hashes and
class IDs for retained rows. It does NOT certify original CSV byte identity.
Run: python verify_replay_against_manifest.py --manifest /path/to/split_manifest.csv
"""
import argparse
import hashlib
import json
import platform
import unicodedata as ud
from pathlib import Path
import pandas as pd
import numpy as np
from replay_punjabi_english_3000 import build_dataset as build_pe
from replay_grievances_2800 import build_dataset as build_gr


def digest(text):
    text = ' '.join(ud.normalize('NFC', str(text)).casefold().split())
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def verify(manifest):
    index = manifest.set_index('sample_id')
    pe, gr = build_pe(), build_gr()
    spec = json.loads((Path(__file__).parent / 'templates/grievances_2800.json').read_text(encoding='utf-8'))
    lids = {label: i for i, label in enumerate(spec['language_order'])}
    dids = {label: i for i, label in enumerate(spec['department_blocks'])}
    details = {}
    for name, frame, prefix in [
        ('punjabi_english_3000', pe, 'synthetic_punjabi_english_merged.csv:'),
        ('grievances_2800', gr, 'synthetic_university_grievances.csv:')]:
        compared = matches = label_matches = 0
        absent, mismatches = [], []
        for i, row in frame.iterrows():
            sid = prefix + str(i)
            if sid not in index.index:
                absent.append(i)
                continue
            old = index.loc[sid]
            compared += 1
            good_text = old['audit_text_sha256'] == digest(row.raw_text)
            good_labels = int(old.language_id) == lids[row.language_label]
            if name == 'grievances_2800':
                good_labels &= int(old.department_id) == dids[row.department_label]
            matches += int(good_text)
            label_matches += int(good_labels)
            if not good_text or not good_labels:
                mismatches.append(sid)
        details[name] = {
            'replayed_rows':len(frame), 'columns':len(frame.columns),
            'unique_texts':frame.raw_text.nunique(),
            'compared_retained_rows':compared, 'normalized_text_hash_matches':matches,
            'candidate_label_id_matches':label_matches,
            'not_present_in_frozen_manifest_count':len(absent),
            'not_present_original_row_indices':absent,
            'mismatch_ids':mismatches,
        }
    return {
        'status':'PASS for available retained-row checks' if all(not v['mismatch_ids'] for v in details.values()) else 'MISMATCH',
        'documentation_recovery_date':'2026-12-30',
        'verification_scope':'Replay of recovered generation logic; compare retained rows by original row index against uploaded split_manifest.csv audit_text_sha256 and class IDs.',
        'not_proven':'Original full CSV byte identity; model identity; semantic label correctness; the older 200-row generation process.',
        'replay_environment_not_original_generation_environment':{'python':platform.python_version(),'pandas':pd.__version__,'numpy':np.__version__},
        'datasets':details
    }


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--report', type=Path, default=Path('replay_validation.json'))
    args=parser.parse_args()
    manifest=pd.read_csv(args.manifest,dtype=str,keep_default_na=False)
    required={'sample_id','audit_text_sha256','language_id','department_id'}
    if not required.issubset(manifest.columns):
        raise ValueError(f'Missing columns: {sorted(required-set(manifest.columns))}')
    if not manifest.sample_id.is_unique:
        raise ValueError('Manifest sample IDs are not unique.')
    report=verify(manifest)
    report['reference_manifest_sha256']=hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    args.report.parent.mkdir(parents=True,exist_ok=True)
    args.report.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))
    if not report['status'].startswith('PASS'):
        raise SystemExit(1)


if __name__=='__main__':
    main()
