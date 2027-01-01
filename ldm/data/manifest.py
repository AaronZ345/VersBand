from pathlib import Path

import pandas as pd


def load_manifest(directory, split):
    paths = sorted({path.resolve() for root in str(directory).split(',') if root.strip()
                    for path in Path(root.strip()).rglob('*.tsv')})
    if not paths:
        raise FileNotFoundError(directory)
    frame = pd.concat([pd.read_csv(path, sep='\t', keep_default_na=False) for path in paths],
                      ignore_index=True)
    split = {'val': 'valid', 'validation': 'valid'}.get(split, split)
    if split not in ('train', 'valid', 'test'):
        raise ValueError(split)
    keys = ('singer_id', 'spk_id', 'singer', 'name', 'item_name')
    for key in (*keys, 'split'):
        if key not in frame:
            continue
        values = frame[key].fillna('').astype(str).str.strip()
        if values.eq('').all():
            frame = frame.drop(columns=key)
        elif values.eq('').any():
            raise ValueError(f"Incomplete {key} column")
        else:
            frame[key] = values
    group = next((key for key in keys if key in frame and frame[key].nunique() > 1), None)
    if 'split' in frame:
        labels = frame['split'].astype(str).str.strip().str.lower().replace({'val': 'valid', 'validation': 'valid'})
        if not labels.isin(['train', 'valid', 'test']).all():
            raise ValueError("Invalid split label")
        for key in (group, 'name', 'audio_path', 'mel_path', 'vocal_mel_path'):
            if key and key in frame and labels.groupby(frame[key]).nunique().gt(1).any():
                raise ValueError(f"Shared {key} across splits")
        return frame.loc[labels == split].reset_index(drop=True)
    if split == 'test':
        return frame
    if group is None:
        raise ValueError("Separate training and validation groups are required")
    counts = frame.groupby(group, sort=False).size()
    cutoff = min(300, max(1, len(frame) // 10))
    boundary = (counts.cumsum().iloc[:-1] - cutoff).abs().argmin() + 1
    valid = frame[group].isin(counts.index[:boundary])
    if split == 'train':
        return frame.loc[~valid].reset_index(drop=True)
    for key in ('name', 'audio_path', 'mel_path', 'vocal_mel_path'):
        if key in frame and frame.loc[valid, key].isin(frame.loc[~valid, key]).any():
            raise ValueError(f"Shared {key} across splits")
    return frame.loc[valid].reset_index(drop=True)
