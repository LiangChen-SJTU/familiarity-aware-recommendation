"""Finite, resumable exact-active-catalogue arm attribution experiments."""
from pathlib import Path
import argparse
import hashlib
import io
import json
import os
import random
import shutil
import signal
import time
import zipfile
import numpy as np
import torch
from inputs import Inputs, sha
import models

ROOT = Path(__file__).resolve().parent
KS = (1, 5, 10, 20, 40)


def dump(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8'); tmp.replace(path)


def torch_save(path, value):
    path = Path(path); tmp = path.with_name(path.name + '.tmp'); torch.save(value, tmp); tmp.replace(path)


def npz_save(path, **values):
    path = Path(path); tmp = path.with_name(path.name + '.tmp')
    with zipfile.ZipFile(tmp, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=3) as archive:
        for key in sorted(values):
            buffer = io.BytesIO(); np.lib.format.write_array(buffer, np.asarray(values[key]), allow_pickle=False)
            info = zipfile.ZipInfo(key + '.npy', date_time=(1980, 1, 1, 0, 0, 0))
            info.create_system = 3; info.external_attr = 0o600 << 16
            archive.writestr(info, buffer.getvalue(), compress_type=zipfile.ZIP_DEFLATED, compresslevel=3)
    tmp.replace(path)


def rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def rng_restore(value):
    random.setstate(value['python']); np.random.set_state(value['numpy']); torch.set_rng_state(value['torch'])
    if torch.cuda.is_available(): torch.cuda.set_rng_state_all(value['cuda'])


class BatchBuilder:
    def __init__(self, data):
        self.data = data
        # Future inventory entries are filtered by first_time < query_time. Only
        # this strict prefix is exposed, including items beyond the last50.
        self.inventory = []
        for u in range(data.n_users):
            lo, hi = map(int, data.offsets[u:u + 2])
            items, first = np.unique(data.i[lo:hi], return_index=True)
            self.inventory.append((items.astype(np.int64), np.array(data.time[lo + first])))

    def numpy(self, events):
        d = self.data; events = np.asarray(events, np.int64)
        seq, ts, length = d.history(events)
        active_dense = d.active.many(d.time[events])
        ids = np.flatnonzero(active_dense.any(0)).astype(np.int64) + 1
        assert len(ids)
        active = active_dense[:, ids - 1]
        seen = np.zeros_like(active)
        features = np.zeros((len(events), 6), np.float32)
        for row, e in enumerate(events):
            inventory, first_time = self.inventory[int(d.u[e])]
            prior = inventory[first_time < d.time[e]]
            positions = np.searchsorted(ids, prior)
            good = positions < len(ids)
            positions, prior = positions[good], prior[good]
            matched = ids[positions] == prior
            seen[row, positions[matched]] = True
            count_r = int((seen[row] & active[row]).sum()); count_e = int(active[row].sum()) - count_r
            end = int(d.ends[e]); start = int(d.offsets[d.u[e]])
            gap_hours = max(0., float(d.time[e] - d.time[end - 1]) / 3_600_000.) if end > start else 0.
            unique_window = len(np.unique(seq[row, :length[row]]))
            features[row] = [np.log1p(end - start) / np.log1p(1e6), np.log1p(len(inventory[first_time < d.time[e]])) / np.log1p(1e6),
                np.log1p(count_r) / np.log1p(d.n_items), np.log1p(count_e) / np.log1p(d.n_items),
                min(np.log1p(gap_hours) / np.log1p(720.), 2.), 1. - unique_window / max(int(length[row]), 1)]
        targets = np.searchsorted(ids, np.asarray(d.i[events], dtype=np.int64))
        assert np.all(targets < len(ids)) and np.all(ids[targets] == d.i[events])
        assert active[np.arange(len(events)), targets].all(), 'Every target must be active'
        assert np.array_equal(seen[np.arange(len(events)), targets], d.strict_repeat[events]), 'Full-prefix support drift'
        return dict(sequence=seq, items=ids, active=active, seen=seen, features=features, targets=targets)

    def tensor(self, events, device):
        raw = self.numpy(events)
        tensors = {k: torch.as_tensor(np.array(v), device=device,
                    dtype=torch.long if k in ('sequence', 'items', 'targets') else None) for k, v in raw.items()}
        return raw, tensors


def metric_rows(ranks, labels, recent=None):
    result = {}
    groups = [('overall', np.ones(len(ranks), bool)), ('return', labels), ('explore', ~labels)]
    if recent is not None: groups += [('recent_return', labels & recent), ('older_return', labels & ~recent)]
    for name, keep in groups:
        r = ranks[keep]; value = {'events': int(keep.sum())}
        for k in KS:
            value['HR@' + str(k)] = float(np.mean(r <= k)) if len(r) else None
            value['NDCG@' + str(k)] = float(np.mean((r <= k) / np.log2(r + 1))) if len(r) else None
        result[name] = value
    return result


def top_scores(score, support, count=41):
    """Exact top score multiset preserves pessimistic tie multiplicity."""
    result = np.full((len(score), count), -np.inf, score.dtype)
    for row in range(len(score)):
        values = score[row, support[row]]
        take = min(len(values), count)
        if take:
            selected = np.partition(values, len(values) - take)[-take:]
            result[row, :take] = np.sort(selected)[::-1]
    return result


def compact_cache(scores, candidate_seen, candidate_valid, target_group, full_logmass, features):
    """Sufficient statistics for any group-constant reweighting at K <=40."""
    conditional = np.full_like(scores, -np.inf, dtype=np.float64)
    for g in (0, 1):
        mask = candidate_valid & (candidate_seen == bool(g))
        rows = np.isfinite(full_logmass[:, g])
        adjusted = np.full_like(scores, -np.inf, dtype=np.float64)
        adjusted[rows] = scores[rows] - full_logmass[rows, g, None]
        conditional[mask] = adjusted[mask]
    return dict(top_explore=top_scores(conditional, candidate_valid & ~candidate_seen),
                top_return=top_scores(conditional, candidate_valid & candidate_seen),
                top_raw_explore=top_scores(scores, candidate_valid & ~candidate_seen),
                top_raw_return=top_scores(scores, candidate_valid & candidate_seen),
                target_logp=scores[:, 0].copy(), target_conditional=conditional[:, 0],
                target_group=np.asarray(target_group, np.bool_), full_logmass=full_logmass.astype(np.float64),
                features=features.astype(np.float32),
                candidate_group_count=np.stack([(candidate_valid & ~candidate_seen).sum(1), (candidate_valid & candidate_seen).sum(1)], 1).astype(np.int32))


def cache_ranks(cache, log_gate):
    """log_gate has [explore,return] columns. Ranks >40 saturate at41."""
    target_group = cache['target_group'].astype(np.int64)
    present = np.isfinite(cache['full_logmass'])
    shift = np.zeros_like(cache['full_logmass'])
    shift[present] = log_gate[present] - cache['full_logmass'][present]
    target = cache['target_logp'] + shift[np.arange(len(target_group)), target_group]
    ranks = np.zeros(len(target), np.int64)
    for g, key in [(0, 'top_raw_explore'), (1, 'top_raw_return')]:
        scores = cache[key] + shift[:, g, None]
        ranks += ((scores >= target[:, None]) & np.isfinite(cache[key])).sum(1)
    return np.minimum(ranks, 41)
