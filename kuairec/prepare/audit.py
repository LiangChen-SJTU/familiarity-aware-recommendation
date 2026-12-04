"""CPU-only exact-time, identity and causal author-routing audit.

Raw inputs are read-only. TEST access is limited to aggregate data coverage.
No model fitting or model-selection metrics are produced by this program.
"""
from collections import Counter, deque
from decimal import Decimal, InvalidOperation
from pathlib import Path
import hashlib
import json
import time
import numpy as np
import pandas as pd
from download import HERE, RAW, dump, hashes

PROJECT = HERE.parent

PROTOCOL_SHA = 'f72eaa57e7f9fd0339f566d3d3f665989d1a343d01f0cd75b15bd2adad64d839'
CACHE = HERE / 'cache'
DT = np.dtype([('user','<i4'),('video','<i4'),('time','<i8'),('play','<f8'),('duration','<f8'),('row','<i8'),('h1','<u8'),('h2','<u8')])
INF = np.iinfo(np.int64).max
START, TRAIN_END, VALID_END, TEST_END = [int(pd.Timestamp(s).value) for s in ['2020-07-05T00:00:00+08:00','2020-08-24T00:00:00+08:00','2020-08-30T00:00:00+08:00','2020-09-06T00:00:00+08:00']]

def status(phase, **kw):
    value=dict(time=time.time(),owner_chat=1,phase=phase,**kw)
    dump(HERE/'audit-status.json',value)
    print(json.dumps(value,ensure_ascii=False),flush=True)

def canonical_time(ns):
    sec, frac=divmod(int(ns),10**9)
    return str(sec)+(('.'+str(frac).zfill(9).rstrip('0')) if frac else '')

def parse_timestamp(s):
    try:
        value=Decimal(s)*Decimal(10**9)
        if not value.is_finite() or value != value.to_integral_value():
            return -1
        value=int(value)
        return value if 0 <= value < INF else -1
    except (InvalidOperation,ValueError,OverflowError):
        return -1

def quantiles(x):
    a=np.asarray(x)
    return {str(q):float(np.quantile(a,q)) for q in [0,.01,.1,.25,.5,.75,.9,.99,1]} if len(a) else {}

def digest_array(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()

def parse_events():
    marker=HERE/'event-parse.json'
    if marker.exists():
        d=json.loads(marker.read_text(encoding='utf-8'))
        assert d['raw_sha256']==hashes(RAW/'big_matrix.csv')['sha256']
        assert d['cache_sha256']==hashes(CACHE/'events.npy')['sha256']
        return np.load(CACHE/'events.npy',mmap_mode='r'),d
    arrays=[];offset=0;counts=Counter();fraction=Counter();examples=[]
    for frame in pd.read_csv(RAW/'big_matrix.csv',dtype=str,keep_default_na=False,chunksize=250000):
        fields=['user_id','video_id','play_duration','video_duration','time','date','timestamp','watch_ratio']
        assert list(frame.columns)==fields, list(frame.columns)
        u=pd.to_numeric(frame.user_id,errors='coerce').to_numpy(dtype=np.float64)
        v=pd.to_numeric(frame.video_id,errors='coerce').to_numpy(dtype=np.float64)
        ts=np.fromiter((parse_timestamp(s) for s in frame.timestamp),dtype=np.int64,count=len(frame))
        ok=np.isfinite(u)&np.isfinite(v)&(u==np.floor(u))&(v==np.floor(v))&(u>=0)&(v>=0)&(u<2**31)&(v<2**31)&(ts>=0)
        fraction.update(frame.timestamp.str.extract(r'\.(\d+)',expand=False).fillna('').str.len().value_counts().to_dict())
        local=pd.to_datetime(frame.time,errors='coerce',format='mixed')
        expected=local.astype('datetime64[ns]').astype('int64').to_numpy()-8*3600*10**9
        compare=ok&local.notna().to_numpy()
        mismatch=compare&(expected!=ts)
        counts['time_string_compared']+=int(compare.sum());counts['time_string_mismatch']+=int(mismatch.sum())
        for j in np.flatnonzero(mismatch)[:max(0,10-len(examples))]:
            examples.append({'row':offset+int(j),'timestamp':str(frame.timestamp.iloc[j]),'local_time':str(frame.time.iloc[j]),'difference_ns':int(ts[j]-expected[j])})
        a=np.empty(int(ok.sum()),dtype=DT)
        for field,values in [('user',u),('video',v),('time',ts),('play',pd.to_numeric(frame.play_duration,errors='coerce').to_numpy()),('duration',pd.to_numeric(frame.video_duration,errors='coerce').to_numpy()),('row',np.arange(offset,offset+len(frame))),('h1',pd.util.hash_pandas_object(frame,index=False,hash_key='kuairec-audit001').to_numpy()),('h2',pd.util.hash_pandas_object(frame,index=False,hash_key='kuairec-audit002').to_numpy())]:
            a[field]=values[ok]
        arrays.append(a);counts['raw_rows']+=len(frame);counts['invalid_exposure_rows']+=int((~ok).sum());offset+=len(frame)
        status('parsing',rows=offset)
    events=np.concatenate(arrays);del arrays
    hk=np.rec.fromarrays([events['h1'],events['h2']],names=['h1','h2'])
    _,keep=np.unique(hk,return_index=True);del hk
    counts['exact_row_duplicate_hash128']=len(events)-len(keep)
    events=events[keep];del keep
    order=np.lexsort((events['row'],events['time'],events['user']))
    events=events[order];del order
    np.save(CACHE/'events.npy',events)
    info=dict(time=time.time(),counts=dict(counts),timestamp_unit='seconds converted exactly to int64 nanoseconds',canonical_timestamp='integer seconds plus minimal fractional decimal, no trailing zeros',fraction_digits={str(k):int(v) for k,v in fraction.items()},timezone='Asia/Shanghai',time_mismatch_examples=examples,raw_sha256=hashes(RAW/'big_matrix.csv')['sha256'],cache_sha256=hashes(CACHE/'events.npy')['sha256'],dedup='Two independently keyed 64-bit hashes over all original CSV string fields; retain smallest original row index',min_time=int(events['time'].min()),max_time=int(events['time'].max()),users=int(len(np.unique(events['user']))),videos=int(len(np.unique(events['video']))))
    dump(marker,info);return events,info

def mapping(max_video):
    frame=pd.read_csv(RAW/'item_daily_features.csv',usecols=['video_id','author_id','date','upload_dt'],dtype=str,keep_default_na=False)
    for k in ['video_id','author_id','date']:
        frame[k]=pd.to_numeric(frame[k],errors='coerce')
    valid=frame.video_id.notna()&frame.author_id.notna()&frame.date.notna()&(frame.video_id%1==0)&(frame.author_id%1==0)&(frame.video_id>=0)
    rows=frame.loc[valid].copy();rows[['video_id','author_id','date']]=rows[['video_id','author_id','date']].astype(np.int64)
    train=rows[rows.date<20200824]
    grouped=train.groupby('video_id').author_id.nunique();all_grouped=rows.groupby('video_id').author_id.nunique()
    bad=grouped[grouped>1];later_conflict=all_grouped[all_grouped>1]
    good=train[~train.video_id.isin(bad.index)].drop_duplicates('video_id',keep='first')
    n=max(max_video,int(rows.video_id.max()))+1;authors=np.zeros(n,dtype=np.int64)
    authors[good.video_id.to_numpy()]=good.author_id.to_numpy()
    present=np.zeros(n,dtype=bool);present[good.video_id.to_numpy()]=True
    known=np.unique(authors[present]);aid=np.full(n,-1,dtype=np.int32)
    aid[present]=np.searchsorted(known,authors[present])
    # Raw zero is a regular author; no numeric placeholder assumptions are made.
    np.save(CACHE/'video_author_raw.npy',authors);np.save(CACHE/'video_author_index.npy',aid);np.save(CACHE/'author_raw_ids.npy',known)
    counts=np.bincount(aid[aid>=0],minlength=len(known))
    info=dict(rows=len(frame),valid_rows=len(rows),train_rows=len(train),mapped_videos=int((aid>=0).sum()),authors=len(known),author_zero_videos=int(((authors==0)&present).sum()),train_conflict_videos=bad.index.astype(int).tolist(),all_dates_conflict_videos=later_conflict.index.astype(int).tolist(),conflict_examples=rows[rows.video_id.isin(later_conflict.index)].head(100).to_dict('records'),missing_train_mapping_videos=np.flatnonzero(aid<0).tolist(),videos_per_author=quantiles(counts),authors_with_two_or_more_videos=int((counts>=2).sum()),authors_with_two_or_more_fraction=float((counts>=2).mean()),metadata_date_min=int(rows.date.min()),metadata_date_max=int(rows.date.max()),metadata_sha256=hashes(RAW/'item_daily_features.csv')['sha256'])
    dump(HERE/'author-mapping-audit.json',info)
    return aid,authors,info

def main():
    CACHE.mkdir(exist_ok=True)
    assert json.loads((HERE/'download-manifest.json').read_text())['archive']['md5']=='261550d472c48eff4990fb13c0e5bcf7'
    events,parse=parse_events();aid,author_raw,author_info=mapping(int(events['video'].max()))
    u,v,t=events['user'],events['video'],events['time']
    play,duration=events['play'],events['duration']
    valid=np.isfinite(play)&(play>=0)&np.isfinite(duration)&(duration>0)
    effective=valid&(play>=np.minimum(duration,7000))&(aid[v]>=0)
    positive=valid&(play>=duration)
    train=(t>=START)&(t<TRAIN_END)
    eligible=np.bincount(u[train&effective],minlength=int(u.max())+1)>=5
    warm=(np.bincount(v[train&positive],minlength=len(aid))>=5)&(aid>=0)
    first=np.full(len(aid),INF,dtype=np.int64);np.minimum.at(first,v,t)
    warm_ids=np.flatnonzero(warm).astype(np.int32)
    np.save(CACHE/'warm_video_ids.npy',warm_ids);np.save(CACHE/'video_first_seen.npy',first);np.save(CACHE/'eligible_users.npy',np.flatnonzero(eligible))
    # Adjacent event overlap is diagnostic evidence, not a declaration of timestamp semantics.
    same_user=u[1:]==u[:-1];different_time=t[1:]>t[:-1]
    pair=valid[:-1]&same_user&different_time
    gap=(t[1:]-t[:-1])/1e6
    overlap=pair&(play[:-1]>gap)
    sample=np.flatnonzero(overlap)[:20]
    temporal=dict(adjacent_pairs=int(pair.sum()),play_duration_exceeds_next_timestamp_gap=int(overlap.sum()),fraction=float(overlap.sum()/max(pair.sum(),1)),examples=[dict(user=int(u[i]),row=int(events['row'][i]),next_row=int(events['row'][i+1]),play_ms=float(play[i]),gap_ms=float(gap[i])) for i in sample],official_semantics='Official schema identifies an interaction timestamp; start/end feedback-availability semantics require source and empirical interpretation.',assumption_in_frozen_protocol='Strictly earlier logged interaction feedback is known; if exposure-start semantics are established, freeze a revised feedback-availability rule before GPU fitting.')
    dump(HERE/'temporal-feedback-audit.json',temporal)
    base=dict(time=time.time(),protocol_sha256=PROTOCOL_SHA,events=parse,authors=author_info,eligible_users=int(eligible.sum()),warm_videos=int(warm.sum()),effective_history_events=int(effective.sum()),positive_events=int(positive.sum()),temporal_feedback=temporal)
    dump(HERE/'data-audit-basic.json',base)
    status('basic_audit_complete',users=base['eligible_users'],warm_videos=base['warm_videos'],author_conflicts=len(author_info['all_dates_conflict_videos']),overlap_fraction=temporal['fraction'])
    from replay import build
    build(events,aid,author_raw,valid,effective,positive,eligible,warm_ids,first,base)

if __name__=='__main__':
    main()
