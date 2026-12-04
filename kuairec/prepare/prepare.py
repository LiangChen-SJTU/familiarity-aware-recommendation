"""Compact exact-prefix lookup arrays shared by all seeds and model arms."""
import time
import numpy as np
from audit import CACHE,HERE,TRAIN_END,START,INF,hashes,dump,status

def main():
    e=np.load(CACHE/'events.npy',mmap_mode='r');q=np.load(CACHE/'queries.npy',mmap_mode='r')
    aid=np.load(CACHE/'video_author_index.npy');warm=np.load(CACHE/'warm_video_ids.npy');eff=np.load(CACHE/'effective_rows.npy')
    n_user=int(e['user'].max())+1;n_author=int(aid.max())+1
    times=np.unique(e['time']);tid=np.searchsorted(times,e['time']);qt=np.searchsorted(times,q['time'])
    np.save(CACHE/'times.npy',times);np.save(CACHE/'query_time_index.npy',qt.astype(np.int32))
    vmap=np.ones(len(aid),dtype=np.int32);input_v=np.load(CACHE/'input_video_ids.npy');vmap[input_v]=np.arange(len(input_v),dtype=np.int32)+3
    amap=np.ones(n_author,dtype=np.int32);input_a=np.load(CACHE/'input_author_indices.npy');amap[input_a]=np.arange(len(input_a),dtype=np.int32)+3
    np.save(CACHE/'history_video_tokens.npy',vmap[e['video'][eff]])
    np.save(CACHE/'history_author_tokens.npy',amap[aid[e['video'][eff]]])
    np.save(CACHE/'catalog_video_tokens.npy',vmap[warm]);np.save(CACHE/'catalog_author_tokens.npy',amap[aid[warm]])
    # No observed exposure before the query is encoded by a sentinel after all timestamps.
    first=np.full((n_user,len(warm)),len(times),dtype=np.int32)
    catmap=np.full(len(aid),-1,dtype=np.int32);catmap[warm]=np.arange(len(warm))
    for start in range(0,len(e),250000):
        x=e[start:start+250000];j=catmap[x['video']];ok=j>=0
        np.minimum.at(first,(x['user'][ok],j[ok]),tid[start:start+len(x)][ok])
    np.save(CACHE/'user_video_first_time.npy',first);del first
    author_first=np.full((n_user,n_author),len(times),dtype=np.int32)
    for start in range(0,len(e),250000):
        x=e[start:start+250000];a=aid[x['video']];ok=a>=0
        np.minimum.at(author_first,(x['user'][ok],a[ok]),tid[start:start+len(x)][ok])
    np.save(CACHE/'user_author_first_exposure.npy',author_first);del author_first
    pair=e['user'][eff].astype(np.int64)*n_author+aid[e['video'][eff]]
    assert n_user*n_author*len(times)<np.iinfo(np.int64).max
    keys=np.sort(pair*len(times)+tid[eff]);np.save(CACHE/'effective_pair_time_keys.npy',keys)
    starts=np.searchsorted(keys,np.arange(n_user*n_author,dtype=np.int64)*len(times)).astype(np.int32).reshape(n_user,n_author)
    np.save(CACHE/'pair_start_offsets.npy',starts)
    np.save(CACHE/'catalog_first_time.npy',np.searchsorted(times,np.load(CACHE/'video_first_seen.npy')[warm]).astype(np.int32))
    np.save(CACHE/'query_target_index.npy',catmap[q['target']])
    for split,name in enumerate(['train','valid','test']):
        np.save(CACHE/(name+'_query_ids.npy'),np.flatnonzero(q['split']==split))
    positive=np.isfinite(e['play'])&np.isfinite(e['duration'])&(e['duration']>0)&(e['play']>=e['duration'])&(e['time']>=START)&(e['time']<TRAIN_END)
    frequencies=np.bincount(e['video'][positive],minlength=len(aid));np.save(CACHE/'train_video_positive_counts.npy',frequencies)
    row_order=np.argsort(e['row']);at=np.searchsorted(e['row'][row_order],q['row']);query_duration=e['duration'][row_order[at]]
    assert np.array_equal(e['row'][row_order[at]],q['row'])
    np.save(CACHE/'query_target_duration_ms.npy',query_duration)
    slices=dict(long_tail_threshold_P50=float(np.median(frequencies[warm])),long_tail_rule='TRAIN positive event frequency <= median over frozen warm catalog',duration_quartiles_ms=np.quantile(query_duration[q['split']==0],[.25,.5,.75]).tolist(),duration_rule='TRAIN query target durations only; metrics/slices, never scoring inputs')
    dump(HERE/'slice-definition.json',slices)
    manifest=dict(time=time.time(),users=n_user,authors=n_author,times=len(times),input_video_vocabulary=len(input_v)+3,input_author_vocabulary=len(input_a)+3,catalog=len(warm),queries=len(q),pad=0,unknown=1,bos=2,cache_files={p.name:hashes(p) for p in CACHE.glob('*.npy')})
    reference=__import__('json').loads((HERE.parent/'input_manifest.json').read_bytes())
    assert all(manifest[k]==v for k,v in reference.items() if k!='time'), 'Rebuilt arrays differ from the published protocol'
    (HERE/'tensor-manifest.json').write_bytes((HERE.parent/'input_manifest.json').read_bytes());status('tensor_cache_ready',users=n_user,catalog=len(warm),queries=len(q))

if __name__=='__main__':main()
