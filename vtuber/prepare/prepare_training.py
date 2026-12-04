"""Deterministic whole-user cohorts and hash-bound native sequence assets."""
from pathlib import Path
import hashlib, json, shutil, sys, time
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'deps'))
import duckdb
import numpy as np
BASE=ROOT/'chats_live'/'adapter'
SOURCE=ROOT.parent
OUT=ROOT/'training'

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
    return h.hexdigest()

def dump(p,x):
    Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')

def progress(stage,**extra):
    v=dict(time=time.time(),stage=stage,**extra)
    dump(OUT/'status.json',v);print(json.dumps(v),flush=True)

def make_assets(c,ranked,count,name):
    began=time.monotonic();folder=OUT/name;assets=folder/'assets';cache=folder/'cache'
    assets.mkdir(parents=True,exist_ok=True);cache.mkdir(exist_ok=True)
    selected=ranked.iloc[:count].copy();selected['new_user_id']=np.arange(count,dtype=np.int32)
    c.register('selected_users',selected)
    events=c.execute('''SELECT s.new_user_id AS u,e.* FROM events e
        JOIN selected_users s USING(user_id) ORDER BY s.new_user_id,timestamp_ms,item_id,event_id''').fetchdf()
    n=len(events);u=events.u.to_numpy(np.int32);i=events.item_id.to_numpy(np.int32)
    ts=events.timestamp_ms.to_numpy(np.int64);original_split=events.split.map({'train':0,'valid':1,'test':2}).to_numpy(np.int8)
    n_items=int(c.execute('SELECT max(item_id) FROM items').fetchone()[0])
    offsets=np.r_[0,np.cumsum(np.bincount(u,minlength=count))].astype(np.int64)
    position=np.arange(n,dtype=np.int64)-offsets[u]
    ends=np.empty(n,np.int64);repeat=np.zeros(n,bool);window_repeat=np.zeros(n,bool)
    for a,z in zip(offsets[:-1],offsets[1:]):
        times=ts[a:z];ends[a:z]=a+np.searchsorted(times,times,side='left')
        last={}
        for e in range(a,z):
            item=int(i[e]);old=last.get(item)
            if old is not None and ts[old]<ts[e]:
                repeat[e]=True;window_repeat[e]=old>=max(int(a),int(ends[e])-50)
            # One user-video event and simultaneous distinct items: the strict
            # timestamp check protects tied groups from becoming prior history.
            last[item]=e
    assert np.array_equal(repeat,events.is_repeat.to_numpy(bool))
    assert np.array_equal(ends-offsets[u],events.history_count.to_numpy(np.int64))
    train_counts=np.bincount(i[original_split==0],minlength=n_items+1)
    warm=train_counts>=3;warm[0]=False
    split=original_split.copy();split[~warm[i]]=3
    pop=np.bincount(i[(split==0)],minlength=n_items+1)
    av=c.execute('SELECT * FROM availability ORDER BY start_ms,item_id').fetchdf()
    av=av.loc[warm[av.item_id.to_numpy(np.int64)]]
    start_order=np.argsort(av.start_ms.to_numpy(),kind='stable');end_order=np.argsort(av.end_ms.to_numpy(),kind='stable')
    start_t=av.start_ms.to_numpy(np.int64)[start_order];start_i=av.item_id.to_numpy(np.int32)[start_order]
    end_t=av.end_ms.to_numpy(np.int64)[end_order];end_i=av.item_id.to_numpy(np.int32)[end_order]
    step=60000;origin=int(ts.min()//step*step);ticks=np.arange(origin,int(ts.max())+step,step,dtype=np.int64)
    active=np.zeros((len(ticks),n_items+1),bool)
    interval_bank={}
    active_target=np.zeros(n,bool)
    for item,part in av.groupby('item_id'):
        item=int(item);starts=np.sort(part.start_ms.to_numpy(np.int64));stops=np.sort(part.end_ms.to_numpy(np.int64))
        interval_bank[item]=(starts,stops)
        assert len(starts)==len(stops) and np.all(stops>starts) and np.all(starts[1:]>=stops[:-1])
        active[:,item]=np.searchsorted(starts,ticks,'right')>np.searchsorted(stops,ticks,'right')
        rows=np.flatnonzero(i==item)
        active_target[rows]=np.searchsorted(starts,ts[rows],'right')>np.searchsorted(stops,ts[rows],'right')
    eligible=np.flatnonzero((split<3)&(ends>offsets[u]))
    assert active_target[eligible].all()
    arrays=dict(u=u,i=i,time=ts,position=position,offsets=offsets,split=split,is_return=repeat,
        active_origin=np.array([origin,step],np.int64),active_checkpoints=np.packbits(active,axis=1,bitorder='little'),
        active_extra_i=np.empty(0,np.int32),active_extra_count=np.empty(0,np.int32),active_extra_offsets=np.zeros(len(ticks)+1,np.int64),
        room_start_t=start_t,room_start_i=start_i,room_end_t=end_t,room_end_i=end_i)
    del active
    sys.path.insert(0,str(SOURCE))
    from sparse_active import Active
    lookup=Active.from_arrays(n_items,arrays)
    # Freeze the complete active catalogue: <= 202 candidates in this month,
    # hence the same up-to-10000 active-negative rule includes every item.
    ev=np.flatnonzero(((split==1)|(split==2))&(ends>offsets[u]))
    times,inverse=np.unique(ts[ev],return_inverse=True)
    direct=np.zeros((len(times),n_items),bool)
    for item,(starts,stops) in interval_bank.items():
        direct[:,item-1]=np.searchsorted(starts,times,'right')>np.searchsorted(stops,times,'right')
    counts=direct.sum(1);width=int(counts.max());assert width<=10001
    matrix=np.zeros((len(times),width),np.int32)
    for row,mask in enumerate(direct):
        ids=np.flatnonzero(mask)+1;matrix[row,:len(ids)]=ids
    candidates=matrix[inverse].copy()
    for row,e in enumerate(ev):
        positions=np.flatnonzero(candidates[row]==i[e]);assert len(positions)==1
        k=int(positions[0]);candidates[row,0],candidates[row,k]=candidates[row,k],candidates[row,0]
    # Independent interval lookup against native checkpoint algorithm, including
    # exact starts/ends and all evaluation timestamps in bounded chunks.
    boundary=np.unique(np.r_[start_t,end_t]);boundary=boundary[(boundary>=origin)&(boundary<=ts.max())]
    check_times=np.unique(np.r_[times,boundary,boundary-1]);check_times=check_times[(check_times>=origin)&(check_times<=ts.max())]
    for lo in range(0,len(check_times),4096):
        batch=check_times[lo:lo+4096];got=lookup.many(batch)
        expected=np.zeros_like(got)
        for item,(starts,stops) in interval_bank.items():
            expected[:,item-1]=np.searchsorted(starts,batch,'right')>np.searchsorted(stops,batch,'right')
        assert np.array_equal(got,expected),'Active boundary mismatch'
    eval_row=np.full(n,-1,np.int64);eval_row[ev]=np.arange(len(ev))
    arrays.update(eval_row=eval_row,eval_candidates=candidates,source_event_id=events.event_id.to_numpy(np.int64),
        source_user_id=selected.user_id.to_numpy(np.int64),original_split=original_split,train_item_eligible=warm)
    groups={}
    for label,code in [('train',0),('valid',1),('test',2)]:
        ix=np.flatnonzero((split==code)&(ends>offsets[u]));rep=int(repeat[ix].sum())
        groups[label]=dict(events=len(ix),users=int(len(np.unique(u[ix]))),return_events=rep,explore_events=len(ix)-rep,
            return_fraction=rep/len(ix),cold_item_targets_excluded=int(((original_split==code)&~warm[i]).sum()))
    for user in range(count):
        a,z=offsets[user:user+2]
        train_times=ts[a:z][original_split[a:z]==0];valid_times=ts[a:z][original_split[a:z]==1];test_times=ts[a:z][original_split[a:z]==2]
        assert len(train_times)>=5 and len(valid_times)>=1 and len(test_times)>=1
        assert train_times.max()<valid_times.min() and valid_times.max()<test_times.min()
    for key,value in arrays.items():np.save(assets/(key+'.npy'),value)
    selected.to_parquet(assets/'user_selection.parquet',index=False)
    shutil.copy2(BASE/'items.parquet',assets/'items.parquet')
    c.register('selected_av',av);c.execute(f"COPY selected_av TO '{(assets/'availability.parquet').as_posix()}' (FORMAT PARQUET,COMPRESSION ZSTD)")
    manifest=dict(complete=True,qualified=True,dataset='VTuber 1B June 2022 verified-live chat participation',
        users=count,authors=n_items,train_eligible_authors=int(warm.sum()),observed_authors=int(len(np.unique(i))),events=n,
        month='2022-06 UTC',history='last 50 strictly earlier participation events; full selected-user history retained',
        repeat='complete strictly earlier June prefix',event='one user-video event at first in-live message',
        split='last distinct timestamp group TEST; penultimate VALID; earlier TRAIN',
        eligibility='users have >=5 TRAIN events; channels have >=3 TRAIN events inside this selected cohort',
        excluded_targets='cold-channel targets get split=3 but remain in observed histories',
        sampling='ascending SHA256(42:original_author_hash); whole-user prefix; independent of target IDs and repeat labels',
        source_manifest_sha256=sha(BASE/'manifest.json'),source_events_sha256=sha(BASE/'events.parquet'),
        candidates='target first, then every other active warm channel; zero padding; no duplicate negatives',
        active='verified intervals, start <= timestamp < end; merged overlaps per channel',
        user_id='zero-based; item IDs one-based; zero item is padding',groups=groups,
        candidate_counts=dict(min=int(counts.min()),median=float(np.median(counts[inverse])),p90=float(np.quantile(counts[inverse],.9)),max=width),
        files={p.name:sha(p) for p in sorted(assets.glob('*.npy'))})
    dump(assets/'manifest.json',manifest)
    cached=dict(ends=ends,strict_repeat=repeat,window_repeat=window_repeat,popularity=pop)
    for key,value in cached.items():np.save(cache/(key+'.npy'),value)
    dump(cache/'ready.json',dict(complete=True,manifest_sha256=sha(assets/'manifest.json'),
        files={p.name:sha(p) for p in sorted(cache.glob('*.npy'))},groups=groups,
        interface='sequence/independent-expert inputs; collaborative neighbor features are separate'))
    result=dict(name=name,path=str(folder),users=count,events=n,observed_authors=manifest['observed_authors'],
        train_eligible_authors=int(warm.sum()),groups=groups,candidate_counts=manifest['candidate_counts'],
        checks=dict(complete_user_histories=True,strict_repeat_matches_parent=True,strict_split=True,
            eligible_targets_active=int(len(eligible)),all_eval_and_boundary_queries_checked=int(len(check_times)),
            candidates_frozen=True,train_only_warm_filter=True),
        assets_sha256=sha(assets/'manifest.json'),cache_sha256=sha(cache/'ready.json'),
        bytes=sum(p.stat().st_size for p in folder.rglob('*') if p.is_file()),seconds=time.monotonic()-began)
    dump(folder/'summary.json',result);progress('cohort_complete',**result)
    c.unregister('selected_users');c.unregister('selected_av')
    return result

def main():
    OUT.mkdir(exist_ok=True);progress('selecting_users')
    c=duckdb.connect();c.execute('SET threads=2');c.execute("SET memory_limit='1500MB'")
    for key in ['events','users','items','availability']:c.read_parquet(str(BASE/(key+'.parquet'))).create_view(key)
    ranked=c.execute('''SELECT u.user_id,u.uid,count(*) events,
        count(*) FILTER(WHERE split='train') train_events,sha256('42:'||u.uid) selection_hash
        FROM events e JOIN users u USING(user_id) GROUP BY u.user_id,u.uid
        HAVING train_events>=5 ORDER BY selection_hash,u.user_id''').fetchdf()
    make_assets(c,ranked,23772,'users-23772-s42')
    c.close()

if __name__=='__main__':main()
