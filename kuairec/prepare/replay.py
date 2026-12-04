"""Replay frozen author-routing protocol using bucket-before state."""
from collections import Counter,deque
import hashlib
import json
import time
import numpy as np
from audit import HERE,CACHE,START,TRAIN_END,VALID_END,TEST_END,INF,canonical_time,quantiles,status,hashes,dump

QDT=np.dtype([('user','<i4'),('time','<i8'),('target','<i4'),('arm','u1'),('split','u1'),('row','<i8'),('history_end','<i8'),('history_start','<i8'),('return_candidates','<i4'),('explore_candidates','<i4'),('author_count','<i4'),('author_last','<i8'),('recent50_return','u1'),('exposure_return','u1'),('cross_day','u1'),('cross_session','u1'),('author_distinct_videos','<i4')])

def choice(user,t,indices,events):
    by_video={}
    for i in indices:
        v=int(events['video'][i])
        if v not in by_video or events['row'][i]<events['row'][by_video[v]]:
            by_video[v]=int(i)
    def key(i):
        v=int(events['video'][i])
        raw=f'kuairec-author-arms-v1|{user}|{canonical_time(t)}|{v}'
        return hashlib.sha256(raw.encode()).digest(),v
    return min(by_video.values(),key=key),list(by_video.values())

def state_candidates(seen,counts,warm_ids,first,aid,t):
    candidate=(first[warm_ids]<t)&(~seen[warm_ids])
    familiar=counts[aid[warm_ids]]>0
    return candidate,candidate&familiar,candidate&~familiar

def build(events,aid,author_raw,valid,effective,positive,eligible,warm_ids,first,base):
    started=time.time();u,v,t=events['user'],events['video'],events['time']
    n_auth=int(aid.max())+1;n_video=len(aid)
    warm=np.zeros(n_video,dtype=bool);warm[warm_ids]=True
    effective_rows=np.flatnonzero(effective);np.save(CACHE/'effective_rows.npy',effective_rows)
    bounds=np.r_[0,np.flatnonzero(u[1:]!=u[:-1])+1,len(u)]
    blocks=[];buffer=[];cohorts={s:Counter() for s in ['train','valid','test']}
    users={s:{a:set() for a in ['R','E']} for s in cohorts}
    qhash,candhash,hist_hash=[hashlib.sha256() for _ in range(3)]
    label_counts=Counter();same_bucket_targets=Counter();support=np.zeros(n_video,dtype=np.int64)
    hist_offset=0
    for user_index,(lo,hi) in enumerate(zip(bounds[:-1],bounds[1:])):
        user=int(u[lo]);user_effective=int(effective[lo:hi].sum())
        if not eligible[user]:
            hist_offset+=user_effective;continue
        seen=np.zeros(n_video,dtype=bool);counts=np.zeros(n_auth,dtype=np.int32)
        last=np.full(n_auth,-1,dtype=np.int64);exposure_auth=np.zeros(n_auth,dtype=bool)
        author_session=np.full(n_auth,-1,dtype=np.int64);distinct=[set() for _ in range(n_auth)]
        recent=deque(maxlen=50);prefix=hashlib.sha256();hstart=hist_offset;hend=hist_offset
        b=np.r_[lo,lo+np.flatnonzero(t[lo+1:hi]!=t[lo:hi-1])+1,hi]
        session=0;previous=None
        for begin,end in zip(b[:-1],b[1:]):
            ts=int(t[begin]);bidx=np.arange(begin,end);bv=v[begin:end]
            if previous is not None and ts-previous>30*60*10**9:session+=1
            previous=ts
            split=0 if START<=ts<TRAIN_END else 1 if TRAIN_END<=ts<VALID_END else 2 if VALID_END<=ts<TEST_END else -1
            if split>=0:
                name=['train','valid','test'][split];c=cohorts[name]
                c['positive_events_eligible_users']+=int(positive[begin:end].sum())
                fresh=positive[begin:end]&~seen[bv]
                c['first_exposure_positive_events']+=int(fresh.sum())
                c['first_exposure_warm_positive_events']+=int((fresh&warm[bv]).sum())
                allowed=fresh&warm[bv]&(first[bv]<ts)
                options=bidx[allowed]
                if len(options):
                    index,unique=choice(user,ts,options,events);target=int(v[index]);a=int(aid[target])
                    candidate,r,e=state_candidates(seen,counts,warm_ids,first,aid,ts)
                    assert not np.any(r&e) and np.array_equal(r|e,candidate)
                    ti=int(np.searchsorted(warm_ids,target));assert candidate[ti] and not seen[target]
                    arm=int(counts[a]>0);label='R' if arm else 'E'
                    assert bool(r[ti])==bool(arm)
                    c['requests']+=1;c[label]+=1;users[name][label].add(user)
                    c['discarded_same_bucket_distinct_targets']+=len(unique)-1
                    c['duplicate_positive_video_rows_in_bucket']+=len(options)-len(unique)
                    if len(unique)>1:same_bucket_targets[name]+=1
                    for j in unique:c['pre_hash_R' if counts[aid[v[j]]]>0 else 'pre_hash_E']+=1
                    recent_set={x[1] for x in recent};r50=int(a in recent_set);rall=int(exposure_auth[a])
                    c['full_vs_recent50_disagree']+=int(bool(arm)!=bool(r50))
                    c['effective_vs_all_exposure_disagree']+=int(bool(arm)!=bool(rall))
                    day=int(arm and (last[a]+8*3600*10**9)//(86400*10**9)<(ts+8*3600*10**9)//(86400*10**9))
                    cross_session=int(arm and author_session[a]!=session)
                    c['R_cross_day']+=day;c['R_cross_session']+=cross_session
                    row=(user,ts,target,arm,split,int(events['row'][index]),hend,hstart,int(r.sum()),int(e.sum()),int(counts[a]),int(last[a]),r50,rall,day,cross_session,len(distinct[a]))
                    buffer.append(row)
                    if split==0:support[target]+=1
                    qhash.update(np.array([user,ts,target,int(events['row'][index])],dtype='<i8').tobytes())
                    candhash.update(np.packbits(candidate).tobytes());candhash.update(np.packbits(r).tobytes())
                    hist_hash.update(prefix.digest());hist_hash.update(np.asarray(list(recent),dtype='<i8').tobytes())
                    if len(buffer)>=50000:
                        blocks.append(np.array(buffer,dtype=QDT));buffer=[]
            # All feedback in the bucket becomes visible together after its query.
            seen[bv]=True
            mapped=aid[bv];exposure_auth[mapped[mapped>=0]]=True
            for j in bidx[effective[begin:end]]:
                vid=int(v[j]);a=int(aid[vid]);counts[a]+=1;last[a]=ts;author_session[a]=session
                distinct[a].add(vid);recent.append((vid,a));hend+=1
            prefix.update(events[begin:end].tobytes())
        assert hend==hist_offset+user_effective
        hist_offset+=user_effective
        if user_index%100==0:status('causal_replay',users=user_index+1,queries=sum(x['requests'] for x in cohorts.values()),elapsed=time.time()-started)
    if buffer:blocks.append(np.array(buffer,dtype=QDT))
    queries=np.concatenate(blocks) if blocks else np.empty(0,dtype=QDT)
    np.save(CACHE/'queries.npy',queries);np.save(CACHE/'train_target_support.npy',support)
    train_input=effective&(t>=START)&(t<TRAIN_END)
    np.save(CACHE/'input_video_ids.npy',np.unique(v[train_input]));np.save(CACHE/'input_author_indices.npy',np.unique(aid[v[train_input]]))
    summary={}
    for split,name in enumerate(['train','valid','test']):
        q=queries[queries['split']==split];c=cohorts[name]
        in_split=(t>=([START,TRAIN_END,VALID_END][split]))&(t<([TRAIN_END,VALID_END,TEST_END][split]))
        summary[name]=dict(c,all_positive_events=int((in_split&positive).sum()),users=int(len(np.unique(q['user']))),return_users=len(users[name]['R']),explore_users=len(users[name]['E']),return_fraction=c['R']/max(c['requests'],1),return_candidate_quantiles=quantiles(q['return_candidates']),explore_candidate_quantiles=quantiles(q['explore_candidates']),zero_return_candidates=int((q['return_candidates']==0).sum()),zero_explore_candidates=int((q['explore_candidates']==0).sum()),history_length_quantiles=quantiles(q['history_end']-q['history_start']),same_bucket_multi_target_buckets=same_bucket_targets[name])
    support_groups={}
    for label,mask in [('0',support==0),('1',support==1),('2-4',(support>=2)&(support<=4)),('5+',support>=5)]:
        ids=warm_ids[mask[warm_ids]];valid_q=queries[queries['split']==1]
        support_groups[label]=dict(videos=len(ids),authors_present_among_videos=len(np.unique(aid[ids])),valid_targets=int(np.isin(valid_q['target'],ids).sum()))
    author_support=np.bincount(aid[warm_ids],weights=support[warm_ids],minlength=n_auth).astype(np.int64)
    catalog_authors=np.unique(aid[warm_ids]);author_groups={}
    for label,mask in [('0',author_support==0),('1',author_support==1),('2-4',(author_support>=2)&(author_support<=4)),('5+',author_support>=5)]:
        group=catalog_authors[mask[catalog_authors]];vq=queries[queries['split']==1]
        author_groups[label]=dict(authors=len(group),valid_targets=int(np.isin(aid[vq['target']],group).sum()))
    failures=[]
    if base['events']['counts']['time_string_mismatch']:failures.append('timestamp/time string mismatch requires interpretation')
    if base['authors']['all_dates_conflict_videos']:failures.append('conflicting video-author identity')
    for label in ['return','explore']:
        count=summary['valid'].get('R' if label=='return' else 'E',0)
        if count<500 or summary['valid'][label+'_users']<100:failures.append(f'VALID {label} below500requests/100users')
    cache_files={p.name:hashes(p) for p in CACHE.glob('*.npy')}
    manifest=dict(time=time.time(),protocol_sha256=base['protocol_sha256'],raw=json.loads((HERE/'download-manifest.json').read_text()),cache=cache_files,timestamp=base['events']['timestamp_unit'],canonical_timestamp=base['events']['canonical_timestamp'],query_hash=qhash.hexdigest(),candidate_partition_hash=candhash.hexdigest(),prefix_history_hash=hist_hash.hexdigest(),author_mapping_hash=hashes(CACHE/'video_author_index.npy')['sha256'],test_policy='aggregate coverage only; no model scores',units='time int64 ns; duration float64 ms')
    dump(HERE/'data-manifest.json',manifest)
    result=dict(**base,split=summary,train_support=support_groups,train_author_support=author_groups,query_count=len(queries),feasibility=dict(status='needs_protocol_revision' if failures else 'CPU_definition_checks_passed_pending_independent_review',failures=failures,model_training_allowed=False),strict_history='Queries use bucket-before state. Every exposure updates seen after scoring; effective events update author history after scoring.',raw_records_readonly=True,elapsed_replay=time.time()-started)
    dump(HERE/'data-audit.json',result)
    status('audit_complete',feasibility=result['feasibility'],split={k:{j:v.get(j,0) for j in ['requests','users','R','E','return_fraction']} for k,v in summary.items()})
