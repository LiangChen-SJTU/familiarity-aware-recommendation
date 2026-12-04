"""Full released streamer task. Reconstruct the unpublished active-negative step explicitly."""
from pathlib import Path
import argparse,hashlib,json,time
import numpy as np,pandas as pd

def dump(p,x):
 p=Path(p);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8');tmp.replace(p)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def field(columns,choices):
 return next(c for c in choices if c in columns)
def build(raw,out,k=10000,seed=20261031):
 out.mkdir(parents=True,exist_ok=True);start=time.time()
 def progress(phase,**kw):dump(out/'progress.json',dict(time=time.time(),phase=phase,elapsed_seconds=time.time()-start,**kw))
 progress('read full click tables')
 cols=pd.read_csv(raw/'click.csv',nrows=0).columns;author=field(cols,['streamer_id','author_id'])
 df=pd.read_csv(raw/'click.csv',usecols=['user_id',author,'timestamp'],dtype='int64').rename(columns={author:'raw_item','user_id':'raw_user','timestamp':'time'})
 df['raw_row']=np.arange(len(df));ucols=pd.read_csv(raw/'user.csv',nrows=0).columns;acol=pd.read_csv(raw/'streamer.csv',nrows=0).columns
 users=np.sort(pd.read_csv(raw/'user.csv',usecols=['user_id']).user_id.unique());an=field(acol,['streamer_id','author_id']);authors=np.sort(pd.read_csv(raw/'streamer.csv',usecols=[an])[an].unique())
 assert np.isin(df.raw_user,users).all() and np.isin(df.raw_item,authors).all()
 df['u']=np.searchsorted(users,df.raw_user).astype('int32');df['i']=(np.searchsorted(authors,df.raw_item)+1).astype('int32')
 # Reproduce the public script's user/time sort followed by per-user quicksort.
 df=df.sort_values(['u','time']).reset_index(drop=True)
 order=np.concatenate([g.index.to_numpy()[np.argsort(g.time.to_numpy(),kind='quicksort')] for _,g in df.groupby('u',sort=True)])
 df=df.iloc[order].reset_index(drop=True);u=df.u.to_numpy();items=df.i.to_numpy();times=df.time.to_numpy();N=len(df);U=len(users);A=len(authors)
 user_counts=np.bincount(u,minlength=U);offsets=np.r_[0,np.cumsum(user_counts)];pos=(np.arange(N)-offsets[u]).astype('int32');split=np.zeros(N,dtype='uint8')
 split[pos==user_counts[u]-2]=1;split[pos==user_counts[u]-1]=2
 ret=df.duplicated(['u','i']).to_numpy();dup=int(df.duplicated(['u','i','time']).sum());tie=int(df.duplicated(['u','time'],keep=False).sum())
 for name,value in dict(users=users,authors=authors,u=u,i=items,time=times,raw_row=df.raw_row.to_numpy(),position=pos,offsets=offsets,split=split,is_return=ret).items():np.save(out/(name+'.npy'),value)
 del df
 progress('read full room intervals',events=N,users=U,authors=A)
 rcols=pd.read_csv(raw/'room.csv',nrows=0).columns;ra=field(rcols,['streamer_id','author_id']);chunks=[];unknown=0;invalid=0;room_rows=0
 for c in pd.read_csv(raw/'room.csv',usecols=[ra,'start_timestamp','end_timestamp'],dtype='int64',chunksize=500000):
  room_rows+=len(c);ref=np.searchsorted(authors,c[ra]);known=(ref<A)&(authors[np.minimum(ref,A-1)]==c[ra].to_numpy());valid=c.end_timestamp.to_numpy()>c.start_timestamp.to_numpy();unknown+=int((~known).sum());invalid+=int((~valid).sum());ok=known&valid
  chunks.append((ref[ok].astype('int32')+1,c.start_timestamp.to_numpy()[ok],c.end_timestamp.to_numpy()[ok]))
 ai=np.concatenate([x[0] for x in chunks]);starts=np.concatenate([x[1] for x in chunks]);ends=np.concatenate([x[2] for x in chunks]);del chunks
 # Audit the positive against every applicable room interval, including TRAIN.
 ix=np.lexsort((starts,ai));room_keys=np.rec.fromarrays([ai[ix],starts[ix]],names='item,time')
 max_end=pd.Series(ends[ix]).groupby(ai[ix],sort=False).cummax().to_numpy()
 query_keys=np.rec.fromarrays([items,times],names='item,time');ref=np.searchsorted(room_keys,query_keys,side='right')-1;safe=np.maximum(ref,0)
 positive_active=(ref>=0)&(room_keys['item'][safe]==items)&(max_end[safe]>times)
 np.save(out/'positive_active.npy',positive_active);inactive_counts={s:int(np.sum((split==v)&~positive_active)) for s,v in [('train',0),('valid',1),('test',2)]}
 del room_keys,max_end,query_keys,ref,safe,positive_active
 ix=np.argsort(starts,kind='stable');start_t=starts[ix];start_i=ai[ix];ix=np.argsort(ends,kind='stable');end_t=ends[ix];end_i=ai[ix]
 for name,value in dict(room_start_t=start_t,room_start_i=start_i,room_end_t=end_t,room_end_i=end_i).items():np.save(out/(name+'.npy'),value)
 del ai,starts,ends
 # Exact arbitrary-time supports: packed5-minute checkpoints plus room-event deltas.
 # Multiplicities>1 are stored sparsely, preserving overlapping sessions exactly.
 origin=int(times.min()//300000*300000);steps=int((times.max()-origin)//300000)+1
 bits=np.lib.format.open_memmap(out/'active_checkpoints.npy',mode='w+',dtype='uint8',shape=(steps,(A+8)//8))
 counts=np.zeros(A+1,dtype='int32');sp=ep=0;extra_i=[];extra_c=[];extra_offsets=[0]
 for j in range(steps):
  t=origin+j*300000;ss=int(np.searchsorted(start_t,t,side='right'));ee=int(np.searchsorted(end_t,t,side='right'));np.add.at(counts,start_i[sp:ss],1);np.add.at(counts,end_i[ep:ee],-1);sp=ss;ep=ee
  assert counts.min()>=0
  bits[j]=np.packbits(counts>0,bitorder='little');ii=np.flatnonzero(counts>1);extra_i.append(ii.astype('int32'));extra_c.append(counts[ii]);extra_offsets.append(extra_offsets[-1]+len(ii))
 bits.flush()
 for name,value in dict(active_origin=np.array([origin,300000]),active_extra_i=np.concatenate(extra_i),active_extra_count=np.concatenate(extra_c),active_extra_offsets=np.array(extra_offsets)).items():np.save(out/(name+'.npy'),value)
 eval_ix=np.flatnonzero((split>0)&(pos>0));chron=eval_ix[np.argsort(times[eval_ix],kind='stable')];where=np.full(N,-1,dtype='int32');where[eval_ix]=np.arange(len(eval_ix))
 np.save(out/'eval_indices.npy',eval_ix);np.save(out/'eval_row.npy',where)
 candidates=np.lib.format.open_memmap(out/'eval_candidates.npy',mode='w+',dtype='int32',shape=(len(eval_ix),k+1));candidates[:]=0
 available=np.zeros(A+1,dtype='int32');a=b=0;bad=[];sizes=[];sampled_return_neg=[]
 progress('frozen active negatives',queries=len(chron))
 for q,event in enumerate(chron):
  t=times[event];aa=int(np.searchsorted(start_t,t,side='right'));bb=int(np.searchsorted(end_t,t,side='right'))
  np.add.at(available,start_i[a:aa],1);np.add.at(available,end_i[b:bb],-1);a=aa;b=bb
  target=items[event];active=np.flatnonzero(available>0);sizes.append(len(active));row=where[event]
  if available[target]<=0:bad.append(dict(event=int(event),user=int(u[event]),item=int(target),time=int(t)));continue
  pool=active[active!=target];rng=np.random.default_rng(np.random.SeedSequence([seed,int(u[event]),int(split[event])]))
  neg=rng.choice(pool,size=min(k,len(pool)),replace=False);candidates[row,0]=target;candidates[row,1:len(neg)+1]=neg
  history=items[offsets[u[event]]:event];sampled_return_neg.append(int(np.isin(neg,np.unique(history)).sum()))
  if (q+1)%1000==0:progress('frozen active negatives',completed=q+1,total=len(chron),target_inactive=len(bad))
 candidates.flush();assert np.min(available)>=0
 metrics={}
 for label,s in [('train',0),('valid',1),('test',2)]:
  ii=np.flatnonzero(split==s);metrics[label]=dict(events=len(ii),users=int(len(np.unique(u[ii]))),sequence_eligible=int(np.sum(pos[ii]>0)),return_fraction=float(ret[ii].mean()),first_time=int(times[ii].min()),last_time=int(times[ii].max()))
 same_time_splits=int(sum(times[offsets[v+1]-1]==times[offsets[v+1]-2] for v in range(U) if user_counts[v]>=2))
 manifest=dict(complete=True,qualified=len(bad)==0,time=time.time(),protocol='kuailive-streamer-loo-reconstructed-candidates-v1',all_users=True,all_click_rows=True,raw_files={n:dict(sha256=sha(raw/n)) for n in ['click.csv','room.csv','user.csv','streamer.csv']},events=N,users=U,authors=A,room_rows=room_rows,unknown_room_authors=unknown,invalid_room_intervals=invalid,splits=metrics,duplicate_user_item_time=dup,same_user_timestamp_events=tie,valid_test_same_timestamp_users=same_time_splits,target_inactive=bad,candidate_count_quantiles={str(q):float(np.quantile(sizes,q)) for q in [0,.5,.9,1]},mean_seen_negative_count=float(np.mean(sampled_return_neg)) if sampled_return_neg else None,public_script_alias={author:'author_id'},candidate_rule='uniform distinct active streamers except current target; history remains eligible; all available if fewer than10000, pad0 masked; positive at column0',differences=['unpublished negative sampler reconstructed','streamer_id aliased to author_id','bijective IDs reserve0 padding','sequence positions use original row identity to avoid many-to-many duplicate merge'],metric='native ReChorus pessimistic ties; one test target per user; overall NDCG20',files={p.name:sha(p) for p in sorted(out.glob('*.npy'))},elapsed_seconds=time.time()-start)
 manifest['inactive_positives_by_split']=inactive_counts;manifest['routed_qualified']=sum(inactive_counts.values())==0;manifest['active_checkpoint_rule']='5min exact multiplicity snapshots plus all start/end deltas; no time rounding of queries'
 dump(out/'manifest.json',manifest);progress('complete' if not bad else 'candidate target audit requires review',qualified=not bad);print(json.dumps({k:v for k,v in manifest.items() if k not in ['files','raw_files','target_inactive']}))

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--raw',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();build(a.raw,a.out)
