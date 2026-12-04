"""Exact active-room counts using checkpoint bits and sparse changed author IDs.

Readonly tables, per-call scratch only. No cache, random state or temporal cursor.
Both event boundaries are (checkpoint, query], matching searchsorted(right).
"""
import numpy as np

class Active:
    def __init__(self,corpus):
        from data import Active as ReferenceActive
        reference=ReferenceActive(corpus)
        self.corpus=corpus;self.a=reference.a
        self._initialize(corpus.n_items,self.a)

    @classmethod
    def from_arrays(cls,n_items,arrays):
        """Same implementation for independent boundary/count fixtures."""
        value=cls.__new__(cls);value.corpus=None;value.a=arrays
        value._initialize(n_items,arrays);return value

    def _initialize(self,n_items,arrays):
        self.n_items=int(n_items)
        a={k:np.asarray(v) for k,v in arrays.items()}
        self.bits=a['active_checkpoints'];self.origin,self.step=map(int,a['active_origin'])
        assert self.step>0 and self.bits.ndim==2 and self.bits.shape[1]*8>=self.n_items+1
        self.starts=a['room_start_t'];self.start_ids=a['room_start_i']
        self.ends=a['room_end_t'];self.end_ids=a['room_end_i']
        offsets=a['active_extra_offsets'];extra_i=a['active_extra_i'];extra_c=a['active_extra_count']
        assert len(offsets)==len(self.bits)+1 and offsets[0]==0 and offsets[-1]==len(extra_i)==len(extra_c)
        assert np.all(offsets[1:]>=offsets[:-1])
        assert len(self.starts)==len(self.start_ids) and len(self.ends)==len(self.end_ids)
        assert np.all(self.starts[1:]>=self.starts[:-1]) and np.all(self.ends[1:]>=self.ends[:-1])
        for ids in [self.start_ids,self.end_ids,extra_i]:
            if len(ids):assert ids.min()>=0 and ids.max()<=self.n_items
        if len(extra_c):assert extra_c.min()>=0 and extra_c.max()<=np.iinfo(np.int32).max
        self.extras=[]
        for lo,hi in zip(offsets[:-1],offsets[1:]):
            ids=extra_i[lo:hi];counts=extra_c[lo:hi]
            if len(ids)>1 and not np.all(ids[1:]>ids[:-1]):
                # Preserve NumPy assignment's last override for repeated IDs.
                order=np.argsort(ids,kind='stable');ordered=ids[order]
                keep=np.r_[ordered[1:]!=ordered[:-1],True]
                ids=ordered[keep];counts=counts[order][keep]
            self.extras.append((ids,counts))
        self.extras=tuple(self.extras)
        checkpoints=self.origin+np.arange(len(self.bits),dtype=np.int64)*self.step
        self.start_lo=np.searchsorted(self.starts,checkpoints,side='right')
        self.end_lo=np.searchsorted(self.ends,checkpoints,side='right')
        for values in [self.bits,self.starts,self.start_ids,self.ends,self.end_ids,self.start_lo,self.end_lo]:
            values.flags.writeable=False
        for ids,counts in self.extras:ids.flags.writeable=False;counts.flags.writeable=False

    def _patch(self,j,start_hi,end_hi,out):
        # The dense bool row is already initialized; only changed IDs need counts.
        extra_i,extra_c=self.extras[j]
        visible=extra_i>0
        out[extra_i[visible]-1]=extra_c[visible]>0
        start_ids=self.start_ids[self.start_lo[j]:start_hi]
        end_ids=self.end_ids[self.end_lo[j]:end_hi]
        if not len(start_ids) and not len(end_ids):return
        ids,inverse=np.unique(np.concatenate((start_ids,end_ids)),return_inverse=True)
        delta=np.bincount(inverse[:len(start_ids)],minlength=len(ids))-np.bincount(inverse[len(start_ids):],minlength=len(ids))
        packed=self.bits[j]
        counts=((packed[ids>>3]>>(ids&7))&1).astype(np.int32)
        if len(extra_i):
            pos=np.searchsorted(extra_i,ids);valid=pos<len(extra_i)
            matched=np.flatnonzero(valid)
            matched=matched[extra_i[pos[matched]]==ids[matched]]
            counts[matched]=extra_c[pos[matched]]
        # int32 addition preserves the original count representation.
        counts+=delta.astype(np.int32)
        assert np.all(counts>=0),'Negative changed-author room count'
        visible=ids>0
        out[ids[visible]-1]=counts[visible]>0

    def at(self,t):
        j=(int(t)-self.origin)//self.step
        assert 0<=j<len(self.bits),'Query outside checkpoint range'
        result=np.unpackbits(self.bits[j],bitorder='little',count=self.n_items+1).view(np.bool_)[1:].copy()
        self._patch(j,np.searchsorted(self.starts,t,side='right'),np.searchsorted(self.ends,t,side='right'),result)
        return result

    def many(self,times):
        times=np.asarray(times);assert times.ndim==1
        js=(times-self.origin)//self.step
        assert np.all((js>=0)&(js<len(self.bits))),'Query outside checkpoint range'
        starts=np.searchsorted(self.starts,times,side='right');ends=np.searchsorted(self.ends,times,side='right')
        result=np.empty((len(times),self.n_items),dtype=np.bool_)
        # Small blocks bound scratch memory and coarsen the large NumPy work.
        # unpackbits emits only0/1 bytes, so a bool view preserves every bit.
        for lo in range(0,len(times),32):
            hi=min(lo+32,len(times))
            unpacked=np.unpackbits(self.bits[js[lo:hi]],axis=1,bitorder='little',count=self.n_items+1)
            result[lo:hi]=unpacked.view(np.bool_)[:,1:]
        for row,(j,hi_s,hi_e) in enumerate(zip(js,starts,ends)):self._patch(j,hi_s,hi_e,result[row])
        return result
