"""Materialize the unchanged official split and every native supervised prefix."""
from pathlib import Path
import hashlib,json,pickle,sys,time
import numpy as np
import torch

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(2**20),b''):h.update(block)
    return h.hexdigest()

def main():
    root=Path(sys.argv[1]);out=root/'dual-assets-v1';out.mkdir(exist_ok=True)
    sys.path.insert(0,str(root/'upstream'))
    from arguments import arg_parse
    from data import load_data, get_dataloaders
    sys.argv=['prepare','--device','cpu','--dataset',str(root/'dataset'),'--cache_dir',str(root/'cache-official'),'--model_path',str(root/'checkpoints')]
    args=arg_parse();args.device=torch.device('cpu');torch.set_num_threads(4)
    receipt={'cache_binding':{'dataset_sha256':'11d3bdb49683f651eb6b0ba806bf317db68646efc0c7de2d02d750201fd8ef69','source_commit':'27eaf33d258d1c1ea2d6da1da81a5360e8c8ce6b'}}
    assert sha(root/'dataset/100k.csv')==receipt['cache_binding']['dataset_sha256']
    df=load_data(args)
    (root/'cache-official').mkdir(exist_ok=True)
    get_dataloaders(df,args)
    np.save(out/'available.npy',args.av_tens.numpy().astype(np.int32))
    result={'source_commit':receipt['cache_binding']['source_commit'],'dataset_sha256':receipt['cache_binding']['dataset_sha256'],
            'items':int(df.streamer.max()),'users':int(df.user.max())+1,'window':16,'max_available':int(args.max_avail),'splits':{}}
    del df
    for split,name in [('train','100k_tr.p'),('valid','100k_val.p'),('test','100k_te.p')]:
        path=root/'cache-official'/name
        dataset=pickle.load(path.open('rb'))
        count=sum(len(row[3]) for row in dataset.data) if split=='train' else len(dataset)
        arrays={'sequence':np.zeros((count,16),np.int32),'target':np.zeros(count,np.int32),
                'time':np.zeros(count,np.int32),'user':np.zeros(count,np.int32),
                'repeat':np.zeros(count,bool),'official_repeat':np.zeros(count,bool)}
        cursor=0
        for row in dataset.data:
            items,targets,times=row[3].numpy(),row[5].numpy(),row[6].numpy()
            indices=range(len(items)) if split=='train' else [len(items)-1]
            for j in indices:
                prefix=items[:j+1];target=targets[j];step=times[j]
                arrays['sequence'][cursor,:len(prefix)]=prefix
                arrays['target'][cursor]=target;arrays['time'][cursor]=step;arrays['user'][cursor]=int(row[4][j])
                arrays['repeat'][cursor]=bool((prefix==target).any())
                arrays['official_repeat'][cursor]=bool((targets[:j]==target).any())
                assert target in args.ts[int(step)]
                cursor+=1
        assert cursor==count
        assert count==len(dataset) if split!='train' else count>=len(dataset)
        # Native left-padded sequences are converted to right padding only.
        for i in np.linspace(0,len(dataset)-1,min(101,len(dataset)),dtype=int):
            row=dataset.data[i]
            if split!='train':
                assert np.array_equal(arrays['sequence'][i][arrays['sequence'][i]>0],row[3].numpy())
                assert arrays['target'][i]==row[5][-1] and arrays['time'][i]==row[6][-1]
        for field,value in arrays.items():np.save(out/f'{split}-{field}.npy',value)
        result['splits'][split]={'queries':count,'source_sequences':len(dataset),'return_queries':int(arrays['repeat'].sum()),
            'explore_queries':int((~arrays['repeat']).sum()),'official_repeat_queries':int(arrays['official_repeat'].sum())}
        print(json.dumps({'prepared':split,**result['splits'][split]}),flush=True)
        del dataset,arrays
    result['files']={p.name:{'bytes':p.stat().st_size,'sha256':sha(p)} for p in out.glob('*.npy')}
    result['completed_at']=time.time()
    (out/'manifest.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result['splits']),flush=True)

if __name__=='__main__':main()
