"""Physically independent cohort experts, independently selected on conditional VALID.

Each arm has its own optimizer, checkpoint, early stopping and native GPU task.
This is a new experiment definition, distinct from v1 D's overall-VALID selection.
"""
from pathlib import Path
import argparse,json,random,signal,time
import numpy as np
import torch
from inputs import Inputs,sha
import models
from verify_data import verify_arrays
from core import BatchBuilder,dump,torch_save,npz_save,rng_state,rng_restore,top_scores

ROOT=Path(__file__).resolve().parent


class SingleExpert(models.IndependentExpert):
    def loss(self,sequence,items,active,seen,features,targets):
        return super().loss(sequence,items,active,seen,targets)

    def clip(self,norm):return torch.nn.utils.clip_grad_norm_(self.parameters(),norm)


def make_expert(family,arm,n_items,config,seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed));return SingleExpert(family,n_items,config,arm)


def batch(builder,events,device,arm):
    raw=builder.numpy(events);own=raw['seen'] if arm=='return' else ~raw['seen']
    columns=np.flatnonzero((raw['active']&own).any(0))
    if not len(columns):columns=np.array([0])
    items=raw['items'][columns];targets=np.searchsorted(items,builder.data.i[events])
    values=dict(sequence=raw['sequence'],items=items,active=raw['active'][:,columns],seen=raw['seen'][:,columns],
                features=raw['features'],targets=targets)
    tensors={k:torch.as_tensor(np.array(v),device=device,dtype=torch.long if k in ('sequence','items','targets') else None) for k,v in values.items()}
    return raw,tensors


def conditional_metrics(ranks):
    result={'events':int(len(ranks))}
    for k in (1,5,10,20,40):
        result['HR@'+str(k)]=float((ranks<=k).mean()) if len(ranks) else None
        result['NDCG@'+str(k)]=float(((ranks<=k)/np.log2(ranks+1)).mean()) if len(ranks) else None
    return result


@torch.no_grad()
def evaluate(model,builder,split,device,batch_size,deadline,stopped,identity,save_cache=None,selection=None):
    began=time.monotonic();model.eval();d=builder.data;events=d.indices[split];arm=model.group
    wanted=arm=='return';cohort=np.asarray(d.strict_repeat[events])==wanted
    all_ranks=np.full(len(events),-1,np.int64);pieces=[];empty_count=0
    for lo in range(0,len(events),batch_size):
        if stopped[0]:raise InterruptedError('Stop during expert evaluation')
        if time.monotonic()>=deadline:raise TimeoutError('Expert evaluation wall window')
        ix=events[lo:lo+batch_size];candidates=d.candidates(ix);valid=candidates>0
        raw,tensors=batch(builder,ix,device,arm)
        seq=raw['sequence'];length=(seq>0).sum(1);good=length>0;empty_count+=int((~good).sum())
        ids=tensors['items'].cpu().numpy();positions=np.searchsorted(ids,candidates);clipped=positions.clip(0,len(ids)-1)
        found=(positions<len(ids))&(ids[clipped]==candidates)&valid
        full_ids=raw['items'];all_positions=np.searchsorted(full_ids,candidates);all_clipped=all_positions.clip(0,len(full_ids)-1)
        assert np.all((~valid)|((all_positions<len(full_ids))&(full_ids[all_clipped]==candidates)))
        candidate_seen=raw['seen'][np.arange(len(ix))[:,None],all_clipped]&valid
        candidate_active=raw['active'][np.arange(len(ix))[:,None],all_clipped]&valid
        assert np.all((~valid)|candidate_active)
        candidate_own=valid&(candidate_seen==wanted)
        assert np.all((~candidate_own)|found)
        support=tensors['active']&(tensors['seen'] if wanted else ~tensors['seen'])
        lp=np.full((len(ix),len(ids)),-np.inf,np.float64);log_partition=np.full(len(ix),-np.inf,np.float64)
        if good.any():
            good_t=torch.as_tensor(good,device=device)
            logits=model.head(model.encoder(tensors['sequence'][good_t]),tensors['items'])
            good_support=support[good_t]
            values=models.conditional(logits,good_support)
            assert not torch.isnan(values).any() and not torch.isposinf(values).any()
            lp[good]=values.cpu().numpy()
            log_partition[good]=torch.logsumexp(logits.masked_fill(~good_support,-torch.inf),1).cpu().numpy()
        if arm=='explore':
            for row in np.flatnonzero(~good):
                active=support[row].cpu().numpy()
                values=np.log1p(d.popularity[ids[active]]).astype(np.float64)
                log_partition[row]=np.logaddexp.reduce(values)
                lp[row,active]=values-log_partition[row]
        scores=lp[np.arange(len(ix))[:,None],clipped];scores[~candidate_own]=-np.inf
        target_group=np.asarray(d.strict_repeat[ix],bool);target_own=target_group==wanted
        assert np.isfinite(scores[target_own,0]).all()
        assert np.isneginf(scores[~target_own,0]).all()
        ranks=((scores>=scores[:,:1])&candidate_own).sum(1)
        all_ranks[lo:lo+len(ix)][target_own]=ranks[target_own]
        if save_cache is not None:
            pieces.append(dict(top_scores=top_scores(scores,candidate_own),target_conditional=scores[:,0],
                target_group=target_group,target_in_support=target_own,normalization_log_partition=log_partition,
                active_group_count=np.stack([(raw['active']&~raw['seen']).sum(1),(raw['active']&raw['seen']).sum(1)],1).astype(np.int32),
                candidate_group_count=np.stack([(valid&~candidate_seen).sum(1),(valid&candidate_seen).sum(1)],1).astype(np.int32),
                features=raw['features'],event=ix,user=np.asarray(d.u[ix]),empty_history=~good,recent_return=np.asarray(d.window_repeat[ix])))
    result=dict(scope='conditional_'+arm,conditional=conditional_metrics(all_ranks[cohort]),cache_events=len(events),
        empty_history_fallback=empty_count if arm=='explore' else 0,seconds=time.monotonic()-began,
        overall_ranking_requires_CPU_merge=True)
    if save_cache is not None:
        combined={k:np.concatenate([x[k] for x in pieces],0) for k in pieces[0]}
        combined['metadata']=np.asarray(json.dumps(dict(identity=identity,split=split,max_k=40,selection=selection,expert_group=arm,
            training_selection='conditional VALID NDCG@20 on own target cohort; independent early stopping',
            score_semantics='conditional log probability over the complete active expert support; opposite-cohort target score is -inf',
            candidates_sha256=d.manifest['files']['eval_candidates.npy'],empty_history='TRAIN-popularity ranking from explore expert'),sort_keys=True))
        npz_save(save_cache,**combined)
    return result,all_ranks


def execute(args):
    start = time.monotonic(); out = Path(args.output); cp = Path(args.checkpoints)
    out.mkdir(parents=True, exist_ok=True); cp.mkdir(parents=True, exist_ok=True)
    protocol = json.loads((ROOT / 'protocol.json').read_text(encoding='utf8'))
    frozen = json.loads((ROOT / 'freeze.json').read_text(encoding='utf8'))
    for name, expected in frozen.items(): assert sha(ROOT / name) == expected, name
    cfg = dict(protocol['training']); cfg.setdefault('window', 50)
    batch_size = int(cfg['effective_batch']); micro = int(args.micro_batch or cfg['micro_batch'])
    assert batch_size >= micro > 0 and args.wall_seconds > args.test_reserve_seconds > 0
    assert cfg['precision'] == 'fp32'
    torch.set_num_threads(args.cpu_threads)
    torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if device.type == 'cuda': assert torch.cuda.is_available(); torch.cuda.manual_seed_all(args.seed)
    stopped = [False]
    for sig in (signal.SIGTERM, signal.SIGINT): signal.signal(sig, lambda *_: stopped.__setitem__(0, True))
    data = Inputs(args.assets, args.cache)
    verify_arrays(Path(args.assets), 'assets')
    verify_arrays(Path(args.cache), 'cache')
    identity = dict(protocol=sha(ROOT / 'protocol.json'), freeze=sha(ROOT / 'freeze.json'), data=protocol['data_manifest_sha256'],
                    cache=data.cache_identity, backbone=args.backbone, arm=args.arm, seed=args.seed,
                    effective_batch=batch_size, precision='fp32', wall_seconds=args.wall_seconds, objective='conditional_cohort')
    builder = BatchBuilder(data)
    model = make_expert(args.backbone, args.arm, data.n_items, cfg, args.seed).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    generator = np.random.default_rng(args.seed + 1701)
    train = data.indices['train']; train = train[data.strict_repeat[train] == (args.arm == 'return')]; assert len(train); epoch = offset = steps = bad = event_visits = clipped_steps = 0; best = -1.; order = None; history = []
    maximum_gradient_norm = 0.
    spent_prior = 0.; last_valid_seconds = 0.; last = cp / 'last.pt'; best_file = cp / 'best.pt'
    if getattr(args, 'require_resume', False):
        assert last.is_file(), 'Required resume checkpoint is absent'
        assert getattr(args, 'expected_resume_sha256', None), 'Required parent checkpoint SHA256 is absent'
    if getattr(args, 'expected_resume_sha256', None):
        assert last.is_file() and sha(last) == args.expected_resume_sha256, 'Resume checkpoint SHA256 mismatch'
    if last.exists():
        state = torch.load(last, map_location='cpu', weights_only=False)
        required = {'identity', 'model', 'optimizer', 'rng', 'generator', 'epoch', 'offset', 'steps', 'bad', 'best', 'order',
                    'history', 'spent_seconds', 'last_valid_seconds', 'event_visits'}
        assert required <= state.keys(), 'Incomplete resume checkpoint'
        assert state['identity'] == identity, 'Resume identity differs'
        assert state['steps'] >= getattr(args, 'minimum_resume_steps', 0), 'Resume checkpoint has regressed steps'
        model.load_state_dict(state['model']); optimizer.load_state_dict(state['optimizer']); rng_restore(state['rng'])
        generator.bit_generator.state = state['generator']
        epoch, offset, steps, bad, best, order, history = [state[k] for k in ('epoch', 'offset', 'steps', 'bad', 'best', 'order', 'history')]
        event_visits = int(state['event_visits'])
        clipped_steps = int(state.get('clipped_steps', 0)); maximum_gradient_norm = float(state.get('maximum_gradient_norm', 0.))
        spent_prior = float(state['spent_seconds']); last_valid_seconds = float(state['last_valid_seconds'])
        progress = out / 'progress.json'
        if progress.exists():
            previous = json.loads(progress.read_text())
            if previous.get('identity') == identity: spent_prior = max(spent_prior, previous.get('elapsed_total_seconds', 0.))
        usage = cp / 'runtime-usage.json'
        if usage.exists():
            previous = json.loads(usage.read_text())
            assert previous['identity'] == identity
            spent_prior = max(spent_prior, previous['spent_seconds'])
    # This is a maintenance window, never a scientific stopping criterion.
    # Each continuation gets a fresh bounded window; cumulative work is logged.
    hard_deadline = start + args.wall_seconds

    def elapsed(): return spent_prior + time.monotonic() - start

    def save():
        torch_save(last, dict(identity=identity, model=model.state_dict(), optimizer=optimizer.state_dict(), rng=rng_state(),
                   generator=generator.bit_generator.state, epoch=epoch, offset=offset, steps=steps, bad=bad, best=best,
                   order=order, history=history, spent_seconds=elapsed(), last_valid_seconds=last_valid_seconds, event_visits=event_visits,
                   clipped_steps=clipped_steps, maximum_gradient_norm=maximum_gradient_norm))

    def pause(reason, detail=None):
        dump(cp / 'runtime-usage.json', dict(identity=identity, spent_seconds=elapsed()))
        dump(out / 'summary.json', dict(complete=False, reason=reason, detail=detail, identity=identity, epoch=epoch, steps=steps,
             offset=offset, event_visits=event_visits, checkpoint=str(last), checkpoint_sha256=sha(last),
             spent_seconds=elapsed(), test_metrics_computed=False, continuation_required=True))
        return 75

    parameters = sum(p.numel() for p in model.parameters())
    dump(out / 'status.json', dict(phase='training', identity=identity, parameters=parameters, train_rows=len(train),
         device=str(device), gpu=torch.cuda.get_device_name() if device.type == 'cuda' else 'cpu', micro_batch=micro,
         started_at=time.time(), checkpoint=str(last), continuation='inline20step-check then complete training/VALID/TEST'))
    tick = time.monotonic(); tick_steps = steps; last_save = tick; stop_reason = None
    try:
        while epoch < protocol['max_epochs'] and bad < protocol['patience']:
            reserve = 120.
            if time.monotonic() >= hard_deadline - reserve: stop_reason = 'wall_window'; break
            if order is None: order = generator.permutation(train); offset = 0
            model.train(); epoch_start = time.monotonic()
            while offset < len(order):
                if stopped[0]: raise InterruptedError('Training stop requested')
                if time.monotonic() >= hard_deadline - reserve: stop_reason = 'wall_window'; break
                events = order[offset:offset + batch_size]; optimizer.zero_grad(set_to_none=True); loss_value = 0.
                prep_seconds = 0.; model_seconds = 0.
                for lo in range(0, len(events), micro):
                    now = time.monotonic(); ix = events[lo:lo + micro]; _, tensors = batch(builder, ix, device, args.arm)
                    prep_seconds += time.monotonic() - now; now = time.monotonic()
                    loss = model.loss(tensors['sequence'], tensors['items'], tensors['active'], tensors['seen'], tensors['features'], tensors['targets'])
                    assert torch.isfinite(loss), 'Nonfinite loss'
                    (loss * (len(ix) / len(events))).backward(); loss_value += float(loss.detach()) * len(ix) / len(events)
                    model_seconds += time.monotonic() - now
                norm = model.clip(cfg['clip_norm']); assert torch.isfinite(norm), 'Nonfinite gradient'
                norm_value = float(norm); clipped_steps += int(norm_value > cfg['clip_norm']); maximum_gradient_norm = max(maximum_gradient_norm, norm_value)
                optimizer.step(); offset += len(events); steps += 1; event_visits += len(events)
                if steps <= 3 or steps % 20 == 0:
                    seconds = time.monotonic() - tick; updates = steps - tick_steps
                    progress = dict(time=time.time(), identity=identity, epoch=epoch, offset=offset, train_rows=len(train), steps=steps,
                        loss=loss_value, seconds_per_step=seconds / max(updates, 1), examples_per_second=updates * batch_size / max(seconds, 1e-9),
                        latest_step_preparation_seconds=prep_seconds, latest_step_model_seconds=model_seconds,
                        gradient_norm=norm_value, clipped_steps=clipped_steps, maximum_gradient_norm=maximum_gradient_norm,
                        peak_cuda_bytes=torch.cuda.max_memory_allocated() if device.type == 'cuda' else 0,
                        elapsed_total_seconds=elapsed(), remaining_window_seconds=max(0., hard_deadline - time.monotonic()))
                    dump(out / 'progress.json', progress); print(json.dumps(progress), flush=True)
                    tick = time.monotonic(); tick_steps = steps
                    if steps == 20: dump(out / 'inline-check.json', dict(passed=True, continuing_same_process=True, progress=progress))
                if steps == 20 or time.monotonic() - last_save >= 300: save(); last_save = time.monotonic()
            if stop_reason: break
            # Save at the boundary so interruption during VALID repeats only VALID.
            save()
            temporary_cache = out / 'valid-gate-cache.pending.npz'
            valid, _ = evaluate(model, builder, 'valid', device, cfg['eval_batch'], hard_deadline - reserve, stopped, identity, temporary_cache,
                                selection=dict(checkpoint_epoch=epoch + 1, checkpoint_steps=steps))
            last_valid_seconds = valid['seconds']; epoch += 1; quality = valid['conditional']['NDCG@20']
            if quality > best:
                best = quality; bad = 0
                cache_file = cp / ('valid-gate-cache-e' + str(epoch) + '-s' + str(steps) + '.npz')
                temporary_cache.replace(cache_file)
                torch_save(best_file, dict(identity=identity, model=model.state_dict(), epoch=epoch, steps=steps, valid=valid,
                           valid_cache_file=cache_file.name, valid_cache_sha256=sha(cache_file)))
            else: bad += 1; temporary_cache.unlink(missing_ok=True)
            history.append(dict(epoch=epoch, complete_epoch=True, train_and_validation_seconds=time.monotonic() - epoch_start,
                                valid=valid, best=best, bad=bad))
            order = None; offset = 0; save(); dump(out / 'validation.json', history)
            print(json.dumps(dict(epoch=epoch, valid_ndcg20=quality, best=best, bad=bad, valid_seconds=last_valid_seconds)), flush=True)
    except InterruptedError as exc:
        save(); return pause('interrupted', str(exc))
    except TimeoutError:
        stop_reason = 'wall_window_during_VALID'
    save()
    if stop_reason:
        return pause(stop_reason)
    if not best_file.exists():
        dump(out / 'summary.json', dict(complete=False, reason='missing_complete_VALID', identity=identity, epoch=epoch,
             steps=steps, checkpoint=str(last), spent_seconds=elapsed(), test_metrics_computed=False)); return 76
    selected = torch.load(best_file, map_location='cpu', weights_only=False); assert selected['identity'] == identity
    model.load_state_dict(selected['model'])
    valid_cache = cp / selected['valid_cache_file']
    assert sha(valid_cache) == selected['valid_cache_sha256'], 'Selected VALID cache binding'
    with np.load(valid_cache) as cached:
        metadata = json.loads(str(cached['metadata']))
        assert metadata['identity'] == identity
        assert metadata['selection']['checkpoint_epoch'] == selected['epoch']
        assert metadata['selection']['checkpoint_steps'] == selected['steps']
    with np.load(valid_cache) as cached: exported = {k: np.array(cached[k]) for k in cached.files}
    metadata['selection']['checkpoint_sha256'] = sha(best_file)
    exported['metadata'] = np.asarray(json.dumps(metadata, sort_keys=True))
    npz_save(out / 'valid-gate-cache.npz', **exported)
    if hard_deadline - time.monotonic() < max(args.test_reserve_seconds, 1.4 * last_valid_seconds + 120.):
        return pause('final_test_pending')
    try:
        test, ranks = evaluate(model, builder, 'test', device, cfg['eval_batch'], hard_deadline - 20., stopped, identity, out / 'test-gate-cache.npz',
                              selection=dict(checkpoint_epoch=selected['epoch'], checkpoint_steps=selected['steps'], checkpoint_sha256=sha(best_file)))
    except (InterruptedError, TimeoutError) as exc:
        return pause('final_test_pending', str(exc))
    npz_save(out / 'conditional-test.npz', event=data.indices['test'], user=data.u[data.indices['test']], ranks=ranks,
             is_return=data.strict_repeat[data.indices['test']], recent_return=data.window_repeat[data.indices['test']])
    reason = 'patience' if bad >= protocol['patience'] else 'epoch_limit'
    summary = dict(complete=True, identity=identity, backbone=args.backbone, arm=args.arm, seed=args.seed, parameters=parameters,
        epochs=epoch, steps=steps, stop_reason=reason, budget_truncated=False,
        selected_epoch=selected['epoch'], best_valid=selected['valid'], test=test, test_metrics_computed=True,
        test_targets_used_for_selection=False, selected_checkpoint_sha256=sha(best_file), checkpoint=str(last),
        selected_checkpoint=str(best_file), spent_seconds=elapsed(), final_validation_cache=str(out / 'valid-gate-cache.npz'),
        final_validation_cache_sha256=sha(out / 'valid-gate-cache.npz'),
        selected_valid_cache_sha256=selected['valid_cache_sha256'],
        final_test_cache=str(out / 'test-gate-cache.npz'), final_test_cache_sha256=sha(out / 'test-gate-cache.npz'), total_training_event_visits=event_visits,
        training_event_normalization='own-cohort logical batch mean', cohort_train_rows=len(train), expert_arm=args.arm, overall_test_requires_CPU_merge=True,
        clipped_steps=clipped_steps, maximum_gradient_norm=maximum_gradient_norm)
    dump(cp / 'runtime-usage.json', dict(identity=identity, spent_seconds=elapsed()))
    dump(out / 'summary.json', summary); print(json.dumps(summary), flush=True); return 0


def parser():
    p=argparse.ArgumentParser()
    for name in ('assets','cache','output','checkpoints'):p.add_argument('--'+name,required=True)
    p.add_argument('--backbone',choices=['gru','sasrec'],required=True)
    p.add_argument('--arm',choices=['return','explore'],required=True)
    p.add_argument('--seed',type=int,required=True);p.add_argument('--wall-seconds',type=float,required=True)
    p.add_argument('--test-reserve-seconds',type=float,default=1800.)
    p.add_argument('--micro-batch',type=int);p.add_argument('--cpu-threads',type=int,default=4)
    p.add_argument('--device',default='cuda');p.add_argument('--require-resume',action='store_true')
    p.add_argument('--expected-resume-sha256');p.add_argument('--minimum-resume-steps',type=int,default=0)
    return p

if __name__=='__main__':raise SystemExit(execute(parser().parse_args()))
