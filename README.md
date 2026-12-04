# Familiarity-aware score adjustment for recommendation

Code and trained models for **Familiarity-Aware Score Adjustment for Recommendation: An Empirical Study Across Five Tasks**, by Liang Chen. The question is whether identifying candidates a user has encountered adds predictive value after a sequential recommender has already encoded their history. This repository reproduces the highest-scoring ID configurations reported in Table 1, panel B.

| Task | Ranking recipe | Test metric, mean of seeds 42–44 | Released seeds |
| --- | --- | ---: | --- |
| KuaiLive, all live streamers | Separate SASRec scorers for familiar and new streamers | NDCG@20 **0.36901** | 43 |
| Twitch-100K | NARM for familiar streamers, HGN for new streamers | NDCG@20 **0.61202** | 42, 43, 44 |
| Yambda-50M Listen+ | 128-dimensional SASRec with a familiar-track offset | NDCG@10 **0.10579** | 42, 43, 44 |
| VTuber, June 2022 | Average two 64-dimensional SASRec probability distributions, then set the familiar group's mass | NDCG@20 **0.84926** | 42, 43, 44 |
| KuaiRec, next unseen video | TA-Rec with ranking loss and a validation-selected familiar-creator offset and epoch | User-macro NDCG@20 **0.03548** | 42, 43, 44 |

The three-seed means summarize the original experiments. Each record in [models.json](models.json) gives the original individual test score, frozen validation parameter, downloadable components and SHA-256 digests. KuaiLive seed 43 scored **0.36887**. All weights are tensor-only SafeTensors files. [Download the weights on Hugging Face](https://huggingface.co/LiangChen121212/familiarity-aware-recommendation).

### Release verification

We reloaded the exported tensors on CPU with PyTorch 2.15.0 and evaluated complete TEST splits using the published scoring code. Twitch reproduced all three original NDCG@20 values to six decimals on 44,221 requests. On VTuber, all three results were within 0.000006 of the original scores on 23,759 requests. For seed 42, Yambda returned **0.10519** on 4,599 users (original **0.10516**), and KuaiRec returned **0.03450** on 89,616 requests (original **0.03434**). KuaiRec samples noise on the evaluation device. For KuaiLive, we verified both seed 43 weight files against the original checkpoints, loaded them into the public model classes, and scored a sample input. Its published score comes from the original full test. All 20 Hub weight files were verified against the SHA-256 values in the manifest.

## Replay a trained model

Use Python 3.11. The public replay program loads each component strictly and checks its digest. Inputs are reconstructed from the corresponding public release. Keep the original item and user indexing, split boundaries and candidate eligibility rules.

```bash
python -m pip install -r requirements.txt
hf download LiangChen121212/familiarity-aware-recommendation --include "twitch/seed-42/*" --local-dir weights
python replay.py twitch --assets data/twitch/dual-assets-v1 --weights weights --seed 42
```

`--limit 256` runs a short input and scoring check. Omitting it evaluates the full split. The default device is CPU. Use `--device cuda` for GPU evaluation. Twitch and VTuber use per-request NDCG. KuaiLive has one TEST request per user. KuaiRec averages within user before averaging across users. Yambda uses the official multiple-target user metric.

## Prepare, train and evaluate

Commands below run from the repository root. Substitute paths to your local inputs. Use a separate output directory for each training seed. Running the Yambda training code requires CUDA and the pinned benchmark environment.

### Twitch

Download the official 100K interaction CSV to `data/twitch/dataset/100k.csv` and place the pinned LiveRec checkout in `data/twitch/upstream`. The adapter invokes LiveRec's cache builder, retains its last-16 interaction context, and uses streamers available at each request time. It verifies the raw CSV digest. [Official data](https://mcauleylab.ucsd.edu/public_datasets/gdrive/twitch/100k_a.csv) · [LiveRec source](https://github.com/JRappaz/liverec/tree/27eaf33d258d1c1ea2d6da1da81a5360e8c8ce6b).

```bash
python twitch/prepare.py data/twitch
python twitch/train.py --assets data/twitch/dual-assets-v1 --output runs/twitch-42 --seed 42
```

Each expert trains on its own cohort. The two weight files and the validation-selected familiar probability form one deployable recipe. HGN uses the user index from the LiveRec data transform. Model files under `twitch/vendor` come from RecBole. [RecBole](https://github.com/RUCAIBox/RecBole) · [MIT license](twitch/vendor/LICENSE).

### VTuber

Place the June 2022 ordinary-chat parquet file in `vtuber/prepare/raw/chats_2022-06.parquet`. The preprocessing scripts convert the first in-live chat participation in each user–video pair into an event. Published broadcast identifiers and time intervals freeze the availability filter. The 23,772-user cohort is chosen by a deterministic hash of the original pseudonymous user identifier. Channel IDs follow the sorted channel catalogue. [VTuber LiveChat data](https://github.com/sigvt/vtuber-livechat-dataset).

```bash
python vtuber/prepare/audit_month.py --kind chats --live
python vtuber/prepare/export_adapter.py
python vtuber/prepare/prepare_training.py
V=vtuber/prepare/training/users-23772-s42
python vtuber/experiment.py --dataset vtuber --assets "$V/assets" --cache "$V/cache" --family sasrec --mode unified --seed 42 --replica 0 --output runs/vt-42/a --window-seconds 86400
python vtuber/experiment.py --dataset vtuber --assets "$V/assets" --cache "$V/cache" --family sasrec --mode unified --seed 42 --replica 1 --output runs/vt-42/b --window-seconds 86400
python vtuber/ensemble.py --assets "$V/assets" --cache "$V/cache" --unified runs/vt-42/a --auxiliary runs/vt-42/b --output runs/vt-42/ensemble
python replay.py vtuber --assets "$V/assets" --cache "$V/cache" --weights weights --seed 42
```

### KuaiLive

Use the original KuaiLive streamer dataset. Extract `click.csv`, `room.csv`, `user.csv` and `streamer.csv` together. The ID of a streamer is its one-based position in the sorted released streamer table. Use strictly earlier clicks to identify familiar streamers. The public replay scores the complete active set for each held-out request. [Original KuaiLive data](https://zenodo.org/records/16565801).

```bash
python kuailive/prepare.py --raw data/kuailive/raw --out data/kuailive/assets
python kuailive/inputs.py --assets data/kuailive/assets --output data/kuailive/cache
for arm in return explore; do
  python kuailive/single_train.py --assets data/kuailive/assets --cache data/kuailive/cache --output runs/kl-43/$arm/log --checkpoints runs/kl-43/$arm/checkpoints --arm $arm --backbone sasrec --seed 43 --wall-seconds 259200
done
python replay.py kuailive --assets data/kuailive/assets --cache data/kuailive/cache --fits runs/kl-43 --seed 43 --split valid
python replay.py kuailive --assets data/kuailive/assets --cache data/kuailive/cache --fits runs/kl-43 --seed 43 --split test
python replay.py kuailive --assets data/kuailive/assets --cache data/kuailive/cache --weights weights --seed 43
```

### KuaiRec

The target is an eligible, previously unseen **video**. Familiarity is defined by its creator. The reconstruction uses the public KuaiRec 2.0 logs and verifies the data arrays before training. The released configuration runs TA-Rec pretraining and fine-tuning with an additional ranking loss. Each scoring rule selects its epoch and familiar-creator bias on validation. [Official KuaiRec](https://kuairec.com/) · [TA-Rec author implementation](https://github.com/maowenyu-11/TA-Rec/tree/878ce36b0f65048bbcc6356904f71a3a0ad63131).

```bash
python setup_sources.py kuairec
python kuairec/prepare/download.py
python kuairec/prepare/audit.py
python kuairec/prepare/prepare.py
python kuairec/workflow.py --case seed-42 --data kuairec/prepare --work runs/kr --reuse runs/kr --seconds 259200
python replay.py kuairec --assets kuairec/prepare --weights weights --seed 42 --device cuda
```

Use the historical CUDA configuration for numerical replication. The sampler draws noise by request and step on the chosen device.

### Yambda-50M Listen+

Place the pinned public parquet under `data/yambda/sequential/50m/listens.parquet`. Model width is 128, with two attention heads, two layers, sequence length 200 and 100 training epochs. Training uses the official sampler. Familiar-track status uses the complete pre-cutoff listening history. The validation-stage fit selects the offset by official NDCG@100. A separate fit covers the full pre-TEST period, and the paper reports NDCG@10 on the official listening targets. [Yambda benchmark and data](https://huggingface.co/datasets/yandex/yambda/tree/dd6f3a19eef5866e346c3270e098baa641a44948).

```bash
python setup_sources.py yambda
hf download yandex/yambda --repo-type dataset --revision dd6f3a19eef5866e346c3270e098baa641a44948 --include "sequential/50m/listens.parquet" --local-dir data/yambda
python yambda/reproduce.py train --assets data/yambda --output runs/y-42 --seed 42 --stage valid
python yambda/reproduce.py select --assets data/yambda --output runs/y-42 --seed 42
python yambda/reproduce.py train --assets data/yambda --output runs/y-42 --seed 42 --stage full
python yambda/reproduce.py test --assets data/yambda --output runs/y-42 --seed 42
python replay.py yambda --assets data/yambda --weights weights --seed 42 --device cuda
```

The benchmark uses two source revisions. The model, sampler and split come from `dd6f3a1`. For the paper's NDCG, the evaluation sums discounted gains across users, then divides by the sum of ideal gains. The setup command installs the corresponding historical evaluator and checks its digest. [Paper-era Yambda metric source](https://huggingface.co/datasets/yandex/yambda/blob/8d9639616d4d66f197e0d53d93f9656de0b36ff2/benchmarks/yambda/evaluation/metrics.py).

The weights repository contains the full-stage Yambda fit. The two training commands above rebuild both stages. Third-party code and datasets retain their respective upstream terms.

