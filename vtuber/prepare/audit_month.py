"""Bounded CPU audit; all timestamps and month boundaries use UTC.

Event = one user's participation in one video, at their first message in June.
Repeat = a strictly earlier participation in the same channel within this month.
Observed message spans are diagnostics, never asserted to be live intervals.
"""
import argparse
import datetime
import hashlib
import json
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'deps'))
import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import numpy as np

def save(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
    tmp.replace(path)

def audit(kind, live=False):
    start = time.time()
    folder = ROOT / (kind + ('_live' if live else ''))
    folder.mkdir(exist_ok=True)
    source = ROOT / 'raw' / (kind + '_2022-06.parquet')
    status_path = folder / 'status.json'
    def stage(name):
        value = dict(kind=kind, stage=name, elapsed_s=time.time()-start, updated_at=time.time())
        save(status_path, value)
        print(json.dumps(value), flush=True)
    c = duckdb.connect(str(folder / 'audit.duckdb'))
    c.execute("SET TimeZone='UTC'")
    c.execute("SET threads=2")
    c.execute("SET memory_limit='1500MB'")
    c.execute("SET preserve_insertion_order=false")
    c.execute("SET max_temp_directory_size='35GB'")
    def rows(sql):
        r=c.execute(sql)
        names=[col[0] for col in r.description]
        return [dict(zip(names, row)) for row in r.fetchall()]
    index_file=ROOT/'raw/chats_2022-06.index.parquet'
    scan_source=index_file if kind=='chats' and index_file.exists() else source
    c.read_parquet(str(scan_source)).create_view('source_rows')
    coverage=None
    if live:
        metadata=json.loads(__import__('gzip').decompress((ROOT/'live-intervals.json.gz').read_bytes()))
        indexed={v['id']:dict(video=v['id'],channel=v.get('channel_id') or (v.get('channel') or {}).get('id'),
            start=v.get('start_actual'),end=v.get('end_actual'),source='Holodex') for v in metadata}
        for v in json.loads((ROOT/'verified_video_intervals.json').read_text(encoding='utf-8')):
            if v.get('start') and v.get('end') and not (indexed.get(v['videoId'],{}).get('start') and indexed.get(v['videoId'],{}).get('end')):
                indexed[v['videoId']]=dict(video=v['videoId'],channel=v['channelId'],start=v['start'],end=v['end'],source='YouTube public watch page')
        c.register('metadata_arrow',pa.Table.from_pylist(list(indexed.values())))
        c.execute('''CREATE OR REPLACE TABLE metadata AS SELECT video,channel,
            try_cast(start AS TIMESTAMPTZ) start_ts,try_cast("end" AS TIMESTAMPTZ) end_ts,
            source FROM metadata_arrow''')
        coverage=rows('''SELECT CASE WHEN m.video IS NULL THEN 'metadata_missing'
            WHEN m.channel IS NULL OR m.channel<>r.channelId THEN 'channel_mismatch'
            WHEN m.start_ts IS NULL OR m.end_ts IS NULL THEN 'actual_interval_missing'
            WHEN m.start_ts>=m.end_ts THEN 'invalid_interval'
            WHEN r.timestamp<m.start_ts THEN 'before_start'
            WHEN r.timestamp>=m.end_ts THEN 'at_or_after_end'
            ELSE 'during_live' END category,count(*) messages,count(distinct r.videoId) videos
            FROM source_rows r LEFT JOIN metadata m ON r.videoId=m.video GROUP BY 1 ORDER BY 1''')
        c.execute('''CREATE OR REPLACE VIEW raw AS SELECT r.* FROM source_rows r
            JOIN metadata m ON r.videoId=m.video AND r.channelId=m.channel
            WHERE m.start_ts<m.end_ts AND r.timestamp>=m.start_ts AND r.timestamp<m.end_ts''')
    else:
        c.execute('CREATE OR REPLACE VIEW raw AS SELECT * FROM source_rows')
    def one(sql):
        return rows(sql)[0]
    def copy(sql, path, fmt='PARQUET'):
        escaped=str(path).replace('\\','/').replace("'","''")
        c.execute(f"COPY ({sql}) TO '{escaped}' (FORMAT {fmt})")
    stage('raw_schema_and_counts')
    meta=pq.ParquetFile(source)
    result=dict(month='2022-06', timezone='UTC', behavior=kind,
        source=str(source), raw_schema=str(meta.schema_arrow),
        event_definition='one user-channel-video participation at first message within June',
        repeat_definition='same user-channel has an event at strictly earlier timestamp within June',
        selection='verified live-interval rows' if live else 'all rows in the fixed June source; no result-based month selection',
        metadata_coverage=coverage)
    result['raw']=one('''SELECT count(*) messages,
        count(distinct authorChannelId) users, count(distinct channelId) channels,
        count(distinct videoId) videos, min(timestamp) first_ts, max(timestamp) last_ts,
        count_if(timestamp IS NULL) null_timestamp,
        count_if(authorChannelId IS NULL OR authorChannelId='') invalid_user,
        count_if(channelId IS NULL OR channelId='') invalid_channel,
        count_if(videoId IS NULL OR videoId='') invalid_video,
        count_if(timestamp < TIMESTAMPTZ '2022-06-01 00:00:00+00'
          OR timestamp >= TIMESTAMPTZ '2022-07-01 00:00:00+00') outside_month,
        count_if(epoch_us(timestamp)%1000<>0) submillisecond_rows,
        count_if(epoch_us(timestamp)%1000000<>0) fractional_second_rows,
        count_if(epoch_us(timestamp)%60000000=0) exact_minute_rows
        FROM raw''')
    c.execute('''CREATE OR REPLACE VIEW clean AS SELECT * FROM raw
        WHERE timestamp >= TIMESTAMPTZ '2022-06-01 00:00:00+00'
        AND timestamp < TIMESTAMPTZ '2022-07-01 00:00:00+00'
        AND authorChannelId IS NOT NULL AND authorChannelId<>''
        AND channelId IS NOT NULL AND channelId<>'' AND videoId IS NOT NULL AND videoId<>'' ''')
    result['daily_messages']=rows('''SELECT cast(timestamp AS DATE) AS event_date,count(*) messages,
        count(distinct authorChannelId) users,count(distinct channelId) channels
        FROM clean GROUP BY 1 ORDER BY 1''')
    save(folder/'audit_partial.json',result)
    stage('aggregate_user_video_events')
    c.execute('''CREATE OR REPLACE TABLE events AS SELECT authorChannelId uid,channelId item,
        videoId video,min(timestamp) ts,max(timestamp) last_message_ts,count(*) message_count
        FROM clean GROUP BY 1,2,3''')
    stage('strict_prefix_labels')
    c.execute('''CREATE OR REPLACE TABLE labeled AS SELECT *,
        min(ts) OVER(PARTITION BY uid,item)<ts AS is_repeat,
        rank() OVER(PARTITION BY uid ORDER BY ts)-1 AS history_count,
        dense_rank() OVER(PARTITION BY uid ORDER BY ts DESC) AS reverse_time_group
        FROM events''')
    result['events']=one('''SELECT count(*) participations,count(distinct uid) users,
        count(distinct item) channels,count(distinct video) videos,
        count_if(is_repeat) repeat_events,count_if(NOT is_repeat) explore_events,
        count_if(history_count=0) empty_history_events,
        count_if(history_count>0) with_history_events,
        count_if(history_count>0 AND is_repeat) with_history_repeat,
        count_if(history_count>0 AND NOT is_repeat) with_history_explore,
        avg(is_repeat::INTEGER) repeat_fraction,
        avg(is_repeat::INTEGER) FILTER(WHERE history_count>0) with_history_repeat_fraction
        FROM labeled''')
    result['users']=one('''SELECT count(*) users,
        count_if(channels=1) single_channel_users,count_if(channels>1) cross_channel_users,
        count_if(events>=5) users_ge5_events,count_if(events>=10) users_ge10_events,
        quantile_cont(events,[0.5,0.9,0.95,0.99]) events_quantiles,
        quantile_cont(channels,[0.5,0.9,0.95,0.99]) channels_quantiles,
        max(events) max_events,max(channels) max_channels
        FROM (SELECT uid,count(*) events,count(distinct item) channels FROM labeled GROUP BY 1)''')
    result['ties']=one('''SELECT count(*) user_time_groups,count_if(n>1) multi_event_groups,
        coalesce(sum(n-1),0) excess_same_time_events FROM
        (SELECT uid,ts,count(*) n FROM labeled GROUP BY 1,2)''')
    result['daily_events']=rows('''SELECT cast(ts AS DATE) AS event_date,count(*) events,
        count_if(is_repeat) repeat_events,count_if(NOT is_repeat) explore_events,
        count_if(history_count=0) empty_history_events,
        avg(is_repeat::INTEGER) FILTER(WHERE history_count>0) with_history_repeat_fraction
        FROM labeled GROUP BY 1 ORDER BY 1''')
    result['per_user_last_two_split']=rows('''SELECT CASE WHEN reverse_time_group=1 THEN 'TEST'
        WHEN reverse_time_group=2 THEN 'VALID' ELSE 'TRAIN' END split,
        count(*) events,count(distinct uid) users,count_if(is_repeat) repeat_events,
        count_if(NOT is_repeat) explore_events,count_if(history_count=0) empty_history_events,
        avg(is_repeat::INTEGER) repeat_fraction FROM labeled GROUP BY 1 ORDER BY 1''')
    c.execute('''CREATE OR REPLACE TABLE train_users AS SELECT uid,count(*) n
        FROM labeled WHERE reverse_time_group>=3 GROUP BY 1''')
    c.execute('''CREATE OR REPLACE TABLE train_items AS SELECT item,count(*) n
        FROM labeled WHERE reverse_time_group>=3 GROUP BY 1''')
    result['warm_eligibility_rule']='user >=5 TRAIN participations; item >=3 TRAIN participations; TRAIN defined before each user last two timestamp groups'
    result['warm_last_two_split']=rows('''SELECT CASE WHEN l.reverse_time_group=1 THEN 'TEST'
        WHEN l.reverse_time_group=2 THEN 'VALID' ELSE 'TRAIN' END split,
        count(*) events,count(distinct l.uid) users,count(distinct l.item) channels,
        count_if(is_repeat) repeat_events,count_if(NOT is_repeat) explore_events,
        avg(is_repeat::INTEGER) repeat_fraction
        FROM labeled l JOIN train_users u ON l.uid=u.uid JOIN train_items i ON l.item=i.item
        WHERE u.n>=5 AND i.n>=3 GROUP BY 1 ORDER BY 1''')
    stage('video_catalog_and_metadata_probe')
    c.execute('''CREATE OR REPLACE TABLE videos AS SELECT video,min(item) channel,
        count(distinct item) channel_count,min(ts) first_observed_message,
        max(last_message_ts) last_observed_message,sum(message_count) messages,
        count(*) participants FROM events GROUP BY 1''')
    result['video_observation_spans']=one('''SELECT count(*) videos,
        count_if(channel_count<>1) multi_channel_videos,
        count_if(last_observed_message-first_observed_message>INTERVAL '24 hours') span_over24h,
        quantile_cont(epoch(last_observed_message-first_observed_message)/3600,
        [0.5,0.9,0.95,0.99,1.0]) span_hours_quantiles FROM videos''')
    copy('SELECT * FROM labeled',folder/'events.parquet')
    copy('SELECT * FROM videos',folder/'videos.parquet')
    copy('SELECT * FROM videos ORDER BY video',folder/'videos.csv','CSV, HEADER true')
    result['metadata_probe']={}
    metadata_file=ROOT/'verified_video_intervals.json'
    if metadata_file.exists():
        ms=json.loads(metadata_file.read_text(encoding='utf-8'))
        c.execute('CREATE OR REPLACE TABLE known_intervals(video VARCHAR,start_ts TIMESTAMPTZ,end_ts TIMESTAMPTZ)')
        for m in ms:
            if m.get('start') and m.get('end'):
                c.execute('INSERT INTO known_intervals VALUES (?,?,?)',[m['videoId'],m['start'],m['end']])
        result['metadata_probe']['verified_videos']=c.execute('SELECT count(*) FROM known_intervals').fetchone()[0]
        result['metadata_probe']['message_coverage']=one('''SELECT count(*) messages,
            count_if(r.timestamp<k.start_ts) before_start,
            count_if(r.timestamp>=k.end_ts) at_or_after_end,
            count_if(r.timestamp>=k.start_ts AND r.timestamp<k.end_ts) during_live
            FROM clean r JOIN known_intervals k ON r.videoId=k.video''')
        result['metadata_probe']['per_video']=rows('''SELECT v.*,k.start_ts,k.end_ts,
            epoch(k.start_ts-v.first_observed_message)/60 prestart_observed_minutes,
            epoch(v.last_observed_message-k.end_ts)/60 postend_observed_minutes
            FROM videos v JOIN known_intervals k USING(video)''')
    result['protocol_assessment']={
        'sequence_and_strict_prefix':'available from events.parquet',
        'repeat_scope':'observed June prefix, including repeated channels across videos',
        'model_input':'last 50 strictly earlier participation events; seen set from entire observed prefix',
        'actual_live_candidates':'requires verified start/end metadata for the candidate video universe',
        'message_span':'first/last chat is an observation span; pre/post-stream messages require true-interval filtering',
        'target_behavior':'live-chat participation or paid interaction, according to source',
        'last_two_split':'diagnostic candidate protocol, whole timestamp groups kept together',
        'bot_filter':'roles and message text absent in standard chat file; behavioral outliers counted, no unverified removal',
        'training_started':False}
    result['checks']={
        'partition_count_matches':result['events']['participations']==result['events']['repeat_events']+result['events']['explore_events'],
        'aggregation_preserves_messages':c.execute('SELECT sum(message_count) FROM events').fetchone()[0]==c.execute('SELECT count(*) FROM clean').fetchone()[0],
        'one_channel_per_video':result['video_observation_spans']['multi_channel_videos']==0,
        'month_bounds':result['raw']['outside_month']==0,
        'empty_history_is_explore':c.execute('SELECT count(*) FROM labeled WHERE history_count=0 AND is_repeat').fetchone()[0]==0}
    assert all(result['checks'].values()),result['checks']
    if live:
        stage('actual_availability_candidates')
        copy('''SELECT m.* FROM metadata m JOIN train_items i ON m.channel=i.item
            WHERE i.n>=3 AND m.start_ts<m.end_ts
            AND m.start_ts<TIMESTAMPTZ '2022-07-01 00:00:00+00'
            AND m.end_ts>TIMESTAMPTZ '2022-06-01 00:00:00+00' ''',folder/'candidate_video_intervals.parquet')
        c.read_parquet(str(folder/'candidate_video_intervals.parquet')).create_view('candidate_intervals')
        c.execute('''CREATE OR REPLACE TABLE channel_intervals AS WITH prior AS (
            SELECT *,max(end_ts) OVER(PARTITION BY channel ORDER BY start_ts,end_ts
              ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) previous_end
            FROM candidate_intervals), tagged AS (
            SELECT *,sum(CASE WHEN previous_end IS NULL OR start_ts>previous_end THEN 1 ELSE 0 END)
              OVER(PARTITION BY channel ORDER BY start_ts,end_ts) component FROM prior)
            SELECT channel,min(start_ts) start_ts,max(end_ts) end_ts FROM tagged GROUP BY 1,component''')
        copy('SELECT * FROM channel_intervals',folder/'candidate_channel_intervals.parquet')
        starts=np.sort(c.execute('SELECT epoch_us(start_ts) FROM channel_intervals').fetchnumpy()['epoch_us(start_ts)'])
        ends=np.sort(c.execute('SELECT epoch_us(end_ts) FROM channel_intervals').fetchnumpy()['epoch_us(end_ts)'])
        queries=c.execute('''SELECT epoch_us(l.ts) t FROM labeled l
            JOIN train_users u ON l.uid=u.uid JOIN train_items i ON l.item=i.item
            WHERE u.n>=5 AND i.n>=3 AND l.reverse_time_group<=2''').fetchnumpy()['t']
        counts=np.searchsorted(starts,queries,side='right')-np.searchsorted(ends,queries,side='right')
        result['actual_candidate_counts']={
            'definition':'distinct warm TRAIN channels with a verified interval start<=query_time<end; overlapping intervals merged',
            'queries':len(queries),'candidate_channels':c.execute('SELECT count(distinct channel) FROM channel_intervals').fetchone()[0],
            'video_intervals':c.execute('SELECT count(*) FROM candidate_intervals').fetchone()[0],
            'min':int(counts.min()),'quantiles_10_50_90_99':np.quantile(counts,[.1,.5,.9,.99]).tolist(),
            'max':int(counts.max()),'fraction_le20':float(np.mean(counts<=20))}
        assert counts.min()>=1
        result['protocol_assessment']['actual_live_candidates']='exported verified historical intervals; coverage below describes excluded unknown records'
        result['metadata_missing_videos']=c.execute('''SELECT count(*) FROM
            (SELECT DISTINCT videoId FROM source_rows) s LEFT JOIN metadata m ON s.videoId=m.video
            WHERE m.video IS NULL''').fetchone()[0]
        copy('''SELECT s.videoId video,count(*) messages,min(s.timestamp) first_message,
            max(s.timestamp) last_message,min(s.channelId) channel FROM source_rows s
            LEFT JOIN metadata m ON s.videoId=m.video WHERE m.video IS NULL
            OR m.start_ts IS NULL OR m.end_ts IS NULL GROUP BY 1 ORDER BY messages DESC''',folder/'pending_metadata.csv','CSV, HEADER true')
    result['elapsed_s']=time.time()-start
    save(folder/'audit.json',result)
    c.close()
    stage('complete')
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--kind',choices=['chats','superchats','both'],default='both')
    p.add_argument('--wait',action='store_true');p.add_argument('--live',action='store_true');args=p.parse_args()
    if args.live and args.wait:
        deadline=time.time()+3600
        while not (ROOT/'holodex_videos.json').exists():
            if time.time()>deadline:raise TimeoutError('Metadata wait exceeded one hour')
            time.sleep(5)
    kinds=['superchats','chats'] if args.kind=='both' else [args.kind]
    for kind in kinds:
        if args.wait:
            deadline=time.time()+3600
            while True:
                receipt=ROOT/(kind+'_2022-06.parquet.download.json')
                r=json.loads(receipt.read_text(encoding='utf-8')) if receipt.exists() else {}
                if r.get('stage')=='complete':break
                if r.get('stage')=='failed':raise RuntimeError(r)
                if time.time()>deadline:raise TimeoutError('Download audit wait exceeded one hour')
                time.sleep(5)
        audit(kind,args.live)
