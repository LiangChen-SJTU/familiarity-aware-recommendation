"""Export numeric IDs and event/availability tables from verified-live audits."""
import hashlib,json,pathlib,sys,time
ROOT=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'deps'))
import duckdb

def export(kind):
    folder=ROOT/(kind+'_live');out=folder/'adapter';out.mkdir(exist_ok=True)
    c=duckdb.connect();c.execute("SET TimeZone='UTC'");c.execute('SET threads=2');c.execute("SET memory_limit='1500MB'")
    c.read_parquet(str(folder/'events.parquet')).create_view('events')
    c.read_parquet(str(folder/'candidate_channel_intervals.parquet')).create_view('intervals')
    c.execute('''CREATE TABLE users AS SELECT row_number() OVER(ORDER BY uid) user_id,uid
        FROM (SELECT DISTINCT uid FROM events)''')
    c.execute('''CREATE TABLE items AS SELECT row_number() OVER(ORDER BY item) item_id,item
        FROM (SELECT DISTINCT item FROM events)''')
    c.execute('''CREATE TABLE train_users AS SELECT uid,count(*) n FROM events
        WHERE reverse_time_group>=3 GROUP BY 1''')
    c.execute('''CREATE TABLE train_items AS SELECT item,count(*) n FROM events
        WHERE reverse_time_group>=3 GROUP BY 1''')
    def copy(sql,name):
        p=str(out/name).replace('\\','/').replace("'","''")
        c.execute(f"COPY ({sql}) TO '{p}' (FORMAT PARQUET, COMPRESSION ZSTD)")
    copy('SELECT * FROM users','users.parquet');copy('SELECT * FROM items','items.parquet')
    copy('''SELECT row_number() OVER(ORDER BY e.ts,u.user_id,i.item_id,e.video) event_id,
        u.user_id,i.item_id,e.video video_id,epoch_ms(e.ts) timestamp_ms,e.message_count,
        e.history_count,e.is_repeat,
        CASE WHEN e.reverse_time_group=1 THEN 'test' WHEN e.reverse_time_group=2 THEN 'valid' ELSE 'train' END split,
        coalesce(tu.n>=5 AND ti.n>=3,false) model_eligible
        FROM events e JOIN users u USING(uid) JOIN items i USING(item)
        LEFT JOIN train_users tu USING(uid) LEFT JOIN train_items ti USING(item)''','events.parquet')
    copy('''SELECT i.item_id,epoch_ms(a.start_ts) start_ms,epoch_ms(a.end_ts) end_ms
        FROM intervals a JOIN items i ON a.channel=i.item ORDER BY start_ms,item_id''','availability.parquet')
    files=[]
    for file in out.glob('*.parquet'):
        h=hashlib.sha256()
        with file.open('rb') as f:
            while b:=f.read(8*1024*1024):h.update(b)
        files.append(dict(path=str(file),bytes=file.stat().st_size,sha256=h.hexdigest()))
    manifest=dict(kind=kind,month='2022-06',status='prepared_for_protocol_review',
        event='first in-live message of user-video; repeated channels across videos retained',
        time_unit='Unix milliseconds, UTC',padding_id=0,
        seen_definition='all observed strictly earlier events within June; full prefix',
        encoder_history='last 50 strictly earlier events',
        availability='start_ms <= timestamp_ms < end_ms; verified metadata; overlapping channel intervals merged',
        split='per-user last timestamp group TEST; penultimate VALID; earlier TRAIN',
        eligibility='user >=5 TRAIN events, item >=3 TRAIN events; flags use TRAIN only',
        candidate_scope='warm TRAIN channels with verified June live intervals in downloaded Holodex index',
        files=files,training_started=False)
    (out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(dict(kind=kind,stage='adapter_complete',files=len(files))),flush=True)
    c.close()

if __name__=='__main__':export('chats')
