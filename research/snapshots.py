"""Explicit, one-shot collection and observation-interval construction.

No scheduler is installed. API keys are read only from DATA_GO_KR_SERVICE_KEY.
Only whitelisted fields are retained. Missing rows never imply an exit.
"""
import argparse, csv, datetime, hashlib, json, math, os, tempfile, time
from pathlib import Path
from urllib.parse import urlencode, unquote
from urllib.request import urlopen

ENDPOINT='https://apis.data.go.kr/1543061/abandonmentPublicService_v2/abandonmentPublic_v2'
PHOTO_FIELDS=tuple(f'popfile{i}' for i in range(1,9))+('popfile','filename')
FIELDS=('desertionNo','happenDt','processState','updTm','upKindNm','kindNm','colorCd',
        'sexCd','neuterYn','age','weight','orgNm','careNm')+PHOTO_FIELDS
TERMINAL={'종료(입양)','종료(자연사)','종료(안락사)','종료(반환)','종료(기증)','종료(방사)'}
ACTIVE={'보호중','공고중'}

def normalize(items):
    result=[];ids=set()
    for item in items:
        ident=str(item.get('desertionNo') or '').strip()
        if not ident or ident in ids:raise ValueError('Missing or duplicate episode ID')
        if item.get('processState') not in TERMINAL|ACTIVE:raise ValueError('Unknown state; update the documented schema')
        ids.add(ident); row={k:str(item.get(k) or '') for k in FIELDS};row['desertionNo']=ident
        result.append(row)
    return sorted(result,key=lambda r:r['desertionNo'])

def validate_dates(start,end):
    try:
        dates=[datetime.datetime.strptime(v,'%Y%m%d').date() for v in (start,end)]
        if any(len(v)!=8 or not v.isdigit() for v in (start,end)) or dates[0]>dates[1]:
            raise ValueError
    except (TypeError,ValueError):
        raise SystemExit('Use valid YYYYMMDD dates with start <= end.') from None


def write_exclusive(dst,content):
    """Publish a complete UTF-8 file atomically, without replacing any file."""
    dst=Path(dst);dst.parent.mkdir(parents=True,exist_ok=True)
    temporary=None
    try:
        with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8',dir=dst.parent,
                                         prefix='.snapshot-',delete=False) as stream:
            temporary=Path(stream.name);stream.write(content);stream.flush();os.fsync(stream.fileno())
        os.link(temporary,dst)
    finally:
        if temporary is not None:temporary.unlink(missing_ok=True)


def fetch_page(params):
    """Never propagate exceptions containing a credential-bearing request URL."""
    for attempt in range(3):
        try:
            with urlopen(ENDPOINT+'?'+urlencode(params),timeout=30) as response:
                obj=json.load(response)['response']
            if str(obj['header']['resultCode']) not in {'00','0'}:
                raise SystemExit('API returned an error; no snapshot written. Check service approval and quota.')
            return obj['body']
        except SystemExit:raise
        except Exception:
            if attempt==2:
                raise SystemExit('API request failed. No snapshot written. Credential-bearing URLs are not logged.') from None
            time.sleep(2**attempt)


def collect(args):
    validate_dates(args.start,args.end)
    key=os.environ.get('DATA_GO_KR_SERVICE_KEY')
    if not key:raise SystemExit('Set DATA_GO_KR_SERVICE_KEY locally; never commit or paste the key.')
    dst=Path(args.output)
    if dst.exists():raise SystemExit('Output already exists; snapshots are immutable.')
    start=datetime.datetime.now(datetime.timezone.utc).isoformat();items=[];total=None;page_log=[]
    page=1
    while True:
        params=dict(serviceKey=unquote(key),bgnde=args.start,endde=args.end,numOfRows=1000,pageNo=page,_type='json')
        requested=datetime.datetime.now(datetime.timezone.utc).isoformat()
        body=fetch_page(params)
        try:
            n=int(body['totalCount'])
            if n<0:raise ValueError
            chunk=(body.get('items') or {}).get('item',[]) or []
            if isinstance(chunk,dict):chunk=[chunk]
            if not isinstance(chunk,list) or any(not isinstance(row,dict) for row in chunk):raise ValueError
        except (KeyError,TypeError,ValueError,AttributeError):
            raise SystemExit('Unexpected API response schema; no snapshot written.') from None
        if total is None:total=n
        if total!=n:raise SystemExit('Result count changed during pagination; rerun a complete snapshot.')
        page_log.append(dict(page=page,requested_at=requested,
            received_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            total_count=n,returned_count=len(chunk)))
        items.extend(chunk)
        print(f'Page {page}: {len(items):,}/{total:,} records',flush=True)
        if page>=max(1,math.ceil(total/1000)):break
        page+=1;time.sleep(.2)
    if len(items)!=total:raise SystemExit('Incomplete pagination; no snapshot written.')
    records=normalize(items);end=datetime.datetime.now(datetime.timezone.utc).isoformat()
    metadata=dict(schema_version=2,source=ENDPOINT,observed_start=start,observed_end=end,
        query={'bgnde':args.start,'endde':args.end},total=total,pages=page,complete=True,
        page_log=page_log,retained_fields=list(FIELDS),
        photo_note='URLs observed at collection time; original intake-time photos and reuse rights are not verified.',
        caveat='Paginated API observation, not an atomic event log; provider reporting delays remain unknown.')
    content=json.dumps(dict(metadata=metadata,records=records),ensure_ascii=False,indent=2)
    write_exclusive(dst,content)
    print(f'Saved {len(records)} records; sha256={hashlib.sha256(content.encode()).hexdigest()}')

def export_csv(snapshot,output,all_species=False):
    """Export API fields and collection times; preserve every outcome state."""
    import io
    snap=json.loads(Path(snapshot).read_text(encoding='utf-8'));meta=snap['metadata']
    if meta.get('complete') is not True:raise ValueError('Only complete snapshots can be exported')
    records=normalize(snap['records'])
    if len(records)!=meta['total']:raise ValueError('Snapshot record count does not match metadata')
    stream=io.StringIO(newline='')
    writer=csv.DictWriter(stream,fieldnames=FIELDS+('snapshot_observed_start','snapshot_observed_end'))
    writer.writeheader();count=0
    for row in records:
        if not all_species and row['upKindNm'] not in {'개','고양이'}:continue
        writer.writerow(dict(row,snapshot_observed_start=meta['observed_start'],
                             snapshot_observed_end=meta['observed_end']));count+=1
    write_exclusive(output,stream.getvalue())
    print(f'Exported {count:,} records to CSV (all outcome states).')
    return count


def transitions(snapshots):
    """Bounds describe an observed status change, not a verified physical event."""
    last={};events=[]
    for snap in sorted(snapshots,key=lambda s:s['metadata']['observed_start']):
        meta=snap['metadata']
        if meta.get('complete') is not True:raise ValueError('Incomplete snapshots cannot define observation intervals')
        for row in normalize(snap['records']):
            ident=row['desertionNo'];previous=last.get(ident);state=row['processState']
            if previous and previous['state']!=state:
                old=previous['state']
                events.append(dict(animal_id=ident,from_state=old,to_state=state,
                    observed_lower=previous['start'],observed_upper=meta['observed_end'],
                    kind='observed_transition' if old in ACTIVE and state in TERMINAL else 'revision_or_reopening',
                    update_time_proxy=row['updTm'],physical_event_date_verified=False))
            elif previous is None and state in TERMINAL:
                events.append(dict(animal_id=ident,from_state=None,to_state=state,observed_lower=None,
                    observed_upper=meta['observed_end'],kind='already_terminal_at_first_observation',
                    update_time_proxy=row['updTm'],physical_event_date_verified=False))
            last[ident]=dict(state=state,start=meta['observed_start'])
    return events

if __name__=='__main__':
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='command',required=True)
    c=sub.add_parser('collect');c.add_argument('--start',required=True);c.add_argument('--end',required=True);c.add_argument('--output',required=True)
    e=sub.add_parser('export-csv');e.add_argument('snapshot');e.add_argument('--output',required=True)
    e.add_argument('--all-species',action='store_true',help='Default: dogs and cats only, as in the report')
    b=sub.add_parser('intervals');b.add_argument('snapshots',nargs='+');b.add_argument('--output',required=True)
    a=p.parse_args()
    if a.command=='collect':collect(a)
    elif a.command=='export-csv':export_csv(a.snapshot,a.output,a.all_species)
    else:
        result=transitions([json.loads(Path(path).read_text()) for path in a.snapshots])
        with Path(a.output).open('x') as stream:json.dump(result,stream,ensure_ascii=False,indent=2)
