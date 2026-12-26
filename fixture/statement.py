"""Ollama 20858 six-page synthetic statement. All computation offline except the explicit send command."""
import argparse
import base64
import hashlib
import http.client
import io
import json
import re
from decimal import Decimal
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

MODEL = 'muse-glimmer-1.5:30b'
PROMPT = (
    'Extract this six-page fictional ledger into the specified JSON. Include every transaction '
    'in page and row order with its exact reference, ISO date and signed USD amount. '
    'Include all six page totals in order. Keep each number in dollars, including the cents. '
    'Never count summaries or balances as transactions. Copy the statement ID and currency.'
)

def obj(fields, optional=()):
    return dict(type='object', properties=fields, required=[k for k in fields if k not in optional],
                additionalProperties=False)

string = dict(type='string')
number = dict(type='number')
SCHEMA = obj(dict(
    statement_id=string, currency=string,
    transactions=dict(type='array', items=obj(dict(reference=string, date=string, amount=number))),
    page_totals=dict(type='array', items=obj(dict(page=dict(type='integer'), total=number))),
), optional=('transactions',))

def truth(n):
    cents = [12005, -175, 30428, 4900, 309, 80210, -2899, 7880, 5911, -12001, 901]
    tx = [dict(reference=f'LX-{i+31:03}', date=f'2026-01-{i*2+2:02}', amount=v/100)
          for i, v in enumerate(cents[:n])]
    groups = [(0,2), (2,4), (4,6), (6,8), (8,n-1), (n-1,n)]
    totals = [dict(page=p, total=sum(cents[a:b])/100) for p,(a,b) in enumerate(groups,1)]
    return dict(statement_id='SYN-2601-'+('A' if n==10 else 'B'), currency='USD',
                transactions=tx, page_totals=totals), groups

def render(n, dpi, width=None, height=None):
    w, h = width or round(8.5*dpi), height or round(11*dpi)
    if (width is None)!=(height is None) or not (500<=w<=3300 and 660<=h<=4300 and 0.74<=w/h<=0.8):
        raise ValueError('Supply both width and height in portrait Letter proportions, or use --dpi 72 to 360')
    data, groups = truth(n)
    ink, jade, muted = '#192e43', '#106457', '#435d72'
    fonts = {}
    for page,(a,b) in enumerate(groups,1):
        im = Image.new('RGB',(w,h),'white')
        g = ImageDraw.Draw(im)
        def point(x,y):return round(w*x/612),round(h*y/792)
        def rect(x,y,u,v,c):g.rectangle((point(x,y),point(u,v)),fill=c)
        def text(x,y,s,size=12,c=ink,bold=False,right=False):
            k = (size,bold)
            if k not in fonts:
                fonts[k] = ImageFont.truetype('Arial Bold.ttf' if bold else 'Arial.ttf',round(w*size/612))
            g.text(point(x,y),s,font=fonts[k],anchor='rt' if right else 'lt',fill=c)
        rect(0,0,612,8,jade)
        text(46,44,'EXAMPLE LEDGER',12,jade,True)
        text(566,44,'SYNTHETIC TEST DATA',10,muted,True,True)
        text(46,84,'Account activity',31,ink,True)
        text(46,132,'01 January to 31 January 2026',13,muted)
        text(566,132,f'Page {page} of 6',13,muted,False,True)
        rect(46,176,566,246,'#edf4f3')
        for x,label,value in [(60,'STATEMENT ID',data['statement_id']),(266,'CURRENCY','USD'),(424,'ENTRIES',str(b-a))]:
            text(x,190,label,10,muted,True)
            text(x,211,value,15,ink,True)
        text(46,288,'Transactions',19,ink,True)
        rect(46,330,566,364,ink)
        for x,s in [(60,'Date'),(210,'Reference'),(350,'Category'),(552,'Amount (USD)')]:
            text(x,342,s,11,'white',True,x==552)
        for j,t in enumerate(data['transactions'][a:b]):
            y = 386+j*57
            for x,s in [(60,t['date']),(210,t['reference']),(350,'Credit' if t['amount']<0 else 'Charge'),
                        (552,f"{t['amount']:.2f}")]:
                text(x,y,s,13,ink,x==552,x==552)
            rect(46,y+34,566,y+35,'#ccd8da')
        rect(46,506,566,554,'#e0f1eb')
        text(60,524,'Page total (USD)',13,jade,True)
        text(552,524,f"{data['page_totals'][page-1]['total']:.2f}",13,jade,True,True)
        text(46,614,'Reading this statement',12,ink,True)
        text(46,642,'Amounts are in dollars. Credits carry a minus sign.',12,muted)
        text(46,664,'Each page total covers only the entries shown on that page.',12,muted)
        rect(46,724,566,725,'#ccd8da')
        text(46,743,'Fictional records for software testing',10,muted)
        text(566,743,f'{page} / 6',10,muted,False,True)
        buf = io.BytesIO()
        im.save(buf,format='PNG',dpi=(dpi,dpi))
        yield buf.getvalue()

def encode(o):
    return json.dumps(o,sort_keys=True,separators=(',',':'),allow_nan=False).encode()

def digest(b):
    return hashlib.sha256(b).hexdigest()

def payload(images,probe):
    d = dict(model=MODEL, messages=[dict(role='user', content=PROMPT,
             images=[base64.b64encode(img).decode('ascii') for img in images])],
             stream=False, think=False, keep_alive='30m', format=SCHEMA,
             options=dict(temperature=0,num_ctx=32768,num_predict=8192))
    if probe:d.update(logprobs=True,top_logprobs=0)
    return encode(d)

def reject(v):raise ValueError('Invalid JSON number')

def unique(pairs):
    d = dict(pairs)
    if len(d)!=len(pairs):raise ValueError('Duplicate key')
    return d

def parse(body):
    return json.loads(body,parse_float=Decimal,parse_constant=reject,object_pairs_hook=unique)

def compare(expected,body):
    expected=parse(encode(expected))
    try:d=parse(body)
    except (ValueError,TypeError,RecursionError):return dict(exact=False,errors=['invalid_json'])
    if not isinstance(d,dict):return dict(exact=False,errors=['object_expected'])
    errors=[]
    def num(v):return type(v) in (int,Decimal)
    if set(d)-set(expected):errors.append('unexpected_fields')
    for k in ['statement_id','currency']:
        if d.get(k)!=expected[k]:errors.append(k)
    report={}
    for k in ('transactions','page_totals'):
        rows=d.get(k)
        report[k]=len(rows) if isinstance(rows,list) else None
        if not isinstance(rows,list):
            errors.append(k+'_missing_or_invalid')
            continue
        if len(rows)!=len(expected[k]):errors.append(k+'_count')
        for i,row in enumerate(rows):
            if i>=len(expected[k]):
                errors.append(f'{k}_{i+1}_extra')
                continue
            ref=expected[k][i]
            if not isinstance(row,dict) or set(row)!=set(ref):
                errors.append(f'{k}_{i+1}_shape')
                continue
            for key,v in ref.items():
                a=row[key]
                if a!=v or (num(v) and not num(a)):
                    errors.append(f'{k}_{i+1}_{key}')
    return dict(exact=not errors,errors=errors,**report)

def score_reply(truth,response):
    msg=response.get('message')
    if not isinstance(msg,dict) or not isinstance(msg.get('content'),str):raise ValueError('Missing chat response')
    content=msg['content']
    result=dict(content_sha256=digest(content.encode()),score=compare(truth,content))
    for k in ('prompt_eval_count','eval_count','done','done_reason','prompt_eval_duration','eval_duration'):
        result[k]=response.get(k)
    result['finished']=response.get('done') is True and response.get('done_reason')=='stop'
    return result

def send(port,data):
    # Fixed IPv4 loopback, no proxy discovery, redirects or automatic retries.
    conn=http.client.HTTPConnection('127.0.0.1',port,timeout=1800)
    try:
        conn.request('POST','/api/chat',data,{'Content-Type':'application/json'})
        r=conn.getresponse()
        if r.status!=200:raise RuntimeError(f'HTTP {r.status}, check local Ollama logs')
        reply=json.loads(r.read(32*1024*1024))
        if not isinstance(reply,dict) or 'error' in reply:raise ValueError('Malformed reply or runner error')
        return reply
    finally:conn.close()

def route(log):
    # Explicitly pasted single-line diagnostic. Never derive a route from output or timing.
    match=re.search(r'\btotal=(\d+)\s+matched=(\d+)\s+cached=(\d+)\s+left=(\d+)\b',log)
    if not match:raise ValueError('Expect total=... matched=... cached=... left=...')
    total,matched,cached,left=map(int,match.groups())
    if not (cached<=matched<=total and total==cached+left):raise ValueError('Inconsistent token counts')
    return dict(total=total,matched=matched,cached=cached,left=left)

def test():
    if not __debug__:raise RuntimeError('Enable assertions')
    for n in [10,11]:
        t,g=truth(n)
        assert len(t['transactions'])==n and [i for a,b in g for i in range(a,b)]==list(range(n))
        assert all(sum(Decimal(str(tx['amount'])) for tx in t['transactions'][a:b])==
                   Decimal(str(t['page_totals'][i]['total'])) for i,(a,b) in enumerate(g))
        ims=list(render(n,180))
        assert len(ims)==len(set(ims))==6 and ims==list(render(n,180))
        for img in ims:
            with Image.open(io.BytesIO(img)) as o:
                assert o.size==(1530,1980) and abs(o.info['dpi'][0]-180)<0.1
                o.verify()
        base=payload(ims,False)
        assert base==payload(ims,False)
        probed=json.loads(payload(ims,True))
        assert probed.pop('logprobs') and probed.pop('top_logprobs')==0 and encode(probed)==base
        def check(data):
            answer=dict(message=dict(content=encode(data).decode()),prompt_eval_count=100,eval_count=40,
                        done=True,done_reason='stop')
            return score_reply(t,answer)['score']
        assert check(t)['exact']
        missing=t.copy()
        del missing['transactions']
        assert check(missing)['errors']==['transactions_missing_or_invalid']
        extra=dict(t,transactions=t['transactions']+[dict(t['transactions'][0],amount=12005)])
        assert not check(extra)['exact'] and check(extra)['transactions']==n+1
        for val in [12005,'120.05',True,None]:
            bad=truth(n)[0]
            bad['transactions'][0]['amount']=val
            assert check(bad)['errors']==['transactions_1_amount']
        reversed_rows=dict(t, transactions=list(reversed(t['transactions'])))
        assert not check(reversed_rows)['exact']
        for bad in ['[]','{}','{"x":2,"x":3}','{"x":NaN}','{']:
            assert not compare(t,bad)['exact']
        print(f'PASS {n} transactions, 6 totals, 6 repeatable 1530x1980 PNGs, '
              f'request sha256 {digest(base)}, offline scoring controls')
    # Mock the HTTP layer completely. Exercise request construction without a socket.
    from unittest.mock import patch
    with patch.object(http.client,'HTTPConnection') as connection:
        fake=connection.return_value
        response=fake.getresponse.return_value
        response.status=200
        response.read.return_value=encode(dict(message=dict(content=encode(t).decode()),
                                               prompt_eval_count=10,eval_count=5,
                                               done=True,done_reason='stop'))
        answer=send(11434,base)
        connection.assert_called_once_with('127.0.0.1',11434,timeout=1800)
        fake.request.assert_called_once_with('POST','/api/chat',base,{'Content-Type':'application/json'})
        fake.close.assert_called_once()
        assert score_reply(t,answer)['score']['exact']
        response.status=302
        try:send(11434,base)
        except RuntimeError:pass
        else:raise AssertionError('redirect accepted')
        assert fake.request.call_count==2
    print('PASS mocked loopback transport and rejected redirect, no socket opened')
    for cached in [0,149,23240]:
        assert route(f'total=23244 matched={cached} cached={cached} left={23244-cached}')['cached']==cached
    try:route('total=23244 matched=23240 cached=23240 left=9')
    except ValueError:pass
    else:raise AssertionError('inconsistent counts accepted')
    print('PASS three explicit log-count examples, no API calls')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    sp=p.add_subparsers(dest='mode',required=True)
    sp.add_parser('self-test')
    parser=sp.add_parser('route')
    parser.add_argument('line',help='Paste only the four log counts, in order')
    parser=sp.add_parser('score')
    parser.add_argument('response',type=Path,help='An Ollama non-streaming JSON response')
    parser.add_argument('--rows',type=int,choices=(10,11),default=10)
    for mode in ['make','send']:
        parser=sp.add_parser(mode)
        parser.add_argument('out',type=Path,help='New output directory')
        parser.add_argument('--rows',type=int,choices=(10,11),default=10)
        parser.add_argument('--dpi',type=int,default=180)
        parser.add_argument('--width',type=int)
        parser.add_argument('--height',type=int)
        parser.add_argument('--probe-logprobs',action='store_true')
        if mode=='send':
            parser.add_argument('--confirm-local',action='store_true',required=True)
            parser.add_argument('--port',type=int,default=11434)
    a=p.parse_args()
    if a.mode=='self-test':return test()
    if a.mode=='route':return print(json.dumps(route(a.line)))
    t=truth(a.rows)[0]
    if a.mode=='score':
        return print(json.dumps(score_reply(t,json.loads(a.response.read_bytes())),indent=2))
    if not 72<=a.dpi<=360:p.error('DPI range is 72 to 360')
    images=list(render(a.rows,a.dpi,a.width,a.height))
    data=payload(images,a.probe_logprobs)
    meta=dict(rows=a.rows,dpi=a.dpi,dimensions=Image.open(io.BytesIO(images[0])).size,model=MODEL,
              probe_logprobs=a.probe_logprobs,request_sha256=digest(data),image_sha256=list(map(digest,images)))
    a.out.mkdir()
    def write(name,body):
        with (a.out/name).open('x') as f:json.dump(body,f,indent=2,allow_nan=False)
    write('manifest.json',meta)
    write('truth.json',t)
    if a.mode=='make':
        for i,buf in enumerate(images,1):(a.out/f'page-{i}.png').write_bytes(buf)
        req=json.loads(data)
        del req['messages'][0]['images']
        write('template-without-images.json',req)
        print(json.dumps(meta,indent=2))
    else:
        response=send(a.port,data)
        write('response.json',response)
        result=score_reply(t,response)
        write('score.json',result)
        print(json.dumps(result,indent=2))

if __name__=='__main__':main()
