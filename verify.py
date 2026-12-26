"""Check the archived observations without Ollama, devices or model weights."""
from pathlib import Path as P
import csv,re,sys,subprocess,hashlib,collections
if not __debug__:raise RuntimeError('run without -O')
root=P(__file__).resolve().parent
e=root/'evidence'
def table(file):return list(csv.DictReader(file.open()))
def parse(p):
 groups=collections.defaultdict(list)
 for line in p.read_text().splitlines():
  if not line.startswith('ROW '):continue
  z=dict(re.findall(r'(\w+)=("[^"]*"|\[[^\]]*\]|\S+)',line))
  for name in ['pre','verify']:z[name]=[int(t) for t in z[name][1:-1].split()]
  for key in ['first','scores']:assert len(z[key])==64 and int(z[key],16)>=0
  n=int(z['n']); parked=z['park']=='true'
  assert z['verify'][0]==(1 if parked else 8) and (int(z['select'])==0)==parked
  assert int(z['cached'])+sum(z['pre'])==n-1
  assert z['generated']=='9'
  groups[n,parked].append(z)
 assert p.read_text().rstrip().endswith('PASS')
 assert set(groups)=={(n,m) for n in (197,2287,2340) for m in (0,1)}|{(23244,0)}
 return groups
def scheduler(backend):
 d=e/backend/'runner'
 x,y=[parse(d/(m+'.log')) for m in ('stock','candidate')]
 for name in ('stock','candidate'):
  lines=(d/(name+'.events')).read_text()
  assert lines.count('WARN restore_failed')==(10 if name=='stock' else 0)
  assert 'MuseGlimmerForConditionalGeneration' in lines and 'DFlash2DraftModel' in lines
  if backend=='metal':assert 'BACKEND Metal variant '+name in lines
 for key,g in x.items():
  n,parked=key
  disk=n>=2048 and not parked
  assert len(y[key])==len(g)==4+disk
  assert [(z['donor'],z['step']) for z in g]==[(z['donor'],z['step']) for z in y[key]]
  assert [int(z['cached']) for z in g]==[0,n-1 if n==197 else 0]+([n-4] if disk else [])+[149,n-1 if n==197 else 0]
  assert [int(z['cached']) for z in y[key]]==[0,n-1]+([n-1] if disk else [])+[0,n-1]
  assert all(z['pre']==(g[0]['pre'] if z['step']=='0' else []) for z in y[key])
  for field in ['verify','first','scores','text']:
   assert all(z[field]==g[0][field] for z in y[key]),(backend,key,field)
  assert all(z['text']==g[0]['text'] for z in g)
  if n==23244:
   assert g[0]['pre']==[2048]*11+[715] and g[2]['pre']==[3] and g[3]['pre']==[2048]*11+[566]
   assert len(set(z['scores'] for z in g))==(2 if backend=='metal' else 3)
   print(backend,n,'different score traces, stock and candidate:',len(set(z['scores'] for z in g)),len(set(z['scores'] for z in y[key])))
 assert sum(map(len,y.values()))==31
def large(backend):
 d=e/backend/'decoder'
 assert (d/'backend.txt').read_text().strip()==backend
 rows=table(d/'layers.csv')
 assert len(rows)==728 and len({(z['layer'],z['ref'],z['path']) for z in rows})==728
 assert {int(z['layer']) for z in rows}==set(range(1,53))
 for z in rows:
  if z['ref'].endswith('Live') or 'Codec' in z['path']:assert int(z['changed'])==0
 v={z['path']:z for z in table(d/'scores.csv')}
 assert len(v)==22
 assert all(int(z['scores'])==202048 and z['recorded']=='005' and float(z['margin'])>=0 for z in v.values())
 pairs=table(d/'pairs.csv');assert len(pairs)==24
 for t in pairs:
  a,b=[v[t[q]] for q in ['reference','variant']]
  assert (a['digest']==b['digest'])==(int(t['changed'])==0)
  assert int(t['winner_changed'])==(a['token']!=b['token'])
  if t['test'] in ('codec','preseed'):
   assert int(t['changed'])==0 and a['norm_digest']==b['norm_digest']
 if backend=='metal':
  assert [v[name]['piece'] for name in ('coldLive','coldSeed8','warmLive','warmFour8','warmSeed8','warmCodec8')]==['003','003','001','003','001','001']
  assert int(next(t['changed'] for t in pairs if t['variant']=='warmFour8'))==201317
 print(backend,'2287, cold / after 149 / replay four / pre-seed',*[v[k]['piece'] for k in ['coldLive','warmLive','warmFour8','warmSeed8']])
if __name__=='__main__':
 for b in ['metal','cpu']:
  scheduler(b)
  if '--small' not in sys.argv or b=='metal':large(b)
 for name in ['schedule','diagnose']:
  assert (root/name/'cold-prefill.patch').read_bytes()==(root/'cold-prefill.patch').read_bytes()
 subprocess.run([sys.executable,'-B','verify.py'],cwd=root/'schedule',check=True)
 print('Recorded checks passed')
