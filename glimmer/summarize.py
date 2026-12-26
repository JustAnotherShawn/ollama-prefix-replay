"""Compute per-history results directly from the recorded output vectors."""
import csv,hashlib,sys,shutil,json
from pathlib import Path as P
import numpy as np
if not __debug__:raise RuntimeError("enable assertions")
src,inputs,out=map(P,sys.argv[1:4]);out.mkdir(exist_ok=True,parents=True)
tok=json.loads((inputs/'tokenizer.json').read_text())['model']['vocab']
inv={i:t for t,i in tok.items()}
ref=int(np.load(inputs/'inputs.npz')['ids'][2287])
assert ref==13688 and inv[ref]=='005'
for f,test in [('run.log','TestHistories20858'),('head.log','TestHistoryHead20858')]:
 t=(src/f).read_text()
 assert '--- PASS: '+test in t and 'FAIL' not in t
 if f=='run.log':
  assert 'gpu=true' in t or 'gpu=false' in t
  (out/'backend.txt').write_text('metal\n' if 'gpu=true' in t else 'cpu\n')
shutil.copyfile(src/'layers.csv',out/'layers.csv')
V={};winners={}
def digest(x):return hashlib.sha256(x).hexdigest()
with (out/'scores.csv').open('w') as a:
 z=csv.writer(a,lineterminator='\n')
 z.writerow(['path','rows','scores','token','piece','runner','margin','recorded','recorded_rank','digest','norm_digest'])
 for t in csv.DictReader(open(src/'readout/choices.csv')):
  p=t['path'];k=int(t['choice']);assert t['length']=='2287'
  b=(src/'readout'/('2287-'+p+'.bin')).read_bytes()
  norm=(src/'readout'/('2287-'+p+'.norm')).read_bytes()
  v=np.frombuffer(b,'<f4')
  assert len(v)==202048 and len(norm)==6656*4 and np.isfinite(v).all() and v[k]==np.max(v)
  assert inv[k].isdigit()
  other=np.max(np.delete(v,k))
  j=next(q for q in np.flatnonzero(v==other) if q!=k)
  V[p]=v;winners[p]=k
  z.writerow([p,t['project_rows'],len(v),k,inv[k],inv[j],float(v[k])-float(other),inv[ref],int(sum(v>v[ref]))+1,digest(b),digest(norm)])
assert len(V)==22
with (out/'pairs.csv').open('w') as a:
 z=csv.writer(a,lineterminator='\n')
 z.writerow(['test','reference','variant','changed','abs_max','winner_changed'])
 def pair(kind,left,right):
  x=V[left];y=V[right];n=int(np.count_nonzero(x!=y))
  z.writerow([kind,left,right,n,float(np.max(np.abs(x.astype('f8')-y))),int(winners[left]!=winners[right])])
 for base in ['cold','warm']:
  pair('preseed',base+'Live',base+'Seed8')
  pair('verification_width',base+'Seed1',base+'Seed8')
  pair('decoder_width',base+'Seed1',base+'Seed8Fixed')
  for w in ['1','8']:
   pair('replay_three',base+'Seed'+w,base+'Four'+w)
   pair('codec',base+'Seed'+w,base+'Codec'+w)
  for b in ['Live','Seed8','Four8','Codec8']:
   pair('head_only',base+b+'Fixed',base+b)
 for w in ['1','8']:pair('donor','coldSeed'+w,'warmSeed'+w)
for p in ['coldLive','coldSeed8','warmLive','warmSeed8','warmFour8']:
 print(p,inv[winners[p]],int(np.count_nonzero(V[p]!=V['warmLive'])))
