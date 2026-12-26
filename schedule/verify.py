"""Check recorded CPU run without Ollama, external dependencies or a model."""
import sys,re
from pathlib import Path
if not __debug__:raise RuntimeError('enable assertions')
lines=Path(sys.argv[1] if len(sys.argv)>1 else 'results.log').read_text().splitlines()
assert lines[-1]=='PASS'
assert sum(x.startswith('--- PASS: Test') for x in lines)==9
assert 'GUARD lookahead=1 fallback=stock' in lines
cases={};disk={}
for line in lines:
 if not line.startswith(('CASE ','DISK ')):continue
 a=dict(re.findall(r'(\w+)=(\[[^\]]*\]|\S+)',line))
 n=int(a['n']);m=a['mode']; b=int(a.get('budget','9'))
 assert int(a['rows'])>=1 and len(a['digest'])==64 and int(a['digest'],16)>=0
 assert (int(a['selections'])>0)==(b>1)
 assert len(a['output'])==b
 if line.startswith('CASE'):
  k=n,b,m,a['history'],int(a['step'])
  assert k not in cases;cases[k]=a
 else:
  k=n,m,int(a['pass'])
  assert k not in disk;disk[k]=a
params={(n,b) for n in (197,2340) for b in (1,9,16)}
lengths=[2340]
if any(k[0]==23244 for k in cases):params.add((23244,9));lengths.append(23244)
assert len(cases)==8*len(params) and len(disk)==4*len(lengths)
for n,b in sorted(params):
 cold=cases[n,b,'stock','empty',0]
 for m in ('stock','candidate'):
  for h in ('empty','donor'):
   for step in (0,1):
    a=cases[n,b,m,h,step]
    want=n-1 if step and (n<2048 or m=='candidate') else 149 if not step and h=='donor' and m=='stock' else 0
    assert int(a['reuse'])==want
    assert a['output']==cold['output']
    agree=a['digest']==cold['digest']
    assert (a['scores']=='true')==agree
    if m=='candidate':
     assert agree and a['first']=='true'
     assert a['prefill']==('[]' if step else cold['prefill']) and a['decode']==cold['decode']
    if m=='stock' and h=='donor' and not step:assert not agree and a['first']=='false'
for n in lengths:
 cold=cases[n,9,'stock','empty',0]
 for m in ('stock','candidate'):
  for step in (0,1):
   a=disk[n,m,step]
   assert int(a['reuse'])==(0 if not step else n-1 if m=='candidate' else n-4)
   assert a['output']==cold['output']
   agree=not step or m=='candidate'
   assert (a['digest']==cold['digest'])==agree
   assert (a['first']=='true')==agree and (a['scores']=='true')==agree
 digests={cold['digest'],cases[n,9,'stock','donor',0]['digest'],disk[n,'stock',1]['digest']}
 print('Positions',n,'distinct stock score traces',len(digests))
 assert len(digests)==3
print('Matched cold output and scores for',len(cases)//2,'candidate memory runs and',len(disk)//2,'candidate disk-control runs. Measured target requests',len(cases)+len(disk))
