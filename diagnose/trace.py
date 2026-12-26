from pathlib import Path as P
import sys
d=P(sys.argv[1])
p=d/'mlxrunner/prefix_cache.go'
s=p.read_text()
if '"fmt"' not in s:s=s.replace('import (','import (\n"fmt"')
def sub(a,b):
 global s
 assert s.count(a)==1,a
 s=s.replace(a,b)
sub('c.rewind(rewindTarget)', '''fmt.Printf("TRACE matched=%d ancestor=%d rewind=%d cold=%v\\n",matched,ancestorOffset,rewindTarget,c.coldPrefill)
 for j,k:=range c.caches{if k!=nil{fmt.Printf("TRACE before %d %T %d\\n",j,k,k.Offset())}}
 c.rewind(rewindTarget)
 for j,k:=range c.caches{if k!=nil{fmt.Printf("TRACE rewound %d %T %d\\n",j,k,k.Offset())}}''')
sub('if !kv.Restore(node.snapshots[j], nodeTarget) {','''ok := kv.Restore(node.snapshots[j], nodeTarget)
 fmt.Printf("TRACE snapshot %d %T edge=%d target=%d ok=%v at=%d\\n",j,kv,node.endOffset,nodeTarget,ok,kv.Offset())
 if !ok {''')
sub('minOff := c.alignCaches()', '''for j,k:=range c.caches{if k!=nil{fmt.Printf("TRACE prealign %d %T %d\\n",j,k,k.Offset())}}
 minOff := c.alignCaches()''')
sub('slog.Warn("failed to restore cache, freeing all caches", "offset", offset)','''fmt.Printf("TRACE failed %T %d -> %d\\n",kv,kv.Offset(),offset)
 slog.Warn("failed to restore cache, freeing all caches", "offset", offset)''')
sub('offset := c.minCacheOffset()\n\tfor _, kv := range c.caches {','''offset := c.minCacheOffset()
 for j, kv := range c.caches {
  if kv!=nil && kv.Offset()!=offset {fmt.Printf("TRACE aligning %d %T %d to %d\\n",j,kv,kv.Offset(),offset)}''')
p.write_text(s)
