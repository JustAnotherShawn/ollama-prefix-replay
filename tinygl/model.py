"""Use v0.40.25's small runner fixture to construct a real Glimmer + DFlash2 graph."""
from pathlib import Path as P
import json,sys,shutil,subprocess
top,here,d=map(P,sys.argv[1:4])
mode=sys.argv[4]
o=top/'ollama'
r='mlxrunner/ripple_test.go'
files=[]
if mode=='candidate':
 patch=here.parent/'schedule/cold-prefill.patch'
 files=[s[6:] for s in patch.read_text().splitlines() if s.startswith('--- a/')]
 for f in files:
  assert f.startswith('mlxrunner/') and '..' not in P(f).parts
  (d/f).parent.mkdir(exist_ok=True,parents=True);shutil.copyfile(o/f,d/f)
 subprocess.run(['patch','-p1','-i',str(patch)],cwd=d,check=True)
s=(o/r).read_text()
s=s.replace('r.spec.draftKV[1].(*cache.RotatingKVCache)','r.spec.draftKV[1].(*cache.KVCache)')
s=s.replace('RicursiveForCausalLM','MuseGlimmerForConditionalGeneration').replace('model/ripple','model/glimmer').replace('*ripple.Model','*glimmer.Model').replace('"model_family":"ripple"','"model_family":"glimmer"')
s=s.replace('"sliding_window": 3,','"sliding_window": 2048,').replace('"sliding_window": 4,','"sliding_window": 2048,').replace('"max_position_embeddings": 64,','"max_position_embeddings": 32768,')
s=s.replace('"use_valres": true, "use_gated_attention": true, "gate_full_precision": true,','''"use_attn_output_gate":true,"no_rope_layers":[]int{1,0,1},"qk_scale_factor":7.74,"use_qk_norm":true,
   "normalize_tok_embeddings":true,"output_soft_cap_temp":20.0,"eos_token_id":[]int{17,18},''')
s=s.replace('"self_attn.g_proj.weight"','"self_attn.gate_proj.weight"').replace('"pre_feedforward_layernorm.weight"','"post_attn_norm.weight"').replace('"post_feedforward_layernorm.weight"','"post_ffn_norm.weight"')
s=s.replace(', "self_attn.q_norm.weight": {4}', '').replace('"self_attn.k_norm.weight": {4}, "self_attn.value_res_lambda": {1},','')
s=s.replace('tokenizer, err := json.Marshal(map[string]any{','''var special []map[string]any
 for id, name:=range []string{"<|start|>","<|message|>","<|eom|>","<|eot|>","<|end_of_text|>"}{
    delete(vocab,string(rune('a'+14+id)))
    special=append(special,map[string]any{"id":id+14,"content":name,"special":true})
 }
 tokenizer, err := json.Marshal(map[string]any{
 "added_tokens":special,''')
s=s.replace('map[string][]byte{"config.json": config,','map[string][]byte{"generation_config.json":[]byte(`{"eos_token_id":[17,18]}`),"config.json": config,')
s=s.replace('weights[name] = mlx.FromValues(tensor.data, tensor.shape...)','weights[name] = mlx.FromValues(tensor.data, tensor.shape...).AsType(mlx.DTypeBFloat16)').replace('weights["draft."+name] = mlx.FromValues(values, dims...)','weights["draft."+name] = mlx.FromValues(values, dims...).AsType(mlx.DTypeBFloat16)')
(d/r).parent.mkdir(exist_ok=True,parents=True);(d/r).write_text(s)
m={str(o/f):str(d/f) for f in files+[r]}
test='tiny_glimmer20858_test.go'
assert not (o/'mlxrunner'/test).exists()
m[str(o/'mlxrunner'/test)]=str(here/test)
(d/'overlay.json').write_text(json.dumps({'Replace':m}))
