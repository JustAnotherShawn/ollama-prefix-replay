// Glimmer 1.5 decoder decisions on constant synthetic inputs, Ollama v0.40.25.
// Set WEIGHTS and OUT. Computation is layer-at-a-time, with no weight conversion.
package glimmer

import (
	"bufio"
	"encoding/binary"
	"fmt"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/nn"
	"math"
	"os"
	"path/filepath"

	"testing"
	"time"
)

const width = 6656
const length = 2340
const cut = 149
const mid = cut + 2048

func waitFor(t *mlxtest.T, file string) string {
	for i := 0; i < 1200; i++ {
		if _, err := os.Stat(file); err == nil {
			return file
		}
		time.Sleep(time.Second)
	}
	t.Fatalf("missing layer input %s", file)
	return ""
}

func TestHistories20858(t *testing.T) {
	const dim = width
	const N = length
	dir := os.Getenv("WEIGHTS")
	out := os.Getenv("OUT")
	if dir == "" || out == "" {
		t.Skip("set WEIGHTS, OUT and FIXTURE")
	}
	input := os.Getenv("FIXTURE")
	if input != "vision" && input != "text" {
		t.Fatal("unknown fixture")
	}
	buf, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		t.Fatal(err)
	}
	cfg, err := parseConfig(buf)
	if err != nil {
		t.Fatal(err)
	}
	if cfg.NumHiddenLayers != 52 || cfg.HiddenSize != dim || cfg.SlidingWindow != 2048 || cfg.QueryScale != 3.87 {
		t.Fatal("checkpoint config")
	}
	raw, err := os.ReadFile(filepath.Join(dir, input+".f32"))
	if err != nil || len(raw) != N*dim*4 {
		t.Fatal(err, len(raw))
	}
	h := make([]float32, N*dim)
	for j := range h {
		h[j] = math.Float32frombits(binary.LittleEndian.Uint32(raw[4*j:]))
	}
	raw = nil
	states := map[string][]float32{}
	f, err := os.OpenFile(filepath.Join(out, "layers.csv"), os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0600)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	log := bufio.NewWriter(f)
	fmt.Fprintln(log, "layer,length,ref,path,changed,relative,max_abs")
	start := time.Now()
	mlxtest.Run(t, func(t *mlxtest.T) {
		t.Logf("fixture=%s gpu=%v", input, mlx.GPUIsAvailable())
		limit := int(cfg.NumHiddenLayers)
		if os.Getenv("SMOKE") == "1" {
			limit = 4
		}
		if os.Getenv("REQUIRE_METAL") == "1" && !mlx.GPUIsAvailable() {
			t.Fatal("no GPU")
		}
		for i := 0; i < limit; i++ {
			file := waitFor(t, filepath.Join(dir, fmt.Sprintf("layer%d.safetensors", i)))
			mlx.Scoped(func() {
				w := map[string]*mlx.Array{}
				for k, a := range mlx.Load(file) {
					w[k] = a
				}
				if len(w) != 12 {
					t.Fatalf("layer %d: got %d tensors", i, len(w))
				}
				get := func(s string) *mlx.Array {
					k := fmt.Sprintf("model.language_model.layers.%d.%s.weight", i, s)
					a := w[k]
					if a == nil || a.DType() != mlx.DTypeBFloat16 {
						t.Fatalf("expected BF16 %s", k)
					}
					return a
				}
				lin := func(s string) nn.LinearLayer { return nn.NewLinear(get(s), nil) }
				sliding := cfg.LayerTypes[i] == "sliding_attention"
				layer := &Layer{
					IsSliding: sliding, UseRope: cfg.NoRopeLayers[i] == 1,
					InputNorm:         shiftedRMSNorm(get("input_layernorm"), cfg.RMSNormEps),
					PostAttentionNorm: shiftedRMSNorm(get("pre_feedforward_layernorm"), cfg.RMSNormEps),
					PostAttnNorm:      shiftedRMSNorm(get("post_attention_layernorm"), cfg.PostNormEps),
					PostFFNNorm:       shiftedRMSNorm(get("post_feedforward_layernorm"), cfg.PostNormEps),
					Attention:         &Attention{QProj: lin("self_attn.q_proj"), KProj: lin("self_attn.k_proj"), VProj: lin("self_attn.v_proj"), OProj: lin("self_attn.o_proj"), OutputGateProj: lin("self_attn.gate_proj")},
					MLP:               &MLP{GateProj: lin("mlp.gate_proj"), UpProj: lin("mlp.up_proj"), DownProj: lin("mlp.down_proj")},
				}

				type edge struct {
					end   int
					value cache.Snapshot
				}
				next := map[string][]float32{}
				var owned []cache.Snapshot
				defer func() {
					for _, ss := range owned {
						ss.Close()
					}
				}()
				// Every path retains only the range it will consume in the next layer.
				// The KV prefix for shorter cases comes from the matching source trajectory.
				run := func(key string, source []edge, ends, save []int, codecRound bool, seed []float32) []edge {
					var c cache.Cache
					if sliding {
						c = cache.NewRotatingKVCache(2048)
					} else {
						c = cache.NewKVCache()
					}
					defer c.Free()
					begin := 0
					for j, b := range source {
						if sliding && j < len(source)-1 {
							continue
						}
						if !codecRound {
							if !c.Restore(b.value, b.end) {
								t.Fatal("native restore", key, b.end)
							}
						} else {
							mlx.Scoped(func() {
								codec := c.(cache.SnapshotCodec)
								d := codec.SnapshotData(b.value)

								if !codec.RestoreData(d, b.end) {
									t.Fatal("codec restore", key, b.end)
								}
							})
						}
						if c.Offset() != b.end {
							t.Fatal("offset", key)
						}
						begin = b.end
					}
					if len(save) > 0 {
						c.PrepareSnapshots(save)
					}
					end := ends[len(ends)-1]
					data := states[key]
					if i == 0 {
						data = h[begin*dim : end*dim]
					}
					if seed != nil {
						data = seed
					}
					if len(data) != (end-begin)*dim || next[key] != nil {
						t.Fatalf("range %s", key)
					}
					outbuf := make([]float32, len(data))
					pos := begin
					for _, e := range ends {
						n := e - pos
						if n < 1 {
							t.Fatal("empty chunk")
						}
						lo, hi := (pos-begin)*dim, (e-begin)*dim
						mlx.Scoped(func() {
							b := &batch.Batch{InputIDs: mlx.Zeros(mlx.DTypeInt32, 1, n), SeqOffsets: []int32{int32(pos)}, SeqQueryLens: []int32{int32(n)}}
							x := mlx.FromValues(data[lo:hi], 1, n, dim).AsType(mlx.DTypeBFloat16)
							y := layer.Forward(x, b, c, mlx.FromValues(b.SeqOffsets, 1), 1, int32(n), &cfg)
							if y.DType() != mlx.DTypeBFloat16 {
								t.Fatal("residual dtype")
							}
							v := y.AsType(mlx.DTypeFloat32)
							mlx.Eval(append(c.State(), v)...)
							if copy(outbuf[lo:hi], v.Floats()) != n*dim || c.Offset() != e {
								t.Fatalf("shape or offset %s", key)
							}
						})
						pos = e
					}
					next[key] = outbuf
					captures := c.TakeSnapshots()
					if len(captures) != len(save) {
						t.Fatal("captures")
					}
					history := append([]edge(nil), source...)
					for j, snap := range captures {
						if snap == nil {
							t.Fatal("nil snapshot")
						}
						history = append(history, edge{save[j], snap})
						owned = append(owned, snap)
					}
					return history
				}
				compare := func(n int, ref, other string, a, b []float32) {
					if len(a) != dim || len(b) != dim {
						t.Fatal("bad seed width")
					}
					count := 0
					d, s, peak := 0., 0., 0.
					for j, y := range a {
						x := float64(y)
						diff := float64(b[j]) - x
						if diff != 0 {
							count++
						}
						peak = max(peak, math.Abs(diff))
						s += x * x
						d += diff * diff
					}
					r := math.Sqrt(d / s)
					if math.IsNaN(r) || math.IsInf(r, 0) {
						t.Fatal("nonfinite")
					}
					fmt.Fprintf(log, "%d,%d,%s,%s,%d,%.11g,%.11g\n", i+1, n, ref, other, count, r, peak)
				}

				const n = 2287
				// First real prefill. Capture 149 inside a 2048-wide call. Keep a live
				// eight-row verification after the whole prefill as a numerical control.
				cold := run("coldLive", nil, []int{2048, n - 1, n + 7}, []int{cut, 2048, n - 4, n - 1}, false, nil)
				warm := run("warmLive", cold[:1], []int{mid, n - 1, n + 7}, []int{mid, n - 4, n - 1}, false, nil)
				for _, test := range []struct {
					name    string
					history []edge
					off     int
				}{
					{"cold", cold, 0}, {"warm", warm, cut}} {
					tag, hist, off := test.name, test.history, test.off
					suffix := run(tag+"Tail", hist[:3], []int{n - 1}, []int{n - 1}, false, nil)
					live := next[tag+"Live"][(n-1-off)*dim:]
					for _, count := range []int{1, 8} {
						num := fmt.Sprint(count)
						for _, path := range []string{"Seed", "Four", "Codec"} {
							key := tag + path + num
							src := hist
							if path == "Four" {
								src = suffix
							}
							run(key, src, []int{n - 1 + count}, nil, path == "Codec", nil)
						}
						ref := tag + "Seed" + num
						for _, p := range []string{tag + "Four" + num, tag + "Codec" + num} {
							compare(n, ref, p, next[ref][:dim], next[p][:dim])
						}
						if count == 8 {
							compare(n, tag+"Live", ref, live[:dim], next[ref][:dim])
							compare(n, tag+"Seed1", ref, next[tag+"Seed1"], next[ref][:dim])
						}
					}
				}
				for _, num := range []string{"1", "8"} {
					compare(n, "coldSeed"+num, "warmSeed"+num, next["coldSeed"+num][:dim], next["warmSeed"+num][:dim])
				}
				states = next
				if err := log.Flush(); err != nil {
					t.Fatal(err)
				}
			})
			mlx.ClearCache()
			t.Logf("layer=%d elapsed=%.1fs", i+1, time.Since(start).Seconds())
		}
	})
	for k, v := range states {
		if k == "coldTail" || k == "warmTail" {
			continue
		}
		if k == "coldLive" || k == "warmLive" {
			v = v[len(v)-8*dim:]
		}
		f, err := os.OpenFile(filepath.Join(out, k+".f32"), os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0600)
		if err != nil {
			t.Fatal(err)
		}
		if err = binary.Write(f, binary.LittleEndian, v); err != nil {
			t.Fatal(err)
		}
		if err = f.Close(); err != nil {
			t.Fatal(err)
		}
	}
}
