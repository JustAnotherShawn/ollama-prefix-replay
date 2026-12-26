// Standalone diagnostic for the 23,244-token, 149-token split described in #20858.
// Copy to mlxrunner/cache/ in Ollama v0.40.25. No model or private data is used.
package cache

import (
	"fmt"
	"math"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/nn"
)

func TestReuse20858(t *testing.T) {
	for _, dim := range []int{16, 128} {
		t.Run(fmt.Sprintf("D%d", dim), func(t *testing.T) { diagnosticReuse20858(t, dim) })
	}
}

func diagnosticReuse20858(t *testing.T, dim int) {
	const total, chunk, sliding = 23244, 2048, 2048
	const short, tail = 149, total - 4
	if err := mlx.CheckInit(); err != nil {
		t.Fatalf("MLX is required for this diagnostic: %v", err)
	}
	// Values are exact multiples of 1/128, representable by both BF16 and FP32.
	// They depend only on the absolute position, never on the execution plan.
	values := func(seed uint32) []float32 {
		a := make([]float32, total*dim)
		for i := range a {
			seed = 1664525*seed + 1013904223
			a[i] = float32(int(seed>>24)-128) / 128
		}
		return a
	}
	qs, ks, vs := values(31), values(191), values(7001)
	for _, dt := range []mlx.DType{mlx.DTypeFloat32, mlx.DTypeBFloat16} {
		mlxtest.RunSubtest(t, dt.String(), func(t *mlxtest.T) {
			scale := float32(1 / math.Sqrt(float64(dim)))
			run := func(start, split int, snap Snapshot, capture bool) ([]float32, []Snapshot) {
				c := NewRotatingKVCache(sliding)
				defer c.Free()
				if snap != nil && !c.Restore(snap, start) {
					t.Fatalf("restore failed at %d", start)
				}
				if c.Offset() != start {
					t.Fatalf("got offset %d, wanted %d", c.Offset(), start)
				}
				if capture {
					c.PrepareSnapshots([]int{short, tail})
				}
				result := make([]float32, total*dim)
				for pos := start; pos < total; {
					end := min(pos+chunk, total-1)
					if pos < split {
						end = min(end, split)
					}
					if pos == total-1 {
						end = total
					} // decode seed
					mlx.Scoped(func() {
						b := newKVBatch(pos, end-pos)
						tensor := func(source []float32) *mlx.Array {
							return mlx.FromValues(source[pos*dim:end*dim], 1, 1, end-pos, dim).AsType(dt)
						}
						kv := c.Update(b, tensor(ks), tensor(vs))
						o := nn.ScaledDotProductAttention(b, tensor(qs), scale, nn.WithKVHistory(kv), nn.WithMask(nn.CausalMask())).AsType(mlx.DTypeFloat32)
						mlx.Eval(o)
						if c.Offset() != end {
							t.Fatalf("offset %d, wanted %d", c.Offset(), end)
						}
						if n := copy(result[pos*dim:end*dim], o.Floats()); n != (end-pos)*dim {
							t.Fatalf("copied %d values", n)
						}
					})
					pos = end
				}
				if !capture {
					return result, nil
				}
				ss := c.TakeSnapshots()
				if len(ss) != 2 || ss[0] == nil || ss[1] == nil {
					t.Fatalf("missing scheduled snapshots")
				}
				return result, ss
			}
			cold, ss := run(0, 0, nil, true)
			defer ss[0].Close()
			defer ss[1].Close()
			split, _ := run(0, short, nil, false)
			restored, _ := run(short, 0, ss[0], false)
			liveTail, _ := run(0, tail, nil, false)
			restoredTail, _ := run(tail, 0, ss[1], false)
			compare := func(name string, a, b []float32, from int, strict bool) {
				count, first := 0, -1
				maxErr, rms := 0., 0.
				for i := from * dim; i < len(a); i++ {
					delta := math.Abs(float64(a[i]) - float64(b[i]))
					if math.IsNaN(delta) || math.IsInf(delta, 0) {
						t.Fatalf("%s nonfinite at %d", name, i/dim)
					}
					if delta != 0 {
						count++
						if first == -1 {
							first = i / dim
						}
					}
					maxErr = max(maxErr, delta)
					rms += delta * delta
				}
				rms = math.Sqrt(rms / float64(len(a)-from*dim))
				t.Logf("%s rows=%d changed=%d/%d first_position=%d max_abs=%.9g rms=%.9g", name, total-from, count, len(a)-from*dim, first, maxErr, rms)
				if strict && maxErr != 0 {
					t.Errorf("%s changed at matched boundaries", name)
				}
			}
			compare("cold-vs-split149", cold, split, 0, false)
			compare("split149-vs-restored149", split, restored, short, true)
			compare("cold-vs-restored23240", cold, restoredTail, tail, false)
			compare("split23240-vs-restored23240", liveTail, restoredTail, tail, true)
			// Check selected rows against a direct double-precision, chronological,
			// causal trailing-window reference. Includes both sides of the wrap.
			maxErr := 0.
			positions := []int{0, 148, 149, 150, 2047, 2048, 2049, 2196, 2197, 22527, 22528, 23239, 23240, 23241, 23242, 23243}
			for _, q := range positions {
				v := make([]float64, dim)
				den := 0.
				for k := max(0, q+1-sliding); k <= q; k++ {
					dot := 0.
					for d := range dim {
						dot += float64(qs[q*dim+d]) * float64(ks[k*dim+d])
					}
					w := math.Exp(dot * float64(scale))
					den += w
					for d := range dim {
						v[d] += w * float64(vs[k*dim+d])
					}
				}
				for d := range dim {
					maxErr = max(maxErr, math.Abs(v[d]/den-float64(cold[q*dim+d])))
				}
			}
			t.Logf("cold-vs-f64-reference rows=%d max_abs=%.9g", len(positions), maxErr)
			tol := 1e-5
			if dt == mlx.DTypeBFloat16 {
				tol = 0.005
			}
			if !(maxErr <= tol) {
				t.Fatalf("reference error %g > %g", maxErr, tol)
			}
		})
	}
}
