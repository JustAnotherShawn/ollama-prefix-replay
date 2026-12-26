// Differential test for the unmodified Glimmer model and DFlash2 implementation.
package mlxrunner

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/model/glimmer"
	"math"
	"os"
	"strings"
	"testing"
	"time"
)

type observeGlimmer struct {
	*glimmer.Model
	widths, offsets []int
	scores          []byte
}

func (o *observeGlimmer) Forward(b *batch.Batch, kv []cache.Layer) (*mlx.Array, *mlx.Array) {
	o.widths = append(o.widths, b.InputIDs.Dim(1))
	o.offsets = append(o.offsets, int(b.SeqOffsets[0]))
	return o.Model.Forward(b, kv)
}
func (o *observeGlimmer) Unembed(h *mlx.Array) *mlx.Array {
	v := o.Model.Unembed(h)
	x := mlx.Contiguous(v.AsType(mlx.DTypeFloat32), false)
	mlx.Eval(x)
	for _, z := range x.Floats() {
		if math.IsInf(float64(z), 0) || math.IsNaN(float64(z)) {
			panic("nonfinite")
		}
		o.scores = binary.LittleEndian.AppendUint32(o.scores, math.Float32bits(z))
	}
	return v
}
func checkpoint(t *testing.T, r *Runner, root string, tokens []int32, n, want int, write bool) {
	io := func(write bool) {
		mlxtest.Run(t, func(t *mlxtest.T) {
			mlx.Scoped(func() {
				c := r.cache
				ctx := context.Background()
				store, err := openCacheDiskStore(ctx, root, cacheTestNamespace("cold20858"), 0, checkpointDiskTTL)
				if err != nil {
					t.Fatal(err)
				}
				disk, err := openCheckpointCache(ctx, store, "cold20858", c.caches, make(chan struct{}, 1))
				if err != nil {
					t.Fatal(err)
				}
				defer disk.close()
				if write {
					var ends []int
					for _, node := range c.activePath[1:] {
						ends = append(ends, node.endOffset)
						if node.endOffset != want {
							continue
						}
						if e := disk.start(c, node, nil); e != nil {
							t.Fatal(e)
						}
						if e := drainCheckpoint(t, disk); e != nil {
							t.Fatal(e)
						}
						if len(disk.saved) != 1 {
							t.Fatal("missing file")
						}
						return
					}
					t.Fatalf("no checkpoint at %d among %v", want, ends)
				}
				job := disk.restore(c, tokens, nil, n-1, 0)
				if job == nil {
					t.Fatal("restore miss")
				}
				if _, e := job.stepAll(ctx); e != nil {
					t.Fatal(e)
				}
				if e := job.commit(); e != nil {
					t.Fatal(e)
				}
				if got := c.minCacheOffset(); got != want {
					t.Fatalf("restored %d want %d", got, want)
				}
			})
		})
	}

	io(write)
}
func TestGlimmerReplay20858(t *testing.T) {
	name := writeRippleDFlash2RunnerModel(t)
	sizes := []int{197, 2287, 2340}
	if os.Getenv("LONG20858") == "1" {
		sizes = append(sizes, 23244)
	}
	for _, n := range sizes {
		for _, parked := range []bool{false, true} {
			if n > 3000 && parked {
				continue
			}
			for _, donor := range []bool{false, true} {
				t.Run(fmt.Sprintf("%d-%v-%v", n, parked, donor), func(t *testing.T) {
					r, d := loadRippleDFlash2Runner(t, name)
					o := &observeGlimmer{Model: r.Model.(*glimmer.Model)}
					r.Model = o
					target := strings.Repeat("a", 149) + strings.Repeat("ghijkl", n/6+1)[:n-149]
					root := t.TempDir()
					want := n - 4
					if os.Getenv("VARIANT") == "candidate" {
						want = n - 1
					}
					for step := -1; step < 3; step++ {
						if step == 2 {
							if parked || donor || n < 2048 {
								continue
							}
							r, d = loadRippleDFlash2Runner(t, name)
							o = &observeGlimmer{Model: r.Model.(*glimmer.Model)}
							r.Model = o
						}
						prompt := target
						if step < 0 {
							if !donor {
								continue
							}
							prompt = strings.Repeat("a", 149) + "bcde"
						}
						o.widths = nil
						o.offsets = nil
						o.scores = nil
						d.forwards = nil
						d.selections = 0
						req := rippleRunnerRequest(t, r, prompt, 9)
						if step == 2 {
							checkpoint(t, r, root, req.Tokens, n, want, false)
						}
						req.SamplerOpts.Logprobs = parked
						req.SamplerOpts.TopLogprobs = 0
						ctx, cancel := context.WithTimeout(t.Context(), 2*time.Minute)
						req.Ctx = ctx
						if err := runRippleScheduledRequest(r, req); err != nil {
							cancel()
							t.Fatal(err)
						}
						cancel()
						var text strings.Builder
						var end *CompletionResponse
						for res := range req.Responses {
							if res.Error != nil {
								t.Fatal(res.Error)
							}
							text.WriteString(res.Content)
							if res.Done {
								end = &res
							}
						}
						if end == nil || end.PromptEvalCachedCount == nil || end.PromptEvalCount != len(prompt) || end.EvalCount < 1 {
							t.Fatal("invalid result")
						}
						if step < 0 {
							continue
						}
						if !donor && !parked && n >= 2048 && step == 0 {
							checkpoint(t, r, root, req.Tokens, n, want, true)
						}
						if step == 2 && *end.PromptEvalCachedCount != want {
							t.Fatal("wrong disk reuse")
						}
						if len(o.scores) < 76 || len(o.scores)%76 != 0 || len(o.offsets) == 0 {
							t.Fatal("missing observations", len(o.scores), o.offsets)
						}
						j := 0
						for j < len(o.offsets) && o.offsets[j] < n-1 {
							j++
						}
						if j == len(o.widths) || o.offsets[j] != n-1 || o.offsets[0] != *end.PromptEvalCachedCount {
							t.Fatal("wrong offsets", o.offsets)
						}
						if (d.selections == 0) != parked {
							t.Fatal("unexpected selector count", d.selections)
						}
						fmt.Printf("ROW n=%d park=%t donor=%t step=%d cached=%d pre=%v verify=%v select=%d generated=%d text=%q first=%x scores=%x\n", n, parked, donor, step, *end.PromptEvalCachedCount, o.widths[:j], o.widths[j:], d.selections, end.EvalCount, text.String(), sha256.Sum256(o.scores[:76]), sha256.Sum256(o.scores))
					}
				})
			}
		}
	}
}
