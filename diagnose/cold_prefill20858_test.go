// Isolated differential scheduling test for Ollama v0.40.25. No model download.
package mlxrunner

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"github.com/ollama/ollama/mlx/mlxtest"
	"math"
	"os"
	"slices"
	"strings"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/model/glimmer"
	"github.com/ollama/ollama/mlxrunner/model/ripple"
)

type observer20858 struct {
	*ripple.Model
	widths, offsets []int
	scores          []byte
}

func (o *observer20858) Forward(b *batch.Batch, kv []cache.Layer) (*mlx.Array, *mlx.Array) {
	o.widths = append(o.widths, b.InputIDs.Dim(1))
	o.offsets = append(o.offsets, int(b.SeqOffsets[0]))
	return o.Model.Forward(b, kv)
}
func (o *observer20858) Unembed(h *mlx.Array) *mlx.Array {
	v := o.Model.Unembed(h)
	x := mlx.Contiguous(v.AsType(mlx.DTypeFloat32), false)
	mlx.Eval(x)
	for _, f := range x.Floats() {
		if math.IsNaN(float64(f)) || math.IsInf(float64(f), 0) {
			panic("nonfinite")
		}
		o.scores = binary.LittleEndian.AppendUint32(o.scores, math.Float32bits(f))
	}
	return v
}

type canonical20858 struct{ *observer20858 }

func (*canonical20858) PreserveColdPrefill() {}

func TestColdPrefill20858Fixture(t *testing.T) {
	name := writeRippleDFlash2RunnerModel(t)
	nlist := []int{197, 2340}
	if os.Getenv("LONG20858") == "1" {
		nlist = append(nlist, 23244)
	}
	for _, n := range nlist {
		donor := strings.Repeat("a", 149) + "bcde"
		target := strings.Repeat("a", 149) + strings.Repeat("ghijkl", n/6+1)[:n-149]
		for _, budget := range []int{1, 9, 16} {
			if n > 2340 && budget != 9 {
				continue
			}
			var refText string
			var refScores []byte
			for _, mode := range []string{"stock", "candidate"} {
				for _, history := range []string{"empty", "donor"} {
					t.Run(fmt.Sprintf("n%d/b%d/%s/%s", n, budget, mode, history), func(t *testing.T) {
						r, d := loadRippleDFlash2Runner(t, name)
						obs := &observer20858{Model: r.Model.(*ripple.Model)}
						r.Model = obs
						if mode == "candidate" {
							r.Model = &canonical20858{obs}
						}
						// Upstream's scheduled-request fixture supplies a preconstructed slot. Repeat
						// the cache policy lookup after wrapping the model for observations.
						r.cache.configureColdPrefill(r.Model)
						if r.cache.draftLookahead != 0 || r.cache.coldPrefill != (mode == "candidate") {
							t.Fatal("wrong cache policy")
						}
						if history == "donor" {
							runRippleDFlash2Request(t, r, donor, budget)
						}
						for step := 0; step < 2; step++ {
							obs.widths = nil
							obs.offsets = nil
							obs.scores = nil
							got := runRippleDFlash2Request(t, r, target, budget)
							split := 0
							for split < len(obs.offsets) && obs.offsets[split] < n-1 {
								split++
							}
							if split == len(obs.offsets) || obs.offsets[split] != n-1 || obs.offsets[0] != got.cached {
								t.Fatalf("bad offsets %v", obs.offsets)
							}
							if budget > 1 && d.selections == 0 || budget == 1 && d.selections != 0 {
								t.Fatal("bad selector count")
							}
							if len(obs.scores) < 19*4 || len(obs.scores)%(19*4) != 0 {
								t.Fatalf("score count %d", len(obs.scores))
							}
							if refText == "" {
								refText = got.text
								refScores = slices.Clone(obs.scores)
							}
							first := slices.Equal(obs.scores[:19*4], refScores[:19*4])
							same := slices.Equal(obs.scores, refScores)
							fmt.Printf("CASE n=%d budget=%d mode=%s history=%s step=%d reuse=%d prefill=%v decode=%v selections=%d output=%s first=%t scores=%t rows=%d digest=%x\n", n, budget, mode, history, step, got.cached, obs.widths[:split], obs.widths[split:], d.selections, got.text, first, same, len(obs.scores)/(19*4), sha256.Sum256(obs.scores))
							if mode == "candidate" && (!same || got.text != refText) {
								t.Errorf("candidate output mismatch")
							}
							want := 0
							if step > 0 {
								// The stock fixture can rewind a still-resident window;
								// after wrap it may fall back to zero when alignment fails.
								want = n - 1
								if n > 2048 {
									want = 0
								}
								if mode == "candidate" {
									want = n - 1
								}
							} else if history == "donor" && mode == "stock" {
								want = 149
							}
							if got.cached != want {
								t.Errorf("unexpected restoration %d wanted %d", got.cached, want)
							}
							if mode == "candidate" {
								pos := got.cached
								for _, w := range obs.widths[:split] {
									if w != min(prefillChunkSize(), n-1-pos) {
										t.Fatalf("warm plan diverged %v", obs.widths)
									}
									pos += w
								}
								if pos != n-1 {
									t.Fatal("prefill incomplete")
								}
							}
						}
					})
				}
			}
		}
	}
}
func TestColdPrefill20858Plan(t *testing.T) {
	var g *glimmer.Model
	for _, look := range []int{0, 1} {
		pc := newPrefixCache(nil)
		pc.draftLookahead = look
		pc.configureColdPrefill(g)
		plan := pc.prefillPlan(23244, nil)
		if look == 1 {
			if pc.coldPrefill || len(plan) != 0 {
				t.Fatal("unusable lookahead")
			}
			fmt.Println("GUARD lookahead=1 fallback=stock")
			continue
		}
		if len(plan) != 12 || plan[11] != 23243 || plan.restoreOffset(149) != 0 || plan.restoreOffset(23240) != 22528 || plan.restoreOffset(23243) != 23243 {
			t.Fatalf("bad plan %v", plan)
		}
		fmt.Printf("PLAN n=23244 ends=%v\n", plan)
	}
}

// Reopen a physical checkpoint on a new runner. Force the same restore point
// even if the live caches of the first runner could have rewound farther.
func TestColdPrefill20858Disk(t *testing.T) {
	name := writeRippleDFlash2RunnerModel(t)
	lengths := []int{2340}
	if os.Getenv("LONG20858") == "1" {
		lengths = append(lengths, 23244)
	}
	for _, n := range lengths {
		target := strings.Repeat("a", 149) + strings.Repeat("ghijkl", n/6+1)[:n-149]
		for _, mode := range []string{"stock", "candidate"} {
			t.Run(fmt.Sprintf("n%d/%s", n, mode), func(t *testing.T) {
				root := t.TempDir()
				want := n - 4
				if mode == "candidate" {
					want = n - 1
				}
				var reference []byte
				var text string
				for pass := 0; pass < 2; pass++ {
					r, d := loadRippleDFlash2Runner(t, name)
					obs := &observer20858{Model: r.Model.(*ripple.Model)}
					r.Model = obs
					if mode == "candidate" {
						r.Model = &canonical20858{obs}
					}
					r.cache.configureColdPrefill(r.Model)
					req := rippleRunnerRequest(t, r, target, 9)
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
								job := disk.restore(c, req.Tokens, nil, n-1, 0)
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
					if pass == 1 {
						io(false)
					}
					got := runRippleDFlash2Request(t, r, target, 9)
					if pass == 0 {
						if got.cached != 0 {
							t.Fatal("unexpected cold reuse")
						}
						reference = slices.Clone(obs.scores)
						text = got.text
						io(true)
					} else if got.cached != want {
						t.Fatalf("reused %d want %d", got.cached, want)
					}
					same := slices.Equal(reference, obs.scores)
					fmt.Printf("DISK n=%d mode=%s pass=%d reuse=%d widths=%v selections=%d output=%s first=%t scores=%t rows=%d digest=%x\n", n, mode, pass, got.cached, obs.widths, d.selections, got.text, slices.Equal(reference[:76], obs.scores[:76]), same, len(obs.scores)/76, sha256.Sum256(obs.scores))
					if d.selections == 0 || mode == "candidate" && (!same || got.text != text) {
						t.Fatal("unexpected disk result")
					}
				}
			})
		}
	}
}
