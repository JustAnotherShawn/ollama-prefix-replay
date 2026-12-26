// Evaluate Glimmer's unshifted final normalization and unembedding on the selected backend.
// Save private scratch scores only for single seed calls or their wider analogues.
package glimmer

import (
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"path/filepath"

	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/nn"
)

func TestHistoryHead20858(t *testing.T) {
	dir, out := os.Getenv("WEIGHTS"), os.Getenv("OUT")
	if dir == "" || out == "" {
		t.Skip("set WEIGHTS and OUT")
	}
	buf, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		t.Fatal(err)
	}
	cfg, err := parseConfig(buf)
	if err != nil {
		t.Fatal(err)
	}
	const vocab = 202048
	if cfg.VocabSize != vocab || cfg.TieWordEmbeddings || cfg.OutputSoftCapTemp != 20 {
		t.Fatal("config mismatch")
	}
	result := filepath.Join(out, os.Getenv("SCORES"))
	if err := os.MkdirAll(result, 0700); err != nil {
		t.Fatal(err)
	}
	ix, err := os.OpenFile(filepath.Join(result, "choices.csv"), os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0600)
	if err != nil {
		t.Fatal(err)
	}
	defer ix.Close()
	fmt.Fprintln(ix, "length,path,project_rows,choice")
	mlxtest.Run(t, func(t *mlxtest.T) {
		load := func(f, key string) *mlx.Array {
			var a *mlx.Array
			for k, w := range mlx.Load(filepath.Join(dir, f+".safetensors")) {
				if k == key {
					a = w
				}
			}
			if a == nil || a.DType() != mlx.DTypeBFloat16 {
				t.Fatalf("bad %s", key)
			}
			return a
		}
		norm := load("norm", "model.language_model.norm.weight")
		head := load("head", "lm_head.weight")
		m := &Model{Config: &cfg, Norm: nn.NewRMSNorm(norm, cfg.RMSNormEps), LMHead: nn.NewLinear(head, nil)}
		read := func(k string) []float32 {
			raw, e := os.ReadFile(filepath.Join(out, k+".f32"))
			if e != nil || len(raw)%(width*4) != 0 {
				t.Fatal(e, k)
			}
			z := make([]float32, len(raw)/4)
			for j := range z {
				z[j] = math.Float32frombits(binary.LittleEndian.Uint32(raw[j*4:]))
			}
			return z
		}
		project := func(v []float32) ([]float32, []int32, []float32) {
			var first []float32
			n := len(v) / width
			var z []float32
			var ids []int32
			mlx.Scoped(func() {
				h := mlx.FromValues(v, 1, n, width).AsType(mlx.DTypeBFloat16)
				normalized := m.Norm.Forward(h, cfg.RMSNormEps)
				scores := m.Unembed(normalized)
				shown := normalized.AsType(mlx.DTypeFloat32)
				idx := scores.Argmax(-1, false).AsType(mlx.DTypeInt32)
				mlx.Eval(scores, idx, shown)
				first = append(first, shown.Floats()[:width]...)
				if scores.DType() != mlx.DTypeFloat32 || scores.Dim(2) != vocab {
					t.Fatal("projection shape")
				}
				z = append(z, scores.Floats()...)
				ids = append(ids, idx.Ints()...)
				if len(z) != n*vocab || len(ids) != n {
					t.Fatal("projection readback")
				}
			})
			return z, ids, first
		}
		dump := func(n int, path string, v []float32) {
			scores, ids, first := project(v)
			nf, err := os.OpenFile(filepath.Join(result, fmt.Sprintf("%d-%s.norm", n, path)), os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0600)
			if err != nil {
				t.Fatal(err)
			}
			if err = binary.Write(nf, binary.LittleEndian, first); err != nil {
				t.Fatal(err)
			}
			if err = nf.Close(); err != nil {
				t.Fatal(err)
			}
			winner := ids[0]
			for _, x := range scores[:vocab] {
				if math.IsNaN(float64(x)) || math.IsInf(float64(x), 0) || x > scores[winner] {
					t.Fatal("unusable score")
				}
			}
			fmt.Fprintf(ix, "%d,%s,%d,%d\n", n, path, len(v)/width, winner)
			pathfile := filepath.Join(result, fmt.Sprintf("%d-%s.bin", n, path))
			f, e := os.OpenFile(pathfile, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0600)
			if e != nil {
				t.Fatal(e)
			}
			if e = binary.Write(f, binary.LittleEndian, scores[:vocab]); e != nil {
				t.Fatal(e)
			}
			if e = f.Close(); e != nil {
				t.Fatal(e)
			}
		}

		if os.Getenv("REQUIRE_METAL") == "1" && !mlx.GPUIsAvailable() {
			t.Fatal("no GPU")
		}
		for _, base := range []string{"cold", "warm"} {
			for _, suffix := range []string{"Live", "Seed1", "Seed8", "Four1", "Four8", "Codec1", "Codec8"} {
				key := base + suffix
				v := read(key)
				if len(v) != width && len(v) != 8*width {
					t.Fatal("length")
				}
				dump(2287, key, v)
				if len(v) > width {
					dump(2287, key+"Fixed", v[:width])
				}
			}
		}
	})
}
