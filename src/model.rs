//! 公開されているONNXの重みを、値はそのまま、計算する順に並べ直して持つ。
use crate::kernel::{self, NR, Panel};
use crate::memory::Buffer;
use crate::onnx::{self, Graph, Tensor};
use crate::{Error, Result};

/// 8ビットの行列。`入力 × 出力`
pub struct Matrix {
    pub inputs: usize,
    pub outputs: usize,
    /// [`crate::kernel`] の並び。出力はNR、入力は4の倍数に切り上げ、余りは0
    panels: Buffer<[i8; 256]>,
    /// パネルごとの [`Panel::peaks`]
    peaks: Vec<u8>,
    /// 出力ごとの重みの幅と、重みの合計。長さはNRの倍数
    pub scale: Vec<f32>,
    pub sums: Vec<i32>,
}

pub struct Layer {
    pub norm: [Vec<f32>; 2],
    pub qkv: Matrix,
    pub o: Matrix,
    pub up: Matrix,
    pub down: Matrix,
}

pub struct Model {
    pub vocab: usize,
    pub width: usize,
    pub context: usize,
    /// ヘッド1つの幅
    pub head_width: usize,
    /// 先頭、繰り返し、最後の順
    pub layers: Vec<Layer>,
    /// 繰り返しの各回の最初に足す値
    pub loops: Vec<Vec<f32>>,
    pub norm: Vec<f32>,
    pub head: Matrix,
    pub cos: Vec<f32>,
    pub sin: Vec<f32>,
    embedding: Vec<f32>,
}

impl Matrix {
    pub fn groups(&self) -> usize {
        self.inputs.div_ceil(4)
    }

    pub fn panels(&self) -> usize {
        self.outputs.div_ceil(NR)
    }

    pub fn panel(&self, n: usize) -> Panel {
        let groups = self.groups();
        Panel {
            w: self.panels[n * groups..][..groups].as_ptr().cast(),
            groups,
            peaks: self.peaks[n * groups.next_multiple_of(8)..].as_ptr(),
        }
    }

    fn new(graph: &Graph, name: &str) -> Result<Matrix> {
        let base = name.strip_suffix("_quantized").ok_or_else(|| shape(name))?;
        let (w, scale) = (get(graph, name)?, get(graph, &format!("{base}_scale"))?.f32()?);
        let &[inputs, outputs] = w.dims.as_slice() else { return Err(shape(name)) };
        let w = w.int()?;
        if w.len() != inputs * outputs || (scale.len() != 1 && scale.len() != outputs) {
            return Err(shape(name));
        }
        if get(graph, &format!("{base}_zero_point"))?.int()?.iter().any(|&z| z != 0) {
            return Err(Error::new(format!("{name} は、0の位置がずれた重みです")));
        }
        if w.contains(&-128) {
            // 計算を速くするため、大きさが127までであることを前提にしている。
            return Err(Error::new(format!("{name} に-128があります")));
        }
        let (groups, padded) = (inputs.div_ceil(4), outputs.next_multiple_of(NR));
        let mut panels = Buffer::<[i8; 256]>::new(groups * (padded / NR));
        let mut sums = vec![0; padded];
        for (i, row) in w.chunks_exact(outputs).enumerate() {
            for (o, &v) in row.iter().enumerate() {
                panels[o / NR * groups + i / 4][o % NR * 4 + i % 4] = v as i8;
                sums[o] += v;
            }
        }
        let peaks = panels.chunks(groups).flat_map(|panel| {
            let peaks = panel.iter().map(kernel::peak);
            peaks.chain(std::iter::repeat_n(0, groups.next_multiple_of(8) - groups))
        });
        let peaks = peaks.collect();
        let scale =
            (0..padded).map(|o| if scale.len() == 1 { scale[0] } else { *scale.get(o).unwrap_or(&0.0) });
        Ok(Matrix { inputs, outputs, panels, peaks, scale: scale.collect(), sums })
    }
}

fn shape(name: &str) -> Error {
    Error::new(format!("{name} の形が、Meguru-30Mと違います"))
}

fn get<'a, 'b>(graph: &'b Graph<'a>, name: &str) -> Result<&'b Tensor<'a>> {
    graph.tensors.get(name).ok_or_else(|| Error::new(format!("{name} が見つかりません")))
}

impl Model {
    /// ONNXファイルの中身から作る。計算の順番に並んだ重みの使われ方から、層の構成を読み取る。
    pub fn new(file: &[u8]) -> Result<Model> {
        let graph = &onnx::read(file)?;
        let (mut products, mut norms, mut loops, mut waves) = (vec![], vec![], vec![], vec![]);
        let mut embedding = None;
        for node in &graph.nodes {
            for name in &node.inputs {
                let Some(t) = graph.tensors.get(name) else { continue };
                match (node.op, t.dims.as_slice()) {
                    ("MatMulInteger", [_, _]) => products.push(*name),
                    ("Mul", [_]) if t.dims[0] > 1 && !name.ends_with("_scale") => norms.push(*name),
                    ("Add", [_]) if t.dims[0] > 1 => loops.push(*name),
                    ("Gather", [_, _]) if t.kind != 1 => embedding = Some(*name),
                    ("Gather" | "Slice", [_, _]) if t.kind == 1 && !waves.contains(name) => waves.push(*name),
                    _ => {}
                }
            }
        }
        let wrong = || Error::new("計算の順番が、Meguru-30Mと違います");
        // 先頭の層、同じ層の繰り返し、最後の層、出力の順に並んでいることを確かめる。
        let head = products.pop().ok_or_else(wrong)?;
        let last_norm = norms.pop().ok_or_else(wrong)?;
        let all: Vec<_> = products.chunks(4).zip(norms.chunks(2)).collect();
        if loops.is_empty() || products.len() != norms.len() * 2 || all.len() < 2 + loops.len() {
            return Err(wrong());
        }
        let recur = (all.len() - 2) / loops.len();
        let order = |n: usize| {
            if n == 0 {
                0
            } else if n + 1 == all.len() {
                recur + 1
            } else {
                1 + (n - 1) % recur
            }
        };
        let first: Vec<_> = all[..=recur].iter().chain(all.last()).copied().collect();
        if recur * loops.len() + 2 != all.len() || all.iter().enumerate().any(|(n, l)| *l != first[order(n)])
        {
            return Err(wrong());
        }

        let vector = |name: &str| get(graph, name)?.f32();
        let layers = first
            .iter()
            .map(|(w, n)| {
                let &[qkv, o, up, down] = *w else { return Err(wrong()) };
                Ok(Layer {
                    norm: [vector(n[0])?, vector(n[1])?],
                    qkv: Matrix::new(graph, qkv)?,
                    o: Matrix::new(graph, o)?,
                    up: Matrix::new(graph, up)?,
                    down: Matrix::new(graph, down)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let head = Matrix::new(graph, head)?;
        let loops = loops.iter().map(|name| vector(name)).collect::<Result<Vec<_>>>()?;
        let norm = vector(last_norm)?;

        // 最初の行が全部1なのが、cosの表。もう1つの2次元の小数の表はマスクかもしれない。
        let (mut cos, mut sin, mut size) = (vec![], vec![], [0, 0]);
        for name in waves {
            let (t, v) = (get(graph, name)?, vector(name)?);
            let row = &v[..t.dims[1].min(v.len())];
            if row.iter().all(|&v| v == 1.0) {
                size = [t.dims[0], t.dims[1]];
                cos = v;
            } else if row.iter().all(|&v| v == 0.0) {
                sin = v;
            }
        }
        let [context, half] = size;

        let name = embedding.ok_or_else(wrong)?;
        let base = name.strip_suffix("_quantized").ok_or_else(wrong)?;
        let (scale, zero) =
            (vector(&format!("{base}_scale"))?, get(graph, &format!("{base}_zero_point"))?.int()?);
        let (&[scale], &[zero]) = (scale.as_slice(), zero.as_slice()) else { return Err(shape(name)) };
        let table = get(graph, name)?;
        let embedding: Vec<_> = table.int()?.iter().map(|&v| (v - zero) as f32 * scale).collect();
        let &[vocab, width] = table.dims.as_slice() else { return Err(shape(name)) };

        let ok = |m: &Matrix, i, o| m.inputs == i && m.outputs == o;
        let good = layers.iter().all(|l| {
            let hidden = l.up.outputs;
            ok(&l.qkv, width, 3 * width)
                && ok(&l.o, width, width)
                && ok(&l.up, width, hidden)
                && ok(&l.down, hidden, width)
                && l.norm.iter().all(|n| n.len() == width)
        });
        // エンジンは、64列のパネル1枚に、ヘッドがちょうど1つか複数入ることを前提にしている。
        if !good
            || !ok(&head, width, vocab)
            || norm.len() != width
            || loops.iter().any(|l| l.len() != width)
            || width % NR != 0
            || half == 0
            || !(2 * half).is_multiple_of(crate::simd::L)
            || !NR.is_multiple_of(2 * half)
            || context % 16 != 0
            || cos.len() != context * half
            || sin.len() != cos.len()
            || embedding.len() != vocab * width
        {
            return Err(Error::new("重みの形が、Meguru-30Mと違います"));
        }
        Ok(Model {
            vocab,
            width,
            context,
            head_width: 2 * half,
            layers,
            loops,
            norm,
            head,
            cos,
            sin,
            embedding,
        })
    }

    pub fn embedding(&self, id: u32) -> &[f32] {
        &self.embedding[id as usize * self.width..][..self.width]
    }

    /// 1トークンで通る層の数
    pub fn depth(&self) -> usize {
        2 + self.recur() * self.loops.len()
    }

    pub fn recur(&self) -> usize {
        self.layers.len() - 2
    }
}
