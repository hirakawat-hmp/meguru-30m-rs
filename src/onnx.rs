//! ONNXファイルから、計算の順番と重みだけを取り出す。
use std::collections::HashMap;

use crate::{Error, Result};

pub struct Node<'a> {
    pub op: &'a str,
    pub inputs: Vec<&'a str>,
    outputs: Vec<&'a str>,
    /// Constantの中身
    value: Option<Tensor<'a>>,
}

#[derive(Default)]
pub struct Tensor<'a> {
    pub dims: Vec<usize>,
    /// 1: f32、2: u8、3: i8
    pub kind: u64,
    raw: &'a [u8],
    /// raw_dataを使わない小さな値の置き場
    floats: Vec<f32>,
    ints: Vec<i64>,
}

pub struct Graph<'a> {
    pub nodes: Vec<Node<'a>>,
    pub tensors: HashMap<&'a str, Tensor<'a>>,
}

impl Tensor<'_> {
    pub fn f32(&self) -> Result<Vec<f32>> {
        if self.kind != 1 {
            return Err(Error::new("32ビット小数ではない重みがあります"));
        }
        if self.raw.is_empty() {
            return Ok(self.floats.clone());
        }
        Ok(self.raw.as_chunks().0.iter().map(|&b| f32::from_le_bytes(b)).collect())
    }

    pub fn int(&self) -> Result<Vec<i32>> {
        match (self.kind, self.raw.is_empty()) {
            (2 | 3, true) => Ok(self.ints.iter().map(|&v| v as i32).collect()),
            (2, _) => Ok(self.raw.iter().map(|&v| i32::from(v)).collect()),
            (3, _) => Ok(self.raw.iter().map(|&v| i32::from(v as i8)).collect()),
            _ => Err(Error::new("8ビット整数ではない重みがあります")),
        }
    }
}

enum Value<'a> {
    Int(u64),
    Bytes(&'a [u8]),
}

/// protobufの1つのメッセージを、番号と値の並びとして読む。
fn fields<'a>(mut b: &'a [u8], mut each: impl FnMut(u64, Value<'a>) -> Result<()>) -> Result<()> {
    while !b.is_empty() {
        let key = varint(&mut b)?;
        let value = match key & 7 {
            0 => Value::Int(varint(&mut b)?),
            1 => Value::Bytes(take(&mut b, 8)?),
            2 => {
                let n = varint(&mut b)?;
                Value::Bytes(take(&mut b, usize::try_from(n).map_err(|_| broken())?)?)
            }
            5 => Value::Bytes(take(&mut b, 4)?),
            _ => return Err(broken()),
        };
        each(key >> 3, value)?;
    }
    Ok(())
}

fn broken() -> Error {
    Error::new("ONNXファイルが壊れています")
}

fn take<'a>(b: &mut &'a [u8], n: usize) -> Result<&'a [u8]> {
    let (head, rest) = b.split_at_checked(n).ok_or_else(broken)?;
    *b = rest;
    Ok(head)
}

fn varint(b: &mut &[u8]) -> Result<u64> {
    let mut v = 0;
    for shift in (0..64).step_by(7) {
        let byte = take(b, 1)?[0];
        v |= u64::from(byte & 127) << shift;
        if byte < 128 {
            return Ok(v);
        }
    }
    Err(broken())
}

/// 数の並び。1つずつ書く形と、まとめて書く形がある。
fn ints(v: Value, out: &mut Vec<i64>) -> Result<()> {
    match v {
        Value::Int(v) => out.push(v as i64),
        Value::Bytes(mut b) => {
            while !b.is_empty() {
                out.push(varint(&mut b)? as i64);
            }
        }
    }
    Ok(())
}

fn text(b: &[u8]) -> Result<&str> {
    std::str::from_utf8(b).map_err(|_| broken())
}

pub fn read(file: &[u8]) -> Result<Graph<'_>> {
    let mut graph = Graph { nodes: Vec::new(), tensors: HashMap::new() };
    fields(file, |n, v| match (n, v) {
        (7, Value::Bytes(b)) => fields(b, |n, v| {
            match (n, v) {
                (1, Value::Bytes(b)) => {
                    let mut node = node(b)?;
                    match (node.value.take(), node.outputs.first()) {
                        (Some(value), Some(name)) => drop(graph.tensors.insert(name, value)),
                        _ => graph.nodes.push(node),
                    }
                }
                (5, Value::Bytes(b)) => {
                    let (name, tensor) = tensor(b)?;
                    graph.tensors.insert(name, tensor);
                }
                _ => {}
            }
            Ok(())
        }),
        _ => Ok(()),
    })?;
    Ok(graph)
}

fn node(b: &[u8]) -> Result<Node<'_>> {
    let mut node = Node { op: "", inputs: Vec::new(), outputs: Vec::new(), value: None };
    fields(b, |n, v| {
        match (n, v) {
            (1, Value::Bytes(b)) => node.inputs.push(text(b)?),
            (2, Value::Bytes(b)) => node.outputs.push(text(b)?),
            (4, Value::Bytes(b)) => node.op = text(b)?,
            (5, Value::Bytes(b)) => fields(b, |n, v| {
                if let (5, Value::Bytes(b)) = (n, v) {
                    node.value = Some(tensor(b)?.1);
                }
                Ok(())
            })?,
            _ => {}
        }
        Ok(())
    })?;
    Ok(node)
}

fn tensor(b: &[u8]) -> Result<(&str, Tensor<'_>)> {
    let (mut name, mut t, mut dims) = ("", Tensor::default(), Vec::new());
    fields(b, |n, v| {
        match (n, v) {
            (1, v) => ints(v, &mut dims)?,
            (2, Value::Int(v)) => t.kind = v,
            (4, Value::Bytes(b)) => {
                t.floats.extend(b.as_chunks().0.iter().map(|&b| f32::from_le_bytes(b)));
            }
            (5, v) => ints(v, &mut t.ints)?,
            (8, Value::Bytes(b)) => name = text(b)?,
            (9, Value::Bytes(b)) => t.raw = b,
            _ => {}
        }
        Ok(())
    })?;
    t.dims = dims.iter().map(|&d| usize::try_from(d).map_err(|_| broken())).collect::<Result<_>>()?;
    Ok((name, t))
}
