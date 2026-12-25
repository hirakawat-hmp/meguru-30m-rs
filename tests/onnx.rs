use meguru_30m_rs::onnx;

#[test]
fn reads_the_random_model() {
    let file = std::fs::read("tests/fixtures/model.int8.onnx").unwrap();
    let graph = onnx::read(&file).unwrap();
    // 先頭1層、2層の3回繰り返し、最後の1層に行列積が4つずつと、出力の1つ
    assert_eq!(graph.nodes.iter().filter(|n| n.op == "MatMulInteger").count(), 8 * 4 + 1);
    let w = &graph.tensors["prelude.qkv.weight_quantized"];
    assert_eq!((w.dims.as_slice(), w.int().unwrap().len()), ([64, 192].as_slice(), 64 * 192));
    assert_eq!(graph.tensors["prelude.n1.weight"].f32().unwrap().len(), 64);
}

#[test]
fn a_cut_file_is_an_error() {
    let file = std::fs::read("tests/fixtures/model.int8.onnx").unwrap();
    assert!(onnx::read(&file[..file.len() / 2]).is_err());
}
