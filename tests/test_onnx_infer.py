import numpy as np

from face_edge_onnx.onnx_infer import preprocess, softmax

def test_preprocess_shape_and_range():
    img = np.zeros((48, 48, 3), dtype=np.uint8)
    out = preprocess(img)
    assert out.shape == (1, 3, 112, 112)
    assert np.isclose(out.min(), -1.0)

def test_softmax():
    np.testing.assert_allclose(softmax([[0.0, 0.0]]), [[0.5, 0.5]])
