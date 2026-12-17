"""Export the pretrained lyrics-aligner scoring network, not its separation head."""
import json, pathlib, pickle, sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import onnx
import onnxruntime as ort

upstream = pathlib.Path(sys.argv[1]).resolve()
out = pathlib.Path(sys.argv[2]).resolve()
sys.path.insert(0, str(upstream))
import model
torch.set_num_threads(1)
net = model.InformedOpenUnmix3().eval()
net.load_state_dict(torch.load(upstream / "model_parameters.pth", map_location="cpu", weights_only=True), strict=True)
net.transform = model.NoOp()

class Scorer(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net
    def forward(self, spectrogram, phoneme_ids):
        n = self.net
        h, _ = n.lstm_txt(F.one_hot(phoneme_ids, 44).float().unsqueeze(0))
        x = (spectrogram + n.input_mean) * n.input_scale
        x = torch.tanh(n.bn1(n.fc1(x))).unsqueeze(1)
        x, _ = n.audio_encoder_lstm(x)
        return torch.bmm(x.transpose(0,1), torch.bmm(n.w_s.unsqueeze(0), h.transpose(1,2)))[0]

class RestrictedUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError("Unexpected class in phoneme mapping")

with (upstream / "phoneme2idx.pickle").open("rb") as f:
    mapping = RestrictedUnpickler(f).load()
assert isinstance(mapping, dict) and all(isinstance(k, str) and isinstance(v, int) and 0 <= v < 44 for k,v in mapping.items())
assert ">" in mapping
(out / "phoneme2idx.json").write_text(json.dumps(mapping, indent=2) + "\n")
scorer = Scorer(net).eval()
torch.manual_seed(44)
def test_input(t, p):
    return torch.rand(t,257)*3, torch.randint(0,44,(p,),dtype=torch.int64)
with torch.no_grad():
    spec, ids = test_input(20, 5)
    ref = net((spec.clone().reshape(20,1,1,257), ids.reshape(1,-1).float()))[2][0]
    torch.testing.assert_close(scorer(spec,ids), ref, rtol=1e-4, atol=1e-4)
    torch.onnx.export(scorer, (spec,ids), str(out / "lyrics-aligner.onnx"), input_names=["spectrogram","phoneme_ids"], output_names=["scores"], dynamic_axes={"spectrogram":{0:"frames"},"phoneme_ids":{0:"phones"},"scores":{0:"frames",1:"phones"}}, opset_version=17)
    onnx.checker.check_model(str(out / "lyrics-aligner.onnx"))
    sess = ort.InferenceSession(str(out / "lyrics-aligner.onnx"), providers=["CPUExecutionProvider"])
    for t,p in [(20,5),(43,10),(75,15)]:
        spec,ids = test_input(t,p)
        expected = scorer(spec,ids).numpy()
        actual = sess.run(None, {"spectrogram":spec.numpy(),"phoneme_ids":ids.numpy()})[0]
        assert np.isfinite(actual).all() and actual.shape==(t,p)
        np.testing.assert_allclose(actual,expected,rtol=3e-4,atol=1e-3)
        print(f"PASS: {t} frames x {p} phonemes, max abs error {np.max(np.abs(actual-expected))}")
    fixture = {"frames":t,"phones":p,"spectrogram":spec.flatten().tolist(),"phoneme_ids":ids.tolist(),"scores":expected.flatten().tolist()}
    (out / "aligner-test-fixture.json").write_text(json.dumps(fixture))
