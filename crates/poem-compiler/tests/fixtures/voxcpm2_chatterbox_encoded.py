# Regenerates voxcpm2_encoded.json and chatterbox_encoded.json from the releases' own tokenizers.
#
# Requires transformers==4.46.3 (and tokenizers). Transformers 5.x rebuilds VoxCPM2Tokenizer
# and shifts its markers by 2, so the fixture would no longer be the release's encoding.
#
# Reads the release snapshots under ~/.cache/pie-e2e/sources/ and writes next to this script:
#   python voxcpm2_chatterbox_encoded.py
import json, os, shutil, sys, tempfile

src = os.path.expanduser("~/.cache/pie-e2e/sources/")
out = os.path.dirname(os.path.abspath(__file__))

# VoxCPM2: its own tokenization_voxcpm2.py over the release files.
d = tempfile.mkdtemp()
for f in os.listdir(src + "openbmb--VoxCPM2"):
    if f.endswith((".json", ".py", ".model")):
        shutil.copy(src + "openbmb--VoxCPM2/" + f, d)
sys.path.insert(0, d)
from tokenization_voxcpm2 import VoxCPM2Tokenizer

tok = VoxCPM2Tokenizer.from_pretrained(d)
texts = ["你好，世界！", "今天天气很好，我们去公园散步吧。", "Hello 你好 world", "中华人民共和国成立于1949年。", "我爱北京天安门", "<|im_start|>user\n请朗读：春眠不觉晓<|im_end|>"]
vox = {t: tok.encode(t, add_special_tokens=False) for t in texts}
with open(os.path.join(out, "voxcpm2_encoded.json"), "w") as f:
    json.dump({"release": "openbmb/VoxCPM2, encoded by its tokenization_voxcpm2.py under Transformers 4.46.3 (add_special_tokens=False)", "encoded": vox}, f, ensure_ascii=False, indent=1)
    f.write("\n")

# Chatterbox: its EnTokenizer's encode, spaces as [SPACE].
from tokenizers import Tokenizer

ct = Tokenizer.from_file(src + "ResembleAI--chatterbox/tokenizer.json")
texts = ["Hello world.", "The quick brown fox, jumps over the lazy dog!", "  two  spaces", "[START]Hi there[STOP]"]
cb = {t: ct.encode(t.replace(" ", "[SPACE]")).ids for t in texts}
with open(os.path.join(out, "chatterbox_encoded.json"), "w") as f:
    json.dump({"release": "ResembleAI/chatterbox", "encoded": cb}, f, ensure_ascii=False, indent=1)
