"""トークンの正解を tests/golden/tokens.json に保存する。使い方: python scripts/tokens.py(tokenizers<1 が必要)"""
import json, random
from pathlib import Path
from tokenizers import Tokenizer

root = Path(__file__).resolve().parent.parent
tok = Tokenizer.from_file(str(root / "models/tokenizer.json"))
texts = ["", " ", "  ", "\n", " a", "  a", "a  b", "a \n b\n\n", "a\u3000 b", "\u3000\u3000あ", "\t\tx ", "it's we'll I'd they're can't 'x 'S", "1+1は？ ２０２６年 Ⅷ ½ ٣",
         "ユーザー: こんにちは！\nアシスタント: ", "🥓🥓 👨‍👩‍👧‍👦", "が ガ ﾊﾟ é e\u0301", "ก็ हिन्दी العربية", "ⓐ ͅ ⅰ", "<eos>", "あ<eos>い<unk>", "<eo<eos>s> <", "あ" * 300,
         "\x00\x01\x7f\x85\xa0b\u200bc\u2028d", "カリカリに焼いたベーコンは、とても美味しいです。" * 5, "https://example.com/?q=a_b#1", "\U0002000b 𠮷野家 﨑"]
rng = random.Random(1)
pools = [[" ", "\n", "\u3000", "a", "Z", "'s", "'ll", "1", "½", "、", "!", "あ", "漢", "e\u0301", "🥓", "\t", "<eos>", "ー"], [chr(c) for c in range(0x3040, 0x30ff)],
         [chr(c) for c in range(1, 0x3000) if not 0xd800 <= c < 0xe000]]
texts += ["".join(rng.choice(p) for _ in range(rng.randint(1, 40))) for p in pools for _ in range(150)]
(root / "tests/golden/tokens.json").write_text(json.dumps([[t, tok.encode(t).ids] for t in texts], separators=(",", ":")))
