"""Check the external CLIP text path against training vectors before using it."""

import argparse

import numpy as np

from experiments.bounds import language

from .corpus import OUT, asset, cohort, session, unit


def encode(model, tokenizer, phrases):
    out = []
    for i in range(0, len(phrases), 16):
        entries = tokenizer.encode_batch(phrases[i : i + 16])
        ids = np.array([t.ids for t in entries], np.int64)
        out.append(model.run(["text_embeds"], {"input_ids": ids})[0])
    return unit(np.concatenate(out).astype(np.float32))


def main(fetch):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(asset("tokenizer.json", fetch)))
    tokenizer.enable_padding(pad_id=49407, pad_token="<|endoftext|>")
    model = session(asset("text_model_fp16.onnx", fetch))
    rows = language.annotations(fetch)
    old = language.texts(rows, fetch)
    ids = np.arange(0, len(rows), 199)
    check = encode(model, tokenizer, [rows[i][2] for i in ids])
    sim = np.sum(check * old[ids], axis=1)
    print("cosine", np.percentile(sim, [0, 5, 50, 100]))
    if sim.min() < 0.98:
        raise ValueError("Text model mismatch")
    _, test = cohort(fetch)
    x = encode(model, tokenizer, [r[2] for r in test])
    np.savez(OUT / "text.npz", x=x, check=sim)
    print(x.shape)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true")
    main(parser.parse_args().download)
