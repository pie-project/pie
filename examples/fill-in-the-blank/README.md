# fill-in-the-blank

The words a masked language model would put in a text's blanks, likeliest
first, with their probabilities. ModernBERT (`answerdotai/ModernBERT-base`),
its masked-language head (the part `mlm`) served.

```bash
ztensor import <checkpoint> --arch modernbert.poem -a size=base -o modernbert.zt
cargo build -p fill-in-the-blank --release   # from examples
pie run fill-in-the-blank -- --text "The capital of France is [MASK]."
```

`[MASK]` is a blank, one token wide; a text may hold several, each filled as
if the others stayed blank. `--top` is how many words to answer for each (5 by
default).
