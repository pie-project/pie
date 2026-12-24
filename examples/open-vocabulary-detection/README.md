# open-vocabulary-detection

Boxes for text queries with OWLv2 (`google/owlv2-base-patch16-ensemble`):
each detection's query, score and box in the picture's pixels.

```bash
ztensor import <checkpoint> --arch owl2.poem -a size=base_patch16 -o owl2.zt
cargo build -p open-vocabulary-detection --release   # from examples
pie run open-vocabulary-detection --file image=cats.jpg -- --queries "a cat;a remote control"
```

Queries are `;`-separated. `--threshold` (default 0.1) is the least score kept.
