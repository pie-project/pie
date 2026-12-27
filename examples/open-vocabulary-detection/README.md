# open-vocabulary-detection

Boxes for text queries, or for what another picture shows, with OWLv2
(`google/owlv2-base-patch16-ensemble`): each detection's query, score and box
in the picture's pixels.

```bash
ztensor import <checkpoint> --arch owl2.poem -a size=base_patch16 -o owl2.zt
cargo build -p open-vocabulary-detection --release   # from examples
pie run open-vocabulary-detection --file image=cats.jpg -- --queries "a cat;a remote control"
```

Queries are `;`-separated. To find by a picture, attach it and name it:

```bash
pie run open-vocabulary-detection --file image=cats.jpg --file like=cat.jpg -- --like like --threshold 0.9
```

The thing asked for is what the model is surest is an object in it (`like` in
the answer says where); of boxes that overlap the best is kept.
`--threshold` (default 0.1) is the least score kept.
