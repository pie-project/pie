# image-classification

The classes a picture is read into, likeliest first, with their
probabilities. Any model whose meta states `classify` is served: ViT
(`google/vit-base-patch16-224`), ConvNeXt (`facebook/convnext-tiny-224`).

```bash
ztensor import <checkpoint> --arch vit.poem -a size=base -o vit-base.zt
cargo build -p image-classification --release   # from examples
pie run image-classification --file image=cats.jpg -- --top 5
```

`--top` is how many classes to answer (5 by default). The size a picture is
read at, how it is resampled, the passes the head takes and the class names
are the model's own, in its meta.
