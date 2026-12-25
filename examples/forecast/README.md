# forecast

What a series does next, with a time-series model: the median of each step
ahead and its quantiles.

```bash
ztensor import <checkpoint> --arch chronos.poem -a size=bolt_tiny -o chronos.zt
cargo build -p forecast --release   # from examples
pie run forecast --file series=sales.csv -- --horizon 24
```

The series is numbers in order, oldest first, split by commas or white space;
`--values "3,4,6,5"` gives them in place of a file. `--horizon` defaults to the
steps the model reads out at once. `--arch timesfm2.poem -a size=2p5_200m`
imports TimesFM 2.5, which reaches 1024 steps; `size=2p0_500m`, TimesFM 2.0,
takes `--class` 0 (up to daily steps), 1 (weekly, monthly) or 2 (longer).
