# gumbel-watermark

Gumbel-max watermarking (Aaronson): each token is the argmax of `log p / T + g`,
with `g` keyed by a secret and a hash of the last `context_width` tokens. The
run detects its own text under the secret and a decoy secret, and reports a
z-score over the distinct contexts.

The check passes when the keyed z reaches 4 over at least 100 distinct
contexts; with fewer it gives no verdict. On a peaked model the keyed sampler
can loop and stop making new contexts; the verdict then says so, and a
different prompt or secret helps.
