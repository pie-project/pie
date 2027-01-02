# Tokenizers pie ships

A release that is one file of weights (a single-file checkpoint) holds no
tokenizer. An importer names the files here for it, after the release's own:

```python
b.read_tokenizer(s.tokenizer, ["tokenizer/vocab.json+tokenizer/merges.txt", "shipped:clip/vocab.json+clip/merges.txt"])
```

Only the vocabulary is here, or the `tokenizer.json` that holds it. What frames a prompt (its added tokens, its
padding) is the model's statement of its tokenizer (`models/lib/text_tokenizers.poem`).

| Folder | Vocabulary | From | License |
| --- | --- | --- | --- |
| `clip` | CLIP's byte-pair encoding: 49,408 tokens, 48,894 merges | [openai/CLIP](https://github.com/openai/CLIP) `clip/bpe_simple_vocab_16e6.txt.gz`, in the `vocab.json` and `merges.txt` its diffusers pipelines ship | MIT, Copyright (c) 2021 OpenAI (`clip/LICENSE`) |
