# robot-actions

The next chunk of a robot's actions, from its camera pictures, its state and
a task in words, by a vision-language-action policy: SmolVLA
(`lerobot/smolvla_base` and its fine-tunes) or pi0 (`lerobot/pi0_base`).

```bash
# the tokenizer.json the policy's program names lies beside its weights
ztensor import <checkpoint> --arch smolvla.poem -o policy.zt
cargo build -p robot-actions --release   # from examples
pie run robot-actions --file front=front.png --file wrist=wrist.png --file stats=stats.json -- \
  --task "pick up the red block" --cameras front,wrist --state 0.31,-0.22,0.55,1.2,-0.8,0.07,0.4,-0.1 --stats stats
```

Neither release holds a tokenizer.json. SmolVLA's is
`HuggingFaceTB/SmolVLM2-500M-Video-Instruct`'s; pi0's is
`google/paligemma-3b-pt-224`'s, which Hugging Face gives once Google's terms
are accepted.

Answers `{"actions": [[...], ...]}`, the first to be done first. `stats` is
what the policy was trained by, `{"state_mean": [...], "state_std": [...],
"action_mean": [...], "action_std": [...]}`: a LeRobot checkpoint holds it as
`observation.state.mean` and so on in its
`policy_preprocessor_*_normalizer_processor.safetensors`. Without it the state
goes in and the actions come out as they are.
