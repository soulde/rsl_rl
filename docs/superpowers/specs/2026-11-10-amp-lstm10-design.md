# AMP 10-frame LSTM discriminator

User direction: replace short two-frame AMP classification with LSTM + Linear over ten frames, to make dwell duration observable. No dataset file format changes and no inference-policy patches.

## Selected approach

Add a configurable sequence discriminator to RSL-RL AMP: LSTM(feature_dim, hidden_size=128, num_layers=1, batch_first=True), followed by Linear(128,1) on the last temporal output. Ten real states at the 20ms control period span 180ms between first and last timestamps. Every window is evaluated with zero-initialized hidden/cell states; no hidden state survives between shuffled replay samples.

Alternatives: a flattened MLP would expose a time window but does not match the requested architecture; an indefinitely stateful LSTM would require recurrent replay/burn-in and does not define a fixed ten-frame input. Neither is selected.

## Collection and expert sampling

- Maintain per-environment rolling observations and valid lengths. Include the terminal pre-reset state in an old episode window when available; clear that environment's history before accepting its new reset state. Never concatenate episodes.
- Windows shorter than ten real frames receive zero AMP style contribution and are excluded from discriminator replay; task rewards continue normally. Do not repeat-pad initial policy states, since only-policy padding would make the classes trivially distinguishable.
- Expert sampling returns chronological ten-frame windows from a single motion. Use the same control-frame interval as the environment; respect motion FPS and existing validated transition masks. Short clips are not valid sequence experts but can remain valid RSI sources. Do not edit NPZ files or splice clips.
- Normalize each frame with shared per-feature moments. Replay stores complete ten-frame windows; preserve chronology during sampling. Warn in documentation that one million 42D windows require about 1.68 GB for float32 replay alone.

## Loss, persistence, compatibility

- Preserve AMP least-squares loss and reward mixing coefficients. Gradient penalty covers all time/feature coordinates, summed per sample, without accidental per-time averaging.
- Disable cuDNN for LSTM forwards that require second-order input gradients; verify CUDA gradient-penalty backward when GPU is available. CPU tests are mandatory.
- Keep existing two-frame MLP mode as the backward-compatible default. Enable new mode explicitly with discriminator_type=lstm and amp_sequence_length=10; provide configurable LSTM hidden size/layer count.
- New checkpoints record discriminator architecture/sequence metadata and replay shape. Incompatible checkpoint loads fail directly. No silent conversion of MLP weights or two-frame replay to LSTM windows. Only transient environment history is cleared on a fresh environment restart.
- The actor/critic, deployment policy format and single-frame environment AMP observation layout remain unchanged. Do not start training, commit or push as part of this request.

## Workspace and verification

The main /home/jvwei/rsl_rl checkout is on feat/supermimic and contains unrelated uncommitted user edits, including BaseMotionDataset task filtering. Implement in an isolated worktree/branch without resetting or overwriting those edits; report the final location.

Tests must cover sequence chronology and FPS alignment; clip/validation-mask boundaries; reset and terminal handling; warm-up exclusion; forward/backward including gradient-penalty second derivatives; checkpoint round trips and incompatible shapes; unchanged legacy two-frame behavior. A CPU synthetic update and a small existing-data sampling check will exercise integration without launching Isaac Lab training.
