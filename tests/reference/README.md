# Pinned DPPO loss reference

`dppo_diffusion_ppo_cc7234a.txt` is an unmodified snapshot of
`model/diffusion/diffusion_ppo.py` from the official repository:
https://github.com/irom-princeton/dppo/tree/cc7234ad7ff39a8f32de3af903606723a16f0648

SHA256: `e6071bb23b426b0c75e347ccde71bb91e3a572de0b17f0a28fa294dc3f3ca563`.
Copyright (c) 2024 Intelligent Robot Motion Lab; MIT license reproduced in
`src/bicycle_sim/rl/licenses/DPPO-MIT.txt`.

The regression test executes the hash-pinned `loss` method with synthetic inputs
and compares it with our denoising PPO surrogate. It does not import or install
the upstream environment, Hydra, or logging stack.
