"""Two-stage encoder for LunarLander pixel observations.

Stage 1: an unsupervised convolutional VAE over single frames.
Stage 2: a probe that reads the physical state off the frozen VAE latents.
"""
