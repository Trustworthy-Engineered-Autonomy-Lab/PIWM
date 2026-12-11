"""Rotation-equivariant latent encoder for LunarLander pixel observations.

The dataset is built from *interventions*, not observations: each scene is
rendered several times with the lander rigidly rotated about its own centre and
everything else -- position, terrain, flags -- held fixed.  The encoder is then
trained so that this pixel-space rotation acts on the latent as a literal SO(2)
rotation of a reserved sub-block, and so that applying that latent rotation and
decoding reproduces the rotated frame.
"""

__all__ = ["data", "models", "render", "utils", "demo", "traj", "wm"]
