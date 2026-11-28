# Smooth optimization animation

Seed 0, standard initialization, same fixed blobs/crescents data and training recipe as before. Training was rerun with genuine trajectory snapshots every 2 updates through step 1000, every 10 updates through 4000, then every 50 updates. No image or trajectory interpolation.

Playback samples approximately equal increments of RMS trajectory change, so the fast initial changes receive more frames. Each frame displays all 64 samples at all 65 layer states. Fixed cameras and axes. The animation ends when both datasets' strings stay within 0.06 RMS hidden-coordinate units of their final strings (2% of the target separation). This is a visual stabilization tolerance, not a claim that optimization has converged.

Frames last 40 ms, with a 200 ms final hold; maximum 135 frames gives at most 5.56 seconds. timing.json records actual frame updates, cutoff and duration. Final fitted checkpoints are checked against earlier seed-0 models.
