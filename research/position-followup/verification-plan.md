# Implementation cross-check

Written after seeing the NumPy results in `f73e392`, before running the PyTorch comparison.
Recompute all 53 arms and both plain contrasts for every row in the three groups. Load the pinned
file with safetensors, use dense unpadded float32 torch operations at every position, and replace
projected source contributions in residual space. Use the same frozen token sequences and noun
list, but no NumPy forward, patching or scoring code. Check both raw contrast and normalized
directional differences (maximum 0.005 nat and 0.002 respectively), the sign of the borderline
H02 installation and removal half-effect margins, and the original decisions on C6-d2. Any
disagreement is an implementation question to resolve before drawing conclusions. This is a
second code path by the same AI assistant. It is neither independent human review nor new data.
