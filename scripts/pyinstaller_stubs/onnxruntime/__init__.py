"""Placeholder so labelme's Windows import of onnxruntime succeeds.

The real onnxruntime is excluded from the portable build: AI assist models are
not needed for manual polygon labeling, and pulling them in adds torch (~310MB).
"""

__version__ = "0.0.0-stub"
