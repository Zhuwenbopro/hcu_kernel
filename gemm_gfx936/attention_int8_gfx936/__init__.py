"""Raw-X INT8 attention projections for gfx936."""
__all__ = ["AttentionInt8"]


def __getattr__(name):
    if name == "AttentionInt8":
        from .runtime import AttentionInt8

        return AttentionInt8
    raise AttributeError(name)
