"""Compatibility imports for the shared implicit shape and carve helpers."""

from ..geometry.regions import (
    DEFAULT_SHAPE_BATCH_SIZE as DEFAULT_SHAPE_BATCH_SIZE,
    ImplicitShape as ImplicitShape,
    NanoShape as NanoShape,
    evaluate_shape_field as evaluate_shape_field,
    merge_stable_topk as merge_stable_topk,
    resolve_shape_center as resolve_shape_center,
)

__all__ = ["DEFAULT_SHAPE_BATCH_SIZE", "ImplicitShape", "NanoShape"]
