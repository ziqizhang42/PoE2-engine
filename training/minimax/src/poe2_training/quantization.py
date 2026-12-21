"""Fold and quantize trained pattern residuals for integer engine inference."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .dataset import NumpyFeatureBatch
from .net_file import (
    LAYER_INPUT_COUNT,
    LAYER_OUTPUT_BITS,
    LAYER_UNIT_COUNT,
    LAYER_WEIGHT_BITS,
    MAXIMUM_LAYER_BIAS,
    POTENTIAL_FEATURE_COUNT,
    POTENTIAL_LAYER_INPUT_COUNT,
    SEGMENT_FEATURE_COUNT,
    SEGMENT_LAYER_INPUT_COUNT,
)
from .patterns import REVERSAL_ORBITS, phase_basis
from .potentials import potential_features
from .segments import segment_counts
from .summaries import gain_summaries, ranking_features

LAYER_QUANTIZATION = "int16-weights-2^-10-int32-bias-int16-output-2^-12-v1"


@dataclass(frozen=True)
class FoldedLayer:
    """The layer in raw input units: biases and weights per gain knot, and output weights."""

    bias: np.ndarray
    weights: np.ndarray
    output: np.ndarray


@dataclass(frozen=True)
class QuantizedLayer:
    """The layer as a pattern-gain net stores it."""

    bias: np.ndarray
    weights: np.ndarray
    output: np.ndarray


@dataclass(frozen=True)
class FoldedPatternModel:
    """Training standardization folded into raw feature weights."""

    name: str
    line_knots: tuple[int, ...]
    gain_knots: tuple[int, ...] | None
    intercept: np.ndarray
    line_weights: np.ndarray
    gain_weights: np.ndarray | None
    layer: FoldedLayer | None = None


@dataclass(frozen=True)
class QuantizedPatternModel:
    """One common power-of-two fixed-point scale for deterministic inference."""

    name: str
    fractional_bits: int
    line_knots: tuple[int, ...]
    gain_knots: tuple[int, ...] | None
    intercept: np.ndarray
    line_weights: np.ndarray
    gain_weights: np.ndarray | None
    layer: QuantizedLayer | None = None

    @property
    def scale(self) -> int:
        return 1 << self.fractional_bits


def _array(value: Any, shape: tuple[int, ...], name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.shape != shape or not bool(np.isfinite(result).all()):
        raise ValueError(f"{name} has invalid dimensions or values")
    return result


def fold_pattern_model(experiment: dict[str, Any], model: dict[str, Any]) -> FoldedPatternModel:
    """Remove training-only centering/scaling without changing predictions."""
    features = experiment.get("features")
    config = model.get("config")
    if not isinstance(features, dict) or not isinstance(config, dict):
        raise ValueError("pattern experiment model metadata is incomplete")
    line_knots = tuple(config.get("line_knots", ()))
    gain_value = config.get("gain_knots")
    gain_knots = tuple(gain_value) if gain_value is not None else None
    if not line_knots:
        raise ValueError("pattern model has no line knots")

    line_center = _array(features.get("line_center"), (1716,), "line center")
    line_scale = _array(features.get("line_scale"), (1716,), "line scale")
    if not bool((line_scale > 0.0).all()):
        raise ValueError("line scale must be positive")
    standardized_line = _array(
        model.get("line_weights"), (len(line_knots), 1716), "line weights"
    )
    phase_weights = _array(model.get("phase_weights"), (50,), "phase weights")
    line_weights = standardized_line / line_scale
    line_offset = -(line_weights @ line_center)
    plys = np.arange(50, dtype=np.uint8)
    intercept = phase_weights + phase_basis(plys, line_knots) @ line_offset

    gain_weights: np.ndarray | None = None
    if gain_knots is not None:
        gain_center = _array(features.get("gain_center"), (19,), "gain center")
        gain_scale = _array(features.get("gain_scale"), (19,), "gain scale")
        if not bool((gain_scale > 0.0).all()):
            raise ValueError("gain scale must be positive")
        standardized_gain = _array(
            model.get("gain_weights"), (len(gain_knots), 19), "gain weights"
        )
        gain_weights = standardized_gain / gain_scale
        gain_offset = -(gain_weights @ gain_center)
        intercept = intercept + phase_basis(plys, gain_knots) @ gain_offset
    elif model.get("gain_weights") is not None:
        raise ValueError("gain-free pattern model contains gain weights")

    layer: FoldedLayer | None = None
    if model.get("layer_weights") is not None:
        if gain_knots is None:
            raise ValueError("a layer needs the gain knots")
        width = layer_width(config.get("segment_inputs", 0), config.get("potential_inputs", 0))
        shape = (len(gain_knots), LAYER_UNIT_COUNT, width)
        center = _array(features.get("layer_center"), (width,), "layer center")
        scale = _array(features.get("layer_scale"), (width,), "layer scale")
        if not bool((scale > 0.0).all()):
            raise ValueError("layer scale must be positive")
        weights = _array(model.get("layer_weights"), shape, "layer weights") / scale
        bias = _array(model.get("layer_bias"), (LAYER_UNIT_COUNT,), "layer bias")
        layer = FoldedLayer(
            bias=np.ascontiguousarray(bias - weights @ center, dtype=np.float64),
            weights=np.ascontiguousarray(weights, dtype=np.float64),
            output=_array(model.get("layer_output"), (LAYER_UNIT_COUNT,), "layer output"),
        )

    return FoldedPatternModel(
        name=str(model.get("name")),
        line_knots=line_knots,
        gain_knots=gain_knots,
        intercept=np.ascontiguousarray(intercept, dtype=np.float64),
        line_weights=np.ascontiguousarray(line_weights, dtype=np.float64),
        gain_weights=(np.ascontiguousarray(gain_weights, dtype=np.float64)
                      if gain_weights is not None else None),
        layer=layer,
    )


def layer_width(segment_inputs: int, potential_inputs: int = 0) -> int:
    if segment_inputs not in (0, SEGMENT_FEATURE_COUNT):
        raise ValueError("invalid number of segment inputs")
    if potential_inputs and (potential_inputs != POTENTIAL_FEATURE_COUNT or not segment_inputs):
        raise ValueError("invalid number of potential inputs")
    return LAYER_INPUT_COUNT + segment_inputs + potential_inputs


def layer_features(batch: NumpyFeatureBatch, width: int) -> np.ndarray:
    """Return the columns that follow the gain summaries in the layer."""
    ranks = ranking_features(batch.own_gains, batch.opponent_gains)
    if width == POTENTIAL_LAYER_INPUT_COUNT:
        return np.concatenate((ranks, segment_counts(batch), potential_features(batch)), axis=1)
    if width == SEGMENT_LAYER_INPUT_COUNT:
        return np.concatenate((ranks, segment_counts(batch)), axis=1)
    if width != LAYER_INPUT_COUNT:
        raise ValueError("unsupported layer input count")
    return ranks


def layer_inputs(batch: NumpyFeatureBatch, width: int = LAYER_INPUT_COUNT) -> np.ndarray:
    return np.concatenate((gain_summaries(batch.own_gains, batch.opponent_gains),
                           layer_features(batch, width)), axis=1)


def predict_folded(batch: NumpyFeatureBatch, model: FoldedPatternModel) -> np.ndarray:
    """Evaluate folded floating-point weights using runtime-style line lookups."""
    orbit_ids = REVERSAL_ORBITS.raw_to_orbit[np.asarray(batch.line_patterns, dtype=np.int64)]
    line_sums = np.stack(
        [weights[orbit_ids].sum(axis=1) for weights in model.line_weights], axis=1
    )
    result = model.intercept[np.asarray(batch.plys, dtype=np.int64)]
    result = result + (
        line_sums * phase_basis(batch.plys, model.line_knots)
    ).sum(axis=1)
    if model.gain_weights is not None:
        if model.gain_knots is None:
            raise ValueError("folded gain weights have no phase knots")
        gains = gain_summaries(batch.own_gains, batch.opponent_gains)
        gain_sums = gains @ model.gain_weights.T
        result = result + (
            gain_sums * phase_basis(batch.plys, model.gain_knots)
        ).sum(axis=1)
    if model.layer is not None:
        if model.gain_knots is None:
            raise ValueError("a folded layer has no phase knots")
        inputs = layer_inputs(batch, model.layer.weights.shape[2])
        phase = phase_basis(batch.plys, model.gain_knots)
        units = sum(phase[:, knot, None] * (inputs @ model.layer.weights[knot].T +
                                            model.layer.bias[knot])
                    for knot in range(len(model.gain_knots)))
        result = result + np.maximum(units, 0.0) @ model.layer.output
    return np.ascontiguousarray(result, dtype=np.float64)


def quantize_pattern_model(model: FoldedPatternModel,
                           fractional_bits: int) -> QuantizedPatternModel:
    """Quantize tables to int16 and the per-ply intercept to int32."""
    if fractional_bits < 0 or fractional_bits > 20:
        raise ValueError("fractional bits must be between zero and twenty")

    def quantize(values: np.ndarray, dtype: Any, name: str,
                 bits: int = fractional_bits) -> np.ndarray:
        rounded = np.rint(values * (1 << bits))
        limits = np.iinfo(dtype)
        if bool((rounded < limits.min).any()) or bool((rounded > limits.max).any()):
            raise OverflowError(f"{name} does not fit {np.dtype(dtype).name}")
        return np.ascontiguousarray(rounded, dtype=dtype)

    # The layer's scales belong to the design, not to the tables' common scale.
    raw = model.layer
    if raw is not None and raw.weights.shape[2] == POTENTIAL_LAYER_INPUT_COUNT:
        # ReLU(2x) = 2 ReLU(x). Use one more bit of precision for each unit's
        # input weights when it fits, paying for it at the smaller output table.
        peak = np.max(np.abs(raw.weights), axis=(0, 2))
        bias_peak = np.max(np.abs(raw.bias), axis=0)
        double = ((peak * (2 << LAYER_WEIGHT_BITS) <= np.iinfo(np.int16).max) &
                  (bias_peak * (2 << LAYER_WEIGHT_BITS) <= MAXIMUM_LAYER_BIAS))
        scale = np.where(double, 2.0, 1.0)
        raw = FoldedLayer(raw.bias * scale, raw.weights * scale[None, :, None],
                          raw.output / scale)
    layer = None if raw is None else QuantizedLayer(
        bias=quantize(raw.bias, np.int32, "layer biases", LAYER_WEIGHT_BITS),
        weights=quantize(raw.weights, np.int16, "layer weights", LAYER_WEIGHT_BITS),
        output=quantize(raw.output, np.int16, "layer output weights",
                        LAYER_OUTPUT_BITS),
    )
    return QuantizedPatternModel(
        name=model.name,
        fractional_bits=fractional_bits,
        line_knots=model.line_knots,
        gain_knots=model.gain_knots,
        intercept=quantize(model.intercept, np.int32, "intercept"),
        line_weights=quantize(model.line_weights, np.int16, "line weights"),
        gain_weights=(quantize(model.gain_weights, np.int16, "gain weights")
                      if model.gain_weights is not None else None),
        layer=layer,
    )


def quantized_layer(quantization: dict[str, Any], knots: int,
                    segment_inputs: int = 0, potential_inputs: int = 0) -> QuantizedLayer | None:
    """Return the layer of a training report's quantized model, or None if it has none."""
    layer = quantization.get("layer")
    if layer is None:
        return None
    if not isinstance(layer, dict) or layer.get("definition") != LAYER_QUANTIZATION:
        raise ValueError("quantized layer is not in the supported form")
    bias = np.asarray(layer.get("bias"), dtype=np.int64)
    weights = np.asarray(layer.get("weights"), dtype=np.int64)
    output = np.asarray(layer.get("output"), dtype=np.int64)
    if (bias.shape != (knots, LAYER_UNIT_COUNT) or
            weights.shape != (knots, LAYER_UNIT_COUNT, layer_width(segment_inputs, potential_inputs)) or
            output.shape != (LAYER_UNIT_COUNT,)):
        raise ValueError("quantized layer table dimensions are invalid")
    for values, dtype in ((bias, np.int32), (weights, np.int16), (output, np.int16)):
        limits = np.iinfo(dtype)
        if bool((values < limits.min).any()) or bool((values > limits.max).any()):
            raise ValueError("quantized layer value is outside its declared storage type")
    return QuantizedLayer(bias=np.ascontiguousarray(bias, dtype=np.int32),
                          weights=np.ascontiguousarray(weights, dtype=np.int16),
                          output=np.ascontiguousarray(output, dtype=np.int16))


def _rounded_divide(numerator: np.ndarray, denominator: int) -> np.ndarray:
    if denominator <= 0:
        raise ValueError("integer interpolation denominator must be positive")
    values = np.asarray(numerator, dtype=np.int64)
    magnitude = (np.abs(values) + denominator // 2) // denominator
    return np.where(values < 0, -magnitude, magnitude)


def _interpolate_integer(values: np.ndarray, plys: np.ndarray,
                         knots: tuple[int, ...]) -> np.ndarray:
    matrix = np.asarray(values, dtype=np.int64)
    phases = np.asarray(plys, dtype=np.int64)
    if matrix.shape != (phases.size, len(knots)):
        raise ValueError("integer interpolation inputs are incompatible")
    if len(knots) == 1:
        return matrix[:, 0]
    result = np.empty(phases.size, dtype=np.int64)
    for lower, upper in zip(range(len(knots) - 1), range(1, len(knots))):
        left = knots[lower]
        right = knots[upper]
        selected = (phases >= left) & (phases <= right)
        if lower > 0:
            selected &= phases > left
        distance = phases[selected] - left
        numerator = ((right - phases[selected]) * matrix[selected, lower] +
                     distance * matrix[selected, upper])
        result[selected] = _rounded_divide(numerator, right - left)
    return result


def _interpolate_knots(values: np.ndarray, ply: int, knots: tuple[int, ...]) -> np.ndarray:
    """Return knot-major integer values at one ply, each rounded as the engine rounds them."""
    upper = 1
    while ply > knots[upper]:
        upper += 1
    left, right = knots[upper - 1], knots[upper]
    return _rounded_divide((right - ply) * values[upper - 1].astype(np.int64) +
                           (ply - left) * values[upper].astype(np.int64), right - left)


def predict_layer_fixed(batch: NumpyFeatureBatch, layer: QuantizedLayer,
                        knots: tuple[int, ...], fractional_bits: int) -> np.ndarray:
    """Evaluate the integer layer exactly as the engine does, in the tables' fixed-point unit."""
    shift = LAYER_WEIGHT_BITS + LAYER_OUTPUT_BITS - fractional_bits
    if shift < 0:
        raise ValueError("the layer is coarser than the tables' fixed-point unit")
    plys = np.asarray(batch.plys, dtype=np.int64)
    inputs = layer_inputs(batch, layer.weights.shape[2]).astype(np.int64)
    output = layer.output.astype(np.int64)
    weighted = np.zeros(plys.size, dtype=np.int64)
    for ply in np.unique(plys):
        selected = plys == ply
        units = (inputs[selected] @ _interpolate_knots(layer.weights, int(ply), knots).T +
                 _interpolate_knots(layer.bias, int(ply), knots))
        weighted[selected] = np.maximum(units, 0) @ output
    return _rounded_divide(weighted, 1 << shift)


def predict_quantized_fixed(batch: NumpyFeatureBatch,
                            model: QuantizedPatternModel) -> np.ndarray:
    """Evaluate the integer tables and retain the fixed-point residual accumulator."""
    plys = np.asarray(batch.plys, dtype=np.int64)
    orbit_ids = REVERSAL_ORBITS.raw_to_orbit[np.asarray(batch.line_patterns, dtype=np.int64)]
    line_sums = np.stack(
        [weights[orbit_ids].sum(axis=1, dtype=np.int64) for weights in model.line_weights],
        axis=1,
    )
    total = model.intercept[plys].astype(np.int64)
    total += _interpolate_integer(line_sums, plys, model.line_knots)
    if model.gain_weights is not None:
        if model.gain_knots is None:
            raise ValueError("quantized gain weights have no phase knots")
        gains = gain_summaries(batch.own_gains, batch.opponent_gains).astype(np.int64)
        gain_sums = gains @ model.gain_weights.astype(np.int64).T
        total += _interpolate_integer(gain_sums, plys, model.gain_knots)
    if model.layer is not None:
        if model.gain_knots is None:
            raise ValueError("a quantized layer has no phase knots")
        total += predict_layer_fixed(batch, model.layer, model.gain_knots, model.fractional_bits)
    return np.ascontiguousarray(total, dtype=np.int64)


def predict_quantized(batch: NumpyFeatureBatch,
                      model: QuantizedPatternModel) -> np.ndarray:
    """Evaluate the integer tables and round the residual to whole score units."""
    total = predict_quantized_fixed(batch, model)
    return np.ascontiguousarray(_rounded_divide(total, model.scale), dtype=np.float64)
