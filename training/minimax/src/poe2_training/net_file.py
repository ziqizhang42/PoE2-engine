"""Read and write PoE2 net files, the engine's loadable evaluator parameters."""

from __future__ import annotations

import hashlib
import re
import struct
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path


class NetFileError(ValueError):
    """Raised when bytes are not a valid net file or parameters cannot be stored."""


MAGIC = b"POE2NET\0"
CONTAINER_VERSION = 1
PATTERN_GAIN_DESIGN = "pattern-gain-v1"
# pattern-gain-v1 plus a layer of units over the gain summaries and the ranking features.
PATTERN_GAIN_LAYER_DESIGN = "pattern-gain-v2"
PATTERN_GAIN_SEGMENT_DESIGN = "pattern-gain-v3"
PATTERN_GAIN_POTENTIAL_DESIGN = "pattern-gain-v4"
SUPPORTED_DESIGNS = (PATTERN_GAIN_DESIGN, PATTERN_GAIN_LAYER_DESIGN,
                     PATTERN_GAIN_SEGMENT_DESIGN, PATTERN_GAIN_POTENTIAL_DESIGN)
FRACTIONAL_BITS = 5
PLY_COUNT = 50
ORBIT_COUNT = 1716
GAIN_FEATURE_COUNT = 19
LINE_KNOTS = (0, 28, 49)
GAIN_KNOTS = (0, 12, 24, 36, 49)
LINE_KNOT_COUNT = len(LINE_KNOTS)
GAIN_KNOT_COUNT = len(GAIN_KNOTS)
LAYER_UNIT_COUNT = 16
RANKING_FEATURE_COUNT = 12
# The layer reads the gain summaries, then the ranking features.
LAYER_INPUT_COUNT = GAIN_FEATURE_COUNT + RANKING_FEATURE_COUNT
SEGMENT_FEATURE_COUNT = 54
SEGMENT_LAYER_INPUT_COUNT = LAYER_INPUT_COUNT + SEGMENT_FEATURE_COUNT
POTENTIAL_FEATURE_COUNT = RANKING_FEATURE_COUNT + 4
POTENTIAL_LAYER_INPUT_COUNT = SEGMENT_LAYER_INPUT_COUNT + POTENTIAL_FEATURE_COUNT
# A layer weight or bias counts 2^-10, and an output weight 2^-12.
LAYER_WEIGHT_BITS = 10
LAYER_OUTPUT_BITS = 12
# The largest magnitude each layer input can take, as the engine bounds them.
LAYER_INPUT_BOUNDS = (*(255,) * 8, *(49,) * 8, 1, 1, 255, *(510,) * 6, 510, 510, 765, 510, 1020, 510)
# At most two segments of the same size per line, over 36 lines.
SEGMENT_INPUT_BOUNDS = (*LAYER_INPUT_BOUNDS, *(72,) * SEGMENT_FEATURE_COUNT)
# The four lines share at most 640 quarter points between players. Each
# blended gain is at most 735, each swing at most 991 including rounding.
POTENTIAL_INPUT_BOUNDS = (*SEGMENT_INPUT_BOUNDS, *(991,) * 6,
                          1470, 991, 2205, 991, 2940, 991, *(735,) * 4)
MAXIMUM_LAYER_BIAS = 1 << 30
MAXIMUM_LAYER_REACH = 1 << 46
# pattern-gain-v1 tables in file order: line knots (u8), gain knots (u8), intercepts (i32),
# line weights (i16, knot-major), gain weights (i16, knot-major).
TABLE_SIZES = (LINE_KNOT_COUNT, GAIN_KNOT_COUNT, PLY_COUNT,
               LINE_KNOT_COUNT * ORBIT_COUNT, GAIN_KNOT_COUNT * GAIN_FEATURE_COUNT)
# pattern-gain-v2 adds the layer's biases (i32, knot-major, then unit), its weights (i16,
# knot-major, then unit, then input), and its output weights (i16).
LAYER_TABLE_SIZES = (GAIN_KNOT_COUNT * LAYER_UNIT_COUNT,
                     GAIN_KNOT_COUNT * LAYER_UNIT_COUNT * LAYER_INPUT_COUNT, LAYER_UNIT_COUNT)
SEGMENT_TABLE_SIZES = (GAIN_KNOT_COUNT * LAYER_UNIT_COUNT,
                       GAIN_KNOT_COUNT * LAYER_UNIT_COUNT * SEGMENT_LAYER_INPUT_COUNT,
                       LAYER_UNIT_COUNT)
POTENTIAL_TABLE_SIZES = (GAIN_KNOT_COUNT * LAYER_UNIT_COUNT,
                         GAIN_KNOT_COUNT * LAYER_UNIT_COUNT * POTENTIAL_LAYER_INPUT_COUNT,
                         LAYER_UNIT_COUNT)
_TABLE_CODES = "BBihh"
_LAYER_TABLE_CODES = "ihh"
DESIGN_BYTES = 32
FIXED_HEADER_BYTES = 56
TRAILER_BYTES = 32
MAXIMUM_METADATA_BYTES = 16384
MAXIMUM_INTERCEPT = 1 << 24
FILE_SUFFIX = ".poe2net"
# Learned values per pattern-gain-v1 net: intercepts, line weights, and gain weights. The knots
# are fixed by the design.
PARAMETER_COUNT = PLY_COUNT + LINE_KNOT_COUNT * ORBIT_COUNT + GAIN_KNOT_COUNT * GAIN_FEATURE_COUNT
TWO_PLY_CLOSURE_TEACHER = "two-ply-closure"

_KEY = re.compile(r"[a-z][a-z0-9_]*")
_SHA256 = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class GainLayerParameters:
    """Integer parameters of the layer of one pattern-gain net, in file order."""

    bias: tuple[int, ...]
    weights: tuple[int, ...]
    output: tuple[int, ...]
    with_segments: bool = False
    with_potentials: bool = False

    def tables(self) -> tuple[tuple[int, ...], ...]:
        return (self.bias, self.weights, self.output)


@dataclass(frozen=True)
class PatternGainParameters:
    """Integer parameters of one net, in file order; the layer is present from v2 onwards."""

    line_knots: tuple[int, ...]
    gain_knots: tuple[int, ...]
    intercept: tuple[int, ...]
    line_weights: tuple[int, ...]
    gain_weights: tuple[int, ...]
    layer: GainLayerParameters | None = None

    @property
    def design(self) -> str:
        if self.layer is None:
            return PATTERN_GAIN_DESIGN
        if self.layer.with_potentials:
            return PATTERN_GAIN_POTENTIAL_DESIGN
        return PATTERN_GAIN_SEGMENT_DESIGN if self.layer.with_segments else PATTERN_GAIN_LAYER_DESIGN

    @property
    def parameter_count(self) -> int:
        """Learned values in the net: every table but the knots."""
        return sum(len(table) for table in self.tables()[2:])

    def tables(self) -> tuple[tuple[int, ...], ...]:
        return (self.line_knots, self.gain_knots, self.intercept, self.line_weights,
                self.gain_weights, *(() if self.layer is None else self.layer.tables()))


@dataclass(frozen=True)
class NetFile:
    """One decoded net file and its identity."""

    design: str
    parameters: PatternGainParameters
    metadata: dict[str, str]
    sha256: str

    @property
    def name(self) -> str:
        return self.metadata["name"]

    @property
    def identity_sha256(self) -> str:
        """The hash that identifies the net: of its C++ header for converted nets, else its file."""
        return self.metadata.get("header_sha256") or self.sha256

    @property
    def net_id(self) -> str:
        return self.identity_sha256[:12]


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise NetFileError(message)


def _table_sizes(design: str) -> tuple[int, ...]:
    if design == PATTERN_GAIN_POTENTIAL_DESIGN:
        return TABLE_SIZES + POTENTIAL_TABLE_SIZES
    if design == PATTERN_GAIN_SEGMENT_DESIGN:
        return TABLE_SIZES + SEGMENT_TABLE_SIZES
    return TABLE_SIZES + (LAYER_TABLE_SIZES if design == PATTERN_GAIN_LAYER_DESIGN else ())


def _validate_layer(layer: GainLayerParameters) -> None:
    _require(all(-(1 << 15) <= value < (1 << 15) for value in layer.weights + layer.output),
             "net layer weights must fit int16")
    _require(all(-MAXIMUM_LAYER_BIAS <= value <= MAXIMUM_LAYER_BIAS for value in layer.bias),
             "net layer biases must lie within +/-2^30")
    _require(not layer.with_potentials or layer.with_segments,
             "the potential ranking requires segment inputs")
    bounds = (POTENTIAL_INPUT_BOUNDS if layer.with_potentials else
              SEGMENT_INPUT_BOUNDS if layer.with_segments else LAYER_INPUT_BOUNDS)
    reach = 0
    for unit in range(LAYER_UNIT_COUNT):
        rows = [knot * LAYER_UNIT_COUNT + unit for knot in range(GAIN_KNOT_COUNT)]
        # The unit's largest sum at any ply: an interpolated value lies between its knots' values.
        unit_reach = max(abs(layer.bias[row]) for row in rows)
        for index, bound in enumerate(bounds):
            unit_reach += bound * max(abs(layer.weights[row * len(bounds) + index])
                                      for row in rows)
        reach += unit_reach * abs(layer.output[unit])
    _require(reach <= MAXIMUM_LAYER_REACH, "net layer weights allow a residual beyond 2^29")


def _validate_parameters(parameters: PatternGainParameters) -> None:
    labels = ("line knots", "gain knots", "intercepts", "line weights", "gain weights",
              "layer biases", "layer weights", "layer output weights")
    for values, size, label in zip(parameters.tables(), _table_sizes(parameters.design), labels):
        _require(len(values) == size, f"net {label} must contain {size} values")
        _require(all(isinstance(value, int) and not isinstance(value, bool) for value in values),
                 f"net {label} must be integers")
    for knots, expected, label in ((parameters.line_knots, LINE_KNOTS, "line"),
                                   (parameters.gain_knots, GAIN_KNOTS, "gain")):
        _require(tuple(knots) == expected,
                 f"net {label} knots must be {', '.join(map(str, expected))} in design "
                 f"{parameters.design}")
    _require(all(-MAXIMUM_INTERCEPT <= value <= MAXIMUM_INTERCEPT
                 for value in parameters.intercept),
             "net intercepts must lie within +/-2^24")
    _require(all(-(1 << 15) <= value < (1 << 15)
                 for value in parameters.line_weights + parameters.gain_weights),
             "net weights must fit int16")
    if parameters.layer is not None:
        _validate_layer(parameters.layer)


def encode_metadata(metadata: Mapping[str, str]) -> bytes:
    """Encode metadata as sorted "key=value" lines, the one canonical form."""
    _require("name" in metadata and bool(metadata["name"]), "net metadata needs a name")
    lines = []
    for key in sorted(metadata):
        value = metadata[key]
        _require(isinstance(value, str), f"net metadata {key} must be text")
        _require(_KEY.fullmatch(key) is not None, f"net metadata key is malformed: {key!r}")
        _require(not any(ord(character) < 0x20 or ord(character) == 0x7f
                         for character in value),
                 f"net metadata {key} holds a control character")
        lines.append(f"{key}={value}\n")
    encoded = "".join(lines).encode()
    _require(len(encoded) <= MAXIMUM_METADATA_BYTES, "net metadata is too large")
    if "header_sha256" in metadata:
        _require(_SHA256.fullmatch(metadata["header_sha256"]) is not None,
                 "net metadata header_sha256 must be a SHA-256 hex digest")
    return encoded


def _table_codes(design: str) -> str:
    return _TABLE_CODES + (_LAYER_TABLE_CODES if design != PATTERN_GAIN_DESIGN else "")


def encode_net(parameters: PatternGainParameters, metadata: Mapping[str, str]) -> bytes:
    """Return the canonical bytes of a net file of the parameters' design."""
    _validate_parameters(parameters)
    metadata_bytes = encode_metadata(metadata)
    design = parameters.design.encode()
    sizes = _table_sizes(parameters.design)
    header = (MAGIC + struct.pack("<II", CONTAINER_VERSION,
                                  FIXED_HEADER_BYTES + 4 * len(sizes) + 4) +
              design + bytes(DESIGN_BYTES - len(design)) +
              struct.pack("<II", FRACTIONAL_BITS, len(sizes)) +
              struct.pack(f"<{len(sizes)}I", *sizes) +
              struct.pack("<I", len(metadata_bytes)))
    tables = b"".join(struct.pack(f"<{len(table)}{code}", *table) for table, code in
                      zip(parameters.tables(), _table_codes(parameters.design), strict=True))
    body = header + tables + metadata_bytes
    return body + hashlib.sha256(body).digest()


def decode_metadata(data: bytes) -> dict[str, str]:
    """Decode canonical metadata lines, rejecting any other encoding."""
    try:
        text = data.decode()
    except UnicodeDecodeError as error:
        raise NetFileError("net metadata is not UTF-8") from error
    _require(text == "" or text.endswith("\n"), "net metadata must end each line with a newline")
    metadata: dict[str, str] = {}
    previous = ""
    for line in text.splitlines():
        key, separator, value = line.partition("=")
        _require(bool(separator), f"net metadata line has no '=': {line!r}")
        _require(key > previous, "net metadata keys must be unique and in ascending order")
        metadata[key] = value
        previous = key
    _require(encode_metadata(metadata) == data, "net metadata is malformed")
    return metadata


def decode_net(data: bytes) -> NetFile:
    """Decode and validate one net file, as the engine does."""
    _require(data[:len(MAGIC)] == MAGIC, "not a PoE2 net file")
    _require(len(data) >= FIXED_HEADER_BYTES + TRAILER_BYTES, "net file is truncated")
    version, header_bytes = struct.unpack_from("<II", data, 8)
    _require(version == CONTAINER_VERSION,
             f"net file uses container format {version}; this reader reads format "
             f"{CONTAINER_VERSION}")
    _require(len(data) >= header_bytes + TRAILER_BYTES, "net file is truncated")
    body = data[:-TRAILER_BYTES]
    _require(hashlib.sha256(body).digest() == data[-TRAILER_BYTES:],
             "net file is damaged: its integrity check does not match its contents")
    design_field = data[16:16 + DESIGN_BYTES]
    design = design_field.rstrip(b"\0").decode("ascii", errors="replace")
    _require(design in SUPPORTED_DESIGNS,
             f"net design {design!r} is not supported (supported: {', '.join(SUPPORTED_DESIGNS)})")
    fractional_bits, table_count = struct.unpack_from("<II", data, 48)
    _require(header_bytes == FIXED_HEADER_BYTES + 4 * table_count + 4,
             "net file header is malformed")
    sizes = struct.unpack_from(f"<{table_count}I", data, 56)
    (metadata_size,) = struct.unpack_from("<I", data, 56 + 4 * table_count)
    _require(fractional_bits == FRACTIONAL_BITS,
             f"net design {design} requires {FRACTIONAL_BITS} fractional bits")
    _require(tuple(sizes) == _table_sizes(design), f"net table sizes do not match design {design}")
    offset = header_bytes
    tables = []
    for size, code in zip(sizes, _table_codes(design), strict=True):
        width = struct.calcsize(code)
        _require(offset + size * width <= len(body), "net file is truncated")
        tables.append(tuple(struct.unpack_from(f"<{size}{code}", body, offset)))
        offset += size * width
    _require(offset + metadata_size == len(body),
             "net file size does not match its header")
    layer = None
    if design != PATTERN_GAIN_DESIGN:
        with_potentials = design == PATTERN_GAIN_POTENTIAL_DESIGN
        layer = GainLayerParameters(
            *tables[len(TABLE_SIZES):],
            with_segments=design == PATTERN_GAIN_SEGMENT_DESIGN or with_potentials,
            with_potentials=with_potentials)
    parameters = PatternGainParameters(*tables[:len(TABLE_SIZES)], layer=layer)
    _validate_parameters(parameters)
    metadata = decode_metadata(body[offset:])
    return NetFile(design=design, parameters=parameters, metadata=metadata,
                   sha256=hashlib.sha256(data).hexdigest())


def read_net(path: Path) -> NetFile:
    """Read and validate one net file."""
    try:
        data = path.read_bytes()
    except OSError as error:
        raise NetFileError(f"could not read net file {path}: {error}") from error
    try:
        return decode_net(data)
    except NetFileError as error:
        raise NetFileError(f"net file {path}: {error}") from error
    except struct.error as error:
        raise NetFileError(f"net file {path} is truncated") from error


_HEADER_ARRAY = re.compile(
    r"inline constexpr std::array<std::(?:u?int\d+_t), (\d+)> (k\w+)\{\{(.*?)\}\};", re.S)
_HEADER_STRING = re.compile(r'inline constexpr std::string_view (k\w+) = "([^"]*)";')


def parameters_from_header(text: str) -> tuple[PatternGainParameters, dict[str, str]]:
    """Parse a generated C++ model header into parameters and its provenance strings."""
    arrays = {}
    for size, name, values in _HEADER_ARRAY.findall(text):
        numbers = tuple(int(item) for item in values.replace("\n", " ").split(",")
                        if item.strip())
        _require(len(numbers) == int(size), f"header array {name} has the wrong length")
        arrays[name] = numbers
    strings = dict(_HEADER_STRING.findall(text))
    required = {"kLineKnots", "kGainKnots", "kIntercept", "kLineWeights", "kGainWeights"}
    _require(required <= arrays.keys(), "header lacks pattern-gain tables")
    _require(f"inline constexpr int kFractionalBits = {FRACTIONAL_BITS};" in text,
             "header uses a different fixed-point scale")
    parameters = PatternGainParameters(
        line_knots=arrays["kLineKnots"], gain_knots=arrays["kGainKnots"],
        intercept=arrays["kIntercept"], line_weights=arrays["kLineWeights"],
        gain_weights=arrays["kGainWeights"])
    _validate_parameters(parameters)
    return parameters, strings


def net_metadata(*, name: str, teacher: str, corpus: str, corpus_digest: str,
                 feature_binary_sha256: str, created: str, training_report_sha256: str,
                 parent: str | None = None, header_sha256: str | None = None) -> dict[str, str]:
    """Return the metadata the training workflow records in every net it writes."""
    _require(re.fullmatch(r"\d{4}-\d{2}-\d{2}", created) is not None,
             f"net creation date must be YYYY-MM-DD: {created!r}")
    metadata = {
        "name": name, "teacher": teacher, "corpus": corpus, "corpus_digest": corpus_digest,
        "feature_binary_sha256": feature_binary_sha256, "created": created,
        "training_report_sha256": training_report_sha256,
    }
    if parent is not None:
        metadata["parent"] = parent
    if header_sha256 is not None:
        metadata["header_sha256"] = header_sha256
    return metadata


def net_from_header(text: str, *, name: str, teacher: str, created: str,
                    parent: str | None = None) -> bytes:
    """Convert a generated C++ model header into the net file that keeps its ID."""
    parameters, strings = parameters_from_header(text)
    return encode_net(parameters, net_metadata(
        name=name, teacher=teacher, parent=parent, created=created,
        corpus=strings["kCorpusId"], corpus_digest=strings["kCorpusDigest"],
        feature_binary_sha256=strings["kFeatureBinarySha256"],
        training_report_sha256=strings["kReportSha256"],
        header_sha256=hashlib.sha256(text.encode()).hexdigest()))
