"""Read the ``LGD1`` relative-height survey archive and dispatch make-up work.

The archive is a sequential stream of frames.  Each frame carries a CRC-32
protected payload made of coordinate/kind/ZigZag-LEB128 records.  A frame
whose length is out of range, whose CRC mismatches or whose records are not
all well formed is discarded as a whole; later complete frames still apply.

All valid observations are folded into a grid graph whose connected
partitions are solved exactly with compact integer arrays so a 512 by 512
archive stays far below the 20 MiB Python-heap budget.  :class:`LevelSurvey`
also solves the bounded station-capacity dispatch problem with a small
min-cost flow.
"""

from __future__ import annotations

import array
import re
import struct
import zlib
from collections import deque

# Let the module be loaded by file path or in an isolated interpreter where
# the containing project directory has not been added to sys.path.
import os
import sys

_PROJECT_DIRECTORY = os.path.dirname(os.path.abspath(__file__))
if _PROJECT_DIRECTORY not in sys.path:
    sys.path.insert(0, _PROJECT_DIRECTORY)

from array_view import MAX_VALUES, ArrayError  # noqa: E402

LGD_MAGIC = b"LGD1"
MAX_DIMENSION = 512
MAX_FRAMES = 8192
MAX_PAYLOAD = 8192
MAX_TARGETS = 64
MAX_STATIONS = 32
MAX_OFFERS = 256
MAX_PRICE = 1_000_000
MAX_CAPACITY = 64

INT64_MIN = -(1 << 63)
INT64_MAX = (1 << 63) - 1
UINT64_MAX = (1 << 64) - 1
RANGE_SPAN = (1 << 64) - 1

_HEADER = struct.Struct("<4sHH")
_FRAME_HEADER = struct.Struct("<HI")

KIND_RIGHT = 0
KIND_DOWN = 1
KIND_ABSOLUTE = 2

# Edge flag bits.
EDGE_PRESENT = 1
EDGE_CONFLICT = 2
# Cell flag bits.
CELL_ANCHOR = 1
CELL_ANCHOR_CONFLICT = 2
CELL_RESOLVED = 4

# Per-root partition verdicts.
COMP_UNPROCESSED = 0
COMP_ANCHORED_OK = 1
COMP_FREE_OK = 2
COMP_BAD = 3

_STATION_NAME_RE = re.compile(r"[A-Za-z0-9]{1,16}\Z")


def _read_available(stream, size):
    """Read up to ``size`` bytes with short-read tolerance.

    Returns ``b""`` only when the stream is already at EOF.  Unlike
    :func:`array_view.exact`, a short final read is reported to the caller so
    a missing tail can be voided instead of raising.
    """
    parts = []
    remaining = size
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            break
        parts.append(chunk)
        remaining -= len(chunk)
    return b"".join(parts)


def _parse_frame_records(payload, rows, columns):
    """Parse every record in one frame payload.

    Returns a list of ``(row, column, kind, value)`` or ``None`` if any
    record (or the payload framing itself) is non-compliant.  Coordinate and
    neighbour bounds are checked here too.
    """
    records = []
    append = records.append
    offset = 0
    length = len(payload)
    while offset < length:
        if length - offset < 5:
            return None
        row = payload[offset] | (payload[offset + 1] << 8)
        column = payload[offset + 2] | (payload[offset + 3] << 8)
        kind = payload[offset + 4]
        offset += 5

        # Kinds are exactly 0 (right edge), 1 (down edge), 2 (absolute).
        if kind > KIND_ABSOLUTE:
            return None
        if row >= rows or column >= columns:
            return None
        if kind == KIND_RIGHT and column + 1 >= columns:
            return None
        if kind == KIND_DOWN and row + 1 >= rows:
            return None

        # Canonical shortest unsigned LEB128 of the ZigZag int64 value,
        # bounded to ten groups (64 bits).
        unsigned = 0
        shift = 0
        group = 0
        while True:
            if offset >= length:
                return None  # truncated integer
            byte = payload[offset]
            offset += 1
            unsigned |= (byte & 0x7F) << shift
            if not (byte & 0x80):
                if group > 0 and (byte & 0x7F) == 0:
                    return None  # non-shortest encoding
                if unsigned > UINT64_MAX:
                    return None
                break
            shift += 7
            group += 1
            if group > 9:
                return None  # more than 64 bits of LEB128 groups

        value = (unsigned >> 1) ^ -(unsigned & 1)
        append((row, column, kind, value))

    return records


def _validate_coordinate(point, rows, columns, name):
    try:
        row, column = point
    except (TypeError, ValueError) as exc:
        raise ArrayError(f"{name} must be an (row, column) coordinate") from exc
    if type(row) is not int or type(column) is not int:
        raise ArrayError(f"{name} coordinates must be integers")
    if not (0 <= row < rows and 0 <= column < columns):
        raise ArrayError(f"{name} coordinate is outside the grid")
    return row, column


class LevelSurvey:
    """A fully parsed ``LGD1`` relative-height archive.

    Construction consumes the whole sequential stream; the stream may be
    closed as soon as the constructor returns.  :meth:`read` returns exact
    elevations for compatible benchmarked partitions and ``None`` for cells
    in contradictory or benchmark-less partitions.  :meth:`plan` selects the
    minimum-cost feasible set of make-up survey offers.
    """

    def __init__(self, stream):
        header = _read_available(stream, _HEADER.size)
        if len(header) != _HEADER.size:
            raise ArrayError("truncated LGD1 archive header")
        magic, rows, columns = _HEADER.unpack(header)
        if magic != LGD_MAGIC:
            raise ArrayError("expected an LGD1 survey archive")
        if not (1 <= rows <= MAX_DIMENSION
                and 1 <= columns <= MAX_DIMENSION):
            raise ArrayError("LGD1 dimensions are out of range")

        self.rows = rows
        self.columns = columns
        count = rows * columns
        horizontal_edges = rows * (columns - 1)
        vertical_edge_base = horizontal_edges
        edge_count = horizontal_edges + (rows - 1) * columns
        self._horizontal_edge_count = horizontal_edges
        self._vertical_edge_base = vertical_edge_base

        # DSU: a root stores the negative component size; other entries
        # store the parent vertex index.
        self._dsu = array.array("i", [-1]) * count
        # One signed 64-bit delta per physical neighbour edge.
        self._edge_delta = array.array("q", [0]) * edge_count
        self._edge_flags = bytearray(edge_count)
        # Absolute seed values for kind-2 records; later reused as the
        # propagation potential table for benchmarked components.
        self._elevation = array.array("q", [0]) * count
        self._cell_flags = bytearray(count)
        # Verdict per DSU root, filled by _resolve.
        self._component_status = bytearray(count)
        # Marks cells whose elevation potential has been assigned during
        # the compact anchored-component BFS.  Components are disjoint, so
        # marks from one traversal never affect another.
        self._pot_known = bytearray(count)

        frame_index = 0
        while True:
            frame_header = _read_available(stream, _FRAME_HEADER.size)
            if not frame_header:
                break
            frame_index += 1
            if frame_index > MAX_FRAMES:
                raise ArrayError("LGD1 archive contains more than 8192 frames")
            if len(frame_header) < _FRAME_HEADER.size:
                # A trailing residual frame header is voided with its tail.
                break

            payload_length, expected_crc = _FRAME_HEADER.unpack(frame_header)
            payload = _read_available(stream, payload_length)
            if len(payload) < payload_length:
                # Missing tail of the final frame: the whole frame is void and
                # no later frame can exist in a sequential byte stream.
                break

            if not (1 <= payload_length <= MAX_PAYLOAD):
                continue
            if zlib.crc32(payload) & 0xFFFFFFFF != expected_crc:
                continue

            records = _parse_frame_records(payload, rows, columns)
            if records is None:
                continue
            self._apply_records(records)

        self._resolve_components()
        # Edge constraints and BFS scratch are no longer needed by reads or
        # dispatch planning; release the largest transient tables.
        del self._edge_delta
        del self._edge_flags
        del self._pot_known

    # -- ingestion --------------------------------------------------------

    def _find(self, vertex):
        parent = self._dsu
        root = vertex
        while parent[root] >= 0:
            root = parent[root]
        while parent[vertex] >= 0:
            nxt = parent[vertex]
            parent[vertex] = root
            vertex = nxt
        return root

    def _union(self, left, right):
        parent = self._dsu
        root_left = self._find(left)
        root_right = self._find(right)
        if root_left == root_right:
            return
        size_left = parent[root_left]   # negative size
        size_right = parent[root_right]
        if size_left > size_right:    # -smaller > -larger
            root_left, root_right = root_right, root_left
        parent[root_left] = size_left + size_right
        parent[root_right] = root_left

    def _apply_records(self, records):
        columns = self.columns
        horizontal_base = 0
        vertical_base = self._vertical_edge_base
        edge_delta = self._edge_delta
        edge_flags = self._edge_flags
        elevation = self._elevation
        cell_flags = self._cell_flags

        for row, column, kind, value in records:
            vertex = row * columns + column
            if kind == KIND_ABSOLUTE:
                if cell_flags[vertex] & CELL_ANCHOR:
                    if elevation[vertex] != value:
                        cell_flags[vertex] |= CELL_ANCHOR_CONFLICT
                else:
                    cell_flags[vertex] |= CELL_ANCHOR
                    elevation[vertex] = value
                continue

            if kind == KIND_RIGHT:
                edge_id = horizontal_base + row * (columns - 1) + column
                other = vertex + 1
            else:
                edge_id = vertical_base + row * columns + column
                other = vertex + columns

            if edge_flags[edge_id] & EDGE_PRESENT:
                if edge_delta[edge_id] != value:
                    edge_flags[edge_id] |= EDGE_CONFLICT
            else:
                edge_flags[edge_id] |= EDGE_PRESENT
                edge_delta[edge_id] = value
            self._union(vertex, other)

    # -- component solving ------------------------------------------------

    def _edge_at(self, row, column, direction):
        """Return ``(edge_id, neighbour_index, u_is_record_origin)``.

        ``direction`` is one of the four grid directions examined from a
        vertex.  Returns ``None`` when the edge does not exist or has no
        valid observation.
        """
        rows = self.rows
        columns = self.columns
        flags = self._edge_flags
        if direction == 0:  # right: current is the record origin
            if column + 1 >= columns:
                return None
            edge_id = row * (columns - 1) + column
            if not flags[edge_id] & EDGE_PRESENT:
                return None
            return edge_id, row * columns + column + 1, True
        if direction == 1:  # left: current is the right endpoint
            if column == 0:
                return None
            edge_id = row * (columns - 1) + (column - 1)
            if not flags[edge_id] & EDGE_PRESENT:
                return None
            return edge_id, row * columns + column - 1, False
        if direction == 2:  # down: current is the record origin
            if row + 1 >= rows:
                return None
            edge_id = self._vertical_edge_base + row * columns + column
            if not flags[edge_id] & EDGE_PRESENT:
                return None
            return edge_id, (row + 1) * columns + column, True
        # up: current is the lower endpoint
        if row == 0:
            return None
        edge_id = self._vertical_edge_base + (row - 1) * columns + column
        if not flags[edge_id] & EDGE_PRESENT:
            return None
        return edge_id, (row - 1) * columns + column, False

    def _resolve_components(self):
        status = self._component_status
        cell_flags = self._cell_flags

        # Benchmarked components first: propagate absolute elevations.
        for vertex in range(self.rows * self.columns):
            if not (cell_flags[vertex] & CELL_ANCHOR):
                continue
            root = self._find(vertex)
            if status[root] == COMP_UNPROCESSED:
                self._resolve_anchored(root, vertex)

        # Every remaining root is a partition without any absolute stake.
        for vertex in range(self.rows * self.columns):
            if self._dsu[vertex] >= 0:
                continue  # not a DSU root
            root = vertex
            if status[root] == COMP_UNPROCESSED:
                self._resolve_free(root)

    def _resolve_anchored(self, root, seed):
        """Propagate from one anchor; classify the root component."""
        status = self._component_status
        cell_flags = self._cell_flags
        edge_flags = self._edge_flags
        edge_delta = self._edge_delta
        elevation = self._elevation
        known = self._pot_known
        columns = self.columns

        if cell_flags[seed] & CELL_ANCHOR_CONFLICT:
            status[root] = COMP_BAD
            return

        queue = array.array("i", [seed])
        head = 0
        known[seed] = 1
        while head < len(queue):
            vertex = queue[head]
            head += 1
            current = elevation[vertex]
            row, column = divmod(vertex, columns)

            for direction in range(4):
                edge = self._edge_at(row, column, direction)
                if edge is None:
                    continue
                edge_id, neighbour, origin_is_current = edge
                if edge_flags[edge_id] & EDGE_CONFLICT:
                    status[root] = COMP_BAD
                    return
                delta = edge_delta[edge_id]
                # Record equation: h[origin] + delta == h[other endpoint].
                if origin_is_current:
                    candidate = current + delta
                else:
                    candidate = current - delta

                if candidate < INT64_MIN or candidate > INT64_MAX:
                    status[root] = COMP_BAD
                    return

                if known[neighbour]:
                    if elevation[neighbour] != candidate:
                        status[root] = COMP_BAD
                        return
                    continue

                if cell_flags[neighbour] & CELL_ANCHOR:
                    # The anchor's own measured value is already stored.
                    if elevation[neighbour] != candidate:
                        status[root] = COMP_BAD
                        return
                else:
                    elevation[neighbour] = candidate
                known[neighbour] = 1
                queue.append(neighbour)

        for vertex in queue:
            cell_flags[vertex] |= CELL_RESOLVED
        status[root] = COMP_ANCHORED_OK

    def _resolve_free(self, root):
        """Check cycle consistency and int64 translation feasibility.

        No absolute elevation exists, so only relative potentials matter.
        A translation placing every elevation in signed 64-bit range exists
        exactly when the relative-potential spread is at most 2**64 - 1.
        """
        status = self._component_status
        edge_flags = self._edge_flags
        edge_delta = self._edge_delta
        columns = self.columns

        potentials = {root: 0}
        queue = deque([root])
        min_relative = 0
        max_relative = 0

        while queue:
            vertex = queue.popleft()
            current = potentials[vertex]
            row, column = divmod(vertex, columns)

            for direction in range(4):
                edge = self._edge_at(row, column, direction)
                if edge is None:
                    continue
                edge_id, neighbour, origin_is_current = edge
                if edge_flags[edge_id] & EDGE_CONFLICT:
                    status[root] = COMP_BAD
                    return
                delta = edge_delta[edge_id]
                if origin_is_current:
                    candidate = current + delta
                else:
                    candidate = current - delta

                existing = potentials.get(neighbour)
                if existing is not None:
                    if existing != candidate:
                        status[root] = COMP_BAD
                        return
                    continue

                potentials[neighbour] = candidate
                if candidate < min_relative:
                    min_relative = candidate
                elif candidate > max_relative:
                    max_relative = candidate
                queue.append(neighbour)

        if max_relative - min_relative > RANGE_SPAN:
            status[root] = COMP_BAD
            return
        status[root] = COMP_FREE_OK

    # -- window reads -----------------------------------------------------

    def read(self, top, left, height, width):
        """Return an Array-style row-major window of exact elevations.

        Cells in compatible benchmarked partitions are Python ints; every
        other cell (contradictory or without an absolute stake) is ``None``.
        """
        if (
            any(type(value) is not int or value < 0
                for value in (top, left, height, width))
            or top + height > self.rows
            or left + width > self.columns
            or height > MAX_VALUES
            or width > MAX_VALUES
            or height * width > MAX_VALUES
        ):
            raise ArrayError("window out of bounds or exceeds value limit")
        if not width or not height:
            return tuple(() for _ in range(height))

        elevation = self._elevation
        cell_flags = self._cell_flags
        columns = self.columns
        result = []
        for row in range(top, top + height):
            base = row * columns + left
            line = []
            append = line.append
            for offset in range(width):
                vertex = base + offset
                if cell_flags[vertex] & CELL_RESOLVED:
                    append(elevation[vertex])
                else:
                    append(None)
            result.append(tuple(line))
        return tuple(result)

    # -- dispatch planning ------------------------------------------------

    def plan(self, targets, limits, offers):
        """Return ``('ready', keys)``, ``('unassigned', ())`` or
        ``('inconsistent', ())`` for the make-up survey dispatch."""
        target_coordinates = self._normalise_targets(targets)
        capacities = self._validate_limits(limits)
        offer_items = self._validate_offers(offers, capacities)

        required_roots = []
        seen_roots = set()
        inconsistent = False
        for row, column in target_coordinates:
            root = self._find(row * self.columns + column)
            verdict = self._component_status[root]
            if verdict == COMP_BAD:
                inconsistent = True
                break
            if verdict == COMP_FREE_OK and root not in seen_roots:
                seen_roots.add(root)
                required_roots.append(root)

        if inconsistent:
            return ("inconsistent", ())
        if not required_roots:
            return ("ready", ())

        required_roots.sort()
        root_index = {root: index for index, root in enumerate(required_roots)}
        candidates = [[] for _ in required_roots]
        for key, price in offer_items:
            station, row, column = key
            root = self._find(row * self.columns + column)
            index = root_index.get(root)
            if index is None:
                continue
            candidates[index].append((key, station, price))

        selected = self._minimum_cost_selection(
            required_roots, candidates, capacities
        )
        if selected is None:
            return ("unassigned", ())
        return ("ready", tuple(selected))

    @staticmethod
    def _validate_targets(targets):
        try:
            iterator = iter(targets)
        except TypeError as exc:
            raise ArrayError("targets must be a sequence of coordinates") from exc
        coordinates = list(iterator)
        if len(coordinates) > MAX_TARGETS:
            raise ArrayError("at most 64 targets are allowed")
        return coordinates

    def _normalise_targets(self, targets):
        raw = self._validate_targets(targets)
        return [
            _validate_coordinate(point, self.rows, self.columns, "target")
            for point in raw
        ]

    @staticmethod
    def _validate_limits(limits):
        if not isinstance(limits, dict):
            raise ArrayError("limits must be a station capacity dictionary")
        if len(limits) > MAX_STATIONS:
            raise ArrayError("at most 32 stations are allowed")
        capacities = {}
        for station, capacity in limits.items():
            if type(station) is not str or not _STATION_NAME_RE.fullmatch(station):
                raise ArrayError(
                    "station names must be 1-16 ASCII letters or digits"
                )
            if type(capacity) is not int or not 0 <= capacity <= MAX_CAPACITY:
                raise ArrayError("station capacity must be an integer in 0..64")
            capacities[station] = capacity
        return capacities

    def _validate_offers(self, offers, capacities):
        if not isinstance(offers, dict):
            raise ArrayError("offers must be a quotation dictionary")
        if len(offers) > MAX_OFFERS:
            raise ArrayError("at most 256 offers are allowed")
        items = []
        for key, price in offers.items():
            if not isinstance(key, tuple) or len(key) != 3:
                raise ArrayError(
                    "offer key must be a (station, row, column) tuple"
                )
            station, row, column = key
            if type(station) is not str or not _STATION_NAME_RE.fullmatch(station):
                raise ArrayError(
                    "offer station name must be 1-16 ASCII letters or digits"
                )
            if station not in capacities:
                raise ArrayError("offer station is not present in limits")
            if type(row) is not int or type(column) is not int:
                raise ArrayError("offer coordinates must be integers")
            if not (0 <= row < self.rows and 0 <= column < self.columns):
                raise ArrayError("offer coordinate is outside the grid")
            if type(price) is not int or not 0 <= price <= MAX_PRICE:
                raise ArrayError("offer price must be an integer in 0..1000000")
            items.append((key, price))
        return items

    def _minimum_cost_selection(self, required_roots, candidates, capacities):
        """Exact min-cost flow: one unit per required component.

        Network::

            source -> component (cap 1) -> offer (cap 1, cost price)
                   -> station (cap 1) -> sink (cap capacity)

        Returns the selected offer keys in component order, or ``None`` when
        the capacity constraints cannot cover every component.
        """
        component_count = len(required_roots)
        offer_records = []
        for component_index, component_candidates in enumerate(candidates):
            for key, station, price in component_candidates:
                offer_records.append(
                    (component_index, key, station, price)
                )

        stations = sorted({record[2] for record in offer_records})
        station_node = {
            station: 1 + component_count + len(offer_records) + index
            for index, station in enumerate(stations)
        }
        source = 0
        component_start = 1
        offer_start = 1 + component_count
        sink = offer_start + len(offer_records) + len(stations)
        node_count = sink + 1
        graph = [[] for _ in range(node_count)]

        def add_edge(u, v, capacity, cost, reference=None):
            graph[u].append(
                [v, len(graph[v]), capacity, cost, reference]
            )
            graph[v].append(
                [u, len(graph[u]) - 1, 0, -cost, None]
            )

        for index in range(component_count):
            add_edge(source, component_start + index, 1, 0)

        for offer_index, (component_index, key, station, price) in enumerate(
            offer_records
        ):
            offer_node = offer_start + offer_index
            add_edge(
                component_start + component_index,
                offer_node,
                1,
                price,
                key,
            )
            add_edge(offer_node, station_node[station], 1, 0)

        for station in stations:
            add_edge(
                station_node[station], sink, capacities[station], 0
            )

        inf = 10**30
        flow = 0
        while flow < component_count:
            distance = [inf] * node_count
            previous_node = [-1] * node_count
            previous_edge = [-1] * node_count
            queued = bytearray(node_count)
            distance[source] = 0
            queue = deque([source])
            queued[source] = 1

            while queue:
                u = queue.popleft()
                queued[u] = 0
                for edge_index, edge in enumerate(graph[u]):
                    v, _reverse, capacity, cost, _reference = edge
                    if capacity <= 0:
                        continue
                    new_distance = distance[u] + cost
                    if new_distance < distance[v]:
                        distance[v] = new_distance
                        previous_node[v] = u
                        previous_edge[v] = edge_index
                        if not queued[v]:
                            queued[v] = 1
                            queue.append(v)

            if distance[sink] == inf:
                return None

            augment = component_count - flow
            node = sink
            while node != source:
                u = previous_node[node]
                edge = graph[u][previous_edge[node]]
                if edge[2] < augment:
                    augment = edge[2]
                node = u

            node = sink
            while node != source:
                u = previous_node[node]
                edge_index = previous_edge[node]
                edge = graph[u][edge_index]
                edge[2] -= augment
                reverse_index = edge[1]
                graph[node][reverse_index][2] += augment
                node = u
            flow += augment

        selected = []
        for edges in graph:
            for edge in edges:
                reference = edge[4]
                if reference is not None and edge[2] == 0:
                    selected.append(reference)
        return selected
