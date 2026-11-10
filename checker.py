"""
This ``Python`` module checks whether a near-regular tournament is universally decomposable in the
context of arc decompositions into trails. It reads the tournaments in the default output format of
the ``gentourng`` program from ``nauty``, one tournament per line, either from the files given as
command-line arguments or from the standard input, and it prints each tournament that is not
universally decomposable.
"""

import fileinput
from collections.abc import Iterator
from itertools import combinations
from math import isqrt


def parse_tournament(binary_code: str) -> dict[int, list[int]]:
    """
    This function converts a tournament given in the default output format of ``gentourng`` into an
    adjacency dictionary.

    :param binary_code: This string contains one character for each pair of vertices *i* < *j*,
        with the pairs listed in the lexicographic order. The character ``1`` denotes the arc from
        *i* to *j*, while the character ``0`` denotes the arc from *j* to *i*.

    :return: The function returns a dictionary that maps each vertex to the list of its
        out-neighbors.
    """

    # The order n is the positive solution of n(n - 1) = 2L, where L is the length of the binary
    # code.
    order = (1 + isqrt(1 + 8 * len(binary_code))) // 2
    adj = {v: [] for v in range(order)}

    for (i, j), bit in zip(combinations(range(order), 2), binary_code):
        if bit == "1":
            adj[i].append(j)
        else:
            adj[j].append(i)

    return adj


def find_all_sequences(total: int, parts: int, low: int = 1) -> Iterator[tuple[int, ...]]:
    """
    This function generates all the nondecreasing sequences of positive integers with a given sum
    and a given number of terms, whose terms are all bounded from below by a given positive
    integer. The sequences are generated in the lexicographic order.

    :param total: This integer is the sum of the terms of each sequence.
    :param parts: This positive integer is the number of terms of each sequence.
    :param low: This positive integer is the lower bound on all the terms. Its default value is 1,
        in which case all the sequences of positive integers are generated.

    :return: The function returns a generator that yields the sequences as tuples.
    """

    if parts == 1:
        if total >= low:
            yield (total,)
        return

    for first in range(low, total - parts + 2):
        # Since the sequence is nondecreasing, its first term cannot exceed the average of its
        # terms.
        if first * parts > total:
            break
        for rest in find_all_sequences(total - first, parts - 1, first):
            yield (first,) + rest


def plus_minus_vertices(adj: dict[int, list[int]]) -> tuple[list[int], set[int]]:
    """
    This function splits the vertices of a near-regular tournament into the plus vertices (those
    with degree difference 1) and the minus vertices (those with degree difference -1).

    :param adj: This dictionary maps each vertex of the near-regular tournament to the list of its
        out-neighbors.

    :return: The function returns the list of plus vertices, in the order in which they appear in
        ``adj``, together with the set of minus vertices.
    """

    plus_vertices = []
    minus_vertices = set()
    half = len(adj) // 2

    # The plus vertices are precisely the vertices of out-degree n/2, where n is the tournament
    # order.
    for v in adj:
        if len(adj[v]) == half:
            plus_vertices.append(v)
        else:
            minus_vertices.add(v)

    return plus_vertices, minus_vertices


def decomposition_exists(
    adj: dict[int, list[int]],
    plus_vertices: list[int],
    minus_vertices: set[int],
    lengths: tuple[int, ...],
) -> bool:
    """
    This function decides whether the arc set of a near-regular tournament can be decomposed into
    trails with given lengths. It places the trails one by one through a backtracking search.

    :param adj: This dictionary maps each vertex of the near-regular tournament to the list of its
        out-neighbors.
    :param plus_vertices: This list contains the plus vertices of the tournament.
    :param minus_vertices: This set contains the minus vertices of the tournament.
    :param lengths: This nondecreasing tuple contains the lengths of the trails.

    :return: The function returns ``True`` if the decomposition exists, and ``False`` otherwise.
    """

    # These sets contain the used arcs, the plus vertices at which a trail has been started, the
    # minus vertices at which a placed trail has ended, and the states that are known to lead to no
    # decomposition.
    used_arcs = set()
    used_starts = set()
    used_ends = set()
    failed_states = set()

    def remaining_arcs_connected(last_start: int) -> bool:
        """
        This function checks whether all the unused arcs lie in the weakly connected component of a
        given vertex. It is called once all the trails but the last one have been placed, and the
        last trail exists if and only if this check succeeds.

        :param last_start: This integer is the last unused plus vertex, at which the last trail
            must start.

        :return: The function returns ``True`` if all the unused arcs lie in the weakly connected
            component of ``last_start``, and ``False`` otherwise.
        """

        # The neighbors are taken in the underlying graph of the unused arcs, which ignores the
        # orientation of the arcs.
        neighbors = {v: [] for v in adj}
        for u in adj:
            for v in adj[u]:
                if (u, v) not in used_arcs:
                    neighbors[u].append(v)
                    neighbors[v].append(u)

        # The depth-first search starts at the last unused plus vertex.
        seen, stack = {last_start}, [last_start]
        while stack:
            new_vertex = stack.pop()
            for neighbor in neighbors[new_vertex]:
                if neighbor not in seen:
                    seen.add(neighbor)
                    stack.append(neighbor)

        # Every vertex incident to an unused arc must have been reached.
        return all(v in seen for v in adj if neighbors[v])

    def extend_trail(current_vertex: int, steps: int, k: int) -> bool:
        """
        This function extends the current trail by a given number of arcs, and then it places all
        the trails after it.

        :param current_vertex: This integer is the vertex at which the current trail currently
            ends.
        :param steps: This integer is the number of arcs that still need to be added to the current
            trail.
        :param k: This integer is the index of the current trail.

        :return: The function returns ``True`` if the current trail and all the trails after it can
            be completed, and ``False`` otherwise.
        """

        if steps == 0:
            # The trail has the required length, so it must end at a minus vertex at which no other
            # trail has ended.
            if current_vertex not in minus_vertices or current_vertex in used_ends:
                return False

            used_ends.add(current_vertex)
            if place_trail(k + 1):
                return True
            used_ends.remove(current_vertex)

            return False

        # Each unused arc leaving the current vertex is tried in turn, and the choice is undone if
        # the search fails.
        for neighbor in adj[current_vertex]:
            if (current_vertex, neighbor) not in used_arcs:
                used_arcs.add((current_vertex, neighbor))
                if extend_trail(neighbor, steps - 1, k):
                    return True
                used_arcs.remove((current_vertex, neighbor))

        return False

    def place_trail(k: int) -> bool:
        """
        This function places a given trail and all the trails after it.

        :param k: This integer is the index of the trail to be placed, which equals the number of
            trails that have already been placed.

        :return: The function returns ``True`` if all the remaining trails can be placed, and
            ``False`` otherwise.
        """

        remaining_starts = [v for v in plus_vertices if v not in used_starts]

        # The last trail starts at the only unused plus vertex and uses all the remaining arcs, so
        # it suffices to check that it exists.
        if k == len(lengths) - 1:
            return remaining_arcs_connected(remaining_starts[0])

        # The set of used arcs determines the whole state of the search, since it determines both
        # the number of placed trails and the used starting and ending vertices.
        current_state = frozenset(used_arcs)
        if current_state in failed_states:
            return False

        # Each unused plus vertex is tried as the starting vertex of the trail, and the choice is
        # undone if the search fails.
        for start_candidate in remaining_starts:
            used_starts.add(start_candidate)
            if extend_trail(start_candidate, lengths[k], k):
                return True
            used_starts.remove(start_candidate)

        failed_states.add(current_state)
        return False

    return place_trail(0)


if __name__ == "__main__":
    # The length sequences depend only on the order of the tournament, so they are generated once
    # for each order and then reused.
    all_sequences_by_order = {}

    for line in fileinput.input():
        binary_code = line.strip()
        if binary_code == "":
            continue

        adj = parse_tournament(binary_code)
        order = len(adj)
        plus_vertices, minus_vertices = plus_minus_vertices(adj)

        if order not in all_sequences_by_order:
            all_sequences_by_order[order] = list(
                find_all_sequences(order * (order - 1) // 2, order // 2)
            )

        # The remaining sequences are skipped as soon as a single sequence cannot be realized.
        for trail_lengths in all_sequences_by_order[order]:
            if not decomposition_exists(adj, plus_vertices, minus_vertices, trail_lengths):
                print(f"{binary_code} is not UD!")
                break

    print("Done!")
