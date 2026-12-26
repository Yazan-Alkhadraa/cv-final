"""B2: Free-path word search using Trie and backtracking."""

from collections import Counter
from ..contracts import DIRECTIONS, MatchStatus, WordMatch


class FreePathSearcher:

    def search(self, matrix, words):

        words = list(dict.fromkeys(
            word.strip().upper() for word in words
        ))

        results = {word: [] for word in words}

        if not matrix or not matrix[0]:
            return [
                WordMatch(word, MatchStatus.NOT_FOUND)
                for word in words
            ]

        rows = len(matrix)
        cols = len(matrix[0])

        if any(len(row) != cols for row in matrix):
            raise ValueError("Invalid grid dimensions")

        size = rows * cols

        letters = [
            cell.letter.strip().upper()
            for row in matrix
            for cell in row
        ]

        available = Counter(letters)
        trie = {}

        for word in words:

            if not word or len(word) > size:
                continue

            required = Counter(word)

            if any(
                required[ch] > available[ch]
                for ch in required
            ):
                continue

            node = trie

            for letter in word:
                node = node.setdefault(letter, {})

            node[None] = word

        neighbours = [[] for _ in range(size)]

        for row in range(rows):
            for col in range(cols):

                index = row * cols + col

                for dr, dc in DIRECTIONS:

                    nr = row + dr
                    nc = col + dc

                    if 0 <= nr < rows and 0 <= nc < cols:

                        neighbours[index].append(
                            nr * cols + nc
                        )

        path = []

        def backtrack(index, node, visited):

            child = node.get(letters[index])

            if child is None:
                return

            visited |= 1 << index
            path.append(index)

            word = child.get(None)

            if word is not None:

                cells = tuple(
                    divmod(position, cols)
                    for position in path
                )

                results[word].append(
                    WordMatch(
                        word,
                        MatchStatus.FOUND,
                        cells
                    )
                )

            if len(child) > int(None in child):

                for next_index in neighbours[index]:

                    if visited & (1 << next_index):
                        continue

                    if letters[next_index] in child:

                        backtrack(
                            next_index,
                            child,
                            visited
                        )

            path.pop()

        for index, letter in enumerate(letters):

            if letter in trie:
                backtrack(index, trie, 0)

        output = []

        for word in words:

            if results[word]:
                output.extend(results[word])

            else:
                output.append(
                    WordMatch(word, MatchStatus.NOT_FOUND)
                )

        return output
