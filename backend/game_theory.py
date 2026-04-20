from __future__ import annotations

import numpy as np
import nashpy as nash


def prisoners_dilemma_equilibrium():
    a = np.array([[-3, 0], [-4, -1]])
    b = np.array([[-3, -4], [0, -1]])
    game = nash.Game(a, b)
    equilibria = list(game.support_enumeration())

    formatted = []
    for row_strategy, col_strategy in equilibria:
        formatted.append(
            {
                "player_1": [float(x) for x in row_strategy],
                "player_2": [float(x) for x in col_strategy],
            }
        )

    return {
        "game": "Prisoner's Dilemma",
        "row_player": "Customer/Player 1",
        "column_player": "Platform/Player 2",
        "equilibria": formatted,
        "interpretation": "Both players choose the dominant first strategy in this example.",
        "row_payoffs": a.tolist(),
        "column_payoffs": b.tolist(),
    }
