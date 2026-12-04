"""Column names for covert sum rate and its accumulation over slots."""


def covert_rate_columns(sum_rate_per_slot: float, n_slots: int) -> dict:
    return {
        "covert_sum_rate": sum_rate_per_slot,
        "covert_sum_over_slots": sum_rate_per_slot * n_slots,
        "n_rate_slots": n_slots,
    }
