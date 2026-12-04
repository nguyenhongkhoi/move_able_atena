"""Covert sum rate at each data slot, averaged across episodes."""

import torch

from common.logger import write_csv


SLOT_RATE_COLUMNS = ("sum_rate", "viol_rate", "unadjusted_sum_rate")


def sum_rates_across_episodes(info, episodes=slice(None)):
    return torch.stack((
        info["R_sum_covert"][episodes].sum(),
        info["viol"][episodes].double().sum(),
        info["sum_rate"][episodes].sum(),
    ))


def slot_rate_rows(totals, episodes, **labels):
    return [
        {**labels, "slot": slot, "episodes": episodes, **dict(zip(SLOT_RATE_COLUMNS, values))}
        for slot, values in enumerate((totals / episodes).tolist(), start=1)
    ]


def write_slot_rate_report(out, rows, legacy_labels=()):
    write_csv(out / "sum_rate_by_slot.csv", rows)
    if legacy_labels:
        legacy_rows = [{**row, "covert_sum_rate": row["sum_rate"]} for row in rows]
        write_csv(out / "covert_sum_rate_by_slot.csv", legacy_rows,
                  fieldnames=(*legacy_labels, "slot", "episodes", "covert_sum_rate"))
