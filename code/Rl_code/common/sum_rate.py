"""Sum rate across users at each data slot, averaged across episodes."""

import torch


SLOT_RATE_COLUMNS = ("sum_rate", "covert_sum_rate", "viol_rate")


def sum_rates_across_episodes(info, episodes=slice(None)):
    return torch.stack((
        info["sum_rate"][episodes].sum(),
        info["R_sum_covert"][episodes].sum(),
        info["viol"][episodes].double().sum(),
    ))


def slot_rate_rows(totals, episodes, **labels):
    return [
        {**labels, "slot": slot, "episodes": episodes, **dict(zip(SLOT_RATE_COLUMNS, values))}
        for slot, values in enumerate((totals / episodes).tolist(), start=1)
    ]
