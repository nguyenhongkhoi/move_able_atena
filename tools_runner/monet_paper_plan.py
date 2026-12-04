"""Shared grid and machine assignment for the MONET manuscript tables."""

from collections import defaultdict


METHODS = ("physics", "mlp_physics", "pga_wmmse", "fpa_wmmse", "mao_ma_pda", "hung_ppo", "hung_td3")
LEARNED = ("physics", "mlp_physics")
HUNG = ("hung_ppo", "hung_td3")
ARRAYS = (3, 4, 5, 7, 8)
POWERS = (-5, 0, 5, 10, 15, 20, 25, 30)
JAMS = (-10, 0, 10, 20, 30)
HOSTS = ("busan", "s3060", "s4060", "s5060")
ARRAY_OWNER = {3: "s5060", 4: "s5060", 5: "s5060", 7: "busan", 8: "busan"}
HUNG_ANCHOR_OWNER = {
    "hung_ppo": ("s5060", "s3060", "s3060", "s4060", "s5060"),
    "hung_td3": ("s5060", "s4060", "s5060", "s5060", "busan"),
}
MAO_HOSTS = ("s4060", "s3060", "s4060", "s5060", "s3060", "busan")


def requested_points():
    points = [(n, 30, 20) for n in ARRAYS]
    points.extend((6, p, 20) for p in POWERS if p != 30)
    points.extend((6, 30, jam) for jam in JAMS if jam != 20)
    return [(n, power, jam, method, seed) for n, power, jam in points
            for method in METHODS for seed in range(5)]


def allocation():
    jobs = {host: defaultdict(list) for host in HOSTS}
    mao_index = 0
    for n, power, jam, method, seed in requested_points():
        if method == "mao_ma_pda":
            host = MAO_HOSTS[mao_index % len(MAO_HOSTS)]
            mao_index += 1
            group = (n, method, seed, power, jam)
        elif n != 6:
            host, group = ARRAY_OWNER[n], (n, method, seed)
        elif method in LEARNED:
            host, group = "busan", (n, method, seed)
        elif method in HUNG:
            host, group = HUNG_ANCHOR_OWNER[method][seed], (n, method, seed)
        else:
            host, group = ("busan" if seed % 2 == 0 else "s5060"), (n, method, seed)
        jobs[host][group].append((n, power, jam, method, seed))
    return jobs
