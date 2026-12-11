def priority(current_idx, customer_idx, coords, demands, remaining_capacity, visited_mask):
    import numpy as np
    dx = coords[customer_idx, 0] - coords[current_idx, 0]
    dy = coords[customer_idx, 1] - coords[current_idx, 1]
    dist = float(np.sqrt(dx * dx + dy * dy))
    ddx = coords[customer_idx, 0] - coords[0, 0]
    ddy = coords[customer_idx, 1] - coords[0, 1]
    depot_dist = float(np.sqrt(ddx * ddx + ddy * ddy))
    dem = float(demands[customer_idx])
    fill = dem / remaining_capacity if remaining_capacity > 0 else 0.0
    # Prefer close customers, slightly favor far-from-depot (savings),
    # and prefer customers that nearly fill remaining capacity.
    score = -dist + 0.20 * depot_dist + 1.0 * fill
    return float(score)