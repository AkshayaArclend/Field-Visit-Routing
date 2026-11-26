# -*- coding: utf-8 -*-
"""v2 road-level route optimisation (Model 4, F19) - unlocked by rooftop coordinates.

v1 clustered by locality because coordinates were pincode centroids. Now that the flywheel (real,
or the synthetic stand-in) gives a unique rooftop point per borrower, we can actually sequence a
collector's day to minimise travel while maximising recovered value.

Two pieces:
  travel_time_matrix : two-wheeler minutes between stops. Haversine x speed by default (a
                       transparent stand-in for Valhalla); if MODEL4_VALHALLA_URL is set it calls
                       Valhalla's /sources_to_targets instead - same interface, real road times.
  optimise_route     : OR-Tools Prize-Collecting TSP - pick the subset of stops that fits the
                       working-time budget and maximises ECV, sequenced to minimise travel. Falls
                       back to nearest-neighbour + 2-opt if OR-Tools has no solution in time.
"""
from __future__ import annotations

import math
import os

import numpy as np

TWO_WHEELER_KMPH = float(os.environ.get("MODEL4_TWO_WHEELER_KMPH", "22"))   # effective city/rural
SERVICE_MIN = float(os.environ.get("MODEL4_SERVICE_MIN", "15"))             # minutes per doorstep
TIME_BUDGET_MIN = float(os.environ.get("MODEL4_TIME_BUDGET_MIN", "360"))    # 6h field day
SOLVER_SECONDS = int(os.environ.get("MODEL4_SOLVER_SECONDS", "1"))


def _haversine_km(a_lat, a_lon, b_lat, b_lon):
    R = 6371.0088
    p1, p2 = math.radians(a_lat), math.radians(b_lat)
    dphi = math.radians(b_lat - a_lat)
    dl = math.radians(b_lon - a_lon)
    h = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * R * math.asin(math.sqrt(h))


def travel_time_matrix(coords):
    """coords: list of (lat, lon). Returns an NxN matrix of travel MINUTES (ints)."""
    url = os.environ.get("MODEL4_VALHALLA_URL")
    if url:
        try:
            return _valhalla_matrix(coords, url)
        except Exception:
            pass   # fall through to haversine on any Valhalla failure
    n = len(coords)
    M = np.zeros((n, n), dtype=int)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            km = _haversine_km(coords[i][0], coords[i][1], coords[j][0], coords[j][1])
            M[i, j] = max(1, int(round(km / TWO_WHEELER_KMPH * 60.0)))
    return M


def _valhalla_matrix(coords, url):
    import requests
    locs = [{"lat": float(la), "lon": float(lo)} for la, lo in coords]
    r = requests.post(url.rstrip("/") + "/sources_to_targets",
                      json={"sources": locs, "targets": locs, "costing": "motor_scooter"}, timeout=20)
    data = r.json()["sources_to_targets"]
    n = len(coords)
    M = np.zeros((n, n), dtype=int)
    for i, row in enumerate(data):
        for cell in row:
            j = cell["to_index"]
            M[i, j] = int(round((cell.get("time") or 0) / 60.0))
    return M


def _nn_2opt(M, prize, budget, service):
    """Greedy nearest-neighbour from node 0 (depot) within the time budget, then 2-opt."""
    n = len(M)
    unvisited = set(range(1, n))
    route = [0]; t = 0.0
    cur = 0
    while unvisited:
        nxt = min(unvisited, key=lambda j: M[cur, j])
        add = M[cur, nxt] + service + M[nxt, 0]       # include return
        if t + M[cur, nxt] + service + M[nxt, 0] > budget:
            break
        t += M[cur, nxt] + service
        route.append(nxt); unvisited.discard(nxt); cur = nxt
    route.append(0)
    # 2-opt on the interior
    improved = True
    while improved:
        improved = False
        for i in range(1, len(route) - 2):
            for k in range(i + 1, len(route) - 1):
                a, b, c, d = route[i - 1], route[i], route[k], route[k + 1]
                if M[a, b] + M[c, d] > M[a, c] + M[b, d]:
                    route[i:k + 1] = route[i:k + 1][::-1]; improved = True
    travel = sum(M[route[i], route[i + 1]] for i in range(len(route) - 1))
    return route[1:-1], travel


def optimise_route(coords, prize, depot=None, service_min=SERVICE_MIN,
                   budget_min=TIME_BUDGET_MIN, max_stops=14):
    """coords: list of (lat,lon) for candidate stops. prize: ECV per stop (same order).
    depot: (lat,lon) start/end; defaults to the centroid of the stops.
    Returns dict: order (indices into coords, visited sequence), travel_min, stops, dropped."""
    n = len(coords)
    if n == 0:
        return {"order": [], "travel_min": 0, "stops": 0, "dropped": 0}
    if depot is None:
        depot = (float(np.mean([c[0] for c in coords])), float(np.mean([c[1] for c in coords])))
    pts = [depot] + list(coords)                      # node 0 = depot
    prizes = [0] + [max(0.0, float(p)) for p in prize]
    M = travel_time_matrix(pts)

    # small problems (the vast majority of territories): nearest-neighbour + 2-opt is instant and
    # effectively optimal. Only call the OR-Tools metaheuristic when the instance is big enough to
    # need it - otherwise GLS would burn its whole time budget on a 3-stop route.
    if n <= 20:
        order, travel = _nn_2opt(M, prizes, budget_min, service_min)
        order = order[:max_stops]
    else:
        try:
            order, travel = _ortools_pctsp(M, prizes, int(service_min), int(budget_min), max_stops)
        except Exception:
            order, travel = None, None
        if order is None:
            order, travel = _nn_2opt(M, prizes, budget_min, service_min)
            order = order[:max_stops]

    return {"order": [i - 1 for i in order],        # back to coords indices
            "travel_min": int(travel), "stops": len(order), "dropped": n - len(order),
            "depot": depot}


def _ortools_pctsp(M, prizes, service, budget, max_stops):
    from ortools.constraint_solver import pywrapcp, routing_enums_pb2
    n = len(M)
    mgr = pywrapcp.RoutingIndexManager(n, 1, 0)     # n nodes, 1 vehicle, depot=0
    routing = pywrapcp.RoutingModel(mgr)

    def arc(i, j):
        a, b = mgr.IndexToNode(i), mgr.IndexToNode(j)
        return int(M[a, b] + (service if b != 0 else 0))     # add service on arrival
    cb = routing.RegisterTransitCallback(arc)
    routing.SetArcCostEvaluatorOfAllVehicles(cb)
    routing.AddDimension(cb, 0, int(budget), True, "Time")

    # prize-collecting: each non-depot node may be dropped for a penalty = its ECV (scaled)
    scale = 1.0
    maxp = max(prizes) or 1.0
    scale = 1000.0 / maxp            # keep penalties in a sane integer range vs minutes
    for node in range(1, n):
        routing.AddDisjunction([mgr.NodeToIndex(node)], int(prizes[node] * scale))

    params = pywrapcp.DefaultRoutingSearchParameters()
    params.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    params.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    params.time_limit.FromSeconds(SOLVER_SECONDS)
    sol = routing.SolveWithParameters(params)
    if sol is None:
        return None, None

    order = []; travel = 0
    idx = routing.Start(0); prev = idx
    while not routing.IsEnd(idx):
        nxt = sol.Value(routing.NextVar(idx))
        node = mgr.IndexToNode(idx)
        if node != 0:
            order.append(node)
        if not routing.IsEnd(nxt):
            travel += int(M[mgr.IndexToNode(idx), mgr.IndexToNode(nxt)])
        idx = nxt
    # count only the pure travel (sum of M along the path, excl. service)
    path = [0] + order + [0]
    travel = sum(int(M[path[i], path[i + 1]]) for i in range(len(path) - 1))
    if len(order) > max_stops:
        order = order[:max_stops]
    return order, travel
