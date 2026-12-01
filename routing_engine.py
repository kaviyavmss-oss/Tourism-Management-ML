
import numpy as np
import pandas as pd

from pathlib import Path
from functools import lru_cache

from scipy.sparse import load_npz
from scipy.sparse.csgraph import dijkstra
from sklearn.neighbors import BallTree


# =========================================================
# 1. PATH CONFIGURATION
# =========================================================

BASE_DIR = Path(__file__).resolve().parent

GRAPH_PATH = (
    BASE_DIR
    / "models"
    / "routing"
    / "Chennai_Directed_Routing_Graph.npz"
)

NODE_INDEX_PATH = (
    BASE_DIR
    / "datasets"
    / "routing"
    / "Chennai_Routing_Node_Index.csv"
)


# =========================================================
# 2. LOAD ROUTING DATA
# =========================================================

@lru_cache(maxsize=1)
def load_routing_data():

    if not GRAPH_PATH.exists():
        raise FileNotFoundError(
            f"Routing graph not found: {GRAPH_PATH}"
        )

    if not NODE_INDEX_PATH.exists():
        raise FileNotFoundError(
            f"Node index file not found: {NODE_INDEX_PATH}"
        )

    print("Loading Chennai routing graph...")

    graph = load_npz(GRAPH_PATH).tocsr()

    print("Loading node coordinates...")

    nodes = pd.read_csv(NODE_INDEX_PATH)

    required_columns = [
        "node_index",
        "node_id",
        "longitude",
        "latitude"
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in nodes.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing node columns: {missing_columns}"
        )

    nodes = nodes.sort_values(
        "node_index"
    ).reset_index(drop=True)

    # Validate graph and node-index dimensions.
    if graph.shape[0] != graph.shape[1]:
        raise ValueError(
            "The routing graph must be square."
        )

    if graph.shape[0] != len(nodes):
        raise ValueError(
            "Graph size does not match the node-index dataset."
        )

    # Ensure node indexes match graph positions.
    expected_indexes = np.arange(len(nodes))

    actual_indexes = nodes[
        "node_index"
    ].to_numpy()

    if not np.array_equal(
        actual_indexes,
        expected_indexes
    ):
        raise ValueError(
            "Node indexes are not continuous from zero."
        )

    if nodes[
        ["longitude", "latitude"]
    ].isnull().any().any():

        raise ValueError(
            "Node coordinates contain missing values."
        )

    if graph.data.size == 0:
        raise ValueError(
            "The routing graph contains no connections."
        )

    if np.any(graph.data <= 0):
        raise ValueError(
            "The routing graph contains invalid edge weights."
        )

    # Build a BallTree using Haversine coordinates.
    # BallTree expects coordinates in radians:
    # [latitude, longitude]

    coordinates_radians = np.radians(
        nodes[
            ["latitude", "longitude"]
        ].to_numpy(dtype=float)
    )

    print("Building geographical search index...")

    location_tree = BallTree(
        coordinates_radians,
        metric="haversine"
    )

    print("Routing data loaded successfully.")

    return graph, nodes, location_tree


# =========================================================
# 3. ROUTING MODEL INFORMATION
# =========================================================

def get_routing_model_info():

    graph, nodes, location_tree = load_routing_data()

    return {
        "graph_type": type(graph).__name__,
        "graph_format": graph.format,
        "number_of_nodes": int(graph.shape[0]),
        "number_of_connections": int(graph.nnz),
        "edge_weight_type": str(graph.dtype),
        "minimum_edge_weight": float(graph.data.min()),
        "maximum_edge_weight": float(graph.data.max()),
        "routing_algorithm": "Dijkstra Shortest Path",
        "distance_unit": "metres",
        "search_metric": "Haversine Distance"
    }


# =========================================================
# 4. FIND NEAREST ROAD NODE
# =========================================================

def find_nearest_node(latitude, longitude):

    latitude = float(latitude)
    longitude = float(longitude)

    if not -90 <= latitude <= 90:
        raise ValueError(
            "Latitude must be between -90 and 90."
        )

    if not -180 <= longitude <= 180:
        raise ValueError(
            "Longitude must be between -180 and 180."
        )

    graph, nodes, location_tree = load_routing_data()

    query_coordinates = np.radians(
        [[latitude, longitude]]
    )

    angular_distance, nearest_index = (
        location_tree.query(
            query_coordinates,
            k=1
        )
    )

    node_index = int(nearest_index[0][0])

    # Earth mean radius in metres.
    earth_radius = 6371008.8

    snapping_distance = (
        float(angular_distance[0][0])
        * earth_radius
    )

    nearest_node = nodes.iloc[node_index]

    return {
        "node_index": node_index,
        "node_id": int(nearest_node["node_id"]),
        "latitude": float(nearest_node["latitude"]),
        "longitude": float(nearest_node["longitude"]),
        "snapping_distance_m": snapping_distance
    }


# =========================================================
# 5. CALCULATE SHORTEST ROUTE
# =========================================================

def calculate_shortest_route(
    start_latitude,
    start_longitude,
    end_latitude,
    end_longitude
):

    graph, nodes, location_tree = load_routing_data()

    # Find nearest road nodes.
    start_node = find_nearest_node(
        start_latitude,
        start_longitude
    )

    end_node = find_nearest_node(
        end_latitude,
        end_longitude
    )

    source = start_node["node_index"]
    destination = end_node["node_index"]

    # Same road node.
    if source == destination:

        route = nodes.iloc[[source]][
            ["node_id", "longitude", "latitude"]
        ].copy()

        route.insert(
            0,
            "Sequence",
            [1]
        )

        return {
            "success": True,
            "message": "Start and destination snap to the same road node.",
            "distance_m": 0.0,
            "distance_km": 0.0,
            "route_nodes": 1,
            "start_node": start_node,
            "end_node": end_node,
            "route": route
        }

    # Run Dijkstra from the selected starting node.
    distances, predecessors = dijkstra(
        csgraph=graph,
        directed=True,
        indices=source,
        return_predecessors=True
    )

    total_distance = float(
        distances[destination]
    )

    # Check whether a directed path exists.
    if not np.isfinite(total_distance):

        return {
            "success": False,
            "message": (
                "No directed road route was found "
                "between these locations."
            ),
            "start_node": start_node,
            "end_node": end_node
        }

    # Reconstruct the path from destination to source.
    path = []

    current_node = destination

    while current_node != source:

        path.append(current_node)

        current_node = int(
            predecessors[current_node]
        )

        if current_node < 0:
            raise RuntimeError(
                "Unable to reconstruct the shortest route."
            )

        if len(path) > graph.shape[0]:
            raise RuntimeError(
                "Invalid predecessor chain detected."
            )

    path.append(source)

    path.reverse()

    # Convert node indexes into geographical coordinates.
    route = nodes.iloc[path][
        ["node_id", "longitude", "latitude"]
    ].copy()

    route.insert(
        0,
        "Sequence",
        np.arange(1, len(route) + 1)
    )

    route = route.reset_index(drop=True)

    return {
        "success": True,
        "message": "Shortest route calculated successfully.",
        "distance_m": total_distance,
        "distance_km": total_distance / 1000,
        "route_nodes": len(path),
        "start_node": start_node,
        "end_node": end_node,
        "route": route
    }


# =========================================================
# 6. LOAD EXISTING SAMPLE ROUTE
# =========================================================

def get_sample_route():

    sample_path = (
        BASE_DIR
        / "reports"
        / "routing"
        / "Chennai_Central_to_Marina_Route.csv"
    )

    if not sample_path.exists():
        raise FileNotFoundError(
            f"Sample route not found: {sample_path}"
        )

    return pd.read_csv(sample_path)


# =========================================================
# 7. ROUTING DATASET OVERVIEW
# =========================================================

def get_routing_dataset_overview():

    graph, nodes, location_tree = load_routing_data()

    return {
        "total_nodes": len(nodes),
        "total_connections": int(graph.nnz),
        "minimum_edge_distance_m": float(graph.data.min()),
        "maximum_edge_distance_m": float(graph.data.max()),
        "minimum_latitude": float(nodes["latitude"].min()),
        "maximum_latitude": float(nodes["latitude"].max()),
        "minimum_longitude": float(nodes["longitude"].min()),
        "maximum_longitude": float(nodes["longitude"].max())
    }
