
from routing_engine import (
    get_routing_model_info,
    get_routing_dataset_overview,
    find_nearest_node,
    calculate_shortest_route,
    get_sample_route
)

print("=" * 60)
print("CHENNAI ROUTING ENGINE TEST")
print("=" * 60)

print("\n1. ROUTING MODEL INFORMATION")

print(get_routing_model_info())

print("\n2. ROUTING DATASET OVERVIEW")

print(get_routing_dataset_overview())

print("\n3. SAMPLE ROUTE INFORMATION")

sample_route = get_sample_route()

print("Sample route shape:", sample_route.shape)
print(sample_route.head())

print("\n4. TEST NEAREST ROAD NODE")

# Coordinates of the first road node in the saved
# Chennai Central to Marina sample route.

start_latitude = 13.082862
start_longitude = 80.276169

nearest = find_nearest_node(
    start_latitude,
    start_longitude
)

print(nearest)

print("\n5. TEST SHORTEST ROUTE")

# Coordinates of the last road node in the saved
# sample route.

end_latitude = 13.050034
end_longitude = 80.280800

result = calculate_shortest_route(
    start_latitude,
    start_longitude,
    end_latitude,
    end_longitude
)

print("Route successful:", result["success"])

if result["success"]:

    print(
        "Distance:",
        round(result["distance_km"], 3),
        "km"
    )

    print(
        "Number of route nodes:",
        result["route_nodes"]
    )

    print(
        "Starting node snapping distance:",
        round(
            result["start_node"]["snapping_distance_m"],
            2
        ),
        "metres"
    )

    print(
        "Destination snapping distance:",
        round(
            result["end_node"]["snapping_distance_m"],
            2
        ),
        "metres"
    )

    print("\nFirst 5 route nodes:")

    print(result["route"].head().to_string(index=False))

    print("\nLast 5 route nodes:")

    print(result["route"].tail().to_string(index=False))

else:

    print(result["message"])

print("\n" + "=" * 60)
print("ROUTING ENGINE TEST COMPLETED")
print("=" * 60)
