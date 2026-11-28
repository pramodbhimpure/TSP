import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

# -----------------------------
# Generate random cities
# -----------------------------
np.random.seed(42)
n_cities = 20
cities = np.random.rand(n_cities, 2) * 100


# -----------------------------
# Distance function
# -----------------------------
def distance(a, b):
    return np.linalg.norm(a - b)


# -----------------------------
# Total route distance
# -----------------------------
def total_distance(route):
    dist = 0
    for i in range(len(route)):
        dist += distance(route[i], route[(i+1)%len(route)])
    return dist


# -----------------------------
# 1. Nearest Neighbor (FIXED)
# -----------------------------
def nearest_neighbor(cities):
    unvisited = [city for city in cities]
    route = [unvisited.pop(0)]

    while len(unvisited) > 0:
        last = route[-1]

        # find nearest city
        next_city = min(unvisited, key=lambda x: distance(last, x))
        route.append(next_city)

        # FIX: remove using np.array_equal
        new_unvisited = []
        for city in unvisited:
            if not np.array_equal(city, next_city):
                new_unvisited.append(city)

        unvisited = new_unvisited

    return route


# -----------------------------
# 2. KNN based TSP
# -----------------------------
def knn_tsp(cities):
    nbrs = NearestNeighbors(n_neighbors=len(cities)).fit(cities)
    visited = set()
    route = []

    current = 0
    route.append(cities[current])
    visited.add(current)

    while len(visited) < len(cities):
        distances, indices = nbrs.kneighbors([cities[current]])

        for idx in indices[0]:
            if idx not in visited:
                route.append(cities[idx])
                visited.add(idx)
                current = idx
                break

    return route


# -----------------------------
# 3. K-Means TSP
# -----------------------------
def kmeans_tsp(cities):
    kmeans = KMeans(n_clusters=3, random_state=42)
    labels = kmeans.fit_predict(cities)

    route = []
    for cluster in range(3):
        cluster_points = cities[labels == cluster]

        if len(cluster_points) > 0:
            sub_route = nearest_neighbor(cluster_points)
            route.extend(sub_route)

    return route


# -----------------------------
# 4. Logistic Regression (SAFE VERSION)
# -----------------------------
def logistic_tsp(cities):
    X = []
    y = []

    for i in range(len(cities)-1):
        X.append(cities[i])
        y.append(i+1)

    X = np.array(X)
    y = np.array(y)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = LogisticRegression(max_iter=1000)
    model.fit(X_scaled, y)

    route = []
    visited = set()
    current = 0

    route.append(cities[current])
    visited.add(current)

    while len(visited) < len(cities):
        pred = model.predict(scaler.transform([cities[current]]))[0]

        # Safe fallback if prediction invalid
        if pred not in visited and pred < len(cities):
            route.append(cities[pred])
            visited.add(pred)
            current = pred
        else:
            for i in range(len(cities)):
                if i not in visited:
                    route.append(cities[i])
                    visited.add(i)
                    current = i
                    break

    return route


# -----------------------------
# Run all methods
# -----------------------------
route_nn = nearest_neighbor(cities)
route_knn = knn_tsp(cities)
route_kmeans = kmeans_tsp(cities)
route_log = logistic_tsp(cities)

# distances
d_nn = total_distance(route_nn)
d_knn = total_distance(route_knn)
d_kmeans = total_distance(route_kmeans)
d_log = total_distance(route_log)

print("\n===== DISTANCE RESULTS =====")
print("Nearest Neighbor:", d_nn)
print("KNN:", d_knn)
print("K-Means:", d_kmeans)
print("Logistic:", d_log)


# -----------------------------
# Plot routes
# -----------------------------
def plot_route(route, title):
    x = [p[0] for p in route] + [route[0][0]]
    y = [p[1] for p in route] + [route[0][1]]

    plt.figure()
    plt.scatter(x, y)
    plt.plot(x, y)
    plt.title(title)
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.show()


plot_route(route_nn, "Nearest Neighbor Route")
plot_route(route_knn, "KNN Route")
plot_route(route_kmeans, "K-Means Route")
plot_route(route_log, "Logistic Regression Route")


# -----------------------------
# Comparison Graph
# -----------------------------
methods = ["NN", "KNN", "K-Means", "Logistic"]
distances = [d_nn, d_knn, d_kmeans, d_log]

plt.figure()
plt.bar(methods, distances)
plt.title("Distance Comparison")
plt.ylabel("Total Distance")
plt.xlabel("Algorithms")
plt.show()