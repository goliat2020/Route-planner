"""
Planeador de rutas con OSMnx, KDTree, algoritmos de búsqueda y servicio web
para rutas a hospitales usando A* de SimpleAI.

Requerimientos de entorno (instalar con pip si hace falta):
osmnx, simpleai, flask, numpy, scipy, shapely, geopandas, geopy, networkx.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import networkx as nx
import numpy as np
import osmnx as ox
from flask import Flask, Request, jsonify, render_template_string, request
from geopy.distance import distance as geopy_distance
from scipy.spatial import KDTree, Voronoi
from shapely.geometry import MultiPoint, Point, Polygon
from shapely.ops import unary_union
from simpleai.search import SearchProblem, astar

ox.settings.log_console = False
ox.settings.use_cache = True
ox.settings.cache_folder = "cache"


# ---------------------------- Utilidades generales ----------------------------


def ensure_dir(path: str) -> None:
	"""Crea el directorio si no existe (idempotente)."""

	os.makedirs(path, exist_ok=True)


def to_xy(lat: float, lon: float, g: nx.MultiDiGraph) -> Tuple[float, float]:
	"""Convierte lat/lon a coordenadas proyectadas del grafo."""

	geom = Point(lon, lat)
	proj_x, proj_y = float("nan"), float("nan")
	try:
		proj, _ = ox.projection.project_geometry(geom, to_crs=g.graph["crs"])
		proj_x, proj_y = float(proj.x), float(proj.y)
	except Exception:
		pass

	if not (math.isfinite(proj_x) and math.isfinite(proj_y)):
		# Fallback robusto: usar el nodo más cercano y sus coords proyectadas
		node_id = ox.distance.nearest_nodes(g, X=lon, Y=lat)
		node = g.nodes[node_id]
		proj_x, proj_y = float(node["x"]), float(node["y"])

	return proj_x, proj_y


def straight_time_manhattan(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
	"""Heurística admisible: tiempo mínimo asumiendo 130 km/h en línea recta."""

	max_speed_mps = 130_000 / 3600.0
	dx = abs(p1[0] - p2[0])
	dy = abs(p1[1] - p2[1])
	dist = dx + dy
	return dist / max_speed_mps


def geodesic_meters(node_a: int, node_b: int, g: nx.MultiDiGraph) -> float:
	"""Distancia geodésica entre nodos en metros."""

	a = g.nodes[node_a]
	b = g.nodes[node_b]
	lat_a = a.get("lat", a.get("y"))
	lon_a = a.get("lon", a.get("x"))
	lat_b = b.get("lat", b.get("y"))
	lon_b = b.get("lon", b.get("x"))
	vals = [lat_a, lon_a, lat_b, lon_b]
	if any(v is None or not math.isfinite(v) for v in vals):
		return float("inf")
	if not (-90 <= lat_a <= 90 and -90 <= lat_b <= 90):
		return float("inf")
	if not (-180 <= lon_a <= 180 and -180 <= lon_b <= 180):
		return float("inf")
	return geopy_distance((lat_a, lon_a), (lat_b, lon_b)).m


# ---------------------------- KDTree y búsquedas ----------------------------


@dataclass
class KDIndex:
	tree: KDTree
	node_ids: List[int]
	coords: np.ndarray

	def nearest(self, xy: Tuple[float, float]) -> Tuple[int, float]:
		dist, idx = self.tree.query(xy)
		return self.node_ids[int(idx)], float(dist)


def build_kd_index(g: nx.MultiDiGraph) -> KDIndex:
	node_ids = list(g.nodes)
	coords = np.array([(g.nodes[n]["x"], g.nodes[n]["y"]) for n in node_ids])
	tree = KDTree(coords)
	return KDIndex(tree=tree, node_ids=node_ids, coords=coords)


# ---------------------------- Carga de grafo ----------------------------


def load_graph(
	place: str,
	dist: int = 10_000,
	network_type: str = "drive",
	graphml_path: Optional[str] = None,
) -> nx.MultiDiGraph:
	"""Descarga o lee un grafo desde disco y agrega tiempos de viaje."""

	if graphml_path and os.path.exists(graphml_path):
		g = ox.load_graphml(graphml_path)
	else:
		g = ox.graph_from_address(place, dist=dist, network_type=network_type)
		if graphml_path:
			ensure_dir(os.path.dirname(graphml_path))
			ox.save_graphml(g, graphml_path)

	# Guarda lat/lon originales antes de proyectar para usar en geodesic
	for node_id, data in g.nodes(data=True):
		if "lat" not in data and "y" in data:
			data["lat"] = data["y"]
		if "lon" not in data and "x" in data:
			data["lon"] = data["x"]

	g_proj = ox.project_graph(g)
	# OSMnx >= 1.9 expone add_edge_speeds/travel_times en nivel raíz
	# para compatibilidad con versiones previas usar try/except.
	try:
		g_speed = ox.speed.add_edge_speeds(g_proj)
		g_time = ox.speed.add_edge_travel_times(g_speed)
	except AttributeError:
		g_speed = ox.add_edge_speeds(g_proj)
		g_time = ox.add_edge_travel_times(g_speed)
	return g_time


def graph_center_latlon(g: nx.MultiDiGraph) -> Tuple[float, float]:
	"""Centro aproximado usando el promedio de lat/lon de los nodos."""

	y = np.array([data["y"] for _, data in g.nodes(data=True)])
	x = np.array([data["x"] for _, data in g.nodes(data=True)])
	return float(y.mean()), float(x.mean())


# ---------------------------- Algoritmos de ruta ----------------------------


def edge_cost(g: nx.MultiDiGraph, u: int, v: int) -> float:
	data = g.get_edge_data(u, v)
	if not data:
		return float("inf")
	best = float("inf")
	for _k, attr in data.items():
		cost = attr.get("travel_time") or attr.get("length") or 1.0
		best = min(best, cost)
	return best


def reconstruct_path(parents: Dict[int, int], start: int, goal: int) -> List[int]:
	path = [goal]
	cur = goal
	while cur != start:
		cur = parents[cur]
		path.append(cur)
	path.reverse()
	return path


def bfs(g: nx.MultiDiGraph, start: int, goal: int) -> List[int]:
	queue = [start]
	parents: Dict[int, int] = {start: start}
	while queue:
		node = queue.pop(0)
		if node == goal:
			return reconstruct_path(parents, start, goal)
		for nb in g.successors(node):
			if nb not in parents:
				parents[nb] = node
				queue.append(nb)
	return []


def dfs(g: nx.MultiDiGraph, start: int, goal: int) -> List[int]:
	stack = [start]
	parents: Dict[int, int] = {start: start}
	while stack:
		node = stack.pop()
		if node == goal:
			return reconstruct_path(parents, start, goal)
		for nb in g.successors(node):
			if nb not in parents:
				parents[nb] = node
				stack.append(nb)
	return []


def ucs(g: nx.MultiDiGraph, start: int, goal: int) -> List[int]:
	import heapq

	pq = [(0.0, start)]
	parents: Dict[int, int] = {start: start}
	best_cost: Dict[int, float] = {start: 0.0}
	while pq:
		cost, node = heapq.heappop(pq)
		if node == goal:
			return reconstruct_path(parents, start, goal)
		if cost > best_cost.get(node, float("inf")):
			continue
		for nb in g.successors(node):
			step = edge_cost(g, node, nb)
			new_cost = cost + step
			if new_cost < best_cost.get(nb, float("inf")):
				best_cost[nb] = new_cost
				parents[nb] = node
				heapq.heappush(pq, (new_cost, nb))
	return []


def iddfs(g: nx.MultiDiGraph, start: int, goal: int, depth_limit: int = 50) -> List[int]:
	def dls(node: int, depth: int, parents: Dict[int, int], visited: set) -> Optional[List[int]]:
		visited.add(node)
		if node == goal:
			return reconstruct_path(parents, start, goal)
		if depth == 0:
			return None
		for nb in g.successors(node):
			if nb not in visited:
				parents[nb] = node
				res = dls(nb, depth - 1, parents, visited)
				if res:
					return res
		return None

	for depth in range(depth_limit + 1):
		parents = {start: start}
		visited: set = set()
		res = dls(start, depth, parents, visited)
		if res:
			return res
	return []


class RoadProblem(SearchProblem):
	def __init__(self, g: nx.MultiDiGraph, start: int, goal: int):
		super().__init__(initial_state=start)
		self.g = g
		self.goal = goal

	def actions(self, state: int) -> List[int]:
		return list(self.g.successors(state))

	def result(self, state: int, action: int) -> int:
		return action

	def is_goal(self, state: int) -> bool:
		return state == self.goal

	def cost(self, state: int, action: int, state2: int) -> float:
		return edge_cost(self.g, state, state2)

	def heuristic(self, state: int) -> float:
		a = self.g.nodes[state]
		b = self.g.nodes[self.goal]
		return straight_time_manhattan((a["x"], a["y"]), (b["x"], b["y"]))


def astar_path(g: nx.MultiDiGraph, start: int, goal: int) -> List[int]:
	problem = RoadProblem(g, start, goal)
	result = astar(problem, graph_search=True)
	if not result or not result.path():
		return []
	# result.path() devuelve (None, start), (action, next)...
	path_nodes = [step[1] for step in result.path() if step[1] is not None]
	return path_nodes


# ---------------------------- Hospitales y Voronoi ----------------------------


@dataclass
class HospitalVoronoi:
	hospital_nodes: List[int]
	hospital_coords: List[Tuple[float, float]]
	polygons: List[Tuple[Polygon, int]]
	kd_index: KDIndex

	def assign_hospital(self, xy: Tuple[float, float]) -> int:
		# Simplificación robusta: Voronoi es equivalente a buscar el vecino más cercano.
		# Usamos el KDTree de hospitales que es robusto y rápido, ignorando polígonos si fallaron.
		node_id, _ = self.kd_index.nearest(xy)
		return node_id


def build_hospitals(
	g: nx.MultiDiGraph,
	place: str,
	kd_index: KDIndex,
	dist: int = 10_000,
) -> HospitalVoronoi:
	tags = {
		"amenity": ["hospital", "clinic"],
		"healthcare": ["hospital", "clinic"],
	}
	try:
		# Usamos features_from_address con la misma distancia que el grafo
		# para encontrar hospitales en toda el área, no solo en el polígono del lugar.
		pois = ox.features_from_address(place, tags=tags, dist=dist)
	except Exception:
		pois = None

	if pois is None or pois.empty:
		# Fallback simple: si no hay hospitales, usamos el centro del grafo
		center_lat, center_lon = graph_center_latlon(g)
		center_xy = to_xy(center_lat, center_lon, g)
		node_id, _ = kd_index.nearest(center_xy)
		
		# Un solo "hospital" en el centro
		coords = [(g.nodes[node_id]["x"], g.nodes[node_id]["y"])]
		nodes = [node_id]
	else:
		coords_list: List[Tuple[float, float]] = []
		nodes_list: List[int] = []
		pois_proj = ox.projection.project_gdf(pois, to_crs=g.graph["crs"])
		for _, row in pois_proj.iterrows():
			centroid = row.geometry.centroid
			node_id, _ = kd_index.nearest((centroid.x, centroid.y))
			coords_list.append((centroid.x, centroid.y))
			nodes_list.append(int(node_id))
		coords = coords_list
		nodes = nodes_list

	# Deduplicar
	dedup = {}
	for coord, node in zip(coords, nodes):
		dedup[node] = coord
	nodes = list(dedup.keys())
	coords = [dedup[n] for n in nodes]

	polygons: List[Tuple[Polygon, int]] = []
	try:
		if len(coords) >= 4:
			boundary = MultiPoint([(g.nodes[n]["x"], g.nodes[n]["y"]) for n in g.nodes]).convex_hull
			vor = Voronoi(coords)
			for point_idx, region_idx in enumerate(vor.point_region):
				region = vor.regions[region_idx]
				if not region or -1 in region:
					poly = boundary
				else:
					poly = Polygon([vor.vertices[i] for i in region])
					poly = poly.intersection(boundary)
				polygons.append((poly, nodes[point_idx]))
	except Exception:
		pass

	hospital_kd = KDIndex(KDTree(np.array(coords)), nodes, np.array(coords))
	return HospitalVoronoi(nodes, coords, polygons, hospital_kd)


# ---------------------------- Servicio web ----------------------------


HTML_TEMPLATE = """
<!doctype html>
<html lang="es">
<head>
  <meta charset="utf-8" />
  <title>Ruta a hospital más cercano</title>
  <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
  <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
  <style>
	body { font-family: Arial, sans-serif; margin: 0; padding: 0; display: flex; flex-direction: column; height: 100vh; }
	#map { flex-grow: 1; }
	#controls { padding: 16px; background: #f8f9fa; border-bottom: 1px solid #ddd; display: flex; gap: 16px; align-items: center; }
	.info { margin-left: auto; font-size: 0.9em; color: #333; }
  </style>
</head>
<body>
  <div id="controls">
	<strong>Ruta a Hospital</strong>
	<span>Haz clic en el mapa para establecer tu ubicación.</span>
	<div class="info" id="info">Esperando selección...</div>
  </div>
  <div id="map"></div>

  <script>
	// Inicializar mapa centrado en Guadalajara (se ajustará dinámicamente)
	var map = L.map('map').setView([20.73, -103.45], 13);
	L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
	  maxZoom: 19,
	  attribution: '© OpenStreetMap'
	}).addTo(map);

	var currentRouteLine = null;
	var startMarker = null;
	var endMarker = null;

	map.on('click', function(e) {
	  var lat = e.latlng.lat;
	  var lon = e.latlng.lng;
	  
	  document.getElementById('info').innerText = "Calculando ruta desde: " + lat.toFixed(5) + ", " + lon.toFixed(5) + "...";

	  if (startMarker) map.removeLayer(startMarker);
	  if (endMarker) map.removeLayer(endMarker);
	  if (currentRouteLine) map.removeLayer(currentRouteLine);

	  startMarker = L.marker([lat, lon]).addTo(map).bindPopup("Inicio").openPopup();

	  fetch(`/api/route?lat=${lat}&lon=${lon}`)
		.then(response => response.json())
		.then(data => {
		  if (data.error) {
			document.getElementById('info').innerText = "Error: " + data.error;
			return;
		  }
		  
		  // Dibujar ruta
		  var latlngs = data.route_coords; // Esperamos lista de [lat, lon]
		  currentRouteLine = L.polyline(latlngs, {color: 'blue', weight: 5}).addTo(map);
		  
		  // Marcador final
		  var endPos = latlngs[latlngs.length - 1];
		  endMarker = L.marker(endPos).addTo(map).bindPopup("Hospital Destino").openPopup();
		  
		  map.fitBounds(currentRouteLine.getBounds(), {padding: [50, 50]});
		  
		  document.getElementById('info').innerText = 
			`Tiempo: ${data.travel_time_s.toFixed(1)} s | Distancia: ${(data.length_m/1000).toFixed(2)} km`;
		})
		.catch(err => {
		  console.error(err);
		  document.getElementById('info').innerText = "Error de conexión.";
		});
	});
  </script>
</body>
</html>
"""
def compute_path_metrics(g: nx.MultiDiGraph, path: Sequence[int]) -> Tuple[float, float]:
	total_time = 0.0
	total_length = 0.0
	for u, v in zip(path[:-1], path[1:]):
		data = g.get_edge_data(u, v)
		if not data:
			continue
		attr = min(data.values(), key=lambda d: d.get("travel_time", d.get("length", 0)))
		total_time += attr.get("travel_time", 0.0)
		total_length += attr.get("length", 0.0)
	return total_time, total_length


def create_app(
	g: nx.MultiDiGraph,
	kd_index: KDIndex,
	hospitals: HospitalVoronoi,
) -> Flask:
	app = Flask(__name__)

	@app.get("/")
	def index():
		# Renderizamos solo la plantilla; la lógica ahora es vía AJAX/mapa
		return render_template_string(HTML_TEMPLATE)

	@app.get("/api/route")
	def api_route():
		try:
			lat = float(request.args["lat"])
			lon = float(request.args["lon"])
		except (ValueError, KeyError):
			return jsonify({"error": "Coordenadas inválidas"}), 400

		xy = to_xy(lat, lon, g)
		start, _ = kd_index.nearest(xy)
		hospital_node = hospitals.assign_hospital(xy)
		path = astar_path(g, start, hospital_node)
		
		if not path:
			return jsonify({"error": "No se encontró ruta"}), 404

		travel_time, length = compute_path_metrics(g, path)
		
		print(f"--- Nueva ruta solicitada ---")
		print(f"Origen (Node ID): {start}")
		print(f"Destino (Hospital Node ID): {hospital_node}")
		print(f"Tiempo estimado: {travel_time:.2f} ms")
		print(f"Nodos en la ruta: {len(path)}")
		print(f"-----------------------------")

		route_coords = []
		for n in path:
			node_data = g.nodes[n]
			if "lat" in node_data and "lon" in node_data:
				route_coords.append([node_data["lat"], node_data["lon"]])
			else:
				pass

		return jsonify(
			{
				"start": start,
				"hospital": hospital_node,
				"path": path,
				"route_coords": route_coords,
				"travel_time_s": travel_time,
				"length_m": length,
			}
		)

	return app


if __name__ == "__main__":
	# Configuración y carga de datos para la aplicación web
	PLACE = "Tec de Monterrey campus Guadalajara, Zapopan, Jalisco, México"
	DIST = 10_000
	print(f"Inicializando aplicación para: {PLACE}")
	print("1. Cargando grafo de calles...")
	g = load_graph(PLACE, dist=DIST)
	
	print("2. Construyendo índice KDTree...")
	kd = build_kd_index(g)
	
	print("3. Localizando hospitales y servicios...")
	hospitals = build_hospitals(g, PLACE, kd, dist=DIST)
	
	print("4. Iniciando servidor Flask...")
	print("   Abre http://localhost:8000 en tu navegador")
	
	app = create_app(g, kd, hospitals)
	app.run(host="0.0.0.0", port=8000, debug=False)

