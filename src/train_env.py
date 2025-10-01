# train_env.py
import gymnasium as gym
import numpy as np
import networkx as nx
from track_layout import create_railway_network
import collections

class Passenger:
    def __init__(self, entry_time):
        self.entry_time = entry_time
        self.wait_time = 0

class Train:
    def __init__(self, train_id, capacity=150, speed=80):
        self.id = train_id
        self.capacity = capacity
        self.passengers = []
        self.speed_kph = speed
        self.state = "in_depot"
        self.current_node = "DEPOT"
        self.path = []
        self.distance_on_edge = 0
        self.last_station_arrival_time = 0
        self.direction = None

    def assign_path(self, path, direction):
        self.path = list(path)
        self.direction = direction
        if len(self.path) > 1:
            self.state = "moving"
            self.distance_on_edge = 0
        elif len(self.path) == 1:
            self.state = "at_station" if self.path[0] != "DEPOT" else "in_depot"
            self.current_node = self.path[0]

    def update(self, time_step_seconds, graph, current_time_minutes):
        if self.state == "moving" and self.path and len(self.path) > 1:
            dist_to_cover = (self.speed_kph / 3600) * time_step_seconds
            self.distance_on_edge += dist_to_cover
            u, v = self.path[0], self.path[1]
            if graph.has_edge(u, v):
                edge_len = graph.get_edge_data(u, v)['weight']
                if self.distance_on_edge >= edge_len:
                    self.current_node = self.path.pop(1)
                    self.distance_on_edge = 0
                    if self.current_node != "DEPOT":
                        self.state = "at_station"
                        self.last_station_arrival_time = current_time_minutes
                    else:
                        self.state = "in_depot"
                        self.path = []
            else:
                self.state = "at_station"
                self.path = [self.current_node]

class TrainTrafficEnv(gym.Env):
    def __init__(self):
        super().__init__()
        self.rail_network = create_railway_network()
        self.time_step_seconds = 60
        self.current_time_minutes = 0
        self.passenger_demand_profile = { 0: 50, 420: 300, 600: 100, 1020: 400, 1200: 50, 1380: 20 }
        self.station_demand_multipliers = {"Aluva": 1.2, "JLN Stadium": 1.5, "Maharajas College": 1.8, "Ernakulam South": 1.5, "Edapally": 1.3, "SN Junction": 1.2}
        default_multiplier = 0.8
        self.stations_list = [n for n, d in self.rail_network.nodes(data=True) if d['type'] == 'station']
        for s in self.stations_list:
            if s not in self.station_demand_multipliers: self.station_demand_multipliers[s] = default_multiplier
        self.trains = {}
        self.next_train_id = 0
        self.station_last_train_arrival = {s: -np.inf for s in self.stations_list}
        self.station_headways = {s: collections.deque(maxlen=5) for s in self.stations_list}
        self.action_space = gym.spaces.Discrete(3)
        self.observation_space = gym.spaces.Box(low=0, high=1.0, shape=(3,), dtype=np.float32)

    def get_current_demand_rate(self):
        rate = 0
        for time_thresh, demand_rate in self.passenger_demand_profile.items():
            if self.current_time_minutes >= time_thresh: rate = demand_rate
        return rate

    def _update_passengers(self):
        base_demand_rate_per_hour = self.get_current_demand_rate()
        for station_name in self.stations_list:
            multiplier = self.station_demand_multipliers.get(station_name, 1.0)
            station_demand = base_demand_rate_per_hour * multiplier
            passengers_per_step = station_demand / (3600 / self.time_step_seconds)
            new_passengers_count = int(np.random.poisson(passengers_per_step))
            self.rail_network.nodes[station_name].setdefault('passenger_objects', [])
            for _ in range(new_passengers_count): self.rail_network.nodes[station_name]['passenger_objects'].append(Passenger(self.current_time_minutes))
            for p in self.rail_network.nodes[station_name]['passenger_objects']: p.wait_time += self.time_step_seconds

    def _get_obs(self):
        active_trains = sum(1 for t in self.trains.values() if t.state != "in_depot")
        total_waiting = sum(len(d.get('passenger_objects', [])) for n, d in self.rail_network.nodes(data=True))
        norm_time = self.current_time_minutes / (24 * 60)
        norm_waiting = min(total_waiting / 1000.0, 1.0)
        norm_active_trains = active_trains / 10.0
        return np.array([norm_time, norm_waiting, norm_active_trains], dtype=np.float32)

    def _get_info(self):
        station_data = {}
        total_passengers_waiting = 0
        current_headway_sum, current_headway_count = 0, 0
        for station_name in self.stations_list:
            passengers = self.rail_network.nodes[station_name].get('passenger_objects', [])
            total_passengers_waiting += len(passengers)
            avg_wait_s = sum(p.wait_time for p in passengers) / len(passengers) if passengers else 0
            avg_headway = np.mean(list(self.station_headways[station_name])) if self.station_headways[station_name] else 0
            if avg_headway > 0:
                current_headway_sum += avg_headway
                current_headway_count += 1
            station_data[station_name] = {"passengers_waiting": len(passengers), "avg_wait_time_s": avg_wait_s, "avg_headway_min": avg_headway / 60}
        total_trains_in_service = sum(1 for t in self.trains.values() if t.state not in ["in_depot"])
        avg_system_headway = (current_headway_sum / current_headway_count / 60) if current_headway_count > 0 else 0
        status = "CRITICAL" if total_passengers_waiting > 2000 or (avg_system_headway > 15 and avg_system_headway > 0) else "ALERT" if total_passengers_waiting > 1000 or (avg_system_headway > 10 and avg_system_headway > 0) else "NORMAL"
        return {"current_time": self.current_time_minutes, "total_passengers_waiting": total_passengers_waiting, "active_trains_count": total_trains_in_service, "depot_trains_count": len(self.trains) - total_trains_in_service, "current_headway_min": avg_system_headway, "system_status": status, "trains": {t.id: t.__dict__ for t in self.trains.values()}, "stations": station_data}

    def reset(self, seed=None, options=None):
        self.current_time_minutes = 0
        self.trains = {}
        self.next_train_id = 0
        for station in self.stations_list:
            self.rail_network.nodes[station]['passenger_objects'] = []
            self.station_last_train_arrival[station] = -np.inf
            self.station_headways[station] = collections.deque(maxlen=5)
        for _ in range(3): # Start with 3 trains
            new_id = f"KM{self.next_train_id:02d}"
            train = Train(new_id)
            self.trains[new_id] = train
            self.next_train_id += 1
            path = nx.shortest_path(self.rail_network, source="Aluva", target="SN Junction")
            train.assign_path(path, "forward")
        return self._get_obs(), self._get_info()

    def step(self, action):
        reward = 0
        self._update_passengers()
        if action == 1 and len(self.trains) < 10:
            train = next((t for t in self.trains.values() if t.state == "in_depot"), None) or Train(f"KM{self.next_train_id:02d}")
            if train.id not in self.trains:
                self.trains[train.id] = train
                self.next_train_id += 1
            path = nx.shortest_path(self.rail_network, source="DEPOT", target="Aluva")
            train.assign_path(path, "forward")
        elif action == 2:
            train = next((t for t in self.trains.values() if t.state == "at_station" and t.current_node in ["Aluva", "SN Junction"]), None)
            if train:
                try:
                    path = nx.shortest_path(self.rail_network, source=train.current_node, target="DEPOT")
                    train.assign_path(path, None)
                except nx.NetworkXNoPath: pass

        for train in self.trains.values():
            train.update(self.time_step_seconds, self.rail_network, self.current_time_minutes)
            if train.state == "at_station" and train.current_node in self.stations_list:
                time_since_last = self.current_time_minutes * 60 - self.station_last_train_arrival[train.current_node]
                if self.station_last_train_arrival[train.current_node] > -np.inf: self.station_headways[train.current_node].append(time_since_last)
                self.station_last_train_arrival[train.current_node] = self.current_time_minutes * 60
                station_passengers = self.rail_network.nodes[train.current_node]['passenger_objects']
                alighting = int(len(train.passengers) * 0.2)
                train.passengers = train.passengers[alighting:]
                space = train.capacity - len(train.passengers)
                boarding = station_passengers[:space]
                train.passengers.extend(boarding)
                self.rail_network.nodes[train.current_node]['passenger_objects'] = station_passengers[space:]
                try:
                    current_idx = self.stations_list.index(train.current_node)
                    if train.direction == "forward":
                        target = self.stations_list[current_idx + 1] if current_idx + 1 < len(self.stations_list) else "Aluva"
                        path = nx.shortest_path(self.rail_network, source=train.current_node, target=target)
                        train.assign_path(path, "backward" if target == "Aluva" else "forward")
                    elif train.direction == "backward":
                        target = self.stations_list[current_idx - 1] if current_idx - 1 >= 0 else "SN Junction"
                        path = nx.shortest_path(self.rail_network, source=train.current_node, target=target)
                        train.assign_path(path, "forward" if target == "SN Junction" else "backward")
                except (nx.NetworkXNoPath, ValueError): train.state = 'at_station'
        
        total_waiting = sum(len(d.get('passenger_objects', [])) for n, d in self.rail_network.nodes(data=True))
        reward = -total_waiting * 0.01
        self.current_time_minutes += self.time_step_seconds / 60
        terminated = self.current_time_minutes >= (24 * 60)
        return self._get_obs(), reward, terminated, False, self._get_info()