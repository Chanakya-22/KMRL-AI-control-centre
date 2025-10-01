# app.py
import dash
from dash import dcc, html, Input, Output
import plotly.graph_objects as go
import networkx as nx
from train_env import TrainTrafficEnv

app = dash.Dash(__name__, external_stylesheets=['https://codepen.io/chriddyp/pen/bWLwgP.css'])
server = app.server
env = TrainTrafficEnv()
state, info = env.reset()

STATIONS_LIST = [
    "Aluva", "Pulincha", "Companypady", "Ambattukavu", "Muttom", "Kalamassery",
    "Cochin University", "Pathadipalam", "Edapally", "Changampuzha Park",
    "Palarivattom", "JLN Stadium", "Kaloor", "Town Hall", "M. G. Road",
    "Maharajas College", "Ernakulam South", "Kadavanthra", "Elamkulam",
    "Vyttila", "Thykoodam", "Pettah", "Vadakkekotta", "SN Junction"
]
POSITIONS = {"DEPOT": (-1, 0.5)}
for i, station_name in enumerate(STATIONS_LIST):
    POSITIONS[station_name] = (i, 0)

app.layout = html.Div(style={'backgroundColor': '#222831', 'color': '#EEEEEE', 'fontFamily': 'Roboto, sans-serif'}, children=[
    html.Div(style={'backgroundColor': '#00ADB5', 'padding': '15px', 'textAlign': 'center'}, children=[
        html.H2("KMRL AI Control Center", style={'color': 'white', 'margin': '0px'}),
        html.P("Smart Train Induction Planning & Scheduling System", style={'color': '#EEEEEE', 'fontSize': '14px', 'margin': '5px 0 0 0'})
    ]),
    dcc.Interval(id='interval-component', interval=100, n_intervals=0),
    html.Div(style={'display': 'flex', 'justifyContent': 'space-around', 'padding': '20px'}, children=[
        html.Div(className="three columns card", style={'backgroundColor': '#393E46', 'padding': '15px', 'borderRadius': '8px', 'margin': '0 10px', 'textAlign': 'center'}, children=[
            html.P("Active Trains", style={'fontSize': '16px', 'color': '#00ADB5'}),
            html.H3(id='active-trains-card')
        ]),
        html.Div(className="three columns card", style={'backgroundColor': '#393E46', 'padding': '15px', 'borderRadius': '8px', 'margin': '0 10px', 'textAlign': 'center'}, children=[
            html.P("Standby Trains", style={'fontSize': '16px', 'color': '#00ADB5'}),
            html.H3(id='standby-trains-card')
        ]),
        html.Div(className="three columns card", style={'backgroundColor': '#393E46', 'padding': '15px', 'borderRadius': '8px', 'margin': '0 10px', 'textAlign': 'center'}, children=[
            html.P("Current Headway", style={'fontSize': '16px', 'color': '#00ADB5'}),
            html.H3(id='headway-card')
        ]),
        html.Div(className="three columns card", style={'backgroundColor': '#393E46', 'padding': '15px', 'borderRadius': '8px', 'margin': '0 10px', 'textAlign': 'center'}, children=[
            html.P("System Status", style={'fontSize': '16px', 'color': '#00ADB5'}),
            html.H3(id='status-card')
        ]),
        html.Div(className="three columns card", style={'backgroundColor': '#393E46', 'padding': '15px', 'borderRadius': '8px', 'margin': '0 10px', 'textAlign': 'center'}, children=[
            html.P("Total Waiting 👥", style={'fontSize': '16px', 'color': '#00ADB5'}),
            html.H3(id='total-passengers-card')
        ]),
    ]),
    html.Div(style={'display': 'flex', 'padding': '0 20px 20px 20px'}, children=[
        html.Div(style={'flex': '65%', 'backgroundColor': '#393E46', 'borderRadius': '8px', 'padding': '15px', 'marginRight': '20px'}, children=[
            html.H4("Live Metro Map - Real-Time Crowd & Train Positions", style={'color': '#00ADB5'}),
            dcc.Graph(id='network-graph', style={'height': '500px'})
        ]),
        html.Div(style={'flex': '35%', 'backgroundColor': '#393E46', 'borderRadius': '8px', 'padding': '15px'}, children=[
            html.H4("Detailed Station Analytics", style={'color': '#00ADB5'}),
            html.Div(id='station-table-div', style={'maxHeight': '550px', 'overflowY': 'auto'})
        ])
    ])
])

@app.callback(
    [Output('active-trains-card', 'children'), Output('standby-trains-card', 'children'),
     Output('headway-card', 'children'), Output('status-card', 'children'),
     Output('total-passengers-card', 'children'), Output('network-graph', 'figure'),
     Output('station-table-div', 'children')],
    [Input('interval-component', 'n_intervals')]
)
def update_view(n):
    global state, info
    if n % 10 == 0:
        if info['total_passengers_waiting'] > 500 and info['active_trains_count'] < 10: action = 1
        elif info['total_passengers_waiting'] < 100 and info['active_trains_count'] > 3: action = 2
        else: action = 0
        state, reward, terminated, _, info = env.step(action)
        if terminated: state, info = env.reset()
    else:
        for train in env.trains.values(): train.update(env.time_step_seconds / 10, env.rail_network, info['current_time'])
        info = env._get_info()

    # --- THE FIX IS HERE: Define all variables before returning them ---
    active_trains_count = info['active_trains_count']
    standby_trains_count = info['depot_trains_count']
    headway_text = f"{info['current_headway_min']:.1f} min"
    status_text = info['system_status']
    total_passengers_waiting = info['total_passengers_waiting']
    status_color = '#FF6347' if status_text == 'CRITICAL' else '#FFD700' if status_text == 'ALERT' else '#32CD32'

    # --- Create Network Visualization ---
    G = env.rail_network
    pos = POSITIONS
    edge_trace = go.Scatter(x=[], y=[], line=dict(width=4, color='#666666'), hoverinfo='none', mode='lines')
    for edge in G.edges():
        if edge[0] in pos and edge[1] in pos:
            edge_trace['x'] += (pos[edge[0]][0], pos[edge[1]][0], None)
            edge_trace['y'] += (pos[edge[0]][1], pos[edge[1]][1], None)

    node_traces = []
    for station_name in STATIONS_LIST:
        passengers_waiting = info['stations'].get(station_name, {}).get('passengers_waiting', 0)
        color = '#FF6347' if passengers_waiting > 200 else '#FFD700' if passengers_waiting > 50 else '#32CD32'
        node_traces.append(go.Scatter(x=[pos[station_name][0]], y=[pos[station_name][1]], mode='markers+text',
                                      text=f"{station_name}<br>👥{passengers_waiting}", textposition="bottom center",
                                      marker=dict(size=12, color=color, line=dict(width=1, color='#EEEEEE'))))
    
    node_traces.append(go.Scatter(x=[pos["DEPOT"][0]], y=[pos["DEPOT"][1]], mode='markers+text', text=f"DEPOT<br>🚂{standby_trains_count}",
                                  textposition="top center", marker=dict(size=20, color='#00ADB5')))

    train_traces = []
    for train_id, train_data in info.get("trains", {}).items():
        if train_data['state'] != 'in_depot':
            x, y = pos.get(train_data['current_node'], (0,0))
            if train_data['state'] == 'moving' and train_data['path'] and len(train_data['path']) > 1:
                u, v = train_data['path'][0], train_data['path'][1]
                if G.has_edge(u, v):
                    edge_len = G.get_edge_data(u, v)['weight']
                    progress = train_data['distance_on_edge'] / edge_len if edge_len > 0 else 0
                    x0, y0 = pos.get(u, (0,0))
                    x1, y1 = pos.get(v, (0,0))
                    x = x0 + (x1 - x0) * progress
                    y = y0 + (y1 - y0) * progress + 0.1
            train_traces.append(go.Scatter(x=[x], y=[y], mode='text', text="🚆",
                                           textfont=dict(size=24, color='#FF6347'), hoverinfo='text', hovertext=f"Train {train_id}<br>Passengers: {len(train_data['passengers'])}"))
            
    fig = go.Figure(data=[edge_trace] + node_traces + train_traces,
                    layout=go.Layout(showlegend=False, margin=dict(b=20, l=20, r=20, t=10),
                                     xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                                     yaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[-0.5, 1]),
                                     plot_bgcolor='#393E46', paper_bgcolor='#393E46', font_color='#EEEEEE', height=500))

    # --- Assemble Station Table ---
    table_header = [html.Thead(html.Tr([html.Th("Station"), html.Th("Waiting 👥"), html.Th("Avg Wait (s)"), html.Th("Headway (min)")]))]
    sorted_stations = sorted(info.get('stations', {}).items(), key=lambda item: item[1]['passengers_waiting'], reverse=True)
    table_rows = []
    for station_name, data in sorted_stations:
        crowd_style = {'backgroundColor': 'rgba(255, 99, 71, 0.3)'} if data['passengers_waiting'] > 200 else {'backgroundColor': 'rgba(255, 215, 0, 0.2)'} if data['passengers_waiting'] > 50 else {}
        table_rows.append(html.Tr([
            html.Td(station_name), html.Td(data['passengers_waiting']),
            html.Td(f"{data['avg_wait_time_s']:.0f}"), html.Td(f"{data['avg_headway_min']:.1f}")
        ], style=crowd_style))
    station_table = html.Table(table_header + [html.Tbody(table_rows)], className='table', style={'color': '#EEEEEE'})

    return (
        active_trains_count,
        standby_trains_count,
        headway_text,
        html.Span(status_text, style={'color': status_color}),
        total_passengers_waiting,
        fig,
        station_table
    )

if __name__ == '__main__':
    app.run(debug=True)