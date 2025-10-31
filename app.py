from __future__ import annotations

import os
import pandas as pd
from dotenv import load_dotenv
from dash import Dash, html, dcc, Input, Output, State, callback_context
import plotly.express as px

from shop_price_optimizer.sandbox import run_scenario


load_dotenv()


def make_app() -> Dash:
	 app = Dash(__name__)
	 app.title = "Shop Price Optimizer"

	 app.layout = html.Div([
		 html.H2("Shop Price Optimizer - What-if Sandbox"),
		 html.Div([
			 html.Div([
				 html.H4("Scenario A"),
				 dcc.Dropdown(
					 id="method-a",
					 options=[
						{"label": "Elasticity", "value": "elasticity"},
						{"label": "GBDT", "value": "gbdt"},
					 ],
					 value="elasticity",
				 ),
				 dcc.Slider(3, 9, 1, value=5, id="bands-a", marks=None, tooltip={"placement": "bottom"}),
				 dcc.Slider(0.05, 0.25, 0.01, value=0.10, id="bandwidth-a", marks=None, tooltip={"placement": "bottom"}),
				 dcc.Slider(0.5, 2.0, 0.1, value=1.0, id="stockmult-a", marks=None, tooltip={"placement": "bottom"}),
			 ], style={"width": "48%", "display": "inline-block", "verticalAlign": "top"}),
			 html.Div([
				 html.H4("Scenario B"),
				 dcc.Dropdown(
					 id="method-b",
					 options=[
						{"label": "Elasticity", "value": "elasticity"},
						{"label": "GBDT", "value": "gbdt"},
					 ],
					 value="gbdt",
				 ),
				 dcc.Slider(3, 9, 1, value=5, id="bands-b", marks=None, tooltip={"placement": "bottom"}),
				 dcc.Slider(0.05, 0.25, 0.01, value=0.12, id="bandwidth-b", marks=None, tooltip={"placement": "bottom"}),
				 dcc.Slider(0.5, 2.0, 0.1, value=1.2, id="stockmult-b", marks=None, tooltip={"placement": "bottom"}),
			 ], style={"width": "48%", "display": "inline-block", "marginLeft": "4%", "verticalAlign": "top"})
		 ]),
		 html.Button("Run Optimization", id="run-btn"),
		 html.Div(id="kpi-output"),
		 dcc.Graph(id="gm-lift"),
	 ])

	 @app.callback(
		 Output("kpi-output", "children"),
		 Output("gm-lift", "figure"),
		 Input("run-btn", "n_clicks"),
		 State("method-a", "value"), State("bands-a", "value"), State("bandwidth-a", "value"), State("stockmult-a", "value"),
		 State("method-b", "value"), State("bands-b", "value"), State("bandwidth-b", "value"), State("stockmult-b", "value"),
	 )
	 def run(n_clicks, ma, ba, bwa, sa, mb, bb, bwb, sb):
		 if not n_clicks:
			 return "Configure scenarios, then click Run.", px.scatter()
		 sel_a, kpi_a = run_scenario(method=ma, num_bands=int(ba), band_width=float(bwa), stock_multiplier=float(sa))
		 sel_b, kpi_b = run_scenario(method=mb, num_bands=int(bb), band_width=float(bwb), stock_multiplier=float(sb))
		 kpi_text = f"A GM: {kpi_a['total_gm']:.2f}, B GM: {kpi_b['total_gm']:.2f}, Lift: {(kpi_b['total_gm']-kpi_a['total_gm']):.2f}"
		 fig = px.bar(
			 pd.DataFrame({
				"Scenario": ["A", "B"],
				"Gross Margin": [kpi_a["total_gm"], kpi_b["total_gm"]],
			 }),
			 x="Scenario", y="Gross Margin", title="Gross Margin by Scenario"
		 )
		 return kpi_text, fig

	 return app


if __name__ == "__main__":
	 host = os.getenv("DASH_HOST", "127.0.0.1")
	 port = int(os.getenv("DASH_PORT", "8050"))
	 make_app().run_server(debug=True, host=host, port=port)


