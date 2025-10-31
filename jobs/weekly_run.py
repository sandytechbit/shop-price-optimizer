from __future__ import annotations

import time
import schedule

from shop_price_optimizer.sandbox import run_scenario


def weekly_task() -> None:
	 _, kpis = run_scenario(method="elasticity", num_bands=5, band_width=0.1, stock_multiplier=1.0)
	 print(f"Weekly optimization done. Total GM: {kpis['total_gm']:.2f}")


def main() -> None:
	 schedule.every().monday.at("06:00").do(weekly_task)
	 print("Weekly job scheduled: Mondays at 06:00")
	 while True:
		 schedule.run_pending()
		 time.sleep(1)


if __name__ == "__main__":
	 main()


