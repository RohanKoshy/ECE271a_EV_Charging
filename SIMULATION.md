# Simulation: our objective vs. the ACN baseline

This compares our charging objective with the Adaptive Charging Network (ACN) objective and
First-In-First-Served (FIFS) on real Caltech sessions from 2018. Every method is scored on the
same cars, true demands and wear rates. For the model itself, see [README.md](README.md).

## What was added

- **ACN objective** (`quick_charge.py`): charge as early as the limits allow, as in Lee et al.
- **Online simulation** (`online.py`, `online_mpc.py`): re-solves as cars arrive and leave.
- **Four comparison scripts**: offline and online, each for one day or a full month.
- **Final cost**: one number that combines electricity, battery wear and undelivered energy.

## Setups

**Offline:** one schedule for the whole day. The optimized methods know all arrivals and departures in advance.

| Setup | Objective | What it knows about demand |
| --- | --- | --- |
| ACN baseline | ACN | The mean only, treated as exact |
| FIFS | None (full power in arrival order) | Nothing in advance; each car charges until full |
| Day-ahead | Ours | Mean and spread |
| Hindsight optimum | Ours | The true demand (wear rates stay uncertain) |

**Online:** the scheduler only sees cars that are plugged in. It learns a car's
wear rate at plug-in, but starts with only the mean and spread of its demand. The true demand is
revealed once the car has received its mean minus two standard deviations (60% of the mean).

| Setup | Objective | Re-solves when |
| --- | --- | --- |
| ACN baseline | ACN | A car arrives or leaves |
| MPC, on arrival | Ours | A car arrives |
| MPC, on arrival + departure | Ours | A car arrives or leaves |

There is no fixed timer in these comparisons.

## Run

Put the ACN-Data download at `data/acndata_sessions.json` (not in git), then run from the repo root:

```bash
python scripts/offline_day.py --date 2018-06-05 --site-limit 60
python scripts/online_day.py --date 2018-06-05 --site-limit 60
python scripts/offline_month.py --month 2018-07 --site-limit 60
python scripts/online_month.py --month 2018-07 --site-limit 60
```

`--site-limit` is the site's maximum total power in kW. We used 160, 60 and 40. Without it, the
scripts use 30 kW from `configs/experiments/acn_compare.yaml`.

The online month is the slow one and can take about an hour. If it stops, run the same command
again to resume. After a code or config change, delete that month's `month_metrics` file first,
or the old days are reused.

Once the day and month runs exist for all three limits, build the LaTeX tables:

```bash
python scripts/month_latex.py --limits 160 60 40
```

## Outputs

Everything goes to `results/acn_compare/`, which git ignores:

- `figures/`: power over the day for each setup
- `*_day_*.csv`: cost, wear, energy delivered, peak and final cost for one day
- `*_month_metrics_*.csv`: the same numbers for every day of the month
- `*_month_summary_*.csv`: monthly averages, worst day and maximum peak
- `month_tables_<month>.tex`: tables for the paper

## Final cost

```
final cost = electricity cost + wear cost + gamma * undelivered energy (kWh)
```

Electricity cost includes the demand charge. Here `gamma = 0.267` USD/kWh, the highest energy
price, following Calafiore et al. (ECC 2025). This value is only used for scoring: our schedules
are still planned with `gamma = 5` USD/kWh. The 40 kW online ranking depends on this choice.

## Assumptions

- A car's departure time is known exactly once it plugs in.
- Mean demand is the energy the car actually received in the data (`kWhDelivered`), because almost
  no sessions include a driver request. True demand is drawn around it with a 20% spread.
- Each day runs from midnight to midnight, so charging after midnight is not counted.
- Weekday prices are used every day. The real tariff is cheaper on weekends, so weekend costs are
  too high for every method.
- Chargers are limited to 6.6 kW, and wear starts above 5 kW.

## References

- Z. J. Lee et al., "Adaptive Charging Networks: A Framework for Smart Electric Vehicle Charging", arXiv:2012.02636.
- G. C. Calafiore et al., "Robust Power Scheduling for Smart Charging of Electric Vehicles", ECC 2025.
