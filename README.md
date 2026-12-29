# Deferred-Correction Guidance for Low-Nitrogen Docking of a Starship-Class Vehicle with the International Space Station

Jiaqing Wang, Shanghai Jiao Tong University

[Project page](https://panzerjagerwang.github.io/DCG-Starship-Docking/) · [Paper (PDF)](docs/paper/DCG.pdf) · [Video](https://panzerjagerwang.github.io/DCG-Starship-Docking/#video)

![Overview](docs/img/concept.jpg)

A Starship-class upper stage docks at about 200 t, and 1 m/s of velocity change costs about 290 kg of nitrogen.
Deferred-correction guidance (DCG) sets the lateral gain to the closing rate over the distance and splits the thruster dead
zones by range. The ship then corrects when it is slow and close, where the navigation is accurate.

## Install and run

Python 3.10 or newer.

```bash
git clone https://github.com/panzerjagerWang/DCG-Starship-Docking && cd DCG-Starship-Docking
pip install -r requirements.txt
./intouch.sh test -q tests
# numbers of the paper from the flight records, and its paired tests
./intouch.sh scripts/flight_numbers.py results/flights flight_numbers.json
./intouch.sh scripts/paired_stats.py results/flights results/laws/test stats.json
# fly the test flights again (hours)
bash scripts/eval_flights.sh
```

Fly DCG, or a trained policy, on one seed:

```bash
./intouch.sh eval --preset corridor --baseline --episodes 128 --seeds 101 --out dcg.json \
  --config '{"start": {"propellant": [10000, 60000]}, "pilot": {"k_lat": 0.09, "deadband": 6.0, "deadband_near": 2.0, "bearing": 2.0, "deadband_cap": 0.5}, "guidance": {"a_brake": 0.002, "v_far": 0.25, "gate": 14.0}}'
./intouch.sh eval --preset final --policy results/policies/residual_on_dcg_s40.pt --episodes 64 --seeds 101 \
  --config '{"start": {"propellant": [10000, 60000]}}' --out residual.json
```

The presets `final`, `corridor` and `approach` start 15 to 30 m, 150 to 260 m and 300 to 800 m from the port.

## Results of the paper

Success rate S in percent and mean nitrogen N of docked flights in kg on the test seeds.

| Law | S, 15 to 30 m | N | S, 150 to 260 m | N | S, 300 to 800 m | N |
|---|---|---|---|---|---|---|
| Default fixed gain | 100.0 | 250 | 100.0 | 1046 | 99.7 | 1450 |
| Tuned fixed gain | 99.5 | 171 | 99.7 | 579 | 98.7 | 917 |
| Two-level gain | 100.0 | 207 | 100.0 | 485 | 100.0 | 773 |
| ZEM/ZEV | 99.5 | 147 | 100.0 | 462 | 100.0 | 840 |
| Predictive | 99.7 | 156 | 99.5 | 547 | 99.7 | 836 |
| ZEM/ZEV, profile time | 81.8 | 153 | 46.1 | 1492 | 22.4 | 1964 |
| Residual PPO on default | 99.9 | 231 | 100.0 | 1003 | 99.6 | 1442 |
| Residual PPO on DCG | 99.9 | 144 | 99.9 | 360 | 100.0 | 718 |
| End-to-end PPO | 96.0 | 224 | 95.5 | 1001 | 79.2 | 1639 |
| DCG | 100.0 | 122 | 100.0 | 341 | 100.0 | 693 |

## Layout

| Path | Content |
|---|---|
| `rocket_intouch/` | docking task, guidance laws, contact and capture model, training and evaluation |
| `rocketsim/`, `rockets/` | the parts of the RocketSim simulator that the task uses, and the ship |
| `scripts/` | evaluation, tuning, statistics, timing and recording scripts |
| `results/flights`, `results/laws` | records of every test flight and the paired statistics |
| `results/policies`, `results/training` | trained policies and training curves |
| `results/afrl` | results on the docking benchmark of the Air Force Research Laboratory |
| `docs/test_families.md` | the statistical tests, fixed before the flights they judge |
| `docs/` | project page, paper and video |

The full simulator is at https://github.com/panzerjagerWang/RocketSim.

## Limitations

All results come from one simulator and one vehicle with assumed values for the thrusters, the nitrogen load and the cone
angle. The model omits plume loads on the station. Passive abort and free drift were not evaluated.

## Citation

```bibtex
@misc{wang2026dcg,
  title  = {Deferred-Correction Guidance for Low-Nitrogen Docking of a Starship-Class Vehicle with the International Space Station},
  author = {Wang, Jiaqing},
  year   = {2026},
  note   = {Preprint. https://panzerjagerwang.github.io/DCG-Starship-Docking/}
}
```

## License

BSD-3-Clause, see [LICENSE](LICENSE). Sources of data and images are listed in [THIRD_PARTY.md](THIRD_PARTY.md).
