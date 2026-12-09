# Contact-free head-orientation estimation with a multizone ToF sensor array

Data and analysis code for a contact-free head-orientation estimator. Four VL53L5CX multizone
Time-of-Flight sensors are placed behind and beside the head of a wheelchair rider, and a stacked
LSTM network estimates roll, pitch and yaw from their 4x4 depth maps. The repository contains the
recordings used to train and test the estimator, the online tests on an omnidirectional wheelchair
against a head-mounted IMU, the distance test of the sensor, and the scripts that reproduce the
tables and figures of the paper.

> L. Baglieri, L. Tagliavini, A. Botta, L. Toccaceli, D. Matsuura, T. Kobayashi and G. Quaglia,
> "Contact-Free Head-Orientation Estimation for Hands-Free Wheelchair Control Using a Multizone
> Time-of-Flight Proximity Sensor Array and a Recurrent Neural Network", submitted to IEEE Sensors Journal.

If you use the data or the code, please cite the paper (see `CITATION.cff`).

All recordings come from one healthy subject. They contain only distances and angles.

## Quick start

```bash
git clone https://github.com/GitNzino/Head-Orientation-with-Proximity-sensors.git
cd Head-Orientation-with-Proximity-sensors
pip install -r requirements.txt
cd code
python sensitivity.py              # Table II
python val_bags.py ../data/online  # Table IV
python figs.py                     # Figs. 5 to 8, saved in figures/
```

## Folder structure

```
data/
  offline/   training, validation and test recordings (Section IV, Tables II and III)
  online/    online tests on the wheelchair (Section V, Table IV, Figs. 5 to 8)
  slider/    distance test against the mechanical slider (Section III, Table I)
code/        analysis scripts
results/     results produced by the scripts, as used in the paper
figures/     output folder of figs.py
```

## Offline data (`data/offline`)

One CSV file per recording, one row per frame sent by the microcontroller (about every 50 ms).

| Column | Content |
|---|---|
| `timestamp_ms` | microcontroller time [ms] |
| `p1_0` ... `p1_15` | Up sensor, 16 zones of the 4x4 map [mm] |
| `p2_0` ... `p2_15` | Back sensor [mm] |
| `pL_0` ... `pL_15` | Left sensor [mm] |
| `pR_0` ... `pR_15` | Right sensor [mm] |
| `roll`, `pitch`, `yaw` | reference angles from the head-mounted IMU (BNO055) [deg] |

The sensors are read one per cycle in round-robin order, so every frame carries one fresh
sensor and the latest reading of the other three. A value of 0 marks an invalid zone.
At the start of a recording some sensors are still 0 because they have not been read yet.

Each recording `name.csv` has a file `name_zero_frame.csv` with the zero frame taken in the
neutral posture at start-up. The scripts clip every distance at 300 mm and subtract the zero frame.

| Split | Files | Frames |
|---|---|---|
| training | `only_pitch`, `only_roll`, `only_yaw` (two each), `roll_pitch`, `roll_yaw`, `yaw_pitch` | 16,944 |
| validation | `random`, `random_2`, `test` (free combined motion) | 4,859 |
| testing | `test_2` (free combined motion, held out) | 1,594 |

## Online data (`data/online`)

One folder per test. `*_slow_angle_bag` is the normal velocity, `*_angle_bag` the high velocity.
The first word of the name is the rotated axis.

* `imu_data.csv`: IMU reference read by the microcontroller.
* `predicted_imu_data.csv`: estimate published online by the ToF estimator during the test.

Columns: `timestamp_ns` (ROS 2 receive time), `header.stamp.sec` and `header.stamp.nanosec`
(message time stamp, used by the scripts), `pitch`, `roll`, `yaw` [deg].
The online estimate was recorded during the tests and is not recomputed by these scripts.

## Slider test (`data/slider/slider_distance_test.csv`)

Reference distance measured with a caliper on a slider with 0.1 mm resolution, distance measured by
one VL53L5CX in 4x4 mode, under sunlight and under sunlight combined with artificial light.
The error is the reference minus the measurement. All values in mm.

## Reproducing the results

Install the packages in `requirements.txt` (Python 3.10 or newer), then run the scripts from `code/`.

| Result | Command |
|---|---|
| Table I | values in `data/slider/slider_distance_test.csv` |
| Table II | `python sensitivity.py` |
| Table III | `python bench.py lstm_zeroframe ridge_z mlp_z gru_z lstm_nodelta_z lstm_uniform_z lstm_noU_z lstm_noB_z lstm_noL_z lstm_noR_z`, then `SEED=1 python bench.py lstm_zeroframe` for the second seed of the proposed LSTM |
| Table IV | `python val_bags.py ../data/online` |
| Figs. 5 to 8 | `python figs.py` (needs `results/val_bags.json`) |

`bench.py` appends one line per run to `results/bench_results.jsonl`, with the metrics on the
validation and test sets. Table III reports the test set. The configurations whose name ends in
`_z` use the zero-frame conditioning, as all the models of Table III. The file also contains
earlier runs without this conditioning, which are not reported in the paper.
Training is stochastic: two seeds of the same model differ by up to 0.4 deg in RMSE.

`val_bags.py` writes `results/val_bags.json`. For each test it gives the delay (`lag`, s),
the correlation coefficient at that delay (`corr`) and the errors without (`raw`) and with
(`lagcomp`) delay compensation.

## License

The code in `code/` is released under the MIT License (`LICENSE`).
The data in `data/` and `results/` are released under the Creative Commons Attribution 4.0
International License (CC BY 4.0, `data/LICENSE`).

## Contact

Lorenzo Baglieri, Politecnico di Torino, lorenzo.baglieri@polito.it
