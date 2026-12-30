# Data dictionary

`seismic_activity.csv` has 400 rows and 3 columns, with no missing values and no repeated rows.

| Column | Role | Type | Description |
| --- | --- | --- | --- |
| `underground_wave_energy` | Feature | Decimal | Signed component named as underground wave energy, from -10 to 10. Unit not documented. |
| `vibration_axis_variation` | Feature | Decimal | Variation of the vibration axis, from -3 to 3. Unit not documented. |
| `seismic_event_detected` | Target | Integer | `0` = no event, `1` = event (200 rows each) |

## Origin

The file comes from a classification exercise in a deep learning course and was not measured by sensors. Its rows lie on two circles around the origin:

- `vibration_axis_variation` has 100 evenly spaced values from -3 to 3 on each arc.
- `underground_wave_energy` is `±√(r² − variation²)`, with `r = 10` for "no event" and `r = 5` for "event".

`seismic-events generate` rebuilds the same rows from this formula, and a test compares them with the file.
