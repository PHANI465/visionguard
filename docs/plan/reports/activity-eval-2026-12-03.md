# Synthetic activity evaluation

Held-out recordings (1): synthetic_06.npz

Evaluated 67 windows. Anomaly profile: exam_strict.

## Heuristic

Macro-F1: 0.7110

| Activity | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| focused_work | 0.833 | 0.625 | 0.714 | 8 |
| reading | 0.750 | 0.857 | 0.800 | 7 |
| writing | 0.833 | 0.714 | 0.769 | 7 |
| talking | 0.857 | 0.857 | 0.857 | 7 |
| phone_use | 0.600 | 0.857 | 0.706 | 7 |
| looking_away | 1.000 | 0.429 | 0.600 | 7 |
| reaching | 0.500 | 1.000 | 0.667 | 3 |
| idle | 0.667 | 0.571 | 0.615 | 7 |
| absent | 0.714 | 0.714 | 0.714 | 7 |
| multiple_people | 0.625 | 0.714 | 0.667 | 7 |

Confusion matrix, with observed labels in rows and predicted labels in columns.

| Observed | focused_work | reading | writing | talking | phone_use | looking_away | reaching | idle | absent | multiple_people |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| focused_work | 5 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| reading | 1 | 6 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| writing | 0 | 2 | 5 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| talking | 0 | 0 | 1 | 6 | 0 | 0 | 0 | 0 | 0 | 0 |
| phone_use | 0 | 0 | 0 | 1 | 6 | 0 | 0 | 0 | 0 | 0 |
| looking_away | 0 | 0 | 0 | 0 | 4 | 3 | 0 | 0 | 0 | 0 |
| reaching | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 0 | 0 | 0 |
| idle | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 4 | 0 | 0 |
| absent | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 5 | 0 |
| multiple_people | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 5 |

Frame-level anomaly ROC AUC: 0.8586

## GRU

Macro-F1: 0.9867

| Activity | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| focused_work | 1.000 | 0.875 | 0.933 | 8 |
| reading | 0.875 | 1.000 | 0.933 | 7 |
| writing | 1.000 | 1.000 | 1.000 | 7 |
| talking | 1.000 | 1.000 | 1.000 | 7 |
| phone_use | 1.000 | 1.000 | 1.000 | 7 |
| looking_away | 1.000 | 1.000 | 1.000 | 7 |
| reaching | 1.000 | 1.000 | 1.000 | 3 |
| idle | 1.000 | 1.000 | 1.000 | 7 |
| absent | 1.000 | 1.000 | 1.000 | 7 |
| multiple_people | 1.000 | 1.000 | 1.000 | 7 |

Confusion matrix, with observed labels in rows and predicted labels in columns.

| Observed | focused_work | reading | writing | talking | phone_use | looking_away | reaching | idle | absent | multiple_people |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| focused_work | 7 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| reading | 0 | 7 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| writing | 0 | 0 | 7 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| talking | 0 | 0 | 0 | 7 | 0 | 0 | 0 | 0 | 0 | 0 |
| phone_use | 0 | 0 | 0 | 0 | 7 | 0 | 0 | 0 | 0 | 0 |
| looking_away | 0 | 0 | 0 | 0 | 0 | 7 | 0 | 0 | 0 | 0 |
| reaching | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 0 | 0 | 0 |
| idle | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 7 | 0 | 0 |
| absent | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 7 | 0 |
| multiple_people | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 7 |

Frame-level anomaly ROC AUC: 0.8610

## Hybrid

Macro-F1: 0.8403

| Activity | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| focused_work | 1.000 | 0.625 | 0.769 | 8 |
| reading | 1.000 | 1.000 | 1.000 | 7 |
| writing | 1.000 | 1.000 | 1.000 | 7 |
| talking | 1.000 | 1.000 | 1.000 | 7 |
| phone_use | 0.636 | 1.000 | 0.778 | 7 |
| looking_away | 1.000 | 0.429 | 0.600 | 7 |
| reaching | 1.000 | 1.000 | 1.000 | 3 |
| idle | 0.778 | 1.000 | 0.875 | 7 |
| absent | 0.714 | 0.714 | 0.714 | 7 |
| multiple_people | 0.625 | 0.714 | 0.667 | 7 |

Confusion matrix, with observed labels in rows and predicted labels in columns.

| Observed | focused_work | reading | writing | talking | phone_use | looking_away | reaching | idle | absent | multiple_people |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| focused_work | 5 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 |
| reading | 0 | 7 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| writing | 0 | 0 | 7 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| talking | 0 | 0 | 0 | 7 | 0 | 0 | 0 | 0 | 0 | 0 |
| phone_use | 0 | 0 | 0 | 0 | 7 | 0 | 0 | 0 | 0 | 0 |
| looking_away | 0 | 0 | 0 | 0 | 4 | 3 | 0 | 0 | 0 | 0 |
| reaching | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 0 | 0 | 0 |
| idle | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 7 | 0 | 0 |
| absent | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 5 | 0 |
| multiple_people | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 5 |

Frame-level anomaly ROC AUC: 0.8610
