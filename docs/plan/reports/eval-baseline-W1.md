# Pipeline evaluation (exam_strict)

**Overall activity accuracy: 62.9% (246/391)**

| Clip | Activity acc | Max level during focused_work | Error |
|---|---|---|---|
| book.mp4 | 37% (19/51) | none |  |
| focused.mp4 | 96% (91/95) | high |  |
| idle.mp4 | 23% (10/44) | none |  |
| look_away.mp4 | 29% (18/63) | none |  |
| phone.mp4 | 66% (33/50) | none |  |
| second_person.mp4 | 93% (50/54) | none |  |
| talking.mp4 | 74% (25/34) | none |  |

## Signal recall on target segments (per frame)

| Signal | Recall |
|---|---|
| book_visible | 0% (0/110) |
| gaze_off_screen | 37% (107/289) |
| person_count>=2 | 98% (192/195) |
| phone_visible | 21% (37/175) |

## False-positive rate on focused_work (per frame)

| Signal | FP rate |
|---|---|
| gaze_off_screen | 1% (8/1036) |
| no_pose | 0% (0/1036) |
| person_count>=2 | 1% (7/1036) |
| phone_visible | 0% (0/1036) |

## Per clip

### book.mp4
* predicted runs: 0.8s focused_work | 21.8s multiple_people | 28.8s focused_work | 34.8s idle | 43.8s focused_work
* anomalies: 20.2s low ['second_person']; 20.6s medium ['second_person']; 21.0s high ['second_person']; 52.6s low ['absent']; 53.0s medium ['absent']

### focused.mp4
* predicted runs: 0.8s focused_work | 21.8s idle | 25.8s focused_work
* anomalies: 84.4s low []; 84.6s medium []; 85.0s high []; 88.4s high []; 92.2s medium []; 94.0s medium []; 94.2s high []

### idle.mp4
* predicted runs: 0.8s focused_work | 12.8s idle | 22.8s focused_work | 26.8s reaching | 35.8s focused_work | 42.8s idle | 43.8s writing | 49.8s focused_work
* anomalies: 28.0s low ['absent']; 28.4s medium ['absent']

### look_away.mp4
* predicted runs: 0.8s focused_work | 7.8s talking | 10.8s looking_away | 16.8s focused_work | 19.8s looking_away | 20.8s focused_work | 45.8s idle | 55.8s looking_away | 60.8s focused_work | 62.8s looking_away | 64.8s focused_work
* anomalies: none

### phone.mp4
* predicted runs: 0.8s focused_work | 43.8s phone_use | 53.8s focused_work
* anomalies: 41.6s low ['phone_in_hand']; 42.0s medium ['phone_in_hand']; 42.6s high ['phone_detected', 'phone_in_hand']

### second_person.mp4
* predicted runs: 0.8s focused_work | 26.8s multiple_people | 40.8s focused_work
* anomalies: 24.8s low ['second_person']; 25.2s medium ['second_person']; 25.6s high ['second_person']

### talking.mp4
* predicted runs: 0.8s talking | 1.8s focused_work | 8.8s multiple_people
* anomalies: 7.4s low ['second_person']; 7.8s medium ['second_person']; 8.2s high ['second_person', 'absent']; 19.4s high ['second_person', 'second_screen_visible']

