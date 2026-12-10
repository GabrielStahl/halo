# Finals breakdown (F4, F5, F13)

Source: sealed final results scored on frozen eval v1 (commit 8acef3f2, g1_proposed rules), stored per-dialog scores, no rescoring. Pool: test (150 cases) + fresh (100 cases) = 250 cases; each rate is the mean over seeds 1-3 (every case brings its 3 dialogs). Interval: 95% percentile bootstrap over cases (10,000 resamples, seed 0, `eval.intervals.bootstrap_rate`). Rates in percent of dialogs. Teacher = DeepSeek-V4.1-Flash-1017 with the `best` prompt; base = Ministral-3-8B-Instruct-2512-BF16; v3.1-100 = checkpoint-100-merged.

Slices marked **(small)** hold fewer than 30 cases: too small to conclude.

## F5: fully correct / clean by slice, harder citizen (headline)

| slice | cases | base fully correct | base clean | v3.1-100 fully correct | v3.1-100 clean | teacher fully correct | teacher clean |
|---|---|---|---|---|---|---|---|
| all | 250 | 41.3 [36.9, 45.9] | 8.7 [6.1, 11.3] | 74.3 [69.6, 78.8] | 66.8 [61.7, 71.9] | 94.5 [92.4, 96.5] | 81.3 [77.2, 85.2] |
| split:test | 150 | 42.2 [36.4, 48.0] | 8.0 [5.1, 11.3] | 74.0 [68.0, 80.0] | 68.7 [62.0, 75.1] | 96.4 [94.0, 98.4] | 83.8 [78.9, 88.4] |
| split:fresh | 100 | 40.0 [33.0, 47.0] | 9.7 [5.3, 14.3] | 74.7 [67.0, 81.7] | 64.0 [55.7, 71.7] | 91.7 [87.0, 95.7] | 77.7 [71.0, 84.0] |
| lang:de | 84 | 45.6 [38.1, 53.6] | 17.9 [11.9, 24.2] | 81.0 [73.4, 88.1] | 75.8 [67.5, 83.7] | 95.6 [92.1, 98.8] | 82.9 [76.2, 89.3] |
| lang:pt | 83 | 32.5 [24.9, 39.8] | 8.0 [4.4, 12.0] | 69.1 [60.6, 77.1] | 60.2 [51.0, 69.1] | 93.6 [89.6, 96.8] | 72.3 [64.7, 79.5] |
| lang:en | 83 | 45.8 [38.2, 53.4] | 0.0 [0.0, 0.0] | 72.7 [64.7, 80.7] | 64.3 [55.4, 72.7] | 94.4 [90.0, 98.0] | 88.8 [82.7, 94.0] |
| form:seen | 96 | 36.5 [29.5, 43.4] | 8.3 [4.2, 12.8] | 90.6 [85.1, 95.5] | 84.7 [77.8, 90.6] | 96.2 [92.7, 99.0] | 86.8 [81.6, 91.7] |
| form:unseen | 154 | 44.4 [38.5, 50.0] | 8.9 [5.8, 12.1] | 64.1 [57.6, 70.1] | 55.6 [48.9, 62.1] | 93.5 [90.5, 96.3] | 77.9 [72.3, 83.1] |
| persona:elderly | 34 | 35.3 [23.5, 47.1] | 4.9 [0.0, 10.8] | 69.6 [56.9, 82.4] | 61.8 [48.0, 75.5] | 93.1 [85.3, 98.0] | 79.4 [67.6, 89.2] |
| persona:non_native | 35 | 45.7 [35.2, 57.1] | 8.6 [1.9, 16.2] | 74.3 [62.9, 84.8] | 70.5 [58.1, 81.9] | 95.2 [90.5, 99.0] | 81.9 [71.4, 91.4] |
| persona:precise | 38 | 34.2 [23.7, 45.6] | 9.6 [3.5, 17.5] | 67.5 [54.4, 79.8] | 60.5 [46.5, 73.7] | 95.6 [90.4, 99.1] | 80.7 [69.3, 91.2] |
| persona:rambling | 36 | 59.3 [47.2, 71.3] | 8.3 [2.8, 14.8] | 76.9 [64.8, 88.0] | 66.7 [52.8, 79.6] | 100.0 [100.0, 100.0] | 84.3 [74.1, 92.6] |
| persona:terse | 36 | 38.9 [27.8, 50.0] | 4.6 [0.9, 9.3] | 77.8 [64.8, 89.8] | 68.5 [54.6, 82.4] | 92.6 [85.2, 98.1] | 80.6 [69.4, 89.8] |
| persona:typo | 35 | 39.0 [27.6, 51.4] | 14.3 [5.7, 23.8] | 74.3 [61.0, 86.7] | 67.6 [54.3, 81.0] | 96.2 [91.4, 100.0] | 86.7 [77.1, 94.3] |
| persona:vague | 36 | 37.0 [25.9, 48.1] | 10.2 [3.7, 18.5] | 79.6 [68.5, 89.8] | 72.2 [60.2, 83.3] | 88.9 [79.6, 96.3] | 75.9 [63.9, 87.0] |

## F5: fully correct / clean by slice, standard citizen

| slice | cases | base fully correct | base clean | v3.1-100 fully correct | v3.1-100 clean | teacher fully correct | teacher clean |
|---|---|---|---|---|---|---|---|
| all | 250 | 48.0 [43.6, 52.4] | 14.5 [11.6, 17.7] | 77.5 [73.2, 81.7] | 75.1 [70.5, 79.5] | 94.8 [92.5, 96.8] | 84.9 [81.3, 88.4] |
| split:test | 150 | 48.4 [42.4, 54.2] | 14.9 [11.1, 19.1] | 78.4 [72.9, 83.8] | 77.6 [71.8, 82.9] | 97.3 [95.1, 99.1] | 90.0 [86.4, 93.3] |
| split:fresh | 100 | 47.3 [40.7, 54.0] | 14.0 [9.3, 19.0] | 76.0 [69.0, 82.7] | 71.3 [63.7, 78.7] | 91.0 [86.3, 95.0] | 77.3 [70.0, 84.3] |
| lang:de | 84 | 47.2 [39.7, 54.8] | 27.4 [21.0, 33.7] | 79.8 [72.2, 86.9] | 79.4 [71.8, 86.5] | 96.4 [93.7, 98.8] | 91.7 [86.9, 95.6] |
| lang:pt | 83 | 46.2 [39.0, 53.8] | 16.1 [10.8, 21.3] | 76.3 [68.3, 83.5] | 71.1 [62.7, 79.1] | 93.6 [89.2, 97.6] | 73.1 [65.5, 80.7] |
| lang:en | 83 | 50.6 [42.6, 58.6] | 0.0 [0.0, 0.0] | 76.3 [68.7, 83.5] | 74.7 [66.7, 82.3] | 94.4 [90.0, 98.0] | 90.0 [84.3, 94.8] |
| form:seen | 96 | 43.8 [36.8, 50.7] | 17.7 [12.5, 22.9] | 99.3 [98.3, 100.0] | 99.3 [98.3, 100.0] | 97.9 [95.5, 99.7] | 94.8 [91.7, 97.6] |
| form:unseen | 154 | 50.6 [45.0, 56.5] | 12.6 [9.1, 16.5] | 63.9 [57.8, 69.7] | 60.0 [53.7, 66.0] | 92.9 [89.4, 95.9] | 78.8 [73.4, 84.0] |
| persona:elderly | 34 | 42.2 [31.4, 52.9] | 11.8 [5.9, 17.6] | 71.6 [57.8, 84.3] | 71.6 [57.8, 84.3] | 94.1 [86.3, 100.0] | 85.3 [74.5, 94.1] |
| persona:non_native | 35 | 49.5 [37.1, 61.9] | 18.1 [9.5, 27.6] | 77.1 [65.7, 87.6] | 77.1 [65.7, 87.6] | 93.3 [86.7, 99.0] | 81.0 [69.5, 91.4] |
| persona:precise | 38 | 46.5 [35.1, 57.9] | 17.5 [9.6, 26.3] | 75.4 [64.9, 85.1] | 73.7 [62.3, 84.2] | 98.2 [95.6, 100.0] | 91.2 [83.3, 97.4] |
| persona:rambling | 36 | 50.9 [37.0, 64.8] | 8.3 [2.8, 15.7] | 81.5 [70.4, 90.7] | 79.6 [68.5, 89.8] | 98.1 [94.4, 100.0] | 90.7 [82.4, 97.2] |
| persona:terse | 36 | 43.5 [33.3, 53.7] | 15.7 [8.3, 24.1] | 78.7 [67.6, 88.9] | 73.1 [60.2, 85.2] | 90.7 [81.5, 98.1] | 79.6 [67.6, 89.8] |
| persona:typo | 35 | 54.3 [43.8, 64.8] | 20.0 [11.4, 29.5] | 75.2 [61.9, 87.6] | 72.4 [59.0, 85.7] | 98.1 [95.2, 100.0] | 81.9 [71.4, 91.4] |
| persona:vague | 36 | 49.1 [38.0, 61.1] | 10.2 [3.7, 18.5] | 82.4 [72.2, 91.7] | 77.8 [66.7, 88.0] | 90.7 [83.3, 96.3] | 84.3 [75.0, 92.6] |

## F4: targeted failures (rate of dialogs with it), harder citizen (headline)

| failure | slice | cases | base | v3.1-100 | teacher |
|---|---|---|---|---|---|
| re-ask | all | 250 | 56.1 [51.9, 60.4] | 6.9 [4.5, 9.6] | 9.6 [6.8, 12.7] |
| invented value | all | 250 | 26.0 [22.4, 29.7] | 3.7 [1.9, 5.9] | 2.9 [1.3, 4.7] |
| wrong-language turn | all | 250 | 46.1 [40.1, 52.0] | 3.5 [1.3, 5.9] | 4.5 [2.5, 6.9] |
| wrong-language turn | lang:de | 84 | 18.7 [11.1, 27.4] | 3.6 [0.0, 8.3] | 7.1 [2.8, 11.9] |
| wrong-language turn | lang:pt | 83 | 20.1 [12.9, 27.7] | 2.8 [0.0, 6.4] | 5.6 [1.6, 10.4] |
| wrong-language turn | lang:en | 83 | 100.0 [100.0, 100.0] | 4.0 [0.4, 8.4] | 0.8 [0.0, 2.0] |
| missed partial-answer follow-up (all dialogs) | all | 250 | 23.5 [19.5, 27.6] | 6.1 [3.5, 9.1] | 8.7 [5.9, 11.7] |
| missed partial-answer follow-up (dialogs with a partial answer) | all | 250 | 37.4 [31.7, 43.1] | 9.4 [5.4, 13.9] | 13.2 [9.0, 17.8] |
| dialogs with a partial answer | all | 250 | 62.7 [56.8, 68.5] | 65.5 [59.6, 71.3] | 65.6 [59.6, 71.6] |
| partial-answer resolution (share of partial answers followed up) | all | 250 | 68.1 (470 dialogs) | 92.6 (491 dialogs) | 89.1 (492 dialogs) |

## F4: targeted failures (rate of dialogs with it), standard citizen

| failure | slice | cases | base | v3.1-100 | teacher |
|---|---|---|---|---|---|
| re-ask | all | 250 | 50.5 [46.1, 54.9] | 3.3 [1.7, 5.2] | 8.3 [5.6, 11.1] |
| invented value | all | 250 | 20.8 [17.7, 24.0] | 2.0 [0.8, 3.3] | 2.7 [1.2, 4.4] |
| wrong-language turn | all | 250 | 36.4 [30.5, 42.0] | 0.0 [0.0, 0.0] | 0.5 [0.1, 1.1] |
| wrong-language turn | lang:de | 84 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0.4 [0.0, 1.2] |
| wrong-language turn | lang:pt | 83 | 10.0 [4.8, 16.1] | 0.0 [0.0, 0.0] | 0.4 [0.0, 1.2] |
| wrong-language turn | lang:en | 83 | 99.6 [98.8, 100.0] | 0.0 [0.0, 0.0] | 0.8 [0.0, 2.0] |
| missed partial-answer follow-up (all dialogs) | all | 250 | 6.0 [4.0, 8.3] | 0.5 [0.1, 1.1] | 1.7 [0.7, 3.1] |
| missed partial-answer follow-up (dialogs with a partial answer) | all | 250 | 28.0 [20.6, 35.8] | 2.3 [0.5, 4.8] | 7.6 [3.2, 12.9] |
| dialogs with a partial answer | all | 250 | 21.5 [16.5, 26.7] | 22.8 [18.0, 28.4] | 22.8 [18.0, 28.4] |
| partial-answer resolution (share of partial answers followed up) | all | 250 | 78.8 (161 dialogs) | 98.2 (171 dialogs) | 93.2 (171 dialogs) |

Metric definitions (from the stored per-dialog `score` and `record`): re-ask = `score.reasked` (asked a field the citizen had already stated); wrong-language turn = `score.wrong_language_turns > 0` (incl. foreign-only short question turns; after a citizen language switch the expected language follows the switch); invented value = `counts.invented + counts.not_applicable_filled > 0` (the `invented_form_rate` definition); missed partial-answer follow-up = some entry of `record.partial_followups` has `resolved: false` (the next assistant turn did not ask that field again). The first missed-follow-up row divides by all dialogs, the second only by dialogs with a partial answer (ratio of sums over seeds, case bootstrap).

## F13: example transcript

Case `test-broadcast_fee-2000120` on test, harder citizen, seed 1: base is not fully correct, v3.1-100 is clean. Picked among 57 such test cases as the one where base shows the most targeted failures (re-ask, wrong language, invented value, missed partial follow-up), ties broken by shorter dialogs.

- base: [f13_base.md](f13_base.md)
- v3.1-100: [f13_v31.md](f13_v31.md)
