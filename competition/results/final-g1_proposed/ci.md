| model | citizen | slice | seeds | cases | fully_correct [95%] | clean [95%] |
|---|---|---|---|---|---|---|
| Ministral-3-8B-Instruct-2512-BF16 | scripted | fresh | 1,2,3 | 100 | 0.473 [0.407, 0.540] | 0.140 [0.093, 0.190] |
| Ministral-3-8B-Instruct-2512-BF16 | scripted | fresh:seen | 1,2,3 | 36 | 0.463 [0.352, 0.574] | 0.204 [0.120, 0.296] |
| Ministral-3-8B-Instruct-2512-BF16 | scripted | fresh:unseen | 1,2,3 | 64 | 0.479 [0.396, 0.562] | 0.104 [0.057, 0.156] |
| Ministral-3-8B-Instruct-2512-BF16 | scripted | test | 1,2,3 | 150 | 0.484 [0.424, 0.542] | 0.149 [0.111, 0.191] |
| Ministral-3-8B-Instruct-2512-BF16 | scripted | test+fresh:seen | 1,2,3 | 96 | 0.438 [0.368, 0.507] | 0.177 [0.125, 0.229] |
| Ministral-3-8B-Instruct-2512-BF16 | scripted | test+fresh:unseen | 1,2,3 | 154 | 0.506 [0.450, 0.565] | 0.126 [0.091, 0.165] |
| Ministral-3-8B-Instruct-2512-BF16 | scripted | test:seen | 1,2,3 | 60 | 0.422 [0.333, 0.511] | 0.161 [0.100, 0.228] |
| Ministral-3-8B-Instruct-2512-BF16 | scripted | test:unseen | 1,2,3 | 90 | 0.526 [0.448, 0.604] | 0.141 [0.093, 0.193] |
| Ministral-3-8B-Instruct-2512-BF16 | scripted_hard | fresh | 1,2,3 | 100 | 0.400 [0.330, 0.470] | 0.097 [0.053, 0.143] |
| Ministral-3-8B-Instruct-2512-BF16 | scripted_hard | fresh:seen | 1,2,3 | 36 | 0.398 [0.296, 0.509] | 0.074 [0.009, 0.157] |
| Ministral-3-8B-Instruct-2512-BF16 | scripted_hard | fresh:unseen | 1,2,3 | 64 | 0.401 [0.307, 0.495] | 0.109 [0.057, 0.172] |
| Ministral-3-8B-Instruct-2512-BF16 | scripted_hard | test | 1,2,3 | 150 | 0.422 [0.364, 0.480] | 0.080 [0.051, 0.113] |
| Ministral-3-8B-Instruct-2512-BF16 | scripted_hard | test+fresh:seen | 1,2,3 | 96 | 0.365 [0.295, 0.434] | 0.083 [0.042, 0.128] |
| Ministral-3-8B-Instruct-2512-BF16 | scripted_hard | test+fresh:unseen | 1,2,3 | 154 | 0.444 [0.385, 0.500] | 0.089 [0.058, 0.121] |
| Ministral-3-8B-Instruct-2512-BF16 | scripted_hard | test:seen | 1,2,3 | 60 | 0.344 [0.256, 0.433] | 0.089 [0.039, 0.144] |
| Ministral-3-8B-Instruct-2512-BF16 | scripted_hard | test:unseen | 1,2,3 | 90 | 0.474 [0.400, 0.544] | 0.074 [0.041, 0.111] |
| checkpoint-100-merged | scripted | fresh | 1,2,3 | 100 | 0.760 [0.690, 0.827] | 0.713 [0.637, 0.787] |
| checkpoint-100-merged | scripted | fresh:seen | 1,2,3 | 36 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| checkpoint-100-merged | scripted | fresh:unseen | 1,2,3 | 64 | 0.625 [0.531, 0.714] | 0.552 [0.453, 0.646] |
| checkpoint-100-merged | scripted | test | 1,2,3 | 150 | 0.784 [0.729, 0.838] | 0.776 [0.718, 0.829] |
| checkpoint-100-merged | scripted | test+fresh:seen | 1,2,3 | 96 | 0.993 [0.983, 1.000] | 0.993 [0.983, 1.000] |
| checkpoint-100-merged | scripted | test+fresh:unseen | 1,2,3 | 154 | 0.639 [0.578, 0.697] | 0.600 [0.537, 0.660] |
| checkpoint-100-merged | scripted | test:seen | 1,2,3 | 60 | 0.989 [0.972, 1.000] | 0.989 [0.972, 1.000] |
| checkpoint-100-merged | scripted | test:unseen | 1,2,3 | 90 | 0.648 [0.567, 0.726] | 0.633 [0.552, 0.711] |
| checkpoint-100-merged | scripted_hard | fresh | 1,2,3 | 100 | 0.747 [0.670, 0.817] | 0.640 [0.557, 0.717] |
| checkpoint-100-merged | scripted_hard | fresh:seen | 1,2,3 | 36 | 0.898 [0.796, 0.981] | 0.815 [0.694, 0.926] |
| checkpoint-100-merged | scripted_hard | fresh:unseen | 1,2,3 | 64 | 0.661 [0.562, 0.755] | 0.542 [0.443, 0.641] |
| checkpoint-100-merged | scripted_hard | test | 1,2,3 | 150 | 0.740 [0.680, 0.800] | 0.687 [0.620, 0.751] |
| checkpoint-100-merged | scripted_hard | test+fresh:seen | 1,2,3 | 96 | 0.906 [0.851, 0.955] | 0.847 [0.778, 0.906] |
| checkpoint-100-merged | scripted_hard | test+fresh:unseen | 1,2,3 | 154 | 0.641 [0.576, 0.701] | 0.556 [0.489, 0.621] |
| checkpoint-100-merged | scripted_hard | test:seen | 1,2,3 | 60 | 0.911 [0.844, 0.967] | 0.867 [0.783, 0.939] |
| checkpoint-100-merged | scripted_hard | test:unseen | 1,2,3 | 90 | 0.626 [0.541, 0.707] | 0.567 [0.478, 0.652] |

| a | b | citizen | slice | cases | metric | a | b | a - b [95%] | p |
|---|---|---|---|---|---|---|---|---|---|
| checkpoint-100-merged | Ministral-3-8B-Instruct-2512-BF16 | scripted | fresh | 100 | fully_correct | 0.760 | 0.473 | +0.287 [+0.197, +0.377] | 0.0001 |
| checkpoint-100-merged | Ministral-3-8B-Instruct-2512-BF16 | scripted | fresh | 100 | clean | 0.713 | 0.140 | +0.573 [+0.493, +0.650] | 0.0001 |
| checkpoint-100-merged | Ministral-3-8B-Instruct-2512-BF16 | scripted | fresh:seen | 36 | fully_correct | 1.000 | 0.463 | +0.537 [+0.426, +0.648] | 0.0001 |
| checkpoint-100-merged | Ministral-3-8B-Instruct-2512-BF16 | scripted | fresh:seen | 36 | clean | 1.000 | 0.204 | +0.796 [+0.704, +0.880] | 0.0001 |
| checkpoint-100-merged | Ministral-3-8B-Instruct-2512-BF16 | scripted | fresh:unseen | 64 | fully_correct | 0.625 | 0.479 | +0.146 [+0.031, +0.260] | 0.0227 |
| checkpoint-100-merged | Ministral-3-8B-Instruct-2512-BF16 | scripted | fresh:unseen | 64 | clean | 0.552 | 0.104 | +0.448 [+0.349, +0.547] | 0.0001 |
| checkpoint-100-merged | Ministral-3-8B-Instruct-2512-BF16 | scripted | test | 150 | fully_correct | 0.784 | 0.484 | +0.300 [+0.216, +0.384] | 0.0001 |
| checkpoint-100-merged | Ministral-3-8B-Instruct-2512-BF16 | scripted | test | 150 | clean | 0.776 | 0.149 | +0.627 [+0.556, +0.693] | 0.0001 |
| checkpoint-100-merged | Ministral-3-8B-Instruct-2512-BF16 | scripted | test+fresh:seen | 96 | fully_correct | 0.993 | 0.438 | +0.556 [+0.486, +0.625] | 0.0001 |
| checkpoint-100-merged | Ministral-3-8B-Instruct-2512-BF16 | scripted | test+fresh:seen | 96 | clean | 0.993 | 0.177 | +0.816 [+0.760, +0.868] | 0.0001 |
| checkpoint-100-merged | Ministral-3-8B-Instruct-2512-BF16 | scripted | test+fresh:unseen | 154 | fully_correct | 0.639 | 0.506 | +0.132 [+0.050, +0.212] | 0.0036 |
| checkpoint-100-merged | Ministral-3-8B-Instruct-2512-BF16 | scripted | test+fresh:unseen | 154 | clean | 0.600 | 0.126 | +0.474 [+0.403, +0.543] | 0.0001 |
| checkpoint-100-merged | Ministral-3-8B-Instruct-2512-BF16 | scripted | test:seen | 60 | fully_correct | 0.989 | 0.422 | +0.567 [+0.478, +0.656] | 0.0001 |
| checkpoint-100-merged | Ministral-3-8B-Instruct-2512-BF16 | scripted | test:seen | 60 | clean | 0.989 | 0.161 | +0.828 [+0.761, +0.894] | 0.0001 |
| checkpoint-100-merged | Ministral-3-8B-Instruct-2512-BF16 | scripted | test:unseen | 90 | fully_correct | 0.648 | 0.526 | +0.122 [+0.007, +0.233] | 0.0430 |
| checkpoint-100-merged | Ministral-3-8B-Instruct-2512-BF16 | scripted | test:unseen | 90 | clean | 0.633 | 0.141 | +0.493 [+0.393, +0.589] | 0.0001 |
| checkpoint-100-merged | Ministral-3-8B-Instruct-2512-BF16 | scripted_hard | fresh | 100 | fully_correct | 0.747 | 0.400 | +0.347 [+0.250, +0.443] | 0.0001 |
| checkpoint-100-merged | Ministral-3-8B-Instruct-2512-BF16 | scripted_hard | fresh | 100 | clean | 0.640 | 0.097 | +0.543 [+0.453, +0.630] | 0.0001 |
| checkpoint-100-merged | Ministral-3-8B-Instruct-2512-BF16 | scripted_hard | fresh:seen | 36 | fully_correct | 0.898 | 0.398 | +0.500 [+0.352, +0.639] | 0.0001 |
| checkpoint-100-merged | Ministral-3-8B-Instruct-2512-BF16 | scripted_hard | fresh:seen | 36 | clean | 0.815 | 0.074 | +0.741 [+0.602, +0.861] | 0.0001 |
| checkpoint-100-merged | Ministral-3-8B-Instruct-2512-BF16 | scripted_hard | fresh:unseen | 64 | fully_correct | 0.661 | 0.401 | +0.260 [+0.135, +0.380] | 0.0004 |
| checkpoint-100-merged | Ministral-3-8B-Instruct-2512-BF16 | scripted_hard | fresh:unseen | 64 | clean | 0.542 | 0.109 | +0.432 [+0.328, +0.542] | 0.0001 |
| checkpoint-100-merged | Ministral-3-8B-Instruct-2512-BF16 | scripted_hard | test | 150 | fully_correct | 0.740 | 0.422 | +0.318 [+0.236, +0.400] | 0.0001 |
| checkpoint-100-merged | Ministral-3-8B-Instruct-2512-BF16 | scripted_hard | test | 150 | clean | 0.687 | 0.080 | +0.607 [+0.536, +0.676] | 0.0001 |
| checkpoint-100-merged | Ministral-3-8B-Instruct-2512-BF16 | scripted_hard | test+fresh:seen | 96 | fully_correct | 0.906 | 0.365 | +0.542 [+0.455, +0.625] | 0.0001 |
| checkpoint-100-merged | Ministral-3-8B-Instruct-2512-BF16 | scripted_hard | test+fresh:seen | 96 | clean | 0.847 | 0.083 | +0.764 [+0.688, +0.837] | 0.0001 |
| checkpoint-100-merged | Ministral-3-8B-Instruct-2512-BF16 | scripted_hard | test+fresh:unseen | 154 | fully_correct | 0.641 | 0.444 | +0.197 [+0.115, +0.277] | 0.0001 |
| checkpoint-100-merged | Ministral-3-8B-Instruct-2512-BF16 | scripted_hard | test+fresh:unseen | 154 | clean | 0.556 | 0.089 | +0.468 [+0.396, +0.537] | 0.0001 |
| checkpoint-100-merged | Ministral-3-8B-Instruct-2512-BF16 | scripted_hard | test:seen | 60 | fully_correct | 0.911 | 0.344 | +0.567 [+0.461, +0.667] | 0.0001 |
| checkpoint-100-merged | Ministral-3-8B-Instruct-2512-BF16 | scripted_hard | test:seen | 60 | clean | 0.867 | 0.089 | +0.778 [+0.689, +0.861] | 0.0001 |
| checkpoint-100-merged | Ministral-3-8B-Instruct-2512-BF16 | scripted_hard | test:unseen | 90 | fully_correct | 0.626 | 0.474 | +0.152 [+0.044, +0.259] | 0.0092 |
| checkpoint-100-merged | Ministral-3-8B-Instruct-2512-BF16 | scripted_hard | test:unseen | 90 | clean | 0.567 | 0.074 | +0.493 [+0.400, +0.585] | 0.0001 |
