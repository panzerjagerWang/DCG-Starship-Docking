# Test families

Rules: append only. A change gets a dated line below its family, written before the affected runs.
Unit: the paired flight (same test seed and environment index = same start, plant dispersions and navigation errors).
Success: first contact inside the IDSS envelope. Nitrogen: per flight, on flights that both laws completed.
Tests: exact two-sided McNemar on success (discordant counts "DCG-only : other-only"); exact two-sided sign test on
nitrogen (flights where DCG used less : more). Holm within each family. Wilson 95% intervals on success rates.
Script: `scripts/paired_stats.py` .

## Family 1: DCG against the new comparison laws at nominal conditions   (written 2026-11-19 23:30, before any test flight of these laws)

Runs:        final, corridor, approach x test seeds 101, 102, 103 x 128 flights (384 per law and set), nominal propellant
Methods:     dcg (frozen 2026-11-03), two_level, zem, mpc at the settings and dead zones chosen on validation seeds by
             `scripts/tune_laws.py` (results/laws/tune_summary.json), flown frozen
Tests:       per start set, DCG vs two_level, DCG vs zem, DCG vs mpc, on success and on nitrogen: 18 tests
Adjustment:  Holm over the 18
Expectation: the two-level gain is the strongest alternative to the continuous deferred gain. A tie in nitrogen would mean
             that deferring the corrections matters more than the shape of the gain, and the paper would say so.
             ZEM/ZEV also sets its feedback from the time-to-go; a tie there would shift the claim to the dead zones and
             the cone guarantee. A loss to the plan would mean that a planner on the same lower layers saves more.
Reported:    all 18, with counts and adjusted p, in the main table and the text

## Family 2: navigation errors three times the design level, 150 to 260 m   (written 2026-11-19 23:30, before the runs)

Runs:        corridor x seeds 101 to 103 x 128, navigation scale 3, nominal propellant
Methods:     dcg and fixed (flown 2026-11-03), two_level, zem, mpc (new)
Tests:       success, DCG vs each of fixed, two_level, zem, mpc: 4 tests, Holm over the 4
Expectation: all laws sit near the limit set by the position solution at contact; a significant loss of DCG is reported
             as a limitation

## Family 3: dead-zone factorial at nominal conditions   (written 2026-11-19 23:30, before the runs)

Runs:        final, corridor, approach x seeds 101 to 103 x 128, nominal propellant
Cells:       lateral law {fixed gain 0.04, two_level, zem, mpc, DCG gain} x zones {uniform: factor 1, ceiling 1;
             split: 6 far, 2 near, ceiling 0.5}. Each law at its chosen parameters; nothing retuned. The DCG-gain cells
             are dcg (split) and abl_far (uniform), both flown 2026-11-03.
Tests:       per law and start set, split vs uniform zones, on success and on nitrogen: 30 tests, Holm over the 30
Expectation: the split zones save nitrogen for the laws that set a velocity from the position (fixed, two-level, DCG)
             and may cost success for the acceleration laws, whose small far demands fall inside wide zones (smoke runs
             on seed 11). Every cell is reported.

## Family 4: DCG against the comparison laws flown on 2026-11-03   (tests fixed 2026-11-19 23:30, AFTER those runs)

Runs:        existing results/flights files, test seeds 101 to 103
Tests:       per start set at nominal conditions, success and nitrogen: DCG (128 per seed) vs default, vs fixed;
             DCG (64 per seed, dcg64) vs the best training seed of each learned law (rp_dcg, rp_dflt, e2e), best meaning
             the most flights docked, then the least nitrogen: 5 laws x 3 sets x 2 = 30 tests, Holm over the 30
Note:        these tests were defined after the runs. The paper reports all 30 and says nothing that depends on a
             selection among them.

## Family 5: DCG against ZEM/ZEV on the time to contact along the profile   (written 2026-11-20 01:55, before any validation or test flight of this law)

Reason:      the time-to-go of DCG, distance over the closing
             speed of the profile, is shorter than the time to contact while the profile brakes, so the ZEM/ZEV law of
             family 1, which shares it, corrects earlier than its own theory asks. This law is the stronger form.
Selection:   validation seeds 11 and 12, the validation rule below, zones {1, 3, 6}; no other parameter
             (scripts/tune_zem_profile.py, runs/tune_zem_profile)
Runs:        final, corridor, approach x seeds 101 to 103 x 128 at nominal conditions, and corridor at navigation scale 3
Tests:       DCG vs zem_profile on success and nitrogen for the three sets (6), and on success at navigation scale 3 (1):
             7 tests, Holm over the 7
Expectation: a tie or a loss in nitrogen would mean that a ZEM/ZEV law on the right time-to-go captures the saving of the
             deferred gain; the paper would then claim the dead zones and the closed-form cone guarantee, and say so.
Reported:    all 7, in the main table and the text, replacing nothing of family 1, which is reported as well

## Validation selection of the new comparators (before any test flight of them)

Seeds 11 and 12, 96 flights each (192 per cell), presets final, corridor, approach, navigation scales 0 and 1, nominal
propellant, DCG's closing profile. Dead zones are part of each setting, as they were for the tuned fixed-gain law:
default (factor 1, ceiling 1), tuned-law zones (3 far, 2 near, ceiling 0.5) or DCG zones (6 far, 2 near, ceiling 0.5).
(Changed 2026-11-19 23:20 before any validation run: the smoke run of ZEM/ZEV with DCG's zones left the cone in 29 of
32 corridor flights on seed 11, because its small far acceleration demands fall inside wide zones.) Feasible: at most two failures in every one of the six cells.
Chosen: least mean corridor nitrogen over the two navigation scales among the feasible settings.

- two_level: k_far in {0.005, 0.01, 0.02} x g_switch in {15, 30, 60} m x zones {3, 6}, k_near = 0.09.
- mpc: t_replan in {10, 30} s x zones {1, 3, 6}, 20 segments, acceleration bound 0.5 of the per-axis thrust.
- zem: zones {1, 3, 6}; the law has no free parameter (gains 6 and 4 of the standard law, t_min = c / k_max as for DCG).

If no setting of a law is feasible, the least-failure setting is taken and the paper says so.
