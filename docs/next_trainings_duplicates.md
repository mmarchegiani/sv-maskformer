# Next trainings: reducing duplicate vertices (fake rate)

Plan written on 2026-12-18. It lists the trainings to run next, in priority order, and explains the new
"IoU task" that one of them needs.

## The problem

The model has a high fake rate, and a large part of it comes from **duplicates**: two or more queries predict the
same true vertex (their track masks share most of their tracks). Only one of them can be matched to the vertex, so
the others are counted as fakes.

Nothing in the model forbids duplicates. During training the Hungarian matching gives each true vertex to exactly
one query, and every other query is told to predict the null class. A duplicate is therefore discouraged only by
the null term of the classification loss, which is small: `null_weight` × `object_ce` = 0.1 × 0.5 in the original
config, against 12 + 8 for the mask losses. The mask loss itself is applied to matched queries only, so a
duplicate's mask is never penalised.

The study of 2026-11-17 on `job_13781321` showed the size of the effect: the null class rejected only about 36% of
the unmatched queries, and about 11.3 of the 12 queries were used in every event, for 2.7 true vertices on average.

Two changes were already made in response, and are the starting point here:

| config | change |
|---|---|
| `gv_tracks_mixed_ttbar_dynamic_queries_null0p3.yaml` | `null_weight` 0.1 → 0.3, seed `max_pos_weight` 1000 → 10 |
| `gv_tracks_mixed_ttbar_dynamic_queries_null0p3_q8.yaml` | the same with at most 8 queries instead of 12 |

## Rules for all trainings below

- **Reference:** `configs/sv/gv_tracks_mixed_ttbar_dynamic_queries_null0p3.yaml`. If the `_q8` run turned out
  better, use that one as the reference instead, and say so in the config header.
- **One change per training.** Copy the reference config, change one thing, give it a new `name:`, describe the
  change in the header comment, and add a row to the table in `configs/sv/README.md`.
- **Same test set** for every run (the test split of `TTbar_mixed_FH_DL_tracks_GenVertex_50k`).
- Submit with:

  ```bash
  condor_submit jobs/train_sv_condor.sub config=configs/sv/<config>.yaml name=<name>
  ```

  The job trains, evaluates the best checkpoint and publishes the plots. Check the `STATUS` file of the run folder.

## What to compare

For each run, read from `summary.txt` / `metrics.json` of the evaluation:

1. vertex-finding efficiency and fake rate at the working point;
2. the same two numbers after duplicate removal (the `dedup/` section, overlap 0.5);
3. the fake rate versus efficiency curve (score scan).

The difference between the fake rate in (1) and in (2) is the contribution of the duplicates. **A training is a
success if (1) moves towards (2) without losing efficiency**, i.e. the model removes its own duplicates and the
post-processing step is no longer needed. Use `compare_sv_evaluations.py` to put the runs side by side.

## Step 0: checks without training

Do these on the existing prediction file of the reference run before submitting anything. They take little time
and tell us which training matters most.

- **Queries per event versus true vertices per event.** If there are still many more valid queries than vertices,
  the seeding is producing the duplicates (see training D).
- **Score of the duplicates.** Take the vertices the dedup step removes and plot their score (1 − p_null). If
  they have high scores, the classifier is not rejecting them (trainings A, B, C).
- **Mask-confidence rescoring.** Replace the vertex score by
  (1 − p_null) × (mean mask probability of the tracks above 0.5) and redo the fake rate versus efficiency curve.
  This is a free approximation of what the IoU task learns. If it already improves the curve, training B is
  worth the implementation effort.

## Trainings

### A. Six decoder layers (config only, submit first)

`decoder.init_args.num_decoder_layers: 3 → 6`.

Queries learn about each other only through the self-attention between queries in each decoder layer. That is the
mechanism by which one query can notice that another one already has the vertex and switch itself off. Three
layers give little room for it; six is the usual number in DETR-type models, where duplicates are known to
increase when there are fewer layers. Expect a longer training time per epoch.

### B. IoU task (needs new code, see the next section)

Add a head that predicts the quality of each query's mask, and use
score = (1 − p_null) × predicted IoU as the vertex score.

### C. Stronger null class (config only)

`null_weight: 0.3 → 1.0` on the classification task (one run; add 0.5 if 1.0 loses efficiency).

This continues the 0.1 → 0.3 change. With weight 1.0 an unmatched query costs as much as a matched one. The risk
is a lower efficiency, because the classifier becomes more reluctant to claim a vertex: check the efficiency at
equal fake rate on the score scan, not only at the working point.

### D. Fewer duplicate seeds (config only, lower priority)

`query_init` `threshold: 0.5 → 0.7`.

With dynamic queries, every track whose seed probability passes the threshold becomes a query. The seed target is
one track per vertex (the highest-pT one), but nearby tracks of the same vertex also get a high probability, and
then several queries start from almost the same embedding. Run this only if Step 0 shows many more queries than
vertices.

### E. Combination

Once A to D are evaluated, one training with all the changes that helped.

## The IoU task

### What it is

IoU (intersection over union) measures how well a predicted track mask agrees with the true one:

    IoU = (tracks in both the predicted and the true mask) / (tracks in either of them)

It is 1 for a perfect mask and 0 for no overlap. The IoU task is a small extra network (an MLP on the query
embedding, like the classification head) that outputs one number per query between 0 and 1: the model's own
estimate of the IoU of that query's mask. It is trained as follows, after the Hungarian matching:

- **matched query:** the target is the actual IoU between its predicted mask (tracks with probability ≥ 0.5) and
  the mask of the true vertex it was matched to;
- **unmatched query:** the target is 0.

The loss is a binary cross-entropy with this soft target, with the same weight for matched and unmatched queries.
The predicted mask is detached when computing the target, so the task does not change the masks: it only learns to
judge them. The matching cost is left unchanged.

At inference the vertex score becomes

    score = (1 − p_null) × predicted IoU

and this score is used for the score cut and for ordering the vertices.

### Why it helps

Today the vertex score comes from the classification head alone, and that head is not told anything about the
quality of the mask. An example with three queries:

| query | what it predicts | class target | IoU target |
|---|---|---|---|
| A | vertex V, all 5 tracks correct | B hadron | 1.0 |
| B | vertex V again, 3 correct tracks + 2 wrong ones | null | 0 |
| C | vertex W, but only 2 of its 5 tracks + 3 wrong ones | B hadron | 0.25 |

- **Query C** is matched, so the classifier is trained to give it a high vertex probability, the same as query A.
  But its mask fails the matching criterion of the evaluation (recall and purity ≥ 0.5), so it is counted as a
  fake with a high score, and no score cut can remove it. The IoU target of 0.25 gives it a low score. This is
  information the classification head never receives.
- **Query B** is the duplicate. The Hungarian matching gives V to the query with the lowest cost, which is
  dominated by the mask terms, so the copy with the worse mask is the one left unmatched. Its class target is
  already null, but that term is down-weighted by `null_weight`. The IoU target of 0 repeats the message at full
  weight, through a head whose only job is this one.
- **Ordering.** When two copies survive, the one with the better mask now has the higher score, so a score cut or
  the dedup step keeps the right one.

What to expect: a lower fake rate at the same efficiency, mostly from a better ranking of the vertices. The IoU
task does not by itself guarantee unique predictions. A query still has to learn through self-attention that
another query has the same vertex, which is why training A is run alongside it.

### Implementation notes

- A new task class in `src/maskformer/models/tasks.py` (hepattn stays unmodified, as for the other overrides).
  It reads the query embedding, and in its loss it needs the mask logits and the mask targets. As in
  `RowwiseObjectHitMaskTask.loss`, the outputs arrive already aligned with the targets, and
  `targets["particle_valid"]` marks the matched queries.
- Compute the target with `torch.no_grad()`, over valid tracks only.
- Suggested loss weight: 1.0, with `has_intermediate_loss: true`. No contribution to the matching cost.
- Write the predicted IoU to the prediction file (a new `slot_iou` field in
  `src/sv/callbacks/prediction_writer.py`) and let `plot_sv_eval.py` use the new score.
- Test it first with `gv_tracks_small.yaml` on CPU.

### Checks for the IoU run

- Predicted IoU versus true IoU for matched queries: the points should follow the diagonal.
- Distribution of the new score for matched vertices, duplicates and other fakes, compared with the old score.
- Fake rate versus efficiency with the old score and with the new one, from the same prediction file. This
  separates the gain of the new score from any change in the masks.

## Order of work

1. Step 0 checks on the reference run.
2. Submit A and C (config changes only).
3. Implement the IoU task while they run, test it on CPU, submit B.
4. D if Step 0 calls for it.
5. Compare all runs, then E.
