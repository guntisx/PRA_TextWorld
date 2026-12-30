# PRA-Field 0.1 — TextWorld research pilot

## Research question
Can a persistent, coordinate-queryable field fitted to partial observations be a useful substrate for situated intelligence? This is a deliberately modest NeRF-inspired first implementation of the Persistent Reality Architecture (PRA) concept. It is not a full NeRF, a continuous 4D physical simulator, or an end-to-end trained reinforcement-learning system.
  ![From TextWorld to a persistent reality field](./TextWorldPRA.svg)

## Run the experiment
Requires Python 3.12 (tested on Linux), TextWorld 1.8.0, and a working TextWorld game compiler. On other platforms consult the TextWorld installation instructions. From the extracted directory:

```sh
python -m pip install -r requirements.txt
python pra_textworld.py --self-test
python reproduce_pra_textworld.py --group evaluation
python reproduce_pra_textworld.py --group all
```

The reproduction script calls TextWorld's official `tw-make` generator with explicit seeds and skill settings, then invokes the agent. A full generation run can take several minutes. It does not include game binaries or require a private dataset. `--games-dir` can reuse previously generated games, and `--tw-make` can identify the executable directly. It does not overwrite existing game files. Use `--group capacity_evaluation` for the limited-inventory configuration. Results are saved under `reproduced_results/` by default.

Single game:

```sh
tw-make tw-cooking --recipe 2 --take 2 --go 9 --cook --cut --open --seed 62 --output game.z8 --format z8
python pra_textworld.py game.z8 --verbose --output run.json
```

## Architecture
* `Field` represents a coordinate-queryable sparse grid of trainable scalar logits. A local bilinear hat basis plus sigmoid gives a simple neural field. Fitting is 24 analytical gradient steps on soft-label binary cross-entropy for each observed channel. Unobserved coordinates remain at probability 0.5. This is a per-world optimization, not a general learned model of physical dynamics. Sparse per-coefficient version histories support prior-time queries. Time here is logical observation version, not physical continuous time.
* `Agent.assimilate` interprets ordinary TextWorld visible room and inventory descriptions as masked constraints, anchors them at the current agent coordinate and updates the relevant field channels. A last-observed room text is retained for later binding of newly named goal entities. Room identity, directions, container mentions, item mentions and the recipe parser are lexical/hand-engineered. The agent requests no hidden facts, admissible commands, templates or walkthrough. It receives description and inventory text after each command, equivalent to look/inventory information, but does not spend extra commands querying these. Max score is requested for reporting only. Raw scores, not official handicap-adjusted competition scores, are reported.
* `Field.relax` propagates a future goal potential backward over observed directional channels. Reachable unobserved frontier cells supply lower-value exploration targets. Plans are hypothetical and do not write into factual memory. As each actual command returns feedback the field is updated and navigation replans. The prototype uses an explicitly designed cooking action schema and an inventory-staging strategy, not learned action syntax or goal decomposition.
  ![Illustration of goal-potential propagation](./FieldRelaxation.svg)

## Results — real TextWorld runs

| Group | Seeds | Wins | Raw score | Mean commands |
|---|---|---:|---:|---:|
| Development, 1–2 ingredients, 6–12 rooms | 41, 51–58 | 9/9 | 63/63 | 19.2 |
| Evaluation, 1–3 ingredients, 6–12 rooms | 61–66 | 6/6 | 54/54 | 30.8 |
| Capacity development, 3 ingredients, 12 rooms, test recipe split | 71–73 | 3/3 | 33/33 | 40.0 |
| Capacity evaluation, 3 ingredients, 12 rooms, test recipe split | 74–76 | 3/3 | 33/33 | 45.3 |
| Evaluation target-location recall removed | 61–66 | 1/6 | 20/54 | 25.7 |
| Evaluation direct-assignment (no gradient fitting) | 61–66 | 6/6 | 54/54 | 30.8 |

Development initially failed on four games because containers could hide items without being described as closed. The lexical adapter was modified to probe containers. Three later limited-inventory development games initially failed when taking a knife; explicit ingredient staging resolved this. The additional evaluation seeds were generated after each applicable fix. This is a small, selected pilot, not the original 2019 hidden test set, not a challenge leaderboard submission, and not a statistical demonstration of superiority.

**Important negative result:** the direct-assignment baseline replaces gradient fitting with assigning logits directly from observed labels; its action traces on the six evaluation games are identical to the fitted field. Target recall is necessary for this agent but the current task does not demonstrate a benefit unique to neural field optimization. Removing target recall is an intentionally weak ablation: navigation memory still exists and the agent cannot recall targets in visited cells. It is not a fair competitor AI.

Kernel tests check masked observation fitting, unseen uncertainty, temporal readout, goal-field relaxation and the isolation of imagined paths from factual memory. JSON files contain each run's action trace, score, field readout, fitting losses and navigation plans.

## Next architectural milestone
Replace independent per-voxel observations by a learned shared spatiotemporal consistency operator. Train it across environments to infer *unobserved* states from incomplete and conflicting projections, preserving identity over time and transferring learned action-conditioned transformations. Evaluate on noisy/occluded observations, unannounced location changes and goal switches; use equivalent discrete memory, sequence models and graph methods as baselines with equal observation budgets. A genuine gain must arise from the field's jointly learned latent structure, not the handcrafted recipe policy or a larger data budget.

## Intellectual context
* Barzdins et al., **RDF* Graph Database as Interlingua for the TextWorld Challenge**, IEEE CoG 2019, DOI 10.1109/CIG.2019.8848012, https://ieee-cog.org/2019/papers/paper_223.pdf
* Mildenhall et al., **NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis**, 2020, https://arxiv.org/abs/2003.08934
* Pumarola et al., **D-NeRF: Neural Radiance Fields for Dynamic Scenes**, CVPR 2021, https://arxiv.org/abs/2011.13961
* TextWorld generation documentation: https://textworld.readthedocs.io/en/stable/tw-make.html
