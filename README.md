# Invented Speech: An Experiment in Emergent Acoustic Communication Between Agents

*Myles Barney, BYU CS401R Fall 2026*

### Project Introduction

We propose an experiment which investigates emergent communication between agents through a continuous acoustic channel. We train two agents, a speaker and a listener. The speaker sees a target object and the listener sees four candidate objects and must identify the speaker's target object. The speaker must produce a short sound using a simple formant synthesizer and communicate the correct object to the listener. We ask the question: can agents learn to communicate meaning through sound and what structure emerges in their signals? We find this question compelling because it provides a controlled setting where we can study how sounds acquire meaning, whether reusable communication patterns emerge without a predefined vocabulary, and how agents solve complex linguistic tasks when provided with limited capabilities. 

## Training objectives

**Notation.** In each game the speaker $\pi_\theta$ sees a target object (the state) $s$ and emits a message (the action) $a = (a_1, \dots, a_L)$ of $L$ tokens, one at a time. The listener $\phi$ hears the synthesized audio of $a$, sees $K$ candidate objects $C$ (the target plus $K-1$ distractors), and assigns them probabilities $p_\phi(c \mid a, C)$; $c^\ast$ is the target. Each training step plays a batch of $B$ games.

**Reward.** Either correctness of the listener's choice (`reward: accuracy`, the default) or the log-probability it gives the target (`reward: logprob`):

$$
r = \mathbb{1}\left[\arg\max_{c \in C} p_\phi(c \mid a, C) = c^\ast\right]
\qquad\text{or}\qquad
r = \log p_\phi(c^\ast \mid a, C).
$$

**Base speaker loss** (REINFORCE with a running-mean baseline $\bar r$ and an entropy bonus):

$$
\mathcal{L}_{\text{speaker}}(\theta) = -\frac{1}{B}\sum_{b=1}^{B} \left(r_b - \bar r\right) \sum_{t=1}^{L} \log \pi_\theta\!\left(a_{b,t} \mid s_b, a_{b,<t}\right)
\;-\; \eta\,\frac{1}{BL}\sum_{b=1}^{B}\sum_{t=1}^{L} \mathcal{H}\!\left[\pi_\theta(\cdot \mid s_b, a_{b,<t})\right]
$$

After each step the baseline is updated as $\bar r \leftarrow \beta\,\bar r + (1-\beta)\,\frac{1}{B}\sum_b r_b$, starting from $\bar r = 0$ for the accuracy reward and $\bar r = \log(1/K)$ for the log-probability reward. Defaults: $\eta = 0.01$ (`entropy_coef`), $\beta = 0.99$ (`baseline_decay`), $B = 128$, $K = 4$, $L = 3$.

**Listener loss** (cross-entropy on the target, on the same games):

$$
\mathcal{L}_{\text{listener}}(\phi) = -\frac{1}{B}\sum_{b=1}^{B} \log p_\phi\!\left(c^\ast_b \mid a_b, C_b\right)
$$

**Generalization reward (blind-spot listeners).** There are $J$ extra listeners $\psi_1, \dots, \psi_J$. Listener $\psi_j$ has a *blind spot* $U_j$: a random 20% of the training objects $X_{\text{train}}$, chosen so that every attribute value still appears in its seen set $S_j = X_{\text{train}} \setminus U_j$. The real held-out objects are never used. Each step, every $\psi_j$ plays two batches of $B'$ games:

- *familiar games* (targets and distractors from $S_j$), which train $\psi_j$:
$$
\mathcal{L}_{\text{blind}}(\psi) = -\frac{1}{J}\sum_{j=1}^{J}\frac{1}{B'}\sum_{b=1}^{B'} \log p_{\psi_j}\!\left(c^\ast_b \mid a_b, C_b\right);
$$
- *novel games* (target from $U_j$, distractors from $X_{\text{train}}$), which do **not** train $\psi_j$. The speaker is rewarded with $\psi_j$'s success, $r^{(j)}_b$, computed as above:
$$
\mathcal{L}_{\text{gen}}(\theta) = -\frac{\lambda}{J}\sum_{j=1}^{J}\frac{1}{B'}\sum_{b=1}^{B'} \left(r^{(j)}_b - \bar r_{\text{gen}}\right) \sum_{t=1}^{L} \log \pi_\theta\!\left(a^{(j)}_{b,t} \mid s^{(j)}_b, a^{(j)}_{b,<t}\right)
$$

$\bar r_{\text{gen}}$ is a separate running-mean baseline over all novel-game rewards, with the same update rule. Every $R$ steps the blind-spot listeners are re-initialized and their blind spots redrawn. The speaker minimizes

$$
\mathcal{L}_{\text{speaker}}(\theta) + \mathcal{L}_{\text{gen}}(\theta),
$$

which in expectation maximizes $\;\mathbb{E}[r] + \frac{\lambda}{J}\sum_j \mathbb{E}\big[r^{(j)}\big] + \eta\,\mathcal{H}$. Defaults (`configs/generalize.yaml`): $J = 2$ (`blind_listeners`), $|U_j| = 0.2\,|X_{\text{train}}|$ (`blind_fraction`), $\lambda = 0.5$ (`blind_weight`), $B' = 64$ (`blind_batch_size`), $R = 1000$ (`blind_redraw_every`). With $J = 0$ (all other configs), $\mathcal{L}_{\text{gen}}$ is absent and training is unchanged.

## Research Log

### 11.16.26
Initialized project and implemented first iteration of REINFORCE training for Speaker and Listener agents. Trained first agents. 

Following evaluation, we found that the trained speaker and listener were able to achieve near perfect communication for objects in training, but on held out combinations the performance never improved during training. This indicated a need to adjust training parameters.
![training and evaluation curves](img/split.png)

### 11.18.26

Made changes to REINFORCE hyperparameters to encourage exploration. The changes weren't sufficient to push the speaker to create a generalizable language. Therefore, the reward itself was modified. A generalization reward was added by incorporating 'blind spot listeners', which never see 20% of the training objects. At each step, alongside the main game, each blind spot listener plays its own games whose target comes from its blind spot, and the speaker is rewarded when the listener still picks it out. The speaker then minimizes $\mathcal{L}_{\text{speaker}} + \mathcal{L}_{\text{gen}}$ (see [Training objectives](#training-objectives)), i.e. it maximizes the usual reward plus $\lambda/J$ times the blind spot listeners' success in these novel games. Unfortunately, this reward was insufficient to increase scores on novel objects. Therefore, this generalization reward increases compositional structure (posdis doubles) without improving generalization, and the remaining failure is in producing messages for new objects. 

### 11.19.26
To approach the problem of generalization, we turned to approaches from past researchers. Ren et al. (2020), "*Compositional Languages Emerge in a Neural Iterated Learning Model*", shows that distinct, composed languages arise in *iteratative* settings. Based on this finding, we introduced an iterative speaker training framework, where the speaker is periodically replaced by a new speaker. The new speaker learns the language by imitating the old speaker on a portion of the training objects (we choose 60%). It is then evaluated on how well it can guess the messages for the other 40% of objects. Across generations of speakers, this indirectly pressures the creation of a language that is *learnable from partial data* and *useful for communication*, because only the learnable portions survive transmission and interaction re-optimizes the inherited language. This approach encourages the speaker to create a language that is easily reproducible across speakers.

#### The First Iteration
Our initial implementation of the iterative learning framework used the same hyperparameters as previous runs, namely 5000 training steps and iteration every 1000 steps. This meant only 4 generations of speakers learned the language, and resulted in extremely high variance across seeds --- both the highest and lowest evaluation scores on held-out objects occurred in this experiment. ![Iterated training and evaluation curve](img/iterated_training.png)

#### The Second Iteration
We extended iterative learning to 10000 training steps with iteration every 500 steps. This resulted in 19 generations of speakers instead of the original 4. Compared with split training across 10 seeds, we found that iterative learning does the following (some of which are good and some of which aren't necessarily good):
1. Iterated learning makes languages more structured. Topsim and bosdis improve over 8-9/10 seeds with small $p$-values.
2. Iterated learning improves generalization. Held-out accuracy rises by around 0.10 for 8/10 seeds, with statistically significant improvement on the minimal-pair test. 
3. Iterated learning makes outcomes more consistent across seeds. The spread on held-out performance halves (with standard deviation of 0.065 vs 0.118 for split). There are no failed seeds, unlike split which has two failed seeds.
4. The languages it produces are smaller. In some seeds, shape is dropped entirely and over generations the share of untaught messages a speaker reproduces rose in 8 out of 10 seeds. This is aligned with the iterated learning paradigm, as transmission pressure favors languages that are simpler.
5. Iterated learning still lags substantially behind the ceiling. With 0.73 compared to 0.94 for held-out objects, there is still significant room for improvement.

### 11.22.2026
### 12.01.2026
Re-ran every condition with 10 seeds, and added three that hadn't been run fully: a **log-prob reward** (the speaker is rewarded with the listener's log-probability of the target instead of 0/1), **more exploration** (5× entropy bonus), and **listener resets** (the listener is re-initialised every 1,000 steps). We also added a **10,000-step baseline** to check whether iterated learning only helped because it trained twice as long.

| condition | train acc | held-out acc | minimal pairs | topsim | distinct msgs |
|---|---|---|---|---|---|
| baseline (split) | 0.91 | 0.63 | 0.49 | 0.29 | 21 |
| baseline, 10k steps | 0.93 | 0.65 | 0.52 | 0.29 | 24 |
| log-prob reward | 0.79 | 0.62 | 0.46 | 0.31 | 11 |
| 5× exploration | 0.97 | 0.66 | 0.54 | 0.26 | 36 |
| listener resets | 0.87 | 0.64 | 0.46 | 0.32 | 14 |
| blind-spot reward | 0.89 | 0.68 | 0.50 | 0.33 | 15 |
| hard distractors | 0.92 | 0.55 | 0.44 | 0.23 | 19 |
| 4-token bottleneck | 0.92 | 0.61 | 0.45 | 0.33 | 18 |
| 8 candidates | 0.94 | 0.66 | 0.51 | 0.31 | 23 |
| iterated, 4 generations | 0.90 | 0.65 | 0.49 | 0.38 | 17 |
| **iterated, 19 generations** | 0.91 | **0.73** | **0.57** | **0.44** | 16 |
| designed language (ceiling) | 1.00 | 0.95 | 0.90 | 0.93 | 47 |

Means over 10 seeds. Takeaways:
1. **Training longer doesn't explain the iterated result.** The 10k-step baseline is no better than the 5k one on held-out accuracy (+0.02, 5/10 seeds) or structure (topsim +0.00).
2. **None of the reward or game changes reliably improved generalization.** No change to the reward (log-prob, blind-spot), exploration, listener resets, bottleneck or number of candidates moved held-out accuracy significantly (all $p > 0.2$, paired Wilcoxon against the baseline). Hard distractors made it worse.
3. **Changing the reward changed *how* the speaker talked, not whether it generalized.** The log-prob reward gave smaller, more position-structured languages (11 messages, posdis 0.26 vs 0.16) but worse in-training communication (0.79). Extra exploration gave the opposite, with more messages (36) and less structure. The blind-spot reward halved the spread across seeds (sd 0.06 vs 0.11) without a significant gain in the mean.
4. **Only iterated learning helps, and it needs enough generations.** With 4 generations, structure improves (topsim +0.09, 9/10 seeds, $p = 0.006$) but held-out accuracy doesn't. With 19 generations both improve (+0.10 held-out, 8/10 seeds; topsim +0.15, 9/10, $p = 0.004$).
5. **Every condition reaches roughly the same reward on training objects, but generalization ranges from 0.55 to 0.95.** The 0/1 reward can't tell a memorized language from a compositional one. That is the main lesson: the signal we can easily reward (communication success) is not the property we want (structure that transfers to new objects).
