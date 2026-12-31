# signaling-objectives

mathematical and Selection Calculus (`TeX`-above-`SEL`) formulations for cooperative two-player signaling, information bottlenecks, cheap talk, wake-sleep distillation, and closed-world conjunctive groundedness.

## state

- pure Selection Calculus programs in [`src/models/emergent_game.sel`](../../src/models/emergent_game.sel), [`src/models/emergent_game_bpe.sel`](../../src/models/emergent_game_bpe.sel), [`src/models/menagerie_encoder.sel`](../../src/models/menagerie_encoder.sel), [`src/models/menagerie_cheap_talk.sel`](../../src/models/menagerie_cheap_talk.sel), and [`src/models/dream_bpe.sel`](../../src/models/dream_bpe.sel).
- variance-reduced coupled signaling objective and closed-world conjunctive semiring policy in [`emergent_inference/deduction_sweep.py`](../../emergent_inference/deduction_sweep.py).

## capabilities

- optimize shared-weight Speaker and Listener policies strictly from cooperative game payoffs regularized by KL divergence toward a reference prior, without label leakage or oracle hints.
- compute exact discrete-channel encoder/decoder ceilings and Crawford–Sobel biased cheap-talk equilibria in Selection Calculus.
- propagate monotone multi-hop truth assignments across open-vocabulary natural-language clause graphs for zero-shot solo transfer across arbitrary chain depths and unseen vocabularies.

## interfaces

exposes:
- `src/models/*.sel` Selection Calculus objectives compiled by `sel2metal` and mutated by [`sel_mutator.py`](../../sel_mutator.py)
- `EmergentRelationalAgent` and `train_deduction_arm` in [`emergent_inference/deduction_sweep.py`](../../emergent_inference/deduction_sweep.py)

depends on:
- [constraints.md](../constraints.md) TeX-above-SEL house rule

## invariants

### 1. clipped two-player policy gradient with schulman reverse-kl tether (`emergent_game.sel`)

```math
\begin{aligned}
r_i(\theta) &= \exp\!\left(\mathrm{clip}\!\left(\ell^{\mathrm{old}}_i - \ell_i(\theta),\, -10,\, 10\right)\right), \qquad
\mathrm{kl}_{\mathrm{tok}}(\ell_i, \ell^{\mathrm{ref}}_i) = \exp\!\left(\mathrm{clip}(\ell_i - \ell^{\mathrm{ref}}_i, -10, 10)\right) - (\ell_i - \ell^{\mathrm{ref}}_i) - 1, \\
\mathcal{L}_{\mathrm{game}}(\theta) &= \mathbb{E}_{\mathcal{D}_{\mathrm{tr}}}\!\left[\frac{1}{L}\sum_{i=0}^{L-1}\Big( m^{\mathrm{msg}}_i \big(\mathcal{L}_{\mathrm{PPO}}(r_i, A_i) + \beta\,\mathrm{kl}_{\mathrm{tok}}(\ell_i, \ell^{\mathrm{ref}}_i)\big) + m^{\mathrm{ans}}_i \mathcal{L}_{\mathrm{PPO}}(r_i, A_i) + \alpha_{\mathrm{sft}}\, m^{\mathrm{sft}}_i \ell_i \Big)\right]
\end{aligned}
```

```sel
kl_tok(nll, rnll) = exp(clip(nll - rnll, 0 - 10, 10)) - (nll - rnll) - 1
pg_surr(nll, onll, a) =
  (\r. max2(0 - r * a, 0 - clip(r, 1 - EPS, 1 + EPS) * a))
  (exp(clip(onll - nll, 0 - 10, 10)))

fit = @ E[(x, y, onll, rnll, adv, m_msg, m_ans, m_sft) ~ Dtr]
  +[i] (m_msg[i] * (pg_surr(nll[i], onll[i], adv[i]) + BETA * kl_tok(nll[i], rnll[i]))
      + m_ans[i] * pg_surr(nll[i], onll[i], adv[i])
      + ALPHA_SFT * m_sft[i] * nll[i]) / L
  where logits = net(x),
        nll[i] = xent(logits[i], y[i])
```

### 2. discrete-channel asymmetric-information signaling ceiling (`menagerie_encoder.sel`)

```math
\mathcal{J}_{\mathrm{chan}}(E, D) = \mathbb{E}_{(h, o, r) \sim \mathcal{D}_{\mathrm{tr}}}\!\left[\sum_{m=0}^{M-1} \mathrm{softmax}(E_h)_m \sum_{a=0}^{A-1} \mathrm{softmax}(D_{m, o})_a \, r_a\right], \qquad \min_{E, D}\; \bigl(1 - \mathcal{J}_{\mathrm{chan}}(E, D)\bigr)
```

```sel
trial_payoff(e_l, d_l, r) =
  E[m ~ %[m; 1.0] (0 - e_l[m])]
    (E[a ~ %[a; 1.0] (0 - d_l[m, a])] r[a])

fit = @ E[(h, o, r) ~ Dtr]
  (1.0 - trial_payoff(encoder(h), decoder(o), r))
```

### 3. crawford-sobel biased-adviser cheap talk (`menagerie_cheap_talk.sel`)

```math
\mathcal{L}_S(E; b) = \mathbb{E}_{(h, v, t_S) \sim \mathcal{D}_{\mathrm{tr}}}\!\left[\sum_{m=0}^{M-1} \mathrm{softmax}\!\left(\frac{E_h}{T}\right)_m \!\Big(\big(A_{\mathrm{rec}}[m] - t_S\big)^2 + \tau\, E_{h, m}^2\Big)\right], \qquad t_S = v + b
```

```sel
sender_loss(e_l, ts) =
  E[m ~ %[m; TEMP] (0.0 - e_l[m])]
    ((A_rec[m] - ts[0]) * (A_rec[m] - ts[0]) + TAU * (e_l[m] * e_l[m]))

fit = @ E[(h, hv, ts) ~ Dtr]
  sender_loss(sender(h), ts)
```

### 4. wake-sleep context distillation (`dream_bpe.sel`)

```math
\mathcal{L}_{\mathrm{dream}}(\theta) = \mathbb{E}_{\mathcal{D}_{\mathrm{tr}}}\!\left[\frac{1}{L}\sum_{i=0}^{L-1}\Big( m^{\mathrm{dist}}_i c_i \big(\ell_i(\theta) + \beta\,\mathrm{kl}_{\mathrm{tok}}(\ell_i(\theta), \ell^{\mathrm{ref}}_i)\big) + \alpha_{\mathrm{sft}}\, m^{\mathrm{sft}}_i \ell_i(\theta) \Big)\right]
```

```sel
fit = @ E[(x, y, rnll, m_dist, c_dist, m_sft) ~ Dtr]
  +[i] (m_dist[i] * c_dist[i] * (nll[i] + BETA * kl_tok(nll[i], rnll[i]))
      + ALPHA_SFT * m_sft[i] * nll[i]) / L
  where logits = net(x),
        nll[i] = xent(logits[i], y[i])
```

### 5. rao-blackwellized two-player signaling with closed-world conjunctive groundedness

```math
\begin{aligned}
\mathcal{L}_{\mathrm{G\text{-}KL}}(\theta) &= \mathbb{E}_{(V_S, V_L, Y)}\!\left[ -\log \sum_{m \in \mathcal{M}} \pi_\theta(m \mid V_S)\, P_\theta(Y \mid V_L, m) + \beta_{\mathrm{KL}}\, D_{\mathrm{KL}}\!\big(\pi_\theta(\cdot \mid V_S) \,\|\, \mathrm{Unif}(\mathcal{M})\big) \right], \\
z^{(t+1)}(w) &= 1 - \prod_{(c, i) \,:\, w_{c, i} = w} \Big(1 - \sigma\!\big(g_\theta(u^{(t)}_{c, i})\big)\,\Gamma^{(t)}_{c, i}\Big), \qquad
\Gamma^{(t)}_{c, i} = (1 - \eta^{\mathrm{other}}_c)\!\left(\mathbb{I}[k_{c,i}=0]\,\alpha_{c,i} + \mathbb{I}[k_{c,i}\ge 1]\!\!\prod_{\substack{j < i \\ w_{c,j}\in\mathcal{Z}}}\!\! z^{(t)}(w_{c,j})\right)
\end{aligned}
```

- when $\Gamma^{(t)}_{c, i} = 0$ (zero query-entity/message anchor on atomic clauses or any unsatisfied antecedent on $k_{c,i} \ge 1$ rule clauses), emission probability vanishes identically, preventing depth-1 parity shortcuts and guaranteeing monotone fixed-point transfer to arbitrary proof depths $d > 3$ and disjoint vocabularies.
