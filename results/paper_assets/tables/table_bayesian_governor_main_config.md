| Component | Setting |
| --- | --- |
| Default prior | {'clean': 0.55, 'boundary': 0.15, 'noisy': 0.2, 'rare': 0.1} |
| Noise-aware prior | P(noisy) = noise_ratio; remaining mass follows default non-noisy proportions |
| Conflict prior | log P(noisy|E) += 1.0 * conflict |
| Rare boost | if conflict >= 0.6 and stability >= 0.7 and loss <= 0.6: log P(rare|E) += 1.0 |
| Training mode | posterior_weight |
| Quarantine threshold | P(noisy|E) >= 0.85 for quarantine action |
| Boundary base weight | 0.6 in the main Bayes-SCG configuration |
