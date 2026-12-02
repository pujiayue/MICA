# Unsupervised Quality Estimation for Neural Machine Translation

This paper introduces Monte Carlo dropout and token-level entropy as unsupervised quality estimation signals for neural machine translation. The key finding: token-level entropy (H_t = -sum(p_i * log(p_i)) at each generation step) strongly correlates with translation quality. High entropy tokens are more likely to be incorrect. The paper also shows that combining entropy with attention dispersion achieves the best quality signal, achieving 0.68 Pearson correlation with human quality scores.
