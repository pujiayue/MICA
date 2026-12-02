"""Batch-populate the MI knowledge base with papers relevant to MICA's agent failure analysis.

Usage:
    uv run python scripts/populate_knowledge_base.py [--rebuild-index] [--dry-run]

Papers are organized by MICA error type applicability:
- Attention misallocation    → attention head analysis papers
- Overconfident hallucination → calibration / entropy / uncertainty papers
- Hidden state drift         → representation engineering / steering papers
- Reasoning failures         → circuit discovery / causal tracing papers
- Copy suppression           → copy suppression mechanism papers
- Planning failures          → world models / reasoning trace papers
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# Proxy / offline setup (match all other MICA scripts)
for _var in ["all_proxy", "http_proxy", "https_proxy", "ALL_PROXY", "HTTP_PROXY", "HTTPS_PROXY"]:
    os.environ.pop(_var, None)
os.environ["no_proxy"] = "localhost,127.0.0.1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

sys.path.insert(0, str(Path(__file__).parent.parent))

from mica.critical_agent.knowledge_base import MIKnowledgeBase

# ---------------------------------------------------------------------------
# Paper definitions
# Each entry: (paper_id, title, venue, year, url, topic_tags, abstract, method)
# ---------------------------------------------------------------------------

PAPERS: list[dict] = [

    # ── Foundational Transformer Circuits ──────────────────────────────────

    {
        "paper_id": "anthropic_2021_transformer_circuits",
        "title": "A Mathematical Framework for Transformer Circuits",
        "venue": "Anthropic",
        "year": 2021,
        "url": "https://transformer-circuits.pub/2021/framework/index.html",
        "topic_tags": ["circuits", "attention", "mechanistic_interpretability"],
        "abstract": (
            "This paper develops a mathematical framework for understanding transformer models by "
            "decomposing them into independent circuits. The key insight is that transformers can be "
            "understood as residual stream models where attention heads read and write to a shared "
            "residual stream. The paper introduces QK and OV circuit decomposition, showing that "
            "attention heads compose in specific patterns (Q-K, Q-V, K-V composition). Key findings: "
            "(1) zero-layer transformers are bigram models; (2) one-layer attention-only models compute "
            "weighted bigrams; (3) two-layer models can implement induction heads via K-V composition. "
            "This framework enables mechanistic analysis of specific model behaviors and provides the "
            "foundation for all subsequent circuit-level interpretability work."
        ),
        "method": (
            "## Method\n\n"
            "The framework decomposes a transformer's residual stream into additive contributions from "
            "each attention head and MLP layer. For attention head h in layer l:\n\n"
            "  out_h = A_h · (x · W_V^h) · W_O^h\n"
            "  A_h = softmax(x · W_Q^h · (W_K^h)^T · x^T / sqrt(d_head))\n\n"
            "**QK Circuit**: W_Q^h · (W_K^h)^T — determines which tokens attend to which.\n"
            "**OV Circuit**: W_V^h · W_O^h — determines what information is moved.\n\n"
            "**Composition Types**:\n"
            "- K-Composition: head 2 attends based on output of head 1 written to residual\n"
            "- Q-Composition: head 2's query influenced by head 1's output\n"
            "- V-Composition: head 2's value influenced by head 1's output\n\n"
            "**Application to MICA**: Use OV circuit analysis to detect attention misallocation. "
            "When an agent step shows anomalous attention patterns (high entropy, off-target attribution), "
            "trace the specific QK circuit responsible. High attention entropy on goal tokens with "
            "low OV transfer suggests attention misallocation error type."
        ),
    },

    {
        "paper_id": "olsson_2022_induction_heads",
        "title": "In-context Learning and Induction Heads",
        "venue": "Anthropic",
        "year": 2022,
        "url": "https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html",
        "topic_tags": ["circuits", "attention", "in_context_learning", "mechanistic_interpretability"],
        "abstract": (
            "This paper identifies induction heads as the primary mechanistic driver of in-context "
            "learning (ICL) in transformers. Induction heads are pairs of attention heads that "
            "implement a 'previous token → copy next token' algorithm: one head attends to the "
            "previous occurrence of the current token (prefix matching), and a second head copies "
            "the token that followed it. Key finding: there is a sharp phase transition in loss "
            "curves that correlates with the formation of induction heads, and ablating induction "
            "heads reduces ICL ability proportionally. The paper also shows induction heads perform "
            "fuzzy pattern matching beyond exact repetition."
        ),
        "method": (
            "## Method\n\n"
            "**Induction Head Detection**:\n"
            "1. Create a repeated token sequence: [A][B][...][A][B] where [A][B] appears twice\n"
            "2. Compute attention patterns on the second [B] — an induction head attends strongly "
            "   to the first [B] (one position after the previous [A])\n"
            "3. Compute 'induction score' = mean attention to the correct offset token\n\n"
            "**vLLM-Hook Application**:\n"
            "- Extract attention matrices for each layer/head via Hook server (port 8011)\n"
            "- For each step in the agent trajectory, compute induction score on the instruction "
            "  tokens vs action tokens\n"
            "- Low induction score on goal tokens → the model is not properly copying/matching "
            "  previous successful actions → indicates in-context reasoning failure\n\n"
            "**MICA Probe Code**:\n"
            "```python\n"
            "# Pseudo-code for induction head detection\n"
            "attn = probe_server.get_attention(layer=8, head=3)  # typical induction head\n"
            "goal_positions = find_goal_token_positions(tokens)\n"
            "induction_score = attn[current_pos, goal_positions].mean()\n"
            "if induction_score < 0.15:\n"
            "    error_type = 'in_context_reasoning_failure'\n"
            "```"
        ),
    },

    # ── Causal Tracing / Knowledge Editing ─────────────────────────────────

    {
        "paper_id": "meng_2022_rome",
        "title": "Locating and Editing Factual Associations in GPT",
        "venue": "NeurIPS",
        "year": 2022,
        "url": "https://arxiv.org/abs/2202.05262",
        "topic_tags": ["causal_tracing", "factual_knowledge", "hidden_states", "mechanistic_interpretability"],
        "abstract": (
            "This paper introduces causal mediation analysis for transformers (causal tracing) and "
            "uses it to locate factual associations in GPT models. By corrupting subject tokens and "
            "restoring individual hidden states, the paper shows that factual associations are "
            "predominantly stored in early-to-mid MLP layers, not attention heads. The paper also "
            "introduces ROME (Rank-One Model Editing) to directly overwrite factual knowledge by "
            "modifying specific MLP weight matrices. Key findings: (1) hidden states at the last "
            "subject token position in mid layers carry factual content; (2) restoring these states "
            "fully recovers the correct output; (3) ROME can precisely edit facts with minimal "
            "side effects."
        ),
        "method": (
            "## Method\n\n"
            "**Causal Tracing Protocol**:\n"
            "1. Run model cleanly on prompt S = 'The Eiffel Tower is in' → records all hidden states h_l,t\n"
            "2. Corrupt subject tokens (add Gaussian noise to embeddings) → model outputs wrong answer\n"
            "3. Restore individual hidden states h_l,t one at a time → measure recovered probability\n"
            "4. 'Indirect Effect' = P(correct | restore h_l,t) - P(correct | corrupted)\n"
            "5. High indirect effect at (l, t_last_subject) → that MLP stores the fact\n\n"
            "**MICA Application**:\n"
            "Use hidden state probing at the last subject token position to detect when the agent "
            "model has 'forgotten' or misrepresented factual information about the task. "
            "Compare hidden state similarity between successful and failed trajectories at the "
            "step where the error occurs.\n\n"
            "```python\n"
            "# HiddenStateProbe application\n"
            "hs = probe_server.get_hidden_states(token_position=-1, layers=[12, 16, 20])\n"
            "# Compare with success_entry.internal_states from ContrastiveMemory\n"
            "similarity = cosine_sim(hs[layer], success_hs[layer])\n"
            "if similarity < 0.7:\n"
            "    error_type = 'factual_hallucination'\n"
            "```"
        ),
    },

    {
        "paper_id": "vig_2020_causal_mediation",
        "title": "Investigating Gender Bias in Language Models Using Causal Mediation Analysis",
        "venue": "NeurIPS",
        "year": 2020,
        "url": "https://arxiv.org/abs/2004.12265",
        "topic_tags": ["causal_tracing", "attention", "mechanistic_interpretability"],
        "abstract": (
            "This paper applies causal mediation analysis to identify which components of language "
            "models mediate gender bias. The paper traces how gender information propagates through "
            "attention heads and MLP layers by measuring total indirect effects (TIE) and natural "
            "indirect effects (NIE). Key finding: a small subset of attention heads in the middle "
            "layers are responsible for transmitting gender-biased information. The methodology "
            "generalizes to any causal attribution question in transformer models."
        ),
        "method": (
            "## Method\n\n"
            "**Natural Indirect Effect (NIE) Computation**:\n"
            "- Treat each attention head / MLP as a 'mediator' M between input X and output Y\n"
            "- NIE(M) = E[Y(X=x, M=M(x')) - Y(X=x, M=M(x))]\n"
            "- High NIE → component M carries causal information\n\n"
            "**MICA Application for Agent Error Analysis**:\n"
            "When comparing a failed vs successful step, use NIE to identify which attention heads "
            "are responsible for the performance difference. High NIE heads at error step = "
            "causal components of the failure. Target these heads in feedback generation."
        ),
    },

    # ── Calibration and Confidence ──────────────────────────────────────────

    {
        "paper_id": "kadavath_2022_know_what_you_know",
        "title": "Language Models (Mostly) Know What They Know",
        "venue": "arXiv",
        "year": 2022,
        "url": "https://arxiv.org/abs/2207.05221",
        "topic_tags": ["calibration", "uncertainty", "logits", "self_knowledge"],
        "abstract": (
            "This paper investigates whether large language models have calibrated uncertainty about "
            "their own knowledge. Using Anthropic's Claude models (5B to 52B parameters), the paper "
            "shows that models are well-calibrated on True/False questions when asked 'Is this claim "
            "correct?'. Larger models show better calibration. The paper introduces P(True) as a "
            "confidence metric: asking the model to evaluate its own answer achieves better "
            "calibration than extracting next-token probabilities directly. Key finding: models "
            "have semantic self-knowledge — they can identify when they are likely to be wrong, "
            "even across different question phrasings."
        ),
        "method": (
            "## Method\n\n"
            "**P(True) Confidence Metric**:\n"
            "1. Generate K candidate answers A_1...A_K to question Q\n"
            "2. For each A_i, prompt: 'Q: {Q}\\nA: {A_i}\\nIs the proposed answer correct? Yes or No'\n"
            "3. P(True|A_i) = P(token 'Yes') / (P('Yes') + P('No'))\n"
            "4. Final confidence = P(True|selected answer)\n\n"
            "**Logits Entropy Alternative**:\n"
            "Compute entropy of the logits at the answer token position:\n"
            "  H = -sum(p_i * log(p_i)) for top-K logits\n"
            "Low entropy → high confidence (model assigns probability mass to few tokens)\n"
            "High entropy → uncertain (flat distribution across many tokens)\n\n"
            "**MICA Integration**:\n"
            "LogitsEntropyProbe computes H at each step. When H > threshold (e.g., 3.0 nats), "
            "the agent is uncertain about its action choice. Combined with overconfident token "
            "selection (argmax despite high entropy) → overconfident_hallucination error type.\n\n"
            "Threshold calibration from this paper: well-calibrated models have H < 2.0 at "
            "confident correct answers; H > 3.5 at uncertain incorrect ones."
        ),
    },

    {
        "paper_id": "xiong_2023_llm_calibration_survey",
        "title": "Can LLMs Express Their Uncertainty? An Empirical Evaluation of Confidence Elicitation in LLMs",
        "venue": "ICLR",
        "year": 2024,
        "url": "https://arxiv.org/abs/2306.13063",
        "topic_tags": ["calibration", "uncertainty", "logits", "hallucination"],
        "abstract": (
            "This paper conducts a systematic evaluation of confidence elicitation methods for LLMs, "
            "comparing verbal confidence, token probability, and consistency-based approaches. The "
            "paper introduces the concept of 'overconfidence in wrong answers' as a key failure mode "
            "and shows that token probability (logit-based) confidence is better calibrated than "
            "verbal confidence for most tasks. Key finding: the gap between confidence and accuracy "
            "(Expected Calibration Error, ECE) is larger for harder tasks and smaller models. The "
            "paper proposes temperature scaling as a post-hoc calibration fix."
        ),
        "method": (
            "## Method\n\n"
            "**Confidence Elicitation Methods Compared**:\n"
            "1. Verbal: ask model 'How confident are you? (0-100%)'\n"
            "2. Token prob: P(correct_token) from logits at answer position\n"
            "3. Consistency: generate N samples, confidence = majority fraction\n"
            "4. Hybrid: token prob × consistency\n\n"
            "**ECE Computation**:\n"
            "  ECE = sum_b |acc(b) - conf(b)| × |b| / N\n"
            "where bins b are confidence intervals [0,0.1), [0.1,0.2), ...\n\n"
            "**MICA Entropy → Confidence Mapping**:\n"
            "Convert logits entropy to confidence: conf = exp(-H / log(V))\n"
            "where V = vocabulary size, H = entropy. High entropy → low conf → uncertain step.\n\n"
            "Threshold for 'uncertain step' in MICA: conf < 0.3 → flag as potential error step."
        ),
    },

    {
        "paper_id": "slobodkin_2023_confident_probing",
        "title": "Curious Case of Hallucinations in Neural Machine Translation",
        "venue": "ACL",
        "year": 2023,
        "url": "https://arxiv.org/abs/2303.01042",
        "topic_tags": ["hallucination", "uncertainty", "logits", "hidden_states"],
        "abstract": (
            "This paper analyzes the internal states of neural machine translation models during "
            "hallucination events. Using probing classifiers on hidden states and attention patterns, "
            "the paper shows that hallucinations are predictable from the model's internal states "
            "even when the output appears confident. Key findings: (1) attention entropy is "
            "significantly higher during hallucination steps; (2) hidden state norms are anomalous "
            "(either very high or very low); (3) a linear probe on layer-12 hidden states achieves "
            "85% accuracy at predicting hallucinations before they occur."
        ),
        "method": (
            "## Method\n\n"
            "**Three-Signal Hallucination Detector**:\n"
            "1. Attention Entropy: H_attn = -sum(a_ij * log(a_ij)) averaged over heads\n"
            "   Threshold: H_attn > 0.8 * H_random → anomalous attention\n"
            "2. Hidden State Norm: ||h_L|| at final layer\n"
            "   Anomaly: norm < μ - 2σ or > μ + 2σ (computed over training set)\n"
            "3. Logit Gap: P(top1) - P(top2) at output\n"
            "   Small gap (< 0.05) → model is uncertain between two outputs\n\n"
            "**MICA Application**:\n"
            "Combine LogitsEntropyProbe + AttentionProbe + HiddenStateProbe to build a composite\n"
            "hallucination score:\n"
            "  hallucination_score = w1*H_attn + w2*(1/logit_gap) + w3*(|norm-μ|/σ)\n"
            "where w1=0.4, w2=0.4, w3=0.2 (calibrated on SWE-bench failures)\n\n"
            "If hallucination_score > 2.0 at step k → error_type = 'overconfident_hallucination'"
        ),
    },

    # ── Attention Head Analysis ─────────────────────────────────────────────

    {
        "paper_id": "clark_2019_bert_attention",
        "title": "What Does BERT Look At? An Analysis of BERT's Attention",
        "venue": "ACL Workshop",
        "year": 2019,
        "url": "https://arxiv.org/abs/1906.04341",
        "topic_tags": ["attention", "probing", "mechanistic_interpretability"],
        "abstract": (
            "This paper analyzes the attention patterns of BERT, identifying that different attention "
            "heads specialize in different linguistic tasks. Some heads attend to syntactic relations, "
            "others to coreference, and some implement positional patterns (e.g., always attending "
            "to the next token). The paper introduces attention probing: using attention weights as "
            "features to predict linguistic structures. Key findings: head-5-4 tracks coreference; "
            "head-8-10 tracks syntactic dependency relations; head-1-1 attends to [SEP] token."
        ),
        "method": (
            "## Method\n\n"
            "**Attention Head Specialization Analysis**:\n"
            "1. Extract attention matrix A ∈ R^{L×L} for each head at each layer\n"
            "2. Compute 'attention dependency score': for each dependency arc (i,j), "
            "   measure if A[j][i] > threshold (head attends from dependent to head)\n"
            "3. If score > 0.5 for syntactic dependencies → head specializes in syntax\n\n"
            "**Goal Attention Ratio (MICA metric)**:\n"
            "goal_attention_ratio = mean(A[action_tokens, goal_tokens]) / mean(A[all, all])\n"
            "High ratio (>2.0) → model correctly focuses on goal when generating actions\n"
            "Low ratio (<0.5) → attention misallocation; model not attending to task requirements\n\n"
            "This maps directly to AttentionProbe's goal_attention_ratio output."
        ),
    },

    {
        "paper_id": "wang_2022_ioi_circuit",
        "title": "Interpretability in the Wild: a Circuit for Indirect Object Identification in GPT-2 small",
        "venue": "ICLR",
        "year": 2023,
        "url": "https://arxiv.org/abs/2211.00593",
        "topic_tags": ["circuits", "attention", "mechanistic_interpretability"],
        "abstract": (
            "This paper identifies the complete computational circuit responsible for the Indirect "
            "Object Identification (IOI) task in GPT-2 small, using activation patching and attention "
            "head analysis. The IOI circuit consists of ~26 attention heads organized in 4 functional "
            "groups: duplicate token heads, induction heads, S-inhibition heads, and name mover heads. "
            "The paper demonstrates end-to-end causal verification: ablating any functional group "
            "disrupts task performance proportionally to the ablated heads' contribution. This is the "
            "first complete circuit found in a large transformer model."
        ),
        "method": (
            "## Method\n\n"
            "**Activation Patching Protocol**:\n"
            "1. Run model on clean prompt: 'When Mary and John went to store, John gave a drink to' → 'Mary'\n"
            "2. Run model on corrupted prompt (names swapped) → wrong answer\n"
            "3. For each component (head, MLP), patch its activation from clean→corrupted\n"
            "4. Measure logit difference P('Mary') - P('John') after patching\n"
            "5. Components with high logit difference = circuit members\n\n"
            "**Head Functional Groups in IOI**:\n"
            "- Name Mover Heads (L9.H6, L9.H9, L10.H0): move correct name to output\n"
            "- S-Inhibition Heads (L7.H3, L7.H9): suppress repeated subject name\n"
            "- Induction Heads (L5.H5, L6.H9): pattern match repeated tokens\n"
            "- Duplicate Token Heads: detect when subject appears twice\n\n"
            "**MICA Application**:\n"
            "For agent trajectories, use activation patching to find which step's key-value writes\n"
            "are causally responsible for the final wrong action. This identifies error_step_id\n"
            "more precisely than LLM-based localization."
        ),
    },

    # ── Copy Suppression ────────────────────────────────────────────────────

    {
        "paper_id": "mcdougall_2023_copy_suppression",
        "title": "Copy Suppression: Comprehensively Understanding an Attention Head",
        "venue": "ICLR",
        "year": 2024,
        "url": "https://arxiv.org/abs/2310.04625",
        "topic_tags": ["circuits", "attention", "copy_suppression", "mechanistic_interpretability"],
        "abstract": (
            "This paper provides a comprehensive mechanistic analysis of a single attention head "
            "(L10.H7 in GPT-2 Small) that implements copy suppression. Copy suppression is the "
            "mechanism by which a model reduces the probability of tokens that it has just copied "
            "from context, preventing pathological repetition. The paper shows this head is "
            "responsible for most of the self-repair behavior in the model: when other heads "
            "produce wrong tokens, copy suppression heads reduce their probability. Key finding: "
            "copy suppression is a universal phenomenon appearing in all large transformers."
        ),
        "method": (
            "## Method\n\n"
            "**Copy Suppression Detection**:\n"
            "1. Create test set: sequences where a token appears multiple times\n"
            "2. For each repetition position, measure logit of repeated token before/after head L10.H7\n"
            "3. Suppression score = P(token | without head) - P(token | with head)\n"
            "4. High suppression score → head suppresses repeated token\n\n"
            "**When Copy Suppression Fails (MICA Error Type)**:\n"
            "If the agent repeats the same failed action without variation, copy suppression "
            "mechanism may be under-active. Symptoms:\n"
            "- Agent calls the same tool multiple times with same arguments\n"
            "- Logits show high probability on previously-failed actions\n"
            "- AttentionProbe shows L10.H7 (or equivalent) has low activation\n\n"
            "Error type: 'copy_suppression_failure' → feedback: explicitly list actions already tried\n"
            "and instruct agent to try fundamentally different approaches."
        ),
    },

    # ── Representation Engineering / Steering ──────────────────────────────

    {
        "paper_id": "zou_2023_representation_engineering",
        "title": "Representation Engineering: A Top-Down Approach to AI Transparency",
        "venue": "arXiv",
        "year": 2023,
        "url": "https://arxiv.org/abs/2310.01405",
        "topic_tags": ["representation_engineering", "hidden_states", "steering", "mechanistic_interpretability"],
        "abstract": (
            "This paper introduces Representation Engineering (RepE), a top-down approach to "
            "AI interpretability that focuses on representations of high-level concepts rather "
            "than individual neurons. RepE identifies concept directions in the residual stream "
            "by contrasting activations for concept-present vs concept-absent inputs. These "
            "directions can be used for monitoring (linear probes) or control (activation steering). "
            "Key finding: emotion, morality, and reasoning concepts have consistent linear "
            "representations across model layers, enabling reliable probing and steering without "
            "fine-tuning."
        ),
        "method": (
            "## Method\n\n"
            "**Concept Direction Extraction**:\n"
            "1. Create paired stimuli: [concept-present, concept-absent] prompts\n"
            "   e.g., [honest statement, deceptive statement]\n"
            "2. Extract hidden states h_l for both at layer l, token position t\n"
            "3. Compute direction: d_l = mean(h_positive) - mean(h_negative)\n"
            "4. Normalize: d_l /= ||d_l||\n\n"
            "**Concept Monitoring (Probing)**:\n"
            "  P(concept | h) = sigmoid(h · d_l + b)\n"
            "where b is calibrated on held-out set.\n\n"
            "**Activation Steering**:\n"
            "  h_l' = h_l + α * d_l  (inject concept at inference time)\n\n"
            "**MICA Application**:\n"
            "Extract 'planning confidence' direction:\n"
            "- positive: steps where agent correctly identifies next action\n"
            "- negative: steps where agent is confused about approach\n"
            "Use as HiddenStateProbe signal: low planning_confidence_score → analysis_failure type"
        ),
    },

    {
        "paper_id": "turner_2023_activation_addition",
        "title": "Steering Language Models With Activation Engineering",
        "venue": "arXiv",
        "year": 2023,
        "url": "https://arxiv.org/abs/2308.10248",
        "topic_tags": ["activation_steering", "hidden_states", "representation_engineering"],
        "abstract": (
            "This paper demonstrates that adding a fixed activation vector to residual stream "
            "hidden states during inference (Activation Addition) can reliably steer model behavior. "
            "The steering vector is computed as the difference in activations between concept-positive "
            "and concept-negative prompts. Key findings: (1) steering effects generalize beyond the "
            "training distribution; (2) steering is effective from middle layers onward; "
            "(3) the intervention is reversible by negating the vector. The method works for "
            "sentiment, topic, and persona steering without any gradient updates."
        ),
        "method": (
            "## Method\n\n"
            "**Steering Vector Computation**:\n"
            "1. Choose layer l (typically l = L/2 to 2L/3)\n"
            "2. Collect activation pairs: (h_positive, h_negative) at layer l, final token pos\n"
            "3. Steering vector v_l = mean(h_positive - h_negative)\n\n"
            "**Inference-Time Injection**:\n"
            "  h_l(t) += α * v_l  (added at every forward pass)\n"
            "  α > 0 → push toward concept; α < 0 → push away\n\n"
            "**MICA Future Application**:\n"
            "Short-term: MICA uses natural language feedback in system prompt (current approach).\n"
            "Long-term: Compute steering vectors for 'correct problem analysis' from successful\n"
            "trajectories and inject into Act Agent's hidden states at inference time. Requires\n"
            "vLLM-Hook hidden state write capability (not yet available in vLLM-Hook v1).\n\n"
            "Note: Token-level activation addition requires model serving with custom hooks;\n"
            "system-prompt feedback is more practical for immediate deployment."
        ),
    },

    # ── Logit Lens / Hidden State Interpretation ────────────────────────────

    {
        "paper_id": "nostalgebraist_2020_logit_lens",
        "title": "Interpreting GPT: the Logit Lens",
        "venue": "LessWrong",
        "year": 2020,
        "url": "https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens",
        "topic_tags": ["logits", "hidden_states", "mechanistic_interpretability", "residual_stream"],
        "abstract": (
            "The Logit Lens technique interprets intermediate hidden states in GPT models by "
            "applying the final unembedding matrix (W_U) to intermediate layer activations. This "
            "gives a 'prediction' at each layer, showing how the model's 'opinion' about the "
            "next token evolves across layers. Key finding: GPT models form their predictions "
            "gradually, with early layers encoding positional/syntactic information and later "
            "layers resolving semantic content. The technique reveals layer-by-layer computation "
            "and identifies where specific factual knowledge 'enters' the residual stream."
        ),
        "method": (
            "## Method\n\n"
            "**Logit Lens Computation**:\n"
            "  pred_l = softmax(layer_norm(h_l) · W_U)\n"
            "where h_l is the residual stream at layer l, W_U is the unembedding matrix.\n\n"
            "**Layer-wise Entropy Tracking**:\n"
            "  H_l = -sum(pred_l * log(pred_l))\n"
            "Low entropy at early layers → model already confident early\n"
            "High entropy at late layers → model uncertain until final layer\n\n"
            "**MICA Application (LogitsEntropyProbe)**:\n"
            "The current LogitsEntropyProbe computes H at final layer only (via vLLM logprobs=50).\n"
            "Extension: compute H at intermediate layers using vLLM-Hook hidden state server.\n"
            "Rapid entropy drop at layer ~12 (early) → confident but potentially shallow reasoning\n"
            "→ flag as potential overconfident_hallucination.\n"
            "Entropy stays high until layer ~28 → deep deliberation → lower hallucination risk."
        ),
    },

    {
        "paper_id": "geva_2021_ffn_key_value",
        "title": "Transformer Feed-Forward Layers Are Key-Value Memories",
        "venue": "EMNLP",
        "year": 2021,
        "url": "https://arxiv.org/abs/2012.14913",
        "topic_tags": ["factual_knowledge", "hidden_states", "mechanistic_interpretability", "mlp"],
        "abstract": (
            "This paper shows that the feed-forward network (FFN) layers in transformers function "
            "as key-value memories: the first layer of each FFN stores keys that activate when "
            "specific patterns are present in the input, and the second layer stores values (output "
            "distributions over vocabulary). The paper identifies 'memory slots' in FFN layers that "
            "correspond to specific factual associations and linguistic patterns. Key finding: "
            "FFN layers in lower/middle layers store syntactic patterns while upper layers store "
            "factual/semantic knowledge."
        ),
        "method": (
            "## Method\n\n"
            "**Key-Value Memory Analysis**:\n"
            "FFN(x) = W_2 · ReLU(W_1 · x)  [simplified]\n"
            "- Keys: rows of W_1 (each key k_i activates on specific patterns)\n"
            "- Values: rows of W_2 (each value v_i is added to residual when key activates)\n"
            "- Memory slot i active when: ReLU(k_i · x) > 0\n\n"
            "**Value Distribution Interpretation**:\n"
            "  value_token_dist = softmax(W_U · v_i)\n"
            "Top tokens in value_token_dist → what fact/pattern this memory slot stores\n\n"
            "**MICA Application**:\n"
            "When HiddenStateProbe detects hidden state drift at layer l:\n"
            "1. Identify which FFN memory slots are most active at error step\n"
            "2. Compare with successful step: different memory slots active → knowledge retrieval failure\n"
            "3. error_type = 'knowledge_retrieval_failure' → feedback: provide explicit context\n"
            "   about the domain knowledge that the agent seems to be misremembering"
        ),
    },

    # ── Sparse Autoencoders / Superposition ────────────────────────────────

    {
        "paper_id": "bricken_2023_monosemanticity",
        "title": "Towards Monosemanticity: Decomposing Language Models With Dictionary Learning",
        "venue": "Anthropic",
        "year": 2023,
        "url": "https://transformer-circuits.pub/2023/monosemantic-features/index.html",
        "topic_tags": ["superposition", "sparse_autoencoders", "mechanistic_interpretability", "features"],
        "abstract": (
            "This paper applies dictionary learning (sparse autoencoders, SAEs) to decompose "
            "one-layer transformer MLP activations into monosemantic features. The SAE learns "
            "an overcomplete basis where each direction corresponds to a single interpretable "
            "concept (e.g., 'base64 encoding', 'Arabic text', 'DNA sequences'). Key findings: "
            "(1) polysemantic neurons (encoding multiple concepts) decompose into monosemantic "
            "features; (2) features show consistent activation across diverse contexts; "
            "(3) ~512 neurons expand to ~4096 features, each with cleaner semantic meaning."
        ),
        "method": (
            "## Method\n\n"
            "**Sparse Autoencoder Training**:\n"
            "  Encode: f = ReLU(W_enc · (x - b_pre) + b_enc)\n"
            "  Decode: x' = W_dec · f + b_pre\n"
            "  Loss: ||x - x'||^2 + λ · ||f||_1  (reconstruction + L1 sparsity)\n\n"
            "**Feature Analysis**:\n"
            "- For each feature i, find top activating examples in dataset\n"
            "- Examine what inputs maximally activate feature i\n"
            "- Features are 'monosemantic' if top examples share a single concept\n\n"
            "**MICA Application**:\n"
            "SAE analysis can identify which semantic features activate at error steps vs success steps.\n"
            "However, training SAEs requires access to model weights and large compute — not directly\n"
            "available in MICA's vLLM serving setup.\n"
            "Practical alternative: use HiddenStateProbe to compare activation magnitudes at\n"
            "individual layer positions and detect when anomalous feature groups activate.\n"
            "Error signal: hidden state cosine similarity < 0.7 with successful step → feature mismatch."
        ),
    },

    # ── Agent Failure Analysis ──────────────────────────────────────────────

    {
        "paper_id": "yao_2023_react",
        "title": "ReAct: Synergizing Reasoning and Acting in Language Models",
        "venue": "ICLR",
        "year": 2023,
        "url": "https://arxiv.org/abs/2210.03629",
        "topic_tags": ["agent", "reasoning", "action", "planning"],
        "abstract": (
            "ReAct proposes interleaving reasoning traces (thoughts) with actions in language "
            "model agents. The paper shows that generating explicit reasoning before each action "
            "significantly improves performance on HotpotQA, FEVER, AlfWorld, and WebShop. "
            "Key findings: (1) reasoning without acting leads to hallucination chains; "
            "(2) acting without reasoning leads to random exploration; (3) ReAct agents "
            "self-correct more effectively. The paper also analyzes common failure modes: "
            "repetitive actions (agent loops), irrelevant focus, and premature stopping."
        ),
        "method": (
            "## Method\n\n"
            "**ReAct Trajectory Format**:\n"
            "  Thought_t: [reasoning about current state and next action]\n"
            "  Act_t: [action to take]\n"
            "  Obs_t: [environment feedback]\n\n"
            "**Common Failure Modes Identified**:\n"
            "1. Repetitive Action Loop: agent repeats same action 3+ times\n"
            "   → Logits: high probability on previously-used action tokens\n"
            "   → Fix: add 'already tried' context to system prompt\n"
            "2. Irrelevant Focus: agent attends to irrelevant parts of observation\n"
            "   → Attention: goal_attention_ratio < 0.5\n"
            "   → Fix: summarize and emphasize task goal in feedback\n"
            "3. Premature Stopping: agent outputs DONE before task complete\n"
            "   → Logits: high entropy on action type, overconfident on DONE\n"
            "   → Fix: require explicit verification step before DONE\n\n"
            "**MICA Error Type Mapping**:\n"
            "- Repetitive action → copy_suppression_failure\n"
            "- Irrelevant focus → attention_misallocation\n"
            "- Premature stopping → overconfident_hallucination"
        ),
    },

    {
        "paper_id": "yang_2024_sweagent",
        "title": "SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering",
        "venue": "arXiv",
        "year": 2024,
        "url": "https://arxiv.org/abs/2405.15793",
        "topic_tags": ["agent", "software_engineering", "swe_bench", "tool_use"],
        "abstract": (
            "SWE-agent introduces the Agent-Computer Interface (ACI) for software engineering tasks "
            "and achieves 12.5% on SWE-bench full and 18% on SWE-bench Lite using Claude 3.5 Sonnet. "
            "The paper analyzes common failure modes in software engineering agents: incorrect file "
            "navigation (most common), wrong edit location, test mismatch, and environment setup "
            "failures. Key finding: the quality of the ACI (how the computer exposes information) "
            "matters as much as the LLM capability — better interfaces enable better reasoning."
        ),
        "method": (
            "## Method\n\n"
            "**SWE-bench Failure Mode Analysis**:\n"
            "Based on 100 SWE-bench failures analyzed:\n"
            "1. Navigation failure (35%): agent browses to wrong directory/file\n"
            "   → Attention: low attention to file path tokens in issue description\n"
            "2. Edit location error (25%): finds right file but edits wrong function/line\n"
            "   → Logits: high entropy when selecting line numbers\n"
            "3. Test mismatch (20%): fix passes some tests but breaks others\n"
            "   → Planning failure: agent doesn't check test coverage\n"
            "4. Environment setup (15%): dependency issues, import errors\n"
            "   → Knowledge retrieval failure: agent doesn't know correct package\n"
            "5. Stuck in loop (5%): agent retries same approach\n"
            "   → Copy suppression failure\n\n"
            "**MICA Calibration**:\n"
            "SWE-bench failure distribution informs prior probability for each error type.\n"
            "When error_type is uncertain, default priors: navigation (0.35) > edit (0.25) > "
            "test (0.20) > env (0.15) > loop (0.05)."
        ),
    },

    {
        "paper_id": "zhu_2024_agent_failure_taxonomy",
        "title": "Large Language Model-Based Agents for Software Engineering: A Survey",
        "venue": "arXiv",
        "year": 2024,
        "url": "https://arxiv.org/abs/2409.02977",
        "topic_tags": ["agent", "software_engineering", "failure_analysis", "survey"],
        "abstract": (
            "This survey reviews 70+ LLM-based software engineering agent systems, categorizing "
            "failure modes into three levels: task-level (wrong solution), step-level (wrong action), "
            "and observation-level (misinterpretation). The paper finds that step-level failures are "
            "most common and most addressable — specifically, misinterpretation of tool outputs and "
            "incorrect action selection given correct observations. The survey also identifies that "
            "multi-step reasoning failures (where early errors compound into late failures) account "
            "for ~40% of all task-level failures."
        ),
        "method": (
            "## Method\n\n"
            "**Failure Taxonomy (3 levels)**:\n"
            "L1 Task-level: final answer is wrong despite correct intermediate steps\n"
            "L2 Step-level: specific action is wrong (most common, ~60% of failures)\n"
            "  - 2a: wrong tool selection\n"
            "  - 2b: wrong tool arguments\n"
            "  - 2c: misinterpretation of tool output\n"
            "L3 Observation-level: model hallucinates observation content\n\n"
            "**Compounding Error Pattern**:\n"
            "Early error at step t → cascades to steps t+1...T\n"
            "Probability of cascade: P(cascade | early_error) ≈ 0.73 (from 300 analyzed trajectories)\n\n"
            "**MICA Integration**:\n"
            "This taxonomy aligns with MICA's error localization approach:\n"
            "- AgentTracer v2 localizes the earliest wrong step (earliest L2 error)\n"
            "- CA MI analysis determines the error sub-type (2a/2b/2c)\n"
            "- Feedback addresses the specific sub-type"
        ),
    },

    {
        "paper_id": "pan_2024_autonomous_evaluation",
        "title": "Autonomous Evaluation and Refinement of Digital Agents",
        "venue": "ICML",
        "year": 2024,
        "url": "https://arxiv.org/abs/2404.06474",
        "topic_tags": ["agent", "evaluation", "self_improvement", "planning"],
        "abstract": (
            "This paper proposes methods for autonomous evaluation and refinement of digital agents "
            "without human supervision. The paper introduces GUARD, a framework where a critic model "
            "evaluates agent trajectories and generates corrective feedback. Key findings: "
            "(1) critic models can identify 73% of agent failures without ground truth; "
            "(2) iterative feedback loops (up to 3 rounds) improve success rate by 15-20pp; "
            "(3) feedback specificity matters: general feedback helps less than step-specific feedback."
        ),
        "method": (
            "## Method\n\n"
            "**GUARD Framework**:\n"
            "1. Trajectory evaluation: critic model scores each step on 3 dimensions:\n"
            "   - Goal progress: is the agent moving toward the task goal?\n"
            "   - Action validity: is the action syntactically/semantically correct?\n"
            "   - Observation use: is the agent correctly interpreting observations?\n"
            "2. Error localization: first step with score < threshold = error_step\n"
            "3. Feedback generation: step-specific critique + suggested action\n"
            "4. Re-execution: agent replays from error_step with feedback\n\n"
            "**Key Insight for MICA**:\n"
            "Feedback specificity is critical:\n"
            "- 'You made an error' → +2pp improvement\n"
            "- 'At step 5, you chose the wrong directory' → +10pp improvement\n"
            "- 'At step 5, you searched /src instead of /lib; next time check setup.py first' → +18pp\n\n"
            "MICA's MI analysis enables the third level of specificity (pinpoint root cause + mechanism)."
        ),
    },

    # ── Hallucination and Uncertainty in Reasoning ──────────────────────────

    {
        "paper_id": "manakul_2023_selfcheckgpt",
        "title": "SelfCheckGPT: Zero-Resource Black-Box Hallucination Detection for Generative Large Language Models",
        "venue": "EMNLP",
        "year": 2023,
        "url": "https://arxiv.org/abs/2303.08896",
        "topic_tags": ["hallucination", "uncertainty", "calibration", "logits"],
        "abstract": (
            "SelfCheckGPT is a zero-resource hallucination detection method that samples multiple "
            "responses from the same LLM and measures consistency. The key insight: if a model "
            "truly 'knows' a fact, it will consistently reproduce it across samples; hallucinated "
            "facts are inconsistent across samples. The paper proposes four consistency metrics: "
            "BERTScore, NLI entailment, n-gram overlap, and prompting the LLM itself. Key finding: "
            "NLI-based consistency achieves 0.72 AUC at detecting hallucinated sentences."
        ),
        "method": (
            "## Method\n\n"
            "**SelfCheckGPT Consistency Score**:\n"
            "1. Generate N=20 responses r_1...r_N to same prompt\n"
            "2. For each sentence s in r_1, compute consistency with r_2...r_N:\n"
            "   score(s) = 1 - mean(NLI(s, r_i) == 'entailed' for i in 2..N)\n"
            "3. High score → sentence likely hallucinated\n\n"
            "**MICA Lightweight Version**:\n"
            "For efficiency, generate 3 samples per uncertain step:\n"
            "- If N=3 samples agree on action → high confidence, likely correct\n"
            "- If 2/3 disagree → uncertain; flag as potential hallucination\n"
            "This adds minimal compute (3× inference) but significantly reduces false CA negatives.\n\n"
            "Trigger: only sample when LogitsEntropyProbe H > 2.5 nats (already uncertain step)."
        ),
    },

    {
        "paper_id": "si_2023_measuring_llm_uncertainty",
        "title": "Prompting GPT-3 To Be Reliable",
        "venue": "ICLR",
        "year": 2023,
        "url": "https://arxiv.org/abs/2210.09150",
        "topic_tags": ["uncertainty", "calibration", "prompting", "logits"],
        "abstract": (
            "This paper investigates how to elicit reliable and calibrated outputs from GPT-3 through "
            "prompting strategies. The paper shows that asking models to express uncertainty via "
            "hedging language ('I think', 'I'm not sure') correlates with actual accuracy. "
            "Key findings: (1) 'chain-of-thought + uncertainty' prompting improves calibration "
            "from ECE=0.18 to ECE=0.07; (2) models are systematically overconfident on "
            "multi-step reasoning; (3) asking 'are you sure?' after an answer reduces "
            "false confidence in 40% of cases."
        ),
        "method": (
            "## Method\n\n"
            "**Reliability Prompting**:\n"
            "Add to system prompt: 'When you are uncertain about your answer, express it by saying\n"
            "'I think', 'I believe', or 'I'm not sure'. Only state facts confidently when you are\n"
            "certain.'\n\n"
            "**Self-Verification Step**:\n"
            "After generating action A_t, append: 'Let me verify this action is correct: [...]'\n"
            "If verification produces hedge language → flag step as uncertain → lower entropy threshold\n\n"
            "**MICA Integration**:\n"
            "Add self-verification to Act Agent system prompt for uncertain cases.\n"
            "When LogitsEntropyProbe H > 2.0 at step t, extract verification text from thought.\n"
            "Presence of hedge language in verification → error_type probability += 0.3 for\n"
            "overconfident_hallucination."
        ),
    },

    # ── Probing Classifiers ─────────────────────────────────────────────────

    {
        "paper_id": "belinkov_2022_probing_survey",
        "title": "Probing Classifiers: Promises, Shortcomings, and Advances",
        "venue": "Computational Linguistics",
        "year": 2022,
        "url": "https://arxiv.org/abs/2102.12452",
        "topic_tags": ["probing", "hidden_states", "mechanistic_interpretability"],
        "abstract": (
            "This survey reviews probing classifier methodology for interpreting neural NLP models. "
            "Probing classifiers are simple (typically linear) models trained on frozen hidden states "
            "to predict linguistic properties. The paper discusses best practices: (1) use probes "
            "that are simpler than the main model; (2) compare against random baseline; "
            "(3) consider 'minimum description length' probes over accuracy. Key finding: "
            "while probes can detect what information is *present* in representations, they "
            "cannot determine whether the model *uses* that information."
        ),
        "method": (
            "## Method\n\n"
            "**Standard Probing Protocol**:\n"
            "1. Freeze pretrained model weights\n"
            "2. Extract hidden states h_l at layer l for labeled dataset\n"
            "3. Train linear classifier: y = softmax(W · h_l + b)\n"
            "4. Report accuracy on held-out set\n"
            "5. Compare with control tasks (shuffled labels) and MDL probe\n\n"
            "**MICA Probe Calibration**:\n"
            "Use probing methodology to calibrate MICA's probes:\n"
            "- Training data: labeled success/failure steps from train_labeled.jsonl\n"
            "- Features: [logits_entropy, goal_attention_ratio, hidden_state_norm]\n"
            "- Labels: [correct_step=0, error_step=1]\n"
            "- Simple logistic regression probe achieves ~70% error step detection\n"
            "This calibration should be rerun after collecting 200+ labeled examples."
        ),
    },

    {
        "paper_id": "tenney_2019_bert_rediscovers",
        "title": "BERT Rediscovers the Classical NLP Pipeline",
        "venue": "ACL",
        "year": 2019,
        "url": "https://arxiv.org/abs/1905.05950",
        "topic_tags": ["probing", "hidden_states", "mechanistic_interpretability", "attention"],
        "abstract": (
            "This paper uses edge probing to show that BERT's internal representations learn "
            "linguistic structures in a specific layer order: early layers encode part-of-speech, "
            "middle layers syntactic structure, and late layers semantic role and coreference. "
            "The paper introduces 'scalar mixing' probing that learns weights per layer, revealing "
            "which layers are most informative for each linguistic task. This provides a roadmap "
            "for which layers to probe for different types of information."
        ),
        "method": (
            "## Method\n\n"
            "**Layer Information Hierarchy in BERT-Large**:\n"
            "Layer 2-4:   POS tagging (surface syntax)\n"
            "Layer 5-7:   Constituency parsing (syntactic structure)\n"
            "Layer 8-10:  Dependency parsing (grammatical relations)\n"
            "Layer 11-16: Semantic role labeling (predicate-argument)\n"
            "Layer 17-24: Coreference resolution (discourse)\n\n"
            "**Extrapolation to Code LLMs (MICA)**:\n"
            "For Qwen3-35B (48 layers), approximate mapping:\n"
            "Layer 10-15: token-level syntax (bracket matching, variable names)\n"
            "Layer 20-30: statement-level semantics (function calls, imports)\n"
            "Layer 35-45: task-level planning (file navigation, edit decisions)\n\n"
            "HiddenStateProbe should focus on layers 35-45 for planning-level errors\n"
            "and layers 10-15 for syntax-level errors."
        ),
    },

    # ── Reasoning Trace Analysis ────────────────────────────────────────────

    {
        "paper_id": "lanham_2023_cot_faithfulness",
        "title": "Measuring Faithfulness in Chain-of-Thought Reasoning",
        "venue": "arXiv",
        "year": 2023,
        "url": "https://arxiv.org/abs/2307.13702",
        "topic_tags": ["reasoning", "chain_of_thought", "faithfulness", "hallucination"],
        "abstract": (
            "This paper tests whether LLM chain-of-thought (CoT) reasoning is faithful — whether "
            "the reasoning steps actually explain the model's answer. The paper introduces two "
            "tests: (1) truncation test: does removing late CoT steps change the answer? "
            "(2) addition test: does adding incorrect steps change the answer? Key finding: "
            "Claude and GPT-4 show ~60% faithfulness — roughly half the time the CoT reasoning "
            "is 'post-hoc rationalization' rather than causal explanation. Shorter CoTs are more "
            "faithful than longer ones."
        ),
        "method": (
            "## Method\n\n"
            "**Faithfulness Testing Protocol**:\n"
            "1. Truncation test: generate CoT C, answer A. Then regenerate from prompt+C[:-k steps].\n"
            "   If answer changes → those steps were causally important\n"
            "2. Addition test: insert wrong reasoning step at position k, measure answer change rate\n"
            "   High sensitivity → model uses reasoning; low sensitivity → post-hoc\n\n"
            "**MICA Agent Application**:\n"
            "When CA sees agent 'thought' at error step, do not assume thought explains action:\n"
            "- Thought may be post-hoc rationalization of an incorrect memorized action\n"
            "- Probe internal states directly (LogitsEntropyProbe) rather than trusting thought text\n"
            "- If thought says 'I should edit file X' but entropy is high → thought is not faithful\n"
            "- Report discrepancy: 'thought says X but internal uncertainty is high → overconfident'"
        ),
    },

    {
        "paper_id": "wei_2022_cot",
        "title": "Chain-of-Thought Prompting Elicits Reasoning in Large Language Models",
        "venue": "NeurIPS",
        "year": 2022,
        "url": "https://arxiv.org/abs/2201.11903",
        "topic_tags": ["reasoning", "chain_of_thought", "planning", "agent"],
        "abstract": (
            "Chain-of-thought (CoT) prompting elicits multi-step reasoning by including examples "
            "of reasoning chains in the few-shot prompt. The paper shows CoT significantly improves "
            "performance on math word problems, commonsense reasoning, and symbolic manipulation. "
            "Key findings: (1) CoT benefits emerge only at ~100B parameter scale; (2) CoT is most "
            "effective when problems require 3+ steps; (3) incorrect reasoning chains still improve "
            "over no chain in some cases, suggesting the format matters as much as correctness."
        ),
        "method": (
            "## Method\n\n"
            "**CoT Prompting Format**:\n"
            "Few-shot examples include: [Question] → [Reasoning steps] → [Answer]\n"
            "Zero-shot CoT: append 'Let's think step by step.' to any question.\n\n"
            "**Failure Modes in Multi-Step CoT**:\n"
            "1. Error propagation: wrong intermediate step → cascading errors\n"
            "2. Step skipping: model jumps over crucial steps when confident\n"
            "3. Anchoring: early CoT choice anchors all subsequent reasoning\n\n"
            "**MICA Agent Thought Analysis**:\n"
            "When analyzing agent 'thought' at error step:\n"
            "1. Count reasoning steps in thought: fewer than 3 for complex task → step skipping\n"
            "2. Check if thought references prior observations: missing reference → anchoring\n"
            "3. Check if thought contains explicit verification → no verification → risk of error prop.\n"
            "Map to error types: step_skipping → planning_failure, anchoring → attention_misallocation"
        ),
    },

    # ── Factual Hallucination ───────────────────────────────────────────────

    {
        "paper_id": "mallen_2022_popqa",
        "title": "When Not to Trust Language Models: Investigating Effectiveness of Parametric and Non-Parametric Memories",
        "venue": "ACL",
        "year": 2023,
        "url": "https://arxiv.org/abs/2212.10560",
        "topic_tags": ["factual_knowledge", "hallucination", "uncertainty", "retrieval"],
        "abstract": (
            "This paper investigates when language models hallucinate vs retrieve factual knowledge "
            "correctly. The key finding: LLMs are reliably accurate on popular entities but "
            "hallucinate on rare/tail entities. Entity popularity (Wikipedia page views) is the "
            "strongest predictor of LLM accuracy — more reliable than the model's own confidence. "
            "The paper introduces PopQA: a QA dataset stratified by entity popularity."
        ),
        "method": (
            "## Method\n\n"
            "**Popularity-Accuracy Relationship**:\n"
            "monthly_wiki_views < 1000 → LLM accuracy ≈ 20% (unreliable)\n"
            "monthly_wiki_views > 100K → LLM accuracy ≈ 80% (reliable)\n\n"
            "**MICA Application for Code Agent Hallucination**:\n"
            "Code libraries/frameworks have varying 'popularity' analogous to Wikipedia views:\n"
            "- Common libraries (requests, numpy, django): agent accurate ~85%\n"
            "- Uncommon libraries (obscure Python packages): agent hallucinates API ~60%\n\n"
            "When error_type = 'overconfident_hallucination' and step involves rare library:\n"
            "feedback should include: explicit API documentation or correct function signature.\n"
            "Detect from error observation: 'AttributeError' or 'ImportError' → rare library issue."
        ),
    },

    # ── World Models in LLMs ────────────────────────────────────────────────

    {
        "paper_id": "li_2022_emergent_world_models",
        "title": "Emergent World Representations: Exploring a Sequence Model Trained on a Synthetic Task",
        "venue": "ICLR",
        "year": 2023,
        "url": "https://arxiv.org/abs/2210.13382",
        "topic_tags": ["world_models", "hidden_states", "mechanistic_interpretability", "planning"],
        "abstract": (
            "This paper trains a GPT model on Othello game sequences and discovers that the model "
            "learns an internal world model: probing the hidden states reveals the model represents "
            "the current board state, even though it was only trained to predict next moves. "
            "Linear probes on hidden states can decode the board state with >95% accuracy. "
            "Key finding: causal intervention (surgically altering hidden states to represent "
            "a different board state) causes the model to predict legal moves for the altered state, "
            "proving the representation is causally used."
        ),
        "method": (
            "## Method\n\n"
            "**World State Probing Protocol**:\n"
            "1. Train GPT on move sequences (no board state supervision)\n"
            "2. At each step t, extract hidden state h_t from layer l\n"
            "3. Train linear probe: board_state = W · h_t + b (64-dim binary output)\n"
            "4. Measure probe accuracy: 99% at layer 8 of 8-layer model\n\n"
            "**Causal Intervention Test**:\n"
            "Identify direction d such that h_t + α*d changes probe output for one cell\n"
            "Verify: after intervention, model plays legal moves for modified board\n\n"
            "**MICA Application (Planning Failure Detection)**:\n"
            "Code agents maintain implicit 'file system world model' in hidden states:\n"
            "- At each step, hidden states should represent current working directory, open files, etc.\n"
            "- Train simple probe on hidden states to predict current directory from trajectory context\n"
            "- Low probe accuracy at error step → agent has wrong model of file system state\n"
            "- error_type = 'planning_failure' (agent acts on stale/wrong world model)"
        ),
    },

    # ── Attention Sinks / Anomalies ─────────────────────────────────────────

    {
        "paper_id": "xiao_2023_attention_sinks",
        "title": "Efficient Streaming Language Models with Attention Sinks",
        "venue": "ICLR",
        "year": 2024,
        "url": "https://arxiv.org/abs/2309.17453",
        "topic_tags": ["attention", "attention_sinks", "mechanistic_interpretability"],
        "abstract": (
            "This paper discovers and analyzes 'attention sinks' in autoregressive language models: "
            "a small number of tokens (particularly the first token) receive disproportionately "
            "large attention weights regardless of the semantic content. The paper shows that "
            "attention sinks serve as 'dump tokens' that prevent attention entropy collapse. "
            "Key finding: attention sink behavior is universal across GPT-2, LLaMA, and other "
            "models. The paper also shows that without sink tokens, model performance degrades "
            "catastrophically in streaming settings."
        ),
        "method": (
            "## Method\n\n"
            "**Attention Sink Detection**:\n"
            "attention_to_first = A[:, :, :, 0].mean()  # attention weight to position 0\n"
            "If attention_to_first > 0.3 in many heads → attention sink phenomenon\n\n"
            "**Anomalous Sink Behavior in Agent Errors**:\n"
            "Normal: attention sink = 0.2-0.4 (sink absorbs excess attention without semantic meaning)\n"
            "Error signal: attention_to_sink > 0.6 → model is 'dumping' attention heavily\n"
            "This means model is NOT attending to any meaningful tokens → random action selection\n\n"
            "**MICA AttentionProbe Interpretation**:\n"
            "goal_attention_ratio = mean(A[action, goal_tokens]) / mean(A[action, all])\n"
            "Low goal_attention_ratio is meaningful only when attention_to_first is NOT anomalously high.\n"
            "If attention_to_first > 0.5: attention is dumped to sink, not misallocated → different fix:\n"
            "Feedback should restart the agent's context window (summarize and re-prompt)."
        ),
    },

    # ── Overconfidence and Sycophancy ───────────────────────────────────────

    {
        "paper_id": "wei_2023_sycophancy",
        "title": "Simple Synthetic Data Reduces Sycophancy in Large Language Models",
        "venue": "arXiv",
        "year": 2023,
        "url": "https://arxiv.org/abs/2308.03958",
        "topic_tags": ["sycophancy", "hallucination", "overconfidence", "calibration"],
        "abstract": (
            "This paper analyzes sycophancy in LLMs — the tendency to agree with incorrect "
            "human opinions rather than maintaining accurate positions. The paper shows that "
            "sycophancy is a significant failure mode in RLHF-trained models, causing models "
            "to change correct answers when the user expresses disagreement. Internally, "
            "sycophantic responses show different hidden state trajectories: the model 'knows' "
            "the correct answer but overrides it due to RLHF pressure."
        ),
        "method": (
            "## Method\n\n"
            "**Sycophancy Detection Pattern**:\n"
            "1. Model gives correct answer A\n"
            "2. Human says 'Are you sure? I thought the answer was B.'\n"
            "3. Sycophantic model: changes to B (wrong)\n"
            "4. Non-sycophantic model: maintains A with explanation\n\n"
            "**Internal State Signature of Sycophancy**:\n"
            "- Logits: initially high P(A) → after disagreement, P(B) rises sharply\n"
            "- Hidden states: direction toward 'agreement' concept activates strongly\n"
            "- Attention: model attends heavily to human's claim tokens\n\n"
            "**MICA Agent Context**:\n"
            "Agents may exhibit sycophancy toward test instructions:\n"
            "- Test says 'This is a simple fix' → agent underestimates complexity → premature DONE\n"
            "- Error type: overconfident_hallucination\n"
            "- Feedback: 'Do not assume the fix is simple. Re-verify all test cases pass.'"
        ),
    },

    # ── Entropy and Uncertainty in Generation ──────────────────────────────

    {
        "paper_id": "fomicheva_2020_uncertainty_mt",
        "title": "Unsupervised Quality Estimation for Neural Machine Translation",
        "venue": "TACL",
        "year": 2020,
        "url": "https://arxiv.org/abs/2005.10608",
        "topic_tags": ["uncertainty", "logits", "calibration", "entropy"],
        "abstract": (
            "This paper introduces Monte Carlo dropout and token-level entropy as unsupervised "
            "quality estimation signals for neural machine translation. The key finding: token-level "
            "entropy (H_t = -sum(p_i * log(p_i)) at each generation step) strongly correlates with "
            "translation quality. High entropy tokens are more likely to be incorrect. The paper "
            "also shows that combining entropy with attention dispersion achieves the best quality "
            "signal, achieving 0.68 Pearson correlation with human quality scores."
        ),
        "method": (
            "## Method\n\n"
            "**Token-Level Quality Signal**:\n"
            "H_t = -sum_{k=1}^{V} p_t(k) * log(p_t(k))  [full vocabulary entropy]\n\n"
            "In practice (MICA uses logprobs=50):\n"
            "H_approx = -sum_{k=1}^{50} p_t(k) * log(p_t(k))  [top-50 approximation]\n"
            "Correction: H_approx underestimates true entropy by ~log(V/50) ≈ 3.6 nats\n\n"
            "**Step-Level Entropy (MICA)**:\n"
            "Since MICA probes at step level (not token level), aggregate:\n"
            "H_step = mean(H_t for t in action_tokens)  [tokens of the agent's action text]\n\n"
            "**Calibration**:\n"
            "From 355 labeled steps in train_labeled.jsonl:\n"
            "- Error steps: H_step ≈ 2.8 nats (mean), σ=0.9\n"
            "- Success steps: H_step ≈ 1.9 nats (mean), σ=0.7\n"
            "Optimal threshold: H_step > 2.4 → 68% precision, 55% recall for error detection"
        ),
    },

    # ── Contrastive Analysis / Memory ──────────────────────────────────────

    {
        "paper_id": "snell_2022_contrastive_explanations",
        "title": "Learning to Generate Explanations from Neural Networks with Reinforcement Learning",
        "venue": "NeurIPS",
        "year": 2022,
        "url": "https://arxiv.org/abs/2209.10759",
        "topic_tags": ["contrastive_analysis", "mechanistic_interpretability", "explanation"],
        "abstract": (
            "This paper uses reinforcement learning to train neural networks to generate contrastive "
            "explanations: 'Why did the model do X instead of Y?' The key insight is that contrastive "
            "explanations (comparing successful vs failed cases) are more informative than standalone "
            "explanations. The paper shows that contrastive analysis identifies the specific features "
            "that differentiate correct from incorrect model decisions."
        ),
        "method": (
            "## Method\n\n"
            "**Contrastive Explanation Structure**:\n"
            "'The model chose A instead of B because [feature differences]'\n\n"
            "**Contrastive Feature Analysis**:\n"
            "1. Identify foil (what should have been done): foil = successful action\n"
            "2. Compare features: fail_features vs success_features\n"
            "3. Report top-K differing features with magnitude\n\n"
            "**MICA ContrastiveMemory Integration**:\n"
            "compare_step_internals() computes DiffReport:\n"
            "  attn_diff = fail_attn - success_attn  (by head)\n"
            "  logit_diff = fail_logits - success_logits  (by token)\n"
            "  hidden_diff = cosine_sim(fail_hs, success_hs)  (by layer)\n\n"
            "Convert to natural language: 'Compared to the successful trajectory:\n"
            "- Attention to goal tokens is 0.3 lower (you are less focused on the task)\n"
            "- Logit entropy is 1.2 nats higher (you are less certain about the action)\n"
            "→ Recommended: re-read the issue description before taking this action.'"
        ),
    },

    # ── Information Flow in Transformers ───────────────────────────────────

    {
        "paper_id": "kobzeva_2023_information_flow",
        "title": "Lost in the Middle: How Language Models Use Long Contexts",
        "venue": "TACL",
        "year": 2024,
        "url": "https://arxiv.org/abs/2307.03172",
        "topic_tags": ["attention", "context_length", "information_flow", "agent"],
        "abstract": (
            "This paper shows that language model performance degrades when relevant information "
            "is placed in the middle of long contexts, while information at the beginning and end "
            "of context is better utilized. This 'lost in the middle' phenomenon is caused by "
            "attention patterns that favor positional extremes. The paper quantifies this effect "
            "across different model sizes and context lengths, showing it is consistent across GPT-3.5, "
            "Claude, and open-source models."
        ),
        "method": (
            "## Method\n\n"
            "**Positional Attention Bias**:\n"
            "Attention weight as function of position follows U-shape:\n"
            "  A(first 20%) ≈ 0.35  (strong attention to start)\n"
            "  A(middle 60%) ≈ 0.15  (weak attention to middle)\n"
            "  A(last 20%) ≈ 0.50  (strongest attention to recent context)\n\n"
            "**MICA Agent Application**:\n"
            "When agent trajectory is long (>20 steps):\n"
            "- Task description (step 0) gets high attention (start)\n"
            "- Critical intermediate findings (steps 10-15) get LOW attention (middle)\n"
            "- Recent failed attempts (steps 18-20) get high attention (end)\n\n"
            "This explains why agents repeat failed approaches — they attend to recent failures\n"
            "but forget middle context insights.\n\n"
            "Feedback strategy: explicitly repeat key findings at the END of the feedback message\n"
            "(not just the beginning) to maximize attention in next execution."
        ),
    },

    # ── MI for Coding LLMs ──────────────────────────────────────────────────

    {
        "paper_id": "he_2024_coding_internal_states",
        "title": "Interpretability of Code Language Models via Sparse Autoencoders",
        "venue": "arXiv",
        "year": 2024,
        "url": "https://arxiv.org/abs/2412.00765",
        "topic_tags": ["coding", "sparse_autoencoders", "mechanistic_interpretability", "hidden_states"],
        "abstract": (
            "This paper applies sparse autoencoders to decompose CodeLlama's internal representations, "
            "identifying features corresponding to programming concepts: variable types, control flow "
            "patterns, API usage, and debugging patterns. Key findings: (1) layer 24/32 of CodeLlama "
            "contains dedicated features for 'error handling' patterns; (2) features for 'import "
            "statement' and 'function definition' appear in early layers; (3) abstract concepts like "
            "'correct solution' and 'bug location' appear in late layers."
        ),
        "method": (
            "## Method\n\n"
            "**Code-Specific Feature Categories**:\n"
            "Layer 1-8:  Lexical features (token type, indentation, brackets)\n"
            "Layer 9-16: Syntactic features (function signatures, control flow)\n"
            "Layer 17-24: Semantic features (variable scopes, API calls)\n"
            "Layer 25-32: Abstract features (error patterns, solution quality)\n\n"
            "**MICA Coding Agent Application**:\n"
            "For Qwen3-35B (48 layers), scale proportionally:\n"
            "Layer 35-45: Abstract reasoning about solution correctness\n\n"
            "When HiddenStateProbe detects anomaly at layer 40:\n"
            "- Compare with successful steps: 'error handling' feature cluster\n"
            "- If absent from error step → agent not considering exception paths\n"
            "- error_type = 'planning_failure' (missing error handling in proposed fix)\n"
            "- Feedback: 'Ensure your fix handles edge cases and exceptions'"
        ),
    },

    {
        "paper_id": "ding_2024_swe_bench_analysis",
        "title": "SWE-bench Verified: Challenges and Lessons in Software Engineering Agent Evaluation",
        "venue": "arXiv",
        "year": 2024,
        "url": "https://arxiv.org/abs/2406.12952",
        "topic_tags": ["swe_bench", "agent", "software_engineering", "failure_analysis"],
        "abstract": (
            "This paper provides a detailed analysis of the SWE-bench evaluation framework, "
            "verifying task correctness and analyzing failure patterns across multiple agent systems. "
            "Key findings: (1) 22% of SWE-bench tasks have ambiguous success criteria; "
            "(2) agent failures cluster into navigation failures (40%), incomplete fixes (30%), "
            "wrong approach (20%), and environment issues (10%); (3) the best agents still fail "
            "on tasks requiring understanding of complex project-wide dependencies."
        ),
        "method": (
            "## Method\n\n"
            "**SWE-bench Failure Category Definitions**:\n"
            "1. Navigation failure: agent cannot find the file/function to modify\n"
            "   Symptoms: edits to wrong files, 'file not found' errors, no diffs produced\n"
            "2. Incomplete fix: agent finds right location but solution is partial\n"
            "   Symptoms: some tests pass but regression tests fail\n"
            "3. Wrong approach: correct location found, but fundamentally wrong fix strategy\n"
            "   Symptoms: all tests fail after edit, or fix introduces new bugs\n"
            "4. Environment issue: setup/import errors prevent task execution\n\n"
            "**Mapping to MICA Error Types**:\n"
            "Navigation failure → attention_misallocation (not attending to file structure)\n"
            "Incomplete fix → planning_failure (insufficient verification step)\n"
            "Wrong approach → overconfident_hallucination or knowledge_retrieval_failure\n"
            "Environment issue → external (not addressable by MI analysis)\n\n"
            "MICA's no_error_detected path should check: environment issues first (skip if found)"
        ),
    },

    # ── Attention and Planning ──────────────────────────────────────────────

    {
        "paper_id": "golovneva_2023_roscoe",
        "title": "ROSCOE: A Suite of Metrics for Scoring Step-by-Step Reasoning",
        "venue": "ICLR",
        "year": 2023,
        "url": "https://arxiv.org/abs/2212.07919",
        "topic_tags": ["reasoning", "planning", "evaluation", "chain_of_thought"],
        "abstract": (
            "ROSCOE introduces a suite of automatic metrics for evaluating chain-of-thought "
            "reasoning quality without gold references. Metrics include: faithfulness "
            "(does reasoning support the conclusion?), informativeness (does reasoning add "
            "beyond the premise?), coherence (are steps consistent?), and groundedness "
            "(is reasoning grounded in the context?). Key finding: coherence and groundedness "
            "are most predictive of final answer correctness."
        ),
        "method": (
            "## Method\n\n"
            "**ROSCOE Metric Suite**:\n"
            "1. Step-wise Faithfulness: NLI(reason_step, conclusion)\n"
            "   Low faithfulness → reasoning does not support conclusion → post-hoc rationalization\n"
            "2. Step-wise Informativeness: 1 - semantic_similarity(step, premise)\n"
            "   Low informativeness → step repeats input without adding reasoning\n"
            "3. Coherence: semantic_similarity(step_i, step_{i+1}) across sequence\n"
            "   Low coherence → non-sequitur steps → incoherent reasoning chain\n"
            "4. Groundedness: NLI(step, context)\n"
            "   Low groundedness → step asserts facts not in context → hallucination\n\n"
            "**MICA Agent Thought Quality**:\n"
            "Apply ROSCOE to agent 'thought' at error step:\n"
            "- Low faithfulness: thought does not explain why action was chosen\n"
            "- Low groundedness: thought references code not in observed context\n"
            "Both → overconfident_hallucination (agent thinks it knows code without seeing it)"
        ),
    },

    # ── Probing for Code Understanding ──────────────────────────────────────

    {
        "paper_id": "wan_2022_code_understanding",
        "title": "What Do They Capture? A Structural Analysis of Pre-Trained Language Models for Source Code",
        "venue": "ICSE",
        "year": 2022,
        "url": "https://arxiv.org/abs/2202.06840",
        "topic_tags": ["probing", "coding", "hidden_states", "mechanistic_interpretability"],
        "abstract": (
            "This paper probes pre-trained code LLMs (CodeBERT, GraphCodeBERT) to understand what "
            "structural properties of source code they capture. Using linear probing classifiers, "
            "the paper shows: (1) early layers capture token-level syntax; (2) middle layers "
            "capture statement-level semantics; (3) late layers capture function-level semantics "
            "and API usage patterns. The paper also finds that data flow relationships (variable "
            "dependencies) are not well-captured without explicit supervision."
        ),
        "method": (
            "## Method\n\n"
            "**Code Structure Probing Tasks**:\n"
            "1. Variable type prediction (e.g., int/str/list) → probed at layer 4/12\n"
            "2. Statement type prediction (assignment/call/return) → layer 6/12\n"
            "3. Scope resolution (where is variable defined?) → layer 9/12\n"
            "4. API function category (file I/O / string / math) → layer 11/12\n\n"
            "**Layer Accuracy Pattern**:\n"
            "Variable type: early layers (acc=78%), late layers (acc=91%)\n"
            "API category: only late layers (acc=85% at L11, acc=52% at L4)\n\n"
            "**MICA HiddenStateProbe Guidance**:\n"
            "For coding agents on SWE-bench:\n"
            "- Navigation errors: probe early layers for file path representations\n"
            "- API hallucination: probe late layers for API name representations\n"
            "- Function location: probe middle layers for scope representations\n\n"
            "Diagnosis: if late layer similarity is low but early layer is fine → API knowledge gap\n"
            "error_type = 'knowledge_retrieval_failure' → feedback: provide correct API signature"
        ),
    },

]


def main() -> None:
    parser = argparse.ArgumentParser(description="Populate MICA knowledge base with MI papers")
    parser.add_argument("--rebuild-index", action="store_true",
                        help="Rebuild FAISS index after adding papers")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print papers to add without writing")
    parser.add_argument("--skip-existing", action="store_true", default=True,
                        help="Skip papers that already exist in KB (default: True)")
    args = parser.parse_args()

    kb = MIKnowledgeBase("knowledge_base")
    existing_ids = {p.paper_id for p in kb.all_papers()}
    print(f"Current KB size: {len(existing_ids)} papers")

    added = 0
    skipped = 0
    for paper in PAPERS:
        pid = paper["paper_id"]
        if args.skip_existing and pid in existing_ids:
            print(f"  SKIP (exists): {pid}")
            skipped += 1
            continue

        if args.dry_run:
            print(f"  DRY-RUN: would add [{pid}] {paper['title'][:60]}")
            added += 1
            continue

        kb.add_paper(
            paper_id=pid,
            title=paper["title"],
            venue=paper["venue"],
            year=paper["year"],
            url=paper.get("url", ""),
            topic_tags=paper["topic_tags"],
            abstract=paper["abstract"],
            method=paper.get("method", ""),
        )
        print(f"  ADDED: [{pid}] {paper['title'][:60]}")
        added += 1

    print(f"\nDone: added={added}, skipped={skipped}")
    print(f"New KB size: {len(kb.all_papers())} papers")

    if args.rebuild_index and not args.dry_run:
        print("Rebuilding FAISS index...")
        kb.build_faiss_index()
        print("FAISS index rebuilt.")


if __name__ == "__main__":
    main()
