"""Development gate: current action only; no locator, historical rollback or gold.

Keeps the frozen train-only numeric thresholds. Changes the composition and
sampling policy, which must be reported as a new exploratory algorithm revision.
"""
import collections
import json
import os
from pathlib import Path

POLICY = dict(revision='current_step_v4_family_persistence_20261014',
              initial_interval=5, cooldown_steps=4, dense_healthy_exit=3,
              persistence_window=3, persistence_count=2, max_interventions=10,
              correlated_family=['entropy_norm','entropy_delta','top1_prob','top1_top2_margin'],
              independent_context_family=['goal_alignment','goal_alignment_delta'],
              test_set_role='exploratory development, not independent held-out evidence')


def install(policy=None):
    global POLICY
    if policy is not None:POLICY=dict(policy)
    import mica.evaluation.adaptive_current_step_l2 as m
    if POLICY.get('feedback_scope_guard'):
        original_feedback=m.compose_current_step_feedback
        def scoped_feedback(signal,evidence,risk_signals):
            return original_feedback(signal,evidence,risk_signals)+(
                '\n[Scope guard] MI measurements diagnose THIS model action, not the application code. '
                'Never add get_attention_to_goal/get_hidden_state_norm/get_logits_entropy calls to the repository '
                'or assume its source code has these controller APIs. Numeric examples inside a skill are NOT '
                'calibration for this case. Apply a skill only where its API/entity preconditions match the '
                'actual task and observation; otherwise record it as inapplicable. Uncertainty is not proof '
                'of an incorrect edit: re-check the current action against repository evidence and preserve '
                'valid existing work. Redo only the current action; no historical locator or invented test pass.')
        m.compose_current_step_feedback=scoped_feedback
    OldGate=m.AdaptiveCurrentStepGate
    class Gate(OldGate):
        def reset_for_case(self):
            super().reset_for_case()
            self.recent=collections.deque(maxlen=POLICY['persistence_window'])
            self.healthy=0; self.last_intervention=-100; self.current_step=0

        def evaluate(self, signal):
            # Reuse the exact train-calibrated threshold comparisons, not its OR decision.
            prior_dense=self.dense
            old=super().evaluate(signal)
            first=set(old.crossed_threshold1); second=set(old.crossed_threshold2)
            uncertainty=set(POLICY['correlated_family'])
            context=set(POLICY['independent_context_family'])
            u=len(second & uncertainty)>=2  # corroboration inside ONE family, not 2 independent votes
            c=bool(second & context)
            env=bool(signal.environment_error)
            repeat=bool(signal.repeated_action)
            hard=bool(env and repeat)  # an ordinary failing exploratory test alone is not an error
            # Ignore a low margin alone: common benign exploration was the main old trigger.
            weak=bool(len(first & uncertainty)>=POLICY.get('weak_family_votes',2) or first & context or env)
            self.recent.append((signal.step_index,u,c,env))
            recent=[x for x in self.recent if signal.step_index-x[0]<=3]
            persistent=sum(x[1] for x in recent)>=POLICY['persistence_count']
            confirmation=bool(env or repeat) if POLICY.get('persistent_requires_environment',True) else True
            strong=bool(hard or (u and c) or (u and persistent and confirmation))
            self.healthy=0 if weak else self.healthy+1
            self.dense=bool(weak or (prior_dense and self.healthy<POLICY['dense_healthy_exit']))
            cooldown=signal.step_index-self.last_intervention<=POLICY['cooldown_steps']
            cap=self.strong_interventions>=min(self.config.max_strong_interventions,POLICY['max_interventions'])
            action=('warn_cap_reached' if strong and cap else
                    'warn_cooldown' if strong and cooldown else
                    'intervene_current_step' if strong else
                    'dense_monitor' if weak else 'monitor')
            self.current_step=signal.step_index
            path=os.environ.get('MICA_GATE_POLICY_AUDIT')
            if path:
                with Path(path).open('a') as f:
                    f.write(json.dumps(dict(step=signal.step_index,phase=signal.execution_phase,
                        threshold1=sorted(first),threshold2=sorted(second),
                        uncertainty_family=u,context_family=c,environment_error=env,
                        repeated_action=repeat,persistent=persistent,hard=hard,
                        cooldown=cooldown,strong=strong,action=action,
                        dense=self.dense,policy=POLICY['revision']))+'\n')
            return m.AdaptiveGateDecision(action,signal.step_index,
                'dense' if self.dense else 'sparse',tuple(sorted(first)),tuple(sorted(second)),
                bool(strong and (cap or cooldown)))

        def record_intervention(self):
            super().record_intervention()
            self.last_intervention=self.current_step
            self.recent.clear()
    m.AdaptiveCurrentStepGate=Gate

