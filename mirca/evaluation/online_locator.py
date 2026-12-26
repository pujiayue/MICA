"""Online-only independent locators: unfinished prefixes are not failed runs.

This does not change the historical post-failure baseline locators.
"""
import json
from types import SimpleNamespace

from mirca.evaluation.feedback_baselines import same_model_feedback_config, _message_text
from mirca.evaluation.localized_redo import freeze_localization


class OnlineWindowLocator:
    def __init__(self, act_config, backend, client=None):
        if backend not in {"agenttracer", "llm_judge"}:
            raise ValueError(backend)
        self.config = same_model_feedback_config(dict(act_config))
        self.backend = backend
        if client is None:
            import httpx
            from openai import OpenAI
            client = OpenAI(base_url=self.config["base_url"],
                            api_key=self.config["api_key"], timeout=180, max_retries=1,
                            http_client=httpx.Client(trust_env=False))
        self.client = client

    def messages(self, request):
        # Explicit allowlist: not even the names of triggering MI signals enter.
        payload = {"task": request.task_description, "window": [
            {"step": x.step_index, "action": x.action_content,
             "tool": x.action_type, "observation": x.observation}
            for x in request.window
        ]}
        method = (
            "Use AgentTracer Who & When causal attribution: trace the observed "
            "consequence backwards to the earliest evidenced responsible action in this window."
            if self.backend == "agenttracer" else
            "Use LLM-as-Judge: audit the actions against task requirements and observations; "
            "identify the earliest consequential incorrect action supported by evidence."
        )
        system = method + """
This is an UNFINISHED trajectory, not an assumed failure. Normal exploration,
reading files, and an expected failing reproduction test are NOT by themselves
errors. Do not invent an error merely because an inspection was requested.
If evidence is insufficient or no actionable error is localizable, abstain.
Return one complete JSON object, no markdown, with fields:
verdict (error | no_localizable_error | abstain), error_step (integer or null),
error_type, reason, recommendation, confidence (0..1), evidence_quote.
For error, quote a short exact substring from that step's action/observation
and explain why it contradicts the task or available evidence. Never select a
step outside the supplied window. Keep reason/recommendation under 80 words each.
"""
        return [{"role": "system", "content": system},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]

    def locate(self, request):
        messages = self.messages(request)
        raw = ""
        values = dict(error_step_index=None, error_step_id="", error_type="other",
                      reason="locator abstain", confidence=None, abstained=True)
        try:
            response = self.client.chat.completions.create(
                model=self.config["model"], messages=messages,
                temperature=self.config["temperature"], max_tokens=self.config["max_tokens"],
                reasoning_effort=self.config["reasoning_effort"],
                response_format={"type": "json_object"},
            )
            raw = _message_text(response.choices[0].message)
            row = json.loads(raw)
            verdict = row.get("verdict")
            if verdict not in {"error", "no_localizable_error", "abstain"}:
                raise ValueError("invalid verdict")
            confidence = float(row["confidence"])
            if not 0 <= confidence <= 1:
                raise ValueError("invalid confidence")
            values.update(reason=str(row.get("reason") or verdict), confidence=confidence)
            if verdict == "error":
                index = row.get("error_step")
                if type(index) is not int:
                    raise ValueError("error_step must be an integer")
                selected = next((s for s in request.window if s.step_index == index), None)
                quote = str(row.get("evidence_quote") or "").strip()
                if selected is None or len(quote) < 8 or quote not in (
                    selected.action_content + "\n" + selected.observation
                ):
                    raise ValueError("unverifiable quoted evidence or out-of-window step")
                if not str(row.get("recommendation") or "").strip():
                    raise ValueError("missing actionable recommendation")
                values.update(error_step_index=index, error_step_id=selected.step_id,
                              error_type=str(row.get("error_type") or "other"), abstained=False)
                values["reason"] += "\nCorrective guidance: " + str(row["recommendation"])
        except Exception as exc:
            values.update(error_step_index=None, error_step_id="", abstained=True,
                          reason=f"locator abstain: {type(exc).__name__}: {exc}")
        attribution = SimpleNamespace(**values, raw_output=raw)
        return freeze_localization(
            locator_backend=self.backend, attribution=attribution,
            trajectory_payload=messages, locator_feedback=values["reason"],
            window_start_step=request.window[0].step_index if request.window else None,
            window_end_step=request.window[-1].step_index if request.window else None,
        )
