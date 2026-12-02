# Third-party components

This snapshot vendors the exact code used by the experiment runners. Preserve
the upstream notices and licenses in each directory.

| Directory | Upstream | Snapshot commit |
| --- | --- | --- |
| `integrations/openhands-benchmarks` | `https://github.com/OpenHands/benchmarks.git` | `4e5469e0caaf54d1ad827d18b524bdfb79d58430` |
| `third_party/software-agent-sdk` | `https://github.com/OpenHands/software-agent-sdk.git` | `8a6a2306c598766618ad98027334a728bddfc27d` |
| `third_party/vLLM-Hook` | `https://github.com/IBM/vLLM-Hook.git` | `b231025763f13e33588a0dddff0d04bd5910ab32` |
| AgentTracer-v2 | Not redistributed: the supplied upstream snapshot had no top-level license. `mica/error_locator/tracerv2_locator.py` is the release adapter; obtain upstream code separately only after confirming redistribution terms. | paper/method reference only |

The benchmark integration also contains its expected SDK workspace at
`integrations/openhands-benchmarks/vendor/software-agent-sdk`, so `uv sync`
does not depend on an undeclared sibling checkout.

Absence of a license is not treated as permission. The unlicensed AgentTracer
snapshot was removed from the public release payload on 2026-08-20; no runtime
module imports it.
