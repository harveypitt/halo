from math import isfinite


def openrouter_cost(usage):
    charge = usage.get("cost")
    if charge is None:
        return None
    if not usage.get("is_byok"):
        return charge
    details = usage.get("cost_details") or {}
    upstream = details.get("upstream_inference_cost")
    if upstream is None:
        parts = [details.get(f"upstream_inference_{part}_cost") for part in ("prompt", "completions")]
        if None in parts:
            return None
        upstream = sum(parts)
    return charge + upstream


def check_router_budget(costs, total_clips, budget):
    if budget is None:
        return
    if not isfinite(budget) or budget <= 0:
        raise ValueError("OpenRouter budget must be positive and finite")
    if not costs:
        return
    if any(cost is None or not isfinite(cost) or cost < 0 for cost in costs):
        raise RuntimeError("Stopping: OpenRouter did not report a valid cost for every completed clip")
    spent = sum(costs)
    projected = spent / len(costs) * total_clips
    if spent >= budget or projected > budget:
        raise RuntimeError(
            f"Stopping: OpenRouter spent ${spent:.4f} and projects ${projected:.4f} against a ${budget:.4f} cap"
        )
