"""Is a MiniMax-H3 V100 node switched on in the workflow that is running right now?

The video VAE is not connected to the node, so the VAE part asks here. The answer comes from the workflow itself and not
from the last run: the same VAE in a workflow without the node must behave as if this repository were not installed.
"""
NODE_ID = "MiniMaxH3V100"
_linked = {}        # node id -> last value of an `enabled` input that is fed by another node


def remember(node_id, enabled):
    _linked[str(node_id)] = bool(enabled)


def in_graph(prompt):
    for node_id, node in prompt.items():
        if node.get("class_type") == NODE_ID:
            enabled = node.get("inputs", {}).get("enabled", True)
            if isinstance(enabled, list):
                enabled = _linked.get(str(node_id), False)
            if enabled:
                return True
    return False


def running_prompt():
    try:
        from comfy_execution.utils import get_executing_context
        from server import PromptServer
        context = get_executing_context()
        if context is None:
            return None
        for item in list(PromptServer.instance.prompt_queue.currently_running.values()):
            if item[1] == context.prompt_id:
                return item[2]
    except (ImportError, AttributeError, IndexError, TypeError):
        pass
    return None


def active():
    prompt = running_prompt()
    return prompt is not None and in_graph(prompt)
