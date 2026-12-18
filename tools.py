"""The three tools the agent can call.

Each tool has:
  * a plain Python function that does the work, and
  * a JSON schema (name, description, parameters) that is sent to the model
    so it knows the tool exists and how to call it.
"""

import ast
import json
import math
import operator
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

DATA_FILE = Path(__file__).parent / "data" / "orders.json"


# ---------------------------------------------------------------------------
# Tool 1: calculator (safe, no eval)
# ---------------------------------------------------------------------------
# Instead of eval(), the expression is parsed into a syntax tree with
# ast.parse() and only the node types listed below are allowed. Anything
# else (names, attribute access, function calls we did not allow, imports...)
# raises an error, so model text can never run arbitrary code.

_BINARY_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCTIONS = {
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,      # log(x) or log(x, base)
    "log10": math.log10,
    "exp": math.exp,
    "abs": abs,
    "round": round,
    "floor": math.floor,
    "ceil": math.ceil,
}
_CONSTANTS = {"pi": math.pi, "e": math.e}
_MAX_EXPONENT = 1000  # stops things like 9**9**9 from freezing the app


def _eval_node(node):
    """Recursively evaluate one node of the syntax tree."""
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) \
            and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.Name) and node.id in _CONSTANTS:
        return _CONSTANTS[node.id]
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPS:
        left, right = _eval_node(node.left), _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > _MAX_EXPONENT:
            raise ValueError("exponent too large")
        return _BINARY_OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_node(node.operand))
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id in _FUNCTIONS and not node.keywords):
        args = [_eval_node(a) for a in node.args]
        return _FUNCTIONS[node.func.id](*args)
    raise ValueError(f"unsupported expression element: {type(node).__name__}")


def calculator(expression: str) -> dict:
    """Safely evaluate an arithmetic expression such as '(12.5*4)/3'."""
    try:
        expression = expression.replace("^", "**")  # models often write ^ for power
        tree = ast.parse(expression, mode="eval")
        result = _eval_node(tree)
        if isinstance(result, float) and result.is_integer():
            result = int(result)
        return {"expression": expression, "result": result}
    except ZeroDivisionError:
        return {"error": "division by zero"}
    except (SyntaxError, ValueError, TypeError, OverflowError) as exc:
        return {"error": f"could not evaluate '{expression}': {exc}"}


# ---------------------------------------------------------------------------
# Tool 2: lookup over a small JSON file of orders
# ---------------------------------------------------------------------------
def _load_orders() -> dict:
    with open(DATA_FILE, encoding="utf-8") as f:
        return json.load(f)


def lookup_order(order_id: str) -> dict:
    """Return the record for one order ID, e.g. 'A1001'."""
    orders = _load_orders()
    key = order_id.strip().upper()
    if key in orders:
        return {"order_id": key, **orders[key]}
    return {"error": f"no order with ID '{order_id}'"}


# ---------------------------------------------------------------------------
# Tool 3: current date and time
# ---------------------------------------------------------------------------
def get_current_datetime(timezone: str = "UTC") -> dict:
    """Return the current date and time in an IANA timezone like 'Africa/Cairo'."""
    try:
        now = datetime.now(ZoneInfo(timezone))
    except (ZoneInfoNotFoundError, ValueError):
        return {"error": f"unknown timezone '{timezone}'"}
    return {
        "timezone": timezone,
        "date": now.strftime("%Y-%m-%d"),
        "time": now.strftime("%H:%M:%S"),
        "weekday": now.strftime("%A"),
        "iso": now.isoformat(timespec="seconds"),
    }


# ---------------------------------------------------------------------------
# Schemas sent to the model (OpenAI "tools" format)
# ---------------------------------------------------------------------------
TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": (
                "Evaluate an arithmetic expression exactly. Use it for any math. "
                "Supports + - * / // % ** and sqrt, sin, cos, tan, log, log10, "
                "exp, abs, round, floor, ceil, pi, e."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "The expression, e.g. '(1200*0.15)+sqrt(16)'",
                    }
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "lookup_order",
            "description": (
                "Look up a customer order by its order ID and return the customer, "
                "items, total, status and delivery date."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "description": "The order ID, e.g. 'A1001'",
                    }
                },
                "required": ["order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_current_datetime",
            "description": "Get the current date, time and weekday in a given timezone.",
            "parameters": {
                "type": "object",
                "properties": {
                    "timezone": {
                        "type": "string",
                        "description": "IANA timezone name, e.g. 'UTC' or 'Africa/Cairo'. Defaults to UTC.",
                    }
                },
                "required": [],
            },
        },
    },
]

# Maps the name the model uses to the Python function we run.
TOOL_FUNCTIONS = {
    "calculator": calculator,
    "lookup_order": lookup_order,
    "get_current_datetime": get_current_datetime,
}


def run_tool(name: str, arguments_json: str) -> str:
    """Run the tool the model asked for and return the result as a JSON string."""
    func = TOOL_FUNCTIONS.get(name)
    if func is None:
        return json.dumps({"error": f"unknown tool '{name}'"})
    try:
        args = json.loads(arguments_json or "{}")
        if not isinstance(args, dict):
            raise ValueError("arguments must be a JSON object")
        result = func(**args)
    except (json.JSONDecodeError, TypeError, ValueError) as exc:
        result = {"error": f"bad arguments for {name}: {exc}"}
    return json.dumps(result)
