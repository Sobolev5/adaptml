"""Static discovery and explicit execution for AdaptML tools. Not an OS sandbox."""

import ast
import contextlib
import io
import json
import sys

TYPES = {"str": "string", "int": "integer", "float": "number", "bool": "boolean"}


def inspect_source(source):
    if len(source.encode("utf-8")) > 131072:
        raise ValueError("Python source exceeds 128 KB")
    tree = ast.parse(source)
    tools = []
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef) or node.name.startswith("_"):
            continue
        if (
            node.decorator_list
            or node.args.vararg
            or node.args.kwarg
            or node.args.posonlyargs
            or node.args.kwonlyargs
        ):
            continue
        description = ast.get_docstring(node)
        if not description:
            continue
        properties, required = {}, []
        defaults = [None] * (
            len(node.args.args) - len(node.args.defaults)
        ) + node.args.defaults
        for arg, default in zip(node.args.args, defaults):
            if (
                not isinstance(arg.annotation, ast.Name)
                or arg.annotation.id not in TYPES
            ):
                break
            schema = {"type": TYPES[arg.annotation.id]}
            if default is None:
                required.append(arg.arg)
            else:
                schema["default"] = ast.literal_eval(default)
            properties[arg.arg] = schema
        else:
            tools.append(
                {
                    "name": node.name,
                    "description": description[:1500],
                    "parameters": {
                        "type": "object",
                        "properties": properties,
                        "required": required,
                        "additionalProperties": False,
                    },
                    "enabled": False,
                    "confirm": True,
                    "source": source,
                }
            )
    if not tools:
        raise ValueError(
            "No supported functions. Use public def functions with docstrings and str/int/float/bool annotations, without decorators or *args."
        )
    if len(tools) > 24:
        raise ValueError("At most 24 functions per file")
    return tools


def validate(schema, args):
    if not isinstance(args, dict):
        raise ValueError("Arguments must be an object")
    props = schema["properties"]
    if set(args) - set(props) or set(schema.get("required", [])) - set(args):
        raise ValueError("Unknown or missing arguments")
    for name, value in args.items():
        expected = props[name]["type"]
        valid = {
            "string": type(value) is str,
            "integer": type(value) is int,
            "number": type(value) in (int, float),
            "boolean": type(value) is bool,
        }
        if not valid.get(expected, False) or (
            "enum" in props[name] and value not in props[name]["enum"]
        ):
            raise ValueError("Invalid argument: " + name)


def simulation(state, name, args):
    after = json.loads(json.dumps(state))
    if name == "get_door_state":
        return {"door_id": args["door_id"], "open": after["door_open"]}, after
    if name == "open_door":
        after["door_open"] = True
        return {"door_id": args["door_id"], "open": True}, after
    if name == "close_door":
        after["door_open"] = False
        return {"door_id": args["door_id"], "open": False}, after
    if name == "set_light":
        after["lights"][args["room"]] = args["on"]
        return {"room": args["room"], "on": args["on"]}, after
    if name == "get_light_state":
        return {"room": args["room"], "on": after["lights"][args["room"]]}, after
    raise ValueError("Unknown simulation tool")


def dispatch(request):
    if request["operation"] == "inspect":
        return {"tools": inspect_source(request["source"])}
    tool, args = request["tool"], request["arguments"]
    validate(tool["parameters"], args)
    if request["environment"] == "simulation":
        if tool.get("source"):
            raise ValueError("Imported functions require Connected mode")
        result, state = simulation(request["state"], tool["name"], args)
        return {"result": result, "state": state}
    if request["environment"] != "connected" or not tool.get("source"):
        raise ValueError("No connected Python implementation")
    declared = {t["name"]: t for t in inspect_source(tool["source"])}
    if (
        tool["name"] not in declared
        or declared[tool["name"]]["parameters"] != tool["parameters"]
    ):
        raise ValueError("Function declaration changed")
    namespace = {"__name__": "adaptml_user_tools"}
    # This branch is reached only after explicit execution approval in the host.
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(
        io.StringIO()
    ):
        exec(compile(tool["source"], "<approved-python-tool>", "exec"), namespace)
        result = namespace[tool["name"]](**args)
    json.dumps(result, allow_nan=False)
    return {"result": result, "state": request["state"]}


if __name__ == "__main__":
    try:
        response = dispatch(json.loads(sys.stdin.buffer.readline().decode("utf-8")))
        text = json.dumps(response, ensure_ascii=True, allow_nan=False)
        if len(text) > 1048576:
            raise ValueError("Tool result exceeds 1 MB")
    except Exception as error:
        text = json.dumps({"error": str(error)}, ensure_ascii=True)
    sys.stdout.write(text)
