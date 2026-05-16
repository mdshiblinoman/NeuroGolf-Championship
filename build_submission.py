from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
import zipfile

import numpy as np
import onnx
from onnx import TensorProto, helper


ROOT = Path(__file__).resolve().parent
TASK_DIR = ROOT / "neurogolf-2026"
OUT_DIR = ROOT / "generated_models"
ZIP_PATH = ROOT / "submission.zip"

INPUT_SHAPE = [1, 10, 30, 30]


@dataclass(frozen=True)
class Family:
    name: str
    kind: str  # "geom" or "upscale"
    factor: int = 1


def _rot90(g):
    return [list(row) for row in zip(*g[::-1])]


def _rot180(g):
    return [row[::-1] for row in g[::-1]]


def _rot270(g):
    return [list(row) for row in zip(*g)][::-1]


def _flip_h(g):
    return g[::-1]


def _flip_v(g):
    return [row[::-1] for row in g]


def _diag(g):
    return [list(row) for row in zip(*g)]


def _upscale(g, factor: int):
    return [[cell for cell in row for _ in range(factor)] for row in g for _ in range(factor)]


GEOM_FUNCS = {
    "id": lambda g: g,
    "rot90": _rot90,
    "rot180": _rot180,
    "rot270": _rot270,
    "flip_h": _flip_h,
    "flip_v": _flip_v,
    "diag": _diag,
}


def classify_task(task: dict) -> Family | None:
    pairs = task["train"] + task["test"] + task["arc-gen"]
    if not pairs:
        return None

    # Try geometry-only families first.
    for name, fn in GEOM_FUNCS.items():
        if all(fn(p["input"]) == p["output"] for p in pairs):
            return Family(name=name, kind="geom")

    # Try nearest-neighbor upscales (and geometry+upscale) with small factors.
    for factor in (2, 3):
        if all(_upscale(p["input"], factor) == p["output"] for p in pairs):
            return Family(name="id", kind="upscale", factor=factor)
        for name, fn in GEOM_FUNCS.items():
            if all(_upscale(fn(p["input"]), factor) == p["output"] for p in pairs):
                return Family(name=name, kind="upscale", factor=factor)

    return None


def _make_const_int64(name: str, values: list[int], dims: list[int]) -> onnx.TensorProto:
    return helper.make_tensor(name, TensorProto.INT64, dims, values)


def _crop_nodes(initializers: list[onnx.TensorProto], h: int, w: int) -> list[onnx.NodeProto]:
    row_idx_name = f"rows_{h}"
    col_idx_name = f"cols_{w}"
    initializers.append(_make_const_int64(row_idx_name, list(range(h)), [h]))
    initializers.append(_make_const_int64(col_idx_name, list(range(w)), [w]))
    return [
        helper.make_node("Gather", ["input", row_idx_name], ["crop_h"], axis=2),
        helper.make_node("Gather", ["crop_h", col_idx_name], ["crop_hw"], axis=3),
    ]


def _apply_geom(
    family: str,
    h: int,
    w: int,
    initializers: list[onnx.TensorProto],
) -> tuple[list[onnx.NodeProto], str, int, int]:
    nodes: list[onnx.NodeProto] = []
    current = "crop_hw"
    oh, ow = h, w

    if family == "id":
        return nodes, current, oh, ow

    if family == "flip_h":
        name = f"rows_rev_{h}"
        initializers.append(_make_const_int64(name, list(range(h - 1, -1, -1)), [h]))
        nodes.append(helper.make_node("Gather", [current, name], ["geom_out"], axis=2))
        return nodes, "geom_out", oh, ow

    if family == "flip_v":
        name = f"cols_rev_{w}"
        initializers.append(_make_const_int64(name, list(range(w - 1, -1, -1)), [w]))
        nodes.append(helper.make_node("Gather", [current, name], ["geom_out"], axis=3))
        return nodes, "geom_out", oh, ow

    if family == "rot180":
        rows = f"rows_rev_{h}"
        cols = f"cols_rev_{w}"
        initializers.append(_make_const_int64(rows, list(range(h - 1, -1, -1)), [h]))
        initializers.append(_make_const_int64(cols, list(range(w - 1, -1, -1)), [w]))
        nodes.append(helper.make_node("Gather", [current, rows], ["rot_h"], axis=2))
        nodes.append(helper.make_node("Gather", ["rot_h", cols], ["geom_out"], axis=3))
        return nodes, "geom_out", oh, ow

    if family in ("diag", "rot90", "rot270"):
        nodes.append(helper.make_node("Transpose", [current], ["tr"], perm=[0, 1, 3, 2]))
        current = "tr"
        oh, ow = w, h

        if family == "diag":
            nodes.append(helper.make_node("Identity", [current], ["geom_out"]))
            return nodes, "geom_out", oh, ow

        if family == "rot90":
            cols = f"cols_rev_after_tr_{h}"
            initializers.append(_make_const_int64(cols, list(range(h - 1, -1, -1)), [h]))
            nodes.append(helper.make_node("Gather", [current, cols], ["geom_out"], axis=3))
            return nodes, "geom_out", oh, ow

        rows = f"rows_rev_after_tr_{w}"
        initializers.append(_make_const_int64(rows, list(range(w - 1, -1, -1)), [w]))
        nodes.append(helper.make_node("Gather", [current, rows], ["geom_out"], axis=2))
        return nodes, "geom_out", oh, ow

    raise ValueError(f"Unsupported geom family: {family}")


def _pad_to_output(
    initializers: list[onnx.TensorProto],
    src_name: str,
    out_h: int,
    out_w: int,
) -> list[onnx.NodeProto]:
    if out_h > 30 or out_w > 30:
        raise ValueError("Output exceeds 30x30 grid limit")
    pads_name = f"pads_{out_h}_{out_w}"
    pads = [0, 0, 0, 0, 0, 0, 30 - out_h, 30 - out_w]
    initializers.append(_make_const_int64(pads_name, pads, [8]))
    return [helper.make_node("Pad", [src_name, pads_name], ["output"], mode="constant")]


def build_model_for_task(task: dict, family: Family) -> onnx.ModelProto:
    pairs = task["train"] + task["test"] + task["arc-gen"]
    h = len(pairs[0]["input"])
    w = len(pairs[0]["input"][0])

    initializers: list[onnx.TensorProto] = []
    nodes: list[onnx.NodeProto] = []
    nodes.extend(_crop_nodes(initializers, h, w))

    geom_nodes, geom_out, gh, gw = _apply_geom(family.name, h, w, initializers)
    nodes.extend(geom_nodes)

    final_name = geom_out
    oh, ow = gh, gw

    if family.kind == "upscale":
        factor = family.factor
        weights = np.ones((10, 1, factor, factor), dtype=np.float32)
        w_name = f"up_w_{factor}"
        initializers.append(onnx.numpy_helper.from_array(weights, name=w_name))
        nodes.append(
            helper.make_node(
                "ConvTranspose",
                [final_name, w_name],
                ["upscaled"],
                strides=[factor, factor],
                pads=[0, 0, 0, 0],
                kernel_shape=[factor, factor],
                group=10,
            )
        )
        final_name = "upscaled"
        oh *= factor
        ow *= factor

    nodes.extend(_pad_to_output(initializers, final_name, oh, ow))

    input_tensor = helper.make_tensor_value_info("input", TensorProto.FLOAT, INPUT_SHAPE)
    output_tensor = helper.make_tensor_value_info("output", TensorProto.FLOAT, INPUT_SHAPE)
    graph = helper.make_graph(nodes, "task_model", [input_tensor], [output_tensor], initializer=initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_operatorsetid("", 13)], producer_name="neurogolf-auto")
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    solved: list[Path] = []
    unsolved: list[str] = []

    for task_path in sorted(TASK_DIR.glob("task*.json")):
        task = json.loads(task_path.read_text())
        family = classify_task(task)
        if family is None:
            unsolved.append(task_path.name)
            continue
        try:
            model = build_model_for_task(task, family)
        except ValueError:
            unsolved.append(task_path.name)
            continue
        out_path = OUT_DIR / task_path.with_suffix(".onnx").name
        onnx.save(model, out_path)
        solved.append(out_path)

    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for model_path in solved:
            zf.write(model_path, arcname=model_path.name)

    print(f"Solved {len(solved)} tasks")
    print(f"Unsolved {len(unsolved)} tasks")
    if unsolved:
        print("First unsolved:", unsolved[:20])


if __name__ == "__main__":
    main()