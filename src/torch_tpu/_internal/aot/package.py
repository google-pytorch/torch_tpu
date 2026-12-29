# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Packages programs compiled for TPU in AOTInductor's `.pt2` format."""

import json
import operator
import os
import tempfile

import torch
from torch.export import graph_signature
from torch.export.pt2_archive import _package
from torch.export.pt2_archive import constants as pt2_archive_constants
import torch.utils._pytree as pytree
from torch_tpu._internal import errors as tt_errors
from torch_tpu._internal.compile import tpu_torch_compile
from torch_tpu._internal.export import export


def _reject_as_strided_of_inputs(graph_module: torch.fx.GraphModule) -> None:
  """Rejects a program that reads the memory layout of an input or constant.

  `as_strided` returns elements of the buffer under a tensor. For an input that
  is a view, the runner passes a contiguous copy of it to the executable, whose
  buffer doesn't hold the same elements.

  Args:
    graph_module: The graph of the program.
  """
  for module in graph_module.modules():
    if not isinstance(module, torch.fx.GraphModule):
      continue
    # The nodes whose tensors share the buffer of an input or constant.
    views = set()
    for node in module.graph.nodes:
      if node.op == "placeholder":
        views.add(node)
      # A subgraph of a control flow operator gets tensors from the outer
      # graph, any of which may be such a view.
      elif node.op == "call_function" and (
          module is not graph_module or views.intersection(node.all_input_nodes)
      ):
        if "as_strided" in str(node.target):
          raise tt_errors.tt_error(
              NotImplementedError,
              f"unsupported {node.target} of an input or constant of the"
              " program",
          )
        schema = getattr(node.target, "_schema", None)
        # An item of the views that an operator returns is a view.
        if node.target is operator.getitem or (
            schema and any(result.alias_info for result in schema.returns)
        ):
          views.add(node)


def aot_compile_and_package(
    exported_program: torch.export.ExportedProgram,
    *,
    package_path: str | os.PathLike[str],
    model_name: str = "model",
) -> str:
  """Compiles a program for TPU ahead of time and saves it as a `.pt2` package.

  `torch._inductor.aoti_load_package` loads the package, in a TorchTPU runtime
  like the one that compiled it.

  A tensor that the loaded program returns never shares memory with an input of
  the program, even where the program returns a view of the input.

  Args:
    exported_program: The program to compile. For now, it must only take and
      return tensors, not mutate its buffers or inputs, and not draw random
      numbers.
    package_path: Where to save the package: a path that ends with `.pt2`, at
      which no file exists.
    model_name: The name of the program in the package.
      `torch._inductor.aoti_load_package` loads the program named "model", and
      `torch._inductor.package.load_package` a program of any name.

  Returns:
    `package_path`, as a string.
  """
  if not isinstance(exported_program, torch.export.ExportedProgram):
    raise tt_errors.tt_error(
        TypeError,
        "expected exported_program to be a torch.export.ExportedProgram, got"
        f" {type(exported_program).__name__}",
    )
  package_path = os.fspath(package_path)
  if not package_path.endswith(".pt2"):
    raise tt_errors.tt_error(
        ValueError,
        f"expected package_path to end with '.pt2', got {package_path!r}",
    )
  if os.path.lexists(package_path):
    raise tt_errors.tt_error(
        FileExistsError,
        f"expected no file at package_path, got existing {package_path!r}",
    )
  # The files of the program in the package have its name.
  if (
      not model_name
      or model_name == "."
      or ".." in model_name
      or set(model_name) & set("/\\\0")
  ):
    raise tt_errors.tt_error(
        ValueError,
        f"expected model_name to be a file name, got {model_name!r}",
    )
  if model_name.startswith(pt2_archive_constants.CUSTOM_OBJ_FILENAME_PREFIX):
    raise tt_errors.tt_error(
        ValueError,
        "expected model_name not to start with"
        f" {pt2_archive_constants.CUSTOM_OBJ_FILENAME_PREFIX!r}, got"
        f" {model_name!r}",
    )
  # A freshly exported program mutates buffers and inputs in place. This turns
  # each mutation into an output that the signature of the program lists.
  exported_program = exported_program.run_decompositions({})
  signature = exported_program.graph_signature
  for spec in (*signature.input_specs, *signature.output_specs):
    if spec.kind not in (
        graph_signature.InputKind.USER_INPUT,
        graph_signature.InputKind.PARAMETER,
        graph_signature.InputKind.BUFFER,
        graph_signature.InputKind.CONSTANT_TENSOR,
        graph_signature.OutputKind.USER_OUTPUT,
    ) or not isinstance(spec.arg, graph_signature.TensorArgument):
      raise tt_errors.tt_error(
          NotImplementedError,
          f"unsupported {spec.kind.name} ({type(spec.arg).__name__}) in the"
          " signature of the program",
      )
  _reject_as_strided_of_inputs(exported_program.graph_module)

  # The executable takes the parameters, buffers and constant tensors of the
  # program, then its inputs. The weights blob holds the data of the former,
  # each starting at a multiple of 64 bytes.
  state = {
      **exported_program.graph_module.state_dict(),
      **exported_program.state_dict,
      **exported_program.constants,
  }
  constants = []
  weights_blob_size = 0
  arguments = []
  for node, spec in zip(
      exported_program.graph.find_nodes(op="placeholder"),
      signature.input_specs,
      strict=True,
  ):
    tensor = node.meta["val"]
    arguments.append(
        tpu_torch_compile.placeholder(
            list(tensor.shape), tensor.dtype, tensor.requires_grad
        )
    )
    if spec.kind != graph_signature.InputKind.USER_INPUT:
      nbytes = state[spec.target].nbytes
      constants.append({
          "name": node.name,
          "dtype": str(tensor.dtype).removeprefix("torch."),
          "shape": list(tensor.shape),
          "original_fqn": spec.target,
          "blob_offset": weights_blob_size,
          "blob_nbytes": nbytes,
      })
      weights_blob_size += -(-nbytes // 64) * 64

  # The executable takes contiguous tensors in the order of the signature: the
  # runner passes the constants that it loads and the inputs, which it copies
  # if they are views.
  exported_mlir = export.fx_to_mlir(
      exported_program.graph_module.to(torch.accelerator.current_accelerator()),
      args=arguments,
  )
  # The runner returns the outputs of the executable as they are, so the
  # executable must compute exactly the outputs of the program.
  is_noop = isinstance(exported_mlir, export.NoOpExportedMlir)
  num_outputs = 0 if is_noop else len(exported_mlir.unique_output_indices or ())
  if is_noop or num_outputs != len(signature.output_specs):
    raise tt_errors.tt_error(
        NotImplementedError,
        f"expected the program to return distinct tensors, got {num_outputs}"
        f" distinct tensors for {len(signature.output_specs)} outputs",
    )
  if exported_mlir.updates_default_generator_state:
    raise tt_errors.tt_error(
        NotImplementedError,
        "a program that draws random numbers is not supported yet",
    )

  call_spec = exported_program.call_spec
  manifest = {
      "schema_version": tpu_torch_compile.AOT_MANIFEST_SCHEMA_VERSION,
      "model_name": model_name,
      "executable_file": f"{model_name}.pjrt",
      "weights_blob_file": (
          f"{model_name}_weights.blob" if weights_blob_size else ""
      ),
      "weights_blob_size": weights_blob_size,
      "runtime_info": dict(tpu_torch_compile.get_runtime_info()),
      "in_spec": pytree.treespec_dumps(call_spec.in_spec),
      "out_spec": pytree.treespec_dumps(call_spec.out_spec),
      "constants": constants,
  }
  files = {
      # PyTorch's package loader finds a model by its `.wrapper.so` library,
      # and picks the runner from the device key in the metadata next to it.
      f"{model_name}.wrapper.so": b"",
      f"{model_name}.wrapper_metadata.json": (
          json.dumps({
              "AOTI_DEVICE_KEY": "tpu",
              "AOTI_MODEL_NAME": model_name,
          }).encode()
      ),
      f"{model_name}.pjrt": tpu_torch_compile.serialize_executable(
          exported_mlir.executable
      ),
      "tpu_manifest.json": json.dumps(manifest).encode(),
  }
  with tempfile.TemporaryDirectory() as directory:
    paths = []
    for name, contents in files.items():
      paths.append(os.path.join(directory, name))
      with open(paths[-1], "wb") as f:
        f.write(contents)
    if weights_blob_size:
      # PyTorch's package loader gives the `.blob` file of a model to the
      # runner. It can't map an empty file, so constants without data have no
      # file.
      paths.append(os.path.join(directory, manifest["weights_blob_file"]))
      with open(paths[-1], "wb") as f:
        for constant in constants:
          f.seek(constant["blob_offset"])
          tensor = state[constant["original_fqn"]].detach()
          # The bytes of a lazy conjugate or negative view aren't its values.
          tensor = tensor.resolve_conj().resolve_neg().cpu().contiguous()
          f.write(tensor.reshape(-1).view(torch.uint8).numpy().data)
        f.truncate(weights_blob_size)
    _package.package_pt2(package_path, aoti_files={model_name: paths})
  return package_path
