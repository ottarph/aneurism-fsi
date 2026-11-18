"""Copy the time steps in [t_min, t_max] of a VTX (ADIOS2 BP) file of dolfinx to a new, smaller BP4 file.

For the VTX output of runs before fenicsx_fsi_solver 4b538e0; aneurismFSI.py now writes VTKHDF, which this
does not read.

A file written with VTXMeshPolicy.reuse, as by aneurismFSI.py, has the mesh only in its first step, so
the last mesh before t_min is written into the first copied step. The blocks of the writing ranks are
kept as they are, so ParaView reads the copy as the original. Run in serial, e.g.

    python trim_vtx.py output/pv/run.bp output/pv/run_0.9-1.bp --t-min 0.9 --t-max 1.0

and the same for run_p.bp. The cell tags file has only the start time, which ParaView shows at every
time, and needs no trimming.
"""

import argparse

import adios2
import numpy as np

# Variables of the mesh, which VTXMeshPolicy.reuse writes only in the first step
MESH_VARIABLES = {"NumberOfEntities", "NumberOfNodes", "connectivity", "geometry", "types"}

_DTYPES = {
    "int8_t": np.int8,
    "int16_t": np.int16,
    "int32_t": np.int32,
    "int64_t": np.int64,
    "uint8_t": np.uint8,
    "uint16_t": np.uint16,
    "uint32_t": np.uint32,
    "uint64_t": np.uint64,
    "float": np.float32,
    "double": np.float64,
}


def read_variable(engine, io, name):
    """(kind, blocks) of variable ``name`` in the current step, a list with an array per block."""
    var = io.inquire_variable(name)
    dtype = _DTYPES[var.type()]
    infos = engine.blocks_info(name, engine.current_step())
    if var.shape_id() == adios2.bindings.ShapeID.GlobalValue:
        # Written by every rank, all with the same value: keep one
        value = np.empty(1, dtype=dtype)
        engine.get(var, value, adios2.bindings.Mode.Sync)
        return "global_value", [value]
    if infos[0]["IsValue"] == "True":
        # A local value, a scalar per rank, which is read as a global array of a value per block
        values = np.empty(var.shape()[0], dtype=dtype)
        engine.get(var, values, adios2.bindings.Mode.Sync)
        return "local_value", list(values)
    if var.shape_id() != adios2.bindings.ShapeID.LocalArray:
        raise NotImplementedError(f"{name}: {var.shape_id()} variables are not supported")
    blocks = []
    for i, info in enumerate(infos):
        count = [int(c) for c in info["Count"].split(",")] if info["Count"] else []
        block = np.empty(count, dtype=dtype)
        var.set_block_selection(i)
        engine.get(var, block, adios2.bindings.Mode.Sync)
        blocks.append(block)
    return "local_array", blocks


def write_variable(engine, io, name, kind, blocks):
    """Write variable ``name`` of ``read_variable`` in the current step, defining it on first use."""
    var = io.inquire_variable(name)
    if kind == "global_value":
        if var is None:
            var = io.define_variable(name, blocks[0], [], [], [], False)
        engine.put(var, blocks[0], adios2.bindings.Mode.Sync)
    elif kind == "local_value":
        if var is None:
            var = io.define_variable(name, np.array([blocks[0]]), [adios2.LocalValueDim], [], [], False)
        for value in blocks:
            engine.put(var, np.array([value]), adios2.bindings.Mode.Sync)
    else:
        if var is None:
            var = io.define_variable(name, blocks[0], [], [], list(blocks[0].shape), False)
        for block in blocks:
            var.set_selection([[], list(block.shape)])
            engine.put(var, np.ascontiguousarray(block), adios2.bindings.Mode.Sync)


def trim_vtx(input_path, output_path, t_min, t_max, tol=1e-9):
    """Copy the steps of ``input_path`` with time in [t_min - tol, t_max + tol] to ``output_path``."""
    adios = adios2.Adios()
    io_in = adios.declare_io("in")
    io_out = adios.declare_io("out")
    io_out.set_engine("BP4")

    reader = io_in.open(str(input_path), adios2.bindings.Mode.Read)
    writer = io_out.open(str(output_path), adios2.bindings.Mode.Write)
    mesh = {}  # the last mesh read, name -> (kind, blocks)
    mesh_written = False
    times = []
    while reader.begin_step() == adios2.bindings.StepStatus.OK:
        names = set(io_in.available_variables())
        for name in names & MESH_VARIABLES:
            mesh[name] = read_variable(reader, io_in, name)
        _, (t,) = read_variable(reader, io_in, "step")
        t = float(t[0])
        if t_min - tol <= t <= t_max + tol:
            if not times:
                for name in io_in.available_attributes():  # vtk.xml
                    attribute = io_in.inquire_attribute(name)
                    io_out.define_attribute(
                        name, attribute.data_string() if attribute.type() == "string" else attribute.data()
                    )
            writer.begin_step()
            to_write = names | (MESH_VARIABLES if not mesh_written else set())
            for name in sorted(to_write):
                kind, blocks = mesh[name] if name in MESH_VARIABLES else read_variable(reader, io_in, name)
                write_variable(writer, io_out, name, kind, blocks)
            mesh_written = True
            writer.end_step()
            times.append(t)
        reader.end_step()
        if t > t_max + tol:
            break
    reader.close()
    writer.close()
    return times


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", help="VTX file (.bp directory) to read")
    parser.add_argument("output", help="VTX file (.bp directory) to write")
    parser.add_argument("--t-min", type=float, default=-np.inf)
    parser.add_argument("--t-max", type=float, default=np.inf)
    args = parser.parse_args()
    times = trim_vtx(args.input, args.output, args.t_min, args.t_max)
    if times:
        print(f"Copied {len(times)} steps, t = {times[0]:g} to {times[-1]:g}, to {args.output}")
    else:
        print(f"No steps of {args.input} in [{args.t_min:g}, {args.t_max:g}]")
