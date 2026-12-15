#!/usr/bin/env python3
# The MIT License (MIT)
#
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES
#
# Permission is hereby granted, free of charge, to any person obtaining a copy of
# this software and associated documentation files (the "Software"), to deal in
# the Software without restriction, including without limitation the rights to
# use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of
# the Software, and to permit persons to whom the Software is furnished to do so,
# subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
# FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
# COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
# IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
# CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

"""Regenerate serialized DALI pipelines embedded in src/dali_executor/test_data.h.

Only the arrays named on the command line are rewritten. Some arrays were serialized by older
DALI versions and are kept on purpose, so that the tests also cover loading old pipelines.
Regenerate an array only when the current DALI can no longer load it.

Run it with the DALI version from the DALI_VERSION file installed, for example:

    python3 src/dali_executor/test/generate_test_data.py scale_pipeline_str

Without arguments, it lists the arrays it can write and which of them it wrote.
Pipelines that use the GPU need a GPU to be serialized.
"""

import argparse
import dataclasses
import pathlib
import re
import sys
from typing import Callable

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
HEADER = REPO_ROOT / "src" / "dali_executor" / "test_data.h"
SCRIPT = pathlib.Path(__file__).resolve().relative_to(REPO_ROOT).as_posix()

# A fixed seed keeps the output reproducible; none of the pipelines is random.
SEED = 1


def rn50_pipeline():
    """ResNet-50 preprocessing: decode, resize to 224x224, normalize, CHW float."""
    from nvidia.dali import fn, pipeline_def, types

    @pipeline_def(batch_size=3, num_threads=1, device_id=0, seed=SEED)
    def pipe():
        jpegs = fn.external_source(name="DALI_INPUT_0", device="cpu")
        images = fn.decoders.image(jpegs, device="mixed", output_type=types.RGB)
        images = fn.resize(images, resize_x=224, resize_y=224)
        return fn.crop_mirror_normalize(
            images,
            crop=(224, 224),
            mean=[123.675, 116.28, 103.53],
            std=[58.395, 57.12, 57.375],
            output_layout="CHW",
            dtype=types.FLOAT,
        )

    return pipe()


def cpu_scale_pipeline():
    """Multiplies the input by 2 in a CPU-only pipeline."""
    from nvidia.dali import fn, pipeline_def, types

    @pipeline_def(batch_size=4, num_threads=2, device_id=None, seed=SEED)
    def pipe():
        return fn.external_source(name="INPUT0", dtype=types.FLOAT, ndim=2) * 2

    return pipe()


def scale_pipeline():
    """Multiplies the input by 2 on the CPU, in a pipeline with a GPU."""
    from nvidia.dali import fn, pipeline_def

    @pipeline_def(batch_size=2, num_threads=1, device_id=0, seed=SEED)
    def pipe():
        return fn.external_source(name="INPUT0", device="cpu") * 2

    return pipe()


@dataclasses.dataclass
class Entry:
    array: str
    """Name of the byte array in test_data.h."""
    length: str | None
    """Name of the variable that holds the array's length, if there is one."""
    build: Callable


ENTRIES = {
    e.array: e
    for e in [
        Entry("rn50_gpu_dali_chr", "rn50_gpu_dali_len", rn50_pipeline),
        Entry("cpu_scale_pipeline_str", None, cpu_scale_pipeline),
        Entry("scale_pipeline_str", "scale_pipeline_len", scale_pipeline),
    ]
}

PROVENANCE = "// Serialized with DALI {version} by {script}."


def array_pattern(name):
    """Matches an array, with the provenance comment this script writes above it, if any."""
    return re.compile(
        r"^(?P<provenance>// Serialized with DALI (?P<version>\S+) by [^\n]*\n)?"
        rf"(?P<decl>(?:const )?unsigned char {name}\[\] = \{{)(?P<body>.*?)\}};$",
        re.MULTILINE | re.DOTALL,
    )


def format_bytes(data):
    rows = (data[i : i + 16] for i in range(0, len(data), 16))
    return "\n".join("    " + " ".join(f"0x{b:02x}," for b in row) for row in rows)


def replace_array(text, entry, data, version):
    matches = list(array_pattern(entry.array).finditer(text))
    if len(matches) != 1:
        sys.exit(f"Expected one array named {entry.array} in {HEADER}, found {len(matches)}.")
    m = matches[0]
    provenance = PROVENANCE.format(version=version, script=SCRIPT)
    new = f"{provenance}\n{m['decl']}\n{format_bytes(data)}\n}};"
    text = text[: m.start()] + new + text[m.end() :]
    if entry.length:
        length = re.compile(rf"^(unsigned int {entry.length} = )\d+;$", re.MULTILINE)
        text, n = length.subn(rf"\g<1>{len(data)};", text)
        if n != 1:
            sys.exit(f"Expected one variable named {entry.length} in {HEADER}, found {n}.")
    return text


def disable_origin_tracing():
    """Keep the operators' source locations (file, line) out of the serialized pipelines.

    DALI records them for error messages. In test data they would only add local paths, which
    also change with every edit of this script.
    """
    try:
        from nvidia.dali._utils import dali_trace
    except ImportError:
        return  # This DALI version doesn't record them; serialize() checks that.
    dali_trace.set_tracing(enabled=False)


def serialize(entry):
    data = entry.build().serialize()
    if b"_origin_stack" in data or str(REPO_ROOT).encode() in data:
        sys.exit(f"The serialized {entry.array} contains local source locations; not writing it.")
    return data


def list_arrays(text):
    for name in ENTRIES:
        m = array_pattern(name).search(text)
        if m is None:
            state = "missing from the header"
        elif m["version"]:
            state = f"serialized with DALI {m['version']} by this script"
        else:
            state = "kept as is (not written by this script)"
        print(f"{name:24} {state}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("arrays", nargs="*", metavar="ARRAY", help="names of arrays to regenerate")
    parser.add_argument(
        "--any-dali-version",
        action="store_true",
        help="serialize with the installed DALI even if it isn't the version in DALI_VERSION",
    )
    args = parser.parse_args()

    text = HEADER.read_text()
    if not args.arrays:
        list_arrays(text)
        return
    unknown = [a for a in args.arrays if a not in ENTRIES]
    if unknown:
        sys.exit(f"Unknown arrays: {', '.join(unknown)}. Known: {', '.join(ENTRIES)}.")

    import nvidia.dali

    version = nvidia.dali.__version__
    expected = (REPO_ROOT / "DALI_VERSION").read_text().strip()
    if version != expected and not args.any_dali_version:
        sys.exit(
            f"DALI {version} is installed, but DALI_VERSION says {expected}. "
            "Install that version, or pass --any-dali-version."
        )

    disable_origin_tracing()
    arrays_before = re.findall(r"unsigned char (\w+)\[\]", text)
    for name in args.arrays:
        entry = ENTRIES[name]
        data = serialize(entry)
        text = replace_array(text, entry, data, version)
        print(f"{name}: {len(data)} bytes")
    if re.findall(r"unsigned char (\w+)\[\]", text) != arrays_before:
        sys.exit(f"Rewriting {HEADER} would add or remove arrays; not writing it.")
    HEADER.write_text(text)


if __name__ == "__main__":
    main()
