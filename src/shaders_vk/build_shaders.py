#!/usr/bin/env python3
"""Turns each .vert, .frag and .comp here into a committed header with its SPIR-V, e.g. Render.vert into Render.vert.h.

    python build_shaders.py                          build all
    python build_shaders.py Render.vert Edge.frag    build these
    python build_shaders.py check                    fail if a header is out of date or wrong

Both modes also validate the SPIR-V and compare what it binds with the tables below.
Needs the NDK named below, under ANDROID_HOME or ANDROID_SDK_ROOT, or GLSLC set to its glslc.
"""
import hashlib
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
STAGES = ('.vert', '.frag', '.comp')

# One version, or two machines make different headers; after changing it, build all.
NDK = '28.0.13004108'

# The layouts every .vert and .frag shares with the C++ side (GPU3D_Vulkan_Types.h), as (offset, type).
CONFIG = [(0, 'vec2'), (8, 'int'), (16, 'vec4[32]'), (528, 'vec4[8]'), (656, 'vec4'), (672, 'float[34]'),
          (1216, 'int'), (1220, 'int'), (1224, 'float')]
PUSH = [(0, 'float'), (4, 'int'), (8, 'int'), (12, 'int'), (16, 'int'), (20, 'float'), (24, 'float'), (28, 'int')]
BINDINGS = {
    (0, 0): ('Config', CONFIG),
    (0, 1): ('TexMem', 'usampler2D'),
    (0, 2): ('TexPalMem', 'sampler2D'),
    (0, 3): ('Edges', 'readonly buffer'),
    (0, 4): ('TexHeap', 'usampler2D'),
    (0, 5): ('TexColor', 'sampler2D'),
    (0, 6): ('TexUpscaled', 'usampler2D'),
    (1, 0): ('Depth', 'sampler2D'),
    (1, 1): ('Attributes', 'sampler2D'),
}
# The readback's own (GPU3D_Vulkan_Readback.cpp), the only .comp.
COMPUTE_PUSH = [(0, 'ivec2'), (8, 'int')]
COMPUTE_BINDINGS = {
    (0, 0): ('Color', 'texture2D'),
    (0, 1): ('Pixels', 'buffer'),
}
# A shader may read fewer components than the vertex has.
INPUTS = {0: ('uint', 4), 1: ('uint', 4), 2: ('int', 2), 3: ('int', 3), 4: ('uint', 1)}


class ShaderError(Exception):
    pass


def find_glslc():
    glslc = os.environ.get('GLSLC')
    if not glslc:
        sdk = os.environ.get('ANDROID_HOME') or os.environ.get('ANDROID_SDK_ROOT')
        found = sorted(Path(sdk).glob(f'ndk/{NDK}/shader-tools/*/glslc*')) if sdk else []
        if not found:
            sys.exit(f'NDK {NDK} not found: set ANDROID_HOME to an SDK that has it '
                     f'(sdkmanager "ndk;{NDK}"), or GLSLC to its glslc')
        glslc = found[0]
    glslc = Path(glslc).resolve()
    # ndk/<version>/shader-tools/<host>/glslc
    properties = glslc.parent.parent.parent / 'source.properties'
    text = properties.read_text() if properties.is_file() else ''
    revision = re.search(r'Pkg\.Revision\s*=\s*(\S+)', text)
    if not revision or revision[1] != NDK:
        sys.exit(f'{glslc} is from {"NDK " + revision[1] if revision else "no NDK"}, but the shaders are built with '
                 f'NDK {NDK}: another version makes other SPIR-V')
    return glslc


def run(tool, *args):
    result = subprocess.run([tool, *args], capture_output=True, text=True, encoding='utf-8', errors='replace')
    if result.returncode != 0:
        raise ShaderError((result.stderr + result.stdout).strip() or f'{Path(tool).name} failed')
    return result.stdout


def with_includes(path, seen):
    """The names and text of a source and all it includes, each file once."""
    if path in seen:
        return b''
    seen.add(path)
    if not path.is_file():
        raise ShaderError(f'{path.name} not found')
    text = path.read_bytes().replace(b'\r\n', b'\n')
    out = path.name.encode() + b'\0' + text + b'\0'
    for name in re.findall(rb'^[ \t]*#[ \t]*include[ \t]+["<]([^">]+)[">]', text, re.M):
        out += with_includes(path.parent / name.decode(), seen)
    return out


def compile_shader(glslc, source):
    """The final SPIR-V and its disassembly."""
    def tool(name):
        return glslc.with_name(name + glslc.suffix)

    with tempfile.TemporaryDirectory() as tmp:
        raw, final = Path(tmp, 'raw.spv'), Path(tmp, 'final.spv')
        run(glslc, '--target-env=vulkan1.1', '-O0', '-Werror', '-o', raw, source)
        run(tool('spirv-opt'), '--target-env=vulkan1.1', '-O', '--strip-debug', raw, '-o', final)
        run(tool('spirv-val'), '--target-env', 'vulkan1.1', final)
        return final.read_bytes(), run(tool('spirv-dis'), '--raw-id', '--no-indent', '--no-header', final)


class Module:
    """What reflect() needs from a spirv-dis listing."""

    def __init__(self, listing):
        self.ops = {}  # id: (op, args)
        self.decorations = {}  # id, or (struct id, member): {decoration: value}
        for line in listing.splitlines():
            words = line.split()
            if len(words) > 2 and words[1] == '=':
                self.ops[words[0]] = (words[2], words[3:])
            elif words and words[0] == 'OpDecorate':
                self.decorations.setdefault(words[1], {})[words[2]] = words[3:]
            elif words and words[0] == 'OpMemberDecorate':
                self.decorations.setdefault((words[1], int(words[2])), {})[words[3]] = words[4:]

    def number(self, target, decoration):
        value = self.decorations.get(target, {}).get(decoration)
        return int(value[0]) if value else None

    def variables(self):
        """(id, storage class, type id) of each global variable."""
        for name, (op, args) in self.ops.items():
            if op == 'OpVariable' and args[1] != 'Function':
                yield name, args[1], self.ops[args[0]][1][1]

    def type_name(self, type_id):
        """The type as GLSL spells it."""
        op, args = self.ops[type_id]
        if op == 'OpTypeFloat':
            return 'float'
        if op == 'OpTypeInt':
            return 'int' if args[1] == '1' else 'uint'
        if op == 'OpTypeVector':
            return {'float': 'vec', 'int': 'ivec', 'uint': 'uvec'}[self.type_name(args[0])] + args[1]
        if op == 'OpTypeArray':
            return f'{self.type_name(args[0])}[{self.ops[args[1]][1][1]}]'
        if op == 'OpTypeSampledImage':
            return self.type_name(args[0]).replace('texture', 'sampler', 1)
        if op == 'OpTypeImage':
            kind, dim, _, arrayed, samples, sampled = args[:6]
            prefix = {'float': '', 'int': 'i', 'uint': 'u'}[self.type_name(kind)]
            return (prefix + ('texture' if sampled == '1' else 'image') + dim
                    + ('MS' if samples == '1' else '') + ('Array' if arrayed == '1' else ''))
        return op

    def members(self, struct):
        """A block as (offset, type), with uint as int: the bytes are the same."""
        return [(self.number((struct, i), 'Offset'), self.type_name(t).replace('uint', 'int'))
                for i, t in enumerate(self.ops[struct][1])]

    def is_read_only(self, variable, struct):
        return 'NonWritable' in self.decorations.get(variable, {}) or all(
            'NonWritable' in self.decorations.get((struct, i), {}) for i in range(len(self.ops[struct][1])))


def compare_block(name, got, want, errors):
    if got != want:
        wrong = [f'has {g}, not {w}' for g, w in zip(got, want) if g != w]
        errors.append(f'{name}: ' + (wrong[0] if wrong else f'has {len(got)} members, not {len(want)}'))


def check_binding(module, variable, storage, type_id, bindings, errors):
    where = (module.number(variable, 'DescriptorSet'), module.number(variable, 'Binding'))
    label = f'set {where[0]} binding {where[1]}'
    if where not in bindings:
        errors.append(f'{label} is not in the layout')
        return label
    name, want = bindings[where]
    label += f' {name}'
    if want == 'reserved':
        errors.append(f'{label} is reserved: give it a type in {Path(__file__).name} first')
    elif want is CONFIG:
        if storage != 'Uniform':
            errors.append(f'{label} is not a uniform buffer')
        else:
            compare_block(label, module.members(type_id), want, errors)
    elif want == 'readonly buffer':
        if storage != 'StorageBuffer' or not module.is_read_only(variable, type_id):
            errors.append(f'{label} is not a read-only storage buffer')
    elif want == 'buffer':
        if storage != 'StorageBuffer':
            errors.append(f'{label} is not a storage buffer')
    elif module.type_name(type_id) != want:
        errors.append(f'{label} is {module.type_name(type_id)}, not {want}')
    return label


def check_input(module, variable, type_id, errors):
    location, got = module.number(variable, 'Location'), module.type_name(type_id)
    label = f'input {location} {got}'
    if location not in INPUTS:
        errors.append(f'{label} is not in the vertex layout')
        return label
    kind, count = INPUTS[location]
    prefix = {'int': 'ivec', 'uint': 'uvec'}[kind]
    if got not in [kind] + [f'{prefix}{n}' for n in range(2, count + 1)]:
        errors.append(f'{label} does not fit the vertex layout, which has {f"{prefix}{count}" if count > 1 else kind}')
    return label


def reflect(listing, stage):
    """One line on what the shader binds, and what of that disagrees with the tables."""
    module = Module(listing)
    bindings, push = (COMPUTE_BINDINGS, COMPUTE_PUSH) if stage == '.comp' else (BINDINGS, PUSH)
    found, errors = [], []
    for variable, storage, type_id in module.variables():
        if storage in ('Uniform', 'UniformConstant', 'StorageBuffer'):
            found.append(check_binding(module, variable, storage, type_id, bindings, errors))
        elif storage == 'PushConstant':
            members = module.members(type_id)
            # the last member of both blocks is 4 bytes; compare_block reports any other
            found.append(f'push constants {members[-1][0] + 4} bytes')
            compare_block('push constants', members, push, errors)
        elif storage == 'Input' and stage == '.vert' and module.number(variable, 'Location') is not None:
            found.append(check_input(module, variable, type_id, errors))
    return ', '.join(sorted(found)) or 'binds nothing', errors


def make_header(source, digest, spirv):
    words = [int.from_bytes(spirv[i:i + 4], 'little') for i in range(0, len(spirv), 4)]
    rows = [' '.join(f'0x{w:08x},' for w in words[i:i + 8]) for i in range(0, len(words), 8)]
    name = 'k' + source.stem + source.suffix[1:].capitalize()
    return '\n'.join([
        f'// Made from {source.name} by {Path(__file__).name}; do not edit.',
        f'// source {digest}',
        f'// NDK {NDK}',
        '#pragma once',
        '',
        '#include <cstdint>',
        '',
        'namespace melonDS',
        '{',
        f'inline constexpr uint32_t {name}[] = {{',
        *('    ' + row for row in rows),
        '};',
        '}',
        '']).encode()


def compare_header(path, digest, fresh):
    """Why a committed header is out of date, or None."""
    if not path.is_file():
        return f'{path.name} is missing: build it'
    header = path.read_bytes().replace(b'\r\n', b'\n')
    if header == fresh:
        return None
    ndk = re.search(rb'^// NDK (\S+)$', header, re.M)
    if f'// source {digest}\n'.encode() not in header:
        return f'{path.name} is older than its source or a file it includes: build it'
    if ndk and ndk[1].decode() != NDK:
        return f'{path.name} was built with NDK {ndk[1].decode()}, not {NDK}: build it'
    return f'{path.name} differs from a fresh build: it was edited, or {Path(__file__).name} changed; build it'


def process(glslc, source, check):
    header = source.with_name(source.name + '.h')
    digest = hashlib.sha256(with_includes(source, set())).hexdigest()
    spirv, listing = compile_shader(glslc, source)
    summary, errors = reflect(listing, source.suffix)
    fresh = make_header(source, digest, spirv)
    if check:
        errors.append(compare_header(header, digest, fresh))
    elif not errors and not (header.is_file() and header.read_bytes() == fresh):
        header.write_bytes(fresh)
    errors = [e for e in errors if e]
    if errors:
        raise ShaderError('\n'.join([summary, *errors]))
    return f'{summary}, {len(spirv)} bytes'


def main(args):
    check = args == ['check']
    everything = check or not args
    sources = sorted(p for p in HERE.iterdir() if p.suffix in STAGES) if everything else [HERE / a for a in args]
    failed = 0
    for source in sources:
        if source.suffix not in STAGES or not source.is_file():
            sys.exit(f'{source.name} is not a .vert, .frag or .comp in {HERE}')
    if everything:
        for header in sorted(p for s in STAGES for p in HERE.glob(f'*{s}.h')):
            if not header.with_suffix('').is_file():
                failed += 1
                print(f'FAIL {header.name}\n     its source is gone: delete it')
    glslc = find_glslc() if sources else None
    for source in sources:
        try:
            print(f'ok   {source.name}: {process(glslc, source, check)}')
        except ShaderError as e:
            failed += 1
            print(f'FAIL {source.name}\n     ' + str(e).replace('\n', '\n     '))
    print(f'{len(sources)} Vulkan shaders, {failed} failed')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
