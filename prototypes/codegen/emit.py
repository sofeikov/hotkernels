"""Writing the loop of a region, with LLVM's constrained floating-point operations.

`Body` is a region as a list of operations on named values, free of nodes
and of addresses. `Layout` says how its arrays lie. `write` makes an LLVM
module of the two, with one function, `job`, that a worker pool can call:

    void job(int thread, int threads, void *context)

The context is an array of eight-byte words, in the order `Layout.pack`
writes them: the lengths, then an address and strides for the output and
each array, then the numbers, then an address and a data pointer for each
function called, then the address of the buffers.

The loop runs over rows, the innermost axis. A body that calls functions
is cut into stages, and a row into blocks of `BLOCK` elements: a stage
leaves what a later one needs in a buffer of one block, and a function is
called on such buffers.
"""
from __future__ import annotations

import enum
import struct
from dataclasses import dataclass
from typing import Callable

from llvmlite import ir

from hotkernels.lazy.fuse import Op

from .regions import CALL, Logic, Reads

# Elements an instruction works on: four float64 in a 256-bit register.
WIDTH = 4
# Elements of a block, for a body that calls functions. A buffer of one is 8 KiB, so a few fit in the first-level cache.
BLOCK = 1024
# Most buffers of a body that is given a loop: 512 KiB for each thread.
MOST_BUFFERS = 64
# Most operations of a body that is given a loop. It bounds the time to compile one, which for 16,000 was a second, and
# the stack a loop needs for values that find no register: 32 KiB when every one of them is kept.
MOST_STEPS = 1024
# Bytes the buffers are aligned to: a cache line.
ALIGNED = 64
# Elements a single row is divided among threads in multiples of: a cache line.
LINE = 8
# Bytes of a word of the context, and of a float64.
WORD = 8

I1, I8, I32, I64, F64 = ir.IntType(1), ir.IntType(8), ir.IntType(32), ir.IntType(64), ir.DoubleType()
POINTER, METADATA = ir.PointerType(), ir.MetaDataType()
# On the function and every call in it: floating-point flags are looked at, so nothing may be assumed about them.
STRICT = "strictfp"
# On the function: a frame larger than a page is touched page by page as it is made, which is this repository's rule
# for a kernel too.
PROBED = '"probe-stack"="inline-asm"'
# NumPy's `PyUFuncGenericFunction`: `void loop(char **arrays, npy_intp *length, npy_intp *steps, void *data)`.
INNER_LOOP = ir.FunctionType(ir.VoidType(), [POINTER] * 4)
# LLVM's names of the comparisons, all of them the kind that raises nothing for a quiet NaN. NumPy's raise nothing.
COMPARED = {Op.GT: "ogt", Op.GE: "oge", Op.LT: "olt", Op.LE: "ole", Op.EQ: "oeq", Op.NE: "une"}
ARITHMETIC = {Op.ADD: "fadd", Op.SUB: "fsub", Op.MUL: "fmul", Op.DIV: "fdiv"}


class Way(enum.StrEnum):
    """How an array is read along the innermost axis."""

    # One element after another.
    RUN = enum.auto()
    # One value for the whole row.
    SAME = enum.auto()
    # At a stride that is known when the loop runs.
    STEP = enum.auto()


@dataclass(frozen=True)
class Step:
    """One operation of a body."""

    # A member of `fuse.Op` or `Logic`, or `CALL`.
    op: str
    # What it works on: an operand of the body by its place from 0 up, an earlier step by -1 and down.
    operands: tuple[int, ...]
    # Whether its result is a mask.
    mask: bool
    # For `CALL`, the function's place among the functions of the body.
    function: int = -1


@dataclass(frozen=True)
class Body:
    """A region without its nodes: what a loop does to one element."""

    # What each operand is.
    operands: tuple[Reads, ...]
    # The operations, each after the ones it reads. The last gives the result.
    steps: tuple[Step, ...]
    # How many functions are called.
    functions: int

    def stages(self) -> tuple[list[int], int]:
        """Say in which stage each step is made.

        A function is called before the stage its result is first used in,
        so it is one later than the steps it reads.

        Returns:
            (the stage of each step, how many stages there are).
        """
        at: list[int] = []
        for step in self.steps:
            latest = max((at[-1 - place] for place in step.operands if place < 0), default=0)
            at.append(latest + 1 if step.op == CALL else latest)
        return at, at[-1] + 1

    def buffered(self) -> list[int]:
        """List the values that need a buffer, as places: those a function reads or gives, or a later stage reads."""
        at, _ = self.stages()
        found: dict[int, None] = {}
        for index, step in enumerate(self.steps):
            called = step.op == CALL
            found.update(dict.fromkeys(place for place in step.operands
                                       if called or (place < 0 and at[-1 - place] < at[index])))
            if called:
                found[-1 - index] = None
        return list(found)

    def buffer_bytes(self) -> int:
        """Say how many bytes the buffers take for each thread, a multiple of `ALIGNED`."""
        return len(self.buffered()) * BLOCK * WORD


@dataclass(frozen=True)
class Layout:
    """How the arrays of one computation lie, as far as the loop's code depends on it."""

    # How many axes the loop runs over, the innermost included.
    rank: int
    # For the output and then each operand that is an array or a mask, how it is read along the innermost axis.
    ways: tuple[Way, ...]

    def pack(self, lengths: list[int], arrays: list[tuple[int, list[int]]], numbers: list[float],
             functions: list[tuple[int, int]], buffers: int = 0) -> bytes:
        """Write the context for one call.

        Args:
            lengths: The length of each axis.
            arrays: For the output and each array, its address and its stride in bytes along each axis.
            numbers: The numbers, in the order of the body's operands.
            functions: For each function, the address of its loop and its data pointer.
            buffers: The address of `Body.buffer_bytes` bytes for each thread, for a body that has buffers.

        Returns:
            The words.
        """
        words = [*lengths, *(word for address, strides in arrays for word in (address, *strides))]
        return b"".join((struct.pack(f"{len(words)}q", *words), struct.pack(f"{len(numbers)}d", *numbers),
                         struct.pack(f"{2 * len(functions) + 1}Q", *(word for pair in functions for word in pair), buffers)))


def write(body: Body, layout: Layout) -> str:
    """Write the loop of a body for a layout.

    Args:
        body: What to compute.
        layout: How its arrays lie.

    Returns:
        The LLVM module as text. The same arguments give the same text.
    """
    return str(_Writer(body, layout).module)


class _Array:
    """The output or an array operand, inside the function being written."""

    def __init__(self, base: ir.Value, strides: list[ir.Value], way: Way, mask: bool) -> None:
        """Note where an array is.

        Args:
            base: Its address.
            strides: Its stride in bytes along each axis.
            way: How it is read along the innermost axis.
            mask: Whether its elements are booleans.
        """
        self.base, self.strides, self.way, self.mask = base, strides, way, mask
        # The address of the block being computed.
        self.block: ir.Value | None = None
        # For `Way.SAME`, the row's value, by width.
        self.same: dict[int, ir.Value] = {}


class _Writer:
    """Writes one module. Everything is written by the constructor; the result is `module`."""

    def __init__(self, body: Body, layout: Layout) -> None:
        """Write the module.

        Args:
            body: What to compute.
            layout: How its arrays lie.
        """
        self.body, self.layout = body, layout
        self.module = ir.Module("region")
        self.nearest = ir.MetaDataString(self.module, "round.tonearest")
        self.strict = ir.MetaDataString(self.module, "fpexcept.strict")
        job = ir.Function(self.module, ir.FunctionType(ir.VoidType(), [I32, I32, POINTER]), "job")
        _mark(job, STRICT)
        _mark(job, PROBED)
        self.job, self.b = job, ir.IRBuilder(job.append_basic_block("entry"))
        self.at, self.stages = body.stages()
        self._read_context()
        self._make_buffers()
        self._rows()

    # The start of the function.

    def _word(self, kind: ir.Type) -> ir.Value:
        """Load the next word of the context.

        Args:
            kind: The LLVM type to read it as.

        Returns:
            The word.
        """
        address = self.b.gep(self.job.args[2], [I64(self.words)], source_etype=I64)
        self.words += 1
        return self.b.load(address, typ=kind)

    def _read_context(self) -> None:
        """Load everything `Layout.pack` wrote."""
        self.words = 0
        rank = self.layout.rank
        self.lengths = [self._word(I64) for _ in range(rank)]
        arrays = [place for place, reads in enumerate(self.body.operands) if reads != Reads.NUMBER]
        masks = [False, *(self.body.operands[place] == Reads.MASK for place in arrays)]
        found = [_Array(self._word(POINTER), [self._word(I64) for _ in range(rank)], way, mask)
                 for way, mask in zip(self.layout.ways, masks, strict=True)]
        self.out, self.arrays = found[0], dict(zip(arrays, found[1:]))
        self.numbers: dict[int, dict[int, ir.Value]] = {}
        for place, reads in enumerate(self.body.operands):
            if reads == Reads.NUMBER:
                number = self._word(F64)
                self.numbers[place] = {1: number, WIDTH: self._spread(number)}
        self.functions = [(self._word(INNER_LOOP.as_pointer()), self._word(POINTER)) for _ in range(self.body.functions)]

    def _make_buffers(self) -> None:
        """Place the buffers in this thread's part of their memory, and make room on the stack for a call's arguments.

        The buffers are not on the stack, whose size is up to whoever started the thread.
        """
        first = self.b.mul(self.b.zext(self.job.args[0], I64), I64(self.body.buffer_bytes()))
        memory = self._word(POINTER)
        self.buffers = {place: self.b.gep(memory, [self.b.add(first, I64(number * BLOCK * WORD))], source_etype=I8)
                        for number, place in enumerate(self.body.buffered())}
        most = max((len(step.operands) for step in self.body.steps if step.op == CALL), default=0) + 1
        if self.body.functions:
            self.call_arrays, self.call_steps = (self._alloca(ir.ArrayType(kind, most), WORD) for kind in (POINTER, I64))
            self.call_length = self._alloca(I64, WORD)
            self.flags = self._alloca(I32, WORD)

    def _alloca(self, kind: ir.Type, align: int) -> ir.Value:
        """Reserve stack memory.

        Args:
            kind: The LLVM type of what it holds.
            align: Bytes its address is a multiple of.

        Returns:
            Its address, as a pointer without a type.
        """
        made = self.b.alloca(kind)
        made.align = align
        # `llvmlite` still gives stack memory the type of a pointer to something, and then refuses other elements in it.
        made.type = POINTER
        return made

    # The loops.

    def _loop(self, first: ir.Value, turn: Callable[[ir.Value], tuple[ir.Value, ir.Value]]) -> None:
        """Write a loop that is entered at least once.

        Args:
            first: The value its variable starts from.
            turn: Writes one turn from the variable, and returns (the variable's next value, whether to go on).
        """
        before, inside = self.b.block, self.job.append_basic_block("turn")
        self.b.branch(inside)
        self.b.position_at_end(inside)
        variable = self.b.phi(I64)
        variable.add_incoming(first, before)
        following, more = turn(variable)
        variable.add_incoming(following, self.b.block)
        after = self.job.append_basic_block("after")
        self.b.cbranch(more, inside, after)
        self.b.position_at_end(after)

    def _least(self, a: ir.Value, b: ir.Value) -> ir.Value:
        """Write the choice of the smaller of two integers.

        Args:
            a: A signed integer.
            b: Another of the same type.

        Returns:
            The smaller.
        """
        return self.b.select(self.b.icmp_signed("<", a, b), a, b)

    def _share(self, total: ir.Value) -> tuple[ir.Value, ir.Value]:
        """Divide things among the threads.

        Args:
            total: How many things there are.

        Returns:
            (the first of this thread's, the one after its last).
        """
        thread, threads = (self.b.zext(arg, I64) for arg in self.job.args[:2])
        return (self.b.udiv(self.b.mul(total, thread), threads),
                self.b.udiv(self.b.mul(total, self.b.add(thread, I64(1))), threads))

    def _rows(self) -> None:
        """Write the loop over this thread's rows, or over its part of the only row."""
        inner = self.lengths[-1]
        if self.layout.rank == 1:
            lines = self.b.udiv(self.b.add(inner, I64(LINE - 1)), I64(LINE))
            first, end = (self._least(self.b.mul(edge, I64(LINE)), inner) for edge in self._share(lines))
            self._unless_empty(first, end, lambda: self._row([], first, end))
        else:
            rows = self.lengths[0]
            for length in self.lengths[1:-1]:
                rows = self.b.mul(rows, length)
            first, end = self._share(rows)

            def one(row: ir.Value) -> tuple[ir.Value, ir.Value]:
                """Compute one row, given its number."""
                index, rest = [], row
                for length in reversed(self.lengths[1:-1]):
                    index.insert(0, self.b.urem(rest, length))
                    rest = self.b.udiv(rest, length)
                self._row([rest, *index], I64(0), inner)
                following = self.b.add(row, I64(1))
                return following, self.b.icmp_signed("<", following, end)

            self._unless_empty(first, end, lambda: self._loop(first, one))
        self.b.ret_void()

    def _unless_empty(self, first: ir.Value, end: ir.Value, work: Callable[[], None]) -> None:
        """Write some work that is skipped when a range is empty.

        Args:
            first: The start of the range.
            end: The one after its last.
            work: Writes the work.
        """
        with self.b.if_then(self.b.icmp_signed("<", first, end)):
            work()

    def _row(self, index: list[ir.Value], first: ir.Value, end: ir.Value) -> None:
        """Write the work on part of one row.

        Args:
            index: The row's index along each axis but the innermost.
            first: Its first element to compute.
            end: The one after its last.
        """
        starts = {}
        for array in (self.out, *self.arrays.values()):
            offset = I64(0)
            for position, stride in zip(index, array.strides):
                offset = self.b.add(offset, self.b.mul(position, stride))
            starts[array] = self.b.gep(array.base, [offset], source_etype=I8)
            if array.way == Way.SAME:
                value = self._truth(self.b.load(starts[array], typ=I8, align=1), 1) if array.mask \
                    else self.b.load(starts[array], typ=F64, align=1)
                array.same = {1: value, WIDTH: self._spread(value)}

        def block(start: ir.Value) -> tuple[ir.Value, ir.Value]:
            """Compute the elements from `start`: all that are left, or one block of them."""
            left = self.b.sub(end, start)
            length = self._least(left, I64(BLOCK)) if self.stages > 1 else left
            for array, address in starts.items():
                array.block = self.b.gep(address, [self.b.mul(start, array.strides[-1])], source_etype=I8)
            for stage in range(self.stages):
                self._stage(stage, length)
            following = self.b.add(start, length)
            return following, self.b.icmp_signed("<", following, end)

        self._loop(first, block)

    def _stage(self, stage: int, length: ir.Value) -> None:
        """Write one stage: its calls, and then its operations over a block.

        Args:
            stage: Its number.
            length: How many elements the block has.
        """
        steps = [(index, step) for index, step in enumerate(self.body.steps) if self.at[index] == stage]
        for index, step in steps:
            if step.op == CALL:
                self._call(index, step, length)
        plain = [-1 - index for index, step in steps if step.op != CALL]
        # An operand of the body that a function reads is copied into its buffer by the first stage.
        kept = [place for place in self.buffers if (stage == 0 if place >= 0 else place in plain)]
        last = stage == self.stages - 1
        if not plain and not kept and not last:
            return

        def turn(width: int) -> Callable[[ir.Value], tuple[ir.Value, ir.Value]]:
            """Return the writer of one turn on `width` elements."""
            def write_turn(at: ir.Value) -> tuple[ir.Value, ir.Value]:
                """Compute `width` elements from `at`. The last turn overlaps the one before when it has to."""
                self._elements(plain, kept, last, at, width)
                following = self.b.add(at, I64(width))
                return self._least(following, self.b.sub(length, I64(width))), self.b.icmp_signed("<", following, length)
            return write_turn

        with self.b.if_else(self.b.icmp_signed(">=", length, I64(WIDTH))) as (long, short):
            with long:
                self._loop(I64(0), turn(WIDTH))
            with short:
                self._loop(I64(0), turn(1))

    def _call(self, index: int, step: Step, length: ir.Value) -> None:
        """Write the call of a NumPy inner loop (`INNER_LOOP`) on the buffers of what it reads and gives.

        NumPy's loop for `tanh` clears the processor's floating-point flags, and with them what this loop raised
        before the call. The flags are read before it and set again after it, beside what the call raised.

        Args:
            index: The step's number.
            step: The step.
            length: How many elements the block has.
        """
        for place, value in enumerate((*step.operands, -1 - index)):
            self.b.store(self.buffers[value], self.b.gep(self.call_arrays, [I64(place)], source_etype=POINTER))
            self.b.store(I64(WORD), self.b.gep(self.call_steps, [I64(place)], source_etype=I64))
        self.b.store(length, self.call_length)
        loop, data = self.functions[step.function]
        before = self._read_flags()
        _mark(self.b.call(loop, [self.call_arrays, self.call_length, self.call_steps, data]), STRICT)
        self.b.store(self.b.or_(before, self._read_flags()), self.flags)
        self._flag_register("ldmxcsr")

    def _read_flags(self) -> ir.Value:
        """Read MXCSR, whose low bits are the exceptions raised so far and whose others no loop changes."""
        self._flag_register("stmxcsr")
        return self.b.load(self.flags, typ=I32)

    def _flag_register(self, instruction: str) -> None:
        """Move MXCSR to or from `self.flags`.

        Args:
            instruction: `stmxcsr` to store it there, `ldmxcsr` to load it from there.
        """
        name = f"llvm.x86.sse.{instruction}"
        function = self.module.globals.get(name) or ir.Function(self.module, ir.FunctionType(ir.VoidType(), [POINTER]), name)
        _mark(self.b.call(function, [self.flags]), STRICT)

    # The work on a few elements.

    def _elements(self, plain: list[int], kept: list[int], last: bool, at: ir.Value, width: int) -> None:
        """Write a stage's operations on `width` elements.

        Args:
            plain: The steps to make, as places.
            kept: The values to leave in buffers.
            last: Whether the result is stored.
            at: The first element's place in the block.
            width: `WIDTH` or 1.
        """
        values: dict[int, ir.Value] = {}

        def value(place: int) -> ir.Value:
            """Return a value, reading it the first time it is asked for."""
            if place not in values:
                values[place] = self._read(place, at, width)
            return values[place]

        for place in plain:
            step = self.body.steps[-1 - place]
            values[place] = self._operation(step.op, [value(operand) for operand in step.operands], width)
        for place in kept:
            held = value(place)
            if held.type in (I1, ir.VectorType(I1, WIDTH)):
                self.b.store(self.b.zext(held, _of(I8, width)), self._in_buffer(place, I8, at), align=1)
            else:
                self.b.store(held, self._in_buffer(place, F64, at), align=WORD)
        if last:
            self._store(value(-len(self.body.steps)), at, width)

    def _in_buffer(self, place: int, kind: ir.Type, at: ir.Value) -> ir.Value:
        """Find an element of a value's buffer.

        Args:
            place: The value.
            kind: The type of its elements.
            at: The first element's place in the block.

        Returns:
            The element's address.
        """
        return self.b.gep(self.buffers[place], [at], source_etype=kind)

    def _read(self, place: int, at: ir.Value, width: int) -> ir.Value:
        """Read elements of an operand of the body, or of a value an earlier stage left in a buffer.

        Args:
            place: The operand or the value.
            at: The first element's place in the block.
            width: `WIDTH` or 1.

        Returns:
            The elements, a mask as single bits.
        """
        if place in self.numbers:
            return self.numbers[place][width]
        if place < 0:
            mask = self.body.steps[-1 - place].mask
            read = self.b.load(self._in_buffer(place, I8 if mask else F64, at), typ=_of(I8 if mask else F64, width), align=1)
            return self._truth(read, width) if mask else read
        array = self.arrays[place]
        if array.way == Way.SAME:
            return array.same[width]
        kind = I8 if array.mask else F64
        if array.way == Way.RUN:
            read = self.b.load(self.b.gep(array.block, [at], source_etype=kind), typ=_of(kind, width), align=1)
        elif width == 1:
            read = self.b.load(self._stepped(array, at, 0), typ=kind, align=1)
        else:
            read = ir.Constant(_of(kind, width), None)
            for lane in range(width):
                read = self.b.insert_element(read, self.b.load(self._stepped(array, at, lane), typ=kind, align=1), I32(lane))
        return self._truth(read, width) if array.mask else read

    def _stepped(self, array: _Array, at: ir.Value, lane: int) -> ir.Value:
        """Find an element of an array that is read at a stride.

        Args:
            array: The array.
            at: The first element's place in the block.
            lane: How many elements after it.

        Returns:
            The element's address.
        """
        return self.b.gep(array.block, [self.b.mul(self.b.add(at, I64(lane)), array.strides[-1])], source_etype=I8)

    def _store(self, value: ir.Value, at: ir.Value, width: int) -> None:
        """Store elements of the result.

        Args:
            value: The elements.
            at: The first element's place in the block.
            width: `WIDTH` or 1.
        """
        if self.out.way == Way.RUN:
            self.b.store(value, self.b.gep(self.out.block, [at], source_etype=F64), align=1)
            return
        for lane in range(width):
            one = self.b.extract_element(value, I32(lane)) if width > 1 else value
            self.b.store(one, self._stepped(self.out, at, lane), align=1)

    def _spread(self, value: ir.Value) -> ir.Value:
        """Make a vector of one value.

        Args:
            value: The value.

        Returns:
            A vector whose every element is `value`.
        """
        kind = ir.VectorType(value.type, WIDTH)
        one = self.b.insert_element(ir.Constant(kind, ir.Undefined), value, I32(0))
        return self.b.shuffle_vector(one, ir.Constant(kind, ir.Undefined), ir.Constant(ir.VectorType(I32, WIDTH), None))

    def _truth(self, read: ir.Value, width: int) -> ir.Value:
        """Turn bytes into a mask: NumPy takes every byte but 0 for True.

        Args:
            read: The bytes.
            width: `WIDTH` or 1.

        Returns:
            A bit for each.
        """
        return self.b.icmp_unsigned("!=", read, ir.Constant(_of(I8, width), None))

    def _intrinsic(self, name: str, result: ir.Type, arguments: list[ir.Value], width: int) -> ir.Value:
        """Call an intrinsic function of LLVM on float64.

        Args:
            name: Its name after `llvm.` and before the type.
            result: The type it returns.
            arguments: Its arguments, metadata among them.
            width: `WIDTH` or 1.

        Returns:
            Its result.
        """
        full = f"llvm.{name}.{f'v{width}' if width > 1 else ''}f64"
        kinds = [argument.type for argument in arguments]
        function = self.module.globals.get(full) or ir.Function(self.module, ir.FunctionType(result, kinds), full)
        return _mark(self.b.call(function, arguments), STRICT)

    def _constrained(self, name: str, result: ir.Type, operands: list[ir.Value], width: int, *notes: ir.Value) -> ir.Value:
        """Call one of LLVM's constrained operations.

        Args:
            name: Its name between `constrained.` and the type.
            result: The type it returns.
            operands: What it works on.
            width: `WIDTH` or 1.
            notes: Its metadata before the exception behaviour, which is always strict.

        Returns:
            Its result.
        """
        return self._intrinsic(f"experimental.constrained.{name}", result, [*operands, *notes, self.strict], width)

    def _compare(self, how: str, a: ir.Value, b: ir.Value, width: int) -> ir.Value:
        """Compare two values without raising anything for a quiet NaN.

        Args:
            how: LLVM's name of the comparison.
            a: The first value.
            b: The second.
            width: `WIDTH` or 1.

        Returns:
            A bit for each element.
        """
        return self._constrained("fcmp", _of(I1, width), [a, b], width, ir.MetaDataString(self.module, how))

    def _operation(self, op: str, operands: list[ir.Value], width: int) -> ir.Value:
        """Write one operation.

        Args:
            op: Its name.
            operands: Its operands' values.
            width: `WIDTH` or 1.

        Returns:
            Its result.
        """
        kind, a = _of(F64, width), operands[0]
        if op in ARITHMETIC:
            return self._constrained(ARITHMETIC[op], kind, operands, width, self.nearest)
        if op in COMPARED:
            return self._compare(COMPARED[op], *operands, width)
        if op in (Op.MAX, Op.MIN):
            # NumPy on x86-64: the first operand when it is NaN, otherwise the larger, and the second of two equal ones.
            first = self.b.or_(self._compare("uno", a, a, width),
                               self._compare("ogt" if op == Op.MAX else "olt", *operands, width))
            return self.b.select(first, *operands)
        match op:
            case Op.SQ:
                return self._constrained("fmul", kind, [a, a], width, self.nearest)
            case Op.SQRT:
                return self._constrained("sqrt", kind, [a], width, self.nearest)
            case Op.FLOOR:
                return self._constrained("floor", kind, [a], width)
            case Op.FRAC:
                whole = self._constrained("floor", kind, [a], width)
                return self._constrained("fsub", kind, [a, whole], width, self.nearest)
            case Op.NEG:
                return self.b.fneg(a)
            case Op.ABS:
                return self._intrinsic("fabs", kind, [a], width)
            case Op.WHERE:
                return self.b.select(*operands)
            case Logic.AND:
                return self.b.and_(*operands)
            case Logic.OR:
                return self.b.or_(*operands)
            case Logic.NOT:
                return self.b.not_(a)
        raise ValueError(f"no instruction for {op}")


def _mark(value: ir.Value, attribute: str) -> ir.Value:
    """Give a function or a call an attribute `llvmlite`'s own list of them lacks.

    Args:
        value: The function or the call.
        attribute: The attribute as LLVM spells it.

    Returns:
        `value`.
    """
    set.add(value.attributes, attribute)
    return value


def _of(kind: ir.Type, width: int) -> ir.Type:
    """Return the type of one element or a vector.

    Args:
        kind: The type of an element.
        width: How many elements.

    Returns:
        `kind` itself for one element.
    """
    return ir.VectorType(kind, width) if width > 1 else kind
