# Sorting short rows: `np.sort(m, axis=1)` and `np.argsort(m, axis=1)`

This answers [issue 209](https://github.com/sofeikov/hotkernels/issues/209). It was written with the code, in the same pull request, as the maintainer asked for one pull request per issue; [What changed in the building](#what-changed-in-the-building) says where the building departed from the first plan.

Every figure here is ARM64's, measured on an Apple M1 Pro with NumPy 2.5.5 while other work ran on the machine (load averages are given with each table), so the ratios are what to read.

## Summary

- **NumPy sorts a tall matrix of short rows one row at a time,** with one call of its sort per row, and on a row of a few elements that call is most of the cost: 3.5 to 5.5 ns per element for `np.sort`, 7.5 to 11 for `np.argsort`, at widths 2 to 10 (the survey, below).
- **Two loops built into the binding sort every row in one pass.** Both four rows at a time, one in each lane of a vector: `np.sort` by a sorting network per width, `np.argsort` by counting. From Python `np.sort` is 16x faster than NumPy on rows of two, 6.5x on rows of six and 2.7x on rows of sixteen; `np.argsort` 19x, 11x and 6.4x, and 9x on the 300,000 rows of ten scikit-learn sorts (table in [Measured](#measured)).
- **The result is NumPy's bit for bit,** for every kind NumPy names, by a rule that is short to prove: a row whose sorted order is the only one there is is the loop's; any other row is sorted by NumPy itself, inside the same call. See [Why the result is NumPy's](#why-the-result-is-numpys).
- **Hooks:** a function hook on `np.sort` and method hooks on `ndarray.sort` (new) and `ndarray.argsort` (extended), as `m.any(axis=1)` and `argmax(axis=1)` have. The loops count in `report()` as `sort(axis=1)` and `argsort(axis=1)`, like `argmax_rows_f64`.
- **What is taken:** a plain, C-ordered, aligned, two-dimensional float64 or int64 array of 1 to 16 columns and at least one row; `axis` 1, -1 or absent; `order` absent; any of NumPy's four kind names, or `stable=True` or `False`.

## What NumPy does

`np.sort(a, axis)` copies its argument (`a.copy(order="K")`) and calls the copy's `sort` method; `np.argsort(a, axis)` calls `a.argsort(axis)`. Both end in `PyArray_Sort` and `PyArray_ArgSort`, which for the last axis of a C-ordered array call the element type's sort function once per row, on the row where it lies.

Which function that is depends on the platform, and it decides what "NumPy's answer" means when a row holds elements that compare equal:

| | ARM64 (NumPy 2.5.5, measured) | x86-64 (NumPy 2, from its source; not measured here) |
|---|---|---|
| `np.sort`, default kind, float64 and int64 | Highway's vectorised quicksort, which sorts 16 elements or fewer by a sorting network | x86-simd-sort (AVX2 or AVX-512), by networks too |
| `np.argsort`, default kind | NumPy's introsort, which sorts a stretch of 16 elements or fewer by insertion | x86-simd-sort's argsort, by networks |
| `kind="stable"`, `"mergesort"`, `stable=True` | Timsort: stable | Timsort: stable |
| `kind="heapsort"` | Heapsort: not stable | Heapsort: not stable |

Equal elements of `np.sort` are the same bits except for two cases: `-0.0` and `0.0`, which compare equal, and NaNs, which NumPy puts last and treats as equal to each other whatever their sign and payload. In `np.argsort` every pair of equal elements is a case: which index comes first is the sort's to decide.

What was measured on ARM64 (randomised matrices of 200 rows, 300 per width, with values drawn from a few numbers, zeros of both signs, infinities and NaNs of four bit patterns):

- **`np.argsort` of the default kind equals the stable argsort for every row of 1 to 16 elements, and for none from 17.** That is the insertion sort: it moves an element down only past greater ones, so equal elements keep their order. Every matrix of 17 to 39 columns with ties differed.
- **`np.sort` of the default kind does not keep the order of `-0.0` and `0.0`** at any width from 2: Highway's network puts them in an order of its own.
- **`np.sort` of rows of 17 elements or more is not even repeatable** where a row holds zeros of both signs: six calls on the same 20,000 × 17 matrix gave six different arrays. Highway draws random pivots above its network's size. Rows of 16 or fewer gave one array every time.

## Why the result is NumPy's

The rule, per row:

1. **`np.sort`: a row with no NaN and without zeros of both signs is the loop's.** Two elements of such a row that compare equal have the same bits (equal integers do, and so do equal floats other than the two zeros), so the sorted row is one array, whatever sort produced it, NumPy's included.
2. **`np.argsort`: a row is the loop's when the loop's order of equal elements is NumPy's.** The loop's order is the stable one (below). That is NumPy's for the stable kinds on every platform, and for the default kind on ARM64, where rows of 16 or fewer go through insertion. A row with no two equal elements has one answer, so it is the loop's under any kind. What is left, a row with equal elements under the default kind on x86-64 or under `kind="heapsort"` anywhere, is not.
3. **Every other row is sorted by NumPy.** The loop leaves it as it is and notes its index. After the pass the binding copies those rows into a matrix of their own and calls `PyArray_Sort` or `PyArray_ArgSort` on it, along its rows, with the kind the caller asked for, and copies the answers back. NumPy sorts each row of that matrix with the same function, on the same contiguous elements, as it would have in the caller's matrix, and for rows of 16 or fewer that function's answer depends only on the elements: Highway's and x86-simd-sort's networks below their thresholds are fixed sequences, and so are NumPy's own sorts.

Width 16 is the limit because both halves of that last sentence hold up to it and not past it: NumPy's argsort stops being stable at 17, and its float sort stops being repeatable there.

`report()` counts a call the loop took as the loop's even when some of its rows went to NumPy; a call past the limit on such rows ([Cost of rows left to NumPy](#cost-of-rows-left-to-numpy)) counts as left to NumPy.

### The network

`np.sort` of a row of W elements is a fixed list of compare-exchanges: for each pair (a, b), a < b, the smaller element goes to a. A row with no NaN ends in order. The lists are the shortest known for 2 to 10 elements (1, 3, 5, 9, 12, 16, 19, 25 and 29 exchanges) and, for 11 to 16, Batcher's odd-even merge sort for 16 elements with the exchanges that reach past the row left out (38 to 63). Each was checked by the 0-1 principle, every one of the 2^W rows of zeros and ones, when it was written, and `delivery check` sorts every such row of every width again, in both element types.

### The count

`np.argsort` of a row places element i at

    #{j < i : key[j] <= key[i]} + #{j > i : key[j] < key[i]},

the number of elements that sort before it when equal keys keep their order: the stable order, by construction. Each pair (j, i), j < i, is compared once; when `key[j] <= key[i]` it counts one for i, otherwise one for j. The places of a row are 0 to W - 1, each once, whatever the keys, so an index can never be written outside its row, even if another thread changes the matrix meanwhile (each element is read once).

The key of an int64 is the element. The key of a float64 is its magnitude, negated for a negative number, so both zeros have key 0; every NaN has the largest key there is. Keys are then equal exactly where NumPy's comparison calls the elements equal, and less exactly where it calls them less.

A sorting network over (key, index) pairs, compared as pairs, gives the same order. It was the first version; on rows of ten it took three times as long as the count, from the extra comparisons and moves on every exchange.

### What tests it

- `delivery check`: every value class of the judge at every width from 1 to 17 and at row counts 1, 3, 4, 5, 9 and one above the size from which the lock is released; matrices of ties, with and without NaNs of four bit patterns, zeros of random sign and infinities, under every spelling and kind; every row of zeros and ones per width; layouts declined (Fortran order, strided, transposed, misaligned, byte-swapped, subclasses, memory maps, three dimensions, other element types, empty shapes) and spellings declined (`axis=0`, `axis=None`, a NumPy integer axis, `order=`, `descending=`, kind spellings NumPy reads by their first letter).
- Each rule was broken on purpose to see that the tests notice. With the count turned round (`<` for `<=`, so equal elements come out reversed) the self-test of `install()` refuses the `argsort` hook and `delivery check` fails. With the test for zeros of both signs removed, the self-test refuses both sort hooks, and in the first build, before the self-test had rows of every kind, 864 cases failed. With the binding built as for x86-64, where the default kind's ties go to NumPy, and the check's expectations set the same way, every case passes, with 1,074 fewer taken by the loop.

## Design

### Which hooks

| Spelling | Hook | Note |
|---|---|---|
| `np.sort(m, axis=1)` | Function, new | Sorts from the caller's matrix into the result in one pass. Without it the call is still served, by the method hook on NumPy's copy, at the cost of the copy and of NumPy's Python wrapper: a strided window view, as a rolling median builds, is served that way |
| `m.sort(axis=1)` | Method, new | In place; a read-only matrix is NumPy's, which raises |
| `np.argsort(m, axis=1)`, `m.argsort(axis=1)` | Method, extended | The existing hook took one-dimensional stable sorts only |

Counting follows the existing rule: the function hook never counts, since a call it passes on reaches the method; the method hooks count a call on a plain float64 or int64 array (`sort`) or on a type with an argsort kernel (`argsort`) that is not taken. `sort` is a new operation in `report()`.

### Memory and the interpreter lock

The loops touch no Python object and run with the lock released from 8,192 elements, as the other loops of the binding do. The list of rows left to NumPy is grown with `malloc`; if it cannot be, or if NumPy's sort of those rows fails, the whole call goes to NumPy (a matrix sorted in place then holds rows sorted exactly as NumPy sorts them, which NumPy's sort leaves as they are).

### Cost of rows left to NumPy

A row left to NumPy costs the loop's look at it, two copies of the row and NumPy's own sort of it. With every row left, a matrix of 174,762 rows of six float64 took 6.9 ms in the first build, where NumPy alone takes 4.5. So a call leaves at most one row in eight, and 64 more, to NumPy: at the row past that the loop stops and the whole call is NumPy's, counted as left to NumPy. Such a matrix, float data full of zeros of both signs, or integer data with ties under the default argsort on x86-64, then costs NumPy's time and the loop's look at an eighth of it: 0.95x of NumPy, measured below. `delivery check` sorts matrices either side of the limit.

## Measured

### The survey

`uv run survey run --only 'sort_rows_' --out apple-m1-pro-short-row-sort` (load average 72 to 83 during the run): naive C over all rows in one call against NumPy, at 1,048,576 elements.

| Width | `np.sort` float64 | `np.sort` int64 | `np.argsort` float64 | `np.argsort` int64 |
|---|---|---|---|---|
| 2 | 22.0x | 16.1x | 8.2x | 30.3x |
| 3 | 13.0x | 9.5x | 7.8x | 15.1x |
| 4 | 8.6x | 5.8x | 6.8x | 12.0x |
| 5 | 11.4x | 10.2x | 6.1x | 8.5x |
| 6 | 11.6x | 7.8x | 5.2x | 7.1x |
| 7 | 10.1x | 7.2x | 4.3x | 5.6x |
| 8 | 8.4x | 5.8x | 3.7x | 4.3x |
| 10 | 6.6x | 5.2x | 3.2x | 3.4x |

The insertion sort NumPy itself runs, without the call per row, was slower than NumPy from rows of six (0.65x, and 0.40x at ten): a sort that branches on every comparison mispredicts on random data, and NumPy's own `np.sort` uses networks. The survey's argsort is the scalar count; the binding's runs four rows at a time and is faster.

### From Python

Plain NumPy and installed, alternating, nine rounds, the quickest of each; random data, load average 78 to 83:

| Statement | Rows × columns | Type | NumPy | hotkernels | Faster by |
|---|---|---|---|---|---|
| `np.sort(m, axis=1)` (trimesh's edges) | 617,463 × 2 | int64 | 5.02 ms | 0.307 ms | 16.4x |
| `np.sort(m, axis=1)` | 174,762 × 6 | float64 | 4.37 ms | 0.675 ms | 6.5x |
| `np.sort(m, axis=1)` | 950,000 × 7 | float64 | 26.1 ms | 4.47 ms | 5.9x |
| `np.sort(m, axis=1)` | 300,000 × 10 | float64 | 9.63 ms | 2.23 ms | 4.3x |
| `np.sort(m, axis=1)` | 100,000 × 16 | float64 | 3.64 ms | 1.37 ms | 2.7x |
| `np.sort(m, axis=1)` | 100 × 6 | float64 | 3.04 µs | 0.58 µs | 5.2x |
| `np.sort(w, axis=1)`, `w` a window view of a rolling median (issue 209's comment) | 174,762 × 6 | float64 | 5.31 ms | 1.74 ms | 3.1x |
| `np.sort(m, axis=1)`, zeros of both signs in most rows: NumPy's | 174,762 × 6 | float64 | 4.44 ms | 4.67 ms | 0.95x |
| `np.argsort(m, axis=1)` | 617,463 × 2 | int64 | 9.10 ms | 0.489 ms | 18.6x |
| `np.argsort(m, axis=1)` | 174,762 × 6 | float64 | 9.83 ms | 0.880 ms | 11.2x |
| `np.argsort(m, axis=1)` | 300,000 × 10 | float64 | 30.1 ms | 3.46 ms | 8.7x |
| `np.argsort(m, kind="mergesort", axis=1)` (scikit-learn's top-k accuracy) | 300,000 × 10 | float64 | 31.7 ms | 3.47 ms | 9.1x |
| `np.argsort(m, axis=1)`, five values: ties in every row | 300,000 × 10 | int64 | 24.5 ms | 2.92 ms | 8.4x |
| `np.argsort(m, axis=1)` | 100,000 × 16 | float64 | 17.8 ms | 2.80 ms | 6.4x |

The loops alone (an in-place `m.sort(axis=1)` less the copy it sorts; a million elements) take 0.2 to 0.8 ns per element for `np.sort`, float64 costing more than int64 for its look for NaNs and zeros, and `np.argsort` 0.4 to 1.8 ns. The rest of a statement is the result's memory: a new matrix of 8 MB is most of `np.sort`'s time at six columns. The window view is copied by NumPy first. The matrix of zeros goes to NumPy whole after the loop has looked at an eighth of it ([Cost of rows left to NumPy](#cost-of-rows-left-to-numpy)).

## What changed in the building

| Proposed | Built | Why |
|---|---|---|
| Rows of 2 to 10 elements | 1 to 16 | 16 is as far as NumPy's own answer is fixed by the elements (above); the networks for 11 to 16 cost nothing to add |
| A sorting network for `np.argsort` too | Counting | Three times as fast on rows of ten, and stable by construction rather than by comparing indices |
| Decline a call whose rows hold both zeros, NaNs or ties | Hand those rows alone to NumPy, inside the call | One such row no longer costs the whole matrix its speed, and the answer is NumPy's by construction rather than by a proof of NumPy's algorithm |
| float32 and int32 if they fell out | float64 and int64 only | Each type and width is a function of its own: the two types already take about 220 KB of code on ARM64. Left for later |
| `np.sort` a row at a time | Four rows at a time, one per vector lane, as `np.argsort` | A row at a time took 1.3 ns per element on rows of six float64; four at a time 0.6, without the exchanges' flags and selects one after another |
| No limit on the rows left to NumPy | At most one in eight and 64 more | A matrix whose every row was NumPy's took 1.5 times NumPy's time ([Cost of rows left to NumPy](#cost-of-rows-left-to-numpy)) |

## Left for later

- **x86-64 timings.** The loops are built and checked there by continuous integration; the speed is not measured. On x86-64 the default-kind `np.argsort` of a row with equal elements goes to NumPy, so integer data with many ties gains less there.
- **float32 and int32**, and rows wider than 16, where NumPy's own answers stop being fixed.
- **Arrays of three or more dimensions** with `axis=-1`, which stay with NumPy.
